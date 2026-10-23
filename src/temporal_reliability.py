"""Temporal (early vs late) reliability of learner level and learner delay slopes.

For each validation learner, retention-scale prefix targets are split
chronologically into an early and a late half. Learner effects (a_i, c_i, d_i)
are estimated separately on each half with the R4 v2 priors; the correlation of
the two estimates across learners is the temporal reliability (cf. Sense et
al., 2016, who reported stability of individual forgetting rates over time).
When tuning selected tau_d = 0, tau_d = 0.5 is used for estimation and flagged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from fit_evaluate_task_r import FEATURE_SETS, build_model  # noqa: E402
from individual_parameter_test_v2 import fit_effects, learner_design  # noqa: E402

DATASETS = ["ednet_pop", "ednet", "assistments", "duolingo"]
MINIMA = [5, 10, 20]


def selected_taus() -> dict:
    out = {}
    for path in (ROOT / "outputs" / "individual_parameter_test_v2").glob("individual_parameter_v2_decision*.json"):
        for name, value in json.loads(path.read_text()).items():
            if isinstance(value, dict) and "selected" in value:
                out[name] = value["selected"]["R4b"]
    return out


def correlations(x: np.ndarray, y: np.ndarray) -> dict:
    if len(x) < 20 or np.std(x) == 0 or np.std(y) == 0:
        return {"n_learners": int(len(x))}
    r = pearsonr(x, y)[0]
    return {"n_learners": int(len(x)), "pearson": float(r), "spearman": float(spearmanr(x, y)[0]),
            "spearman_brown_pearson": float(2 * r / (1 + r)) if r > -1 else float("nan")}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs" / "analysis.yaml").read_text(encoding="utf-8"))
    seed = int(config["experiment"]["seed"])
    taus_all = selected_taus()
    report = {}
    for dataset in args.datasets:
        dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                          dtype={"learner_id": str, "item_id": str}, low_memory=False)
        data = dev.loc[dev["same_item_gap_days"].ge(1.0)].reset_index(drop=True)
        train = data.loc[data["outer_split"].eq("train")]
        val = data.loc[data["outer_split"].eq("validation") & data["prospectively_evaluable"].astype(bool)
                       & data["phase"].eq("prefix")].reset_index(drop=True)
        model = build_model(config, seed + 3)
        model.fit(train[FEATURE_SETS["R3"]], train["outcome"].astype(int))
        p = np.clip(model.predict_proba(val[FEATURE_SETS["R3"]])[:, 1], 1e-12, 1 - 1e-12)
        offset = np.log(p / (1 - p))

        taus = list(taus_all[dataset])
        flagged = taus[2] == 0
        if flagged:
            taus[2] = 0.5
        order = val.sort_values(["learner_id", "target_time_ns", "event_order"], kind="mergesort").index
        rank = pd.Series(np.arange(len(order)), index=order)
        val["pos"] = val.groupby("learner_id", sort=False).cumcount()
        val["pos"] = val.loc[order].groupby("learner_id", sort=False).cumcount().reindex(val.index)
        size = val.groupby("learner_id")["pos"].transform("size")
        val["half"] = (val["pos"] >= size / 2).astype(int)  # 0 = early, 1 = late

        estimates = []
        for half in (0, 1):
            mask = val["half"].eq(half).to_numpy()
            part = val.loc[mask].copy()
            part["phase"] = "prefix"
            design, codes, ids = learner_design(part)
            beta = fit_effects(codes, len(ids), offset[mask], design, part["outcome"].to_numpy(float),
                               np.asarray(taus, float))
            estimates.append(pd.DataFrame(beta, index=ids, columns=["a", "c", "d"]))
        both = estimates[0].join(estimates[1], lsuffix="_early", rsuffix="_late", how="inner")
        pc_counts = (val.loc[val["prior_correct"].eq(1)].groupby(["learner_id", "half"]).size()
                     .unstack(fill_value=0).min(axis=1))
        all_counts = val.groupby(["learner_id", "half"]).size().unstack(fill_value=0).min(axis=1)
        result = {"taus_used": taus, "tau_d_substituted": flagged}
        for minimum in MINIMA:
            keep_d = both.index.isin(pc_counts.index[pc_counts >= minimum])
            keep_a = both.index.isin(all_counts.index[all_counts >= minimum])
            result[f"min_{minimum}"] = {
                "slope_d": correlations(both.loc[keep_d, "d_early"].to_numpy(), both.loc[keep_d, "d_late"].to_numpy()),
                "level_a": correlations(both.loc[keep_a, "a_early"].to_numpy(), both.loc[keep_a, "a_late"].to_numpy()),
            }
        report[dataset] = result
        print("==", dataset, "taus", taus, "(tau_d substituted)" if flagged else "")
        for minimum in MINIMA:
            r = result[f"min_{minimum}"]
            fmt = lambda c: (f"n={c['n_learners']} spearman={c.get('spearman', float('nan')):.3f} "
                             f"pearson={c.get('pearson', float('nan')):.3f}")
            print(f"   min {minimum:2d} | slope d: {fmt(r['slope_d'])} | level a: {fmt(r['level_a'])}")
    report["script_sha256"] = common.sha256_file(Path(__file__))
    out = ROOT / "outputs" / "temporal_reliability"
    out.mkdir(parents=True, exist_ok=True)
    name = "temporal_reliability.json" if args.datasets == DATASETS else f"temporal_reliability_{'_'.join(args.datasets)}.json"
    (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
