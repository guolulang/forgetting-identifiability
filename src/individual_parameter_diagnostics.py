"""Post-hoc diagnostics for the R4 individual-parameter result (exploratory).

1. Extended tau grid on TRAINING learners only (the frozen grid's maximum was selected).
2. Same-tau_a comparison: R4b vs an intercept-only model using R4b's tau_a.
3. Contrast split by prior correctness (the slope acts only on prior-correct rows).
4. Split-half reliability of learner slopes: odd/even prefix targets, Spearman-Brown.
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

from fit_evaluate_task_r import FEATURE_SETS, build_model  # noqa: E402
from individual_parameter_test import (  # noqa: E402
    bootstrap_contrast,
    event_loss,
    fit_learner_effects,
    predict_suffix,
    sigmoid,
)

EXTENDED_TAU_D = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]


def main() -> None:
    config = yaml.safe_load((ROOT / "configs" / "analysis.yaml").read_text(encoding="utf-8"))
    seed = int(config["experiment"]["seed"])
    draws = int(config["evaluation"]["bootstrap_draws"])
    frozen = json.loads((ROOT / "outputs" / "individual_parameter_test" / "individual_parameter_decision.json").read_text())
    report = {}
    for dataset in ["ednet_pop", "ednet", "assistments"]:
        dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                          dtype={"learner_id": str, "item_id": str}, low_memory=False)
        data = dev.loc[dev["same_item_gap_days"].ge(1.0)].reset_index(drop=True)
        train = data.loc[data["outer_split"].eq("train")].reset_index(drop=True)
        validation = data.loc[data["outer_split"].eq("validation")
                              & data["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
        features = FEATURE_SETS["R3"]
        model = build_model(config, seed + 3)
        model.fit(train[features], train["outcome"].astype(int))

        def logit(frame: pd.DataFrame) -> np.ndarray:
            p = np.clip(model.predict_proba(frame[features])[:, 1], 1e-12, 1 - 1e-12)
            return np.log(p / (1 - p))

        log_gap = np.log1p(data["same_item_gap_days"].to_numpy())
        center = float(log_gap[(data["outer_split"].eq("train") & data["prior_correct"].eq(1)).to_numpy()].mean())

        def delay_x(frame: pd.DataFrame) -> np.ndarray:
            return (np.log1p(frame["same_item_gap_days"].to_numpy()) - center) * frame["prior_correct"].to_numpy()

        selected = frozen[dataset]["selected"]
        tau_a_b = selected["R4b_tau_a"]

        # 1. Extended grid, training learners only, at the frozen R4b tau_a.
        train_offset, train_x = logit(train), delay_x(train)
        y_train_suffix = train.loc[train["phase"].eq("suffix"), "outcome"].to_numpy(float)
        grid = []
        for tau_d in EXTENDED_TAU_D:
            p, _, _ = predict_suffix(train, train_offset, train_x, tau_a_b, tau_d)
            grid.append({"tau_d": tau_d, "train_suffix_log_loss": float(event_loss(y_train_suffix, p).mean())})
        grid = pd.DataFrame(grid)
        best_tau_d_extended = float(grid.sort_values("train_suffix_log_loss").iloc[0]["tau_d"])

        # 2-3. Same-tau_a comparison on validation, split by prior correctness.
        val_offset, val_x = logit(validation), delay_x(validation)
        suffix = validation["phase"].eq("suffix").to_numpy()
        y = validation.loc[suffix, "outcome"].to_numpy(float)
        learners = validation.loc[suffix, "learner_id"].to_numpy()
        prior_correct = validation.loc[suffix, "prior_correct"].to_numpy() == 1
        p_a_same, _, _ = predict_suffix(validation, val_offset, val_x, tau_a_b, 0.0)
        p_b, _, _ = predict_suffix(validation, val_offset, val_x, tau_a_b, selected["R4b_tau_d"])
        p_b_ext, _, _ = predict_suffix(validation, val_offset, val_x, tau_a_b, best_tau_d_extended)
        gain = event_loss(y, p_a_same) - event_loss(y, p_b)
        gain_ext = event_loss(y, p_a_same) - event_loss(y, p_b_ext)
        same_tau = {
            "R4b_minus_R4a_same_tau_a_all": bootstrap_contrast(learners, gain, draws, seed + 501),
            "prior_correct_rows": bootstrap_contrast(learners[prior_correct], gain[prior_correct], draws, seed + 502),
            "prior_incorrect_rows": bootstrap_contrast(learners[~prior_correct], gain[~prior_correct], draws, seed + 503),
            "extended_tau_d_all": bootstrap_contrast(learners, gain_ext, draws, seed + 504),
        }

        # 4. Split-half reliability of learner slopes on validation prefixes.
        prefix = validation.loc[~suffix].copy()
        prefix["half"] = prefix.groupby("learner_id").cumcount() % 2
        codes, ids = pd.factorize(prefix["learner_id"])
        offset_prefix, x_prefix = val_offset[~suffix], val_x[~suffix]
        y_prefix = prefix["outcome"].to_numpy(float)
        slopes = []
        for half in (0, 1):
            mask = prefix["half"].to_numpy() == half
            _, d = fit_learner_effects(codes[mask], len(ids), offset_prefix[mask], x_prefix[mask], y_prefix[mask],
                                       tau_a_b, selected["R4b_tau_d"])
            slopes.append(d)
        informative = (
            prefix.assign(pc=prefix["prior_correct"].eq(1))
            .groupby(["learner_id", "half"])["pc"].sum().unstack(fill_value=0).min(axis=1)
        )
        reliability = {}
        for minimum in [1, 5, 10, 20]:
            keep_ids = set(informative.index[informative >= minimum])
            keep = np.array([learner in keep_ids for learner in ids])
            if keep.sum() < 20:
                reliability[f"min_{minimum}_prior_correct_per_half"] = {"n_learners": int(keep.sum())}
                continue
            r = pearsonr(slopes[0][keep], slopes[1][keep])[0]
            reliability[f"min_{minimum}_prior_correct_per_half"] = {
                "n_learners": int(keep.sum()),
                "pearson_r_halves": float(r),
                "spearman_rho_halves": float(spearmanr(slopes[0][keep], slopes[1][keep])[0]),
                "spearman_brown_full_length": float(2 * r / (1 + r)) if r > -1 else float("nan"),
            }

        report[dataset] = {
            "frozen_selected": selected,
            "extended_grid": grid.to_dict("records"),
            "best_tau_d_extended_train_only": best_tau_d_extended,
            "contrasts": same_tau,
            "split_half_slope_reliability": reliability,
        }
    out = ROOT / "outputs" / "individual_parameter_test" / "individual_parameter_diagnostics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for dataset, value in report.items():
        print("==", dataset, "| frozen", value["frozen_selected"], "| best extended tau_d (train)", value["best_tau_d_extended_train_only"])
        print("   grid:", [(g["tau_d"], round(g["train_suffix_log_loss"], 5)) for g in value["extended_grid"]])
        for name, c in value["contrasts"].items():
            print(f"   {name:32s} event {c['event_weighted']:+.5f} {np.round(c['event_ci'], 5)}  learner {c['learner_weighted']:+.5f} {np.round(c['learner_ci'], 5)}  n={c['n_events']}")
        for name, r in value["split_half_slope_reliability"].items():
            print("  ", name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
