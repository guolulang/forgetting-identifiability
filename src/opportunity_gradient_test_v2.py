"""Learner-level opportunity-gradient test (v2; see config for why v1 was revised).

Covariate: retention-scale same-item repeats before the learner's first suffix
event, computed without outcomes. Outcome: the learner's mean R1-minus-R3 log
loss on retention-scale validation suffix events.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402


def learner_table(dataset: str) -> pd.DataFrame:
    dev = pd.read_csv(
        ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
        dtype={"learner_id": str, "item_id": str},
        low_memory=False,
    )
    data = dev.loc[dev["same_item_gap_days"].ge(1.0)]
    evaluation = data.loc[
        data["outer_split"].eq("validation") & data["phase"].eq("suffix") & data["prospectively_evaluable"].astype(bool)
    ].reset_index(drop=True)
    predictions = pd.read_csv(
        ROOT / "outputs" / dataset / "fit_min_gap_1d" / f"{dataset}_validation_suffix_predictions.csv.gz",
        dtype={"learner_id": str},
    )
    aligned = (
        len(predictions) == len(evaluation)
        and (predictions["learner_id"].to_numpy() == evaluation["learner_id"].to_numpy()).all()
        and (predictions["outcome"].to_numpy() == evaluation["outcome"].to_numpy()).all()
    )
    if not aligned:
        raise AssertionError(f"{dataset}: predictions are not row-aligned with evaluation events.")

    outcome = evaluation["outcome"].to_numpy(float)

    def loss(probability: np.ndarray) -> np.ndarray:
        probability = np.clip(probability, 1e-12, 1 - 1e-12)
        return -(outcome * np.log(probability) + (1 - outcome) * np.log(1 - probability))

    evaluation["gain"] = loss(predictions["R1"].to_numpy()) - loss(predictions["R3"].to_numpy())

    validation = dev.loc[dev["outer_split"].eq("validation")]
    first_suffix = (
        validation.loc[validation["phase"].eq("suffix")].groupby("learner_id")["target_time_ns"].min().rename("first_suffix")
    )
    long_before = validation.loc[validation["same_item_gap_days"].ge(1.0)].merge(
        first_suffix, left_on="learner_id", right_index=True
    )
    covariate = (
        long_before.loc[long_before["target_time_ns"].lt(long_before["first_suffix"])]
        .groupby("learner_id")
        .size()
        .rename("prefix_long_repeats")
    )
    learners = evaluation.groupby("learner_id").agg(
        learner_gain=("gain", "mean"), gain_sum=("gain", "sum"), n_events=("gain", "size")
    )
    learners = learners.join(covariate, how="left").fillna({"prefix_long_repeats": 0})
    return learners.reset_index()


def quartile_bins(values: pd.Series) -> tuple[np.ndarray, list[float]]:
    edges = np.quantile(values, [0.25, 0.5, 0.75]).tolist()
    ranks = values.rank(method="first")
    bins = np.minimum((ranks - 1) * 4 // len(values), 3).astype(int).to_numpy()
    return bins, edges


def slope(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - x.mean()
    return float((x_centered * (y - y.mean())).sum() / (x_centered**2).sum())


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["assistments", "ednet"])
    args = parser.parse_args()
    config_path = ROOT / "configs" / "analysis.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(config["experiment"]["seed"])
    draws = int(config["evaluation"]["bootstrap_draws"])
    rows, decisions = [], {}
    for dataset in args.datasets:
        learners = learner_table(dataset)
        learners["bin"], edges = quartile_bins(learners["prefix_long_repeats"])
        x = np.log1p(learners["prefix_long_repeats"].to_numpy(float))
        y = learners["learner_gain"].to_numpy()
        bins = learners["bin"].to_numpy()
        gain_sum = learners["gain_sum"].to_numpy()
        n_events = learners["n_events"].to_numpy()

        rng = np.random.default_rng(seed)
        slope_draws = np.empty(draws)
        bin_draws = np.empty((draws, 4))
        for draw in range(draws):
            pick = rng.integers(0, len(learners), len(learners))
            slope_draws[draw] = slope(x[pick], y[pick])
            for b in range(4):
                selected = pick[bins[pick] == b]
                bin_draws[draw, b] = y[selected].mean() if len(selected) else np.nan

        for b in range(4):
            part = learners.loc[learners["bin"].eq(b)]
            rows.append(
                {
                    "dataset": dataset,
                    "learner_quartile": f"Q{b + 1}",
                    "n_learners": int(len(part)),
                    "prefix_long_repeats_range": f"{int(part['prefix_long_repeats'].min())}-{int(part['prefix_long_repeats'].max())}",
                    "learner_weighted_gain": float(part["learner_gain"].mean()),
                    "ci_low": float(np.nanquantile(bin_draws[:, b], 0.025)),
                    "ci_high": float(np.nanquantile(bin_draws[:, b], 0.975)),
                    "event_weighted_gain": float(part["gain_sum"].sum() / part["n_events"].sum()),
                    "n_events": int(part["n_events"].sum()),
                }
            )
        slope_ok = bool(np.quantile(slope_draws, 0.025) > 0)
        top_ok = bool(np.nanquantile(bin_draws[:, 3], 0.025) > 0)
        decisions[dataset] = {
            "n_learners": int(len(learners)),
            "covariate_quartile_edges": edges,
            "slope_per_log1p_repeat": slope(x, y),
            "slope_ci": [float(np.quantile(slope_draws, 0.025)), float(np.quantile(slope_draws, 0.975))],
            "slope_condition": slope_ok,
            "top_quartile_condition": top_ok,
            "classification": {2: "supported", 1: "partial", 0: "not_supported"}[slope_ok + top_ok],
            "check_event_weighted_total": float(gain_sum.sum() / n_events.sum()),
        }

    default_set = args.datasets == ["assistments", "ednet"]
    out_dir = ROOT / "outputs" / ("opportunity_gradient_v2" if default_set else "opportunity_gradient_v2_" + "_".join(args.datasets))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "gain_by_learner_quartile.csv", index=False)
    result = {
        "decisions": decisions,
        "config_sha256": common.sha256_file(config_path),
        "script_sha256": common.sha256_file(Path(__file__)),
    }
    (out_dir / "opportunity_gradient_v2_decision.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False))
    print(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    main()
