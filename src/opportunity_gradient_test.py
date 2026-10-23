"""Frozen test: does the retention-scale R3-R1 gain grow with prior opportunities?

Covariate is computed from strictly earlier timestamps and never uses outcomes.
Bin edges and decision rules are read from the frozen config.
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


def add_prior_long_repeats(dev: pd.DataFrame) -> pd.DataFrame:
    frame = dev.sort_values(["learner_id", "target_time_ns", "event_order"], kind="mergesort").copy()
    frame["is_long"] = frame["same_item_gap_days"].ge(1).astype(int)
    per_time = (
        frame.groupby(["learner_id", "target_time_ns"], sort=False)["is_long"].sum().rename("n").reset_index()
    )
    per_time["prior_long_repeats"] = per_time.groupby("learner_id", sort=False)["n"].cumsum() - per_time["n"]
    return frame.merge(
        per_time[["learner_id", "target_time_ns", "prior_long_repeats"]], how="left", validate="many_to_one"
    )


def bootstrap_bin_means(frame: pd.DataFrame, n_bins: int, draws: int, seed: int) -> np.ndarray:
    """Draws x bins matrix of event-weighted mean gain, resampling learners."""

    learners = frame["learner_id"].unique()
    position = pd.Series(np.arange(len(learners)), index=learners)
    rows = position.loc[frame["learner_id"]].to_numpy()
    bins = frame["bin"].to_numpy()
    sums = np.zeros((len(learners), n_bins))
    counts = np.zeros((len(learners), n_bins))
    np.add.at(sums, (rows, bins), frame["gain"].to_numpy())
    np.add.at(counts, (rows, bins), 1)
    rng = np.random.default_rng(seed)
    out = np.empty((draws, n_bins))
    for draw in range(draws):
        pick = rng.integers(0, len(learners), len(learners))
        out[draw] = sums[pick].sum(0) / np.maximum(counts[pick].sum(0), 1)
    return out


def evaluation_rows(dataset: str) -> pd.DataFrame:
    """Reproduce the evaluation rows of fit_evaluate_task_r.py --min-gap-days 1, in order."""

    dev = pd.read_csv(
        ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
        dtype={"learner_id": str, "item_id": str},
        low_memory=False,
    )
    order = dev[["learner_id", "target_time_ns", "event_order"]].copy()
    dev = add_prior_long_repeats(dev)
    dev = order.merge(dev, how="left", validate="one_to_one")
    data = dev.loc[dev["same_item_gap_days"].ge(1.0)]
    return data.loc[
        data["outer_split"].eq("validation") & data["phase"].eq("suffix") & data["prospectively_evaluable"].astype(bool)
    ].reset_index(drop=True)


def main() -> None:
    config_path = ROOT / "configs" / "analysis.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    test = config["opportunity_gradient_test"]
    seed = int(config["experiment"]["seed"])
    draws = int(config["evaluation"]["bootstrap_draws"])
    summary_rows, decisions = [], {}
    for dataset, edges in test["bin_edges"].items():
        evaluation = evaluation_rows(dataset)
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
        evaluation["bin"] = np.searchsorted(
            np.asarray(edges[1:]), evaluation["prior_long_repeats"].to_numpy(), side="right"
        )
        samples = bootstrap_bin_means(evaluation, len(edges), draws, seed)
        for b in range(len(edges)):
            part = evaluation.loc[evaluation["bin"].eq(b)]
            upper = f" and < {edges[b + 1]}" if b + 1 < len(edges) else ""
            summary_rows.append(
                {
                    "dataset": dataset,
                    "bin": f"Q{b + 1}",
                    "prior_long_repeats": f">= {edges[b]}{upper}",
                    "n_events": int(len(part)),
                    "n_learners": int(part["learner_id"].nunique()),
                    "mean_gain": float(part["gain"].mean()),
                    "ci_low": float(np.quantile(samples[:, b], 0.025)),
                    "ci_high": float(np.quantile(samples[:, b], 0.975)),
                    "learner_weighted_gain": float(part.groupby("learner_id")["gain"].mean().mean()),
                }
            )
        top_minus_bottom = samples[:, -1] - samples[:, 0]
        gradient_ok = bool(np.quantile(top_minus_bottom, 0.025) > 0)
        top_ok = bool(np.quantile(samples[:, -1], 0.025) > 0)
        decisions[dataset] = {
            "q4_minus_q1": float(
                evaluation.loc[evaluation["bin"].eq(len(edges) - 1), "gain"].mean()
                - evaluation.loc[evaluation["bin"].eq(0), "gain"].mean()
            ),
            "q4_minus_q1_ci": [
                float(np.quantile(top_minus_bottom, 0.025)),
                float(np.quantile(top_minus_bottom, 0.975)),
            ],
            "gradient_condition": gradient_ok,
            "q4_condition": top_ok,
            "classification": {2: "supported", 1: "partial", 0: "not_supported"}[gradient_ok + top_ok],
        }

    supported = [name for name, value in decisions.items() if value["classification"] == "supported"]
    if supported:
        overall = "proceed_to_wp3"
    elif all(value["classification"] == "not_supported" for value in decisions.values()):
        overall = "stop_individual_parameter_route"
    else:
        overall = "intermediate_not_covered_by_rule"

    out_dir = ROOT / "outputs" / "opportunity_gradient"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "gain_by_opportunity_quartile.csv", index=False)
    result = {
        "decisions": decisions,
        "overall": overall,
        "supported_datasets": supported,
        "config_sha256": common.sha256_file(config_path),
        "script_sha256": common.sha256_file(Path(__file__)),
    }
    (out_dir / "opportunity_gradient_decision.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
