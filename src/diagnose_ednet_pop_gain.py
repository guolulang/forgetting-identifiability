"""Exploratory: where does the ednet_pop retention-scale gain come from?

Breaks the >=1 day R1-minus-R3 log-loss gain down by learner opportunity
quartile, item concentration, gap bin and prior correctness. No refitting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = "ednet_pop"


def main() -> None:
    dev = pd.read_csv(ROOT / "outputs" / DATASET / "prep" / f"{DATASET}_task_r_dev_events.csv.gz",
                      dtype={"learner_id": str, "item_id": str}, low_memory=False)
    data = dev.loc[dev["same_item_gap_days"].ge(1.0)]
    evaluation = data.loc[data["outer_split"].eq("validation") & data["phase"].eq("suffix")
                          & data["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
    predictions = pd.read_csv(ROOT / "outputs" / DATASET / "fit_min_gap_1d" / f"{DATASET}_validation_suffix_predictions.csv.gz",
                              dtype={"learner_id": str})
    if not (predictions["learner_id"].to_numpy() == evaluation["learner_id"].to_numpy()).all():
        raise AssertionError("Predictions are not row-aligned.")
    y = evaluation["outcome"].to_numpy(float)
    loss = lambda p: -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    evaluation["gain"] = loss(predictions["R1"].to_numpy()) - loss(predictions["R3"].to_numpy())
    evaluation["R1"] = predictions["R1"].to_numpy()
    evaluation["R3"] = predictions["R3"].to_numpy()

    quartiles = pd.read_csv(ROOT / "outputs" / "opportunity_gradient_v2_ednet_pop" / "gain_by_learner_quartile.csv")
    validation = dev.loc[dev["outer_split"].eq("validation")]
    first_suffix = validation.loc[validation["phase"].eq("suffix")].groupby("learner_id")["target_time_ns"].min()
    long_rows = validation.loc[validation["same_item_gap_days"].ge(1.0)].copy()
    long_rows["first_suffix"] = long_rows["learner_id"].map(first_suffix)
    covariate = long_rows.loc[long_rows["target_time_ns"].lt(long_rows["first_suffix"])].groupby("learner_id").size()
    evaluation["prefix_long"] = evaluation["learner_id"].map(covariate).fillna(0)
    evaluation["quartile"] = pd.cut(evaluation["prefix_long"], [-1, 4, 8, 29, np.inf], labels=["Q1", "Q2", "Q3", "Q4"],
                                    right=False)
    # Edges match v2: [0,4), [4,8), [8,29), [29,inf) using learner-rank ties approximately.

    out = ROOT / "outputs" / "audit"
    lines = []
    for quartile, part in evaluation.groupby("quartile", observed=True):
        items = part.groupby("item_id").agg(n=("gain", "size"), gain=("gain", "sum"), accuracy=("outcome", "mean"))
        items = items.sort_values("gain", ascending=False)
        top20_share = items["gain"].head(20).sum() / part["gain"].sum() if part["gain"].sum() else np.nan
        lines.append({
            "quartile": quartile, "n_events": len(part), "n_learners": part["learner_id"].nunique(),
            "n_items": part["item_id"].nunique(), "mean_gain": part["gain"].mean(),
            "top20_item_gain_share": top20_share,
            "top5_items": ";".join(f"{i}:{int(r.n)}:{r.accuracy:.2f}" for i, r in items.head(5).iterrows()),
            "median_gap_days": part["same_item_gap_days"].median(),
            "share_prior_correct": part["prior_correct"].mean(),
            "accuracy": part["outcome"].mean(), "mean_R1": part["R1"].mean(), "mean_R3": part["R3"].mean(),
            "median_exposure_index": part["exposure_index"].median(),
        })
    summary = pd.DataFrame(lines)
    summary.to_csv(out / "ednet_pop_gain_by_quartile_diagnostics.csv", index=False)
    print(summary.round(4).to_string(index=False))

    bins = pd.cut(evaluation["same_item_gap_days"], [1, 7, 30, 90, 180.0001], right=False)
    by_gap = (evaluation.groupby(["quartile", "prior_correct", bins], observed=True)
              .agg(n=("gain", "size"), accuracy=("outcome", "mean"), R1=("R1", "mean"), R3=("R3", "mean"),
                   mean_gain=("gain", "mean")).reset_index())
    by_gap.to_csv(out / "ednet_pop_gain_by_quartile_gap_prior.csv", index=False)
    print(by_gap.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
