"""Exploratory: where along the same-item gap does the R3-R1 gain come from?

Reads validation-suffix predictions and the development table; no refitting.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BINS = [0, 1 / 24, 1, 7, 30, 90, 180]
LABELS = ["<1h", "1h-1d", "1-7d", "7-30d", "30-90d", "90-180d"]


def main() -> None:
    rows = []
    for dataset in ["assistments", "ednet"]:
        dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                          dtype={"learner_id": str, "item_id": str}, low_memory=False)
        evaluation = dev.loc[dev["outer_split"].eq("validation") & dev["phase"].eq("suffix")
                             & dev["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
        predictions = pd.read_csv(ROOT / "outputs" / dataset / "fit" / f"{dataset}_validation_suffix_predictions.csv.gz",
                                  dtype={"learner_id": str})
        if not (evaluation["learner_id"].to_numpy() == predictions["learner_id"].to_numpy()).all():
            raise AssertionError("Prediction rows are not aligned with evaluation rows.")
        y = evaluation["outcome"].to_numpy(float)
        loss = lambda p: -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
        evaluation["gain"] = loss(predictions["R1"].to_numpy()) - loss(predictions["R3"].to_numpy())
        evaluation["gap_bin"] = pd.cut(evaluation["same_item_gap_days"], BINS, labels=LABELS)
        total = evaluation["gain"].sum()
        summary = (evaluation.groupby(["prior_correct", "gap_bin"], observed=True)
                   .agg(n=("gain", "size"), accuracy=("outcome", "mean"), mean_gain=("gain", "mean"),
                        gain_sum=("gain", "sum")).reset_index())
        summary["share_of_total_gain"] = summary["gain_sum"] / total
        summary.insert(0, "dataset", dataset)
        rows.append(summary)
    result = pd.concat(rows)
    out = ROOT / "outputs" / "audit" / "gain_by_same_item_gap.csv"
    result.to_csv(out, index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
