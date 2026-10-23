"""Build ASSISTments 2012-13 repeat events and learner coverage flags from the raw file.

Main problems only (original == 1). A repeat target is an attempt on a problem
the learner has attempted before. Gaps are computed from start/end times:
same-item gap = target start - previous same-problem end; adjacent gap =
target start - previous event end (any problem).

Outputs (outputs/events/):
  assistments_repeat_events.csv.gz   one row per repeat target
  assistments_learners.csv.gz        one row per learner (coverage flags)
  assistments_build_manifest.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAY = 86_400.0
COLUMNS = ["problem_log_id", "problem_id", "user_id", "start_time", "end_time", "original", "correct"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "raw" / "assistments"
                        / "2012-2013-data-with-predictions-4-final.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "events")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    parts = [chunk.loc[chunk["original"].eq("1")]
             for chunk in pd.read_csv(args.input, usecols=COLUMNS, dtype=str, chunksize=500_000)]
    data = pd.concat(parts, ignore_index=True)
    for column in ["problem_log_id", "problem_id", "user_id"]:
        data[column] = data[column].str.strip()
    data["correct"] = pd.to_numeric(data["correct"], errors="coerce")
    data["start"] = pd.to_datetime(data["start_time"], errors="coerce")
    data["end"] = pd.to_datetime(data["end_time"], errors="coerce")
    valid = (data["user_id"].notna() & data["user_id"].ne("") & data["problem_id"].notna()
             & data["problem_id"].ne("") & data["correct"].isin([0.0, 1.0])
             & data["start"].notna() & data["end"].notna())
    counts = {"main_problem_rows": int(len(data)), "invalid_rows": int((~valid).sum())}
    data = data.loc[valid]
    data = data.sort_values(["user_id", "start", "end", "problem_log_id"], kind="mergesort").reset_index(drop=True)

    data["event_order"] = data.groupby("user_id", sort=False).cumcount()
    data["exposure_index"] = data.groupby(["user_id", "problem_id"], sort=False).cumcount() + 1
    data["first_event"] = data.groupby("user_id", sort=False)["start"].transform("min")
    previous_end = data.groupby("user_id", sort=False)["end"].shift()
    data["adjacent_gap_days"] = (data["start"] - previous_end).dt.total_seconds() / DAY
    same = data.groupby(["user_id", "problem_id"], sort=False)
    data["prior_same_item_start"] = same["start"].shift()
    data["prior_same_item_end"] = same["end"].shift()
    data["prior_same_item_correct"] = same["correct"].shift()
    data["same_item_gap_days"] = (data["start"] - data["prior_same_item_end"]).dt.total_seconds() / DAY

    repeats = data.loc[data["prior_same_item_end"].notna()].copy()
    repeats["gap_status"] = np.where(repeats["same_item_gap_days"].gt(0), "positive", "nonpositive")
    repeats["correct"] = repeats["correct"].astype(int)
    repeats["prior_same_item_correct"] = repeats["prior_same_item_correct"].astype(int)
    out = repeats[["user_id", "problem_id", "problem_log_id", "event_order", "exposure_index", "correct",
                   "prior_same_item_correct", "same_item_gap_days", "adjacent_gap_days", "gap_status"]].copy()
    out.insert(3, "start_time", repeats["start"].dt.strftime("%Y-%m-%d %H:%M:%S.%f"))
    out["end_time"] = repeats["end"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    out["prior_same_item_start"] = repeats["prior_same_item_start"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    out["prior_same_item_end"] = repeats["prior_same_item_end"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")

    # Learner-level coverage flags (first 180 days of each learner).
    within = (repeats["start"] - repeats["first_event"]).dt.total_seconds() / DAY <= 180.0
    positive = repeats["same_item_gap_days"].gt(0) & within
    pc = repeats.loc[positive & repeats["prior_same_item_correct"].eq(1)]
    short = pc.loc[pc["same_item_gap_days"].le(7.0), ["user_id", "problem_id"]].drop_duplicates()
    long_ = pc.loc[pc["same_item_gap_days"].gt(30.0) & pc["same_item_gap_days"].le(180.0),
                   ["user_id", "problem_id"]].drop_duplicates()
    strict_users = set(short.merge(long_, on=["user_id", "problem_id"])["user_id"])
    learners = data.groupby("user_id", sort=False).agg(first_event=("start", "min"), n_valid_events=("start", "size"))
    learners["first_event_s"] = learners.pop("first_event").astype("int64") / 1e9
    learners["has_positive_repeat_h180"] = learners.index.isin(set(repeats.loc[positive, "user_id"])).astype(int)
    learners["strict_matched_h180"] = learners.index.isin(strict_users).astype(int)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "assistments_repeat_events.csv.gz", index=False, compression="gzip")
    learners.reset_index().to_csv(args.output_dir / "assistments_learners.csv.gz", index=False, compression="gzip")
    counts.update({"valid_learners": int(len(learners)), "repeat_rows": int(len(out)),
                   "positive_repeat_rows": int(out["gap_status"].eq("positive").sum())})
    manifest = {"dataset": "assistments", "dataset_end_s": float(data["start"].max().value / 1e9),
                "counts": counts, "elapsed_seconds": round(time.time() - started, 1)}
    (args.output_dir / "assistments_build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
