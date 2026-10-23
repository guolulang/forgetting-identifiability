"""Build the Task R development table for one dataset.

Reads a repeat-event table (src/build_*_events.py) and writes all products
under outputs/<dataset>/prep. Shared helpers are imported
from src/common.py; its hash is recorded in the manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

REQUIRED_COLUMNS = {
    "user_id",
    "problem_id",
    "start_time",
    "event_order",
    "correct",
    "prior_same_item_correct",
    "same_item_gap_days",
    "adjacent_gap_days",
    "exposure_index",
    "gap_status",
}
KEEP_COLUMNS = [
    "learner_id",
    "item_id",
    "target_time_ns",
    "event_order",
    "outer_split",
    "difficulty_fold",
    "phase",
    "prospectively_evaluable",
    "repeat_order",
    "n_learner_repeats",
    "outcome",
    "prior_correct",
    "exposure_index",
    "same_item_gap_days",
    "adjacent_gap_days",
    "adjacent_gap_missing",
    "log1p_exposure_index",
    "log1p_prior_learner_count",
    "prior_learner_accuracy",
    "item_difficulty_prequential",
    "log1p_item_source_count",
    "item_unseen_prequential",
    "adj_gap_prior_correct",
    "adj_gap_prior_incorrect",
    "same_gap_prior_correct",
    "same_gap_prior_incorrect",
]


def add_strict_learner_history(
    data: pd.DataFrame, prior_mean: float, prior_weight: float
) -> pd.DataFrame:
    """Learner history from outcomes at strictly earlier timestamps only.

    Replaces common.add_prequential_learner_history, which counts outcomes that
    share the target's timestamp (EdNet bundle questions) as "prior" history.
    """

    result = data.sort_values(
        ["learner_id", "target_time_ns", "event_order"], kind="mergesort"
    ).copy()
    by_time = (
        result.groupby(["learner_id", "target_time_ns"], sort=False)["outcome"]
        .agg(time_sum="sum", time_count="size")
        .reset_index()
    )
    grouped = by_time.groupby("learner_id", sort=False)
    by_time["strict_sum"] = grouped["time_sum"].cumsum() - by_time["time_sum"]
    by_time["prior_learner_count"] = (
        grouped["time_count"].cumsum() - by_time["time_count"]
    ).astype("int32")
    result = result.merge(
        by_time[["learner_id", "target_time_ns", "strict_sum", "prior_learner_count"]],
        on=["learner_id", "target_time_ns"],
        how="left",
        validate="many_to_one",
    )
    result["prior_learner_accuracy"] = (
        result["strict_sum"] + prior_weight * prior_mean
    ) / (result["prior_learner_count"] + prior_weight)
    return result.drop(columns="strict_sum")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["assistments", "ednet", "ednet_pop", "duolingo"], required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "analysis.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset_config = config["datasets"][args.dataset]
    data_config = config["data"]
    seed = int(config["experiment"]["seed"])
    namespace = dataset_config["namespace"]
    input_path = PROJECT_ROOT / dataset_config["input"]
    output_dir = REPO_ROOT / "outputs" / args.dataset / "prep"
    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path, low_memory=False)
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise KeyError(f"Repeat-event table is missing columns: {sorted(missing)}")

    counts: dict[str, int] = {"input_rows": int(len(data))}
    data["start_time"] = pd.to_datetime(data["start_time"], errors="coerce", utc=True, format="ISO8601")
    data["target_time_ns"] = data["start_time"].astype("int64")
    valid = (
        data["start_time"].notna()
        & data["correct"].isin([0, 1])
        & data["prior_same_item_correct"].isin([0, 1])
        & data["gap_status"].eq("positive")
        & data["same_item_gap_days"].gt(0)
        & data["same_item_gap_days"].le(float(data_config["primary_gap_window_days"]))
    )
    counts["excluded_outside_primary_definition"] = int((~valid).sum())
    data = data.loc[valid].copy()
    counts["primary_rows"] = int(len(data))

    data.rename(
        columns={
            "user_id": "learner_id",
            "problem_id": "item_id",
            "correct": "outcome",
            "prior_same_item_correct": "prior_correct",
        },
        inplace=True,
    )
    data["learner_id"] = data["learner_id"].astype("string")
    data["item_id"] = data["item_id"].astype("string")
    data["outcome"] = data["outcome"].astype(int)
    data["prior_correct"] = data["prior_correct"].astype(int)
    data["outer_split"] = common.assign_outer_split(
        data["learner_id"],
        seed=seed,
        train_fraction=float(data_config["train_fraction"]),
        validation_fraction=float(data_config["validation_fraction"]),
        namespace=namespace,
    )
    data["difficulty_fold"] = common.assign_crossfit_fold(
        data["learner_id"],
        seed=seed,
        n_folds=int(data_config["difficulty_folds"]),
        namespace=namespace,
    )
    data = common.assign_prefix_suffix(
        data,
        learner_column="learner_id",
        time_columns=["target_time_ns", "event_order"],
        prefix_fraction=float(data_config["prefix_fraction"]),
    )
    data = add_strict_learner_history(
        data,
        prior_mean=float(data_config["learner_history_prior_mean"]),
        prior_weight=float(data_config["learner_history_prior_weight"]),
    )
    data = common.add_prequential_item_difficulty(
        data,
        item_column="item_id",
        outcome_column="outcome",
        time_column="target_time_ns",
        split_column="outer_split",
        fold_column="difficulty_fold",
        n_folds=int(data_config["difficulty_folds"]),
        prior_mean=float(data_config["difficulty_prior_mean"]),
        prior_weight=float(data_config["difficulty_prior_weight"]),
    )

    data["adjacent_gap_missing"] = (
        data["adjacent_gap_days"].isna() | data["adjacent_gap_days"].le(0)
    ).astype("int8")
    log1p_adjacent = np.log1p(
        data["adjacent_gap_days"].where(data["adjacent_gap_days"].gt(0), 0.0)
    )
    log1p_same = np.log1p(data["same_item_gap_days"])
    data["log1p_exposure_index"] = np.log1p(data["exposure_index"])
    data["log1p_prior_learner_count"] = np.log1p(data["prior_learner_count"])
    data["log1p_item_source_count"] = np.log1p(data["item_difficulty_source_count"])
    data["adj_gap_prior_correct"] = log1p_adjacent * data["prior_correct"]
    data["adj_gap_prior_incorrect"] = log1p_adjacent * (1 - data["prior_correct"])
    data["same_gap_prior_correct"] = log1p_same * data["prior_correct"]
    data["same_gap_prior_incorrect"] = log1p_same * (1 - data["prior_correct"])

    data = data[KEEP_COLUMNS].sort_values(
        ["learner_id", "target_time_ns", "event_order"], kind="mergesort"
    )
    split_per_learner = data.groupby("learner_id")["outer_split"].nunique()
    if split_per_learner.gt(1).any():
        raise AssertionError("A learner appears in more than one outer split.")

    dev_path = output_dir / f"{args.dataset}_task_r_dev_events.csv.gz"
    locked_path = output_dir / f"{args.dataset}_task_r_test_locked.csv.gz"
    summary_path = output_dir / f"{args.dataset}_task_r_split_summary.csv"
    manifest_path = output_dir / f"{args.dataset}_task_r_prep_manifest.json"
    data.loc[~data["outer_split"].eq("test")].to_csv(dev_path, index=False, compression="gzip")
    data.loc[data["outer_split"].eq("test")].to_csv(locked_path, index=False, compression="gzip")

    summary = (
        data.groupby(["outer_split", "phase"], observed=True)
        .agg(
            n_events=("outcome", "size"),
            n_learners=("learner_id", "nunique"),
            outcome_rate=("outcome", "mean"),
            unseen_item_rate=("item_unseen_prequential", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(summary_path, index=False)

    counts.update(
        {
            "output_rows": int(len(data)),
            "output_learners": int(data["learner_id"].nunique()),
            "learner_split_overlap": 0,
        }
    )
    common_path = PROJECT_ROOT / "src" / "common.py"
    manifest = {
        "status": "development_test_labels_not_scored",
        "dataset": args.dataset,
        "population_note": dataset_config["population_note"],
        "input": {
            "path": str(input_path),
            "sha256": common.sha256_file(input_path),
            "bytes": input_path.stat().st_size,
        },
        "shared_code": {"path": str(common_path), "sha256": common.sha256_file(common_path)},
        "script_sha256": common.sha256_file(Path(__file__)),
        "config_sha256": common.sha256_file(args.config),
        "counts": counts,
        "summary": summary.to_dict("records"),
        "output_hashes": {
            path.name: common.sha256_file(path) for path in [dev_path, locked_path, summary_path]
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"counts": counts, "summary": summary.to_dict("records")}, indent=2, default=str))


if __name__ == "__main__":
    main()
