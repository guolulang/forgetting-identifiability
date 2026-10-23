"""Integrity audit of the Task R pipeline.

Each check writes a PASS/FLAG/FAIL row with the evidence used. Reads only:
the prepared tables, the repeat-event tables, and (for EdNet) a random
sample of raw KT1 learner files plus questions.csv. Locked test files are
opened only to check learner-set disjointness and row counts; their outcomes
are not used.

The audit was specified for ASSISTments and the EdNet legacy cohort. The EdNet
random sample, Duolingo (checks on the prepared tables only; its event table
was built outside this repository), and the row-count reconciliation were
added before submission (docs/analysis_log.md, entry 18).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT
SEED = 20261011
FEATURES = [
    "prior_correct",
    "log1p_exposure_index",
    "prior_learner_accuracy",
    "log1p_prior_learner_count",
    "item_difficulty_prequential",
    "log1p_item_source_count",
    "item_unseen_prequential",
    "adjacent_gap_missing",
    "adj_gap_prior_correct",
    "adj_gap_prior_incorrect",
    "same_gap_prior_correct",
    "same_gap_prior_incorrect",
]
E0_INPUT = {
    "assistments": "outputs/events/assistments_repeat_events.csv.gz",
    "ednet": "outputs/events/ednet_legacy_repeat_events.csv.gz",
    "ednet_pop": "outputs/events/ednet_sample_repeat_events.csv.gz",
}
DATASETS = ["assistments", "ednet", "ednet_pop", "duolingo"]
rows: list[dict] = []


def record(dataset: str, check: str, status: str, evidence: object) -> None:
    rows.append({"dataset": dataset, "check": check, "status": status, "evidence": json.dumps(evidence, default=str)})
    print(f"[{status}] {dataset} | {check} | {evidence}")


def load_prep(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    prep = REPO_ROOT / "outputs" / dataset / "prep"
    dtypes = {"learner_id": str, "item_id": str}
    dev = pd.read_csv(prep / f"{dataset}_task_r_dev_events.csv.gz", dtype=dtypes, low_memory=False)
    test_ids = pd.read_csv(
        prep / f"{dataset}_task_r_test_locked.csv.gz", usecols=["learner_id"], dtype=dtypes
    )
    return dev, test_ids


def check_splits(dataset: str, dev: pd.DataFrame, test_ids: pd.DataFrame) -> None:
    train = set(dev.loc[dev["outer_split"].eq("train"), "learner_id"])
    validation = set(dev.loc[dev["outer_split"].eq("validation"), "learner_id"])
    test = set(test_ids["learner_id"])
    overlap = {
        "train_validation": len(train & validation),
        "train_test": len(train & test),
        "validation_test": len(validation & test),
    }
    record(dataset, "learner split disjoint", "PASS" if not any(overlap.values()) else "FAIL", overlap)


def check_duplicates(dataset: str, dev: pd.DataFrame) -> None:
    duplicated = int(dev.duplicated(["learner_id", "item_id", "target_time_ns"]).sum())
    record(dataset, "duplicate learner-item-time rows", "PASS" if duplicated == 0 else "FLAG", {"rows": duplicated})


def check_gap_consistency(dataset: str) -> None:
    events = pd.read_csv(
        PROJECT_ROOT / E0_INPUT[dataset],
        usecols=["start_time", "prior_same_item_start", "prior_same_item_end", "same_item_gap_days", "gap_status"],
    )
    events = events.loc[events["gap_status"].eq("positive")]
    start = pd.to_datetime(events["start_time"], utc=True, format="ISO8601")
    prior_start = pd.to_datetime(events["prior_same_item_start"], utc=True, format="ISO8601")
    prior_end = pd.to_datetime(events["prior_same_item_end"], utc=True, format="ISO8601")
    recomputed = (start - prior_end).dt.total_seconds() / 86_400.0
    max_error = float(np.abs(recomputed - events["same_item_gap_days"]).max())
    prior_not_before = int((prior_start >= start).sum())
    status = "PASS" if max_error < 1e-6 and prior_not_before == 0 else "FAIL"
    record(
        dataset,
        "same-item gap = target start - prior same-item end; prior strictly earlier",
        status,
        {"rows": int(len(events)), "max_abs_error_days": max_error, "prior_start_not_before_target": prior_not_before},
    )


def check_row_reconciliation(dataset: str, dev: pd.DataFrame, test_ids: pd.DataFrame) -> None:
    """Every event-table target inside the primary definition must reach the modeling tables.

    The expected count is computed without parsing timestamps, so rows lost to a
    parsing failure in prepare_task_r.py would show up here.
    """
    events = pd.read_csv(
        PROJECT_ROOT / E0_INPUT[dataset],
        usecols=["correct", "prior_same_item_correct", "gap_status", "same_item_gap_days"],
    )
    expected = int(
        (
            events["correct"].isin([0, 1])
            & events["prior_same_item_correct"].isin([0, 1])
            & events["gap_status"].eq("positive")
            & events["same_item_gap_days"].gt(0)
            & events["same_item_gap_days"].le(180.0)
        ).sum()
    )
    prepared = int(len(dev) + len(test_ids))
    record(
        dataset,
        "event-table targets with 0 < gap <= 180 days all reach the modeling tables",
        "PASS" if expected == prepared else "FAIL",
        {"event_table_rows": int(len(events)), "expected": expected, "prepared": prepared},
    )


def check_learner_history_ties(dataset: str, dev: pd.DataFrame) -> pd.Series:
    """Recompute prior learner accuracy using only strictly earlier timestamps."""

    frame = dev.sort_values(["learner_id", "target_time_ns", "event_order"], kind="mergesort")
    tied = frame.duplicated(["learner_id", "target_time_ns"], keep=False)
    by_time = (
        frame.groupby(["learner_id", "target_time_ns"], sort=False)["outcome"]
        .agg(["sum", "size"])
        .reset_index()
    )
    grouped = by_time.groupby("learner_id", sort=False)
    by_time["strict_sum"] = grouped["sum"].cumsum() - by_time["sum"]
    by_time["strict_count"] = grouped["size"].cumsum() - by_time["size"]
    frame = frame.merge(by_time[["learner_id", "target_time_ns", "strict_sum", "strict_count"]], how="left")
    strict_accuracy = (frame["strict_sum"] + 2.0 * 0.5) / (frame["strict_count"] + 2.0)
    differs = ~np.isclose(strict_accuracy.to_numpy(), frame["prior_learner_accuracy"].to_numpy())
    evidence = {
        "rows_sharing_learner_timestamp": int(tied.sum()),
        "share_of_rows": round(float(tied.mean()), 4),
        "rows_where_feature_uses_same_timestamp_outcomes": int(differs.sum()),
    }
    record(
        dataset,
        "prior_learner_accuracy excludes outcomes recorded at the same timestamp",
        "PASS" if differs.sum() == 0 else "FLAG",
        evidence,
    )
    return evidence["rows_where_feature_uses_same_timestamp_outcomes"]


def check_difficulty_bruteforce(dataset: str, dev: pd.DataFrame, n_sample: int = 400) -> None:
    rng = np.random.default_rng(SEED)
    train = dev.loc[dev["outer_split"].eq("train"), ["item_id", "target_time_ns", "outcome", "difficulty_fold"]]
    train_by_item = {item: group for item, group in train.groupby("item_id", sort=False)}
    global_times = train["target_time_ns"].to_numpy()
    global_outcomes = train["outcome"].to_numpy(dtype=float)
    global_folds = train["difficulty_fold"].to_numpy()
    sample = dev.iloc[rng.choice(len(dev), size=min(n_sample, len(dev)), replace=False)]
    errors = []
    for _, row in sample.iterrows():
        exclude_fold = row["outer_split"] == "train"
        global_mask = global_times < row["target_time_ns"]
        if exclude_fold:
            global_mask &= global_folds != row["difficulty_fold"]
        prior = global_outcomes[global_mask].mean() if global_mask.any() else 0.5
        group = train_by_item.get(row["item_id"])
        if group is None:
            item_sum, item_count = 0.0, 0
        else:
            mask = group["target_time_ns"].to_numpy() < row["target_time_ns"]
            if exclude_fold:
                mask &= group["difficulty_fold"].to_numpy() != row["difficulty_fold"]
            item_sum = float(group["outcome"].to_numpy()[mask].sum())
            item_count = int(mask.sum())
        expected = 1.0 - (item_sum + 10.0 * prior) / (item_count + 10.0)
        errors.append(abs(expected - row["item_difficulty_prequential"]))
    max_error = float(np.max(errors))
    record(
        dataset,
        "item difficulty = strictly earlier train-only outcomes (fold-excluded for train rows), brute-force sample",
        "PASS" if max_error < 1e-9 else "FAIL",
        {"sampled_rows": len(errors), "max_abs_error": max_error},
    )


def check_univariate_auc(dataset: str, dev: pd.DataFrame) -> None:
    evaluation = dev.loc[
        dev["outer_split"].eq("validation") & dev["phase"].eq("suffix") & dev["prospectively_evaluable"].astype(bool)
    ]
    aucs = {}
    for feature in FEATURES:
        values = evaluation[feature].fillna(evaluation[feature].median())
        auc = roc_auc_score(evaluation["outcome"], values)
        aucs[feature] = round(float(max(auc, 1 - auc)), 4)
    worst = max(aucs.values())
    record(
        dataset,
        "no single feature is near-deterministic for the label (max univariate AUC < 0.90)",
        "PASS" if worst < 0.90 else "FAIL",
        aucs,
    )


def check_ednet_labels_against_raw(dataset: str, dev: pd.DataFrame, n_learners: int = 300) -> None:
    questions = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ednet" / "contents" / "questions.csv")
    answer_key = dict(zip(questions["question_id"], questions["correct_answer"]))
    rng = np.random.default_rng(SEED)
    learners = rng.choice(sorted(dev["learner_id"].unique()), size=n_learners, replace=False)
    events = pd.read_csv(
        PROJECT_ROOT / E0_INPUT[dataset],
        usecols=["user_id", "problem_id", "start_time", "end_time", "correct"],
        dtype={"user_id": str},
    )
    events = events.loc[events["user_id"].isin(set(learners))]
    checked = mismatched_label = missing_in_raw = mismatched_end = 0
    for learner in learners:
        # The legacy cohort uses the numeric part of the file name; the random sample uses the file name.
        file_name = learner if learner.startswith("u") else f"u{learner}"
        raw_path = PROJECT_ROOT / "data" / "raw" / "ednet" / "KT1" / f"{file_name}.csv"
        raw = pd.read_csv(raw_path)
        raw["start_time"] = pd.to_datetime(raw["timestamp"], unit="ms", utc=True)
        raw["end_time"] = pd.to_datetime(raw["timestamp"] + raw["elapsed_time"], unit="ms", utc=True)
        raw["raw_correct"] = (raw["user_answer"] == raw["question_id"].map(answer_key)).astype(int)
        ours = events.loc[events["user_id"].eq(learner)].copy()
        ours["start_time"] = pd.to_datetime(ours["start_time"], utc=True, format="ISO8601")
        ours["end_time"] = pd.to_datetime(ours["end_time"], utc=True, format="ISO8601")
        merged = ours.merge(
            raw[["question_id", "start_time", "end_time", "raw_correct"]].drop_duplicates(["question_id", "start_time"]),
            left_on=["problem_id", "start_time"],
            right_on=["question_id", "start_time"],
            how="left",
            suffixes=("", "_raw"),
        )
        checked += len(merged)
        missing_in_raw += int(merged["raw_correct"].isna().sum())
        present = merged.dropna(subset=["raw_correct"])
        mismatched_label += int((present["raw_correct"].astype(int) != present["correct"].astype(int)).sum())
        mismatched_end += int((present["end_time_raw"] != present["end_time"]).sum())
    status = "PASS" if missing_in_raw == 0 and mismatched_label == 0 and mismatched_end == 0 else "FAIL"
    record(
        dataset,
        "repeat-event labels and timestamps match raw KT1 + official answer key (random learner sample)",
        status,
        {
            "learners": int(n_learners),
            "events_checked": int(checked),
            "missing_in_raw": missing_in_raw,
            "label_mismatch": mismatched_label,
            "end_time_mismatch": mismatched_end,
        },
    )


def main() -> None:
    datasets = DATASETS
    if "--datasets" in sys.argv:
        datasets = [a for a in sys.argv[sys.argv.index("--datasets") + 1:] if not a.startswith("--")]
    for dataset in datasets:
        dev, test_ids = load_prep(dataset)
        check_splits(dataset, dev, test_ids)
        check_duplicates(dataset, dev)
        if dataset in E0_INPUT:
            check_row_reconciliation(dataset, dev, test_ids)
            check_gap_consistency(dataset)
        check_learner_history_ties(dataset, dev)
        check_difficulty_bruteforce(dataset, dev)
        check_univariate_auc(dataset, dev)
        if dataset.startswith("ednet"):
            check_ednet_labels_against_raw(dataset, dev)
        del dev, test_ids
    out = REPO_ROOT / "outputs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "task_r_integrity_audit.csv", index=False)


if __name__ == "__main__":
    main()
