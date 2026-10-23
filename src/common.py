"""Shared utilities: learner splits, prefix/suffix assignment, strictly prequential features, and bootstrap helpers."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SPLIT_NAMES = ("train", "validation", "test")


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stable_unit_interval(value: str, seed: int, namespace: str) -> float:
    payload = f"{namespace}:{seed}:{value}".encode("utf-8")
    raw = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(raw, "big") / float(2**64)


def assign_outer_split(
    learner_ids: pd.Series,
    seed: int,
    train_fraction: float,
    validation_fraction: float,
    namespace: str,
) -> pd.Series:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    if not 0 < validation_fraction < 1 - train_fraction:
        raise ValueError("validation_fraction leaves no room for test")

    train_boundary = train_fraction
    validation_boundary = train_fraction + validation_fraction

    def split_one(value: object) -> str:
        score = stable_unit_interval(str(value), seed, f"{namespace}:outer")
        if score < train_boundary:
            return "train"
        if score < validation_boundary:
            return "validation"
        return "test"

    return learner_ids.map(split_one).astype("string")


def assign_crossfit_fold(
    learner_ids: pd.Series,
    seed: int,
    n_folds: int,
    namespace: str,
) -> pd.Series:
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")

    def fold_one(value: object) -> int:
        score = stable_unit_interval(str(value), seed, f"{namespace}:difficulty")
        return min(int(score * n_folds), n_folds - 1)

    return learner_ids.map(fold_one).astype("int8")


def assign_prefix_suffix(
    data: pd.DataFrame,
    learner_column: str,
    time_columns: Iterable[str],
    prefix_fraction: float,
) -> pd.DataFrame:
    if not 0 < prefix_fraction < 1:
        raise ValueError("prefix_fraction must be in (0, 1)")

    result = data.sort_values(
        [learner_column, *time_columns], kind="mergesort"
    ).copy()
    grouped = result.groupby(learner_column, sort=False)
    result["repeat_order"] = grouped.cumcount() + 1
    result["n_learner_repeats"] = grouped[learner_column].transform("size")
    cutoff = np.ceil(result["n_learner_repeats"] * prefix_fraction).astype(int)
    cutoff = np.minimum(cutoff, result["n_learner_repeats"] - 1)
    cutoff = np.maximum(cutoff, 1)
    result["prefix_count"] = cutoff
    result["prospectively_evaluable"] = result["n_learner_repeats"].ge(2)
    result["phase"] = np.where(
        result["prospectively_evaluable"]
        & result["repeat_order"].gt(result["prefix_count"]),
        "suffix",
        "prefix",
    )
    return result


def add_prequential_learner_history(
    data: pd.DataFrame,
    learner_column: str,
    outcome_column: str,
    time_columns: Iterable[str],
    prior_mean: float = 0.5,
    prior_weight: float = 2.0,
) -> pd.DataFrame:
    result = data.sort_values(
        [learner_column, *time_columns], kind="mergesort"
    ).copy()
    grouped = result.groupby(learner_column, sort=False)[outcome_column]
    result["prior_learner_count"] = grouped.cumcount().astype("int32")
    cumulative = grouped.cumsum() - result[outcome_column]
    result["prior_learner_accuracy"] = (
        cumulative + prior_weight * prior_mean
    ) / (result["prior_learner_count"] + prior_weight)
    return result


def add_prequential_item_difficulty(
    data: pd.DataFrame,
    item_column: str,
    outcome_column: str,
    time_column: str,
    split_column: str,
    fold_column: str,
    n_folds: int,
    prior_mean: float = 0.5,
    prior_weight: float = 10.0,
) -> pd.DataFrame:
    """Add strictly-past, train-only, learner-cross-fitted item difficulty.

    Rows sharing an identical timestamp are evaluated before any outcome at that
    timestamp updates the running state. Training rows exclude all outcomes from
    their learner fold. Validation and test rows use all strictly earlier training
    outcomes. Only repeat-target outcomes are used, which is recorded in manifests.
    """

    required = {
        item_column,
        outcome_column,
        time_column,
        split_column,
        fold_column,
    }
    missing = required.difference(data.columns)
    if missing:
        raise KeyError(f"Missing columns for difficulty calculation: {sorted(missing)}")

    result = data.sort_values([time_column, item_column], kind="mergesort").copy()
    n_rows = len(result)
    difficulty = np.empty(n_rows, dtype=np.float64)
    source_count = np.empty(n_rows, dtype=np.int64)
    unseen = np.empty(n_rows, dtype=np.int8)

    item_state: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    global_sum = np.zeros(n_folds, dtype=np.float64)
    global_count = np.zeros(n_folds, dtype=np.int64)

    item_values = result[item_column].astype(str).to_numpy()
    outcomes = result[outcome_column].to_numpy(dtype=np.float64)
    times = result[time_column].to_numpy()
    splits = result[split_column].astype(str).to_numpy()
    folds = result[fold_column].to_numpy(dtype=np.int64)

    position = 0
    while position < n_rows:
        end = position + 1
        while end < n_rows and times[end] == times[position]:
            end += 1

        total_global_sum = float(global_sum.sum())
        total_global_count = int(global_count.sum())
        for row_index in range(position, end):
            item = item_values[row_index]
            sums, counts = item_state.get(
                item,
                (
                    np.zeros(n_folds, dtype=np.float64),
                    np.zeros(n_folds, dtype=np.int64),
                ),
            )
            available_sum = float(sums.sum())
            available_count = int(counts.sum())
            available_global_sum = total_global_sum
            available_global_count = total_global_count
            if splits[row_index] == "train":
                fold = folds[row_index]
                available_sum -= float(sums[fold])
                available_count -= int(counts[fold])
                available_global_sum -= float(global_sum[fold])
                available_global_count -= int(global_count[fold])

            dynamic_prior = (
                available_global_sum / available_global_count
                if available_global_count > 0
                else prior_mean
            )
            denominator = available_count + prior_weight
            estimated_accuracy = (
                (available_sum + prior_weight * dynamic_prior) / denominator
                if denominator > 0
                else dynamic_prior
            )
            difficulty[row_index] = 1.0 - estimated_accuracy
            source_count[row_index] = available_count
            unseen[row_index] = int(available_count == 0)

        for row_index in range(position, end):
            if splits[row_index] != "train":
                continue
            item = item_values[row_index]
            fold = folds[row_index]
            if item not in item_state:
                item_state[item] = (
                    np.zeros(n_folds, dtype=np.float64),
                    np.zeros(n_folds, dtype=np.int64),
                )
            sums, counts = item_state[item]
            sums[fold] += outcomes[row_index]
            counts[fold] += 1
            global_sum[fold] += outcomes[row_index]
            global_count[fold] += 1

        position = end

    result["item_difficulty_prequential"] = difficulty
    result["item_difficulty_source_count"] = source_count
    result["item_unseen_prequential"] = unseen
    return result


def expected_calibration_error(
    y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10
) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(probabilities, edges[1:-1]), 0, n_bins - 1)
    total = len(y_true)
    if total == 0:
        return float("nan")
    error = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not np.any(mask):
            continue
        error += mask.mean() * abs(probabilities[mask].mean() - y_true[mask].mean())
    return float(error)
