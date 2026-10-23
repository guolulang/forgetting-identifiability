"""Build EdNet KT1 repeat events and learner coverage flags from the raw learner files.

Correctness is derived from the official answer key (contents/questions.csv).
Rows with a missing answer, a missing or negative elapsed time, or a question
absent from the key are dropped. Events are ordered by (timestamp, solving_id,
question_id); an attempt ends at timestamp + elapsed_time.

Cohorts:
  sample      salted-hash random sample of learner files (default 12.5%), no activity filter
  legacy      seed-42 draw of 47,000 files from the lexicographically sorted file list,
              then learners with >= 50 valid events (reproduces the cohort used in earlier work)
  population  all learner files; use with --coverage-only (learner flags only)

Outputs (outputs/events/):
  ednet_<cohort>_repeat_events.csv.gz   one row per repeat target (not with --coverage-only)
  ednet_<cohort>_learners.csv.gz        one row per learner with coverage flags
  ednet_<cohort>_build_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAY_MS = 86_400_000
SEED = 20261011
ANSWER_KEY: dict[str, str] = {}
COVERAGE_ONLY = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["sample", "legacy", "population"], required=True)
    parser.add_argument("--fraction", type=float, default=0.125, help="sample cohort only")
    parser.add_argument("--coverage-only", action="store_true")
    parser.add_argument("--kt1-dir", type=Path, default=ROOT / "data" / "raw" / "ednet" / "KT1")
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "raw" / "ednet" / "contents" / "questions.csv")
    parser.add_argument("--dataset-end-ms", type=int, default=1575306096437,
                        help="last timestamp in the full KT1 release (from a full scan); used for "
                             "administrative eligibility when a cohort does not cover all files")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "events")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    return parser.parse_args()


def init_worker(questions: str, coverage_only: bool) -> None:
    global ANSWER_KEY, COVERAGE_ONLY
    with open(questions, "r", encoding="utf-8-sig", newline="") as handle:
        ANSWER_KEY = {row["question_id"].strip(): row["correct_answer"].strip() for row in csv.DictReader(handle)}
    COVERAGE_ONLY = coverage_only


def to_int(value: str | None) -> int | None:
    try:
        return int(value) if value not in (None, "") else None
    except ValueError:
        return None


def process_learner(path: str) -> tuple[list[tuple], tuple | None, Counter]:
    counts: Counter = Counter()
    events = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            counts["raw_rows"] += 1
            timestamp = to_int(row.get("timestamp"))
            solving_id = to_int(row.get("solving_id"))
            elapsed = to_int(row.get("elapsed_time"))
            question = (row.get("question_id") or "").strip()
            answer = (row.get("user_answer") or "").strip()
            key = ANSWER_KEY.get(question)
            if timestamp is None or elapsed is None or elapsed < 0 or not answer or key is None:
                counts["invalid_rows"] += 1
                continue
            events.append((timestamp, solving_id if solving_id is not None else 2**63 - 1, question,
                           elapsed, int(answer == key)))
    if not events:
        return [], None, counts
    events.sort(key=lambda event: (event[0], event[1], event[2]))
    user_id = Path(path).stem
    first_time = events[0][0]
    last_item: dict[str, tuple[int, int, int]] = {}
    exposures: Counter = Counter()
    previous_end: int | None = None
    repeats = []
    has_h180 = False
    short_items: set[str] = set()
    long_items: set[str] = set()
    for order, (start, _, question, elapsed, correct) in enumerate(events):
        end = start + elapsed
        exposures[question] += 1
        prior = last_item.get(question)
        if prior is not None:
            prior_start, prior_end, prior_correct = prior
            gap = (start - prior_end) / DAY_MS
            adjacent = (start - previous_end) / DAY_MS if previous_end is not None else float("nan")
            positive = gap > 0
            if positive and (start - first_time) / DAY_MS <= 180.0:
                has_h180 = True
                if prior_correct == 1:
                    if gap <= 7.0:
                        short_items.add(question)
                    elif 30.0 < gap <= 180.0:
                        long_items.add(question)
            if not COVERAGE_ONLY:
                repeats.append((user_id, question, start, end, correct, order, exposures[question], prior_start,
                                prior_end, prior_correct, gap, adjacent, "positive" if positive else "nonpositive"))
        last_item[question] = (start, end, correct)
        previous_end = end
    counts["valid_rows"] += len(events)
    learner = (user_id, first_time, events[-1][0], len(events), int(has_h180), int(bool(short_items & long_items)))
    return repeats, learner, counts


def select_files(args: argparse.Namespace) -> list[str]:
    names = sorted(entry.name for entry in os.scandir(args.kt1_dir) if entry.name.startswith("u") and entry.name.endswith(".csv"))
    if args.cohort == "population":
        return names
    if args.cohort == "sample":
        def keep(name: str) -> bool:
            digest = hashlib.blake2b(f"ednet_pop:{SEED}:{name}".encode(), digest_size=8).digest()
            return int.from_bytes(digest, "big") / 2**64 < args.fraction
        return [name for name in names if keep(name)]
    # legacy: sorted full paths (lexicographic), np.random.RandomState(42).choice(47000, replace=False)
    paths = sorted(str(args.kt1_dir / name) for name in names)
    picked = np.random.RandomState(42).choice(len(paths), size=47_000, replace=False)
    return [Path(paths[i]).name for i in picked]


def main() -> None:
    args = parse_args()
    started = time.time()
    files = select_files(args)
    totals: Counter = Counter({"files_selected": len(files)})
    repeat_rows, learner_rows = [], []
    with Pool(args.workers, initializer=init_worker, initargs=(str(args.questions), args.coverage_only)) as pool:
        for repeats, learner, counts in pool.imap(process_learner, [str(args.kt1_dir / f) for f in files], chunksize=200):
            totals.update(counts)
            if learner is not None:
                learner_rows.append(learner)
                repeat_rows.extend(repeats)
    learners = pd.DataFrame(learner_rows, columns=["user_id", "first_event_ms", "last_event_ms", "n_valid_events",
                                                   "has_positive_repeat_h180", "strict_matched_h180"])
    if args.cohort == "legacy":
        # The earlier cohort identified learners by the numeric part of the file name.
        learners = learners.loc[learners["n_valid_events"].ge(50)].copy()
        learners["user_id"] = learners["user_id"].str.lstrip("u")
        repeat_rows = [(row[0].lstrip("u"),) + row[1:] for row in repeat_rows]
    keep_users = set(learners["user_id"])
    dataset_end_ms = int(learners["last_event_ms"].max()) if args.cohort == "population" else args.dataset_end_ms
    learners["first_event_s"] = learners["first_event_ms"] / 1000.0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = f"ednet_{args.cohort}"
    learners.to_csv(args.output_dir / f"{name}_learners.csv.gz", index=False, compression="gzip")
    if not args.coverage_only:
        columns = ["user_id", "problem_id", "start_ms", "end_ms", "correct", "event_order", "exposure_index",
                   "prior_same_item_start_ms", "prior_same_item_end_ms", "prior_same_item_correct",
                   "same_item_gap_days", "adjacent_gap_days", "gap_status"]
        repeats = pd.DataFrame(repeat_rows, columns=columns)
        repeats = repeats.loc[repeats["user_id"].isin(keep_users)]
        for source, target in [("start_ms", "start_time"), ("end_ms", "end_time"),
                               ("prior_same_item_start_ms", "prior_same_item_start"),
                               ("prior_same_item_end_ms", "prior_same_item_end")]:
            repeats[target] = pd.to_datetime(repeats[source], unit="ms", utc=True)
        repeats.to_csv(args.output_dir / f"{name}_repeat_events.csv.gz", index=False, compression="gzip")
        totals["repeat_rows"] = int(len(repeats))
    manifest = {"dataset": "ednet", "cohort": args.cohort, "fraction": args.fraction if args.cohort == "sample" else None,
                "coverage_only": args.coverage_only, "dataset_end_ms": dataset_end_ms,
                "learners_with_valid_events": int(len(learners)), "counts": dict(totals),
                "elapsed_seconds": round(time.time() - started, 1)}
    (args.output_dir / f"{name}_build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
