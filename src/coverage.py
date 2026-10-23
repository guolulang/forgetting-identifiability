"""Observability measures (RQ1) from the learner tables written by the event builders.

  candidate coverage C(1,180): eligible learners (>= 180 days between first event and
      dataset end) with a positive-gap same-item repeat in their first 180 days
  strict matched coverage: eligible learners with a learner x item unit containing
      prior-correct repeats at 0 < gap <= 7 days and at 30 < gap <= 180 days (first 180 days)
  activity-filter selection function: the same quantities after keeping learners
      with at least k valid events

Outputs: outputs/coverage/coverage_summary.json, outputs/coverage/selection_function.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "outputs" / "events"
OUT = ROOT / "outputs" / "coverage"
THRESHOLDS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
SOURCES = {
    "ASSISTments": ("assistments_learners.csv.gz", "assistments_build_manifest.json", "dataset_end_s", 1.0),
    "EdNet": ("ednet_population_learners.csv.gz", "ednet_population_build_manifest.json", "dataset_end_ms", 1e-3),
}


def load(name: str) -> tuple[pd.DataFrame, float] | None:
    learners_file, manifest_file, end_key, scale = SOURCES[name]
    if not (EVENTS / learners_file).exists():
        return None
    learners = pd.read_csv(EVENTS / learners_file)
    end_s = json.loads((EVENTS / manifest_file).read_text())[end_key] * scale
    learners["eligible"] = (end_s - learners["first_event_s"]) / 86_400.0 >= 180.0
    return learners, end_s


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary, rows = {}, []
    for name in SOURCES:
        loaded = load(name)
        if loaded is None:
            print(f"{name}: learner table not found, skipped")
            continue
        learners, _ = loaded
        eligible = learners.loc[learners["eligible"]]
        candidates = eligible["has_positive_repeat_h180"].eq(1)
        summary[name] = {
            "valid_learners": int(len(learners)),
            "eligible_h180": int(len(eligible)),
            "candidate_h180": int(candidates.sum()),
            "candidate_h180_rate": float(candidates.mean()),
            "strict_matched_h180": int(eligible["strict_matched_h180"].sum()),
            "strict_matched_rate": float(eligible["strict_matched_h180"].mean()),
        }
        for k in THRESHOLDS:
            retained = learners["n_valid_events"].ge(k)
            kept = learners.loc[retained & learners["eligible"]]
            rows.append({
                "dataset": name, "min_interactions": k,
                "retained_population_rate": float(retained.mean()),
                "candidate_h180_rate": float(kept["has_positive_repeat_h180"].mean()),
                "strict_matched_rate": float(kept["strict_matched_h180"].mean()),
                "observable_candidates_retained_rate": float(
                    kept["has_positive_repeat_h180"].sum() / max(candidates.sum(), 1)),
            })
    (OUT / "coverage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "selection_function.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
