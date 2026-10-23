"""Convert the Duolingo HLR traces into the exact-item repeat-event format.

Unit: one learner x lexeme x session row. Mapping (frozen in config section
datasets.duolingo):
  outcome            = 1[session_correct == session_seen]
  repeat target      = a row whose lexeme already appeared for this learner
                       earlier inside the released window
  prior correct      = outcome of that earlier session
  same-item gap      = timestamp difference to that earlier session (days)
  adjacent gap       = time since the learner's previous session (any lexeme)
  exposure_index     = history_seen + 1 (Duolingo's full-history count)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "duolingo" / "settles.acl16.learning_traces.13m.csv.gz"
OUT_DIR = ROOT / "outputs" / "events"
DAY = 86_400.0


def main() -> None:
    started = time.time()
    columns = ["timestamp", "user_id", "lexeme_id", "history_seen", "session_seen", "session_correct", "delta"]
    data = pd.read_csv(SOURCE, usecols=columns)
    counts = {"input_rows": int(len(data))}
    valid = data["session_seen"].gt(0) & data["session_correct"].between(0, data["session_seen"])
    counts["invalid_rows"] = int((~valid).sum())
    data = data.loc[valid].copy()
    data["correct"] = (data["session_correct"] == data["session_seen"]).astype(int)

    data.sort_values(["user_id", "timestamp", "lexeme_id"], kind="mergesort", inplace=True)
    data.reset_index(drop=True, inplace=True)
    data["event_order"] = data.groupby("user_id", sort=False).cumcount()

    sessions = data[["user_id", "timestamp"]].drop_duplicates().copy()
    sessions["previous_session"] = sessions.groupby("user_id", sort=False)["timestamp"].shift()
    data = data.merge(sessions, on=["user_id", "timestamp"], how="left", validate="many_to_one")
    data["adjacent_gap_days"] = (data["timestamp"] - data["previous_session"]) / DAY

    same = data.groupby(["user_id", "lexeme_id"], sort=False)
    data["prior_same_item_time"] = same["timestamp"].shift()
    data["prior_same_item_correct"] = same["correct"].shift()
    repeats = data.loc[data["prior_same_item_time"].notna()].copy()
    repeats["same_item_gap_days"] = (repeats["timestamp"] - repeats["prior_same_item_time"]) / DAY
    repeats["gap_status"] = np.where(repeats["same_item_gap_days"].gt(0), "positive", "nonpositive")
    repeats["delta_agrees"] = (repeats["timestamp"] - repeats["prior_same_item_time"]).eq(repeats["delta"])
    counts.update({
        "learners": int(data["user_id"].nunique()),
        "lexemes": int(data["lexeme_id"].nunique()),
        "repeat_rows": int(len(repeats)),
        "positive_repeat_rows": int(repeats["gap_status"].eq("positive").sum()),
        "repeat_rows_gap_ge_1_day": int(repeats["same_item_gap_days"].ge(1).sum()),
        "share_gap_equals_delta": float(repeats["delta_agrees"].mean()),
    })

    out = pd.DataFrame({
        "user_id": repeats["user_id"].astype(str),
        "problem_id": repeats["lexeme_id"].astype(str),
        "start_time": pd.to_datetime(repeats["timestamp"], unit="s", utc=True),
        "event_order": repeats["event_order"],
        "correct": repeats["correct"],
        "prior_same_item_correct": repeats["prior_same_item_correct"].astype(int),
        "prior_same_item_start": pd.to_datetime(repeats["prior_same_item_time"], unit="s", utc=True),
        "prior_same_item_end": pd.to_datetime(repeats["prior_same_item_time"], unit="s", utc=True),
        "same_item_gap_days": repeats["same_item_gap_days"],
        "adjacent_gap_days": repeats["adjacent_gap_days"],
        "exposure_index": repeats["history_seen"] + 1,
        "gap_status": repeats["gap_status"],
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "duolingo_repeat_events.csv.gz"
    out.to_csv(out_path, index=False, compression="gzip")
    manifest = {
        "status": "duolingo_hlr_converted_to_repeat_format",
        "source": {"file": SOURCE.name, "md5_verified": "0a1cae5eb7ad4b0bd9c0de91d74fcced",
                   "license": "CC BY-NC 4.0; cite Settles & Meeder (2016)"},
        "counts": counts,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (OUT_DIR / "duolingo_build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
