"""Confirmation of the main claims on the locked test learners.

Models are trained on training learners only; every tuning choice is copied
from the validation-stage decision files (no re-tuning). Test learners are
used exactly as validation learners were: prefix for learner effects, suffix
for evaluation. Intended to be run once per dataset; the EdNet test learners were
scored a second time after the timestamp-parsing correction (docs/analysis_log.md, entry 16).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from fit_evaluate_task_r import FEATURE_SETS, build_model  # noqa: E402
from individual_parameter_test import event_loss, sigmoid  # noqa: E402
from who_vs_what_test import (  # noqa: E402
    estimate_items,
    item_centres,
    item_logit,
    learner_suffix_probability,
    paired_bootstrap,
)

DATASETS = ["assistments"] if "--dry-run-on-validation" in sys.argv else ["ednet_pop", "assistments", "duolingo"]
SUBSET = "--datasets" in sys.argv
if SUBSET:
    DATASETS = [a for a in sys.argv[sys.argv.index("--datasets") + 1:] if not a.startswith("--")]


DRY_RUN = "--dry-run-on-validation" in sys.argv


def load(dataset: str) -> pd.DataFrame:
    """Training rows plus the evaluation learners, relabelled as split 'test'.

    With --dry-run-on-validation the validation learners stand in for the test
    learners, so the code path can be checked against known validation results
    without opening the locked file.
    """
    prep = ROOT / "outputs" / dataset / "prep"
    dtypes = {"learner_id": str, "item_id": str}
    dev = pd.read_csv(prep / f"{dataset}_task_r_dev_events.csv.gz", dtype=dtypes, low_memory=False)
    if DRY_RUN:
        evaluation = dev.loc[dev["outer_split"].eq("validation")].assign(outer_split="test")
    else:
        evaluation = pd.read_csv(prep / f"{dataset}_task_r_test_locked.csv.gz", dtype=dtypes, low_memory=False)
    return pd.concat([dev.loc[dev["outer_split"].eq("train")], evaluation], ignore_index=True)


def selections() -> tuple[dict, dict]:
    learner, item = {}, {}
    for path in (ROOT / "outputs" / "individual_parameter_test_v2").glob("individual_parameter_v2_decision*.json"):
        for name, value in json.loads(path.read_text()).items():
            if isinstance(value, dict) and "selected" in value:
                learner[name] = value["selected"]
    for path in (ROOT / "outputs" / "who_vs_what").glob("who_vs_what_decision*.json"):
        for name, value in json.loads(path.read_text()).items():
            if isinstance(value, dict) and "item_taus_selected" in value:
                item[name] = value["item_taus_selected"]
    return learner, item


def main() -> None:
    config = yaml.safe_load((ROOT / "configs" / "analysis.yaml").read_text(encoding="utf-8"))
    seed = int(config["experiment"]["seed"])
    draws = int(config["evaluation"]["bootstrap_draws"])
    learner_sel, item_sel = selections()
    results = {}
    for dataset in DATASETS:
        data = load(dataset)
        out = {}
        for scope, min_gap in (("full_range", 0.0), ("retention_scale", 1.0)):
            scoped = data.loc[data["same_item_gap_days"].ge(min_gap)].reset_index(drop=True)
            train = scoped.loc[scoped["outer_split"].eq("train")]
            test = scoped.loc[scoped["outer_split"].eq("test") & scoped["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
            suffix = test["phase"].eq("suffix").to_numpy()
            y = test.loc[suffix, "outcome"].to_numpy(float)
            learners = test.loc[suffix, "learner_id"].to_numpy()
            prior_correct = test.loc[suffix, "prior_correct"].to_numpy() == 1
            probs, logits = {}, {}
            for offset, name in enumerate(["R0", "R1", "R2", "R3"]):
                model = build_model(config, seed + offset)
                model.fit(train[FEATURE_SETS[name]], train["outcome"].astype(int))
                p = np.clip(model.predict_proba(test[FEATURE_SETS[name]])[:, 1], 1e-12, 1 - 1e-12)
                probs[name], logits[name] = p[suffix], np.log(p / (1 - p))
            gain_r3_r1 = event_loss(y, probs["R1"]) - event_loss(y, probs["R3"])
            entry = {
                "n_learners": int(len(set(learners))), "n_events": int(len(y)),
                "log_loss": {k: float(event_loss(y, v).mean()) for k, v in probs.items()},
                "contrasts": paired_bootstrap(learners, {"R3_minus_R1": gain_r3_r1}, draws, seed + 801),
                "R3_minus_R1_share_from_prior_correct": float(gain_r3_r1[prior_correct].sum() / gain_r3_r1.sum())
                if gain_r3_r1.sum() != 0 else float("nan"),
            }
            if scope == "retention_scale":
                base = logits["R3"]
                sel = learner_sel[dataset]
                taus_level = [sel["R4a"][0], sel["R4a"][1], 0.0]
                taus_who = [sel["R4b"][0], sel["R4b"][1], sel["R4b"][2]]
                train_r = train.reset_index(drop=True)
                train_logit = np.log(np.clip(build_model(config, seed + 3).fit(
                    train_r[FEATURE_SETS["R3"]], train_r["outcome"].astype(int)).predict_proba(
                    train_r[FEATURE_SETS["R3"]])[:, 1], 1e-12, 1 - 1e-12))
                train_logit = train_logit - np.log1p(-np.exp(train_logit))
                centre = item_centres(train_r)
                level_taus = item_sel[dataset]["level_only"]
                slope_taus = item_sel[dataset]["with_slope"]
                beta_level = estimate_items(train_r, train_logit, centre, [level_taus[0], level_taus[1], 0.0])
                beta_full = estimate_items(train_r, train_logit, centre, slope_taus)
                p_r3 = sigmoid(base[suffix])
                p_w0 = learner_suffix_probability(test, base, taus_level)
                p_who = learner_suffix_probability(test, base, taus_who)
                p_item = learner_suffix_probability(test, base + item_logit(test, centre, beta_level), taus_level)
                p_what = learner_suffix_probability(test, base + item_logit(test, centre, beta_full), taus_level)
                losses = {k: event_loss(y, v) for k, v in
                          [("R3", p_r3), ("learner_level", p_w0), ("learner_slope", p_who),
                           ("item_level", p_item), ("item_slope", p_what)]}
                entry["individual_and_item"] = {
                    "taus_from_validation": {"learner": sel, "item": item_sel[dataset]},
                    "log_loss": {k: float(v.mean()) for k, v in losses.items()},
                    "contrasts": paired_bootstrap(learners, {
                        "learner_level_gain": losses["R3"] - losses["learner_level"],
                        "who_slope_gain": losses["learner_level"] - losses["learner_slope"],
                        "item_level_gain": losses["learner_level"] - losses["item_level"],
                        "what_slope_gain": losses["item_level"] - losses["item_slope"],
                        "what_minus_who": (losses["item_level"] - losses["item_slope"])
                        - (losses["learner_level"] - losses["learner_slope"]),
                    }, draws, seed + 802),
                }
            out[scope] = entry
        results[dataset] = out
        print("==", dataset, json.dumps({s: {"log_loss": v["log_loss"], "R3_minus_R1": v["contrasts"]["R3_minus_R1"]}
                                         for s, v in out.items()}, indent=1))
    results["status"] = "dry_run_on_validation" if DRY_RUN else "single_touch_test_confirmation"
    results["script_sha256"] = common.sha256_file(Path(__file__))
    results["config_sha256"] = common.sha256_file(ROOT / "configs" / "analysis.yaml")
    out_dir = ROOT / "outputs" / "test_confirmation"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "dry_run_validation" if DRY_RUN else "test_confirmation"
    if SUBSET:
        name += "_" + "_".join(DATASETS)
    (out_dir / f"{name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
