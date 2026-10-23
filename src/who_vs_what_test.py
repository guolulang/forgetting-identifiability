"""Who vs what: learner-specific versus item-specific delay slopes (retention scale).

Item effects are estimated from training learners (cross-learner information);
learner effects from each validation learner's own prefix. All tuning uses
training learners only. See config section who_vs_what_test.
"""

from __future__ import annotations

import argparse
import hashlib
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
from individual_parameter_test_v2 import fit_effects, learner_design  # noqa: E402


def item_design(frame: pd.DataFrame, centre: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Design [1, prior_correct, item-centred log gap * prior_correct] and item codes against `centre`'s index."""
    codes = centre.index.get_indexer(frame["item_id"])
    log_gap = np.log1p(frame["same_item_gap_days"].to_numpy())
    pc = frame["prior_correct"].to_numpy().astype(float)
    known = codes >= 0
    item_centre = np.where(known, centre.to_numpy()[np.clip(codes, 0, None)], 0.0)
    x = np.where(known, (log_gap - item_centre) * pc, 0.0)
    return np.column_stack([np.ones(len(frame)), pc, x]), codes


def item_centres(frame: pd.DataFrame) -> pd.Series:
    pc = frame.loc[frame["prior_correct"].eq(1)]
    centre = np.log1p(pc["same_item_gap_days"]).groupby(pc["item_id"]).mean()
    all_items = pd.Index(frame["item_id"].unique())
    return centre.reindex(all_items).fillna(0.0)


def estimate_items(frame: pd.DataFrame, offset: np.ndarray, centre: pd.Series, taus: list[float]) -> np.ndarray:
    design, codes = item_design(frame, centre)
    keep = codes >= 0
    return fit_effects(codes[keep], len(centre), offset[keep], design[keep],
                       frame["outcome"].to_numpy(float)[keep], np.asarray(taus, float))


def item_logit(frame: pd.DataFrame, centre: pd.Series, beta: np.ndarray) -> np.ndarray:
    design, codes = item_design(frame, centre)
    effects = np.where((codes >= 0)[:, None], beta[np.clip(codes, 0, None)], 0.0)
    return np.einsum("ij,ij->i", design, effects)


def learner_suffix_probability(frame: pd.DataFrame, offset: np.ndarray, taus: list[float]) -> np.ndarray:
    design, codes, ids = learner_design(frame)
    prefix = frame["phase"].eq("prefix").to_numpy()
    beta = fit_effects(codes[prefix], len(ids), offset[prefix], design[prefix],
                       frame["outcome"].to_numpy(float)[prefix], np.asarray(taus, float))
    suffix = ~prefix
    return sigmoid(offset[suffix] + np.einsum("ij,ij->i", design[suffix], beta[codes[suffix]]))


def paired_bootstrap(learners: np.ndarray, values: dict[str, np.ndarray], draws: int, seed: int) -> dict:
    table = pd.DataFrame({"l": learners, **values}).groupby("l")
    sums, sizes, means = table.sum(), table.size().to_numpy(), table.mean()
    rng = np.random.default_rng(seed)
    out = {}
    samples = {k: {"event": np.empty(draws), "learner": np.empty(draws)} for k in values}
    for draw in range(draws):
        pick = rng.integers(0, len(sizes), len(sizes))
        for key in values:
            samples[key]["event"][draw] = sums[key].to_numpy()[pick].sum() / sizes[pick].sum()
            samples[key]["learner"][draw] = means[key].to_numpy()[pick].mean()
    for key in values:
        out[key] = {
            "event_weighted": float(sums[key].sum() / sizes.sum()),
            "event_ci": [float(np.quantile(samples[key]["event"], q)) for q in (0.025, 0.975)],
            "learner_weighted": float(means[key].mean()),
            "learner_ci": [float(np.quantile(samples[key]["learner"], q)) for q in (0.025, 0.975)],
        }
    return out


def run(dataset: str, config: dict, v2_selected: dict) -> dict:
    settings = config["who_vs_what_test"]
    seed = int(config["experiment"]["seed"])
    draws = int(config["evaluation"]["bootstrap_draws"])
    dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                      dtype={"learner_id": str, "item_id": str}, low_memory=False)
    data = dev.loc[dev["same_item_gap_days"].ge(1.0)].reset_index(drop=True)
    train = data.loc[data["outer_split"].eq("train")].reset_index(drop=True)
    val = data.loc[data["outer_split"].eq("validation") & data["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
    features = FEATURE_SETS["R3"]
    model = build_model(config, seed + 3)
    model.fit(train[features], train["outcome"].astype(int))

    def logit(frame: pd.DataFrame) -> np.ndarray:
        p = np.clip(model.predict_proba(frame[features])[:, 1], 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))

    # Item tuning: training learners split into halves A/B by hash.
    half_b = train["learner_id"].map(
        lambda v: hashlib.blake2b(f"wvw:{seed}:{v}".encode(), digest_size=8).digest()[0] % 2 == 1).to_numpy()
    train_offset = logit(train)
    part_a, part_b = train.loc[~half_b].reset_index(drop=True), train.loc[half_b].reset_index(drop=True)
    centre_a = item_centres(part_a)
    tuning = []
    for tau_b in settings["tau_b_grid"]:
        for tau_g in settings["tau_g_grid"]:
            for tau_e in settings["tau_e_grid"]:
                beta = estimate_items(part_a, train_offset[~half_b], centre_a, [tau_b, tau_g, tau_e])
                p = sigmoid(train_offset[half_b] + item_logit(part_b, centre_a, beta))
                tuning.append({"tau_b": tau_b, "tau_g": tau_g, "tau_e": tau_e,
                               "half_b_log_loss": float(event_loss(part_b["outcome"].to_numpy(float), p).mean())})
    tuning = pd.DataFrame(tuning)
    level_only = tuning.loc[tuning["tau_e"].eq(0)].sort_values("half_b_log_loss").iloc[0]
    full = tuning.sort_values("half_b_log_loss").iloc[0]
    centre = item_centres(train)
    beta_level = estimate_items(train, train_offset, centre, [level_only["tau_b"], level_only["tau_g"], 0.0])
    beta_full = estimate_items(train, train_offset, centre, [full["tau_b"], full["tau_g"], full["tau_e"]])

    sel = v2_selected[dataset]
    taus_level = [sel["R4a"][0], sel["R4a"][1], 0.0]
    taus_who = [sel["R4b"][0], sel["R4b"][1], sel["R4b"][2]]
    base_offset = logit(val)
    suffix = val["phase"].eq("suffix").to_numpy()
    y = val.loc[suffix, "outcome"].to_numpy(float)
    learners = val.loc[suffix, "learner_id"].to_numpy()
    p_w0 = learner_suffix_probability(val, base_offset, taus_level)
    p_who = learner_suffix_probability(val, base_offset, taus_who)
    p_item_level = learner_suffix_probability(val, base_offset + item_logit(val, centre, beta_level), taus_level)
    p_what = learner_suffix_probability(val, base_offset + item_logit(val, centre, beta_full), taus_level)
    loss = {name: event_loss(y, p) for name, p in
            [("W0", p_w0), ("W_who", p_who), ("W_item_level", p_item_level), ("W_what", p_what)]}
    who_gain = loss["W0"] - loss["W_who"]
    what_gain = loss["W_item_level"] - loss["W_what"]
    contrasts = paired_bootstrap(learners, {
        "who_gain": who_gain, "what_gain": what_gain, "what_minus_who": what_gain - who_gain,
        "item_level_gain": loss["W0"] - loss["W_item_level"],
    }, draws, seed + 701)

    def both_positive(c: dict) -> bool:
        return c["event_ci"][0] > 0 and c["learner_ci"][0] > 0

    out_dir = ROOT / "outputs" / "who_vs_what"
    out_dir.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(out_dir / f"{dataset}_item_tuning.csv", index=False)
    return {
        "item_taus_selected": {"level_only": [float(level_only["tau_b"]), float(level_only["tau_g"])],
                               "with_slope": [float(full["tau_b"]), float(full["tau_g"]), float(full["tau_e"])]},
        "learner_taus": {"level": taus_level, "who": taus_who},
        "validation_log_loss": {k: float(v.mean()) for k, v in loss.items()},
        "contrasts": contrasts,
        "what_slope_supported": bool(full["tau_e"] > 0 and both_positive(contrasts["what_gain"])),
        "what_exceeds_who": bool(both_positive(contrasts["what_minus_who"])),
        "n_items_train": int(len(centre)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=None)
    args = parser.parse_args()
    config_path = ROOT / "configs" / "analysis.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    datasets = args.datasets or config["who_vs_what_test"]["datasets"]
    v2_selected = {}
    for path in (ROOT / "outputs" / "individual_parameter_test_v2").glob("individual_parameter_v2_decision*.json"):
        for name, value in json.loads(path.read_text()).items():
            if isinstance(value, dict) and "selected" in value:
                v2_selected[name] = value["selected"]
    results = {dataset: run(dataset, config, v2_selected) for dataset in datasets}
    results["config_sha256"] = common.sha256_file(config_path)
    results["script_sha256"] = common.sha256_file(Path(__file__))
    name = "who_vs_what_decision" + ("" if args.datasets is None else "_" + "_".join(datasets)) + ".json"
    (ROOT / "outputs" / "who_vs_what" / name).write_text(json.dumps(results, indent=2), encoding="utf-8")
    for dataset in datasets:
        r = results[dataset]
        print("==", dataset, "item taus", r["item_taus_selected"], "| what slope supported:", r["what_slope_supported"],
              "| what > who:", r["what_exceeds_who"])
        print("   log loss", {k: round(v, 5) for k, v in r["validation_log_loss"].items()})
        for key, c in r["contrasts"].items():
            print(f"   {key:16s} event {c['event_weighted']:+.5f} {np.round(c['event_ci'], 5)}  learner {c['learner_weighted']:+.5f} {np.round(c['learner_ci'], 5)}")


if __name__ == "__main__":
    main()
