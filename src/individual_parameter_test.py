"""Do learner-specific delay slopes add information beyond population coefficients?

R3 (population model) is refitted exactly as in fit_evaluate_task_r.py
--min-gap-days 1 and used as a fixed logit offset. Per-learner intercepts and
delay slopes are estimated by MAP from each learner's prefix only; prior scales
are tuned on training learners' suffixes. Validation is used only for the
final frozen contrasts.
"""

from __future__ import annotations

import argparse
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


def event_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def fit_learner_effects(index: np.ndarray, n_learners: int, offset: np.ndarray, x: np.ndarray, y: np.ndarray,
                        tau_a: float, tau_d: float, iterations: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised per-learner Newton MAP for (a_i, d_i) with Gaussian priors."""
    a = np.zeros(n_learners)
    d = np.zeros(n_learners)
    if tau_a == 0 and tau_d == 0:
        return a, d
    for _ in range(iterations):
        p = sigmoid(offset + a[index] + d[index] * x)
        residual = y - p
        weight = p * (1 - p)
        if tau_a > 0:
            ga = np.bincount(index, residual, n_learners) - a / tau_a**2
            haa = np.bincount(index, weight, n_learners) + 1 / tau_a**2
        if tau_d > 0:
            gd = np.bincount(index, residual * x, n_learners) - d / tau_d**2
            hdd = np.bincount(index, weight * x * x, n_learners) + 1 / tau_d**2
        if tau_a > 0 and tau_d > 0:
            had = np.bincount(index, weight * x, n_learners)
            det = haa * hdd - had**2
            a = a + np.clip((hdd * ga - had * gd) / det, -1.0, 1.0)
            d = d + np.clip((haa * gd - had * ga) / det, -1.0, 1.0)
        elif tau_a > 0:
            a = a + np.clip(ga / haa, -1.0, 1.0)
        else:
            d = d + np.clip(gd / hdd, -1.0, 1.0)
    if not (np.isfinite(a).all() and np.isfinite(d).all()):
        raise FloatingPointError("Per-learner MAP did not converge to finite values.")
    return a, d


def predict_suffix(frame: pd.DataFrame, offset: np.ndarray, x: np.ndarray, tau_a: float, tau_d: float) -> np.ndarray:
    """Estimate effects on each learner's prefix rows and predict that learner's suffix rows."""
    codes, learners = pd.factorize(frame["learner_id"])
    prefix = frame["phase"].eq("prefix").to_numpy()
    a, d = fit_learner_effects(codes[prefix], len(learners), offset[prefix], x[prefix],
                               frame["outcome"].to_numpy(float)[prefix], tau_a, tau_d)
    suffix = ~prefix
    return sigmoid(offset[suffix] + a[codes[suffix]] + d[codes[suffix]] * x[suffix]), a, d


def bootstrap_contrast(learner_ids: np.ndarray, gain: np.ndarray, draws: int, seed: int) -> dict:
    table = pd.DataFrame({"learner": learner_ids, "gain": gain}).groupby("learner")["gain"].agg(["sum", "size", "mean"])
    sums, sizes, means = table["sum"].to_numpy(), table["size"].to_numpy(), table["mean"].to_numpy()
    rng = np.random.default_rng(seed)
    event, learner = np.empty(draws), np.empty(draws)
    for draw in range(draws):
        pick = rng.integers(0, len(table), len(table))
        event[draw] = sums[pick].sum() / sizes[pick].sum()
        learner[draw] = means[pick].mean()
    return {
        "n_learners": int(len(table)), "n_events": int(sizes.sum()),
        "event_weighted": float(sums.sum() / sizes.sum()),
        "event_ci": [float(np.quantile(event, 0.025)), float(np.quantile(event, 0.975))],
        "learner_weighted": float(means.mean()),
        "learner_ci": [float(np.quantile(learner, 0.025)), float(np.quantile(learner, 0.975))],
    }


def run_dataset(dataset: str, config: dict) -> dict:
    test = config["individual_parameter_test"]
    seed = int(config["experiment"]["seed"])
    draws = int(config["evaluation"]["bootstrap_draws"])
    dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                      dtype={"learner_id": str, "item_id": str}, low_memory=False)
    data = dev.loc[dev["same_item_gap_days"].ge(1.0)].reset_index(drop=True)
    if data["outer_split"].eq("test").any():
        raise RuntimeError("Locked test rows present.")
    train = data.loc[data["outer_split"].eq("train")].reset_index(drop=True)
    validation = data.loc[data["outer_split"].eq("validation") & data["prospectively_evaluable"].astype(bool)].reset_index(drop=True)

    features = FEATURE_SETS["R3"]
    model = build_model(config, seed + 3)
    model.fit(train[features], train["outcome"].astype(int))

    def logit(frame: pd.DataFrame) -> np.ndarray:
        p = np.clip(model.predict_proba(frame[features])[:, 1], 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))

    saved = pd.read_csv(ROOT / "outputs" / dataset / "fit_min_gap_1d" / f"{dataset}_validation_suffix_predictions.csv.gz")
    val_suffix_mask = validation["phase"].eq("suffix").to_numpy()
    reproduced = sigmoid(logit(validation))[val_suffix_mask]
    max_diff = float(np.abs(reproduced - saved["R3"].to_numpy()).max())
    if max_diff > 1e-8:
        raise AssertionError(f"{dataset}: R3 refit does not reproduce saved predictions (max diff {max_diff}).")

    log_gap = np.log1p(data["same_item_gap_days"].to_numpy())
    center = float(log_gap[(data["outer_split"].eq("train") & data["prior_correct"].eq(1)).to_numpy()].mean())

    def delay_x(frame: pd.DataFrame) -> np.ndarray:
        return (np.log1p(frame["same_item_gap_days"].to_numpy()) - center) * frame["prior_correct"].to_numpy()

    train_offset, train_x = logit(train), delay_x(train)
    train_suffix_y = train.loc[train["phase"].eq("suffix"), "outcome"].to_numpy(float)
    tuning = []
    for tau_a in test["tau_a_grid"]:
        for tau_d in test["tau_d_grid"]:
            p, _, _ = predict_suffix(train, train_offset, train_x, tau_a, tau_d)
            tuning.append({"tau_a": tau_a, "tau_d": tau_d, "train_suffix_log_loss": float(event_loss(train_suffix_y, p).mean())})
    tuning = pd.DataFrame(tuning)
    best_a = tuning.loc[tuning["tau_d"].eq(0)].sort_values("train_suffix_log_loss").iloc[0]
    best_b = tuning.sort_values("train_suffix_log_loss").iloc[0]

    val_offset, val_x = logit(validation), delay_x(validation)
    y = validation.loc[val_suffix_mask, "outcome"].to_numpy(float)
    learners = validation.loc[val_suffix_mask, "learner_id"].to_numpy()
    p3 = sigmoid(val_offset[val_suffix_mask])
    p4a, _, _ = predict_suffix(validation, val_offset, val_x, best_a["tau_a"], 0.0)
    p4b, a_b, d_b = predict_suffix(validation, val_offset, val_x, best_b["tau_a"], best_b["tau_d"])
    loss3, loss4a, loss4b = event_loss(y, p3), event_loss(y, p4a), event_loss(y, p4b)
    contrasts = {
        "R4b_minus_R4a": bootstrap_contrast(learners, loss4a - loss4b, draws, seed + 401),
        "R4a_minus_R3": bootstrap_contrast(learners, loss3 - loss4a, draws, seed + 402),
        "R4b_minus_R3": bootstrap_contrast(learners, loss3 - loss4b, draws, seed + 403),
    }
    primary = contrasts["R4b_minus_R4a"]
    positives = int(primary["event_ci"][0] > 0) + int(primary["learner_ci"][0] > 0)
    classification = {2: "supported", 1: "partial", 0: "not_supported"}[positives]
    if best_b["tau_d"] == 0:
        classification = "not_supported"

    out_dir = ROOT / "outputs" / "individual_parameter_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(out_dir / f"{dataset}_tuning.csv", index=False)
    return {
        "r3_reproduction_max_abs_diff": max_diff,
        "selected": {"R4a_tau_a": float(best_a["tau_a"]), "R4b_tau_a": float(best_b["tau_a"]), "R4b_tau_d": float(best_b["tau_d"])},
        "validation_log_loss": {"R3": float(loss3.mean()), "R4a": float(loss4a.mean()), "R4b": float(loss4b.mean())},
        "contrasts": contrasts,
        "classification": classification,
        "validation_slope_sd_among_learners_with_prefix": float(np.std(d_b[d_b != 0])) if np.any(d_b != 0) else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=None)
    args = parser.parse_args()
    config_path = ROOT / "configs" / "analysis.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    datasets = args.datasets or config["individual_parameter_test"]["datasets"]
    results = {dataset: run_dataset(dataset, config) for dataset in datasets}
    results["config_sha256"] = common.sha256_file(config_path)
    results["script_sha256"] = common.sha256_file(Path(__file__))
    suffix = "" if args.datasets is None else "_" + "_".join(datasets)
    out = ROOT / "outputs" / "individual_parameter_test" / f"individual_parameter_decision{suffix}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
