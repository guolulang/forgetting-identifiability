"""R4 v2: within-learner delay slopes, controlling learner prior-correct level.

See config section individual_parameter_test_v2 for the reason for revision.
Per learner: a_i (intercept), c_i (prior-correct shift) and d_i (slope on the
learner-centred log gap, prior-correct rows only), estimated by MAP on the
learner's prefix. Prior scales are tuned on training learners' suffixes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from fit_evaluate_task_r import FEATURE_SETS, build_model  # noqa: E402
from individual_parameter_test import bootstrap_contrast, event_loss, sigmoid  # noqa: E402


def fit_effects(index: np.ndarray, n: int, offset: np.ndarray, design: np.ndarray, y: np.ndarray,
                taus: np.ndarray, iterations: int = 50) -> np.ndarray:
    """Per-learner MAP for K effects with Gaussian priors; tau = 0 fixes an effect at 0."""
    active = taus > 0
    beta = np.zeros((n, design.shape[1]))
    if not active.any():
        return beta
    columns = np.where(active)[0]
    design_active = design[:, columns]
    precision = 1.0 / taus[columns] ** 2
    k = len(columns)
    for _ in range(iterations):
        eta = offset + np.einsum("ij,ij->i", design, beta[index])
        p = sigmoid(eta)
        residual, weight = y - p, p * (1 - p)
        gradient = np.stack([np.bincount(index, residual * design_active[:, j], n) for j in range(k)], 1)
        gradient -= beta[:, columns] * precision
        hessian = np.empty((n, k, k))
        for j in range(k):
            for m in range(j, k):
                value = np.bincount(index, weight * design_active[:, j] * design_active[:, m], n)
                hessian[:, j, m] = value
                hessian[:, m, j] = value
        hessian[:, np.arange(k), np.arange(k)] += precision
        step = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        beta[:, columns] += np.clip(step, -1.0, 1.0)
    if not np.isfinite(beta).all():
        raise FloatingPointError("Per-learner MAP did not converge.")
    return beta


def learner_design(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Design [1, prior_correct, x_within]; centring uses each learner's prefix prior-correct rows."""
    codes, ids = pd.factorize(frame["learner_id"])
    log_gap = np.log1p(frame["same_item_gap_days"].to_numpy())
    prior_correct = frame["prior_correct"].to_numpy().astype(float)
    prefix_pc = frame["phase"].eq("prefix").to_numpy() & (prior_correct == 1)
    sums = np.bincount(codes[prefix_pc], log_gap[prefix_pc], len(ids))
    counts = np.bincount(codes[prefix_pc], minlength=len(ids))
    centre = np.divide(sums, counts, out=np.zeros(len(ids)), where=counts > 0)
    x_within = np.where(counts[codes] > 0, (log_gap - centre[codes]) * prior_correct, 0.0)
    design = np.column_stack([np.ones(len(frame)), prior_correct, x_within])
    return design, codes, ids


def predict(frame: pd.DataFrame, offset: np.ndarray, taus: list[float]) -> tuple[np.ndarray, np.ndarray]:
    design, codes, ids = learner_design(frame)
    prefix = frame["phase"].eq("prefix").to_numpy()
    beta = fit_effects(codes[prefix], len(ids), offset[prefix], design[prefix],
                       frame["outcome"].to_numpy(float)[prefix], np.asarray(taus, float))
    suffix = ~prefix
    return sigmoid(offset[suffix] + np.einsum("ij,ij->i", design[suffix], beta[codes[suffix]])), beta


def run(dataset: str, config: dict) -> dict:
    settings = config["individual_parameter_test_v2"]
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

    train_offset = logit(train)
    y_train_suffix = train.loc[train["phase"].eq("suffix"), "outcome"].to_numpy(float)
    tuning = []
    for tau_a in settings["tau_a_grid"]:
        for tau_c in settings["tau_c_grid"]:
            for tau_d in settings["tau_d_grid"]:
                p, _ = predict(train, train_offset, [tau_a, tau_c, tau_d])
                tuning.append({"tau_a": tau_a, "tau_c": tau_c, "tau_d": tau_d,
                               "train_suffix_log_loss": float(event_loss(y_train_suffix, p).mean())})
    tuning = pd.DataFrame(tuning)
    best_a = tuning.loc[tuning["tau_d"].eq(0)].sort_values("train_suffix_log_loss").iloc[0]
    best_b = tuning.sort_values("train_suffix_log_loss").iloc[0]
    taus_a = [best_a["tau_a"], best_a["tau_c"], 0.0]
    taus_b = [best_b["tau_a"], best_b["tau_c"], best_b["tau_d"]]

    val_offset = logit(validation)
    suffix = validation["phase"].eq("suffix").to_numpy()
    y = validation.loc[suffix, "outcome"].to_numpy(float)
    learners = validation.loc[suffix, "learner_id"].to_numpy()
    prior_correct = validation.loc[suffix, "prior_correct"].to_numpy() == 1
    p3 = sigmoid(val_offset[suffix])
    p4a, _ = predict(validation, val_offset, taus_a)
    p4b, _ = predict(validation, val_offset, taus_b)
    gain_ba = event_loss(y, p4a) - event_loss(y, p4b)
    contrasts = {
        "R4b_minus_R4a": bootstrap_contrast(learners, gain_ba, draws, seed + 601),
        "R4b_minus_R4a_prior_correct_rows": bootstrap_contrast(learners[prior_correct], gain_ba[prior_correct], draws, seed + 602),
        "R4b_minus_R4a_prior_incorrect_rows": bootstrap_contrast(learners[~prior_correct], gain_ba[~prior_correct], draws, seed + 603),
        "R4a_minus_R3": bootstrap_contrast(learners, event_loss(y, p3) - event_loss(y, p4a), draws, seed + 604),
    }
    primary = contrasts["R4b_minus_R4a"]
    positives = int(primary["event_ci"][0] > 0) + int(primary["learner_ci"][0] > 0)
    classification = "not_supported" if taus_b[2] == 0 else {2: "supported", 1: "partial", 0: "not_supported"}[positives]

    # Split-half reliability of d_i on validation prefixes (odd/even prefix targets).
    reliability = {}
    if taus_b[2] > 0:
        prefix = validation.loc[~suffix].copy()
        prefix["half"] = prefix.groupby("learner_id").cumcount() % 2
        slopes = []
        for half in (0, 1):
            part = prefix.loc[prefix["half"].eq(half)].copy()
            part["phase"] = "prefix"
            design, codes, ids = learner_design(part)
            beta = fit_effects(codes, len(ids), val_offset[~suffix][prefix["half"].to_numpy() == half], design,
                               part["outcome"].to_numpy(float), np.asarray(taus_b, float))
            slopes.append(pd.Series(beta[:, 2], index=ids))
        both = pd.concat(slopes, axis=1, keys=["h0", "h1"]).dropna()
        pc_prefix = prefix.loc[prefix["prior_correct"].eq(1)].copy()
        pc_prefix["log_gap"] = np.log1p(pc_prefix["same_item_gap_days"])
        per_half = pc_prefix.groupby(["learner_id", "half"]).size().unstack(fill_value=0).min(axis=1)
        within_sd = pc_prefix.groupby("learner_id")["log_gap"].std()
        for minimum in [5, 10, 20]:
            keep = both.loc[both.index.isin(per_half.index[per_half >= minimum])]
            if len(keep) < 20:
                reliability[f"min_{minimum}"] = {"n_learners": int(len(keep))}
                continue
            r = pearsonr(keep["h0"], keep["h1"])[0]
            reliability[f"min_{minimum}"] = {
                "n_learners": int(len(keep)), "pearson_r_halves": float(r),
                "spearman_rho_halves": float(spearmanr(keep["h0"], keep["h1"])[0]),
                "spearman_brown": float(2 * r / (1 + r)),
                "median_within_learner_sd_log_gap": float(within_sd.reindex(keep.index).median()),
            }

    out_dir = ROOT / "outputs" / "individual_parameter_test_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(out_dir / f"{dataset}_tuning.csv", index=False)
    return {
        "selected": {"R4a": taus_a, "R4b": taus_b},
        "validation_log_loss": {"R3": float(event_loss(y, p3).mean()), "R4a": float(event_loss(y, p4a).mean()),
                                "R4b": float(event_loss(y, p4b).mean())},
        "contrasts": contrasts,
        "classification": classification,
        "split_half_reliability_of_d": reliability,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["ednet_pop", "ednet", "assistments"])
    args = parser.parse_args()
    config_path = ROOT / "configs" / "analysis.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    results = {dataset: run(dataset, config) for dataset in args.datasets}
    results["config_sha256"] = common.sha256_file(config_path)
    results["script_sha256"] = common.sha256_file(Path(__file__))
    suffix = "" if args.datasets == ["ednet_pop", "ednet", "assistments"] else "_" + "_".join(args.datasets)
    (ROOT / "outputs" / "individual_parameter_test_v2" / f"individual_parameter_v2_decision{suffix}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    for dataset in args.datasets:
        value = results[dataset]
        print("==", dataset, value["selected"], value["classification"],
              {k: round(v, 5) for k, v in value["validation_log_loss"].items()})
        for name, c in value["contrasts"].items():
            print(f"   {name:36s} event {c['event_weighted']:+.5f} {np.round(c['event_ci'], 5)}  learner {c['learner_weighted']:+.5f} {np.round(c['learner_ci'], 5)}")
        for name, r in value["split_half_reliability_of_d"].items():
            print("  ", name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
