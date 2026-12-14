"""Reliability metrics and robustness of learner-specific forgetting (analysis log entry 20).

Retention-scale rows (gap >= 1 day). Training learners fit the population model and tune
prior scales; validation learners are used for evaluation. Locked test rows are not read.

1. Reliability: split-half (odd/even prefix targets) estimates of learner level a_i and
   learner slope d_i; Pearson, Spearman, Spearman-Brown, and ICC(A,1) between halves.
2. Robustness of the learner-slope result to
   - linear_delay: delay in units of 30 days instead of log(1 + days);
   - boosted_offset: a gradient-boosted population model instead of logistic regression;
   - hlr: half-life regression with a learner-specific log half-life u_i.
3. Effect size of learner slopes as a change in suffix AUC.

    python src/revision_reliability_robustness.py --datasets ednet_pop assistments duolingo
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
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
from fit_evaluate_task_r import FEATURE_SETS, build_model  # noqa: E402
from individual_parameter_test import bootstrap_contrast, event_loss, sigmoid  # noqa: E402
from individual_parameter_test_v2 import fit_effects  # noqa: E402

OUT = ROOT / "outputs" / "revision_reliability_robustness"
LN2 = np.log(2.0)


# ---------------------------------------------------------------- learner effects
def design_for(frame: pd.DataFrame, coding: str) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Design [1, prior_correct, x_within]; x is centred on the learner's prefix prior-correct mean."""
    codes, ids = pd.factorize(frame["learner_id"])
    gap = frame["same_item_gap_days"].to_numpy()
    delay = np.log1p(gap) if coding == "log" else gap / 30.0
    pc = frame["prior_correct"].to_numpy().astype(float)
    prefix_pc = frame["phase"].eq("prefix").to_numpy() & (pc == 1)
    sums = np.bincount(codes[prefix_pc], delay[prefix_pc], len(ids))
    counts = np.bincount(codes[prefix_pc], minlength=len(ids))
    centre = np.divide(sums, counts, out=np.zeros(len(ids)), where=counts > 0)
    x = np.where(counts[codes] > 0, (delay - centre[codes]) * pc, 0.0)
    return np.column_stack([np.ones(len(frame)), pc, x]), codes, ids


def predict(frame: pd.DataFrame, offset: np.ndarray, taus, coding: str):
    design, codes, ids = design_for(frame, coding)
    prefix = frame["phase"].eq("prefix").to_numpy()
    beta = fit_effects(codes[prefix], len(ids), offset[prefix], design[prefix],
                       frame["outcome"].to_numpy(float)[prefix], np.asarray(taus, float))
    s = ~prefix
    return sigmoid(offset[s] + np.einsum("ij,ij->i", design[s], beta[codes[s]])), beta, ids


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1), two-way random effects, absolute agreement, single measure (McGraw & Wong, 1996)."""
    data = np.column_stack([x, y])
    n, k = data.shape
    grand = data.mean()
    ms_r = k * ((data.mean(1) - grand) ** 2).sum() / (n - 1)
    ms_c = n * ((data.mean(0) - grand) ** 2).sum() / (k - 1)
    ss_e = ((data - data.mean(1, keepdims=True) - data.mean(0, keepdims=True) + grand) ** 2).sum()
    ms_e = ss_e / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n))


def split_half(frame: pd.DataFrame, offset: np.ndarray, taus, coding: str) -> dict:
    prefix = frame["phase"].eq("prefix").to_numpy()
    part = frame.loc[prefix].copy()
    off = offset[prefix]
    part["half"] = part.groupby("learner_id").cumcount() % 2
    estimates = []
    for h in (0, 1):
        rows = part["half"].to_numpy() == h
        sub = part.loc[rows].copy()
        design, codes, ids = design_for(sub, coding)
        beta = fit_effects(codes, len(ids), off[rows], design, sub["outcome"].to_numpy(float), np.asarray(taus, float))
        estimates.append(pd.DataFrame(beta[:, [0, 2]], index=ids, columns=["a", "d"]))
    both = estimates[0].join(estimates[1], lsuffix="0", rsuffix="1", how="inner")
    pc = part.loc[part["prior_correct"].eq(1)]
    per_half = pc.groupby(["learner_id", "half"]).size().unstack(fill_value=0).min(axis=1)
    out = {}
    for minimum in (5, 10, 20):
        keep = both.loc[both.index.isin(per_half.index[per_half >= minimum])]
        entry = {"n_learners": int(len(keep))}
        if len(keep) >= 20:
            for name in ("a", "d"):
                u, v = keep[f"{name}0"].to_numpy(), keep[f"{name}1"].to_numpy()
                r, rho = pearsonr(u, v)[0], spearmanr(u, v)[0]
                entry[name] = {"pearson": float(r), "spearman": float(rho),
                               "spearman_brown_pearson": float(2 * r / (1 + r)),
                               "spearman_brown_spearman": float(2 * rho / (1 + rho)),
                               "icc_a1": icc_a1(u, v), "icc_a1_spearman_brown": float(2 * icc_a1(u, v) / (1 + icc_a1(u, v)))}
        out[f"min_{minimum}"] = entry
    return out


def slope_analysis(name: str, train, val, train_off, val_off, coding: str, grids: dict, seed: int, draws: int) -> dict:
    y_train = train.loc[train["phase"].eq("suffix"), "outcome"].to_numpy(float)
    level = []
    for ta in grids["tau_a"]:
        for tc in grids["tau_c"]:
            p, _, _ = predict(train, train_off, [ta, tc, 0.0], coding)
            level.append((event_loss(y_train, p).mean(), ta, tc))
    _, ta, tc = min(level)
    slope = []
    for td in grids["tau_d"]:
        p, _, _ = predict(train, train_off, [ta, tc, td], coding)
        slope.append((event_loss(y_train, p).mean(), td))
    _, td = min(slope)
    suffix = val["phase"].eq("suffix").to_numpy()
    y = val.loc[suffix, "outcome"].to_numpy(float)
    learners = val.loc[suffix, "learner_id"].to_numpy()
    p_level, beta_level, ids = predict(val, val_off, [ta, tc, 0.0], coding)
    p_slope, _, _ = predict(val, val_off, [ta, tc, td], coding)
    _, beta_slope, ids_slope = predict(val, val_off, [ta, tc, td if td > 0 else 0.5], coding)
    gain = event_loss(y, p_level) - event_loss(y, p_slope)
    level_gain = event_loss(y, sigmoid(val_off[suffix])) - event_loss(y, p_level)
    result = {
        "variant": name, "coding": coding, "tau_level": [ta, tc], "tau_d_selected": td,
        "slope_gain": bootstrap_contrast(learners, gain, draws, seed + 1),
        "level_gain": bootstrap_contrast(learners, level_gain, draws, seed + 2),
        "auc_level": float(roc_auc_score(y, p_level)), "auc_slope": float(roc_auc_score(y, p_slope)),
        "log_loss_offset": float(event_loss(y, sigmoid(val_off[suffix])).mean()),
        "reliability": split_half(val, val_off, [ta, tc, td if td > 0 else 0.5], coding),
    }
    result["auc_change"] = result["auc_slope"] - result["auc_level"]
    return result, (pd.Series(beta_level[:, 0], index=ids), pd.Series(beta_slope[:, 2], index=ids_slope))


# ---------------------------------------------------------------- half-life regression
def hlr_features(dev: pd.DataFrame) -> pd.DataFrame:
    """Counts of correct and incorrect earlier attempts on the same item, from the repeat sequence.

    Each repeat target's prior_correct is the outcome of the attempt just before it, so the
    cumulative sums over a learner-item's repeat targets (up to and including the current
    one) count the attempts before the current target. Repeats more than 180 days apart are
    not in the tables, so counts can be slightly low."""
    dev = dev.sort_values(["learner_id", "item_id", "target_time_ns", "event_order"]).copy()
    group = dev.groupby(["learner_id", "item_id"], sort=False)["prior_correct"]
    dev["n_correct"] = group.cumsum()
    dev["n_incorrect"] = group.cumcount() + 1 - dev["n_correct"]
    return dev.sort_index()


def hlr_x(frame: pd.DataFrame) -> np.ndarray:
    difficulty = frame["item_difficulty_prequential"].fillna(frame["item_difficulty_prequential"].median()).to_numpy()
    return np.column_stack([np.ones(len(frame)), np.sqrt(1 + frame["n_correct"].to_numpy()),
                            np.sqrt(1 + frame["n_incorrect"].to_numpy()), difficulty])


def hlr_terms(z: np.ndarray, gap: np.ndarray, y: np.ndarray):
    """Log likelihood per row and its derivative and Fisher information with respect to log2 h."""
    s = np.clip(LN2 * gap * np.exp2(-z), 1e-10, 700)
    loglik = -y * s + (1 - y) * np.log(-np.expm1(-s))
    ratio = s / np.expm1(s)
    grad = LN2 * (y * s - (1 - y) * ratio)
    info = LN2 ** 2 * s * ratio
    return loglik, grad, info


def hlr_probability(z: np.ndarray, gap: np.ndarray) -> np.ndarray:
    return np.exp(-np.clip(LN2 * gap * np.exp2(-z), 0, 700))


def fit_hlr_population(frame: pd.DataFrame) -> np.ndarray:
    x, gap, y = hlr_x(frame), frame["same_item_gap_days"].to_numpy(), frame["outcome"].to_numpy(float)

    def objective(theta):
        loglik, grad, _ = hlr_terms(x @ theta, gap, y)
        return -loglik.mean(), -(grad[:, None] * x).mean(0)

    return minimize(objective, np.array([3.0, 0.0, 0.0, 0.0]), jac=True, method="L-BFGS-B").x


def fit_hlr_learners(codes, n, z, gap, y, tau, iterations=50) -> np.ndarray:
    u = np.zeros(n)
    if tau == 0:
        return u
    for _ in range(iterations):
        _, grad, info = hlr_terms(z + u[codes], gap, y)
        score = np.bincount(codes, grad, n) - u / tau ** 2
        fisher = np.bincount(codes, info, n) + 1 / tau ** 2
        u += np.clip(score / fisher, -1, 1)
    return u


def hlr_analysis(train: pd.DataFrame, val: pd.DataFrame, learner_val: tuple, grid, seed: int, draws: int) -> dict:
    level_val, slope_val = learner_val
    theta = fit_hlr_population(train)

    def run(frame, tau, rows=None):
        codes, ids = pd.factorize(frame["learner_id"])
        z = hlr_x(frame) @ theta
        gap, y = frame["same_item_gap_days"].to_numpy(), frame["outcome"].to_numpy(float)
        prefix = frame["phase"].eq("prefix").to_numpy() if rows is None else rows
        u = fit_hlr_learners(codes[prefix], len(ids), z[prefix], gap[prefix], y[prefix], tau)
        s = frame["phase"].eq("suffix").to_numpy()
        return hlr_probability(z[s] + u[codes[s]], gap[s]), hlr_probability(z[s], gap[s]), pd.Series(u, index=ids)

    y_train = train.loc[train["phase"].eq("suffix"), "outcome"].to_numpy(float)
    tuning = [(event_loss(y_train, run(train, tau)[0]).mean(), tau) for tau in grid]
    _, tau = min(tuning)
    suffix = val["phase"].eq("suffix").to_numpy()
    y = val.loc[suffix, "outcome"].to_numpy(float)
    learners = val.loc[suffix, "learner_id"].to_numpy()
    p_u, p_0, u = run(val, tau if tau > 0 else 0.5)
    result = {"theta": theta.tolist(), "tau_u_selected": tau,
              "log_loss_population": float(event_loss(y, p_0).mean()),
              "learner_gain": bootstrap_contrast(learners, event_loss(y, p_0) - event_loss(y, p_u), draws, seed + 3)}
    # Split-half reliability of u_i and its relation to learner level a_i.
    tau_rel = tau if tau > 0 else 0.5
    prefix = val["phase"].eq("prefix").to_numpy()
    half = np.full(len(val), -1)
    half[prefix] = val.loc[prefix].groupby("learner_id").cumcount().to_numpy() % 2
    halves = [run(val, tau_rel, rows=prefix & (half == h))[2] for h in (0, 1)]
    counts = val.loc[prefix].assign(half=half[prefix]).groupby(["learner_id", "half"]).size().unstack(fill_value=0).min(axis=1)
    both = pd.concat(halves, axis=1, keys=["u0", "u1"]).dropna()
    reliability = {}
    for minimum in (10, 20, 40):
        keep = both.loc[both.index.isin(counts.index[counts >= minimum])]
        if len(keep) >= 20:
            rho = spearmanr(keep["u0"], keep["u1"])[0]
            reliability[f"min_{minimum}_targets_per_half"] = {
                "n_learners": int(len(keep)), "spearman": float(rho),
                "spearman_brown_spearman": float(2 * rho / (1 + rho)), "icc_a1": icc_a1(keep["u0"].to_numpy(), keep["u1"].to_numpy())}
    result["split_half"] = reliability
    common_ids = u.index.intersection(level_val.index)
    result["spearman_u_with_learner_level"] = float(spearmanr(u.loc[common_ids], level_val.loc[common_ids])[0])
    result["n_learners_u_level"] = int(len(common_ids))
    common_ids = u.index.intersection(slope_val.index)
    result["spearman_u_with_learner_slope"] = float(spearmanr(u.loc[common_ids], slope_val.loc[common_ids])[0])
    result["spearman_level_with_slope"] = float(spearmanr(level_val.loc[common_ids], slope_val.loc[common_ids])[0])
    return result


# ---------------------------------------------------------------- driver
def run_dataset(dataset: str, config: dict) -> dict:
    seed = int(config["experiment"]["seed"]) + 2000
    draws = int(config["evaluation"]["bootstrap_draws"])
    v2 = config["individual_parameter_test_v2"]
    grids = {"tau_a": v2["tau_a_grid"], "tau_c": v2["tau_c_grid"], "tau_d": v2["tau_d_grid"]}
    dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                      dtype={"learner_id": str, "item_id": str}, low_memory=False)
    if dev["outer_split"].eq("test").any():
        raise RuntimeError("Locked test rows present.")
    dev = hlr_features(dev)
    data = dev.loc[dev["same_item_gap_days"].ge(1.0)].reset_index(drop=True)
    del dev
    train = data.loc[data["outer_split"].eq("train")].reset_index(drop=True)
    val = data.loc[data["outer_split"].eq("validation") & data["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
    features = FEATURE_SETS["R3"]

    def logits(model):
        def f(frame):
            p = np.clip(model.predict_proba(frame[features])[:, 1], 1e-12, 1 - 1e-12)
            return np.log(p / (1 - p))
        return f(train), f(val)

    logistic = build_model(config, seed + 3).fit(train[features], train["outcome"].astype(int))
    boosted = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=True,
                                             validation_fraction=0.1, random_state=seed)
    boosted.fit(train[features], train["outcome"].astype(int))
    off_log, off_boost = logits(logistic), logits(boosted)

    results = {"n_train_rows": int(len(train)), "n_validation_rows": int(len(val)), "variants": []}
    level_val = None
    for name, offsets, coding in (("main", off_log, "log"), ("linear_delay", off_log, "linear"),
                                  ("boosted_offset", off_boost, "log")):
        started = time.time()
        res, level = slope_analysis(name, train, val, offsets[0], offsets[1], coding, grids, seed, draws)
        if name == "main":
            level_val = level
        res["seconds"] = round(time.time() - started, 1)
        results["variants"].append(res)
        print(dataset, name, "tau_d", res["tau_d_selected"], "slope gain (learner)",
              round(res["slope_gain"]["learner_weighted"], 5), "AUC change", round(res["auc_change"], 5), flush=True)
    results["hlr"] = hlr_analysis(train, val, level_val, [0.0, 0.1, 0.25, 0.5, 1.0], seed, draws)
    print(dataset, "HLR", json.dumps({k: results["hlr"][k] for k in ("tau_u_selected", "spearman_u_with_learner_level", "spearman_u_with_learner_slope")}), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["ednet_pop", "assistments", "duolingo"])
    args = parser.parse_args()
    started = time.time()
    config_path = ROOT / "configs" / "analysis.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        result = run_dataset(dataset, config)
        result["config_sha256"] = common.sha256_file(config_path)
        result["script_sha256"] = common.sha256_file(Path(__file__))
        (OUT / f"{dataset}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()
