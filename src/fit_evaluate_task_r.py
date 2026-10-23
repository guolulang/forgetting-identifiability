"""Fit R0-R3 and evaluate the frozen Task R contrasts on validation suffixes.

Reads only the development table written by prepare_task_r.py. Learner-cluster
bootstrap gives intervals for the two co-primary aggregations (event-weighted
and learner-weighted) and for the frozen volume-cap sensitivity analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

BASE = [
    "prior_correct",
    "log1p_exposure_index",
    "prior_learner_accuracy",
    "log1p_prior_learner_count",
    "item_difficulty_prequential",
    "log1p_item_source_count",
    "item_unseen_prequential",
]
ADJACENT = ["adjacent_gap_missing", "adj_gap_prior_correct", "adj_gap_prior_incorrect"]
SAME_ITEM = ["same_gap_prior_correct", "same_gap_prior_incorrect"]
FEATURE_SETS = {
    "R0": BASE,
    "R1": BASE + ADJACENT,
    "R2": BASE + SAME_ITEM,
    "R3": BASE + ADJACENT + SAME_ITEM,
}
CONTRASTS = {"R3_minus_R1": ("R3", "R1"), "R2_minus_R0": ("R2", "R0"), "R1_minus_R0": ("R1", "R0")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["assistments", "ednet", "ednet_pop", "duolingo"], required=True)
    parser.add_argument(
        "--min-gap-days",
        type=float,
        default=0.0,
        help="Restrict training and evaluation targets to same-item gaps >= this value. "
        "Features keep using all earlier repeats, which are past information.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "analysis.yaml",
    )
    return parser.parse_args()


def build_model(config: dict, seed: int) -> Pipeline:
    model_config = config["model"]
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=float(model_config["regularization_c"]),
                    max_iter=int(model_config["max_iter"]),
                    tol=float(model_config["tolerance"]),
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )


def event_log_loss(outcome: np.ndarray, probability: np.ndarray) -> np.ndarray:
    probability = np.clip(probability, 1e-12, 1 - 1e-12)
    return -(outcome * np.log(probability) + (1 - outcome) * np.log(1 - probability))


def contrast_summary(
    frame: pd.DataFrame, enhanced: str, comparator: str, draws: int, seed: int
) -> dict:
    outcome = frame["outcome"].to_numpy(dtype=np.float64)
    improvement = event_log_loss(outcome, frame[comparator].to_numpy()) - event_log_loss(
        outcome, frame[enhanced].to_numpy()
    )
    per_learner = (
        pd.DataFrame({"learner_id": frame["learner_id"].to_numpy(), "imp": improvement})
        .groupby("learner_id", sort=False)["imp"]
        .agg(["sum", "size", "mean"])
    )
    sums = per_learner["sum"].to_numpy()
    sizes = per_learner["size"].to_numpy()
    means = per_learner["mean"].to_numpy()
    rng = np.random.default_rng(seed)
    event_draws = np.empty(draws)
    learner_draws = np.empty(draws)
    for draw in range(draws):
        index = rng.integers(0, len(per_learner), len(per_learner))
        event_draws[draw] = sums[index].sum() / sizes[index].sum()
        learner_draws[draw] = means[index].mean()
    return {
        "n_learners": int(len(per_learner)),
        "n_events": int(sizes.sum()),
        "event_weighted": float(sums.sum() / sizes.sum()),
        "event_weighted_ci_low": float(np.quantile(event_draws, 0.025)),
        "event_weighted_ci_high": float(np.quantile(event_draws, 0.975)),
        "learner_weighted": float(means.mean()),
        "learner_weighted_ci_low": float(np.quantile(learner_draws, 0.025)),
        "learner_weighted_ci_high": float(np.quantile(learner_draws, 0.975)),
    }


def classify(row: pd.Series) -> str:
    positives = int(row["event_weighted_ci_low"] > 0) + int(row["learner_weighted_ci_low"] > 0)
    return {2: "supported", 1: "partial", 0: "not_supported"}[positives]


def main() -> None:
    args = parse_args()
    started = time.time()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(config["experiment"]["seed"])
    evaluation_config = config["evaluation"]
    draws = int(evaluation_config["bootstrap_draws"])
    prep_dir = REPO_ROOT / "outputs" / args.dataset / "prep"
    fit_name = "fit" if args.min_gap_days == 0 else f"fit_min_gap_{args.min_gap_days:g}d"
    output_dir = REPO_ROOT / "outputs" / args.dataset / fit_name
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = prep_dir / f"{args.dataset}_task_r_dev_events.csv.gz"

    data = pd.read_csv(input_path, low_memory=False, dtype={"learner_id": str, "item_id": str})
    if data["outer_split"].eq("test").any():
        raise RuntimeError("Development table contains locked test rows.")
    data = data.loc[data["same_item_gap_days"].ge(args.min_gap_days)]
    train = data.loc[data["outer_split"].eq("train")]
    evaluation = data.loc[
        data["outer_split"].eq(evaluation_config["split"])
        & data["phase"].eq(evaluation_config["phase"])
        & data["prospectively_evaluable"].astype(bool)
    ].reset_index(drop=True)
    if set(train["learner_id"]).intersection(evaluation["learner_id"]):
        raise AssertionError("Learner leakage between training and evaluation.")

    predictions = evaluation[["learner_id", "outcome"]].copy()
    metric_rows, coefficient_rows = [], []
    y_eval = evaluation["outcome"].to_numpy()
    for offset, (name, features) in enumerate(FEATURE_SETS.items()):
        model = build_model(config, seed + offset)
        model.fit(train[features], train["outcome"].astype(int))
        probability = model.predict_proba(evaluation[features])[:, 1]
        predictions[name] = probability
        metric_rows.append(
            {
                "model": name,
                "n_events": int(len(y_eval)),
                "log_loss": float(log_loss(y_eval, probability, labels=[0, 1])),
                "brier": float(brier_score_loss(y_eval, probability)),
                "ece_10": float(common.expected_calibration_error(y_eval, probability, 10)),
                "auc": float(roc_auc_score(y_eval, probability)),
            }
        )
        coefficient_rows.extend(
            {"model": name, "feature": feature, "standardized_coefficient": float(value)}
            for feature, value in zip(features, model.named_steps["classifier"].coef_[0])
        )

    volume = predictions.groupby("learner_id")["outcome"].transform("size")
    learner_volume = predictions.groupby("learner_id").size()
    cap = float(np.quantile(learner_volume, float(evaluation_config["sensitivity"]["volume_cap_quantile"])))
    subsets = {"all_learners": predictions, "volume_capped": predictions.loc[volume.le(cap)]}
    contrast_rows = []
    for offset, (contrast, (enhanced, comparator)) in enumerate(CONTRASTS.items()):
        for subset_name, subset in subsets.items():
            row = contrast_summary(subset, enhanced, comparator, draws, seed + 100 + offset)
            row.update({"contrast": contrast, "subset": subset_name})
            contrast_rows.append(row)
    contrasts = pd.DataFrame(contrast_rows)
    contrasts["classification"] = contrasts.apply(classify, axis=1)

    primary = contrasts.loc[
        contrasts["contrast"].eq(evaluation_config["primary_contrast"])
        & contrasts["subset"].eq("all_learners")
    ].iloc[0]
    coefficients = pd.DataFrame(coefficient_rows)
    same_gap_sign = float(
        coefficients.loc[
            coefficients["model"].eq("R3") & coefficients["feature"].eq("same_gap_prior_correct"),
            "standardized_coefficient",
        ].iloc[0]
    )

    paths = {
        "metrics": output_dir / f"{args.dataset}_task_r_metrics.csv",
        "contrasts": output_dir / f"{args.dataset}_task_r_contrasts.csv",
        "coefficients": output_dir / f"{args.dataset}_task_r_coefficients.csv",
        "predictions": output_dir / f"{args.dataset}_validation_suffix_predictions.csv.gz",
    }
    pd.DataFrame(metric_rows).to_csv(paths["metrics"], index=False)
    contrasts.to_csv(paths["contrasts"], index=False)
    coefficients.to_csv(paths["coefficients"], index=False)
    predictions.to_csv(paths["predictions"], index=False, compression="gzip")

    common_path = PROJECT_ROOT / "src" / "common.py"
    manifest = {
        "status": "development_validation",
        "dataset": args.dataset,
        "min_gap_days": args.min_gap_days,
        "dataset_status_at_freeze": config["datasets"][args.dataset]["status"],
        "input": {"path": str(input_path), "sha256": common.sha256_file(input_path)},
        "shared_code": {"path": str(common_path), "sha256": common.sha256_file(common_path)},
        "script_sha256": common.sha256_file(Path(__file__)),
        "config_sha256": common.sha256_file(args.config),
        "counts": {
            "train_events": int(len(train)),
            "train_learners": int(train["learner_id"].nunique()),
            "evaluation_events": int(len(evaluation)),
            "evaluation_learners": int(evaluation["learner_id"].nunique()),
            "volume_cap_events": cap,
            "volume_capped_learners_excluded": int(learner_volume.gt(cap).sum()),
        },
        "primary_decision": {
            "contrast": evaluation_config["primary_contrast"],
            "classification": primary["classification"],
            "same_gap_prior_correct_coefficient_R3": same_gap_sign,
        },
        "software": {"pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "output_hashes": {path.name: common.sha256_file(path) for path in paths.values()},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (output_dir / f"{args.dataset}_task_r_fit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(metric_rows).to_string(index=False))
    print()
    print(contrasts.to_string(index=False))
    print()
    print(json.dumps(manifest["primary_decision"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
