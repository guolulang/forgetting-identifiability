"""Designed variation in review timing: could learner-specific delay slopes be recovered
if part of the reviews were assigned to contrasting delays?

Same rows, generative model, estimation, and metrics as wp3_recovery_simulation.py
(EdNet random sample). For each design share f, a random share f of the prior-correct
retention-scale targets receive a same-item gap of 1 or 30 days with equal probability;
the R3 offset is recomputed with the new gaps, so the population delay effect acts on
the assigned delays. The real schedule (f = 0) is the reference from the WP3 run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from fit_evaluate_task_r import FEATURE_SETS, build_model  # noqa: E402
from individual_parameter_test import event_loss, sigmoid  # noqa: E402
from wp3_recovery_simulation import TAU_D_GRID, Frame, learner_bootstrap_ci  # noqa: E402


def assign_delays(frame: pd.DataFrame, share: float, days: list[float], rng: np.random.Generator) -> pd.DataFrame:
    """Give a random share of prior-correct targets a short or long same-item gap."""
    frame = frame.copy()
    pc_rows = np.where(frame["prior_correct"].to_numpy() == 1)[0]
    chosen = pc_rows[rng.random(len(pc_rows)) < share]
    new_gap = np.where(rng.random(len(chosen)) < 0.5, days[0], days[1])
    frame.loc[frame.index[chosen], "same_item_gap_days"] = new_gap
    log_gap = np.log1p(frame["same_item_gap_days"].to_numpy())
    pc = frame["prior_correct"].to_numpy()
    frame["same_gap_prior_correct"] = log_gap * pc
    frame["same_gap_prior_incorrect"] = log_gap * (1 - pc)
    return frame


def main() -> None:
    started = time.time()
    config = yaml.safe_load((ROOT / "configs" / "analysis.yaml").read_text(encoding="utf-8"))
    settings = config["designed_variation_simulation"]
    wp3 = config["wp3_recovery_simulation"]
    seed = int(config["experiment"]["seed"])
    dataset = settings["dataset"]
    days = [float(d) for d in settings["short_long_days"]]

    dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                      dtype={"learner_id": str, "item_id": str}, low_memory=False)
    data = dev.loc[dev["same_item_gap_days"].ge(1.0)].reset_index(drop=True)
    train_real = data.loc[data["outer_split"].eq("train")].reset_index(drop=True)
    val_real = data.loc[data["outer_split"].eq("validation") & data["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
    features = FEATURE_SETS["R3"]
    model = build_model(config, seed + 3)
    model.fit(train_real[features], train_real["outcome"].astype(int))  # population model fitted on real data

    def logit(frame: pd.DataFrame) -> np.ndarray:
        p = np.clip(model.predict_proba(frame[features])[:, 1], 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))

    level = wp3["true_level_sd"][dataset]
    sd_a, sd_c = float(level["a"]), float(level["c"])
    rows = []
    for share in settings["design_shares"]:
        design_rng = np.random.default_rng([seed, 7, int(share * 1000)])
        train_df = assign_delays(train_real, share, days, design_rng)
        val_df = assign_delays(val_real, share, days, design_rng)
        train, val = Frame(train_df, logit(train_df)), Frame(val_df, logit(val_df))

        val_prefix_rows = np.where(val.prefix)[0]
        half = np.zeros(len(val_df), dtype=int)
        half[val_prefix_rows] = val_df.loc[val.prefix].groupby("learner_id").cumcount().to_numpy() % 2
        pc_prefix = val.prefix & val_df["prior_correct"].eq(1).to_numpy()
        n_pc = np.bincount(val.codes[pc_prefix], minlength=len(val.ids))
        n_pc_half = np.stack([np.bincount(val.codes[pc_prefix & (half == h)], minlength=len(val.ids))
                              for h in (0, 1)]).min(0)
        sd_x = float(pd.Series(val.design[pc_prefix, 2]).groupby(val.codes[pc_prefix]).std().median())

        for sigma_d in settings["sigma_d_grid"]:
            for replicate in range(int(settings["replicates"])):
                rng = np.random.default_rng([seed, int(sigma_d * 1000), replicate, int(share * 1000), 11])
                truths, outcomes = {}, {}
                for name, part in (("train", train), ("val", val)):
                    effects = np.column_stack([
                        rng.normal(0, sd_a, len(part.ids)),
                        rng.normal(0, sd_c, len(part.ids)),
                        rng.normal(0, sigma_d, len(part.ids)) if sigma_d > 0 else np.zeros(len(part.ids)),
                    ])
                    eta = part.offset + np.einsum("ij,ij->i", part.design, effects[part.codes])
                    outcomes[name] = rng.binomial(1, sigmoid(eta)).astype(float)
                    truths[name] = effects

                y_train_suffix = outcomes["train"][train.suffix]
                losses = []
                for tau_d in TAU_D_GRID:
                    beta = train.estimate(outcomes["train"], [sd_a, sd_c, tau_d])
                    losses.append(event_loss(y_train_suffix, train.suffix_probability(beta)).mean())
                tau_d_hat = TAU_D_GRID[int(np.argmin(losses))]

                y_val = outcomes["val"]
                beta_a = val.estimate(y_val, [sd_a, sd_c, 0.0])
                beta_b = val.estimate(y_val, [sd_a, sd_c, tau_d_hat])
                y_suffix = y_val[val.suffix]
                gain = (event_loss(y_suffix, val.suffix_probability(beta_a))
                        - event_loss(y_suffix, val.suffix_probability(beta_b)))
                learner_gain, ci_low, ci_high = learner_bootstrap_ci(val.codes[val.suffix], gain, 1000, seed + replicate)
                record = {
                    "dataset": dataset, "design_share": share, "sigma_d": sigma_d, "replicate": replicate,
                    "tau_d_selected": tau_d_hat, "learner_gain": learner_gain,
                    "learner_gain_ci_low": ci_low, "learner_gain_ci_high": ci_high,
                    "detected": bool(tau_d_hat > 0 and ci_low > 0),
                    "median_within_learner_sd_x": sd_x,
                }
                beta_recovery = beta_b if tau_d_hat > 0 else val.estimate(y_val, [sd_a, sd_c, 0.5])
                for minimum in (5, 10, 20):
                    keep = n_pc >= minimum
                    record[f"n_learners_min{minimum}"] = int(keep.sum())
                    record[f"recovery_spearman_min{minimum}"] = (
                        float(spearmanr(beta_recovery[keep, 2], truths["val"][keep, 2])[0])
                        if sigma_d > 0 and keep.sum() >= 20 else float("nan"))
                tau_split = tau_d_hat if tau_d_hat > 0 else 0.5
                halves = [val.estimate(y_val, [sd_a, sd_c, tau_split], rows=val.prefix & (half == h))[:, 2]
                          for h in (0, 1)]
                keep = n_pc_half >= 10
                record["split_half_spearman_min10"] = (
                    float(spearmanr(halves[0][keep], halves[1][keep])[0]) if keep.sum() >= 20 else float("nan"))
                rows.append(record)
                print(f"share={share} sigma_d={sigma_d} rep={replicate} tau_d={tau_d_hat} "
                      f"gain={learner_gain:+.5f} [{ci_low:+.5f},{ci_high:+.5f}] "
                      f"rec10={record['recovery_spearman_min10']:.3f} split10={record['split_half_spearman_min10']:.3f} "
                      f"sd_x={sd_x:.2f}", flush=True)

    out_dir = ROOT / "outputs" / "designed_variation"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "designed_variation_replicates.csv", index=False)
    summary = results.groupby(["design_share", "sigma_d"]).agg(
        detection_rate=("detected", "mean"),
        recovery_spearman_min10=("recovery_spearman_min10", "median"),
        recovery_spearman_min20=("recovery_spearman_min20", "median"),
        split_half_spearman_min10=("split_half_spearman_min10", "median"),
        learner_gain_median=("learner_gain", "median"),
        median_within_learner_sd_x=("median_within_learner_sd_x", "first"),
        n_learners_min10=("n_learners_min10", "first"),
    ).reset_index()
    summary.to_csv(out_dir / "designed_variation_summary.csv", index=False)
    manifest = {
        "config_sha256": common.sha256_file(ROOT / "configs" / "analysis.yaml"),
        "script_sha256": common.sha256_file(Path(__file__)),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out_dir / "designed_variation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
