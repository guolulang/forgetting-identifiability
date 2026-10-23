"""WP3: recovery of learner-specific delay slopes under real schedules.

Keeps the real retention-scale rows (learners, items, gaps, prior correctness,
prefix/suffix phases) and replaces outcomes with simulated ones generated from
the R3 offset plus learner effects of known size. Estimation follows R4 v2.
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
from individual_parameter_test_v2 import fit_effects, learner_design  # noqa: E402

TAU_D_GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]


def learner_bootstrap_ci(learners: np.ndarray, gain: np.ndarray, draws: int, seed: int) -> tuple[float, float, float]:
    table = pd.DataFrame({"l": learners, "g": gain}).groupby("l")["g"].mean().to_numpy()
    rng = np.random.default_rng(seed)
    samples = np.array([table[rng.integers(0, len(table), len(table))].mean() for _ in range(draws)])
    return float(table.mean()), float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


class Frame:
    """Pre-computed design for one split, so replicates only redraw outcomes."""

    def __init__(self, frame: pd.DataFrame, offset: np.ndarray):
        self.frame = frame
        self.offset = offset
        self.design, self.codes, self.ids = learner_design(frame)
        self.prefix = frame["phase"].eq("prefix").to_numpy()
        self.suffix = ~self.prefix

    def estimate(self, y: np.ndarray, taus: list[float], rows: np.ndarray | None = None) -> np.ndarray:
        rows = self.prefix if rows is None else rows
        return fit_effects(self.codes[rows], len(self.ids), self.offset[rows], self.design[rows], y[rows],
                           np.asarray(taus, float))

    def suffix_probability(self, beta: np.ndarray) -> np.ndarray:
        s = self.suffix
        return sigmoid(self.offset[s] + np.einsum("ij,ij->i", self.design[s], beta[self.codes[s]]))


def main() -> None:
    started = time.time()
    config = yaml.safe_load((ROOT / "configs" / "analysis.yaml").read_text(encoding="utf-8"))
    settings = config["wp3_recovery_simulation"]
    seed = int(config["experiment"]["seed"])
    datasets = settings["datasets"]
    suffix = ""
    if "--datasets" in sys.argv:
        datasets = [a for a in sys.argv[sys.argv.index("--datasets") + 1:] if not a.startswith("--")]
        suffix = "_" + "_".join(datasets)
    rows, scale_reference = [], {}
    for dataset in datasets:
        dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                          dtype={"learner_id": str, "item_id": str}, low_memory=False)
        data = dev.loc[dev["same_item_gap_days"].ge(1.0)].reset_index(drop=True)
        train_df = data.loc[data["outer_split"].eq("train")].reset_index(drop=True)
        val_df = data.loc[data["outer_split"].eq("validation") & data["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
        features = FEATURE_SETS["R3"]
        model = build_model(config, seed + 3)
        model.fit(train_df[features], train_df["outcome"].astype(int))
        index = features.index("same_gap_prior_correct")
        scale_reference[dataset] = float(
            model.named_steps["classifier"].coef_[0][index] / model.named_steps["scaler"].scale_[index]
        )

        def logit(frame: pd.DataFrame) -> np.ndarray:
            p = np.clip(model.predict_proba(frame[features])[:, 1], 1e-12, 1 - 1e-12)
            return np.log(p / (1 - p))

        train, val = Frame(train_df, logit(train_df)), Frame(val_df, logit(val_df))
        level = settings["true_level_sd"][dataset]
        sd_a, sd_c = float(level["a"]), float(level["c"])

        # Validation prefix split halves and per-learner counts (fixed across replicates).
        val_prefix_rows = np.where(val.prefix)[0]
        half = np.zeros(len(val_df), dtype=int)
        half[val_prefix_rows] = val_df.loc[val.prefix].groupby("learner_id").cumcount().to_numpy() % 2
        pc_prefix = val.prefix & val_df["prior_correct"].eq(1).to_numpy()
        n_pc = np.bincount(val.codes[pc_prefix], minlength=len(val.ids))
        n_pc_half = np.stack([np.bincount(val.codes[pc_prefix & (half == h)], minlength=len(val.ids)) for h in (0, 1)]).min(0)

        for sigma_d in settings["sigma_d_grid"]:
            for replicate in range(int(settings["replicates"])):
                rng = np.random.default_rng([seed, int(sigma_d * 1000), replicate, len(dataset)])
                truths = {}
                outcomes = {}
                for name, part in (("train", train), ("val", val)):
                    effects = np.column_stack([
                        rng.normal(0, sd_a, len(part.ids)),
                        rng.normal(0, sd_c, len(part.ids)),
                        rng.normal(0, sigma_d, len(part.ids)) if sigma_d > 0 else np.zeros(len(part.ids)),
                    ])
                    eta = part.offset + np.einsum("ij,ij->i", part.design, effects[part.codes])
                    outcomes[name] = rng.binomial(1, sigmoid(eta)).astype(float)
                    truths[name] = effects

                # Tune tau_d on training learners' suffix.
                y_train_suffix = outcomes["train"][train.suffix]
                losses = []
                for tau_d in TAU_D_GRID:
                    beta = train.estimate(outcomes["train"], [sd_a, sd_c, tau_d])
                    losses.append(event_loss(y_train_suffix, train.suffix_probability(beta)).mean())
                tau_d_hat = TAU_D_GRID[int(np.argmin(losses))]

                # Validation: R4a vs R4b on suffix; recovery from prefix.
                y_val = outcomes["val"]
                beta_a = val.estimate(y_val, [sd_a, sd_c, 0.0])
                beta_b = val.estimate(y_val, [sd_a, sd_c, tau_d_hat])
                y_suffix = y_val[val.suffix]
                gain = event_loss(y_suffix, val.suffix_probability(beta_a)) - event_loss(y_suffix, val.suffix_probability(beta_b))
                learner_gain, ci_low, ci_high = learner_bootstrap_ci(
                    val.codes[val.suffix], gain, 1000, seed + replicate)
                record = {
                    "dataset": dataset, "sigma_d": sigma_d, "replicate": replicate, "tau_d_selected": tau_d_hat,
                    "event_gain": float(gain.mean()), "learner_gain": learner_gain,
                    "learner_gain_ci_low": ci_low, "learner_gain_ci_high": ci_high,
                    "detected": bool(tau_d_hat > 0 and ci_low > 0),
                }
                # Recovery uses an estimate with a positive slope prior even if tuning chose 0,
                # so recovery reflects the information in the data; reported separately.
                beta_recovery = beta_b if tau_d_hat > 0 else val.estimate(y_val, [sd_a, sd_c, 0.5])
                for minimum in (5, 10, 20):
                    keep = n_pc >= minimum
                    record[f"n_learners_min{minimum}"] = int(keep.sum())
                    record[f"recovery_spearman_min{minimum}"] = (
                        float(spearmanr(beta_recovery[keep, 2], truths["val"][keep, 2])[0])
                        if sigma_d > 0 and keep.sum() >= 20 else float("nan"))
                # Split-half reliability (min 10 prior-correct per half), comparable to the observed value.
                tau_split = tau_d_hat if tau_d_hat > 0 else 0.5
                halves = [val.estimate(y_val, [sd_a, sd_c, tau_split], rows=val.prefix & (half == h))[:, 2] for h in (0, 1)]
                keep = n_pc_half >= 10
                record["split_half_spearman_min10"] = (
                    float(spearmanr(halves[0][keep], halves[1][keep])[0]) if keep.sum() >= 20 else float("nan"))
                rows.append(record)
                print(f"{dataset} sigma_d={sigma_d} rep={replicate} tau_d={tau_d_hat} "
                      f"learner_gain={learner_gain:+.5f} [{ci_low:+.5f},{ci_high:+.5f}] "
                      f"rec10={record['recovery_spearman_min10']:.3f} split10={record['split_half_spearman_min10']:.3f}",
                      flush=True)

    out_dir = ROOT / "outputs" / "wp3_recovery"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / f"wp3_replicates{suffix}.csv", index=False)
    summary = results.groupby(["dataset", "sigma_d"]).agg(
        detection_rate=("detected", "mean"),
        tau_d_selected_median=("tau_d_selected", "median"),
        learner_gain_median=("learner_gain", "median"),
        recovery_spearman_min5=("recovery_spearman_min5", "median"),
        recovery_spearman_min10=("recovery_spearman_min10", "median"),
        recovery_spearman_min20=("recovery_spearman_min20", "median"),
        split_half_spearman_min10=("split_half_spearman_min10", "median"),
        n_learners_min10=("n_learners_min10", "first"),
    ).reset_index()
    summary.to_csv(out_dir / f"wp3_summary{suffix}.csv", index=False)
    manifest = {
        "population_slope_reference_unstandardised": scale_reference,
        "config_sha256": common.sha256_file(ROOT / "configs" / "analysis.yaml"),
        "script_sha256": common.sha256_file(Path(__file__)),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out_dir / f"wp3_manifest{suffix}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
