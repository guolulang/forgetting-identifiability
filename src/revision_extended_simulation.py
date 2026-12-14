"""Extended recovery and designed-variation simulations (analysis log entry 19).

Same rows, generative model, estimation, and metrics as wp3_recovery_simulation.py and
designed_variation_simulation.py, with 20 replicates, a finer sigma grid, further
short/long delay pairs, and pairwise concordance between estimated and true slopes.
Seeds follow the original scripts, so the first five replicates of each original
condition reproduce the original runs. Work is split into chunks of replicates that
run in parallel; each worker builds the design for its condition once.

    python src/revision_extended_simulation.py --workers 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import kendalltau, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
from designed_variation_simulation import assign_delays  # noqa: E402
from fit_evaluate_task_r import FEATURE_SETS, build_model  # noqa: E402
from individual_parameter_test import event_loss, sigmoid  # noqa: E402
from wp3_recovery_simulation import TAU_D_GRID, Frame, learner_bootstrap_ci  # noqa: E402

OUT = ROOT / "outputs" / "revision_extended_simulation"


def load(dataset: str, config: dict):
    seed = int(config["experiment"]["seed"])
    dev = pd.read_csv(ROOT / "outputs" / dataset / "prep" / f"{dataset}_task_r_dev_events.csv.gz",
                      dtype={"learner_id": str, "item_id": str}, low_memory=False)
    data = dev.loc[dev["same_item_gap_days"].ge(1.0)].reset_index(drop=True)
    if data["outer_split"].eq("test").any():
        raise RuntimeError("Locked test rows present.")
    train = data.loc[data["outer_split"].eq("train")].reset_index(drop=True)
    val = data.loc[data["outer_split"].eq("validation") & data["prospectively_evaluable"].astype(bool)].reset_index(drop=True)
    features = FEATURE_SETS["R3"]
    model = build_model(config, seed + 3)
    model.fit(train[features], train["outcome"].astype(int))

    def logit(frame: pd.DataFrame) -> np.ndarray:
        p = np.clip(model.predict_proba(frame[features])[:, 1], 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))

    return train, val, logit


def run_chunk(job: dict, reps: list[int]) -> list[dict]:
    config = yaml.safe_load((ROOT / "configs" / "analysis.yaml").read_text(encoding="utf-8"))
    seed = int(config["experiment"]["seed"])
    dataset = job["dataset"]
    level = config["wp3_recovery_simulation"]["true_level_sd"][dataset]
    sd_a, sd_c = float(level["a"]), float(level["c"])
    train_df, val_df, logit = load(dataset, config)
    if job["kind"] == "design":
        share, days = job["share"], [float(d) for d in job["days"]]
        design_seed = [seed, 7, int(share * 1000)] if days == [1.0, 30.0] else [seed, 7, int(share * 1000), int(days[0]), int(days[1])]
        design_rng = np.random.default_rng(design_seed)
        train_df = assign_delays(train_df, share, days, design_rng)
        val_df = assign_delays(val_df, share, days, design_rng)
    train, val = Frame(train_df, logit(train_df)), Frame(val_df, logit(val_df))

    half = np.zeros(len(val_df), dtype=int)
    half[np.where(val.prefix)[0]] = val_df.loc[val.prefix].groupby("learner_id").cumcount().to_numpy() % 2
    pc_prefix = val.prefix & val_df["prior_correct"].eq(1).to_numpy()
    n_pc = np.bincount(val.codes[pc_prefix], minlength=len(val.ids))
    n_pc_half = np.stack([np.bincount(val.codes[pc_prefix & (half == h)], minlength=len(val.ids)) for h in (0, 1)]).min(0)
    sd_x = float(pd.Series(val.design[pc_prefix, 2]).groupby(val.codes[pc_prefix]).std().median())

    rows = []
    for sigma_d, replicate in reps:
        if job["kind"] == "recovery":
            rng = np.random.default_rng([seed, int(sigma_d * 1000), replicate, len(dataset)])
        else:
            base = [seed, int(sigma_d * 1000), replicate, int(job["share"] * 1000), 11]
            if [float(d) for d in job["days"]] != [1.0, 30.0]:
                base += [int(job["days"][0]), int(job["days"][1])]
            rng = np.random.default_rng(base)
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
        gain = event_loss(y_suffix, val.suffix_probability(beta_a)) - event_loss(y_suffix, val.suffix_probability(beta_b))
        learner_gain, ci_low, ci_high = learner_bootstrap_ci(val.codes[val.suffix], gain, 1000, seed + replicate)
        record = {**{k: v for k, v in job.items() if k != "days"},
                  "days": "-".join(str(d) for d in job.get("days", [])),
                  "sigma_d": sigma_d, "replicate": replicate, "tau_d_selected": tau_d_hat,
                  "learner_gain": learner_gain, "learner_gain_ci_low": ci_low, "learner_gain_ci_high": ci_high,
                  "detected": bool(tau_d_hat > 0 and ci_low > 0), "median_within_learner_sd_x": sd_x}
        beta_recovery = beta_b if tau_d_hat > 0 else val.estimate(y_val, [sd_a, sd_c, 0.5])
        for minimum in (5, 10, 20):
            keep = n_pc >= minimum
            record[f"n_learners_min{minimum}"] = int(keep.sum())
            ok = sigma_d > 0 and keep.sum() >= 20
            record[f"recovery_spearman_min{minimum}"] = (
                float(spearmanr(beta_recovery[keep, 2], truths["val"][keep, 2])[0]) if ok else float("nan"))
            if minimum == 10:
                record["concordance_min10"] = (
                    float((1 + kendalltau(beta_recovery[keep, 2], truths["val"][keep, 2])[0]) / 2) if ok else float("nan"))
        tau_split = tau_d_hat if tau_d_hat > 0 else 0.5
        halves = [val.estimate(y_val, [sd_a, sd_c, tau_split], rows=val.prefix & (half == h))[:, 2] for h in (0, 1)]
        keep = n_pc_half >= 10
        record["split_half_spearman_min10"] = (
            float(spearmanr(halves[0][keep], halves[1][keep])[0]) if keep.sum() >= 20 else float("nan"))
        rows.append(record)
        print(f"{job['kind']} {dataset} {job.get('share', '')} {job.get('days', '')} sigma={sigma_d} rep={replicate} "
              f"tau={tau_d_hat} rec10={record['recovery_spearman_min10']:.3f}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=10)
    args = parser.parse_args()
    started = time.time()
    config_path = ROOT / "configs" / "analysis.yaml"
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))["revision_extended_simulation"]
    jobs = []
    rec = settings["recovery"]
    for dataset in rec["datasets"]:
        jobs.append(({"kind": "recovery", "dataset": dataset},
                     [(s, r) for s in rec["sigma_d_grid"] for r in range(rec["replicates"])]))
    dv = settings["designed_variation"]
    for design in dv["designs"]:
        jobs.append(({"kind": "design", "dataset": dv["dataset"], "share": design["share"], "days": design["days"]},
                     [(s, r) for s in dv["sigma_d_grid"] for r in range(dv["replicates"])]))
    tasks = [(job, reps[i:i + args.chunk]) for job, reps in jobs for i in range(0, len(reps), args.chunk)]
    # Long EdNet chunks first so the pool finishes evenly.
    tasks.sort(key=lambda t: t[0]["dataset"] != "ednet_pop")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_chunk, job, reps) for job, reps in tasks]
        for n, future in enumerate(as_completed(futures), 1):
            rows += future.result()
            pd.DataFrame(rows).to_csv(OUT / "replicates_partial.csv", index=False)
            print(f"== chunk {n}/{len(futures)} done, {time.time() - started:.0f} s", flush=True)
    results = pd.DataFrame(rows).sort_values(["kind", "dataset", "share", "days", "sigma_d", "replicate"], na_position="first")
    results.to_csv(OUT / "replicates.csv", index=False)
    keys = ["kind", "dataset", "share", "days", "sigma_d"]
    results["share"] = results["share"].fillna(0.0)
    summary = results.groupby(keys, dropna=False).agg(
        n_replicates=("replicate", "size"),
        detection_rate=("detected", "mean"),
        recovery_spearman_min10=("recovery_spearman_min10", "median"),
        recovery_q25=("recovery_spearman_min10", lambda s: s.quantile(0.25)),
        recovery_q75=("recovery_spearman_min10", lambda s: s.quantile(0.75)),
        recovery_spearman_min20=("recovery_spearman_min20", "median"),
        concordance_min10=("concordance_min10", "median"),
        split_half_spearman_min10=("split_half_spearman_min10", "median"),
        learner_gain_median=("learner_gain", "median"),
        median_within_learner_sd_x=("median_within_learner_sd_x", "first"),
        n_learners_min10=("n_learners_min10", "first"),
    ).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "replicates_partial.csv").unlink(missing_ok=True)
    manifest = {"config_sha256": common.sha256_file(config_path), "script_sha256": common.sha256_file(Path(__file__)),
                "elapsed_seconds": round(time.time() - started, 1), "workers": args.workers}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
