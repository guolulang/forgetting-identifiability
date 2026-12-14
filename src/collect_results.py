"""Collect the summary results reported in the paper from outputs/ into results/.

Analyses that were run per dataset write one file per run (for example
`temporal_reliability_ednet_pop.json`). This script merges them by dataset key,
with later files (sorted by name) taking precedence, and writes small CSV/JSON
files that are tracked in the repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RES = ROOT / "results"
DATASETS = ["ednet_pop", "ednet", "assistments", "duolingo"]
LABEL = {"ednet_pop": "EdNet sample", "ednet": "EdNet legacy cohort", "assistments": "ASSISTments",
         "duolingo": "Duolingo"}


def scrub(value):
    """Replace absolute local paths by file names so that results/ holds no machine-specific paths."""
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, str) and (value[1:3] in (":\\", ":/") or value.startswith("/")):
        return Path(value).name
    return value


def write_json(name: str, data: dict) -> None:
    (RES / name).write_text(json.dumps(scrub(data), indent=2), encoding="utf-8")


def merge_json(folder: str, prefix: str) -> dict:
    merged, sources = {}, {}
    for path in sorted((OUT / folder).glob(f"{prefix}*.json")):
        data = json.loads(path.read_text())
        for key, value in data.items():
            if key in DATASETS:
                merged[key] = value
                sources[key] = path.name
            elif key == "decisions":
                for name, decision in value.items():
                    merged.setdefault("decisions", {})[name] = decision
                    sources[name] = path.name
    merged["source_files"] = sources
    return merged


def concat_csv(folder: str, pattern: str, dataset_from_name: bool = False) -> pd.DataFrame:
    frames = []
    for path in sorted((OUT / folder).glob(pattern)):
        frame = pd.read_csv(path)
        if dataset_from_name:
            frame.insert(0, "dataset", path.name.split("_tuning")[0].split("_item")[0])
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    if "dataset" in out and "sigma_d" in out:
        keys = ["dataset", "sigma_d"] + (["replicate"] if "replicate" in out else [])
        out = out.drop_duplicates(keys, keep="last")
    return out


def data_summary() -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        prep = OUT / dataset / "prep"
        if not prep.exists():
            continue
        cols = ["learner_id", "outcome", "same_item_gap_days"]
        data = pd.concat([pd.read_csv(prep / f"{dataset}_task_r_{part}.csv.gz", usecols=cols,
                                      dtype={"learner_id": str}) for part in ("dev_events", "test_locked")])
        rows.append({"dataset": dataset, "label": LABEL[dataset],
                     "learners_with_repeats": data["learner_id"].nunique(), "repeat_targets": len(data),
                     "share_gap_ge_1d": round(data["same_item_gap_days"].ge(1).mean(), 4),
                     "accuracy": round(data["outcome"].mean(), 4),
                     "median_gap_days": round(data["same_item_gap_days"].median(), 4)})
    return pd.DataFrame(rows)


def ednet_accuracy_by_delay() -> pd.DataFrame:
    dev = pd.read_csv(OUT / "ednet_pop" / "prep" / "ednet_pop_task_r_dev_events.csv.gz",
                      usecols=["outer_split", "phase", "prospectively_evaluable", "same_item_gap_days",
                               "prior_correct", "outcome"], low_memory=False)
    part = dev.loc[dev["outer_split"].eq("validation") & dev["phase"].eq("suffix")
                   & dev["prospectively_evaluable"].astype(bool)]
    edges = [0, 1 / 24, 1, 7, 30, 90, 180.0001]
    names = ["<1 h", "1 h-1 d", "1-7 d", "7-30 d", "30-90 d", "90-180 d"]
    part = part.assign(band=pd.cut(part["same_item_gap_days"], edges, labels=names, right=False))
    table = part.groupby(["prior_correct", "band"], observed=True)["outcome"].agg(["mean", "size"]).reset_index()
    return table.rename(columns={"mean": "accuracy", "size": "n_targets"})


def task_r_tables() -> dict[str, pd.DataFrame]:
    tables = {}
    for kind in ("metrics", "contrasts", "coefficients"):
        frames = []
        for dataset in DATASETS:
            for scope, folder in (("full_range", "fit"), ("retention_scale", "fit_min_gap_1d")):
                path = OUT / dataset / folder / f"{dataset}_task_r_{kind}.csv"
                if path.exists():
                    frame = pd.read_csv(path)
                    frame.insert(0, "scope", scope)
                    frame.insert(0, "dataset", dataset)
                    frames.append(frame)
        tables[kind] = pd.concat(frames, ignore_index=True)
    return tables


def collect_extended() -> None:
    """Extended simulations and robustness analyses (analysis log entries 19 and 20)."""
    extended = OUT / "revision_extended_simulation"
    if extended.exists():
        for name, target in (("replicates.csv", "extended_simulation_replicates.csv"),
                             ("summary.csv", "extended_simulation_summary.csv")):
            (RES / target).write_bytes((extended / name).read_bytes())
        manifest = json.loads((extended / "manifest.json").read_text())
        write_json("extended_simulation_manifest.json", {key: manifest[key] for key in ("config_sha256", "script_sha256")})
    robustness = OUT / "revision_reliability_robustness"
    if robustness.exists():
        write_json("reliability_robustness.json",
                   {path.stem: json.loads(path.read_text()) for path in sorted(robustness.glob("*.json"))})


def main() -> None:
    RES.mkdir(exist_ok=True)
    collect_extended()
    data_summary().to_csv(RES / "data_summary.csv", index=False)
    for name in ("coverage_summary.json", "selection_function.csv"):
        (RES / name).write_bytes((OUT / "coverage" / name).read_bytes())
    for kind, table in task_r_tables().items():
        table.to_csv(RES / f"task_r_validation_{kind}.csv", index=False)

    audit = OUT / "audit"
    for name in ("task_r_integrity_audit.csv", "gain_by_same_item_gap.csv",
                 "ednet_pop_gain_by_quartile_diagnostics.csv", "ednet_pop_gain_by_quartile_gap_prior.csv"):
        if (audit / name).exists():
            (RES / name).write_bytes((audit / name).read_bytes())

    gradient_v1 = OUT / "opportunity_gradient"
    if gradient_v1.exists():
        (RES / "opportunity_gradient_v1_decision.json").write_bytes(
            (gradient_v1 / "opportunity_gradient_decision.json").read_bytes())
        (RES / "opportunity_gradient_v1_bins.csv").write_bytes(
            (gradient_v1 / "gain_by_opportunity_quartile.csv").read_bytes())
    decisions, quartiles = {}, []
    for folder in sorted(OUT.glob("opportunity_gradient_v2*")):
        decisions.update(json.loads((folder / "opportunity_gradient_v2_decision.json").read_text())["decisions"])
        quartiles.append(pd.read_csv(folder / "gain_by_learner_quartile.csv"))
    write_json("opportunity_gradient_v2_decision.json", decisions)
    pd.concat(quartiles, ignore_index=True).drop_duplicates(["dataset", "learner_quartile"], keep="last").to_csv(
        RES / "opportunity_gradient_v2_quartiles.csv", index=False)

    write_json("learner_effects_v1.json", merge_json("individual_parameter_test", "individual_parameter_decision"))
    diagnostics = OUT / "individual_parameter_test" / "individual_parameter_diagnostics.json"
    if diagnostics.exists():
        (RES / "learner_effects_v1_diagnostics.json").write_bytes(diagnostics.read_bytes())
    write_json("learner_effects_v2.json", merge_json("individual_parameter_test_v2", "individual_parameter_v2_decision"))
    concat_csv("individual_parameter_test_v2", "*_tuning.csv", True).to_csv(
        RES / "learner_effects_v2_tuning.csv", index=False)
    write_json("item_vs_learner.json", merge_json("who_vs_what", "who_vs_what_decision"))
    concat_csv("who_vs_what", "*_item_tuning.csv", True).to_csv(RES / "item_effects_tuning.csv", index=False)
    write_json("temporal_reliability.json", merge_json("temporal_reliability", "temporal_reliability"))
    concat_csv("wp3_recovery", "wp3_replicates*.csv").to_csv(RES / "recovery_simulation_replicates.csv", index=False)
    concat_csv("wp3_recovery", "wp3_summary*.csv").to_csv(RES / "recovery_simulation_summary.csv", index=False)
    designed = OUT / "designed_variation"
    if designed.exists():
        for name in ("designed_variation_replicates.csv", "designed_variation_summary.csv"):
            (RES / name).write_bytes((designed / name).read_bytes())
    write_json("test_evaluation.json", merge_json("test_confirmation", "test_confirmation"))
    write_json("dry_run_on_validation.json", merge_json("test_confirmation", "dry_run_validation"))
    ednet_accuracy_by_delay().to_csv(RES / "ednet_accuracy_by_delay.csv", index=False)

    manifests = {path.stem: json.loads(path.read_text()) for path in sorted((OUT / "events").glob("*manifest.json"))}
    for dataset in DATASETS:
        path = OUT / dataset / "prep" / f"{dataset}_task_r_prep_manifest.json"
        if path.exists():
            manifests[path.stem] = json.loads(path.read_text())
    write_json("build_manifests.json", manifests)
    print("\n".join(sorted(p.name for p in RES.iterdir())))


if __name__ == "__main__":
    main()
