# Analysis log

This log records, in order, when each analysis was specified relative to when its results were seen. Before each analysis was run, the configuration section that defines it and the SHA-256 hashes of the relevant scripts were written to a registration record. The hashes below refer to the development copies of the files at that time; the released scripts differ from those copies in file paths and comments, in the timestamp-parsing correction of entry 16, and in optional `--datasets` arguments for running subsets. `MANIFEST.sha256` gives the hashes of the released files.

Times are local (UTC+8).

| # | Registered | Analysis | Status when registered |
|---|---|---|---|
| 1 | 2026-10-11 22:15 | Task R, ASSISTments and EdNet legacy cohort: models R0-R3, contrasts, aggregations, decision rules (config sections `data`, `model`, `evaluation`) | Before any EdNet result. ASSISTments validation results had already been inspected, so the learner-weighted aggregation is post hoc for ASSISTments. |
| 2 | 2026-10-11 22:59 | Correction of the learner-history feature to use strictly earlier timestamps | Found by the integrity audit (`src/audit_task_r.py`); results before and after the correction were kept. Decision rules unchanged. |
| 3 | 2026-10-11 23:20 | Retention-scale Task R (same-item gap of at least one day) | Proposed after inspecting the decomposition of the full-range gain by gap band. Post hoc. The one-day threshold was fixed at this point. |
| 4 | 2026-10-11 23:43 | Opportunity-gradient test, version 1 (bins of events) | Before running. |
| 5 | 2026-10-11 23:51 | Opportunity-gradient test, version 2 (learner quartiles) | After version 1, to correct its low power (10 learners in the top EdNet bin). Both versions reported. |
| 6 | 2026-10-12 00:14 | EdNet random-sample replication (12.5% of learner files, no activity filter) with the existing Task R and gradient rules | Before any result on this sample. |
| 7 | 2026-10-12 07:03 | Learner-specific effects, version 1 (globally centered slope) | Before running. |
| 8 | 2026-10-12 07:20 | Learner-specific effects, version 2 (within-learner slope, learner post-correct shift) | After diagnostics of version 1 showed the slope was confounded with learner level. Both versions reported. |
| 9 | 2026-10-12 08:02 | Recovery simulation | Before running. |
| 10 | 2026-10-12 09:06 | Duolingo dataset mapping and analyses with the existing rules | Before any Duolingo outcome was modeled. |
| 11 | 2026-10-12 09:18 | Item-versus-learner ("what versus who") comparison | Before running. |
| 12 | 2026-10-12 11:18 | Revision of the item-versus-learner decision rule to make learner weighting primary | After the EdNet and ASSISTments results. Both versions reported. |
| 13 | 2026-10-12 11:46 | Single evaluation on test learners | Tuning copied from the validation stage; a dry run on ASSISTments, with validation learners standing in for test learners, reproduced the ASSISTments validation results before the test learners were scored. |
| 14 | 2026-10-12 17:53 | Early-late stability of learner effects | Added after the main analyses for comparison with Sense et al. (2016). Descriptive; no decision rule. |
| 15 | 2026-10-14 11:21 | EdNet legacy cohort rebuilt from the raw KT1 logs | The legacy cohort had been analyzed from a preprocessed event file in which some attempts were missing, which shortened a number of adjacent gaps. The rebuilt table has the same targets, labels, and same-item gaps; adjacent gaps were corrected. All legacy-cohort analyses were rerun; log losses changed in the sixth decimal place and every reported figure was unchanged. |
| 16 | 2026-10-14 | Correction of timestamp parsing in `src/prepare_task_r.py`; full rerun of the EdNet analyses | Found while releasing the code, after the test evaluation. See "Corrections after the test evaluation" below. |
| 17 | 2026-10-23 15:33 | Designed-variation simulation (config section `designed_variation_simulation`, `src/designed_variation_simulation.py`; config SHA-256 fe69bcad..., script SHA-256 ebe2c1ba...) | Added after all other results had been seen, to ask whether contrasting review delays would make learner slopes recoverable. Registered with its decision rule before it was run. Simulation only; no learner data are re-analyzed. Outcome: all three designs met the rule; with a quarter of the prior-correct reviews assigned to 1 or 30 days, median rank recovery at sigma_d = 0.5 was 0.61 (real schedule 0.39), with no detection at sigma_d = 0. |
| 18 | 2026-10-23 | Integrity audit extended to the EdNet random sample and Duolingo, with a row-count check that every event-table target inside the primary definition (0 < gap <= 180 days) reaches the modeling tables (`src/audit_task_r.py`, SHA-256 4c87d53d...) | The audit had been specified for ASSISTments and the EdNet legacy cohort; the extension was made before submission, after all results were known. Checks only; no model was refitted. Outcome: every check passed in all four datasets (`results/task_r_integrity_audit.csv`). For Duolingo, the gap and raw-log checks are not available because its event table was built outside this repository. |
| 19 | 2026-12-14 | Extended recovery and designed-variation simulations (config section `revision_extended_simulation`, `src/revision_extended_simulation.py`): 20 replicates, finer sigma grid, other delay pairs | Registered before running; post hoc (exploratory). |
| 20 | 2026-12-14 | Reliability metrics (Spearman-Brown, ICC) and robustness of learner slopes to delay coding, a boosted population model, and half-life regression (config section `revision_reliability_and_robustness`, `src/revision_reliability_robustness.py`) | Registered before running; post hoc (exploratory). Validation learners only. |

## Corrections after the test evaluation

Entry 16. The modeling-table builder parsed target timestamps with a format inferred from the first rows. EdNet timestamps that fall exactly on a whole second are written without a fractional part, did not match the inferred format, and were silently set to missing and dropped. This removed 78,177 of 1,968,708 repeat events (4.0%) from the EdNet random sample. The affected rows are concentrated in 2019 (6.4% of 2019 targets versus 0.1% in 2017-2018) and in 2,700 of 24,221 learners, so the exclusion was not random. It did not create leakage: the same rows were missing from training, validation, and test, and from every feature. ASSISTments, Duolingo, and the original legacy-cohort table were not affected (no rows lost).

The parser now reads ISO 8601 timestamps explicitly. All EdNet analyses (random sample and legacy cohort) were rerun from the event tables onward with unchanged code, configuration, decision rules, and tuning procedures. Because tuning is automatic and uses training learners only, no choice was made by hand in the rerun. The test learners of the EdNet random sample were therefore scored a second time; the paper reports the corrected run, and the test results of the earlier run are kept in `results/superseded/`.

Outcome of the rerun. The EdNet random sample now has 1,864,594 repeat targets from 24,050 learners (previously 1,786,417 from 24,018). Most results changed only in the third or fourth decimal place; for example, the retention-scale R3 − R1 gain on test learners is +0.0171 / +0.0232 (event / learner-weighted; previously +0.0185 / +0.0231). The legacy-cohort results are unchanged, because the original legacy table had not been affected. Two results changed in substance:

* Item-specific delay slopes. In the earlier run, the item model with slopes had selected looser item level prior scales than the level-only item model, so the "item-slope gain" partly reflected a change in item level priors. With the corrected data, both item models select the same level priors and the contrast isolates the slope: the learner-weighted item-slope gain on test learners is +0.0005 [-0.0003, 0.0013] (previously +0.0040 [0.0027, 0.0054]), and the item-minus-learner slope difference is +0.0002 [-0.0006, 0.0010] (previously +0.0037 [0.0024, 0.0051]). The claim that item delay slopes are more informative than learner delay slopes was withdrawn. The selected prior scales of every other slope contrast (learner and item, all datasets) keep the level priors of the corresponding level model.
* Recovery simulation (EdNet). Detection in at least four of five replicates now occurs at sigma_d = 0.25 (previously 0.5); recovery correlations are 0.12 / 0.25 / 0.39 / 0.54 at sigma_d = 0.1 / 0.25 / 0.5 / 1.0 (previously 0.13 / 0.23 / 0.42 / 0.52); the observed split-half Spearman correlation (at least 10 prior-correct targets per half) is 0.40 (previously 0.35). Entry 19 repeats both simulations with 20 replicates per condition; with more replicates, detection in at least 80% of replicates occurs at sigma_d = 0.5. The paper reports the 20-replicate results.

## Integrity checks

Results are in `results/task_r_integrity_audit.csv` (entries 2 and 18).

* Learner sets are disjoint across training, validation, and test splits.
* Every event-table target inside the primary definition reaches the modeling tables (ASSISTments and both EdNet cohorts).
* Same-item gaps are reproduced from timestamps; every prior attempt precedes its target.
* Prequential item difficulty matches a brute-force recomputation on sampled rows.
* No single feature determines the label (largest univariate AUC 0.74).
* EdNet labels and timestamps match the raw logs and the official answer key on a random sample of 300 learners in each cohort.
* The event tables were cross-checked against an earlier, independently written pipeline: all 1,968,708 repeat events of the EdNet random sample and all 222,996 ASSISTments repeat events matched row for row, and the coverage figures were reproduced.
