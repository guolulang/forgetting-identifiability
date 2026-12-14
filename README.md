# Identifying learner-specific forgetting from routine learning traces

The analysis asks whether forgetting rates of individual learners can be identified from ordinary practice logs. It uses three public datasets (ASSISTments 2012-13, EdNet KT1, and the Duolingo half-life regression traces) and covers four questions: how many learners can be observed at all, whether the time since an item was last practiced adds information beyond the time since the last interaction, whether learner-specific delay slopes are informative and reliable, and whether such slopes could be recovered under the real practice schedules.

## Repository layout

```
configs/analysis.yaml   analysis settings, decision rules, and dataset definitions
src/                    all scripts
docs/analysis_log.md    order of analyses, registration dates, and deviations from the plans
results/                summary results
data/raw/               place the raw datasets here
outputs/                intermediate files written by the scripts
```

## Data

The raw data are not redistributed. Download them from the providers and place them as follows:

| Dataset | Source | Expected location |
|---|---|---|
| ASSISTments 2012-13 School Data with Predictions | ASSISTments data portal | `data/raw/assistments/2012-2013-data-with-predictions-4-final.csv` |
| EdNet KT1 and contents | EdNet repository (Choi et al., 2020) | `data/raw/ednet/KT1/u*.csv`, `data/raw/ednet/contents/questions.csv` |
| Duolingo spaced repetition data | Harvard Dataverse, doi:10.7910/DVN/N8XJME (CC BY-NC 4.0) | `data/raw/duolingo/settles.acl16.learning_traces.13m.csv.gz` |

## Requirements

Python 3.11 and the packages in `requirements.txt` (`pip install -r requirements.txt`). The EdNet builder reads about 784,000 small files; the full-population coverage run takes roughly 1 to 2 hours on a desktop machine.

## Pipeline

Run the scripts from the repository root in this order.

1. Build repeat-event tables and learner coverage flags from the raw data.

   ```bash
   python src/build_assistments_events.py
   python src/build_ednet_events.py --cohort sample
   python src/build_ednet_events.py --cohort legacy
   python src/build_ednet_events.py --cohort population --coverage-only
   python src/build_duolingo_events.py
   ```

2. Observability (RQ1).

   ```bash
   python src/coverage.py
   ```

3. Prepare modeling tables and fit the Task R models (RQ2). Dataset keys: `assistments`, `ednet_pop` (EdNet random sample), `ednet` (EdNet legacy cohort), `duolingo`.

   ```bash
   python src/prepare_task_r.py --dataset ednet_pop
   python src/fit_evaluate_task_r.py --dataset ednet_pop
   python src/fit_evaluate_task_r.py --dataset ednet_pop --min-gap-days 1
   ```

   Repeat for the other datasets. Then run `src/audit_task_r.py` (integrity checks), `src/decompose_gain_by_gap.py`, `src/diagnose_ednet_pop_gain.py`, and the opportunity-gradient tests (`src/opportunity_gradient_test.py`, `src/opportunity_gradient_test_v2.py`).

4. Learner- and item-specific effects (RQ3): `src/individual_parameter_test.py`, `src/individual_parameter_diagnostics.py`, `src/individual_parameter_test_v2.py`, `src/who_vs_what_test.py`, `src/temporal_reliability.py`.

5. Recovery simulation (RQ4): `src/wp3_recovery_simulation.py`, then `src/designed_variation_simulation.py` (the same simulation with part of the reviews assigned to contrasting delays).

6. Robustness, reliability, and extended simulations (analysis log entries 19 and 20), from the modeling tables of step 3:
   - `python src/revision_reliability_robustness.py`: learner effects with delay in days and around a gradient-boosted population model, half-life regression with a learner-specific log half-life, and split-half reliability with Spearman-Brown and ICC(A,1) (Section 4.5).
   - `python src/revision_extended_simulation.py`: the recovery and designed-variation simulations with 20 replicates per condition, a finer grid of $\sigma_d$, and further delay pairs (Section 4.6). The first five replicates reproduce those of step 5.

7. Single evaluation on test learners: `src/test_confirmation.py`. Use `--dry-run-on-validation` first to check that the code path reproduces the validation results; the test learners should be scored only once.

8. Collect the summary results into `results/`: `python src/collect_results.py`.

Most scripts accept `--datasets` to run a subset; per-subset outputs are written under separate names and merged by `src/collect_results.py`. Every script records SHA-256 hashes of its configuration and code, and `MANIFEST.sha256` lists the hashes of all tracked files.

## Results

`results/` holds the numbers reported in the paper: data summaries (`data_summary.csv`), coverage (`coverage_summary.json`, `selection_function.csv`), Task R metrics and contrasts on validation learners (`task_r_validation_*.csv`), the test evaluation (`test_evaluation.json`), learner and item effects (`learner_effects_v1.json`, `learner_effects_v2.json`, `item_vs_learner.json`), stability over time (`temporal_reliability.json`), the recovery and designed-variation simulations (`extended_simulation_*.csv`, 20 replicates per condition; the five-replicate runs in `recovery_simulation_*.csv` and `designed_variation_*.csv`), robustness and reliability of learner effects and half-life regression (`reliability_robustness.json`), opportunity-gradient tests, the integrity audit, and the build manifests.

## Terms used in the code

The scripts use short internal labels. Their counterparts in the paper are:

| In the code | In the paper |
|---|---|
| Task R, models R0-R3 | RQ2: nested models with adjacent and same-item gaps (Section 3.5) |
| retention scale, `--min-gap-days 1` | targets with a same-item gap of at least one day |
| R4, `individual_parameter_test.py` | first learner-slope specification (globally centered) |
| R4 v2, `individual_parameter_test_v2.py` | learner effects with within-learner centering (Section 3.6) |
| who vs what, `who_vs_what_test.py` | learner versus item slopes |
| WP3, `wp3_recovery_simulation.py` | recovery simulation (Section 3.7, RQ4) |
| `designed_variation_simulation.py` | designed variation in review timing (Section 3.7) |
| `revision_reliability_robustness.py`, variants `linear_delay`, `boosted_offset`, `hlr` | robustness analyses (Sections 3.6 and 4.5) |
| `revision_extended_simulation.py`, `kind` = `recovery` / `design` | recovery and designed-variation simulations (Section 4.6) |
| `ednet_pop` | EdNet random sample (12.5% of learner files) |
| `ednet` | EdNet legacy cohort (at least 50 interactions) |
| prefix / suffix | each learner's earlier and later repeat targets |

## Design notes

* Learners are split 70/15/15 into training, validation, and test sets by a salted hash of the learner identifier. Learner-specific quantities are estimated from a learner's earlier repeats (prefix) and evaluated on the later repeats (suffix).
* All features use strictly earlier information. Item difficulty uses training learners only and is cross-fitted for training learners.
* `docs/analysis_log.md` lists which analyses were specified before their results were seen and which were revised afterwards.

## License

Code: MIT License (see `LICENSE`). The datasets are subject to their providers' terms; the Duolingo traces are licensed CC BY-NC 4.0.

## Citation

If you use this code, please cite the accompanying paper.
