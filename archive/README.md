# Archive

Older versions of the project. They are kept for reference and are not re-run. The current pipeline is the numbered
notebooks 01–05 in `Notebooks/`.

| Path | Content |
|---|---|
| `04_improvements_old_sets.ipynb` | The earlier notebook 04 ("improvements") on the old feature sets, replaced by `04_error_analysis.ipynb` (see `docs/adr/README.md`). |
| `first_pipeline/main.ipynb` | The team's first single-notebook pipeline (Oct/Nov 2026), replaced by the numbered notebooks. Its tables and figures are in `results/`. |
| `moritz/` | Moritz's work from the branch `moritz` (state of 15 Nov 2026), with its original folder structure. |

## `moritz/`

| Path | Content |
|---|---|
| `notebooks/work/01_data_understanding_missingness.ipynb` | Phase 1: raw data, target validity and missingness. |
| `notebooks/work/02_feature_policy_preprocessing.ipynb` | Phase 2: feature policy and preprocessing. |
| `notebooks/work/03_model_training_tuning.ipynb` | Phase 3: model training and nested hyperparameter search. |
| `notebooks/work/03b_model_extensions.ipynb` | Phase 3b: CatBoost, LightGBM and logistic regression. |
| `notebooks/work/03c_isotonic_calibration.ipynb` | Phase 3c: paired isotonic calibration. |
| `notebooks/work/*.py`, `notebooks/work/phase3_calibration/` | The Python modules the notebooks import. |
| `notebooks/main.ipynb` | His version of the team's first single notebook. |
| `results/phase2/`, `results/phase3/` | Outputs of the phase notebooks. |
| `tests/` | Unit and integration tests of the phase 3 modules. |
| `PLAN.md` | The project plan of 31 Oct 2026 (German). |
| `requirements*.txt` | His environment. |

The results of phases 2 and 3 were used in the report as an independent robustness check (nested search, Section 5.3).
The paths inside the notebooks and tests assume `moritz/` is the repository root; to run them, copy the folder out or
start Jupyter from inside it.
