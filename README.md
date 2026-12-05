# Imputing Missing Property Damage in NOAA Storm Events (2020–2024)

IE500 Data Mining, Team 8. In the NOAA Storm Events records from 2020 to 2024, 22.1% of all events (74,675 of
337,951) have no property damage value. A classifier trained on the labeled events fills in whether property damage
was reported. The final model is CatBoost on feature set C with isotonic calibration and one F2 threshold. On the
holdout it reaches a recall of 94.7% at a precision of 73.5% (F2 0.895).

The branch `vincent` holds the current version. Older work is in `archive/`.

## Notebooks

The notebooks are in `Notebooks/`. Run them in this order. Each notebook saves its results to `artifacts/` in the
repository root, and the next notebook reads them.

| Notebook | What it does |
|---|---|
| `Notebooks/01_data_audit_eda.ipynb` | Checks and describes the data, and analyses why values are missing. Changes nothing. |
| `Notebooks/02_feature_policy_preprocessing.ipynb` | Fixes the rules: allowed columns, features, feature sets A/B/C, the split by episode (development, holdout, unlabeled) and the wind rule. Saves features and split. |
| `Notebooks/03_baselines_models.ipynb` | Baselines and seven learners on sets A, B and C with five-fold cross-validation, tuning, F2 threshold, isotonic calibration, learning curves. |
| `Notebooks/04_error_analysis.ipynb` | Error analysis of the best model on the development records: confidence, event types, offices, single cases, feature influence. |
| `Notebooks/05_final_evaluation_error_analysis.ipynb` | Scores the frozen pipeline once on the holdout, repeats the error analysis there, checks the fixed criteria and writes the imputed labels. |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All NOAA files are in `csv/`: the five yearly `StormEvents_details` files and the combined
`StormEvents_2020_2024_cleaned.csv.gz`, which the notebooks read. `cleaning.py` built the combined file: it joins the
yearly files, trims whitespace and adds the numeric columns `DAMAGE_PROPERTY_USD` and `DAMAGE_CROPS_USD`. It removes
no rows and fills no values. Notebook 01 checks the file against the raw files. The file is already in the repository;
running `python3 cleaning.py` again writes a copy with the same content but different bytes, and the hash check in
notebook 03 then fails until notebook 02 is re-run.

Notebook 05 fits several models. To reuse fitted scores on a re-run, set a cache folder first:
`export NB05_CACHE="$(git rev-parse --show-toplevel)/.cache/nb05"`.

## Folders

| Folder | Content |
|---|---|
| `csv/` | The NOAA data: five yearly raw files, the combined cleaned file, and `splits.csv` of the first pipeline. |
| `artifacts/` | Files handed from one notebook to the next: features, split, predictions, result tables, imputed labels (`05_imputed_labels.csv.gz`). |
| `docs/adr/` | Decision records: what was decided and why (start with `docs/adr/README.md`). |
| `docs/report/` | Report material: summaries, roadmap, team briefing and the scripts that build them. |
| `docs/plans/`, `docs/superpowers/` | Work plans. |
| `Notebooks/` | The notebooks 01–05. |
| `archive/` | Older versions that are no longer run; see `archive/README.md`. |
| `results/` | Tables and figures of the team's first single-notebook pipeline (`archive/first_pipeline/main.ipynb`). |
| `tests/` | `check_wind_rule.py`, a check of the wind rule of notebook 02. |

## Main results

| | Value |
|---|---|
| Holdout recall / precision | 94.7% / 73.5% (95% interval for recall: 93.8%–95.4%) |
| Holdout F2 / PR AUC / ROC AUC | 0.895 / 0.940 / 0.978 |
| Baseline (damage rate per event type), F2 | 0.753 |
| Unlabeled records labeled as damaging | 15,376 of 74,675 (20.6%), mean calibrated probability 14.8% |

The imputed labels are estimates. Use them together with their calibrated probability `p_damage`.
