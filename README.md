# Comparison of machine learning methods for predicting loss of ambulation in Duchenne Muscular Dystrophy 

## Project Overview

This project holds the code and results for the analysis of predicting Loss of Ambulation (LoA) in patients with Duchenne muscular dystrophy (DMD) using different machine learning methods for survival analysis.

To explore the findings without running the notebooks, start with the [all-features model summary](results/08-all-features/final_results_summary.csv) or browse the [study figures](results/figures/).

## Repository structure

- [notebooks/](notebooks/) contains 12 Jupyter notebooks organized into four stages.
- [src/](src/) contains the Python modules used for data preparation, modeling, evaluation, and plotting.
- [results/](results/) contains eight numbered experiment folders and a shared [figures/](results/figures/) folder.

## Analysis workflow

1. **[Preprocessing and exploratory analysis](notebooks/01-preprocesing/01-preprocessing-eda.ipynb)** reads `PRO_DMD_01.csv`, engineers features, examines missing data, and exports `manual_filtered_converted_scores.csv`.
2. **[Cohort statistics](notebooks/02-statistics/02-statistics.ipynb)** summarizes baseline characteristics from the prepared data and writes `table_cohort_baseline.csv`.
3. **[Modeling](notebooks/03-modeling/)** uses the prepared data to compare models across eight feature sets. The table below links each notebook to its saved outputs.
4. **[Figure generation](notebooks/04-figure-generation/04-figures.ipynb)** plots Kaplan–Meier curves, model performance, sensitivity, and F1 scores. The [SHAP notebook](notebooks/04-figure-generation/04-shap-values.ipynb) explores feature contributions to predictions.

## Modeling notebooks and results

| Feature set | Notebook | Saved results |
| --- | --- | --- |
| Demographics | [01-demogrpahics.ipynb](notebooks/03-modeling/01-demogrpahics.ipynb) | [01-demographics/](results/01-demographics/) |
| DMD history and medication | [02-dmd-history-medication.ipynb](notebooks/03-modeling/02-dmd-history-medication.ipynb) | [02-dmd-history-medication/](results/02-dmd-history-medication/) |
| Ambulatory function | [03-ambulatory-function.ipynb](notebooks/03-modeling/03-ambulatory-function.ipynb) | [03-ambulatory-function/](results/03-ambulatory-function/) |
| Muscle strength and contractures | [04-muscle-strength-contractures.ipynb](notebooks/03-modeling/04-muscle-strength-contractures.ipynb) | [04-muscle-strength-contractures/](results/04-muscle-strength-contractures/) |
| Performance of Upper Limb (PUL) | [05-pul.ipynb](notebooks/03-modeling/05-pul.ipynb) | [05-pul/](results/05-pul/) |
| Respiratory measures | [06-respiratory.ipynb](notebooks/03-modeling/06-respiratory.ipynb) | [06-respiratory/](results/06-respiratory/) |
| Cardiac measures | [07-cardiac.ipynb](notebooks/03-modeling/07-cardiac.ipynb) | [07-cardiac/](results/07-cardiac/) |
| All features | [08-all-features.ipynb](notebooks/03-modeling/08-all-features.ipynb) | [08-all-features/](results/08-all-features/) |

In each experiment folder, start with `final_results_summary.csv` for model-level metrics. The `comparison_*.csv` and `pairwise_*.csv` files break down comparisons by metric. Model subfolders contain curves with confidence intervals, and `shap_values/` contains fold-level SHAP values and corresponding test features.

[results/figures/](results/figures/) contains Figures 2–5 in both PDF and PNG formats.

## Python modules

| Module | Purpose |
| --- | --- |
| [preprocessing.py](src/preprocessing.py) | Data quality checks, missingness analysis, feature filtering, and imputation |
| [pipeline.py](src/pipeline.py) | Cross-validation, model tuning, baseline comparisons, calibration, and SHAP analysis |
| [utils.py](src/utils.py) | Shared helpers for data preparation, model fitting, metrics, and feature importance |
| [figures.py](src/figures.py) | Results loading, study figures, and performance tables |
| [tables.py](src/tables.py) | Placeholder for publication tables. Only documentation and imports are present. |

## Running the notebooks locally

The original study dataset and a dependency manifest are absent from this repository. To rerun the analysis, install the packages imported by the notebooks and add the repository’s `src/` directory to the Jupyter kernel’s Python path so imports such as `from pipeline import *` resolve.

- **Experiment outputs** — Set each modeling notebook’s `SAVE_DIR` before running it. The defaults use `results-v3-*` names that differ from the numbered folders above.
- **Figures** — Set `DATA_PATH`, `RESULTS_BASE_DIR`, and `FIGURES_DIR` in the figure notebook. The all-features notebook exports `data-to-plot.csv`. Before regenerating figures, reconcile the ten-version mapping and labels in [figures.py](src/figures.py) with the eight saved experiments and review the notebook’s target version.

## License

[GNU General Public License, version 3](LICENSE)
