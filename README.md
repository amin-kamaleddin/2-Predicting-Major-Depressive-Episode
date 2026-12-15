# NSDUH MDE Classification

Source code and data for the cross-sectional classification of past-year major depressive episode (MDE) among adults in the 2023 National Survey on Drug Use and Health (NSDUH).

## Reproduce the analysis

Use Python 3.13 in a fresh virtual environment. On macOS, install the OpenMP runtime (`brew install libomp`) if needed. See the [data guide](data/README.md) for SAMHSA sources and checksums.

Leave the ZIP compressed and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python audit_data.py data/nsduh-2023-ds0001-bndl-data-tsv_v2.zip > audit.txt
python model_revision.py --association
python primary_analysis.py --workers 4
python additional_descriptives.py
python report_results.py
```

The pipeline uses fixed feature sets for nested cross-validation, survey-weighted evaluation, calibration and sensitivity analyses. See [historical_source](historical_source/) for the earlier exploratory feature selection.

Compare `computed_results/` with the archived tables, curves and SHAP summaries in [aggregate_results](aggregate_results/). Completed models in `results/` are reused. Start with an empty `results/` for a fresh run.

## Generate figures

Install Arial locally. These commands refit the fixed XGBoost model, check its held-out metrics and TreeSHAP summaries, and export seven figures in SVG, TIFF and PNG.

```sh
python recreate_shap.py data/nsduh-2023-ds0001-bndl-data-tsv_v2.zip aggregate_results local_shap.npz
python export_figures.py aggregate_results figures local_shap.npz
```

To plot a new run, replace `aggregate_results` with `computed_results` in both commands. Keep prepared data, predictions, individual SHAP arrays and figure coordinates local.
