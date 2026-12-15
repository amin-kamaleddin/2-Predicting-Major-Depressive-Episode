# Exploratory feature selection

These notebooks document how candidate features were explored before the fixed feature sets were evaluated. Selection was outside nested validation. The primary analysis uses the definitions in [audit_data.py](../audit_data.py).

The notebooks cover cleaning, feature preparation, random forest importance, LASSO, elastic net, recursive feature elimination with and without cross-validation, and agreement across methods. The tiering script records the historical feature lists.

For historical use, install Jupyter and Seaborn (0.13.2) separately and run the notebooks from `historical_source/notebooks/`. Extract `NSDUH_2023_Tab.txt` into `historical_source/data/raw/` and create `data/cleaned/`, `data/prepared/` and `results/` under `historical_source/`. Run data cleaning before methods that load the cleaned data and run agreement after the four ranking methods. Keep generated files local.
