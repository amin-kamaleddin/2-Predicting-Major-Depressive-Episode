# Predicting Past-Year Major Depressive Episode (IRAMDEYR)

Screening-grade prediction of past-year Major Depressive Episode (MDE) in adults using the **NSDUH 2023** survey, with a focus on:

- **Compact, interpretable feature sets**
- **High recall** and **high NPV** for triage
- Work that can be understood by both technical and clinical stakeholders

---

## 1. Research Question

> **Can we build a compact, interpretable, survey-weighted model that predicts past-year MDE (IRAMDEYR) in adults, using NSDUH variables, while maximizing recall and negative predictive value (NPV) for triage?**

The long-term goal is a brief feature set that could be embedded into:
- Population surveys
- Short screening questionnaires
- Triage workflows where clinician time and data availability are limited

---

## 2. Why This Matters

- NSDUH is widely used for **prevalence** and descriptive statistics, but not as often for **individual-level prediction**.
- Most ML work in mental health uses large black-box models that are hard to deploy and explain.
- Here, we explicitly aim for:
  - **High recall / NPV** (few missed MDE cases)
  - **Small, interpretable feature sets**
  - A design that could plausibly be used in **triage** and **EHR**-like contexts.

---

## 3. Dataset

We use the **2023 National Survey on Drug Use and Health (NSDUH)**:

- ~45k adult respondents (after filtering to AGE3 ≥ 4 / adults)
- ~2,300+ variables initially
- Target variable: **IRAMDEYR**  
  - Indicator for past-year Major Depressive Episode (MDE)
- Survey weight: **ANALWT2_C** (used in later modeling phase, not in all feature-selection notebooks)

> **Note:** NSDUH data cannot be redistributed in this repo.  
> You must obtain it directly from the official source and place it in the `data/` directory.

---

## 4. High-Level Methodology

The project is structured into three main phases:

### Phase 1 – Data Cleaning & Leakage Control

- Filter to **adult** respondents.
- Convert NSDUH special codes (e.g., 94, 97, 98, 99, 9999, etc.) to `NaN`.
- Drop:
  - Obvious identifiers (e.g., `QUESTID2`, CASEID-like variables)
  - Sampling design variables (e.g., `VESTR_C`, `VEREP`)
  - File metadata (e.g., `FILEDATE`, `YEAR`, `QUARTER`)
  - Variables with >99% missingness
  - Variables used to impute/recode the target to prevent target leakage (About 50 relevant variables were removed)
- Keep survey weight **ANALWT2_C** in the cleaned dataset for later phases.
- Save a single cleaned dataset as:  
  `../data/cleaned/NSDUH_2023_clean.pkl`

A single **train/test split** (with `random_state=42`) is used consistently in the feature-selection notebooks to avoid leaking information from the test set into the feature selection stage.

---

### Phase 2 – Data-Driven Feature Selection (4 Methods × AUC/Recall)

We apply four feature-selection approaches, each optimized twice:

1. **LASSO** (L1-penalized logistic regression)
2. **Elastic Net** (combined L1/L2-penalized logistic regression)
3. **RFE** (Recursive Feature Elimination with logistic regression)
4. **RFECV** (RFE with cross-validation, logistic regression base estimator)

Each method is run in two modes:

- **AUC-oriented version**  
- **Recall-oriented version**

Total: **8 ranked feature lists** (each typically exporting the **top 100** features to CSV).

These notebooks:

- Read the **same cleaned pickle** (`NSDUH_2023_clean.pkl`).
- Drop `IRAMDEYR` from `X` and keep it as `y`.
- Drop `ANALWT2_C` from `X` for feature selection (weights are not used to rank features).
- Use:
  - Train/test split (`train_test_split`, `random_state=42`, `stratify=y`)
  - Imputation and scaling (usually via `SimpleImputer` + `StandardScaler` or pre-processing steps)
  - Logistic regression for model-based feature importance.

Outputs:

- `../results/lasso_auc_top100.csv`  
- `../results/lasso_recall_top100.csv`  
- `../results/elasticnet_auc_top100.csv`  
- `../results/elasticnet_recall_top100.csv`  
- `../results/rfe_auc_top100.csv`  
- `../results/rfe_recall_top100.csv`  
- `../results/rfecv_auc_top100.csv`  
- `../results/rfecv_recall_top100.csv`

These files are used to build the agreement table.

---

### Phase 3 – Agreement Table & Intuition-Based Tiers

1. **Agreement Table (Data-Driven)**  
   A central notebook loads all 8 top-100 CSVs and builds a unified **Feature Agreement Table**:

   - Each row = one feature (NSDUH variable name)
   - Columns = 8 methods (LASSO_AUC, LASSO_REC, EN_AUC, EN_REC, RFE_AUC, RFE_REC, RFECV_AUC, RFECV_REC)
   - Cells = 1 if the feature is in that method’s top-100, else 0
   - `SUM` column = how many methods selected this feature

   Export:  
   `../results/feature_agreement_table.csv`

2. **Intuition-Based Tiering (Clinical / Triage Perspective)**  
   Using:
   - The **agreement table**,  
   - The NSDUH **codebook**, and  
   - A reference **tiering paper** (basic/clinical/personalized approach),  

   we assign features into **three practical tiers**:

   - **Tier 1 – Basic/Demographic**  
     - Low-burden information typically available in triage/intake (age, sex, basic sociodemographics, very simple self-report items).
   - **Tier 2 – Clinical/EHR-Accessible**  
     - Includes Tier 1 + variables plausibly available in an EHR or rapid intake (comorbid conditions, some medication/treatment indicators, simple functioning items).
   - **Tier 3 – Personalized/Extended**  
     - Includes Tier 2 + more detailed symptom scales, functioning metrics, and additional nuance that may not always be available at first contact but improve performance.

The tier assignment is stored in a combined CSV (e.g., `combined_feature_translation.csv`), which includes:

- Feature_Code  
- Description  
- Category (e.g., demographics, functioning, substance use, treatment, etc.)  
- Tier (1, 2, or 3)  
- Agreement_Score (how many methods selected it)

This CSV is used later when we build and evaluate final predictive models.

---

## 5. Repository Structure:

```text
project-root/
├─ data/
│  ├─ raw/
│  │  └─ NSDUH_2023_Tab.txt (or similar NSDUH raw file)  [not in repo]
│  ├─ cleaned/
│  │  └─ NSDUH_2023_clean.pkl
│
├─ notebooks/
│  ├─ 01_data_cleaning.ipynb
│  ├─ 02_lasso_feature_selection.ipynb
│  ├─ 03_elasticnet_feature_selection.ipynb
│  ├─ 04_rfe_feature_selection.ipynb
│  ├─ 05_rfecv_feature_selection.ipynb
│  ├─ 06_feature_agreement_table.ipynb
│  └─ 07_tiering_intuition_based.ipynb  (optional / WIP)
│
├─ results/
│  ├─ lasso_auc_top100.csv
│  ├─ lasso_recall_top100.csv
│  ├─ elasticnet_auc_top100.csv
│  ├─ elasticnet_recall_top100.csv
│  ├─ rfe_auc_top100.csv
│  ├─ rfe_recall_top100.csv
│  ├─ rfecv_auc_top100.csv
│  ├─ rfecv_recall_top100.csv
│  └─ feature_agreement_table.csv
│
├─ requirements.txt
└─ README.md

```
## Instructions & Reproducibility Guide

This repository is organized as a **research-oriented data science project**, with a strong emphasis on **reproducibility, transparency, and auditability**.  
Please follow the steps below **in order**.

---

## 1. Obtain the NSDUH Dataset

This project uses the **2023 National Survey on Drug Use and Health (NSDUH)** public-use data.

### Official Source
You must download the data directly from the official SAMHSA site:

👉 https://www.samhsa.gov/data/data-we-collect/nsduh-national-survey-drug-use-and-health

Use the **public-use data file** (tab-delimited format).

> **Note:**  
> NSDUH data cannot be redistributed. The raw dataset is **not** included in this repository.

---

## 2. Place the Raw Dataset in the Correct Folder

After downloading the NSDUH file, place it here:
```text
data/raw/
└── NSDUH_2023_Tab.txt
```

> ⚠️ Do not rename the file unless you also update the corresponding path in the data cleaning notebook.

---

## 3. Set Up the Python Environment (Required)

To ensure identical results across machines, **all users must install the exact dependencies listed in `requirements.txt`**.

### Recommended Steps

Create and activate a virtual environment:

```bash
python -m venv venv

```
Activate it:

Windows (PowerShell)

venv\Scripts\activate


macOS / Linux

source venv/bin/activate


Install dependencies:

pip install -r requirements.txt


The versions in requirements.txt are pinned and should not be altered unless discussed with the team.

## 4. Run the Data Cleaning Notebook (Do This First)

Execute the data cleaning notebook before running any other notebook:

notebooks/01_data_cleaning.ipynb


This notebook:

Cleans and filters the raw NSDUH data

Handles missing-value codes

Drops identifiers and design variables

Produces a single cleaned dataset

Output (Critical Dependency)
data/cleaned/NSDUH_2023_clean.pkl


🔑 This pickle file is the single source of truth
All feature selection and modeling notebooks depend on it.

## 5. Important Rules About the Cleaning Notebook

Do not modify the data cleaning notebook without notifying the team.

Any change to the cleaning logic requires:

Regenerating the pickle file

Re-running all feature selection notebooks

Rebuilding the agreement table

If you suspect an issue:

Raise it with the team first

Do not silently change the cleaning logic

This ensures results remain consistent and defensible.

## 6. Running Feature Selection & Modeling Notebooks

All downstream notebooks follow the same high-level pattern:

Load the cleaned pickle

df = pd.read_pickle("../data/cleaned/NSDUH_2023_clean.pkl")


Immediately split into train/test

Use the same random seed used across the project

Stratify on the target variable

train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


Apply preprocessing only after the split

Imputation

Scaling / standardization

Feature engineering (if applicable)

⚠️ Feature selection and model fitting must never see the test set.

## 7. Feature Selection Notebooks

The following notebooks perform data-driven feature selection:

LASSO (AUC & Recall)

Elastic Net (AUC & Recall)

RFE (AUC & Recall)

RFECV (AUC & Recall)

Each notebook:

Loads the same cleaned pickle

Uses the same train/test split

Exports ranked feature lists as CSVs into results/

These CSVs are later combined into the feature agreement table.

8. Coding Style (For Collaborators)

This is a research codebase, not production software.

Please follow these conventions:
- Break notebooks into small, logical cells
- Avoid large monolithic code blocks
- Add brief comments explaining intent
- Prefer clarity over cleverness

This makes:

Peer review easier

GitHub diffs readable

Debugging less error-prone

## 9. Reproducibility Checklist

Before committing or sharing results, verify:
-Raw data downloaded from the official NSDUH source
-requirements.txt installed exactly
-Cleaning notebook executed successfully
-Same random seed (random_state=42) used
-Test data never used during feature selection
-Results generated from the current pickle file

## 10. Final Notes

This project is designed for:

Reproducible research

Clinical auditability

Methodological transparency

If something is unclear, inconsistent, or breaks reproducibility, raise it early — it is much easier to correct now than during review.

