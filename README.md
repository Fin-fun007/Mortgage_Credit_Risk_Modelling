# Transparent and Dynamic Mortgage Credit Risk Modelling

**A Comparative Investigation of Statistical, Survival-Theoretic and Explainable Machine Learning Approaches**

Dhruv Chaudhary · Independent quantitative finance project · US mortgage vintages 2000–2025

## Does the best ranking produce the best probabilities?

The answer depends on the cohort. Across 95,856 mortgages, this study compares four ways of estimating the probability of first observed serious delinquency. The competing risks model recorded the lowest **12 month Brier score and log loss in every held-out cohort**. GAM ranked borrowers best in two cohorts. In 2011–2019, competing risks led both ROC-AUC and probability scores.

| Test vintage | Eligible loans | Defaults | Highest ROC-AUC | Lowest log loss | Lowest Brier |
|---|---:|---:|---|---:|---:|
| 2008–2010 | 11,252 | 66 | GAM · 0.9033 | 0.029449 | 0.005686 |
| 2011–2019 | 33,053 | 117 | Competing risks · 0.7468 | 0.022362 | 0.003521 |
| 2020–2025 | 20,603 | 136 | GAM · 0.7107 | 0.038405 | 0.006542 |

See the report for calibration plots and the full 12 month comparison.

## Study design

- **Inputs**: Credit score, debt-to-income ratio, original balance, loan-to-value ratio, original interest rate and term.
- **Outcome**: First numeric delinquency status of 3 or higher, a proxy for 90+ days past due. Early voluntary payoff competes with default.
- **Split**: Train on 2000-2006, validate on 2007 and evaluate the three subsequent cohorts separately. Each horizon requires a known outcome and enough potential follow up by the common cutoff (June 2026 in the reported run).
- **Methods**: Logistic regression, a logistic GAM and XGBoost each fit separate 12-, 24-, 36- and 60month models. One multinomial discrete time model estimates monthly hazards on 947,248 training loan-months. SHAP explains the 12month XGBoost scores.
- **Evaluation**: ROC-AUC, average precision, Brier score, log loss and 12 month calibration. Compare models within a cohort and horizon. Eligible populations change over time.

## Run locally

The study used Python 3.14.4. The dependency ranges describe the packages needed to run the notebooks.

1. Obtain the [Freddie Mac Single-Family Loan-Level Dataset annual samples](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) under the provider’s terms. Use one release for all vintages. Place 26 unopened archives named `sample_2000.zip` through `sample_2025.zip` in `Data/raw/`. Expected members begin with `sample_orig_` and either `sample_svcg_` or `sample_perf_`. Check the [field layout](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf) if using a later release.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

On macOS or Linux, use `python3 -m venv .venv` and replace the Windows interpreter path with `.venv/bin/python`. In VS Code, select the virtual environment as the kernel.

2. Run each notebook from top to bottom in numerical order. Separate kernels are fine.

| Notebook | Output |
|---|---|
| [01 · Preparation](notebooks/Data_Preparation.ipynb) | Loan-level records and follow-up dates under Data/processed |
| [02 · Exploration](notebooks/Exploratory_Data_Analysis.ipynb) | Training distributions, default profiles and label availability |
| [03 · Statistical models](notebooks/Statistical_Modelling.ipynb) | Logistic and GAM fits, coefficients and smooth effects |
| [04 · Survival](notebooks/Survival_Modelling.ipynb) | Default and prepayment incidence from one monthly model |
| [05 · Machine learning](notebooks/Explainable_Machine_Learning.ipynb) | Four XGBoost fits and a SHAP summary |
| [06 · Evaluation](notebooks/Model_Evaluation.ipynb) | 16 validation and 48 test rows, plus comparison plots |

The notebooks write model files and evaluation outputs locally. On a case sensitive filesystem, match the notebook paths to the directory names. Only load locally generated model files. Keep loan level data and fitted models private. Clear saved notebook outputs containing loan records before publishing.
