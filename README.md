# Identifying impaired health-related quality of life with an interpretable machine learning model (KCHS 2024–2025)

Analysis code for the article *"Outcome-proximate predictors and the identification of impaired health-related quality of life: development and temporal validation of an interpretable machine learning model in Korean adults."*

The code develops a model of impaired health-related quality of life (any problem on the EQ-5D-3L) in adults aged 30 years or older in the 2024 Korea Community Health Survey (KCHS), validates it once in the 2025 KCHS, and runs the sensitivity and interpretability analyses reported in the article.

## Data

The KCHS microdata are owned by the Korea Disease Control and Prevention Agency (KDCA) and **are not included in this repository**. They can be obtained on application from the KCHS website (https://chs.kdca.go.kr). District-level (Si-Gun-Gu) indicators, compiled from public statistics and categorized at the median or tertiles, were linked to respondents by district code (2023 indicators to the 2024 survey, 2024 indicators to the 2025 survey); `step0_data_preparation.sas` expects them as `Zone2023_Categorical` and `Zone2024_Categorical`.

Data source: Korea Community Health Survey, 2024 and 2025, Korea Disease Control and Prevention Agency.

## Software

- SAS 9.4 (data preparation and survey-design descriptive analyses)
- Python 3.13.9; package versions are listed in `requirements.txt`

```
pip install -r requirements.txt
```

## Repository structure

```
sas/
  step0_data_preparation.sas        age >= 30 restriction, recoding of KCHS variables, linkage of district indicators
  step1_descriptive_TableS1_S2.sas  exclusion rule, Tables S1-S2, analytic datasets for Python
  step1b_raoscott_outcome.sas       Rao-Scott chi-square tests for Table S2
python/
  step2_smote_check.py              diagnostic check of SMOTE synthetic samples (Section 3.7)
  step3_nested_cv.py                nested district-grouped cross-validation of 11 algorithms (2024 data only)
  step4_final_models.py             final models for all feature sets; predictions for 2025
  step5_temporal_validation.py      temporal validation in 2025: discrimination, calibration, DCA, subgroups, survey weights
  step6_sensitivity.py              alternative outcomes, class-imbalance handling, multiple imputation
  step7_interpretability.py         grouped SHAP, logistic odds ratios, Anchor rules, LIME
  export_final_model.py             export of the final main model to CatBoost format (.cbm)
requirements.txt
```

## How to run

1. Set the data and output folders at the top of each script (`path/to/KCHS_data/`, `path/to/output/`).
2. Run the scripts in order. Each Python script writes its results (Excel tables, figures, logs) to its own subfolder of the output folder, and later steps read the files written by earlier steps.

| Step | Script | Mode / arguments | Outputs used in the article |
|---|---|---|---|
| 0 | `sas/step0_data_preparation.sas` | – | analytic input files `M_df24_qlr`, `M_df25_qlr` |
| 1 | `sas/step1_descriptive_TableS1_S2.sas` | – | Tables S1–S2; `R_df24`, `R_df25` (complete cases) and `R_df24_all`, `R_df25_all` (all participants) |
| 1b | `sas/step1b_raoscott_outcome.sas` | – | Rao–Scott χ² in Table S2 |
| 2 | `python/step2_smote_check.py` | – | SMOTE diagnostics (Section 3.7) |
| 3 | `python/step3_nested_cv.py` | `probe` → `run` (→ `summary`) | Tables S3–S4; pre-specified selection of the main algorithm |
| 4 | `python/step4_final_models.py` | `run` (or `summary`: rebuilds the prediction file from saved models) | final hyperparameters (Table S3, continued); 2025 predictions |
| 5 | `python/step5_temporal_validation.py` | `quick` (B = 50, check) → `full` (B = 1,000); `subgroup` (Table S8 only) | Tables 1–2; Figs. 2–3; Tables S5–S9 |
| 6 | `python/step6_sensitivity.py` | (optional `quick`) | Tables S10–S12; Fig. S1 |
| 7 | `python/step7_interpretability.py` | (optional `quick`) | Fig. 4; Tables S13–S15; Figs. S2–S3 |
| – | `python/export_final_model.py` | – | `models/CatBoost_main_Practical.cbm` |

Example: `python python/step3_nested_cv.py probe`

In the model-development scripts, the 2025 data are not read until Step 4, after the main algorithm has been selected in Step 3 using the 2024 data only.

## Notes

- Comments and console messages in the scripts are partly in Korean.
- Random seeds are fixed in each script. Step 3 (nested cross-validation) is the most time-consuming; its `probe` mode prints the expected run time.
- The final model expects 0/1 dummy-coded predictors in the order listed in `models/CatBoost_main_Practical_features.json`; see `build_X()` in `step4_final_models.py` for the coding.

## License

Code: MIT License (see `LICENSE`).
