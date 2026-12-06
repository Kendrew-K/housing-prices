# Ames Housing Price — Inference Analysis (two models)

Stat 4355 Project — Team Code R Us (Pham, Delgado, Kok, Argueta)

**Goal:** find which structural and environmental features of a home significantly affect its sale price, using
multiple linear regression (inference-focused: coefficient interpretation, VIF, backward elimination, partial F-tests).

This folder holds a revised version of our first notebook (`analysis.ipynb`). The new notebook fits **two models** to the
Kaggle "House Prices" data and compares them:

- **Model 1:** our original pipeline, unchanged.
- **Model 2:** a revised pipeline that fixes the data-cleaning and modeling problems found in a review of Model 1.

## Files

| File | What it is |
|---|---|
| `analysis_two_models.ipynb` | The notebook. Saved with all outputs and plots. |
| `train.csv` | Kaggle training data: 1,460 houses, 79 predictors plus `SalePrice`. |
| `test.csv` | Kaggle test data: 1,459 houses with no `SalePrice`. |
| `submission_model1_original.csv` | Model 1's predicted prices for `test.csv`, in Kaggle submission format. |
| `submission_model2_revised.csv` | Model 2's predicted prices for `test.csv`, in Kaggle submission format. |

## How to run

1. Put `train.csv` and `test.csv` in the same folder as the notebook.
2. Install the packages: `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `statsmodels`.
3. Run all cells. A full run takes about 5 minutes; most of that time is Model 1's VIF pruning loop.

## Notebook layout

| Part | Contents |
|---|---|
| Setup | Load the train and test data; define shared VIF and diagnostics functions. |
| Part 1: Model 1 | Original cleaning, screening, design matrix, automatic VIF pruning, OLS fit, residual and influence diagnostics. |
| Part 2: Model 2 | Revised cleaning, screening, hand-picked collinearity choices, full candidate model, backward elimination, nested F-test, diagnostics, coefficient interpretation. |
| Part 3: Comparison | Fit statistics side by side, 5-fold cross-validation on the same houses, predictions and submission files for `test.csv`. |
| Limitations | Points to mention in the write-up. |

## What changed between Model 1 and Model 2

| Area | Model 1 (original) | Model 2 (revised) | Why |
|---|---|---|---|
| Outliers | none removed | the 4 houses over 4,000 sq ft are removed | The dataset's author (De Cock, 2011) recommends it. Two of them were the largest residuals in Model 1. |
| `GarageYrBlt` | missing filled with 0 | dropped | Year 0 made the 81 houses without a garage high-leverage points, and the column nearly duplicates `YearBuilt`. |
| `LotFrontage` | missing filled with 0 | filled with the neighborhood median | A missing value means the frontage is unknown, not zero. |
| Near-constant columns | kept | dropped when one level covers ≥ 95% of homes (`Utilities`, `PoolQC`, `Street`, `Condition2`, `RoofMatl`, `Heating`, `MiscFeature`) | These columns hold almost no information, and their rare levels give unstable coefficients. |
| Rare levels | kept | levels with fewer than 20 homes merged into `"Other"` | In Model 1, a level held by a single house fits that house perfectly (leverage = 1, undefined residual). |
| Quality and condition ratings | 3–4 dummies each | one ordered score each (Po…Ex = 1–5, absent = 0; same idea for basement exposure, basement finish type and garage finish) | Each rating becomes one interpretable coefficient: "one step up in quality changes price by X%". |
| Multicollinearity | automatic VIF loop | redundant variables dropped by hand, with a reason for each; VIF used only as a check | The VIF loop removed `GrLivArea` and `YearBuilt` and split up categorical variables. |
| Fitting | `sm.OLS` on a dummy matrix | formula API with `C()` | Each categorical variable is tested as a whole. |
| Baseline levels | alphabetically first level | most common level | Keeps the dummy VIFs low; each dummy reads as "compared with the most common kind of house". |
| Variable selection | screening + VIF only | + backward elimination with partial F-tests (α = 0.05) and a nested-model F-test | The class's inference tools. |
| Diagnostics | standardized and R-student residuals | + leverage (2p/n) and Cook's distance (4/n) | Influence was not checked before. |
| Interpretation | none | coefficients converted to % change in price, or to elasticities for logged predictors | Needed for the write-up. |

Hand-picked collinearity choices:

| Kept | Dropped | Reason |
|---|---|---|
| `GrLivArea` | `1stFlrSF`, `2ndFlrSF`, `TotRmsAbvGrd` | Living area is exactly the sum of the floors; room count tracks living area (r = 0.83). |
| `TotalBsmtSF` | `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF` | The three parts add up exactly to the total. |
| `GarageCars` | `GarageArea` | r = 0.89 |
| `GarageQual` | `GarageCond` | r = 0.96 |
| `Exterior1st` | `Exterior2nd` | Identical for 85% of houses. |
| `MSSubClass` | `BldgType` | `MSSubClass` 90 and 190 are exactly the duplexes and two-family homes. |

Kept the same in both models: log(SalePrice) as the response, `"None"` for features a house doesn't have, screening
every predictor (|correlation| > 0.25 for numeric, ANOVA p < 0.01 for categorical), logging skewed predictors, and the
residual rules (|d| > 3, Bonferroni R-student cutoff).

## Results

| | Model 1 (original) | Model 2 (revised) |
|---|---|---|
| Rows | 1,460 | 1,456 |
| Parameters | 212 | 83 |
| R² / adjusted R² | 0.921 / 0.907 | 0.925 / 0.920 |
| AIC / BIC | −1815 / −694 | −2167 / −1729 |
| Residual SE (log $) | 0.122 | 0.112 |
| **5-fold CV RMSE (log $), same 1,456 houses** | **0.140** | **0.118** |
| Houses fit perfectly (leverage = 1) | 19 | 0 |
| Houses flagged by R-student | 11 | 8 |

- **Model 2 does better on every measure**, with less than half the parameters.
- **Backward elimination** removed 16 of the 45 candidate variables. The nested F-test (p = 0.64) shows that, together,
  they add nothing.
- **Strongest predictors in Model 2:** living area (elasticity 0.37, so 10% more area means about 3.7% higher price), overall
  quality (+6.0% per point), neighborhood, basement finish type, lot size (elasticity 0.09), functionality, sale
  condition, basement size, remodel year and garage size.
- **`ExterQual` and `BsmtQual` were removed:** once `OverallQual` is in the model, they add no information.

## Notes and caveats

- **Model 1 differs slightly from the original notebook's run.** It ends with 211 columns after VIF pruning; the original
  notebook reported 205. The rules are identical and the cause has not been pinned down, so check before quoting
  Model 1's exact numbers.
- **Faster VIF calculation.** Model 1's VIF loop timed out after 20 minutes with statsmodels' `variance_inflation_factor`,
  which fits one regression per column. The notebook uses the closed-form version instead (the diagonal of the
  inverse correlation matrix). It was checked to give the same values.
- **Three VIFs in Model 2 are just above 10:** `GarageQual`, `YearBuilt` and `GarageType[None]`. All three garage
  variables mark houses with no garage, so the `GarageType[None]` coefficient (+15%) can't be read alone. Read it together
  with `GarageCars = 0` and `GarageQual = 0`.
- **Test-set handling.** Each model's cleaning is applied to `test.csv` using only values learned from `train.csv`:
  - frontage medians, merged levels and logged columns all come from the training data;
  - a level never seen in training, such as `MSSubClass` 150, goes to `"Other"` or the most common level;
  - a value missing from a column that is never missing in training gets the most common training value.

  `test.csv` has no prices, so the submission files must be uploaded to Kaggle to get a true out-of-sample score.

## Limitations (for the write-up)

- **Selection and inference on the same data:** predictors were screened and eliminated using p-values from the same
  sample, so the final p-values and confidence intervals are somewhat optimistic.
- **Outlier removal:** Model 2 describes typical-size Ames homes. The 4 houses over 4,000 sq ft were excluded.
- **Rating scores** assume equal steps between levels, and a score of 0 also stands for "feature absent".
- **Merged levels:** neighborhoods and other levels with fewer than 20 sales are grouped as `"Other"`, so they have no
  separate effect.
- **Imputation:** missing `LotFrontage` values were filled with the neighborhood median.
- **Time period:** sales are from 2006–2010, which includes the 2008 housing crash, so price levels may not carry over
  to today.

## Data sources considered

The project uses only the Kaggle data. Other sources reviewed:
- **The full 2,930-house De Cock dataset:** not used, by choice.
- **Zillow:** the public API was shut down in 2021. Zillow's research files only give price averages by area.
- **FRED/FHFA Ames house price index:** area-level only.
- **City of Ames Assessor records:** no bulk download found.

None of these add house-level rows with the same features.
