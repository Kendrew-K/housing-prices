# Ames Housing — Compiled Findings and Methods

Stat 4355 Project — Team Code R Us (Pham, Delgado, Kok, Argueta)

This is a compilation of every notebook in the `housing-prices` repository (commit `0a17ed7`). It covers two questions:
1. **Which features influence sale price the most?**
2. **Which methods did we use?**

All results are on the Kaggle `train.csv` (1,460 sales). Unless noted, the response is log(SalePrice).

## Notebooks covered

| Notebook | What it does |
|---|---|
| `analysis.ipynb` | Original pipeline. Screens all 79 predictors, then fits a 205-column OLS after VIF pruning. |
| `tom/01_influential_sales` | Finds which sales drive the original fit, then refits without them. |
| `tom/02_model_assumptions` | Compares the raw and log response, and three ways to fill missing `LotFrontage`. |
| `tom/03_sale_timing` | Tests whether sale year and month matter after adjusting for the home. |
| `tom/HWbased` | Applies Homework 1–8 methods to Ames: simple and multiple regression, F tests, diagnostics, AIC and lasso. |
| `tom/version1` | Combines the original screening, HWbased, 01–03 and `solution` into one notebook. It adds no new results. |
| `tom/solution` | Prediction workflow (ridge, elastic net, CatBoost, blend) plus an explanatory OLS on the 15 proposal variables. |
| `damien/analysis_two_models` | Model 1 (original, rebuilt) vs Model 2 (revised cleaning), plus a feature-relevance scorecard. |

---

# Part 1 — Which features influence price?

## 1.1 Summary: features ranked by agreement across notebooks

✔ = important / significant, ~ = weak or depends on the model, ✘ = not significant / not retained, — = not tested.

| Feature | Screening (r or ANOVA) | HW AIC / lasso (9 numeric) | `solution` OLS, HC3 + BH | `solution` permutation importance | 01 fixed model | Model 2 (`damien`) | **Verdict** |
|---|---|---|---|---|---|---|---|
| **OverallQual** | r = 0.82 (top) | ✔ 1st to enter | ✔ p = 3e-19 | 2nd | ✔ | ✔ core | **Top tier** |
| **GrLivArea** | r = 0.70 | ✔ 2nd to enter | ✔ p = 0.025 | 1st | ✔ | ✔ core (1st) | **Top tier** |
| **Neighborhood** | ANOVA F = 79.5 (top) | — | ✔ p = 2e-12 | 8th | ✔ | ✔ core (2nd) | **Top tier** |
| **LotArea** | r ≈ 0.26 | ✔ | ✔ p = 4e-11 | 5th | — | ✔ core | Strong |
| **TotalBsmtSF** | r = 0.61 | ✔ | ✘ p = 0.78 | 3rd | ✔ | ✔ core | Strong (overlaps with BsmtQual) |
| **GarageCars** | r = 0.68 | ✔ | ✘ p = 0.39 | 10th | ✔ | ✔ core | Strong (overlaps with GarageArea) |
| **YearRemodAdd** | r = 0.57 | — | ✔ p = 5e-6 | 7th | — | ✔ core | Strong |
| **YearBuilt** | r = 0.59 | ✔ 3rd to enter | ✔ p = 0.015 | 6th | ✔ | ✘ p = 0.19 | Strong, but competes with YearRemodAdd |
| **KitchenQual** | ANOVA F = 393 | — | ✔ p = 0.003 | 9th | — | ✔ core | Strong |
| **OverallCond** | r = −0.04 (screened out) | ✔ 4th to enter | — | 4th | — | never offered | **Strong; missed by screening** (see 1.3) |
| **Fireplaces** | r ≈ 0.49 | ✔ | — | — | — | supporting | Moderate |
| **SaleCondition** | ANOVA F = 43 | — | excluded | — | ~ (depends on 1299/524) | ✔ core | Moderate |
| ExterQual / BsmtQual | ANOVA F = 415 / 300 | — | ✘ p = 0.14 | BsmtQual 11th | — | ✘ removed | Overlap with OverallQual |
| **FullBath** | r = 0.60 | ✘ AIC drops it; smallest lasso coef | ✘ p = 0.78 | 12th | — | supporting (45% stable) | **Weak once size is in** |
| GarageArea | r = 0.65 | — | ✘ p = 0.78 | — | — | redundant with GarageCars | Redundant |
| TotRmsAbvGrd | r = 0.53 | — | ✘ p = 0.78 | — | — | redundant with GrLivArea | Redundant |
| **Sale year (YrSold)** | — | — | ✘ p = 0.94 | — | — | ✘ p = 0.27 | **No effect** |
| **Sale month (MoSold)** | — | — | — | — | — | ✘ p = 0.23 | **Weak** (p = 0.03 in 03's smaller model) |

Model 2's other core features (BsmtFinType1, Functional, MSSubClass, Exterior1st, CentralAir, Condition1, GarageType, BsmtExposure, HalfBath, GarageQual) were not tested in the tom notebooks, so the table leaves them out.

## 1.2 Key findings

**1. Quality, living area and neighborhood are the three features every method agrees on.**
- Screening: OverallQual has the highest correlation with log price (r = 0.82). GrLivArea is second among size measures (r = 0.70). Neighborhood is the strongest categorical (ANOVA p = 4e-243).
- HW AIC: forward selection adds OverallQual first and GrLivArea second.
- `solution`: these are the top two features in permutation importance.
- Model 2: GrLivArea, Neighborhood and OverallQual alone take CV error from 0.270 to 0.171.

**2. Effect sizes (holding the other features fixed):**

| Feature | Effect | Source |
|---|---|---|
| OverallQual | **+6% to +10% per point** (Model 2: +6.3%; `solution`: +8.0% [6.2, 9.7]; 01: +9.7%) | Model 2, `solution`, 01 |
| GrLivArea | **+9% to +14% per 500 sq ft** (`solution` +9.0% [1.9, 16.5]; 01 +11.7%, +14.3% without sales 1299/524). Elasticity 0.36 in Model 2 | `solution`, 01, Model 2 |
| Neighborhood | up to **30%** between the cheapest (IDOTRR) and most expensive (Crawfor) areas, at the same features | Model 2 |
| LotArea | **+7.9% per doubling** [5.6, 10.3] | `solution` |
| YearBuilt | +1.6% per decade [0.5, 2.8] | `solution` |
| OverallCond | about **+6.4% per point** (p ≈ 1e-57) | quick check on 01's fixed model (see 1.3) |
| Functional | up to 15% lower for homes with deductions | Model 2 |

In dollars (HW5, raw price, four area variables only), each extra 500 sq ft is worth:
- living area: $34,030
- basement: $24,169
- garage: $51,603
- lot: $102, which is not significant

**3. Living area's effect is about half what it looks like alone.**
- On its own, living area is worth **$107 per sq ft** (R² = 0.50).
- Adding OverallQual drops that to **$55.86 per sq ft** (HW4, omitted-variable bias).
- Bigger homes also tend to be higher quality, so the simple slope gives size credit that belongs to quality.

**4. Many strong-looking features are redundant once the others are included.**
- GarageArea duplicates GarageCars (r = 0.89).
- TotRmsAbvGrd and 1stFlrSF/2ndFlrSF duplicate GrLivArea.
- ExterQual and BsmtQual overlap with OverallQual.
- In `solution`'s 15-variable model with HC3, TotalBsmtSF, GarageCars, GarageArea, FullBath, TotRmsAbvGrd, ExterQual and BsmtQual are all **not significant** after the Benjamini–Hochberg adjustment. They share their information with other variables in the model.

**5. Full baths add little once size is known.**
- AIC drops FullBath in all three directions.
- It has the smallest lasso coefficient and BH-adjusted p = 0.78.
- Model 2 keeps it in only 45% of resamples.

**6. Sale timing barely matters.**
- 03 found a month effect (p = 0.030) in a 7-feature model. Summer prices were +2.8% vs winter, but that interval includes 0: [−0.7%, +6.4%].
- The year effect was not significant (p = 0.44).
- In larger models neither holds: Model 2 has year p = 0.27 and month p = 0.23, and `solution` has year p = 0.94.
- 2010 only covers January–July.

**7. Two sales distort the fit: Ids 1299 and 524.**
- Both are Edwards homes over 4,600 sq ft, sold as Partial (unfinished) for $160k–$185k.
- They rank 1st and 2nd by Cook's D in every model (01, HWbased, version1).
- Removing them raises the living-area effect: +11.7% → +14.3% per 500 sq ft, and +15.9% for the compact model's slope.
- It also halves GarageCars in the original model (3.8% → 1.95%).
- It makes Partial sales significant (+2.6% → +4.7%).
- Removing all 88 Cook's-flagged sales changes no conclusion.

**8. Several features in the original 205-column model aren't real effects.**
- PoolQC, Heating and Condition2 look significant only because of a handful of homes. All three have one level covering at least 95% of sales.
- The original model also fits 19 sales perfectly (leverage = 1), because some category levels have only one or two homes.

## 1.3 Gaps and disagreements to resolve

| Issue | Detail | Suggested fix |
|---|---|---|
| **OverallCond was screened out** | Its correlation with log price is −0.04, so the \|r\| > 0.25 screen dropped it from both the original model and Model 2. Once quality, size and age are held fixed it's strongly positive: +6.4% per point, p ≈ 1e-57, the 4th variable AIC adds. Older homes tend to be in worse condition, which hides the effect in a one-variable correlation. | Add OverallCond to Model 2's candidates. Say in the report that one-variable screening can miss features like this. |
| **YearBuilt vs YearRemodAdd** | Most notebooks keep YearBuilt. Model 2 keeps YearRemodAdd and drops YearBuilt (p = 0.19). | Report them as one "age" effect, or test them jointly. |
| **TotalBsmtSF and GarageCars** | Significant in Model 2 and in 01, but not in `solution`'s model, which also includes BsmtQual and GarageArea. | Their significance depends on which related variables are in the model. Report a joint test for each group. |
| **Sale month** | p = 0.03 in 03, not significant in larger models | Report it as weak and dependent on the model. |
| **Different splits** | Accuracy numbers come from different splits: 5-fold CV in 02, `damien` and `solution`; 80/20 holdouts in HWbased and `solution`. | Compare models only within the same split. |

## 1.4 Model accuracy across notebooks (log-price RMSE)

| Model | Variables | Error | Evaluation |
|---|---|---|---|
| Compact OLS (OverallQual, GrLivArea, GarageCars) | 3 | 0.167 | HWbased 80/20 holdout |
| 02 fixed log model | 7 | 0.168 | 02 5-fold CV |
| Team fixed model (01 / 03) | 7 | 0.147 | `damien` 5-fold CV |
| AIC-selected OLS | 8 | 0.120 | HWbased 80/20 holdout |
| Full 9-variable OLS / lasso | 9 | 0.1205 / 0.121 | HWbased 80/20 holdout |
| Original Model 1 | 205 columns | 0.137 | `damien` 5-fold CV |
| **Model 2** | 26 (78 coefficients) | **0.118** | `damien` 5-fold CV |
| Ridge (15 proposal variables) | 15 | 0.165 | `solution` 5-fold CV |
| Elastic net (engineered features) | all | 0.134 | `solution` 5-fold CV |
| CatBoost + elastic-net blend | all | 0.125 CV / 0.111 holdout | `solution` (not a linear model) |

Going from 3 to about 8 variables cuts error from about 0.167 to about 0.120. Beyond that the gains are small, even with 200 columns or gradient boosting.

---

# Part 2 — Methods used

## 2.1 Data preparation

| Method | Where | What it did / found |
|---|---|---|
| Category codes stored as numbers converted to categories (MSSubClass, MoSold) | `analysis`, all | MSSubClass was accidentally passed as a single number in the original design (version1). |
| Structural NA → "None"/"Absent" (no garage, basement, pool, etc.) | `analysis`, `solution`, Model 2 | `solution` labels a value Absent only when the matching area is also 0. |
| Missing numeric values filled with 0 | `analysis`, Model 1 | Pulled mean LotFrontage from 70.05 to 57.62 ft. |
| **LotFrontage: zero vs mean vs median plus a missing indicator** | 02, Model 2 | Error was nearly the same for all three. Zero filling created a false slope (−0.22% per 10 ft). |
| **Log transformation of the response** | 02, all | Skew 1.88 → 0.08. Shapiro W 0.827 → 0.897. Residual spread ratio 2.76 → 1.55. Error $22,527 → $20,597. The raw model gave 2 negative price predictions. |
| log1p of skewed predictors | `analysis`, Model 1/2 | |
| Ratings converted to ordered 0–5 scores | Model 2 | One coefficient per rating |
| Rare levels (fewer than 20 homes) merged; near-constant columns (≥ 95% one level) dropped | Model 2, 01 | Removed the 19 sales with leverage = 1 |
| Outlier removal (GrLivArea > 4000) | Model 2 | 4 homes removed |
| Most common level as the baseline category | Model 2, 01 (NAmes), 03 (2006, January) | |
| Engineered features (TotalFloorSF, TotalBaths, AgeAtSale, QualityTimesSize) | `solution` | Ridge CV 0.151 → 0.136 |

## 2.2 Screening and exploration

| Method | Where | Notes |
|---|---|---|
| Pearson correlation with log price (keep \|r\| > 0.25) | `analysis` | Kept 19 numeric features |
| **One-way ANOVA F test** per categorical (keep p < 0.01) | `analysis` | Kept 41 categoricals. Neighborhood is the strongest. |
| Scatterplots, histograms, boxplots | `analysis`, HWbased | |
| Data audit (duplicates, matching IDs, missingness) | `solution` | |

## 2.3 Simple linear regression theory (HW1–HW4, in HWbased / version1)

| Method | Result on Ames |
|---|---|
| Corrected sums (Sxx, Sxy, Syy) and variance/covariance identities | Checked numerically |
| Fixed, zero and estimated intercept models | Slope $88.6, $118.1 and $107.1 per sq ft |
| **t tests for the slope** (H₀: b = 0 and b = $100) | Both rejected (p = 4.5e-223 and 0.011) |
| **99% confidence and prediction intervals** | For a 1,500 sq ft home: mean $179k [175k, 183k]; single sale [$35k, $324k] |
| **SST = SSR + SSE, R²** | R² = 0.502 (living area alone) |
| Maximum likelihood vs OLS | Same coefficients; the variance estimate divides by n instead of n−2 |
| **Hat matrix and leverage** | Leverage ranges from 0.0007 near the mean to 0.043 for the 5,642 sq ft home |
| **Omitted-variable bias** | Adding OverallQual cuts the living-area slope from $107 to $56 |

## 2.4 Multiple regression inference

| Method | Where | Result |
|---|---|---|
| **Overall ANOVA F test** (direct sums of squares and nested intercept-only model) | HW5 | F(4, 1455) = 715, p < 1e-300 |
| **Partial (nested) F tests** | HW5, `analysis` | GrLivArea given the other areas: F = 608. Garage + lot jointly: F = 116 |
| **General linear hypotheses (Dβ = d)** | HW6 | Living-area and basement slopes differ (p = 5e-5 classical, but **p = 0.057 with HC3**) |
| CIs for coefficients; CI and PI for specific houses | HW6 | 99% PI width about $238k for both example homes |
| **HC3 robust standard errors** | HW6, 01, 03, `solution`, Model 2 | Needed because the residual spread isn't constant |
| **Wald F tests per variable (all levels of a categorical tested jointly)** | 03, `solution`, Model 2 | |
| **Benjamini–Hochberg multiple-testing adjustment** | `solution` | 7 of 15 proposal variables stay significant |
| Coefficients converted to percentages, 100(e^b − 1) | 01, 03, `solution`, Model 2 | |
| Contrast across several coefficients (summer vs winter months) | 03 | +2.8% [−0.7, +6.4] |
| Joint test of all removed variables | Model 2 | 22 variables, p = 0.33 |

## 2.5 Assumption checks

| Method | Where | Result |
|---|---|---|
| Residuals vs fitted plot, Q–Q plot, √\|residual\| plot | `analysis`, 02, HW7–8, Model 1/2 | Long lower tail (sales that sold far below their predicted price) |
| **Shapiro–Wilk** | 02 | Rejects normality on both scales; the log scale is better |
| **Jarque–Bera** | HW7–8 | Rejects (kurtosis 9.3 for the compact model, 39 for the full model) |
| **Breusch–Pagan (Koenker version)** | HW7–8, Model 2 | Rejects constant variance (p ≈ 1e-18 to 1e-50; Model 2 p ≈ 1e-13) |
| Residual spread by fitted-value quartile | 02 | |

## 2.6 Outliers and influence

| Method | Where | Cutoff | Result |
|---|---|---|---|
| **Standardized residuals** | `analysis`, HW7, 01 | \|d\| > 3 | 19 flagged in the original model |
| **Internally studentized residuals** | HW7 | \|r\| > 3 | |
| **R-student (externally studentized)** | `analysis`, HW7, 01, Model 2 | Bonferroni \|t\| > 4.158 | 11 flagged in the original model |
| **Leverage (hat values)** | HW7, 01, Model 2 | 2p/n | 19 sales with leverage = 1 in the original model |
| **Cook's distance** | 01, 03, HW7, Model 2 | 4/n | 1299 and 524 are the top two everywhere |
| **DFFITS, DFBETAS, COVRATIO** | HW7 | 2√(p/n), 2/√n, \|COVRATIO − 1\| > 3p/n | 89 / 178 / 116 flagged |
| **Refitting without influential sales** | 01, 03, HW7, Model 2 | | Signs and conclusions hold; the size of the living-area effect is sensitive |

## 2.7 Multicollinearity

| Method | Where | Notes |
|---|---|---|
| **VIF, automatic removal (> 10)** | `analysis` | 240 → 205 columns, but it removed GrLivArea and YearBuilt |
| VIF check (< 5 rule) | HW7–8 | All below 2.8 in the 9-variable model |
| Hand-picked removal of redundant variables, plus faster closed-form VIF | Model 2 | 6 redundant groups resolved |
| Correlation between pairs of predictors | Model 2 | GarageCars/GarageArea r = 0.89, etc. |

## 2.8 Model and variable selection

| Method | Where | Result |
|---|---|---|
| **Backward elimination by p-value** (HC3, α = 0.05) | Model 2 | 48 → 26 candidate variables |
| **Forward / backward / both-directions selection by AIC** | HW8 | All three pick the same 8 variables (drop FullBath) |
| **Lasso** (5-fold CV; 1-SE rule in Model 2) | HW8, Model 2 | Keeps all 9 (HW). Agrees on the top features (Model 2). |
| Ridge, elastic net | `solution` | Prediction only |
| Selection stability (20 random 80% subsamples) | Model 2 | Core features kept in at least 80% |
| Drop in R² when each feature is removed alone | Model 2 | |
| CV error as features are added in order of importance | Model 2 | |
| AIC, BIC, adjusted R² comparisons | HW8, Model 1/2 | |

## 2.9 Validation and prediction

| Method | Where |
|---|---|
| **5-fold cross-validation** (stratified by price in `solution`) | 02, `solution`, Model 2 |
| 80/20 holdout | HWbased, `solution` |
| Permutation importance | `solution` |
| Error broken down by price quintile and sale year (the cheapest homes are hardest to predict) | `solution` |
| Kaggle submission files | `solution`, Model 1/2 |

## 2.10 Outside the scope of applied linear models

These appear only in `tom/solution` and are fine for the Kaggle score but shouldn't be the basis of the inference write-up:
- CatBoost gradient boosting
- Huber loss
- Blending the linear and boosted models

---

## Suggested storyline for the report

1. **Screening** (correlation, ANOVA) shows quality, size and neighborhood dominate. It also misses OverallCond.
2. **Simple regression** shows $107 per sq ft. **Omitted-variable bias** halves that once quality is added.
3. **Multiple regression with F tests and HC3** shows what survives adjustment. Many features are redundant.
4. **Diagnostics:** the log scale is needed, and the variance isn't constant (HC3). Sales 1299 and 524 are influential, but removing them doesn't change the conclusions.
5. **Selection:** AIC, backward elimination and lasso agree on the core features. Model 2 (26 variables) has the best linear-model CV error, 0.118.
6. **Sale timing:** weak at most.
