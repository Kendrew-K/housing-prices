Ames Housing Price — Inference Analysis (two models + feature relevance)
Stat 4355 Project — Team Code R Us (Pham, Delgado, Kok, Argueta)

Goal: find which structural and environmental features of a home significantly affect its sale price, using multiple linear regression (inference-focused: coefficient interpretation, VIF, backward elimination, partial F / Wald tests).

The notebook fits two models to the Kaggle "House Prices" data, compares them, and then asks which features are relevant and crucial:

Model 1: our original pipeline, rebuilt exactly.
Model 2: a revised pipeline that fixes the data-cleaning and modeling problems found in a review of Model 1.
Part 4: a feature scorecard across Model 1, Model 2, lasso and the team's fixed models (notebooks 01–03).
Files
File	What it is
analysis_two_models.ipynb	The notebook. Saved with all outputs and plots.
train.csv	Kaggle training data: 1,460 houses, 79 predictors plus SalePrice.
test.csv	Kaggle test data: 1,459 houses with no SalePrice.
submission_model1_original.csv	Model 1's predicted prices for test.csv, in Kaggle submission format.
submission_model2_revised.csv	Model 2's predicted prices for test.csv, in Kaggle submission format.
How to run
Put train.csv and test.csv in the notebook's folder, its parent folder, or a housing-prices subfolder. This is the same path search the team notebooks use.
Install the packages: numpy, pandas, scipy, matplotlib, seaborn, statsmodels, scikit-learn, patsy.
Run all cells. A full run takes about 12 minutes; most of that is the 20 resampled backward eliminations in Part 4. The notebook works with statsmodels before and after version 0.15.
Notebook layout
Part	Contents
Setup	Load the train and test data; define shared Wald-test, VIF and diagnostics functions.
Part 1: Model 1	Original 205-column model, residual and influence diagnostics.
Part 2: Model 2	Revised cleaning, screening, hand-picked collinearity choices, Breusch–Pagan test, backward elimination with HC3 Wald tests, joint test of removed variables, sale-timing test, diagnostics, Cook's-distance sensitivity refit, coefficient interpretation.
Part 3: Comparison	Fit statistics side by side, 5-fold cross-validation on the same houses, Kaggle submission files.
Part 4: Feature relevance	Significance, unique contribution (ΔR²), practical size, selection stability, lasso, CV-error curve, team-model comparison, feature scorecard with tiers.
Alignment with the team notebooks
Team notebook	What this notebook adopts
01_influential_sales	Model 1 is rebuilt from 01's frozen 205-column list, matching it exactly (rank 206, R² = 0.9202). Model 2 is refit without its Cook's-flagged sales as a sensitivity check. Rows are labelled by Kaggle Id, as in 01.
02_model_assumptions	log(SalePrice) is the response. Missing LotFrontage is filled with the training median plus a missing indicator.
03_sale_timing	YrSold and MoSold enter as categories, with baselines 2006 and January. They are always offered to Model 2 and tested jointly.
All three	HC3 standard errors and Wald F tests for each variable. A Breusch–Pagan test (p ≈ 1e-13) confirms the residual variance is not constant, so HC3 is needed.
What changed between Model 1 and Model 2
Area	Model 1 (original)	Model 2 (revised)	Why
Outliers	none removed	the 4 houses over 4,000 sq ft are removed	The dataset's author (De Cock, 2011) recommends it. Notebook 01 shows Ids 1299 and 524 are the most influential sales in Model 1.
GarageYrBlt	missing filled with 0	dropped	Year 0 made the houses without a garage high-leverage points, and the column nearly duplicates YearBuilt.
LotFrontage	missing filled with 0	training median + missing indicator	Notebook 02: a missing value means the frontage is unknown, not zero.
Near-constant columns	kept	dropped when one level covers ≥ 95% of homes	These columns hold almost no information.
Rare levels	kept	levels with fewer than 20 homes merged into "Other"	In Model 1, 19 sales are fit perfectly (leverage = 1).
Quality and condition ratings	3–4 dummies each	one ordered 0–5 score each	Each rating becomes one interpretable coefficient.
Multicollinearity	automatic VIF loop	redundant variables dropped by hand, with a reason for each	The VIF loop removed GrLivArea and YearBuilt.
Sale timing	screened out	always offered to the model	Notebook 03
Baseline levels	alphabetically first level	most common level (2006 and January for timing)	Lower dummy VIFs; easier comparisons.
Inference	classical OLS	HC3 standard errors and Wald tests	Unequal variance (Breusch–Pagan); team convention.
Variable selection	screening + VIF only	+ backward elimination (α = 0.05) and a joint test of the removed variables	The class's inference tools.
Hand-picked collinearity choices:

Kept	Dropped	Reason
GrLivArea	1stFlrSF, 2ndFlrSF, TotRmsAbvGrd	Living area is exactly the sum of the floors; room count tracks living area (r = 0.83).
TotalBsmtSF	BsmtFinSF1, BsmtFinSF2, BsmtUnfSF	The three parts add up exactly to the total.
GarageCars	GarageArea	r = 0.89
GarageQual	GarageCond	r = 0.96
Exterior1st	Exterior2nd	Identical for 85% of houses.
MSSubClass	BldgType	MSSubClass 90 and 190 are exactly the duplexes and two-family homes.
Model results
Model 1 (original)	Model 2 (revised)
Rows	1,460	1,456
Parameters	206	78 (26 variables)
R² / adjusted R²	0.920 / 0.907	0.923 / 0.919
AIC / BIC	−1817 / −728	−2143 / −1731
Residual SE (log $)	0.122	0.113
5-fold CV RMSE (log $), same 1,456 houses	0.137	0.118
Houses fit perfectly (leverage = 1)	19	0
Backward elimination removed 22 of 48 candidates. Their joint HC3 Wald test (p = 0.33) shows that, together, they add nothing.
Sale timing: in the full candidate model, neither year (p = 0.27) nor month (p = 0.23) is significant. Both were removed. Notebook 03 found a month effect (p = 0.03) in a 9-variable model; it does not survive once the other features are held fixed.
Sensitivity (notebook 01's method): refitting without the 103 Cook's-flagged sales leaves every numeric effect with the same sign, and every 95% HC3 interval still excludes 0.
Feature relevance (Part 4)
Each feature was judged on six checks:

HC3 significance
Unique contribution (the drop in R² when it alone is removed)
Practical size (the price change for a typical difference)
Selection stability (how often backward elimination keeps it on 20 random 80% subsamples)
Lasso entry order
The cross-validated error curve as features are added in order of importance
Core (19) — kept in at least 80% of resamples, and needed to get within 1 SE of Model 2's CV error:

GrLivArea, Neighborhood, OverallQual, BsmtFinType1, SaleCondition, LotArea, Functional, TotalBsmtSF, YearRemodAdd, MSSubClass, Exterior1st, CentralAir, GarageCars, Condition1, GarageType, BsmtExposure, KitchenQual, HalfBath, GarageQual

Supporting (7) — significant in Model 2 but add little accuracy, or are less stable:

LotConfig, HeatingQC, WoodDeckSF, Foundation, Fireplaces, FullBath (kept in 45% of resamples), MasVnrType (30%)

Key observations:

The first three features carry most of the model: living area, neighborhood and overall quality.
CV RMSE goes from 0.270 with living area alone, to 0.171 with the top three, to 0.132 with the top nine.
The remaining 17 features bring it down only to 0.118.
Largest practical effects:
neighborhood: 30% between IDOTRR and Crawfor
living area: an elasticity of 0.36, so 10% more area means about 3.6% higher price
overall quality: +6.3% per point
functionality: up to 15% lower for homes with deductions
The team's fixed model (OverallQual, GrLivArea, YearBuilt, TotalBsmtSF, GarageCars, Neighborhood, SaleCondition) has CV RMSE 0.147, against 0.118 for Model 2. The extra features are worth about 20% in accuracy.
YearBuilt is significant in the team's 7-variable model but is removed from Model 2 (p = 0.19, kept in 45% of resamples). Once remodel year, quality and dwelling type are in the model, construction year adds little.
Lasso agrees on what matters most. Quality, living area, garage, basement size and kitchen quality are the first to enter, and lasso's CV error (0.119) is close to Model 2's. It also picks correlated quality and age proxies early (YearBuilt, GarageFinish, ExterQual) that backward elimination removed. At the 1-SE λ, lasso still keeps at least one dummy of almost every categorical variable, so it is a cross-check rather than a tiering rule.
Significant in Model 1 but not in Model 2:
HouseStyle: covered by MSSubClass.
BldgType, BsmtFinSF1, 1stFlrSF, TotRmsAbvGrd: redundant, see the collinearity table.
Condition2, Heating, PoolQC: near-constant. Their significance in Model 1 comes from a handful of houses.
Notes and caveats
Faster VIF and Wald tests. VIFs use the closed form (the diagonal of the inverse correlation matrix), and Wald tests are computed directly. Both were checked to give the same values as statsmodels.
Two VIFs in Model 2 are just above 10: GarageQual and GarageType[None]. All the garage variables mark houses with no garage, so the GarageType[None] effect can't be read alone. Read it together with GarageCars = 0 and GarageQual = 0.
Test-set handling: each model's cleaning is applied to test.csv using only values learned from train.csv. test.csv has no prices, so the submission files must be uploaded to Kaggle for an out-of-sample score.
Limitations (for the write-up)
Selection and inference on the same data: p-values and intervals are somewhat optimistic. The resampling shows how stable the selection is, but it does not correct the p-values.
ΔR² understates shared effects: correlated features such as size and quality split credit.
Outlier removal: Model 2 describes typical-size homes. The 4 houses over 4,000 sq ft were excluded.
Rating scores assume equal steps between levels, and a score of 0 also stands for "feature absent".
Merged levels: levels with fewer than 20 sales are grouped as "Other".
Sale timing: 2010 covers only January–July.
HC3 assumes independent sales. Sales that share neighborhood or time shocks could make intervals optimistic.
Data sources considered
The project uses only the Kaggle data. Other sources reviewed:

The full 2,930-house De Cock dataset: not used, by choice.
Zillow: the public API was shut down in 2021. Zillow's research files only give price averages by area.
FRED/FHFA Ames house price index: area-level only.
City of Ames Assessor records: no bulk download found.
