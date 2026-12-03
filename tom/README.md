# Ames housing prices

STAT 4355 Applied Linear Models · Team Code R Us

Our original question was **which characteristics of a house go along with its sale price?** We started with size, quality, and location, then asked what happened when we compared those features together. That led us to investigate unusual sales, check the assumptions of the regression, test whether sale timing mattered, and see how accurately we could predict prices for homes we held back.

**Start with [version1.ipynb](version1.ipynb) for the presentation.** It brings the original analysis, the homework methods, the three follow-up investigations, and the prediction experiment into one notebook. The individual notebooks provide the detailed work behind each part of the story. The original notebook retains its historical execution metadata. The combined notebook recomputes its screening and replays its saved VIF design.

## What is in this folder?

| File | What it shows |
|---|---|
| [analysis.ipynb](analysis.ipynb) | The original project analysis. It cleans the data, screens features, checks for overlapping predictors, fits a multiple regression, and identifies unusual sales. |
| [HWbased.ipynb](HWbased.ipynb) | The methods from Homeworks 1–8 applied to Ames. It contains the regression calculations, hypothesis tests, confidence and prediction intervals, influence checks, and model-selection comparisons. |
| [01_influential_sales.ipynb](01_influential_sales.ipynb) | What Cook’s distance says about unusual sales and how the estimated relationships change when we set selected sales aside. |
| [02_model_assumptions.ipynb](02_model_assumptions.ipynb) | How logging prices changes the errors, and what happens when we fill missing street frontage in different ways. |
| [03_sale_timing.ipynb](03_sale_timing.ipynb) | Whether prices differ by sale month or year after adjusting for the kinds of homes that sold. |
| [solution.ipynb](solution.ipynb) | The full 12-configuration prediction experiment, final holdout evaluation, and procedure for generating Kaggle predictions. |
| [version1.ipynb](version1.ipynb) | The combined, executed notebook with the presentation story and 22 figures. |
| [train.csv](train.csv), [test.csv](test.csv), [data_description.txt](data_description.txt) | The labeled sales, unlabeled competition records, and definitions of the original data columns. |
| [sample_submission.csv](sample_submission.csv), [submission.csv](submission.csv) | Kaggle’s expected file structure and our 1,459 predicted sale prices in the required order. |

## 1. What did we do in the original analysis?

### We cleaned the data and looked for price signals

We used 1,460 labeled sales from Ames, Iowa, recorded from 2006 through 2010. The target was **SalePrice**. We removed **Id** from the model and used the natural log of price, called **logSalePrice** in the original notebook. The log scale compresses the high-price tail and lets us interpret differences in terms of relative prices.

We filled blank categorical values with **None** and blank numeric values with **0** in the original analysis. A blank can mean that a feature is absent, as with some garage or basement fields. It can also mean a value is unknown. For example, **LotFrontage** measures how much street frontage the property has, and 259 homes had no recorded value. We revisit that assumption below.

Our first question was **whether a single housing characteristic tends to go along with higher prices**. For numeric columns, we used Pearson correlation with log sale price. For categorical columns, we used one-way ANOVA to check for price differences across groups.

| Actual data column | What it measures | Correlation with log sale price |
|---|---|---:|
| **OverallQual** | Overall material and finish quality | 0.817 |
| **GrLivArea** | Above-grade living area in square feet | 0.701 |
| **GarageCars** | Garage capacity in cars | 0.681 |
| **GarageArea** | Garage size in square feet | 0.651 |
| **TotalBsmtSF** | Total basement area in square feet | 0.612 |

**Neighborhood**, **ExterQual**, **BsmtQual**, and **KitchenQual** showed strong differences across their categories. Each comparison looked at one column and price. If larger homes also tend to have better finishes or sit in higher-priced neighborhoods, some of those differences can show up in the size correlation. That led us to ask **what still matters when we compare homes with similar characteristics?**

### We checked which columns carried overlapping information

The screening passed **19 numeric and 41 categorical fields**. The original **240 model columns** came from 19 numeric measures, 220 yes/no indicators, and one raw numeric **MSSubClass** code. We intended to treat **MSSubClass** as a category, but pandas converted it back to numeric during missing-value handling. The combined notebook reproduces the historical count and shows that explicitly encoding every selected category would have produced **253 columns before pruning**.

We used the variance inflation factor, or **VIF**, to see how well the other predictors could explain each column. **GarageCars** and **GarageArea** are a good example of why this matters. Both describe garage size in different units, so a regression can struggle to estimate their separate relationships with price. The original VIF procedure reduced the design to **205 predictors** using a cutoff of 10. **GrLivArea** dropped out during pruning, while other size measures such as **TotalBsmtSF**, **TotRmsAbvGrd**, and the log-transformed **1stFlrSF** stayed.

The fitted original regression explained **92.0% of the variation in log sale price** across the homes used to fit it. Its adjusted R² was **0.907**. Those are measures of fit on the original sample. A separate comparison on held-out homes answers how well the model predicts unfamiliar sales.

## 2. What did the original model miss?

A residual is the difference between a sale’s observed and fitted price on the model’s scale. We plotted residuals against fitted values, made Q–Q plots, and checked both standardized and externally studentized residuals. The standardized rule flagged **19 sales** and the stricter, Bonferroni-adjusted studentized rule flagged **11**. Those checks gave us sales to inspect.

The clearest example was **Id 1299**. It had **GrLivArea = 5,642**, **OverallQual = 10**, and **SalePrice = $160,000**. Another Edwards home, **Id 524**, had 4,676 above-grade square feet and sold for **$184,750**. Both were coded **SaleCondition = Partial**, meaning the house was unfinished when last assessed. That detail gives us a question about the sale circumstances, while the single recorded code does not establish why the sale went for that price.

We asked whether those sales merely had large residuals or whether they also pulled the fitted line. In the original model, **Id 1299 ranked first** by Cook’s distance and **Id 524 tied for second** among sales with a defined value. Cook’s distance was undefined for 19 rows with leverage effectively equal to one. We reported those separately.

Then we refit a smaller, fixed model with and without the two sales. Holding the other model variables fixed, the estimated association for **500 more square feet of GrLivArea** rose from **+11.7% to +14.3%** after leaving them out. The association stayed positive in the other influence sensitivity check as well. The magnitude depends on which sales are included, so both estimates belong in the interpretation. The main analysis retains the flagged sales. [Influential sales notebook](01_influential_sales.ipynb)

## 3. What did we learn about model assumptions and missing frontage?

**Hypothesis.** Logging **SalePrice** should make the errors more even because a fixed dollar difference has a different meaning for a low-priced house than for an expensive one.

Using the same five validation folds, the average dollar miss fell from **$22,527** for the raw-price regression to **$20,597** for the log-price regression. Shapiro–Wilk’s W rose from **0.827 to 0.897**, and the residual plots showed a more even spread across price ranges. The log model still had a heavy negative tail. Use the Q–Q plot to show that the transformation helped and where the remaining problems appear.

**Follow-up hypothesis.** Filling unknown **LotFrontage** with a typical measured value should make the estimate more plausible and might improve prediction.

Observed frontage averaged **70.05 feet**. Filling blanks with zero dropped the average over all homes to **57.62 feet**. We compared zero filling, mean filling, and a median plus a missing-value flag. The learned replacements were calculated inside the training portion of each fold.

| Frontage policy | Overall average dollar miss | Average dollar miss for homes missing frontage |
|---|---:|---:|
| Zero | $20,597 | $17,707 |
| Mean | $20,789 | $17,979 |
| Median plus missing flag | $20,776 | $17,702 |

The alternatives changed prediction error very little in this model. They did change the estimated frontage association. It was about **−0.22% per additional 10 feet** with zero filling and near zero with the other two treatments. That makes **LotFrontage** a good example of why a preprocessing choice can matter for interpretation even when prediction barely changes. [Model assumptions notebook](02_model_assumptions.ipynb)

## 4. What did we learn from the homework methods?

We applied the methods from HW1–HW8 using the Ames data. These were Python equivalents of the course calculations and R exercises.

- **HW1–2** cover centered sums and covariances, OLS with a free or fixed intercept, a regression through the origin, slope tests, and uncertainty for fitted prices.
- **HW3–4** connect Gaussian maximum likelihood to least squares, break down variation into fitted and residual components, draw 99% confidence and prediction bands, and show how the hat matrix measures leverage.
- **HW5–6** use multiple regression, ANOVA, partial F-tests, and joint restrictions on coefficients. We compare 99% confidence intervals for the mean with prediction intervals for individual houses.
- **HW7–8** cover standardized and studentized residuals, VIF, Cook’s distance, DFBETAS, DFFITS, and COVRATIO. We then compare forward, backward, and bidirectional AIC with Lasso.

Three findings work well as slides.

1. **Size and quality overlap.** In the simple dollar-price regression, an additional square foot of **GrLivArea** was associated with about **$107 higher SalePrice**. After accounting for **OverallQual**, the estimated difference fell to about **$56 per square foot**. This makes the difference between a one-feature and adjusted relationship visible.
2. **The average price is easier to estimate than one sale.** For an example 1,500-square-foot house in the simple model, the nominal 99% prediction interval ran from approximately **$34,600 to $323,900**. The confidence band for the average price at that size was much narrower. The difference is the extra uncertainty for a single house, and the residual diagnostics qualify the model’s nominal interval coverage.
3. **Expanding the model mattered more than which selection method we used.** In the homework comparison, all three AIC routes dropped **FullBath** and had holdout log-RMSE **0.1201**. Lasso kept all nine candidate predictors at the selected penalty, with **FullBath** having the smallest standardized slope, and scored **0.1211**. Those two scores were close on that split. [Homework methods notebook](HWbased.ipynb)

The homework notebook and the Kaggle notebook use different models and evaluation splits. Compare each score with its benchmark in the same notebook.

## 5. Did the time of sale matter?

We used **YrSold** and **MoSold** to ask whether similar homes sold at different prices at different times. The main comparison covered 2006–2009 and adjusted for property and transaction characteristics. A second comparison used January through June in all five years because 2010 has no August–December records and only six July sales.

The joint month test for 2006–2009 had **p = 0.030**, which gives some evidence of differences across months. The estimated summer–winter difference was **+2.8%**, with a **95% confidence interval from −0.7% to +6.4%**. That wider interval leaves the direction of the specific summer–winter difference uncertain. The year tests gave little evidence of a difference on either evaluation window.

These records describe homes that sold. Testing whether housing inventory or migration explains the pattern would require separate data on listings or inventory and household moves for the same time and geography. [Sale timing notebook](03_sale_timing.ipynb)

## 6. Could we predict the prices of unseen homes?

We reserved **292 of the 1,460 labeled sales** and compared 12 model configurations using five-fold cross-validation on the other 1,168. We started with Ridge regression on the proposal’s 15 predictors, expanded the feature set, engineered variables such as total floor area, and compared regularized regression with CatBoost and blends.

A few sales dominated the error, which motivated a robust loss called **Huber loss**. The first CatBoost Huber trial had an unsuitable starting point for log prices and scored **0.46440**. Centering the response inside each fold brought the score to **0.12763**, close to standard CatBoost’s **0.12801**. The best blend used **75% centered Huber CatBoost and 25% Elastic Net** and scored **0.12485** in development cross-validation.

| On the same 292 reserved sales | 15-feature Ridge | Selected blend |
|---|---:|---:|
| Log-RMSE | 0.13560 | **0.11136** |
| Mean absolute error in dollars | $17,411 | **$13,593** |

The blend reduced log-RMSE by about **18%** relative to the baseline. Log-RMSE measures errors on a relative scale and penalizes larger misses more. The dollar result is easier to say out loud. **Our final model missed by about $13,600 per home on average, compared with $17,400 for the baseline.** The lowest-priced fifth remained the hardest to predict.

We refit the chosen model on all 1,460 labeled sales to generate **1,459 predictions** for the separate Kaggle **test.csv**. The competition test file has no **SalePrice** column. The scores above are our local evaluation results. [Prediction notebook](solution.ipynb) · [Prediction CSV](submission.csv)

## Presentation order

1. **Open with the size and quality hypothesis.** Show the **GrLivArea** scatterplot, then explain what changed after you added **OverallQual**.
2. **Show the two interval bands.** Explain what we know about the average and how much a single home can vary.
3. **Show why we inspected individual sales.** Point to **Id 1299** on the Cook’s distance plot and show how the living-area estimate changed when we set it and **Id 524** aside.
4. **Show the checks that qualified our answer.** The log transformation made errors more even, and the calendar analysis found a possible month pattern with an uncertain summer premium.
5. **Close with the holdout comparison.** Put the two dollar errors side by side and ask what made the lowest-priced homes harder to predict.

## How to rerun

Open the notebook from inside the **tom** folder so its relative paths resolve to the files here. The newer notebooks were executed with Python 3.12. A Python environment with the following packages can run the combined notebook and the original analysis.

~~~bash
python -m pip install notebook ipykernel numpy==2.2.6 pandas==2.3.3 scipy==1.16.3 scikit-learn==1.7.2 statsmodels==0.14.6 matplotlib==3.10.7 seaborn catboost==1.2.10 Jinja2==3.1.6
python -m notebook version1.ipynb
~~~

The combined notebook refits the prediction finalists by default. Set **RUN_FULL_PREDICTION_SEARCH = True** in **version1.ipynb** to rerun all 12 trials. The provided **submission.csv** is already usable. Rerunning **solution.ipynb** regenerates that CSV in the current folder.
