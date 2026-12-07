# Ames housing insights

## Abstract

1. Basement area is a strong price signal and adds information that `GrLivArea` leaves out.
2. Neighborhood is a strong signal partly because quality, age, and garage size group together by neighborhood.
3. PCs combine measurements. PC1 is size and quality, PC2 is building up vs. spreading out, and PC3 is build era and lot size.
4. Homes with more space upstairs sold for more overall, but we didn’t find a clear upstairs premium after comparing similar homes.
5. Within the same neighborhood, homes built 10 years later tended to have **3.7% smaller lots**.
6. Prices go up a little as PC3 goes up, but the trend is weak and depends on how we account for PC1.

## 1. Basement area gives us information beyond above-grade living area

**Hypothesis.** Two homes can have the same `GrLivArea` and very different amounts of usable space below grade. `GrLivArea` counts above-grade living area. `TotalBsmtSF` counts total basement area, including unfinished space. See the [Ames data dictionary](../data_description.txt).

**What we found.** `TotalBsmtSF` had a **0.61** correlation with log sale price, the fifth-highest numeric correlation in the original screen. Its correlation with `GrLivArea` was **0.45**, so the two measurements overlap and still describe different parts of a home.

We checked whether the basement column adds information after accounting for `GrLivArea`, `OverallQual`, `GarageCars`, `YearBuilt`, and `Neighborhood`. Adding `TotalBsmtSF` moved in-sample R² from **83.9% to 84.6%**. The fitted price difference for another 500 sq ft of basement was **+4.9%**, with a 95% HC3 interval from **−0.2% to +10.4%**. The layout notebook found a clearer association with basement presence and the share that is finished than with total basement area alone. [Layout and basement analysis](05_house_layouts_and_clusters.ipynb)

**How to say it.** “Above-grade living area leaves out the basement, so we measured it separately. Basement area tracks with price, and how much of the basement is finished may tell us more than square footage alone.”

## 2. Neighborhoods group together many of the features that track with price

**Hypothesis.** `Neighborhood` is a strong price signal partly because homes in the same neighborhood tend to share traits such as age, quality, and garage size. We checked all eight top numeric predictors across the 25 neighborhoods using the 1,460 labeled sales.

| Price rank | Predictor | Correlation with log price | Share of feature variation between neighborhoods | Correlation with log price after subtracting neighborhood means |
|---:|---|---:|---:|---:|
| 1 | `OverallQual` | 0.817 | **51.7%** | 0.658 |
| 2 | `GrLivArea` | 0.701 | 27.6% | 0.662 |
| 3 | `GarageCars` | 0.681 | 38.4% | 0.463 |
| 4 | `GarageArea` | 0.651 | 33.0% | 0.464 |
| 5 | `TotalBsmtSF` | 0.612 | 26.6% | 0.468 |
| 6 | `1stFlrSF` | 0.597 | 26.2% | 0.502 |
| 7 | `FullBath` | 0.595 | 36.0% | 0.388 |
| 8 | `YearBuilt` | 0.587 | **78.1%** | 0.239 |

**How to read the table.** The middle percentage is the fraction of a feature’s variation associated with differences in its average across neighborhoods. For example, **51.7% of the variation in `OverallQual` is between neighborhood averages**. It is a measure of how much quality groups by neighborhood in this sample. The final column compares each home’s feature value and log price with their respective neighborhood averages, then calculates the correlation across homes. It removes differences in neighborhood averages from that comparison while leaving other housing characteristics unadjusted.

The answer is **yes, all eight top numeric predictors vary by neighborhood**. `YearBuilt` and `OverallQual` show the strongest neighborhood patterns. The drop in the `YearBuilt` correlation from **0.59 to 0.24** suggests that much of its raw price association goes together with differences between neighborhoods. `GrLivArea` still has a correlation of **0.66** after subtracting neighborhood means, so size separates higher- and lower-priced sales even within the same neighborhood.

| Neighborhood | Sales | Median `YearBuilt` | Median `OverallQual` | Median `GrLivArea` | Median `GarageCars` | Median `SalePrice` |
|---|---:|---:|---:|---:|---:|---:|
| `NoRidge` | 41 | 1995 | 8 | 2,418 sq ft | 3 | $301,500 |
| `NridgHt` | 77 | 2006 | 8 | 1,850 sq ft | 3 | $315,000 |
| `Edwards` | 100 | 1954 | 5 | 1,200 sq ft | 1 | $121,750 |

**How to read the examples.** Compare the rows across age, quality, size, and garage capacity. In `NoRidge` and `NridgHt`, several of the high-price predictors are high together. Those two neighborhoods also had a higher concentration of the newer, higher-quality K-means group, even though `Neighborhood` was left out when forming the groups. [Neighborhood clustering results](05_house_layouts_and_clusters.ipynb)

**Does neighborhood still add something?** On the original sample, an OLS model using the eight numeric columns had an R² of **81.3%** for log sale price. Adding `Neighborhood` raised it to **84.6%**. The overlap helps explain why neighborhood is a strong signal, and the additional fit suggests the label summarizes information beyond those eight features. The comparison measures in-sample fit and cannot tell us how much of the difference is due to location itself.

**How to say it.** “We found that many of the features most closely tied to price are concentrated in particular neighborhoods. Newer, higher-quality homes with bigger garages show up together. So part of the neighborhood signal comes from the kinds of houses that are located there.”

## 3. Homes with more space upstairs were larger, but the raw price premium faded after adjustment

**Hypothesis.** High PC2 describes homes with more recorded space upstairs and less space on the first floor and in the basement. Think of it as a **vertical layout slider**. “Skinnier” is a visual shorthand. The dataset gives us floor areas, so we can talk about a smaller first floor and more space upstairs. It cannot tell us the actual width or shape of the building. [PCA weights](04_principal_component_analysis.ipynb)

**What we saw.** The upstairs-heavy K-means group had a median of **1,740 sq ft of above-grade living area**, compared with **1,236 sq ft** in the mostly no-upstairs group. Its first floor was smaller, at **953 vs. 1,228 sq ft**. In the full sample, homes with recorded second-floor area sold for a raw median of **$177,000**, versus **$150,000** for homes with zero recorded upstairs area. The groups differ in total size as well as layout, which makes that raw price comparison hard to interpret.

**What changed when we compared similar homes.** The raw premium for recorded upstairs space disappeared after accounting for total living area, quality, age, neighborhood, and other characteristics. In the fuller model, a home with a typical upstairs share was estimated at **6.5% lower** than a home with zero recorded upstairs area, with a 95% confidence interval from **17.5% lower to 6.1% higher**. Among homes that already had upstairs space, putting 10 percentage points more of the same above-grade area upstairs was associated with **0.3% lower** price, with an interval from **2.0% lower to 1.4% higher**. We found no clear price premium for stacking the same living area upstairs in those comparisons. The interval for having upstairs space at all still leaves room for a meaningful difference. [Layout and price tests](05_house_layouts_and_clusters.ipynb)

**How to say it.** “The homes with more space upstairs tended to be larger overall, even though they had smaller first floors. They sold for more in the raw data. Once we compared homes with similar total living area and other characteristics, we couldn’t establish a separate premium for putting that space upstairs.”

## 4. PC3 has a weak positive price trend

**For the slide**

- **What PC3 captures.** Later build and remodel years push the score up. Larger lots and wider street frontage push it down.
- **What we tested next.** Within the same neighborhood, homes built 10 years later tended to have **3.7% smaller lots**. This came from a separate regression. The PCA used the housing measurements without neighborhood labels.

**How to say it.** “PCA brought build era and lot size together, so we went back to the original columns and tested when they were related.”

**How to read the scatterplot.** Each dot is one of 1,168 development homes. PC1 is on the horizontal axis, PC3 is on the vertical axis, and the color is the observed sale price. Purple marks lower prices and yellow marks higher prices. Look for color changes as you move up through a narrow band of PC1 scores. The color gradient is much clearer from left to right. PC1 had a **0.88** correlation with log sale price, compared with **0.07** for PC3. [PCA notebook](04_principal_component_analysis.ipynb)

**What we noticed.** The top quarter of PC3 scores had a median price of **$185,000**, compared with **$145,125** in the bottom quarter. The medians did not rise in every step. To test the overall trend, we modeled log sale price and used HC3 standard errors to allow for uneven error variance.

| Model | Estimated price difference per 1-point increase in PC3 | 95% interval | p-value |
|---|---:|---:|---:|
| PC3 alone | +2.2% | +0.2% to +4.2% | 0.029 |
| PC3 with a straight-line adjustment for PC1 | +2.2% | −0.4% to +4.9% | 0.102 |
| PC3 with a curved adjustment for PC1 | +0.9% | +0.04% to +1.7% | 0.040 |

**What it means.** The raw upward trend was small and statistically significant at the 5% level. Evidence for a separate PC3 price signal was less consistent once we accounted for PC1. The adjusted conclusion depended on whether we allowed PC1’s relationship with price to curve. This is an exploratory result from the homes plotted.

**How to say it.** “I noticed that homes higher on PC3 tended to sell for more. The raw trend was statistically detectable, but weak. After accounting for PC1, the result depended on how we modeled the relationship with price.”
