# Sandwich Analytics: How Weather Moves Restaurant Revenue

![tests](https://github.com/gabephillips11/Sandwitch_analysis/actions/workflows/tests.yml/badge.svg)

How does weather change weekly sales at a sandwich chain, which stores feel it most, and can it be
used to forecast revenue? This project compares 9 models on one year of sales from 10 stores.

## Code structure
```
├── data/raw/                  original data files, unmodified
├── notebooks/                 the analysis, run in order
│   ├── 01-04                  explore: target, correlations, interactions, overlapping factors
│   ├── 05-09                  models and walk-forward comparison
│   ├── 10_item_weather        which menu items react to weather
│   ├── 11_forecast_26_weeks   train once, forecast every store for the second half of the year
│   └── 12_weather_effects     weather effect in dollars and by store type
├── src/sandwich/              shared code used by every notebook
│   ├── data.py                load the raw files
│   ├── features.py            build the store-week table
│   ├── models.py              the 9 models
│   ├── evaluate.py            train/test splits and error metrics
│   ├── effects.py             weather effects
│   └── plots.py               charts
├── src/run_comparison.py      reruns everything and rewrites results/
├── results/                   every table (CSV) and chart (PNG) below
└── tests/                     24 automated checks
```

## Data
One year (April 2012 – March 2013) of weekly sales from 10 stores of a quick-serve sandwich chain:
79,459 item-level sales rows, plus weekly weather from 5 airport stations, store attributes
(drive-through, location type, clientele, rent) and county demographics, crime and employment.
Sales were summed to **517 store-weeks** (52 weeks × 10 stores, minus 3 with missing data).

**Credit:** the dataset was collected and published by Spaulding, Hassler, Edwards and Cazier.

> Spaulding, T., Hassler, E., Edwards, C., & Cazier, J. (2020). *Sandwich Analytics: A Dataset
> Comprising One Year's Weekly Sales Data Correlated with Crime, Demographics, and Weather*
> (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/6htjnfs78b.2
> Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files in `data/raw/` are unmodified.

## Why log revenue
Every model predicts the **log** of weekly sales, for two reasons:

1. **It's the most normal shape.** Raw sales are skewed (skewness 1.04) because a few big stores have much higher weeks. The log brings that down to 0.34, which suits regression.
2. **Effects become percentages.** Store 2 sells about $17,300 a week and store 24 about $5,700. A rainy day can't cost both the same dollar amount, but it can cost both the same *percentage*. On a log scale, every coefficient reads as a % change.

Predictions are converted back to dollars at the end, with a standard correction (Duan's smearing) so they aren't biased low.

## Models and how they perform

| Model | What it uses |
| Naive | last week's sales (the baseline to beat) |
| Store average | the store's average so far |
| OLS fixed effects | store + 8 weather factors (standard regression) |
| OLS + interactions | adds weather × store type, e.g. rain × drive-through |
| Mixed effects | regression where each store gets its own baseline and bad-weather effect |
| Lasso / Ridge | regression that shrinks weak effects |
| Random forest / Gradient boosting | machine-learning tree models, with last week's sales |

All models train on weeks 1–26 (Apr–Sep) and are tested on weeks 27–52 (Oct–Mar), in two ways.

### Blanket prediction: forecast the whole second half at once
Each model trains **once** on weeks 1–26 and predicts all 26 remaining weeks for every store, like building a half-year budget. It never sees another week of sales.

![26-week scoreboard](results/figures/fixed_26wk_scoreboard.png)

| Model | Typical weekly error (RMSE) | vs naive | 26-week chain total |
| **OLS fixed effects** | **$1,467** | **2.8% better** | off by 2.9% |
| OLS + interactions | $1,484 | 1.7% better | off by 2.2% |
| Lasso | $1,493 | 1.1% better | off by 2.5% |
| Mixed effects | $1,495 | 0.9% better | off by 2.3% |
| Naive (week 26 repeated) | $1,509 | — | off by 3.7% |
| Ridge | $1,519 | 0.7% worse | off by 3.2% |
| Gradient boosting | $1,526 | 1.2% worse | off by 2.7% |
| Random forest | $1,582 | 4.9% worse | off by 3.9% |
| Store average | $1,888 | 25.1% worse | off by 12.2% |

**Weather models win here.** The naive forecast stays stuck at September levels all winter, while the weather models know winter is colder and wetter and forecast lower sales. The best model gets each store's half-year revenue within 1–9% of actual.

![26-week store totals](results/figures/fixed_26wk_store_totals.png)

### Walk-forward predictions: forecast one week at a time
Each model predicts **next week only**, then that week's real sales are added and it retrains, from week 27
to week 52. This is like a manager forecasting every Monday.

![walk-forward scoreboard](results/figures/scoreboard.png)

| Model | Typical weekly error (RMSE) | Average % error | vs naive |
| **Naive (last week)** | **$1,259** | **10.3%** | — |
| Random forest | $1,261 | 10.4% | 0.2% worse |
| Lasso | $1,333 | 11.3% | 5.9% worse |
| Ridge | $1,337 | 11.4% | 6.2% worse |
| Gradient boosting | $1,347 | 11.2% | 7.0% worse |
| OLS + interactions | $1,361 | 11.8% | 8.1% worse |
| Mixed effects | $1,372 | 11.8% | 9.0% worse |
| OLS fixed effects | $1,396 | 11.9% | 10.9% worse |
| Store average | $1,660 | 14.6% | 31.8% worse |

**Nothing beats "next week = this week".** Sales have strong week-to-week momentum, and last week's number captures more of it than weather does. The random forest ties naive because it relies mostly on last week's sales. A repeated random-split check (20 random sets of test weeks) gives the same top two.

**Where every model misses:** Thanksgiving and Christmas weeks, which none of the models know about.

![store 2 predictions](results/figures/store2_predictions.png)

## Findings

### Weather and revenue
Change in a typical store's weekly sales (about $9,470) for each weather factor on its own:

![weather effects](results/figures/weather_effects.png)

- **10°F warmer week: +$316 (+3.3%)**
- **1 more day of rain or snow: −$256 (−2.7%)**
- 1 more cold day: −$294 (−3.1%)
- **1 more day of snowfall: −$736 (−7.8%)**, the biggest reliable effect

### Store features that soften or worsen the weather

![weather by store type](results/figures/weather_by_store_type.png)

| Feature | Effect of 1 more rain-or-snow day | vs stores without it |
| **Big-box location** | **−1.0%** | −3.4%: **protects** against weather |
| **Drive-through** | **−4.6%** | −2.2%: **worsens** it |
| **Traveller clientele** | **−4.4%** | −2.0%: **worsens** it |
| Strip-mall location | −3.4% | −1.7%: worsens it |
| Near a school | −3.5% | −2.1%: no clear difference |
| Minority clientele | −3.1% | −2.3%: no clear difference |

- **Big-box stores are the most weather-proof.** Customers are already inside a larger shopping destination. They also gain the least from warm weeks (+1.2% per 10°F vs +4.2%).
- **Drive-through and traveller stores are the most exposed** to rain and bad weather.
- A mixed-effects model, never told the store types, independently ranked the 3 big-box stores as least hurt by bad weather and the 2 drive-throughs among the most.

### Menu items and weather
Holding store traffic fixed, **46 of 71** regular menu items shift with temperature:

- **Cold weeks favor hot food.** Per 10°F colder week, steak & cheese, Philly cheesesteak, melts and coffee each gain roughly 9–13% in units.
- **Warm weeks favor fresh, cold items.** Avocado add-ons (+30% per 10°F warmer) and the sub of the month (+41%) rise.
- **Bad-weather days** push up steak & cheese, Philly, bacon add-ons and coffee, while cold-cut, BMT and savory-turkey subs fall.

### Other findings
- **Store size, not county, drives revenue level.** Rent and location type track how big a store's sales are.
  County demographics, crime and employment showed no reliable link.
- **Interactions help the models.** Adding store type × weather terms cut OLS walk-forward error by $35.

## Core questions this answers
1. **How much does weather move sales?** Roughly ±3% per typical weather change, up to −8% per snow day.
2. **Does it hit every store the same?** No. Big-box stores are protected; drive-throughs and traveller stores suffer most.
3. **What's the best way to forecast?** One week ahead, last week's sales. A half-year ahead, a store + weather regression.
4. **What should a store sell when weather turns?** Push hot sandwiches and coffee in cold, wet weeks.

## Limitations
- **Small data pool.** Only 10 stores and 52 weeks. Store-type findings rest on 2–6 stores per group, and store-level comparisons on n = 10, so they are patterns to confirm, not firm rules.
- **One year only.** Weather and season move together, so some "weather" effects may really be seasonal, and no model can learn yearly patterns from a single year.
- **No holidays.** Thanksgiving and Christmas cause the biggest forecast errors.
- **Actual weather stands in for a forecast.** A real forecast would only have predicted weather, which is less accurate.
- **Missing data.** Snow depth is blank for 2 of 5 weather stations and was left out; 3 store-weeks are missing.
- **Seasonal promotions** (sub of the month, value meals) can look like weather effects at the item level.
- **Many tests.** Early correlation and interaction tests were not corrected for multiple comparisons, so a few significant results may be chance. The menu-item analysis is corrected.

## Run it
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q                      # 24 checks, e.g. that no model ever trains on future weeks
python src/run_comparison.py   # rebuilds every table and chart in results/
```
Then open the notebooks in `notebooks/` in order. Tools: Python, pandas, statsmodels, scikit-learn, SHAP,matplotlib, pytest, GitHub Actions.
