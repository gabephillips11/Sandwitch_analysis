import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Step size and plain-English label for each weather factor in the charts.
WEATHER_STEPS = {
    "Avg_Max_Temp": (10, "10°F warmer average high"),
    "Weather_Days_Precipitated": (1, "1 more day with rain or snow"),
    "Weather_Bad_Weather_days": (1, "1 more bad-weather day"),
    "Weather_Cold_Days": (1, "1 more cold day"),
    "Weather_Days_Snowed": (1, "1 more day of snowfall"),
    "Weather_Days_With_Strong_Wind": (1, "1 more day of strong wind"),
    "Avg_Wind": (1, "1 mph windier on average"),
    "Avg_Precip": (0.05, "0.05 in more rain per day"),
}

STORE_FEATURES = {
    "Store_Drive_Through": "Drive-through",
    "Store_Big_Box": "Big-box location",
    "Store_Strip_Mall": "Strip-mall location",
    "Store_Traveller_Clients": "Traveller clients",
    "Store_Near_School": "Near a school",
    "Store_Minority_Clients": "Minority clients",
}

STORE_TYPE_WEATHER = ["Avg_Max_Temp", "Weather_Days_Precipitated", "Weather_Bad_Weather_days"]


def _pct(b, step):
    return 100 * (np.exp(b * step) - 1)


def weather_effects(df):
    # Each factor on its own (store + factor), so each bar answers "what does a week with more of this look like?"
    avg_sales = df["Sales"].mean()
    rows = []
    for col, (step, label) in WEATHER_STEPS.items():
        fit = smf.ols(f"log_sales ~ C(Store_num) + {col}", df).fit()
        lo, hi = fit.conf_int().loc[col]
        pct, pct_lo, pct_hi = _pct(fit.params[col], step), _pct(lo, step), _pct(hi, step)
        rows.append({
            "factor": col, "label": label,
            "pct": pct, "pct_low": pct_lo, "pct_high": pct_hi,
            "dollars": avg_sales * pct / 100,
            "dollars_low": avg_sales * pct_lo / 100,
            "dollars_high": avg_sales * pct_hi / 100,
            "p_value": fit.pvalues[col],
            "weeks_with_factor": int((df[col] > 0).sum()),
        })
    return pd.DataFrame(rows).set_index("factor")


def store_type_effects(df):
    d = df.copy()
    d["Store_Strip_Mall"] = (d["Store_Location"] == "Strip Mall").astype(int)
    rows = []
    for weather in STORE_TYPE_WEATHER:
        step, label = WEATHER_STEPS[weather]
        for feature, feature_label in STORE_FEATURES.items():
            fit = smf.ols(f"log_sales ~ C(Store_num) + {weather} + {weather}:{feature}", d).fit()
            term = f"{weather}:{feature}"
            without = fit.params[weather]
            with_ = without + fit.params[term]
            rows.append({
                "weather": weather, "weather_label": label,
                "feature": feature, "feature_label": feature_label,
                "stores_with": int(d.loc[d[feature] == 1, "Store_num"].nunique()),
                "pct_with": _pct(with_, step),
                "pct_without": _pct(without, step),
                "difference_p_value": fit.pvalues[term],
            })
    return pd.DataFrame(rows)
