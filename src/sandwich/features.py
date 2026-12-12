import numpy as np
import pandas as pd

from sandwich.data import load_sales, load_stores, load_weather

# The 9 factors left after notebook 04, minus Avg_Snow_Depth: it is blank for the
# Lake City and North Town stations (stores 16, 19, 23), so it would drop 153 rows.
WEATHER_COLS = [
    "Avg_Wind",
    "Avg_Precip",
    "Avg_Max_Temp",
    "Weather_Days_Precipitated",
    "Weather_Days_Snowed",
    "Weather_Days_With_Strong_Wind",
    "Weather_Cold_Days",
    "Weather_Bad_Weather_days",
]

# The significant weather x store pairs from notebook 03.
INTERACTIONS = [
    ("Weather_Bad_Weather_days", "Store_Big_Box"),
    ("Weather_Bad_Weather_days", "Store_Traveller_Clients"),
    ("Weather_Days_Precipitated", "Store_Drive_Through"),
    ("Avg_Max_Temp", "Store_Traveller_Clients"),
    ("Weather_Bad_Weather_days", "Store_Drive_Through"),
]

STORE_COLS = [
    "Store_Drive_Through",
    "Store_Near_School",
    "Store_Traveller_Clients",
    "Store_Minority_Clients",
    "Store_Competition_Fastfood",
    "Store_Competition_Otherfood",
    "Annual_Rent_Estimate",
    "Store_Big_Box",
    "Store_Free_Standing",
]


def encode_stores(stores):
    s = stores.copy()
    for col in ["Store_Drive_Through", "Store_Near_School", "Store_Traveller_Clients"]:
        s[col] = (s[col] == "Yes").astype(int)
    s["Store_Minority_Clients"] = s["Store_Minority_Clients"].notna().astype(int)
    s["Store_Big_Box"] = (s["Store_Location"] == "Big Box").astype(int)
    s["Store_Free_Standing"] = (s["Store_Location"] == "Free Standing").astype(int)
    return s


def add_lag(store_week):
    prev = store_week[["Store_num", "Date", "log_sales"]].copy()
    # Shift by calendar date, not row position, so a missing week leaves a gap instead of a wrong lag.
    prev["Date"] = prev["Date"] + pd.Timedelta(days=7)
    prev = prev.rename(columns={"log_sales": "lag_log_sales"})
    return store_week.merge(prev, on=["Store_num", "Date"], how="left")


def build_store_week():
    sales = load_sales()
    sw = sales.groupby(["Store_num", "Date"], as_index=False)["Sales"].sum()
    sw["log_sales"] = np.log(sw["Sales"])
    sw = add_lag(sw)

    dates = np.sort(sw["Date"].unique())
    sw["week"] = np.searchsorted(dates, sw["Date"]) + 1

    weather = load_weather()
    weather["Weather_Bad_Weather_Week"] = (weather["Weather_Bad_Weather_Week"] == "Yes").astype(int)

    df = (sw
          .merge(encode_stores(load_stores()), left_on="Store_num", right_on="Store_Num")
          .merge(weather, left_on=["Store_Weather_Station", "Date"],
                 right_on=["Weather_Station", "Weather_Date"]))

    for weather_col, store_col in INTERACTIONS:
        df[f"{weather_col}:{store_col}"] = df[weather_col] * df[store_col]

    return df.sort_values(["Date", "Store_num"]).reset_index(drop=True)


def build_item_units(store_week):
    sales = load_sales()
    units = sales.pivot_table(index=["Store_num", "Date"], columns="Description",
                              values="Sold", aggfunc="sum")
    # An item absent from a store-week sold 0; a few returns make weekly totals negative.
    index = store_week.set_index(["Store_num", "Date"]).index
    return units.reindex(index).fillna(0).clip(lower=0)
