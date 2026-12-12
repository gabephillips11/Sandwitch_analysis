import numpy as np
import pandas as pd

from sandwich.features import INTERACTIONS, WEATHER_COLS


def test_row_count(store_week):
    # 520 store-weeks, minus store 24's missing week, minus 2 weeks with no North Town weather.
    assert len(store_week) == 517
    assert not store_week.duplicated(["Store_num", "Date"]).any()


def test_weeks_numbered_1_to_52(store_week):
    assert store_week["week"].min() == 1
    assert store_week["week"].max() == 52
    week_of_date = store_week.groupby("Date")["week"].nunique()
    assert (week_of_date == 1).all()


def test_no_missing_model_inputs(store_week):
    assert store_week[WEATHER_COLS].notna().all().all()
    assert store_week["log_sales"].notna().all()


def test_lag_is_previous_calendar_week(store_week):
    s2 = store_week[store_week["Store_num"] == 2].set_index("Date")
    d = pd.Timestamp("2012-04-08")
    assert np.isclose(s2.loc[d, "lag_log_sales"], s2.loc[d - pd.Timedelta(days=7), "log_sales"])


def test_lag_missing_after_gap(store_week):
    s24 = store_week[store_week["Store_num"] == 24].set_index("Date")
    assert np.isnan(s24.loc[pd.Timestamp("2012-08-12"), "lag_log_sales"])
    assert store_week.loc[store_week["week"] == 1, "lag_log_sales"].isna().all()


def test_interaction_columns(store_week):
    for w, s in INTERACTIONS:
        assert np.allclose(store_week[f"{w}:{s}"], store_week[w] * store_week[s])
