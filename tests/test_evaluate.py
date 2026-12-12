import numpy as np
import pandas as pd

from sandwich.evaluate import fixed_split, random_week_split, score, smearing_factor, walk_forward


class SpyModel:
    calls = []

    def fit(self, df):
        self.max_train_week = df["week"].max()
        return self

    def predict(self, df):
        SpyModel.calls.append((self.max_train_week, df["week"].min()))
        return np.ones(len(df))


def test_walk_forward_never_trains_on_future(store_week):
    SpyModel.calls = []
    preds = walk_forward(SpyModel, store_week, start=26)
    assert len(SpyModel.calls) == 26
    for max_train, test_week in SpyModel.calls:
        assert max_train == test_week - 1
    assert set(preds["week"]) == set(range(27, 53))


class LagSpy:
    def fit(self, df):
        self.max_train_week = df["week"].max()
        return self

    def predict(self, df):
        LagSpy.max_train_week = self.max_train_week
        LagSpy.test_lags = df[["Store_num", "lag_log_sales"]].copy()
        return np.ones(len(df))


def test_fixed_split_trains_once_on_first_26_weeks(store_week):
    preds = fixed_split(LagSpy, store_week)
    assert LagSpy.max_train_week == 26
    assert set(preds["week"]) == set(range(27, 53))
    assert len(preds) == (store_week["week"] > 26).sum()


def test_fixed_split_never_uses_sales_after_training(store_week):
    fixed_split(LagSpy, store_week)
    week26 = store_week[store_week["week"] == 26].set_index("Store_num")["log_sales"]
    for store, lags in LagSpy.test_lags.groupby("Store_num")["lag_log_sales"]:
        assert np.allclose(lags, week26[store])


def test_random_split_same_seed_same_weeks(store_week):
    a, _ = random_week_split(store_week, seed=7)
    b, _ = random_week_split(store_week, seed=7)
    assert np.array_equal(a, b)


def test_random_split_different_seeds_differ(store_week):
    splits = {tuple(random_week_split(store_week, seed=s)[0]) for s in range(20)}
    assert len(splits) == 20


def test_random_split_is_a_partition(store_week):
    train, test = random_week_split(store_week, train_weeks=26, seed=3)
    assert len(train) == 26 and len(test) == 26
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(range(1, 53))


def test_smearing_is_one_for_perfect_fit():
    assert smearing_factor(np.zeros(10)) == 1.0


def test_score_known_values():
    p = pd.DataFrame({"actual": [100.0, 200.0], "predicted": [110.0, 180.0]})
    s = score(p)
    assert np.isclose(s["RMSE"], np.sqrt((10 ** 2 + 20 ** 2) / 2))
    assert np.isclose(s["MAE"], 15)
    assert np.isclose(s["MAPE_%"], 10)
