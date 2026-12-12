import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sandwich.evaluate import smearing_factor
from sandwich.features import INTERACTIONS, STORE_COLS, WEATHER_COLS

INTERACTION_COLS = [f"{w}:{s}" for w, s in INTERACTIONS]


def usable_terms(df, terms, store_fe):
    # Drops terms that add nothing in this training window (e.g. snow days in a summer-only window,
    # or bad-weather days identical to rain days before any cold weeks), which would make the fit singular.
    base = [np.ones(len(df))]
    if store_fe:
        base += [(df["Store_num"] == s).to_numpy(float) for s in sorted(df["Store_num"].unique())[1:]]
    X = np.column_stack(base)
    rank = np.linalg.matrix_rank(X)
    kept = []
    for term in terms:
        candidate = np.column_stack([X, df[term].to_numpy(float)])
        new_rank = np.linalg.matrix_rank(candidate)
        if new_rank > rank:
            X, rank = candidate, new_rank
            kept.append(term)
    return kept


class NaiveLastWeek:
    def fit(self, df):
        self.store_mean = df.groupby("Store_num")["Sales"].mean()
        return self

    def predict(self, df):
        last_week = np.exp(df["lag_log_sales"])
        return last_week.fillna(df["Store_num"].map(self.store_mean)).to_numpy()


class StoreAverage:
    def fit(self, df):
        self.store_mean = df.groupby("Store_num")["Sales"].mean()
        return self

    def predict(self, df):
        return df["Store_num"].map(self.store_mean).to_numpy()


def _rhs(terms):
    # "W:S" is both a precomputed column (used by usable_terms) and patsy's interaction syntax.
    return " + ".join(terms)


class OLS:
    def __init__(self, terms):
        self.terms = terms

    def fit(self, df):
        self.used_terms = usable_terms(df, self.terms, store_fe=True)
        self.formula = f"log_sales ~ C(Store_num) + {_rhs(self.used_terms)}"
        self.result = smf.ols(self.formula, data=df).fit()
        self.smear = smearing_factor(self.result.resid)
        return self

    def predict(self, df):
        return np.exp(self.result.predict(df).to_numpy()) * self.smear


class MixedEffects:
    def __init__(self, terms, random_slope=None):
        self.terms = terms
        self.random_slope = random_slope

    def fit(self, df):
        self.used_terms = usable_terms(df, self.terms, store_fe=False)
        self.formula = f"log_sales ~ {_rhs(self.used_terms)}"
        re_formula = f"~{self.random_slope}" if self.random_slope in self.used_terms else "~1"
        model = smf.mixedlm(self.formula, data=df, groups=df["Store_num"], re_formula=re_formula)
        with warnings.catch_warnings():
            # Variance estimates near zero with only 10 stores trigger harmless boundary warnings.
            warnings.simplefilter("ignore")
            self.result = model.fit(reml=True, method="lbfgs")
        self.smear = smearing_factor(self.result.resid)
        return self

    def predict(self, df):
        # result.predict() returns fixed effects only; each store's random effects are added here.
        pred = self.result.predict(df).to_numpy().copy()
        effects = self.result.random_effects
        for i, (store, row) in enumerate(zip(df["Store_num"], df.itertuples())):
            re = effects.get(store)
            if re is None:
                continue
            for name, value in re.items():
                pred[i] += value if name == "Group" else value * getattr(row, name)
        return np.exp(pred) * self.smear


class SklearnModel:
    def __init__(self, estimator, feature_cols, store_dummies=False, scale=False):
        self.estimator = estimator
        self.feature_cols = feature_cols
        self.store_dummies = store_dummies
        self.scale = scale

    def _X(self, df):
        X = df[self.feature_cols].copy()
        if self.store_dummies:
            for store in self.stores:
                X[f"store_{store}"] = (df["Store_num"] == store).astype(int)
        return X

    def fit(self, df):
        self.stores = sorted(df["Store_num"].unique())
        X = self._X(df)
        y = df["log_sales"]
        self.pipeline = make_pipeline(StandardScaler(), self.estimator) if self.scale else self.estimator
        self.pipeline.fit(X, y)
        self.feature_names = list(X.columns)
        self.smear = smearing_factor(y - self.pipeline.predict(X))
        return self

    def predict(self, df):
        return np.exp(self.pipeline.predict(self._X(df))) * self.smear


LINEAR_FEATURES = WEATHER_COLS + INTERACTION_COLS
TREE_FEATURES = WEATHER_COLS + STORE_COLS + ["lag_log_sales"]


def model_zoo():
    return {
        "Naive (last week)": NaiveLastWeek,
        "Store average": StoreAverage,
        "OLS fixed effects": lambda: OLS(WEATHER_COLS),
        "OLS + interactions": lambda: OLS(LINEAR_FEATURES),
        "Mixed effects": lambda: MixedEffects(LINEAR_FEATURES, random_slope="Weather_Bad_Weather_days"),
        "Lasso": lambda: SklearnModel(LassoCV(cv=5, random_state=0, max_iter=50_000),
                                      LINEAR_FEATURES, store_dummies=True, scale=True),
        "Ridge": lambda: SklearnModel(RidgeCV(alphas=np.logspace(-3, 3, 25)),
                                      LINEAR_FEATURES, store_dummies=True, scale=True),
        "Random forest": lambda: SklearnModel(
            RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1),
            TREE_FEATURES),
        "Gradient boosting": lambda: SklearnModel(
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                          min_samples_leaf=10, random_state=0),
            TREE_FEATURES),
    }
