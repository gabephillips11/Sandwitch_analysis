import numpy as np
import pandas as pd

TRAIN_WEEKS = 26


def smearing_factor(log_residuals):
    # Duan smearing: exp(mean log prediction) underestimates the mean in dollars.
    return float(np.mean(np.exp(log_residuals)))


def _predict_split(make_model, train, test):
    model = make_model().fit(train)
    return pd.DataFrame({
        "Store_num": test["Store_num"].to_numpy(),
        "Date": test["Date"].to_numpy(),
        "week": test["week"].to_numpy(),
        "actual": test["Sales"].to_numpy(),
        "predicted": model.predict(test),
    })


def walk_forward(make_model, df, start=TRAIN_WEEKS):
    parts = []
    for w in range(start + 1, df["week"].max() + 1):
        parts.append(_predict_split(make_model, df[df["week"] < w], df[df["week"] == w]))
    return pd.concat(parts, ignore_index=True)


def fixed_split(make_model, df, train_weeks=TRAIN_WEEKS):
    train = df[df["week"] <= train_weeks]
    test = df[df["week"] > train_weeks].copy()
    # Trained once, so actual sales after week 26 are never known: every test week gets the last known week as its lag.
    last_known = train.sort_values("week").groupby("Store_num")["log_sales"].last()
    test["lag_log_sales"] = test["Store_num"].map(last_known)
    return _predict_split(make_model, train, test)


def fixed_forecasts(models, df):
    return {name: fixed_split(make_model, df) for name, make_model in models.items()}


def prediction_table(preds):
    # One row per store-week: actual sales and every model's prediction side by side.
    first = next(iter(preds.values()))
    table = first[["Store_num", "Date", "week", "actual"]].copy()
    for name, p in preds.items():
        table[name] = p["predicted"].to_numpy()
    return table


def store_totals(predictions):
    totals = predictions.groupby("Store_num")[["actual", "predicted"]].sum()
    totals["error_$"] = totals["predicted"] - totals["actual"]
    totals["error_%"] = 100 * totals["error_$"] / totals["actual"]
    return totals


def random_week_split(df, train_weeks=TRAIN_WEEKS, seed=0):
    weeks = np.sort(df["week"].unique())
    rng = np.random.default_rng(seed)
    train = np.sort(rng.choice(weeks, size=train_weeks, replace=False))
    test = np.setdiff1d(weeks, train)
    return train, test


def random_split_eval(make_model, df, seed, train_weeks=TRAIN_WEEKS):
    train_w, _ = random_week_split(df, train_weeks, seed)
    in_train = df["week"].isin(train_w)
    out = _predict_split(make_model, df[in_train], df[~in_train])
    out["seed"] = seed
    return out


def score(predictions):
    err = predictions["predicted"] - predictions["actual"]
    return pd.Series({
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "MAE": np.mean(np.abs(err)),
        "MAPE_%": 100 * np.mean(np.abs(err) / predictions["actual"]),
    })


def compare(models, df, seeds=range(20)):
    rows = []
    preds = {}
    all_seed_scores = []
    for name, make_model in models.items():
        wf = walk_forward(make_model, df)
        preds[name] = wf
        wf_score = score(wf)
        fixed_score = score(fixed_split(make_model, df))

        seed_scores = pd.DataFrame([score(random_split_eval(make_model, df, s)) for s in seeds])
        all_seed_scores.append(seed_scores.assign(model=name, seed=list(seeds)))
        rows.append({
            "model": name,
            "walk_forward_RMSE": wf_score["RMSE"],
            "walk_forward_MAE": wf_score["MAE"],
            "walk_forward_MAPE_%": wf_score["MAPE_%"],
            "fixed_26wk_RMSE": fixed_score["RMSE"],
            "fixed_26wk_MAPE_%": fixed_score["MAPE_%"],
            "random_split_RMSE_mean": seed_scores["RMSE"].mean(),
            "random_split_RMSE_sd": seed_scores["RMSE"].std(),
            "random_split_MAPE_%_mean": seed_scores["MAPE_%"].mean(),
        })
    table = pd.DataFrame(rows).set_index("model")
    naive = table.loc["Naive (last week)", "walk_forward_RMSE"] if "Naive (last week)" in table.index else np.nan
    table["improvement_vs_naive_%"] = 100 * (1 - table["walk_forward_RMSE"] / naive)
    if "Naive (last week)" in table.index:
        fixed_naive = table.loc["Naive (last week)", "fixed_26wk_RMSE"]
        table["fixed_26wk_vs_naive_%"] = 100 * (1 - table["fixed_26wk_RMSE"] / fixed_naive)
    return table.sort_values("walk_forward_RMSE"), preds, pd.concat(all_seed_scores, ignore_index=True)
