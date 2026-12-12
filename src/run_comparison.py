import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
import matplotlib.pyplot as plt

from sandwich import plots
from sandwich.effects import store_type_effects, weather_effects
from sandwich.evaluate import compare, fixed_forecasts, prediction_table, store_totals
from sandwich.features import build_store_week
from sandwich.models import model_zoo

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEEDS = range(20)


def main(save=True):
    df = build_store_week()
    table, preds, seed_scores = compare(model_zoo(), df, seeds=SEEDS)

    if save:
        tables, figs = RESULTS / "tables", RESULTS / "figures"
        tables.mkdir(parents=True, exist_ok=True)
        figs.mkdir(parents=True, exist_ok=True)
        table.round(3).to_csv(tables / "model_scores.csv")
        seed_scores.round(3).to_csv(tables / "random_split_scores.csv", index=False)
        prediction_table(preds).to_csv(tables / "walk_forward_predictions.csv", index=False, float_format="%.2f")

        fixed = fixed_forecasts(model_zoo(), df)
        best_fixed = table["fixed_26wk_RMSE"].idxmin()
        fixed_totals = store_totals(fixed[best_fixed])
        prediction_table(fixed).to_csv(tables / "fixed_26wk_predictions.csv", index=False, float_format="%.2f")
        fixed_totals.round(2).to_csv(tables / "fixed_26wk_store_totals.csv")

        effects = weather_effects(df)
        by_type = store_type_effects(df)
        effects.round(4).to_csv(tables / "weather_effects.csv")
        by_type.round(4).to_csv(tables / "weather_by_store_type.csv", index=False)

        best = next(name for name in table.index if name != "Naive (last week)")
        figures = [
            plots.scoreboard(table, path=figs / "scoreboard.png"),
            plots.random_split_spread(seed_scores, list(table.index), path=figs / "random_split_spread.png"),
            plots.actual_vs_predicted(preds, 2, ["Naive (last week)", best], path=figs / "store2_predictions.png"),
            plots.scoreboard(table, metric="fixed_26wk_RMSE", path=figs / "fixed_26wk_scoreboard.png",
                             xlabel="RMSE, weeks 27-52 forecast from week 26 (dollars per store-week, lower is better)"),
            plots.store_totals(fixed_totals, best_fixed, path=figs / "fixed_26wk_store_totals.png"),
            plots.weather_dollars(effects, path=figs / "weather_effects.png"),
            plots.store_type_weather(by_type, path=figs / "weather_by_store_type.png"),
        ]
        # Closed after saving; otherwise Jupyter also displays them, duplicating notebook 09's images.
        for fig in figures:
            plt.close(fig)
    return table, preds, seed_scores


if __name__ == "__main__":
    matplotlib.use("Agg")
    table, _, _ = main()
    print(table.round(2).to_string())
