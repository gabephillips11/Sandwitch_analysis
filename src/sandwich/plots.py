import matplotlib.pyplot as plt
import numpy as np

BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#9c9c9c"
INK = "#191919"
INK_2 = "#666666"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=INK_2)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def scoreboard(table, metric="walk_forward_RMSE", baseline="Naive (last week)", path=None,
               xlabel="Walk-forward RMSE, weeks 27-52 (dollars per store-week, lower is better)"):
    t = table.sort_values(metric, ascending=False)
    colors = [GRAY if name == baseline else BLUE for name in t.index]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.2))
    ax.barh(t.index, t[metric], color=colors, height=0.6)
    for y, value in enumerate(t[metric]):
        ax.text(value, y, f" ${value:,.0f}", va="center", color=INK, fontsize=9)
    if baseline in t.index:
        ax.axvline(t.loc[baseline, metric], color=INK_2, linestyle="--", linewidth=1)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_title("Model scoreboard (gray = naive baseline)", loc="left", color=INK)
    _style(ax)
    ax.set_xlim(0, t[metric].max() * 1.15)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def random_split_spread(seed_scores, order, path=None):
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(order) + 1.2))
    for y, name in enumerate(order[::-1]):
        values = seed_scores.loc[seed_scores["model"] == name, "RMSE"]
        ax.scatter(values, np.full(len(values), y), color=BLUE, alpha=0.5, s=18, linewidths=0)
        ax.scatter(values.mean(), y, color=INK, marker="|", s=300)
    ax.set_yticks(range(len(order)), order[::-1])
    ax.set_xlabel("RMSE on 26 random test weeks, one dot per seed (black tick = mean)", color=INK_2)
    ax.set_title("How much the score depends on which weeks are held out", loc="left", color=INK)
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def actual_vs_predicted(preds, store, models, path=None, kind="walk-forward"):
    colors = [GRAY, BLUE, ORANGE]
    first = preds[models[0]]
    actual = first[first["Store_num"] == store].sort_values("Date")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(actual["Date"], actual["actual"], color=INK, linewidth=2, label="Actual")
    for name, color in zip(models, colors):
        p = preds[name]
        p = p[p["Store_num"] == store].sort_values("Date")
        ax.plot(p["Date"], p["predicted"], color=color, linewidth=2, label=name)
    ax.set_ylabel("Weekly sales ($)", color=INK_2)
    ax.set_title(f"Store {store}: {kind} predictions vs actual", loc="left", color=INK)
    ax.legend(frameon=False)
    _style(ax)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def effect_plot(effects, title, xlabel, path=None):
    # effects: DataFrame indexed by term with columns "estimate", "low", "high".
    e = effects.sort_values("estimate")
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(e) + 1.2))
    y = np.arange(len(e))
    ax.hlines(y, e["low"], e["high"], color=BLUE, linewidth=2)
    ax.scatter(e["estimate"], y, color=BLUE, s=40, zorder=3)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(y, e.index)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_title(title, loc="left", color=INK)
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def weather_dollars(effects, path=None):
    e = effects.sort_values("dollars")
    colors = [ORANGE if v < 0 else BLUE for v in e["dollars"]]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(e) + 1.6))
    y = np.arange(len(e))
    ax.barh(y, e["dollars"], color=colors, height=0.6)
    ax.hlines(y, e["dollars_low"], e["dollars_high"], color=INK_2, linewidth=1)
    for i, (_, row) in enumerate(e.iterrows()):
        sign = "+" if row["dollars"] >= 0 else "−"
        note = "" if row["p_value"] < 0.05 else "   not significant"
        text = f"{sign}${abs(row['dollars']):,.0f}  ({row['pct']:+.1f}%){note}"
        ax.text(1.02, i, text, transform=ax.get_yaxis_transform(), va="center", color=INK, fontsize=9)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(y, e["label"])
    ax.xaxis.set_major_locator(plt.MultipleLocator(500))
    ax.xaxis.set_major_formatter(lambda v, _: f"−${-v:,.0f}" if v < 0 else f"${v:,.0f}")
    ax.set_xlabel("Change in a typical store's weekly sales (line = 95% confidence interval)", color=INK_2)
    ax.set_title("How weather changes weekly revenue", loc="left", color=INK)
    _style(ax)
    fig.tight_layout()
    fig.subplots_adjust(right=0.68)
    if path:
        fig.savefig(path, dpi=150)
    return fig


def store_type_weather(effects, path=None):
    weathers = list(dict.fromkeys(effects["weather_label"]))
    fig, axes = plt.subplots(1, len(weathers), figsize=(4 * len(weathers) + 2, 4.6), sharey=True)
    for ax, weather in zip(axes, weathers):
        e = effects[effects["weather_label"] == weather].reset_index(drop=True)
        y = np.arange(len(e))[::-1]
        ax.hlines(y, e["pct_without"], e["pct_with"], color="#d0d0d0", linewidth=2)
        ax.scatter(e["pct_without"], y, color=GRAY, s=45, zorder=3, label="Stores without the feature")
        ax.scatter(e["pct_with"], y, color=BLUE, s=45, zorder=3, label="Stores with the feature")
        lo = min(e["pct_with"].min(), e["pct_without"].min(), 0)
        hi = max(e["pct_with"].max(), e["pct_without"].max(), 0)
        pad = (hi - lo) * 0.12
        ax.set_xlim(lo - pad, hi + pad)
        for yi, (_, row) in zip(y, e.iterrows()):
            if row["difference_p_value"] < 0.05:
                ax.annotate("*", (row["pct_with"], yi), xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", color=INK, fontsize=12)
        ax.axvline(0, color=INK_2, linewidth=1)
        ax.set_ylim(-0.6, len(e) - 0.3)
        ax.set_yticks(y, [f"{lab} ({n})" for lab, n in zip(e["feature_label"], e["stores_with"])])
        ax.set_title(weather, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("% change in weekly sales", color=INK_2)
        _style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower left", ncol=2, bbox_to_anchor=(0.01, 0))
    fig.suptitle("Weather effect by store type\n"
                 "(number of stores with the feature in brackets;  * = with vs without differs significantly, p < .05)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.8, bottom=0.22, wspace=0.12)
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def store_totals(totals, model, path=None):
    t = totals.sort_values("actual")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(t) + 1.4))
    ax.barh(y + 0.2, t["actual"], height=0.38, color=INK, label="Actual")
    ax.barh(y - 0.2, t["predicted"], height=0.38, color=BLUE, label=f"Predicted ({model})")
    for yi, (_, row) in zip(y, t.iterrows()):
        ax.text(max(row["actual"], row["predicted"]), yi, f"  {row['error_%']:+.1f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [f"Store {s}" for s in t.index])
    ax.set_xlabel("Total sales, weeks 27-52  (label = prediction error; + means predicted too high)", color=INK_2)
    ax.xaxis.set_major_formatter(lambda v, _: f"${v / 1000:,.0f}k")
    ax.set_title("Predicted vs actual revenue per store, trained once on weeks 1-26", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    ax.set_xlim(0, t[["actual", "predicted"]].to_numpy().max() * 1.15)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
