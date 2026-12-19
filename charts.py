"""Part C, Task 5: chart functions that return matplotlib Figures (never saved to disk).

Each title states the finding with its number, so the chart can be checked by assertion.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
BAR_COLOR = "#3b6fb6"     # one hue: a single series needs no colour coding
INK = "#333333"
GRID = "#dddddd"


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_city_bar(tickets):
    """Mean resolution hours of closed tickets in the four metro cities."""
    means = _closed(tickets).groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(means.index, means.values, color=BAR_COLOR, width=0.6)
    for x, v in enumerate(means.values):
        ax.annotate(f"{v:.1f} h", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", color=INK)
    slowest = means.idxmax()
    ax.set_title(f"{slowest} is slowest: {means.max():.1f} h mean resolution vs {means.min():.1f} h in "
                 f"{means.idxmin()}")
    ax.set_xlabel("City (closed tickets)")
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_ylim(bottom=0)  # bars encode length, so the axis must start at zero
    _style(ax)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours over closed tickets."""
    hours = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(hours, bins=40, color=BAR_COLOR, edgecolor="white", linewidth=0.5)
    median, mean = hours.median(), hours.mean()
    ax.axvline(median, color=INK, linestyle="--", linewidth=1.2)
    ax.annotate(f"median {median:.1f} h", (median, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                textcoords="offset points", color=INK)
    ax.set_title(f"Right-skewed: median {median:.1f} h, mean {mean:.1f} h (skew {hours.skew():.2f})")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets (count)")
    _style(ax)
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of the feature table."""
    corr = features.select_dtypes(include="number").corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    # Diverging map centred on 0: sign is the message, so both poles get a hue and 0 is neutral.
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = list(corr.columns)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = corr.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(value) > 0.6 else INK)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Pearson correlation (r)")
    if "churned" in corr.columns:
        with_churn = corr["churned"].drop("churned")
        top = with_churn.abs().idxmax()
        title = f"Strongest link to churn: {top} (r = {with_churn[top]:.2f})"
    else:
        off_diag = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
        a, b = off_diag.idxmax()
        title = f"Strongest correlation: {a} vs {b} (r = {corr.loc[a, b]:.2f})"
    ax.set_title(title)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    tickets = pd.read_csv("data/clean/tickets.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    for fn, data in [(chart_city_bar, tickets), (chart_resolution_hist, tickets), (chart_corr_heatmap, features)]:
        fig = fn(data)
        print(fn.__name__, "->", fig.axes[0].get_title())
        plt.close(fig)
