"""Chart contract tests (Part C, Task 5). Run from the repository root: pytest -q tests/test_charts.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist  # noqa: E402


@pytest.fixture(scope="module")
def tickets():
    return pd.read_csv("data/clean/tickets.csv")


@pytest.fixture(scope="module")
def features():
    return pd.read_csv("outputs/subscriber_features.csv")


def has_digit(text):
    return any(ch.isdigit() for ch in text)


def test_city_bar_title_has_a_digit(tickets):
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert has_digit(ax.get_title())
    plt.close(fig)


def test_city_bar_y_axis_starts_at_zero(tickets):
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    plt.close(fig)


def test_city_bar_has_no_legend(tickets):
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert ax.get_legend() is None
    plt.close(fig)


def test_city_bar_has_four_metro_bars(tickets):
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert len(ax.patches) == 4
    plt.close(fig)


def test_city_bar_ignores_open_tickets(tickets):
    # Open tickets (empty resolution_hours) must not turn a city's mean into NaN.
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert all(bar.get_height() > 0 for bar in ax.patches)
    plt.close(fig)


def test_hist_title_has_a_digit(tickets):
    fig = chart_resolution_hist(tickets)
    ax = fig.axes[0]
    assert has_digit(ax.get_title())
    plt.close(fig)


def test_hist_has_more_than_five_bars(tickets):
    fig = chart_resolution_hist(tickets)
    ax = fig.axes[0]
    assert len(ax.patches) > 5
    plt.close(fig)


def test_heatmap_title_has_a_digit(features):
    fig = chart_corr_heatmap(features)
    ax = fig.axes[0]
    assert has_digit(ax.get_title())
    plt.close(fig)


def test_heatmap_uses_only_numeric_columns(features):
    fig = chart_corr_heatmap(features)
    ax = fig.axes[0]
    n_numeric = features.select_dtypes(include="number").shape[1]
    assert len(ax.get_xticklabels()) == n_numeric
    plt.close(fig)
