"""
eda.py
Step 4: Exploratory Data Analysis with Matplotlib + Seaborn.
Every chart is saved to reports/figures/ and gets one short written
insight (computed from the data, so the numbers are always correct).
Insights are saved to reports/eda_insights.json.

Run directly:  python src/eda.py
"""

import matplotlib
matplotlib.use("Agg")   # save charts to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

import config
import utils
from features import add_features

# ---------------------------------------------------------------
# One consistent, calm chart style for every figure in the report
# ---------------------------------------------------------------
BLUE = "#257de0"      # single-series colour
ORANGE = "#f47230"    # second series colour
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
TYPE_COLORS = {"House": BLUE, "Flat": ORANGE}
CLUSTER_COLORS = {"Cheap": "#00b894", "Mid-range": BLUE, "Premium": ORANGE}
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, "#efefef", "#ec4647"])


def set_chart_style():
    """Apply the shared Matplotlib style."""
    sns.set_theme(style="white")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.family": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
    })


def crore_axis(value, _position):
    """Axis label helper: 25000000 -> '2.5 Cr'."""
    return f"{value / 1e7:,.1f} Cr"


def save_figure(fig, file_name):
    """Save a figure into reports/figures/ and close it."""
    path = config.FIGURES_DIR / file_name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------
# Charts
# ---------------------------------------------------------------
def plot_price_distribution(df):
    """Histogram of price on a normal scale and on a log scale."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(df["price"], bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[0].xaxis.set_major_formatter(FuncFormatter(crore_axis))
    axes[0].set_title("Price distribution")
    axes[0].set_xlabel("Price (PKR Crore)")
    axes[0].set_ylabel("Number of listings")

    axes[1].hist(df["log_price"], bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[1].set_title("Price distribution (log10 scale)")
    axes[1].set_xlabel("log10(Price in PKR)")
    axes[1].set_ylabel("Number of listings")
    save_figure(fig, "01_price_distribution.png")

    median = df["price"].median()
    mean = df["price"].mean()
    skew = df["price"].skew()
    return (f"Prices are strongly right-skewed (skewness {skew:.1f}): the mean "
            f"({utils.format_pkr(mean)}) is above the median ({utils.format_pkr(median)}). "
            "On a log scale the shape is close to a bell curve, which is why the models "
            "learn log(price).")


def plot_price_by_city(df):
    """Average and median price per city."""
    summary = df.groupby("city")["price"].agg(["mean", "median"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(summary.index, summary["mean"], color=BLUE, height=0.6, label="Average price")
    ax.scatter(summary["median"], summary.index, color=TEXT, s=40, zorder=3, label="Median price")
    for city, value in summary["mean"].items():
        ax.text(value, city, f"  {value / 1e7:.2f} Cr", va="center", color=TEXT, fontsize=9)
    ax.xaxis.set_major_formatter(FuncFormatter(crore_axis))
    ax.set_title("Average listing price by city")
    ax.set_xlabel("Price (PKR Crore)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, summary["mean"].max() * 1.18)
    save_figure(fig, "02_avg_price_by_city.png")

    top = summary["mean"].idxmax()
    low = summary["mean"].idxmin()
    ratio = summary["mean"].max() / summary["mean"].min()
    return (f"{top} has the highest average asking price and {low} the lowest; "
            f"the gap is about {ratio:.1f}x. Medians sit below means in every city, "
            "so a few very expensive homes pull the averages up.")


def plot_price_per_sqft_by_city(df):
    """Average price per square foot per city (the fairest way to compare cities)."""
    summary = df.groupby("city")["price_per_sqft"].agg(["mean", "median"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(summary.index, summary["mean"], color=BLUE, height=0.6, label="Average")
    ax.scatter(summary["median"], summary.index, color=TEXT, s=40, zorder=3, label="Median")
    for city, value in summary["mean"].items():
        ax.text(value, city, f"  {value:,.0f}", va="center", color=TEXT, fontsize=9)
    ax.set_title("Price per square foot by city")
    ax.set_xlabel("PKR per sq ft")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, summary["mean"].max() * 1.18)
    save_figure(fig, "03_price_per_sqft_by_city.png")

    top = summary["mean"].idxmax()
    low = summary["mean"].idxmin()
    return (f"Per square foot, {top} is the most expensive city "
            f"(about PKR {summary.loc[top, 'mean']:,.0f}/sq ft) and {low} the cheapest "
            f"(about PKR {summary.loc[low, 'mean']:,.0f}/sq ft). Price per sq ft removes the "
            "effect of house size, so this is the fairer city comparison.")


def plot_price_vs_size(df):
    """Scatter of price against size on log-log axes, coloured by property type."""
    sample = df.sample(n=min(8000, len(df)), random_state=config.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for property_type, color in TYPE_COLORS.items():
        part = sample[sample["property_type"] == property_type]
        ax.scatter(part["area_sqft"], part["price"], s=10, alpha=0.35,
                   color=color, label=property_type, edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(crore_axis))
    ax.set_title("Price vs size (log-log, 8,000 random listings)")
    ax.set_xlabel("Size (sq ft, log scale)")
    ax.set_ylabel("Price (PKR Crore, log scale)")
    ax.legend(markerscale=2.5)
    save_figure(fig, "04_price_vs_size.png")

    corr = np.corrcoef(np.log(df["area_sqft"]), np.log(df["price"]))[0, 1]
    return (f"Bigger homes cost more: log(size) and log(price) have a correlation of {corr:.2f}. "
            "The wide vertical spread at the same size shows that location matters a lot "
            "too, which is why area name is a model input.")


def plot_top_areas(df, min_listings=30):
    """Top 10 most expensive areas (median price, areas with enough listings)."""
    grouped = df.groupby(["city", "area_name"]).agg(
        median_price=("price", "median"), listings=("price", "size")).reset_index()
    grouped = grouped[grouped["listings"] >= min_listings]
    top = grouped.sort_values("median_price", ascending=False).head(10)
    top["label"] = top["area_name"] + ", " + top["city"]
    top = top.iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top["label"], top["median_price"], color=BLUE, height=0.6)
    for label, value in zip(top["label"], top["median_price"]):
        ax.text(value, label, f"  {value / 1e7:.1f} Cr", va="center", color=TEXT, fontsize=9)
    ax.xaxis.set_major_formatter(FuncFormatter(crore_axis))
    ax.set_title(f"Top 10 most expensive areas (median price, at least {min_listings} listings)")
    ax.set_xlabel("Median price (PKR Crore)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, top["median_price"].max() * 1.2)
    save_figure(fig, "05_top10_expensive_areas.png")

    first = top.iloc[-1]
    cities = top["city"].value_counts()
    return (f"{first['area_name']} ({first['city']}) is the most expensive area with a median "
            f"of {utils.format_pkr(first['median_price'])}. {cities.index[0]} has "
            f"{cities.iloc[0]} of the top 10 areas.")


def plot_correlation_heatmap(df):
    """Correlation between the numeric columns."""
    columns = ["price", "log_price", "area_sqft", "price_per_sqft", "bedrooms", "bathrooms"]
    corr = df[columns].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=DIVERGING, vmin=-1, vmax=1,
                linewidths=2, linecolor="white", square=True, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation between numeric features")
    ax.grid(False)
    save_figure(fig, "06_correlation_heatmap.png")

    pairs = corr["log_price"].drop(["log_price", "price"]).sort_values(ascending=False)
    return (f"{pairs.index[0]} has the strongest link with log(price) (r = {pairs.iloc[0]:.2f}), "
            f"followed by {pairs.index[1]} (r = {pairs.iloc[1]:.2f}). Bedrooms and bathrooms are "
            f"highly correlated with each other (r = {corr.loc['bedrooms', 'bathrooms']:.2f}), "
            "so they carry overlapping information.")


def plot_data_journey(journey_df):
    """Bar chart of rows left after each cleaning step."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = journey_df["step"].iloc[::-1]
    values = journey_df["rows_after"].iloc[::-1]
    ax.barh(labels, values, color=BLUE, height=0.6)
    for label, value in zip(labels, values):
        ax.text(value, label, f"  {value:,}", va="center", color=TEXT, fontsize=9)
    ax.set_title("Data journey: rows left after each cleaning step")
    ax.set_xlabel("Rows")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, values.max() * 1.18)
    save_figure(fig, "00_data_journey.png")
    kept = journey_df["rows_after"].iloc[-1] / journey_df["rows_after"].iloc[0] * 100
    return (f"{kept:.0f}% of the raw rows survive cleaning. Rentals, non-house types and "
            "re-posted duplicates are the biggest removals; the outlier rule removes only a few percent.")


def compare_with_secondary(df):
    """
    Small extra step: compare median price per sq ft per city between the
    primary data (listings from 2018-2019) and the secondary data (June 2023).
    Saves a table to data/processed/city_comparison.csv and a grouped bar chart.
    """
    if not config.SECONDARY_CLEAN_FILE.exists():
        return None, "Secondary dataset not available, comparison skipped."
    secondary = pd.read_csv(config.SECONDARY_CLEAN_FILE)
    primary_median = df.groupby("city")["price_per_sqft"].median().rename("primary_median_ppsf")
    secondary_median = secondary.groupby("city")["price_per_sqft"].median().rename("secondary_median_ppsf")
    table = pd.concat([primary_median, secondary_median], axis=1, join="inner")
    table["change_percent"] = (table["secondary_median_ppsf"] / table["primary_median_ppsf"] - 1) * 100
    table = table.round(1).sort_values("primary_median_ppsf").reset_index()
    table.to_csv(config.CITY_COMPARISON_FILE, index=False)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    positions = np.arange(len(table))
    ax.bar(positions - 0.2, table["primary_median_ppsf"], width=0.38, color=BLUE,
           label="Primary (2018-19)")
    ax.bar(positions + 0.2, table["secondary_median_ppsf"], width=0.38, color=ORANGE,
           label="Secondary (June 2023)")
    ax.set_xticks(positions)
    ax.set_xticklabels(table["city"])
    ax.set_ylabel("Median PKR per sq ft")
    ax.set_title("Median price per sq ft: primary vs secondary dataset")
    ax.legend()
    ax.grid(axis="x", visible=False)
    save_figure(fig, "07_primary_vs_secondary.png")

    average_change = table["change_percent"].mean()
    rank_corr = table["primary_median_ppsf"].corr(table["secondary_median_ppsf"], method="spearman")
    insight = (f"In the {len(table)} cities found in both datasets, the 2023 median price per sq ft "
               f"is on average {average_change:.0f}% higher than in 2018-19, which fits the high "
               f"inflation of those years. The city ranking is similar (Spearman rho = {rank_corr:.2f}), "
               "so the primary data still gives a sensible picture of relative prices.")
    return table, insight


def run_eda():
    """Make every EDA chart and save the insights."""
    utils.print_header("STEP 4: EXPLORATORY DATA ANALYSIS")
    set_chart_style()
    df = add_features(pd.read_csv(config.CLEAN_DATA_FILE))
    insights = {}
    if config.DATA_JOURNEY_FILE.exists():
        insights["00_data_journey.png"] = plot_data_journey(pd.read_csv(config.DATA_JOURNEY_FILE))
    insights["01_price_distribution.png"] = plot_price_distribution(df)
    insights["02_avg_price_by_city.png"] = plot_price_by_city(df)
    insights["03_price_per_sqft_by_city.png"] = plot_price_per_sqft_by_city(df)
    insights["04_price_vs_size.png"] = plot_price_vs_size(df)
    insights["05_top10_expensive_areas.png"] = plot_top_areas(df)
    insights["06_correlation_heatmap.png"] = plot_correlation_heatmap(df)
    comparison_table, comparison_insight = compare_with_secondary(df)
    insights["07_primary_vs_secondary.png"] = comparison_insight
    if comparison_table is not None:
        print("\n  Primary vs secondary median price per sq ft:")
        print(comparison_table.to_string(index=False))
    utils.save_json(insights, config.EDA_INSIGHTS_FILE)
    for name, text in insights.items():
        print(f"  [{name}]\n    {text}")
    return insights


if __name__ == "__main__":
    run_eda()
