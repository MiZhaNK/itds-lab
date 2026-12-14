"""
hypothesis_test.py
Step 5: Does price per square foot differ between cities?

  H0: The distribution (median) of price per sq ft is the same in every city.
  H1: At least one city has a different distribution (median) of price per sq ft.
  Significance level alpha = 0.05

Procedure
  1. Normality check per city (Shapiro-Wilk on a random sample of 500,
     plus D'Agostino K^2 on the full city data)
  2. Equal-variance check (Levene test, median-centred)
  3. If every city is normal AND variances are equal -> one-way ANOVA
     Otherwise -> Kruskal-Wallis H test (the non-parametric alternative)
  4. Effect size (epsilon squared for Kruskal-Wallis, eta squared for ANOVA)
  5. Post-hoc: pairwise Mann-Whitney U tests with Bonferroni correction

Result saved to models/hypothesis_result.json

Run directly:  python src/hypothesis_test.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from itertools import combinations
from scipy import stats

import config
import utils
from eda import BLUE, set_chart_style, save_figure

ALPHA = 0.05
SHAPIRO_SAMPLE = 500


def check_normality(groups):
    """Return a table with Shapiro-Wilk and D'Agostino p-values for each city."""
    rows = []
    for city, values in groups.items():
        sample = values.sample(n=min(SHAPIRO_SAMPLE, len(values)), random_state=config.RANDOM_STATE)
        shapiro_p = stats.shapiro(sample).pvalue
        dagostino_p = stats.normaltest(values).pvalue
        rows.append({
            "city": city,
            "n": len(values),
            "median_ppsf": values.median(),
            "shapiro_p": shapiro_p,
            "dagostino_p": dagostino_p,
            "looks_normal": bool(shapiro_p > ALPHA and dagostino_p > ALPHA),
        })
    return pd.DataFrame(rows)


def effect_size_label(value):
    """Common rule-of-thumb labels for eta/epsilon squared."""
    if value < 0.01:
        return "negligible"
    if value < 0.06:
        return "small"
    if value < 0.14:
        return "medium"
    return "large"


def pairwise_tests(groups):
    """Mann-Whitney U between every pair of cities with a Bonferroni correction."""
    pairs = list(combinations(groups.keys(), 2))
    rows = []
    for city_a, city_b in pairs:
        p_value = stats.mannwhitneyu(groups[city_a], groups[city_b]).pvalue
        corrected = min(p_value * len(pairs), 1.0)
        rows.append({
            "city_a": city_a,
            "city_b": city_b,
            "median_a": groups[city_a].median(),
            "median_b": groups[city_b].median(),
            "p_bonferroni": corrected,
            "significant": bool(corrected < ALPHA),
        })
    return pd.DataFrame(rows)


def plot_ppsf_boxplot(df):
    """Box plot of price per sq ft per city (the data being tested)."""
    order = df.groupby("city")["price_per_sqft"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.boxplot(data=df, x="price_per_sqft", y="city", order=order, color=BLUE,
                fliersize=1, linewidth=1, width=0.55, ax=ax,
                boxprops={"alpha": 0.85}, flierprops={"alpha": 0.2})
    ax.set_title("Price per sq ft by city (data used in the hypothesis test)")
    ax.set_xlabel("PKR per sq ft")
    ax.set_ylabel("")
    save_figure(fig, "08_hypothesis_ppsf_boxplot.png")


def run_hypothesis_test():
    """Run the full test, print it in plain English and save the result."""
    utils.print_header("STEP 5: HYPOTHESIS TEST (price per sq ft across cities)")
    set_chart_style()
    df = pd.read_csv(config.CLEAN_DATA_FILE)
    groups = {city: part["price_per_sqft"] for city, part in df.groupby("city")}

    normality = check_normality(groups)
    all_normal = bool(normality["looks_normal"].all())
    levene = stats.levene(*groups.values(), center="median")
    equal_variance = bool(levene.pvalue > ALPHA)

    total_n = len(df)
    k = len(groups)
    if all_normal and equal_variance:
        test_name = "One-way ANOVA"
        result = stats.f_oneway(*groups.values())
        statistic = result.statistic
        p_value = result.pvalue
        grand_mean = df["price_per_sqft"].mean()
        ss_between = sum(len(v) * (v.mean() - grand_mean) ** 2 for v in groups.values())
        ss_total = ((df["price_per_sqft"] - grand_mean) ** 2).sum()
        effect = ss_between / ss_total
        effect_name = "eta squared"
    else:
        test_name = "Kruskal-Wallis H test"
        result = stats.kruskal(*groups.values())
        statistic = result.statistic
        p_value = result.pvalue
        effect = (statistic - k + 1) / (total_n - k)
        effect_name = "epsilon squared"

    # ANOVA is also reported for reference (many textbooks expect it)
    anova = stats.f_oneway(*groups.values())
    posthoc = pairwise_tests(groups)
    reject_h0 = bool(p_value < ALPHA)

    medians = normality.sort_values("median_ppsf", ascending=False)
    highest = medians.iloc[0]
    lowest = medians.iloc[-1]
    if reject_h0:
        conclusion = (
            f"We reject H0 (p {'< 0.001' if p_value < 0.001 else f'= {p_value:.4f}'} < 0.05). "
            "Price per square foot is NOT the same in all cities. "
            f"{highest['city']} has the highest median (PKR {highest['median_ppsf']:,.0f}/sq ft) and "
            f"{lowest['city']} the lowest (PKR {lowest['median_ppsf']:,.0f}/sq ft). "
            f"The effect size is {effect_size_label(effect)} ({effect_name} = {effect:.3f}), "
            "so the city explains part of the price difference but location within the city, "
            "size and type matter as well. "
            f"{int(posthoc['significant'].sum())} of {len(posthoc)} city pairs differ significantly."
        )
    else:
        conclusion = (
            f"We fail to reject H0 (p = {p_value:.4f} >= 0.05). "
            "There is no evidence that price per square foot differs between cities."
        )

    output = {
        "question": "Does price per square foot differ between cities?",
        "h0": "The median price per sq ft is the same in every city.",
        "h1": "At least one city has a different median price per sq ft.",
        "alpha": ALPHA,
        "normality_check": normality.to_dict(orient="records"),
        "all_groups_normal": all_normal,
        "levene_statistic": levene.statistic,
        "levene_p_value": levene.pvalue,
        "equal_variances": equal_variance,
        "test_used": test_name,
        "why_this_test": (
            "Price per sq ft is not normally distributed in the cities and/or the variances "
            "are not equal, so the non-parametric Kruskal-Wallis test is used instead of ANOVA."
            if test_name.startswith("Kruskal") else
            "All groups look normal with equal variances, so one-way ANOVA is valid."
        ),
        "statistic": statistic,
        "p_value": p_value,
        "effect_size_name": effect_name,
        "effect_size": effect,
        "effect_size_label": effect_size_label(effect),
        "anova_reference": {"f_statistic": anova.statistic, "p_value": anova.pvalue},
        "reject_h0": reject_h0,
        "posthoc_pairs": posthoc.to_dict(orient="records"),
        "conclusion": conclusion,
    }
    utils.save_json(output, config.HYPOTHESIS_FILE)
    plot_ppsf_boxplot(df)

    print("  H0:", output["h0"])
    print("  H1:", output["h1"])
    print("\n  Normality check per city:")
    print(normality.round(4).to_string(index=False))
    print(f"\n  Levene test: statistic = {levene.statistic:.2f}, p = {levene.pvalue:.3g} "
          f"-> equal variances: {equal_variance}")
    print(f"  Test used: {test_name}")
    print(f"  Statistic = {statistic:,.2f}, p-value = {p_value:.3g}, "
          f"{effect_name} = {effect:.3f} ({effect_size_label(effect)})")
    print(f"\n  Conclusion: {conclusion}")
    return output


if __name__ == "__main__":
    run_hypothesis_test()
