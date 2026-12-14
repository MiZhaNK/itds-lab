# %% [markdown]
# # Zameen.com House Price Analyzer: step-by-step walkthrough
# Run this file cell by cell (VS Code: "Run Cell" above each `# %%`, or open it in
# Jupyter after `jupytext --to notebook notebooks/walkthrough.py`).
# Every cell calls the same functions as `src/run_pipeline.py` and then shows the
# data, tables and charts so each step can be explained and screenshotted.

# %% Setup: find the project folder and import our own modules
import sys
from pathlib import Path

import joblib
import pandas as pd

# Works whether the notebook is started from the project folder or from notebooks/
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config
import utils
import clean_data
import features
import eda
import hypothesis_test
import train_model
import clustering

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda value: f"{value:,.2f}")

try:
    from IPython.display import Image, display
except ImportError:          # running as a plain script
    Image = None

    def display(item):
        print(item)


def show_figure(file_name, width=900):
    """Display a saved chart from reports/figures/."""
    path = config.FIGURES_DIR / file_name
    if Image is not None and path.exists():
        display(Image(filename=str(path), width=width))
    else:
        print(f"[figure saved at {path}]")


utils.make_folders()
print("Project folder:", PROJECT_ROOT)

# %% [markdown]
# ## Step 1: Data acquisition
# Load the two Kaggle CSV files with Pandas. The loader finds the real column names
# (using `COLUMN_CANDIDATES` in `config.py`) and renames them to our standard names.

# %% Load the raw primary file exactly as it is on disk
primary_path = utils.find_raw_file(config.PRIMARY_FILE_CANDIDATES)
raw_primary = pd.read_csv(primary_path, low_memory=False)
print("Primary file:", primary_path.name)
print("Shape:", raw_primary.shape)
display(raw_primary.head(5))
display(raw_primary.dtypes.to_frame("dtype"))
display(raw_primary.isna().sum().to_frame("missing_values"))

# %% Load the raw secondary file
secondary_path = utils.find_raw_file(config.SECONDARY_FILE_CANDIDATES)
raw_secondary = pd.read_csv(secondary_path, low_memory=False)
print("Secondary file:", secondary_path.name)
print("Shape:", raw_secondary.shape)
display(raw_secondary.head(5))
display(raw_secondary.isna().sum().to_frame("missing_values"))

# %% Standardised columns after the smart loader
primary = utils.load_listings(primary_path)
display(primary.head(5))
secondary = utils.load_listings(secondary_path)
print("\nThe secondary file stores size as text such as '5 Marla'; the loader split it into:")
display(secondary[["area_size", "area_unit"]].head(8))

# %% [markdown]
# ## Step 2: Data cleaning
# First, look at the size problem we discovered: in this copy of the primary data
# every size is a whole number of marla, and many decimals were lost
# (for example 4.8 marla, about 120 sq yd in Karachi, became 48 marla).

# %% Evidence for the lost-decimal problem
sale_houses = clean_data.keep_houses_and_flats(clean_data.keep_sale_listings(primary))
marla = (sale_houses["area_size"] / config.SQFT_PER_MARLA).round(2)
print("Share of sizes that are whole marla:", round((marla == marla.round()).mean(), 3))
print("\nMost common sizes in Karachi (in marla) before repair:")
display(marla[sale_houses["city"] == "Karachi"].value_counts().head(10).to_frame("listings"))
ppsf_raw = sale_houses["price"] / sale_houses["area_size"]
print("Median price per sq ft BEFORE repair (flats look impossibly cheap):")
display(ppsf_raw.groupby([sale_houses["city"], sale_houses["property_type"]]).median().unstack().round(0))

# %% Run the full cleaning (prints the data journey and saves clean files)
clean_df, journey_df = clean_data.run_cleaning()
display(journey_df)

# %% The clean data
print("Clean shape:", clean_df.shape)
display(clean_df.head(10))
display(clean_df.describe().T)
print("Median price per sq ft AFTER repair and outlier removal:")
display(clean_df.groupby(["city", "property_type"])["price_per_sqft"].median().unstack().round(0))
display(clean_df.isna().sum().to_frame("missing_values"))

# %% Data journey chart
eda.set_chart_style()
eda.plot_data_journey(journey_df)
show_figure("00_data_journey.png")

# %% [markdown]
# ## Step 3: Feature engineering
# Size in sq ft, price per sq ft, one-hot encoding, scaling, and the 80/20 split.

# %% Features and train/test split
df, X_train, X_test, y_train, y_test = features.run_features()
display(df[["city", "area_name", "property_type", "area_sqft", "area_marla",
            "price_per_sqft", "price_crore", "log_price"]].head(8))
print("X_train:", X_train.shape, " X_test:", X_test.shape)
display(X_train.head())

# %% What the ColumnTransformer produces
encoded_shape, encoded_names = features.describe_encoding(X_train)
print("Encoded matrix shape:", encoded_shape)
print("First encoded columns:", encoded_names[:8])
print("Last encoded columns:", encoded_names[-4:])

# %% [markdown]
# ## Step 4: Exploratory data analysis
# Each chart is saved in `reports/figures/` with one written insight.

# %% Make all EDA charts
insights = eda.run_eda()

# %% Show every chart with its insight
for figure_name, insight in insights.items():
    print(f"\n{figure_name}\nInsight: {insight}")
    show_figure(figure_name)

# %% [markdown]
# ## Step 5: Hypothesis test
# Does price per sq ft differ between cities? (alpha = 0.05)

# %% Run the test
result = hypothesis_test.run_hypothesis_test()
display(pd.DataFrame(result["normality_check"]))
display(pd.DataFrame(result["posthoc_pairs"]))

# %% Hypothesis summary
print("H0:", result["h0"])
print("H1:", result["h1"])
print("Test used:", result["test_used"], "-", result["why_this_test"])
print(f"p-value = {result['p_value']:.3g}, {result['effect_size_name']} = {result['effect_size']:.3f} "
      f"({result['effect_size_label']})")
print("\nConclusion:", result["conclusion"])
show_figure("08_hypothesis_ppsf_boxplot.png")

# %% [markdown]
# ## Step 6: Models
# Baseline, Linear Regression, Decision Tree and Random Forest.

# %% Train and compare (takes about a minute)
metrics = train_model.run_training()

# %% Comparison table and charts
comparison = pd.DataFrame(metrics["models"])
display(comparison)
show_figure("09_model_comparison.png")
show_figure("10_actual_vs_predicted.png", width=600)

# %% Feature importance (Random Forest)
importance = utils.load_json(config.FEATURE_IMPORTANCE_FILE)
display(pd.Series(importance["by_input"], name="importance").to_frame())
display(pd.DataFrame(importance["top_encoded_columns"]).head(10))

# %% Use the saved pipeline on a new home (raw inputs, no manual encoding)
model = joblib.load(config.MODEL_FILE)
new_home = pd.DataFrame([{
    "city": "Lahore", "area_name": "DHA Defence", "property_type": "House",
    "area_sqft": utils.to_sqft(10, "marla"), "bedrooms": 4, "bathrooms": 5,
}])
predicted_price = model.predict(new_home)[0]
band = metrics["error_band"]
print("Predicted price:", utils.format_pkr(predicted_price))
print("Honest 80% range:", utils.format_pkr(predicted_price * band["q10"]), "to",
      utils.format_pkr(predicted_price * band["q90"]))
print(f"Model file size: {config.MODEL_FILE.stat().st_size / 1e6:.1f} MB")

# %% [markdown]
# ## Step 7: Clustering areas into Cheap / Mid-range / Premium

# %% Run K-Means
areas, cluster_info = clustering.run_clustering()
display(pd.DataFrame(cluster_info["elbow_scores"]))
display(pd.DataFrame(cluster_info["summary"]))

# %% Cluster charts and the most premium areas
show_figure("11_elbow_silhouette.png")
show_figure("12_area_clusters_pca.png")
display(areas.sort_values("avg_price_per_sqft", ascending=False)
        [["city", "area_name", "category", "listings", "avg_price_per_sqft", "median_price"]].head(10))

# %% [markdown]
# ## Extra: primary (2018-19) vs secondary (June 2023) data

# %% City comparison
city_comparison = pd.read_csv(config.CITY_COMPARISON_FILE)
display(city_comparison)
show_figure("07_primary_vs_secondary.png")

# %% [markdown]
# ## Step 8: Web app
# Everything the app needs is now saved. Start it from the project folder with:
#
# `streamlit run app/app.py`

# %% Files produced by the pipeline
for folder in [config.PROCESSED_DIR, config.MODELS_DIR, config.FIGURES_DIR]:
    print(f"\n{folder.relative_to(PROJECT_ROOT)}")
    for path in sorted(folder.iterdir()):
        print(f"  {path.name:<40} {path.stat().st_size / 1e6:7.2f} MB")
