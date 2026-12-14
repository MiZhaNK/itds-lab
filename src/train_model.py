"""
train_model.py
Step 6: Train and compare four models.
  1. Baseline           - always predicts the mean training price
  2. Linear Regression
  3. Decision Tree
  4. Random Forest

Models 2-4 learn log(price) instead of price (prices are very skewed),
and their predictions are turned back into rupees automatically by
TransformedTargetRegressor. Every model is one sklearn Pipeline:
    raw inputs -> ColumnTransformer (encode + scale) -> model
so the saved file can be used directly by the web app.

Saved files (models/):
  model.joblib            best pipeline (compressed, < 80 MB)
  metrics.json            MAE, RMSE, R2 of all models + error band
  feature_importance.json Random Forest importance per input
  city_areas.json         city -> list of areas (for the app dropdowns)

Run directly:  python src/train_model.py
"""

import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

import config
import utils
from eda import BLUE, TEXT, set_chart_style, save_figure, crore_axis
from features import build_preprocessor, run_features
from matplotlib.ticker import FuncFormatter

MAX_MODEL_MB = 80


def log_target(regressor):
    """Wrap a regressor so it trains on log(price) but predicts rupees."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


def build_models():
    """Return a dictionary: model name -> full sklearn Pipeline."""
    return {
        "Baseline (mean price)": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", DummyRegressor(strategy="mean")),
        ]),
        "Linear Regression": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", log_target(LinearRegression())),
        ]),
        "Decision Tree": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", log_target(DecisionTreeRegressor(**config.TREE_PARAMS))),
        ]),
        "Random Forest": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", log_target(RandomForestRegressor(**config.RF_PARAMS))),
        ]),
    }


def evaluate(y_true, y_pred):
    """MAE, RMSE, R2 and MAPE for one model."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "MAPE_percent": mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


def error_band(y_true, y_pred):
    """
    How far real prices fall from the prediction, as ratios.
    Example: q10 = 0.78 means 10% of test homes were listed at 78% of the
    prediction or less. The app uses q10-q90 for an honest 80% price range
    and q25-q75 for the 'fair price' zone.
    """
    ratio = np.asarray(y_true) / np.asarray(y_pred)
    return {
        "q10": float(np.quantile(ratio, 0.10)),
        "q25": float(np.quantile(ratio, 0.25)),
        "q50": float(np.quantile(ratio, 0.50)),
        "q75": float(np.quantile(ratio, 0.75)),
        "q90": float(np.quantile(ratio, 0.90)),
    }


def feature_importance(pipeline):
    """
    Random Forest importance, added up per original input
    (e.g. all one-hot 'area_name_*' columns become one 'area_name' score).
    """
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    scores = pipeline.named_steps["model"].regressor_.feature_importances_
    per_feature = {name: 0.0 for name in config.CATEGORICAL_FEATURES + config.NUMERIC_FEATURES}
    for name, score in zip(names, scores):
        clean_name = name.split("__", 1)[1]
        for feature in per_feature:
            if clean_name == feature or clean_name.startswith(feature + "_"):
                per_feature[feature] += float(score)
                break
    total = sum(per_feature.values())
    per_feature = {k: v / total for k, v in sorted(per_feature.items(), key=lambda item: -item[1])}

    detail = sorted(zip(names, scores), key=lambda item: -item[1])[:15]
    detail = [{"feature": n.split("__", 1)[1], "importance": float(s)} for n, s in detail]
    return {"by_input": per_feature, "top_encoded_columns": detail}


def plot_model_comparison(results_df):
    """Three small charts side by side (MAE, RMSE, R2) - one scale per chart."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    names = results_df["model"]
    for ax, metric, title in zip(axes, ["MAE", "RMSE", "R2"],
                                 ["MAE (lower is better)", "RMSE (lower is better)", "R² (higher is better)"]):
        values = results_df[metric]
        best_index = values.idxmax() if metric == "R2" else values.idxmin()
        colors = [BLUE if i == best_index else "#b6d5f8" for i in results_df.index]
        ax.barh(names, values, color=colors, height=0.6)
        for name, value in zip(names, values):
            label = f"  {value:.3f}" if metric == "R2" else f"  {value / 1e7:.2f} Cr"
            ax.text(max(value, 0), name, label, va="center", color=TEXT, fontsize=9)
        if metric != "R2":
            ax.xaxis.set_major_formatter(FuncFormatter(crore_axis))
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(min(0, values.min()), values.max() * 1.3)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    save_figure(fig, "09_model_comparison.png")


def plot_actual_vs_predicted(y_test, y_pred, model_name):
    """Scatter of real vs predicted price for the best model."""
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_test, y_pred, s=8, alpha=0.25, color=BLUE, edgecolors="none")
    low = min(y_test.min(), y_pred.min())
    high = max(y_test.max(), y_pred.max())
    ax.plot([low, high], [low, high], color=TEXT, linewidth=1.2, label="Perfect prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(crore_axis))
    ax.yaxis.set_major_formatter(FuncFormatter(crore_axis))
    ax.set_xlabel("Actual price (log scale)")
    ax.set_ylabel("Predicted price (log scale)")
    ax.set_title(f"Actual vs predicted - {model_name}")
    ax.legend()
    save_figure(fig, "10_actual_vs_predicted.png")


def save_city_areas(df):
    """Save city -> sorted list of areas, plus a few facts the app needs."""
    mapping = {city: sorted(part["area_name"].unique().tolist()) for city, part in df.groupby("city")}
    utils.save_json(mapping, config.CITY_AREAS_FILE)
    return mapping


def run_training():
    """Train all models, compare them and save the best one."""
    df, X_train, X_test, y_train, y_test = run_features()
    utils.print_header("STEP 6: TRAIN AND COMPARE MODELS")
    set_chart_style()

    rows = []
    fitted = {}
    for name, pipeline in build_models().items():
        start = time.time()
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        scores = evaluate(y_test, y_pred)
        scores["train_R2"] = r2_score(y_train, pipeline.predict(X_train))
        scores["seconds"] = round(time.time() - start, 1)
        rows.append({"model": name, **scores})
        fitted[name] = pipeline
        print(f"  {name:<24} R2 = {scores['R2']:.3f}   MAE = {utils.format_pkr(scores['MAE'])}"
              f"   ({scores['seconds']}s)")

    results_df = pd.DataFrame(rows)
    best_name = results_df.loc[results_df["R2"].idxmax(), "model"]
    best_pipeline = fitted[best_name]
    best_pred = best_pipeline.predict(X_test)
    print(f"\n  Best model: {best_name}")

    # Save the best pipeline (compressed) and check its size
    joblib.dump(best_pipeline, config.MODEL_FILE, compress=3)
    size_mb = config.MODEL_FILE.stat().st_size / 1e6
    print(f"  Saved {config.MODEL_FILE.name}: {size_mb:.1f} MB")
    if size_mb > MAX_MODEL_MB:
        print(f"  WARNING: model is larger than {MAX_MODEL_MB} MB. "
              "Lower n_estimators or max_depth in config.RF_PARAMS.")

    # Metrics
    band = error_band(y_test, best_pred)
    metrics = {
        "best_model": best_name,
        "models": results_df.to_dict(orient="records"),
        "best_metrics": results_df[results_df["model"] == best_name].iloc[0].to_dict(),
        "error_band": band,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_listings": len(df),
        "n_cities": int(df["city"].nunique()),
        "n_areas": int(df["area_name"].nunique()),
        "inputs": config.CATEGORICAL_FEATURES + config.NUMERIC_FEATURES,
        "target_note": "Models 2-4 learn log(price); metrics are in PKR on the 20% test set.",
        "model_size_mb": size_mb,
        "area_sqft_range": [float(df["area_sqft"].min()), float(df["area_sqft"].max())],
    }
    utils.save_json(metrics, config.METRICS_FILE)

    # Feature importance always comes from the Random Forest
    importance = feature_importance(fitted["Random Forest"])
    utils.save_json(importance, config.FEATURE_IMPORTANCE_FILE)
    save_city_areas(df)

    plot_model_comparison(results_df)
    plot_actual_vs_predicted(y_test, best_pred, best_name)

    print("\n  Model comparison (test set):")
    table = results_df.copy()
    for column in ["MAE", "RMSE"]:
        table[column] = table[column].apply(utils.format_pkr)
    print(table.round(3).to_string(index=False))
    print(f"\n  80% of test listings were between {band['q10']:.2f}x and {band['q90']:.2f}x "
          "the predicted price.")
    print("  Random Forest importance:", {k: round(v, 3) for k, v in importance["by_input"].items()})
    return metrics


if __name__ == "__main__":
    run_training()
