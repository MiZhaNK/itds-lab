"""
clustering.py
Step 7: Group areas (neighbourhoods) into Cheap / Mid-range / Premium.

  1. Aggregate listings to area level (areas with at least 15 listings)
  2. Features: average price per sq ft (log) and median price (log),
     then standard-scale. (We tried adding size and the share of houses,
     but then clusters split "flats vs houses" instead of "cheap vs premium".)
  3. Choose k: the elbow method gives a candidate k; among elbow-1, elbow
     and elbow+1 we keep the k with the best silhouette score
  4. K-Means with random_state = 42
  5. Name clusters by ordering their mean price per sq ft:
     lowest = Cheap, highest = Premium, the rest = Mid-range
  6. PCA to 2D for a picture of the clusters

Saved: data/processed/area_clusters.csv and models/cluster_info.json

Run directly:  python src/clustering.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
import utils
from eda import BLUE, CLUSTER_COLORS, TEXT, set_chart_style, save_figure

CLUSTER_FEATURES = ["log_avg_ppsf", "log_median_price"]


def aggregate_areas(df):
    """One row per (city, area) with summary numbers."""
    areas = df.groupby(["city", "area_name"]).agg(
        listings=("price", "size"),
        avg_price_per_sqft=("price_per_sqft", "mean"),
        median_price=("price", "median"),
        median_area_sqft=("area_sqft", "median"),
        avg_bedrooms=("bedrooms", "mean"),
        share_houses=("property_type", lambda s: (s == "House").mean()),
    ).reset_index()
    areas = areas[areas["listings"] >= config.MIN_LISTINGS_PER_AREA].copy()
    areas["log_avg_ppsf"] = np.log(areas["avg_price_per_sqft"])
    areas["log_median_price"] = np.log(areas["median_price"])
    areas["log_median_area"] = np.log(areas["median_area_sqft"])
    return areas.reset_index(drop=True)


def elbow_scores(scaled):
    """Inertia and silhouette score for every k in config.K_RANGE."""
    rows = []
    for k in config.K_RANGE:
        model = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE)
        labels = model.fit_predict(scaled)
        rows.append({"k": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(scaled, labels, random_state=config.RANDOM_STATE)})
    return pd.DataFrame(rows)


def find_elbow(scores):
    """
    Elbow = the k whose point is furthest from the straight line joining
    the first and last points of the inertia curve (the 'knee').
    """
    x = scores["k"].to_numpy(dtype=float)
    y = scores["inertia"].to_numpy(dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    # distance of each point from the line from (0, 1) to (1, 0)
    distance = np.abs(x_norm + y_norm - 1) / np.sqrt(2)
    return int(x[np.argmax(distance)])


def choose_k(scores, elbow_k):
    """Among elbow-1, elbow, elbow+1 keep the k with the highest silhouette score."""
    nearby = scores[(scores["k"] >= elbow_k - 1) & (scores["k"] <= elbow_k + 1)]
    return int(nearby.loc[nearby["silhouette"].idxmax(), "k"])


def name_clusters(areas, labels):
    """Order clusters by mean price per sq ft and give them category names."""
    areas = areas.copy()
    areas["cluster"] = labels
    order = areas.groupby("cluster")["avg_price_per_sqft"].mean().sort_values().index.tolist()
    names = {}
    for position, cluster_id in enumerate(order):
        if position == 0:
            names[cluster_id] = "Cheap"
        elif position == len(order) - 1:
            names[cluster_id] = "Premium"
        else:
            names[cluster_id] = "Mid-range"
    areas["category"] = areas["cluster"].map(names)
    return areas


def category_thresholds(areas):
    """
    Price-per-sq-ft limits between categories (midpoint between category means).
    The app uses these for areas that have too few listings to be clustered.
    """
    means = areas.groupby("category")["avg_price_per_sqft"].mean()
    cheap_mid = (means["Cheap"] + means["Mid-range"]) / 2
    mid_premium = (means["Mid-range"] + means["Premium"]) / 2
    return {"cheap_below": float(cheap_mid), "premium_above": float(mid_premium)}


def plot_elbow(scores, elbow_k, chosen_k):
    """Elbow curve and silhouette score side by side (two separate scales)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(scores["k"], scores["inertia"], color=BLUE, linewidth=2, marker="o", markersize=7)
    axes[0].axvline(elbow_k, color="#c2c2c2", linewidth=1)
    axes[0].set_title(f"Elbow method (elbow at k = {elbow_k})")
    axes[0].set_xlabel("Number of clusters k")
    axes[0].set_ylabel("Inertia (within-cluster spread)")
    axes[1].plot(scores["k"], scores["silhouette"], color=BLUE, linewidth=2, marker="o", markersize=7)
    axes[1].axvline(chosen_k, color="#c2c2c2", linewidth=1)
    axes[1].set_title(f"Silhouette score (chosen k = {chosen_k})")
    axes[1].set_xlabel("Number of clusters k")
    axes[1].set_ylabel("Silhouette score")
    save_figure(fig, "11_elbow_silhouette.png")


def plot_clusters(areas, explained):
    """PCA 2D scatter coloured by category."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for category in config.CLUSTER_NAMES:
        part = areas[areas["category"] == category]
        ax.scatter(part["pc1"], part["pc2"], s=part["listings"].clip(upper=600) / 6 + 12,
                   color=CLUSTER_COLORS[category], alpha=0.75, label=f"{category} ({len(part)})",
                   edgecolors="white", linewidths=0.8)
    for _, row in areas.nlargest(6, "avg_price_per_sqft").iterrows():
        ax.annotate(row["area_name"], (row["pc1"], row["pc2"]), fontsize=8, color=TEXT,
                    xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.0f}% of variance)")
    ax.set_title("Area clusters (PCA 2D view, bubble size = listings)")
    ax.legend(markerscale=0.8)
    save_figure(fig, "12_area_clusters_pca.png")


def run_clustering():
    """Cluster the areas and save the results."""
    utils.print_header("STEP 7: AREA CLUSTERING (K-Means)")
    set_chart_style()
    df = pd.read_csv(config.CLEAN_DATA_FILE)
    areas = aggregate_areas(df)
    print(f"  Areas with at least {config.MIN_LISTINGS_PER_AREA} listings: {len(areas)}")

    scaled = StandardScaler().fit_transform(areas[CLUSTER_FEATURES])
    scores = elbow_scores(scaled)
    elbow_k = find_elbow(scores)
    chosen_k = choose_k(scores, elbow_k)
    print("\n  k, inertia, silhouette:")
    print(scores.round(3).to_string(index=False))
    print(f"\n  Elbow point: k = {elbow_k}. Best silhouette near it: k = {chosen_k}")

    model = KMeans(n_clusters=chosen_k, n_init=10, random_state=config.RANDOM_STATE)
    labels = model.fit_predict(scaled)
    areas = name_clusters(areas, labels)

    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    points = pca.fit_transform(scaled)
    areas["pc1"] = points[:, 0]
    areas["pc2"] = points[:, 1]

    summary = areas.groupby("category").agg(
        areas=("area_name", "size"),
        avg_price_per_sqft=("avg_price_per_sqft", "mean"),
        median_price=("median_price", "median"),
        median_area_sqft=("median_area_sqft", "median"),
    ).reindex(config.CLUSTER_NAMES).round(0)
    print("\n  Category summary:")
    print(summary.to_string())

    output_columns = ["city", "area_name", "category", "cluster", "listings",
                      "avg_price_per_sqft", "median_price", "median_area_sqft",
                      "avg_bedrooms", "share_houses", "pc1", "pc2"]
    areas[output_columns].round(3).to_csv(config.AREA_CLUSTERS_FILE, index=False)

    chosen_silhouette = float(scores.loc[scores["k"] == chosen_k, "silhouette"].iloc[0])
    info = {
        "features": CLUSTER_FEATURES,
        "elbow_k": elbow_k,
        "chosen_k": chosen_k,
        "silhouette_at_k": chosen_silhouette,
        "elbow_scores": scores.to_dict(orient="records"),
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "thresholds": category_thresholds(areas),
        "summary": summary.reset_index().to_dict(orient="records"),
        "n_areas": len(areas),
    }
    utils.save_json(info, config.CLUSTER_INFO_FILE)
    plot_elbow(scores, elbow_k, chosen_k)
    plot_clusters(areas, pca.explained_variance_ratio_)
    print(f"\n  Silhouette score at k = {chosen_k}: {chosen_silhouette:.3f}")
    print(f"  Saved {config.AREA_CLUSTERS_FILE.name}")
    return areas, info


if __name__ == "__main__":
    run_clustering()
