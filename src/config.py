"""
config.py
Central settings for the whole project: folder paths, file names,
column-name candidates, unit conversions and model settings.
Every other script imports from here, so a change in one place
updates the whole pipeline.
"""

from pathlib import Path

# ---------------------------------------------------------------
# Folder paths (all relative to the project root folder)
# ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------
# Raw data files. The loader tries each name in order.
# Primary  = "Pakistan House Price Prediction" (Ebrahim Haque Bhatti)
# Secondary = "Zameen.com Property Data Pakistan" (Saad Aziz, June 2023)
# ---------------------------------------------------------------
PRIMARY_FILE_CANDIDATES = [
    "Entities.csv",
    "zameen-updated.csv",
    "zameen-property-data.csv",
    "pakistan_house_price.csv",
]
SECONDARY_FILE_CANDIDATES = [
    "Zameen.com Dataset as of June 26 2023.csv",
    "zameen_dataset_june_2023.csv",
    "zameen.csv",
]

# ---------------------------------------------------------------
# Possible spellings of each column. The loader picks the first
# one that exists in the file and renames it to the standard name
# (the dictionary key). Real names found in the Kaggle files are
# listed first; the others are a safety fallback.
# ---------------------------------------------------------------
COLUMN_CANDIDATES = {
    "price": ["price", "Price", "price_pkr", "Price (PKR)"],
    "city": ["city", "City"],
    "area_name": ["location", "Location", "area_name", "locality", "Area Name"],
    "property_type": ["property_type", "Property Type", "type", "Type"],
    "area_size": [
        "Total_Area",               # primary file: already in square feet
        "area_sqft",
        "Area Size",
        "area_size",
        "Size (in Zameen.com)",     # secondary file: text such as "5 Marla"
        "Size",
        "area",
        "Area",
    ],
    "area_unit": ["Area Type", "area_unit", "Unit", "area_type"],
    "bedrooms": ["bedrooms", "Bedrooms", "beds", "bedroom"],
    "bathrooms": ["baths", "Baths", "bathrooms", "Bathrooms", "bath"],
    "purpose": ["purpose", "Purpose"],
    # optional columns, used only for duplicate detection
    "latitude": ["latitude", "Latitude", "lat"],
    "longitude": ["longitude", "Longitude", "lng", "lon"],
}

REQUIRED_COLUMNS = [
    "price", "city", "area_name", "property_type",
    "area_size", "bedrooms", "bathrooms", "purpose",
]
OPTIONAL_COLUMNS = ["area_unit", "latitude", "longitude"]

# If the area column is numeric and there is no unit column,
# we assume this unit (the primary file stores square feet).
DEFAULT_AREA_UNIT = "sqft"

# ---------------------------------------------------------------
# Unit conversion (the standard Zameen.com / Punjab convention)
# ---------------------------------------------------------------
SQFT_PER_MARLA = 272.25
MARLA_PER_KANAL = 20
SQFT_PER_KANAL = SQFT_PER_MARLA * MARLA_PER_KANAL   # 5445 sq ft
SQFT_PER_SQYD = 9

# ---------------------------------------------------------------
# Cleaning rules
# ---------------------------------------------------------------
SALE_PURPOSE_VALUES = ["for sale", "sale"]
PROPERTY_TYPE_MAP = {          # raw value (lower case) -> clean label
    "house": "House",
    "flat": "Flat",
    "flat/apartment": "Flat",
    "apartment": "Flat",
}
MAX_ROOMS = 15                 # bedrooms / baths above this are treated as missing
FLAT_MAX_SQFT_PER_BEDROOM = 1500   # decimal-repair rule A
DECIMAL_RATIO = 10 ** 0.5          # decimal-repair rule B (about 3.16)
IQR_MULTIPLIER = 1.5           # outlier rule: 1.5 x IQR on log values, per city

# ---------------------------------------------------------------
# Modelling settings
# ---------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CATEGORICAL_FEATURES = ["city", "area_name", "property_type"]
NUMERIC_FEATURES = ["area_sqft", "bedrooms", "bathrooms"]
TARGET = "price"
MIN_CATEGORY_COUNT = 10        # rarer areas are grouped as "infrequent"

# Kept small so the saved model stays well under 80 MB
RF_PARAMS = {
    "n_estimators": 120,
    "max_depth": 22,
    "min_samples_leaf": 3,
    "max_features": 0.5,
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}
TREE_PARAMS = {"max_depth": 16, "min_samples_leaf": 5, "random_state": RANDOM_STATE}

# ---------------------------------------------------------------
# Clustering settings
# ---------------------------------------------------------------
MIN_LISTINGS_PER_AREA = 15
K_RANGE = range(2, 9)
CLUSTER_NAMES = ["Cheap", "Mid-range", "Premium"]

# ---------------------------------------------------------------
# Output files
# ---------------------------------------------------------------
CLEAN_DATA_FILE = PROCESSED_DIR / "clean_listings.csv"
SECONDARY_CLEAN_FILE = PROCESSED_DIR / "secondary_clean.csv"
DATA_JOURNEY_FILE = PROCESSED_DIR / "data_journey.csv"
CITY_COMPARISON_FILE = PROCESSED_DIR / "city_comparison.csv"
AREA_CLUSTERS_FILE = PROCESSED_DIR / "area_clusters.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"

MODEL_FILE = MODELS_DIR / "model.joblib"
METRICS_FILE = MODELS_DIR / "metrics.json"
FEATURE_IMPORTANCE_FILE = MODELS_DIR / "feature_importance.json"
CITY_AREAS_FILE = MODELS_DIR / "city_areas.json"
HYPOTHESIS_FILE = MODELS_DIR / "hypothesis_result.json"
CLUSTER_INFO_FILE = MODELS_DIR / "cluster_info.json"
EDA_INSIGHTS_FILE = REPORTS_DIR / "eda_insights.json"
