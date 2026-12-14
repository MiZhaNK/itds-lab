"""
features.py
Step 3: feature engineering.
  - area in square feet (already made during cleaning) and in marla
  - price per square foot
  - encode categorical columns (one-hot encoding)
  - scale numeric columns (log of size, then StandardScaler, needed by Linear Regression)
  - 80/20 train/test split with random_state = 42

Note: price_per_sqft is used for analysis and clustering only.
It is NOT given to the price model, because it is made from the price
itself (that would be "data leakage").

Run directly:  python src/features.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config
import utils


def add_features(df):
    """Add extra columns used in EDA, testing and clustering."""
    df = df.copy()
    df["price_per_sqft"] = df["price"] / df["area_sqft"]
    df["area_marla"] = utils.sqft_to_marla(df["area_sqft"]).round(1)
    df["price_crore"] = df["price"] / 1e7
    df["log_price"] = np.log10(df["price"])
    return df


def build_preprocessor():
    """
    ColumnTransformer that turns raw inputs into model-ready numbers:
      categorical -> fill blanks, then one-hot encode (rare areas grouped together,
                     unknown areas handled safely)
      size        -> fill blanks, take log (price grows with log of size), standard-scale
      rooms       -> fill blanks with the median, then standard-scale
    Scaling matters for Linear Regression; tree models are not affected by it.
    """
    categorical_steps = Pipeline([
        ("fill_blank", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("one_hot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=config.MIN_CATEGORY_COUNT)),
    ])
    size_steps = Pipeline([
        ("fill_blank", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    room_steps = Pipeline([
        ("fill_blank", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("categorical", categorical_steps, config.CATEGORICAL_FEATURES),
        ("size", size_steps, ["area_sqft"]),
        ("rooms", room_steps, ["bedrooms", "bathrooms"]),
    ])
    return preprocessor


def split_data(df):
    """80/20 split, stratified by city so every city appears in both parts."""
    features = config.CATEGORICAL_FEATURES + config.NUMERIC_FEATURES
    X = df[features]
    y = df[config.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df["city"],
    )
    return X_train, X_test, y_train, y_test


def describe_encoding(X_train):
    """Fit the preprocessor once to show how many columns the encoding creates."""
    preprocessor = build_preprocessor()
    encoded = preprocessor.fit_transform(X_train)
    names = preprocessor.get_feature_names_out()
    return encoded.shape, list(names)


def run_features():
    """Load clean data, add features, split, and save train/test files."""
    utils.print_header("STEP 3: FEATURE ENGINEERING")
    df = pd.read_csv(config.CLEAN_DATA_FILE)
    df = add_features(df)
    X_train, X_test, y_train, y_test = split_data(df)

    train = X_train.copy()
    train[config.TARGET] = y_train
    test = X_test.copy()
    test[config.TARGET] = y_test
    train.to_csv(config.TRAIN_FILE, index=False)
    test.to_csv(config.TEST_FILE, index=False)

    shape, names = describe_encoding(X_train)
    print(f"  Train rows: {len(X_train):,}   Test rows: {len(X_test):,}")
    print(f"  Raw model inputs: {config.CATEGORICAL_FEATURES + config.NUMERIC_FEATURES}")
    print(f"  After encoding + scaling: {shape[1]} columns "
          f"(areas seen fewer than {config.MIN_CATEGORY_COUNT} times are grouped)")
    print(f"  Example encoded columns: {names[:3]} ... {names[-3:]}")
    return df, X_train, X_test, y_train, y_test


if __name__ == "__main__":
    run_features()
