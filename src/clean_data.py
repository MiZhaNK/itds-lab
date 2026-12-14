"""
clean_data.py
Step 1 (acquisition) and Step 2 (cleaning) of the project.

Cleaning steps, in order (each one is recorded in a "data journey" table):
  1. Keep only sale listings
  2. Keep only Houses and Flats
  3. Missing values: drop rows with no price, size, city or area name
  4. Convert every size to square feet (marla, kanal, sq yd -> sq ft)
  5. Remove duplicate listings (same property re-posted)
  6. Repair sizes whose decimal point was lost (e.g. 4.8 Marla saved as 48)
  7. Fix impossible bedroom / bathroom counts (0 or > 15 -> median of similar homes)
  8. Remove outliers with ONE rule: 1.5 x IQR on log values, inside each city

Run directly:  python src/clean_data.py
"""

import numpy as np
import pandas as pd

import config
import utils


# ---------------------------------------------------------------
# Data journey helper
# ---------------------------------------------------------------
def add_journey_step(journey, step_name, rows_before, rows_after, note=""):
    """Append one row to the data journey list and print it."""
    journey.append({
        "step": step_name,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_before - rows_after,
        "note": note,
    })
    print(f"  {step_name:<38} {rows_before:>9,} -> {rows_after:>9,}   {note}")


# ---------------------------------------------------------------
# Individual cleaning steps
# ---------------------------------------------------------------
def keep_sale_listings(df):
    """Keep rows whose purpose is 'For Sale' / 'Sale' (drop rentals)."""
    purpose = df["purpose"].astype(str).str.strip().str.lower()
    return df[purpose.isin(config.SALE_PURPOSE_VALUES)].copy()


def keep_houses_and_flats(df):
    """Keep only houses and flats and give them one consistent label."""
    raw_type = df["property_type"].astype(str).str.strip().str.lower()
    df = df.copy()
    df["property_type"] = raw_type.map(config.PROPERTY_TYPE_MAP)
    return df[df["property_type"].notna()].copy()


def drop_missing_values(df):
    """Drop rows that are missing the information we cannot guess."""
    df = df.copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["area_size"] = pd.to_numeric(df["area_size"], errors="coerce")
    df["city"] = df["city"].astype(str).str.strip().str.title()
    df["area_name"] = df["area_name"].astype(str).str.strip()
    df = df.dropna(subset=["price", "area_size", "city", "area_name"])
    df = df[(df["price"] > 0) & (df["area_size"] > 0)]
    df = df[(df["area_name"] != "") & (df["area_name"].str.lower() != "nan")]
    return df.copy()


def convert_area_units(df):
    """Create area_sqft from area_size + area_unit. Rows with an unknown unit are dropped."""
    df = df.copy()
    df["area_sqft"] = utils.convert_column_to_sqft(df["area_size"], df["area_unit"])
    return df[df["area_sqft"].notna() & (df["area_sqft"] > 0)].copy()


def remove_duplicates(df):
    """
    A duplicate = same property type, city, area, price, size and rooms
    (and same map position if the file has coordinates).
    Agencies often re-post the same listing; keeping copies would let the
    same house appear in both the train and the test set.
    """
    key_columns = ["property_type", "city", "area_name", "price",
                   "area_sqft", "bedrooms", "bathrooms"]
    for optional in ["latitude", "longitude"]:
        if optional in df.columns:
            key_columns.append(optional)
    return df.drop_duplicates(subset=key_columns).copy()


def repair_lost_decimals(df):
    """
    In this copy of the dataset the decimal point of many sizes was lost,
    e.g. '4.8 Marla' was stored as 48 Marla (10 times too large).
    We checked this against sizes written inside listing URLs.
    A size is divided by 10 when:
      Rule A: a flat has more than 1,500 sq ft per bedroom (not physically
              realistic for a flat), or
      Rule B: its price per sq ft is more than sqrt(10) = 3.16 times lower than
              the median of the same city and property type. At that point the
              size divided by 10 is closer to the typical value than the original.
    Rule B is repeated until no more rows change (medians improve each round).
    Returns the repaired data and the number of rows changed.
    """
    df = df.copy()
    original_area = df["area_sqft"].copy()
    min_area_after_fix = config.SQFT_PER_MARLA   # never shrink a home below 1 marla

    # Rule A: impossible flat sizes
    bedrooms = df["bedrooms"].where(df["bedrooms"] > 0)
    sqft_per_bedroom = df["area_sqft"] / bedrooms
    rule_a = (df["property_type"] == "Flat") & (sqft_per_bedroom > config.FLAT_MAX_SQFT_PER_BEDROOM)
    df.loc[rule_a, "area_sqft"] = df.loc[rule_a, "area_sqft"] / 10

    # Rule B: price per sq ft far below similar listings (repeat until stable)
    for _ in range(15):
        price_per_sqft = df["price"] / df["area_sqft"]
        group_median = price_per_sqft.groupby([df["city"], df["property_type"]]).transform("median")
        rule_b = (price_per_sqft < group_median / config.DECIMAL_RATIO) & \
                 (df["area_sqft"] / 10 >= min_area_after_fix)
        if rule_b.sum() == 0:
            break
        df.loc[rule_b, "area_sqft"] = df.loc[rule_b, "area_sqft"] / 10

    rows_changed = int((df["area_sqft"] < original_area).sum())
    return df, rows_changed


def fix_room_counts(df):
    """
    0 bedrooms/baths or more than 15 is not realistic for a house or flat,
    so we treat it as missing and fill it with the median of homes with the
    same property type and a similar size (size split into 10 equal groups).
    Returns the data and how many values were filled.
    """
    df = df.copy()
    size_group = pd.qcut(df["area_sqft"], q=10, labels=False, duplicates="drop")
    filled = 0
    for column in ["bedrooms", "bathrooms"]:
        values = pd.to_numeric(df[column], errors="coerce")
        values = values.where((values >= 1) & (values <= config.MAX_ROOMS))
        filled += int(values.isna().sum())
        group_median = values.groupby([df["property_type"], size_group]).transform("median")
        values = values.fillna(group_median).fillna(values.median())
        df[column] = values.round().astype(int)
    return df, filled


def remove_outliers_iqr(df):
    """
    THE outlier rule (one rule, used for price, size and price per sq ft):
    Inside each city, take the log of the value and keep it only if it lies
    between Q1 - 1.5*IQR and Q3 + 1.5*IQR.
    Logs are used because prices are very right-skewed; working per city is
    fair because a normal Karachi price may be extreme in Faisalabad.
    """
    df = df.copy()
    df["price_per_sqft"] = df["price"] / df["area_sqft"]
    keep = pd.Series(True, index=df.index)
    for column in ["price", "area_sqft", "price_per_sqft"]:
        log_values = np.log(df[column])
        q1 = log_values.groupby(df["city"]).transform(lambda x: x.quantile(0.25))
        q3 = log_values.groupby(df["city"]).transform(lambda x: x.quantile(0.75))
        iqr = q3 - q1
        low = q1 - config.IQR_MULTIPLIER * iqr
        high = q3 + config.IQR_MULTIPLIER * iqr
        keep = keep & log_values.between(low, high)
    return df[keep].copy()


# ---------------------------------------------------------------
# Full cleaning for the primary dataset
# ---------------------------------------------------------------
def clean_primary(raw_df):
    """Run all cleaning steps on the primary data. Returns (clean_df, journey_df)."""
    journey = []
    df = raw_df.copy()
    add_journey_step(journey, "0. Raw data loaded", len(df), len(df), "all listings")

    before = len(df)
    df = keep_sale_listings(df)
    add_journey_step(journey, "1. Keep sale listings only", before, len(df), "rentals removed")

    before = len(df)
    df = keep_houses_and_flats(df)
    add_journey_step(journey, "2. Keep houses and flats only", before, len(df),
                     "portions, rooms, farm houses, penthouses removed")

    before = len(df)
    df = drop_missing_values(df)
    add_journey_step(journey, "3. Drop missing / zero price or size", before, len(df))

    before = len(df)
    df = convert_area_units(df)
    add_journey_step(journey, "4. Convert sizes to square feet", before, len(df),
                     "1 marla = 272.25 sq ft, 1 kanal = 20 marla")

    before = len(df)
    df = remove_duplicates(df)
    add_journey_step(journey, "5. Remove duplicate listings", before, len(df), "re-posted listings")

    before = len(df)
    df, rows_changed = repair_lost_decimals(df)
    add_journey_step(journey, "6. Repair lost decimal in size", before, len(df),
                     f"{rows_changed:,} sizes divided by 10")

    before = len(df)
    df, values_filled = fix_room_counts(df)
    add_journey_step(journey, "7. Fix impossible room counts", before, len(df),
                     f"{values_filled:,} bedroom/bath values filled")

    before = len(df)
    df = remove_outliers_iqr(df)
    add_journey_step(journey, "8. Remove outliers (1.5 IQR, log, per city)", before, len(df),
                     "price, size and price per sq ft")

    columns = ["city", "area_name", "property_type", "price", "area_sqft",
               "price_per_sqft", "bedrooms", "bathrooms"]
    clean_df = df[columns].reset_index(drop=True)
    clean_df["area_sqft"] = clean_df["area_sqft"].round(1)
    clean_df["price_per_sqft"] = clean_df["price_per_sqft"].round(1)
    return clean_df, pd.DataFrame(journey)


# ---------------------------------------------------------------
# Lighter cleaning for the secondary dataset (only used to compare cities)
# ---------------------------------------------------------------
def clean_secondary(raw_df):
    """Same rules as the primary data, except the decimal repair (not needed there)."""
    df = keep_sale_listings(raw_df)
    df = keep_houses_and_flats(df)
    df = drop_missing_values(df)
    df = convert_area_units(df)
    df = remove_duplicates(df)
    df = remove_outliers_iqr(df)
    columns = ["city", "area_name", "property_type", "price", "area_sqft", "price_per_sqft"]
    return df[columns].reset_index(drop=True)


def run_cleaning():
    """Load both raw files, clean them, save the results and return the clean primary data."""
    utils.make_folders()
    utils.print_header("STEP 1-2: LOAD AND CLEAN DATA")

    primary_path = utils.find_raw_file(config.PRIMARY_FILE_CANDIDATES)
    primary_raw = utils.load_listings(primary_path)
    print("\n  Data journey (primary dataset):")
    clean_df, journey_df = clean_primary(primary_raw)
    clean_df.to_csv(config.CLEAN_DATA_FILE, index=False)
    journey_df.to_csv(config.DATA_JOURNEY_FILE, index=False)
    print(f"\n  Saved {len(clean_df):,} clean listings to {config.CLEAN_DATA_FILE.name}")

    try:
        secondary_path = utils.find_raw_file(config.SECONDARY_FILE_CANDIDATES)
        secondary_raw = utils.load_listings(secondary_path)
        secondary_df = clean_secondary(secondary_raw)
        secondary_df.to_csv(config.SECONDARY_CLEAN_FILE, index=False)
        print(f"  Saved {len(secondary_df):,} clean secondary listings to {config.SECONDARY_CLEAN_FILE.name}")
    except FileNotFoundError as error:
        print(f"  Secondary dataset skipped: {error}")

    return clean_df, journey_df


if __name__ == "__main__":
    run_cleaning()
