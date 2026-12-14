"""
utils.py
Small helper functions shared by all scripts:
  - finding the raw CSV files (and unzipping them if needed)
  - loading a CSV and renaming its columns to our standard names
  - converting marla / kanal / square yards to square feet
  - formatting rupees as Lakh / Crore
  - saving and loading JSON
"""

import json
import re
import zipfile

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------
# Folders and files
# ---------------------------------------------------------------
def make_folders():
    """Create every output folder if it does not exist yet."""
    for folder in [config.RAW_DIR, config.PROCESSED_DIR, config.MODELS_DIR,
                   config.REPORTS_DIR, config.FIGURES_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def unzip_raw_files():
    """Extract any .zip file found in data/raw/ (Kaggle downloads come zipped)."""
    for zip_path in config.RAW_DIR.glob("*.zip"):
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                if member.lower().endswith(".csv") and not (config.RAW_DIR / member).exists():
                    print(f"  Unzipping {member} from {zip_path.name}")
                    archive.extract(member, config.RAW_DIR)


def find_raw_file(candidates):
    """Return the path of the first candidate file that exists in data/raw/."""
    unzip_raw_files()
    for name in candidates:
        path = config.RAW_DIR / name
        if path.exists():
            return path
    found = [p.name for p in config.RAW_DIR.glob("*.csv")]
    raise FileNotFoundError(
        f"None of these files were found in {config.RAW_DIR}:\n  {candidates}\n"
        f"CSV files actually present: {found}\n"
        "Put the Kaggle CSV in data/raw/ or add its name to config.py."
    )


# ---------------------------------------------------------------
# Column matching
# ---------------------------------------------------------------
def simplify_name(name):
    """Lower-case a column name and drop spaces/symbols, e.g. 'Property Type' -> 'propertytype'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(df, standard_name):
    """Return the real column in df that matches one of the candidate spellings, or None."""
    candidates = config.COLUMN_CANDIDATES[standard_name]
    # 1) exact match
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    # 2) relaxed match (ignore case, spaces and symbols)
    simple_columns = {simplify_name(col): col for col in df.columns}
    for candidate in candidates:
        if simplify_name(candidate) in simple_columns:
            return simple_columns[simplify_name(candidate)]
    return None


def load_listings(path, required=None):
    """
    Load a Zameen CSV and rename its columns to our standard names.
    Stops with a clear message if a required column cannot be found.
    If the area column is text such as '5 Marla', it is split into
    area_size (number) and area_unit (text).
    """
    if required is None:
        required = config.REQUIRED_COLUMNS
    raw = pd.read_csv(path, low_memory=False)

    rename_map = {}
    missing = []
    for standard_name in required + config.OPTIONAL_COLUMNS:
        real_name = find_column(raw, standard_name)
        if real_name is not None:
            rename_map[real_name] = standard_name
        elif standard_name in required:
            missing.append(standard_name)

    if missing:
        raise KeyError(
            f"Could not find columns {missing} in {path.name}.\n"
            f"Actual columns are: {list(raw.columns)}\n"
            "Add the correct spelling to COLUMN_CANDIDATES in src/config.py."
        )

    df = raw[list(rename_map.keys())].rename(columns=rename_map)

    # Area stored as text, e.g. "5 Marla" or "1.2 Kanal" -> split it
    if df["area_size"].dtype == object or pd.api.types.is_string_dtype(df["area_size"]):
        numbers, units = split_area_text(df["area_size"])
        df["area_size"] = numbers
        df["area_unit"] = units
    elif "area_unit" not in df.columns:
        df["area_unit"] = config.DEFAULT_AREA_UNIT

    print(f"  Loaded {path.name}: {len(df):,} rows. Columns used: {rename_map}")
    return df


# ---------------------------------------------------------------
# Area units
# ---------------------------------------------------------------
def standard_unit(unit_text):
    """Turn any unit spelling into one of: marla, kanal, sqyd, sqft (or None)."""
    text = simplify_name(unit_text)
    if "kanal" in text:
        return "kanal"
    if "marla" in text:
        return "marla"
    if "yd" in text or "yard" in text:
        return "sqyd"
    if "ft" in text or "feet" in text or "sqf" in text:
        return "sqft"
    return None


def split_area_text(area_text):
    """Split text like '12.5 Marla' or '1,200 Sq. Ft.' into a number and a unit."""
    text = area_text.astype(str)
    numbers = text.str.extract(r"([\d.,]+)")[0].str.replace(",", "", regex=False)
    numbers = pd.to_numeric(numbers, errors="coerce")
    units = text.apply(standard_unit)
    return numbers, units


def to_sqft(size, unit):
    """Convert one size value to square feet. Example: to_sqft(5, 'marla') -> 1361.25"""
    unit = standard_unit(unit)
    if unit == "marla":
        return size * config.SQFT_PER_MARLA
    if unit == "kanal":
        return size * config.SQFT_PER_KANAL
    if unit == "sqyd":
        return size * config.SQFT_PER_SQYD
    if unit == "sqft":
        return size
    return np.nan


def convert_column_to_sqft(sizes, units):
    """Convert a whole column of sizes (with a matching column of units) to square feet."""
    clean_units = units.astype(str).apply(standard_unit)
    factor = clean_units.map({
        "marla": config.SQFT_PER_MARLA,
        "kanal": config.SQFT_PER_KANAL,
        "sqyd": config.SQFT_PER_SQYD,
        "sqft": 1.0,
    })
    return pd.to_numeric(sizes, errors="coerce") * factor


def sqft_to_marla(sqft):
    """Convert square feet back to marla (for friendly display)."""
    return sqft / config.SQFT_PER_MARLA


# ---------------------------------------------------------------
# Money formatting
# ---------------------------------------------------------------
def format_pkr(amount, prefix="PKR "):
    """
    Format rupees the Pakistani way.
    1 Lakh = 100,000 and 1 Crore = 10,000,000.
    format_pkr(23500000) -> 'PKR 2.35 Crore'
    """
    if amount is None or pd.isna(amount):
        return "N/A"
    amount = float(amount)
    if abs(amount) >= 1e7:
        return f"{prefix}{amount / 1e7:,.2f} Crore"
    if abs(amount) >= 1e5:
        return f"{prefix}{amount / 1e5:,.2f} Lakh"
    return f"{prefix}{amount:,.0f}"


def format_number(value):
    """1234567 -> '1,234,567'"""
    return f"{value:,.0f}"


# ---------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------
def to_plain(value):
    """Convert numpy numbers into normal Python numbers so json can save them."""
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(to_plain(data), file, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def print_header(title):
    """Print a clear section header in the terminal."""
    line = "=" * 64
    print(f"\n{line}\n  {title}\n{line}")
