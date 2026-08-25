"""Loading, validating, cleaning, and feature engineering for sales data."""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["Date", "Product", "Category", "Quantity", "Price", "Discount", "Revenue"]


def load_data(file_path: Path) -> pd.DataFrame:
    """Load a CSV and verify that the required sales columns are present."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    data = pd.read_csv(file_path)
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    return data


def display_dataset_info(data: pd.DataFrame) -> None:
    """Print a compact overview useful when running the project from a terminal."""
    print(f"Rows: {len(data):,} | Columns: {len(data.columns)}")
    print("Missing values:", int(data.isna().sum().sum()))


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned, chronological copy of a sales DataFrame."""
    cleaned = data.copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    for column in ["Quantity", "Price", "Discount", "Revenue"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["Date", "Product", "Category"])
    cleaned["Quantity"] = cleaned["Quantity"].fillna(cleaned["Quantity"].median())
    cleaned["Price"] = cleaned["Price"].fillna(cleaned["Price"].median())
    cleaned["Discount"] = cleaned["Discount"].fillna(0).clip(0, 0.9)
    cleaned["Quantity"] = cleaned["Quantity"].clip(lower=0)
    cleaned["Price"] = cleaned["Price"].clip(lower=0)
    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["Price"] * (1 - cleaned["Discount"])
    cleaned = cleaned.drop_duplicates().sort_values("Date").reset_index(drop=True)

    cleaned["Year"] = cleaned["Date"].dt.year
    cleaned["Month"] = cleaned["Date"].dt.strftime("%B")
    cleaned["Month_Number"] = cleaned["Date"].dt.month
    cleaned["Quarter"] = cleaned["Date"].dt.quarter
    cleaned["Day"] = cleaned["Date"].dt.day
    cleaned["Day_of_Week"] = cleaned["Date"].dt.dayofweek
    return cleaned


def save_cleaned_data(data: pd.DataFrame, file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(file_path, index=False)