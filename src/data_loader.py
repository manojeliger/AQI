"""Data loading and initial schema validation for the AQI prediction project."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "aqi.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

REQUIRED_COLUMNS = (
    "date",
    "state",
    "area",
    "number_of_monitoring_stations",
    "prominent_pollutants",
    "aqi_value",
)

LEAKAGE_COLUMNS = ("air_quality_status",)
DROP_COLUMNS = ("note", "unit", "air_quality_status")
TARGET_COLUMN = "aqi_value"


def parse_date_series(series: pd.Series) -> pd.Series:
    """Parse date strings supporting DD-MM-YYYY (raw CSV) and YYYY-MM-DD (ISO)."""
    parsed = pd.to_datetime(series, format="%d-%m-%Y", errors="coerce")
    if parsed.isna().any():
        iso_parsed = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
        parsed = parsed.fillna(iso_parsed)
    return parsed


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """Load the raw AQI CSV without modifying the source file."""
    csv_path = Path(path) if path is not None else RAW_DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw AQI dataframe, removing leakage, constant/empty columns, and invalid rows."""
    cleaned = df.copy()

    # Drop leakage, constant, and 100%-missing columns if present
    cols_to_drop = [col for col in DROP_COLUMNS if col in cleaned.columns]
    cleaned = cleaned.drop(columns=cols_to_drop)

    # Strip whitespace on string columns
    for col in ("date", "state", "area", "prominent_pollutants"):
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    # Drop rows with missing or out-of-range target
    cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    cleaned = cleaned[(cleaned[TARGET_COLUMN] > 0) & (cleaned[TARGET_COLUMN] <= 500)]

    # Parse dates and drop invalid date rows
    cleaned["parsed_date"] = parse_date_series(cleaned["date"])
    cleaned = cleaned.dropna(subset=["parsed_date"])

    # Ensure monitoring stations is numeric and positive
    cleaned["number_of_monitoring_stations"] = pd.to_numeric(
        cleaned["number_of_monitoring_stations"], errors="coerce"
    )

    # Drop exact duplicates
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned
