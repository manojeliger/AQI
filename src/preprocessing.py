"""Feature engineering, chronological splitting, and leak-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.data_loader import (
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
    clean_raw_data,
    load_raw_data,
    parse_date_series,
)

POLLUTANT_TOKENS = ("CO", "NH3", "NO2", "O3", "PM10", "PM2.5", "SO2", "SO3")

NUMERIC_FEATURE_NAMES = [
    "number_of_monitoring_stations",
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    "num_prominent_pollutants",
] + [f"pollutant_{token}" for token in POLLUTANT_TOKENS]

CATEGORICAL_FEATURE_NAMES = ["state", "area"]


@dataclass
class PreprocessedSplits:
    """Container for leak-free train, validation, and test arrays."""

    X_num_train: np.ndarray
    X_cat_train: np.ndarray
    y_train: np.ndarray
    X_num_val: np.ndarray
    X_cat_val: np.ndarray
    y_val: np.ndarray
    X_num_test: np.ndarray
    X_cat_test: np.ndarray
    y_test: np.ndarray
    imputer: SimpleImputer
    scaler: StandardScaler
    encoder: OrdinalEncoder
    cat_cardinalities: list[int]
    state_to_areas: dict[str, list[str]]
    split_dates: dict[str, str]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic numeric and categorical features from raw columns."""
    out = pd.DataFrame(index=df.index)

    if "parsed_date" in df.columns:
        dt = pd.to_datetime(df["parsed_date"])
    else:
        dt = parse_date_series(df["date"])
        if dt.isna().any():
            raise ValueError("Invalid date format encountered; expected DD-MM-YYYY or YYYY-MM-DD.")

    out["number_of_monitoring_stations"] = pd.to_numeric(
        df["number_of_monitoring_stations"], errors="coerce"
    )
    out["year"] = dt.dt.year.astype(np.float32)
    out["month"] = dt.dt.month.astype(np.float32)
    out["day"] = dt.dt.day.astype(np.float32)
    out["day_of_week"] = dt.dt.dayofweek.astype(np.float32)
    out["day_of_year"] = dt.dt.dayofyear.astype(np.float32)

    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0).astype(np.float32)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0).astype(np.float32)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0).astype(np.float32)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0).astype(np.float32)

    pollutant_lists = (
        df["prominent_pollutants"]
        .fillna("")
        .astype(str)
        .apply(lambda val: [p.strip().upper() for p in val.split(",") if p.strip()])
    )
    out["num_prominent_pollutants"] = pollutant_lists.apply(len).astype(np.float32)

    for token in POLLUTANT_TOKENS:
        out[f"pollutant_{token}"] = pollutant_lists.apply(
            lambda items, t=token: 1.0 if t in items else 0.0
        ).astype(np.float32)

    out["state"] = df["state"].fillna("UNKNOWN").astype(str).str.strip()
    out["area"] = df["area"].fillna("UNKNOWN").astype(str).str.strip()
    return out


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split cleaned dataframe chronologically by parsed_date to prevent future-to-past leakage."""
    if "parsed_date" not in df.columns:
        raise ValueError("Dataframe must contain 'parsed_date' for chronological splitting.")

    sorted_df = df.sort_values(["parsed_date", "state", "area"]).reset_index(drop=True)
    unique_dates = np.sort(sorted_df["parsed_date"].unique())
    n_dates = len(unique_dates)
    if n_dates < 3:
        raise ValueError("Need at least 3 unique dates to perform chronological split.")

    train_end_idx = max(1, int(n_dates * train_frac))
    val_end_idx = max(train_end_idx + 1, int(n_dates * (train_frac + val_frac)))
    val_end_idx = min(val_end_idx, n_dates - 1)

    train_cutoff = unique_dates[train_end_idx - 1]
    val_cutoff = unique_dates[val_end_idx - 1]

    train_df = sorted_df[sorted_df["parsed_date"] <= train_cutoff].reset_index(drop=True)
    val_df = sorted_df[
        (sorted_df["parsed_date"] > train_cutoff) & (sorted_df["parsed_date"] <= val_cutoff)
    ].reset_index(drop=True)
    test_df = sorted_df[sorted_df["parsed_date"] > val_cutoff].reset_index(drop=True)

    return train_df, val_df, test_df


def fit_and_transform_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> PreprocessedSplits:
    """Fit imputer, scaler, and categorical encoder on train only, then transform all splits."""
    train_feat = engineer_features(train_df)
    val_feat = engineer_features(val_df)
    test_feat = engineer_features(test_df)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_num_train = scaler.fit_transform(
        imputer.fit_transform(train_feat[NUMERIC_FEATURE_NAMES])
    ).astype(np.float32)
    X_num_val = scaler.transform(
        imputer.transform(val_feat[NUMERIC_FEATURE_NAMES])
    ).astype(np.float32)
    X_num_test = scaler.transform(
        imputer.transform(test_feat[NUMERIC_FEATURE_NAMES])
    ).astype(np.float32)

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.int64,
    )
    X_cat_train_raw = encoder.fit_transform(train_feat[CATEGORICAL_FEATURE_NAMES])
    X_cat_val_raw = encoder.transform(val_feat[CATEGORICAL_FEATURE_NAMES])
    X_cat_test_raw = encoder.transform(test_feat[CATEGORICAL_FEATURE_NAMES])

    # Reserve index 0 for unknown categories by shifting known indices by +1
    X_cat_train = (X_cat_train_raw + 1).astype(np.int64)
    X_cat_val = (X_cat_val_raw + 1).astype(np.int64)
    X_cat_test = (X_cat_test_raw + 1).astype(np.int64)

    cat_cardinalities = [len(cats) + 1 for cats in encoder.categories_]

    state_to_areas: dict[str, list[str]] = {}
    for state, group in train_df.groupby("state"):
        state_to_areas[str(state)] = sorted(group["area"].unique().tolist())
    # Include any areas from full dataset? Better: use all known state->area pairs from train,
    # or sorted unique from cleaned data for UI dropdowns without leaking target.
    split_dates = {
        "train_start": str(train_df["parsed_date"].min().date()),
        "train_end": str(train_df["parsed_date"].max().date()),
        "val_start": str(val_df["parsed_date"].min().date()),
        "val_end": str(val_df["parsed_date"].max().date()),
        "test_start": str(test_df["parsed_date"].min().date()),
        "test_end": str(test_df["parsed_date"].max().date()),
    }

    return PreprocessedSplits(
        X_num_train=X_num_train,
        X_cat_train=X_cat_train,
        y_train=train_df[TARGET_COLUMN].to_numpy(dtype=np.float32),
        X_num_val=X_num_val,
        X_cat_val=X_cat_val,
        y_val=val_df[TARGET_COLUMN].to_numpy(dtype=np.float32),
        X_num_test=X_num_test,
        X_cat_test=X_cat_test,
        y_test=test_df[TARGET_COLUMN].to_numpy(dtype=np.float32),
        imputer=imputer,
        scaler=scaler,
        encoder=encoder,
        cat_cardinalities=cat_cardinalities,
        state_to_areas=state_to_areas,
        split_dates=split_dates,
    )


def transform_for_inference(
    df: pd.DataFrame,
    imputer: SimpleImputer,
    scaler: StandardScaler,
    encoder: OrdinalEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply fitted preprocessing artifacts to new inference data."""
    feat = engineer_features(df)
    X_num = scaler.transform(imputer.transform(feat[NUMERIC_FEATURE_NAMES])).astype(np.float32)
    X_cat = (encoder.transform(feat[CATEGORICAL_FEATURE_NAMES]) + 1).astype(np.int64)
    return X_num, X_cat


def save_preprocessing_artifacts(
    splits: PreprocessedSplits,
    models_dir: Path,
) -> dict[str, Path]:
    """Persist fitted imputer, scaler, and encoder."""
    models_dir.mkdir(parents=True, exist_ok=True)
    imputer_path = models_dir / "imputer.joblib"
    scaler_path = models_dir / "scaler.joblib"
    encoder_path = models_dir / "encoder.joblib"

    joblib.dump(splits.imputer, imputer_path)
    joblib.dump(splits.scaler, scaler_path)
    joblib.dump(splits.encoder, encoder_path)

    return {
        "imputer": imputer_path,
        "scaler": scaler_path,
        "encoder": encoder_path,
    }


def run_preprocessing_pipeline(
    raw_path: Path | None = None,
    processed_dir: Path | None = None,
) -> PreprocessedSplits:
    """Execute full data loading, cleaning, chronological split, and save processed CSVs."""
    raw_df = load_raw_data(raw_path)
    cleaned_df = clean_raw_data(raw_df)
    train_df, val_df, test_df = chronological_split(cleaned_df)

    out_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    splits = fit_and_transform_splits(train_df, val_df, test_df)
    return splits


if __name__ == "__main__":
    result = run_preprocessing_pipeline()
    print(f"Train shape: {result.X_num_train.shape}, Val shape: {result.X_num_val.shape}, Test shape: {result.X_num_test.shape}")
    print(f"Categorical cardinalities: {result.cat_cardinalities}")
    print(f"Split dates: {result.split_dates}")
