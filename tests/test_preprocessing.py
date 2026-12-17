"""Tests for data loading and leak-free preprocessing."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.data_loader import clean_raw_data
from src.preprocessing import (
    NUMERIC_FEATURE_NAMES,
    chronological_split,
    engineer_features,
    fit_and_transform_splits,
    transform_for_inference,
)


class TestPreprocessing(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_raw = pd.DataFrame(
            {
                "date": [
                    "01-01-2024",
                    "02-01-2024",
                    "03-01-2024",
                    "04-01-2024",
                    "05-01-2024",
                    "06-01-2024",
                ],
                "state": ["Maharashtra", "Bihar", "Assam", "Maharashtra", "Delhi", "Kerala"],
                "area": ["Amravati", "Purnia", "Nalbari", "Pune", "Delhi", "Kollam"],
                "number_of_monitoring_stations": [2, 1, 1, 3, 37, 1],
                "prominent_pollutants": ["PM10", "CO", "PM10", "PM2.5,PM10", "PM2.5,O3", "PM10"],
                "aqi_value": [78, 56, 39, 110, 280, 65],
                "air_quality_status": [
                    "Satisfactory",
                    "Satisfactory",
                    "Good",
                    "Moderate",
                    "Poor",
                    "Satisfactory",
                ],
                "unit": ["index"] * 6,
                "note": [np.nan] * 6,
            }
        )

    def test_clean_raw_data_drops_leakage_and_empty_columns(self) -> None:
        cleaned = clean_raw_data(self.sample_raw)
        self.assertNotIn("air_quality_status", cleaned.columns)
        self.assertNotIn("note", cleaned.columns)
        self.assertNotIn("unit", cleaned.columns)
        self.assertEqual(len(cleaned), 6)

    def test_chronological_split_preserves_temporal_order(self) -> None:
        cleaned = clean_raw_data(self.sample_raw)
        train_df, val_df, test_df = chronological_split(cleaned, train_frac=0.6, val_frac=0.2)
        self.assertLessEqual(train_df["parsed_date"].max(), val_df["parsed_date"].min())
        self.assertLessEqual(val_df["parsed_date"].max(), test_df["parsed_date"].min())

    def test_fit_transform_and_inference_parity(self) -> None:
        cleaned = clean_raw_data(self.sample_raw)
        train_df, val_df, test_df = chronological_split(cleaned, train_frac=0.6, val_frac=0.2)
        splits = fit_and_transform_splits(train_df, val_df, test_df)

        self.assertEqual(splits.X_num_train.shape[1], len(NUMERIC_FEATURE_NAMES))
        self.assertEqual(splits.X_cat_train.shape[1], 2)

        # Inference on unseen state/area should map to unknown index 0 without crashing
        unseen = pd.DataFrame(
            [
                {
                    "date": "2025-04-30",
                    "state": "UnknownState",
                    "area": "UnknownCity",
                    "number_of_monitoring_stations": 2,
                    "prominent_pollutants": "PM2.5,PM10",
                }
            ]
        )
        X_num_inf, X_cat_inf = transform_for_inference(
            unseen, splits.imputer, splits.scaler, splits.encoder
        )
        self.assertEqual(X_num_inf.shape, (1, len(NUMERIC_FEATURE_NAMES)))
        self.assertEqual(int(X_cat_inf[0, 0]), 0)
        self.assertEqual(int(X_cat_inf[0, 1]), 0)

    def test_engineer_features_pollutant_flags(self) -> None:
        feat = engineer_features(self.sample_raw.iloc[[3]])
        self.assertEqual(float(feat["num_prominent_pollutants"].iloc[0]), 2.0)
        self.assertEqual(float(feat["pollutant_PM2.5"].iloc[0]), 1.0)
        self.assertEqual(float(feat["pollutant_PM10"].iloc[0]), 1.0)
        self.assertEqual(float(feat["pollutant_CO"].iloc[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
