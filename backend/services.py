"""Backend service layer wrapping AQIPredictor for single and batch inference."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from backend.air_quality_client import fetch_city_pollutants
from backend.schemas import (
    AQIPredictRequest,
    AQIPredictResponse,
    BatchPredictionResponse,
    BatchPredictionRow,
    CityPredictResponse,
)
from src.predict import AQIPredictor

REQUIRED_CSV_COLUMNS = (
    "date",
    "state",
    "area",
    "number_of_monitoring_stations",
    "prominent_pollutants",
)


class PredictionService:
    """Manages model lifecycle and handles prediction requests."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self._models_dir = models_dir
        self._predictor: AQIPredictor | None = None

    def load(self) -> None:
        """Load trained model and preprocessing artifacts into memory."""
        self._predictor = AQIPredictor(self._models_dir)

    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    @property
    def model_version(self) -> str | None:
        if self._predictor is None:
            return None
        return str(self._predictor.metadata.get("model_version"))

    def get_metadata(self) -> dict[str, Any]:
        """Return safe public metadata for frontend configuration and model info."""
        if self._predictor is None:
            raise RuntimeError("Model artifacts are not loaded.")
        meta = self._predictor.metadata
        return {
            "model_version": meta["model_version"],
            "framework": meta["framework"],
            "architecture": meta["architecture"],
            "numeric_features": meta["numeric_features"],
            "categorical_features": meta["categorical_features"],
            "pollutant_tokens": meta["pollutant_tokens"],
            "states": meta["states"],
            "state_to_areas": meta["state_to_areas"],
            "split_dates": meta["split_dates"],
            "baseline_metrics": meta["baseline_metrics"],
            "nn_val_metrics": meta["nn_val_metrics"],
            "nn_test_metrics": meta["nn_test_metrics"],
            "aqi_standard": meta["aqi_standard"],
        }

    def predict_single(self, payload: AQIPredictRequest) -> AQIPredictResponse:
        """Run inference for a single validated request."""
        if self._predictor is None:
            raise RuntimeError("Model artifacts are not loaded.")
        result = self._predictor.predict_one(payload.model_dump())
        return AQIPredictResponse(**result)

    async def predict_by_city(self, city: str) -> CityPredictResponse:
        """Fetch live pollutant measurements for a city and run Neural Network inference."""
        if self._predictor is None:
            raise RuntimeError("Model artifacts are not loaded.")

        live_data = await fetch_city_pollutants(city)
        nn_input = {
            "date": live_data["date"],
            "state": live_data["state"],
            "area": live_data["city"],
            "number_of_monitoring_stations": 1,
            "prominent_pollutants": live_data["prominent_pollutants"],
        }
        pred = self._predictor.predict_one(nn_input)
        return CityPredictResponse(
            city=live_data["city"],
            state=live_data["state"],
            country=live_data["country"],
            latitude=live_data["latitude"],
            longitude=live_data["longitude"],
            date=live_data["date"],
            pollutants=live_data["pollutants"],
            prominent_pollutants=live_data["prominent_pollutants"],
            **pred,
        )

    def predict_batch_csv(self, file_bytes: bytes, max_rows: int = 10000) -> BatchPredictionResponse:
        """Parse an uploaded CSV, validate each row, and return predictions + errors."""
        if self._predictor is None:
            raise RuntimeError("Model artifacts are not loaded.")

        if not file_bytes:
            raise ValueError("Uploaded CSV file is empty.")

        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except Exception as exc:
            raise ValueError(f"Could not parse CSV file: {exc}") from exc

        if df.empty:
            raise ValueError("Uploaded CSV contains no data rows.")

        if len(df) > max_rows:
            raise ValueError(f"CSV exceeds maximum allowed rows ({max_rows}).")

        df.columns = [str(c).strip() for c in df.columns]
        missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"CSV is missing required columns: {', '.join(missing_cols)}"
            )

        valid_records: list[dict[str, Any]] = []
        valid_indices: list[int] = []
        row_outputs: dict[int, BatchPredictionRow] = {}

        for idx, row in df.iterrows():
            row_num = int(idx) + 1
            raw_date = "" if pd.isna(row["date"]) else str(row["date"]).strip()
            raw_state = "" if pd.isna(row["state"]) else str(row["state"]).strip()
            raw_area = "" if pd.isna(row["area"]) else str(row["area"]).strip()
            raw_stations = row["number_of_monitoring_stations"]
            raw_pollutants = (
                "" if pd.isna(row["prominent_pollutants"]) else str(row["prominent_pollutants"]).strip()
            )

            try:
                stations_val = (
                    None if pd.isna(raw_stations) else int(float(raw_stations))
                )
                validated = AQIPredictRequest(
                    date=raw_date,
                    state=raw_state,
                    area=raw_area,
                    number_of_monitoring_stations=stations_val,  # type: ignore[arg-type]
                    prominent_pollutants=raw_pollutants,
                )
                valid_records.append(validated.model_dump())
                valid_indices.append(row_num)
            except (ValidationError, ValueError, TypeError) as exc:
                err_msg = str(exc).splitlines()[0]
                row_outputs[row_num] = BatchPredictionRow(
                    row_index=row_num,
                    date=raw_date,
                    state=raw_state,
                    area=raw_area,
                    number_of_monitoring_stations=(
                        None if pd.isna(raw_stations) else str(raw_stations)
                    ),
                    prominent_pollutants=raw_pollutants,
                    error=err_msg,
                )

        if valid_records:
            preds = self._predictor.predict_dataframe(pd.DataFrame(valid_records))
            for row_num, rec, pred in zip(valid_indices, valid_records, preds):
                row_outputs[row_num] = BatchPredictionRow(
                    row_index=row_num,
                    date=rec["date"],
                    state=rec["state"],
                    area=rec["area"],
                    number_of_monitoring_stations=rec["number_of_monitoring_stations"],
                    prominent_pollutants=rec["prominent_pollutants"],
                    predicted_aqi=pred["predicted_aqi"],
                    aqi_category=pred["aqi_category"],
                    category_color=pred["category_color"],
                )

        ordered_results = [row_outputs[i] for i in sorted(row_outputs.keys())]
        return BatchPredictionResponse(
            total_rows=len(df),
            successful_rows=len(valid_records),
            failed_rows=len(df) - len(valid_records),
            model_version=str(self.model_version),
            results=ordered_results,
        )
