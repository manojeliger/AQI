"""Pydantic schemas for the AQI Prediction FastAPI backend."""

from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel, Field, field_validator


def _validate_date_str(value: str) -> str:
    cleaned = value.strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            datetime.strptime(cleaned, fmt)
            return cleaned
        except ValueError:
            continue
    raise ValueError("Date must be in YYYY-MM-DD or DD-MM-YYYY format.")


class AQIPredictRequest(BaseModel):
    """Input schema matching verified training features."""

    date: str = Field(..., description="Observation date (YYYY-MM-DD or DD-MM-YYYY)")
    state: str = Field(..., min_length=1, max_length=100, description="Indian state name")
    area: str = Field(..., min_length=1, max_length=120, description="City or monitoring area")
    number_of_monitoring_stations: int = Field(
        ..., ge=1, le=200, description="Number of active monitoring stations (1-200)"
    )
    prominent_pollutants: str = Field(
        ...,
        min_length=1,
        max_length=120,
        description="Comma-separated prominent pollutants (e.g. PM2.5,PM10)",
    )

    @field_validator("date")
    @classmethod
    def check_date(cls, v: str) -> str:
        return _validate_date_str(v)

    @field_validator("state", "area", "prominent_pollutants")
    @classmethod
    def check_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace.")
        return cleaned


class AQIPredictResponse(BaseModel):
    """Output schema for single AQI prediction."""

    predicted_aqi: float
    aqi_category: str
    category_color: str
    health_implication: str
    model_version: str


class CityPredictRequest(BaseModel):
    """Input schema for city-only live AQI prediction."""

    city: str = Field(..., min_length=1, max_length=120, description="City name (e.g. Mumbai, Delhi)")

    @field_validator("city")
    @classmethod
    def check_city(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("City name must not be empty.")
        return cleaned


class CityPredictResponse(BaseModel):
    """Output schema for city-only live AQI prediction."""

    city: str
    state: str
    country: str
    latitude: float
    longitude: float
    date: str
    pollutants: dict[str, float | None]
    prominent_pollutants: str
    predicted_aqi: float
    aqi_category: str
    category_color: str
    health_implication: str
    model_version: str


class BatchPredictionRow(BaseModel):
    """Row-level result or validation error for batch CSV prediction."""

    row_index: int
    date: str
    state: str
    area: str
    number_of_monitoring_stations: int | str | None = None
    prominent_pollutants: str
    predicted_aqi: float | None = None
    aqi_category: str | None = None
    category_color: str | None = None
    error: str | None = None


class BatchPredictionResponse(BaseModel):
    """Output schema for CSV batch prediction."""

    total_rows: int
    successful_rows: int
    failed_rows: int
    model_version: str
    results: list[BatchPredictionRow]


class HealthResponse(BaseModel):
    """Output schema for /health endpoint."""

    status: str
    model_loaded: bool
    model_version: str | None = None
