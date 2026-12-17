"""FastAPI application for AQI prediction and dashboard serving."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import (
    AQIPredictRequest,
    AQIPredictResponse,
    BatchPredictionResponse,
    CityPredictRequest,
    CityPredictResponse,
    HealthResponse,
)
from backend.services import PredictionService
from src.data_loader import PROJECT_ROOT

FRONTEND_DIR = PROJECT_ROOT / "frontend"
service = PredictionService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and preprocessing artifacts on startup."""
    try:
        service.load()
    except FileNotFoundError:
        # Allow /health to report model_loaded=False if artifacts are missing
        pass
    yield


app = FastAPI(
    title="AQI Prediction API",
    description="Neural Network AQI prediction service built with PyTorch and FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health and model load status."""
    return HealthResponse(
        status="healthy" if service.is_loaded else "degraded",
        model_loaded=service.is_loaded,
        model_version=service.model_version,
    )


@app.get("/metadata")
def get_metadata() -> dict[str, Any]:
    """Return model metadata, valid locations, pollutant tokens, and metrics."""
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return service.get_metadata()


@app.post("/predict", response_model=AQIPredictResponse)
def predict_aqi(request: AQIPredictRequest) -> AQIPredictResponse:
    """Predict numerical AQI and severity category for a single input."""
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    try:
        return service.predict_single(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc


@app.post("/predict/city", response_model=CityPredictResponse)
async def predict_aqi_by_city(request: CityPredictRequest) -> CityPredictResponse:
    """Fetch live air-quality measurements for a city and predict AQI via Neural Network."""
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    try:
        return await service.predict_by_city(request.city)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="Unable to reach external air-quality API. Please try again or use manual input.",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="City prediction failed.") from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_aqi_batch(file: UploadFile = File(...)) -> BatchPredictionResponse:
    """Predict AQI for all rows in an uploaded CSV file."""
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    content = await file.read()
    try:
        return service.predict_batch_csv(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Batch prediction failed.") from exc


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_dashboard() -> FileResponse:
    """Serve the responsive HTML5 dashboard."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(index_path)
