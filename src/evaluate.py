"""Evaluation metrics and Indian CPCB AQI severity classification."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


AQI_CATEGORIES = [
    ("Good", 0.0, 50.0, "#009966", "Minimal health impact."),
    ("Satisfactory", 50.0, 100.0, "#FFDE33", "Minor breathing discomfort to sensitive people."),
    ("Moderate", 100.0, 200.0, "#FFDE33", "Breathing discomfort to people with lung or heart disease."),
    ("Poor", 200.0, 300.0, "#FF9933", "Breathing discomfort to most people on prolonged exposure."),
    ("Very Poor", 300.0, 400.0, "#CC0033", "Respiratory illness on prolonged exposure."),
    ("Severe", 400.0, 500.0, "#7E0023", "Affects healthy people and seriously impacts those with existing diseases."),
]


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute MAE, RMSE, and R² for regression predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


def classify_aqi_cpcb(aqi_value: float) -> dict[str, str]:
    """Classify numerical AQI into Indian CPCB severity category and description."""
    val = float(np.clip(aqi_value, 0.0, 500.0))
    if val <= 50.0:
        name, _, _, color, desc = AQI_CATEGORIES[0]
    elif val <= 100.0:
        name, _, _, color, desc = AQI_CATEGORIES[1]
    elif val <= 200.0:
        name, _, _, color, desc = AQI_CATEGORIES[2]
    elif val <= 300.0:
        name, _, _, color, desc = AQI_CATEGORIES[3]
    elif val <= 400.0:
        name, _, _, color, desc = AQI_CATEGORIES[4]
    else:
        name, _, _, color, desc = AQI_CATEGORIES[5]

    return {
        "category": name,
        "color": color,
        "description": desc,
    }
