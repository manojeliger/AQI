"""Inference module for loading serialized artifacts and predicting AQI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from src.data_loader import PROJECT_ROOT
from src.evaluate import classify_aqi_cpcb
from src.model import AQINeuralNet
from src.preprocessing import transform_for_inference

MODELS_DIR = PROJECT_ROOT / "models"


class AQIPredictor:
    """Encapsulates loaded preprocessing artifacts and PyTorch model for inference."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
        metadata_path = self.models_dir / "metadata.json"
        weights_path = self.models_dir / "best_model.pth"
        imputer_path = self.models_dir / "imputer.joblib"
        scaler_path = self.models_dir / "scaler.joblib"
        encoder_path = self.models_dir / "encoder.joblib"

        for path in (metadata_path, weights_path, imputer_path, scaler_path, encoder_path):
            if not path.exists():
                raise FileNotFoundError(f"Required model artifact missing: {path}")

        self.metadata: dict[str, Any] = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )
        self.imputer = joblib.load(imputer_path)
        self.scaler = joblib.load(scaler_path)
        self.encoder = joblib.load(encoder_path)

        self.device = torch.device("cpu")
        self.model = AQINeuralNet(
            num_features=int(self.metadata["num_features"]),
            cat_cardinalities=list(self.metadata["cat_cardinalities"]),
            emb_dims=list(self.metadata["emb_dims"]),
            hidden_dims=list(self.metadata["hidden_dims"]),
            dropout=float(self.metadata["dropout"]),
        ).to(self.device)
        state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict_dataframe(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Predict AQI and severity category for a dataframe of input records."""
        X_num, X_cat = transform_for_inference(
            df, self.imputer, self.scaler, self.encoder
        )
        with torch.no_grad():
            x_num_t = torch.from_numpy(X_num).to(self.device)
            x_cat_t = torch.from_numpy(X_cat).to(self.device)
            raw_preds = self.model(x_num_t, x_cat_t).cpu().numpy()

        clipped_preds = np.clip(raw_preds, 0.0, 500.0)
        results: list[dict[str, Any]] = []
        for pred_val in clipped_preds:
            rounded = round(float(pred_val), 2)
            severity = classify_aqi_cpcb(rounded)
            results.append(
                {
                    "predicted_aqi": rounded,
                    "aqi_category": severity["category"],
                    "category_color": severity["color"],
                    "health_implication": severity["description"],
                    "model_version": self.metadata["model_version"],
                }
            )
        return results

    def predict_one(self, record: dict[str, Any]) -> dict[str, Any]:
        """Predict AQI for a single input dictionary."""
        df = pd.DataFrame([record])
        return self.predict_dataframe(df)[0]
