"""Tests for PyTorch model architecture, AQI classification, and artifact inference."""

from __future__ import annotations

import unittest
import torch

from src.evaluate import classify_aqi_cpcb
from src.model import AQINeuralNet
from src.predict import AQIPredictor, MODELS_DIR


class TestModelAndInference(unittest.TestCase):
    def test_model_forward_shape(self) -> None:
        model = AQINeuralNet(
            num_features=19,
            cat_cardinalities=[10, 20],
            emb_dims=[4, 8],
            hidden_dims=[32, 16],
            dropout=0.1,
        )
        model.eval()
        x_num = torch.randn(4, 19)
        x_cat = torch.zeros(4, 2, dtype=torch.long)
        out = model(x_num, x_cat)
        self.assertEqual(out.shape, (4,))

    def test_cpcb_classification_boundaries(self) -> None:
        self.assertEqual(classify_aqi_cpcb(35.0)["category"], "Good")
        self.assertEqual(classify_aqi_cpcb(75.0)["category"], "Satisfactory")
        self.assertEqual(classify_aqi_cpcb(150.0)["category"], "Moderate")
        self.assertEqual(classify_aqi_cpcb(250.0)["category"], "Poor")
        self.assertEqual(classify_aqi_cpcb(350.0)["category"], "Very Poor")
        self.assertEqual(classify_aqi_cpcb(450.0)["category"], "Severe")

    def test_saved_predictor_inference(self) -> None:
        if not (MODELS_DIR / "best_model.pth").exists():
            self.skipTest("Trained model artifacts not yet generated.")
        predictor = AQIPredictor()
        result = predictor.predict_one(
            {
                "date": "2025-04-30",
                "state": "Maharashtra",
                "area": "Amravati",
                "number_of_monitoring_stations": 2,
                "prominent_pollutants": "PM10",
            }
        )
        self.assertIn("predicted_aqi", result)
        self.assertGreaterEqual(result["predicted_aqi"], 0.0)
        self.assertLessEqual(result["predicted_aqi"], 500.0)
        self.assertIn(
            result["aqi_category"],
            {"Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"},
        )


if __name__ == "__main__":
    unittest.main()
