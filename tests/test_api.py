"""Integration tests for FastAPI backend endpoints."""

from __future__ import annotations

import unittest
from pydantic import ValidationError

from backend.air_quality_client import derive_prominent_pollutants
from backend.main import (
    get_metadata,
    health_check,
    predict_aqi,
    service,
)
from backend.schemas import AQIPredictRequest, CityPredictRequest


class TestFastAPIBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        service.load()

    def test_health_endpoint(self) -> None:
        data = health_check()
        self.assertEqual(data.status, "healthy")
        self.assertTrue(data.model_loaded)

    def test_metadata_endpoint(self) -> None:
        data = get_metadata()
        self.assertIn("states", data)
        self.assertIn("nn_test_metrics", data)

    def test_predict_single_valid(self) -> None:
        req = AQIPredictRequest(
            date="2025-04-30",
            state="Maharashtra",
            area="Amravati",
            number_of_monitoring_stations=2,
            prominent_pollutants="PM10",
        )
        data = predict_aqi(req)
        self.assertGreaterEqual(data.predicted_aqi, 0.0)
        self.assertLessEqual(data.predicted_aqi, 500.0)
        self.assertIn(
            data.aqi_category,
            {"Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"},
        )

    def test_predict_single_invalid_date_and_stations(self) -> None:
        with self.assertRaises(ValidationError):
            AQIPredictRequest(
                date="invalid-date",
                state="Maharashtra",
                area="Amravati",
                number_of_monitoring_stations=0,
                prominent_pollutants="PM10",
            )

    def test_city_request_and_prominent_pollutant_derivation(self) -> None:
        city_req = CityPredictRequest(city="  Mumbai  ")
        self.assertEqual(city_req.city, "Mumbai")

        prominent = derive_prominent_pollutants(
            {
                "PM2.5": 42.5,
                "PM10": 88.0,
                "NO2": 25.1,
                "SO2": 10.2,
                "CO": 410.0,
                "O3": 55.0,
                "NH3": None,
            }
        )
        self.assertEqual(prominent, "PM10,PM2.5")

        # Verify NN prediction using derived prominent pollutants
        pred = predict_aqi(
            AQIPredictRequest(
                date="2026-12-03",
                state="Maharashtra",
                area=city_req.city,
                number_of_monitoring_stations=1,
                prominent_pollutants=prominent,
            )
        )
        self.assertGreaterEqual(pred.predicted_aqi, 0.0)
        self.assertLessEqual(pred.predicted_aqi, 500.0)

    def test_predict_batch_csv(self) -> None:
        csv_content = (
            "date,state,area,number_of_monitoring_stations,prominent_pollutants\n"
            "30-04-2025,Maharashtra,Amravati,2,PM10\n"
            "bad-date,Delhi,Delhi,10,PM2.5\n"
        ).encode("utf-8")
        data = service.predict_batch_csv(csv_content)
        self.assertEqual(data.total_rows, 2)
        self.assertEqual(data.successful_rows, 1)
        self.assertEqual(data.failed_rows, 1)
        self.assertIsNotNone(data.results[0].predicted_aqi)
        self.assertIsNotNone(data.results[1].error)

    def test_predict_batch_rejects_empty_csv(self) -> None:
        with self.assertRaises(ValueError):
            service.predict_batch_csv(b"")


if __name__ == "__main__":
    unittest.main()
