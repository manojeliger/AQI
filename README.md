# AQI Prediction Application

End-to-end Air Quality Index (AQI) prediction web application powered by a PyTorch Neural Network, FastAPI REST backend, and responsive HTML5/CSS3/Vanilla JS dashboard.

## Dataset

- Source: Local Kaggle India AQI dataset (`aqi.csv`, preserved untouched in `data/raw/aqi.csv`)
- Rows: 235,785 daily city/area observations (`2022-04-01` to `2025-04-30`)
- Target: `aqi_value` (3–500, India CPCB AQI standard)
- Verified input features: `date`, `state`, `area`, `number_of_monitoring_stations`, `prominent_pollutants`
- Excluded leakage/empty columns: `air_quality_status`, `unit`, `note`

## Project Structure

```
AQI/
├── data/
│   ├── raw/aqi.csv
│   └── processed/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
│   ├── best_model.pth
│   ├── imputer.joblib
│   ├── scaler.joblib
│   ├── encoder.joblib
│   └── metadata.json
├── backend/
│   ├── main.py
│   ├── schemas.py
│   └── services.py
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
├── requirements.txt
└── README.md
```

## Quick Start

1. **Train the model & generate artifacts** (already completed if `models/` is populated):
   ```bash
   python -m src.train
   ```

2. **Run tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```

3. **Start the FastAPI server & dashboard**:
   ```bash
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000/` in your browser (or `http://127.0.0.1:8000/docs` for Swagger UI).

## Free Public Deployment

This repo includes a `Dockerfile` and `render.yaml` ready for free public hosting (no credit card required):

### Option 1: Hugging Face Spaces (Recommended — 16 GB RAM Free)
1. Create a free account at https://huggingface.co and click **New Space**.
2. Choose **Docker** as the Space SDK (Blank template) and **CPU Basic (Free)**.
3. Push this repository (including `src/`, `backend/`, `frontend/`, `models/`, `requirements.txt`, `Dockerfile`) to the Space's git remote.
4. Your app will build and go live at `https://<your-username>-<space-name>.hf.space`.

### Option 2: Render (Free Web Service)
1. Push this repository to GitHub.
2. On https://render.com, click **New -> Blueprint** (or **Web Service**) and select your repo.
3. Render automatically detects `render.yaml` and `Dockerfile`.

## Disclaimer

Predictions are machine learning estimates based on historical data and are not official government AQI readings.
