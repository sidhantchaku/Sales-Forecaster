# State Sales Forecasting System

Production-ready FastAPI service for forecasting the next 8 weeks of sales for each state from the provided Excel workbook.

## Live Web App

Public Vercel deployment: [https://proj-liard.vercel.app](https://proj-liard.vercel.app)

## What It Does

- Loads `data/raw/Forecasting Case- Study.xlsx`
- Parses `State`, `Date`, and `Total`
- Aggregates sales to weekly state-level series
- Fills missing weekly periods by interpolation and forward/back fill
- Builds lag, rolling, calendar, and India holiday features
- Trains SARIMA, Prophet, XGBoost, and LSTM candidates per state
- Evaluates candidates with RMSE, MAE, and MAPE on a chronological validation split
- Selects the best model per state by validation RMSE
- Saves trained models and a JSON registry under `artifacts/models`
- Serves forecasts through FastAPI
- Includes CLI training/prediction scripts, tests, Docker packaging, atomic artifact writes, and model-health endpoints

## Project Structure

```text
app/
  main.py
  routes/
  services/
  models/
  utils/
data/
  raw/
  processed/
artifacts/
  models/
  forecasts/
notebooks/
scripts/
tests/
requirements.txt
Dockerfile
README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you want a lighter local install, TensorFlow, Prophet, pmdarima, and XGBoost can be installed selectively. The training code logs model-specific failures and continues with candidates that are available. A seasonal-naive benchmark is always included as an operational fallback.

## Run the API

```bash
uvicorn app.main:app --reload
```

Open Swagger docs at:

```text
http://127.0.0.1:8000/docs
```

## Train Models

```bash
curl -X POST http://127.0.0.1:8000/train
```

This trains all candidates for every state and saves:

- `artifacts/models/model_registry.json`
- model files under `artifacts/models/<state>/`
- `artifacts/forecasts/latest_forecasts.csv`
- `artifacts/forecasts/forecast_preview.png`

For scheduled retraining, use the CLI:

```bash
python scripts/train.py
```

## Predict

```bash
curl -X POST http://127.0.0.1:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"state\":\"Alabama\"}"
```

Response:

```json
{
  "state": "Alabama",
  "model": "xgboost",
  "forecast": [
    {
      "state": "Alabama",
      "date": "2023-12-10",
      "predicted_sales": 123456.0
    }
  ]
}
```

CLI prediction:

```bash
python scripts/predict.py Alabama
```

## Health

```bash
curl http://127.0.0.1:8000/health
```

Additional operational endpoints:

```bash
curl http://127.0.0.1:8000/states
curl http://127.0.0.1:8000/metrics
```

## Model Comparison

The system compares SARIMA, Prophet, XGBoost, and LSTM independently for each state using the latest 20% of each time series as validation data. Per-state selection is used because state sales levels and patterns can differ materially; a single global model choice would hide those local differences.

Metrics returned by `/train`:

- RMSE
- MAE
- MAPE

## Docker

```bash
docker build -t sales-forecast-api .
docker run -p 8000:8000 sales-forecast-api
```

## Tests And Quality

```bash
pytest -q
ruff check .
```

The tests cover weekly gap filling, leakage-safe feature generation, chronological splitting, and API health behavior.

## Production Notes

- `/train` is guarded by an in-process lock and returns `409` if a training run is already active.
- Model registry and forecast CSV files are written atomically to avoid partially written artifacts.
- `/predict` loads the saved best model per state from the registry.
- `/metrics` exposes validation metrics and best-model selection details for observability.
- Use persistent storage for `artifacts/` in containers so trained models survive restarts.
- For multi-worker deployments, run training as a separate scheduled job or single-worker admin service so two workers do not train into the same artifact directory.

## Notes On Leakage

- Splits are chronological, never random.
- Rolling and lag features use shifted history only.
- Recursive validation forecasts are generated from training history, so future validation targets are not used as model inputs.
