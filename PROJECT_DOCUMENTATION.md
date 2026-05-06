# State Sales Forecasting Platform Documentation

## 1. Project Overview

The State Sales Forecasting Platform is a production-style forecasting system built to predict the next 8 weeks of sales for each state using historical sales data from the provided Excel dataset.

The project is designed as a backend forecasting service, not just a notebook experiment. It includes data preprocessing, feature engineering, model training, model comparison, automatic best-model selection, saved model artifacts, REST API endpoints, tests, Docker support, and a frontend dashboard for demonstration.

## 2. Problem Statement

The objective is to forecast the next 8 weeks of sales for every state using historical data.

The solution must:

- Handle missing dates and missing values.
- Capture seasonality and trend.
- Train and compare multiple forecasting algorithms.
- Automatically select the best performing model.
- Serve predictions through a REST API.
- Be structured like a real backend service.

## 3. Dataset

The dataset is stored in:

```text
data/raw/Forecasting Case- Study.xlsx
```

The application reads the following key columns:

- `State`: State name.
- `Date`: Sales date.
- `Total`: Sales value.

The system converts the raw data into weekly state-level time series before training models.

## 4. Project Structure

```text
app/
  main.py
  config.py
  routes/
    forecast.py
  services/
    data_processing.py
    feature_engineering.py
    training_service.py
  models/
    modeling.py
    schemas.py
  static/
    index.html
    styles.css
    app.js
  utils/
    logging.py
    metrics.py

artifacts/
  models/
    model_registry.json
    <state>/
      trained model files
  forecasts/
    latest_forecasts.csv
    forecast_preview.png

data/
  raw/
    Forecasting Case- Study.xlsx
  processed/

scripts/
  train.py
  predict.py

tests/
  test files

README.md
requirements.txt
Dockerfile
pyproject.toml
```

## 5. Technology Stack

The project uses:

- Python for backend and machine learning.
- FastAPI for REST API development.
- Pandas and NumPy for data processing.
- Statsmodels / pmdarima for SARIMA.
- Prophet for business time-series forecasting.
- XGBoost for feature-based forecasting.
- TensorFlow/Keras for LSTM.
- Scikit-learn for metrics and supporting ML utilities.
- Joblib for model serialization.
- HTML, CSS, and JavaScript for the frontend dashboard.
- Pytest for testing.
- Docker for containerized deployment.

## 6. Data Processing Workflow

The data processing layer performs the following steps:

1. Loads the Excel workbook.
2. Extracts the state, date, and sales columns.
3. Converts dates into proper datetime values.
4. Aggregates data into weekly state-level sales.
5. Creates a complete weekly date range for each state.
6. Handles missing dates by reindexing the time series.
7. Handles missing sales values using interpolation and forward/backward filling.
8. Produces a clean dataset ready for forecasting.

This ensures every state has a consistent time-series structure before training.

## 7. Feature Engineering

Feature engineering is a critical part of the project, especially for the XGBoost model.

The system creates:

- Lag features:
  - `t-1`
  - `t-7`
  - `t-30`
- Rolling statistics:
  - Rolling mean
  - Rolling standard deviation
- Calendar features:
  - Day of week
  - Month
- Holiday feature:
  - Holiday flag

The feature generation logic avoids leakage by using shifted historical values only. This means future validation targets are not accidentally used as model inputs.

## 8. Train and Validation Split

The project uses a chronological time-series split.

Older records are used for training, and the most recent records are used for validation.

This is important because time-series data should not be randomly split. A random split would allow future information to leak into training and produce unrealistic evaluation scores.

## 9. Models Implemented

The system trains and compares the following mandatory models:

### SARIMA

SARIMA is used to capture trend and seasonality in the sales time series.

### Prophet

Prophet is used as a business-friendly forecasting model that handles trend and seasonal components.

### XGBoost

XGBoost is trained using engineered lag, rolling, calendar, and holiday features.

### LSTM

LSTM is used as a deep learning sequence model to capture nonlinear temporal patterns.

### Seasonal Naive Fallback

The project also includes a seasonal naive fallback model. This is useful from a production perspective because if advanced models fail for a specific state, the system can still produce a forecast.

## 10. Model Evaluation

Each model is evaluated on the validation period using:

- RMSE: Root Mean Squared Error.
- MAE: Mean Absolute Error.
- MAPE: Mean Absolute Percentage Error.

The best model is selected independently for each state based on the lowest validation RMSE.

This per-state selection is important because sales behavior can vary from state to state. One state may perform best with XGBoost, while another may perform better with SARIMA or LSTM.

## 11. Model Registry and Artifacts

After training, the system saves model outputs under:

```text
artifacts/models/
```

The main registry file is:

```text
artifacts/models/model_registry.json
```

This registry stores:

- Training timestamp.
- Forecast horizon.
- Frequency.
- Best model per state.
- Validation metrics.
- Model paths.
- Last historical sales values.
- Model count summary.

Forecast outputs are saved under:

```text
artifacts/forecasts/
```

Important forecast files include:

```text
artifacts/forecasts/latest_forecasts.csv
artifacts/forecasts/forecast_preview.png
```

## 12. REST API

The backend exposes a FastAPI service.

### Root Dashboard

```text
GET /
```

Serves the frontend dashboard.

### API Info

```text
GET /api
```

Returns basic service information.

### Health Check

```text
GET /health
```

Returns API status and model registry information.

### Train Models

```text
POST /train
```

Starts the full training process for all states.

This endpoint:

1. Loads the dataset.
2. Prepares weekly time series.
3. Trains SARIMA, Prophet, XGBoost, and LSTM candidates.
4. Evaluates models.
5. Selects the best model for each state.
6. Saves artifacts and registry.

### Predict

```text
POST /predict
```

Request example:

```json
{
  "state": "Alabama"
}
```

Response example:

```json
{
  "state": "Alabama",
  "model": "xgboost",
  "forecast": [
    {
      "state": "Alabama",
      "date": "2023-12-10",
      "predicted_sales": 394875072.0
    }
  ]
}
```

### States

```text
GET /states
```

Returns the list of trained states.

### Metrics

```text
GET /metrics
```

Returns model comparison results, selected models, and validation metrics.

### Data Summary

```text
GET /data-summary
```

Returns dataset-level summary such as row count, state count, date range, and frequency.

### Training Status

```text
GET /training-status
```

Returns whether the model registry exists and how many state artifacts are available.

## 13. Frontend Dashboard

The frontend dashboard is served from:

```text
app/static/
```

It includes:

- `index.html`
- `styles.css`
- `app.js`

The dashboard helps explain the project visually.

Main frontend sections:

- Project overview.
- API and dataset status cards.
- State forecast control panel.
- Forecast chart.
- Raw REST API response preview.
- Training pipeline explanation.
- Feature engineering explanation.
- Model comparison table.

### Forecast Button

The `Forecast` button sends a request to:

```text
POST /predict
```

It uses the selected state from the dropdown and displays:

- The selected best model.
- The next 8 weekly predictions.
- A chart of the forecast.
- The raw JSON API response.

### Train Button

The `Train` button sends a request to:

```text
POST /train
```

It starts the full model training process and refreshes the dashboard after completion.

### Refresh Button

The `R` button refreshes the dashboard status by calling backend status endpoints such as:

```text
GET /health
GET /data-summary
GET /training-status
GET /metrics
```

### Swagger Link

The `Swagger` link opens:

```text
http://127.0.0.1:8000/docs
```

This allows direct testing of the API endpoints.

## 14. How to Run the Project

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API and frontend:

```bash
uvicorn app.main:app --reload
```

Open the frontend:

```text
http://127.0.0.1:8000/
```

Open Swagger API docs:

```text
http://127.0.0.1:8000/docs
```

## 15. CLI Usage

Train models from the command line:

```bash
python scripts/train.py
```

Generate predictions from the command line:

```bash
python scripts/predict.py Alabama
```

## 16. Testing

Run tests with:

```bash
pytest -q
```

The tests cover important behavior such as:

- Weekly gap filling.
- Leakage-safe feature generation.
- Chronological train-validation splitting.
- API health behavior.

## 17. Docker Support

Build the Docker image:

```bash
docker build -t sales-forecast-api .
```

Run the container:

```bash
docker run -p 8000:8000 sales-forecast-api
```

Then open:

```text
http://127.0.0.1:8000/
```

## 18. Production-Oriented Design Decisions

This project includes several production-style design choices:

- FastAPI service layer instead of notebook-only code.
- Separate route, service, model, utility, and static frontend layers.
- Saved model artifacts for reuse.
- Model registry for tracking selected models and metrics.
- API health endpoint.
- Model metrics endpoint.
- Training status endpoint.
- Atomic artifact writes to avoid incomplete files.
- In-process training lock to prevent overlapping training runs.
- Dockerfile for deployment.
- Tests for core data and API behavior.

## 19. End-to-End Flow

The complete flow is:

1. User opens the frontend dashboard.
2. Dashboard checks API, dataset, and model registry status.
3. User selects a state.
4. User clicks `Forecast`.
5. Frontend sends `POST /predict`.
6. Backend loads the selected state's best saved model.
7. Backend generates the next 8 weeks of predictions.
8. Backend returns JSON response.
9. Frontend renders the forecast chart and raw API output.

## 20. Conclusion

This project demonstrates a complete forecasting system for state-level sales prediction.

It satisfies the required problem statement by:

- Handling missing dates and values.
- Capturing seasonality and trend.
- Implementing SARIMA, Prophet, XGBoost, and LSTM.
- Creating required lag, rolling, calendar, and holiday features.
- Using time-series validation without leakage.
- Automatically selecting the best model.
- Serving predictions through a REST API.
- Providing a frontend dashboard for explanation and demonstration.

The final result is a production-style forecasting service that can be trained, evaluated, monitored, and used through both API and frontend interfaces.
