from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = Path(os.getenv("FORECAST_DATA_PATH", BASE_DIR / "data" / "raw" / "Forecasting Case- Study.xlsx"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "artifacts" / "models"))
FORECAST_DIR = Path(os.getenv("FORECAST_DIR", BASE_DIR / "artifacts" / "forecasts"))

DATE_COLUMN = os.getenv("DATE_COLUMN", "Date")
STATE_COLUMN = os.getenv("STATE_COLUMN", "State")
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "Total")

WEEKLY_FREQUENCY = os.getenv("WEEKLY_FREQUENCY", "W-SUN")
FORECAST_HORIZON = int(os.getenv("FORECAST_HORIZON", "8"))
VALIDATION_FRACTION = float(os.getenv("VALIDATION_FRACTION", "0.2"))
MIN_TRAIN_POINTS = int(os.getenv("MIN_TRAIN_POINTS", "40"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

REGISTRY_PATH = MODEL_DIR / "model_registry.json"
