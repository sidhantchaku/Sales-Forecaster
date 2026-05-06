from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from app import config
from app.models.modeling import CandidateResult, train_lstm, train_prophet, train_sarima, train_seasonal_naive, train_xgboost
from app.services.data_processing import load_prepared_data, train_validation_split
from app.services.feature_engineering import FEATURE_COLUMNS, feature_row_from_history, future_dates

logger = logging.getLogger(__name__)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())


def _candidate_payload(result: CandidateResult) -> dict:
    return {
        "name": result.name,
        "metrics": result.metrics,
        "model_path": result.model_path,
        "error": result.error,
    }


def _choose_best(candidates: list[CandidateResult]) -> CandidateResult:
    successful = [c for c in candidates if c.metrics and c.model_path]
    if not successful:
        raise RuntimeError("No candidate model trained successfully")
    return min(successful, key=lambda c: (c.metrics.get("rmse", float("inf")), c.metrics.get("mae", float("inf"))))


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(path)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    frame.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def train_all_models(data_path: Path | str = config.DATA_PATH) -> dict:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.FORECAST_DIR.mkdir(parents=True, exist_ok=True)

    df = load_prepared_data(data_path)
    registry: dict = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_path": str(data_path),
        "forecast_horizon": config.FORECAST_HORIZON,
        "frequency": config.WEEKLY_FREQUENCY,
        "selection_strategy": "best_per_state_by_validation_rmse",
        "states": {},
    }
    forecast_rows: list[dict] = []

    for state, group in df.groupby("state", sort=True):
        series = group.sort_values("date").reset_index(drop=True)
        train, val = train_validation_split(series)
        state_dir = config.MODEL_DIR / _safe_name(state)
        logger.info("Training %s with %s train / %s validation rows", state, len(train), len(val))

        candidates = [
            train_sarima(state, train, val, series, state_dir),
            train_prophet(state, train, val, series, state_dir),
            train_xgboost(state, train, val, series, state_dir),
            train_lstm(state, train, val, series, state_dir),
            train_seasonal_naive(state, train, val, series, state_dir),
        ]
        best = _choose_best(candidates)
        future = future_dates(series["date"].max(), config.FORECAST_HORIZON, config.WEEKLY_FREQUENCY)

        registry["states"][state] = {
            "best_model": best.name,
            "last_date": series["date"].max().date().isoformat(),
            "last_sales_history": series["sales"].astype(float).tolist(),
            "models": [_candidate_payload(candidate) for candidate in candidates],
        }
        for date, pred in zip(future, best.forecast):
            forecast_rows.append(
                {
                    "state": state,
                    "date": date.date().isoformat(),
                    "predicted_sales": float(pred),
                    "model": best.name,
                }
            )

    registry["model_counts"] = _model_counts(registry)
    _atomic_write_json(config.REGISTRY_PATH, registry)

    forecasts = pd.DataFrame(forecast_rows)
    _atomic_write_csv(config.FORECAST_DIR / "latest_forecasts.csv", forecasts)
    _save_forecast_plot(forecasts)
    logger.info("Training complete. Registry saved to %s", config.REGISTRY_PATH)
    return registry


def load_registry() -> dict:
    if not config.REGISTRY_PATH.exists():
        raise FileNotFoundError("Model registry not found. Call /train first.")
    with config.REGISTRY_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def registry_summary() -> dict:
    registry = load_registry()
    return {
        "trained_at": registry.get("trained_at"),
        "states_count": len(registry.get("states", {})),
        "forecast_horizon": registry.get("forecast_horizon"),
        "frequency": registry.get("frequency"),
        "selection_strategy": registry.get("selection_strategy"),
        "model_counts": registry.get("model_counts", _model_counts(registry)),
    }


def list_states() -> list[str]:
    return sorted(load_registry().get("states", {}))


def model_comparison() -> dict:
    registry = load_registry()
    return {
        state: {
            "best_model": meta.get("best_model"),
            "models": [
                {
                    "name": item.get("name"),
                    "metrics": item.get("metrics"),
                    "trained": bool(item.get("model_path")),
                    "error": item.get("error"),
                }
                for item in meta.get("models", [])
            ],
        }
        for state, meta in registry.get("states", {}).items()
    }


def _model_counts(registry: dict) -> dict:
    counts: dict[str, int] = {}
    for meta in registry.get("states", {}).values():
        name = meta.get("best_model", "unknown")
        counts[name] = counts.get(name, 0) + 1
    return counts


def _load_model(model_path: str, model_name: str):
    if model_name == "lstm":
        import tensorflow as tf

        return tf.keras.models.load_model(model_path)
    return joblib.load(model_path)


def predict_state(state: str) -> dict:
    registry = load_registry()
    state_map = {name.lower(): name for name in registry["states"]}
    resolved_state = state_map.get(state.lower())
    if not resolved_state:
        raise KeyError(f"Unknown state '{state}'. Available states: {', '.join(sorted(registry['states']))}")

    meta = registry["states"][resolved_state]
    model_name = meta["best_model"]
    model_entry = next(item for item in meta["models"] if item["name"] == model_name)
    model = _load_model(model_entry["model_path"], model_name)
    history = [float(x) for x in meta["last_sales_history"]]
    last_date = pd.Timestamp(meta["last_date"])
    dates = future_dates(last_date, config.FORECAST_HORIZON, registry.get("frequency", config.WEEKLY_FREQUENCY))

    if model_name == "xgboost":
        preds = _predict_regressor(model, resolved_state, history, dates)
    elif model_name == "lstm":
        preds = _predict_lstm(model, model_entry["model_path"], history)
    elif model_name == "prophet":
        future = pd.DataFrame({"ds": dates})
        preds = model.predict(future)["yhat"].astype(float).clip(lower=0).tolist()
    else:
        if hasattr(model, "predict") and model.__class__.__module__.startswith("pmdarima"):
            preds = model.predict(n_periods=config.FORECAST_HORIZON)
        else:
            preds = model.forecast(config.FORECAST_HORIZON)
        preds = [float(max(0.0, x)) for x in preds]

    return {
        "state": resolved_state,
        "model": model_name,
        "forecast": [
            {"state": resolved_state, "date": date.date().isoformat(), "predicted_sales": float(pred)}
            for date, pred in zip(dates, preds)
        ],
    }


def _predict_regressor(model, state: str, history: list[float], dates: pd.DatetimeIndex) -> list[float]:
    preds: list[float] = []
    for date in dates:
        row = feature_row_from_history(state, date, history)
        pred = float(model.predict(row[FEATURE_COLUMNS])[0])
        pred = max(0.0, pred)
        history.append(pred)
        preds.append(pred)
    return preds


def _predict_lstm(model, model_path: str, history: list[float]) -> list[float]:
    import numpy as np

    scaler_bundle = joblib.load(str(Path(model_path).with_name("lstm_scaler.joblib")))
    scaler = scaler_bundle["scaler"]
    sequence_length = scaler_bundle["sequence_length"]
    scaled_history = scaler.transform(pd.DataFrame({"sales": history})).ravel().tolist()
    scaled_preds: list[float] = []
    for _ in range(config.FORECAST_HORIZON):
        x = np.asarray(scaled_history[-sequence_length:]).reshape(1, sequence_length, 1)
        pred = float(model.predict(x, verbose=0)[0, 0])
        scaled_history.append(pred)
        scaled_preds.append(pred)
    preds = scaler.inverse_transform(np.asarray(scaled_preds).reshape(-1, 1)).ravel()
    return [float(max(0.0, x)) for x in preds]


def _save_forecast_plot(forecasts: pd.DataFrame) -> None:
    if forecasts.empty:
        return
    try:
        import matplotlib.pyplot as plt

        top_states = forecasts["state"].drop_duplicates().head(8)
        fig, ax = plt.subplots(figsize=(12, 6))
        for state in top_states:
            g = forecasts[forecasts["state"] == state]
            ax.plot(pd.to_datetime(g["date"]), g["predicted_sales"], marker="o", label=state)
        ax.set_title("Next 8 week sales forecast")
        ax.set_xlabel("Date")
        ax.set_ylabel("Predicted sales")
        ax.legend()
        fig.tight_layout()
        fig.savefig(config.FORECAST_DIR / "forecast_preview.png", dpi=150)
        plt.close(fig)
    except Exception:
        logger.exception("Could not save forecast visualization")
