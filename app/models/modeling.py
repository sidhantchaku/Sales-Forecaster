from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app import config
from app.services.feature_engineering import FEATURE_COLUMNS, feature_row_from_history, future_dates, make_supervised_features
from app.utils.metrics import all_metrics

logger = logging.getLogger(__name__)


@dataclass
class CandidateResult:
    name: str
    metrics: dict
    model_path: str | None
    forecast: list[float]
    error: str | None = None


@dataclass
class SeasonalNaiveModel:
    history: list[float]
    season_length: int = 52

    def forecast(self, horizon: int) -> list[float]:
        if not self.history:
            return [0.0] * horizon
        preds: list[float] = []
        for i in range(horizon):
            if len(self.history) >= self.season_length:
                value = self.history[-self.season_length + (i % min(self.season_length, len(self.history)))]
            else:
                value = self.history[-1]
            preds.append(float(max(0.0, value)))
        return preds


def _clip_forecast(values) -> list[float]:
    return [float(max(0.0, x)) for x in np.asarray(values, dtype=float)]


def _save_joblib(obj, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return str(path)


def train_sarima(state: str, train: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame, model_dir: Path) -> CandidateResult:
    try:
        y_train = train["sales"].astype(float).to_numpy()
        y_val = val["sales"].astype(float).to_numpy()
        try:
            from pmdarima import auto_arima

            val_model = auto_arima(
                y_train,
                seasonal=True,
                m=52,
                suppress_warnings=True,
                error_action="ignore",
                stepwise=True,
                max_p=3,
                max_q=3,
                max_P=1,
                max_Q=1,
            )
            val_pred = _clip_forecast(val_model.predict(n_periods=len(y_val)))
            final_model = auto_arima(
                full["sales"].astype(float).to_numpy(),
                seasonal=True,
                m=52,
                suppress_warnings=True,
                error_action="ignore",
                stepwise=True,
                max_p=3,
                max_q=3,
                max_P=1,
                max_Q=1,
            )
        except Exception:
            from statsmodels.tsa.statespace.sarimax import SARIMAX

            val_model = SARIMAX(
                y_train,
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, 52),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            val_pred = _clip_forecast(val_model.forecast(len(y_val)))
            final_model = SARIMAX(
                full["sales"].astype(float).to_numpy(),
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, 52),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)

        path = _save_joblib(final_model, model_dir / "sarima.joblib")
        future_pred = _clip_forecast(final_model.predict(n_periods=config.FORECAST_HORIZON) if hasattr(final_model, "predict") and final_model.__class__.__module__.startswith("pmdarima") else final_model.forecast(config.FORECAST_HORIZON))
        return CandidateResult("sarima", all_metrics(y_val, val_pred), path, future_pred)
    except Exception as exc:
        logger.exception("SARIMA failed for %s", state)
        return CandidateResult("sarima", {}, None, [], str(exc))


def train_seasonal_naive(state: str, train: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame, model_dir: Path) -> CandidateResult:
    """Robust fallback benchmark used when optional modeling backends fail."""
    try:
        model = SeasonalNaiveModel(history=train["sales"].astype(float).tolist())
        val_pred = model.forecast(len(val))
        final_model = SeasonalNaiveModel(history=full["sales"].astype(float).tolist())
        path = _save_joblib(final_model, model_dir / "seasonal_naive.joblib")
        future_pred = final_model.forecast(config.FORECAST_HORIZON)
        return CandidateResult("seasonal_naive", all_metrics(val["sales"], val_pred), path, future_pred)
    except Exception as exc:
        logger.exception("Seasonal naive failed for %s", state)
        return CandidateResult("seasonal_naive", {}, None, [], str(exc))


def train_prophet(state: str, train: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame, model_dir: Path) -> CandidateResult:
    try:
        from prophet import Prophet

        def fit_prophet(data: pd.DataFrame):
            model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
            try:
                model.add_country_holidays(country_name="IN")
            except Exception:
                pass
            model.fit(data.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]])
            return model

        val_model = fit_prophet(train)
        val_future = val[["date"]].rename(columns={"date": "ds"})
        val_pred = _clip_forecast(val_model.predict(val_future)["yhat"])
        final_model = fit_prophet(full)
        path = _save_joblib(final_model, model_dir / "prophet.joblib")
        fd = pd.DataFrame({"ds": future_dates(full["date"].max(), config.FORECAST_HORIZON, config.WEEKLY_FREQUENCY)})
        future_pred = _clip_forecast(final_model.predict(fd)["yhat"])
        return CandidateResult("prophet", all_metrics(val["sales"], val_pred), path, future_pred)
    except Exception as exc:
        logger.exception("Prophet failed for %s", state)
        return CandidateResult("prophet", {}, None, [], str(exc))


def _make_regressor():
    try:
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=400,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=config.RANDOM_STATE,
        )
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor

        logger.warning("xgboost is unavailable; using HistGradientBoostingRegressor fallback")
        return HistGradientBoostingRegressor(random_state=config.RANDOM_STATE, max_iter=300, learning_rate=0.04)


def _recursive_regression_forecast(model, state: str, start_date: pd.Timestamp, history: list[float], horizon: int) -> list[float]:
    preds: list[float] = []
    for date in future_dates(start_date, horizon, config.WEEKLY_FREQUENCY):
        row = feature_row_from_history(state, date, history)
        pred = float(model.predict(row[FEATURE_COLUMNS])[0])
        pred = max(0.0, pred)
        preds.append(pred)
        history.append(pred)
    return preds


def train_xgboost(state: str, train: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame, model_dir: Path) -> CandidateResult:
    try:
        train_features = make_supervised_features(train)
        if train_features.empty:
            raise ValueError("Not enough history for supervised features")
        model = _make_regressor()
        model.fit(train_features[FEATURE_COLUMNS], train_features["sales"])
        val_pred = _recursive_regression_forecast(
            model,
            state,
            train["date"].max(),
            train["sales"].astype(float).tolist(),
            len(val),
        )

        final_features = make_supervised_features(full)
        final_model = _make_regressor()
        final_model.fit(final_features[FEATURE_COLUMNS], final_features["sales"])
        path = _save_joblib(final_model, model_dir / "xgboost.joblib")
        future_pred = _recursive_regression_forecast(
            final_model,
            state,
            full["date"].max(),
            full["sales"].astype(float).tolist(),
            config.FORECAST_HORIZON,
        )
        return CandidateResult("xgboost", all_metrics(val["sales"], val_pred), path, future_pred)
    except Exception as exc:
        logger.exception("XGBoost failed for %s", state)
        return CandidateResult("xgboost", {}, None, [], str(exc))


def train_lstm(state: str, train: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame, model_dir: Path) -> CandidateResult:
    try:
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler

        sequence_length = min(12, max(4, len(train) // 8))

        def build_sequences(values):
            x, y = [], []
            for i in range(sequence_length, len(values)):
                x.append(values[i - sequence_length : i])
                y.append(values[i])
            return np.asarray(x).reshape(-1, sequence_length, 1), np.asarray(y)

        scaler = MinMaxScaler()
        train_scaled = scaler.fit_transform(train[["sales"]].astype(float)).ravel()
        x_train, y_train = build_sequences(train_scaled)
        if len(x_train) == 0:
            raise ValueError("Not enough history for LSTM sequences")

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(sequence_length, 1)),
                tf.keras.layers.LSTM(32),
                tf.keras.layers.Dense(16, activation="relu"),
                tf.keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        model.fit(x_train, y_train, epochs=30, batch_size=16, verbose=0)

        history_scaled = train_scaled.tolist()
        val_scaled_preds = []
        for _ in range(len(val)):
            x = np.asarray(history_scaled[-sequence_length:]).reshape(1, sequence_length, 1)
            pred = float(model.predict(x, verbose=0)[0, 0])
            val_scaled_preds.append(pred)
            history_scaled.append(pred)
        val_pred = _clip_forecast(scaler.inverse_transform(np.asarray(val_scaled_preds).reshape(-1, 1)).ravel())

        full_scaler = MinMaxScaler()
        full_scaled = full_scaler.fit_transform(full[["sales"]].astype(float)).ravel()
        x_full, y_full = build_sequences(full_scaled)
        final_model = tf.keras.models.clone_model(model)
        final_model.compile(optimizer="adam", loss="mse")
        final_model.fit(x_full, y_full, epochs=30, batch_size=16, verbose=0)

        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "lstm.keras"
        scaler_path = model_dir / "lstm_scaler.joblib"
        final_model.save(model_path)
        joblib.dump({"scaler": full_scaler, "sequence_length": sequence_length}, scaler_path)

        history_scaled = full_scaled.tolist()
        future_scaled = []
        for _ in range(config.FORECAST_HORIZON):
            x = np.asarray(history_scaled[-sequence_length:]).reshape(1, sequence_length, 1)
            pred = float(final_model.predict(x, verbose=0)[0, 0])
            future_scaled.append(pred)
            history_scaled.append(pred)
        future_pred = _clip_forecast(full_scaler.inverse_transform(np.asarray(future_scaled).reshape(-1, 1)).ravel())

        return CandidateResult("lstm", all_metrics(val["sales"], val_pred), str(model_path), future_pred)
    except Exception as exc:
        logger.exception("LSTM failed for %s", state)
        return CandidateResult("lstm", {}, None, [], str(exc))
