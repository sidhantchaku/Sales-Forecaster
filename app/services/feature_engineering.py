from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_30",
    "rolling_std_7",
    "rolling_std_14",
    "rolling_std_30",
    "day_of_week",
    "week_number",
    "month",
    "quarter",
    "is_holiday",
]


def _india_holiday_dates(start: pd.Timestamp, end: pd.Timestamp) -> set[pd.Timestamp]:
    try:
        import holidays

        years = range(start.year, end.year + 1)
        return {pd.Timestamp(day) for day in holidays.country_holidays("IN", years=years)}
    except Exception:
        return set()


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["day_of_week"] = out["date"].dt.dayofweek
    out["week_number"] = out["date"].dt.isocalendar().week.astype(int)
    out["month"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter
    holiday_dates = _india_holiday_dates(out["date"].min(), out["date"].max())
    out["is_holiday"] = out["date"].dt.normalize().isin(holiday_dates).astype(int)
    return out


def make_supervised_features(df: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for state, group in df.groupby("state", sort=True):
        g = group.sort_values("date").copy()
        for lag in (1, 7, 30):
            g[f"lag_{lag}"] = g["sales"].shift(lag)
        for window in (7, 14, 30):
            shifted = g["sales"].shift(1)
            g[f"rolling_mean_{window}"] = shifted.rolling(window, min_periods=1).mean()
            g[f"rolling_std_{window}"] = shifted.rolling(window, min_periods=2).std()
        frames.append(g)

    out = pd.concat(frames, ignore_index=True)
    out = add_time_features(out)
    return out.dropna(subset=["lag_1"]).fillna(0.0)


def feature_row_from_history(state: str, date: pd.Timestamp, history: Sequence[float]) -> pd.DataFrame:
    hist = pd.Series(list(history), dtype=float)

    def lag(periods: int) -> float:
        return float(hist.iloc[-periods]) if len(hist) >= periods else float(hist.iloc[-1])

    def rolling_mean(window: int) -> float:
        return float(hist.tail(window).mean())

    def rolling_std(window: int) -> float:
        value = hist.tail(window).std()
        return 0.0 if np.isnan(value) else float(value)

    row = pd.DataFrame(
        {
            "state": [state],
            "date": [pd.Timestamp(date)],
            "lag_1": [lag(1)],
            "lag_7": [lag(7)],
            "lag_30": [lag(30)],
            "rolling_mean_7": [rolling_mean(7)],
            "rolling_mean_14": [rolling_mean(14)],
            "rolling_mean_30": [rolling_mean(30)],
            "rolling_std_7": [rolling_std(7)],
            "rolling_std_14": [rolling_std(14)],
            "rolling_std_30": [rolling_std(30)],
        }
    )
    return add_time_features(row)[["state", "date", *FEATURE_COLUMNS]]


def future_dates(last_date: pd.Timestamp, horizon: int, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(last_date), periods=horizon + 1, freq=freq)[1:]
