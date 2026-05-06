from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from app import config

logger = logging.getLogger(__name__)


def load_sales_data(path: Path | str = config.DATA_PATH) -> pd.DataFrame:
    """Load and normalize the source Excel file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_excel(path)
    required = {config.STATE_COLUMN, config.DATE_COLUMN, config.TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.rename(
        columns={
            config.STATE_COLUMN: "state",
            config.DATE_COLUMN: "date",
            config.TARGET_COLUMN: "sales",
        }
    )
    df["state"] = df["state"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["state", "date"]).sort_values(["state", "date"])
    logger.info("Loaded %s rows from %s", len(df), path)
    return df[["state", "date", "sales"]]


def prepare_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to weekly state-level sales and fill missing weekly periods."""
    weekly_frames: list[pd.DataFrame] = []

    for state, group in df.groupby("state", sort=True):
        weekly = (
            group.set_index("date")["sales"]
            .resample(config.WEEKLY_FREQUENCY)
            .sum(min_count=1)
            .to_frame("sales")
        )
        weekly["state"] = state
        weekly["sales"] = (
            weekly["sales"]
            .interpolate(method="time", limit_direction="both")
            .ffill()
            .bfill()
            .fillna(0.0)
        )
        weekly_frames.append(weekly.reset_index())

    out = pd.concat(weekly_frames, ignore_index=True)
    out = out[["state", "date", "sales"]].sort_values(["state", "date"]).reset_index(drop=True)
    logger.info("Prepared weekly data: %s states, %s rows", out["state"].nunique(), len(out))
    return out


def load_prepared_data(path: Path | str = config.DATA_PATH) -> pd.DataFrame:
    return prepare_weekly_series(load_sales_data(path))


def train_validation_split(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(series) * (1 - config.VALIDATION_FRACTION))
    split_idx = max(config.MIN_TRAIN_POINTS, min(split_idx, len(series) - 1))
    return series.iloc[:split_idx].copy(), series.iloc[split_idx:].copy()
