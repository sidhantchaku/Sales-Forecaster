import pandas as pd

from app.services.data_processing import prepare_weekly_series, train_validation_split
from app.services.feature_engineering import FEATURE_COLUMNS, feature_row_from_history, make_supervised_features


def test_prepare_weekly_series_fills_missing_weeks():
    raw = pd.DataFrame(
        {
            "state": ["A", "A", "A"],
            "date": pd.to_datetime(["2024-01-07", "2024-01-21", "2024-01-28"]),
            "sales": [10.0, 30.0, None],
        }
    )

    weekly = prepare_weekly_series(raw)

    assert len(weekly) == 4
    assert weekly["sales"].isna().sum() == 0
    assert weekly.loc[weekly["date"] == pd.Timestamp("2024-01-14"), "sales"].iloc[0] == 20.0


def test_supervised_features_are_shifted_to_avoid_leakage():
    dates = pd.date_range("2024-01-07", periods=40, freq="W-SUN")
    raw = pd.DataFrame({"state": "A", "date": dates, "sales": range(40)})

    features = make_supervised_features(raw)
    first = features.iloc[0]

    assert first["sales"] == 1
    assert first["lag_1"] == 0
    assert "rolling_mean_7" in features.columns
    assert set(FEATURE_COLUMNS).issubset(features.columns)


def test_feature_row_from_history_matches_training_columns():
    row = feature_row_from_history("A", pd.Timestamp("2024-03-03"), [1.0, 2.0, 3.0])

    assert list(row[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    assert row["lag_1"].iloc[0] == 3.0


def test_train_validation_split_is_chronological():
    dates = pd.date_range("2024-01-07", periods=100, freq="W-SUN")
    series = pd.DataFrame({"state": "A", "date": dates, "sales": range(100)})

    train, validation = train_validation_split(series)

    assert train["date"].max() < validation["date"].min()
    assert len(validation) == 20
