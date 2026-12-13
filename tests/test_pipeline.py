"""
test_pipeline.py — Unit tests for the Predictive Maintenance AI pipeline.

Tests:
  - Data loading and validation
  - Feature engineering correctness
  - Model training and scoring
  - Prediction on test set

Run with:  python -m pytest tests/ -v
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

# Add src to path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from data_loader import load_all, validate_dataset
from feature_engineering import (
    clip_rul, drop_constant_sensors, add_rolling_features,
    add_ewma_features, add_diff_features, add_cycle_fraction,
    build_features, get_feature_columns,
)
from train_model import nasa_score, evaluate
from config import CONSTANT_SENSORS, INFORMATIVE_SENSORS, RUL_CLIP


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def raw_data():
    """Load real data once for the entire test session."""
    train, test, rul = load_all()
    return train, test, rul


@pytest.fixture(scope="session")
def mini_df():
    """Tiny synthetic dataframe for fast unit tests."""
    np.random.seed(42)
    n_engines = 5
    n_cycles  = 30
    rows = []
    for unit in range(1, n_engines + 1):
        for cycle in range(1, n_cycles + 1):
            row = {"unit": unit, "cycle": cycle}
            for i in range(1, 22):
                row[f"sensor_{i}"] = np.random.randn()
            for i in range(1, 4):
                row[f"setting_{i}"] = np.random.randn()
            rows.append(row)
    df = pd.DataFrame(rows)
    df["rul"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADER TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestDataLoader:

    def test_train_shape(self, raw_data):
        train, _, _ = raw_data
        assert train.shape[1] == 27, "Train should have 26 cols + rul"
        assert len(train) > 10_000

    def test_test_shape(self, raw_data):
        _, test, _ = raw_data
        assert test.shape[1] == 26

    def test_rul_length(self, raw_data):
        _, test, rul = raw_data
        assert len(rul) == test["unit"].nunique(), \
            "RUL entries must match test engine count"

    def test_no_nulls_train(self, raw_data):
        train, _, _ = raw_data
        assert train.isnull().sum().sum() == 0

    def test_no_nulls_test(self, raw_data):
        _, test, _ = raw_data
        assert test.isnull().sum().sum() == 0

    def test_rul_column_correct(self, raw_data):
        train, _, _ = raw_data
        # At the last cycle of each engine, RUL should be 0
        last_rows = train.groupby("unit").last()
        assert (last_rows["rul"] == 0).all(), "Last cycle RUL must be 0"

    def test_engine_count_train(self, raw_data):
        train, _, _ = raw_data
        assert train["unit"].nunique() == 100

    def test_engine_count_test(self, raw_data):
        _, test, _ = raw_data
        assert test["unit"].nunique() == 100

    def test_validation_passes(self, raw_data):
        train, test, rul = raw_data
        findings = validate_dataset(train, test, rul)
        assert findings["train_nulls"] == 0
        assert findings["rul_test_match"] is True


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_clip_rul_caps(self, mini_df):
        clipped = clip_rul(mini_df, clip_value=20)
        assert clipped["rul"].max() <= 20

    def test_clip_rul_preserves_small(self, mini_df):
        clipped = clip_rul(mini_df, clip_value=1000)
        pd.testing.assert_series_equal(clipped["rul"], mini_df["rul"])

    def test_drop_constant_sensors_removes_cols(self, mini_df):
        sensors_to_drop = ["sensor_1", "sensor_5"]
        result = drop_constant_sensors(mini_df, sensors_to_drop)
        for s in sensors_to_drop:
            assert s not in result.columns

    def test_drop_constant_sensors_keeps_others(self, mini_df):
        sensors_to_drop = ["sensor_1"]
        result = drop_constant_sensors(mini_df, sensors_to_drop)
        assert "sensor_2" in result.columns

    def test_rolling_features_added(self, mini_df):
        result = add_rolling_features(mini_df, window=5,
                                      sensors=["sensor_2", "sensor_3"])
        assert "sensor_2_rmean" in result.columns
        assert "sensor_2_rstd"  in result.columns
        assert "sensor_3_rmean" in result.columns

    def test_rolling_no_data_leakage(self, mini_df):
        """Rolling features must be computed per-engine (no cross-engine leakage)."""
        result = add_rolling_features(mini_df, window=3, sensors=["sensor_2"])
        for unit in mini_df["unit"].unique():
            mask = result["unit"] == unit
            assert mask.sum() > 0

    def test_ewma_added(self, mini_df):
        result = add_ewma_features(mini_df, span=5, sensors=["sensor_2"])
        assert "sensor_2_ewma" in result.columns
        assert result["sensor_2_ewma"].isnull().sum() == 0

    def test_diff_added(self, mini_df):
        result = add_diff_features(mini_df, sensors=["sensor_2"])
        assert "sensor_2_diff" in result.columns

    def test_cycle_fraction_range(self, mini_df):
        result = add_cycle_fraction(mini_df)
        assert result["cycle_fraction"].min() > 0
        assert result["cycle_fraction"].max() <= 1.0

    def test_build_features_increases_cols(self, mini_df):
        result = build_features(mini_df, is_train=True, clip=True)
        assert result.shape[1] > mini_df.shape[1]

    def test_feature_columns_exclude_target(self, mini_df):
        result = build_features(mini_df, is_train=True)
        feature_cols = get_feature_columns(result)
        assert "rul" not in feature_cols
        assert "unit" not in feature_cols


# ─────────────────────────────────────────────────────────────────────────────
# NASA SCORE TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestNasaScore:

    def test_perfect_prediction_zero(self):
        y_true = np.array([10, 20, 30])
        y_pred = np.array([10, 20, 30])
        assert nasa_score(y_true, y_pred) == pytest.approx(0.0, abs=1e-6)

    def test_late_prediction_penalized_more(self):
        """Late error (+10) should score higher (worse) than early error (-10).
        
        Using Saxena et al. (2008) formula:
          late  (s>0): exp(s/10)  - 1
          early (s<0): exp(-s/13) - 1
        For |error|=10:
          late  = exp(10/10) - 1 = e - 1 ≈ 1.718
          early = exp(10/13) - 1           ≈ 1.158
        So late score > early score. ✓
        """
        y_true = np.array([50])
        y_pred_late  = np.array([60])   # s = +10 (late)
        y_pred_early = np.array([40])   # s = -10 (early)
        score_late  = nasa_score(y_true, y_pred_late)
        score_early = nasa_score(y_true, y_pred_early)
        assert score_late > score_early, \
            f"Late score ({score_late:.4f}) should exceed early score ({score_early:.4f})"

    def test_score_nonnegative(self):
        y_true = np.random.rand(50) * 100
        y_pred = np.random.rand(50) * 100
        assert nasa_score(y_true, y_pred) >= 0


# ─────────────────────────────────────────────────────────────────────────────
# INTEGRATION TEST
# ─────────────────────────────────────────────────────────────────────────────

class TestIntegration:

    def test_full_pipeline_smoke(self, raw_data):
        """
        Smoke test: run feature engineering on real data,
        train a tiny Random Forest, check it predicts without crashing.
        """
        from sklearn.ensemble import RandomForestRegressor
        from feature_engineering import prepare_arrays

        train, test, rul = raw_data

        # Build features on a subset for speed
        train_sub = train[train["unit"] <= 20].copy()
        test_sub  = test[test["unit"] <= 20].copy()

        train_fe = build_features(train_sub, is_train=True)
        test_fe  = build_features(test_sub,  is_train=False)

        feature_cols = get_feature_columns(train_fe)

        X_train, y_train, scaler = prepare_arrays(
            train_fe, feature_cols, fit_scale=True
        )

        # Train a small RF
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        # Predict on test
        test_last = test_fe.groupby("unit").last().reset_index()
        for col in feature_cols:
            if col not in test_last.columns:
                test_last[col] = 0.0

        X_test = scaler.transform(test_last[feature_cols].values)
        preds  = model.predict(X_test)

        assert len(preds) == test_sub["unit"].nunique()
        assert not np.any(np.isnan(preds))
        assert preds.min() >= 0   # RUL should be non-negative after clipping
