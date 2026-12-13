"""
feature_engineering.py — Feature engineering pipeline for predictive maintenance.

Transforms the raw C-MAPSS sensor data into ML-ready features:
  1. Drop constant/near-zero-variance sensors
  2. Clip RUL target (piecewise-linear — see literature)
  3. Rolling statistics (mean, std) over a sliding window
  4. Exponential weighted moving average (EWMA) for trend capture
  5. Sensor-to-sensor ratio features for cross-sensor interactions
  6. Rate-of-change (difference) features
  7. Normalize / standardize all features
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle
from pathlib import Path

from config import (
    CONSTANT_SENSORS, INFORMATIVE_SENSORS, SENSOR_COLS, SETTING_COLS,
    ROLLING_WINDOW, RUL_CLIP,
    PROCESSED_DIR, MODELS_DIR,
    MODEL_FILENAMES,
)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — RUL Clipping
# ─────────────────────────────────────────────────────────────────────────────

def clip_rul(df: pd.DataFrame, clip_value: int = RUL_CLIP) -> pd.DataFrame:
    """
    Apply piecewise-linear RUL clipping.

    Early in engine life, degradation is not yet detectable.
    Capping RUL at `clip_value` helps the model focus on the
    degradation phase rather than the healthy phase.

    Effect: RUL = min(actual_RUL, clip_value)
    """
    df = df.copy()
    df["rul"] = df["rul"].clip(upper=clip_value)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Drop Constant Sensors
# ─────────────────────────────────────────────────────────────────────────────

def drop_constant_sensors(df: pd.DataFrame,
                           sensors_to_drop: list = CONSTANT_SENSORS
                           ) -> pd.DataFrame:
    """Remove sensors identified as constant/near-zero-variance."""
    cols_to_drop = [c for c in sensors_to_drop if c in df.columns]
    return df.drop(columns=cols_to_drop)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Rolling Statistics
# ─────────────────────────────────────────────────────────────────────────────

def add_rolling_features(df: pd.DataFrame,
                          window: int = ROLLING_WINDOW,
                          sensors: list = None) -> pd.DataFrame:
    """
    Add rolling mean and rolling std for each informative sensor.

    Computed per-engine (grouped by 'unit') to avoid data leakage.
    NaN values at the start of each engine's window are forward-filled.
    """
    df = df.copy()
    if sensors is None:
        sensors = [s for s in INFORMATIVE_SENSORS if s in df.columns]

    for sensor in sensors:
        grouped = df.groupby("unit")[sensor]

        roll_mean = grouped.transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
        roll_std = grouped.transform(
            lambda x: x.rolling(window, min_periods=1).std().fillna(0)
        )

        df[f"{sensor}_rmean"] = roll_mean
        df[f"{sensor}_rstd"]  = roll_std

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Exponential Weighted Moving Average
# ─────────────────────────────────────────────────────────────────────────────

def add_ewma_features(df: pd.DataFrame,
                      span: int = 10,
                      sensors: list = None) -> pd.DataFrame:
    """
    Add EWMA for each informative sensor.

    EWMA is better at capturing gradual degradation trends than simple
    rolling windows because recent readings receive more weight.
    """
    df = df.copy()
    if sensors is None:
        sensors = [s for s in INFORMATIVE_SENSORS if s in df.columns]

    for sensor in sensors:
        ewma = df.groupby("unit")[sensor].transform(
            lambda x: x.ewm(span=span, adjust=False).mean()
        )
        df[f"{sensor}_ewma"] = ewma

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Rate of Change (Difference Features)
# ─────────────────────────────────────────────────────────────────────────────

def add_diff_features(df: pd.DataFrame,
                      sensors: list = None) -> pd.DataFrame:
    """
    Add first-order difference (rate of change) per cycle per engine.

    Captures how rapidly each sensor is changing — key signal of
    accelerating degradation.
    """
    df = df.copy()
    if sensors is None:
        sensors = [s for s in INFORMATIVE_SENSORS if s in df.columns]

    for sensor in sensors:
        diff = df.groupby("unit")[sensor].transform(
            lambda x: x.diff().fillna(0)
        )
        df[f"{sensor}_diff"] = diff

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Cycle Fraction (normalized position in engine life)
# ─────────────────────────────────────────────────────────────────────────────

def add_cycle_fraction(df: pd.DataFrame,
                       is_train: bool = True) -> pd.DataFrame:
    """
    Add cycle_fraction = cycle / max_cycle_for_engine.

    For training: max_cycle is known (run-to-failure).
    For test:     since we do NOT know when the engine will fail,
                  we use cycle count directly (0–1 scaled by 400
                  which is ~2x the max known lifetime in FD001).

    This prevents the data-leakage problem where test cycle_fraction
    is always 1.0 (last row = max row by definition).
    """
    df = df.copy()
    if is_train:
        max_cycle = df.groupby("unit")["cycle"].transform("max")
        df["cycle_fraction"] = df["cycle"] / max_cycle
    else:
        # Use absolute cycle scaled by 400 (generous upper bound for FD001)
        df["cycle_fraction"] = df["cycle"] / 400.0
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame,
                   is_train: bool = True,
                   clip: bool = True) -> pd.DataFrame:
    """
    Apply the complete feature engineering pipeline.

    Args:
        df       : Raw dataframe (with 'rul' column if is_train=True)
        is_train : If True, apply RUL clipping
        clip     : Whether to clip RUL (only relevant if is_train=True)

    Returns:
        Transformed dataframe with all engineered features.
    """
    print(f"  [FE] Input shape: {df.shape}")

    # 1. RUL clipping (training only)
    if is_train and clip and "rul" in df.columns:
        df = clip_rul(df)
        print(f"  [FE] RUL clipped to max {RUL_CLIP}")

    # 2. Drop constant sensors
    df = drop_constant_sensors(df)
    print(f"  [FE] After dropping constant sensors: {df.shape}")

    # 3. Rolling features
    df = add_rolling_features(df)
    print(f"  [FE] After rolling features: {df.shape}")

    # 4. EWMA features
    df = add_ewma_features(df)
    print(f"  [FE] After EWMA features: {df.shape}")

    # 5. Diff features
    df = add_diff_features(df)
    print(f"  [FE] After diff features: {df.shape}")

    # 6. Cycle fraction
    df = add_cycle_fraction(df, is_train=is_train)
    print(f"  [FE] After cycle fraction: {df.shape}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# GET FEATURE COLUMNS (excludes metadata & target)
# ─────────────────────────────────────────────────────────────────────────────

def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Return the list of columns to use as model input features.
    Excludes: unit, cycle, rul, and raw setting columns.
    """
    exclude = {"unit", "cycle", "rul"} | set(SETTING_COLS)
    return [c for c in df.columns if c not in exclude]


# ─────────────────────────────────────────────────────────────────────────────
# NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def fit_scaler(X_train: np.ndarray) -> MinMaxScaler:
    """Fit a MinMax scaler on training features."""
    scaler = MinMaxScaler()
    scaler.fit(X_train)
    return scaler


def save_scaler(scaler: MinMaxScaler,
                path: Path = None) -> None:
    """Save scaler to disk."""
    if path is None:
        path = MODELS_DIR / MODEL_FILENAMES["scaler"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  [FE] Scaler saved → {path}")


def load_scaler(path: Path = None) -> MinMaxScaler:
    """Load scaler from disk."""
    if path is None:
        path = MODELS_DIR / MODEL_FILENAMES["scaler"]
    with open(path, "rb") as f:
        return pickle.load(f)


def save_feature_names(feature_names: list, path: Path = None) -> None:
    """Save feature name list to disk."""
    if path is None:
        path = MODELS_DIR / MODEL_FILENAMES["feature_names"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(feature_names, f)


def load_feature_names(path: Path = None) -> list:
    """Load feature name list from disk."""
    if path is None:
        path = MODELS_DIR / MODEL_FILENAMES["feature_names"]
    with open(path, "rb") as f:
        return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# PREPARE X / y ARRAYS
# ─────────────────────────────────────────────────────────────────────────────

def prepare_arrays(df: pd.DataFrame,
                   feature_cols: list,
                   scaler: MinMaxScaler = None,
                   fit_scale: bool = False
                   ) -> tuple:
    """
    Extract feature matrix X and (if present) target vector y.

    Args:
        df           : Engineered dataframe
        feature_cols : Columns to use as features
        scaler       : Pre-fitted scaler (or None if fit_scale=True)
        fit_scale    : If True, fit a new scaler on this data

    Returns:
        X (np.ndarray), y (np.ndarray or None), scaler (MinMaxScaler)
    """
    X = df[feature_cols].values

    if fit_scale:
        scaler = fit_scaler(X)

    if scaler is not None:
        X = scaler.transform(X)

    y = df["rul"].values if "rul" in df.columns else None

    return X, y, scaler
