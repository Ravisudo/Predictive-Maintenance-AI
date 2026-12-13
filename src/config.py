"""
config.py — Central configuration for the Predictive Maintenance AI project.
All paths, hyperparameters, and constants are defined here.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# ROOT DIRECTORIES
# ─────────────────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = ROOT_DIR / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR    = ROOT_DIR / "models"
REPORTS_DIR   = ROOT_DIR / "reports"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

# ─────────────────────────────────────────────────────────────────────────────
# DATA FILES
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_FILE = RAW_DIR / "train_FD001.txt"
TEST_FILE  = RAW_DIR / "test_FD001.txt"
RUL_FILE   = RAW_DIR / "RUL_FD001.txt"

PROCESSED_TRAIN = PROCESSED_DIR / "train_processed.csv"
PROCESSED_TEST  = PROCESSED_DIR / "test_processed.csv"

# ─────────────────────────────────────────────────────────────────────────────
# COLUMN SCHEMA
# ─────────────────────────────────────────────────────────────────────────────
COLUMN_NAMES = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}"  for i in range(1, 22)]
)

SENSOR_COLS  = [f"sensor_{i}"  for i in range(1, 22)]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]

# Sensors identified as constant/near-zero variance in FD001
# Confirmed from Notebook 01 analysis
CONSTANT_SENSORS    = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                       "sensor_16", "sensor_18", "sensor_19"]
INFORMATIVE_SENSORS = [s for s in SENSOR_COLS if s not in CONSTANT_SENSORS]

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
ROLLING_WINDOW = 5           # cycles for rolling mean / std features
RUL_CLIP       = 125         # cap RUL at this value (piecewise-linear target)
                             # engines rarely need >125 cycles of lead time

# ─────────────────────────────────────────────────────────────────────────────
# MODEL HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42

# Random Forest
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Gradient Boosting (XGBoost-style via sklearn)
GB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "random_state": RANDOM_STATE,
}

# Neural Network (MLP)
MLP_PARAMS = {
    "hidden_layer_sizes": (128, 64, 32),
    "activation": "relu",
    "solver": "adam",
    "learning_rate_init": 0.001,
    "max_iter": 500,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "random_state": RANDOM_STATE,
}

# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
# NASA scoring function penalizes late predictions more than early ones
# Score = sum(e^(s/10) - 1  if s < 0  else  e^(s/13) - 1)
# where s = predicted_RUL - true_RUL
NASA_EARLY_SCALE = 10.0   # denominator for early predictions (s < 0)
NASA_LATE_SCALE  = 13.0   # denominator for late predictions  (s >= 0)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL FILENAMES
# ─────────────────────────────────────────────────────────────────────────────
MODEL_FILENAMES = {
    "random_forest":      "rf_model.pkl",
    "gradient_boosting":  "gb_model.pkl",
    "neural_network":     "mlp_model.pkl",
    "scaler":             "feature_scaler.pkl",
    "feature_names":      "feature_names.pkl",
}
