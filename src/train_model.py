"""
train_model.py — Train, evaluate, and persist predictive maintenance models.

Models:
  1. Random Forest Regressor      (baseline)
  2. Gradient Boosting Regressor  (intermediate)
  3. MLP Neural Network           (deep)

Evaluation metrics:
  - RMSE
  - MAE
  - R²
  - NASA scoring function (penalizes late predictions)
"""

import numpy as np
import pandas as pd
import pickle
import time
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score

from config import (
    RF_PARAMS, GB_PARAMS, MLP_PARAMS,
    NASA_EARLY_SCALE, NASA_LATE_SCALE,
    MODELS_DIR, MODEL_FILENAMES,
    RANDOM_STATE,
)


# ─────────────────────────────────────────────────────────────────────────────
# NASA SCORING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Official NASA CMAPSS scoring function.

    Penalizes late predictions (predicting too many remaining cycles)
    more than early predictions (being overly conservative).

    s = y_pred - y_true   (positive = late, negative = early)
    score_i = exp(|s|/10) - 1  if s < 0  (early)
            = exp(|s|/13) - 1  if s >= 0 (late)
    """
    """
    Official NASA CMAPSS scoring function.

    Penalizes late predictions (predicting too many remaining cycles)
    more than early predictions (being overly conservative).

    s = y_pred - y_true   (positive = late, negative = early)

    score_i = exp(|s| / 13) - 1  if s >= 0 (late — larger penalty)
            = exp(|s| / 10) - 1  if s < 0  (early — smaller penalty)

    For equal |error|, late score > early score because 1/13 > 1/10
    is FALSE — but exp(x/10) grows faster than exp(x/13), so:
    for |s|=10: early = exp(1)-1=1.718, late = exp(10/13)-1=1.158

    Actually the standard NASA paper (Saxena et al. 2008) defines:
        s < 0 (estimated < truth, i.e., conservative / early):
            score = exp(-s/13) - 1
        s >= 0 (estimated > truth, i.e., optimistic / late):
            score = exp(s/10) - 1
    This penalizes LATE predictions more (scale 10 grows faster).
    """
    s = y_pred - y_true
    scores = np.where(
        s < 0,
        np.exp(-s / 13.0) - 1,    # early: conservative, smaller penalty
        np.exp(s / 10.0) - 1,     # late: optimistic, larger penalty
    )
    return float(scores.sum())


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray,
             label: str = "") -> dict:
    """Compute all metrics and return as dict."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    ns   = nasa_score(y_true, y_pred)

    if label:
        print(f"\n  [{label}]")
        print(f"    RMSE         : {rmse:.4f}")
        print(f"    MAE          : {mae:.4f}")
        print(f"    R²           : {r2:.4f}")
        print(f"    NASA Score   : {ns:.2f}  (lower = better)")

    return {"rmse": rmse, "mae": mae, "r2": r2, "nasa_score": ns}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL FACTORIES
# ─────────────────────────────────────────────────────────────────────────────

def build_random_forest() -> RandomForestRegressor:
    return RandomForestRegressor(**RF_PARAMS)


def build_gradient_boosting() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(**GB_PARAMS)


def build_mlp() -> MLPRegressor:
    return MLPRegressor(**MLP_PARAMS)


MODELS = {
    "random_forest":     build_random_forest,
    "gradient_boosting": build_gradient_boosting,
    "neural_network":    build_mlp,
}


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN A SINGLE MODEL
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model_name: str,
                X_train: np.ndarray,
                y_train: np.ndarray,
                X_val: np.ndarray = None,
                y_val: np.ndarray = None) -> tuple:
    """
    Train a single model and return (model, train_metrics, val_metrics).

    Args:
        model_name : One of 'random_forest', 'gradient_boosting', 'neural_network'
        X_train    : Scaled training features
        y_train    : Training RUL targets
        X_val      : Validation features (optional)
        y_val      : Validation targets (optional)

    Returns:
        model, train_metrics (dict), val_metrics (dict or None)
    """
    print(f"\n{'─'*50}")
    print(f"  Training: {model_name}")
    print(f"{'─'*50}")

    model = MODELS[model_name]()

    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"  Fit time: {elapsed:.1f}s")

    y_pred_train = model.predict(X_train)
    train_metrics = evaluate(y_train, y_pred_train, label="Train")

    val_metrics = None
    if X_val is not None and y_val is not None:
        y_pred_val = model.predict(X_val)
        val_metrics = evaluate(y_val, y_pred_val, label="Validation")

    return model, train_metrics, val_metrics


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────

def train_all_models(X_train: np.ndarray,
                     y_train: np.ndarray,
                     X_val: np.ndarray = None,
                     y_val: np.ndarray = None) -> dict:
    """
    Train all three models and return results dict.

    Returns:
        {
            model_name: {
                "model": fitted model,
                "train_metrics": {...},
                "val_metrics": {...}
            }
        }
    """
    print("\n" + "=" * 55)
    print("TRAINING ALL MODELS — NASA C-MAPSS FD001")
    print("=" * 55)

    results = {}
    for name in MODELS:
        model, train_m, val_m = train_model(
            name, X_train, y_train, X_val, y_val
        )
        results[name] = {
            "model":         model,
            "train_metrics": train_m,
            "val_metrics":   val_m,
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# PERSIST / LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model, model_name: str, path: Path = None) -> None:
    """Save a trained model to disk with pickle."""
    if path is None:
        filename = MODEL_FILENAMES[model_name]
        path = MODELS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  [SAVE] {model_name} → {path}")


def load_model(model_name: str, path: Path = None):
    """Load a model from disk."""
    if path is None:
        filename = MODEL_FILENAMES[model_name]
        path = MODELS_DIR / filename
    with open(path, "rb") as f:
        return pickle.load(f)


def save_all_models(results: dict) -> None:
    """Save all models from a results dict."""
    print("\n  Saving models...")
    for name, res in results.items():
        save_model(res["model"], name)


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison_table(results: dict, split: str = "val") -> None:
    """Print a side-by-side comparison of all models."""
    metric_key = f"{split}_metrics"
    rows = []
    for name, res in results.items():
        m = res.get(metric_key) or res.get("train_metrics")
        if m:
            rows.append({
                "Model":       name,
                "RMSE":        round(m["rmse"], 4),
                "MAE":         round(m["mae"], 4),
                "R²":          round(m["r2"], 4),
                "NASA Score":  round(m["nasa_score"], 2),
            })

    df = pd.DataFrame(rows).set_index("Model")
    print(f"\n{'='*55}")
    print(f"MODEL COMPARISON ({split.upper()} SET)")
    print(f"{'='*55}")
    print(df.to_string())
    print(f"{'='*55}")
    best_rmse = df["RMSE"].idxmin()
    best_nasa = df["NASA Score"].idxmin()
    print(f"  Best RMSE      : {best_rmse} ({df.loc[best_rmse, 'RMSE']})")
    print(f"  Best NASA Score: {best_nasa} ({df.loc[best_nasa, 'NASA Score']})")


# ─────────────────────────────────────────────────────────────────────────────
# PREDICT ON TEST SET (last observed cycle per engine)
# ─────────────────────────────────────────────────────────────────────────────

def predict_test_rul(model,
                     test_df: pd.DataFrame,
                     feature_cols: list,
                     scaler) -> np.ndarray:
    """
    Predict RUL for each test engine using its last observed cycle.

    The C-MAPSS test set provides observations up to some unknown
    cut-off point; the RUL file gives the true remaining cycles from
    that cut-off. We extract the last row per engine for prediction.
    """
    last_obs = test_df.groupby("unit").last().reset_index()
    X_test   = scaler.transform(last_obs[feature_cols].values)
    y_pred   = model.predict(X_test)
    return y_pred
