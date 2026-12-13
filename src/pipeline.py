"""
pipeline.py — End-to-end training pipeline orchestrator.

Run this script to:
  1. Load raw data
  2. Engineer features
  3. Train all three models
  4. Evaluate on validation set
  5. Predict on test set, compare to true RUL
  6. Save all models and processed data

Usage:
    cd src
    python pipeline.py
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ── local imports ──────────────────────────────────────────────────────────
from config import (
    PROCESSED_DIR, MODELS_DIR,
    MODEL_FILENAMES, RANDOM_STATE,
)
from data_loader import load_all, validate_dataset, print_validation_report
from feature_engineering import (
    build_features, get_feature_columns,
    prepare_arrays, save_scaler, save_feature_names,
)
from train_model import (
    train_all_models, save_all_models,
    print_comparison_table, predict_test_rul,
    evaluate,
)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 60)
    print("  PREDICTIVE MAINTENANCE AI -- TRAINING PIPELINE")
    print("  NASA C-MAPSS FD001 -- Run-to-Failure Prediction")
    print("=" * 60)

    # ── STEP 1: Load Data ──────────────────────────────────────────────────
    print("\n[STEP 1] Loading raw data...")
    train_raw, test_raw, rul_true = load_all()
    findings = validate_dataset(train_raw, test_raw, rul_true)
    print_validation_report(findings)

    # ── STEP 2: Feature Engineering ───────────────────────────────────────
    print("\n[STEP 2] Engineering features (training set)...")
    train_fe = build_features(train_raw, is_train=True, clip=True)

    print("\n[STEP 2] Engineering features (test set)...")
    test_fe  = build_features(test_raw,  is_train=False, clip=False)

    # Determine feature columns (from training set, apply same to test)
    feature_cols = get_feature_columns(train_fe)
    print(f"\n  Total features: {len(feature_cols)}")
    print(f"  Feature list:   {feature_cols}")

    # ── STEP 3: Save Processed Data ───────────────────────────────────────
    print("\n[STEP 3] Saving processed datasets...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_fe.to_csv(PROCESSED_DIR / "train_processed.csv", index=False)
    test_fe.to_csv( PROCESSED_DIR / "test_processed.csv",  index=False)
    print(f"  Saved → {PROCESSED_DIR / 'train_processed.csv'}")
    print(f"  Saved → {PROCESSED_DIR / 'test_processed.csv'}")

    # ── STEP 4: Prepare Arrays ────────────────────────────────────────────
    print("\n[STEP 4] Preparing feature matrices...")

    # Align columns: test must have same features as train
    missing_in_test = [c for c in feature_cols if c not in test_fe.columns]
    for col in missing_in_test:
        test_fe[col] = 0.0
        print(f"  [WARN] Added missing column in test: {col}")

    X_all  = train_fe[feature_cols].values
    y_all  = train_fe["rul"].values

    # Train / Validation split (stratified by engine unit to avoid leakage)
    # We hold out 20 % of engine units as validation
    engine_ids     = train_fe["unit"].unique()
    np.random.seed(RANDOM_STATE)
    val_engine_ids = np.random.choice(engine_ids, size=int(0.2 * len(engine_ids)),
                                      replace=False)
    val_mask       = train_fe["unit"].isin(val_engine_ids)

    X_train_arr = train_fe.loc[~val_mask, feature_cols].values
    y_train_arr = train_fe.loc[~val_mask, "rul"].values
    X_val_arr   = train_fe.loc[val_mask,  feature_cols].values
    y_val_arr   = train_fe.loc[val_mask,  "rul"].values

    print(f"  X_train shape : {X_train_arr.shape}")
    print(f"  X_val shape   : {X_val_arr.shape}")

    # Fit scaler on training data only
    X_train_scaled, _, scaler = prepare_arrays(
        train_fe.loc[~val_mask], feature_cols, fit_scale=True
    )
    X_val_scaled   = scaler.transform(X_val_arr)

    save_scaler(scaler)
    save_feature_names(feature_cols)

    # ── STEP 5: Train Models ──────────────────────────────────────────────
    print("\n[STEP 5] Training models...")
    results = train_all_models(
        X_train_scaled, y_train_arr,
        X_val_scaled,   y_val_arr,
    )

    # ── STEP 6: Save Models ───────────────────────────────────────────────
    print("\n[STEP 6] Saving models...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_all_models(results)

    # ── STEP 7: Compare Models ────────────────────────────────────────────
    print_comparison_table(results, split="val")

    # ── STEP 8: Predict on Test Set ───────────────────────────────────────
    print("\n[STEP 8] Predicting RUL on test set...")

    # Select best model by validation RMSE
    best_name = min(
        results,
        key=lambda k: results[k]["val_metrics"]["rmse"]
        if results[k]["val_metrics"]
        else float("inf")
    )
    best_model = results[best_name]["model"]
    print(f"  Best model: {best_name}")

    # Get last observation per test engine
    test_last = test_fe.groupby("unit").last().reset_index()
    missing   = [c for c in feature_cols if c not in test_last.columns]
    for col in missing:
        test_last[col] = 0.0

    X_test_scaled = scaler.transform(test_last[feature_cols].values)
    y_pred_test   = best_model.predict(X_test_scaled)
    y_true_test   = rul_true.values

    test_metrics = evaluate(y_true_test, y_pred_test, label="TEST SET")

    # ── STEP 9: Save Predictions ──────────────────────────────────────────
    pred_df = pd.DataFrame({
        "engine":     test_last["unit"].values,
        "rul_true":   y_true_test,
        "rul_pred":   np.round(y_pred_test, 2),
        "error":      np.round(y_pred_test - y_true_test, 2),
    })
    pred_path = PROCESSED_DIR / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"\n  Test predictions saved → {pred_path}")
    print(pred_df.head(10).to_string(index=False))

    # ── STEP 10: Also predict with all models ─────────────────────────────
    print("\n[STEP 10] All models on test set:")
    all_test_results = {}
    for name, res in results.items():
        m = res["model"]
        yp = m.predict(X_test_scaled)
        all_test_results[name] = evaluate(y_true_test, yp, label=name)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)

    return results, pred_df, scaler, feature_cols


if __name__ == "__main__":
    main()
