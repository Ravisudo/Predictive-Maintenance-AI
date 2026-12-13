"""
data_loader.py — Load and validate the NASA C-MAPSS FD001 dataset.

Handles:
  - Space-delimited file loading (no header)
  - Trailing NaN column removal
  - RUL target construction for training set
  - Basic data validation
"""

import numpy as np
import pandas as pd
from pathlib import Path

from config import (
    COLUMN_NAMES, SENSOR_COLS, SETTING_COLS,
    TRAIN_FILE, TEST_FILE, RUL_FILE,
)


# ─────────────────────────────────────────────────────────────────────────────
# CORE LOADER
# ─────────────────────────────────────────────────────────────────────────────

def _load_raw(filepath: Path) -> pd.DataFrame:
    """
    Load a space-delimited C-MAPSS file with no header row.

    The files often contain trailing spaces that produce an extra all-NaN
    column. We drop that column after loading.
    """
    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
        engine="python",
    )
    df.dropna(axis=1, how="all", inplace=True)

    # Enforce correct dtypes
    df["unit"]  = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)

    return df


def load_train(filepath: Path = TRAIN_FILE) -> pd.DataFrame:
    """
    Load training data and attach the RUL target column.

    RUL = (max cycle for that engine) - (current cycle)
    At the final row before failure: RUL = 0
    """
    df = _load_raw(filepath)
    df["rul"] = (
        df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    )
    return df


def load_test(filepath: Path = TEST_FILE) -> pd.DataFrame:
    """Load test data (no RUL column — that comes from the RUL file)."""
    return _load_raw(filepath)


def load_rul(filepath: Path = RUL_FILE) -> pd.Series:
    """
    Load the ground-truth RUL values for the test set.

    Returns a Series indexed 0..99 (for FD001's 100 test engines).
    Each value is the number of remaining cycles at the last observed cycle.
    """
    rul = pd.read_csv(filepath, header=None, names=["rul_true"])
    return rul["rul_true"]


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate_dataset(train: pd.DataFrame, test: pd.DataFrame,
                     rul: pd.Series) -> dict:
    """
    Run basic sanity checks on the loaded dataset.

    Returns a dict of findings.
    """
    findings = {}

    findings["train_shape"]       = train.shape
    findings["test_shape"]        = test.shape
    findings["rul_shape"]         = rul.shape

    findings["train_nulls"]       = int(train.isnull().sum().sum())
    findings["test_nulls"]        = int(test.isnull().sum().sum())
    findings["train_duplicates"]  = int(train.duplicated().sum())

    findings["train_engines"]     = int(train["unit"].nunique())
    findings["test_engines"]      = int(test["unit"].nunique())
    findings["rul_entries"]       = int(len(rul))

    cycle_stats                   = train.groupby("unit")["cycle"].max()
    findings["min_engine_life"]   = int(cycle_stats.min())
    findings["max_engine_life"]   = int(cycle_stats.max())
    findings["mean_engine_life"]  = float(cycle_stats.mean())

    findings["rul_min"]           = int(rul.min())
    findings["rul_max"]           = int(rul.max())
    findings["rul_mean"]          = float(rul.mean())

    # Check RUL file length matches test engine count
    findings["rul_test_match"]    = (len(rul) == test["unit"].nunique())

    return findings


def print_validation_report(findings: dict) -> None:
    """Pretty-print the validation findings."""
    print("=" * 55)
    print("DATASET VALIDATION REPORT — NASA C-MAPSS FD001")
    print("=" * 55)

    print(f"\n  Train shape      : {findings['train_shape']}")
    print(f"  Test shape       : {findings['test_shape']}")
    print(f"  RUL entries      : {findings['rul_shape'][0]}")

    print(f"\n  Train null cells : {findings['train_nulls']}")
    print(f"  Test null cells  : {findings['test_nulls']}")
    print(f"  Train duplicates : {findings['train_duplicates']}")

    print(f"\n  Train engines    : {findings['train_engines']}")
    print(f"  Test engines     : {findings['test_engines']}")
    print(f"  RUL/Test match   : {findings['rul_test_match']}")

    print(f"\n  Engine lifetime  : {findings['min_engine_life']}–"
          f"{findings['max_engine_life']} cycles "
          f"(mean {findings['mean_engine_life']:.1f})")

    print(f"\n  True RUL range   : {findings['rul_min']}–"
          f"{findings['rul_max']} cycles "
          f"(mean {findings['rul_mean']:.1f})")

    all_ok = (
        findings["train_nulls"] == 0
        and findings["test_nulls"] == 0
        and findings["train_duplicates"] == 0
        and findings["rul_test_match"]
    )
    status = "ALL CHECKS PASSED" if all_ok else "ISSUES FOUND"
    print(f"\n  {'[OK]' if all_ok else '[!!]'} {status}")
    print("=" * 55)


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE: load everything in one call
# ─────────────────────────────────────────────────────────────────────────────

def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Load train, test, and RUL in one call.

    Returns:
        train (pd.DataFrame) : training data with 'rul' column
        test  (pd.DataFrame) : test data
        rul   (pd.Series)    : ground-truth RUL for test engines
    """
    train = load_train()
    test  = load_test()
    rul   = load_rul()
    return train, test, rul


if __name__ == "__main__":
    train, test, rul = load_all()
    findings = validate_dataset(train, test, rul)
    print_validation_report(findings)
