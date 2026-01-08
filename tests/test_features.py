"""
Tests for the feature engineering stage.
Ensures that features.parquet exists, can be loaded and 
contains valid features.
"""

import os
import pandas as pd
import numpy as np


def test_features_file_exists():
    """
    Ensure that features.parquet has been created.
    """
    assert os.path.exists("data/processed/features.parquet"), \
        "features.parquet file is missing"


def test_features_structure():
    """
    Check that the features DataFrame loads correctly
    and has a reasonable shape (rows, columns).
    """
    df = pd.read_parquet("data/processed/features.parquet")

    # Must have rows
    assert df.shape[0] > 1000, "features DataFrame has too few rows"

    # Must have many  columns
    assert df.shape[1] > 10, "features DataFrame has too few columns"

    # Index must be datetime
    assert isinstance(df.index, pd.DatetimeIndex), "Index is not a DatetimeIndex"

    # No NaNs allowed
    assert df.isna().sum().sum() == 0, "features DataFrame contains NaN values"


def test_volatility_positive():
    """
    All volatility features (vol30_, vol60_) must be positive.
    """
    df = pd.read_parquet("data/processed/features.parquet")

    vol_cols = [c for c in df.columns if c.startswith("vol")]

    assert len(vol_cols) > 0, "No volatility columns found"

    for col in vol_cols:
        assert (df[col] >= 0).all(), f"Volatility column {col} contains negative values"


def test_correlation_bounds():
    """
    All correlation features (corr30_, corr60_) should be within [-1, 1],
    up to small numerical noise.

    Because of floating-point rounding, we allow a tiny tolerance eps,
    ex: values in [-1 - eps, 1 + eps] are still considered OK.
    """
    df = pd.read_parquet("data/processed/features.parquet")

    corr_cols = [c for c in df.columns if c.startswith("corr")]

    assert len(corr_cols) > 0, "No correlation columns found"

    eps = 1e-6  # numerical tolerance

    for col in corr_cols:
        series = df[col].dropna()
        assert (series >= -1 - eps).all() and (series <= 1 + eps).all(), (
            f"Correlation column {col} has values outside [-1, 1] "
            f"beyond numerical tolerance (eps={eps})."
        )
    