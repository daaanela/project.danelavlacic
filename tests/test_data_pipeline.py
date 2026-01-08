"""
Tests for the data pipeline: raw prices -> returns.

This file checks three main things:

1. We can successfully download and store raw price data from Yahoo Finance.
2. The returns parquet file is created and has a reasonable structure.
3. The values in the returns file are numerically sane (no infinities, etc).
"""

import os
import sys
import pandas as pd


# ---------------------------------------------------------------------------
# Make sure Python can find the "src" package when tests are run with pytest.
# This dynamically adds the PROJECT root folder (.. relative to /tests)
# to sys.path so that `from src...` imports work.
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.data_loader import download_price_data
from src.features import save_returns


TICKERS = ["AAPL", "MSFT", "GLD", "TLT", "XLE", "^GSPC"]


def test_raw_data_exists():
    """
    Test that raw price data is available on disk.

    Steps:
    1. Call `download_price_data` with the list of tickers.
       (If files already exist, the function should normally just reuse them.)
    2. Check that the folder `data/raw` exists.
    3. Check that, for each ticker, we have a corresponding CSV file.

    This test validates the first step of the pipeline
    
    """
    # 1) Trigger the download step (or reuse cached data)
    download_price_data(TICKERS)

    # 2) Check that the raw-data folder exists
    raw_folder = "data/raw"
    assert os.path.exists(raw_folder), "Folder data/raw does not exist."

    # 3) For each ticker, we expect something like data/raw/AAPL.csv
    missing_files = []
    for ticker in TICKERS:
        expected_path = os.path.join(raw_folder, f"{ticker}.csv")
        if not os.path.exists(expected_path):
            missing_files.append(expected_path)

    assert (
        len(missing_files) == 0
    ), f"The following raw CSV files are missing: {missing_files}"


def test_returns_file_created():
    """
    Test that the returns parquet file is created correctly.

    Steps:
    1. Call `save_returns()`, which should:
       - read raw prices
       - compute (log) returns
       - write data/processed/returns.parquet
    2. Check that this parquet file now exists.

    This test validates the transition:
    "raw prices -> daily (log) returns".
    """
    # 1) Run the returns–saving step
    save_returns()

    # 2) Check that the parquet file was created
    returns_path = "data/processed/returns.parquet"
    assert os.path.exists(
        returns_path
    ), "returns.parquet was not created in data/processed/"


def test_returns_structure():
    """
    Test that the returns parquet file has a reasonable structure.

    We check:
    - The DataFrame is not empty (rows > 0, columns > 0).
    - The index is a DatetimeIndex (time series).
    - NaNs are limited to at most 1 per column (the first return).
      Normal when using log returns: the very first row 
      cannot be computed and becomes NaN.
    """
    df = pd.read_parquet("data/processed/returns.parquet")

    # Non-empty: we expect some rows and some columns
    assert df.shape[0] > 0, "returns DataFrame has no rows."
    assert df.shape[1] > 0, "returns DataFrame has no columns."

    # Index should be a time index
    assert isinstance(
        df.index, pd.DatetimeIndex
    ), "Index of returns DataFrame is not a DatetimeIndex."

    # Allow up to 1 NaN per column (first day).
    max_nans_per_column = df.isna().sum().max()
    assert (
        max_nans_per_column <= 1
    ), f"Too many NaN values in returns (max per column = {max_nans_per_column})."


def test_returns_reasonable_values():
    """
    Basic sanity check on the magnitude of returns.

    For daily log returns, values are usually small (close to 0).

    We check a very loose range:
    - returns should be > -5   (log-return roughly = -500% in one day)
    - returns should be <  5   (log-return roughly = +500% in one day)

    We cheack to catch  broken computations (ex: division by zero, exploding values).
    """
    df = pd.read_parquet("data/processed/returns.parquet")

    # Drop NaNs to avoid them interfering with comparisons
    df_no_na = df.dropna(how="any")

    # Very loose lower and upper bounds for daily log returns
    assert (
        df_no_na > -5
    ).all().all(), "Found absurdly negative log returns (< -5)."
    assert (
        df_no_na < 5
    ).all().all(), "Found absurdly positive log returns (> 5)."