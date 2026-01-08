from pathlib import Path
import numpy as np
import pandas as pd

# Reuse the same data paths as in features.py
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PROCESSED_DIR = DATA_DIR / "processed"

def load_returns() -> pd.DataFrame:
    """Load log returns from data/processed."""
    returns_path = PROCESSED_DIR / "returns.parquet"
    return pd.read_parquet(returns_path)

def load_features() -> pd.DataFrame:
    """Load feature matrix from data/processed."""
    features_path = PROCESSED_DIR / "features.parquet"
    return pd.read_parquet(features_path)

def compute_regime_labels(
    returns: pd.DataFrame,
    market_col: str = "^GSPC",
    window: int = 30,
    stress_quantile: float = 0.75,
) -> pd.DataFrame:
    """
    Compute Calm/Stress labels based on rolling market volatility.

    Stress (1) = S&P 500 rolling volatility >= 75th percentile
    Calm (0)   = otherwise
    """
    mkt_ret = returns[market_col]

    # 30-day rolling volatility of the market (annualized)
    mkt_vol = mkt_ret.rolling(window=window).std() * np.sqrt(252)

    # Volatility threshold for Stress regime
    threshold = mkt_vol.quantile(stress_quantile)

    labels = pd.DataFrame(index=returns.index)
    labels["mkt_vol30"] = mkt_vol
    labels["regime"] = 0  # default Calm
    labels.loc[mkt_vol >= threshold, "regime"] = 1  # Stress

    # --- FIX B: ensure labels are clean binary integers ---
    labels["regime"] = labels["regime"].astype(int)
    labels["regime"] = labels["regime"].clip(0, 1)
    # -------------------------------------------------------

    # Drop initial NaN values (rolling window)
    labels = labels.dropna()

    return labels

def build_ml_dataset() -> pd.DataFrame:
    """
    Build the final ML dataset:
    - features (X)
    - regime labels (y)
    aligned on the same dates.
    """
    returns = load_returns()
    features = load_features()
    labels = compute_regime_labels(returns)

    # Align features and labels on the same dates (inner join on index)
    df = features.join(labels[["regime"]], how="inner")

    # Drop any remaining NaNs just in case
    df = df.dropna()

    # Save for later use
    out_path = PROCESSED_DIR / "ml_dataset.parquet"
    df.to_parquet(out_path)

    return df