from pathlib import Path
import pandas as pd
import numpy as np

from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_prices() -> pd.DataFrame:

    """Load all CSVs from data/raw into one wide price DataFrame."""
    files = list(RAW_DIR.glob("*.csv"))
    dfs = []
    for f in files:
        ticker = f.stem  # file name without .csv
        df = pd.read_csv(f, index_col="Date", parse_dates=True)
        df.columns = [ticker]
        dfs.append(df)
    prices = pd.concat(dfs, axis=1).sort_index()

    return prices

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:

    """Compute daily log returns from prices."""
    returns = np.log(prices / prices.shift(1)) #each row has previous days price

    return returns

def save_returns() -> pd.DataFrame:

    """
    Load raw prices, compute log returns and save them to data/processed.
    Returns the returns DataFrame.
    """
    prices = load_raw_prices()
    returns = compute_log_returns(prices)
    returns.to_parquet(PROCESSED_DIR / "returns.parquet")
    
    return returns

def load_returns() -> pd.DataFrame:
    """Load previously saved log returns from data/processed."""
    returns_path = PROCESSED_DIR / "returns.parquet"
    returns = pd.read_parquet(returns_path)
    return returns

def build_feature_matrix(returns: pd.DataFrame, market_col="^GSPC") -> pd.DataFrame:
    """
    Given a DataFrame of daily log returns (columns = tickers),
    compute rolling volatility, momentum, and correlations with the market
    Return a single feature matrix ready for ML (rows = dates, columns = features).
    """

    
    # 30-day rolling volatility (annualized), lagged by one day
    vol30 = returns.rolling(window=30).std() * np.sqrt(252)
    vol30 = vol30.shift(1)              # use yesterday's volatility to predict today
    vol30 = vol30.add_prefix("vol30_")  # e.g. vol30_AAPL

    # 60-day rolling volatility (annualized), lagged by one day
    vol60 = returns.rolling(window=60).std() * np.sqrt(252)
    vol60 = vol60.shift(1)              # use yesterday's volatility
    vol60 = vol60.add_prefix("vol60_")

    # 10-day momentum (sum of returns over last 10 days)
    mom10 = returns.rolling(window=10).sum()
    mom10 = mom10.add_prefix("mom10_")

    # 30-day rolling correlation with the market (S&P 500)
    corr30 = returns.rolling(window=30).corr(returns[market_col])
    corr30 = corr30.add_prefix("corr30_")

    # 60-day rolling correlation with the market
    corr60 = returns.rolling(window=60).corr(returns[market_col])
    corr60 = corr60.add_prefix("corr60_")

    # Combine all features
    features = pd.concat([vol30, vol60, mom10, corr30, corr60], axis=1)

    # Drop initial rows where rolling windows are incomplete (NaNs)
    features = features.dropna()

    return features

def save_features() -> pd.DataFrame:
    """
    Load returns, build the full feature matrix, save it to data/processed,
    and return it.
    """
    returns = load_returns()
    features = build_feature_matrix(returns)
    features_path = PROCESSED_DIR / "features.parquet"
    features.to_parquet(features_path)
    return features

