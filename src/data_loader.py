import yfinance as yf
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

def download_price_data(tickers, start_date="2010-01-01", end_date="2025-01-01"): #
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_data = {}

    for ticker in tickers:
        print(f"Downloading {ticker}...")
        df = yf.download(ticker, start=start_date, end=end_date)

        # Identify the correct price column
        price_col = None
        for col in ["Adj Close", "Adj Close*", "Close", "close"]:
            if col in df.columns:
                price_col = col
                break

        if price_col is None:
            raise ValueError(f"No price column found for {ticker}")

        df = df[[price_col]]
        df.columns = [ticker]  # rename to ticker
        df.to_csv(DATA_DIR / f"{ticker}.csv")

        all_data[ticker] = df

    combined = pd.concat(all_data.values(), axis=1)
    return combined