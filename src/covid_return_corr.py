from pathlib import Path
import pandas as pd
import numpy as np

# === Correct paths ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "covid"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_covid_return_analysis() -> None:
    """Compute return correlations and volatility during COVID vs calm period."""

    # === Load daily returns ===
    returns = pd.read_parquet(DATA_DIR / "returns.parquet").sort_index()

    # --- Define periods ---
    covid = returns.loc["2020-03-01":"2020-04-15"]
    calm  = returns.loc["2017-01-01":"2017-06-30"]

    assets = ["AAPL", "MSFT", "GLD", "TLT", "XLE"]

    corr_covid = {}
    corr_calm = {}

    for a in assets:
        corr_covid[a] = covid[a].corr(covid["^GSPC"])
        corr_calm[a] = calm[a].corr(calm["^GSPC"])

    # Comparison table
    df_corr = pd.DataFrame({
        "covid_return_corr": corr_covid,
        "calm_return_corr": corr_calm
    }).T

    df_corr.to_csv(RESULTS_DIR / "return_correlations_covid_vs_calm.csv")

    gold_corr_covid = covid["GLD"].corr(covid["^GSPC"])
    gold_corr_calm  = calm["GLD"].corr(calm["^GSPC"])

    gold_df = pd.DataFrame({
        "gold_sp_corr_covid": [gold_corr_covid],
        "gold_sp_corr_calm":  [gold_corr_calm],
    })
    gold_df.to_csv(RESULTS_DIR / "gold_corr_covid_vs_calm.csv", index=False)

    vol_covid = covid.std() * np.sqrt(252)
    vol_calm  = calm.std() * np.sqrt(252)

    vol_df = pd.DataFrame({
        "volatility_covid": vol_covid,
        "volatility_calm": vol_calm
    })
    vol_df.to_csv(RESULTS_DIR / "volatility_covid_vs_calm.csv")

    print("\n=== DONE: Return correlation & volatility tables saved to results/covid ===\n")


# Allow running this file directly
if __name__ == "__main__":
    run_covid_return_analysis()