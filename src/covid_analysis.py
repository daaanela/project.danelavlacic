from pathlib import Path
import pandas as pd

# === Correct paths ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "covid"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_covid_regime_analysis() -> None:
    """Create regime tables for COVID (2020) and calm reference period (2017)."""

    # === Load ML dataset (features + regime label) ===
    df = pd.read_parquet(DATA_DIR / "ml_dataset.parquet").sort_index()

    # -------------------------------------------------
    # 1) Regimes around COVID (full year 2020)
    # -------------------------------------------------
    covid_window = df.loc["2020-01-01":"2020-12-31"].copy()

    # Save daily regimes for 2020
    covid_window[["regime"]].to_csv(RESULTS_DIR / "regimes_2020.csv")

    # Summary: how many Calm vs Stress days in 2020?
    regime_counts_2020 = (
        covid_window["regime"]
        .value_counts()
        .rename_axis("regime")
        .to_frame("count")
    )
    regime_counts_2020["share"] = (
        regime_counts_2020["count"] / regime_counts_2020["count"].sum()
    )
    regime_counts_2020.to_csv(RESULTS_DIR / "regimes_2020_summary.csv")

    # -------------------------------------------------
    # 2) Regimes in a calm reference period (2017)
    # -------------------------------------------------
    calm_window = df.loc["2017-01-01":"2017-12-31"].copy()

    # Save daily regimes for 2017
    calm_window[["regime"]].to_csv(RESULTS_DIR / "regimes_2017.csv")

    # Summary: how many Calm vs Stress days in 2017?
    regime_counts_2017 = (
        calm_window["regime"]
        .value_counts()
        .rename_axis("regime")
        .to_frame("count")
    )
    regime_counts_2017["share"] = (
        regime_counts_2017["count"] / regime_counts_2017["count"].sum()
    )
    regime_counts_2017.to_csv(RESULTS_DIR / "regimes_2017_summary.csv")

    print("\n=== DONE: Regime tables saved to results/covid/ ===\n")


# Optional: allow running this file directly
if __name__ == "__main__":
    run_covid_regime_analysis()