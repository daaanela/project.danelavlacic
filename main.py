"""
Entry point for the project.

Runs the full pipeline:
1) Download price data
2) Compute returns and features
3) Build the ML dataset
4) Save CSV previews of processed data
5) Train baseline models
6) Produce plots
7) Run COVID case-study analysis (regimes, correlations, volatility)
"""

import sys
from pathlib import Path

from src.evaluate import save_model_metrics, save_data_previews  # 10.12

# Make sure Python can find the "src" package when running this file directly
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import download_price_data
from src.features import save_returns, save_features
from src.labeling import build_ml_dataset
from src.models import run_baseline_models
from src.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
)

# COVID case-study scripts
from src.covid_analysis import run_covid_regime_analysis
from src.covid_return_corr import run_covid_return_analysis


def main() -> None:
    """Run the full market-regime classification pipeline and COVID case study."""
    print("=== Step 1: download daily prices ===")
    tickers = ["AAPL", "MSFT", "^GSPC", "GLD", "TLT", "XLE"]
    download_price_data(tickers)

    print("=== Step 2: compute returns and features ===")
    save_returns()
    save_features()

    print("=== Step 3: build ML dataset ===")
    build_ml_dataset()

    print("=== Step 4: save data previews to results/tables ===")
    save_data_previews()

    print("=== Step 5: train baseline models ===")
    out = run_baseline_models()

    # Save model metrics table
    print("Saving model performance metrics...")
    save_model_metrics(out)

    print("=== Step 6: generate plots ===")
    # Confusion matrices
    plot_confusion_matrix(out["y_test"], out["rf_y_pred"], model_name="RandomForest")
    plot_confusion_matrix(out["y_test"], out["log_y_pred"], model_name="LogisticRegression")

    # ROC curves
    plot_roc_curve(out["y_test"], out["rf_y_proba"][:, 1], model_name="RandomForest")
    plot_roc_curve(out["y_test"], out["log_y_proba"][:, 1], model_name="LogisticRegression")

    # Feature importance (Random Forest)
    plot_feature_importance(out["rf_model"], out["feature_names"])

    print("=== Step 7: COVID case-study analysis ===")
    run_covid_regime_analysis()
    run_covid_return_analysis()
    print("COVID analysis tables saved in results/covid/")

    print("Done: all results saved in the results/ and data/processed/ folders.")


if __name__ == "__main__":
    main()