"""
Evaluation utilities for the market-regime classification project.

This module takes the outputs of `run_baseline_models` and:
- computes accuracy / precision / recall / F1 / ROC-AUC,
- builds one summary table for both models,
- saves it to results/tables/model_metrics.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)

# === Paths ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"      
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def save_model_metrics(out: dict) -> pd.DataFrame:
    """
    Compute and save evaluation metrics based on the outputs of `run_baseline_models`.

    Args:
        out: dictionary returned by `run_baseline_models` in src/models.py.
             Must contain keys:
             - "y_test"
             - "log_y_pred", "log_y_proba"
             - "rf_y_pred",  "rf_y_proba"

    Returns:
        Pandas DataFrame with one row per model and the main metrics.
    """
    y_test = out["y_test"]

    rows = []
    # (human-readable name, key for y_pred in `out`, key for y_proba in `out`)
    configs = [
        ("LogisticRegression", "log_y_pred", "log_y_proba"),
        ("RandomForest", "rf_y_pred", "rf_y_proba"),
    ]

    for model_name, pred_key, proba_key in configs:
        y_pred = out[pred_key]
        y_proba = out[proba_key][:, 1]  # take probability of class 1 (Stress)

        # Basic metrics
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="binary", zero_division=0
        )
        roc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)

        rows.append(
            {
                "model": model_name,
                "accuracy": acc,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "roc_auc": roc,
                # store confusion matrix as a simple Python list for the CSV
                "confusion_matrix": cm.tolist(),
            }
        )

    df = pd.DataFrame(rows)
    out_path = TABLES_DIR / "model_metrics.csv"
    df.to_csv(out_path, index=False)

    print(f"Saved model metrics to {out_path}")
    return df

def save_data_previews() -> None:
    """
    Export CSV previews of the main processed datasets to results/tables.

    It creates:
    - results/tables/returns_preview.csv
    - results/tables/features_preview.csv
    - results/tables/ml_preview.csv

    Each file contains the full dataset in CSV format, so that the TA can
    inspect the structure without dealing with Parquet.
    """
    files = [
        ("returns.parquet", "returns_preview.csv"),
        ("features.parquet", "features_preview.csv"),
        ("ml_dataset.parquet", "ml_preview.csv"),
    ]

    for parquet_name, csv_name in files:
        parquet_path = DATA_DIR / parquet_name
        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)

            # turn the index into a normal column
            df = df.reset_index()

            out_path = TABLES_DIR / csv_name
            df.to_csv(out_path, index=False)
            print(f"Saved data preview to {out_path}")
        else:
            print(f"Warning: {parquet_path} not found, skipping {csv_name}.")
    

