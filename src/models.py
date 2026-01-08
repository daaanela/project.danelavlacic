from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# Paths
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR = RESULTS_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_ml_dataset() -> pd.DataFrame:
    """Load the final feature + label dataset."""
    df = pd.read_parquet(PROCESSED_DIR / "ml_dataset.parquet")
    df = df.sort_index()
    return df


def temporal_train_test_split(
    df: pd.DataFrame, split_date: str = "2019-01-01"
):
    """
    Split the dataset in time: all dates before split_date = train,
    all dates on/after split_date = test.
    """
    train = df.loc[df.index < split_date].copy()
    test = df.loc[df.index >= split_date].copy()

    X_train = train.drop(columns=["regime"])
    y_train = train["regime"].astype(int)

    X_test = test.drop(columns=["regime"])
    y_test = test["regime"].astype(int)

    return X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Compute standard classification metrics for a fitted model.
    Returns a dictionary. 
    """
    y_pred = model.predict(X_test)

    # Some models (like Logistic Regression) support predict_proba
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test, y_proba)
    else:
        y_proba = None
        roc = np.nan

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc,
        "confusion_matrix": cm,
    }


def run_baseline_models():
    """
    Train baseline models (Logistic Regression & Random Forest)
    on the ML dataset, and return their predictions and metadata.
    """

    # Load dataset
    df = pd.read_parquet("data/processed/ml_dataset.parquet")

    feature_names = [c for c in df.columns if c != "regime"]

    X = df[feature_names].values
    y = df["regime"].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # --- Logistic Regression ---
    log_model = LogisticRegression(max_iter=1000)
    log_model.fit(X_train, y_train)

    log_y_pred = log_model.predict(X_test)
    log_y_proba = log_model.predict_proba(X_test)   # <-- IMPORTANT: keep BOTH columns

    # --- Random Forest ---
    rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_model.fit(X_train, y_train)

    rf_y_pred = rf_model.predict(X_test)
    rf_y_proba = rf_model.predict_proba(X_test)    # <-- BOTH columns

    # Return everything expected by tests
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "rf_model": rf_model,
        "log_model": log_model,
        "rf_y_pred": rf_y_pred,
        "log_y_pred": log_y_pred,
        "rf_y_proba": rf_y_proba,
        "log_y_proba": log_y_proba,
        "feature_names": feature_names,
    }