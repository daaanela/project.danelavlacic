"""
Tests for the modelling stage (supervised learning).

We test that:
1. run_baseline_models() runs end-to-end without crashing.
2. The returned dictionary has all the expected components.
3. The Random Forest model achieves reasonable accuracy on the test set.
4. The predicted probabilities are valid (between 0 and 1, and rows sum to 1).
"""

import os
import sys
import numpy as np
from sklearn.metrics import accuracy_score



# Make sure Python can find the "src" package when tests are run with pytest.

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models import run_baseline_models  # type: ignore


def test_models_run_and_structure():
    """
    Run the baseline models and check that the returned object
    has the expected structure (keys and basic shapes).
    """
    out = run_baseline_models()

    # It should be a dictionary
    assert isinstance(out, dict), "run_baseline_models() should return a dict."

    # Expected keys (based on how we use `out` in visualization)
    expected_keys = {
        "X_train",
        "X_test",
        "y_train",
        "y_test",
        "rf_model",
        "log_model",
        "rf_y_pred",
        "log_y_pred",
        "rf_y_proba",
        "log_y_proba",
        "feature_names",
    }

    missing = expected_keys.difference(out.keys())
    assert not missing, f"run_baseline_models() is missing keys: {missing}"

    X_train = out["X_train"]
    X_test = out["X_test"]
    y_train = out["y_train"]
    y_test = out["y_test"]

    # Basic shape consistency checks
    assert X_train.shape[0] == len(y_train), "X_train and y_train length mismatch."
    assert X_test.shape[0] == len(y_test), "X_test and y_test length mismatch."

    # Feature dimensions should match between train and test
    assert (
        X_train.shape[1] == X_test.shape[1]
    ), "Train and test feature dimensions differ."

    # There should be at least a few hundred samples
    assert X_train.shape[0] > 500, "Too few training samples."
    assert X_test.shape[0] > 100, "Too few test samples."


def test_random_forest_reasonable_accuracy():
    """
    The Random Forest model should achieve a reasonable accuracy
    on the test set. We don't expect perfection, but something
    clearly better than random guessing.

    Here we require accuracy >= 0.85.
    """
    out = run_baseline_models()

    y_test = out["y_test"]
    rf_y_pred = out["rf_y_pred"]

    acc = accuracy_score(y_test, rf_y_pred)

    assert (
        acc >= 0.85
    ), f"Random Forest test accuracy too low: {acc:.3f} (expected >= 0.85)."


def test_probability_outputs_valid():
    """
    Check that predicted probabilities from both models are valid:

    - All probabilities are between 0 and 1.
    - For each sample, the probabilities across classes sum to 1 (up to tolerance).
    """
    out = run_baseline_models()

    rf_proba = out["rf_y_proba"]
    log_proba = out["log_y_proba"]

    for proba, name in [(rf_proba, "RandomForest"), (log_proba, "LogisticRegression")]:
        # Values should be in [0, 1]
        assert np.all(proba >= 0) and np.all(
            proba <= 1
        ), f"{name} probabilities not in [0, 1]."

        # Rows should sum to 1 (for binary classification, two columns)
        row_sums = proba.sum(axis=1)
        assert np.allclose(
            row_sums, 1.0, atol=1e-6
        ), f"{name} probability rows do not sum to 1."