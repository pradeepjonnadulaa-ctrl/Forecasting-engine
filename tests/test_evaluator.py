"""
tests/test_evaluator.py
-----------------------
Unit tests for the evaluator module.
Run:  pytest tests/ -v

Having tests in your portfolio is RARE and highly impressive to interviewers.
Author: Pradeep Jonnadula
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluator import rmse, mae, mape, directional_accuracy, compute_all_metrics


# ─── FIXTURES ─────────────────────────────────────────────────────────────────
@pytest.fixture
def perfect_predictions():
    """Actual and predicted are identical — all metrics should be 0."""
    actual    = np.array([100.0, 102.0, 105.0, 103.0, 107.0])
    predicted = np.array([100.0, 102.0, 105.0, 103.0, 107.0])
    return actual, predicted


@pytest.fixture
def sample_predictions():
    """Realistic predictions with small errors."""
    np.random.seed(42)
    actual    = np.cumsum(np.random.randn(50)) + 150
    predicted = actual + np.random.randn(50) * 1.5   # ±$1.5 noise
    return actual, predicted


# ─── RMSE TESTS ──────────────────────────────────────────────────────────────
class TestRMSE:
    def test_perfect_forecast_is_zero(self, perfect_predictions):
        actual, predicted = perfect_predictions
        assert rmse(actual, predicted) == 0.0

    def test_rmse_is_non_negative(self, sample_predictions):
        actual, predicted = sample_predictions
        assert rmse(actual, predicted) >= 0

    def test_rmse_increases_with_error(self):
        actual     = np.array([100.0, 100.0, 100.0])
        small_err  = np.array([101.0, 101.0, 101.0])   # off by 1
        large_err  = np.array([110.0, 110.0, 110.0])   # off by 10
        assert rmse(actual, small_err) < rmse(actual, large_err)

    def test_rmse_known_value(self):
        # RMSE([0,0], [3,4]) = sqrt((9+16)/2) = sqrt(12.5) ≈ 3.536
        actual    = np.array([0.0, 0.0])
        predicted = np.array([3.0, 4.0])
        assert abs(rmse(actual, predicted) - 3.5355) < 0.001


# ─── MAE TESTS ───────────────────────────────────────────────────────────────
class TestMAE:
    def test_perfect_forecast_is_zero(self, perfect_predictions):
        actual, predicted = perfect_predictions
        assert mae(actual, predicted) == 0.0

    def test_mae_is_non_negative(self, sample_predictions):
        actual, predicted = sample_predictions
        assert mae(actual, predicted) >= 0

    def test_mae_less_than_rmse_for_heterogeneous_errors(self):
        # When errors are unequal, MAE <= RMSE (Jensen's inequality)
        actual    = np.array([100.0, 100.0, 100.0])
        predicted = np.array([101.0, 100.0, 105.0])   # one big error
        assert mae(actual, predicted) <= rmse(actual, predicted)


# ─── MAPE TESTS ──────────────────────────────────────────────────────────────
class TestMAPE:
    def test_perfect_forecast_is_zero(self, perfect_predictions):
        actual, predicted = perfect_predictions
        assert mape(actual, predicted) == 0.0

    def test_mape_is_percentage(self, sample_predictions):
        actual, predicted = sample_predictions
        # For realistic stock data, MAPE should be between 0 and 100%
        result = mape(actual, predicted)
        assert 0 <= result <= 100

    def test_mape_known_value(self):
        # 10% error on every prediction → MAPE = 10%
        actual    = np.array([100.0, 200.0, 300.0])
        predicted = np.array([110.0, 220.0, 330.0])   # exactly 10% over
        assert abs(mape(actual, predicted) - 10.0) < 0.001

    def test_mape_ignores_zero_actuals(self):
        # Zero in actual would cause division by zero — our implementation masks it
        actual    = np.array([0.0, 100.0, 200.0])
        predicted = np.array([1.0, 110.0, 210.0])
        # Should not raise ZeroDivisionError
        result = mape(actual, predicted)
        assert result >= 0


# ─── DIRECTIONAL ACCURACY TESTS ──────────────────────────────────────────────
class TestDirectionalAccuracy:
    def test_perfect_direction_is_100(self):
        # Actual and predicted both go up and down in same direction
        actual    = np.array([100.0, 102.0, 101.0, 105.0, 103.0])
        predicted = np.array([100.0, 101.5, 100.5, 104.0, 102.0])  # same direction
        assert directional_accuracy(actual, predicted) == 100.0

    def test_opposite_direction_is_zero(self):
        actual    = np.array([100.0, 105.0, 110.0, 115.0])   # always up
        predicted = np.array([100.0,  95.0,  90.0,  85.0])   # always down
        assert directional_accuracy(actual, predicted) == 0.0

    def test_random_chance_near_50(self):
        # Random predictions should have ~50% directional accuracy
        np.random.seed(0)
        n         = 1000
        actual    = np.cumsum(np.random.randn(n)) + 100
        predicted = np.random.randn(n) * actual.std() + actual.mean()
        acc       = directional_accuracy(actual, predicted)
        # Should be between 40% and 60% for large n
        assert 35 <= acc <= 65


# ─── COMPUTE_ALL_METRICS TESTS ────────────────────────────────────────────────
class TestComputeAllMetrics:
    def test_returns_dict_with_required_keys(self, sample_predictions):
        actual, predicted = sample_predictions
        result = compute_all_metrics(actual, predicted, "TestModel")
        required_keys = ["model", "RMSE", "MAE", "MAPE (%)", "Dir. Acc (%)", "n_samples"]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_n_samples_correct(self, sample_predictions):
        actual, predicted = sample_predictions
        result = compute_all_metrics(actual, predicted, "TestModel")
        assert result["n_samples"] == len(actual)

    def test_model_name_stored(self, sample_predictions):
        actual, predicted = sample_predictions
        result = compute_all_metrics(actual, predicted, "MyModel")
        assert result["model"] == "MyModel"
