"""
Unit tests for backtest/metrics.py.

Every metric is verified against a hand-computed value on a tiny example,
so a regression in the implementation (not just a change in output) will
be caught.

PRD task: B9 (walk-forward backtesting harness) — metric verification.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from backtest.metrics import (
    brier_score,
    evaluate_multiclass,
    expected_calibration_error,
    log_loss,
)

# ---------------------------------------------------------------------------
# Brier score
# ---------------------------------------------------------------------------

class TestBrierScore:
    def test_perfect_predictions(self) -> None:
        # Three samples, three classes, all predictions exactly correct.
        probs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        outcomes = np.array([0, 1, 2])
        assert brier_score(probs, outcomes) == pytest.approx(0.0)

    def test_known_value(self) -> None:
        # Single sample, three classes.
        # Probs: [0.7, 0.2, 0.1], truth: class 0.
        # Squared error = (0.7-1)^2 + (0.2-0)^2 + (0.1-0)^2
        #               = 0.09 + 0.04 + 0.01 = 0.14
        probs = np.array([[0.7, 0.2, 0.1]])
        outcomes = np.array([0])
        assert brier_score(probs, outcomes) == pytest.approx(0.14)

    def test_two_samples_average(self) -> None:
        # Sample 1: [0.7, 0.2, 0.1] truth 0 -> 0.14 (from above)
        # Sample 2: [0.1, 0.8, 0.1] truth 1 -> (0.1-0)^2 + (0.8-1)^2 + (0.1-0)^2
        #                                     = 0.01 + 0.04 + 0.01 = 0.06
        # Mean = (0.14 + 0.06) / 2 = 0.10
        probs = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.1, 0.8, 0.1],
            ]
        )
        outcomes = np.array([0, 1])
        assert brier_score(probs, outcomes) == pytest.approx(0.10)

    def test_worst_case(self) -> None:
        # Confident wrong prediction: 100% on class 1, truth is class 0.
        # Squared error = (0-1)^2 + (1-0)^2 + (0-0)^2 = 2.0
        probs = np.array([[0.0, 1.0, 0.0]])
        outcomes = np.array([0])
        assert brier_score(probs, outcomes) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Log loss
# ---------------------------------------------------------------------------

class TestLogLoss:
    def test_perfect_predictions(self) -> None:
        # Probability of true class is 1.0 -> -log(1) = 0.
        probs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        outcomes = np.array([0, 1])
        assert log_loss(probs, outcomes) == pytest.approx(0.0)

    def test_known_value(self) -> None:
        # Single sample, probability of true class = 0.8 -> -ln(0.8) = 0.2231...
        probs = np.array([[0.8, 0.1, 0.1]])
        outcomes = np.array([0])
        assert log_loss(probs, outcomes) == pytest.approx(-math.log(0.8))

    def test_two_samples_average(self) -> None:
        # Sample 1: prob true = 0.8 -> -ln(0.8)
        # Sample 2: prob true = 0.5 -> -ln(0.5)
        # Mean = (-ln(0.8) - ln(0.5)) / 2 = (-(ln(0.8) + ln(0.5))) / 2
        probs = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.3, 0.5, 0.2],
            ]
        )
        outcomes = np.array([0, 1])
        expected = (-(math.log(0.8) + math.log(0.5))) / 2
        assert log_loss(probs, outcomes) == pytest.approx(expected)

    def test_clipping_handles_zero(self) -> None:
        # If true-class probability is 0, clipping to eps means we get -ln(eps),
        # a large but finite number. Must not return +inf.
        probs = np.array([[0.0, 1.0, 0.0]])
        outcomes = np.array([0])
        result = log_loss(probs, outcomes)
        assert math.isfinite(result)
        assert result > 30.0  # -ln(1e-15) ≈ 34.5


# ---------------------------------------------------------------------------
# Expected Calibration Error
# ---------------------------------------------------------------------------

class TestExpectedCalibrationError:
    def test_perfectly_calibrated(self) -> None:
        # 10 samples, each 100% confident, all correct.
        # Bin [0.9, 1.0] has acc=1.0, conf=1.0 -> |1-1|=0.
        # ECE = 0.
        probs = np.tile([1.0, 0.0], (10, 1))
        outcomes = np.zeros(10, dtype=int)
        assert expected_calibration_error(probs, outcomes, n_bins=10) == pytest.approx(0.0)

    def test_fully_miscalibrated(self) -> None:
        # 10 samples, each says 100% on class 0, all are actually class 1.
        # Bin [0.9, 1.0] has acc=0.0, conf=1.0 -> |0-1|=1.
        # All 10 samples in that bin -> ECE = 1.0.
        probs = np.tile([1.0, 0.0], (10, 1))
        outcomes = np.ones(10, dtype=int)
        assert expected_calibration_error(probs, outcomes, n_bins=10) == pytest.approx(1.0)

    def test_known_half_miscalibration(self) -> None:
        # 10 samples, each 100% confident on class 0, half correct.
        # Bin [0.9, 1.0] has acc=0.5, conf=1.0 -> |0.5-1.0| = 0.5.
        # All in one bin -> ECE = 0.5.
        probs = np.tile([1.0, 0.0], (10, 1))
        outcomes = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        assert expected_calibration_error(probs, outcomes, n_bins=10) == pytest.approx(0.5)

    def test_empty_bins_are_skipped(self) -> None:
        # All samples in bin [0.9, 1.0]. Other 9 bins empty.
        # ECE should equal the single-bin contribution, not NaN or 0.
        probs = np.array([[0.95, 0.05], [0.95, 0.05]])
        outcomes = np.array([0, 0])  # both correct
        # Bin for conf 0.95 -> acc=1.0, conf=0.95 -> |1-0.95| = 0.05
        assert expected_calibration_error(probs, outcomes, n_bins=10) == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

class TestValidation:
    def test_1d_probs_rejected(self) -> None:
        with pytest.raises(ValueError, match="probs must be 2-D"):
            brier_score(np.array([0.5, 0.5]), np.array([0]))

    def test_2d_outcomes_rejected(self) -> None:
        with pytest.raises(ValueError, match="outcomes must be 1-D"):
            brier_score(np.array([[0.5, 0.5]]), np.array([[0]]))

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="length mismatch"):
            brier_score(np.array([[0.5, 0.5]]), np.array([0, 1]))

    def test_empty_input_rejected(self) -> None:
        with pytest.raises(ValueError, match="Empty input"):
            brier_score(np.zeros((0, 3)), np.array([], dtype=int))

    def test_negative_probs_rejected(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            brier_score(np.array([[1.1, -0.1]]), np.array([0]))

    def test_outcome_out_of_range_rejected(self) -> None:
        with pytest.raises(ValueError, match="outcomes must be in"):
            brier_score(np.array([[0.5, 0.5]]), np.array([5]))

    def test_probs_not_summing_to_one_rejected(self) -> None:
        with pytest.raises(ValueError, match="must sum to 1.0"):
            brier_score(np.array([[0.3, 0.3]]), np.array([0]))

    def test_bad_n_bins_rejected(self) -> None:
        probs = np.array([[0.5, 0.5]])
        outcomes = np.array([0])
        with pytest.raises(ValueError, match="n_bins must be"):
            expected_calibration_error(probs, outcomes, n_bins=0)


# ---------------------------------------------------------------------------
# evaluate_multiclass consistency
# ---------------------------------------------------------------------------

class TestEvaluateMulticlass:
    def test_returns_all_three_metrics(self) -> None:
        probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        outcomes = np.array([0, 1])
        result = evaluate_multiclass(probs, outcomes)

        assert set(result.keys()) == {"brier", "log_loss", "ece", "n_samples"}
        assert result["n_samples"] == 2.0

    def test_matches_individual_functions(self) -> None:
        probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        outcomes = np.array([0, 1])
        result = evaluate_multiclass(probs, outcomes)

        assert result["brier"] == pytest.approx(brier_score(probs, outcomes))
        assert result["log_loss"] == pytest.approx(log_loss(probs, outcomes))
        assert result["ece"] == pytest.approx(expected_calibration_error(probs, outcomes))
