"""
Evaluation metrics for the Oracle backtest harness.

PRD task: B9 (walk-forward backtesting harness) — metric layer.
Status: Frozen once merged. Changes require Architect sign-off.

All functions operate on arrays of shape (n_samples, n_classes):

- `probs[i, c]` is the predicted probability that sample i belongs to class c.
- `outcomes[i]` is the true class index for sample i (0 <= outcome < n_classes).
- Rows of `probs` MUST sum to 1.0 (within floating-point tolerance).

Metrics:

- Brier score: mean squared error of probabilities. Lower is better.
  Range: [0, 1] for binary classification; [0, 2] for multiclass.

- Log loss: cross-entropy between predicted probabilities and true labels.
  Lower is better. Range: [0, +inf). Perfect predictions -> 0.

- Expected Calibration Error (ECE): weighted average gap between predicted
  confidence and observed accuracy, binned by confidence. Lower is better.
  Range: [0, 1]. ECE < 0.05 is the MVP gate (PRD §2.3).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate(probs: np.ndarray, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coerce inputs to numpy, validate shapes and probability sums."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)

    if probs.ndim != 2:
        raise ValueError(f"probs must be 2-D (n_samples, n_classes), got shape {probs.shape}")
    if outcomes.ndim != 1:
        raise ValueError(f"outcomes must be 1-D (n_samples,), got shape {outcomes.shape}")
    if probs.shape[0] != outcomes.shape[0]:
        raise ValueError(
            f"probs and outcomes length mismatch: {probs.shape[0]} vs {outcomes.shape[0]}"
        )
    if probs.shape[0] == 0:
        raise ValueError("Empty input: need at least one sample")

    if (probs < 0).any():
        raise ValueError("probs contains negative values")
    if (outcomes < 0).any() or (outcomes >= probs.shape[1]).any():
        raise ValueError(
            f"outcomes must be in [0, {probs.shape[1] - 1}], got "
            f"min={outcomes.min()}, max={outcomes.max()}"
        )

    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        bad = np.where(~np.isclose(row_sums, 1.0, atol=1e-6))[0]
        raise ValueError(
            f"Each row of probs must sum to 1.0. Offending rows: {bad[:5].tolist()}..."
        )

    return probs, outcomes


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """
    Multiclass Brier score.

    Brier = (1/n) * sum_i sum_c (p_{i,c} - y_{i,c})^2

    where y_{i,c} = 1 if outcome_i == c else 0.

    Lower is better. Range: [0, 2] for multiclass.
    Perfect predictions -> 0.
    """
    probs, outcomes = _validate(probs, outcomes)
    n_samples, n_classes = probs.shape
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n_samples), outcomes] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def log_loss(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-15) -> float:
    """
    Multiclass log loss (cross-entropy).

    LogLoss = -(1/n) * sum_i ln(p_{i, outcome_i})

    Probabilities are clipped to [eps, 1-eps] to avoid log(0).

    Lower is better. Range: [0, +inf). Perfect predictions -> 0.
    """
    probs, outcomes = _validate(probs, outcomes)
    n_samples = probs.shape[0]
    clipped = np.clip(probs[np.arange(n_samples), outcomes], eps, 1.0 - eps)
    return float(-np.mean(np.log(clipped)))


def expected_calibration_error(
    probs: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error (multiclass, top-class confidence).

    For each sample, take the predicted class (argmax) and its confidence
    (max probability). Bin samples by confidence into `n_bins` equal-width
    bins over [0, 1]. For each bin:

        acc_b = accuracy of predictions in bin b
        conf_b = mean confidence of predictions in bin b

    ECE = sum_b (n_b / n) * |acc_b - conf_b|

    Lower is better. Range: [0, 1]. ECE < 0.05 is the MVP gate.
    """
    probs, outcomes = _validate(probs, outcomes)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == outcomes).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize returns bin index in [0, n_bins]; clip the top edge into the last bin
    bin_indices = np.clip(np.digitize(confidences, bin_edges[1:-1]), 0, n_bins - 1)

    ece = 0.0
    n = len(confidences)
    for b in range(n_bins):
        mask = bin_indices == b
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        acc_b = float(correct[mask].mean())
        conf_b = float(confidences[mask].mean())
        ece += (n_b / n) * abs(acc_b - conf_b)

    return float(ece)


# ---------------------------------------------------------------------------
# Convenience: evaluate all metrics at once
# ---------------------------------------------------------------------------

def evaluate_multiclass(
    probs: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """
    Compute Brier, log loss, and ECE in one call.

    Returns a dict suitable for logging, model registry metadata, and
    promotion-gate comparisons against a baseline.
    """
    return {
        "brier": brier_score(probs, outcomes),
        "log_loss": log_loss(probs, outcomes),
        "ece": expected_calibration_error(probs, outcomes, n_bins=n_bins),
        "n_samples": float(len(outcomes)),
    }