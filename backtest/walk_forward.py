"""
Walk-forward temporal cross-validation harness.

PRD task: B9 (walk-forward backtesting harness) — temporal CV layer.
Status: Frozen once merged. Changes require Architect sign-off.

What this module does
---------------------
Given a fitted `EventProcess` and a historical DataFrame, produce a set of
out-of-sample predictions by repeatedly:

    1. Fitting the process on all matches with `date < t`
    2. Predicting every match with `date == t` (one matchday / window)
    3. Advancing `t` by `step_days` and repeating

This is the only honest way to measure model quality. Training and testing
on the same data produces meaningless (optimistic) metrics. Walk-forward
respects the arrow of time.

Two outputs:
  - `walk_forward()`: out-of-sample predictions from the model.
  - `baseline_predictions()`: out-of-sample predictions from a naive baseline.

The `backtest_report()` helper scores both and returns a comparison dict
suitable for the promotion gate (model must beat baseline on Brier and ECE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from backtest.metrics import evaluate_multiclass
from models.base import EventProcess, FixtureContext

# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PredictionRecord:
    """
    One out-of-sample prediction row.

    `probs` is a 1-D array of probabilities over the target market's classes.
    For match result, that's [P(home), P(draw), P(away)].
    For total goals O/U 2.5, that's [P(under), P(over)].
    """

    fixture_id: str
    kickoff_utc: pd.Timestamp
    home_team: str
    away_team: str
    market: str
    classes: tuple[str, ...]
    probs: np.ndarray
    outcome_index: int  # index into `classes`


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------

def walk_forward(
    process: EventProcess,
    historical: pd.DataFrame,
    *,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    step_days: int = 7,
    min_train_matches: int = 30,
    market: Literal["match_result", "total_goals_over_2_5"] = "match_result",
    rng_seed: int = 42,
) -> pd.DataFrame:
    """
    Produce out-of-sample predictions by walking forward through time.

    Parameters
    ----------
    process : EventProcess
        A fresh (unfitted) process instance. The harness calls `.fit()` on it
        repeatedly, once per window. Do NOT pass a pre-fitted instance.

    historical : pd.DataFrame
        Full historical data. Must contain at minimum:
          - date, home_team, away_team, home_goals, away_goals

    test_start : pd.Timestamp
        First date in the test window (inclusive). Matches on or after this
        date are never seen during fitting.

    test_end : pd.Timestamp
        Last date in the test window (inclusive).

    step_days : int
        How many days to advance between fits. Default 7 (weekly refit).

    min_train_matches : int
        Skip windows where fewer than this many matches are available for
        training. Prevents metrics dominated by tiny, unstable fits.

    market : str
        Which market to score. "match_result" (3-class) or
        "total_goals_over_2_5" (2-class).

    rng_seed : int
        Seed for the process's Monte-Carlo sampling, so backtests are
        reproducible.

    Returns
    -------
    pd.DataFrame
        One row per (fixture, market) with columns:
          fixture_id, kickoff_utc, home_team, away_team, market,
          p_<class>, ..., outcome_index, outcome_label, coverage
    """
    _validate_historical(historical)
    _validate_window(test_start, test_end, step_days)

    historical = historical.copy()
    historical["date"] = pd.to_datetime(historical["date"])

    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)

    # Fix the RNG for the duration of the backtest so results are reproducible.
    rng = np.random.default_rng(seed=rng_seed)
    original_state = np.random.get_state()
    np.random.seed(rng.integers(0, 2**32 - 1))

    rows: list[dict] = []

    try:
        current = test_start
        while current <= test_end:
            train_df = historical[historical["date"] < current]
            if len(train_df) < min_train_matches:
                current = current + pd.Timedelta(days=step_days)
                continue

            # Fit a fresh copy. Cloning via __class__ + same params keeps the
            # harness agnostic to which process it's walking.
            fitted = process.__class__(**getattr(process, "_init_kwargs", {}))
            if not hasattr(fitted, "_init_kwargs"):
                fitted = process.__class__()
            fitted.fit(train_df)

            test_df = historical[
                (historical["date"] >= current)
                & (historical["date"] < current + pd.Timedelta(days=step_days))
            ]
            for _, match in test_df.iterrows():
                fixture = FixtureContext(
                    fixture_id=str(match.get("fixture_id", f"{match['home_team']}-{match['away_team']}-{match['date'].date()}")),
                    league=str(match.get("league", "UNKNOWN")),
                    season=str(match.get("season", "UNKNOWN")),
                    kickoff_utc=pd.Timestamp(match["date"]).to_pydatetime(),
                    home_team=str(match["home_team"]),
                    away_team=str(match["away_team"]),
                    referee=match.get("referee"),
                )

                result = fitted.predict_distribution(fixture)
                probs, classes, outcome_index, outcome_label = _project_to_market(
                    result, match, market
                )
                row = {
                    "fixture_id": fixture.fixture_id,
                    "kickoff_utc": fixture.kickoff_utc,
                    "home_team": fixture.home_team,
                    "away_team": fixture.away_team,
                    "market": market,
                    "outcome_index": outcome_index,
                    "outcome_label": outcome_label,
                    "coverage": result.coverage.value,
                }
                for i, cls in enumerate(classes):
                    row[f"p_{cls}"] = float(probs[i])
                rows.append(row)

            current = current + pd.Timedelta(days=step_days)
    finally:
        np.random.set_state(original_state)

    if not rows:
        raise ValueError(
            f"No predictions produced. Check test_start/test_end window "
            f"({test_start} .. {test_end}) and min_train_matches={min_train_matches}."
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def baseline_predictions(
    historical: pd.DataFrame,
    *,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    market: Literal["match_result", "total_goals_over_2_5"] = "match_result",
) -> pd.DataFrame:
    """
    Naive baseline: predict the training-set class frequencies for every
    fixture in the test window.

    This is the bar the model must beat. If a Dixon-Coles model can't beat
    "predict the historical base rates", something is wrong.
    """
    _validate_historical(historical)
    historical = historical.copy()
    historical["date"] = pd.to_datetime(historical["date"])

    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)

    train = historical[historical["date"] < test_start]
    if train.empty:
        raise ValueError("Baseline: no training data before test_start")
    test = historical[(historical["date"] >= test_start) & (historical["date"] <= test_end)]

    if market == "match_result":
        classes = ("home", "draw", "away")
        base_probs = np.array([
            float((train["home_goals"] > train["away_goals"]).mean()),
            float((train["home_goals"] == train["away_goals"]).mean()),
            float((train["home_goals"] < train["away_goals"]).mean()),
        ])
        outcomes = _result_outcomes(test)
    elif market == "total_goals_over_2_5":
        classes = ("under", "over")
        base_probs = np.array([
            float(((train["home_goals"] + train["away_goals"]) < 2.5).mean()),
            float(((train["home_goals"] + train["away_goals"]) > 2.5).mean()),
        ])
        outcomes = _over_under_outcomes(test)
    else:
        raise ValueError(f"Unknown market: {market}")

    base_probs = base_probs / base_probs.sum()  # guard against rounding

    rows = []
    for i, (_, match) in enumerate(test.iterrows()):
        row = {
            "fixture_id": str(match.get("fixture_id", f"baseline-{i}")),
            "kickoff_utc": pd.Timestamp(match["date"]).to_pydatetime(),
            "home_team": str(match["home_team"]),
            "away_team": str(match["away_team"]),
            "market": market,
            "outcome_index": int(outcomes[i]),
            "outcome_label": classes[int(outcomes[i])],
            "coverage": "BASELINE",
        }
        for j, cls in enumerate(classes):
            row[f"p_{cls}"] = float(base_probs[j])
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Comparison report
# ---------------------------------------------------------------------------

def backtest_report(
    model_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """
    Score model and baseline predictions, return comparison.

    Returns:
        {
            "model":    {"brier": ..., "log_loss": ..., "ece": ..., "n": ...},
            "baseline": {"brier": ..., "log_loss": ..., "ece": ..., "n": ...},
            "delta":    {"brier": ..., "log_loss": ..., "ece": ...},
        }

    `delta` = model − baseline. Negative delta on Brier and log loss means the
    model wins. For ECE, lower absolute value wins (reported as signed delta
    with a note in the PRD on how to read it).
    """
    model_metrics = _score_dataframe(model_df)
    baseline_metrics = _score_dataframe(baseline_df)
    return {
        "model": model_metrics,
        "baseline": baseline_metrics,
        "delta": {
            "brier": model_metrics["brier"] - baseline_metrics["brier"],
            "log_loss": model_metrics["log_loss"] - baseline_metrics["log_loss"],
            "ece": model_metrics["ece"] - baseline_metrics["ece"],
        },
    }


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _validate_historical(df: pd.DataFrame) -> None:
    required = {"date", "home_team", "away_team", "home_goals", "away_goals"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Historical DataFrame missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Historical DataFrame is empty")


def _validate_window(start: pd.Timestamp, end: pd.Timestamp, step_days: int) -> None:
    if pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError(f"test_start ({start}) must be <= test_end ({end})")
    if step_days < 1:
        raise ValueError(f"step_days must be >= 1, got {step_days}")


def _project_to_market(
    result,
    match: pd.Series,
    market: str,
) -> tuple[np.ndarray, tuple[str, ...], int, str]:
    """Project a DistributionResult onto the requested market's classes."""
    samples = result.samples
    if market == "match_result":
        home = samples[:, 0]
        away = samples[:, 1]
        p_home = float((home > away).mean())
        p_draw = float((home == away).mean())
        p_away = float((home < away).mean())
        probs = np.array([p_home, p_draw, p_away])
        probs = probs / probs.sum()
        classes = ("home", "draw", "away")
        actual = _result_index(match)
        return probs, classes, actual, classes[actual]

    if market == "total_goals_over_2_5":
        total = samples[:, 0] + samples[:, 1]
        p_under = float((total < 2.5).mean())
        p_over = float((total > 2.5).mean())
        probs = np.array([p_under, p_over])
        probs = probs / probs.sum()
        classes = ("under", "over")
        actual = 0 if (match["home_goals"] + match["away_goals"]) < 2.5 else 1
        return probs, classes, actual, classes[actual]

    raise ValueError(f"Unknown market: {market}")


def _result_index(match: pd.Series) -> int:
    h, a = match["home_goals"], match["away_goals"]
    if h > a:
        return 0
    if h == a:
        return 1
    return 2


def _result_outcomes(df: pd.DataFrame) -> np.ndarray:
    return np.array([_result_index(row) for _, row in df.iterrows()], dtype=int)


def _over_under_outcomes(df: pd.DataFrame) -> np.ndarray:
    return np.array(
        [0 if (row["home_goals"] + row["away_goals"]) < 2.5 else 1 for _, row in df.iterrows()],
        dtype=int,
    )


def _score_dataframe(df: pd.DataFrame) -> dict[str, float]:
    """Convert a predictions DataFrame into a probs matrix and score it."""
    p_cols = [c for c in df.columns if c.startswith("p_")]
    p_cols.sort(key=lambda c: _class_order(c))
    probs = df[p_cols].to_numpy(dtype=float)
    outcomes = df["outcome_index"].to_numpy(dtype=int)
    metrics = evaluate_multiclass(probs, outcomes)
    metrics["n"] = float(len(df))
    return metrics


def _class_order(col: str) -> int:
    order = {"p_home": 0, "p_draw": 1, "p_away": 2, "p_under": 0, "p_over": 1}
    return order.get(col, 99)
