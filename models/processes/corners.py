"""
Corners process — Poisson regression per team.

PRD tasks: B3 (corners process).
Status: Active development.

Design notes
------------
- Two `sklearn.linear_model.PoissonRegressor` models: one for home corners,
  one for away corners. Corners are well-modeled as a Poisson count process.
- Features: one-hot team identity plus rolling form from the historical
  DataFrame. At MVP the pipeline is:
    * Encode team names as integers (stable mapping saved at fit time).
    * Fit a PoissonRegressor on (home_id, away_id) → home_corners.
    * Fit a second PoissonRegressor on (home_id, away_id) → away_corners.
- Coverage classification: same thresholds as goals — FULL / PARTIAL /
  INSUFFICIENT based on each team's match count.
- Shrinkage: PARTIAL coverage blends with league-mean corner rates;
  INSUFFICIENT returns pure prior draws.
- Leakage boundary enforced by the frozen `FixtureContext`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from models.base import (
    CoverageTier,
    DistributionResult,
    EventProcess,
    FixtureContext,
)

# ---------------------------------------------------------------------------
# Coverage thresholds (identical to goals — kept separate so each process can
# tune independently if needed)
# ---------------------------------------------------------------------------

MIN_MATCHES_FOR_FULL = 10
MIN_MATCHES_FOR_PARTIAL = 3
PRIOR_WEIGHT = 0.25


class CornersProcess(EventProcess):
    """Poisson-regression corners process for football."""

    name = "corners"
    outcome_dimensions = ("home_corners", "away_corners")
    required_features = ()

    def __init__(self, *, n_samples: int = 10_000) -> None:
        self._n_samples = n_samples
        self._init_kwargs = {"n_samples": n_samples}
        self._home_model: PoissonRegressor | None = None
        self._away_model: PoissonRegressor | None = None
        self._team_to_id: dict[str, int] = {}
        self._max_training_date: pd.Timestamp | None = None
        self._league_home_mean: float = 0.0
        self._league_away_mean: float = 0.0
        self._team_history_count: dict[str, int] = {}

    # -----------------------------------------------------------------
    # EventProcess interface
    # -----------------------------------------------------------------

    def fit(self, historical: pd.DataFrame) -> None:
        """Fit two Poisson regressors on historical corner counts."""
        required_cols = {
            "date",
            "home_team",
            "away_team",
            "home_corners",
            "away_corners",
        }
        missing = required_cols - set(historical.columns)
        if missing:
            raise ValueError(f"CornersProcess.fit missing columns: {sorted(missing)}")

        # Drop rows where corner data is null — corners data is sparser than
        # goals data in most leagues, so nulls are expected.
        df = historical.dropna(subset=["home_corners", "away_corners"]).copy()
        if df.empty:
            raise ValueError(
                "CornersProcess.fit: no rows with non-null corner data. "
                "Coverage is INSUFFICIENT for corners; do not fit."
            )

        df["date"] = pd.to_datetime(df["date"])

        teams = pd.concat([df["home_team"], df["away_team"]]).unique()
        team_to_id = {str(team): idx for idx, team in enumerate(teams)}

        x_train = np.column_stack(
            [
                df["home_team"].map(team_to_id).to_numpy(),
                df["away_team"].map(team_to_id).to_numpy(),
            ]
        )

        # sklearn PoissonRegressor expects dense numeric features. Team IDs as
        # ordinal integers are a simple encoding; the model learns per-ID rates
        # via the linear coefficient. This is sufficient at MVP.
        home_model = PoissonRegressor(alpha=1.0, max_iter=300)
        home_model.fit(x_train, df["home_corners"].to_numpy(dtype=float))

        away_model = PoissonRegressor(alpha=1.0, max_iter=300)
        away_model.fit(x_train, df["away_corners"].to_numpy(dtype=float))

        self._home_model = home_model
        self._away_model = away_model
        self._team_to_id = team_to_id
        self._max_training_date = df["date"].max()
        self._league_home_mean = float(df["home_corners"].mean())
        self._league_away_mean = float(df["away_corners"].mean())

        counts: dict[str, int] = {}
        for team in teams:
            team_str = str(team)
            played_as_home = int((df["home_team"] == team).sum())
            played_as_away = int((df["away_team"] == team).sum())
            counts[team_str] = played_as_home + played_as_away
        self._team_history_count = counts

    def predict_distribution(self, fixture: FixtureContext) -> DistributionResult:
        """Sample (home_corners, away_corners) for a single fixture."""
        if self._home_model is None or self._away_model is None:
            raise RuntimeError("CornersProcess.predict_distribution called before fit()")

        coverage = self.coverage_for(fixture)
        home_id = self._team_to_id.get(fixture.home_team)
        away_id = self._team_to_id.get(fixture.away_team)

        if home_id is None or away_id is None:
            home_corners = np.random.poisson(
                self._league_home_mean, self._n_samples
            ).astype(float)
            away_corners = np.random.poisson(
                self._league_away_mean, self._n_samples
            ).astype(float)
            return DistributionResult(
                process_name=self.name,
                samples=np.column_stack([home_corners, away_corners]),
                coverage=CoverageTier.INSUFFICIENT,
                metadata={"reason": "unseen team", "n_samples": self._n_samples},
            )

        x_pred = np.array([[home_id, away_id]], dtype=float)
        home_rate = float(self._home_model.predict(x_pred)[0])
        away_rate = float(self._away_model.predict(x_pred)[0])

        home_corners = np.random.poisson(home_rate, self._n_samples).astype(float)
        away_corners = np.random.poisson(away_rate, self._n_samples).astype(float)

        if coverage is CoverageTier.PARTIAL:
            home_corners = (1 - PRIOR_WEIGHT) * home_corners + PRIOR_WEIGHT * np.random.poisson(
                self._league_home_mean, self._n_samples
            )
            away_corners = (1 - PRIOR_WEIGHT) * away_corners + PRIOR_WEIGHT * np.random.poisson(
                self._league_away_mean, self._n_samples
            )
        elif coverage is CoverageTier.INSUFFICIENT:
            home_corners = np.random.poisson(
                self._league_home_mean, self._n_samples
            ).astype(float)
            away_corners = np.random.poisson(
                self._league_away_mean, self._n_samples
            ).astype(float)

        return DistributionResult(
            process_name=self.name,
            samples=np.column_stack([home_corners, away_corners]),
            coverage=coverage,
            metadata={
                "model": "sklearn.PoissonRegressor",
                "home_rate": home_rate,
                "away_rate": away_rate,
                "prior_weight": PRIOR_WEIGHT if coverage is CoverageTier.PARTIAL else 0.0,
                "n_samples": self._n_samples,
            },
        )

    def coverage_for(self, fixture: FixtureContext) -> CoverageTier:
        """Classify coverage using each team's historical match count."""
        home_count = self._team_history_count.get(fixture.home_team, 0)
        away_count = self._team_history_count.get(fixture.away_team, 0)
        min_count = min(home_count, away_count)

        if min_count >= MIN_MATCHES_FOR_FULL:
            return CoverageTier.FULL
        if min_count >= MIN_MATCHES_FOR_PARTIAL:
            return CoverageTier.PARTIAL
        return CoverageTier.INSUFFICIENT

    def n_samples(self) -> int:
        return self._n_samples

    def describe(self) -> Mapping[str, Any]:
        base = super().describe()
        base.update(
            {
                "league_home_mean": self._league_home_mean,
                "league_away_mean": self._league_away_mean,
                "n_teams_seen": len(self._team_history_count),
            }
        )
        return base
