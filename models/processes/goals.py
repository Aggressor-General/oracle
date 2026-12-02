"""
Goals process — Dixon-Coles model via pespila.

PRD tasks: B0 (library validation), B1a (wrapper layer), B2 (goals process).
Status: Active development.

Design notes
------------
- Wraps `pespila.models.dixon_coles.DixonColesModel`.
- pespila follows the scikit-learn API: `fit(X, y)` where
  X = [home_id, away_id, days_ago] and y = [home_goals, away_goals].
  `predict_match(home_id, away_id)` returns a `MatchPrediction` object;
  the 2-D scoreline probability matrix is at `.matrix`.
- Produces Monte-Carlo samples of (home_goals, away_goals) per fixture.
- Applies Bayesian shrinkage toward league-wide goal priors when a team's
  history is sparse (PRD mitigation for "head-to-head data insufficient").
- Leakage boundary enforced by the frozen `FixtureContext`: predict-time
  inputs contain only pre-match information.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from pespila.models.dixon_coles import DixonColesModel

from models.base import (
    CoverageTier,
    DistributionResult,
    EventProcess,
    FixtureContext,
)

# ---------------------------------------------------------------------------
# Coverage thresholds
# ---------------------------------------------------------------------------

MIN_MATCHES_FOR_FULL = 10
MIN_MATCHES_FOR_PARTIAL = 3
PRIOR_WEIGHT = 0.25


class GoalsProcess(EventProcess):
    """Dixon-Coles goals process for football."""

    name = "goals"
    outcome_dimensions = ("home_goals", "away_goals")
    required_features = ()

    def __init__(self, *, n_samples: int = 10_000) -> None:
        self._n_samples = n_samples
        self._init_kwargs = {"n_samples": n_samples}
        self._model: DixonColesModel | None = None
        self._team_to_id: dict[str, int] = {}
        self._max_training_date: pd.Timestamp | None = None
        self._league_home_mean: float = 0.0
        self._league_away_mean: float = 0.0
        self._team_history_count: dict[str, int] = {}

    # -----------------------------------------------------------------
    # EventProcess interface
    # -----------------------------------------------------------------

    def fit(self, historical: pd.DataFrame) -> None:
        """Fit Dixon-Coles on historical match data."""
        required_cols = {"date", "home_team", "away_team", "home_goals", "away_goals"}
        missing = required_cols - set(historical.columns)
        if missing:
            raise ValueError(f"GoalsProcess.fit missing columns: {sorted(missing)}")

        if historical.empty:
            raise ValueError("GoalsProcess.fit received empty DataFrame")

        df = historical.copy()
        df["date"] = pd.to_datetime(df["date"])

        teams = pd.concat([df["home_team"], df["away_team"]]).unique()
        team_to_id = {str(team): idx for idx, team in enumerate(teams)}
        max_date = df["date"].max()
        days_ago = (max_date - df["date"]).dt.days

        x_train = np.column_stack(
            [
                df["home_team"].map(team_to_id).to_numpy(),
                df["away_team"].map(team_to_id).to_numpy(),
                days_ago.to_numpy(),
            ]
        )
        y = df[["home_goals", "away_goals"]].to_numpy()

        model = DixonColesModel()
        model.fit(x_train, y)

        self._model = model
        self._team_to_id = team_to_id
        self._max_training_date = max_date
        self._league_home_mean = float(historical["home_goals"].mean())
        self._league_away_mean = float(historical["away_goals"].mean())

        counts: dict[str, int] = {}
        for team in teams:
            team_str = str(team)
            played_as_home = int((historical["home_team"] == team).sum())
            played_as_away = int((historical["away_team"] == team).sum())
            counts[team_str] = played_as_home + played_as_away
        self._team_history_count = counts

    def predict_distribution(self, fixture: FixtureContext) -> DistributionResult:
        """Sample (home_goals, away_goals) for a single fixture."""
        if self._model is None:
            raise RuntimeError("GoalsProcess.predict_distribution called before fit()")

        coverage = self.coverage_for(fixture)
        home_id = self._team_to_id.get(fixture.home_team)
        away_id = self._team_to_id.get(fixture.away_team)

        if home_id is None or away_id is None:
            home_goals = np.random.poisson(self._league_home_mean, self._n_samples).astype(float)
            away_goals = np.random.poisson(self._league_away_mean, self._n_samples).astype(float)
            return DistributionResult(
                process_name=self.name,
                samples=np.column_stack([home_goals, away_goals]),
                coverage=CoverageTier.INSUFFICIENT,
                metadata={"reason": "unseen team", "n_samples": self._n_samples},
            )

        prediction = self._model.predict_match(home_id, away_id)

        # pespila returns a MatchPrediction object; the scoreline matrix is
        # at .matrix (verified on pespila 0.1.1).
        raw = prediction.matrix

        if isinstance(raw, pd.DataFrame):
            matrix = raw.to_numpy(dtype=float)
        else:
            matrix = np.asarray(raw, dtype=float)

        if matrix.ndim != 2:
            raise ValueError(
                f"Expected 2-D scoreline matrix, got shape {matrix.shape}"
            )
        matrix = matrix / matrix.sum()

        flat = matrix.ravel()
        n_goals = matrix.shape[0]
        idx = np.random.choice(flat.size, size=self._n_samples, p=flat)
        home_goals = (idx // n_goals).astype(float)
        away_goals = (idx % n_goals).astype(float)

        if coverage is CoverageTier.PARTIAL:
            home_goals = (1 - PRIOR_WEIGHT) * home_goals + PRIOR_WEIGHT * np.random.poisson(
                self._league_home_mean, self._n_samples
            )
            away_goals = (1 - PRIOR_WEIGHT) * away_goals + PRIOR_WEIGHT * np.random.poisson(
                self._league_away_mean, self._n_samples
            )
        elif coverage is CoverageTier.INSUFFICIENT:
            home_goals = np.random.poisson(self._league_home_mean, self._n_samples).astype(float)
            away_goals = np.random.poisson(self._league_away_mean, self._n_samples).astype(float)

        return DistributionResult(
            process_name=self.name,
            samples=np.column_stack([home_goals, away_goals]),
            coverage=coverage,
            metadata={
                "model": "pespila.DixonColesModel",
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