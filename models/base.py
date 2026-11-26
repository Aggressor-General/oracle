"""
Frozen interfaces for the Oracle event-process modeling layer.

PRD task: B1 — Domain Pack + Process interface specification.
Status: FROZEN. Changes require Architect sign-off (see CONTRIBUTING.md).

Design principles
-----------------
1. Every event process (goals, corners, cards, throw-ins, goal kicks)
   implements the same EventProcess interface. The joint simulation engine
   and outcome derivation engine talk to processes ONLY through this
   interface — never through concrete classes.

2. A DomainPack registers one or more EventProcess instances and declares
   how their joint output is derived into user-facing markets. Football is
   the first DomainPack; other sports follow the same pattern.

3. Coverage is first-class. Every process declares what data it needs and
   whether the current fixture has enough history to produce a FULL-coverage
   prediction or must degrade to PARTIAL / INSUFFICIENT. The API surfaces
   this flag verbatim; nothing is hidden.

4. No leakage. `fit` is called only on data strictly before the prediction
   target date. `predict_distribution` receives a `FixtureContext` with
   everything the model is allowed to know at prediction time — nothing else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------

class CoverageTier(str, Enum):
    """
    Data-coverage classification for a single (fixture, market) pair.

    FULL         — enough historical event-level data to fit and calibrate.
    PARTIAL      — some history, but below FULL threshold; prediction blends
                   learned parameters with league priors.
    INSUFFICIENT — no reliable history; prediction is prior-only and MUST be
                   labelled as such in the API response. The API may choose to
                   withhold the prediction entirely.
    """

    FULL = "FULL"
    PARTIAL = "PARTIAL"
    INSUFFICIENT = "INSUFFICIENT"


# ---------------------------------------------------------------------------
# Fixture context — the ONLY thing a model is allowed to see at predict time
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FixtureContext:
    """
    Immutable view of a single upcoming fixture at prediction time.

    All fields are known BEFORE the match kicks off. Any feature that would
    only be known after the match (post-match statistics, final scores, etc.)
    MUST NOT appear here — that is the leakage boundary.

    Attributes
    ----------
    fixture_id : str
        Stable identifier from the feature store.
    league : str
        Canonical league code (e.g., "EPL", "LA_LIGA").
    season : str
        Season identifier (e.g., "2025-26").
    kickoff_utc : datetime
        Kickoff time in UTC. Predictions are generated before this moment.
    home_team : str
        Canonical home team identifier.
    away_team : str
        Canonical away team identifier.
    referee : str | None
        Canonical referee identifier, when available. Cards models use this.
    features : Mapping[str, Any]
        Process-specific feature payload assembled by the feature store.
        Keys are defined in the feature registry (PRD task A7). Each
        EventProcess declares which keys it needs via `required_features`.
    """

    fixture_id: str
    league: str
    season: str
    kickoff_utc: datetime
    home_team: str
    away_team: str
    referee: str | None
    features: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Distribution output — what every process returns
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DistributionResult:
    """
    Output of a single process model for a single fixture.

    `samples` is the canonical representation: a 2-D array of shape
    (n_samples, n_outcomes) where each row is one draw from the process
    distribution and each column is one outcome dimension for that process.

    For the goals process, the two outcome dimensions are (home_goals,
    away_goals). For corners, they are (home_corners, away_corners). For
    cards, (home_cards, away_cards). The joint simulation engine consumes
    samples from every process and correlates them; the outcome derivation
    engine turns the joint sample matrix into user-facing markets.

    Why samples, not parameters?
    ----------------------------
    Copula-based correlation between processes is far easier to implement
    and validate when each process hands us draws rather than parameter
    vectors. It also makes the joint simulation engine agnostic to whether
    a process is Poisson, negative binomial, or empirical.

    Attributes
    ----------
    process_name : str
        Matches the process's `name` attribute (e.g., "goals", "corners").
    samples : np.ndarray
        Shape (n_samples, n_outcomes). dtype must be numeric.
    coverage : CoverageTier
        Data-coverage tier for this process on this fixture.
    metadata : Mapping[str, Any]
        Free-form diagnostic payload (model version, fit date, prior weight
        applied, etc.). Never consumed by downstream logic — diagnostics only.
    """

    process_name: str
    samples: np.ndarray
    coverage: CoverageTier
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# EventProcess — the core interface
# ---------------------------------------------------------------------------

class EventProcess(ABC):
    """
    One countable event process within a match (goals, corners, cards, ...).

    Concrete subclasses in `models/processes/`:
      - GoalsProcess     (wraps pespila DixonColesModel)
      - CornersProcess   (sklearn PoissonRegressor)
      - CardsProcess     (sklearn PoissonRegressor + referee features)
      - ThrowInsProcess  (coverage-dependent Poisson)
      - GoalKicksProcess (coverage-dependent Poisson)

    Lifecycle
    ---------
    1. Construct with hyperparameters.
    2. `fit(historical_df)` once per refit cycle. Historical data is strictly
       before the evaluation window — the backtest harness enforces this.
    3. `predict_distribution(fixture_context)` for each upcoming fixture.
    4. `coverage_for(fixture_context)` to classify data availability.

    Subclass responsibilities
    -------------------------
    - Declare `name` and `outcome_dimensions` as class attributes.
    - Declare `required_features` as a class attribute (tuple of feature keys).
    - Implement `fit`, `predict_distribution`, and `coverage_for`.
    - Never read the fixture's actual result — it doesn't exist yet.
    """

    #: Short identifier. Lowercase, no spaces. Used as dict key everywhere.
    name: str

    #: Human-readable dimension labels for `DistributionResult.samples` columns.
    #: Example: ("home_goals", "away_goals") for the goals process.
    outcome_dimensions: tuple[str, ...]

    #: Feature keys this process needs from `FixtureContext.features`.
    #: The feature store (PRD task A7) validates that every key is present
    #: before calling `predict_distribution`.
    required_features: tuple[str, ...]

    @abstractmethod
    def fit(self, historical: pd.DataFrame) -> None:
        """
        Fit the process on historical match data.

        Parameters
        ----------
        historical : pd.DataFrame
            One row per past match. Must contain at minimum:
              - `date` (UTC datetime)
              - `home_team`, `away_team`
              - one column per element of `outcome_dimensions`
                (e.g., `home_goals`, `away_goals` for goals)
              - any feature columns the process uses for fitting

            The caller guarantees `date` is strictly before the evaluation
            window. The process MUST NOT retain references to this DataFrame
            after `fit` returns (avoid accidental leakage via shared state).
        """

    @abstractmethod
    def predict_distribution(self, fixture: FixtureContext) -> DistributionResult:
        """
        Produce a Monte-Carlo sample distribution for a single fixture.

        Parameters
        ----------
        fixture : FixtureContext
            Everything the model is allowed to know at prediction time.

        Returns
        -------
        DistributionResult
            Samples with shape (n_samples, len(outcome_dimensions)).
            `coverage` must reflect this fixture's data availability.
        """

    @abstractmethod
    def coverage_for(self, fixture: FixtureContext) -> CoverageTier:
        """
        Classify data coverage for this fixture WITHOUT running prediction.

        Used by the API to decide whether to call `predict_distribution` at
        all (for INSUFFICIENT cases) and by monitoring to alert on coverage
        degradation. Must be cheap — no model fitting, no Monte Carlo.
        """

    # -----------------------------------------------------------------
    # Optional hooks — subclasses may override; defaults are safe.
    # -----------------------------------------------------------------

    def n_samples(self) -> int:
        """
        Number of Monte-Carlo draws to produce per prediction. Override to
        tune per-process (cards need fewer samples than goals, for example).
        Default: 10_000, which is enough for stable 5% tail estimates.
        """
        return 10_000

    def describe(self) -> Mapping[str, Any]:
        """
        Diagnostic payload for the model registry. Override to expose
        fitted parameters, version strings, or coverage assumptions.
        """
        return {
            "name": self.name,
            "outcome_dimensions": list(self.outcome_dimensions),
            "required_features": list(self.required_features),
            "n_samples": self.n_samples(),
        }


# ---------------------------------------------------------------------------
# DomainPack — registers processes and declares derivation rules
# ---------------------------------------------------------------------------

class DomainPack(ABC):
    """
    A Domain Pack bundles the event processes for one sport and declares how
    their joint output is turned into user-facing markets.

    For MVP there is exactly one DomainPack: `FootballPack` in
    `models/processes/football.py`, which registers:
        - GoalsProcess
        - CornersProcess
        - CardsProcess
        - ThrowInsProcess  (coverage-dependent)
        - GoalKicksProcess (coverage-dependent)

    V2 adds `BasketballPack`, `TennisPack`, etc. The joint simulation engine
    and outcome derivation engine are DomainPack-agnostic — they only require
    the interface defined here.

    Lifecycle
    ---------
    1. Instantiate (registers its processes).
    2. `fit(historical_df)` — delegates to each registered process.
    3. `predict(fixture_context)` — orchestrates per-process predictions and
       hands them to the joint simulation engine.
    4. `derive_markets(joint_samples)` — produces the user-facing market set.
    """

    #: Short identifier for the sport. Lowercase. "football" for MVP.
    name: str

    #: List of EventProcess instances, in registration order.
    processes: Sequence[EventProcess]

    @abstractmethod
    def fit(self, historical: pd.DataFrame) -> None:
        """Fit every registered process. Delegates; no logic of its own."""

    @abstractmethod
    def predict(self, fixture: FixtureContext) -> Mapping[str, DistributionResult]:
        """
        Run every process (subject to coverage gates) and return
        name → DistributionResult. Processes whose coverage is INSUFFICIENT
        should be skipped or returned with a prior-only DistributionResult;
        the DomainPack decides per-process policy.
        """

    @abstractmethod
    def derive_markets(
        self,
        joint_samples: Mapping[str, np.ndarray],
        *,
        market_names: Sequence[str] | None = None,
    ) -> Mapping[str, Mapping[str, float]]:
        """
        Turn joint Monte-Carlo samples into user-facing market probabilities.

        Parameters
        ----------
        joint_samples : Mapping[str, np.ndarray]
            process_name → samples array. Samples MUST be aligned: row `i` is
            the same simulated match across all processes. The joint simulation
            engine (PRD task B7) is responsible for producing this alignment.

        market_names : Sequence[str] | None
            If provided, restrict output to these markets. `None` means
            "all markets this DomainPack supports". Used by the API to
            request only the markets a caller asked for.

        Returns
        -------
        Mapping[str, Mapping[str, float]]
            market_name → {selection → probability}. Example:
                "match_result" → {"home": 0.47, "draw": 0.26, "away": 0.27}
                "total_goals_over_2_5" → {"over": 0.58, "under": 0.42}
        """

    def market_catalogue(self) -> Sequence[str]:
        """
        Return the list of market names `derive_markets` can produce.
        Override to declare the full market set. Default: empty tuple
        (subclass must implement).
        """
        return ()
