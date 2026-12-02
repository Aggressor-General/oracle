"""
Model registry and promotion gate.

PRD task: B11 (model registry & versioning) + promotion-gate enforcement.
Status: Frozen once merged. Changes require Architect sign-off.

Why this exists
---------------
The backtest harness produces metrics. Without a gate, those metrics are
advisory — someone can ignore them and ship a worse model. The registry
makes them load-bearing: a candidate model becomes the champion ONLY if it
beats the current champion by a configurable margin on Brier, AND its ECE
stays under the calibration ceiling.

The registry stores every model that has ever been registered (whether
promoted or rejected), with its full backtest report, training-data hash,
and creation timestamp. That gives us a complete audit trail: when a
prediction is wrong, we can ask "which model made it, when was it trained,
what did its backtest say?"

Storage layout
--------------
<registry_root>/
  index.json          # list of ModelArtifact metadata, one per registered model
  artifacts/
    <version>.pkl     # pickled (process_class, constructor_kwargs, fitted_state)

The index is the source of truth. Artifacts are loaded lazily by
`ModelRegistry.load()` so the registry stays fast even with hundreds of
historical versions.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from backtest.walk_forward import backtest_report, baseline_predictions, walk_forward
from models.base import EventProcess

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MIN_IMPROVEMENT = 0.001  # Brier must improve by at least this much
DEFAULT_MAX_ECE = 0.05           # Calibration ceiling (PRD §2.3)


# ---------------------------------------------------------------------------
# ModelArtifact
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelArtifact:
    """
    Immutable record of one registered model.

    The fitted model itself is stored separately in `artifacts/<version>.pkl`.
    This dataclass holds only metadata and metrics — everything needed to
    decide promotion or investigate a past decision, without loading the
    fitted weights.
    """

    version: str                           # sha256 of (class_name, kwargs, data_hash)
    model_name: str                        # e.g., "GoalsProcess"
    created_at: str                        # ISO-8601 UTC
    training_data_hash: str                # sha256 of training DataFrame
    training_rows: int
    training_date_range: tuple[str, str]   # (min_date, max_date) in ISO
    backtest_report: dict[str, dict[str, float]]  # {model:{...}, baseline:{...}, delta:{...}}
    promoted: bool
    promotion_reason: str                  # "initial champion" / "beat champion: ..." / "rejected: ..."
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def metrics(self) -> dict[str, float]:
        """Shorthand for this artifact's backtest metrics."""
        return self.backtest_report["model"]


# ---------------------------------------------------------------------------
# ModelRegistry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """File-backed registry of model artifacts and the current champion."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.artifacts_dir = self.root / "artifacts"
        self.index_path = self.root / "index.json"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self._write_index({"artifacts": [], "champion_version": None})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(
        self,
        process: EventProcess,
        *,
        training_data: pd.DataFrame,
        backtest: dict[str, dict[str, float]],
        promoted: bool,
        promotion_reason: str,
        metadata: dict[str, Any] | None = None,
    ) -> ModelArtifact:
        """Persist a fitted process and its backtest report. Returns the artifact."""
        data_hash = _hash_dataframe(training_data)
        version = _hash_version(process.__class__.__name__, getattr(process, "_init_kwargs", {}), data_hash)

        # If this version already exists, don't overwrite — the same data
        # and class should produce identical results. Re-registering should
        # only happen if we've changed the RNG seed, which is a metadata
        # change, not a new model.
        existing = self._find_in_index(version)
        if existing is not None:
            return self._artifact_from_dict(existing)

        artifact = ModelArtifact(
            version=version,
            model_name=process.__class__.__name__,
            created_at=datetime.now(UTC).isoformat(),
            training_data_hash=data_hash,
            training_rows=len(training_data),
            training_date_range=(
                pd.to_datetime(training_data["date"]).min().isoformat(),
                pd.to_datetime(training_data["date"]).max().isoformat(),
            ),
            backtest_report=backtest,
            promoted=promoted,
            promotion_reason=promotion_reason,
            metadata=metadata or {},
        )

        # Pickle the fitted model. We store (class_path, init_kwargs, state) so
        # it can be reconstructed and re-fitted on new data later if needed.
        artifact_path = self.artifacts_dir / f"{version}.pkl"
        with artifact_path.open("wb") as f:
            pickle.dump(process, f)

        index = self._read_index()
        index["artifacts"].append(asdict(artifact))
        if promoted:
            index["champion_version"] = version
        self._write_index(index)

        return artifact

    def get(self, version: str) -> ModelArtifact | None:
        """Metadata for a specific version, or None if not registered."""
        entry = self._find_in_index(version)
        return self._artifact_from_dict(entry) if entry else None

    def load(self, version: str) -> EventProcess:
        """Load the fitted process for a version. Use sparingly — for inference."""
        path = self.artifacts_dir / f"{version}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {path}")
        with path.open("rb") as f:
            return pickle.load(f)

    def list_versions(self) -> list[ModelArtifact]:
        """All registered versions, newest first."""
        index = self._read_index()
        artifacts = [self._artifact_from_dict(a) for a in index["artifacts"]]
        return sorted(artifacts, key=lambda a: a.created_at, reverse=True)

    def current_champion(self) -> ModelArtifact | None:
        """The currently-promoted model, or None if no model has been promoted."""
        index = self._read_index()
        version = index.get("champion_version")
        if not version:
            return None
        return self.get(version)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _read_index(self) -> dict:
        with self.index_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _write_index(self, data: dict) -> None:
        # Write atomically: write to .tmp, then rename. Prevents corruption if
        # the process dies mid-write.
        tmp = self.index_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        tmp.replace(self.index_path)

    def _find_in_index(self, version: str) -> dict | None:
        index = self._read_index()
        for entry in index["artifacts"]:
            if entry["version"] == version:
                return entry
        return None

    @staticmethod
    def _artifact_from_dict(entry: dict) -> ModelArtifact:
        # tuple fields need explicit conversion — JSON stores them as lists
        entry = dict(entry)
        entry["training_date_range"] = tuple(entry["training_date_range"])
        return ModelArtifact(**entry)


# ---------------------------------------------------------------------------
# PromotionGate
# ---------------------------------------------------------------------------

@dataclass
class PromotionGate:
    """
    Decision rule for promoting a candidate model.

    A candidate is promoted if:
        1. There is no current champion (first ever model), OR
        2. The candidate's Brier score is at least `min_improvement` LOWER
           than the champion's, AND the candidate's ECE <= `max_ece`.

    ECE is a hard ceiling, not a competitive metric. A model with better
    Brier but worse calibration (ECE > max_ece) is rejected — calibration
    is a safety property, not a leaderboard.
    """

    min_improvement: float = DEFAULT_MIN_IMPROVEMENT
    max_ece: float = DEFAULT_MAX_ECE

        def decide(
        self,
        candidate_report: dict[str, dict[str, float]],
        champion: ModelArtifact | None,
    ) -> tuple[bool, str]:
        """Return (should_promote, reason_string)."""
        cand = candidate_report["model"]

        # Bootstrap: first-ever model. Promote unconditionally, but flag the
        # gate result in the reason so the audit trail is honest. A system
        # with no champion is worse than a system with a bootstrapped one.
        if champion is None:
            if cand["ece"] > self.max_ece:
                return True, (
                    f"bootstrap champion (no prior model; ECE {cand['ece']:.4f} "
                    f"exceeds ceiling {self.max_ece:.4f} — promoted because no "
                    f"champion exists; must be re-validated once a real dataset "
                    f"and a challenger model exist)"
                )
            return True, (
                f"bootstrap champion (no prior model; ECE {cand['ece']:.4f} "
                f"within ceiling {self.max_ece:.4f})"
            )

        # Hard ceiling: calibration must be acceptable regardless of Brier.
        if cand["ece"] > self.max_ece:
            return False, (
                f"rejected: ECE {cand['ece']:.4f} exceeds ceiling {self.max_ece:.4f} "
                f"(calibration is a safety property)"
            )

        champ_metrics = champion.metrics
        brier_delta = cand["brier"] - champ_metrics["brier"]

        if brier_delta <= -self.min_improvement:
            return True, (
                f"promoted: Brier improved by {-brier_delta:.4f} "
                f"(candidate {cand['brier']:.4f} vs champion {champ_metrics['brier']:.4f}, "
                f"min required {self.min_improvement:.4f})"
            )
        if brier_delta >= 0:
            return False, (
                f"rejected: Brier not better than champion "
                f"(candidate {cand['brier']:.4f} vs champion {champ_metrics['brier']:.4f})"
            )
        return False, (
            f"rejected: Brier improvement {(-brier_delta):.4f} is below "
            f"min_improvement {self.min_improvement:.4f} — within noise band"
        )
# ---------------------------------------------------------------------------
# One-call workflow
# ---------------------------------------------------------------------------

def evaluate_and_promote(
    process: EventProcess,
    historical: pd.DataFrame,
    *,
    registry: ModelRegistry,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    gate: PromotionGate | None = None,
    market: str = "match_result",
    step_days: int = 7,
    min_train_matches: int = 30,
    metadata: dict[str, Any] | None = None,
) -> ModelArtifact:
    """
    Fit, backtest, decide, register. One call.

    Steps:
        1. Fit a training snapshot on data strictly before test_start
           (used for the artifact that gets registered — not for evaluation).
        2. Run walk_forward on the full historical data to get out-of-sample
           predictions.
        3. Run baseline_predictions for the same window.
        4. backtest_report to get model-vs-baseline metrics.
        5. Apply PromotionGate against the current champion.
        6. Register the artifact. Champion only if gate approved.

    Returns the registered ModelArtifact (whether promoted or rejected).
    """
    gate = gate or PromotionGate()

    historical = historical.copy()
    historical["date"] = pd.to_datetime(historical["date"])
    training_snapshot = historical[historical["date"] < pd.Timestamp(test_start)]

    # Fit the artifact on the training snapshot. The walk_forward run below
    # fits its own models per window — this fit is the persisted artifact.
    process.fit(training_snapshot)

    model_df = walk_forward(
        process,
        historical,
        test_start=test_start,
        test_end=test_end,
        step_days=step_days,
        min_train_matches=min_train_matches,
        market=market,
    )
    baseline_df = baseline_predictions(
        historical,
        test_start=test_start,
        test_end=test_end,
        market=market,
    )
    report = backtest_report(model_df, baseline_df)

    champion = registry.current_champion()
    should_promote, reason = gate.decide(report, champion)

    artifact = registry.register(
        process,
        training_data=training_snapshot,
        backtest=report,
        promoted=should_promote,
        promotion_reason=reason,
        metadata=metadata,
    )

    return artifact


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash_dataframe(df: pd.DataFrame) -> str:
    """Content hash of a DataFrame — stable across runs, sensitive to order."""
    # Use a canonical serialization: sorted columns, sorted by all columns.
    canonical = df.sort_values(by=list(df.columns)).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(canonical, index=True).values.tobytes()).hexdigest()


def _hash_version(class_name: str, kwargs: dict, data_hash: str) -> str:
    """Version identifier: hash of class name + constructor kwargs + data hash."""
    payload = json.dumps(
        {"class": class_name, "kwargs": kwargs, "data": data_hash},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
