"""End-to-end smoke test for the model registry + promotion gate."""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models.processes.goals import GoalsProcess
from models.registry import (
    ModelRegistry,
    PromotionGate,
    evaluate_and_promote,
)


def make_synthetic_history(n_matches: int = 250) -> pd.DataFrame:
    rng = np.random.default_rng(seed=42)
    teams = ["TeamA", "TeamB", "TeamC", "TeamD"]
    rows = []
    for i in range(n_matches):
        home, away = rng.choice(teams, size=2, replace=False)
        rows.append({
            "date": pd.Timestamp("2023-08-01") + pd.Timedelta(days=i),
            "home_team": home,
            "away_team": away,
            "home_goals": int(rng.poisson(1.5)),
            "away_goals": int(rng.poisson(1.1)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="oracle-registry-"))
    try:
        registry = ModelRegistry(tmp / "registry")
        history = make_synthetic_history(250)

        test_start = history["date"].min() + pd.Timedelta(days=180)
        test_end = history["date"].max()

        print("=== Attempt 1: first model, expect bootstrap promotion ===")
        artifact1 = evaluate_and_promote(
            GoalsProcess(n_samples=200),
            history,
            registry=registry,
            test_start=test_start,
            test_end=test_end,
            step_days=21,
            min_train_matches=40,
        )
        print(f"  version={artifact1.version}")
        print(f"  promoted={artifact1.promoted}")
        print(f"  reason={artifact1.promotion_reason}")
        print(f"  Brier={artifact1.metrics['brier']:.4f}  ECE={artifact1.metrics['ece']:.4f}")
        assert artifact1.promoted, "First model must be promoted as bootstrap champion"

        champion = registry.current_champion()
        assert champion is not None
        assert champion.version == artifact1.version
        print(f"  champion is now {champion.version}")

        print("\n=== Attempt 2: identical model + data, expect deduplication ===")
        artifact2 = evaluate_and_promote(
            GoalsProcess(n_samples=200),
            history,
            registry=registry,
            test_start=test_start,
            test_end=test_end,
            step_days=21,
            min_train_matches=40,
        )
        print(f"  version={artifact2.version}")
        print(f"  promoted={artifact2.promoted}  (inherited from original registration)")
        assert artifact2.version == artifact1.version, "Identical model must produce same version"
        assert len(registry.list_versions()) == 1, "Deduplication must not create a second entry"
        print(f"  champion is still {registry.current_champion().version}")

        print("\n=== Attempt 3: gate rejects on ECE ceiling (simulated report) ===")
        gate = PromotionGate(min_improvement=0.001, max_ece=0.005)
        fake_report = {
            "model": {"brier": 0.50, "log_loss": 0.90, "ece": 0.05, "n": 100.0},
            "baseline": {"brier": 0.63, "log_loss": 1.05, "ece": 0.01, "n": 100.0},
            "delta": {"brier": -0.13, "log_loss": -0.15, "ece": 0.04},
        }
        should_promote, reason = gate.decide(fake_report, champion)
        print(f"  should_promote={should_promote}")
        print(f"  reason={reason}")
        assert not should_promote
        assert "ECE" in reason

        print("\n=== Registry state ===")
        print(f"  total versions registered: {len(registry.list_versions())}")
        print(f"  current champion: {registry.current_champion().version}")

        print("\nSmoke test PASSED.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()