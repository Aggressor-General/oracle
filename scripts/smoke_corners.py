"""Smoke test for CornersProcess — synthetic data, end-to-end."""
import numpy as np
import pandas as pd

from models.base import FixtureContext
from models.processes.corners import CornersProcess


def make_synthetic_history(n_matches: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed=42)
    teams = ["TeamA", "TeamB", "TeamC", "TeamD"]
    rows = []
    for i in range(n_matches):
        home, away = rng.choice(teams, size=2, replace=False)
        rows.append({
            "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=i),
            "home_team": home,
            "away_team": away,
            "home_corners": int(rng.poisson(5.5)),
            "away_corners": int(rng.poisson(4.5)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    print("Building synthetic history...")
    history = make_synthetic_history(200)
    print(f"  {len(history)} matches, {history['home_team'].nunique()} teams")

    print("Fitting CornersProcess...")
    process = CornersProcess(n_samples=2000)
    process.fit(history)
    print(f"  league home corners mean = {process.describe()['league_home_mean']:.2f}")
    print(f"  league away corners mean = {process.describe()['league_away_mean']:.2f}")

    print("Predicting fixture...")
    fixture = FixtureContext(
        fixture_id="test-001",
        league="SYNTH",
        season="2025-26",
        kickoff_utc=pd.Timestamp("2025-12-01 15:00", tz="UTC").to_pydatetime(),
        home_team="TeamA",
        away_team="TeamB",
        referee=None,
    )
    result = process.predict_distribution(fixture)
    print(f"  coverage = {result.coverage.value}")
    print(f"  samples shape = {result.samples.shape}")
    print(f"  home corners mean = {result.samples[:, 0].mean():.2f}")
    print(f"  away corners mean = {result.samples[:, 1].mean():.2f}")

    assert result.samples.shape == (2000, 2), "sample shape mismatch"
    assert result.samples.min() >= 0, "negative corners in samples"
    assert result.coverage.value in {"FULL", "PARTIAL", "INSUFFICIENT"}, "bad coverage"

    print("\nSmoke test PASSED.")


if __name__ == "__main__":
    main()
