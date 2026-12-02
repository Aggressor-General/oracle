"""End-to-end smoke test for the walk-forward harness on synthetic data."""
import numpy as np
import pandas as pd

from backtest.walk_forward import backtest_report, baseline_predictions, walk_forward
from models.processes.goals import GoalsProcess


def make_synthetic_history(n_matches: int = 400) -> pd.DataFrame:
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
    print("Building synthetic history...")
    history = make_synthetic_history(400)
    print(f"  {len(history)} matches, {history['date'].min().date()} .. {history['date'].max().date()}")

    test_start = history["date"].min() + pd.Timedelta(days=300)
    test_end = history["date"].max()
    print(f"  Test window: {test_start.date()} .. {test_end.date()}")

    print("\nRunning walk-forward (model)...")
    model_df = walk_forward(
        GoalsProcess(n_samples=2000),
        history,
        test_start=test_start,
        test_end=test_end,
        step_days=14,
        min_train_matches=50,
    )
    print(f"  {len(model_df)} model predictions")
    print(f"  Coverage breakdown: {model_df['coverage'].value_counts().to_dict()}")

    print("\nRunning baseline...")
    baseline_df = baseline_predictions(
        history,
        test_start=test_start,
        test_end=test_end,
    )
    print(f"  {len(baseline_df)} baseline predictions")

    print("\nScoring...")
    report = backtest_report(model_df, baseline_df)
    print(f"  Model    Brier={report['model']['brier']:.4f}  LogLoss={report['model']['log_loss']:.4f}  ECE={report['model']['ece']:.4f}")
    print(f"  Baseline Brier={report['baseline']['brier']:.4f}  LogLoss={report['baseline']['log_loss']:.4f}  ECE={report['baseline']['ece']:.4f}")
    print(f"  Delta    Brier={report['delta']['brier']:+.4f}  LogLoss={report['delta']['log_loss']:+.4f}  ECE={report['delta']['ece']:+.4f}")

    if report["delta"]["brier"] < 0:
        print("\n  Model BEATS baseline on Brier. Good.")
    else:
        print("\n  Model does NOT beat baseline on Brier. On synthetic data this is expected — real data comes from Dev A.")

    print("\nSmoke test PASSED.")


if __name__ == "__main__":
    main()