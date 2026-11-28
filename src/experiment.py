"""Reproduce the bundled benchmark from the sample ledger and separate labels."""
from pathlib import Path
import pandas as pd

from .analytics import account_history
from .anomaly_detection import detect, evaluate
from .feature_engineering import features
from .preprocessing import read_ledger

ROOT = Path(__file__).resolve().parents[1]


def run():
    ledger = read_ledger((ROOT / "data/sample_transactions.csv").read_bytes())
    key = pd.read_csv(ROOT / "data/simulation_key.csv", parse_dates=["date"])
    results, truths, breakdown = [], [], []
    for account, trades in ledger.groupby("account_id"):
        daily, _ = account_history(trades, trades.starting_equity.iloc[0])
        result = detect(features(daily))
        scored = result.scored.copy()
        evaluation_key = key[key.account_id.eq(account)].set_index("date").loc[scored.index]
        scored["truth"] = evaluation_key.injected
        scored["scenario"] = evaluation_key.scenario
        scored["account_id"] = account
        breakdown.append((account, len(result.train), len(scored), int(scored.truth.sum())))
        results.append(scored)
        truths.append(scored.truth.reset_index(drop=True))
    all_scored = pd.concat(results, ignore_index=True)
    metrics = evaluate(all_scored, pd.concat(truths, ignore_index=True))
    scenarios = all_scored.groupby("scenario").agg(dates=("truth", "size"), forest_flags=("forest_flag", "sum"),
                                                   statistical_flags=("z_flag", "sum"))
    return metrics, scenarios, breakdown


if __name__ == "__main__":
    metrics, scenarios, counts = run()
    print(pd.DataFrame(counts, columns=["account", "training", "tested", "injected"]).to_string(index=False))
    print(metrics.round(4).to_string())
    print(scenarios.to_string())
