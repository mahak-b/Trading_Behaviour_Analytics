"""Generate fictional closed trades and a separate account-day evaluation key."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SECTORS = ["Industrials", "Financials", "Consumer", "Technology", "Energy", "Healthcare"]
PROFILES = ["burst", "loss_run", "sector_focus", "fee_shift"]


def generate(seed=42, days=180, accounts=4):
    rng = np.random.default_rng(seed)
    trades, labels = [], []
    for account in range(accounts):
        account_id = f"AC-{101 + account}"
        dates = pd.bdate_range("2025-01-06", periods=days)
        # Seed some activity changes in both early and later history, without a calendar feature.
        events = {int(rng.integers(start, min(start + 8, days))): PROFILES[i % 4]
                  for i, start in enumerate(range(12 + account, days, 10))}
        for i, day in enumerate(dates):
            event = events.get(i, "ordinary")
            labels.append((account_id, day.date().isoformat(), int(event != "ordinary"), event))
            count = int(rng.integers(3, 8)) + account % 2
            if event == "burst":
                count = int(rng.integers(14, 22))
            if event == "loss_run":
                count += 3
            # Closes in a fictional intraday session, allowing distinct round trips to overlap.
            for j in range(count):
                sector = int(rng.integers(6)) if event != "sector_focus" else 1
                ticker = f"F{sector + 1}{int(rng.integers(1, 4))}"
                price = round(80 + sector * 44 + int(ticker[-1]) * 12 + rng.normal(0, 3), 2)
                qty = int(rng.integers(12, 55))
                minute = int(rng.integers(70, 360))
                duration = int(rng.integers(12, min(minute, 125 + account * 12)))
                move = rng.normal(0.0009 + account * 0.00008, 0.008)
                fee_rate = rng.uniform(0.00016, 0.00038)
                if event == "burst":
                    duration = int(rng.integers(2, 12))
                elif event == "loss_run":
                    move = -abs(rng.normal(0.009, 0.005))
                elif event == "fee_shift":
                    fee_rate *= rng.uniform(2, 4)
                close_price = round(price * (1 + move), 2)
                close_time = day + pd.Timedelta(hours=9, minutes=15 + minute)
                open_time = close_time - pd.Timedelta(minutes=duration)
                cost = round(qty * (price + close_price) * fee_rate, 2)
                pnl = round(qty * (close_price - price) - cost, 2)
                trades.append((f"T{len(trades)+1:06}", account_id, ticker, SECTORS[sector],
                               open_time.isoformat(), close_time.isoformat(), price, close_price,
                               qty, cost, pnl, 500000 + account * 100000))
    columns = ["transaction_id", "account_id", "instrument", "sector", "open_time", "close_time",
               "open_price", "close_price", "quantity", "cost", "realized_pnl", "starting_equity"]
    return pd.DataFrame(trades, columns=columns), pd.DataFrame(
        labels, columns=["account_id", "date", "injected", "scenario"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trades, labels = generate(args.seed)
    trades.to_csv(args.out / "sample_transactions.csv", index=False)
    labels.to_csv(args.out / "simulation_key.csv", index=False)
    print(f"Wrote {len(trades):,} trades and {len(labels)} account-day labels.")
