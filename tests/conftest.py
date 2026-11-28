from pathlib import Path

import pandas as pd
import pytest

from src.analytics import account_history
from src.feature_engineering import features
from src.preprocessing import read_ledger

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def raw():
    return pd.DataFrame([
        ["T1", "A", "F1", "Energy", "2025-01-06T09:00", "2025-01-06T10:00", 100, 98, 5, 2],
        ["T2", "A", "F2", "Tech", "2025-01-06T09:30", "2025-01-06T11:00", 50, 54, 10, 1],
        ["T3", "A", "F2", "Tech", "2025-01-07T09:00", "2025-01-07T10:30", 60, 55, 10, 1],
    ], columns=["transaction_id", "account_id", "instrument", "sector", "open_time", "close_time",
                "open_price", "close_price", "quantity", "cost"])


@pytest.fixture(scope="session")
def sample_days():
    ledger = read_ledger((ROOT / "data/sample_transactions.csv").read_bytes())
    trades = ledger[ledger.account_id.eq("AC-101")]
    return features(account_history(trades, 500000)[0])
