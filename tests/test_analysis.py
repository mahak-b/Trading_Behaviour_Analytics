import numpy as np
import pandas as pd
import pytest

from src.analytics import account_history, sector_mix
from src.anomaly_detection import detect, evaluate
from src.data_generator import generate
from src.feature_engineering import features
from src.insights import observations, report_text
from src.preprocessing import validate
from src.scoring import discipline


def test_reproducible_generator():
    a, key = generate(seed=4, days=24, accounts=1)
    b, key_b = generate(seed=4, days=24, accounts=1)
    assert a.equals(b) and key.equals(key_b)
    assert key.injected.sum() > 0 and "injected" not in a
    assert np.allclose(validate(a).net_pnl, validate(a).realized_pnl)


def test_accounting_and_peak(raw):
    t = validate(raw)
    days, curve = account_history(t, 1000)
    assert days.net_pnl.tolist() == [27, -51]
    assert days.gross_pnl.sum() - days.cost.sum() == days.net_pnl.sum()
    assert curve.equity.tolist() == [988, 1027, 976]
    assert curve.drawdown.iloc[0] == pytest.approx(.012)
    assert days.drawdown.max() == pytest.approx(51 / 1027)
    assert days.sector_share.tolist() == [0.5, 1]
    assert days.hold_minutes.tolist() == [75, 90]
    assert days.cost_bps.iloc[0] == pytest.approx(3 * 10000 / (990 + 1040))
    assert sector_mix(t).sum() == pytest.approx(100)


def test_same_instant_has_one_realized_value(raw):
    raw.loc[1, "close_time"] = raw.loc[0, "close_time"]
    _, curve = account_history(validate(raw), 1000)
    assert curve.equity.tolist() == [1027, 976]
    assert curve.drawdown.iloc[0] == 0


def test_streak_carries_across_dates_and_zero_breaks_it(raw):
    raw.loc[1, "close_price"] = 49
    days, _ = account_history(validate(raw), 1000)
    assert days.loss_streak.tolist() == [2, 3]
    raw.loc[1, ["close_price", "cost"]] = [50, 0]
    days, _ = account_history(validate(raw), 1000)
    assert days.loss_streak.tolist() == [1, 1]


@pytest.mark.parametrize("balance", [0, -1, np.nan, np.inf])
def test_invalid_balance(raw, balance):
    with pytest.raises(ValueError):
        account_history(validate(raw), balance)


def test_first_reference_and_future_independence(sample_days):
    d = sample_days.copy()
    assert d.activity_ratio.iloc[:10].isna().all()
    assert d.prior_median_count.iloc[10] == d.trades.iloc[:10].median()
    d.iloc[-1, d.columns.get_loc("trades")] = 999
    assert features(d).prior_median_count.equals(sample_days.prior_median_count)
    with pytest.raises(ValueError):
        features(d.iloc[::-1])


def test_ml_split_and_no_label_leakage(sample_days):
    a = detect(sample_days)
    assert len(a.train) == 119 and len(a.scored) == 51
    assert a.train.index.max() < a.scored.index.min()
    modified = sample_days.copy()
    modified["injected"] = 1
    modified.loc[modified.index[-1], "cost_bps"] = 800
    b = detect(modified)
    pd.testing.assert_frame_equal(a.scored.iloc[:-1], b.scored.iloc[:-1])
    assert (a.scored.forest_flag == (a.scored.anomaly_score > 0)).all()


def test_constant_training_column(sample_days):
    d = sample_days.copy()
    d["cost_bps"] = 0.0
    d.loc[d.index[-1], "cost_bps"] = 10
    s = detect(d).scored
    assert np.isinf(s.z_max.iloc[-1]) and s.z_flag.iloc[-1]
    assert np.isfinite(s.z_max.iloc[:-1]).all()


def test_small_ledger_and_thresholds(sample_days):
    assert discipline(sample_days.iloc[:29]).value is None
    assert discipline(sample_days.iloc[:30]).value is not None
    assert detect(sample_days.iloc[:44]).scored.empty
    assert not detect(sample_days.iloc[:45]).scored.empty


def test_score_caps_and_independence(sample_days):
    d = sample_days.copy()
    for level, expected in [(0, 100), (1, 0)]:
        d["activity_ratio"] = 1 + 2 * level
        d["cost"] = level * d.turnover * .002
        d["sector_share"] = .2 + .8 * level
        d["loss_streak"] = 5 * level
        d["drawdown"] = .5 * level
        d["forest_flag"] = True
        score = discipline(d)
        assert score.value == expected
        assert score.recent.index.min() > score.prior.index.max()
        assert len(score.recent) == len(score.prior) == 20
        assert score.table["Points deducted"].sum() == 100 - expected


def test_metrics_and_incomplete_labels():
    frame = pd.DataFrame({"forest_flag": [1, 1, 0, 0], "z_flag": [0, 0, 0, 0]})
    truth = pd.Series([1, 0, 1, 0])
    metrics = evaluate(frame, truth)
    assert metrics.loc["Isolation Forest", ["TN", "FP", "FN", "TP"]].tolist() == [1, 1, 1, 1]
    assert metrics.loc["Isolation Forest", "f1"] == .5
    assert metrics.loc["Z-score", "precision"] == 0
    assert evaluate(frame, None).empty
    with pytest.raises(ValueError):
        evaluate(frame, truth.iloc[:2])


def test_personalized_and_short_reports(sample_days):
    for days in [sample_days, sample_days.iloc[:3]]:
        score, result = discipline(days), detect(days)
        items = observations(days, score, result)
        text = report_text("EXAMPLE", "Fictional sample", 500000, days, score, result, items)
        assert "EXAMPLE" in text and f"{days.net_pnl.sum():,.2f}" in text
        assert all(i.evidence and i.scope and i.reason for i in items)
        if score.value:
            assert "Educational alert" in text and str(score.value) in text
        else:
            assert "insufficient history" in text
