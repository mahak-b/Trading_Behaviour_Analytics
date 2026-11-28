"""Past-only frequency references and a fixed, documented model input list."""
import pandas as pd

LOOKBACK = 20
MIN_PRIOR = 10
FEATURES = {
    "activity_ratio": ("Activity multiple", "Closed trades divided by the preceding 20 active days' median count (at least 10 prior days)."),
    "hold_minutes": ("Mean hold", "Mean elapsed minutes from opening to closing the day's completed trades."),
    "loss_rate": ("Loss share", "Fraction of the day's trades with net P&L below zero."),
    "loss_streak": ("Longest loss run", "Longest running sequence observed on this date, including losses carried from earlier dates."),
    "cost_bps": ("Cost intensity", "10,000 × total round-trip costs divided by total entry plus exit traded value."),
    "sector_share": ("Largest sector share", "Largest sector's entry value divided by total entry value for closes on this date."),
}


def features(daily):
    if not isinstance(daily.index, pd.DatetimeIndex) or not daily.index.is_monotonic_increasing:
        raise ValueError("Daily observations must be in date order.")
    result = daily.copy()
    result["prior_median_count"] = result.trades.shift(1).rolling(LOOKBACK, min_periods=MIN_PRIOR).median()
    result["activity_ratio"] = result.trades / result.prior_median_count
    return result


def display_value(feature, value):
    if feature in ("loss_rate", "sector_share", "drawdown"):
        return f"{value:.1%}"
    if feature == "activity_ratio":
        return f"{value:.2f}×"
    if feature == "hold_minutes":
        return f"{value:.1f} min"
    if feature == "cost_bps":
        return f"{value:.2f} bps"
    return f"{value:g}"
