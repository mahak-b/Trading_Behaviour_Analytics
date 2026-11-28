"""Independent, illustrative discipline rubric over a recent review window."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .feature_engineering import display_value

# field, label, maximal deduction, lower anchor, upper anchor, unit
RULES = [
    ("bursts", "High-frequency dates", 20, 0, 0.40, "rate"),
    ("cost_bps", "Cost intensity", 15, 2, 10, "cost_bps"),
    ("sector_share", "Sector concentration", 20, 0.45, 0.95, "rate"),
    ("repeated", "Dates with a loss run", 20, 0.10, 0.70, "rate"),
    ("drawdown", "Realized drawdown", 25, 0.01, 0.10, "rate"),
]


@dataclass
class Score:
    value: float | None
    table: pd.DataFrame
    recent: pd.DataFrame
    prior: pd.DataFrame


def describe_period(days):
    return {"bursts": days.activity_ratio.ge(2).mean(),
            "cost_bps": 10000 * days.cost.sum() / days.turnover.sum(),
            "sector_share": days.sector_share.mean(), "repeated": days.loss_streak.ge(3).mean(),
            "drawdown": days.drawdown.max()}


def discipline(days):
    eligible = days.dropna(subset=["activity_ratio"])
    size = min(20, len(eligible) // 2)
    if size < 10:
        return Score(None, pd.DataFrame(), days.iloc[:0], days.iloc[:0])
    recent, prior = eligible.iloc[-size:], eligible.iloc[-2*size:-size]
    current, history = describe_period(recent), describe_period(prior)
    rows = []
    for field, label, weight, low, high, unit in RULES:
        points = weight * np.clip((current[field] - low) / (high - low), 0, 1)
        def fmt(x):
            return display_value("loss_rate" if unit == "rate" else unit, x)
        rows.append({"Indicator": label, "Recent": fmt(current[field]), "Previous": fmt(history[field]),
                     "Deduction begins": fmt(low), "Full deduction": fmt(high), "Weight": weight,
                     "Points deducted": float(points)})
    table = pd.DataFrame(rows)
    return Score(round(float(100 - table["Points deducted"].sum()), 1), table, recent, prior)
