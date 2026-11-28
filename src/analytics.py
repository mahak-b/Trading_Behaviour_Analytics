"""Account-level accounting. Monetary figures use INR and net P&L after costs."""
import numpy as np
import pandas as pd


def account_history(trades, opening_balance):
    """Return a daily ledger and a realized-equity series at distinct close instants."""
    if trades.empty or trades.account_id.nunique() != 1:
        raise ValueError("Select exactly one nonempty account.")
    if not np.isfinite(opening_balance) or opening_balance <= 0:
        raise ValueError("Opening realized account value must be positive.")
    trades = trades.sort_values(["close_time", "transaction_id"]).copy()
    instants = trades.groupby("close_time").net_pnl.sum().rename("net_pnl").to_frame()
    instants["equity"] = opening_balance + instants.net_pnl.cumsum()
    peak = instants.equity.cummax().clip(lower=opening_balance)
    instants["drawdown"] = (peak - instants.equity) / peak
    instants["date"] = instants.index.normalize()

    loss = trades.net_pnl.lt(0)
    # Zero P&L breaks a run. A run may continue through a day boundary.
    trades["run"] = loss.groupby((~loss).cumsum()).cumsum().astype(int)
    trades["loss"] = loss.astype(int)
    daily = trades.groupby("date").agg(
        trades=("transaction_id", "size"), net_pnl=("net_pnl", "sum"),
        gross_pnl=("gross_pnl", "sum"), cost=("cost", "sum"), turnover=("turnover", "sum"),
        hold_minutes=("hold_minutes", "mean"), loss_rate=("loss", "mean"),
        loss_streak=("run", "max"), entry_value=("entry_value", "sum"))
    sector_values = trades.groupby(["date", "sector"]).entry_value.sum()
    daily["sector_share"] = sector_values.groupby(level=0).max() / daily.entry_value
    daily["cost_bps"] = 10000 * daily.cost / daily.turnover
    daily["equity"] = instants.groupby("date").equity.last()
    daily["drawdown"] = instants.groupby("date").drawdown.max()
    daily["cumulative_net"] = daily.net_pnl.cumsum()
    return daily, instants


def sector_mix(trades):
    values = trades.groupby("sector").entry_value.sum().sort_values()
    return (100 * values / values.sum()).rename("Share of entry value (%)")
