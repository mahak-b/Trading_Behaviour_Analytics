"""Build evidence, rules and scope notes from the selected account."""
from dataclasses import dataclass

from .scoring import RULES


@dataclass
class Observation:
    title: str
    evidence: str
    reason: str
    scope: str
    alert: bool = False


EXPLANATIONS = {
    "bursts": ("Counts dates with at least twice the preceding median number of closes.",
               "Closing frequency measures completed positions. It cannot reveal why orders were placed."),
    "cost_bps": ("Combines the costs and traded values in each window to measure fees per unit of turnover.",
                 "Only costs recorded in the ledger enter this comparison."),
    "sector_share": ("Averages the largest daily sector share of entry value over each window.",
                     "The same sector need not dominate each day. Open holdings are outside the ledger."),
    "repeated": ("Counts dates on which at least three consecutive net losses had accumulated.",
                 "A loss sequence can cross midnight. A run can occur by chance."),
    "drawdown": ("Uses the worst peak-to-trough decline observed at a close in each window.",
                 "The high-water mark can predate the window. Intratrade price movements are unobserved."),
}


def observations(days, score, detection):
    items = []
    if score.value is not None:
        for rule, (_, row) in zip(RULES, score.table.iterrows()):
            reason, scope = EXPLANATIONS[rule[0]]
            items.append(Observation(row["Indicator"],
                         f"{row['Recent']} in the latest {len(score.recent)} active dates, "
                         f"compared with {row['Previous']} in the preceding {len(score.prior)}.",
                         f"{reason} The prototype deducts {row['Points deducted']:.1f} of {row['Weight']} points.",
                         scope, row["Points deducted"] > 0))
    eligible = days.dropna(subset=["activity_ratio"])
    if len(eligible):
        day = eligible.activity_ratio.idxmax()
        row = eligible.loc[day]
        items.append(Observation("Largest increase in closing activity",
                     f"{day:%d %b %Y}: {int(row.trades)} closes against a preceding median of "
                     f"{row.prior_median_count:g} ({row.activity_ratio:.2f}×).",
                     "This date has the largest ratio of actual closes to its own trailing reference.",
                     "The reference uses up to 20 earlier active dates. Inactive dates do not enter the count."))
    flags = detection.scored
    if not flags.empty and flags.forest_flag.any():
        day = flags.loc[flags.forest_flag, "anomaly_score"].idxmax()
        items.append(Observation("Highest-scoring unusual date",
                     f"{day:%d %b %Y}: score {flags.at[day, 'anomaly_score']:.3f}. "
                     + flags.at[day, "context"] + ".",
                     "The score crosses the fitted forest cutoff of zero. The two comparisons show the "
                     "largest absolute standardized differences from the training reference.",
                     "These comparisons give context. They do not identify a cause or exact tree contributions.", True))
    if not items:
        items.append(Observation("Building an account history",
                     f"{len(days)} active close date(s) available. A trailing comparison begins after 10 earlier dates.",
                     "The history is too short to compare distinct review windows.",
                     "The accounting totals are available for this ledger."))
    return items


def report_text(account, source, balance, days, score, detection, items):
    start, end = days.index.min(), days.index.max()
    lines = [f"# Historical behavior report · {account}", "",
             f"{source} | {start:%d %b %Y} – {end:%d %b %Y} | INR", "",
             f"- Completed trades: {int(days.trades.sum()):,} on {len(days)} active dates.",
             f"- Gross realized P&L: INR {days.gross_pnl.sum():,.2f}.",
             f"- Recorded transaction costs: INR {days.cost.sum():,.2f}.",
             f"- Net realized P&L: INR {days.net_pnl.sum():,.2f}.",
             f"- Opening / closing realized value: INR {balance:,.2f} / INR {days.equity.iloc[-1]:,.2f}.",
             f"- Maximum realized drawdown: {days.drawdown.max():.2%}.",
             f"- Historical discipline score: {score.value if score.value is not None else 'insufficient history'}"
             + (" / 100." if score.value is not None else "."), ""]
    if score.value is not None:
        lines += [f"Score window: {score.recent.index.min():%d %b %Y} – {score.recent.index.max():%d %b %Y}. "
                  f"Prior window: {score.prior.index.min():%d %b %Y} – {score.prior.index.max():%d %b %Y}.", ""]
    if detection.scored.empty:
        lines += [detection.reason, ""]
    else:
        s = detection.scored
        lines += [f"Isolation Forest flagged {s.forest_flag.sum()} of {len(s)} later dates "
                  f"({s.index.min():%d %b %Y} – {s.index.max():%d %b %Y}). "
                  f"The model learned from {len(detection.train)} earlier dates.", ""]
    for item in items:
        heading = f"Educational alert — {item.title}" if item.alert else item.title
        lines += [f"## {heading}", "", item.evidence, "", item.reason, "", item.scope, ""]
    lines += ["## Interpretation", "",
              "This educational review describes completed long-only trades in a single currency. "
              "Realized account value assumes fixed opening capital and zero cash flows. "
              "Score weights are illustrative. An unusual date can have an ordinary explanation. "
              "Synthetic validation measures recovery of injected scenarios only."]
    return "\n".join(lines) + "\n"
