"""Run with python -m streamlit run app.py from the project directory."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analytics import account_history, sector_mix
from src.anomaly_detection import detect, evaluate
from src.feature_engineering import FEATURES, features
from src.insights import observations, report_text
from src.preprocessing import LedgerError, REQUIRED, read_ledger
from src.scoring import discipline, RULES
from src.visualization import (RED, anomaly_chart, frequency_chart, holding_chart,
                               sector_chart, series_chart)

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data/sample_transactions.csv"
SECTIONS = ["Overview", "Historical Analytics", "Behavioral Intelligence",
            "Anomaly Detection", "Reports", "Methodology"]
st.set_page_config(page_title="Ledger Review · Historical analytics", layout="wide")


@st.cache_data(show_spinner=False)
def load_sample(content):
    return read_ledger(content)


def plot(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "scrollZoom": False})


def window_text(frame):
    return f"{frame.index.min():%d %b %Y} – {frame.index.max():%d %b %Y}"


def money(value):
    sign = "−" if value < 0 else ""
    return f"{sign}₹{abs(value):,.2f}"


def evidence(item):
    with st.container(border=True):
        st.markdown(f"**{item.title}**")
        st.write(item.evidence)
        st.write(item.reason)
        st.caption(item.scope)


def metrics(pairs):
    for cell, (label, value, detail) in zip(st.columns(len(pairs)), pairs):
        cell.metric(label, value, help=detail)


def show_methodology():
    st.header("Methodology")
    st.markdown("#### The ledger")
    st.write("Each row records one completed long-only trade in INR. The fictional sample contains "
             "four accounts with 180 active weekdays each. Times use Asia/Kolkata. Open positions, "
             "deposits and withdrawals are outside this prototype.")
    st.write("Gross P&L = (close price − open price) × quantity. Net P&L subtracts the full round-trip "
             "cost once. Realized value adds cumulative net results to opening capital. Drawdown divides "
             "the fall from the previous peak by that peak, including the opening balance.")
    st.markdown("#### Account-day features")
    st.dataframe(pd.DataFrame(FEATURES.values(), columns=["Feature", "Calculation"]),
                 hide_index=True, width="stretch")
    st.markdown("#### Detection and evaluation")
    st.write("The first 10 active dates build the rolling reference. Of the remaining dates, the earliest "
             "70% train 160 isolation trees. Shorter average paths indicate more unusual combinations. "
             "The forest cutoff uses an assumed training contamination of 5%. Positive displayed scores "
             "exceed that cutoff. The benchmark flags a date when any feature exceeds 3 absolute training "
             "standard deviations. Neither detector learns from the assessment dates or synthetic labels.")
    st.write("The labels mark deliberately simulated changes in activity, losses, fees or sector mix. "
             "Precision measures how many flags matched an injection. Recall measures how many injections "
             "were flagged. F1 balances both. Each account uses its own training reference.")
    st.markdown("#### Discipline score")
    st.write("Start at 100. Each deduction increases linearly from zero at the lower anchor to its full "
             "weight at the upper anchor. Values outside those anchors are clipped. The score uses the "
             "latest 20 eligible active dates, or a shorter equal pair of windows with at least 10 dates "
             "each. The previous window supplies the comparison. All weights and anchors are assumptions.")
    st.dataframe(pd.DataFrame([
        [rule[1], rule[2], f"{rule[3]:.0%}" if rule[5] == "rate" else f"{rule[3]} bps",
         f"{rule[4]:.0%}" if rule[5] == "rate" else f"{rule[4]} bps"]
        for rule in RULES], columns=["Indicator", "Weight", "Begins", "Full deduction"]),
        hide_index=True, width="stretch")
    st.caption("The course of prices between closes, concurrent holdings and motives cannot be inferred. "
               "A different capital assumption changes drawdown and may change the score.")


def main():
    st.sidebar.title("Ledger Review")
    st.sidebar.caption("Historical trading analytics")
    source = st.sidebar.radio("Data source", ["Fictional sample", "Upload CSV"], horizontal=True)
    sample = source == "Fictional sample"
    sample_bytes = SAMPLE.read_bytes()
    file = None
    if not sample:
        file = st.sidebar.file_uploader("Historical ledger", type=["csv"])
    st.sidebar.download_button("Download sample CSV", sample_bytes, "sample_transactions.csv", "text/csv")
    with st.sidebar.expander("CSV format"):
        st.caption("UTF-8, up to 10 MiB and 50,000 rows. Enter one completed long trade per row. "
                   "Prices and round-trip costs are in INR. Offset-free timestamps use India time.")
        st.code(", ".join(REQUIRED), language=None, wrap_lines=True)
        st.caption("Optional: realized_pnl (net), starting_equity (one positive amount per account), "
                   "side (long). Use whole positive quantities. IDs must be unique within the file.")
    if not sample and file is None:
        st.header("Upload a historical ledger")
        st.write("Choose a CSV in the sidebar. The sample download shows the expected columns.")
        return
    try:
        ledger = load_sample(sample_bytes) if sample else read_ledger(file.getvalue())
    except LedgerError as exc:
        st.header("Check your CSV")
        st.error(str(exc))
        return
    account = st.sidebar.selectbox("Account", sorted(ledger.account_id.unique()))
    trades = ledger[ledger.account_id.eq(account)]
    if "starting_equity" in trades:
        balance = float(trades.starting_equity.iloc[0])
    else:
        balance = st.sidebar.number_input("Opening realized account value (INR)", min_value=0.01,
                                          value=None, key=f"balance-{file.file_id}-{account}",
                                          help="Enter the balance immediately before the first close.")
        if balance is None:
            st.info("Enter opening account value in the sidebar to calculate realized value and drawdown.")
            return
    section = st.sidebar.radio("Section", SECTIONS)
    st.sidebar.divider()
    st.sidebar.caption(f"{len(ledger):,} validated trades · {ledger.account_id.nunique()} account(s)")
    daily, instants = account_history(trades, balance)
    days = features(daily)
    detection = detect(days)
    scored = detection.scored
    score = discipline(days)
    items = observations(days, score, detection)
    score_label = "Pending" if score.value is None else f"{score.value:.1f} / 100"
    st.caption(f"{source}  /  {account}  /  {window_text(days)}")
    if section == "Overview":
        st.title("Account overview")
        st.caption(f"{len(days)} active close dates · Opening realized value {money(balance)}")
        metrics([("Net realized P&L", money(days.net_pnl.sum()), "Gross P&L less recorded costs."),
                 ("Completed trades", f"{len(trades):,}", "Each row represents one completed round trip."),
                 ("Transaction costs", money(days.cost.sum()), "Recorded round-trip costs across the account.")])
        metrics([("Maximum drawdown", f"{days.drawdown.max():.2%}", "Measured at closes, including opening capital."),
                 ("Discipline score", score_label, "Rule-based score for the recent review window."),
                 ("Unusual dates", f"{scored.forest_flag.sum()} / {len(scored)}" if not scored.empty else "Pending",
                  "Forest flags among held-out dates only.")])
        st.divider()
        st.subheader("Cumulative net realized P&L")
        plot(series_chart(days.cumulative_net, "INR"), "overview-pnl")
        a, b = st.columns(2)
        with a:
            st.subheader("Closing activity")
            plot(frequency_chart(days), "overview-freq")
        with b:
            st.subheader("Historical observation")
            evidence(next((item for item in items if item.title == "Largest increase in closing activity"), items[0]))
    elif section == "Historical Analytics":
        st.header("Historical analytics")
        view = st.selectbox("Analysis", ["P&L and account value", "Frequency and holding periods",
                                        "Costs and concentration", "Drawdown"])
        if view == "P&L and account value":
            st.subheader("Daily net realized P&L")
            plot(series_chart(days.net_pnl, "INR", "bars"), "daily-net")
            st.subheader("Realized account value at each close")
            st.caption(f"Opening balance {money(balance)}. Simultaneous closes are aggregated.")
            plot(series_chart(instants.equity, "INR"), "value")
        elif view == "Frequency and holding periods":
            st.subheader("Closed trades per active day")
            plot(frequency_chart(days), "frequency")
            st.subheader("Holding period distribution")
            plot(holding_chart(trades), "holding")
        elif view == "Costs and concentration":
            st.subheader("Daily transaction costs")
            plot(series_chart(days.cost, "INR", "bars"), "cost")
            st.subheader("Sector mix of completed trades")
            st.caption("Entry value weights every completed position. This describes historical activity.")
            plot(sector_chart(sector_mix(trades)), "sectors")
            st.subheader("Largest sector share by date")
            plot(series_chart(100 * days.sector_share, "% of entry value"), "daily-sector")
        else:
            st.subheader("Decline from realized peak")
            st.caption("Larger values mean a deeper decline. Measurements occur at close timestamps.")
            plot(series_chart(100 * instants.drawdown, "Drawdown (%)", color=RED), "drawdown")
        with st.expander("Validated trades"):
            st.dataframe(trades[["transaction_id", "instrument", "sector", "open_time", "close_time",
                                 "quantity", "gross_pnl", "cost", "net_pnl"]], hide_index=True, width="stretch")
    elif section == "Behavioral Intelligence":
        st.header("Behavioral intelligence")
        st.metric("Historical discipline score", score_label)
        if score.value is None:
            st.info("The score needs 30 active close dates, including 10 to establish the first activity baseline.")
        else:
            st.caption(f"Recent: {window_text(score.recent)}  ·  Previous: {window_text(score.prior)}")
            st.dataframe(score.table.round({"Points deducted": 2}), hide_index=True, width="stretch")
            st.caption("Score = 100 minus total deductions, rounded once. Each deduction rises between "
                       "the two anchors. Rubric assumptions are documented under Methodology.")
        st.subheader("Historical observations")
        only_alerts = st.checkbox("Show educational alerts only")
        visible = [item for item in items if item.alert or not only_alerts]
        if not visible:
            st.caption("No rules or model flags produced an alert for this review.")
        for item in visible:
            evidence(item)
    elif section == "Anomaly Detection":
        st.header("Anomaly detection")
        if scored.empty:
            st.info(detection.reason)
            return
        st.caption(f"Training: {window_text(detection.train)} ({len(detection.train)} dates)  ·  "
                   f"Assessment: {window_text(scored)} ({len(scored)} dates)")
        metrics([("Forest flags", int(scored.forest_flag.sum()), "Positive anomaly scores."),
                 ("Z-score flags", int(scored.z_flag.sum()), "Any feature beyond 3 training standard deviations."),
                 ("Both detectors", int((scored.forest_flag & scored.z_flag).sum()), "Dates flagged by both methods.")])
        st.subheader("Held-out anomaly scores")
        st.caption("The dotted line is the trained cutoff. Diamonds mark Isolation Forest flags.")
        plot(anomaly_chart(scored), "anomaly")
        table = scored.copy()
        if sample:
            labels = pd.read_csv(ROOT / "data/simulation_key.csv", parse_dates=["date"])
            key = labels[labels.account_id.eq(account)].set_index("date")
            st.subheader("Recovery of injected events")
            st.dataframe(evaluate(scored, key.injected).round(3), width="stretch")
            st.caption("TP = injection flagged · FN = injection missed · FP = ordinary date flagged · TN = ordinary date unflagged. "
                       "Metrics use only this account’s assessment dates.")
            table = table.join(key[["scenario"]])
        else:
            st.caption("Precision and recall require verified labels. CSV uploads show detector outputs only.")
        st.subheader("Date-level evidence")
        subset = st.selectbox("Dates to inspect", ["Either detector flagged", "Forest flagged", "All assessment dates"])
        if subset == "Either detector flagged":
            table = table[table.forest_flag | table.z_flag]
        elif subset == "Forest flagged":
            table = table[table.forest_flag]
        if len(table):
            day = st.selectbox("Inspect date", table.sort_values("anomaly_score", ascending=False).index,
                               format_func=lambda x: x.strftime("%d %b %Y"))
            st.write(table.at[day, "context"])
            st.caption("These are the two largest standardized departures from training means. "
                       "They provide context for the observation, rather than causal attribution.")
            st.dataframe(table.drop(columns="context").round(3), width="stretch")
        else:
            st.info("No assessment dates match this selection.")
    elif section == "Reports":
        st.header("Account report")
        report = report_text(account, source, balance, days, score, detection, items)
        c1, c2 = st.columns(2)
        c1.download_button("Download report (.md)", report, "account_report.md", "text/markdown")
        c2.download_button("Download daily ledger (.csv)", days.join(scored).to_csv(), "account_days.csv", "text/csv")
        st.markdown(report)
    else:
        show_methodology()


if __name__ == "__main__":
    main()
