# Ledger Review

**AI-powered trading behavior and risk analytics · Arihant Plus Project 5**

Ledger Review turns completed trades into an account-specific historical review. It shows where costs changed the result, how frequently the account closed positions, when losses clustered, and which dates looked unusual compared with earlier activity. Every observation is linked to numbers in the ledger. The sample, instruments and accounts are fictional.

![Fictional account AC-101 in the working dashboard](docs/overview.png)

## Run on Windows

Install 64-bit Python 3.12. Extract the ZIP, open PowerShell in the folder containing `app.py`, and run the commands below. The explicit environment interpreter works with standard PowerShell execution settings. An internet connection is needed for initial package installation. The application then runs locally without API keys.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually [localhost:8501](http://localhost:8501). Stop the process with Ctrl+C. On macOS or Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` for the next commands.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.experiment
.\.venv\Scripts\python.exe -m src.data_generator --seed 42 --out regenerated
```

The last command writes a new pair of CSVs in a separate folder. The app uses the pair in `data/`. To explore the optional notebook, install JupyterLab and ipykernel in the environment and open `notebooks/exploratory_analysis.ipynb` with its Python kernel.

## A three-minute demo

1. Open **AC-101 → Overview**. Its 973 closes earned ₹3,546.71 before costs. Recorded costs of ₹3,860.63 brought the net result to **−₹313.92**. The account finished at ₹499,686.08 on opening capital of ₹500,000.
2. Open **Historical Analytics → Drawdown**. The worst decline at a close was **0.63%** from the realized high-water mark. Switch to costs and concentration to see which sectors accounted for entry value.
3. Open **Anomaly Detection**, select **09 Sep 2025** and read the evidence. There were 14 closes against a trailing median of four. Trades lasted 6.1 minutes on average, against 63.4 minutes in training. This was a deliberately injected activity burst.
4. Open **Behavioral Intelligence**. The recent score is **89.4/100**. Expand the explanation in the table by reading across one row. Loss-run dates accounted for five deducted points. The score is an independent rule-based summary.
5. Download the Markdown report and daily CSV under **Reports**. For a different account, use the sidebar selector. For an upload demonstration, download the sample and import it through **Upload CSV**. The uploaded copy has usable analytics and no attached evaluation key.

## Assignment coverage

| Project 5 requirement | Working implementation | Where to inspect it |
|---|---|---|
| Historical activity and realized P&L | Gross and net P&L, closing frequency, cumulative realized result and cost reconciliation | Overview, Historical Analytics, report |
| Excessive frequency and repeated losses | High-activity dates relative to an account's trailing median, loss frequency, cross-date consecutive loss runs | Frequency chart, Behavioral Intelligence, daily CSV |
| Holding, costs, concentration and drawdown | Elapsed-time distribution, absolute costs and basis points, weighted sector mix, timestamp-level high-water marks | Historical Analytics |
| Unusual behavioral changes | Six account-day features, Isolation Forest, independent Z-score benchmark, held-out flags and contextual evidence | Anomaly Detection |
| Personalized behavior reports | Selected account, input source, date ranges, exact totals, observations, scoring and limitations | Reports, Markdown and CSV exports |
| Transparent discipline score | Five capped deductions, weights and anchors, previous-window comparisons and minimum history | Behavioral Intelligence, Methodology |
| Educational alerts and historical comparisons | Evidence, comparator, trigger, limitations and a filter for triggered alerts | Behavioral Intelligence, Reports |

## Structure and workflow

| Location | Responsibility |
|---|---|
| `app.py`, `.streamlit/config.toml` | Account selection, upload flow, six dashboard sections, restrained visual theme |
| `src/data_generator.py`, `data/` | Fixed-seed simulation, sample transaction ledger and separate evaluation key |
| `src/preprocessing.py` | Read UTF-8 CSV, validate schema and chronology, reconcile P&L |
| `src/analytics.py` | Account-day ledger, realized equity curve, weighted sector mix |
| `src/feature_engineering.py` | Past-only activity comparison and list of model inputs |
| `src/anomaly_detection.py`, `src/experiment.py` | Chronological fit, later scores, per-account and pooled evaluation |
| `src/scoring.py`, `src/insights.py` | Independent scoring, evidence, explanations and export text |
| `src/visualization.py` | Shared Plotly figures for financial and behavioral measures |
| `notebooks/exploratory_analysis.ipynb` | Executable exploration with the same source functions as the app |
| `tests/`, `docs/` | Automated checks, optional browser smoke test, screenshot, learning and interview guides |

Python handles the app and data flow. Pandas and NumPy perform validation, time grouping and arithmetic. Scikit-learn fits the forest, Plotly draws the figures, Streamlit provides the local interface and Pytest verifies behavior. The file-based history can be reviewed and regenerated without a database or model download.

## Data contract

One row represents one **completed long-only round trip**, including its full round-trip cost. The entry and exit prices must belong to the same quantity. Import partial fills or partial exits only after matching them into completed lots with correctly allocated costs. Use anonymous account identifiers and one currency (INR).

| Column | Meaning and validation |
|---|---|
| `transaction_id` | Unique, nonempty text across the uploaded file. An exact duplicate or conflicting reuse rejects the import. |
| `account_id`, `instrument`, `sector` | Nonempty text. Numeric-looking identifiers retain leading zeros. |
| `open_time`, `close_time` | ISO timestamps, for example `2025-09-09T10:05:00`. Naive timestamps use India time. Explicit offsets are converted to India time. Close must be at or after open. |
| `open_price`, `close_price` | Positive prices per unit. Monetary fields accept up to two decimal places. |
| `quantity` | Positive whole units. |
| `cost` | Nonnegative total round-trip cost in INR. Include each charge once. |
| `realized_pnl` (optional) | Net realized result. Checked against the computed value, with a one-paisa tolerance. |
| `starting_equity` (optional) | Positive balance immediately before the first included close, constant per account. If absent, the app asks for it. |
| `side` (optional) | The supported value is `long`, case-insensitive. Without the column every row is interpreted as long. |

The importer checks missing fields, duplicate column names, row widths, types, nonfinite values and logical consistency. A validation error blocks the import, usually with example row numbers. This preserves the ledger total. Extra columns are ignored. Input is limited to 10 MiB and 50,000 rows. Individual numeric magnitudes and per-trade turnover are capped at INR 1 trillion or its numeric equivalent for this local prototype.

### Synthetic dataset

Seed 42 creates **4,236 trades across four accounts and 720 active account-days**, spanning 6 January through 12 September 2025. Fictional instruments have industry labels, whole quantities, intraday timestamps and explicit costs. The weekday calendar omits exchange-specific holidays. Prices are synthetic trade-level observations. There is no underlying exchange price feed. The generator introduces activity bursts, consecutive losing closes, single-sector days and higher fee rates. The flags record what was injected. Ordinary draws can still look unusual.

`data/simulation_key.csv` contains `account_id,date,injected,scenario`. The generator and evaluation script use it. It joins onto already-scored dates in the sample dashboard only. CSV uploads receive predictions without claimed precision or recall.

## Calculations and features

For a trade with opening price ₹100, closing price ₹104, quantity 10 and round-trip cost ₹5, gross P&L is ₹40 and net P&L is ₹35. Realized account value equals opening capital plus cumulative net P&L. If a realized peak is ₹1,000 and the next realized value is ₹940, drawdown is (1,000 − 940) / 1,000 = 6%.

| Measure | Calculation | Interpretation |
|---|---|---|
| Closing count and activity multiple | Trades closing on the account-day divided by the median count over up to 20 preceding active dates, with at least 10 prior dates | Context for a burst in completed positions |
| Mean hold | Average elapsed minutes from open to close | Change in the pace of closing trades |
| Loss share | Count with net P&L below zero / completed trades | Fraction of positions that ended in a loss after costs |
| Longest loss run | Maximum running consecutive losses observed on that date, carrying the previous date's run forward | Detects repeated losses in sequence. A zero or gain breaks the run. Ties in close time use transaction ID order. |
| Cost intensity | 10,000 × total costs / total traded value at entry **and** exit | Basis points lost to recorded costs per unit of turnover |
| Largest sector share | Maximum sector entry value / total entry value of that date's closes | Indicates concentration of completed trade activity |
| Realized drawdown | (Running peak − realized value) / running peak at each distinct close, with opening capital included | Worst daily drawdown is used for scoring. The model omits it because a persistent drawdown may reflect earlier dates. |
| Daily account value and net result | Last realized value of the day, daily net P&L and cumulative net P&L | The accounting history behind the reports |

Ratio denominators for turnover and entry value must be positive by validation. Only active days have a daily row. Dates with fewer than ten prior active dates retain missing values for the activity multiple. Simultaneous closes share one equity observation. A negative modeled balance can produce a drawdown above 100%.

## Model and held-out results

Each account is processed independently and in chronological order. After 10 warm-up dates, use the first 70% of eligible dates (rounded down) for training. Require 24 training and 8 assessment dates. For the sample this yields 119 training and 51 later dates per account. The model and statistical parameters are frozen during assessment. Earlier assessment dates can enter a later date's trailing count because those earlier closes are already known. No test results set any threshold.

The forest uses 160 trees, seed 42, scikit-learn's automatic sample size and an assumed 5% training contamination. Smaller partitions isolate rare combinations quickly. The displayed score negates `decision_function`. Values above zero receive a flag. The baseline flags any feature more than three population standard deviations from its training mean. For a constant training feature, a new value is treated as a departure. The two largest standardized feature gaps give readable context for a flag. They are descriptive comparisons, not attributions from the trees.

**Pooled results from 204 held-out account-days, including 21 injected events.** These are micro-level counts combined before computing each metric. The dashboard shows results for the selected account instead.

| Detector | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 1.000 | 0.524 | 0.688 | 11 | 0 | 10 | 183 |
| Three-standard-deviation rule | 0.895 | 0.810 | 0.850 | 17 | 2 | 4 | 181 |

| Injected scenario | Held-out dates | Forest flags | Z-score flags |
|---|---:|---:|---:|
| Activity burst | 8 | 6 | 8 |
| Higher fee rate | 5 | 3 | 5 |
| Loss run | 4 | 1 | 1 |
| Sector focus | 4 | 1 | 3 |
| Ordinary date | 183 | 0 | 2 |

The simpler rule achieved higher F1 on these simulated changes. Some injections directly shift one feature, which suits a per-feature rule. Both detectors missed three of the four injected loss-run days. With few trades per date, random losses can resemble an injection. Recovery on this generator gives no estimate of real-world effectiveness.

## How the historical discipline score works

Compare the latest 20 eligible active dates with the immediately preceding 20. If fewer than 40 dates are eligible, use the largest equal pair available, with at least 10 dates per window. This requires at least 30 active dates including warm-up. Shorter histories show a pending score.

For each indicator, the deduction is its weight multiplied by `clip((observed − lower) / (upper − lower), 0, 1)`. Subtract the sum from 100 and round once to one decimal. Only the recent window determines the score. The previous window supplies historical context. No predicted anomaly label enters the calculation.

| Recent-window indicator | Weight | Lower → upper anchors | Reason |
|---|---:|---|---|
| Share of dates with activity multiple ≥ 2 | 20 | 0% → 40% | Counts unusually frequent closing days relative to this account |
| Total costs / combined turnover, in basis points | 15 | 2 → 10 bps | Captures fee burden even when gross P&L is near zero |
| Average daily largest sector share | 20 | 45% → 95% | Measures reliance on a narrow sector mix |
| Share of dates that reach a loss run ≥ 3 | 20 | 10% → 70% | Highlights recurring clusters of losing closes |
| Maximum realized drawdown in the review window | 25 | 1% → 10% | Gives more weight to historical declines in account value |

For AC-101 the recent loss-run share was 25%. Its deduction was 20 × (0.25 − 0.10) / (0.70 − 0.10) = **5 points**. The weights and ranges are prototype assumptions. The score represents this rubric and period only. It has no validated psychological or predictive meaning.

## Verification and scope

Run the tests and the experiment using the Windows commands above. The automated suite covers input validation, fee and P&L reconciliation, simultaneous closes, losses crossing days, opening-balance drawdown, warm-up boundaries, temporal leakage, reproducibility, score limits and dashboard navigation. The optional browser test drives a running server, uploads valid and invalid CSVs and verifies both downloads. To repeat it, install Playwright in the environment, run `python -m playwright install chromium`, then `python tests/browser_smoke.py` with that environment's interpreter. The implementation log records the executed checks.

This educational prototype assumes constant opening capital, no external cash flows, a single currency, whole units and completed long positions. Its realized curve omits open-position and intraday mark-to-market losses. Sector mix is a turnover-style proxy. Real concurrent holdings, leverage, trader intent and future returns cannot be reconstructed from these records. The prototype has no order entry or live market connection.

Future extensions would require additional evidence: position snapshots and prices for holdings exposure, cash-flow records for reconciled equity, and consented historical data with independently reviewed changes for out-of-sample validation. A prospective review could then calibrate the alert rate and evaluate whether users understand the explanations.

## Study materials and references

Start with [the learning guide](docs/LEARNING_GUIDE.md), rehearse with [the interview guide](docs/INTERVIEW_GUIDE.md), and consult [the implementation log](docs/IMPLEMENTATION_LOG.md) for verification details.

All five suggested repository pages and READMEs were publicly readable during development. They were reviewed as conceptual references. The implementation, data generator, scoring formula, report text and charts were written for this project. No repository code, data or assets were incorporated.

| Reference | Documentation reviewed | License information visible |
|---|---|---|
| [Journedge](https://github.com/TheQuantum-Dev/journedge) | CSV import, journal analytics and architecture | MIT license file |
| [Smart Trading Journal](https://github.com/Stennas/Smart-Trading-Journal) | Streamlit journal and dashboard overview | No explicit license identified on the reviewed repository page |
| [Trading Dashboard](https://github.com/JordanChen02/trading-dashboard) | Streamlit, Pandas and Plotly daily analytics | README states MIT |
| [EdgeStats Dashboard](https://github.com/fahadrahmaan/edgestats-dashboard) | CSV-based reports, performance and drawdown | No explicit license identified on the reviewed repository page |
| [Anomaly Detection](https://github.com/AmirhosseinHonardoust/Anomaly-Detection) | Synthetic events and a statistical comparison | MIT license file |

Primary implementation references: [scikit-learn Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html), [classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html), [Streamlit documentation](https://docs.streamlit.io/) and [Plotly Python](https://plotly.com/python/).
