# Implementation log

## Plan

1. Map the seven Project 5 outcomes to a reproducible closed-trade ledger and account-level screens.
2. Validate the ledger before aggregation. Reconstruct net realized P&L and changes in realized account value.
3. Build account-day features using only completed trades and preceding active days. Compare a frozen Isolation Forest with a statistical detector.
4. Build independent scoring rules and evidence-based reports, then connect six dashboard sections.
5. Test calculations, temporal boundaries, uploads and the running Streamlit app. Record actual results and package the demo with learning materials.

## Design decisions

- One row represents a completed, long-only round trip. An explicit input contract makes cost accounting and duplicate detection auditable.
- The unit of detection is one active close date for one account. The user sees the same dates in the chart, evaluation and report.
- Synthetic evaluation labels live in a separate file. The normal upload workflow has no label dependency.
- Each account has its own chronological training prefix. This avoids using another account's habits to define normal activity.
- Use exposure at entry to describe the mix of closed trades. Actual holdings concentration requires an inventory ledger and market marks.
- Calculate equity at each distinct close timestamp. Simultaneous closes share a single account value. Include the opening balance in the high-water mark.

## Issues found during implementation

| Observation | Resolution and verification |
|---|---|
| The first chronological split used floating-point multiplication. With 170 eligible dates it produced 118 training dates after truncation. | Replaced the operation with integer percentage arithmetic. The regression test now requires 119 training and 51 later dates. |
| A ledger with dates centuries apart overflowed nanosecond duration subtraction. Offset-bearing times near the nanosecond boundary could also produce an incorrect local date. | Validate ISO timestamp structure, normalize offsets explicitly and retain microsecond resolution. Tests cover mixed offsets, hour-only offsets, next-day rollover and long holding intervals. |
| A fractional-paisa fee could lead to different rounding between the cost total and a trade's net result. | Enforce a two-decimal monetary contract during validation. Added a rejection test and documented the accepted units. |
| The initially configured Chromium launcher lacked a browser executable. | Used a standalone Chromium 143 binary for a real end-to-end test. Browser dependencies remain optional for people running the dashboard. |
| This runtime prevented a separate Jupyter kernel from binding its transport sockets. | Executed all nine notebook code cells in order with in-process IPython, captured the actual outputs, and validated the notebook format. A separate Jupyter frontend was not exercised. |

## Completed verification

- Reinstalled the pinned primary packages into an empty Python 3.12 virtual environment on Linux. The package dependency check passed.
- Executed the Pytest suite in that environment: **54 passed**. It includes all six Streamlit sections, account switching and every historical chart view.
- Launched the real Streamlit HTTP service, checked its health endpoint and opened the app in Chromium. Downloaded the sample, rejected an invalid upload, supplied a valid renamed account with missing opening capital, entered the capital, saw the expected net P&L, rendered the unlabeled detector and downloaded both exports. Verified 180 exported dates and 51 scored dates for that uploaded account. No browser page errors occurred during the test.
- Captured the overview directly from the running app using only fictional data. Inspected it for readable labels, layout and charts.
- Ran the simulation again with seed 42 and compared both regenerated CSVs byte for byte against the bundled pair. Both matched.
- Ran the benchmark in the development environment and again in the clean environment. Both produced 11 TP, 0 FP, 10 FN and 183 TN for Isolation Forest. The baseline produced 17 TP, 2 FP, 4 FN and 181 TN. Thresholds were kept fixed after assessment.
- Ran all nine notebook code cells in sequence. The saved notebook retains its calculated tables, narrative outputs and three Plotly figures.
- Checked the README coverage matrix against the seven items on pages 2–3 of the original assignment. The implementation supports the requested local demonstration using either the supplied fictional history or a compatible CSV.
- The documented Windows commands use PowerShell paths. Runtime and browser checks were performed on Linux. Real brokerage integration and real-world predictive validation are outside the demonstrated scope.
