"""All-or-nothing validation for a UTF-8, single-currency, closed-trade ledger."""
import csv
from io import StringIO

import numpy as np
import pandas as pd

REQUIRED = ["transaction_id", "account_id", "instrument", "sector", "open_time", "close_time",
            "open_price", "close_price", "quantity", "cost"]
OPTIONAL = ["realized_pnl", "starting_equity", "side"]
TIMEZONE = "Asia/Kolkata"
MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 50_000


class LedgerError(ValueError):
    """A validation issue that can be displayed to the person importing a CSV."""


def _check_rows(mask, message):
    if mask.any():
        rows = ", ".join(str(i + 2) for i in np.flatnonzero(mask)[:5])
        raise LedgerError(f"{message} Check CSV row(s) {rows} (header is row 1).")


def _timestamps(series, name):
    # Naive timestamps are local civil time. Offset-bearing ISO strings denote instants.
    offset = r"(?:[Zz]|[+-](?:[01]\d|2[0-3])(?::?[0-5]\d)?)"
    clock = r"[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?"
    iso = rf"\d{{4}}-\d{{2}}-\d{{2}}(?:{clock}(?:{offset})?)?"
    _check_rows(~series.str.fullmatch(iso), f"{name} needs an ISO date or timestamp.")
    aware = series.str.contains(rf"{clock}{offset}$", regex=True)
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[us]")
    if aware.any():
        instants = pd.to_datetime(series[aware], format="ISO8601", utc=True, errors="coerce")
        local = instants.dt.as_unit("us").dt.tz_convert(TIMEZONE).dt.tz_localize(None)
        result.loc[aware] = local
    if (~aware).any():
        local = pd.to_datetime(series[~aware], format="ISO8601", errors="coerce")
        result.loc[~aware] = local.dt.as_unit("us")
    _check_rows(result.isna(), f"{name} needs an ISO date or timestamp.")
    return result


def read_ledger(content):
    if len(content) > MAX_BYTES:
        raise LedgerError("The CSV exceeds 10 MiB. Use a smaller account history.")
    try:
        raw = content.decode("utf-8-sig")
        reader = csv.reader(StringIO(raw), strict=True)
        header = [name.strip() for name in next(reader)]
        if len(set(header)) != len(header):
            raise LedgerError("Each CSV column name must be unique.")
        for n, row in enumerate(reader, 1):
            if row and len(row) != len(header):
                raise LedgerError(f"CSV row {n+1} has a different field count from the header.")
            if n > MAX_ROWS:
                raise LedgerError("Use at most 50,000 transaction rows.")
        frame = pd.read_csv(StringIO(raw), dtype=str, keep_default_na=False)
    except (UnicodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, StopIteration) as exc:
        raise LedgerError("Provide a nonempty, comma-separated UTF-8 CSV with a header.") from exc
    frame.columns = header
    return validate(frame)


def validate(frame):
    missing = [name for name in REQUIRED if name not in frame]
    if missing:
        raise LedgerError("Missing required columns: " + ", ".join(missing))
    if frame.empty:
        raise LedgerError("The ledger contains no completed trades.")
    if len(frame) > MAX_ROWS:
        raise LedgerError("Use at most 50,000 transaction rows.")
    df = frame[[c for c in REQUIRED + OPTIONAL if c in frame]].copy().reset_index(drop=True)
    for col in df:
        df[col] = df[col].astype("string").str.strip()
        _check_rows(df[col].isna() | df[col].eq(""), f"{col} is missing.")
    _check_rows(df.transaction_id.duplicated(keep=False), "Duplicate transaction_id.")
    if "side" in df:
        _check_rows(df.side.str.lower().ne("long"), "Only closed long positions are supported.")
    for col in ["open_time", "close_time"]:
        df[col] = _timestamps(df[col], col)
    _check_rows(df.close_time < df.open_time, "close_time precedes open_time.")
    for col in ["open_price", "close_price", "quantity", "cost", "starting_equity", "realized_pnl"]:
        if col not in df:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        _check_rows(~np.isfinite(df[col]) | df[col].abs().gt(1e12),
                    f"{col} needs a finite number within ±1 trillion.")
    for col in ["open_price", "close_price", "quantity", "starting_equity"]:
        if col in df:
            _check_rows(df[col] <= 0, f"{col} must be positive.")
    _check_rows(df.quantity.mod(1).ne(0), "quantity must be a whole number.")
    _check_rows(df.cost < 0, "cost must be zero or positive.")
    for col in ["open_price", "close_price", "cost", "starting_equity", "realized_pnl"]:
        if col in df:
            _check_rows(~np.isclose(df[col], df[col].round(2), rtol=0, atol=1e-8),
                        f"{col} must have at most two decimal places.")
    if "starting_equity" in df:
        _check_rows(df.groupby("account_id").starting_equity.transform("nunique") > 1,
                    "starting_equity must be constant within an account.")
    df["entry_value"] = df.open_price * df.quantity
    df["turnover"] = (df.open_price + df.close_price) * df.quantity
    _check_rows(df.turnover.gt(1e12), "Per-trade turnover exceeds the supported INR 1 trillion.")
    df["gross_pnl"] = ((df.close_price - df.open_price) * df.quantity).round(2)
    df["net_pnl"] = (df.gross_pnl - df.cost).round(2)
    if "realized_pnl" in df:
        _check_rows(~np.isclose(df.realized_pnl, df.net_pnl, atol=0.01000001, rtol=0),
                    "realized_pnl must match calculated net P&L within one paisa.")
    df["hold_minutes"] = (df.close_time - df.open_time).dt.total_seconds() / 60
    df["date"] = df.close_time.dt.normalize()
    return df.sort_values(["account_id", "close_time", "transaction_id"]).reset_index(drop=True)
