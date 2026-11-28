import pandas as pd
import pytest

from src.preprocessing import LedgerError, read_ledger, validate


def test_upload_equivalent_to_frame(raw):
    assert read_ledger(raw.to_csv(index=False).encode()).equals(validate(raw))


@pytest.mark.parametrize("content", [b"", b"  ", b"transaction_id,account_id\n", b"\xff", b"a,a\n1,2",
                                    b'a,b\n"unclosed', b"a,b\n1,2,3", b"a,b\n1"])
def test_invalid_files(content):
    with pytest.raises(LedgerError):
        read_ledger(content)


def test_missing_column(raw):
    with pytest.raises(LedgerError, match="sector"):
        validate(raw.drop(columns="sector"))


def test_header_only(raw):
    with pytest.raises(LedgerError, match="no completed"):
        read_ledger(raw.iloc[:0].to_csv(index=False).encode())


@pytest.mark.parametrize("col,value", [
    ("instrument", " "), ("open_time", "tomorrow"), ("close_time", "2024-01-01"),
    ("quantity", 0), ("quantity", 0.5), ("cost", -1), ("open_price", 0),
    ("close_price", float("inf")), ("account_id", None), ("realized_pnl", 9999),
    ("starting_equity", 0), ("side", "short"), ("cost", "abc"),
])
def test_invalid_row(raw, col, value):
    if col not in raw:
        raw[col] = {"side": "long", "realized_pnl": 0, "starting_equity": 1000}[col]
    raw[col] = raw[col].astype(object)
    raw.loc[0, col] = value
    with pytest.raises(LedgerError, match="row"):
        validate(raw)


def test_duplicate_reference(raw):
    raw.loc[2, "transaction_id"] = raw.loc[0, "transaction_id"]
    with pytest.raises(LedgerError, match="Duplicate"):
        validate(raw)


def test_mixed_timezone_converts_before_grouping(raw):
    raw.loc[0, "open_time"] = "2025-01-05T19:00:00Z"
    raw.loc[0, "close_time"] = "2025-01-05T21:00:00Z"
    trade = validate(raw).set_index("transaction_id").loc["T1"]
    assert trade.date == pd.Timestamp("2025-01-06")
    assert trade.hold_minutes == 120


def test_inconsistent_account_capital(raw):
    raw["starting_equity"] = [100, 100, 101]
    with pytest.raises(LedgerError, match="constant"):
        validate(raw)


def test_leading_zero_ids_and_optional_pnl(raw):
    raw["account_id"] = "0010"
    raw["realized_pnl"] = [-12, 39, -51]
    clean = read_ledger(raw.to_csv(index=False).encode("utf-8-sig"))
    assert clean.account_id.unique().tolist() == ["0010"]
    assert clean.net_pnl.tolist() == [-12, 39, -51]


def test_long_timestamp_difference_uses_safe_datetime_resolution(raw):
    raw.loc[0, ["open_time", "close_time"]] = ["1680-04-04", "2250-04-03"]
    assert validate(raw).hold_minutes.max() > 200_000_000


def test_sub_paisa_cost_rejected(raw):
    raw["cost"] = 0.1234
    with pytest.raises(LedgerError, match="two decimal"):
        validate(raw)


@pytest.mark.parametrize("stamp, expected", [
    ("2025-01-01T20:00:00+05", "2025-01-01T20:30:00"),
    ("2262-04-11T22:00:00Z", "2262-04-12T03:30:00"),
])
def test_explicit_offset_preserves_local_date(raw, stamp, expected):
    raw.loc[0, ["open_time", "close_time"]] = stamp
    trade = validate(raw).set_index("transaction_id").loc["T1"]
    assert trade.close_time == pd.Timestamp(expected)
    assert trade.date == pd.Timestamp(expected).as_unit("us").normalize()
