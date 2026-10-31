"""Read-only access to the raw CafeF database.

The raw layer is immutable: the database is opened with ``mode=ro`` and its
SHA-256 is recorded before and after every pipeline run.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "symbol", "date", "close", "adjusted_close", "change_text", "volume_match",
    "value_match", "volume_deal", "value_deal", "open", "high", "low", "source_file",
]


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    # flatten {"value": x, "justification": ...} entries
    flat = {}
    for k, v in cfg.items():
        flat[k] = v["value"] if isinstance(v, dict) and "value" in v else v
    flat["_raw"] = cfg
    return flat


def open_ro(path: str | Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)


def file_sha256(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_raw(path: str | Path) -> dict:
    """Integrity + snapshot counts straight from SQL (independent of pandas)."""
    con = open_ro(path)
    q = lambda s: con.execute(s).fetchone()[0]
    cols = [r[1] for r in con.execute("pragma table_info(prices)")]
    out = {
        "quick_check": q("pragma quick_check"),
        "columns": cols,
        "columns_match": cols == RAW_COLUMNS,
        "rows": q("select count(*) from prices"),
        "symbols": q("select count(distinct symbol) from prices"),
        "dates": q("select count(distinct date) from prices"),
        "first_date": q("select min(date) from prices"),
        "last_date": q("select max(date) from prices"),
        "symbols_last_date": q("select count(*) from prices where date=(select max(date) from prices)"),
        "duplicate_keys": q("select count(*) from (select symbol,date,count(*) n from prices group by 1,2 having n>1)"),
        "null_any_field": q("select count(*) from prices where " + " or ".join(f"{c} is null" for c in RAW_COLUMNS)),
        "volume_match_zero": q("select count(*) from prices where volume_match=0"),
        "close_ne_adjusted": q("select count(*) from prices where abs(close-adjusted_close)>1e-7"),
        "close_outside_hl": q("select count(*) from prices where close>high+1e-7 or close<low-1e-7"),
        "open_outside_hl": q("select count(*) from prices where open>high+1e-7 or open<low-1e-7"),
        "high_lt_low": q("select count(*) from prices where high<low"),
        "nonpositive_any_price": q("select count(*) from prices where close<=0 or adjusted_close<=0 or open<=0 or high<=0 or low<=0"),
        "rows_2018_01_23": q("select count(*) from prices where date='2018-01-23'"),
        "rows_2018_01_24": q("select count(*) from prices where date='2018-01-24'"),
        "source_files": q("select count(*) from source_files"),
        "source_file_rows_sum": q("select sum(n_rows) from source_files"),
    }
    con.close()
    return out


_CT_RE = re.compile(r"^\s*([+-]?[\d.,]+)\s*\(\s*([+-]?[\d.,]+)\s*%\s*\)\s*$")


def _vn_number(s: pd.Series) -> pd.Series:
    # Vietnamese format: '.' thousands separator, ',' decimal separator.
    return pd.to_numeric(s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")


def parse_change_text(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'+0,27 (+5,74%)' -> (0.27, 5.74). Unparseable -> NaN."""
    m = s.astype(str).str.extract(_CT_RE)
    return _vn_number(m[0]), _vn_number(m[1])


def load_prices(path: str | Path) -> pd.DataFrame:
    con = open_ro(path)
    df = pd.read_sql("select * from prices", con)
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    cal = np.sort(df["date"].unique())
    df["di"] = np.searchsorted(cal, df["date"].values).astype(np.int32)
    df["ct_abs"], df["ct_pct"] = parse_change_text(df["change_text"])
    # Reference price implied by the exchange change text: ref = close - change
    df["ref_price"] = df["close"] - df["ct_abs"]
    return df
