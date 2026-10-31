"""SYNTHETIC fixtures for hoseguard tests. Not market data.

Values are generated deterministically (symbols 'SYA', 'SYB', 'SYC'; prices and volumes are arbitrary).
Tests that need rows "after the research cutoff" lower the cutoff to TEST_CUTOFF instead, so no fixture
ever carries a date in or after 2024.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pandas as pd

from hoseguard import manifest as M

TEST_CUTOFF = pd.Timestamp("2015-12-31")     # patched research cutoff used by the out-of-range tests
RAW_COLUMNS = ["symbol", "date", "close", "adjusted_close", "change_text", "volume_match", "value_match",
               "volume_deal", "value_deal", "open", "high", "low", "source_file"]
ES_COLUMNS = ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]


def synthetic_dates(start="2015-06-01", end="2015-12-31") -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, end)]


def raw_rows(dates, symbols=("SYA", "SYB", "SYC")):
    rows = []
    for k, s in enumerate(symbols):
        for i, d in enumerate(dates):
            c = round(10.0 + k + 0.01 * i, 2)
            rows.append((s, d, c, c, "0 (0,00%)", 1000 + i, round(c * (1000 + i) / 1000, 3), 0, 0.0, c, c, c, "SYNTHETIC"))
    return rows


def write_sqlite(path: Path, rows, columns=RAW_COLUMNS, table="prices") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(f"create table {table} ({', '.join(columns)})")
    con.execute("create table source_files (name text, n_rows integer)")
    con.executemany(f"insert into {table} values ({','.join('?' * len(columns))})", rows)
    con.execute("insert into source_files values ('SYNTHETIC', ?)", (len(rows),))
    con.commit(); con.close()
    return path


def write_csv(path: Path, rows, columns=ES_COLUMNS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(columns); w.writerows(rows)
    return path


def es_rows(dates, symbols=("SYA", "SYB")):
    return [(s, d, 5.0, 5.1, 4.9, round(5.0 + 0.01 * i, 2), 100 + i) for s in symbols for i, d in enumerate(dates)]


def entry(ddir: Path, name: str, rel: str, kind: str, date_column: str, columns, table=None, **over) -> dict:
    """Manifest entry computed from the file itself (honest), with optional overrides to simulate errors."""
    p = ddir / rel
    if kind == "sqlite":
        con = sqlite3.connect(p)
        n, lo, hi = con.execute(f'select count(*), min("{date_column}"), max("{date_column}") from {table}').fetchone()
        con.close()
    else:
        d = pd.read_csv(p, dtype=str)[date_column]
        n, lo, hi = len(d), d.min(), d.max()
    e = {"name": name, "path": rel, "kind": kind, "date_column": date_column, "columns": list(columns), "rows": int(n),
         "bytes": p.stat().st_size, "sha256": M.sha256_file(p), "min_date": lo, "max_date": hi,
         "vintage": "synthetic", "producer": "tests/synthetic_inputs.py", "notes": "SYNTHETIC test fixture"}
    if table:
        e["table"] = table
    e.update(over)
    return e


def write_manifest(ddir: Path, entries, cutoff: pd.Timestamp, **over) -> Path:
    m = {"manifest_version": 1, "research_cutoff": str(cutoff.date()), "files": list(entries)}
    m.update(over)
    p = ddir / M.MANIFEST_NAME
    p.write_text(json.dumps(m), encoding="utf-8")
    return p
