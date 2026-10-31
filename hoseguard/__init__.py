"""Research-cutoff enforcement and input-access logging (Phase 3A.1, fail-closed revision PR 1).

Rules enforced here:
  * a cutoff is validated (hoseguard.policy.check_cutoff) before any input is opened;
  * inputs are read only through a ValidatedInput from hoseguard.validate_input (data manifest, safe path,
    size + SHA-256, schema, ISO dates, nothing after the research cutoff). There is no default data path:
    the data directory comes from HOSE_DATA_DIR or an explicit argument;
  * the guard refuses non-compliant inputs; it does not filter them. Inputs must be pre-trimmed outside the
    research environment;
  * a cutoff copy of the raw SQLite is written to a temporary file and moved into place only after it passed
    its own checks; on any failure nothing is left behind (a pre-existing destination is left untouched);
  * every read is appended to the access log (HOSE_ACCESS_LOG, default outputs/access_log.jsonl) with the
    input name, path, SHA-256, cutoff, rows and min/max date.

hoseguard is a guard rail against mistakes, not a security sandbox: a process with file-system access can
still bypass it. Legacy callers that pass bare paths (e.g. raw_copy_until(cutoff, dest)) are refused.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

from . import policy
from .policy import (RESEARCH_CUTOFF, EARLIEST_CUTOFF, GuardError, CutoffError, InputRejected,  # noqa: F401
                     check_cutoff)
from .manifest import ValidatedInput, validate_input, reverify, data_dir, sha256_file  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "outputs/access_log.jsonl"


def _log_path() -> Path:
    p = os.environ.get("HOSE_ACCESS_LOG")
    return Path(p) if p else DEFAULT_LOG


def log_access(v: ValidatedInput, cutoff, rows, dmin, dmax, note=""):
    lp = _log_path()
    lp.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": Path(sys.argv[0]).name, "input": v.name, "file": str(v.path),
           "sha256": v.sha256, "cutoff": str(pd.Timestamp(cutoff).date()), "rows_returned": int(rows),
           "min_date": None if dmin is None else str(dmin), "max_date": None if dmax is None else str(dmax), "note": note}
    with open(lp, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _need(v, kind):
    if not isinstance(v, ValidatedInput):
        raise InputRejected("a ValidatedInput from hoseguard.validate_input(name) is required; bare paths and the former "
                            "hard-coded raw path are no longer accepted")
    if v.kind != kind:
        raise InputRejected(f"{v.name}: expected a {kind} input, got {v.kind}")


def raw_copy_until(cutoff, dest, source: ValidatedInput | None = None) -> Path:
    """Copy rows with date <= cutoff of a validated SQLite input into a new SQLite file `dest`.
    The copy has the source schema (all tables created, only the validated table filled)."""
    c = check_cutoff(cutoff)                       # before touching any file
    _need(source, "sqlite")
    dest = Path(dest)
    if dest.resolve().is_relative_to(source.root):
        raise InputRejected(f"destination {dest} must be outside the research data directory {source.root}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.partial-{os.getpid()}")
    t, dc, cs = source.table, source.date_column, str(c.date())
    try:
        reverify(source)
        if tmp.exists():
            tmp.unlink()
        src = sqlite3.connect(f"{source.path.as_uri()}?mode=ro", uri=True)
        out = sqlite3.connect(tmp)
        try:
            for (sql,) in src.execute("select sql from sqlite_master where type='table' and sql is not null"):
                out.execute(sql)
            cur = src.execute(f'select * from "{t}" where "{dc}" <= ? order by rowid', (cs,))
            ph = ",".join("?" * len(source.columns))
            n = 0
            while True:
                rows = cur.fetchmany(100_000)
                if not rows:
                    break
                out.executemany(f'insert into "{t}" values ({ph})', rows)
                n += len(rows)
            out.commit()
            if n == 0:
                raise InputRejected(f"{source.name}: no rows dated <= {cs}")
            dmin, dmax = out.execute(f'select min("{dc}"), max("{dc}") from "{t}"').fetchone()
            bad = out.execute(f'select count(*) from "{t}" where "{dc}" > ? or "{dc}" is null', (cs,)).fetchone()[0]
        finally:
            src.close(); out.close()
        if bad or dmax > cs:
            raise InputRejected(f"{source.name}: copy contains rows after {cs}")
        reverify(source)                           # source unchanged during the copy
        os.replace(tmp, dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    log_access(source, c, n, dmin, dmax, f"SQL WHERE {dc} <= cutoff; copy -> {dest.name}")
    return dest


def read_csv_until(source: ValidatedInput, cutoff, usecols=None, dtype=None, chunksize=500_000) -> pd.DataFrame:
    """Read a validated CSV input, keeping rows with date <= cutoff. The date column is parsed strictly
    (format %Y-%m-%d, errors raise). The whole file is already known to end on or before the research cutoff."""
    c = check_cutoff(cutoff)
    _need(source, "csv")
    reverify(source)
    dc = source.date_column
    if usecols is not None and dc not in usecols:
        usecols = list(usecols) + [dc]
    dt = {dc: str, **(dtype or {})}
    parts = []
    for ch in pd.read_csv(source.path, dtype=dt, usecols=usecols, chunksize=chunksize, encoding="utf-8-sig"):
        ch[dc] = pd.to_datetime(ch[dc], format="%Y-%m-%d", errors="raise")
        parts.append(ch[ch[dc] <= c])
    df = pd.concat(parts, ignore_index=True)
    reverify(source)
    assert_before(df, c, dc)
    lo, hi = (df[dc].min().date(), df[dc].max().date()) if len(df) else (None, None)
    log_access(source, c, len(df), lo, hi, "validated CSV, strict dates, filtered to cutoff")
    return df


def read_es(source: ValidatedInput, cutoff, usecols=None) -> pd.DataFrame:
    """EasyStock CSV (columns Ticker, Date, ...) through the manifest; Ticker kept as text."""
    _need(source, "csv")
    return read_csv_until(source, cutoff, usecols=usecols, dtype={"Ticker": str} if "Ticker" in source.columns else None)


def assert_before(df: pd.DataFrame, cutoff, col="date"):
    """Raise if any value of `col` is missing or after `cutoff` (checked after loading)."""
    c = check_cutoff(cutoff)
    d = pd.to_datetime(df[col], format="%Y-%m-%d") if not pd.api.types.is_datetime64_any_dtype(df[col]) else df[col]
    if d.isna().any():
        raise InputRejected(f"{int(d.isna().sum())} missing values in {col}")
    if len(d) and d.max() > c:
        raise InputRejected(f"data after cutoff: {d.max()} > {c}")
