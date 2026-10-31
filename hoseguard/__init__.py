"""Research-cutoff enforcement and input-access logging (Phase 3A.1, fail-closed revision PR 1).

Rules enforced here:
  * a cutoff is validated (hoseguard.policy.check_cutoff) before any input is opened;
  * inputs are read only through a ValidatedInput from hoseguard.validate_input (data manifest, safe path,
    size + SHA-256, schema, ISO dates, nothing after the research cutoff). There is no default data path:
    the data directory comes from HOSE_DATA_DIR or an explicit argument;
  * the guard refuses non-compliant inputs; it does not filter them. Inputs must be pre-trimmed outside the
    research environment;
  * a cutoff copy of the raw SQLite is written to a unique temporary file (one per call), verified, and moved
    into place only after the access record was durably written; on any failure the call raises, the temporary
    file is removed and the destination is left exactly as it was (absent or unchanged);
  * every read is appended to the access log (HOSE_ACCESS_LOG, default outputs/access_log.jsonl) with the
    input name, path, SHA-256, cutoff, rows, min/max date and status.

Derivative SQLite format written by raw_copy_until (COPY_FORMAT):
  prices           the validated table, same schema, rows with date <= cutoff, original row order;
  source_files     RECONSTRUCTED from the copied rows: (source_file TEXT PRIMARY KEY, n_rows INTEGER), one row per
                   distinct prices.source_file. The input's own source_files content is not copied: it may describe
                   rows after the cutoff. hoseqa.io.verify_raw() therefore reports accurate counts for the copy;
  guard_provenance key/value record of the derivation (format, input name, input SHA-256, manifest vintage and
                   producer, cutoff, rows, min/max date, creation time).
Other tables of the input are not copied.

hoseguard is a guard rail against mistakes, not a security sandbox: a process with file-system access can
still bypass it. Legacy callers that pass bare paths (e.g. raw_copy_until(cutoff, dest)) are refused.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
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


def log_access(v: ValidatedInput, cutoff, rows, dmin, dmax, note="", status="ok"):
    """Append one access record and fsync it. Raises if the record cannot be written."""
    lp = _log_path()
    lp.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": Path(sys.argv[0]).name, "input": v.name, "file": str(v.path),
           "sha256": v.sha256, "cutoff": str(pd.Timestamp(cutoff).date()), "rows_returned": int(rows),
           "min_date": None if dmin is None else str(dmin), "max_date": None if dmax is None else str(dmax),
           "status": status, "note": note}
    with open(lp, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _need(v, kind):
    if not isinstance(v, ValidatedInput):
        raise InputRejected("a ValidatedInput from hoseguard.validate_input(name) is required; bare paths and the former "
                            "hard-coded raw path are no longer accepted")
    if v.kind != kind:
        raise InputRejected(f"{v.name}: expected a {kind} input, got {v.kind}")


COPY_FORMAT = "hoseguard_cutoff_copy_v1"


def raw_copy_until(cutoff, dest, source: ValidatedInput | None = None) -> Path:
    """Copy rows with date <= cutoff of a validated SQLite input into a new SQLite file `dest` (format: module doc).

    Outcome is all-or-nothing: on return, `dest` holds the verified copy and the access log holds a record with
    status 'copied'; on any exception (including a failing access log), `dest` is exactly as before the call."""
    c = check_cutoff(cutoff)                       # before touching any file
    _need(source, "sqlite")
    if "source_file" not in source.columns:
        raise InputRejected(f"{source.name}: raw_copy_until needs a 'source_file' column to reconstruct source_files")
    dest = Path(dest)
    if dest.resolve().is_relative_to(source.root):
        raise InputRejected(f"destination {dest} must be outside the research data directory {source.root}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    t, dc, cs = source.table, source.date_column, str(c.date())
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".partial", dir=dest.parent)   # unique per call
    os.close(fd)
    tmp = Path(tmp_name)
    logged = False
    try:
        reverify(source)
        src = sqlite3.connect(f"{source.path.as_uri()}?mode=ro", uri=True)
        out = sqlite3.connect(tmp)
        try:
            (ddl,) = src.execute("select sql from sqlite_master where type='table' and name=?", (t,)).fetchone()
            out.execute(ddl)
            cur = src.execute(f'select * from "{t}" where "{dc}" <= ? order by rowid', (cs,))
            ph = ",".join("?" * len(source.columns))
            n = 0
            while True:
                rows = cur.fetchmany(100_000)
                if not rows:
                    break
                out.executemany(f'insert into "{t}" values ({ph})', rows)
                n += len(rows)
            if n == 0:
                raise InputRejected(f"{source.name}: no rows dated <= {cs}")
            out.execute("create table source_files (source_file TEXT PRIMARY KEY, n_rows INTEGER NOT NULL)")
            out.execute(f'insert into source_files select source_file, count(*) from "{t}" group by source_file')
            dmin, dmax = out.execute(f'select min("{dc}"), max("{dc}") from "{t}"').fetchone()
            bad = out.execute(f'select count(*) from "{t}" where "{dc}" > ? or "{dc}" is null', (cs,)).fetchone()[0]
            if bad or dmax > cs:
                raise InputRejected(f"{source.name}: copy contains rows after {cs}")
            sf_rows = out.execute("select coalesce(sum(n_rows), 0) from source_files").fetchone()[0]
            if sf_rows != n:
                raise InputRejected(f"{source.name}: reconstructed source_files counts {sf_rows} rows, copy has {n}")
            prov = {"format": COPY_FORMAT, "input_name": source.name, "input_sha256": source.sha256,
                    "input_vintage": str(source.entry.get("vintage")), "input_producer": str(source.entry.get("producer")),
                    "table": t, "cutoff": cs, "rows": str(n), "min_date": dmin, "max_date": dmax,
                    "source_files": "reconstructed from copied rows; input source_files table not copied",
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
            out.execute("create table guard_provenance (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            out.executemany("insert into guard_provenance values (?, ?)", sorted(prov.items()))
            out.commit()
            if out.execute("pragma quick_check").fetchone()[0] != "ok":
                raise InputRejected(f"{source.name}: copy failed sqlite quick_check")
        finally:
            src.close(); out.close()
        reverify(source)                           # source unchanged during the copy
        # the access record is written (and fsynced) BEFORE the destination changes: if logging fails, dest is untouched
        log_access(source, c, n, dmin, dmax, f"SQL WHERE {dc} <= cutoff; copy -> {dest}", status="copied")
        logged = True
        os.replace(tmp, dest)
    except BaseException as exc:
        if tmp.exists():
            tmp.unlink()
        if logged:                                 # record that the logged copy did not reach its destination
            try:
                log_access(source, c, 0, None, None, f"copy -> {dest} aborted: {type(exc).__name__}", status="aborted")
            except Exception:
                pass
        raise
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
