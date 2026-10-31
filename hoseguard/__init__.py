"""Research-cutoff enforcement and input-access logging (Phase 3A.1, fail-closed revision PR 1).

Rules enforced here:
  * a cutoff is validated (hoseguard.policy.check_cutoff) before any input is opened;
  * inputs are read only through a ValidatedInput from hoseguard.validate_input (data manifest, safe path,
    size + SHA-256, schema, ISO dates, nothing after the research cutoff). There is no default data path:
    the data directory comes from HOSE_DATA_DIR or an explicit argument;
  * the guard refuses non-compliant inputs; it does not filter them. Inputs must be pre-trimmed outside the
    research environment;
  * SQLite inputs must be closed, self-contained files (rollback-journal format, no -wal/-shm/-journal sidecar)
    and are read through immutable read-only connections, so the SHA-256 of the file pins every row read;
  * every read is appended to the access log (HOSE_ACCESS_LOG, default outputs/access_log.jsonl) with the
    input name, path, SHA-256, cutoff, rows, min/max date and status; each record is fsynced.

raw_copy_until protocol (cutoff copy of the raw SQLite):
  1. validate the cutoff; re-verify the input (SHA-256 + SQLite snapshot conditions);
  2. copy through an immutable connection into a unique temporary file next to `dest`; verify the copy;
  3. re-verify the input; append + fsync a 'prepared' record carrying a fresh copy_id (also stored in the copy);
  4. os.replace(tmp, dest) -- the commit point;
  5. fsync the directory, then append + fsync a 'committed' record with the same copy_id.
  Guarantees: an exception in steps 1-4 leaves `dest` exactly as before (absent or unchanged) and removes the
  temporary file; if 'prepared' was written, an 'aborted' record is appended (best effort). An exception in
  step 5 is raised as AccessLogIncomplete: `dest` HAS been replaced and holds the copy_id.
  The log + rename pair is NOT a crash-atomic transaction: a process or power failure between steps 3 and 5
  leaves a 'prepared' record without a terminal record. reconcile_access_log() resolves such records from the
  destination itself (committed iff dest's guard_provenance.copy_id equals the record's copy_id).

Derivative SQLite format written by raw_copy_until (COPY_FORMAT):
  prices           the validated table, same schema, rows with date <= cutoff, original row order;
  source_files     RECONSTRUCTED from the copied rows: (source_file TEXT PRIMARY KEY, n_rows INTEGER), one row per
                   distinct prices.source_file. The input's own source_files content is not copied: it may describe
                   rows after the cutoff. hoseqa.io.verify_raw() therefore reports accurate counts for the copy;
  guard_provenance key/value record of the derivation (format, input name, input SHA-256, manifest vintage and
                   producer, cutoff, rows, min/max date, creation time, copy_id).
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
import uuid
from pathlib import Path

import pandas as pd

from . import policy
from .policy import (RESEARCH_CUTOFF, EARLIEST_CUTOFF, GuardError, CutoffError, InputRejected,  # noqa: F401
                     check_cutoff)
from .manifest import (ValidatedInput, validate_input, reverify, data_dir, sha256_file,  # noqa: F401
                       check_sqlite_snapshot, sqlite_snapshot_connect)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "outputs/access_log.jsonl"


def _log_path() -> Path:
    p = os.environ.get("HOSE_ACCESS_LOG")
    return Path(p) if p else DEFAULT_LOG


class AccessLogIncomplete(GuardError):
    """The copy reached its destination, but the final 'committed' access record could not be written."""


def _append_record(rec: dict) -> None:
    lp = _log_path()
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def log_access(v: ValidatedInput, cutoff, rows, dmin, dmax, note="", status="ok", **extra):
    """Append one access record and fsync it. Raises if the record cannot be written."""
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": Path(sys.argv[0]).name, "input": v.name, "file": str(v.path),
           "sha256": v.sha256, "cutoff": str(pd.Timestamp(cutoff).date()), "rows_returned": int(rows),
           "min_date": None if dmin is None else str(dmin), "max_date": None if dmax is None else str(dmax),
           "status": status, "note": note, **extra}
    _append_record(rec)


def _fsync_dir(d: Path) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _need(v, kind):
    if not isinstance(v, ValidatedInput):
        raise InputRejected("a ValidatedInput from hoseguard.validate_input(name) is required; bare paths and the former "
                            "hard-coded raw path are no longer accepted")
    if v.kind != kind:
        raise InputRejected(f"{v.name}: expected a {kind} input, got {v.kind}")


COPY_FORMAT = "hoseguard_cutoff_copy_v1"


def raw_copy_until(cutoff, dest, source: ValidatedInput | None = None) -> Path:
    """Copy rows with date <= cutoff of a validated SQLite input into a new SQLite file `dest`.
    Format, protocol and guarantees: see the module docstring."""
    c = check_cutoff(cutoff)                       # before touching any file
    _need(source, "sqlite")
    if "source_file" not in source.columns:
        raise InputRejected(f"{source.name}: raw_copy_until needs a 'source_file' column to reconstruct source_files")
    dest = Path(dest)
    if dest.resolve().is_relative_to(source.root):
        raise InputRejected(f"destination {dest} must be outside the research data directory {source.root}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    t, dc, cs = source.table, source.date_column, str(c.date())
    copy_id = uuid.uuid4().hex
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".partial", dir=dest.parent)   # unique per call
    os.close(fd)
    tmp = Path(tmp_name)
    prepared = False
    try:
        reverify(source)
        src = sqlite_snapshot_connect(source)      # immutable: reads the validated main-file bytes only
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
            prov = {"format": COPY_FORMAT, "copy_id": copy_id, "input_name": source.name, "input_sha256": source.sha256,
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
        reverify(source)                           # input unchanged (bytes, format, no sidecars) during the copy
        log_access(source, c, n, dmin, dmax, f"SQL WHERE {dc} <= cutoff", status="prepared",
                   copy_id=copy_id, dest=str(dest.resolve()))
        prepared = True
        os.replace(tmp, dest)                      # commit point: nothing after this line may raise before `except`
    except BaseException as exc:
        for f in (tmp, Path(str(tmp) + "-journal")):
            if f.exists():
                f.unlink()
        if prepared:
            try:
                log_access(source, c, 0, None, None, f"{type(exc).__name__}: {exc}", status="aborted",
                           copy_id=copy_id, dest=str(dest.resolve()))
            except Exception:
                pass                               # reconcile_access_log() resolves the open 'prepared' record
        raise
    try:                                           # dest has been replaced from here on
        _fsync_dir(dest.parent)
        log_access(source, c, n, dmin, dmax, "", status="committed", copy_id=copy_id, dest=str(dest.resolve()))
    except Exception as exc:
        raise AccessLogIncomplete(f"{dest} WAS replaced (copy_id {copy_id}) but the commit could not be completed "
                                  f"(directory fsync or 'committed' record): {exc}; "
                                  "run hoseguard.reconcile_access_log()") from exc
    return dest


def _dest_copy_id(dest: Path):
    try:
        con = sqlite3.connect(f"{dest.as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            r = con.execute("select value from guard_provenance where key='copy_id'").fetchone()
        finally:
            con.close()
        return r[0] if r else None
    except (sqlite3.Error, OSError):
        return None


def reconcile_access_log(log_path=None, append: bool = False) -> list[dict]:
    """Resolve 'prepared' copy records that have no terminal ('committed' or 'aborted') record, e.g. after a crash.

    For each one, the destination is inspected read-only:
      committed_unlogged  dest exists and its guard_provenance.copy_id equals the record's copy_id;
      not_at_destination  otherwise (the copy never reached dest, or dest was replaced later by another copy).
    With append=True a 'reconciled' record is appended for each. Returns the resolutions."""
    lp = Path(log_path) if log_path else _log_path()
    recs = [json.loads(x) for x in open(lp)] if lp.exists() else []
    term = {r.get("copy_id") for r in recs if r.get("status") in ("committed", "aborted", "reconciled")}
    out = []
    for r in recs:
        if r.get("status") != "prepared" or r.get("copy_id") in term:
            continue
        found = _dest_copy_id(Path(r["dest"])) if r.get("dest") else None
        res = {"copy_id": r["copy_id"], "dest": r.get("dest"), "input": r.get("input"), "cutoff": r.get("cutoff"),
               "resolution": "committed_unlogged" if found == r["copy_id"] else "not_at_destination"}
        out.append(res)
        if append:
            _append_record({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": Path(sys.argv[0]).name, "status": "reconciled",
                            **res})
    return out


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
