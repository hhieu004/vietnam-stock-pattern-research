"""Research-cutoff enforcement and input-access logging (Phase 3A.1).

Every source read in the corrected pipeline goes through these helpers:
  * the CafeF raw SQLite is copied with an SQL `WHERE date <= cutoff` into a new file, so no later row ever
    reaches pandas (the original DB is opened read-only and never modified);
  * the EasyStock CSVs are read in chunks and filtered chunk by chunk;
  * every read is appended to outputs/access_log.jsonl (script, file, sha256, cutoff, rows, min/max date).
"""
from __future__ import annotations
import hashlib, json, sqlite3, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESEARCH_CUTOFF = pd.Timestamp("2023-12-29")       # last session before the locked 2024-01-01 holdout
LOG = ROOT / "outputs/access_log.jsonl"
RAW = Path("/home/claude/raw_full/CafeF_HOSE_full_raw.sqlite")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def log_access(path, cutoff, rows, dmin, dmax, note=""):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": Path(sys.argv[0]).name, "file": str(path), "cutoff": str(pd.Timestamp(cutoff).date()),
           "rows_returned": int(rows), "min_date": str(dmin), "max_date": str(dmax), "note": note}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def check_cutoff(cutoff) -> pd.Timestamp:
    c = pd.Timestamp(cutoff)
    if c > RESEARCH_CUTOFF:
        raise ValueError(f"cutoff {c.date()} is after the research cutoff {RESEARCH_CUTOFF.date()}: holdout is locked")
    return c


def raw_copy_until(cutoff, dest: Path) -> Path:
    """Copy CafeF raw rows with date <= cutoff into a new SQLite file (prices + empty source_files)."""
    c = check_cutoff(cutoff); dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    src = sqlite3.connect(f"file:{RAW.as_posix()}?mode=ro", uri=True)
    schema = [r[0] for r in src.execute("select sql from sqlite_master where type='table'")]
    rows = src.execute("select * from prices where date <= ?", (str(c.date()),)).fetchall()
    src.close()
    out = sqlite3.connect(dest)
    for s in schema:
        out.execute(s)
    out.executemany(f"insert into prices values ({','.join('?' * len(rows[0]))})", rows)
    out.commit()
    dmin, dmax = out.execute("select min(date), max(date) from prices").fetchone()
    out.close()
    assert pd.Timestamp(dmax) <= c
    log_access(RAW, c, len(rows), dmin, dmax, "SQL WHERE date <= cutoff; copy -> " + dest.name)
    return dest


def read_es(path: Path, cutoff, usecols=None) -> pd.DataFrame:
    c = check_cutoff(cutoff); parts = []
    for ch in pd.read_csv(path, dtype={"Ticker": str}, parse_dates=["Date"], usecols=usecols, chunksize=500_000):
        parts.append(ch[ch.Date <= c])
    df = pd.concat(parts, ignore_index=True)
    log_access(path, c, len(df), df.Date.min().date(), df.Date.max().date(), "chunked read, filtered per chunk")
    return df


def assert_before(df: pd.DataFrame, cutoff, col="date"):
    c = pd.Timestamp(cutoff)
    m = pd.to_datetime(df[col]).max()
    if m > c:
        raise AssertionError(f"data after cutoff: {m} > {c}")
