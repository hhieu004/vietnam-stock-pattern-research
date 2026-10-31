"""Manifest-based validation of research inputs (fail-closed).

Every research input lives in one data directory (environment variable HOSE_DATA_DIR) next to a manifest
`data_manifest.json` written by the data owner. An input is usable only through `validate_input`, which
checks, in order, before any price row is returned to Python:

  1. manifest structure, and every declared max_date <= policy.RESEARCH_CUTOFF;
  2. path safety: relative path, no '..', resolved (symlinks followed) inside the data directory, regular file;
  3. size and SHA-256 equal to the manifest;
  4. schema: table/header columns equal to the declared list (same order);
  5. dates: every date value is an ISO 'YYYY-MM-DD' calendar date, none missing, declared row count, min and
     max date match the manifest, and max <= RESEARCH_CUTOFF.

SQLite checks run as SQL aggregates on the date column only. CSV checks stream the file line by line and stop
at the first violation; rows are not retained. Inputs are expected to be pre-trimmed outside the research
environment: the guard refuses a non-compliant file, it never filters one.

Manifest format (version 1):
{
  "manifest_version": 1,
  "research_cutoff": "2023-12-29",
  "files": [
    {"name": "cafef_raw", "path": "cafef_hose_raw_pre2024.sqlite", "kind": "sqlite", "table": "prices",
     "date_column": "date", "columns": ["symbol", "date", ...], "rows": 123, "bytes": 456, "sha256": "...",
     "min_date": "2009-10-28", "max_date": "2023-12-29", "vintage": "...", "producer": "...", "notes": "..."},
    {"name": "es_all", "path": "esall/EasyStock_pre2024.csv", "kind": "csv", "date_column": "Date", ...}
  ]
}
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from . import policy
from .policy import InputRejected, parse_iso_date, CutoffError

MANIFEST_NAME = "data_manifest.json"
MANIFEST_VERSION = 1
KINDS = ("sqlite", "csv")
REQUIRED = ("name", "path", "kind", "date_column", "columns", "rows", "bytes", "sha256", "min_date", "max_date", "vintage", "producer")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SHA = re.compile(r"[0-9a-f]{64}")
ISO_GLOB = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]"


@dataclass(frozen=True)
class ValidatedInput:
    """A manifest entry whose file passed every check. Readers in hoseguard accept only this type."""
    name: str
    path: Path
    kind: str
    sha256: str
    date_column: str
    columns: tuple
    rows: int
    min_date: str
    max_date: str
    table: str | None
    entry: dict
    root: Path


def sha256_file(p: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def data_dir(path: str | os.PathLike | None = None) -> Path:
    """The research data directory: explicit argument or HOSE_DATA_DIR. There is no default location."""
    p = path if path is not None else os.environ.get("HOSE_DATA_DIR")
    if not p:
        raise InputRejected("no data directory: set HOSE_DATA_DIR or pass data_dir explicitly (no default path exists)")
    d = Path(p)
    if not d.is_absolute():
        raise InputRejected(f"data directory must be an absolute path, got {p!r}")
    if not d.is_dir():
        raise InputRejected(f"data directory does not exist: {d}")
    return d.resolve(strict=True)


def _date(s, what) -> str:
    try:
        parse_iso_date(s, what)
    except CutoffError as e:
        raise InputRejected(str(e)) from None
    return s


def _check_entry(e: dict) -> dict:
    if not isinstance(e, dict):
        raise InputRejected(f"manifest entry is not an object: {e!r}")
    miss = [k for k in REQUIRED if k not in e]
    if miss:
        raise InputRejected(f"manifest entry {e.get('name')!r} lacks fields {miss}")
    name = e["name"]
    if not isinstance(name, str) or not IDENT.fullmatch(name):
        raise InputRejected(f"invalid entry name {name!r}")
    if e["kind"] not in KINDS:
        raise InputRejected(f"{name}: unknown kind {e['kind']!r} (allowed: {KINDS})")
    if e["kind"] == "sqlite" and not (isinstance(e.get("table"), str) and IDENT.fullmatch(e["table"])):
        raise InputRejected(f"{name}: sqlite entry needs a valid 'table'")
    cols = e["columns"]
    if not (isinstance(cols, list) and cols and all(isinstance(c, str) and c for c in cols) and len(set(cols)) == len(cols)):
        raise InputRejected(f"{name}: 'columns' must be a non-empty list of distinct names")
    if e["kind"] == "sqlite" and not all(IDENT.fullmatch(c) for c in cols):
        raise InputRejected(f"{name}: sqlite column names must be plain identifiers")
    if e["date_column"] not in cols:
        raise InputRejected(f"{name}: date_column {e['date_column']!r} not in columns")
    for k in ("rows", "bytes"):
        if not (isinstance(e[k], int) and not isinstance(e[k], bool) and e[k] >= 0):
            raise InputRejected(f"{name}: '{k}' must be a non-negative integer")
    if not (isinstance(e["sha256"], str) and SHA.fullmatch(e["sha256"])):
        raise InputRejected(f"{name}: 'sha256' must be 64 lowercase hex characters")
    lo, hi = _date(e["min_date"], f"{name}.min_date"), _date(e["max_date"], f"{name}.max_date")
    if lo > hi:
        raise InputRejected(f"{name}: min_date {lo} > max_date {hi}")
    if parse_iso_date(hi) > policy.RESEARCH_CUTOFF:
        raise InputRejected(f"{name}: declared max_date {hi} is after the research cutoff {policy.RESEARCH_CUTOFF.date()}; "
                            "inputs must be pre-trimmed outside the research environment")
    if not isinstance(e["path"], str) or not e["path"]:
        raise InputRejected(f"{name}: 'path' must be a non-empty string")
    return e


def load_manifest(ddir: Path) -> dict:
    mp = ddir / MANIFEST_NAME
    if mp.is_symlink() or not mp.is_file():
        raise InputRejected(f"manifest {mp} missing or not a regular file")
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise InputRejected(f"manifest {mp} is not valid JSON: {e}") from None
    if not isinstance(m, dict) or m.get("manifest_version") != MANIFEST_VERSION:
        raise InputRejected(f"manifest must be an object with manifest_version {MANIFEST_VERSION}")
    if m.get("research_cutoff") != str(policy.RESEARCH_CUTOFF.date()):
        raise InputRejected(f"manifest research_cutoff {m.get('research_cutoff')!r} != policy {policy.RESEARCH_CUTOFF.date()}")
    files = m.get("files")
    if not isinstance(files, list) or not files:
        raise InputRejected("manifest 'files' must be a non-empty list")
    names = [_check_entry(e)["name"] for e in files]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise InputRejected(f"duplicate manifest names: {sorted(dup)}")
    return m


def safe_path(ddir: Path, rel: str) -> Path:
    """Resolve a manifest path; refuse absolute paths, '..', backslashes and anything resolving outside ddir."""
    pp = PurePosixPath(rel)
    if pp.is_absolute() or "\\" in rel or ".." in pp.parts or rel.startswith("~"):
        raise InputRejected(f"unsafe manifest path {rel!r}")
    p = ddir.joinpath(*pp.parts)
    try:
        r = p.resolve(strict=True)
    except (FileNotFoundError, RuntimeError) as e:
        raise InputRejected(f"input {rel!r} not found: {e}") from None
    if not r.is_relative_to(ddir):
        raise InputRejected(f"input {rel!r} resolves outside the data directory ({r})")
    if not r.is_file():
        raise InputRejected(f"input {rel!r} is not a regular file")
    return r


def _check_dates(values_iter, name):
    """values_iter yields date strings; returns (n, min, max) or raises on the first bad or late value."""
    n, lo, hi, seen = 0, None, None, {}
    cut = str(policy.RESEARCH_CUTOFF.date())
    for v in values_iter:
        n += 1
        if v not in seen:
            if not isinstance(v, str):
                raise InputRejected(f"{name}: missing or non-text date value {v!r}")
            try:
                parse_iso_date(v)
            except CutoffError:
                raise InputRejected(f"{name}: malformed date value {v!r}") from None
            if v > cut:
                raise InputRejected(f"{name}: contains a row dated {v}, after the research cutoff {cut}; refused")
            seen[v] = True
            lo = v if lo is None or v < lo else lo
            hi = v if hi is None or v > hi else hi
    return n, lo, hi


SQLITE_MAGIC = b"SQLite format 3\x00"
SQLITE_SIDECARS = ("-wal", "-shm", "-journal")


def check_sqlite_snapshot(p: Path, name: str) -> None:
    """Require a closed, self-contained SQLite file whose content is exactly its own bytes (so its SHA-256 pins
    every row a reader can see): rollback-journal format (header bytes 18-19 == 1; WAL mode is 2) and no
    -wal, -shm or -journal sidecar next to it. A committed transaction inside a -wal file, or a hot rollback
    journal, would otherwise change what a reader sees without changing the main file's SHA-256.
    Data owner: run `PRAGMA wal_checkpoint(TRUNCATE); PRAGMA journal_mode=DELETE;`, close every connection,
    then compute the manifest."""
    with open(p, "rb") as f:
        head = f.read(100)
    if len(head) < 100 or head[:16] != SQLITE_MAGIC:
        raise InputRejected(f"{name}: not an SQLite 3 database file")
    if head[18] != 1 or head[19] != 1:
        raise InputRejected(f"{name}: SQLite file is in WAL mode or an unknown journal format (header write/read version "
                            f"{head[18]}/{head[19]}, required 1/1); checkpoint it and set journal_mode=DELETE before manifesting")
    side = [s for s in SQLITE_SIDECARS if Path(str(p) + s).exists() or Path(str(p) + s).is_symlink()]
    if side:
        raise InputRejected(f"{name}: SQLite sidecar file(s) {side} present; the input must be a closed, checkpointed single file")


def _sqlite_ro(p: Path) -> sqlite3.Connection:
    """Read-only, immutable connection: SQLite reads only the main file's bytes (no WAL, no journal, no locks).
    Callers must have passed check_sqlite_snapshot (and the SHA-256 check) for `p`."""
    return sqlite3.connect(f"{p.as_uri()}?mode=ro&immutable=1", uri=True)


def sqlite_snapshot_connect(v: "ValidatedInput") -> sqlite3.Connection:
    """Immutable read-only connection to a validated SQLite input (re-checks the snapshot conditions first)."""
    check_sqlite_snapshot(v.path, v.name)
    return _sqlite_ro(v.path)


def _check_sqlite(p: Path, e: dict):
    t, dc = e["table"], e["date_column"]
    con = _sqlite_ro(p)
    try:
        if con.execute("select count(*) from sqlite_master where type='table' and name=?", (t,)).fetchone()[0] != 1:
            raise InputRejected(f"{e['name']}: table {t!r} not found")
        cols = [r[1] for r in con.execute(f'pragma table_info("{t}")')]
        if cols != e["columns"]:
            raise InputRejected(f"{e['name']}: columns {cols} != manifest {e['columns']}")
        bad = con.execute(f'select count(*) from "{t}" where "{dc}" is null or typeof("{dc}") != \'text\' '
                          f'or not ("{dc}" glob \'{ISO_GLOB}\')').fetchone()[0]
        if bad:
            raise InputRejected(f"{e['name']}: {bad} rows with missing or non-ISO dates")
        late = con.execute(f'select count(*) from "{t}" where "{dc}" > ?', (str(policy.RESEARCH_CUTOFF.date()),)).fetchone()[0]
        if late:
            raise InputRejected(f"{e['name']}: {late} rows dated after the research cutoff; refused")
        nrows = con.execute(f'select count(*) from "{t}"').fetchone()[0]
        _, lo, hi = _check_dates((r[0] for r in con.execute(f'select distinct "{dc}" from "{t}"')), e["name"])
        return nrows, lo, hi
    except sqlite3.DatabaseError as err:
        raise InputRejected(f"{e['name']}: not a readable SQLite database: {err}") from None
    finally:
        con.close()


def _check_csv(p: Path, e: dict):
    dc = e["date_column"]
    with open(p, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        header = next(r, None)
        if header != e["columns"]:
            raise InputRejected(f"{e['name']}: header {header} != manifest {e['columns']}")
        k, w = header.index(dc), len(header)

        def dates():
            for i, row in enumerate(r, start=2):
                if len(row) != w:
                    raise InputRejected(f"{e['name']}: line {i} has {len(row)} fields, expected {w}")
                yield row[k]
        return _check_dates(dates(), e["name"])


def validate_input(name: str, ddir: str | os.PathLike | None = None) -> ValidatedInput:
    """Return a ValidatedInput for manifest entry `name`, or raise InputRejected. Never returns price rows."""
    d = data_dir(ddir)
    m = load_manifest(d)
    ent = {x["name"]: x for x in m["files"]}
    if name not in ent:
        raise InputRejected(f"{name!r} is not listed in the manifest (allowed: {sorted(ent)})")
    e = ent[name]
    p = safe_path(d, e["path"])
    if e["kind"] == "sqlite":
        check_sqlite_snapshot(p, name)
    if p.stat().st_size != e["bytes"]:
        raise InputRejected(f"{name}: size {p.stat().st_size} != manifest {e['bytes']}")
    if sha256_file(p) != e["sha256"]:
        raise InputRejected(f"{name}: SHA-256 does not match the manifest")
    n, lo, hi = (_check_sqlite if e["kind"] == "sqlite" else _check_csv)(p, e)
    if e["kind"] == "sqlite":
        check_sqlite_snapshot(p, name)
        if sha256_file(p) != e["sha256"]:
            raise InputRejected(f"{name}: file changed during validation")
    if n != e["rows"]:
        raise InputRejected(f"{name}: {n} rows != manifest {e['rows']}")
    if n and (lo, hi) != (e["min_date"], e["max_date"]):
        raise InputRejected(f"{name}: date range {lo}..{hi} != manifest {e['min_date']}..{e['max_date']}")
    return ValidatedInput(name, p, e["kind"], e["sha256"], e["date_column"], tuple(e["columns"]), n, e["min_date"], e["max_date"],
                          e.get("table"), dict(e), d)


def reverify(v: ValidatedInput) -> None:
    """Re-check immediately before/after reading that the file is unchanged since validation: SHA-256 of the file
    and, for SQLite, the snapshot conditions (rollback format, no -wal/-shm/-journal sidecar)."""
    if not isinstance(v, ValidatedInput):
        raise InputRejected(f"expected a ValidatedInput from hoseguard.validate_input, got {type(v).__name__}")
    if v.kind == "sqlite" and v.path.is_file():
        try:
            check_sqlite_snapshot(v.path, v.name)
        except InputRejected as e:
            raise InputRejected(f"{v.name}: file changed after validation: {e}") from None
    if not v.path.is_file() or sha256_file(v.path) != v.sha256:
        raise InputRejected(f"{v.name}: file changed or disappeared after validation")


def make_entry(name: str, rel_path: str, ddir: str | os.PathLike, kind: str, date_column: str, *, table: str | None = None,
               vintage: str, producer: str, notes: str = "") -> dict:
    """Data-owner helper: describe a pre-trimmed file. Refuses files with any row after the research cutoff."""
    d = data_dir(ddir)
    p = safe_path(d, rel_path)
    if kind == "sqlite":
        check_sqlite_snapshot(p, name)
        con = _sqlite_ro(p)
        try:
            cols = [r[1] for r in con.execute(f'pragma table_info("{table}")')]
        finally:
            con.close()
    elif kind == "csv":
        with open(p, newline="", encoding="utf-8-sig") as f:
            cols = next(csv.reader(f), [])
    else:
        raise InputRejected(f"unknown kind {kind!r}")
    e = {"name": name, "path": rel_path, "kind": kind, "table": table, "date_column": date_column, "columns": cols,
         "rows": 0, "bytes": p.stat().st_size, "sha256": sha256_file(p), "min_date": "1900-01-01", "max_date": "1900-01-01",
         "vintage": vintage, "producer": producer, "notes": notes}
    if kind == "csv":
        e.pop("table")
    _check_entry(e)                                   # structure only (placeholder dates)
    n, lo, hi = (_check_sqlite if kind == "sqlite" else _check_csv)(p, e)
    if not n:
        raise InputRejected(f"{name}: file has no rows")
    e.update(rows=n, min_date=lo, max_date=hi)
    return _check_entry(e)


def main(argv=None) -> int:
    """python -m hoseguard <data_dir> <out.json> name=path:kind:date_column[:table] ... --vintage V --producer P"""
    import argparse
    ap = argparse.ArgumentParser(description="Write a data manifest for pre-trimmed research inputs (refuses post-cutoff rows).")
    ap.add_argument("data_dir"); ap.add_argument("out")
    ap.add_argument("specs", nargs="+", help="name=relative/path:kind:date_column[:table]")
    ap.add_argument("--vintage", required=True); ap.add_argument("--producer", required=True)
    a = ap.parse_args(argv)
    files = []
    for s in a.specs:
        name, rest = s.split("=", 1)
        parts = rest.split(":")
        files.append(make_entry(name, parts[0], a.data_dir, parts[1], parts[2], table=parts[3] if len(parts) > 3 else None,
                                vintage=a.vintage, producer=a.producer))
    m = {"manifest_version": MANIFEST_VERSION, "research_cutoff": str(policy.RESEARCH_CUTOFF.date()), "files": files}
    Path(a.out).write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps({f["name"]: {k: f[k] for k in ("rows", "min_date", "max_date", "sha256")} for f in files}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
