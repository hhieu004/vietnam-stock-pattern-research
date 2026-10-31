"""Fail-closed input protection (PR 1). SYNTHETIC data only; see tests/synthetic_inputs.py.

Out-of-range tests lower the research cutoff to TEST_CUTOFF (2015-12-31) so fixtures never contain 2024+ dates.
"""
import datetime as dt
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import hoseguard as G  # noqa: E402
from hoseguard import policy, manifest as M  # noqa: E402
import synthetic_inputs as SI  # noqa: E402

CUT = SI.TEST_CUTOFF


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(policy, "RESEARCH_CUTOFF", CUT)
    monkeypatch.setenv("HOSE_ACCESS_LOG", str(tmp_path / "logs/access_log.jsonl"))
    monkeypatch.delenv("HOSE_DATA_DIR", raising=False)


@pytest.fixture
def ddir(tmp_path):
    d = tmp_path / "data"; d.mkdir()
    return d


def _raw(ddir, data=None, rel="raw/cafef.sqlite", **over):
    """Synthetic SQLite + honest manifest entry; `over` then overwrites entry fields to simulate errors."""
    SI.write_sqlite(ddir / rel, data if data is not None else SI.raw_rows(SI.synthetic_dates()))
    e = SI.entry(ddir, "cafef_raw", rel, "sqlite", "date", SI.RAW_COLUMNS, table="prices")
    e.update(over)
    return e


def _es(ddir, data=None, rel="es/es.csv", **over):
    SI.write_csv(ddir / rel, data if data is not None else SI.es_rows(SI.synthetic_dates()))
    e = SI.entry(ddir, "es_all", rel, "csv", "Date", SI.ES_COLUMNS)
    e.update(over)
    return e


def _setup(ddir, *entries, **mover):
    SI.write_manifest(ddir, entries, CUT, **mover)
    return ddir


# ---------------------------------------------------------------- cutoffs

BAD_CUTOFFS = [None, "", " ", "NaT", "nan", float("nan"), pd.NaT, np.datetime64("NaT", "D"), np.datetime64("2015-06-30"),
               20150630, 2015.5, True, "2015/06/30", "30-06-2015", "20150630", "2015-6-30", " 2015-06-30", "2015-06-30 ",
               "2015-06-30 00:00", "2015-06-30T00:00:00", "2015-02-30", "2015-13-01", "２０１５-06-30",
               pd.Timestamp("2015-06-30 12:00"), pd.Timestamp("2015-06-30", tz="Asia/Ho_Chi_Minh"),
               dt.datetime(2015, 6, 30, 9, 15), "2016-01-01", pd.Timestamp("2016-01-04"), "2009-10-27", ["2015-06-30"]]


@pytest.mark.parametrize("bad", BAD_CUTOFFS, ids=lambda x: repr(x)[:40])
def test_invalid_cutoff_rejected(bad):
    with pytest.raises(G.CutoffError):
        G.check_cutoff(bad)


@pytest.mark.parametrize("good,expect", [("2015-06-30", "2015-06-30"), (pd.Timestamp("2015-06-30"), "2015-06-30"),
                                         (dt.date(2015, 6, 30), "2015-06-30"), (dt.datetime(2015, 6, 30), "2015-06-30"),
                                         ("2015-12-31", "2015-12-31"), ("2009-10-28", "2009-10-28")])
def test_valid_cutoff_normalised(good, expect):
    c = G.check_cutoff(good)
    assert isinstance(c, pd.Timestamp) and str(c) == f"{expect} 00:00:00"


def test_real_policy_rejects_holdout(monkeypatch):
    monkeypatch.undo()                                   # the unpatched research cutoff
    assert str(policy.RESEARCH_CUTOFF.date()) == "2023-12-29"
    for c in ("2023-12-30", "2024-01-01", "2026-10-27"):
        with pytest.raises(ValueError):                  # CutoffError is a ValueError (legacy tests rely on it)
            G.check_cutoff(c)
    assert G.check_cutoff("2023-12-29") == pd.Timestamp("2023-12-29")


@pytest.mark.parametrize("bad", [None, "NaT", "", "2016-01-04", "2015/06/30"])
def test_invalid_cutoff_rejected_before_any_access(bad, ddir, tmp_path, monkeypatch):
    _setup(ddir, _raw(ddir), _es(ddir))
    raw, es = G.validate_input("cafef_raw", ddir), G.validate_input("es_all", ddir)

    def boom(*a, **k):
        raise AssertionError("input accessed before cutoff validation")
    monkeypatch.setattr(G.sqlite3, "connect", boom)
    monkeypatch.setattr(G, "reverify", boom)
    monkeypatch.setattr(G.pd, "read_csv", boom)
    dest = tmp_path / "out/copy.sqlite"
    with pytest.raises(G.CutoffError):
        G.raw_copy_until(bad, dest, raw)
    with pytest.raises(G.CutoffError):
        G.read_es(es, bad)
    assert not dest.exists() and not dest.parent.exists()


# ---------------------------------------------------------------- data directory and manifest structure

def test_no_default_data_dir():
    with pytest.raises(G.InputRejected, match="HOSE_DATA_DIR"):
        G.validate_input("cafef_raw")


def test_relative_or_missing_data_dir_rejected(tmp_path):
    with pytest.raises(G.InputRejected):
        G.validate_input("cafef_raw", "relative/dir")
    with pytest.raises(G.InputRejected):
        G.validate_input("cafef_raw", tmp_path / "nope")


def test_data_dir_from_env(ddir, monkeypatch):
    _setup(ddir, _raw(ddir))
    monkeypatch.setenv("HOSE_DATA_DIR", str(ddir))
    assert G.validate_input("cafef_raw").rows == len(SI.synthetic_dates()) * 3


def test_manifest_missing_or_malformed(ddir):
    _raw(ddir)
    with pytest.raises(G.InputRejected, match="manifest"):
        G.validate_input("cafef_raw", ddir)
    (ddir / M.MANIFEST_NAME).write_text("{not json")
    with pytest.raises(G.InputRejected, match="JSON"):
        G.validate_input("cafef_raw", ddir)


@pytest.mark.parametrize("mover", [{"manifest_version": 2}, {"research_cutoff": "2023-12-29"}, {"research_cutoff": None},
                                   {"files": []}, {"files": "x"}])
def test_manifest_header_errors(ddir, mover):
    _setup(ddir, _raw(ddir), **mover)
    with pytest.raises(G.InputRejected):
        G.validate_input("cafef_raw", ddir)


@pytest.mark.parametrize("over", [
    {"kind": "parquet"}, {"sha256": "ABC"}, {"sha256": "0" * 63}, {"rows": -1}, {"rows": "10"}, {"bytes": True},
    {"min_date": "01/06/2015"}, {"max_date": "2015-12-32"}, {"min_date": "2015-12-31", "max_date": "2015-06-01"},
    {"max_date": "2016-01-04"}, {"date_column": "Date"}, {"columns": []}, {"columns": ["symbol", "symbol"]},
    {"table": "prices; drop table x"}, {"name": "../x"}, {"path": ""},
], ids=lambda o: json.dumps(o)[:40])
def test_manifest_entry_errors(ddir, over):
    _setup(ddir, _raw(ddir, **over))
    with pytest.raises(G.InputRejected):
        G.validate_input(over.get("name", "cafef_raw") if over.get("name") != "../x" else "cafef_raw", ddir)


def test_missing_required_field(ddir):
    e = _raw(ddir); e.pop("vintage")
    _setup(ddir, e)
    with pytest.raises(G.InputRejected, match="vintage"):
        G.validate_input("cafef_raw", ddir)


def test_unlisted_and_duplicate_names(ddir):
    e = _raw(ddir)
    _setup(ddir, e)
    with pytest.raises(G.InputRejected, match="not listed"):
        G.validate_input("other", ddir)
    _setup(ddir, e, dict(e))
    with pytest.raises(G.InputRejected, match="duplicate"):
        G.validate_input("cafef_raw", ddir)


# ---------------------------------------------------------------- checksum, size, schema

def test_sha_mismatch(ddir):
    e = _raw(ddir)
    con = sqlite3.connect(ddir / e["path"]); con.execute("update prices set close = close + 0.01 where rowid = 1"); con.commit(); con.close()
    _setup(ddir, dict(e, bytes=(ddir / e["path"]).stat().st_size))
    with pytest.raises(G.InputRejected, match="SHA-256"):
        G.validate_input("cafef_raw", ddir)


def test_size_mismatch(ddir):
    _setup(ddir, _raw(ddir, bytes=1))
    with pytest.raises(G.InputRejected, match="size"):
        G.validate_input("cafef_raw", ddir)


def test_sqlite_schema_mismatch(ddir):
    rows = [r[:-1] for r in SI.raw_rows(SI.synthetic_dates())]
    SI.write_sqlite(ddir / "raw/c.sqlite", rows, columns=SI.RAW_COLUMNS[:-1])
    _setup(ddir, SI.entry(ddir, "cafef_raw", "raw/c.sqlite", "sqlite", "date", SI.RAW_COLUMNS, table="prices"))
    with pytest.raises(G.InputRejected, match="columns"):
        G.validate_input("cafef_raw", ddir)


def test_sqlite_wrong_table_and_not_sqlite(ddir):
    _setup(ddir, _raw(ddir, table="other"))
    with pytest.raises(G.InputRejected, match="table"):
        G.validate_input("cafef_raw", ddir)
    p = ddir / "raw/fake.sqlite"; p.write_bytes(b"SYNTHETIC not a database" * 10)
    e = _raw(ddir, rel="raw/real.sqlite")
    e.update(path="raw/fake.sqlite", bytes=p.stat().st_size, sha256=M.sha256_file(p))
    _setup(ddir, e)
    with pytest.raises(G.InputRejected, match="SQLite"):
        G.validate_input("cafef_raw", ddir)


def test_csv_header_and_width(ddir):
    rows = SI.es_rows(SI.synthetic_dates())
    SI.write_csv(ddir / "es/a.csv", rows, columns=["Ticker", "Date", "Open", "High", "Low", "Close", "Vol"])
    e = SI.entry(ddir, "es_all", "es/a.csv", "csv", "Date", SI.ES_COLUMNS)
    _setup(ddir, e)
    with pytest.raises(G.InputRejected, match="header"):
        G.validate_input("es_all", ddir)
    SI.write_csv(ddir / "es/b.csv", rows[:3] + [rows[3][:-1]] + rows[4:])
    _setup(ddir, SI.entry(ddir, "es_all", "es/b.csv", "csv", "Date", SI.ES_COLUMNS))
    with pytest.raises(G.InputRejected, match="fields"):
        G.validate_input("es_all", ddir)


# ---------------------------------------------------------------- malformed dates

MALFORMED = ["02/01/2015", "2015-02-30", "2015-06-01 00:00:00", "2015-6-1", "", "20150601", "2015-06-01T00:00"]


@pytest.mark.parametrize("bad", MALFORMED + [None, 20150601])
def test_sqlite_malformed_date_rejected_and_no_copy(ddir, tmp_path, bad):
    rows = SI.raw_rows(SI.synthetic_dates())
    r = list(rows[5]); r[1] = bad; rows[5] = tuple(r)
    _setup(ddir, _raw(ddir, rows, min_date="2015-06-01", max_date="2015-12-31"))
    with pytest.raises(G.InputRejected, match="date"):
        G.validate_input("cafef_raw", ddir)
    assert not list(tmp_path.glob("**/*copy*"))


@pytest.mark.parametrize("bad", MALFORMED)
def test_csv_malformed_date_rejected(ddir, bad):
    rows = SI.es_rows(SI.synthetic_dates())
    r = list(rows[7]); r[1] = bad; rows[7] = tuple(r)
    SI.write_csv(ddir / "es/es.csv", rows)
    e = SI.entry(ddir, "es_all", "es/es.csv", "csv", "Date", SI.ES_COLUMNS, min_date="2015-06-01", max_date="2015-12-31")
    _setup(ddir, e)
    with pytest.raises(G.InputRejected, match="date"):
        G.validate_input("es_all", ddir)


# ---------------------------------------------------------------- out-of-range data (after the patched cutoff)

LATE = SI.synthetic_dates("2015-12-01", "2016-01-08")      # crosses TEST_CUTOFF; never 2024+


def test_manifest_declaring_late_rows_rejected(ddir):
    _setup(ddir, _raw(ddir, SI.raw_rows(LATE)))                 # honest manifest: max_date 2016-01-08
    with pytest.raises(G.InputRejected, match="pre-trimmed"):
        G.validate_input("cafef_raw", ddir)


def test_file_with_late_rows_but_lying_manifest_rejected(ddir, tmp_path):
    _setup(ddir, _raw(ddir, SI.raw_rows(LATE), max_date="2015-12-31"))
    with pytest.raises(G.InputRejected, match="after the research cutoff"):
        G.validate_input("cafef_raw", ddir)
    assert not any(p.suffix == ".sqlite" for p in tmp_path.rglob("*") if "data" not in p.parts)


def test_csv_late_rows_rejected(ddir):
    _setup(ddir, _es(ddir, SI.es_rows(LATE), max_date="2015-12-31"))
    with pytest.raises(G.InputRejected, match="after the research cutoff"):
        G.validate_input("es_all", ddir)


def test_row_count_and_range_mismatch(ddir):
    _setup(ddir, _raw(ddir, rows=1))
    with pytest.raises(G.InputRejected, match="rows"):
        G.validate_input("cafef_raw", ddir)
    _setup(ddir, _raw(ddir, rel="raw/other.sqlite", min_date="2015-05-01"))
    with pytest.raises(G.InputRejected, match="date range"):
        G.validate_input("cafef_raw", ddir)


# ---------------------------------------------------------------- path safety

@pytest.mark.parametrize("rel", ["../outside.sqlite", "raw/../../outside.sqlite", "/abs/outside.sqlite", "~/x.sqlite",
                                 "raw\\cafef.sqlite"])
def test_path_traversal_rejected(ddir, tmp_path, rel):
    SI.write_sqlite(tmp_path / "outside.sqlite", SI.raw_rows(SI.synthetic_dates()))
    e = _raw(ddir); e["path"] = rel if not rel.startswith("/abs") else str(tmp_path / "outside.sqlite")
    _setup(ddir, e)
    with pytest.raises(G.InputRejected, match="unsafe|not found"):
        G.validate_input("cafef_raw", ddir)


def test_symlink_escape_rejected(ddir, tmp_path):
    out = SI.write_sqlite(tmp_path / "outside/secret.sqlite", SI.raw_rows(SI.synthetic_dates()))
    (ddir / "raw").mkdir()
    os.symlink(out, ddir / "raw/link.sqlite")
    e = SI.entry(ddir, "cafef_raw", "raw/link.sqlite", "sqlite", "date", SI.RAW_COLUMNS, table="prices")
    _setup(ddir, e)
    with pytest.raises(G.InputRejected, match="outside the data directory"):
        G.validate_input("cafef_raw", ddir)
    os.symlink(tmp_path / "outside", ddir / "linkdir")
    _setup(ddir, dict(e, path="linkdir/secret.sqlite"))
    with pytest.raises(G.InputRejected, match="outside the data directory"):
        G.validate_input("cafef_raw", ddir)


def test_directory_and_missing_file_rejected(ddir):
    e = _raw(ddir)
    (ddir / "adir").mkdir()
    _setup(ddir, dict(e, path="adir"))
    with pytest.raises(G.InputRejected, match="regular file"):
        G.validate_input("cafef_raw", ddir)
    _setup(ddir, dict(e, path="raw/missing.sqlite"))
    with pytest.raises(G.InputRejected, match="not found"):
        G.validate_input("cafef_raw", ddir)


def test_symlinked_manifest_rejected(ddir, tmp_path):
    e = _raw(ddir)
    SI.write_manifest(tmp_path, [e], CUT)
    os.symlink(tmp_path / M.MANIFEST_NAME, ddir / M.MANIFEST_NAME)
    with pytest.raises(G.InputRejected, match="manifest"):
        G.validate_input("cafef_raw", ddir)


# ---------------------------------------------------------------- guarded reads: success and no partial copies

def test_raw_copy_until_success(ddir, tmp_path):
    _setup(ddir, _raw(ddir))
    v = G.validate_input("cafef_raw", ddir)
    dest = G.raw_copy_until("2015-09-30", tmp_path / "work/raw_until.sqlite", v)
    con = sqlite3.connect(dest)
    n, mx = con.execute("select count(*), max(date) from prices").fetchone()
    tables = sorted(r[0] for r in con.execute("select name from sqlite_master where type='table'"))
    con.close()
    assert mx <= "2015-09-30" and n == 3 * len([d for d in SI.synthetic_dates() if d <= "2015-09-30"])
    assert tables == ["guard_provenance", "prices", "source_files"]
    assert not list((tmp_path / "work").glob(".*partial*"))
    log = [json.loads(x) for x in open(os.environ["HOSE_ACCESS_LOG"])]
    assert log[-1]["sha256"] == v.sha256 and log[-1]["max_date"] <= log[-1]["cutoff"] == "2015-09-30" and log[-1]["input"] == "cafef_raw"
    assert [r["status"] for r in log] == ["prepared", "committed"]


def test_bare_path_and_legacy_call_rejected(ddir, tmp_path):
    _setup(ddir, _raw(ddir))
    with pytest.raises(G.InputRejected, match="ValidatedInput"):
        G.raw_copy_until("2015-09-30", tmp_path / "x.sqlite")                       # legacy signature
    with pytest.raises(G.InputRejected, match="ValidatedInput"):
        G.raw_copy_until("2015-09-30", tmp_path / "x.sqlite", ddir / "raw/cafef.sqlite")
    with pytest.raises(G.InputRejected, match="ValidatedInput"):
        G.read_es(ddir / "raw/cafef.sqlite", "2015-09-30")
    with pytest.raises(G.InputRejected, match="csv"):
        G.read_es(G.validate_input("cafef_raw", ddir), "2015-09-30")
    assert not (tmp_path / "x.sqlite").exists()


def test_file_changed_after_validation_leaves_no_copy(ddir, tmp_path):
    _setup(ddir, _raw(ddir))
    v = G.validate_input("cafef_raw", ddir)
    con = sqlite3.connect(v.path); con.execute("insert into prices select * from prices where rowid=1"); con.commit(); con.close()
    dest = tmp_path / "work/raw_until.sqlite"
    with pytest.raises(G.InputRejected, match="changed"):
        G.raw_copy_until("2015-09-30", dest, v)
    assert not dest.exists() and not list((tmp_path / "work").glob("*"))


def test_failure_mid_copy_leaves_no_partial_and_keeps_existing_dest(ddir, tmp_path, monkeypatch):
    _setup(ddir, _raw(ddir))
    v = G.validate_input("cafef_raw", ddir)
    dest = tmp_path / "work/raw_until.sqlite"; dest.parent.mkdir(); dest.write_bytes(b"previous synthetic copy")
    calls = {"n": 0}
    real = G.reverify

    def second_fails(x):
        calls["n"] += 1
        if calls["n"] == 2:                               # after rows were written to the temporary file
            raise G.InputRejected("simulated change during copy")
        real(x)
    monkeypatch.setattr(G, "reverify", second_fails)
    with pytest.raises(G.InputRejected, match="simulated"):
        G.raw_copy_until("2015-09-30", dest, v)
    assert dest.read_bytes() == b"previous synthetic copy"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["raw_until.sqlite"]
    assert not os.path.exists(os.environ["HOSE_ACCESS_LOG"])


def test_empty_selection_leaves_no_copy(ddir, tmp_path):
    _setup(ddir, _raw(ddir))
    v = G.validate_input("cafef_raw", ddir)
    dest = tmp_path / "work/raw_until.sqlite"
    with pytest.raises(G.InputRejected, match="no rows"):
        G.raw_copy_until("2015-01-30", dest, v)
    assert not dest.exists() and not list((tmp_path / "work").glob("*"))


def test_dest_inside_data_dir_rejected(ddir):
    _setup(ddir, _raw(ddir))
    v = G.validate_input("cafef_raw", ddir)
    with pytest.raises(G.InputRejected, match="outside the research data directory"):
        G.raw_copy_until("2015-09-30", ddir / "derived/copy.sqlite", v)
    assert not (ddir / "derived").exists()


def test_read_es_success_and_filter(ddir):
    _setup(ddir, _es(ddir))
    v = G.validate_input("es_all", ddir)
    df = G.read_es(v, "2015-09-30", usecols=["Ticker", "Close"])
    assert list(df.columns) == ["Ticker", "Date", "Close"] and df.Date.max() <= pd.Timestamp("2015-09-30")
    assert df.Ticker.map(type).eq(str).all() and len(df) == 2 * len([d for d in SI.synthetic_dates() if d <= "2015-09-30"])


def test_assert_before():
    G.assert_before(pd.DataFrame({"date": pd.to_datetime(["2015-01-02"])}), "2015-01-02")
    with pytest.raises(G.InputRejected, match="after cutoff"):
        G.assert_before(pd.DataFrame({"date": pd.to_datetime(["2015-01-05"])}), "2015-01-02")
    with pytest.raises(G.InputRejected, match="missing"):
        G.assert_before(pd.DataFrame({"date": pd.to_datetime(["2015-01-02", None])}), "2015-01-02")
    with pytest.raises(G.CutoffError):
        G.assert_before(pd.DataFrame({"date": []}), None)


# ---------------------------------------------------------------- data-owner manifest helper

def test_make_entry_roundtrip_and_refuses_late_rows(ddir):
    SI.write_sqlite(ddir / "raw/cafef.sqlite", SI.raw_rows(SI.synthetic_dates()))
    e = M.make_entry("cafef_raw", "raw/cafef.sqlite", ddir, "sqlite", "date", table="prices", vintage="synthetic", producer="test")
    SI.write_manifest(ddir, [e], CUT)
    assert G.validate_input("cafef_raw", ddir).max_date == "2015-12-31"
    SI.write_sqlite(ddir / "raw/late.sqlite", SI.raw_rows(LATE))
    with pytest.raises(G.InputRejected, match="after the research cutoff"):
        M.make_entry("late", "raw/late.sqlite", ddir, "sqlite", "date", table="prices", vintage="synthetic", producer="test")


# ---------------------------------------------------------------- no hard-coded full-dataset path

def test_no_hardcoded_raw_path_in_guard():
    assert not hasattr(G, "RAW")
    for p in (ROOT / "hoseguard").glob("*.py"):
        s = p.read_text()
        assert "/home/" not in s and "raw_full" not in s and "CafeF_HOSE_full_raw" not in s, p
