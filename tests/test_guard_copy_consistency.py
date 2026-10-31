"""raw_copy_until consistency (PR 1 review findings 1-3). SYNTHETIC data only (tests/synthetic_inputs.py).

1. access-log failure or a failing final move never modifies the destination (absent or existing);
2. temporary files are unique per call: overlapping (nested) and concurrent calls in one process do not collide;
3. the derivative SQLite format: reconstructed source_files compatible with hoseqa.io.verify_raw, provenance table.
"""
import json
import os
import sqlite3
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import hoseguard as G  # noqa: E402
from hoseguard import policy  # noqa: E402
from hoseqa import io as QIO  # noqa: E402
import synthetic_inputs as SI  # noqa: E402

CUT = SI.TEST_CUTOFF
DATES = SI.synthetic_dates()


def n_until(c, nsym=3):
    return nsym * len([d for d in DATES if d <= c])


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(policy, "RESEARCH_CUTOFF", CUT)
    monkeypatch.setenv("HOSE_ACCESS_LOG", str(tmp_path / "logs/access_log.jsonl"))
    monkeypatch.delenv("HOSE_DATA_DIR", raising=False)


def _multi_source_rows():
    """Synthetic rows whose source_file differs by month, so source_files has several entries."""
    return [r[:-1] + (f"SYNTHETIC_{r[1][:7]}",) for r in SI.raw_rows(DATES)]


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "data"; d.mkdir()
    p = SI.write_sqlite(d / "raw/cafef.sqlite", _multi_source_rows())
    con = sqlite3.connect(p)
    con.execute("create table extra_meta (k text, v text)")                    # must not be copied
    con.execute("insert into extra_meta values ('SYNTHETIC', 'not copied')")
    con.commit(); con.close()
    SI.write_manifest(d, [SI.entry(d, "cafef_raw", "raw/cafef.sqlite", "sqlite", "date", SI.RAW_COLUMNS, table="prices")], CUT)
    return G.validate_input("cafef_raw", d)


def _leftovers(dirpath: Path):
    return sorted(p.name for p in dirpath.iterdir() if ".partial" in p.name) if dirpath.exists() else []


def _log():
    p = Path(os.environ["HOSE_ACCESS_LOG"])
    return [json.loads(x) for x in open(p)] if p.exists() else []


def _rows(p):
    con = sqlite3.connect(p)
    try:
        return con.execute("select count(*) from prices").fetchone()[0]
    finally:
        con.close()


# ---------------------------------------------------------------- 1. logging / final-move fault injection

@pytest.mark.parametrize("existing", [False, True], ids=["dest_absent", "dest_existing"])
def test_log_failure_leaves_destination_unchanged(raw, tmp_path, monkeypatch, existing):
    dest = tmp_path / "work/raw_until.sqlite"
    if existing:
        dest.parent.mkdir(); dest.write_bytes(b"previous synthetic copy")

    def fail(*a, **k):
        raise OSError("simulated access-log failure")
    monkeypatch.setattr(G, "log_access", fail)
    with pytest.raises(OSError, match="simulated access-log"):
        G.raw_copy_until("2015-09-30", dest, raw)
    if existing:
        assert dest.read_bytes() == b"previous synthetic copy"
    else:
        assert not dest.exists()
    assert _leftovers(dest.parent) == []


@pytest.mark.parametrize("existing", [False, True], ids=["dest_absent", "dest_existing"])
def test_unwritable_log_leaves_destination_unchanged(raw, tmp_path, monkeypatch, existing):
    """Real (not monkeypatched) logging failure: the log path is a directory."""
    logdir = tmp_path / "log_is_a_directory"; logdir.mkdir()
    monkeypatch.setenv("HOSE_ACCESS_LOG", str(logdir))
    dest = tmp_path / "work/raw_until.sqlite"
    if existing:
        dest.parent.mkdir(); dest.write_bytes(b"previous synthetic copy")
    with pytest.raises(OSError):
        G.raw_copy_until("2015-09-30", dest, raw)
    assert (dest.read_bytes() == b"previous synthetic copy") if existing else not dest.exists()
    assert _leftovers(dest.parent) == []


@pytest.mark.parametrize("existing", [False, True], ids=["dest_absent", "dest_existing"])
def test_final_move_failure_leaves_destination_unchanged_and_is_logged(raw, tmp_path, monkeypatch, existing):
    dest = tmp_path / "work/raw_until.sqlite"
    if existing:
        dest.parent.mkdir(); dest.write_bytes(b"previous synthetic copy")

    def fail(a, b):
        raise OSError("simulated rename failure")
    monkeypatch.setattr(G.os, "replace", fail)
    with pytest.raises(OSError, match="simulated rename"):
        G.raw_copy_until("2015-09-30", dest, raw)
    assert (dest.read_bytes() == b"previous synthetic copy") if existing else not dest.exists()
    assert _leftovers(dest.parent) == []
    assert [r["status"] for r in _log()] == ["prepared", "aborted"]
    assert len({r["copy_id"] for r in _log()}) == 1


def test_prepared_logged_before_and_committed_after_destination_appears(raw, tmp_path, monkeypatch):
    dest = tmp_path / "work/raw_until.sqlite"
    seen = []
    real = G.log_access

    def spy(*a, **k):
        seen.append((k["status"], dest.exists()))
        return real(*a, **k)
    monkeypatch.setattr(G, "log_access", spy)
    G.raw_copy_until("2015-09-30", dest, raw)
    assert seen == [("prepared", False), ("committed", True)]
    log = _log()
    assert [r["status"] for r in log] == ["prepared", "committed"] and log[0]["copy_id"] == log[1]["copy_id"]
    con = sqlite3.connect(dest)
    assert dict(con.execute("select key, value from guard_provenance"))["copy_id"] == log[0]["copy_id"]
    con.close()
    assert G.reconcile_access_log() == []


# ---------------------------------------------------------------- 2. unique temporary files

def test_temporary_names_unique_per_call(raw, tmp_path, monkeypatch):
    names = []
    real = G.tempfile.mkstemp

    def spy(*a, **k):
        fd, n = real(*a, **k); names.append(n); return fd, n
    monkeypatch.setattr(G.tempfile, "mkstemp", spy)
    dest = tmp_path / "work/raw_until.sqlite"
    for c in ("2015-07-31", "2015-08-31", "2015-09-30"):
        G.raw_copy_until(c, dest, raw)
    assert len(names) == 3 and len(set(names)) == 3
    assert all(Path(n).parent == dest.parent and Path(n).name.startswith(".raw_until.sqlite.") for n in names)
    assert _leftovers(dest.parent) == [] and _rows(dest) == n_until("2015-09-30")


def test_overlapping_calls_same_destination(raw, tmp_path, monkeypatch):
    """A second call starts while the first one has finished writing its temporary file (nested, same process).
    With a PID-only temporary name the inner call would take over the outer call's file."""
    dest = tmp_path / "work/raw_until.sqlite"
    real = G.reverify
    state = {"calls": 0, "nested": False}

    def reverify(v):
        state["calls"] += 1
        if state["calls"] == 2 and not state["nested"]:       # outer call, after its copy, before log + move
            state["nested"] = True
            G.raw_copy_until("2015-07-31", dest, raw)
            assert _rows(dest) == n_until("2015-07-31")
        real(v)
    monkeypatch.setattr(G, "reverify", reverify)
    G.raw_copy_until("2015-09-30", dest, raw)                 # outer finishes last and wins
    assert state["nested"] and _rows(dest) == n_until("2015-09-30")
    assert _leftovers(dest.parent) == []
    assert [(r["cutoff"], r["status"]) for r in _log()] == [("2015-07-31", "prepared"), ("2015-07-31", "committed"),
                                                           ("2015-09-30", "prepared"), ("2015-09-30", "committed")]


def test_concurrent_threads(raw, tmp_path):
    shared = tmp_path / "work/shared.sqlite"
    jobs = [("2015-07-31", shared), ("2015-08-31", shared), ("2015-09-30", shared), ("2015-10-30", shared)]
    jobs += [(c, tmp_path / f"work/own_{c}.sqlite") for c in ("2015-07-31", "2015-08-31", "2015-09-30", "2015-10-30")]
    errors, barrier = [], threading.Barrier(len(jobs))

    def run(c, d):
        try:
            barrier.wait()
            G.raw_copy_until(c, d, raw)
        except BaseException as e:                            # pragma: no cover - reported below
            errors.append(repr(e))
    th = [threading.Thread(target=run, args=j) for j in jobs]
    [t.start() for t in th]; [t.join() for t in th]
    assert errors == []
    for c in ("2015-07-31", "2015-08-31", "2015-09-30", "2015-10-30"):
        assert _rows(tmp_path / f"work/own_{c}.sqlite") == n_until(c)
    con = sqlite3.connect(shared)
    cut, rows = (dict(con.execute("select key, value from guard_provenance"))[k] for k in ("cutoff", "rows"))
    n = con.execute("select count(*) from prices").fetchone()[0]
    con.close()
    assert n == int(rows) == n_until(cut)                    # a complete copy from exactly one call
    assert _leftovers(shared.parent) == []
    assert sorted(r["status"] for r in _log()) == ["committed"] * len(jobs) + ["prepared"] * len(jobs)
    assert G.reconcile_access_log() == []


# ---------------------------------------------------------------- 3. derivative format and verify_raw

def test_copy_compatible_with_verify_raw(raw, tmp_path):
    dest = G.raw_copy_until("2015-09-30", tmp_path / "work/raw_until.sqlite", raw)
    r = QIO.verify_raw(dest)
    n = n_until("2015-09-30")
    assert r["quick_check"] == "ok" and r["columns_match"] and r["rows"] == n
    assert r["first_date"] == "2015-06-01" and r["last_date"] <= "2015-09-30"
    assert r["source_files"] == 4                                     # June..September 2015
    assert r["source_file_rows_sum"] == r["rows"]                     # accurate for the copy
    con = sqlite3.connect(dest)
    sf = dict(con.execute("select source_file, n_rows from source_files"))
    expect = {}
    for row in _multi_source_rows():
        if row[1] <= "2015-09-30":
            expect[row[-1]] = expect.get(row[-1], 0) + 1
    assert sf == expect
    tables = sorted(x[0] for x in con.execute("select name from sqlite_master where type='table'"))
    prov = dict(con.execute("select key, value from guard_provenance"))
    con.close()
    assert tables == ["guard_provenance", "prices", "source_files"]          # extra_meta not copied
    assert prov["format"] == G.COPY_FORMAT and prov["input_sha256"] == raw.sha256 and prov["cutoff"] == "2015-09-30"
    assert prov["rows"] == str(n) and prov["max_date"] <= "2015-09-30" and prov["input_vintage"] == "synthetic"
    assert "reconstructed" in prov["source_files"]


def test_input_source_files_content_not_copied(raw, tmp_path):
    """The input's source_files row counts all rows (incl. those after the copy cutoff); it must not be carried over."""
    con = sqlite3.connect(raw.path)
    inp = con.execute("select name, n_rows from source_files").fetchall()
    con.close()
    assert inp == [("SYNTHETIC", len(DATES) * 3)]
    dest = G.raw_copy_until("2015-07-31", tmp_path / "work/c.sqlite", raw)
    con = sqlite3.connect(dest)
    cols = [r[1] for r in con.execute("pragma table_info(source_files)")]
    total = con.execute("select sum(n_rows) from source_files").fetchone()[0]
    con.close()
    assert cols == ["source_file", "n_rows"] and total == n_until("2015-07-31") < len(DATES) * 3


def test_input_without_source_file_column_rejected(tmp_path):
    d = tmp_path / "data"; d.mkdir()
    cols = SI.RAW_COLUMNS[:-1]
    SI.write_sqlite(d / "raw/c.sqlite", [r[:-1] for r in SI.raw_rows(DATES)], columns=cols)
    SI.write_manifest(d, [SI.entry(d, "cafef_raw", "raw/c.sqlite", "sqlite", "date", cols, table="prices")], CUT)
    v = G.validate_input("cafef_raw", d)
    dest = tmp_path / "work/c.sqlite"
    with pytest.raises(G.InputRejected, match="source_file"):
        G.raw_copy_until("2015-09-30", dest, v)
    assert not dest.exists() and not dest.parent.exists()
