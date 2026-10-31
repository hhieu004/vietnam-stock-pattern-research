"""SQLite snapshot integrity and crash-recovery logging (PR 1, second GPT-6 review). SYNTHETIC data only.

A. WAL / sidecars: the SHA-256 of the main .sqlite file must pin every row a reader can see. WAL-mode inputs,
   inputs with -wal/-shm/-journal sidecars, and any WAL write after validation are refused.
B. Crash recovery: 'prepared' records without a terminal record are resolved by reconcile_access_log() from the
   destination's guard_provenance.copy_id. Crashes are simulated deterministically with os._exit in a subprocess.
"""
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(TESTS))
import hoseguard as G  # noqa: E402
from hoseguard import policy, manifest as M  # noqa: E402
import synthetic_inputs as SI  # noqa: E402

CUT = SI.TEST_CUTOFF
DATES = SI.synthetic_dates()
EXTRA = ("SYX", "2015-07-01", 1.0, 1.0, "0 (0,00%)", 1, 1.0, 0, 0.0, 1.0, 1.0, 1.0, "SYNTHETIC_WAL")   # synthetic row


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(policy, "RESEARCH_CUTOFF", CUT)
    monkeypatch.setenv("HOSE_ACCESS_LOG", str(tmp_path / "logs/access_log.jsonl"))
    monkeypatch.delenv("HOSE_DATA_DIR", raising=False)


def _header(p):
    with open(p, "rb") as f:
        h = f.read(100)
    return h[18], h[19]


def _make(ddir: Path, wal: bool = False) -> Path:
    p = SI.write_sqlite(ddir / "raw/cafef.sqlite", SI.raw_rows(DATES))
    if wal:
        con = sqlite3.connect(p); con.execute("pragma journal_mode=wal"); con.commit(); con.close()
    SI.write_manifest(ddir, [SI.entry(ddir, "cafef_raw", "raw/cafef.sqlite", "sqlite", "date", SI.RAW_COLUMNS, table="prices")], CUT)
    return p


@pytest.fixture
def ddir(tmp_path):
    d = tmp_path / "data"; d.mkdir()
    return d


def _wal_writer(p: Path) -> sqlite3.Connection:
    """Open writer that switches the file to WAL, disables checkpoints and commits one synthetic row into -wal."""
    w = sqlite3.connect(p)
    w.execute("pragma journal_mode=wal"); w.execute("pragma wal_autocheckpoint=0")
    w.execute(f"insert into prices values ({','.join('?' * len(EXTRA))})", EXTRA); w.commit()
    return w


def _no_copy(dest: Path):
    assert not dest.exists()
    assert not dest.parent.exists() or not [x for x in dest.parent.iterdir() if ".partial" in x.name]


# ---------------------------------------------------------------- A. WAL and sidecars

def test_wal_mode_input_rejected_even_when_checkpointed(ddir):
    p = _make(ddir, wal=True)
    assert _header(p) == (2, 2) and not Path(str(p) + "-wal").exists()      # closed, checkpointed, but WAL-mode
    with pytest.raises(G.InputRejected, match="WAL mode"):
        G.validate_input("cafef_raw", ddir)


def test_reviewer_scenario_active_wal_with_unchanged_main_sha_rejected(ddir, tmp_path):
    """GPT-6 repro: a committed WAL transaction changes visible rows while the main file's SHA-256 is unchanged."""
    p = _make(ddir, wal=True)
    sha_before = M.sha256_file(p)
    w = _wal_writer(p)
    try:
        assert M.sha256_file(p) == sha_before and Path(str(p) + "-wal").exists()   # attack preconditions hold
        with pytest.raises(G.InputRejected, match="WAL mode|sidecar"):
            G.validate_input("cafef_raw", ddir)
    finally:
        w.close()


def test_wal_write_after_validation_rejected_and_no_copy(ddir, tmp_path):
    p = _make(ddir)
    v = G.validate_input("cafef_raw", ddir)
    assert _header(p) == (1, 1)
    w = _wal_writer(p)                     # between validate_input() and raw_copy_until()
    dest = tmp_path / "work/raw_until.sqlite"
    try:
        with pytest.raises(G.InputRejected, match="changed after validation|changed or disappeared"):
            G.raw_copy_until("2015-09-30", dest, v)
    finally:
        w.close()
    _no_copy(dest)
    assert not os.path.exists(os.environ["HOSE_ACCESS_LOG"])


def test_wal_write_during_copy_rejected(ddir, tmp_path, monkeypatch):
    """WAL write after the source connection was opened (inside the copy window): the post-copy re-verification
    refuses the copy, so nothing reaches dest."""
    p = _make(ddir)
    v = G.validate_input("cafef_raw", ddir)
    real, holder = G.sqlite_snapshot_connect, {}

    def connect(x):
        con = real(x)                      # all pre-copy checks passed
        holder["w"] = _wal_writer(p)
        return con
    monkeypatch.setattr(G, "sqlite_snapshot_connect", connect)
    dest = tmp_path / "work/raw_until.sqlite"
    try:
        with pytest.raises(G.InputRejected, match="changed after validation|changed or disappeared"):
            G.raw_copy_until("2015-09-30", dest, v)
    finally:
        holder["w"].close()
    _no_copy(dest)
    assert not os.path.exists(os.environ["HOSE_ACCESS_LOG"])


def test_immutable_read_ignores_wal_content(ddir):
    """Defence in depth: the guard's connection reads only the main-file bytes, never a -wal file."""
    p = _make(ddir)
    w = _wal_writer(p)
    try:
        with M._sqlite_ro(p) as con:       # bypassing the header check on purpose, to observe the reader alone
            n = con.execute("select count(*) from prices where symbol='SYX'").fetchone()[0]
        with sqlite3.connect(f"{p.as_uri()}?mode=ro", uri=True) as con2:
            n_plain = con2.execute("select count(*) from prices where symbol='SYX'").fetchone()[0]
    finally:
        w.close()
    assert n_plain == 1                    # an ordinary read-only connection sees the WAL-only row
    # an immutable connection to a WAL-mode file must not return the WAL-only row
    assert n == 0


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_sidecar_present_at_validation_rejected(ddir, suffix):
    p = _make(ddir)
    Path(str(p) + suffix).write_bytes(b"SYNTHETIC sidecar")
    with pytest.raises(G.InputRejected, match="sidecar"):
        G.validate_input("cafef_raw", ddir)


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_sidecar_appearing_after_validation_rejected(ddir, tmp_path, suffix):
    p = _make(ddir)
    v = G.validate_input("cafef_raw", ddir)
    Path(str(p) + suffix).write_bytes(b"SYNTHETIC sidecar")
    dest = tmp_path / "work/raw_until.sqlite"
    with pytest.raises(G.InputRejected, match="sidecar"):
        G.raw_copy_until("2015-09-30", dest, v)
    _no_copy(dest)


def test_dangling_sidecar_symlink_rejected(ddir, tmp_path):
    p = _make(ddir)
    os.symlink(tmp_path / "nowhere", str(p) + "-wal")
    with pytest.raises(G.InputRejected, match="sidecar"):
        G.validate_input("cafef_raw", ddir)


def test_make_entry_refuses_wal_and_sidecars(ddir):
    p = SI.write_sqlite(ddir / "raw/a.sqlite", SI.raw_rows(DATES))
    con = sqlite3.connect(p); con.execute("pragma journal_mode=wal"); con.commit(); con.close()
    with pytest.raises(G.InputRejected, match="WAL mode"):
        M.make_entry("a", "raw/a.sqlite", ddir, "sqlite", "date", table="prices", vintage="synthetic", producer="test")
    q = SI.write_sqlite(ddir / "raw/b.sqlite", SI.raw_rows(DATES))
    Path(str(q) + "-journal").write_bytes(b"SYNTHETIC")
    with pytest.raises(G.InputRejected, match="sidecar"):
        M.make_entry("b", "raw/b.sqlite", ddir, "sqlite", "date", table="prices", vintage="synthetic", producer="test")


def test_checkpointed_and_converted_input_accepted(ddir):
    """The documented data-owner procedure (checkpoint, journal_mode=DELETE, close) yields an accepted input."""
    p = SI.write_sqlite(ddir / "raw/cafef.sqlite", SI.raw_rows(DATES))
    con = sqlite3.connect(p); con.execute("pragma journal_mode=wal")
    con.execute(f"insert into prices values ({','.join('?' * len(EXTRA))})", EXTRA); con.commit()
    con.execute("pragma wal_checkpoint(TRUNCATE)"); con.execute("pragma journal_mode=DELETE"); con.close()
    assert _header(p) == (1, 1) and not any(Path(str(p) + s).exists() for s in M.SQLITE_SIDECARS)
    SI.write_manifest(ddir, [SI.entry(ddir, "cafef_raw", "raw/cafef.sqlite", "sqlite", "date", SI.RAW_COLUMNS, table="prices")], CUT)
    assert G.validate_input("cafef_raw", ddir).rows == 3 * len(DATES) + 1


# ---------------------------------------------------------------- B. crash recovery of the access log

CHILD = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, {root!r}); sys.path.insert(0, {tests!r})
    import hoseguard as G
    from hoseguard import policy
    import synthetic_inputs as SI
    policy.RESEARCH_CUTOFF = SI.TEST_CUTOFF
    v = G.validate_input("cafef_raw", {ddir!r})
    if {crash!r} == "before_rename":
        G.os.replace = lambda a, b: os._exit(17)        # process dies after 'prepared', before the commit point
    elif {crash!r} == "after_rename":
        G._fsync_dir = lambda d: os._exit(18)           # process dies after the commit point, before 'committed'
    G.raw_copy_until("2015-09-30", {dest!r}, v)
    os._exit(0)
""")


def _crash(ddir, dest, crash):
    code = CHILD.format(root=str(ROOT), tests=str(TESTS), ddir=str(ddir), dest=str(dest), crash=crash)
    return subprocess.run([sys.executable, "-c", code], env=dict(os.environ), capture_output=True, text=True, timeout=120)


def _log():
    p = Path(os.environ["HOSE_ACCESS_LOG"])
    return [json.loads(x) for x in open(p)] if p.exists() else []


@pytest.mark.parametrize("existing", [False, True], ids=["dest_absent", "dest_existing"])
def test_crash_before_rename_reconciled_as_not_at_destination(ddir, tmp_path, existing):
    _make(ddir)
    dest = tmp_path / "work/raw_until.sqlite"
    if existing:
        dest.parent.mkdir(); dest.write_bytes(b"previous synthetic copy")
    r = _crash(ddir, dest, "before_rename")
    assert r.returncode == 17, r.stderr
    assert (dest.read_bytes() == b"previous synthetic copy") if existing else not dest.exists()
    assert [x["status"] for x in _log()] == ["prepared"]                  # unmatched record left by the crash
    leftovers = [x.name for x in dest.parent.iterdir() if ".partial" in x.name]
    assert len(leftovers) == 1                                              # documented crash artefact (hidden temp)
    res = G.reconcile_access_log(append=True)
    assert [x["resolution"] for x in res] == ["not_at_destination"] and res[0]["copy_id"] == _log()[0]["copy_id"]
    assert [x["status"] for x in _log()] == ["prepared", "reconciled"] and G.reconcile_access_log() == []


def test_crash_after_rename_reconciled_as_committed(ddir, tmp_path):
    _make(ddir)
    dest = tmp_path / "work/raw_until.sqlite"
    r = _crash(ddir, dest, "after_rename")
    assert r.returncode == 18, r.stderr
    assert dest.exists() and [x["status"] for x in _log()] == ["prepared"]
    con = sqlite3.connect(dest)
    cid = dict(con.execute("select key, value from guard_provenance"))["copy_id"]
    con.close()
    res = G.reconcile_access_log(append=True)
    assert res == [{"copy_id": cid, "dest": str(dest.resolve()), "input": "cafef_raw", "cutoff": "2015-09-30",
                    "resolution": "committed_unlogged"}]
    assert G.reconcile_access_log() == []


def test_committed_record_failure_raises_access_log_incomplete(ddir, tmp_path, monkeypatch):
    _make(ddir)
    v = G.validate_input("cafef_raw", ddir)
    real = G.log_access

    def fail_committed(*a, **k):
        if k.get("status") == "committed":
            raise OSError("simulated log failure after commit")
        return real(*a, **k)
    monkeypatch.setattr(G, "log_access", fail_committed)
    dest = tmp_path / "work/raw_until.sqlite"
    with pytest.raises(G.AccessLogIncomplete, match="WAS replaced"):
        G.raw_copy_until("2015-09-30", dest, v)
    assert dest.exists()                                                    # the one documented exception to "unchanged"
    assert [x["resolution"] for x in G.reconcile_access_log()] == ["committed_unlogged"]


def test_superseded_destination_reconciled_as_not_at_destination(ddir, tmp_path):
    _make(ddir)
    dest = tmp_path / "work/raw_until.sqlite"
    assert _crash(ddir, dest, "after_rename").returncode == 18              # copy A reached dest, not logged
    G.raw_copy_until("2015-07-31", dest, G.validate_input("cafef_raw", ddir))   # copy B replaces it, fully logged
    res = G.reconcile_access_log()
    assert [x["resolution"] for x in res] == ["not_at_destination"]           # A's outcome is no longer observable
