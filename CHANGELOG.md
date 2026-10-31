# Changelog

All research findings, closed hypotheses (P2B, H2C-1, Phase 3B v1) and their results are unchanged. Original Phase 3A.1 sources are preserved in git history (commit `68e74e3`).

## PR 1 — fail-closed input protection and data manifest (2026-10-31)

Scope approved by the user after GPT-6 reviewed the Phase 3A.1 audit (`docs/PHASE3A1_PIT_QA_AUDIT_AND_PLAN.md`). Infrastructure only. This PR does not touch QA calibration, corporate-action reconstruction, membership logic, models, Phase 3B or the holdout. It uses synthetic data only.

### Changed
- `hoseguard/__init__.py`
  - The hard-coded full-dataset path `RAW = /home/claude/raw_full/CafeF_HOSE_full_raw.sqlite` is removed. Readers now accept only a `ValidatedInput`.
  - `raw_copy_until(cutoff, dest, source)`:
    - validates the cutoff before any file access;
    - refuses a destination inside the data directory;
    - re-verifies the SHA-256 before and after the copy;
    - writes to a temporary file and checks it;
    - moves the file into place atomically;
    - deletes the temporary file on any failure (no partial copy; an existing `dest` is kept);
    - refuses an empty selection.
  - The legacy call `raw_copy_until(cutoff, dest)` now raises `InputRejected`.
  - `read_es` / new `read_csv_until`: manifest-validated input only, strict `%Y-%m-%d` date parsing, SHA-256 re-check.
  - `assert_before`: rejects missing dates, raises `InputRejected` instead of `AssertionError`, and validates its cutoff.
  - The access log now records input name, SHA-256 and nullable min/max dates. Its location can be overridden with `HOSE_ACCESS_LOG`.
  - `assert` statements no longer carry any guarantee.
- `requirements.txt`: adds `numba`, which was imported but undeclared. Versions are still unpinned (see Unresolved).
- `config/research_ledger.json`: new entry `P3A.1-R1` appended. No existing entry was edited.

### Added
- `hoseguard/policy.py`: research window, the error types `GuardError`, `CutoffError` (a `ValueError`) and `InputRejected`, and a strict `check_cutoff`. The new `check_cutoff` rejects the following before any data access:
  - None, `""`, `"NaT"`, NaN, `pd.NaT`;
  - `numpy.datetime64`;
  - numbers and booleans;
  - non-ISO strings, padded strings and non-ASCII digits;
  - values with a time of day, and tz-aware values;
  - impossible dates;
  - dates before 2009-10-28 or after 2023-12-29.
- `hoseguard/manifest.py`: `validate_input`, `data_dir` (`HOSE_DATA_DIR`, no default), manifest parsing, safe paths (`..`, absolute paths, `~`, backslashes, symlink escapes, directories and symlinked manifests are all refused), size + SHA-256, schema and date checks (`ValidatedInput`), `reverify`, and the data-owner helper `python -m hoseguard` (entry point `hoseguard/__main__.py`).
- `tests/synthetic_inputs.py`: SYNTHETIC fixtures. Out-of-range tests lower the cutoff to 2015-12-31, so no fixture carries a 2024+ date.
- `tests/test_guard_failclosed.py`: 112 tests (after parametrization) covering invalid cutoffs, malformed dates, manifest errors, manifest mismatches, out-of-range data, path traversal and symlinks, no partial copies, the legacy-call refusal, and the absence of hard-coded paths.
- `tests/conftest.py`: the four archival tests in `tests/test_phase3a1.py` that need excluded artefacts are now reported as **SKIPPED with an explicit reason** instead of erroring. They are not reported as passed.
- `docs/DATA_MANIFEST.md`: input rules, the manifest format and the data-owner procedure.

### Review corrections (GPT-6 review of PR 1)

Three findings were fixed in `hoseguard/__init__.py` (`raw_copy_until`).

1. **The access log was written after the destination was replaced.** A logging failure was reported as a failure while `dest` had already changed.
   - The access record (status `copied`) is now written and fsynced **before** the atomic move.
   - Any exception, a logging failure included, leaves `dest` exactly as before (absent, or unchanged).
   - A failure of the final move after logging appends an `aborted` record.
   - `log_access` gains a `status` field.
2. **The temporary filename was PID-only, so overlapping calls in one process collided.**
   - Temporary files now come from `tempfile.mkstemp` in the destination directory, unique per call.
   - The old "unlink an existing temporary file" step, which could delete another call's file, is removed.
3. **The `source_files` table was recreated empty.** Under `hoseqa.io.verify_raw()` that gave `source_files = 0` and `source_file_rows_sum = NULL`. The derivative format is now explicit (`COPY_FORMAT = "hoseguard_cutoff_copy_v1"`):
   - `source_files` is reconstructed from the copied rows (`source_file`, `n_rows`) and checked to sum to the row count;
   - the input's `source_files` content is not copied, because it may describe rows after the cutoff;
   - a new `guard_provenance` table records the derivation;
   - other input tables are not copied;
   - an input without a `source_file` column is refused.

   This is documented in `docs/DATA_MANIFEST.md`.

New test file `tests/test_guard_copy_consistency.py` (13 tests, synthetic data only):
- fault injection on the access log (monkeypatched failure, and a real unwritable log path) and on the final move, each run with the destination **absent** and **existing**;
- the log is written before `dest` appears;
- temporary names are unique per call;
- a nested (overlapping) call writes the same destination;
- 8 concurrent threads write shared and separate destinations;
- `verify_raw` compatibility, the input's `source_files` is not carried over, and an input without `source_file` is refused.

The success test in `tests/test_guard_failclosed.py` now expects the `guard_provenance` table and the `copied` status.

Mutation check: all 13 new tests fail on the previous implementation (commit bd2cfcf). The failures are for the reviewed reasons:
- after a log failure, `dest` exists;
- the overlapping call raises `FileNotFoundError` on the shared `.partial-<pid>` file;
- 4 of the 8 concurrent threads fail;
- `verify_raw` reports 0 source files.

Rerun: `python -m pytest -q -p no:cacheprovider -rs tests/` → **128 passed, 4 skipped** (same environment as below).

### Second review corrections (GPT-6 follow-up review of 188e6fa)

1. **Blocker: a SQLite WAL sidecar defeated the SHA-256 integrity check.**
   - `sha256_file` and `reverify` hashed only the main `.sqlite` file. A committed transaction in an active `-wal` file changed the rows that a `mode=ro` connection sees, while the main file's SHA-256 stayed the same.
   - Reproduced here on synthetic data before the fix: a WAL-mode input passed `validate_input`, the main SHA-256 was unchanged after INSERT+COMMIT, and `raw_copy_until` copied the WAL-only row.
   - Fix in `hoseguard/manifest.py`: new `check_sqlite_snapshot()`. It requires rollback-journal format (header bytes 18–19 = 1/1) and no `-wal`, `-shm` or `-journal` sidecar (dangling symlinks included). It runs in `validate_input` (before and after the content checks, followed by a SHA-256 re-check), in `reverify` (before and after every copy) and in `make_entry`.
   - All guard SQLite reads now use `mode=ro&immutable=1`, so they read only the main file's bytes. `raw_copy_until` reads through `sqlite_snapshot_connect()`.
   - Data-owner procedure documented: `PRAGMA wal_checkpoint(TRUNCATE); PRAGMA journal_mode=DELETE;`, then close all connections.
2. **Crash-recovery logging semantics (non-blocking).** The single `copied` record from the first correction round is replaced by a two-phase record:
   - `prepared` (fsynced, carries a fresh `copy_id`, which is also stored in `guard_provenance`);
   - `os.replace` (the commit point);
   - directory fsync;
   - `committed`.

   Behaviour on failure:
   - Failures before the commit point leave `dest` unchanged and append `aborted`.
   - A failure after the commit point raises the new `AccessLogIncomplete` (`dest` **was** replaced).
   - The log + rename pair is documented as **not** crash-atomic.
   - The new `reconcile_access_log(append=False)` resolves unmatched `prepared` records from the destination's `copy_id` as `committed_unlogged` or `not_at_destination`.
   - A crash can leave a hidden `.partial` file; it is never at the destination name and is not removed automatically.

Tests:
- New `tests/test_guard_sqlite_snapshot.py` has 19 tests. They cover:
  - a WAL-mode input, including when checkpointed;
  - the reviewer's scenario (active WAL, unchanged main SHA-256);
  - a WAL write after validation, and one during the copy;
  - an immutable connection ignoring WAL content;
  - sidecars present at validation, or appearing after it, for each of `-wal`, `-shm` and `-journal`;
  - a dangling sidecar symlink;
  - `make_entry` refusals;
  - acceptance after the documented checkpoint procedure;
  - deterministic crash simulation in a subprocess (`os._exit`) before and after the rename, with the destination absent or existing;
  - `AccessLogIncomplete`;
  - a superseded destination.
- Existing tests are updated from `copied` to `prepared`/`committed`.

Mutation check against 188e6fa: 8 of the 9 WAL and sidecar tests fail.
- The WAL-mode validation tests and the reviewer's scenario (1 + 1) fail.
- All six sidecar tests fail.
- The "switch to WAL after validation" test already passed on 188e6fa, because switching to WAL rewrites the main-file header and changes its SHA-256. The gap was a WAL-mode input that was already in WAL mode when validated, and sidecars.

Rerun: `python -m pytest -q -p no:cacheprovider -rs tests/` → **147 passed, 4 skipped**. The two consistency/snapshot test files were repeated 3× and passed 32/32 each time. SQLite library version: 3.53.1.

Note: the "status `copied`" wording in the first correction round above describes the state at 188e6fa. It is superseded by the two-phase records.

### Behaviour change for legacy scripts (intentional, fail-closed)
- `scripts/phase3a1_qa.py` calls `raw_copy_until(cut, dest)` without a validated source, so it now raises `InputRejected`.
- `scripts/phase3a1_build.py` calls `read_es(path, …)` with a bare path, so it now raises `InputRejected`.

These scripts are kept byte-for-byte as the archival record. Their remediated successors are planned for later PRs.

### Bug found by the new tests
- A first draft of the date regex used `\d`, which accepts non-ASCII (e.g. fullwidth) digits that `strptime` also parses. Fixed: ASCII `[0-9]`.

### Tests run
Python 3.13.18 in a scratch venv with numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, scikit-learn 1.9.1, pyarrow 26.0.0, numba 0.68.1, pytest 9.2.0.

```bash
python -m pytest -q -p no:cacheprovider -rs tests/
```

Result at the first PR 1 commit: **115 passed, 4 skipped** (the four archival tests that need excluded artefacts). After the first review corrections: **128 passed, 4 skipped**. After the second: **147 passed, 4 skipped**.

Mutation check: the pre-PR `check_cutoff`, under its real 2023-12-29 policy, accepted 24 of the 30 invalid cutoffs in the test list, including `None`, `""`, `"NaT"` and NaN.

### Unresolved (carried forward)
- **Guard bypasses in legacy library code**, out of PR 1 scope:
  - `hoseqa.pipeline.run` / `hoseqa.io.load_prices` (unguarded `select *`), and `config/qa_config.json` still names the full raw file;
  - `hoseevents.panel.load_frame` and `_events`;
  - `hosefeat.obs.build_obs` (global `outputs/adj_events.csv`);
  - Phase 2/3 scripts that read `ROOT.parent/ext` directly.

  Planned for PR 4–6.
- Dependency versions are not pinned. The original environment's versions are unknown, and pandas 3 may alter legacy behaviour.
- No real input has been validated. The manifest for M1–M4 must be produced by the data owner (audit §7).
- `hoseguard` is not a sandbox. The CSV validation pass reads every line transiently.
- 37 of the 44 tests reported in Phase 3A.1 are not in the handoff.
