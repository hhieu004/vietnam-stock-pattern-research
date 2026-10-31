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

Result: **115 passed, 4 skipped** (the four archival tests that need excluded artefacts).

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
