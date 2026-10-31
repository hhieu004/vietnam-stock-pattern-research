# Guarded research inputs and the data manifest

Status: infrastructure introduced in PR 1 (fail-closed input protection). No real input has been validated with it yet.

## Rules

1. Research inputs live **outside the repository**, in one directory given by the environment variable `HOSE_DATA_DIR` (an absolute path). There is no default data path.
2. That directory contains `data_manifest.json`, written by the data owner. A file that is not listed in the manifest cannot be read.
3. Inputs must be **pre-trimmed outside the research environment** so that no row is dated after the research cutoff, 2023-12-29. The guard refuses a non-compliant file; it never filters one.
4. Code reads inputs only through `hoseguard`:

   ```python
   import hoseguard as G
   c = G.check_cutoff("2019-06-28")              # validated first; invalid cutoffs raise CutoffError
   raw = G.validate_input("cafef_raw")           # manifest, path, size, SHA-256, schema, dates
   G.raw_copy_until(c, "/abs/work/raw_until_2019-06-28.sqlite", raw)
   es = G.read_es(G.validate_input("es_all"), c)
   ```

   Bare paths, and the legacy call `raw_copy_until(cutoff, dest)`, raise `InputRejected`.

## Cutoff validation (`hoseguard.policy.check_cutoff`)

**Accepted:**
- a `'YYYY-MM-DD'` string (ASCII digits, real calendar date);
- `datetime.date`;
- a tz-naive midnight `datetime` or `pd.Timestamp`.

The value must fall between 2009-10-28 and 2023-12-29 inclusive.

**Refused** (`CutoffError`, a `ValueError`):
- `None`, `""`, `"NaT"`, NaN, `pd.NaT`;
- any `numpy.datetime64`;
- numbers and booleans;
- other string formats, or strings with leading or trailing spaces;
- strings or timestamps that include a time of day;
- tz-aware timestamps;
- impossible dates;
- non-ASCII digits;
- any date outside the window.

Validation happens before any file is opened.

## What `validate_input(name)` checks, in order

Each step raises `InputRejected` and stops at the first failure.

| # | Check |
|---|---|
| 1 | The manifest is a regular file (not a symlink) and valid JSON. Its `manifest_version` is 1 and its `research_cutoff` equals the policy cutoff. |
| 2 | The entry has every required field, a known kind (`sqlite` or `csv`), and safe identifiers. Its declared dates are ISO, with `min_date ≤ max_date` and **`max_date ≤ 2023-12-29`**. |
| 3 | The path is relative, with no `..`, no `~` and no backslash. It must resolve (symlinks followed) inside `HOSE_DATA_DIR` and be a regular file. |
| 4 | For SQLite: the file is a closed, self-contained snapshot. Its header says rollback-journal format (bytes 18–19 = 1/1; WAL mode is 2/2), and there is no `-wal`, `-shm` or `-journal` sidecar file, including dangling symlinks. This is checked before and after the content checks. |
| 5 | The byte size and SHA-256 equal the manifest. For SQLite they are re-checked after the content checks. |
| 6 | Schema: the SQLite table columns, or the CSV header, equal the declared `columns` in the same order. CSV rows must have the declared width. |
| 7 | Every date value is present, text, and an ISO calendar date. No value is after the research cutoff. The row count and the min/max dates equal the manifest. |

SQLite checks run as SQL aggregates over the date column, so no price row is returned to Python.

### Why WAL-mode inputs are refused

In WAL mode, a committed transaction can live in the `-wal` sidecar. A normal read-only connection sees those rows while the main file's bytes, and hence its SHA-256, are unchanged (GPT-6 review, reproduced in `tests/test_guard_sqlite_snapshot.py`). The guard therefore enforces three things:
1. It accepts only rollback-format files with no sidecars, so the SHA-256 of the main file pins every row.
2. It reads them through `mode=ro&immutable=1` connections, which read only the main file's bytes (a test confirms this with SQLite 3.53.1).
3. It re-checks the format, the sidecars and the SHA-256 immediately before and after every copy.

A switch to WAL mode after validation rewrites the header, so the SHA-256 changes; a sidecar appearing after validation is also refused. CSV checks stream the file line by line, keep nothing, and stop at the first violation.

## Readers

- **`raw_copy_until(cutoff, dest, source)`** follows these steps:
  1. It validates the cutoff, refuses a destination inside the data directory, and refuses an input without a `source_file` column.
  2. It re-checks the source: SHA-256, SQLite format and absence of sidecars.
  3. It copies the `date <= cutoff` rows through an immutable read-only connection into a **unique temporary file** (`tempfile.mkstemp`, one per call) next to `dest`. It then verifies the copy and re-checks the source again.
  4. It appends a `prepared` access record, carrying a fresh `copy_id`, and fsyncs it. The same `copy_id` is stored in the copy's `guard_provenance`.
  5. `os.replace(tmp, dest)`. **This is the commit point.**
  6. It fsyncs the directory, then appends a `committed` record with the same `copy_id` and fsyncs it.

  Guarantees:
  - **Success:** `dest` holds the verified copy, and the log holds `prepared` and `committed` records with one `copy_id`.
  - **Any exception in steps 1–5,** including an access log that cannot be written: the temporary file is deleted and `dest` is exactly as it was (absent, or unchanged). If `prepared` was already written, an `aborted` record is appended (best effort).
  - **An exception in step 6** is raised as `AccessLogIncomplete`. It is the only exception after which `dest` **has** been replaced, and the message says so.
  - Overlapping or concurrent calls in one process never share a temporary file. When several calls write the same `dest`, the last move wins, and the file is always one complete copy. An empty selection is refused.

  **Crash semantics.** The log record and the rename together are **not** a crash-atomic transaction. A process or power failure between steps 4 and 6 leaves a `prepared` record without a terminal record, and it may also leave the hidden `.partial` temporary file behind; a stray file never takes the destination name. `hoseguard.reconcile_access_log(append=False)` resolves each unmatched `prepared` record by reading the destination read-only:
  - `committed_unlogged`: `dest` exists and its `guard_provenance.copy_id` equals the record's `copy_id`;
  - `not_at_destination`: otherwise. Either the copy never reached `dest`, or a later copy has since replaced it, in which case the earlier outcome can no longer be observed.

  With `append=True`, a `reconciled` record is appended for each one. Leftover `.partial` files are not deleted automatically.
- **`read_csv_until(source, cutoff, ...)`** / **`read_es(...)`** re-check the SHA-256 and parse dates strictly (`%Y-%m-%d`, errors raise). They keep rows up to the cutoff and log the read.
- Every read appends an fsynced line to the access log (`HOSE_ACCESS_LOG`, default `outputs/access_log.jsonl`, git-ignored). The line records the input name, path, SHA-256, cutoff, row count, min/max date and status: `ok` for CSV reads; `prepared`, `committed`, `aborted` or `reconciled` for copies, which also carry `copy_id` and `dest`.

## Derivative format of a cutoff copy (`hoseguard.COPY_FORMAT = "hoseguard_cutoff_copy_v1"`)

| Table | Content |
|---|---|
| `prices` | The validated table: same schema, rows with `date <= cutoff`, original row order. |
| `source_files` | **Reconstructed** from the copied rows as `(source_file TEXT PRIMARY KEY, n_rows INTEGER)`, with one row per distinct `prices.source_file`. Its `sum(n_rows)` equals the number of copied rows. The input's own `source_files` content is **not** copied, because it may describe rows after the cutoff; its original schema is also not kept. |
| `guard_provenance` | Key/value record: format, `copy_id`, input name, input SHA-256, manifest vintage and producer, table, cutoff, rows, min/max date, creation time, and a note that `source_files` was reconstructed. |

Other tables of the input are not copied.

`hoseqa.io.verify_raw()` runs on a copy (tested). It reports `columns_match = True`, accurate row and date counts, `source_files` = number of distinct source files in the copy, and `source_file_rows_sum` = number of copied rows. Compatibility with the real input's `source_files` schema remains unverified, because no real input has been read.

## Manifest format (version 1)

```json
{
 "manifest_version": 1,
 "research_cutoff": "2023-12-29",
 "files": [
  {"name": "cafef_raw", "path": "cafef_hose_raw_pre2024.sqlite", "kind": "sqlite", "table": "prices",
   "date_column": "date",
   "columns": ["symbol", "date", "close", "adjusted_close", "change_text", "volume_match", "value_match",
               "volume_deal", "value_deal", "open", "high", "low", "source_file"],
   "rows": 0, "bytes": 0, "sha256": "<64 hex>", "min_date": "2009-10-28", "max_date": "2023-12-29",
   "vintage": "<source and download date>", "producer": "<who trimmed it, how>", "notes": ""}
 ]
}
```

`rows`, `bytes`, `sha256`, `min_date` and `max_date` must describe the file exactly.

## Producing the manifest (data owner, outside the research environment)

1. Trim the source to `date <= 2023-12-29` **before** copying it into the research data directory.
   For SQLite, finish with `PRAGMA wal_checkpoint(TRUNCATE); PRAGMA journal_mode=DELETE;`, then close every connection. The file must have rollback format and no `-wal`, `-shm` or `-journal` sidecar; the helper and the guard refuse anything else.
2. Run the helper, which also refuses any file containing a row after the cutoff:

   ```bash
   python -m hoseguard /abs/research_data /abs/research_data/data_manifest.json cafef_raw=cafef_hose_raw_pre2024.sqlite:sqlite:date:prices es_all=esall/EasyStock_pre2024.csv:csv:Date es14=es14/HOSE_11_missing_pre2024.csv:csv:Date --vintage "<source, download date>" --producer "<name, trimming command>"
   ```

3. Record the per-year row counts and the trimming command separately, in the data-dependency record.

The inputs and the open decisions about them (for example the vintage of CafeF `adjusted_close`) are listed in `docs/PHASE3A1_PIT_QA_AUDIT_AND_PLAN.md` §7 and §10. **No real input has been requested or supplied for PR 1.**

## Limits

- `hoseguard` is a guard rail, not a sandbox. Code with file-system access can bypass it.
- Several legacy modules still read files directly (`hoseqa.pipeline.run`, `hoseevents.panel.load_frame`, `hosefeat.obs.build_obs`, and the Phase 2/3 scripts). Fixing them is out of PR 1 scope; they are planned for later PRs.
- The checksum, SQLite format and sidecars are re-verified immediately before and after each read. A file swapped and then restored between those checks is not detectable.
- Immutable SQLite connections assume the file does not change while it is open. A change during the read is detected by the post-read SHA-256 check, which makes the copy fail; the read itself does not prevent the change.
- Writers in different processes are covered by unique temporary names, but only same-process overlap and threads are tested, plus single-process crash simulation.
- The CSV validation pass reads every line of the file transiently. Pre-trimming is what keeps post-2023 rows out of the environment.
