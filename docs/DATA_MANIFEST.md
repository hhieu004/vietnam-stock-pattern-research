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
| 4 | The byte size and SHA-256 equal the manifest. |
| 5 | Schema: the SQLite table columns, or the CSV header, equal the declared `columns` in the same order. CSV rows must have the declared width. |
| 6 | Every date value is present, text, and an ISO calendar date. No value is after the research cutoff. The row count and the min/max dates equal the manifest. |

SQLite checks run as SQL aggregates over the date column, so no price row is returned to Python. CSV checks stream the file line by line, keep nothing, and stop at the first violation.

## Readers

- **`raw_copy_until(cutoff, dest, source)`** validates the cutoff first and refuses a destination inside the data directory. It re-checks the SHA-256, then copies `date <= cutoff` rows into a hidden temporary file next to `dest`. The copy is verified, the source is re-checked again, and the file is moved into place atomically. On any failure the temporary file is deleted and a pre-existing `dest` is left untouched; no partial copy is ever left behind. An empty selection is refused.
- **`read_csv_until(source, cutoff, ...)`** / **`read_es(...)`** re-check the SHA-256 and parse dates strictly (`%Y-%m-%d`, errors raise). They keep rows up to the cutoff and log the read.
- Every successful read appends a line to the access log (`HOSE_ACCESS_LOG`, default `outputs/access_log.jsonl`, git-ignored). The line records the input name, path, SHA-256, cutoff, row count and min/max date.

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
2. Run the helper, which also refuses any file containing a row after the cutoff:

   ```bash
   python -m hoseguard /abs/research_data /abs/research_data/data_manifest.json cafef_raw=cafef_hose_raw_pre2024.sqlite:sqlite:date:prices es_all=esall/EasyStock_pre2024.csv:csv:Date es14=es14/HOSE_11_missing_pre2024.csv:csv:Date --vintage "<source, download date>" --producer "<name, trimming command>"
   ```

3. Record the per-year row counts and the trimming command separately, in the data-dependency record.

The inputs and the open decisions about them (for example the vintage of CafeF `adjusted_close`) are listed in `docs/PHASE3A1_PIT_QA_AUDIT_AND_PLAN.md` §7 and §10. **No real input has been requested or supplied for PR 1.**

## Limits

- `hoseguard` is a guard rail, not a sandbox. Code with file-system access can bypass it.
- Several legacy modules still read files directly (`hoseqa.pipeline.run`, `hoseevents.panel.load_frame`, `hosefeat.obs.build_obs`, and the Phase 2/3 scripts). Fixing them is out of PR 1 scope; they are planned for later PRs.
- The checksum is re-verified immediately before and after each read. A file swapped between those checks and the read itself is not detectable.
- The CSV validation pass reads every line of the file transiently. Pre-trimming is what keeps post-2023 rows out of the environment.
