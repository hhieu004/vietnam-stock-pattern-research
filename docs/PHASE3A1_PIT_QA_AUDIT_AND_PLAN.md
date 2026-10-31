# Phase 3A.1 remediation — infrastructure audit and PIT QA plan

Date: 2026-10-31 · Branch: `claude/intelligent-pascal-bysqnf` · Status: **plan only, awaiting approval. No code changes yet.**

Scope: a static audit of the source-only handoff. No market data was available, requested or read. No model was fitted. **Nothing here verifies PIT integrity.** Statements about past runs are inferences from the code and from `docs/`, and each one is labelled as either *confirmed in code* or *inferred*.

---

## 0. Executive summary

1. **The Phase 0 QA layer has no point-in-time property at all.** Every global parameter is estimated on the whole loaded file. Several row-level decisions also use later rows: interval medians, the next traded row, a ±5-record window, the "last" record of a symbol, and calendar-year statistics. Section 2 lists 24 separate future-dependent operations.
2. **The truncated raw database is still contaminated by its vintage.** CafeF `adjusted_close` is backward-adjusted to the download date (`hoseqa/adjustment.py:3-4`; the ledger dates the file to 2026-10-27). Every pre-2024 `adjusted_close` value therefore depends on corporate actions dated 2024–2026. A `WHERE date <= cutoff` filter cannot remove this. Step detection, robust step sizes and the factor steps of non-reference classes all inherit it. Suspected impact: small (rounding level). Measured impact: none, because it cannot be measured without data.
3. **`hosefeat/obs.py` always reads the global `outputs/adj_events.csv`** (confirmed in code, `obs.py:47-48`). The per-cutoff file written by `phase3a1_qa.py` is never read. *Inferred:* every Phase 3A.1 build, both canonical and truncated, consumed the full-sample Phase 0 file, which contains holdout rows and holdout-informed classifications. That also made the Phase 3A.1 truncation test blind to this input, because the input was identical at every cutoff.
4. **`hoseguard` can fail open** (confirmed by probing with synthetic values, see §4):
   - `check_cutoff(None | "" | "NaT" | nan)` returns `NaT` and accepts it.
   - The SQL filter `date <= 'NaT'` then returns **every row, including 2024+**, before the post-copy `assert` fires, and leaves the copy on disk.
   - Dates stored in a non-ISO format pass the lexicographic filter.
   - Separately, `read_es` loads full CSV chunks into memory before it filters them.
5. **Testing status.** In a fresh scratch environment, **3 of the 7** tests shipped in the repo pass. The other 4 need excluded artefacts. The "44/44 pass" in the Phase 3A.1 summary refers to a suite that is not in this handoff: 37 of the 44 tests are missing.
6. **Proposed fix.**
   - Add a dated calibration-snapshot framework (annual expanding window, parameters fitted strictly before `valid_from`).
   - Replace estimated price limits with a dated regulatory table.
   - Split every look-ahead decision into `*_asof` and `*_final + known_date` columns.
   - Detect corporate actions primarily from the exchange reference price, and use a forward-cumulative factor.
   - Pass per-cutoff `adj_events` explicitly.
   - Make `hoseguard` refuse inputs rather than filter them (manifest + SHA-256).
   - Acceptance requires *prefix invariance* **and** *future-perturbation invariance*.

---

## 1. Repository, imports, dependencies, tests

| Item | Finding |
|---|---|
| Layout | 6 packages (`hoseqa`, `hoseguard`, `hosefeat`, `hosemeta`, `hoseevents`, scripts), about 4.4k lines of Python, 2 test files (7 tests), small committed metadata (exchange records, 13 recovered spells, 4 VNX lists). |
| Imports | All 10 library modules import cleanly in a fresh venv (Python 3.13). `python -m compileall` passes. |
| Undeclared dependency | `numba` (`hosefeat/kern.py:5`, `hoseevents/kernels.py:9`, `hoseevents/panel.py:118`) is missing from `requirements.txt`. |
| Unpinned versions | `requirements.txt` is unpinned. The scratch venv resolved numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, scikit-learn 1.9.1, pyarrow 26.0.0, numba 0.68.1 and pytest 9.2.0. The original environment's versions are unknown. Pandas 3 (copy-on-write, new default string dtype) may change legacy behaviour, so legacy reproduction requires the original versions. |
| Hard-coded external paths | `hoseguard.RAW=/home/claude/raw_full/CafeF_HOSE_full_raw.sqlite`; `config/qa_config.json` `raw_db_path`, `out_dir`; `ROOT.parent/"ext"` in `phase3a1_build.py`, `phase2c_*`, `phase3a_metrics.py`, `audit1921_build.py`; `hosemeta/industry.py` `ROOT.parent/"ext/vci_raw"`. |
| Global default inputs inside library code | `hosefeat/obs.py:48` and `hoseevents/panel.py:46` (`outputs/adj_events.csv`); `hoseevents/panel.py:42` (`outputs/_qa_frame.pkl`, a full file with holdout rows). |
| Tests executed (scratch venv, this session) | `pytest tests` → **3 passed, 4 failed**. Passed: `test_holdout_cutoff_rejected`, `test_global_adjustment_output_not_shipped`, `test_guard_refuses_holdout_cutoff`. Failed with `FileNotFoundError` on excluded outputs: `test_canonical_inputs_end_before_holdout`, `test_membership_evidence_effective_on_or_before_date`, `test_access_log_reads_end_before_cutoff`, `test_truncation_results_recorded_and_bounded`. |

---

## 2. Phase 0 QA pipeline trace: every operation that uses future observations

Pipeline order (`hoseqa/pipeline.py:52-253`): load → calendar & gaps → structural flags → batch days → empirical bands → adjustment ratio → tolerances → classify steps → factor → sequential pass → redating → universe fingerprint → reason codes → write.

Key to the "Type" column:
- **G** = global parameter fitted on the whole loaded file.
- **R** = row-level decision that uses later rows.
- **V** = vintage contamination inside a raw field.
- **H** = human/config choice made after viewing the full file (holdout included).

| # | Location | Operation | Type | Why it is not PIT | Downstream consumers |
|---|---|---|---|---|---|
| 1 | `calendar_qa.py:21-25` | `n_in_span` = symbols with first ≤ t ≤ **last record date** | R | Whether a suspended symbol counts as missing at t depends on whether it reappears later, and on the file end. | `n_missing`, source-missing flags, `eff_gap`, C01/C02/C03, reference-reset logic, segments, everything else |
| 2 | `calendar_qa.py:32` | Warm-up fallback `base.fillna(n_missing.median())` | G | Whole-sample median. | flags in the first sessions |
| 3 | `calendar_qa.py:34` | Bonferroni `alpha / n` with n = all days in file | G | The threshold changes with the file end. | `flag_source_missing` → `eff_gap` |
| 4 | `rows.py:35-46` | `batch_days`: pooled error rate `p0` over all rows; Bonferroni over all days | G | Both are whole-sample. | `f_batch_ohlc_day` → `usable_open/hl`, P06 |
| 5 | `bands.py:39-79` | `discover_bands`: peaks per **calendar year**; bands kept if they recur in ≥ `min_years` years (later years count); `reset_share` over all rows | G | Band existence and kind use future years. | `plausible_edge`, null years |
| 6 | `pipeline.py:91` | `plausible_edge = max(daily band edges)` | G | Whole-sample. | `daily_lim`, classification, redating |
| 7 | `bands.py:97-131`, `pipeline.py:93-97` | Single HOSE band change point fitted on the whole sample; band order decided by the full split | G | The break date is estimated with later data. `S.BAND_SWITCH` and `phase3a1_build.BREAK = 2013-01-16` are hard-coded copies of this estimate. | `hose_edge` → move_class 1, fingerprints, `tol_pp`, ceil/floor features |
| 8 | `bands.py:134-145` | `band_tolerance`: q99.9 of excess over all limit hits | G | Whole-sample quantile. | `tol_pp` → all limits |
| 9 | `adjustment.py:21-35` + raw field | `ratio_steps` uses `adjusted_close` (backward-adjusted to the 2026-10-27 download) and its rounding bound | **V** | The rounding bound and the noise at t depend on cumulative CA factors dated after t, including 2024–2026. Truncating rows does not remove this. | `ratio_step`, `ratio_dlr`, `ratio_z`, `tol_ref`, event set |
| 10 | `qa_config.json` | `price_rounding_unit = 0.01`, `ratio_event_z = 1.01` (plateau "6195→6144"), `band_peak_*` | H | Chosen from distributions over the full 1.45M-row file, holdout included. | detection thresholds |
| 11 | `adjustment.py:38-46` | `robust_step_sizes`: median log ratio over the **whole interval after** the step (up to the next step or the file end) | R | Uses rows after t, possibly past the cutoff and into 2024+. | `factor_step` for RAW_CONFIRMED / UNCONFIRMED / AFTER_GAP → `log_factor` → returns on ex-dates |
| 12 | `adjustment.py:49-61`, `pipeline.py:106-108` | `valley_tolerance` on all ratio steps | G | Whole-sample histogram. | `tol_ref` → REF_CONFIRMED vs others |
| 13 | `adjustment.py:64-95` | `classify_steps` with whole-sample `tol_ref`, `tol_pp`, `plausible_edge` and non-PIT `eff_gap` | G (inherited) | — | `event_class`, `accepted`, A01–A08 codes |
| 14 | `adjustment.py:98-111` | `reconstruct_factor`: `log F_t = −Σ` accepted steps **after** t (backward adjustment) | R | The level at t depends on every future event. The ledger counts 855,133 pre-2024 rows whose level changed. Differences of the level used by returns are PIT if each step is PIT. | `adj_open/high/low/close` **levels** |
| 15 | `adjustment.py:109-110` | `cafef_residual_dev` = residual − **last** residual of the symbol | R | Anchored on the final row. | QA diagnostics |
| 16 | `adjustment.py:114-147` | `redate_rejected`: searches ±5 records; can move a factor to an **earlier** jump row on the strength of a later CafeF record, and relabels the original row | R | Uses up to 5 later records. Uses `move_class` (which uses look-ahead). | `log_factor`, second sequential pass |
| 17 | `rows.py:113-124` | `sequential_price_pass`: spike (2) vs level break (3) decided from the **next traded row** | R (1 row) | Row t's class and `usable_close` are known only at the next trade. Returns at the next row are decided at that row, so they are PIT. | `usable_close`, B02/B03, `last` pointer |
| 18 | `pipeline.py:116-117` | `daily_lim`, `hose_lim` built from items 6–8 | G | — | `ret_log`, `move_class`, `usable_return` |
| 19 | `pipeline.py:130-138` | `null_years` = years whose peaks show only the HOSE band, selected over the whole sample (the ledger notes "null years 2022–2026") | G | Holdout years used as the null. | `regime_fingerprint` |
| 20 | `universe.py:34-60` | `regime_fingerprint`: **calendar-year** symbol-year tests; Bonferroni m = all symbol-years | G + R | Rows later in the same year, and file length. | `f_nonhose_year` → U01, `qa_severity`, panel `base` variant |
| 21 | `universe.py:63-80` | `infer_transfers`: last hit → next gap | R | Dates past venues from later data. | `inferred_transfers` (descriptive) |
| 22 | `pipeline.py:147-151` | `f_cafef_adj_unusable`: rows **before** a later rejected break | R | Flag at t set by a later event. | QA output |
| 23 | `bands.py:82-94`, `calendar_qa.py:42-51` | Monthly dominant band, missing-day sensitivity | G | Descriptive only. | Summary only |
| 24 | `pipeline.py:188-189` | `qa_flags` / `qa_severity` combine items 1–22 | inherited | — | `obs.qa_severity_t` (filter `qa0`) |

Downstream, outside `hoseqa` but inherited:
- `hosemeta/exchange.py` `expanding_null` and `trailing_flag_reset` are PIT in their own logic (null rates from earlier years, trailing windows). They consume `move_class` and `ratio_step`, so they inherit items 6–9.
- `phase3a1_build.band()` and `hnx_consistent()` hard-code the 2013-01-16 break (item 7).

### Corporate-action metadata

There is no external dated CA calendar. All CA metadata is derived from the CafeF `adjusted_close` ratio (item 9) plus `change_text` (the exchange reference price, which is PIT on the ex-date). The vintage problem therefore applies to the event set itself, not only to its parameters.

---

## 3. The `hosefeat/obs.py` → `outputs/adj_events.csv` dependency

**Confirmed in code:**
- `build_obs()` has no parameter for events. It always runs `pd.read_csv(ROOT/"outputs/adj_events.csv")` (`obs.py:47-48`), keeps `event_class == "UNCONFIRMED_PLAUSIBLE"`, and builds:
  - `ca_unconfirmed_in_lookback` (trailing 146 rows);
  - `ca_unconfirmed_in_fwd_{H}` (inside the outcome window).
- `scripts/phase3a1_build.py:205` calls `O.build_obs(F, …)` without any override.
- `scripts/phase3a1_qa.py` writes a per-cutoff `adj_events.csv` into `<out_dir>` (via `pipeline.py:249-251`), and **nothing reads it**.
- The same global file is read by `hoseevents/panel.py:_events` (variants `ca_drop_A03`, `ca_mask_A03`) and by `scripts/phase2c_es_qa.py:67`.
- Consumers:
  - `scripts/phase2b_eval.py:130,138` uses both columns only when `filt="no_ca"` (variant `filt_no_ca`, part of the closed P2B robustness family).
  - The Phase 3A / 3A.1 runs (`phase3a_engine.RUNS`, `phase3a1_truncation.fold_scores`) use the default `filt="none"`.
  - Neither column is in `S.BASELINE` or `S.STRUCTURE`.

**Inferred (cannot be verified from source-only files):**
- Every Phase 3A.1 build finished, so a file existed at `ROOT/outputs/adj_events.csv` at runtime.
- The only producer in the code is `pipeline.run` with `out_dir = ROOT/outputs`. The default config points at the full raw file (`expected.rows = 1,453,396`, data to 2026-10-27).
- The Phase 3A.1 summary lists `adj_events.csv` among the files that still contain holdout rows.

The most likely conclusion is that all Phase 3A.1 obs files used the full-sample, holdout-informed event file.

**Can the file contain information derived from post-2023 observations?** Yes, through five channels:

| Channel | Mechanism |
|---|---|
| (a) Direct | Event rows dated ≥ 2024 are in the file. These do **not** reach obs rows, because events are matched on `(symbol, date)` against frames ≤ cutoff. |
| (b) Parameters | The classification of every pre-2024 event uses whole-sample `tol_ref`, `tol_pp`, `plausible_edge`, null years and calendar flags (items 3, 6–8, 12, 13). |
| (c) Robust steps | `dlr_robust` medians over intervals that extend past 2023 (item 11). |
| (d) Vintage | Step detection uses the 2026-vintage `adjusted_close` (item 9). |
| (e) Redating | ±5-record windows and move classes near the end of 2023 can involve 2024 rows (item 16). |

**Consequences:**
- The **Phase 3A.1 truncation test held this input constant** across cutoffs, and it did not compare the `ca_*` columns (`QCOLS` and `feats` exclude them). The test could not detect this dependency.
- *Suspected:* no effect on the reported Phase 3A.1 predictions, because `filt="none"`.
- *Measured:* nothing; this needs data.

---

## 4. `hoseguard`: pathways that can load rows dated 2024-01-01 or later

Defects 1 and 2 were confirmed in this session with synthetic in-memory values only.

| # | Pathway | Severity |
|---|---|---|
| 1 | `check_cutoff` accepts `None`, `""`, `"NaT"` and `nan`. Each becomes `NaT`, and `NaT > RESEARCH_CUTOFF` is `False`. `raw_copy_until` then binds `'NaT'`. Lexicographically every ISO date is `< 'NaT'`, so **all rows, holdout included, are fetched into Python and written to `dest`**. Only then does `assert dmax <= NaT` fail, and the contaminated copy stays on disk. | **Critical (fail-open)** |
| 2 | The SQL filter compares text. Rows with non-ISO dates (e.g. `02/01/2024`) pass `date <= '2023-12-29'`. Mixed formats are not checked before the copy. | High |
| 3 | `RAW` is a hard-coded path to the **full** 2009–2026 file. SQLite physically scans holdout pages (rows are not returned, but the file must be present in the environment). There is no SHA-256 check and no allow-list. | High (environment) |
| 4 | `read_es` reads each 500k-row chunk fully into pandas, then filters. Post-2023 rows are materialised in memory. There is no pre-check that the file is pre-trimmed, no fixed date format, and an empty result crashes in `log_access`. | High |
| 5 | `hoseqa.pipeline.run` / `io.load_prices` run `select * from prices` on any configured path, with no guard. `config/qa_config.json` still points at the full file. | **High (bypass)** |
| 6 | Other direct reads that bypass the guard: `hoseevents/panel.load_frame()` (full `_qa_frame.pkl` with holdout rows), `obs.py`/`panel.py` (global `adj_events.csv`), `phase2c_es_qa.py`, `phase2c_build.py`, `phase3a_metrics.py`, `audit1921_build.py` (full ES CSV read, then filtered), `phase3a1_membership_holdout_check.py` (by design). | High (bypass) |
| 7 | `assert` statements carry the guarantees (`raw_copy_until`), and they disappear under `python -O`. `_sha` is defined but never used, despite the docstring promising SHA-256 logging. `raw_copy_until` raises `IndexError` on an empty selection. | Medium |
| 8 | `assert_before` checks only the maximum of one column, after loading. | Low (detects, does not prevent) |

`hoseguard` is a logging helper, not a boundary. Approved inputs must be **pre-trimmed outside the session**, and the guard must **refuse, not filter**.

### Membership evidence dating (`phase3a1_build.py`)

- `documented()` (lines 79-106) stores `published` as `ev_public`, but never requires `published <= date`.
- The 11 `end_only` 2021 records were published **2021-09-04** yet set membership from about March 2021.
- Open-start records (ACB, CTS, DGC, DBC, VGC, VIX, DC4, VND-2017, NHT, SHB, PVP, PGV) classify every earlier row on the strength of a 2017–2023 article.
- VNX evidence sets `ev_public = eff_start`. No publication dates are stored, and the 2022-04 `eff_start` is itself "assumed".
- The existing test checks only `ev_effective <= date`.
- `phase3a1_build.py:208` **requires** the 2026 industry snapshot file even for the `industry='none'` PIT run.

---

## 5. Proposed design

### 5.1 Correctness target

These definitions apply to every derived column `X` at every cutoff `c ≤ 2023-12-29`.

- **Prefix invariance:** `X(build on rows ≤ c)[date ≤ c] == X(build on rows ≤ 2023-12-29)[date ≤ c]`, exactly (floats: bitwise, or ≤ 1e-12 where float summation order differs).
- **Future-perturbation invariance** (stronger, synthetic only): arbitrary changes to rows after `c` leave `X[date ≤ c]` unchanged. This catches dependence that prefix tests miss when two estimates happen to coincide.
- Columns that need look-ahead by design are split:
  - `X_asof`: known at t; used by features and eligibility.
  - `X_final` + `X_known_date`: may be used only where `known_date ≤` the consuming timestamp. Outcome/label layers use the label's maturity date.
- Every column is classified `asof | final | retrospective_descriptive` in a machine-readable column manifest. Tests enforce the classes.

These properties are **necessary, not sufficient**. They cannot detect vintage contamination inside raw fields (item 9) or human choices (item 10). Those are handled by policy and documentation.

### 5.2 Calibration scheme (expanding, dated snapshots)

- New table `qa_params(param, value, valid_from, valid_to, fit_start, fit_end, n_obs, method, snapshot_id)`, with the invariant `fit_end < valid_from`.
- Default schedule (pending decision D2):
  - Snapshots on the first session of each calendar year, fitted on all rows strictly before it (expanding).
  - Optional trailing window of N years as a sensitivity.
  - Rows use the snapshot in force on their date.
- Burn-in: until a minimum history exists (proposed: 250 sessions and ≥ 50 qualifying events per parameter), use documented regulatory or analytic values where they exist (bands, tick rounding). Otherwise mark rows `qa_burnin = True` and treat the parameter conservatively (returns unusable). Burn-in rows are reported, never silently filled.
- Multiplicity (pending D4): replace "Bonferroni over all days in the file" with a pre-registered constant per-day level, proposed `α_day = α / 250`. This removes the dependence on file length. "Days seen so far" (used in `pit_artefact_days`) is the alternative.

### 5.3 Item-by-item remediation

| Item | Remediation |
|---|---|
| 1 | `in_span_asof(t)`: first seen ≤ t **and** (present at t, or last seen within the trailing `W_active` sessions) **and** not delisted by dated metadata ≤ t. Pre-registered `W_active` (proposed 63). |
| 2, 3 | Expanding median fallback (prior days only); per-day α constant. |
| 4 | `p0` from the snapshot (rows before `valid_from`); per-day α constant. |
| 5–8 | Price limits from a **dated regulatory table** `metadata/price_limit_regimes.csv` (exchange, band, effective_from, legal source, published) (D3). `plausible_edge(t)` = max band in force across HOSE/HNX/UPCoM at t. Empirical band discovery is kept only as an expanding diagnostic that is compared with the table and never used as input. `tol_pp`: expanding snapshot q99.9, floored by the analytic tick-rounding bound. |
| 9, 12 | Primary CA witness = exchange reference price on the ex-date: `lrefgap = log(ref_t / prev_close)`, candidate if `|lrefgap|` exceeds the analytic tick-rounding bound. The CafeF `adjusted_close` witness is disabled in the primary build (D1). If retained, it runs only in a separately labelled `vintage_2026_sensitivity` arm. `tol_ref` comes from the snapshot only in that arm. |
| 10 | Frozen as legacy adaptive choices. Recorded in the ledger as holdout-informed; a sensitivity grid is reported, not tuned. |
| 11 | `factor_step_asof` = reference step (PIT) or the single-day step. `factor_step_final` = interval median with `known_date` = end of the next interval. |
| 13 | Same logic, with snapshot parameters. Output `event_class_asof`, `event_class_final`, `known_date`, `snapshot_id`. |
| 14 | Forward-cumulative factor `log_factor_fwd_t = Σ` accepted steps ≤ t (anchored at the first row). Returns are identical by construction; this is verified by a regression test. Adjusted **levels** are labelled `level_basis = forward_from_first_row`. No feature may use backward-adjusted levels. |
| 15 | Trailing anchor (residual at the previous step), or demoted to retrospective. |
| 16 | The redated factor is applied at the jump row, but `known_date = max(idx, j)`. Before then, the row stays an unexplained jump (`usable_return_asof = False`). |
| 17 | `move_class_asof ∈ {0, 1, 4, 5, EXTREME_UNCONFIRMED}`. The final class 2/3 gets `known_date` = date of the next traded row. `ret_log` at later rows is already decided at those rows (PIT); a test enforces this. |
| 19–20 | Replace with the trailing/expanding fingerprint already used by `hosemeta.exchange.expanding_null` + `trailing_flag_reset` (moved into `hoseqa/universe.py` and imported by `hosemeta`, so there is no duplication). New code `U01_NONHOSE_TRAILING`. The calendar-year `f_nonhose_year` becomes retrospective only. |
| 21, 22, 23 | Moved to `retrospective_descriptive` outputs, with known dates. Never consumed by eligibility or features. |
| 24 | `qa_severity_asof` / `qa_flags_asof` built from as-of components only. |

### 5.4 Dated metadata

| Source | Required metadata and rule |
|---|---|
| Price-limit regimes | Legal source and publication date; used only from `effective_from`. |
| Exchange records | Sidecar `metadata/exchange_records_provenance.csv`: `evidence_published`, `fact_public_date`, `fact_public_basis` (for example "HOSE listing decision dated …"), `verified_by`. **Strict mode** (proposed primary): evidence is used at t only if `evidence_published ≤ t`. **Reconstructed mode** (sensitivity): uses `fact_public_date ≤ t` where it is independently verified. Both are recorded per row (`ev_public_evidence`, `ev_public_fact`, `membership_mode`). |
| VNX reviews | Publication date per review. 2023-10: the PDF URL is dated 2023-10-16; the other dates must be sourced. Strict mode uses publication date, not `eff_start`. |
| Corporate-action events | Per-cutoff `adj_events` with `known_date`, passed explicitly to `build_obs`. |
| Industry | Optional. The PIT path never touches the 2026 snapshot. |

---

## 6. File-by-file implementation plan

Original Phase 3A.1 sources stay byte-for-byte as the archival record (README requirement). Remediated code goes into new modules and scripts. Legacy entry points are made fail-closed where they read unsafe global inputs.

| File | Change |
|---|---|
| `hoseguard/__init__.py` | Strict `check_cutoff`: reject NaT, None, empty and non-ISO input; require an ISO date between 2009-10-28 and 2023-12-29. Data root from `HOSE_DATA_DIR` or CLI; no absolute paths. `open_input(name)`: allow-list via manifest; resolved path must stay inside the data dir (no symlink escape); SHA-256 must match; schema and date-format check (`GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'`); **refuse** any file whose manifest or SQL `max(date) > 2023-12-29`. CSV reads with `format="%Y-%m-%d"`, `errors="raise"`. Explicit `raise` instead of `assert`. Access log with SHA-256, manifest id and git commit. Remove `RAW`. |
| `hoseguard/manifest.py` (new) | Manifest schema (file, sha256, rows, min/max date, schema, vintage/download date, `post2023_rows: 0`, producer) and its validation. |
| `config/qa_config_pit.json` (new) | Calibration schedule, burn-in, per-day α, `W_active`, CafeF-witness switch. No paths. `config/qa_config.json` stays unchanged as the legacy record. |
| `metadata/price_limit_regimes.csv` (new) | Schema now; values only from cited sources (missing input M5). |
| `metadata/exchange_records_provenance.csv` (new) | Sidecar (missing input M6). The reviewed CSV stays unchanged. `.gitignore` gets narrow exceptions for both new CSVs. |
| `hosemeta/vnx.py` | Add a `published` field per review; `load_all(strict=True)`. |
| `hoseqa/calibration.py` (new) | Snapshot schedule, `fit(rows_before)`, `params_at(date)`, invariant checks, burn-in. |
| `hoseqa/calendar_qa.py` | PIT `in_span_asof`, expanding fallback, per-day α. The legacy function stays as `build_calendar_legacy`. |
| `hoseqa/rows.py` | `batch_days_pit`. `sequential_price_pass` accepts per-row limits and emits as-of/final/known_date. |
| `hoseqa/bands.py` | `limits_from_regimes(dates, exchange)`, analytic tick bound, expanding `band_tolerance`. Discovery kept as a diagnostic with a `before=` argument. |
| `hoseqa/adjustment.py` | Reference-primary CA detection, as-of/final steps, forward factor, redating with known_date. CafeF witness behind a flag. |
| `hoseqa/universe.py` | Trailing/expanding fingerprint (moved from `hosemeta.exchange`). Retrospective transfer inference labelled as such. |
| `hoseqa/io.py` | `load_prices(handle)` takes only a guarded handle; checks the cutoff after load. |
| `hoseqa/pit_pipeline.py` (new) | `run_pit(handle, cutoff, out_dir, cfg)`. Outputs: `clean_daily` with as-of/final columns, `qa_params`, `adj_events` (with known_date), `column_manifest.json`, summary. |
| `hoseqa/pipeline.py` | Unchanged logic. `run()` refuses inputs not approved by the guard and is labelled legacy/non-PIT. |
| `hosefeat/obs.py` | `build_obs(..., *, adj_events: pd.DataFrame)` is required (no default path; raises if missing). Lookback flags count events with `known_date ≤ t`. Forward flags are tagged outcome-layer. |
| `hoseevents/panel.py` | `load_frame` and `_events` require explicit guarded paths. The global defaults raise. |
| `scripts/phase3a1r_qa.py` (new) | Per-cutoff PIT QA through the guard. |
| `scripts/phase3a1r_build.py` (new) | Copy of the build with: explicit per-cutoff `adj_events`; strict/reconstructed membership modes with `ev_public ≤ date` enforced in strict mode; bands from the regime table; ES inputs via the manifest; industry optional, `none` by default with no file access. |
| `scripts/phase3a1r_truncation.py` (new) | Compares every stage, **including `ca_*` columns, QA params and as-of/final classes**. Retrospective columns may differ only where `known_date > c`. The prediction stage runs behind an `--with-predictions` flag (decision D6). |
| `requirements.txt` | Add `numba`; pin the versions validated in the new environment; record the legacy environment as unknown. |
| `tests/synthetic_market.py` (new) | Clearly labelled synthetic generator. Uses a **pre-2024 synthetic calendar only**; guard tests monkeypatch the research cutoff, so no 2024-dated value is ever created. Includes injected CAs, band-regime change, missing days, batch OHLC errors, spikes and level breaks, suspensions and HNX-band periods. |
| `tests/test_guard_failclosed.py` (new) | NaT/None/""/nan/non-ISO cutoffs rejected; non-ISO dates in SQLite refused before any row is returned; file with rows after the (patched) cutoff refused, with nothing written; SHA/manifest mismatch refused; path outside the data dir or a symlink escape refused; no `assert`-only guarantees. |
| `tests/test_pit_calibration.py` (new) | For every snapshot, `fit_end < valid_from`; burn-in rows are flagged. |
| `tests/test_pit_qa_prefix.py` (new) | Prefix invariance + future-perturbation invariance for every as-of QA column at several synthetic cutoffs. |
| `tests/test_adj_events_explicit.py` (new) | `build_obs` raises without events; never opens `outputs/adj_events.csv` (file-access spy); lookback uses `known_date ≤ t`. |
| `tests/test_factor_forward.py` (new) | Returns from the forward factor equal those from the backward factor on synthetic CA data. |
| `tests/test_membership_provenance.py` (new) | Strict mode: every in-universe row has `ev_public ≤ date`. Records published later are excluded. The industry file is never opened. |
| `tests/test_static_io.py` (new) | AST scan: no `read_csv/read_pickle/read_parquet/sqlite3.connect` on input data outside `hoseguard`; no absolute `/home/` paths; no default `outputs/` inputs in library modules. |
| `tests/test_e2e_synthetic_truncation.py` (new) | Synthetic QA → membership → features → obs (no models), prefix- and perturbation-invariant. |
| `tests/test_phase3a1.py` | Unchanged (archival). New data-dependent tests are marked `requires_data` and skip with an explicit reason when `HOSE_DATA_DIR` is unset. |
| `docs/DATA_DEPENDENCY_MANIFEST.md`, `CHANGELOG.md`, `docs/LIMITATIONS.md` (new) | Required by `CLAUDE.md`. |
| `config/research_ledger.json` | **Append** an entry for this remediation; never rewrite. |

Proposed delivery: small PRs into the session branch, each one reviewable on its own.
1. Guard + manifest + static-IO tests + requirements.
2. Calibration + calendar + batch days.
3. Regime limits + tolerances + as-of sequential pass.
4. Adjustment rework + explicit `adj_events` in obs.
5. Fingerprint + `run_pit` + column manifest + synthetic end-to-end truncation.
6. Build-script remediation (membership provenance, industry optional).
7. *(Needs data)* Real-data truncation re-run and report.

---

## 7. Tests: what can run now and what needs inputs

| Category | Tests | Needs |
|---|---|---|
| Runnable now (executed this session) | `test_handoff_smoke.py` ×2, `test_phase3a1.py::test_guard_refuses_holdout_cutoff` | nothing |
| Runnable after implementation, no market data | all new synthetic tests in §6 (guard, calibration, prefix/perturbation, explicit events, forward factor, provenance, static IO, synthetic end-to-end) | nothing; synthetic fixtures only |
| Needs the pre-2024 CafeF DB (M1–M2) | real prefix invariance of QA at the cutoffs; QA parameter snapshot report; before/after QA change counts (descriptive) | M1, M2, decision D1 |
| Also needs ES + metadata (M3–M7) | membership/eligibility/feature/obs truncation; strict vs reconstructed membership comparison; access-log test | M1–M7 |
| Also needs approval D6 | prediction-stage truncation comparison (refit of frozen LR/HGB; no new search) | M1–M7 + D6 |
| Cannot be reproduced | the 37 missing Phase 3A.1 tests; the original 44/44 result; legacy outputs (built on the full file, environment unknown) | original archives and environment |

### Minimum safe pre-2024 dataset for full reproduction (exact list)

| ID | Input | Requirements |
|---|---|---|
| **M1** | `cafef_hose_raw_pre2024.sqlite` | Table `prices` with exactly `symbol, date, close, adjusted_close*, change_text, volume_match, value_match, volume_deal, value_deal, open, high, low, source_file`, plus table `source_files`. ISO text dates. `max(date) ≤ 2023-12-29`. **Produced by the data owner outside this environment** from the original file. *Under D1 (recommended), `adjusted_close` is set to NULL or dropped, because its values encode 2024–2026 corporate actions.* |
| **M2** | `data_manifest.json` | Per file: SHA-256, row count, per-year row counts, distinct symbols/dates, min/max date, `post2023_rows = 0`, source and download (vintage) date, producer, and the trimming command used. |
| **M3** | `EasyStock_ToanTT_DEN_2023.csv` trimmed to ≤ 2023-12-29 | Columns `Ticker, Date, Close, Volume` (+ any others that are kept), ISO dates, **adjustment vintage / download date stated**. ES close is an adjusted series, so the same vintage issue applies and must be documented or resolved. |
| **M4** | `HOSE_11_missing_symbols_2009_2023_RAW.csv` | Same requirements as M3. Needed for HVG/KSH. |
| **M5** | Price-limit regime table | HOSE/HNX/UPCoM bands with legal references and publication dates (2009–2023). I will not invent values; sourcing needs approval or user-supplied references. |
| **M6** | Exchange-record provenance | `fact_public_date` and basis per row of `exchange_records_verified.csv`, especially the 11 `end_only` 2021 records and the 12 open-start records. |
| **M7** | VNX review publication dates | For 2016-10, 2018-01 and 2022-04 (2023-10 is evidenced as 2023-10-16), plus a confirmed 2022-04 effective start. |

Not needed and must not be supplied:
- the full 2009–2026 raw file;
- any file with rows ≥ 2024-01-01;
- legacy `outputs/` (`_qa_frame.pkl`, `adj_events.csv`, Phase 2/3 parquets, which contain holdout rows);
- the 2026 VCI industry snapshot.

Optional: the original package versions, for legacy reproduction only.

---

## 8. Acceptance criteria

1. **Guard (AC1):**
   - All fail-closed tests pass.
   - The static scan finds no unguarded input read.
   - Every access-log line has a SHA-256 that matches the manifest, and `max_date ≤ cutoff ≤ 2023-12-29`.
2. **Synthetic PIT (AC2):** prefix and future-perturbation invariance hold, with exact equality for every `asof` column across QA, membership, features, obs and eligibility, at ≥ 5 cutoffs including burn-in and the band-regime change.
3. **Dating (AC3):**
   - `fit_end < valid_from` for every snapshot.
   - In strict mode, every evidence item used at t has a public date ≤ t.
   - Every `final` column consumed at t has `known_date ≤ t`.
4. **Explicit inputs (AC4):** no library module reads a global `outputs/` path, and `build_obs` raises without per-cutoff events.
5. **Real data (AC5, after M1–M7):** at cutoffs 2017-06-30, 2019-06-28 and 2021-04-30 (proposed additions: 2013-06-28 and 2023-06-30):
   - raw rows unmatched = 0;
   - as-of QA differences = 0;
   - QA parameter snapshots ≤ c identical;
   - membership differences = 0;
   - eligibility full-only = truncated-only = 0;
   - feature and `ca_*` differences = 0;
   - retrospective columns differ only where `known_date > c`.

   The predictions stage is reported only under D6. The target there is identical scores up to declared numerical tolerance. Any non-zero difference is reported as a failure with its cause, never as a pass.
6. **Reporting (AC6):** descriptive before/after counts versus legacy QA, with no performance claims and no change to closed results.
7. **Documentation (AC7):** the changelog, limitations and data manifest are updated, and the ledger entry is appended.

---

## 9. Anticipated limitations

- **Vintage.** Dropping CafeF `adjusted_close` makes CA reconstruction rely on `change_text`. Events with a missing or uninformative reference price, or that occur after suspensions, become unverifiable, which means more unusable returns. ES adjusted closes have the same unresolved vintage issue.
- **Burn-in.** The earliest period (from 2009-10-28) lacks calibration history. Some rows will be flagged or conservatively unusable.
- **Unremovable knowledge.** Config constants (item 10), the BENCH6 winners, the reuse of 2019–2023 and the earlier reading of the holdout file cannot be undone by code. They are documented, not fixed.
- **Prefix invariance is necessary, not sufficient.** It does not establish that raw fields are free of later information.
- **One-row look-ahead resolution.** It is replaced by a conservative as-of status, which slightly reduces usable rows at t.
- **Membership.**
  - Tier C is about 70% of rows.
  - HNX/UPCoM coverage and pre-2014 HNX are missing.
  - Strict mode will remove some documented rows (for example the 2021 `end_only` spells before 2021-09-04), changing coverage.
  - Fact-availability dates need human verification.
- **Regulatory table.** Its quality depends on sourcing (M5).
- **Synthetic tests** verify code properties, not historical validity.
- **Environment.**
  - The legacy package versions are unknown, so pandas 3 may alter legacy behaviour.
  - The legacy outputs cannot be reproduced here.
  - 37 of the 44 reported tests are absent.

## 10. Decisions requested before implementation

| ID | Decision | Recommendation |
|---|---|---|
| D1 | CafeF `adjusted_close` (2026 vintage) | Exclude from the primary QA (NULL in M1). Optionally run a separately labelled sensitivity arm, only if you authorise providing that column. |
| D2 | Calibration schedule | Annual expanding snapshots, with the burn-in rule in §5.2; trailing 5-year as a sensitivity. |
| D3 | Price limits | Dated regulatory table (M5); estimation only as a diagnostic. |
| D4 | Multiplicity | Constant per-day α = α/250. |
| D5 | Primary membership mode | Strict (`evidence_published ≤ t`); reconstructed as a sensitivity. |
| D6 | Prediction stage of the truncation re-run | Approve a refit of the frozen specifications for integrity comparison only (no search, no new hypothesis, no holdout), or defer it. |
| D7 | Code organisation | New `phase3a1r_*` scripts and `pit_pipeline`; Phase 3A.1 originals kept byte-for-byte. |
