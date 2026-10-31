# Point-in-time QA calibration, calendar and batch-error detection (PR 2)

Status: implemented and tested on **synthetic data only**.

- The PIT functions are not yet wired into a QA pipeline. Assembling `run_pit` is planned for PR 5.
- No real input has been processed.
- **End-to-end PIT validity is not claimed.**
- The statistical settings listed in §6 are open decisions. The values used in the tests are test settings, not approved research parameters.

## 1. Modules

All three modules are new. The legacy modules `hoseqa/calendar_qa.py`, `hoseqa/rows.py` and `hoseqa/pipeline.py` (and the other `hoseqa` modules) are unchanged, byte for byte; a test checks their SHA-256.

| Module | Content |
|---|---|
| `hoseqa/pit_calibration.py` | Dated annual calibration snapshots: schema, invariants, append-only merge. |
| `hoseqa/pit_multiple_testing.py` | Explicit multiple-testing threshold policies. There is no default. |
| `hoseqa/pit_calendar.py` | `pit_calendar` (coverage and source-missing test), `attach_gaps_pit`, `ohlc_error_flags`, `pit_batch_days`, `batch_flag_by_date`. |

The new modules perform no file I/O and take DataFrames as input. A static AST test enforces the following:
- no `open`, `read_*`, `to_*` or `sqlite3`/`pickle` calls;
- no import of the legacy full-sample modules (`hoseqa.io`, `pipeline`, `calendar_qa`, `rows`, `bands`, `adjustment`, `universe`) or of `hosemeta`, `hosefeat` or `hoseevents`;
- no reference to `adjusted_close`.

## 2. Calibration snapshot schema (`pit_qa_calibration_v1`)

There is one snapshot per parameter and calendar year Y. A row dated t uses the snapshot of year(t).

| Column | Type | Meaning |
|---|---|---|
| `snapshot_id` | str | `"<param>|<valid_from>|<config_key>"` |
| `schema_version` | str | `pit_qa_calibration_v1` |
| `param` | str | e.g. `batch_error_rate:f_high_lt_low` |
| `method` | str | e.g. `rate:jeffreys` |
| `status` | str | `ok` or `insufficient_history` |
| `value` | float | The estimate. It is NaN **exactly** when `status != ok`. |
| `valid_from` | datetime | Y-01-01, a calendar date known in advance. |
| `valid_until` | datetime | (Y+1)-01-01, exclusive. |
| `fit_start`, `fit_end` | datetime | First and last observed session in the fit window. NaT if the window is empty. |
| `n_sessions` | int | Sessions in the fit window. |
| `n_obs` | float | Trials in the fit window (for example, traded rows). |
| `n_events` | float | Events in the fit window (for example, rows failing the check). |
| `min_sessions`, `min_obs` | int | Burn-in thresholds used. |
| `max_history_years` | int or None | None means expanding history; k means only the last k calendar years (trailing sensitivity). |
| `config_key` | str | Hash of the `CalibrationConfig`. |

### Invariants

`validate_snapshots` raises `SnapshotInvariantError` if any of these fails, and `lookup` checks them again at use time:
- `fit_end < valid_from` for every snapshot with a non-empty fit window;
- `fit_start <= fit_end`;
- `valid_from < valid_until`;
- unique `snapshot_id`;
- `value` is NaN exactly when `status` is `insufficient_history`;
- each snapshot is used only on dates `valid_from <= t < valid_until`.

### Immutability

A snapshot depends only on rows dated before its `valid_from`, so it is identical at every later cutoff; the prefix and perturbation tests check this. `merge_snapshots(existing, new)` is append-only. If an existing `snapshot_id` reappears with any different column, for example a snapshot recomputed with later observations, it raises `SnapshotConflict`. The modules do not persist snapshots; callers store the merged table.

### Burn-in

A snapshot is `insufficient_history` if the fit window has fewer than `min_sessions` sessions, or fewer than `min_obs` trials, or no trials at all. Its value is NaN and is **never filled** from later data or from a whole-sample statistic. Every decision that depends on it is marked `test_status = insufficient_history`, with a `<NA>` flag. In the synthetic tests the first calendar year is always in burn-in.

### Estimators

`CalibrationConfig.estimator` has no default:
- `mle`: k / n. This is the legacy formula.
- `jeffreys`: (k + 0.5) / (n + 1). It is never exactly 0, so a clean history does not turn one error into p = 0.

## 3. PIT calendar coverage (`pit_calendar`)

Sessions are the distinct observed dates, as in the legacy code. W = `active_window_sessions`.

- **recent(i):** the symbols whose previous observation falls at a session j with i − W ≤ j < i.
- **Delisting metadata** (optional; columns `symbol`, `effective_date`, `public_date`; several records per symbol are allowed). A record becomes known at the first session dated on or after **max(effective_date, public_date)**. From that session on, it ends the coverage of every **earlier** observation of the symbol. Undated metadata is refused.
- **Coverage episodes and re-entry.** Each observation's coverage ends at the first delisting known **strictly after** it.
  - An observation made on or after a known delisting is therefore a **re-entry**. It is counted as present on its own session, and it starts a new coverage episode under the same W-session rule. A later delisting record ends that episode.
  - `n_reentry_after_delisting` counts re-entries per session.
  - A re-entry observed later never changes earlier sessions (tested at every session of minimal examples, and around both boundaries in the panel).
  - **Re-entry resumes source-coverage expectation only. It does not imply exchange membership or eligibility**, which is not inferred here.
- **n_expected_asof** = recent symbols in a live coverage episode, plus the symbols present at i that are not recent (new, returning or re-entered).
- **n_missing_asof** = recent symbols in a live coverage episode that are not present at i.

(Fixed after GPT-6 review of e2ecca1. The first version applied a symbol's earliest known delisting to **all** its observations, so later re-observations never re-entered coverage.)

**Explicit assumption (configurable):** a symbol absent for more than W sessions is no longer expected. A suspension longer than W sessions therefore stops counting as "missing". Without delisting metadata, a delisted symbol counts as missing for W sessions.

**Change from the legacy calculation:** the legacy calendar counted a symbol as "in span" from its first to its **last** record. That uses the symbol's final observation, so whether a symbol absent at t counts as missing depends on whether it trades again later. A targeted test shows the dependence in the legacy function and its absence in the PIT one.

### Source-missing test

- `baseline(i)` is the median of `n_missing_asof` over the previous `baseline_window_sessions` sessions. It is computed only if at least `baseline_min_sessions` such sessions exist; otherwise the session is **not assessed**. There is no full-sample fallback (the legacy code filled with the whole-file median).
- p = P(Poisson(baseline + 0.5) ≥ n_missing). The session is flagged if p < threshold and n_missing > baseline + 0.5 (the legacy formula).
- **Diagnostic outputs** report the raw test outcome, whatever its inferential scope:
  - `diag_flag_source_missing`;
  - `diag_missing_tier`: `MASS` (missing share ≥ `mass_missing_share`), `PARTIAL`, `""` or `NOT_ASSESSED`.
- **Actionable outputs**, the only ones a QA action may use (see §5):
  - `action_source_missing` (nullable boolean);
  - `action_missing_tier`: `MASS`, `PARTIAL`, `""`, `NOT_IN_SCOPE` or `NOT_ASSESSED`.
- There are no unqualified `flag_source_missing` or `missing_tier` columns.

### Gaps (`attach_gaps_pit`)

Gaps use the **actionable** flag only. Each gap is split into:
- `gap_source_missing`: in-family sessions decided as source-missing;
- `gap_unresolved_sessions`: sessions whose `action_source_missing` is `<NA>`. A session is in this state if it was not assessed (burn-in), falls outside the declared family, or is tested under a policy with no family claim.

An outside-family diagnostic flag therefore leaves the gap **unresolved**; it never resolves it as source-missing. This is tested.

The outputs fail closed. There is deliberately **no plain `eff_gap` column**:

| Column | Meaning |
|---|---|
| `gap_status` | `no_gap`; `resolved` (every skipped session has an actionable status); or `unresolved` (at least one does not) |
| `eff_gap_asof` | Nullable Int64. Equals `gap_sessions − gap_source_missing` when resolved; **`<NA>` when unresolved**. |
| `eff_gap_min`, `eff_gap_max` | Bounds: unresolved sessions counted as source-missing (min) or as effective (max) |
| `eff_gap_positive_asof` | Nullable boolean: True if `eff_gap_min > 0`, False if `eff_gap_max == 0`, otherwise `<NA>` |
| `on_source_missing_day` | Nullable boolean (actionable): `<NA>` when the observation's own session has no actionable status |

Consumers that need a confirmed effective gap must call `require_resolved_gaps()`, which raises `UnresolvedGapError`, or handle `<NA>` explicitly. Coercing the nullable columns to plain int or bool raises, which is tested. An unassessed session is never silently counted as a confirmed effective absence, nor as a source-missing one. (Fixed after GPT-6 review: the first version had `eff_gap = gap_sessions − gap_source_missing`, which counted unassessed sessions as effective.)

## 4. PIT batch-OHLC test (`pit_batch_days`)

- **Checks:** `f_high_lt_low`, `f_close_outside_hl`, `f_open_outside_hl` and `f_nonpositive_ohl`. They use raw OHLC only, with the same definitions as legacy `rows.structural_flags`; a test checks the equality.
- For each session and check: k = failing rows among traded rows (`volume_match > 0`), and n = traded rows.
- **p0** is the annual snapshot `batch_error_rate:<check>`. It is fitted on traded rows of sessions before 1 January of the session's year, so **the evaluated session's own errors are never in p0**.
- p = P(Binomial(n, p0) ≥ k). The test is flagged if k > 0 and p < threshold.
- A test is not assessed if its snapshot is in burn-in or if n = 0.

**Changes from the legacy calculation:**
1. p0 is past-only. The legacy code used the whole-file pooled rate.
2. n counts traded rows. The legacy code used all rows of the day as n, while counting errors on traded rows only.

Per test, `diag_flagged` holds the raw outcome (diagnostic only). The actionable value is `action_flagged`, together with `action_scope`.

`batch_flag_by_date` gives one row per session:
- `diag_batch_ohlc_day` (diagnostic): True if any check's raw test flagged, in any scope. `<NA>` if none flagged and some check was not assessed. Otherwise False.
- `action_batch_ohlc_day` (actionable): True if any check is an **in-family** flag. False only if every check is in-family and none is flagged. Otherwise `<NA>`: some check is outside the declared family, under a policy with no family claim, or not assessed.
- `n_flags_outside_declared_family`: a diagnostic count.

There is no unqualified `batch_ohlc_day` column. (This was fixed after the second GPT-6 review. Previously `batch_flag_by_date` and `missing_tier` turned outside-family flags into unqualified action-like summaries.)

## 5. Multiple-testing policies (`pit_multiple_testing`)

**There is no default.** `pit_calendar` and `pit_batch_days` require a policy object and refuse `None` or a bare number (`PolicyRequired`). Decision **D4 (α/250) is not approved** and is not implemented as a default.

Tests are numbered 1, 2, … in time order:
- calendar: one test per assessed session;
- batch: one test per assessed session × check, in a fixed check order.

**Diagnostic vs actionable.** Raw test outcomes appear only under `diag_*` names, as diagnostic signals. Actionable values (`action_*`) are produced by `pit_multiple_testing.actionable()`:
- **True or False** only for assessed tests **inside a declared `FixedFamilyBonferroni` family** (`action_scope = in_declared_family`);
- **`<NA>`** otherwise: `outside_declared_family`, `no_family_claim` (`PerTestAlpha` or `SeenSoFarBonferroni`), or `not_assessed`.

Under a policy with no family claim, nothing is actionable; the diagnostics remain visible. Even in-family actions carry only nominal error-rate meaning, and D4 is open.

Every decision row records `policy`, `test_index`, `threshold`, `within_declared_family`, `flag_scope` and `action_scope`. `flag_scope` takes one of these values:
- `not_assessed`;
- `not_flagged`;
- `flagged_within_declared_family`;
- `flagged_outside_declared_family`;
- `flagged_no_family_claim`.

**All error-rate statements are nominal.** They hold only if each p-value is valid, that is super-uniform under its null hypothesis. That is **not established** for these QA tests:
- the nulls use estimated quantities (snapshot rates under MLE or Jeffreys, and trailing medians);
- they rely on parametric models (Poisson for missing counts, binomial for error counts);
- they ignore cross-sectional and serial dependence, and possible misspecification.

| Policy | Threshold | Error-rate claim (recorded in `describe()`) |
|---|---|---|
| `PerTestAlpha(alpha)` | α | Nominal per-test level only, conditional on valid p-values. **No family-wise error (FWER) control.** |
| `FixedFamilyBonferroni(alpha, family_size)` | α / family_size, with family_size fixed in advance | **Nominal/conditional** Bonferroni: FWER ≤ α over at most family_size pre-specified tests, **only if** every p-value is valid. Tests beyond the family are still evaluated and may be flagged, but they fall outside the declared inferential family (`flagged_outside_declared_family`) and must not be presented as confirmed findings. |
| `SeenSoFarBonferroni(alpha)` | α / k for the k-th test | **No FWER control.** The thresholds sum to about α·ln(n), which exceeds α. It is offered only to compare with the legacy `pit_artefact_days` convention. |

Calendar and batch tests are separate families. The four batch checks on one session are correlated (for example, a high/low swap often also puts close outside [low, high]), so Bonferroni across them is conservative.

## 6. Open statistical decisions (not approved; values used in the tests are in brackets)

| Item | Decision needed | Test value | Notes |
|---|---|---|---|
| D4 | Multiple-testing policy, α, and family size (if Bonferroni) for the calendar and batch families | three policies are tested | α/250 not approved |
| D2a | Burn-in thresholds `min_sessions`, `min_obs` | [250, 1000] | |
| D2b | Expanding vs trailing history (`max_history_years`) | [expanding; trailing 1 year tested as an option] | |
| C1 | Active window W (`active_window_sessions`) | [63] | Audit plan proposal |
| C2 | Baseline window and minimum (`baseline_window_sessions`, `baseline_min_sessions`) | [21, 5] | Legacy values |
| C3 | `mass_missing_share` | [0.5] | Legacy value |
| B1 | Rate estimator `mle` or `jeffreys` | [jeffreys] | |
| B2 | Exclude previously flagged batch days from the p0 fit window? | no | Errors on batch days inflate p0 and reduce power |
| M1 | Source of dated delisting metadata | none yet | Synthetic only |
| U1 | How later stages treat unassessed, out-of-scope and unresolved states | `<NA>`, `NOT_IN_SCOPE` and `gap_status = unresolved` exposed; `require_resolved_gaps()` fails closed | To be decided in PR 3–5 |
| A1 | Whether actionable decisions require `FixedFamilyBonferroni` (current design) or another approved scope rule | `FixedFamilyBonferroni` only | Depends on D4 |
| R1 | Re-entry rule after a known delisting (resumes coverage only; no membership inference) | as described in §3 | Membership is decided in PR 6 |
| V1 | Validity of the p-values (Poisson/binomial nulls with estimated parameters, dependence) | not established | Any FWER statement is nominal/conditional |

## 7. Tests

`tests/test_pit_calendar_calibration.py` uses synthetic data from `tests/synthetic_market.py`.

**Cutoffs.** 17 cutoffs cover:
- calibration burn-in (first sessions; first calendar year);
- year end and year start;
- MASS and PARTIAL source-missing days;
- suspensions: Q03 is shorter than W; Q07 and Q12 are longer than W, and Q12 spans a cutoff placed after its first W sessions;
- batch-error episodes;
- a delisting that is effective, and one effective but not yet public;
- a delisting followed by a later re-entry and a new absence (Q24: three cutoffs, one at each boundary);
- a late cutoff.

**What is checked:**
- **Prefix invariance:** outputs computed on rows up to cutoff c equal the full-run outputs restricted to dates up to c. This covers the calendar, gaps, batch table and snapshots in force, for all 3 policies.
- **Future-perturbation invariance:** after the cutoff, rows and whole sessions are dropped, OHLC errors are injected, prices and volumes changed, symbols removed and a new symbol added. Outputs up to the cutoff are unchanged.
- **Dating:** every snapshot has `fit_end < valid_from`, and every use has `valid_from ≤ date`.
- **Burn-in:** it is explicit and never filled. A setting that is too strict leaves everything unassessed.
- **Snapshot integrity:** append-only merge, conflict on tampering or recomputation, and validation errors.
- **Policies:** a policy is required, and thresholds and claims are correct.
- **Scope-aware summaries:** with a Bonferroni family exhausted before every injected episode, outside-family hits remain diagnostic. They are never returned as actionable QA flags, tiers or gap resolutions.
- **Coverage:** the active-window and delisting-metadata semantics.
- **Sanity:** the injected episodes are detected.
- **Static and legacy checks:** the static AST checks above, and unchanged SHA-256 of the legacy sources.
- **Sensitivity:**
  - random future perturbations change the legacy full-sample outputs at some cutoffs;
  - targeted tests show the legacy last-observation and pooled-rate dependence, and its absence in the PIT functions.

**Mutation check** (run manually; not part of the suite). Injecting each of the following into a copy of the new modules makes the invariance or targeted tests fail:
- fitting on all data;
- fitting including the current year;
- a whole-sample fallback median;
- a Bonferroni denominator equal to the file length;
- a last-observation "span";
- a centred baseline.

## 8. Limitations

- These functions are not yet consumed by any pipeline, and later QA stages still use legacy logic. Corporate-action reconstruction, price limits, membership and fingerprints are unchanged (PR 3–6).
- The calendar is the set of observed dates. A session on which the source has no rows at all cannot be detected.
- The active-window assumption (C1) trades sensitivity to long suspensions against false "missing" counts. No dated suspension or delisting metadata exists yet.
- Prefix and perturbation invariance are necessary, not sufficient, for PIT validity. They cannot detect information embedded in raw fields (for example the vintage of `adjusted_close`, which these modules do not use) or in human choices.
- The synthetic data cannot establish detection power or false-positive rates on real data.
