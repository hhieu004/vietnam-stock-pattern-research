# Changelog

All research findings, closed hypotheses (P2B, H2C-1, Phase 3B v1) and their results are unchanged. Original Phase 3A.1 sources are preserved in git history (commit `68e74e3`).

## PR 4 — point-in-time corporate actions, forward adjustment and causal returns (2026-10-31)

Scope approved by the user after PR 3 was merged (`aa54e12`). This PR uses synthetic data only (2015–2016 dates). It does not touch:
- market data, historical databases or the holdout;
- CafeF `adjusted_close` (including as a calibration target);
- D4/A1 or PR 3 policies (E1/E2/P1 remain open);
- models, Phase 3B or closed hypotheses;
- any legacy algorithm (SHA-256 tests).

It is not wired into any pipeline. Full description: `docs/CORPORATE_ACTIONS_PIT.md`.

### Added
- **`hoseqa/pit_corporate_actions.py`**: pure, explicitly parameterised functions with no I/O and no global inputs.
  - Reference-price witness: `g = log(R_t / B_t)`, with an explicit `ref_basis` per row and an explicit session calendar.
  - Nine as-of states and five categories: ordinary move, confirmed corporate action, discontinuity of unknown cause, unreliable reference, insufficient information. Structured reason codes.
  - Dated evidence schema with `published_date` as the known date, evidence ranks and a required `min_evidence`. Duplicates are merged; contradictions fail closed.
  - Separate per-row components: price continuity (`log_k`), split-adjusted (share count only) and cash-inclusive total return. Traded-to-traded span returns, no double counting.
  - Forward-cumulative continuity levels with per-symbol segments.
  - `classify_asof` (decision-time series or cutoff vintage), `build_pit_series`, a per-cutoff bitemporal `event_table_asof` (interface for the integration PR) and a retrospective `final_classification` (`final_*`, `final_known_date`), which is rejected by every as-of entry point.
  - Rejection of CafeF `adjusted_close` and derived columns (`CafefAdjustmentRejected`).
  - Required parameters, with no defaults: `ref_tolerance_abs`, `price_unit_vnd`, `min_evidence`, `unexplained_gap_policy`.
- **`tests/synthetic_corporate_actions.py`**: synthetic reference/close generator with injected cash, stock, bonus, split, reverse-split, rights and mixed events; no-trade days, gaps, venue transfer and a genuine jump; plus synthetic evidence and a future-perturbation helper.
- **`tests/test_pit_corporate_actions.py`** (89 tests) covers:
  - cash dividend reference reset vs cash-inclusive return;
  - splits, reverse splits, stock dividends and bonus issues;
  - rights and mixed events, where total return stays UNKNOWN;
  - zero-volume ex-dates; missing sessions, suspensions and resumptions; stale bases;
  - large genuine jumps; erroneous, missing, negative and uninformative references;
  - evidence mismatch and evidence without a discontinuity;
  - first observation, venue transfer, delisting/relisting and first trading day;
  - average-price convention;
  - duplicate, contradictory, late, weak and undated evidence, plus evidence validation;
  - closely spaced events and multiple events on one date;
  - composition and round trip; forward-only levels;
  - prefix invariance (10 cutoffs × 2 policies);
  - future OHLCV and metadata perturbation (9 cutoffs × 2 policies);
  - later verification cannot change decision-time outputs;
  - no silent fills; final view never feeding as-of outputs; CafeF rejection;
  - static checks (no I/O, no legacy imports, no `adjusted_close` access); required parameters;
  - event-table schema;
  - SHA-256 pins for `hoseqa/adjustment.py`, `pipeline.py`, `io.py`, `rows.py`, `hosefeat/obs.py`, `hoseevents/panel.py`, and the PR 2/3 modules.
- **`docs/CORPORATE_ACTIONS_PIT.md`**: mathematics, schema, reconstructability table, open decisions C1–C7 and limitations.
- **`config/research_ledger.json`**: entry `P3A.1-R4`.

### Bug found while building
Segment IDs for levels were numbered across all symbols, so a later row of one symbol changed another symbol's segment ID. The prefix-invariance test caught this. Segments are now numbered within the symbol.

### Mutation check (manual, scratch copy with the full source tree)
Every mutant was caught. Counts are failing tests out of 89:

| Mutant | Failing tests |
|---|---|
| M1 future-fitted factor (uses the next close) | 21 |
| M2 backward accumulation | 34 |
| M3 post-event median (legacy-style robust step) | 23 |
| M4 evidence backdated (visibility by ex-date instead of publication date) | 23 |
| M5 unknown factor silently filled with 0 | 3 |
| M6 every discontinuity treated as a corporate action | 6 |
| M7 `adjusted_close` rejection disabled | 1 |
| M8 factor double-counted on the next row | 3 |
| M9 close used instead of the reference | 7 |
| M10 session contiguity ignored | 3 |

M1–M3 are caught by the prefix-invariance and future-perturbation tests, among others. M4 is caught by the late-evidence, later-verification and future-metadata tests.

### Tests run
`HOSE_DATA_DIR="" python -m pytest -q -rs -p no:cacheprovider tests/` → **466 passed, 4 skipped** (377 earlier + 89 new). Environment: Python 3.13.18, pandas 3.1.0, numpy 2.5.4, scipy 1.18.1.

### PR 4 review corrections, round 1 (GPT-6 review of c666209)
All three findings were reproduced on synthetic data before the fix.

**1. A non-session ex-date was promoted on a later session (blocking).**
- Old behaviour: `_map_evidence` attached evidence to the first row on or after `ex_date`. The GPT-6 Friday/Saturday/Monday case (Friday C = 100; Monday R = C = 50; a 2:1 split with ex-date Saturday) returned `CONFIRMED` on Monday with `log_k = log(1/2)`.
- Fix: a document now attaches **only** to the row whose date equals `ex_date`. Otherwise it stays pending in the event table (`EVIDENCE_EX_DATE_NOT_OBSERVED`, factor UNKNOWN) with reason `EX_DATE_NOT_A_MARKET_SESSION`, `NO_SYMBOL_ROW_ON_EX_DATE` or `EX_DATE_AFTER_CUTOFF`. It is never redated.
- Tests:
  - Saturday and weekday-holiday ex-dates, under both policies and both reference cases (reference == close, informative reference); the final view; the event table;
  - a missing symbol row on a market session;
  - an ex-date correction published later, which revises Monday only from the correction's publication date;
  - advance notice with the ex-date after the cutoff.

**2. A supplied `evidence_rank` bypassed evidence validation (blocking).**
- Old behaviour: any frame with an `evidence_rank` column was trusted. `UNVERIFIED` with a forged rank of 3 passed `min_evidence = PRIMARY_VERIFIED` and returned `CONFIRMED`.
- Fix: `validate_ca_evidence` returns an immutable `ValidatedEvidence`, and every entry point re-validates from the raw columns, so ranks and dates are always recomputed. Extra or derived columns raise `CAEvidenceError`, and a tampered `.table` is ignored.
- Tests:
  - a forged rank, plus seven malformed-evidence cases, at all six entry points (`classify_asof`, `build_pit_series`, `event_table_asof`, `classify_cutoff_vintage`, `revision_series_at`, `final_classification`), both as raw frames and as tampered `ValidatedEvidence`;
  - a tampered table is ignored;
  - the object is frozen.

**3. A cutoff vintage could pass as a feature-ready causal series (integration safety).**
- Old behaviour: `build_pit_series(asof=c)` returned revised historical returns in the feature schema.
- Fix: the APIs are separated.
  - `classify_asof` / `build_pit_series` are **decision-time only** and have no `asof` argument. Their output carries `knowledge_time = date` and `feature_safe = True`.
  - `classify_cutoff_vintage` (`feature_safe = False`) and `revision_series_at` (all derived columns prefixed `rev_`) hold the revisions.
  - `reconstruct_series` raises `RevisionNotFeatureSafe` unless every row is `decision_time`, `feature_safe` and has `knowledge_time == date`. `rev_` columns are rejected like `final_` and `retro_`.
- Test: the GPT-6 scenario (event on day 10, evidence published day 20). The feature value for day 10 is UNKNOWN and unaffected by the evidence. The vintage, a relabelled vintage, a shifted `knowledge_time` and a missing `pit_status` are all refused. The revision exists only in `rev_` columns, which cannot be fed back.

**Updated tests:**
- three tests now call `classify_cutoff_vintage` instead of `classify_asof(asof=…)`;
- the gap test now asserts pending, unattached evidence;
- the parameter test now checks that `asof` is not accepted on the feature path.

**Mutation check** (manual, scratch copy with the full source tree; failing tests out of 105). Every mutant was caught.

New mutants:

| Mutant | Failing tests |
|---|---|
| R1 attach to the next observed row (old behaviour) | 7 |
| R2 trust a supplied `evidence_rank` | 1 |
| R2b trust `ValidatedEvidence.table` without re-validation | 8 |
| R3 feature-path guard removed | 1 |
| R3b `knowledge_time` not checked | 1 |
| R3c revision columns not prefixed | 1 |

Original mutants, rerun:

| Mutant | Failing tests |
|---|---|
| M1 | 21 |
| M2 | 34 |
| M3 | 23 |
| M4 | 25 |
| M5 | 6 |
| M6 | 11 |
| M7 | 1 |
| M8 | 3 |
| M9 | 7 |
| M10 | 4 |

**Rerun:** **482 passed, 4 skipped** (377 + 105).

C1–C7 and E1 remain unapproved.

### PR 4 remediation after ASTRA NO-GO (audit of 09ea70a; GPT-6 withdrew its technical GO)

**Reproduced before editing** (synthetic counterexamples run on the unmodified `09ea70a`):
```
F1: state=CONFIRMED_CORPORATE_ACTION reasons=AFTER_GAP|VENUE_TRANSFER|REF_UNINFORMATIVE|REF_UNINFORMATIVE_RESOLVED_BY_EVIDENCE log_k=-0.6931 raw_log_i=nan split_log_i=0.0000 tr_log_i=0.0000
F2: full ret_continuity@S3=0.0372; after deleting split row: ret_raw@S3=-0.6539 ret_continuity@S3=-0.6539 (manufactured)
F3: accepted; output feature_safe=[True] knowledge_time==date: True
F4: table@S15 rows for S10: 0; table@S30 rows with known_date<=S15 for S10: 1 (valid_until=[Timestamp('2015-02-02 00:00:00')])
F5: published (date only) on the ex-date itself -> decision-time state=CONFIRMED_CORPORATE_ACTION
Econ1: R=26.3 matches only B/(1+s)-D=26.273 (not (B-D)/(1+s)=26.364) -> state=CONFIRMED_CORPORATE_ACTION reasons=FORMULA_ORDER_AMBIGUOUS
Econ1b: rights price 25.0 > reference 20.0: TERP=21.667 (> B) -> state=CONFIRMED_CORPORATE_ACTION log_k=0.0816
Econ2: two distinct D=30 (true R=940) but R observed 970 matches ONE D -> state=CONFIRMED_CORPORATE_ACTION ret_total=-0.0200 (one entitlement 980/1000=-2%; two would be 1010/1000=+1%)
Econ3: chained ret_total over 100->90(+10)->99 = +0.1000 labelled 'total shareholder return'; cash-retaining wealth = 109/100-1 = +0.0900
Econ4: ordinary row: tr_identified=True cash=0.0 m=1.0 ret_total=0.0061 (no evidence of absence)
```

**Same counterexamples on the remediated module** (new API):
```
F1: state=UNRELIABLE_REFERENCE reasons=AFTER_GAP|VENUE_TRANSFER|REF_UNINFORMATIVE split_log_i=nan gent_log_i=nan
F2: raised ClassificationIntegrityError: the classified frame lost rows (or was reordered): a row's predecessor differs from the one it was classified 
F3: raised InputProvenanceError: input rows marked feature_safe = False (or unknown) cannot enter the feature path
F4: table@S15 rows for S10: 0; table@S30 rows with known_date<=S15 for S10: 0
F5: date-only published on the ex-date -> decision-time state=REFERENCE_DISCONTINUITY_UNKNOWN_CAUSE
Econ1: state=CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED reasons=COMBINED_EVENT_FORMULA_UNSUPPORTED|POLICY_UNKNOWN
Econ1b: state=CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED reasons=RIGHTS_RULE_UNAVAILABLE|POLICY_UNKNOWN log_k=nan
Econ2: state=CONTRADICTORY_EVIDENCE reasons=AMBIGUOUS_MULTIPLICITY gross=nan
Econ3: index_reinvested_hypothetical=1.1000; cash-retaining account value_ratio=1.0900; labels: single_period_gross_entitlement_ex_date_accrual
Econ4: absence 'unknown': identified=False gross=nan; assumed: basis=assumed_none_within_tolerance verified=False
```

**Corrections.** Full matrix: `docs/CORPORATE_ACTIONS_PIT.md` §12.

*Five PIT / integrity blockers:*
- **F1.** Unreliability flags are evaluated independently. `REF_UNINFORMATIVE` is resolvable only when it is the **sole** flag. Every return component (raw, continuity, split-adjusted, gross entitlement) requires a verified link.
- **F2.** `reconstruct_series(..., sessions=...)` recomputes adjacency from the calendar and verifies each row's classified predecessor (date and close). Interior row loss, reordering or a revised predecessor value raises `ClassificationIntegrityError`. A truncated head gives `PREDECESSOR_NOT_SUPPLIED`.
- **F3.** Upstream `feature_safe`, `pit_status`, `knowledge_time` and `row_available_at` are validated, never overwritten (`InputProvenanceError`). `input_vintage` is required (`verified_per_row` or `caller_asserted_pit`), and outputs carry `input_vintage_basis`. PIT guarantees are stated as conditional on trustworthy input vintages.
- **F4.** Event-table membership is vintage-local. Pending documents are vintages (`EX_DATE_NOT_YET_OBSERVED` → `EX_DATE_NOT_A_MARKET_SESSION` / `NO_SYMBOL_ROW_ON_EX_DATE`, ending at observation or supersession). `valid_until` is capped at the cutoff, so `table(t)` equals the as-of-t projection of any later table, including membership and provenance.
- **F5.** Decision instant = session date + `decision_time_local` (Asia/Ho_Chi_Minh; required, open decision C9). `available_at` must be ISO 8601 with a UTC offset. Date-only documents (and rights rules) are usable from the **next** session.

*Economic contract:*
- **E1.** The cash + stock "match either formula" path is removed. Combined groups, `other` actions and several rights actions are `NOT_IDENTIFIED`. Units are per pre-event share.
- **E2.** Rights reference effects come only from dated, visible, venue-specific rules (`validate_rights_rules`; below / at / above the `witness_base` threshold). **No rule is committed**, so rights fail closed. Rights never identify split-adjusted or gross-entitlement returns.
- **E3.** New schema with `document_id`, `action_id`, `supersedes_document_id`, `available_at` and `available_at_basis`.
  - Multiple documents for one action count once and must agree.
  - Distinct actions are composed.
  - Identical-term actions that are not co-listed in one document are `AMBIGUOUS_MULTIPLICITY`.
  - Supersession is dated, and amendments may move the ex-date.
  - Amendment by below-minimum evidence fails closed.
  - Validation covers uniqueness, per-action identity, per-document consistency, supersession targets and order, and cycles.
- **E4.** `ret_total` / `tr_*` are replaced by `ret_gross_entitlement` (single-period gross entitlement, ex-date accrual), `index_reinvested_hypothetical` (chained) and `entitlement_account()` (hypothetical cash-retaining buy-and-hold). No investor-P&L or "total shareholder return" claim is made.
- **E5.** `entitlement_absence_policy` is required (open decision C8). Ordinary rows report `entitlement_basis = assumed_none_within_tolerance` with `entitlement_verified = False`, or are UNKNOWN. Small undetected dividends are documented.

**Tests.** `tests/test_pit_corporate_actions.py` was rewritten: 151 tests, all earlier coverage adapted to the new API, plus red-to-green tests for every ASTRA counterexample. These include:
- combined-flag tests;
- row-deletion and stale-flag tests;
- same-row revision tests;
- event-table projection invariance on every cutoff pair, under both policies, with and without late documents straddling each cutoff;
- after-close and timezone publication tests;
- action/document identity tests;
- economic identities (index +10% vs account +9%; one vs two entitlements −2% / +1%);
- prefix invariance (10 cutoffs × 2 policies), future OHLCV/metadata perturbation (9 × 2) and timestamp perturbation.

`tests/synthetic_corporate_actions.py` was updated for the new evidence schema.

**Mutation check** (35 mutants on isolated scratch copies with the full source tree; failing tests out of 151):
| Mutant | Failing tests (of 151) |
|---|---|
| F1 flags OR-aggregated before excluding REF_UNINFORMATIVE (09ea70a behaviour) | 4 |
| F1 split / gross entitlement computed without link | 1 |
| F2 classified-predecessor check removed | 1 |
| F2 adjacency not recomputed (stale contiguous trusted) | 2 |
| F2 predecessor close not verified | 1 |
| F3 upstream feature_safe / pit_status / knowledge_time ignored | 3 |
| F3 row_available_at after the decision instant accepted | 1 |
| F4 membership if event-like in any vintage (09ea70a behaviour) | 3 |
| F4 pending reasons use the calendar beyond the cutoff | 5 |
| F5 date-only evidence usable on its publication day | 7 |
| F5 decision instant ignored (end of day) | 8 |
| E1 cash+stock alternative formula accepted | 1 |
| E2 rights TERP without a rule | 5 |
| E3 ambiguous multiplicity not checked | 1 |
| E3 supersession ignored | 2 |
| E3 same-type actions collapsed | 2 |
| E4 account reinvests cash (index labelled as account) | 1 |
| E5 absence policy ignored (always assumed) | 2 |
| E5 assumed absence reported as verified | 2 |
| M1 future-fitted factor (next close) | 21 |
| M2 backward accumulation | 34 |
| M3 post-event median | 23 |
| M4 evidence visible from ex-date (backdating) | 39 |
| M5 unknown factor filled with 0 | 2 |
| M6 every discontinuity treated as a corporate action | 16 |
| M7 adjusted_close rejection disabled | 1 |
| M8 factor double-counted on the next row | 4 |
| M9 close used instead of the reference | 13 |
| M10 session contiguity ignored at classification | 4 |
| R1 evidence attached to the next observed row | 6 |
| R2 supplied evidence_rank trusted | 1 |
| R2b ValidatedEvidence.table trusted without re-validation | 8 |
| R3 feature-path guard removed | 1 |
| R3b knowledge_time not checked | 1 |
| R3c revision columns not prefixed | 1 |

**All 35 mutants were caught.** Caught by exactly one targeted test (12): F1b, F2a, F2c, F3b, E1, E3a, E4, M7, R2, R3, R3b, R3c. These have no redundant second detector. The F4a projection test was strengthened during this round, from 1 to 3 detecting tests, by adding documents that straddle each cutoff.

**Rerun:** **528 passed, 4 skipped** (377 earlier + 151). The 4 skipped tests are the archival Phase 3A.1 tests that need excluded artefacts.

C1–C9, E1 and the rights rules remain unapproved.

### PR 4 remediation, follow-up (GPT-6 preliminary review of 325b336)

**Finding: same-day, after-decision `knowledge_time` accepted.**
- `_validate_provenance` compared `knowledge_time` with the row date after `.normalize()`. A same-date timestamp after the decision instant (`2015-01-05 18:00` with `decision_time_local = 15:00`) was therefore accepted, truncated and relabelled feature-safe.
- This was reproduced under both `caller_asserted_pit` and `verified_per_row` before the fix.

**Fix (schema made explicit).** An input `knowledge_time` is a **date-only session label**: `YYYY-MM-DD` or a naive midnight timestamp, equal to the row date.
- A time of day (18:00, and also 14:00, before the decision instant) is **rejected, never truncated**.
- So is any timezone-aware value, including a tz-aware midnight.
- So is an unparseable value.
- Availability instants belong in `row_available_at`, which is compared with the decision instant.
- Documented in `docs/CORPORATE_ACTIONS_PIT.md` §1.

**Test.** `test_gpt6_same_day_knowledge_time_is_a_date_label_not_truncated` has 9 label cases × 2 input-vintage modes, at `classify_asof` and `build_pit_series`. It asserts the specific rejection reason.

**Mutation campaign rerun on the final code:** 37 mutants (the earlier 35 plus F3c, the 325b336 truncate-and-compare behaviour, and F3d, the timezone check removed).
| Mutant | Failing tests (of 167) |
|---|---|
| F1a flags OR-aggregated before excluding REF_UNINFORMATIVE (09ea70a) | 4 |
| F1b split / gross entitlement computed without link | 1 |
| F2a classified-predecessor check removed | 1 |
| F2b adjacency not recomputed (stale contiguous trusted) | 2 |
| F2c predecessor close not verified | 1 |
| F3a upstream feature_safe / pit_status / knowledge_time ignored | 15 |
| F3b row_available_at after the decision instant accepted | 1 |
| F3c knowledge_time truncated to the date (325b336 behaviour) | 4 |
| F3d timezone-aware knowledge_time check removed | 2 |
| F4a membership if event-like in any vintage (09ea70a) | 3 |
| F4b pending reasons use the calendar beyond the cutoff | 5 |
| F5a date-only evidence usable on its publication day | 7 |
| F5b decision instant ignored (end of day) | 8 |
| E1 cash+stock alternative formula accepted | 1 |
| E2 rights TERP without a rule | 5 |
| E3a ambiguous multiplicity not checked | 1 |
| E3b supersession ignored | 2 |
| E3c same-type actions collapsed | 2 |
| E4 account reinvests cash (index labelled as account) | 1 |
| E5a absence policy ignored (always assumed) | 2 |
| E5b assumed absence reported as verified | 2 |
| M1 future-fitted factor (next close) | 21 |
| M2 backward accumulation | 34 |
| M3 post-event median | 23 |
| M4 evidence visible from ex-date (backdating) | 39 |
| M5 unknown factor filled with 0 | 2 |
| M6 every discontinuity treated as a corporate action | 16 |
| M7 adjusted_close rejection disabled | 1 |
| M8 factor double-counted on the next row | 4 |
| M9 close used instead of the reference | 13 |
| M10 session contiguity ignored at classification | 4 |
| R1 evidence attached to the next observed row | 6 |
| R2 supplied evidence_rank trusted | 1 |
| R2b ValidatedEvidence.table trusted without re-validation | 8 |
| R3 feature-path guard removed | 1 |
| R3b reconstruct knowledge_time not checked | 1 |
| R3c revision columns not prefixed | 1 |

**All 37 mutants were caught.** Caught by exactly one targeted test (12): F1b, F2a, F2c, F3b, E1, E3a, E4, M7, R2, R3, R3b, R3c. These have no redundant second detector.

**Rerun:** **544 passed, 4 skipped** (377 earlier + 167). The 4 skipped tests are the archival Phase 3A.1 tests that need excluded artefacts.

### PR 4 follow-up: rights-rule expiry provenance (GPT-6 review of f78b5d4)

**Finding.** `_rights_outcome` dropped a rule whenever `effective_end < t`, whether or not that end was public at the historical decision. A later archival update that filled the end of an already-public rule therefore changed earlier as-of results. This is the same-row expiry issue fixed for price limits in PR 3.

**Paired-table counterexample.** Synthetic, reproduced on `f78b5d4` before editing:
- rule R1 public 2014-01-02, below-threshold `adjust_terp`;
- rights action at 2015-01-15 with B = 30, r = 0.2, p = 10 and R = 26.7;
- table B adds `effective_end` = 2014-12-31 with no known date.

```
A (no end): state=CONFIRMED_CORPORATE_ACTION reasons= log_k=-0.1165
B (effective_end=2014-12-31, no known date): state=CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED reasons=RIGHTS_RULE_UNAVAILABLE|POLICY_UNKNOWN log_k=nan
```

After the fix:

```
A (no end): state=CONFIRMED_CORPORATE_ACTION reasons= log_k=-0.1165
B (effective_end=2014-12-31, no known date): state=CONFIRMED_CORPORATE_ACTION reasons= log_k=-0.1165
```

**Fix (option a: independently dated expiry).**
- Rights rules gain `end_known_date` and `end_known_basis`.
- As of session k, an end removes a rule only if it was available by k: first session after `end_known_date`.
- An end with no publication proof is retrospective-only: honoured in `final_classification`, never in as-of decisions, never backdated.
- A continuing rule plus a differing visible successor gives `RIGHTS_RULE_CONFLICT`.
- The event table gains revision vintages at end availability.
- Validation: `end_known_date` needs `effective_end` and a basis, and cannot precede `public_date`.
- Parsers now treat true missing values (pandas 3) as blank, and the `fillna` dtype warning is fixed.
- F1–F5 and the economic return contracts are unchanged.

**Tests** (`test_gpt6_rights_rule_*`, 14 new):
- the exact counterexample;
- same-row expiry insertion and removal for an undated end, an end known after the decision, and an end known after the window. Each is checked against full decision-time classify and series frames and against cutoff vintages, under both policies;
- a known end that is applied only from its own availability (cutoff vintages and an event-table revision vintage);
- an undated end that never creates a revision vintage;
- the final view honouring the end;
- an end known before the decision;
- successor conflict;
- 3 validation cases.

**Mutation campaign rerun on the final code:** 42 mutants (the earlier 37 plus RX1–RX5).
| Mutant | Failing tests (of 181) |
|---|---|
| F1a flags OR-aggregated before excluding REF_UNINFORMATIVE (09ea70a) | 4 |
| F1b split / gross entitlement computed without link | 1 |
| F2a classified-predecessor check removed | 1 |
| F2b adjacency not recomputed (stale contiguous trusted) | 2 |
| F2c predecessor close not verified | 1 |
| F3a upstream feature_safe / pit_status / knowledge_time ignored | 15 |
| F3b row_available_at after the decision instant accepted | 1 |
| F3c knowledge_time truncated to the date (325b336 behaviour) | 4 |
| F3d timezone-aware knowledge_time check removed | 2 |
| F4a membership if event-like in any vintage (09ea70a) | 3 |
| F4b pending reasons use the calendar beyond the cutoff | 5 |
| F5a date-only evidence usable on its publication day | 8 |
| F5b decision instant ignored (end of day) | 8 |
| E1 cash+stock alternative formula accepted | 1 |
| E2 rights TERP without a rule | 9 |
| E3a ambiguous multiplicity not checked | 1 |
| E3b supersession ignored | 2 |
| E3c same-type actions collapsed | 2 |
| E4 account reinvests cash (index labelled as account) | 1 |
| E5a absence policy ignored (always assumed) | 2 |
| E5b assumed absence reported as verified | 2 |
| M1 future-fitted factor (next close) | 21 |
| M2 backward accumulation | 34 |
| M3 post-event median | 23 |
| M4 evidence visible from ex-date (backdating) | 39 |
| M5 unknown factor filled with 0 | 2 |
| M6 every discontinuity treated as a corporate action | 16 |
| M7 adjusted_close rejection disabled | 1 |
| M8 factor double-counted on the next row | 4 |
| M9 close used instead of the reference | 13 |
| M10 session contiguity ignored at classification | 4 |
| R1 evidence attached to the next observed row | 6 |
| R2 supplied evidence_rank trusted | 1 |
| R2b ValidatedEvidence.table trusted without re-validation | 8 |
| R3 feature-path guard removed | 1 |
| R3b reconstruct knowledge_time not checked | 1 |
| R3c revision columns not prefixed | 1 |
| RX1 undated rights-rule end honoured as-of (f78b5d4 behaviour) | 10 |
| RX2 known rights-rule end never honoured | 2 |
| RX3 final view ignores rights-rule ends | 1 |
| RX4 event table ignores end availability | 1 |
| RX5 date-only end used on its publication day | 1 |

**All 42 mutants were caught.** Caught by exactly one targeted test (15): F1b, F2a, F2c, F3b, E1, E3a, E4, M7, R2, R3, R3b, R3c, RX3, RX4, RX5. These have no redundant second detector.

**Rerun:** **558 passed, 4 skipped** (377 earlier + 181). The 4 skipped tests are the archival Phase 3A.1 tests that need excluded artefacts.

### PR 4 remediation after ASTRA's SECOND audit (NO-GO on 7e19b9d; GPT-6 concurred)

This was a bounded remediation: four defects, the return-span label and the rights-rule history contract. There was no module rewrite, and F1–F5, E1–E5 and the rights-rule `end_known_date` logic are unchanged.

**Reproduced on 7e19b9d before editing** (synthetic; script output):
```
B1 rows 09:00 + available 18:00: accepted, feature_safe=True
B2 complete account: +4.00%
B2 filtered series[traded]: +108.00%
B2 feature_safe=False input: +4.00%
B3 cycle, 24 permutations: accepted=18 rejected=6
B4 split_ratio=inf: state=CONFIRMED_CORPORATE_ACTION verified=True m=inf
Label span=2: ret_span_sessions=2.0 basis=single_period_gross_entitlement_ex_date_accrual
```

**After the fix:**
```
B1 rows 09:00 + available 18:00: raised InputProvenanceError: rows.date: session labels must be date-only (a time of day was supplied)
B2 complete account: +4.00%
B2 filtered series[traded]: raised ClassificationIntegrityError: entitlement_account: the supplied history is not the complete classified sequence (rows missing, reo
B2 feature_safe=False input: raised RevisionNotFeatureSafe: entitlement_account accepts decision-time, feature-safe rows only
B3 cycle, 24 permutations: accepted=0 rejected=24
B4 split_ratio=inf: raised CAEvidenceError: split_ratio: non-finite values (inf) are not valid economic terms
Label span=2: ret_span_sessions=2.0 basis=chained_links_hypothetical_reinvested_ex_date_close
```

**Fixes:**
- **B1. Session labels.** Row `date` values, the `sessions` calendar, cutoffs and `start_date` must be date-only and timezone-naive. A time of day (even one second), a timezone, a missing or a malformed value is rejected before any decision-clock arithmetic (`_date_labels`).
- **B2. `entitlement_account`.** It now requires a complete decision-time `build_pit_series` output:
  - provenance: `decision_time`, `feature_safe`, and `knowledge_time == date`, else `RevisionNotFeatureSafe`;
  - an unbroken classified predecessor chain (date and close), else `ClassificationIntegrityError`.

  Filtered histories that omit a no-trade ex-date or a cash-dividend row are rejected.
- **B3. Supersession cycles.** Cycle detection uses the complete per-(document, action) edge graph, walking every node, so the result no longer depends on row order. Valid evidence is permutation-invariant.
- **B4. Non-finite terms.** Infinite terms are rejected at validation; NaN in a required term was already rejected. A theoretical reference must be finite and greater than the tolerance, otherwise `IMPLIED_REFERENCE_INVALID` → `NOT_IDENTIFIED`. Entitlements are released or verified only if finite and valid (a defence-in-depth guard).
- **Return-span label.**
  - `gross_entitlement_link_basis` = `single_link_gross_entitlement_ex_date_accrual` (per link).
  - `ret_gross_entitlement_basis` = `single_link_…` for a one-session span, `chained_links_hypothetical_reinvested_ex_date_close` for a multi-session span, and `""` when unidentified.
  - `index_basis` labels the reinvested index.
  - The 100 → 90 (+10) → 99 example still gives index +10% and account +9%.
- **Rights-rule history contract.** `assert_rights_rules_append_only(previous, current)` rejects removed or rewritten rule rows; extensions must be new dated rows. The docs state that a current snapshot does not prove historical availability.

**Tests:** 37 new or updated tests in `tests/test_pit_corporate_actions.py`, which now has 218. Two earlier label assertions were updated to the new labels.

**Rerun:** **595 passed, 4 skipped** (377 earlier + 218). The 4 skipped tests are the archival Phase 3A.1 tests that need excluded artefacts.

**Mutation harness**, now committed for reproducibility: `scripts/pr4_mutation/mutants.py` (54 mutant specifications: the 42 earlier ones and 12 new) and `run_mutants.sh`.
| Mutant | Failing tests (of 218) |
|---|---|
| B1a_labels_not_validated_7e19b9d | 21 |
| B1b_time_of_day_allowed | 17 |
| B1c_timezone_allowed | 4 |
| B2a_account_no_completeness_check | 2 |
| B2b_account_no_provenance_check | 1 |
| B3_cycle_check_first_row_only_7e19b9d | 1 |
| B4a_infinite_terms_accepted | 5 |
| B4b_implied_reference_unchecked | 1 |
| B4c_nonfinite_entitlement_released | 1 |
| H1a_rewrite_allowed | 1 |
| H1b_removal_allowed | 1 |
| L1_constant_single_period_label_7e19b9d | 3 |

**All 12 new targeted mutants were caught** on source `7639731` (tests: `tests/test_pit_corporate_actions.py`, 218 tests). Caught by exactly one test (6): B2b, B3, B4b, B4c, H1a, H1b.

**Not rerun at this SHA:** the 42 earlier mutants (F1a–F5b, E1–E5b, M1–M10, R1–R3c, RX1–RX5). All 42 still apply to this source; their last results (42/42 caught) are for 4e856c3/7e19b9d, whose PIT-relevant logic is unchanged except where B1–B4 added guards.

## PR 3 — regulatory price-limit regimes, PIT lookup and safe band diagnostics (2026-10-31)

Scope approved by the user after PR 2 was merged (`76104f5`). This PR uses synthetic OHLCV only, plus public regulatory references. It does not touch:
- market data or the holdout;
- corporate-action reconstruction, membership, models or Phase 3B;
- D4/A1;
- any legacy algorithm (SHA-256 tests).

Full description: `docs/PRICE_LIMIT_REGIMES.md`.

### Added
- `metadata/price_limit_regimes.csv`: 11 dated, evidence-labelled regimes for HOSE, HNX and UPCoM, covering regular sessions, first trading days and resumptions.
- `metadata/tick_size_regimes.csv`: 8 tick-schedule rows.
- Narrow `.gitignore` exceptions for the two CSVs.
- **No row is `PRIMARY_VERIFIED`**: original documents could not be read in this session (§6 of the doc). Rows are `SECONDARY_CONTEMPORANEOUS`, `SECONDARY_RETROSPECTIVE` or `UNVERIFIED`, with undated rows only allowed as `UNVERIFIED`.
- `hoseqa/pit_price_limits.py`: schema and evidence validation (`RegimeTable`) and strict as-of lookups. A rule is used only if all of these hold:
  - it is effective;
  - its evidence is at least the required `min_evidence` (no default);
  - it was public by `asof`; rows published later are invisible;
  - it is confirmed for the date.

  Otherwise the lookup returns an explicit UNKNOWN, UNVERIFIED or CONFLICT state. The module also provides:
  - a cross-venue plausible maximum, kept separate from venue limits;
  - an unknown-venue state that never defaults to HOSE;
  - tick lookup;
  - an analytic one-tick tolerance, used only when the tick is OK;
  - a fail-closed `band_check`;
  - conflict and coverage reports.
- `hosemeta/price_limits.py`: loader for the committed tables.
- `hoseqa/retro_band_diagnostics.py`: the legacy band discovery and change point, unchanged, labelled `retrospective_descriptive`; the lookups refuse its output.
- `tests/test_pit_price_limits.py`: 56 synthetic tests at 98895c9 (71 after the first review corrections, 94 after the second). They cover:
  - boundary sessions around 2008-08-18 and 2013-01-15;
  - publication dates before and after effective dates;
  - missing public dates;
  - backdating rejected;
  - conflicts, gaps, unknown venues, special and unknown sessions;
  - the cross-venue maximum;
  - tick brackets;
  - band checks;
  - prefix invariance and future perturbation, for both OHLCV and regime tables (6 cutoffs);
  - static no-legacy/no-I/O checks;
  - the retrospective label;
  - SHA-256 of the legacy and PR 2 modules.
- `docs/PRICE_LIMIT_REGIMES.md`: evidence table, coverage report, January 2013 analysis, access limits and open decisions E1, E2, P1, T1, S1, U1.
- `config/research_ledger.json`: entry `P3A.1-R3` appended.

### Findings
- **January 2013.** Contemporaneous secondary sources (SHS 2013-01-11, KIS, Tiền Phong, CTS 2013-01-10, CafeF) put the HOSE ±5%→±7% and HNX ±7%→±10% change at the **2013-01-15** session. The legacy 2013-01-16 was a full-sample fitted change point, not a regulatory date. Why the fit was one session late is not determined: a synthetic illustration did not reproduce it, and real data is needed.
- **Coverage at `SECONDARY_CONTEMPORANEOUS`:**
  - HOSE regular sessions are OK from 2009-10-28 to 2021-07-05, then unverified continuation.
  - HNX is OK until 2013-01-15, then unverified continuation, because no dated later confirmation was found.
  - Special sessions and pre-2016 ticks are unknown.

### Bugs found while building
- `~` applied to a Python bool gave -2 (truthy), so the evidence filter was ineffective. Caught by the first smoke run and fixed.
- A future-published row changed the *reason* state of earlier as-of lookups. Caught by the table-perturbation test; such rows are now invisible.
- My own tick metadata listed an undated row as secondary. Caught by validation and corrected to UNVERIFIED.

### Mutation check (manual)
Six faults were injected into a copy of the lookup module:
- ignore the public date;
- keep a trace of future rows;
- ignore `confirmed_through`;
- default unknown venues to HOSE;
- drop conflict detection;
- ignore evidence levels.

Each one fails between 5 and 12 tests.

### Tests run
```
HOSE_DATA_DIR="" python -m pytest -q -rs -p no:cacheprovider tests/
```
Result: **324 passed, 4 skipped** (268 earlier tests plus 56 new; the 4 skipped are the archival tests that need excluded artefacts).

### PR 3 review corrections (GPT-6 review of 98895c9)

1. **Blocker: later verification was mixed into the as-of state.** `confirmed_through`, which may rest on documents published years later, gated `state=OK`.
   - The column is removed from the rule tables. Verification now lives in `metadata/regime_confirmations.csv`, where every record carries its own `source_published` date.
   - The actionable state uses only what was available at `asof`. That covers rules visible at `asof`, rule ends knowable at `asof` (a successor visible), and, under the required `continuation_policy`, only confirmations published by `asof`.
   - The two policies are `presume_until_superseded` and `require_confirmation_published_by_asof`. Neither is a default; **P1 is open**.
   - The archival view is separated into diagnostic columns: `retro_state`, `retro_limit_pct`, `retro_regime_id`, `retro_confirmed_through` and `retro_differs`.
   - New tests check that adding, extending or removing a 2021 verification of a 2013 rule, or removing every reference confirmation published from 2016 on, leaves earlier actionable results unchanged under both policies, while the retrospective view changes.
2. **Blocker: `band_check` silently assumed `session_type="regular"`.**
   - A missing `session_type` column now raises.
   - Missing, `unknown` or unrecognised values give `UNKNOWN_SESSION_TYPE`.
   - Unverified first-day and resumption sessions give `UNKNOWN_NO_RULE`.
   - None of these can yield `beyond_band_asof` True or False. New tests cover missing, unknown, special and mixed session types.
3. **Evidence.**
   - The 2013 *decisions* (HOSE 01/2013/QĐ-SGDHCM; HNX 18/QĐ-SGDHN, cited by BMSC as 18/2013/QĐ-SGDHN) are now distinguished from the exchange *notices* (39/2013/SGDHCM-TV; 18/TB-SGDHN).
   - HNX notice 654/TB-SGDHN (UPCoM ±15%) is added.
   - The official SSC notices (2015-06-23 and 2015-06-25) and HNX Decision 383/QĐ-SGDHN cited by GPT-6 are recorded as **not inspected**: `ssc.gov.vn` and `bmsc.com.vn` are blocked in this session, and web search did not surface them. **No row was upgraded to PRIMARY_VERIFIED.**
   - HOSE Decision 342/QĐ-SGDHCM (2016-08-22; ±7%) is added as a dated confirmation.
4. **Wording.** The coverage report counts **weekdays, not verified trading sessions**, and states so.

Rule ends are now honoured only when knowable at `asof`. As a result, under `presume_until_superseded` a change published after its effective date keeps the old value as of those dates, with `retro_differs = True`.

**Mutation check (manual).** Each of these faults fails between 4 and 13 tests:
- confirmations ignoring their publication date;
- the old confirmed-through gate;
- rule ends always honoured;
- a default `regular` session;
- unknown sessions treated as regular;
- public dates ignored.

**Rerun:** **339 passed, 4 skipped** (268 + 71).

### PR 3 review corrections, round 2 (GPT-6 re-review of 40a0879)

**Blocker: a future unpublished successor changed an earlier as-of decision.**
- `_resolve` used the presence of a later successor row to decide whether a rule's `effective_end` applied.
- The GPT-6 counterexample was reproduced exactly. Old HOSE rule ±5%, effective 2010-01-04 to 2010-06-30; query date and `asof` 2010-07-15. With the old rule alone the result was `UNKNOWN_NO_RULE`. Adding a ±7% successor effective and published on 2010-08-02 changed it to `OK 5%`.

**Fix:**
- The successor logic is removed, and each row is resolved independently.
- The end of a rule now has its own provenance, `end_known_date` and `end_known_basis`, added to both rule tables. An end published after `asof` is invisible, so the rule continues as known at `asof`. An end whose public date is not established gives `UNKNOWN_EXPIRY_PUBLIC_DATE` (fail closed), unless the explicit `allow_public_at_effective` is set.
- Reference values: the HOSE ±5% and HNX ±7% ends were known on 2013-01-10; the UPCoM ±10% end on 2015-07-01 (upper bound); the HOSE pre-2016 tick ends on 2016-08-25. The coverage report is unchanged.

**New synthetic tests:**
- the exact counterexample for limits and for ticks, under both policies and three end-knowledge cases;
- future rows, including successors, overlaps, and rows effective before and after the cutoff, added to the reference limit table (6 cutoffs) and tick table (8 cutoffs);
- randomised synthetic tables with future rows added or removed;
- rows with an unknown public date;
- `end_known` validation.

**Mutation check:** three faults were tried, each failing between 7 and 13 tests:
- successor-presence dependence;
- an end honoured regardless of when it was known;
- successor visibility taken from the table, which is the 40a0879 logic.

**Rerun:** **362 passed, 4 skipped** (268 + 94).

### PR 3 review corrections, round 3 (GPT-6 re-review of 7430058)

**Remaining issue: retrospective expiry metadata on an existing rule changed an earlier as-of decision.**
- GPT-6's paired-table counterexample was reproduced exactly:
  - TABLE A is an open-ended HOSE ±5% rule, effective and published 2010-01-04. It gives `OK 5%` on 2010-07-15.
  - TABLE B is the same row with `effective_end` = 2010-06-30 and a blank `end_known_date`. It gave `UNKNOWN_EXPIRY_PUBLIC_DATE`.

**Fix:**
- An `effective_end` without an established `end_known_date` is now retrospectively learned expiry metadata. It is honoured only in the `retro_*` view.
- In the actionable view, the rule continues as known at `asof`, subject to `continuation_policy`.
- The state `UNKNOWN_EXPIRY_PUBLIC_DATE` is removed.
- Ends with an `end_known_date` are unchanged: they are honoured only from that date.
- **Documented exceptions:**
  - With the explicit E2 assumption `allow_public_at_effective=True`, the end counts as public from the session after `effective_end`.
  - A continuing rule plus a visible successor with a different value gives `CONFLICT` (fail closed).
- The reference tables and coverage report are unchanged, because every recorded end has an `end_known_date`.
- Residual uncertainty is documented in `docs/PRICE_LIMIT_REGIMES.md` §8.

**New and updated synthetic tests:**
- Exact paired-table insertion/removal of same-row expiry metadata, for limits and ticks, under both continuation policies. Two variants are covered: a blank `end_known_date`, and an `end_known_date` later than every `asof`. Each case compares the full actionable frame (every non-`retro_*` column, including `asof_confirmed_through`) over all 2010 sessions, at the default and fixed `asof`. It also checks that `retro_*` honours the end.
- For `end_known_date` > cutoff (two cutoffs), the full actionable frame is invariant for limits and ticks, under both policies, with and without E2. The end is honoured from `end_known_date`.
- The E2 exception is tested explicitly.
- Unknown-publication end plus a visible successor gives `CONFLICT` (limits and ticks, both policies).
- `syn_tick_rows` now accepts synthetic confirmations.
- Three earlier expectations were updated from `UNKNOWN_EXPIRY_PUBLIC_DATE`:
  - `test_publication_following_effective_date` now expects `OK 5`, then `CONFLICT`;
  - the blank-`end_known` case in the two future-successor counterexample tests now expects `OK`.

**Mutation check (manual, scratch copy):** each fault fails between 5 and 17 of the 28 selected tests:
- an unknown-publication end treated as ended;
- `end_known_date` ignored;
- E2 overriding a known `end_known_date`;
- the round-2 fail-closed behaviour restored (unknown end blocks the action);
- `retro_*` ignoring ends.

**Rerun:** **377 passed, 4 skipped** (268 + 109).

## PR 2 — point-in-time calibration, calendar and batch-error detection (2026-10-31)

Scope approved by the user after PR 1 was merged (`a0b7fa4`). It uses synthetic data only.

This PR does **not** change:
- corporate-action reconstruction, regulatory price limits, membership or industry metadata;
- models, Phase 3B, closed hypotheses, or the holdout;
- any use of CafeF `adjusted_close`.

The new PIT functions are not yet wired into a pipeline, and end-to-end PIT validity is not claimed. The full description is in `docs/PIT_CALIBRATION.md`.

### Added
- `hoseqa/pit_calibration.py`: annual expanding-history calibration snapshots (schema `pit_qa_calibration_v1`).
  - Each snapshot has `fit_start`, `fit_end`, `valid_from`, `valid_until`, `snapshot_id`, session/observation/event counts, and a `status` of `ok` or `insufficient_history`.
  - The invariant `fit_end < valid_from` is enforced by `validate_snapshots` and `lookup`.
  - `merge_snapshots` is append-only and raises `SnapshotConflict` if an earlier snapshot would be overwritten.
  - Burn-in values are NaN and are never filled.
- `hoseqa/pit_multiple_testing.py`: explicit threshold policies `PerTestAlpha`, `FixedFamilyBonferroni` and `SeenSoFarBonferroni`.
  - Each policy has a documented error-rate claim; time-varying α/k is documented as **not** controlling family-wise error.
  - **There is no default.** D4 (α/250) is not approved and not chosen.
- `hoseqa/pit_calendar.py`:
  - `pit_calendar`: PIT coverage with an explicit, configurable active window and optional dated delisting metadata (effective and public). It does not use any symbol's final observation. The source-missing test uses a past-only baseline, with an explicit not-assessed state instead of the full-sample fallback median.
  - `attach_gaps_pit`.
  - `ohlc_error_flags`, which uses the legacy definitions on raw OHLC only.
  - `pit_batch_days`: the error rate comes from the prior-year snapshot only, so the evaluation day's errors are excluded, and n is the number of traded rows.
  - `batch_flag_by_date`.
- `tests/synthetic_market.py`: SYNTHETIC panel (2010–2014). It includes listings, silent exits, delistings with metadata, suspensions (one longer than the active window), sporadic absences, MASS and PARTIAL source-missing days, background and batch OHLC errors, and no-trade rows. It also provides `perturb_after`.
- `tests/test_pit_calendar_calibration.py`: 95 tests over 14 cutoffs at e2ecca1; 115 tests over 17 cutoffs after the first review corrections; 121 after the second. They cover:
  - prefix invariance (all three policies) and future-perturbation invariance;
  - snapshot dating, burn-in, append-only merge, invariant violations;
  - policy requirement and claims;
  - active-window and delisting semantics;
  - detection sanity;
  - static AST checks (no I/O, no legacy full-sample imports, no `adjusted_close`);
  - SHA-256 of the unchanged legacy QA sources;
  - sensitivity checks showing that legacy outputs depend on the future.
- `.github/workflows/tests.yml`: minimal CI on push to main and on PRs. It runs `pytest -rs tests/` with read-only permissions, no data directory and no secrets. The four archival tests that need excluded artefacts are reported as skipped.
- `docs/PIT_CALIBRATION.md`: calibration schema, definitions, open statistical decisions and limitations.

### Changed
- `config/research_ledger.json`: entry `P3A.1-R2` appended.

### Review corrections (GPT-6 review of e2ecca1)

1. **Delisting/re-entry coverage defect** (`pit_calendar`).
   - The defect: the earliest known delisting of a ticker cut the coverage of **all** its observations, so a re-observed ticker never re-entered the expected set. In the reviewer's example (W=3, observations at sessions 0, 4, 6, delisting known at 2), the missing count at session 5 was 0. It was reproduced before the fix.
   - The fix: each observation's coverage now ends at the first delisting known **strictly after** it. An observation made on or after a known delisting is a re-entry and starts a new coverage episode. Several delisting records per symbol are supported, and a new column `n_reentry_after_delisting` is added.
   - Re-entry resumes source-coverage expectation only. Exchange membership is not inferred.
2. **Unassessed sessions could look like confirmed effective gaps** (`attach_gaps_pit`).
   - The plain `eff_gap` column is removed. It is replaced by:
     - `gap_status` (`no_gap`, `resolved` or `unresolved`);
     - nullable `eff_gap_asof` (`<NA>` when unresolved);
     - bounds `eff_gap_min` and `eff_gap_max`;
     - nullable `eff_gap_positive_asof`.
   - `on_source_missing_day` is now nullable.
   - New fail-closed accessor `require_resolved_gaps()`, which raises `UnresolvedGapError`.
3. **FWER wording** (`pit_multiple_testing`).
   - Every claim is now explicitly nominal. Bonferroni is "nominal/conditional", holding only if the p-values are valid, which is not established here (estimated nulls, Poisson/binomial models, dependence, misspecification).
   - A new `flag_scope` column on every decision marks flags outside the declared family as `flagged_outside_declared_family`, so they are not presented as confirmed findings.
   - D4 and all calibration parameters remain unapproved.

New tests (synthetic):
- **Exact re-entry cases** (four of them): the reviewer's example, two episodes, a delisting known before the first observation, and an observation on the day a delisting becomes known. Each is checked for prefix invariance at every session, and against future re-observations that cannot revise earlier sessions.
- **Panel scenario Q24:** delisting known 2011-10-03, then re-entry 2012-06-01, then a new absence in April 2013. Three new cutoffs at these boundaries enter the prefix and perturbation suites.
- **Gaps:** a burn-in gap is unresolved and fails closed; a partially unassessed gap is unresolved.
- **Flag scope:** flags outside the declared family are labelled.

Mutation check: the e2ecca1 `pit_calendar.py` fails 9 of the targeted new tests, and the e2ecca1 stop rule alone fails 5 re-entry tests.

### Review corrections, round 2 (GPT-6 re-review of 79d38b4)

**Problem.** Outside-family flags propagated into unqualified summaries. `batch_flag_by_date` returned `batch_ohlc_day = True`, and `pit_calendar` returned `missing_tier = MASS/PARTIAL`, even when the flag fell outside the declared Bonferroni family.

**Fix.**
- **Diagnostic and actionable outputs are separated:**
  - Raw outcomes are exposed only as diagnostics: `diag_flag_source_missing`, `diag_missing_tier`, `diag_flagged` and `diag_batch_ohlc_day`.
  - Actionable values come from a new function, `pit_multiple_testing.actionable()`. The actionable columns are `action_source_missing`, `action_missing_tier`, `action_flagged` and `action_batch_ohlc_day`, plus `action_scope`. They are True/False only inside a declared `FixedFamilyBonferroni` family. Otherwise they are `<NA>`, or `NOT_IN_SCOPE` / `NOT_ASSESSED` for the tier.
  - `batch_flag_by_date` also reports `n_flags_outside_declared_family`.
- **Unqualified columns are removed:** `flag_source_missing`, `missing_tier`, `flagged` and `batch_ohlc_day`.
- **Gaps use actionable flags only.** `gap_unassessed` is renamed `gap_unresolved_sessions`. A gap spanning an outside-family or no-family-claim session stays `unresolved`.

**New tests** (synthetic; the declared family size is 120, exhausted before every injected episode):
- outside-family MASS/PARTIAL days keep their diagnostic flag and tier but are `NOT_IN_SCOPE` / `<NA>` as actions;
- outside-family batch-error days are `diag_batch_ohlc_day = True` but `action_batch_ohlc_day = <NA>`;
- a gap spanning an outside-family MASS day is unresolved, whereas the in-family run resolves it as source-missing;
- policies without a family claim are never actionable;
- no unqualified columns remain.

The injected-episode detection test now uses an in-family policy for the batch family. With a family of 1500, the batch family (4 checks a day) was exhausted before the 2013 episode, which is exactly the case raised in the review.

**Mutation check.** Making actions ignore the family (the 79d38b4 behaviour) fails 4 of the 5 new targeted tests. The remaining one is a setup assertion.

### Unchanged (verified by SHA-256 test)
`hoseqa/calendar_qa.py`, `rows.py`, `pipeline.py`, `bands.py`, `adjustment.py`, `universe.py`, `io.py`.

### Mutation check (manual)
A copy of the new modules was altered in six ways that each introduce future or full-sample dependence:
- fit on all data;
- fit including the current year;
- whole-sample fallback median;
- Bonferroni over file length;
- last-observation span;
- centred baseline.

Every one is caught by the invariance tests, the targeted tests, or the snapshot invariants. The last-observation mutant was initially **not** caught; the long Q12 suspension scenario was then added to the generator.

### Tests run
```
HOSE_DATA_DIR="" python -m pytest -q -rs -p no:cacheprovider tests/
```
Result at e2ecca1: **242 passed, 4 skipped** (147 PR 1 + 95 new). After the first review corrections: **262 passed, 4 skipped** (147 + 115). After the second: **268 passed, 4 skipped** (147 + 121). In every run the 4 skipped tests are the archival tests that need excluded artefacts. Environment: Python 3.13.18, numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, pytest 9.2.0 (scratch venv).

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
