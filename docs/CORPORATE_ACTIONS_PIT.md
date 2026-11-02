# Point-in-time corporate actions, adjustment and causal returns (PR 4)

Module: `hoseqa/pit_corporate_actions.py`. Tests: `tests/test_pit_corporate_actions.py`, with synthetic data from `tests/synthetic_corporate_actions.py` (2015–2016 dates only).

**Status.** This is source-only, synthetic-tested infrastructure. It is **not wired into any pipeline**, has **not been run on real market data**, and makes **no claim of real-data PIT validity**. The legacy `hoseqa/adjustment.py` (backward adjustment from the CafeF `adjusted_close` ratio) and the `hosefeat/obs.py` → `outputs/adj_events.csv` dependency are archival and unchanged. Both are SHA-256 pinned by a test.

---

## 1. What the module refuses to use

| Excluded input | Why | Enforcement |
|---|---|---|
| CafeF `adjusted_close` and anything derived from it: `adj_*`, `log_ratio_cafef`, `ratio_dlr*`, `ratio_z`, `ratio_step`, `log_factor`, `factor_step`, `event_class`, any column containing "adjusted" | Backward-adjusted to a 2026 download. Every pre-2024 value encodes 2024–2026 corporate actions (audit item 9). | `CafefAdjustmentRejected` raised by `classify_asof`, `classify_cutoff_vintage`, `revision_series_at`, `final_classification`, `reconstruct_series`, `event_table_asof` and `validate_ca_evidence`. Evidence whose `source_ref` mentions `adjusted_close` is also rejected. A static AST test checks that the module never reads such a column. |
| Global ratio steps, post-event interval medians, whole-sample tolerances | Look-ahead (audit items 11, 12, 14) | Not implemented. Tolerance is an explicit parameter. Mutation tests M1–M3 show these would be caught. |
| `outputs/adj_events.csv`, any file | Hidden global input (audit item 3) | No I/O in the module (static test). Inputs are DataFrames. |
| `final_*` / `retro_*` columns | Retrospective knowledge | Rejected by the as-of entry points. |

## 2. Observations and decision time

For symbol s and market session t (decision time = end of session t):

| Symbol | Meaning |
|---|---|
| `C_t` | Raw close, in price units (e.g. thousand VND). On a no-trade row (`volume_match = 0`) this is the carried reference, not a trade price. |
| `R_t` | Exchange reference price of session t, `R_t = close − change` from `change_text` (parsed by the caller). NaN if unparseable. |
| `B_t` | Witness base: the price from which the exchange derives `R_t` when nothing happens. `ref_basis` (explicit per row, from dated metadata; never inferred) is one of: `prev_close` → `C_{t−1}`; `prev_average` → the previous session's average price (`avg_price`, previous row traded); `unknown` → no witness. |
| `sessions` | Explicit market-session calendar (for example the PR 2 PIT calendar). It decides whether row t−1 is the previous session. |
| Evidence | Dated corporate-action documents, validated by `validate_ca_evidence` (§4). A document is visible at `asof` only if `published_date ≤ asof` and `evidence_status ≥ min_evidence`. A blank `published_date` is never visible as of any date. |

## 3. Reference witness and states

**Reference gap:** `g_t = log(R_t / B_t)`.

**Discontinuity:** `|R_t − B_t| > ref_tolerance_abs`. The tolerance is explicit and covers tick rounding of the exchange reference and `change_text` precision (open decision C2).

**The witness is unreliable** (reason codes in `ca_reasons`) in any of these cases:

| Reason code | Condition |
|---|---|
| `FIRST_OBSERVATION` | First row of the symbol |
| `AFTER_GAP` | The previous row is not the previous market session: missing session, suspension or delisting |
| `VENUE_TRANSFER` | Venue changed since the previous row |
| `RESET_CONTEXT` | Dated reset metadata: first trading day, relisting, resumption, transfer |
| `REF_MISSING` / `REF_NONPOSITIVE` | Reference price absent or ≤ 0 |
| `REF_BASIS_UNKNOWN` | Reference convention for this row is unknown |
| `BASE_UNAVAILABLE` | Witness base missing or ≤ 0 |
| `BASE_STALE` | The previous no-trade row's close differs from its own reference |
| `REF_UNINFORMATIVE` | Traded row with `R_t == C_t` but `R_t ≠ B_t` (`change_text` "0"). Only visible evidence whose implied reference equals `R_t` can resolve this. |
| `CLOSE_BEYOND_REF_LIMIT` | The close is outside the plausible band around `R_t`. Optional `ref_limit_frac`; the caller may supply PR 3 limits, which are not deployed here. |

**States:**

| `ca_state` | `ca_category` | Continuity factor `log_k` |
|---|---|---|
| `NO_DISCONTINUITY` | ordinary market movement | `0`, established by the witness (half-width recorded) |
| `CONFIRMED_CORPORATE_ACTION` | confirmed corporate action | `g_t`, when visible evidence implies a reference within tolerance of `R_t` |
| `REFERENCE_DISCONTINUITY_UNKNOWN_CAUSE` | reference discontinuity, unknown cause | policy C1 (below) |
| `CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED` | insufficient information | policy C1. Covers evidence of `other` actions, or a split combined with another action. |
| `EVIDENCE_REFERENCE_MISMATCH` | insufficient information | UNKNOWN |
| `EVIDENCE_WITHOUT_DISCONTINUITY` | insufficient information | UNKNOWN |
| `CONTRADICTORY_EVIDENCE` | insufficient information | UNKNOWN. Same action group with different terms, or a split plus a reverse split. |
| `UNRELIABLE_REFERENCE` | unreliable reference | UNKNOWN |
| `INSUFFICIENT_INFORMATION` | insufficient information | UNKNOWN. Invalid close, unknown venue, or date not in the calendar. |

**`unexplained_gap_policy`** (required; no default; **open decision C1**):
- `unknown`: both policy states give UNKNOWN. A reference discontinuity is never treated as an adjustment without evidence.
- `reference_implied_continuity`: `log_k = g_t`, the exchange's own adjustment, with `factor_basis = reference_only_*`. A **positive** gap without evidence stays UNKNOWN. This is a price-continuity convention only: the state is **not** `CONFIRMED`, and split-adjusted and total returns remain UNKNOWN.

UNKNOWN is NaN. No factor is ever filled with `0` (log) or `1.0` (ratio). `share_multiplier` and `cash_price_units` are NaN unless identified.

## 4. Evidence schema (`CA_EVIDENCE_COLUMNS`)

`evidence_id, symbol, ex_date, action_type, cash_vnd_per_share, stock_ratio, split_ratio, rights_ratio, rights_price_vnd, published_date, published_basis, source_ref, evidence_status, notes`

- `action_type` ∈ `cash_dividend, stock_dividend, bonus_issue, stock_split, reverse_split, rights_issue, other`. There is one action per row; same-date actions go in separate rows and are composed.
- **Terms are per pre-event share.**
  - Cash and rights subscription prices are in VND, converted with `price_unit_vnd`.
  - `stock_ratio` = new shares per old share.
  - `split_ratio` = post-event shares per pre-event share: greater than 1 for a split, in (0, 1) for a reverse split.
  - `rights_ratio` = rights shares per old share.
- `published_date` is the publication date of **this** document, and needs a `published_basis`. It is the event's `known_date` source. Using the ex-date instead would backdate; mutation M4 shows this is caught.
- `evidence_status` uses the PR 3 evidence ranks; `min_evidence` is required (E1 open).
- Duplicates (same group, same terms, several sources) are merged. Contradictions fail closed.
- **Attachment is exact.** A document attaches only to the row of its symbol whose date **equals** `ex_date`. It is **never redated** to another session (round-1 fix). Otherwise it stays **pending**: in the event table, state `EVIDENCE_EX_DATE_NOT_OBSERVED`, factor UNKNOWN. The reason is one of:
  - `EX_DATE_NOT_A_MARKET_SESSION`: weekend or holiday;
  - `NO_SYMBOL_ROW_ON_EX_DATE`: a session without a row for the symbol;
  - `EX_DATE_AFTER_CUTOFF`: advance notice.

  The next observed row is classified without the document. A corrected document naming the right session revises the event only from the correction's own publication date.
- **Validation cannot be bypassed.** `validate_ca_evidence` returns an immutable `ValidatedEvidence`. Every entry point re-validates from the raw columns, so `evidence_rank` and the parsed dates are always recomputed. A frame with extra or derived columns (for example a supplied `evidence_rank`) is rejected with `CAEvidenceError`. Tampering with `ValidatedEvidence.table` has no effect.

**Implied (theoretical) reference** used for the consistency check, with base `B`, cash `D`, stock ratio `s`, split ratio `m`, rights `r` at price `p`:

| Event | `R*` |
|---|---|
| Cash | `B − D` |
| Stock dividend / bonus | `B / (1 + s)` |
| Split / reverse split | `B / m` |
| Rights | `(B + p r) / (1 + r)` (theoretical ex-rights price) |
| Cash + stock | `(B − D)/(1 + s)` **or** `B/(1 + s) − D`. The order is not established, so both are checked (`FORMULA_ORDER_AMBIGUOUS`). |
| Any combination with rights | `(B − D + p r) / (1 + s + r)` (modelling convention) |
| `other`, or split combined with another action | not identified |

The single-component rows are arithmetic identities. **No regulatory document defining the exchange's formula was read in this PR.** The combined-event rows are conventions used only as a consistency check (open decision C4).

## 5. Returns: definitions and the no-double-counting identity

For consecutive-session rows `i−1, i` of one symbol (otherwise every component is NaN):

```
raw_i   = log(C_i / C_{i−1})
cont_i  = raw_i − log_k_i                         price continuity (exchange-reference convention)
split_i = log(C_i · m_i / C_{i−1})                share-count-only adjustment
tr_i    = log((C_i · m_i + D_i) / C_{i−1})        cash-inclusive total shareholder return
```

- On `NO_DISCONTINUITY` rows, `m = 1` and `D = 0` (established), so all four components are equal.
- On `CONFIRMED` rows, `m` and `D` come from the evidence. `split_i` and `tr_i` are identified only when the event has no rights or `other` component.

For a traded row t with previous traded row j, the return over the span is

```
ret_X(t) = Σ_{i ∈ (j, t]} X_i     (NaN if any term is NaN)
```

so `ret_continuity(t) = log(C_t / C_j) − Σ_{i ∈ (j, t]} log_k_i`.

**No double counting.**
- Each factor `log_k_i` belongs to exactly one row: the row whose reference carries it.
- The day after an event, the base is already the post-event close, so `g ≈ 0`.
- Events on no-trade rows inside a span are applied once.
- The tests check the identity across consecutive and closely spaced events, and mutation M8 shows a second application would be caught.

**With `prev_close` basis:** `cont_i = log(C_i / R_i)`, the move against the exchange reference.

**Continuity is not total return.** For a cash dividend:

```
cont − tr = log( C · B / ((B − D)(C + D)) )
```

This is second order but not zero. `ret_continuity` is therefore never labelled a total return.

**Total-return convention (open decision C5):**
- The dividend is credited on the ex-date at the ex-date close. Payment-date timing, reinvestment and the 5% dividend withholding tax for individuals are **not** modelled.
- Rights: the holder's economic return depends on subscription and transfer decisions, so `tr` is UNKNOWN.

## 6. Forward-cumulative levels

```
level_continuity_t = C_t · exp( − Σ_{i ∈ segment, s < i ≤ t} log_k_i )
```

- The level is anchored at the first row `s` of its segment (`level_segment`, numbered within the symbol).
- A new segment starts at every row whose `log_k` is UNKNOWN (including the first row) and at every broken consecutive-session link.
- A factor established at t changes levels **only on or after t**: earlier levels are unchanged when an event at t is added or classified. This is tested; mutation M2 (backward accumulation) fails 34 tests.
- Levels are comparable only within a segment.
- Round trip: `C_t = level_t · exp(Σ log_k)`.
- Composition: `Π k = exp(Σ log k)`.
- Summed continuity returns equal the log level change (tested to 1e-10).

## 7. As-of, cutoff vintage, event table, final view

| Function | Knowledge used | Use |
|---|---|---|
| `classify_asof` | Each row at its own decision time: rows ≤ t, evidence published ≤ t; `knowledge_time = date` | **The causal series. The only feature-safe classification** (`feature_safe = True`). No `asof` argument. |
| `build_pit_series` / `reconstruct_series` | Decision-time only | **Feature path.** `reconstruct_series` raises `RevisionNotFeatureSafe` unless every row has `pit_status = decision_time`, `feature_safe = True` and `knowledge_time == date`. `build_pit_series` has no `asof` argument. |
| `classify_cutoff_vintage(rows, evidence, c)` | Rows ≤ c (later rows raise), evidence published ≤ c | Revision: earlier rows may reflect later knowledge. `feature_safe = False`; refused by the feature path. |
| `revision_series_at(rows, evidence, c)` | As the cutoff vintage | Revision-only returns and levels. Every derived column is prefixed `rev_` (including `rev_knowledge_time` and `rev_feature_safe = False`), and `rev_` columns are rejected by the feature path. Usable only by a computation performed at time ≥ c, never as the historical value of an earlier row. |
| `event_table_asof(rows, evidence, c)` | Rows ≤ c, evidence published ≤ c | **Interface for the later integration PR.** Bitemporal: one row per (event, vintage), with `known_date` and `valid_until`; `pit_status` is `AS_OF_EVENT_DATE` or `REVISED_BY_LATER_EVIDENCE`; pending evidence is reported as `EVIDENCE_EX_DATE_NOT_OBSERVED` with its pending reason. A feature at time t may use a vintage only if `known_date ≤ t`. |
| `final_classification` | All evidence, including undated documents | **Retrospective diagnostic.** `final_*` columns and `final_known_date` (NaT if a used document's date is unknown). Rejected by every decision-time entry point. |

Not wired: `hosefeat/obs.py` still reads the global file (legacy, unchanged). Passing `event_table_asof` output to a new `build_obs(..., adj_events=...)` is reserved for the integration PR.

## 8. What can be reconstructed from the available observations

Available observations (per the audit): raw OHLC, volume, `change_text`, and, if supplied, dated evidence. **The repository contains no dated corporate-action calendar.**

| Quantity | Reference witness only (no evidence) | With dated, consistent evidence |
|---|---|---|
| "Something happened" vs ordinary move | Yes: a reference discontinuity, cause unknown | Yes |
| Event type (cash vs stock vs rights) | **No.** A −x% reference gap fits cash, stock, rights or an error. | Yes |
| Price-continuity factor `k` | Only under C1 = `reference_implied_continuity` (negative gaps), as a convention; strict policy → UNKNOWN | Yes, for cash, stock dividend, bonus, split, reverse split, rights, cash + stock, and with-rights combinations (reference-consistent) |
| Split-adjusted return | **No** | Cash, stock, bonus, split, reverse split, cash + stock |
| Cash-inclusive total return | **No** | Cash, stock, bonus, split, reverse split, cash + stock (ex-date convention) |
| Rights issues: economic return | No | **No** (UNKNOWN: depends on holder decisions) |
| `other` actions (mergers, swaps, spin-offs), or a split combined with another action | No | **No** (factor not identified) |
| Events after a missing session, suspension, venue transfer, relisting, or on a first trading day | No | **No** (reference reset; UNKNOWN) |
| Events where reference == close on a traded row | No | Only if the evidence-implied reference equals it |
| Erroneous reference within the price band | Indistinguishable from an unexplained event: UNKNOWN (strict) or accepted as continuity (C1 convention) | Detected as mismatch |

**Practical consequence.** Without a dated evidence table, the strict policy makes every reference discontinuity UNKNOWN. Returns spanning ex-dates are then unusable. This is the honest PIT state of the current data and is a decision for the user (C1 / C6).

## 9. Open decisions (not approved)

| Id | Decision | Current implementation |
|---|---|---|
| C1 | Unexplained reference discontinuity: `unknown` vs `reference_implied_continuity` | Required argument; both tested |
| C2 | `ref_tolerance_abs` (tick and `change_text` precision; tick regimes from PR 3) | Required argument; tests use 0.051 thousand VND with a 0.1 tick |
| C3 | Dated per-venue reference convention (`prev_close` vs `prev_average`) for HOSE, HNX and UPCoM | Explicit per-row `ref_basis`; **no dates asserted** |
| C4 | Combined-event reference formulas (ordering of cash, stock and rights) | Both cash + stock orders checked; combinations with rights use one convention; `other` not identified |
| C5 | Total-return conventions: ex-date vs payment date, taxes, rights | Ex-date credit, untaxed; rights UNKNOWN |
| C6 | Source of dated corporate-action evidence (exchange notices, issuer disclosures), evidence level and publication-date rules | Schema only; **no real evidence table is committed** |
| C7 | Evidence-only factors across gaps (pure share-count events are computable without prices) | Not used: gap → UNKNOWN |
| E1 | Minimum evidence level (shared with PR 3) | Required argument |

## 10. Limitations

- **Synthetic only.** No real data was read. Real CafeF `change_text` quirks beyond those simulated (stale, zero, average-price conventions, unit changes) are not characterised.
- **Within-band erroneous references.** Under C1 = `reference_implied_continuity`, an error within the band is indistinguishable from an unexplained event, and the later reversion is not used, because that would be retrospective. This is documented by a test, not solved.
- **`REF_UNINFORMATIVE` loses genuine ex-dates** where the close equals the adjusted reference and no evidence exists (fail closed).
- **Tolerance vs small dividends.** A corporate action whose reference change is ≤ the tolerance is indistinguishable from no event. `NO_DISCONTINUITY` carries `log_k_halfwidth` for that reason.
- **Average-price conventions** need `avg_price` from the caller. The module does not derive VWAP from value and volume (unit conventions unverified).
- **Final view** differs from as-of only through evidence visibility. It does not use later market rows.
- **Performance.** Per-row evidence composition is a Python loop, which is fine for sparse evidence but untested at full-panel scale.
