# Point-in-time corporate actions, adjustment and causal returns (PR 4)

Module: `hoseqa/pit_corporate_actions.py`. Tests: `tests/test_pit_corporate_actions.py`, with synthetic data from `tests/synthetic_corporate_actions.py` (2014–2016 dates only).

**Status.**
- Source-only, synthetic-tested infrastructure. **Not wired into any pipeline**, **not run on real market data**, and **no claim of real-data PIT validity**.
- The legacy `hoseqa/adjustment.py` and the `hosefeat/obs.py` → `outputs/adj_events.csv` dependency are archival and unchanged (SHA-256 pinned).
- ASTRA's audit of `09ea70a` was NO-GO. This version is the remediation; the remediation matrix is in §12.

> **PIT guarantees are conditional on trustworthy input vintages.** The module checks the provenance it is given:
> - `row_available_at`, `knowledge_time`, `feature_safe` and `pit_status` on price rows;
> - `available_at` / `published_date` on documents and `public_date` on rights rules.
>
> It cannot authenticate a document, prove a publication timestamp, or prove that a price row was not revised later. `input_vintage` is required:
> - `verified_per_row`: every row carries `row_available_at`;
> - `caller_asserted_pit`: the caller asserts the vintage.
>
> Every output records `input_vintage_basis`.

---

## 1. What the module refuses to use

| Excluded input | Enforcement |
|---|---|
| CafeF `adjusted_close` and any derived column (`adj_*`, `log_ratio_cafef`, `ratio_*`, `log_factor`, `factor_step`, `event_class`, or any name containing "adjusted"); evidence whose source cites `adjusted_close` | `CafefAdjustmentRejected` at every entry point, plus a static AST test |
| Global ratio steps, post-event medians, whole-sample tolerances | Not implemented; mutants M1–M3 are caught |
| `outputs/adj_events.csv` or any file | No I/O (static test) |
| `final_*`, `retro_*`, `rev_*` columns | Rejected by every decision-time entry point |
| Input rows with contradictory provenance (F3) | `InputProvenanceError`. Cases: `feature_safe` ≠ True; `pit_status` ≠ `decision_time`; `knowledge_time` not exactly the row's date label (see below); `row_available_at` after the session's decision instant; duplicate `(symbol, date)` vintages. |

**Input provenance schema** (optional columns on price rows; validated, never overwritten):

| Column | Type | Rule |
|---|---|---|
| `date` (row) and every `sessions` entry | **Date-only, timezone-naive session label** (ASTRA B1) | A time of day (even one second), a timezone, a missing or a malformed value is **rejected** (`InputProvenanceError` for rows, `ValueError` for the calendar and cutoffs) before any decision-clock arithmetic, because the decision instant is `date + decision_time_local`. |
| `knowledge_time` | **Date-only session label**: `YYYY-MM-DD` or a naive midnight timestamp | Must equal the row date. A time of day (e.g. `2015-03-02 18:00`, **or even 14:00, before the decision instant**) or any timezone-aware value is **rejected, never truncated**. Availability instants do not belong here. |
| `row_available_at` | ISO 8601 instant **with a UTC offset** | Must be ≤ the session's decision instant (`date + decision_time_local`, Asia/Ho_Chi_Minh). Required on every row when `input_vintage = verified_per_row`. |
| `feature_safe` | bool | Must be True |
| `pit_status` | str | Must be `decision_time` |

The output's `knowledge_time` is the row date (session label), `feature_safe = True` is conditional on the input vintage, and `input_vintage_basis` records the asserted basis. These rules apply under both `caller_asserted_pit` and `verified_per_row`; `test_gpt6_same_day_knowledge_time_is_a_date_label_not_truncated` covers both modes.

## 2. Decision clock (F5)

**Decision instant.** Each session t has the decision instant `date(t) + decision_time_local` in **Asia/Ho_Chi_Minh**. `decision_time_local` is a required parameter, open decision **C9**. Anything used for session t must have been available by that instant.

| Item | First session at which it is usable |
|---|---|
| Document with `available_at` (ISO 8601 **with a UTC offset**, plus `available_at_basis`) | First session whose decision instant is ≥ `available_at` |
| Date-only document (`published_date` only) | **First session after** `published_date` (conservative) |
| Document without `published_date` | Never (final view only) |
| Rights rule | First session after `public_date` |
| Price row with `row_available_at` | Must be ≤ its own session's decision instant, else rejected |

**Validation.**
- A timestamp without an offset is rejected.
- `available_at` without a basis is rejected.
- An `available_at` whose local date precedes the document's `published_date` is rejected.

## 3. Observations and the reference witness

**Observations.**
- `C_t`: close. On a no-trade row this is the carried reference.
- `R_t`: exchange reference (`close − change`).
- `B_t`: witness base, chosen by an explicit per-row `ref_basis`:
  - `prev_close` → `C_{t−1}`;
  - `prev_average` → the previous session's average price;
  - `unknown` → no witness.

**Witness.**
- `g_t = log(R_t / B_t)`.
- A discontinuity exists iff `|R_t − B_t| > ref_tolerance_abs` (open decision C2).

**Unreliability flags.** Each flag is evaluated **independently**: `FIRST_OBSERVATION`, `AFTER_GAP`, `VENUE_TRANSFER`, `RESET_CONTEXT`, `REF_MISSING`, `REF_NONPOSITIVE`, `REF_BASIS_UNKNOWN`, `BASE_UNAVAILABLE`, `BASE_STALE`, `REF_UNINFORMATIVE`, `CLOSE_BEYOND_REF_LIMIT`.

**F1 rule.** Visible, uncontradicted evidence whose implied reference equals `R_t` can resolve `REF_UNINFORMATIVE` **only when it is the sole flag**. It never overrides `AFTER_GAP`, `VENUE_TRANSFER`, `RESET_CONTEXT`, `BASE_STALE` or any other flag.

## 4. Evidence: documents, actions, amendments (E3)

**Schema** (`CA_EVIDENCE_COLUMNS`, exact): `document_id, action_id, supersedes_document_id, symbol, ex_date, action_type, cash_vnd_per_share, stock_ratio, split_ratio, rights_ratio, rights_price_vnd, published_date, published_basis, available_at, available_at_basis, source_ref, evidence_status, notes`.

**Identity.**
- One row is one document's statement about one action. `(document_id, action_id)` is unique.
- A document may describe several actions, and an action may be described by several documents.
- Every row of a document must have identical dates, basis, source and status. `symbol` and `action_type` are fixed per action.

**Several documents for one action.**
- The effective documents must agree on the terms and the ex-date. Otherwise the state is `CONTRADICTORY_EVIDENCE` (`DOCUMENTS_DISAGREE` / `ACTION_EX_DATE_CONFLICT`).
- The action is counted **once**.

**Amendments.**
- `supersedes_document_id` names an earlier document of the same action.
- The superseding document must not be dated earlier. Cycles are rejected.
- The amendment takes effect **from its own availability**. It may change the terms or move the ex-date to another session.
- If the only effective document is below `min_evidence`, the action fails closed (`ACTION_AMENDED_BY_BELOW_MIN_EVIDENCE`).

**Distinct actions on one date.**
- They are composed, never collapsed.
- Two actions with **identical type and terms** that are not listed together in at least one document are **ambiguous** (`AMBIGUOUS_MULTIPLICITY` → `CONTRADICTORY_EVIDENCE`). They could be one action reported twice, or two actions.
- Two split actions on one date are always ambiguous.

**Units.** Every term is **per pre-event share**:
- cash and rights subscription price in VND (converted with `price_unit_vnd`);
- `stock_ratio` = new shares per old share;
- `split_ratio` = post-event shares per pre-event share;
- `rights_ratio` = rights shares per old share.

**Attachment.**
- A document attaches only to the row whose date **equals** `ex_date`. It is never redated.
- Otherwise it is **pending** in the event table.

**Validation cannot be bypassed.** `ValidatedEvidence` is immutable, and every entry point re-validates from the raw columns, recomputing `evidence_rank`.

## 5. Implied reference (E1, E2)

| Event (single group) | `R*` | Basis |
|---|---|---|
| Cash (sum of distinct actions) | `B − ΣD` | Value conservation per pre-event share |
| Stock dividend / bonus | `B / (1 + Σs)` | Value conservation |
| Split / reverse split | `B / m` | Value conservation |
| Rights issue | From a **dated, visible, venue-specific rule** (`validate_rights_rules`), by the subscription price vs the threshold `B`: `adjust_terp` → `(B + p r)/(1 + r)`; `no_adjustment` → `B` | Rule table. **No rule is committed**, so rights are UNKNOWN by default. |
| Several groups (e.g. cash + stock), `other`, several rights actions, split combined with anything | **Not identified** → `CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED` | No verified combined formula. The former "match either cash + stock order" behaviour is removed. |

**Rights rules.**
- Columns: `rule_id, venue, effective_start, effective_end, public_date, public_date_basis, end_known_date, end_known_basis, threshold_basis ('witness_base' only), below_threshold, at_threshold, above_threshold, source_ref, evidence_status, notes`.
- A rule applies at session t if all of the following hold:
  - the venue matches;
  - `effective_start ≤ t`;
  - it is available by t's decision instant (first session after `public_date`);
  - its evidence is ≥ `min_evidence`;
  - its **end** is not known to have passed (below).
- **Expiry provenance** (GPT-6 review of f78b5d4). The end of a rule has its own publication evidence, `end_known_date` plus `end_known_basis`:
  - **As of session k,** an `effective_end < t` removes the rule only if the end was available by k, i.e. from the first session after `end_known_date` (date-only rule).
  - **No `end_known_date`:** the end is retrospectively learned metadata. It is **never** used in as-of decisions; the rule continues as known. It is honoured only in `final_classification`. Inserting or removing such an end, or an end published after the decision, cannot change any decision-time output, cutoff vintage before its availability, or event table. This is tested with paired tables under both policies.
  - **A continuing rule plus a visible successor** with a different outcome gives `RIGHTS_RULE_CONFLICT` (fail closed).
  - **Validation.** `end_known_date` requires `effective_end` and `end_known_basis`, and cannot precede `public_date`.
- **Historical contract** (ASTRA second audit). A rights-rule table is an **append-only, versioned record**.
  - A previously supplied rule row may never be removed or rewritten.
  - A later-learned change, such as extending a known `effective_end`, must be a **new rule row** with its own `public_date` / `end_known_date`.
  - `assert_rights_rules_append_only(previous, current)` enforces this between two supplied versions.
  - A single current snapshot without its version history is **not evidence** of what was available historically, and the module makes no such claim.
- Disagreeing applicable rules give `RIGHTS_RULE_CONFLICT`, which is UNKNOWN.
- A rights issue never identifies split-adjusted or gross-entitlement returns: holder decisions are not modelled.

**Matching.**
- `|R_t − R*| ≤ tol` → `CONFIRMED_CORPORATE_ACTION` with `log_k = g_t`. If `|R* − B| ≤ tol`, the reason `EFFECT_WITHIN_TOLERANCE` is added.
- No match with a discontinuity → `EVIDENCE_REFERENCE_MISMATCH`.
- No match without a discontinuity → `EVIDENCE_WITHOUT_DISCONTINUITY`.

## 6. States and factors

| `ca_state` | `log_k` |
|---|---|
| `NO_DISCONTINUITY` | 0, from the witness (with `log_k_halfwidth`) |
| `CONFIRMED_CORPORATE_ACTION` | `g_t` |
| `REFERENCE_DISCONTINUITY_UNKNOWN_CAUSE`, `CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED` | `unexplained_gap_policy` (C1): `unknown` → NaN; `reference_implied_continuity` → `g_t` (except an unexplained **positive** gap → NaN) |
| `EVIDENCE_REFERENCE_MISMATCH`, `EVIDENCE_WITHOUT_DISCONTINUITY`, `CONTRADICTORY_EVIDENCE`, `UNRELIABLE_REFERENCE`, `INSUFFICIENT_INFORMATION` | NaN |

UNKNOWN is NaN. Nothing is silently filled with 0 or 1.0.

## 7. Entitlements: verified vs assumed (E5)

| Row | `entitlement_share_multiplier m`, `entitlement_cash D` | `entitlement_basis` | `entitlement_verified` |
|---|---|---|---|
| `CONFIRMED` cash / stock / split | From the evidence | `evidence_confirmed` | True |
| `NO_DISCONTINUITY`, `entitlement_absence_policy = assume_none_within_tolerance` | 1, 0 | `assumed_none_within_tolerance` | **False** |
| `NO_DISCONTINUITY`, `entitlement_absence_policy = unknown` | NaN (`ENTITLEMENT_ABSENCE_NOT_VERIFIED`) | — | False |
| Everything else | NaN | — | False |

`entitlement_absence_policy` is required (open decision **C8**).

**What an ordinary day does and does not establish.** No discontinuity within tolerance means only that no corporate action changed the reference by more than the tolerance. It is **not** a verified absence of entitlements: a small dividend can round away (test: a 30 VND dividend with a 0.1 tick). Verified absence would need an outcome-independent corporate-action census, which this repository does not have (C6).

## 8. Returns (F1, F2, E4)

**Link.** `link_i` holds when all of the following are true:
- row i−1 is the previous row in the supplied frame and is the previous market session in `sessions` (**recomputed**; the stored `contiguous` flag is not trusted on its own);
- the predecessor is the same row, with the same close, that the classification used.

**Interior row loss, reordering or revision.** Missing interior rows, reordering, or a predecessor whose close was revised all raise **`ClassificationIntegrityError`** (F2). A truncated head is allowed: its first row has no link (`PREDECESSOR_NOT_SUPPLIED`).

**Components** (all NaN without a link):

```
raw_i   = log(C_i / C_{i−1})
cont_i  = raw_i − log_k_i                                   price continuity (exchange-reference convention)
split_i = log(m_i C_i / C_{i−1})                             share-count adjustment
gent_i  = log((m_i C_i + D_i) / C_{i−1})                     single-period gross entitlement return
ret_X(t) = Σ_{i ∈ (j, t]} X_i   over the traded-to-traded span (NaN if any term is NaN)
```

**No double counting.** Each factor belongs to its own row, and spans sum rows `(j, t]`. This is tested; mutant M8 is caught.

**Three economic objects.** They are not interchangeable:

| Object | Column / function | Meaning | Not |
|---|---|---|---|
| Per-link gross entitlement | `gross_entitlement_log_i` (`gross_entitlement_link_basis = single_link_gross_entitlement_ex_date_accrual`) | `(m C_i + D)/C_{i−1}` for one consecutive-session link, ex-date accrual | Not "total shareholder return" |
| Span return | `ret_gross_entitlement`, with `ret_gross_entitlement_basis` = `single_link_gross_entitlement_ex_date_accrual` when the traded-to-traded span is one session, `chained_links_hypothetical_reinvested_ex_date_close` when it spans several sessions (no-trade rows in between), and `""` when unidentified | Sum of per-link logs | A multi-session span is **not** a single-period return (ASTRA label correction) |
| Hypothetical reinvested index | `index_reinvested_hypothetical` (chained `gent`; `index_basis = hypothetical_reinvested_at_ex_date_close`) | Every entitlement reinvested at the ex-date close | Not executable |
| Hypothetical cash-retaining account | `entitlement_account(series, symbol, start)` (`account_basis = hypothetical_buy_and_hold_cash_retained_ex_date_accrual`) | Shares multiplied by `m`; cash `D × shares` retained uninvested. **ASTRA B2:** accepts only a complete decision-time `build_pit_series` output. It rejects revisions (`feature_safe = False`, other `pit_status`, shifted `knowledge_time`: `RevisionNotFeatureSafe`) and any history whose rows lost their classified predecessor or close (filtered no-trade or ex-date rows: `ClassificationIntegrityError`) | Not investor P&L |

**Worked example** (ASTRA): 100 → 90 with D = 10, then 99.
- The index gives +10%.
- The account gives 109/100 = +9%.

**Excluded from all three:** payment dates, withholding tax (5% for individuals), delivery and settlement lags, tradability and rights decisions. **None of the three is executable investor P&L.**

**Continuity vs gross entitlement for a cash dividend:**

```
cont − gent = log(C B / ((B − D)(C + D)))
```

## 9. Levels

`level_continuity_t = C_t · exp(−Σ_{segment, s < i ≤ t} log_k_i)`

- The level is forward-cumulative and anchored at its segment start.
- A segment break occurs at an unknown factor or a broken link.
- Round trip and composition are tested; mutant M2 (backward accumulation) is caught.

## 10. APIs

| Function | Knowledge | Use |
|---|---|---|
| `classify_asof`, `build_pit_series`, `reconstruct_series(…, sessions=…)` | Decision time of each row | **Feature path** (`feature_safe = True`, conditional on the input vintage). `reconstruct_series` raises `RevisionNotFeatureSafe` for anything else. |
| `classify_cutoff_vintage(c)`, `revision_series_at(c)` | Everything available by c's decision instant | Revisions only (`feature_safe = False`, `rev_*`) |
| `event_table_asof(c)` | Rows ≤ c; evidence and rules available by c; calendar ≤ c | Bitemporal event table for the integration PR |
| `final_classification` | Everything | Retrospective diagnostic (`final_*`) |
| `entitlement_account` | A decision-time series | Hypothetical cash-retaining account |

**Event table (F4).**
- **Row vintages.** The decision vintage at the event date, plus one at the availability session of each later document or rule that changes the classification.
- **Membership is vintage-local.** A vintage is a member iff it is not `NO_DISCONTINUITY`, or an earlier vintage of the same row was a member (the return to ordinary is then recorded).
- **`valid_until`** is the next member's `known_date` if ≤ cutoff, else NaT.
- **Pending vintages,** per document-action whose ex-date row is not observed:
  - `EX_DATE_NOT_YET_OBSERVED` until the first session ≥ `ex_date`;
  - then `EX_DATE_NOT_A_MARKET_SESSION` or `NO_SYMBOL_ROW_ON_EX_DATE`;
  - ending when the row is observed or the document is superseded.
- **Invariant (tested on every cutoff pair):** `table(t)` equals the as-of-t projection of any later table, i.e. rows with `known_date ≤ t`, with `valid_until > t` replaced by NaT.

## 11. Reconstructability, open decisions, limitations

**What can be reconstructed:**

| Quantity | Reference only | With dated, consistent, exact-session evidence |
|---|---|---|
| Discontinuity vs ordinary move | Yes | Yes |
| Event type | No | Yes |
| Price-continuity factor | Only as convention C1 = `reference_implied_continuity` | Cash, stock, bonus, split, reverse split; rights **only with an applicable dated rule** |
| Split-adjusted / gross entitlement return | Only under C8 = assumed absence (labelled assumed) | Cash, stock, bonus, split, reverse split (single group) |
| Combined events (e.g. cash + stock), `other`, rights economics | No | **No** (UNKNOWN) |
| Events after gaps, transfers, relisting, first days; non-session ex-dates | No | **No** (UNKNOWN / pending) |

**Open decisions (none approved):**

| Id | Decision | Current implementation |
|---|---|---|
| C1 | Unexplained discontinuity: `unknown` / `reference_implied_continuity` | Required |
| C2 | Reference tolerance | Required (tests: 0.051 with a 0.1 tick) |
| C3 | Dated per-venue reference convention | Explicit per-row `ref_basis`; no dates asserted |
| C4 | Combined-event reference formulas | **Disabled** (UNKNOWN) |
| C5 | Gross entitlement conventions (accrual date, taxes, payment, reinvestment) | Named labels only; nothing executable claimed |
| C6 | Evidence source, census and authenticity | Schema only; no real evidence committed |
| C7 | Evidence-only factors across gaps | Not used |
| C8 | Entitlement absence: `unknown` / `assume_none_within_tolerance` | Required |
| C9 | Decision instant (Asia/Ho_Chi_Minh, `HH:MM`) per period/venue | Required; one value per call; historical session close times not researched |
| E1 | Minimum evidence (shared with PR 3) | Required |
| — | Rights rules (venue, period, threshold behaviour) | Schema only; **no rule committed**, so rights fail closed |

**Limitations:**
- Synthetic only; real `change_text` quirks are uncharacterised.
- PIT guarantees are only as good as the input vintages (see the top of this document).
- Within-band erroneous references are indistinguishable without evidence. `REF_UNINFORMATIVE` loses genuine ex-dates that have no evidence.
- One decision instant per call. Historical changes in session close times (C9) and venue-specific clocks are not modelled.
- The event table's pending reason after the ex-date relies on the supplied calendar being complete up to the cutoff.
- Python loops over evidence and vintages; full-panel performance is untested.

## 12. ASTRA remediation matrix (audit of 09ea70a)

Counterexamples were reproduced on `09ea70a` before editing (scratchpad script `repro_astra.py`; the outputs are quoted in CHANGELOG.md). Every row below has a red-to-green test in `tests/test_pit_corporate_actions.py`.

| Id | Original failure on 09ea70a | Correction | Acceptance test(s) | Residual uncertainty |
|---|---|---|---|---|
| F1 | Gap + venue change + R = C with a matching split document → `CONFIRMED`; split and tr components were 0 without a link | `REF_UNINFORMATIVE` is resolvable only as the sole flag (flags evaluated independently); every component requires `link` | `test_astra_f1_*` (4 combined flags × 2 policies; original counterexample; extra-session link) | Other flags are trusted as computed from the supplied rows |
| F2 | Deleting the split row from 100 → 50 → 52 manufactured a −65.4% return | Adjacency is recomputed from `sessions`; the classified predecessor (date and close) is verified; interior loss raises `ClassificationIntegrityError` | `test_astra_f2_*` (deletion, revised close, stale `contiguous`, truncated head, shuffled order) | Integrity checks cover adjacency and predecessor close, not authenticity of the frame |
| F3 | Rows with `feature_safe = False`, a later `knowledge_time` or `pit_status = cutoff_vintage` were relabelled feature-safe (and, found by GPT-6 on 325b336, a same-day after-decision `knowledge_time` such as 18:00 was truncated to the date) | Upstream provenance is validated, never overwritten; `knowledge_time` is a date-only label (time of day or timezone rejected); `row_available_at` is checked against the decision instant; `input_vintage` is required; duplicate vintages are rejected | `test_astra_f3_*`, `test_gpt6_same_day_knowledge_time_*` (both input-vintage modes) | Depends on truthful upstream metadata; `caller_asserted_pit` is labelled as such |
| F4 | A later document created event-table membership dated before it (decision vintage of an ordinary row) | Vintage-local membership; pending vintages; `valid_until` capped at the cutoff | `test_astra_f4_*` (specific case; all cutoff pairs × 2 policies) | Projection invariance assumes the same rows ≤ t and calendar ≤ t in both tables |
| F5 | A date-only document published on the ex-date confirmed the event at that session | Asia/Ho_Chi_Minh decision clock; timestamps with offset; date-only → next session | `test_astra_f5_*` (8 timestamp cases, explicit clock, validation, perturbation after the cutoff instant) | C9 not researched; one clock per call |
| E1 | Cash + stock matched `B/(1+s) − D` and was `CONFIRMED` | Combined groups → `NOT_IDENTIFIED`; units defined per pre-event share | `test_astra_e1_*` | Combined events stay UNKNOWN until a verified formula exists |
| E2 | Rights TERP applied above the reference without any rule (log_k > 0); later (GPT-6, f78b5d4) an undated same-row `effective_end` on a public rule changed earlier as-of results | Rights gated on dated venue rules (below / at / above); no rule → UNKNOWN; rule ends need their own `end_known_date` (as-of), undated ends are retrospective-only | `test_astra_e2_*`, `test_gpt6_rights_rule_*` | No real rule committed; rule content and end publication dates would need primary sources |
| E3 | Two distinct D = 30 entitlements collapsed into one (−2% instead of +1%) | `document_id` / `action_id`, supersession, ambiguity check | `test_astra_e3_*` | Action identity depends on the evidence provider |
| E4 | Chained `log((mC+D)/C)` labelled "total shareholder return" (+10% vs +9% cash retained) | Renamed to a single-period gross entitlement; hypothetical index and account separated | `test_astra_e4_*` | No executable P&L (payment, tax, delivery) |
| B1 (2nd audit) | 09:00 session labels + 15:00 clock → decision instant at midnight; 18:00 data accepted | Rows, calendar and cutoffs must be date-only, timezone-naive; rejected before clock arithmetic | `test_astra2_b1_*` (5 labels × 2 vintages × with/without `knowledge_time`; second-level offsets; NaT / malformed) | Calendar completeness is trusted |
| B2 (2nd audit) | `entitlement_account(series[series.traded])` dropped a no-trade reverse split: +108% instead of +4% | Account checks provenance and complete predecessor chain (date and close) | `test_astra2_b2_*` (filtered, omitted cash row, revised close, revisions) | Optional helper; hypothetical only |
| B3 (2nd audit) | Supersession cycle hidden by another action of the same document (18/24 orders accepted) | Per-(document, action) edge graph; every node walked | `test_astra2_b3_*` (24 permutations rejected; valid evidence permutation-invariant) | — |
| B4 (2nd audit) | `split_ratio = inf` → `CONFIRMED`, `entitlement_verified = True` | Non-finite terms rejected; implied reference must be finite and > tolerance; entitlements finite (defence in depth) | `test_astra2_b4_*` (inf / −inf / nan per type; 1e308 and 1e12 ratios) | Domain plausibility beyond positivity / tolerance not modelled |
| E5 | Ordinary rows released `D = 0`, `m = 1` as if verified | Absence policy (C8); `entitlement_basis` / `entitlement_verified`; small undetected dividends labelled | `test_astra_e5_*` | No census to verify absence |
