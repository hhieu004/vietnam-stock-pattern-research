# Regulatory price-limit regimes: evidence, PIT lookup and coverage (PR 3)

**Status:** reference tables and point-in-time (PIT) lookups are implemented and tested on synthetic data only.

**No primary regulatory document has been read.** Every dated row rests on secondary sources: contemporaneous news, broker notices, or later summaries. All of it was obtained through search-engine results, because direct page fetches were blocked by the session's network policy (§6). The tables are therefore labelled `SECONDARY_*` or `UNVERIFIED`. A lookup that requires `PRIMARY_VERIFIED` returns UNKNOWN everywhere.

This version addresses the GPT-6 review of `98895c9`:
- verification evidence is separated from the actionable as-of state;
- `band_check` no longer assumes regular sessions;
- the 2013 decisions are distinguished from the exchange notices;
- the official 2015 UPCoM references are recorded as not inspected;
- coverage is counted in weekdays.

## 1. Files

| File | Content |
|---|---|
| `metadata/price_limit_regimes.csv` | 11 price-limit **rules**: value, effective window, date the rule itself was public, evidence. |
| `metadata/tick_size_regimes.csv` | 8 tick-schedule rows. |
| `metadata/regime_confirmations.csv` | 14 **verification** records. Each states that a rule was still in force through a date, and carries its own `source_published` date. |
| `hoseqa/pit_price_limits.py` | Validation (`RegimeTable`) and the lookups `lookup_limits`, `lookup_ticks` and `plausible_max_limit`, plus `price_band`, `band_check`, `find_conflicts` and `coverage_report`. No file I/O, and no import of legacy band discovery. |
| `hosemeta/price_limits.py` | Loader for the three committed CSVs. |
| `hoseqa/retro_band_diagnostics.py` | Legacy empirical band discovery and fitted change point, unchanged. Its output is labelled `retrospective_descriptive`, and the lookups refuse it. |
| `tests/test_pit_price_limits.py` | 94 tests (synthetic OHLCV and synthetic edge-case tables). |

### Rule rows

| Column | Meaning |
|---|---|
| `regime_id` | Unique id. |
| `venue` | `HOSE`, `HNX` or `UPCOM`. |
| `instrument_category` | `equity`. |
| `session_type` | `regular`, `first_trading_day` or `resumption_after_suspension`. |
| `limit_pct` | ± percent of the reference price. |
| `effective_start`, `effective_end` | `effective_end` blank means no later change recorded. |
| `public_date` | Date by which the **rule itself** was public, from contemporaneous sources. Blank if not established. |
| `end_known_date`, `end_known_basis` | Date by which the **end** of the rule (`effective_end`) was public, and why. The end is usually announced with the replacing rule. Blank if not established. |
| `public_date_basis`, `document_ref`, `source_urls`, `reviewer_notes` | Provenance. |
| `evidence_status` | `PRIMARY_VERIFIED` > `SECONDARY_CONTEMPORANEOUS` > `SECONDARY_RETROSPECTIVE` > `UNVERIFIED`. |

Tick rows use the same provenance columns plus `price_from_vnd` (inclusive), `price_to_vnd` (exclusive; blank = no upper bound) and `tick_vnd`.

### Confirmation rows

Columns: `confirmation_id`, `target_kind`, `target_id`, `confirmed_through`, `source_published`, `source_published_basis`, `source_ref`, `source_urls`, `evidence_status` and `notes`.

### Validation (`RegimeError`)

- Exact schema and unique ids.
- Known venue, category, session type and evidence level.
- ISO dates only.
- `effective_start ≤ effective_end`.
- A source URL on every row.
- Every undated rule must be `UNVERIFIED`.
- A `public_date` needs a basis.
- **A retrospective or unverified source cannot set a rule's `public_date`** (no backdating).
- Each confirmation must target an existing row, have both dates and a basis, and fall inside the target's effective window.

## 2. Point-in-time semantics: two separate outputs

### 2a. Actionable as-of state

The columns are `state` and `limit_pct` (or `tick_vnd`). They use **only** what was available at `asof` (default t):

1. **Venue, category and session type match.** An unknown or unlisted venue gives `UNKNOWN_VENUE`; **no venue is ever defaulted, and HOSE is never inferred from a ticker**.
2. **Visibility.**
   - A rule whose known `public_date` is after `asof` is **invisible**: it leaves no trace in the output.
   - A rule with no established `public_date` gives `UNKNOWN_PUBLIC_DATE`. The exception is the explicit, documented assumption `allow_public_at_effective=True`: a rule in force is displayed on the price board from its effective session.
3. **`effective_start ≤ t`, and ends are honoured only once the end itself was public.** This is read from the rule's own `end_known_date`; no other row is consulted.
   - `end_known_date ≤ asof`: the rule has ended for `t > effective_end`.
   - `end_known_date > asof`: the end is **invisible**, exactly like a rule published after `asof`, and the rule continues as known at `asof`. Example from the tests: an end known on 2011-07-08 leaves the old value in force for 2011-07-01 to 2011-07-07 as of those dates. The archival view shows the new value, with `retro_differs = True`.
   - End date recorded but `end_known_date` not established: the end is **retrospectively learned expiry metadata**. It is used only in the `retro_*` view. In the actionable view the rule continues as known at `asof`, subject to `continuation_policy`. So adding or removing such an end on an existing row cannot change any actionable as-of column (round-3 fix; the earlier `UNKNOWN_EXPIRY_PUBLIC_DATE` state is removed because its presence or absence itself depended on later metadata).
   - **Exception, explicit assumption E2:** with `allow_public_at_effective=True`, the end counts as public from the session after `effective_end`. Paired tables then differ after the end, by explicit assumption. A known `end_known_date` always takes precedence over E2.
   - A rule continuing past an end of unknown publication can coexist with a visible successor. If their values differ, the state is `CONFLICT` (fail closed); neither value is silently chosen.

   **Rows are resolved independently.** The previous version (40a0879) used the presence of a later "successor" row in the table to decide whether an end applied. GPT-6 showed that a successor published *after* `asof` could change an earlier action. That cross-row logic is removed, so **adding or removing any row published after `asof`, successors included, cannot change any actionable as-of column**. This is tested with GPT-6's counterexample for limits and ticks, with future successors added to the reference tables at 6–8 cutoffs, and with randomised synthetic tables.

   A row whose own `public_date` is not established never ends another rule and never creates a `CONFLICT`, unless `allow_public_at_effective=True` makes it public at its effective date. It can only appear as `UNKNOWN_PUBLIC_DATE` where nothing better applies.
4. **Evidence rank ≥ `min_evidence`.** Required; there is no default.
5. **Conflicts.** If another eligible rule with a different value covers t, the state is `CONFLICT`.
6. **`continuation_policy`.** Required; there is no default. **Decision P1 is OPEN.**
   - `presume_until_superseded`: the latest rule public at `asof` is presumed in force until a superseding rule is public. Verification records are ignored for the action.
   - `require_confirmation_published_by_asof`: the state is OK only if a confirmation whose `source_published ≤ asof` states that the rule was in force through t (continuity from the rule's start is inferred). Otherwise the state is `UNCONFIRMED_AS_OF`.

Under both policies, **neither a verification document nor a rule document published after `asof` can change the actionable result for `asof`**. The tests check this: a 2021 verification of a 2013 rule is added, extended or removed, and the reference tables lose every confirmation published from 2016 on. Only state `OK` releases a value; other states keep the matched value in `*_candidate`, which is diagnostic.

### 2b. Retrospective archival view (diagnostic only, never actionable)

The `retro_*` columns use every rule and every confirmation, regardless of publication date:

| Column | Meaning |
|---|---|
| `retro_state` | `RETRO_CONFIRMED`, `RETRO_UNCONFIRMED` or `RETRO_<state>` |
| `retro_limit_pct` | Value under archival knowledge |
| `retro_regime_id` | Rule chosen under archival knowledge |
| `retro_confirmed_through` | Latest confirmed date from any source |
| `retro_differs` | Archival value differs from the actionable value |

A later document may correct this view. It never feeds an actionable decision.

### Cross-venue bound

`plausible_max_limit` is the maximum over the listed venues. It is OK only when every venue is OK, and it is a plausibility bound, never a venue's limit.

### Band check

`band_check` requires an explicit **`session_type` column**. Calling it without one raises `ValueError`. Each row's value is handled as follows:

| `session_type` value | Result |
|---|---|
| `regular` | normal lookup |
| `first_trading_day`, `resumption_after_suspension` | lookup for that session type; currently `UNKNOWN_NO_RULE` (§3) |
| missing, `unknown` or unrecognised | `UNKNOWN_SESSION_TYPE` |

A first-trading-day or resumption classification must come from dated listing or suspension evidence. `regular` is never assumed.

- The ceiling and floor are unrounded: `ref × (1 ± limit)`.
- `tolerance_frac = tick / ref` is a conservative one-tick analytic allowance, used only when the tick size is OK. No statistical tolerance is implemented.
- `beyond_band_asof` is a nullable boolean. It is `<NA>` unless both the limit and the tick are OK.
- `excess_over_band_frac` is diagnostic.

## 3. Evidence table

No primary document was read for any row.

| Regime | Venue / session | Band | Effective | Rule public by (basis) | Evidence | Document references (not read) |
|---|---|---|---|---|---|---|
| HOSE-EQ-REG-2008-08-18 | HOSE regular | ±5% | 2008-08-18 – 2013-01-14 | 2008-08-18, upper bound (press report before the effective Monday) | SECONDARY_CONTEMPORANEOUS | UBCK decision, August 2008 (number not retrieved) |
| HNX-EQ-REG-2008-08-18 | HNX (HASTC) regular | ±7% | 2008-08-18 – 2013-01-14 | 2008-08-18, upper bound | SECONDARY_CONTEMPORANEOUS | same |
| HOSE-EQ-REG-2013-01-15 | HOSE regular | ±7% | from 2013-01-15 | 2013-01-10 (CTS bulletin of that date, reporting the UBCK approval announced 2013-01-09) | SECONDARY_CONTEMPORANEOUS | **Decision** 01/2013/QĐ-SGDHCM (per LPBS and, per GPT-6, BMSC broker notices); exchange **notice** 39/2013/SGDHCM-TV (per SHS 2013-01-11) |
| HNX-EQ-REG-2013-01-15 | HNX regular | ±10% | from 2013-01-15 | 2013-01-10 | SECONDARY_CONTEMPORANEOUS | **Decision** 18/QĐ-SGDHN (LPBS; GPT-6 reports BMSC citing "18/2013/QĐ-SGDHN"; exact number unverified); **notice** 18/TB-SGDHN (per SHS) |
| UPCOM-EQ-REG-2009-06-24 | UPCoM regular | ±10% | 2009-06-24 – 2015-06-30 | not established (retrospective sources only) | SECONDARY_RETROSPECTIVE | – |
| UPCOM-EQ-REG-2015-07-01 | UPCoM regular | ±15% | from 2015-07-01 | 2015-07-01, upper bound (broker notices before the change) | SECONDARY_CONTEMPORANEOUS | HNX **notice** 654/TB-SGDHN (cited by an SHS broker notice). Not inspected: the GPT-6 review reports official SSC notices dated 2015-06-23 and 2015-06-25 ([1](https://ssc.gov.vn/webcenter/portal/ubck/pages_r/l/chitit?dDocName=APPSSCGOVVN162096224), [2](https://ssc.gov.vn/webcenter/portal/ubck/pages_r/l/chitit?dDocName=APPSSCGOVVN162096245)) and HNX **Decision** 383/QĐ-SGDHN dated 2015-06-24. `ssc.gov.vn` was blocked here and the documents were not found by web search, so the row stays SECONDARY. |
| HOSE / HNX / UPCOM special sessions (5 rows) | first day / resumption | ±20 / 30 / 40% | **not established** | – | UNVERIFIED | broker guides; HNX rules 345/QĐ-SGDHN (2013); HOSE 352/QĐ-SGDHCM (2021) |

**Tick schedules:**
- **HOSE from 2016-09-12:** 10 / 50 / 100 VND for prices below 10,000 / 10,000–49,950 / from 50,000. Public by 2016-08-25 (CafeF); SECONDARY_CONTEMPORANEOUS.
- **HOSE before 2016:** 100 / 500 / 1,000 VND. UNVERIFIED: the start date is unknown and the boundary at 100,000 is unclear.
- **HNX and UPCoM:** 100 VND, UNVERIFIED and undated.

**Confirmations** (`regime_confirmations.csv`), with the date each source was published:

| Target | Confirmed through | Source published | Source |
|---|---|---|---|
| HOSE ±5% / HNX ±7% | 2008-08-18 (start) | ≤ 2008-08-18 | VnEconomy |
| HOSE ±5% / HNX ±7% | 2013-01-14 | 2013-01-11 | SHS notice; LPBS |
| HOSE ±7% / HNX ±10% | 2013-01-15 (start) | 2013-01-11 | SHS |
| HOSE ±7% | 2016-09-12 | 2016-08-22 | HOSE Decision 342/QĐ-SGDHCM, per an SHS summary and a luatvietnam listing |
| HOSE ±7% | 2021-07-05 | 2021-06-30 | HOSE Decision 352/QĐ-SGDHCM, per KTCK and VTV |
| UPCoM ±10% | 2015-06-30 | ≤ 2015-07-01 | SHS (654/TB-SGDHN), HSC |
| UPCoM ±15% | 2015-07-01 | ≤ 2015-07-01 | SHS, HSC |
| UPCoM ±15% | 2017-06-20 | ≤ 2017-06-20 | HNX decision replacing 79/QĐ-SGDHN |
| HOSE ticks from 2016 (×3) | 2016-09-12 | 2016-08-25 | CafeF |

No dated confirmation of HNX ±10% after 2013-01-15 was found.

## 4. January 2013: 15 vs 16 January

**Evidence for 2013-01-15**, for both HOSE (±5%→±7%) and HNX (±7%→±10%):
- SHS notice of 2013-01-11, citing notices 39/2013/SGDHCM-TV and 18/TB-SGDHN;
- LPBS notice, citing Decisions 01/2013/QĐ-SGDHCM and 18/QĐ-SGDHN;
- KIS notice;
- Tiền Phong, "Tăng biên độ hai sàn … từ 15/1";
- CTS bulletin of 2013-01-10, reporting the UBCK approval of 2013-01-09;
- CafeF 2013 review.

**None of the decisions or notices was read.**

**Where the legacy 2013-01-16 came from.** It is the full-sample fitted change point (`hoseqa/bands.hose_band_changepoint`), later hard-coded as `hosefeat/state.BAND_SWITCH` and as `BREAK` in `scripts/phase3a1_build.py`, `phase3a_build.py`, `phase2c_build.py` and `phase2c_costs.py`. Those files are unchanged.

**Why the fit landed one session late is undetermined.** A synthetic illustration of a "quiet first session" did not shift the fit. Real data in a later authorised run is needed.

**Consequence.** Legacy code applied the old band to the 2013-01-15 session. The size of that effect has not been measured.

## 5. Coverage report, 2009-10-28 to 2023-12-29

Regular sessions, `asof` = date, `min_evidence = SECONDARY_CONTEMPORANEOUS`, computed from the committed tables (no market data).

**Counts are weekdays (Monday–Friday), not verified exchange trading sessions.** Holidays and closures are not removed; there are 3,698 weekdays in the window.

### `continuation_policy = presume_until_superseded`

| venue | from | to | weekdays | state | limit_pct | candidate | retro_state |
|---|---|---|---|---|---|---|---|
| HOSE | 2009-10-28 | 2013-01-14 | 839 | OK | 5.0 | 5.0 | RETRO_CONFIRMED |
| HOSE | 2013-01-15 | 2021-07-05 | 2210 | OK | 7.0 | 7.0 | RETRO_CONFIRMED |
| HOSE | 2021-07-06 | 2023-12-29 | 649 | OK | 7.0 | 7.0 | RETRO_UNCONFIRMED |
| HNX | 2009-10-28 | 2013-01-14 | 839 | OK | 7.0 | 7.0 | RETRO_CONFIRMED |
| HNX | 2013-01-15 | 2013-01-15 | 1 | OK | 10.0 | 10.0 | RETRO_CONFIRMED |
| HNX | 2013-01-16 | 2023-12-29 | 2858 | OK | 10.0 | 10.0 | RETRO_UNCONFIRMED |
| UPCOM | 2009-10-28 | 2015-06-30 | 1480 | UNKNOWN_EVIDENCE_BELOW_MIN |  | 10.0 | RETRO_UNKNOWN_EVIDENCE_BELOW_MIN |
| UPCOM | 2015-07-01 | 2017-06-20 | 515 | OK | 15.0 | 15.0 | RETRO_CONFIRMED |
| UPCOM | 2017-06-21 | 2023-12-29 | 1703 | OK | 15.0 | 15.0 | RETRO_UNCONFIRMED |

### `continuation_policy = require_confirmation_published_by_asof`

OK on only 23 HOSE weekdays, 3 HNX and 2 UPCoM:

| venue | from | to | weekdays | state | limit_pct | candidate | retro_state |
|---|---|---|---|---|---|---|---|
| HOSE | 2009-10-28 | 2013-01-10 | 837 | UNCONFIRMED_AS_OF |  | 5.0 | RETRO_CONFIRMED |
| HOSE | 2013-01-11 | 2013-01-14 | 2 | OK | 5.0 | 5.0 | RETRO_CONFIRMED |
| HOSE | 2013-01-15 | 2013-01-15 | 1 | OK | 7.0 | 7.0 | RETRO_CONFIRMED |
| HOSE | 2013-01-16 | 2016-08-19 | 938 | UNCONFIRMED_AS_OF |  | 7.0 | RETRO_CONFIRMED |
| HOSE | 2016-08-22 | 2016-09-12 | 16 | OK | 7.0 | 7.0 | RETRO_CONFIRMED |
| HOSE | 2016-09-13 | 2021-06-29 | 1251 | UNCONFIRMED_AS_OF |  | 7.0 | RETRO_CONFIRMED |
| HOSE | 2021-06-30 | 2021-07-05 | 4 | OK | 7.0 | 7.0 | RETRO_CONFIRMED |
| HOSE | 2021-07-06 | 2023-12-29 | 649 | UNCONFIRMED_AS_OF |  | 7.0 | RETRO_UNCONFIRMED |
| HNX | 2009-10-28 | 2013-01-10 | 837 | UNCONFIRMED_AS_OF |  | 7.0 | RETRO_CONFIRMED |
| HNX | 2013-01-11 | 2013-01-14 | 2 | OK | 7.0 | 7.0 | RETRO_CONFIRMED |
| HNX | 2013-01-15 | 2013-01-15 | 1 | OK | 10.0 | 10.0 | RETRO_CONFIRMED |
| HNX | 2013-01-16 | 2023-12-29 | 2858 | UNCONFIRMED_AS_OF |  | 10.0 | RETRO_UNCONFIRMED |
| UPCOM | 2009-10-28 | 2015-06-30 | 1480 | UNKNOWN_EVIDENCE_BELOW_MIN |  | 10.0 | RETRO_UNKNOWN_EVIDENCE_BELOW_MIN |
| UPCOM | 2015-07-01 | 2015-07-01 | 1 | OK | 15.0 | 15.0 | RETRO_CONFIRMED |
| UPCOM | 2015-07-02 | 2017-06-19 | 513 | UNCONFIRMED_AS_OF |  | 15.0 | RETRO_CONFIRMED |
| UPCOM | 2017-06-20 | 2017-06-20 | 1 | OK | 15.0 | 15.0 | RETRO_CONFIRMED |
| UPCOM | 2017-06-21 | 2023-12-29 | 1703 | UNCONFIRMED_AS_OF |  | 15.0 | RETRO_UNCONFIRMED |

### Special sessions and ticks

- Special sessions are `UNKNOWN_NO_RULE` at every evidence level.
- Ticks are known only for HOSE from 2016-09-12, under `presume_until_superseded`, or on that day alone under the confirmation policy. Everything earlier, and HNX and UPCoM, is unknown.
- Consequently `band_check.beyond_band_asof` is `<NA>` for 2009–2016 with the committed tables.

## 6. Research access limits in this session

- The direct fetches of `archive.shs.com.vn`, `cts.vn`, `ssc.gov.vn` and `bmsc.com.vn` failed, because these hosts are not in the session's allowed network domains. All other findings come from search-engine summaries of the listed pages.
- To verify, add the hosts (and `hsx.vn`, `hnx.vn`, `thuvienphapluat.vn`, `luatvietnam.vn`, `lpbs.com.vn`) under *Allowed domains* in the cloud environment's network settings: <https://code.claude.com/docs/en/cloud-environments#network-access>.
- **No row may become `PRIMARY_VERIFIED` until the official record itself has been inspected.**

Primary documents to obtain:
- UBCK decision, August 2008;
- UBCK approval, January 2013;
- HOSE Decision 01/2013/QĐ-SGDHCM and notice 39/2013/SGDHCM-TV;
- HNX Decision 18/QĐ-SGDHN and notice 18/TB-SGDHN;
- SSC notices of 2015-06-23 and 2015-06-25, HNX Decision 383/QĐ-SGDHN and HNX notice 654/TB-SGDHN;
- HNX decisions 79/QĐ-SGDHN (2016), 457/QĐ-SGDHN (2017) and 635/QĐ-SGDHN (2019);
- HOSE decisions 342/QĐ-SGDHCM (2016), 67/QĐ-SGDHCM (2018), 894/QĐ-SGDHCM (2020) and 352/QĐ-SGDHCM (2021);
- HNX rules 345/QĐ-SGDHN (2013);
- tick schedules for all venues.

## 7. Open decisions (not approved)

| Id | Decision | Current implementation |
|---|---|---|
| E1 | Minimum evidence level | Required argument, no default; tests use `SECONDARY_CONTEMPORANEOUS` as a test setting. |
| E2 | Whether to accept `allow_public_at_effective` for rules without an established public date | Off by default. |
| P1 | Continuation policy: presume until superseded vs require a confirmation published by asof (or another rule) | Required argument, no default; both tested. Later verification never feeds the action; it appears only in `retro_*`. |
| T1 | Tick tolerance form (one tick relative to the reference) vs exact exchange rounding rules | One tick; exact rounding not researched. |
| S1 | Special sessions (first day, resumption) until dated evidence and dated listing/suspension classification exist | UNKNOWN; `band_check` requires an explicit session type. |
| U1 | How later stages use `UNCONFIRMED_AS_OF`, `CONFLICT` and `retro_*` | Fail closed. **`retro_*` carries future archival knowledge by design and must never become a QA feature or action in PR 5.** |

## 8. Limitations

- **No primary verification.** Search summaries can misread sources; one misattributed the 15/1 date to HNX only, and decision vs notice numbers differ between brokers.
- **Inferred continuity.** Continuity between a rule's start and a later confirmation is inferred, not documented session by session.
- **Rule-end knowability.** It relies on each row's `end_known_date`, taken from the replacing rule's contemporaneous publication. Upper bounds are used where the exact date was not retrieved.
- **Residual uncertainty: rule ends (same-row expiry metadata).** Invariance is tested for one class of edits: inserting or removing an `effective_end` whose `end_known_date` is blank or later than `asof` leaves every actionable column unchanged. Future-row invariance does **not** cover the following, and this is not claimed:
  - **Erroneous `end_known_date`.** If a researcher later records an `end_known_date` that is wrong (for example, too early), the as-of result changes. Correctness depends on the provenance in `end_known_basis`; the code cannot detect a wrong date.
  - **Confirmation validation.** Confirmations must lie inside the target's effective window. Inserting an end before an existing confirmation's `confirmed_through` makes the whole table fail validation (`RegimeError`, fail closed). It does not silently change a result.
  - **Continuing past an unknown end.** If a rule really did end but its end publication date is unknown, `presume_until_superseded` keeps returning the old value until a successor is public. It then returns `CONFLICT`. Under `require_confirmation_published_by_asof`, the state is `UNCONFIRMED_AS_OF` once confirmations run out. Neither policy is approved (P1).
  - **Reference tables.** Every recorded end in the committed tables has an `end_known_date`, so this rule does not affect current coverage.
- **Weekdays, not sessions.** Coverage counts are weekdays, not verified trading sessions.
- **Not covered:** bonds, ETFs, warrants and ex-rights reference rules.
- **Not yet consumed.** The legacy hard-coded breakpoints remain in archival code.
