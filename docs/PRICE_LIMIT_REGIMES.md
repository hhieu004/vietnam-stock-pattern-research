# Regulatory price-limit regimes: evidence, PIT lookup and coverage (PR 3)

**Status:** reference tables and point-in-time (PIT) lookups are implemented and tested on synthetic data only. **No primary regulatory document was read.** Every dated row rests on secondary sources: contemporaneous news, broker notices, or later summaries. All of it was obtained through search-engine results; direct page fetches were blocked by the session's network policy (§6). The tables are therefore labelled `SECONDARY_*` or `UNVERIFIED`, and a lookup that requires `PRIMARY_VERIFIED` evidence returns UNKNOWN everywhere.

## 1. Files

| File | Content |
|---|---|
| `metadata/price_limit_regimes.csv` | Price-limit regimes (11 rows). |
| `metadata/tick_size_regimes.csv` | Tick-size schedules (8 rows). |
| `hoseqa/pit_price_limits.py` | Validation (`validate_limit_regimes`, `validate_tick_regimes` → `RegimeTable`) and the PIT lookups `lookup_limits`, `lookup_ticks` and `plausible_max_limit`. Also `price_band`, `band_check`, `find_conflicts` and `coverage_report`. No file I/O, and no import of legacy band discovery. |
| `hosemeta/price_limits.py` | Loader for the two committed CSVs. |
| `hoseqa/retro_band_diagnostics.py` | Wraps the legacy empirical band discovery and fitted change point **unchanged**. Output is labelled `retrospective_descriptive`, and the lookups refuse it because it is not a `RegimeTable`. |
| `tests/test_pit_price_limits.py` | 56 tests (synthetic OHLCV and synthetic edge-case tables). |

### Schema of `price_limit_regimes.csv`

| Column | Meaning |
|---|---|
| `regime_id` | Unique id. |
| `venue` | `HOSE`, `HNX` or `UPCOM`. |
| `instrument_category` | `equity` (shares and fund certificates as quoted on the board; bonds are not covered). |
| `session_type` | `regular`, `first_trading_day` or `resumption_after_suspension`. |
| `limit_pct` | Band, ± percent of the reference price. |
| `effective_start`, `effective_end` | First and last session of validity (`effective_end` blank = no later change recorded). |
| `public_date` | Date by which the **rule itself** was public, from contemporaneous sources. Blank if not established. |
| `public_date_basis` | Why that date. |
| `confirmed_through` | Last date for which a dated source confirms the rule was still in force. |
| `document_ref`, `source_urls`, `reviewer_notes` | Provenance. |
| `evidence_status` | `PRIMARY_VERIFIED` > `SECONDARY_CONTEMPORANEOUS` > `SECONDARY_RETROSPECTIVE` > `UNVERIFIED`. |

`tick_size_regimes.csv` uses the same provenance columns plus `price_from_vnd` (inclusive), `price_to_vnd` (exclusive; blank = no upper bound) and `tick_vnd`.

**Validation rules**, enforced by `RegimeError`:
- the exact schema;
- unique ids;
- known venue, category, session type and evidence level;
- ISO dates only;
- `effective_start ≤ effective_end`;
- `confirmed_through` inside the effective window;
- a source URL on every row;
- every undated row must be `UNVERIFIED`;
- a `public_date` needs a basis;
- **a retrospective or unverified source cannot set a `public_date`** (no backdating).

## 2. Point-in-time semantics

A row decides session t, evaluated at `asof` (default t), only if all of the following hold:

1. The venue, category and session type match. An unknown or unlisted venue gives `UNKNOWN_VENUE`. **No venue is ever defaulted, and HOSE is never inferred from a ticker.**
2. `effective_start ≤ t ≤ effective_end`. Undated rows never apply.
3. The row's evidence rank is at least `min_evidence`. This argument is **required; there is no default**.
4. The rule was public by `asof`:
   - A row whose known `public_date` is after `asof` is **invisible**, so as-of outputs carry no trace of later documents.
   - A row with no established `public_date` gives `UNKNOWN_PUBLIC_DATE`. The only exception is when the caller passes `allow_public_at_effective=True`, an explicit, documented assumption that a rule in force is displayed on the price board from its effective session.
5. No other eligible row with a different value covers t; otherwise the state is `CONFLICT`.
6. `t ≤ confirmed_through`; later dates give `UNVERIFIED_CONTINUATION`.

Only state `OK` releases `limit_pct`. In every other state the matched value stays in `limit_pct_candidate`, which is diagnostic only. The states are: `OK`, `UNKNOWN_VENUE`, `UNKNOWN_NO_RULE`, `UNKNOWN_EVIDENCE_BELOW_MIN`, `UNKNOWN_PUBLIC_DATE`, `UNVERIFIED_CONTINUATION`, `CONFLICT` and `UNKNOWN_SESSION_TYPE`.

**`confirmed_through` is a research-completeness bound.** The source that confirms a rule was still in force on t may postdate t; for example, HOSE's 2021 trading rules confirm that ±7% was still applied. That is a *reconstructed historical fact*, not market information. It never changes a rule's value; it only decides whether the value is released as OK. This is open decision **P1** (§7).

**Venue-specific limit vs cross-venue bound.** `lookup_limits` returns the limit for one venue. `plausible_max_limit` returns the maximum over the listed venues and is OK only when every venue is OK; it is a plausibility bound, never a venue's limit.

**Band check (`band_check`).**
- The unrounded ceiling and floor are `ref × (1 ± limit)`.
- `tolerance_frac = tick / ref` is a conservative one-tick analytic allowance. The exchange's rounding direction is not modelled.
- The tolerance is used **only when the tick size is OK**. No statistically estimated tolerance is implemented.
- `beyond_band_asof` is a nullable boolean: `<NA>` unless both the limit and the tick are OK.
- `excess_over_band_frac` is diagnostic.

## 3. Evidence table

Primary documents were **not read** for any row.

| Regime | Venue / session | Band | Effective | Public by (basis) | Confirmed through | Evidence | Key sources |
|---|---|---|---|---|---|---|---|
| HOSE-EQ-REG-2008-08-18 | HOSE regular | ±5% | 2008-08-18 – 2013-01-14 | 2008-08-18 (reported in advance of the effective Monday; exact article date not retrieved; effective date used as the upper bound) | 2013-01-14 (the 2013 notices name ±5% as the old band) | SECONDARY_CONTEMPORANEOUS | [VnEconomy](https://vneconomy.vn/noi-rong-bien-do-giao-dich-chung-khoan.htm), [TNCK](https://www.tinnhanhchungkhoan.vn/hose-noi-rong-bien-do-tat-ca-tiep-tuc-tang-tran-post73457.html), [KIS](https://kisvn.vn/en/adjust-the-price-fluctuation-bands-of-shares-and-fund-certificates-on-both-exchanges) |
| HNX-EQ-REG-2008-08-18 | HNX (HASTC) regular | ±7% | 2008-08-18 – 2013-01-14 | 2008-08-18 (same basis) | 2013-01-14 | SECONDARY_CONTEMPORANEOUS | [VnEconomy](https://vneconomy.vn/noi-rong-bien-do-giao-dich-chung-khoan.htm), [TNCK](https://www.tinnhanhchungkhoan.vn/hastc-noi-bien-do-hang-bat-dau-xuat-hien-post73458.html), [KIS](https://kisvn.vn/en/adjust-the-price-fluctuation-bands-of-shares-and-fund-certificates-on-both-exchanges) |
| HOSE-EQ-REG-2013-01-15 | HOSE regular | ±7% | from 2013-01-15 | 2013-01-10 (CTS bulletin of 2013-01-10 reporting the UBCK approval announced 2013-01-09) | 2021-07-05 (HOSE rules 352/QĐ-SGDHCM, 2021-06-30, effective 2021-07-05; secondary copy) | SECONDARY_CONTEMPORANEOUS | [SHS 2013-01-11](https://archive.shs.com.vn/News/2013111/477299/tu-15-01-2013-hnx-va-hsx-thay-doi-bien-do-gia-giao-dich-chung-khoan-niem-yet.aspx), [CTS 2013-01-10](https://cts.vn/wp-content/uploads/migrate/2013/01/10/ban-tin-ngay10012013.pdf), [KIS](https://kisvn.vn/en/adjust-the-price-fluctuation-bands-of-shares-and-fund-certificates-on-both-exchanges), [Tiền Phong](https://tienphong.vn/Kinh-Te/608845/Tang-bien-do-hai-san-chung-khoan-tu-151-tpot.html), [KTCK 2021](https://kinhtechungkhoan.vn/hose-chinh-thuc-chay-he-thong-giao-dich-moi-quy-che-giao-dich-co-thay-doi-1332822.html) |
| HNX-EQ-REG-2013-01-15 | HNX regular | ±10% | from 2013-01-15 | 2013-01-10 (same CTS bulletin) | 2013-01-15 (no dated later confirmation used) | SECONDARY_CONTEMPORANEOUS | SHS, CTS, KIS (as above), [CafeF 2013 review](https://cafef.vn/thi-truong-chung-khoan/thi-truong-chung-khoan-nam-2013-va-cac-con-so-201401021607595036.chn) |
| UPCOM-EQ-REG-2009-06-24 | UPCoM regular | ±10% | 2009-06-24 – 2015-06-30 | not established (only retrospective sources) | 2015-06-30 | SECONDARY_RETROSPECTIVE | [Nhà đầu tư](https://nhadautu.vn/cac-dau-moc-quan-trong-9-nam-qua-cua-thi-truong-upcom-d10936.html), [VnEconomy](https://vneconomy.vn/bien-dong-gia-chung-khoan-tren-upcom-chinh-thuc-len-toi-15.htm) |
| UPCOM-EQ-REG-2015-07-01 | UPCoM regular | ±15% | from 2015-07-01 | 2015-07-01 (HSC notice before the effective date; exact date not retrieved) | 2017-06-20 (HNX decision replacing 79/QĐ-SGDHN; secondary report) | SECONDARY_CONTEMPORANEOUS | [HSC](https://www.hsc.com.vn/en/announcement-on-trading-band-adjustment-on-upcom), [VnEconomy](https://vneconomy.vn/bien-dong-gia-chung-khoan-tren-upcom-chinh-thuc-len-toi-15.htm) |
| HOSE-EQ-FTD | HOSE first trading day | ±20% | **not established** | – | – | UNVERIFIED | [TNCK](https://www.tinnhanhchungkhoan.vn/gia-chao-san-tai-hose-co-the-vuot-bien-do-20-post63666.html), KTCK 2021 |
| HNX-EQ-FTD | HNX first trading day | ±30% | **not established** (the 2013 rules 345/QĐ-SGDHN state ±30%; their effective date was not retrieved) | – | – | UNVERIFIED | [TVPL](https://thuvienphapluat.vn/van-ban/Chung-khoan/Quyet-dinh-345-QD-SGDHN-2013-Quy-che-Giao-dich-Chung-khoan-niem-yet-Ha-Noi-248184.aspx), [Báo Pháp luật](https://baophapluat.vn/ap-bien-do-dao-dong-gia-30-cho-co-phieu-moi-tai-hnx-post147677.html) |
| UPCOM-EQ-FTD | UPCoM first day / return after more than 25 sessions | ±40% | **not established** | – | – | UNVERIFIED | KBSV guide |
| HOSE-EQ-RESUME | HOSE resumption after more than 25 sessions (earlier rule reportedly 45 days) | ±20% | **not established** | – | – | UNVERIFIED | vnbusiness, SHS guide |
| HNX-EQ-RESUME | HNX resumption | ±30% | **not established** | – | – | UNVERIFIED | 24hmoney |

**Tick sizes:**
- **HOSE from 2016-09-12:** 10 VND below 10,000; 50 VND from 10,000 to 49,950; 100 VND from 50,000. Public by 2016-08-25 ([CafeF](https://cafef.vn/hose-dieu-chinh-buoc-gia-xuong-10-dong-tang-khoi-luong-dat-lenh-len-500000-co-phieu-ke-tu-12-9-2016-20160825111002197.chn), [Thanh Niên](https://thanhnien.vn/don-vi-yet-gia-chung-khoan-giam-xuong-con-10-dong-185587724.htm)); confirmed only on 2016-09-12. Evidence: SECONDARY_CONTEMPORANEOUS.
- **HOSE before 2016-09-12:** 100, 500 and 1,000 VND. This schedule is described only retrospectively; its start date and its exact boundary at 100,000 are unknown, so the rows are UNVERIFIED.
- **HNX and UPCoM:** 100 VND, UNVERIFIED and undated.

## 4. January 2013: 15 vs 16 January

**Evidence for 2013-01-15**, for both HOSE (±5% → ±7%) and HNX (±7% → ±10%):
- an SHS notice dated 2013-01-11, citing HNX notice 18/TB-SGDHN and HOSE notice 39/2013/SGDHCM-TV;
- a KIS broker notice ("will apply from 15/01/2013" for both exchanges);
- Tiền Phong, "Tăng biên độ hai sàn chứng khoán từ 15/1";
- the CafeF 2013 year-end review.

A CTS bulletin dated 2013-01-10 reports that UBCK announced its approval on 2013-01-09. All of these are contemporaneous secondary records; **none of the original documents (the UBCK approval, 39/2013/SGDHCM-TV, 18/TB-SGDHN) was read**.

One search summary suggested that Tiền Phong tied 15/1 to HNX only. The article's own title ("hai sàn", both exchanges) and the other sources contradict that reading.

**Where the legacy 2013-01-16 came from.** It is not a regulatory date. Phase 0 estimated a single HOSE band change point from the whole sample (`hoseqa/bands.hose_band_changepoint`; break date = first session of the second segment). That date was then hard-coded as `hosefeat/state.BAND_SWITCH` and as `BREAK` in `scripts/phase3a1_build.py`, `phase3a_build.py`, `phase2c_build.py` and `phase2c_costs.py`. Those files are unchanged in this PR.

**Why the fit landed one session later** cannot be determined without the market data, which this PR may not access. Candidate explanations to test in a later authorised data run:
- (a) few limit hits on the first session of the new band, so the count-based likelihood is indifferent about the exact break session;
- (b) a date alignment issue in the source data.

A synthetic illustration of (a) in the tests did **not** shift the fitted break (the fit matched 2013-01-15). The cause therefore remains open; no explanation is claimed.

**Consequence.** Under the dated evidence, legacy code applied the old ±5% / ±7% band to the 2013-01-15 session. The size of that effect is not measured.

## 5. Coverage report, 2009-10-28 to 2023-12-29

Regular sessions, `asof` = date, computed from the committed tables (no market data).

### `min_evidence = SECONDARY_CONTEMPORANEOUS`

| venue | from | to | state | limit_pct | limit_pct_candidate |
|---|---|---|---|---|---|
| HOSE | 2009-10-28 | 2013-01-14 | OK | 5.0 | 5.0 |
| HOSE | 2013-01-15 | 2021-07-05 | OK | 7.0 | 7.0 |
| HOSE | 2021-07-06 | 2023-12-29 | UNVERIFIED_CONTINUATION |  | 7.0 |
| HNX | 2009-10-28 | 2013-01-14 | OK | 7.0 | 7.0 |
| HNX | 2013-01-15 | 2013-01-15 | OK | 10.0 | 10.0 |
| HNX | 2013-01-16 | 2023-12-29 | UNVERIFIED_CONTINUATION |  | 10.0 |
| UPCOM | 2009-10-28 | 2015-06-30 | UNKNOWN_EVIDENCE_BELOW_MIN |  | 10.0 |
| UPCOM | 2015-07-01 | 2017-06-20 | OK | 15.0 | 15.0 |
| UPCOM | 2017-06-21 | 2023-12-29 | UNVERIFIED_CONTINUATION |  | 15.0 |

Counted over weekdays:
- **HOSE:** 3,049 OK and 649 unverified continuation.
- **HNX:** 840 OK and 2,858 unverified continuation.

### `min_evidence = PRIMARY_VERIFIED`

Every venue and date is `UNKNOWN_EVIDENCE_BELOW_MIN`.

### Special sessions and ticks

- First trading days and resumptions after suspension are `UNKNOWN_NO_RULE` at every evidence level, because no dated row exists.
- Tick sizes are OK only for HOSE on 2016-09-12, and then `UNVERIFIED_CONTINUATION`. They are unknown before 2016-09-12, and unknown for HNX and UPCoM throughout.
- Consequently `band_check.beyond_band_asof` is `<NA>` for the whole research window with the committed tables. Only the diagnostic `excess_over_band_frac` is available.

## 6. Research access limits in this session

- Direct fetches of `archive.shs.com.vn` and `cts.vn` failed: the hosts are not in the session's allowed network domains. Per the environment policy, no further direct fetches were attempted.
- The web search tool worked. Every finding above comes from search-engine summaries of the listed pages, not from the pages themselves.
- To verify the rows, add the relevant hosts (for example `archive.shs.com.vn`, `cts.vn`, `hsx.vn`, `hnx.vn`, `ssc.gov.vn`, `thuvienphapluat.vn`) under *Allowed domains* in the cloud environment's network settings. See <https://code.claude.com/docs/en/cloud-environments#network-access>.

**Primary documents to obtain** (rows move to `PRIMARY_VERIFIED` only after they are read):
- the UBCK decision of August 2008 (bands back to ±5% / ±7%);
- the UBCK approval of January 2013;
- HOSE notice 39/2013/SGDHCM-TV;
- HNX notice 18/TB-SGDHN;
- the HNX decision on UPCoM ±15% (2015);
- HNX decisions 79/QĐ-SGDHN (2016), 457/QĐ-SGDHN (2017) and 635/QĐ-SGDHN (2019);
- HOSE trading rules 352/QĐ-SGDHCM (2021) and the earlier HOSE rules, including 40/QĐ-SGDHCM;
- HNX trading rules 345/QĐ-SGDHN (2013);
- HOSE tick decision 342/SGDHCM (2016);
- the HOSE pre-2016 tick schedule and its start date;
- the HNX and UPCoM tick schedules.

## 7. Open decisions (not approved)

| Id | Decision | Current implementation |
|---|---|---|
| E1 | Minimum evidence level for research decisions | required argument, no default; tests use `SECONDARY_CONTEMPORANEOUS` as a test setting |
| E2 | Whether to accept `allow_public_at_effective` for rows without an established public date | off by default |
| P1 | Whether `confirmed_through` may rest on sources published after t (reconstructed historical fact) | yes; documented as research completeness, it never changes a value |
| T1 | Tick tolerance form (one tick relative to the reference, conservative) vs exact exchange rounding rules | one tick; exact rounding not researched |
| S1 | Treatment of special sessions (first day, resumption) until dated evidence exists | UNKNOWN |
| U1 | How later stages use `UNVERIFIED_CONTINUATION` (fail closed vs sensitivity arm) | fail closed (no value released) |

## 8. Limitations

- **No primary verification.** Search summaries can misread or misattribute sources (one already did, §4). Every row needs human verification against the original document.
- **Missing continuity evidence.** The absence of a later change between `effective_start` and `confirmed_through` rests on the absence of contrary sources found, not on a complete register of exchange decisions.
- **Coverage gaps.** Bonds, ETFs (10 VND tick from 2016), warrants and ex-rights-day reference adjustments are not covered.
- **Not yet wired in.** Nothing consumes these lookups yet. The legacy hard-coded breakpoints remain in the archival scripts and `hosefeat/state.py`; replacing them is planned for the build remediation PR.
