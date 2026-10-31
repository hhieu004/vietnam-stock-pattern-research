# Phase 3A.1 — Point-in-Time Integrity Remediation (2026-10-31)

Full report: https://claude.ai/artifact/6WTCTgH1K33Ss5foNLBcuW
Package: hose_phase3a1_integrity.zip (code, ledger, JSON results, membership, metrics, access log)

Scope: infrastructure only. No model search, pattern discovery, hypothesis test, PIT-QA remediation run, Phase 3B run, or holdout access.

## Correction to earlier statements
Earlier phases said the 2024–2026 holdout was "unread". **That is inaccurate.** Phase 0 QA read the full CafeF file (to 2026-10-27). Its whole-sample parameters (bands, tolerances, null years 2022–2026, adjustment steps) changed some pre-2024 QA values:

- 82 `ret_log` values
- 26 `move_class` values
- 25 `usable_return` flags
- 1,220 `qa_flags` values
- 2,856 `f_cafef_adj_unusable` flags (1 symbol)
- `log_factor` level on 855,133 rows

These files still contain holdout rows:

- `_qa_frame.pkl`
- `adj_events.csv`
- `qa_calendar.csv`
- `batch_error_days.csv`
- the daily-coverage and market-proxy stats
- `nonhose_pit.pkl`
- the Phase 2A/2B membership parquets
- the Phase 2C frame_A and frame_C

No model development, parameter choice or evaluation used holdout rows. Exchange membership had 0 differences when rows from 2024 onward were removed. A cutoff guard (`hoseguard`) now filters before reading and logs every access.

## Deliverables
1. **PIT membership engine (Xpit).** Built from:
   - documented records, with the effective date treated as public availability;
   - the latest VNX review in force;
   - trailing-only HNX fingerprints;
   - the default CafeF HOSE membership.

   Each row has a confidence tier. Xpit has 245,383 observations and 730 symbols (HOSE 192,499; HNX 52,884). By tier: C 171,008, B 63,069, A 3,393.
2. **End-to-end truncation test.** The full stack was rebuilt from raw at cutoffs 2017-06-30, 2019-06-28 and 2021-04-30.

   | Cutoff | Eligible rows only in the full build | LR rank corr | HGB rank corr |
   |---|---|---|---|
   | 2017-06-30 | 259 | 0.9997 | 0.978 |
   | 2019-06-28 | 281 | 0.9998 | 0.979 |
   | 2021-04-30 | 86 | 0.99997 | 0.985 |

   The cause is QA parameters estimated on the whole sample. **The QA layer is not yet PIT (open defect).** The truncation test also found an end-only fallback bug, now fixed.
3. **Holdout access audit.** See the correction above.
4. **Before/after (X → Xpit).**
   - Eligibility: 12,379 rows added (mostly HNX persistence) and 741 removed (HNX, later-review rows).
   - Ranking agreement:

     | Run | LR rank corr | LR top-decile Jaccard | HGB rank corr | HGB top-decile Jaccard |
     |---|---|---|---|---|
     | Xpit with industry | 0.995 | 0.88 | 0.954 | 0.63 |
     | Xpit without industry | 0.952 | 0.63 | 0.907 | 0.49 |

   - H43 top-decile excess return (frozen models, not new results):

     | Model | X (old) | Xpit + industry | Xpit PIT |
     |---|---|---|---|
     | LR full | 2.01% | 2.05% | 1.98% |
     | HGB full | 2.34% | 2.33% | 2.07% |
5. **Limitations.**
   - HNX and UPCoM securities missing from the source.
   - Pre-2014 HNX history missing.
   - Industry is a current snapshot, not PIT.
   - Tier C membership is about 70% of rows.
6. **Phase 3B** was redesigned as an exploratory protocol only and was not run.
   - Question: does the order of the price–volume history add information beyond the baseline (M0) and beyond order-free summaries of the same window (M1)?
   - Primary contrast: M2 − M1 top-decile market-relative outcome over the whole Xpit universe.
   - h* is chosen on Discovery 2012–2018 using the baseline model only.
   - Training uses matured cohorts only. The design includes a within-window shuffle control and non-overlapping cohorts with block bootstrap, symbol jackknife and Holm correction.
   - Execution: 10 bn VND budget, top 20 names, 10% ADV cap, costs 0.9% (stress 1.8%).
   - Stop rules:
     - S0 is descriptive only.
     - Gate P: MDE ≤ 0.9 pt.
     - Gate D (Discovery): lower bound > 0, the shuffle control removes ≥ 50% of the gain, and ≥ 4 of 5 years are positive.
     - Gate C: a single challenge pass with Holm-adjusted p < 0.05.
     - Any failure is irreversible.
     - A pass only means "warrants further investigation".
   - Prerequisite: PIT QA remediation, then a passing truncation re-run.
7. **Ledger.** `config/research_ledger.json`.
   - 2019–2023 is a **reused development/challenge period, not an untouched confirmation sample**.
   - Closed: P2B q10 leader, H2C-1 and Phase 3B v1.
   - Multiple-testing counts: 2 failed primary tests, about 80 counted secondary comparisons, and more than 100 uncounted exploratory comparisons.

Tests: 44/44 pass (5 new ones for Phase 3A.1).

## Open decisions for review
- Authorize a QA expanding-window remediation plus a truncation re-run as the next step?
- How to treat tier C membership in the primary analysis.
- Whether to tighten the MDE power threshold.
- The holdout stays locked and needs separate explicit authorization.
