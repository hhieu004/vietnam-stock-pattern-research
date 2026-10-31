# Independent handoff review of Phase 3A.1 — 2026-10-31

## Accepted facts from the supplied Phase 3A.1 report

- Phase 3A.1 fixes future-dependent annual HNX fingerprint and future VNX-review membership logic in the new `Xpit` engine.
- End-to-end raw truncation still fails: 259, 281 and 86 full-only eligible stock-date observations at cutoffs 2017-06-30, 2019-06-28 and 2021-04-30. Root cause reported as QA parameters estimated on a whole sample.
- Historical Phase 0 read through 2026-10-27; it influenced 82 pre-2024 return values, 25 pre-2024 usability flags and other QA fields. Earlier "holdout unread" wording was incorrect. Phase 3A.1 claims no holdout-used model development or evaluation; full historical provenance cannot be independently verified from source-only files.
- Tier-C membership is ~70% of rows and includes presumed HOSE status; do not treat this as a strongly validated complete HOSE/HNX universe.
- Previous hypotheses remain closed. 2019–2023 has already been inspected repeatedly; cannot be called an independent validation sample.

## Additional code-level dependency to check (not yet fixed)

`hosefeat/obs.py` function `build_obs` opens the global file `ROOT / "outputs/adj_events.csv"` and uses its rows to generate corporate-action unconfirmed-in-lookback / forward flags. Phase 3A.1 QA computes cutoff-specific outputs under `outputs/phase3a1/qa/c<cutoff>/`, but `phase3a1_build.py` calls `O.build_obs(...)` without overriding that global input. Check whether previous full-sample `adj_events.csv` was consumed. If so, use the cutoff-specific QA artifact, trace `event_class` derivation at each timestamp, and add truncation tests. Keep this finding distinct from confirmed measured impact.

`phase3a1_build.py` loads `metadata/exchange_records_verified.csv` with a `published` field but `documented()` does not explicitly require `published <= observation date` before assigning status. Some notices may document past publicly observable facts after the effective date. Require an explicit provenance policy and record both source publication time and the independently verified public availability of the underlying listing fact; do not automatically assume they are the same.

`hoseguard.raw_copy_until()` has a hard-coded local SQLite input path. `hoseguard.read_es()` reads CSV chunks then filters each chunk; if given a full 2026 file, post-2023 rows are physically read into memory. Ensure cloud inputs are pretrimmed (ending no later than 2023-12-29) and fail closed on unexpected files and path locations. `hoseguard` provides partial guardrails, not a sandbox boundary.

`phase3a1_build.py` expects `outputs/phase2a/industry/industry_snapshot_vci.csv`, which is from a present-day snapshot and is intentionally not packaged. Any no-industry PIT scenario still needs a safe code path avoiding reliance on this later snapshot. Do not silently backfill it from 2024+ metadata.

Automated tests reported 44/44 pass on Claude's original environment. Tests in `tests/test_phase3a1.py` rely on artifacts deliberately excluded from GitHub: their passing status cannot be reproduced from this code-only package alone. A syntax compilation test is not a replication of any research result.

## Research decisions proposed for user approval

1. **GO for an infrastructure-only PIT QA fix and end-to-end truncation rerun**, including global corporate-action dependency and membership record availability audits.
2. **Tier C is not the only primary analysis:** use a clear high-confidence A/B coverage analysis plus a separate all-observed A/B/C sensitivity; note the coverage vs representativeness tradeoff. Detailed inclusion choices must be frozen before any new model study.
3. **Do not endorse or tighten the Phase 3B MDE threshold yet.** Perform a dependence-aware feasibility/power audit first. Keep Phase 3B unregistered and unrun.
4. **Do not open the holdout or reuse 2019–2023 as an independent confirmation sample.**
