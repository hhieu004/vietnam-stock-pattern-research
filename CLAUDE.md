# Vietnam Stock Pattern Discovery — Project Instructions

## Project objective

Develop a scientifically defensible research system to discover early price-volume structures preceding substantial advances in Vietnamese stocks.

Primary markets: HOSE and HNX.

The ultimate goal is to identify promising stocks **before major advances occur**, not merely recognize historical winners or optimize statistical classification metrics.

## Research history

The project has completed Phases 0–3A.

Key findings:

- Historical upward price events can be identified retrospectively.
- Existing predictive models have failed to demonstrate reliable incremental economic value over strong simple baselines.
- Phase 2B: NO-GO.
- Phase 2D: H2C-1 liquidity-transition hypothesis permanently closed.
- Phase 3A corrected prediction eligibility and exchange-transfer continuity, but further point-in-time membership defects were identified.
- Phase 3B, as previously proposed, received an independent NO-GO review.

The next authorized task is Phase 3A.1 infrastructure remediation, pending review of its deliverables.

Do not reopen closed hypotheses.

## Critical data protection

**The 2024–2026 holdout is locked.**

Never access, read, load, inspect, analyze or use data dated January 1, 2024 onward for research without explicit authorization.

Do not use future market data, current membership snapshots or later evidence to determine historical prediction eligibility.

Keep historical raw data separate from code and generated outputs.

Never commit market databases, credentials, sensitive files or holdout data to GitHub.

If a prior pipeline may have accessed holdout records, document the uncertainty rather than claiming the holdout was never read.

## Point-in-time requirements

- Every historical prediction must use only information available at its observation time.
- Exchange membership must not depend on future prices, calendar-year statistics or later membership reviews.
- Features, eligibility, predictions and evaluation must be separated.
- Every eligible security should receive a prediction regardless of whether its future outcome is available.
- Training labels must satisfy explicit maturity rules.
- Historical exchange transfers must preserve valid price histories.
- Delistings, suspensions, corporate actions, missing observations and censored outcomes require documented handling.
- Rebuild the complete pipeline at historical cutoffs to test point-in-time integrity.

## Scientific requirements

- Retrospective event detection is permitted for labelling and descriptive analysis, not for selecting prediction dates.
- Matched winners and unsuccessful lookalikes may support exploration but cannot replace full-universe predictive evaluation.
- Strong baselines must include relevant momentum, reversal, volatility, liquidity and market-regime factors.
- Temporal structures must demonstrate incremental information beyond these factors.
- Include transaction costs, liquidity restrictions, adverse excursions and false positives.
- Respect overlapping outcomes, dependence across stocks and market episodes.
- Preserve all negative research results and previous exploratory decisions.
- The 2019–2023 period has been reused and cannot be described as an untouched confirmation dataset.

## Working rules for Claude Code

1. Inspect existing files and project structure before making changes.
2. Propose a concise plan before substantial modifications.
3. Make small, reviewable, reproducible changes.
4. Add automated tests for every material pipeline correction.
5. Never claim a test passed unless it was actually executed.
6. Never fabricate input data, experimental results or validation evidence.
7. Maintain a changelog and explicit list of unresolved limitations.
8. Preserve original research archives and closed experimental specifications.
9. Do not launch new model searches, Phase 3B experiments or holdout evaluations without explicit approval.
10. Prefer pull requests for substantial changes and report modified files, executed tests and results.

## Collaboration

Claude Code: implementation, debugging, reproducible execution and testing.

GPT-6: independent methodological and source-code review.

ASTRA: independent adversarial research audit.

The user approves major research decisions.

**Scientific validity and reproducibility take priority over producing positive trading results.**
