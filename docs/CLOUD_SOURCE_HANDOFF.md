> Archived: this was the repository README from the first cloud handoff (2026-10-31). The current README is in the repository root.

# Vietnam Stock Pattern Discovery — cloud source handoff

**Source-only handoff for Phase 3A.1 PIT remediation. NOT a validated PIT pipeline.**

This repository snapshot was assembled from Claude's historical Phase 2B, 2C, 3A and 3A.1 code archives. The current Phase 3A.1 sources are preserved byte-for-byte. The package deliberately excludes all stock price records, precomputed QA outputs, adjusted corporate-action event files, model scores, predictions, logs and holdout rows.

Current research status: Phase 2B and Phase 2D (H2C-1) NO-GO, Phase 3B not authorized, holdout from 2024-01-01 onward locked. Historical QA remains non-PIT. See `docs/REVIEW_NOTES_PHASE3A1.md`.

**This package alone CANNOT reproduce Phase 3A.1 runs:** large historical inputs, Phase 0 pre-2024 derived outputs, and the 2026-origin industry snapshot are intentionally excluded. Do not fake missing inputs or replace them with data from 2024 onward.

Before any run, configure the code to accept a research-data directory containing **only pre-2024 records**, and audit every file read. Do not execute the historical code blindly: some scripts retain hard-coded local paths or old non-PIT dependencies. `scripts/phase3a1_qa.py` currently consumes a raw SQLite at an absolute path defined in `hoseguard`; `phase3a1_build.py` also expects an EasyStock directory outside the repo.

### Approved first tasks for Claude Code

1. Inspect `docs/REVIEW_NOTES_PHASE3A1.md` and `CLAUDE.md` (the latter already exists in the GitHub repository and should not be replaced).
2. Design and implement a point-in-time, expanding-window Phase 0 QA recalibration without changing prediction hypotheses or thresholds for market-event detection.
3. Make corporate-action event input paths explicit at each cutoff; never use a global `outputs/adj_events.csv` created from all data.
4. Ensure `ev_public <= date` when using dated membership evidence, or clearly separate retroactively reconstructed historical public facts from documents published later.
5. Add synthetic tests for end-to-end truncation (including metadata and QA), with one verified fail-closed data boundary; do not report a full-scale pass until the necessary pre-2024 inputs are available.
6. Produce a PR and a concise data-dependency manifest; no Phase 3B runs.

### Important

Keep research data outside GitHub. Ignore rules already exist in the target repository. Ensure metadata CSVs can be committed via narrowly scoped `.gitignore` exceptions, never by unignoring all CSV files.

### Guarded inputs (PR 1)

Research inputs are read only through `hoseguard`. Inputs must sit in `HOSE_DATA_DIR` and be listed in a `data_manifest.json`. They must be pre-trimmed to rows dated on or before 2023-12-29. The guard refuses any non-compliant file; it does not filter it. See `docs/DATA_MANIFEST.md` and `CHANGELOG.md`.
