# Vietnam Stock Pattern Discovery

A research codebase that studies whether early price and volume structures in Vietnamese stocks (HOSE and HNX) carry information about later substantial price advances, under strict point-in-time (PIT) discipline.

> **Not investment advice.** This is a personal research project. Nothing in this repository is a recommendation to buy or sell any security, and no result here has been shown to make money. See [Disclaimer](#disclaimer).

## Status

- Phases 0 to 3A are complete. Their main finding so far is negative: historical upward price events can be identified after the fact, but the predictive models tested have **not** shown reliable value over strong simple baselines (Phase 2B: NO-GO; Phase 2D hypothesis H2C-1: closed).
- Current work is **Phase 3A.1 infrastructure remediation**: fixing point-in-time defects in data quality checks, exchange membership, regulatory price limits and corporate actions before any new prediction work.
- Data from 2024-01-01 onward is a locked holdout and is not used.
- The research rules for contributors and coding agents are in [`CLAUDE.md`](CLAUDE.md). The full change history, including negative results, is in [`CHANGELOG.md`](CHANGELOG.md).

## What is in this repository

| Path | Contents |
|---|---|
| `hoseguard/` | Fail-closed input guard: research inputs are read only through a SHA-256 data manifest, and rows after the research cutoff are refused. |
| `hoseqa/` | Data quality checks, PIT calendar calibration, dated price-limit regimes, corporate-action handling. |
| `hosemeta/` | Exchange membership evidence, VNX Allshare snapshots, price-limit metadata, industry mapping. |
| `hosefeat/`, `hoseevents/` | Feature and event kernels used in earlier phases. |
| `scripts/` | Historical phase scripts, preserved as they were run. Several expect local data paths and are not runnable from this repository alone. |
| `metadata/` | Small, hand-reviewed metadata tables (exchange transfers, price-limit and tick-size regimes) with a public source link for each row. |
| `config/` | QA thresholds and the research ledger. |
| `docs/` | Design notes, audit plans and review notes. |
| `tests/` | Tests that run on synthetic data only. |

## What is NOT in this repository

**No market price data is included.** Daily prices, volumes, corporate-action files, model scores and outputs are kept outside the repository and are excluded by `.gitignore`. The original research used data obtained from third-party Vietnamese market data sources (for example CafeF and EasyStock exports, and a Vietcap industry snapshot) under their own terms. That data is not redistributed here. Anyone who wants to run the full pipeline needs to obtain their own data and comply with the provider's terms.

The research pipeline therefore cannot be reproduced from this repository alone. See [`docs/DATA_MANIFEST.md`](docs/DATA_MANIFEST.md) for how guarded inputs are declared.

## Try a point-in-time check

Could a researcher have used a rule on Monday if the evidence was first published on Wednesday?

From the repository root, run the example below. It needs only NumPy and pandas in your Python environment. All observations and rules are invented. It uses temporary files and ignores your market data directory.

```bash
python -m examples.pit_walkthrough
```

```text
Observation dates returned at June 4: 2018-06-04
Changed file rejected: True
Session 2018-06-04 | as of 2018-06-04 | UNKNOWN_NO_RULE | unknown
Session 2018-06-04 | as of 2018-06-06 | OK | 5%
```

The first check reads two dated observations through [hoseguard](hoseguard/) and returns only Monday's row at Monday's cutoff. A same-size file revision invalidates the earlier validation.

The second check uses the [price-limit lookup](hoseqa/pit_price_limits.py) twice for the **same session**. Wednesday's information can explain Monday retrospectively. A Monday backtest must keep the value unknown. The 5% figure and policy choices illustrate the code only. They make no claim about historical exchange rules.

To move publication to June 7, run this variation of [the example](examples/pit_walkthrough.py). Both lookups should be unknown.

```bash
python -c "from examples.pit_walkthrough import publication_demo; print(publication_demo('2018-06-07').state.tolist())"
```

The [tests](tests/test_pit_walkthrough.py) cover both cases. See [CONTRIBUTING.md](CONTRIBUTING.md) to report a discrepancy or suggest another case.

## Setup

Python 3.13 is used in CI.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Library versions are not pinned yet (see the note in `requirements.txt`).

## Running the tests

The tests use synthetic data only and need no data directory:

```bash
HOSE_DATA_DIR="" python -m pytest -q -rs tests/
```

A few archival tests need excluded artefacts and are reported as skipped. The same command runs in GitHub Actions on every pull request (`.github/workflows/tests.yml`).

## Using real data

Research inputs must sit in a directory outside the repository, named by the `HOSE_DATA_DIR` environment variable, and be listed in a `data_manifest.json` there. Inputs must already be trimmed so that no row is dated after 2023-12-29; the guard refuses a file that is not, rather than filtering it. Details: [`docs/DATA_MANIFEST.md`](docs/DATA_MANIFEST.md).

## Disclaimer

This repository is provided for research and educational purposes only. It is not financial, investment, legal or tax advice, and it is not an offer or solicitation to trade any security. Past patterns in market data do not guarantee future results. The metadata tables were compiled from public news and broker notices, and many rows are labelled `SECONDARY` or `UNVERIFIED`; check original regulatory documents before relying on them. Use at your own risk.

This is a personal project and is not affiliated with, or endorsed by, any employer, exchange, broker or data provider.

## Licence

See [`LICENSE`](LICENSE).
