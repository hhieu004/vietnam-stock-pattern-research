"""Test collection rules.

tests/test_phase3a1.py is an archival Phase 3A.1 file. Except for its guard test, it checks artefacts that were
deliberately excluded from the source-only handoff (outputs/phase3a1/..., outputs/access_log.jsonl). When those
artefacts are absent, the tests are reported as SKIPPED with an explicit reason. They are never reported as passed.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVAL_ARTEFACTS = {
    "test_canonical_inputs_end_before_holdout": ROOT / "outputs/phase3a1/qa/c2023-12-29/_qa_frame.pkl",
    "test_membership_evidence_effective_on_or_before_date": ROOT / "outputs/phase3a1/build/c2023-12-29/membership_Xpit.parquet",
    "test_access_log_reads_end_before_cutoff": ROOT / "outputs/access_log.jsonl",
    "test_truncation_results_recorded_and_bounded": ROOT / "outputs/phase3a1/truncation/truncation_results.json",
}


def pytest_collection_modifyitems(config, items):
    for it in items:
        need = ARCHIVAL_ARTEFACTS.get(it.name)
        if it.path.name == "test_phase3a1.py" and need is not None and not need.exists():
            it.add_marker(pytest.mark.skip(reason=f"requires excluded Phase 3A.1 artefact {need.relative_to(ROOT)} "
                                                  "(not in the source-only handoff; not reproducible here)"))
