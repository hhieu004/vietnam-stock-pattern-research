"""Synthetic source-only tests; NOT a historical PIT validation."""
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_holdout_cutoff_rejected():
    import hoseguard
    with pytest.raises(ValueError):
        hoseguard.check_cutoff("2024-01-01")
    assert hoseguard.check_cutoff("2023-12-29").year == 2023


def test_global_adjustment_output_not_shipped():
    assert not (ROOT / "outputs/adj_events.csv").exists()
