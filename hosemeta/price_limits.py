"""Loader for the committed regulatory reference tables (no market data).

metadata/price_limit_regimes.csv  dated price-limit regimes per venue / session type, with evidence labels
metadata/tick_size_regimes.csv    dated tick-size schedules
metadata/regime_confirmations.csv verification evidence (dated sources confirming a rule was still in force)
Both are validated by hoseqa.pit_price_limits; see docs/PRICE_LIMIT_REGIMES.md for sources and coverage.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from hoseqa import pit_price_limits as PL

ROOT = Path(__file__).resolve().parents[1]
LIMITS_CSV = ROOT / "metadata/price_limit_regimes.csv"
TICKS_CSV = ROOT / "metadata/tick_size_regimes.csv"
CONFIRMATIONS_CSV = ROOT / "metadata/regime_confirmations.csv"


def _read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8")


def load_limit_regimes(path: Path = LIMITS_CSV, confirmations: Path = CONFIRMATIONS_CSV) -> PL.RegimeTable:
    return PL.validate_limit_regimes(_read(Path(path)), _read(Path(confirmations)))


def load_tick_regimes(path: Path = TICKS_CSV, confirmations: Path = CONFIRMATIONS_CSV) -> PL.RegimeTable:
    return PL.validate_tick_regimes(_read(Path(path)), _read(Path(confirmations)))
