"""Retrospective (descriptive-only) empirical price-band diagnostics (PR 3).

Wraps the legacy full-sample band discovery (hoseqa.bands.discover_bands) and the fitted HOSE change point
(hoseqa.bands.hose_band_changepoint), unchanged, and compares them with the dated regulatory table. Outputs are
labelled status='retrospective_descriptive': they use the whole sample (later years decide which bands exist and
where the break is), so they must never feed a point-in-time decision. The PIT lookups in hoseqa.pit_price_limits
accept only validated RegimeTable objects and do not import this module or hoseqa.bands.
"""
from __future__ import annotations

import pandas as pd

from . import bands as legacy_bands
from .pit_price_limits import RegimeTable

STATUS = "retrospective_descriptive"


def legacy_band_diagnostic(df: pd.DataFrame, step: float, ratio: float, minc: int, min_years: int) -> dict:
    """Run the legacy discovery on a QA-style frame (columns date, ct_pct, first_record, eff_gap)."""
    res = legacy_bands.discover_bands(df, step, ratio, minc, min_years)
    cp = legacy_bands.hose_band_changepoint(df, res["bands"])
    return {"status": STATUS, "bands": res["bands"].assign(status=STATUS), "changepoint": {**cp, "status": STATUS},
            "warning": "full-sample estimate: not point in time; never use as a regulatory regime or QA input"}


def compare_changepoint_to_regimes(changepoint: dict, limits: RegimeTable, sessions, venue: str = "HOSE") -> pd.DataFrame:
    """Fitted break date vs the effective starts of dated regular-session regimes of `venue`, in sessions of the
    supplied calendar (positive = the fit is later than the regulatory date)."""
    if not isinstance(limits, RegimeTable) or limits.kind != "limits":
        raise TypeError("a validated limits RegimeTable is required")
    s = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(sessions)).unique()))
    t = limits.df[(limits.df.venue == venue) & (limits.df.session_type == "regular") & limits.df.effective_start.notna()]
    fit = pd.Timestamp(changepoint["break_date"]) if changepoint.get("break_date") else None
    rows = []
    for r in t.itertuples():
        d = None
        if fit is not None:
            d = int(s.searchsorted(fit)) - int(s.searchsorted(r.effective_start))
        rows.append({"regime_id": r.regime_id, "effective_start": r.effective_start, "evidence_status": r.evidence_status,
                     "fitted_break_date": fit, "sessions_fit_minus_regulatory": d, "status": STATUS})
    return pd.DataFrame(rows)
