"""Point-in-time universe diagnostics without external listing metadata.

The CafeF 'HOSE' export contains full histories of tickers, including periods
on HNX/UPCoM before a transfer (e.g. ACB on HNX until 2020-12). Without listing
metadata we infer evidence of a non-HOSE trading regime from two fingerprints:
  F1  moves beyond the HOSE daily band (but within the plausible limit) on normal rows;
  F2  exchange reference price != previous close on rows without corporate action
      (HNX/UPCoM historically used an average-price reference).
Tests are binomial per symbol-year against a null rate estimated from years in
which the band histogram shows only the HOSE band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binom


def symbol_segments(df: pd.DataFrame) -> pd.DataFrame:
    brk = df.first_record | (df.eff_gap > 0)
    seg = brk.cumsum()
    g = df.groupby(seg)
    out = pd.DataFrame({
        "symbol": g.symbol.first(), "seg_start": g.date.first(), "seg_end": g.date.last(),
        "n_rows": g.size(), "gap_before_sessions": g.gap_sessions.first(),
        "gap_before_effective": g.eff_gap.first(),
        "first_move_pct_vs_ref": g.ct_pct.first(),
        "n_traded": g.is_traded.sum(),
    }).reset_index(drop=True)
    out["seg_no"] = out.groupby("symbol").cumcount() + 1
    return out


def regime_fingerprint(df: pd.DataFrame, null_years: list[int], alpha: float, ref_abs_tol: float,
                       exclude: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    y = df.date.dt.year
    normal = (df.move_class.isin([0, 1])) & df.ret_log.notna() & (df.ret_span_sessions == 1) & ~df.ratio_step \
        & (df.prev_volume_match > 0)
    f1 = normal & (df.move_class == 1)
    # F2: reference differs from previous close by more than display rounding of the reference
    refdiff = (df.ref_price - df.prev_close).abs()
    f2_base = normal & (df.gap_sessions == 0) & df.ref_price.notna()
    f2 = f2_base & (refdiff > ref_abs_tol)
    t = pd.DataFrame({"symbol": df.symbol, "year": y, "n1": normal, "k1": f1, "n2": f2_base, "k2": f2})
    t = t.groupby(["symbol", "year"]).sum().reset_index()
    nul = t[t.year.isin(null_years)]
    if exclude is not None and len(exclude):
        ex = pd.MultiIndex.from_frame(exclude[["symbol", "year"]])
        nul = nul[~pd.MultiIndex.from_frame(nul[["symbol", "year"]]).isin(ex)]
    p1 = nul.k1.sum() / max(nul.n1.sum(), 1)
    p2 = nul.k2.sum() / max(nul.n2.sum(), 1)
    m = len(t)
    t["p_f1"] = binom.sf(t.k1 - 1, t.n1, p1)
    t["p_f2"] = binom.sf(t.k2 - 1, t.n2, p2)
    t["nonhose_f1"] = (t.p_f1 < alpha / m) & (t.k1 > 0)
    t["nonhose_f2"] = (t.p_f2 < alpha / m) & (t.k2 > 0)
    t["nonhose_evidence"] = t.nonhose_f1 | t.nonhose_f2
    return t, {"null_years": null_years, "null_rate_f1": p1, "null_rate_f2": p2, "n_symbol_years": m,
               "null_symbol_years_used": int(len(nul)),
               "bonferroni_threshold": alpha / m}


def infer_transfers(df: pd.DataFrame, fp: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """For symbols with non-HOSE evidence: last flagged year -> first segment that starts
    after the last fingerprint hit inside a flagged year = candidate HOSE start."""
    rows = []
    flagged = fp[fp.nonhose_evidence]
    normal = df.move_class.isin([0, 1]) & df.ret_log.notna() & (df.prev_volume_match > 0)
    hits = df[(normal & (df.move_class == 1)) | (normal & ((df.ref_price - df.prev_close).abs() > 0.051) & (df.gap_sessions == 0) & ~df.ratio_step)]
    for s, g in flagged.groupby("symbol"):
        yrs = sorted(g.year)
        h = hits[(hits.symbol == s) & hits.date.dt.year.isin(yrs)]
        last_hit = h.date.max() if len(h) else pd.NaT
        sg = seg[(seg.symbol == s) & (seg.seg_start > last_hit)] if pd.notna(last_hit) else seg.iloc[0:0]
        cand = sg[sg.gap_before_effective > 0].head(1)
        rows.append({"symbol": s, "flagged_years": ",".join(map(str, yrs)), "last_fingerprint_hit": last_hit,
                     "candidate_hose_start": cand.seg_start.iloc[0] if len(cand) else pd.NaT,
                     "gap_before_candidate": int(cand.gap_before_effective.iloc[0]) if len(cand) else None,
                     "status": "TRANSFER_GAP_FOUND" if len(cand) else "NO_GAP_AFTER_LAST_HIT"})
    return pd.DataFrame(rows)
