"""Point-in-time exchange membership, version 2 (Phase 2A default universe).

Exchange membership on day t is a public fact on day t. What we lack is a complete dated record of
it, so each row carries the best available evidence and its level (lower = stronger):

  level  status                        evidence
  1      nonHOSE_verified              dated record (exchange notice / press) of a non-HOSE spell
  2      HOSE_verified                 after a dated record of a move to HOSE (or a 2021 return)
  3      nonHOSE_vnx                   VNX Allshare snapshot prints HNX (first 20 sessions of the period)
  4      HOSE_vnx                      VNX Allshare snapshot prints HOSE (same window)
  5      nonHOSE_inferred_transfer     before the inferred transfer gap (inference on data < 2024 only)
  6      nonHOSE_inferred_trailing     trailing band/reference fingerprint, reset at suspension gaps
  7      HOSE_assumed                  no contrary evidence (the symbol sits in a HOSE file)

Rows with a nonHOSE_* status are outside the research universe. No information on or after
2024-01-01 is used. Levels 5 uses the full pre-holdout history of a symbol to date a transfer: it
estimates a fact that was public on the day, it is not a signal; level 6 uses only rows <= t.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from . import vnx

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = pd.Timestamp("2024-01-01")
EP2021 = (pd.Timestamp("2021-03-15"), pd.Timestamp("2021-09-30"))   # temporary HOSE->HNX episode
VNX_WIN = 20
NULL_YEARS = range(2014, 2019)   # Discovery-era null for the band/reference fingerprint
ALPHA = 0.05
ROLL = 250


def load_verified() -> pd.DataFrame:
    return pd.read_csv(ROOT / "metadata/exchange_records_verified.csv", parse_dates=["spell_start", "spell_end"])


def reference_artefact_days(df: pd.DataFrame) -> pd.Index:
    """Days on which the CafeF-implied reference differs from the previous close for far more symbols
    than usual (a batch artefact, not exchange evidence). Test: binomial vs the median daily rate of
    the previous 250 days (point-in-time), Bonferroni over days."""
    normal = df.move_class.isin([0, 1]) & df.ret_log.notna() & (df.ret_span_sessions == 1) & ~df.ratio_step \
        & (df.prev_volume_match > 0)
    f2b = normal & (df.gap_sessions == 0) & df.ref_price.notna()
    f2 = f2b & ((df.ref_price - df.prev_close).abs() > 0.051)
    d = pd.DataFrame({"date": df.date, "n": f2b, "k": f2}).groupby("date").sum()
    base = (d.k / d.n.where(d.n > 0)).rolling(250, min_periods=60).median().shift(1)
    p = binom.sf(d.k - 1, d.n, base.clip(lower=1e-4))
    return d.index[(p < ALPHA / len(d)) & base.notna().to_numpy()]


_ART_CACHE: dict = {}


def _fingerprint_parts(df: pd.DataFrame):
    normal = df.move_class.isin([0, 1]) & df.ret_log.notna() & (df.ret_span_sessions == 1) & ~df.ratio_step \
        & (df.prev_volume_match > 0)
    f1 = normal & (df.move_class == 1)
    key = (len(df), str(df.date.min()), str(df.date.max()))
    if key not in _ART_CACHE:
        _ART_CACHE[key] = reference_artefact_days(df)
    art = df.date.isin(_ART_CACHE[key])
    f2b = normal & (df.gap_sessions == 0) & df.ref_price.notna() & ~art
    f2 = f2b & ((df.ref_price - df.prev_close).abs() > 0.051)
    return normal, f1, f2b, f2


def null_rates(df: pd.DataFrame):
    """Null hit rates from 2014-2018 symbol-years after one trimming pass; Bonferroni over pre-holdout symbol-years."""
    d = df[df.date < HOLDOUT]
    normal, f1, f2b, f2 = _fingerprint_parts(d)
    t = pd.DataFrame({"symbol": d.symbol, "year": d.date.dt.year, "n1": normal, "k1": f1, "n2": f2b, "k2": f2})
    t = t.groupby(["symbol", "year"]).sum().reset_index()
    nul = t[t.year.isin(NULL_YEARS)]
    p1, p2 = nul.k1.sum() / nul.n1.sum(), nul.k2.sum() / nul.n2.sum()
    thr = ALPHA / len(t)
    keep = (binom.sf(nul.k1 - 1, nul.n1, p1) >= thr) & (binom.sf(nul.k2 - 1, nul.n2, p2) >= thr)
    p1, p2 = nul[keep].k1.sum() / nul[keep].n1.sum(), nul[keep].k2.sum() / nul[keep].n2.sum()
    return t, float(p1), float(p2), float(thr)


def trailing_flag_reset(df: pd.DataFrame, p1: float, p2: float, thr: float) -> pd.Series:
    """Rolling ROLL-row fingerprint test using rows <= t only; windows restart after a suspension gap
    (eff_gap > 0), because a change of exchange always passes through one."""
    normal, f1, f2b, f2 = _fingerprint_parts(df)
    seg = (df.first_record | (df.eff_gap > 0)).cumsum()
    t = pd.DataFrame({"seg": seg, "n1": normal.astype(int), "k1": f1.astype(int), "n2": f2b.astype(int), "k2": f2.astype(int)})
    g = t.groupby("seg")
    r = {c: g[c].transform(lambda s: s.rolling(ROLL, min_periods=20).sum()) for c in ["n1", "k1", "n2", "k2"]}
    flag = ((binom.sf(r["k1"] - 1, r["n1"], p1) < thr) & (r["k1"] > 0)) | ((binom.sf(r["k2"] - 1, r["n2"], p2) < thr) & (r["k2"] > 0))
    return pd.Series(np.asarray(flag.fillna(False), bool), index=df.index)


def infer_transfers_pre_holdout(df: pd.DataFrame, verified: pd.DataFrame) -> pd.DataFrame:
    """Year-level fingerprint and last-hit -> next-gap transfer inference on data < 2024 only.
    Hits inside the 2021 temporary episode are ignored for symbols with a verified 2021 spell."""
    t, p1, p2, thr = null_rates(df)
    d = df[df.date < HOLDOUT]
    normal, f1, f2b, f2 = _fingerprint_parts(d)
    t["flag"] = ((binom.sf(t.k1 - 1, t.n1, p1) < thr) & (t.k1 > 0)) | ((binom.sf(t.k2 - 1, t.n2, p2) < thr) & (t.k2 > 0))
    v21 = set(verified[verified.spell_end.between(*EP2021)].symbol)
    H = d.loc[f1 | (f2 & ~d.ratio_step), ["symbol", "date"]]
    segstarts = d.loc[d.first_record | (d.eff_gap > 0), ["symbol", "date", "eff_gap"]]
    rows = []
    for s, g in t[t.flag].groupby("symbol"):
        h = H[(H.symbol == s) & H.date.dt.year.isin(set(g.year))]
        if s in v21:
            h = h[~h.date.between(*EP2021)]
        last = h.date.max() if len(h) else pd.NaT
        cand = segstarts[(segstarts.symbol == s) & (segstarts.date > last) & (segstarts.eff_gap > 0)].head(1) if pd.notna(last) else segstarts.iloc[0:0]
        rows.append({"symbol": s, "flagged_years": ",".join(map(str, sorted(set(g.year)))), "last_hit": last,
                     "hose_start_inferred": cand.date.iloc[0] if len(cand) else pd.NaT,
                     "gap_sessions": int(cand.eff_gap.iloc[0]) if len(cand) else np.nan,
                     "status": "TRANSFER_GAP_FOUND" if len(cand) else "NO_GAP_AFTER_LAST_HIT"})
    out = pd.DataFrame(rows)
    out.attrs.update({"null_f1": p1, "null_f2": p2, "bonferroni": thr, "n_symbol_years": int(len(t))})
    return out


def _spell_start_from_gap(d_sym: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp):
    g = d_sym[(d_sym.date >= lo) & (d_sym.date <= hi) & (d_sym.eff_gap > 0)]
    return g.date.iloc[0] if len(g) else pd.NaT


def build(df: pd.DataFrame, use_vnx: bool = True, use_verified: bool = True) -> tuple[pd.DataFrame, dict]:
    """Per-row status (aligned with df.index) and provenance tables."""
    ver = load_verified()
    st = np.full(len(df), "HOSE_assumed", dtype=object)
    lvl = np.full(len(df), 7)
    sym, date = df.symbol.to_numpy(), df.date
    pre = (date < HOLDOUT).to_numpy()

    def put(mask, status, level):
        m = mask & (lvl > level) & pre
        st[m] = status; lvl[m] = level

    _, p1, p2, thr = null_rates(df)
    trail = trailing_flag_reset(df, p1, p2, thr)
    put(trail.to_numpy(), "nonHOSE_inferred_trailing", 6)
    tr = infer_transfers_pre_holdout(df, ver)
    for r in tr[tr.status == "TRANSFER_GAP_FOUND"].itertuples():
        put((sym == r.symbol) & (date < r.hose_start_inferred).to_numpy(), "nonHOSE_inferred_transfer", 5)
    if use_vnx:
        V = vnx.load_all()
        cal = np.sort(df.date.unique())
        for rev, g in V.groupby("review"):
            i0 = np.searchsorted(cal, np.datetime64(g.eff_start.iloc[0]))
            w = ((date >= cal[i0]) & (date <= cal[min(i0 + VNX_WIN, len(cal)) - 1])).to_numpy()
            put(w & np.isin(sym, g[g.vnx_exchange == "HOSE"].symbol.to_numpy()), "HOSE_vnx", 4)
            put(w & np.isin(sym, g[g.vnx_exchange == "HNX"].symbol.to_numpy()), "nonHOSE_vnx", 3)
    vs_rows = []
    if use_verified:
        for r in ver.itertuples():
            ms = sym == r.symbol
            start = r.spell_start
            if pd.isna(start) and r.date_precision == "end_only":
                start = _spell_start_from_gap(df[ms], EP2021[0], r.spell_end)
            s0 = start if pd.notna(start) else pd.Timestamp("1900-01-01")
            non = ms & (date >= s0).to_numpy() & (date <= r.spell_end).to_numpy()
            nxt = ver[(ver.symbol == r.symbol) & (ver.spell_start > r.spell_end)].spell_start.min()
            hos = ms & (date > r.spell_end).to_numpy() & ((date < nxt).to_numpy() if pd.notna(nxt) else True)
            put(hos, "HOSE_verified", 2)
            m1 = non & pre; st[m1] = "nonHOSE_verified"; lvl[m1] = 1
            vs_rows.append({"symbol": r.symbol, "spell_start_used": start, "spell_end": r.spell_end,
                            "start_source": "record" if pd.notna(r.spell_start) else ("db_gap" if pd.notna(start) else "open (all earlier rows)"),
                            "rows_nonhose": int(non.sum()), "rows_hose_verified": int((hos & pre).sum())})
    st[~pre] = "holdout_not_classified"; lvl[~pre] = -1
    out = pd.DataFrame({"exch_status": st, "exch_level": lvl, "f_trailing_reset": trail.to_numpy()}, index=df.index)
    return out, {"inferred_transfers_pre_holdout": tr, "verified_spells_applied": pd.DataFrame(vs_rows),
                 "null": {"p1": p1, "p2": p2, "bonferroni": thr}}


def expanding_null(df: pd.DataFrame, year: int):
    """Fingerprint null rates and Bonferroni threshold from data strictly before 1 January of `year`
    (all earlier symbol-years, one trimming pass)."""
    d = df[df.date < pd.Timestamp(f"{year}-01-01")]
    normal, f1, f2b, f2 = _fingerprint_parts(d)
    t = pd.DataFrame({"symbol": d.symbol, "year": d.date.dt.year, "n1": normal, "k1": f1, "n2": f2b, "k2": f2})
    t = t.groupby(["symbol", "year"]).sum().reset_index()
    p1, p2 = t.k1.sum() / max(t.n1.sum(), 1), t.k2.sum() / max(t.n2.sum(), 1)
    thr = ALPHA / len(t)
    keep = (binom.sf(t.k1 - 1, t.n1, p1) >= thr) & (binom.sf(t.k2 - 1, t.n2, p2) >= thr)
    p1, p2 = t[keep].k1.sum() / max(t[keep].n1.sum(), 1), t[keep].k2.sum() / max(t[keep].n2.sum(), 1)
    return float(max(p1, 1e-6)), float(max(p2, 1e-6)), float(thr), int(len(t))


def build_strict(df: pd.DataFrame, use_vnx: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict real-time membership: only evidence available on the day.
    - verified records count from their publication date on (a transfer record documents the earlier
      venue only after the move, so it cannot exclude earlier rows);
    - VNX snapshots inside their effective window (published before it);
    - the trailing fingerprint with null rates and threshold re-estimated each year from earlier data;
    - no inferred-transfer level (it dates past venues from later data)."""
    ver = load_verified()
    ver["published"] = pd.to_datetime(ver.published)
    st = np.full(len(df), "HOSE_assumed", dtype=object); lvl = np.full(len(df), 7)
    sym, date = df.symbol.to_numpy(), df.date
    yr = date.dt.year.to_numpy()
    pre = (date < HOLDOUT).to_numpy()

    def put(mask, status, level):
        m = mask & (lvl > level) & pre
        st[m] = status; lvl[m] = level

    trail = np.zeros(len(df), bool); consts = []
    _ART_CACHE.clear()
    for Y in range(2010, 2024):
        p1, p2, thr, nsy = expanding_null(df, Y)
        f = trailing_flag_reset(df, p1, p2, thr).to_numpy()
        rows = (yr == Y) | ((Y == 2010) & (yr < 2010))
        trail[rows] = f[rows]
        consts.append({"applies_to_year": Y if Y > 2010 else "2009-2010", "null_f1": p1, "null_f2": p2, "bonferroni": thr, "symbol_years_used": nsy})
    put(trail, "nonHOSE_inferred_trailing_expanding", 6)
    V = vnx.load_all() if use_vnx else vnx.load_all().iloc[0:0]; cal = np.sort(df.date.unique())
    for rev, g in V.groupby("review"):
        i0 = np.searchsorted(cal, np.datetime64(g.eff_start.iloc[0]))
        w = ((date >= cal[i0]) & (date <= cal[min(i0 + VNX_WIN, len(cal)) - 1])).to_numpy()
        put(w & np.isin(sym, g[g.vnx_exchange == "HOSE"].symbol.to_numpy()), "HOSE_vnx", 4)
        put(w & np.isin(sym, g[g.vnx_exchange == "HNX"].symbol.to_numpy()), "nonHOSE_vnx", 3)
    for r in ver.itertuples():
        ms = sym == r.symbol
        start = r.spell_start
        if pd.isna(start) and r.date_precision == "end_only":
            start = _spell_start_from_gap(df[ms], EP2021[0], r.spell_end)
        s0 = start if pd.notna(start) else pd.Timestamp("1900-01-01")
        avail = (date >= r.published).to_numpy()
        non = ms & (date >= s0).to_numpy() & (date <= r.spell_end).to_numpy() & avail
        nxt = ver[(ver.symbol == r.symbol) & (ver.spell_start > r.spell_end)].spell_start.min()
        hos = ms & (date > r.spell_end).to_numpy() & ((date < nxt).to_numpy() if pd.notna(nxt) else True)
        put(hos, "HOSE_verified", 2)
        m1 = non & pre; st[m1] = "nonHOSE_verified"; lvl[m1] = 1
    st[~pre] = "holdout_not_classified"; lvl[~pre] = -1
    return pd.DataFrame({"exch_status": st, "exch_level": lvl}, index=df.index), pd.DataFrame(consts)
