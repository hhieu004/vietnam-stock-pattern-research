"""Adjustment-ratio diagnostics and a reconstructed, auditable adjustment factor.

CafeF gives raw OHLC + one adjusted close (backward adjusted to the download
date). r_t = adjusted_close/close is piecewise constant between corporate
actions, up to rounding of adjusted_close to `unit`. We:
  1. detect ratio steps that rounding cannot explain (z-score vs rounding bound);
  2. measure each step robustly as the difference of median log r on the
     intervals between steps (removes rounding noise);
  3. classify each step using two independent witnesses:
       - the exchange reference price implied by change_text (point-in-time);
       - whether the raw move is impossible without a corporate action, and the
         CafeF-adjusted move is plausible;
  4. build our own factor from accepted steps only; apply it to raw O/H/L/C.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ratio_steps(df: pd.DataFrame, unit: float, z_thr: float) -> pd.DataFrame:
    ok = (df.close > 0) & (df.adjusted_close > 0)
    lr = np.where(ok, np.log(df.adjusted_close.where(ok) / df.close.where(ok)), np.nan)
    df["log_ratio_cafef"] = lr
    prev_lr = np.r_[np.nan, lr[:-1]]
    prev_adj = np.r_[np.nan, df.adjusted_close.values[:-1]]
    first = df["first_record"].values
    prev_lr[first] = np.nan
    dlr = lr - prev_lr
    bound = 0.5 * unit / df.adjusted_close.values + 0.5 * unit / prev_adj
    z = dlr / bound
    df["ratio_dlr"] = dlr
    df["ratio_z"] = z
    df["ratio_step"] = np.abs(z) > z_thr
    return df


def robust_step_sizes(df: pd.DataFrame) -> pd.Series:
    """Step size at each detected step = median(log r) after - median(log r) before,
    medians taken over the whole interval between neighbouring steps (same symbol)."""
    step = df["ratio_step"].values
    seg = np.cumsum(step | df["first_record"].values)  # interval id changes at each step or new symbol
    med = pd.Series(df["log_ratio_cafef"].values).groupby(seg).transform("median").values
    prev_med = np.r_[np.nan, med[:-1]]
    out = np.where(step, med - prev_med, np.nan)
    return pd.Series(out, index=df.index)


def valley_tolerance(x: np.ndarray, lo: float = -6, hi: float = 0.5, step: float = 0.25) -> float:
    """Minimum of the histogram of log10(x) between its two highest modes."""
    v = np.log10(np.clip(x[np.isfinite(x)], 1e-6, None))
    edges = np.arange(lo, hi + step, step)
    h, _ = np.histogram(v, edges)
    hs = np.convolve(h, np.ones(3) / 3, mode="same")
    order = np.argsort(hs)[::-1]
    p1 = order[0]
    # second mode at least 1 decade away
    p2 = next(i for i in order[1:] if abs(i - p1) * step >= 1.0)
    a, b = sorted((p1, p2))
    valley = a + int(np.argmin(hs[a:b + 1]))
    return float(10 ** (edges[valley] + step / 2))


def classify_steps(df: pd.DataFrame, tol_ref: float, plausible_edge_pct: np.ndarray, tol_pp: float) -> pd.DataFrame:
    """Returns the event table. plausible_edge_pct: per-row max plausible |move| (%) for that row."""
    ev = df.loc[df["ratio_step"], ["symbol", "date", "di", "close", "prev_close", "adjusted_close", "prev_adjusted_close",
                                   "ref_price", "ct_pct", "volume_match", "eff_gap", "gap_sessions"]].copy()
    ev["dlr_cafef"] = df.loc[ev.index, "ratio_dlr"]
    ev["dlr_robust"] = df.loc[ev.index, "ratio_dlr_robust"]
    ev["lraw"] = np.log(ev.close / ev.prev_close)
    ev["ladj_cafef"] = ev.lraw + ev.dlr_cafef
    ev["lrefgap"] = np.log(ev.ref_price / ev.prev_close)
    ev["ref_mismatch"] = (ev.lrefgap + ev.dlr_cafef).abs()
    lim = (plausible_edge_pct[df.index.get_indexer(ev.index)] + tol_pp) / 100.0
    ev["plausible_limit"] = lim
    within = lambda x: np.abs(np.expm1(x)) <= lim  # simple-return comparison, symmetric up/down
    ref_ok = ev.ref_mismatch <= tol_ref
    adj_ok = within(ev.ladj_cafef)
    raw_impossible = ~within(ev.lraw)
    ref_move = ev.lrefgap.abs() > tol_ref
    ladj_ref = ev.lraw - ev.lrefgap
    ev["ladj_ref"] = ladj_ref
    ref_plausible = ref_move & within(ladj_ref) & (ev.lrefgap < 0) & (df.loc[ev.index, "ct_abs"] != 0)
    reset = ev.eff_gap > 0
    cls = np.select(
        [ev.dlr_cafef <= 0, ref_ok, adj_ok & raw_impossible, ~adj_ok & ref_plausible, adj_ok, reset],
        ["NEGATIVE_STEP", "REF_CONFIRMED", "RAW_CONFIRMED", "REF_OVERRIDE", "UNCONFIRMED_PLAUSIBLE", "AFTER_GAP_UNVERIFIABLE"],
        default="REJECTED_BREAK")
    ev["event_class"] = cls
    ev["accepted"] = np.isin(cls, ["REF_CONFIRMED", "RAW_CONFIRMED", "REF_OVERRIDE", "UNCONFIRMED_PLAUSIBLE", "AFTER_GAP_UNVERIFIABLE"])
    # factor step used by our reconstruction: exchange reference when it confirms or overrides
    # (point-in-time information), otherwise CafeF's robust step.
    ev["factor_step"] = np.where(np.isin(cls, ["REF_CONFIRMED", "REF_OVERRIDE"]), -ev.lrefgap, ev.dlr_robust)
    ev["implied_factor_k"] = np.exp(-ev.factor_step)  # raw price multiplier at ex-date (k<1 = dilution)
    return ev


def reconstruct_factor(df: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """log F_t = - sum of accepted steps strictly after t (same symbol). F_last = 1."""
    step = np.zeros(len(df))
    acc = ev[ev.accepted]
    step[df.index.get_indexer(acc.index)] = acc.factor_step.values
    s = pd.Series(step)
    # reverse cumulative sum within symbol, excluding current row
    rev = s[::-1].groupby(df["symbol"].values[::-1]).cumsum()[::-1]
    df["log_factor"] = -(rev.values - step)
    # residual vs CafeF: should be constant within symbol where both agree
    df["cafef_residual"] = df["log_ratio_cafef"] - df["log_factor"]
    last_res = df.groupby("symbol")["cafef_residual"].transform("last")
    df["cafef_residual_dev"] = df["cafef_residual"] - last_res
    return df


def redate_rejected(df: pd.DataFrame, ev: pd.DataFrame, limit: float, window: int) -> pd.DataFrame:
    """A rejected CafeF step at date e whose magnitude explains a level break / unexplained
    jump of the same symbol within +-window records is treated as the same corporate action
    recorded on the wrong date: the factor is moved to the jump row (class REDATED)."""
    ev = ev.copy()
    ev["redated_to"] = pd.NaT
    ev["offset_records"] = np.nan
    jumps = df.index[df.move_class.isin([3, 5]).values]
    if not len(jumps):
        return ev
    lraw = np.log(df.close / df.prev_close)
    new_rows = []
    for idx, e in ev[ev.event_class == "REJECTED_BREAK"].iterrows():
        cand = jumps[(jumps >= idx - window) & (jumps <= idx + window)]
        cand = [j for j in cand if df.symbol.iat[j] == e.symbol and j != idx]
        best = None
        for j in cand:
            if abs(np.expm1(lraw.iat[j] + e.dlr_robust)) <= limit:
                if best is None or abs(j - idx) < abs(best - idx):
                    best = j
        if best is not None:
            ev.loc[idx, "event_class"] = "REDATED_FROM"
            ev.loc[idx, "accepted"] = False
            ev.loc[idx, "redated_to"] = df.date.iat[best]
            r = ev.loc[idx].copy()
            r["date"], r["di"] = df.date.iat[best], df.di.iat[best]
            r["event_class"], r["accepted"], r["factor_step"] = "REDATED", True, e.dlr_robust
            r["lraw"] = lraw.iat[best]
            r["redated_to"] = pd.NaT
            r["offset_records"] = best - idx
            new_rows.append((best, r))
    for j, r in new_rows:
        ev.loc[j] = r
    return ev.sort_index()
