"""Build research path panels from the QA layer, with explicit variants for sensitivity runs.

A panel row = a traded row with a usable traded-to-traded return. No-trade rows are skipped
(not path breaks: the next traded return spans them). The path breaks at traded rows whose
return is unusable, at excluded universe rows, and at symbol changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D_END = pd.Timestamp("2019-01-01")
V_END = pd.Timestamp("2024-01-01")
HOLDOUT_START = V_END  # 2024-01-01 .. 2026-10-27 is the locked final holdout

VARIANTS = {
    "base": "usable returns; non-HOSE symbol-years (year-level, Phase 0) excluded; reconstructed factor",
    "pit_universe": "as base, universe exclusion by the point-in-time rolling regime flag",
    "incl_nonhose": "as base, non-HOSE symbol-years kept",
    "ca_drop_A03": "as base, the 1,214 unconfirmed CafeF steps NOT applied (raw move kept on those rows)",
    "ca_mask_A03": "as base, returns on unconfirmed-step rows treated as unusable (path break)",
    "cafef_adj": "as base rows, but returns from CafeF adjusted_close (naive basis)",
}


@dataclass
class Panel:
    df: pd.DataFrame          # one row per panel row (symbol, date, di, r, seg, grp, ...)
    r: np.ndarray             # log return of the row (traded-to-traded)
    seg: np.ndarray           # path segment id
    gstart: np.ndarray        # surrogate groups (symbol-year) start rows
    glen: np.ndarray
    mkt: np.ndarray           # equal-weight market log increment over the row's span
    variant: str


def load_frame() -> pd.DataFrame:
    return pd.read_pickle(ROOT / "outputs/_qa_frame.pkl")


def _events(df):
    ev = pd.read_csv(ROOT / "outputs/adj_events.csv", parse_dates=["date"])
    key = pd.Series(df.index, index=pd.MultiIndex.from_arrays([df.symbol, df.date]))
    ev["row"] = key.reindex(pd.MultiIndex.from_arrays([ev.symbol, ev.date])).values
    return ev


def build_panel(df: pd.DataFrame, variant: str = "base", start=None, end=D_END, pit_flag: pd.Series | None = None) -> Panel:
    assert variant in VARIANTS, variant
    if end is None or pd.Timestamp(end) > HOLDOUT_START:
        raise ValueError("research panels may not include the locked holdout (>= 2024-01-01)")
    d = df
    r = d.ret_log.to_numpy(copy=True)
    ok = d.usable_return.to_numpy(copy=True)
    if variant in ("ca_drop_A03", "ca_mask_A03"):
        ev = _events(df)
        a3 = ev[ev.event_class == "UNCONFIRMED_PLAUSIBLE"]
        rows = a3.row.values.astype(int)
        if variant == "ca_drop_A03":
            r[rows] = r[rows] - a3.factor_step.values  # remove the step: raw move on the ex-row
        else:
            ok[rows] = False
    if variant == "cafef_adj":
        # returns from CafeF adjusted_close, traded row to previous traded row of the symbol
        la = pd.Series(np.where(d.is_traded, np.log(d.adjusted_close.where(d.adjusted_close > 0)), np.nan), index=d.index)
        prev_traded = la.groupby(d.symbol).transform(lambda x: x.ffill().shift(1))
        r = np.where(ok, (la - prev_traded).to_numpy(), np.nan)
    if variant == "incl_nonhose":
        excl = np.zeros(len(d), bool)
    elif variant == "pit_universe":
        excl = pit_flag.to_numpy(bool)
    else:
        excl = d.f_nonhose_year.to_numpy(bool)
    win = np.ones(len(d), bool)
    if start is not None:
        win &= (d.date >= start).to_numpy()
    if end is not None:
        win &= (d.date < end).to_numpy()
    use = ok & ~excl & win & np.isfinite(r)
    keep = (d.is_traded.to_numpy() & win) | use          # traded rows can break the path
    sub = d.loc[keep, ["symbol", "date", "di", "ret_span_sessions", "value_match", "ct_pct", "move_class"]].copy()
    use_k = use[keep]
    sym = sub.symbol.to_numpy()
    brk = (~use_k) | np.r_[True, sym[1:] != sym[:-1]]
    sub["seg"] = np.cumsum(brk)
    sub["r"] = r[keep]
    sub = sub[use_k].reset_index(names="frame_row")
    # surrogate groups: symbol-year (contiguous because rows are sorted by symbol, date)
    gkey = sub.symbol + "_" + sub.date.dt.year.astype(str)
    gid = pd.factorize(gkey)[0]
    sub["grp"] = gid
    starts = np.r_[0, np.where(np.diff(gid) != 0)[0] + 1]
    lens = np.diff(np.r_[starts, len(sub)])
    # equal-weight market proxy from the same panel: mean 1-session return per session
    one = sub[sub.ret_span_sessions == 1]
    mk = one.groupby("di").r.mean()
    M = np.zeros(int(df.di.max()) + 2)
    M[mk.index.values + 1] = mk.values
    M = np.cumsum(M)
    dv = sub.di.to_numpy(); sp = sub.ret_span_sessions.to_numpy()
    mkt = M[dv + 1] - M[dv + 1 - sp]
    return Panel(sub, sub.r.to_numpy(float), sub.seg.to_numpy(np.int64), starts.astype(np.int64), lens.astype(np.int64), mkt, variant)


def pit_vol(p: Panel, halflife: float = 60.0, warmup: int = 20) -> np.ndarray:
    """EWMA volatility per path segment from returns strictly before the row (point-in-time).
    The first `warmup` rows of a segment get NaN (no z-score)."""
    lam = 0.5 ** (1.0 / halflife)
    r, seg = p.r, p.seg
    out = np.full(len(r), np.nan)
    return _pit_vol(r, seg, lam, warmup, out)


from numba import njit  # noqa: E402


@njit(cache=True)
def _pit_vol(r, seg, lam, warmup, out):
    n = len(r)
    i = 0
    while i < n:
        s = seg[i]; j = i
        while j < n and seg[j] == s:
            j += 1
        v = 0.0; c = 0
        for t in range(i, j):
            if c >= warmup:
                out[t] = np.sqrt(v)
            x = r[t] * r[t]
            if c < warmup:
                v = (v * c + x) / (c + 1)
            else:
                v = lam * v + (1 - lam) * x
            c += 1
        i = j
    return out


def strata(p: Panel, df: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time strata per panel row: year, market regime (trailing 250-session EW market
    log return, terciles over the panel), liquidity (trailing 60-row median traded value, daily
    cross-sectional tercile)."""
    s = pd.DataFrame({"year": p.df.date.dt.year.values})
    # market regime from trailing cumulative proxy
    one = p.df[p.df.ret_span_sessions == 1]
    mk = one.groupby("di").r.mean()
    full = pd.Series(0.0, index=np.arange(int(df.di.max()) + 1)); full.loc[mk.index] = mk.values
    trail = full.rolling(250, min_periods=120).sum().shift(1)
    mr = trail.reindex(p.df.di.values).to_numpy()
    q = np.nanquantile(mr, [1 / 3, 2 / 3])
    s["mkt_trail"] = mr
    s["regime"] = np.where(np.isnan(mr), "na", np.where(mr < q[0], "down", np.where(mr < q[1], "flat", "up")))
    # liquidity: trailing median traded value (bn VND) over previous 60 panel rows of the symbol
    v = p.df.groupby("symbol").value_match.transform(lambda x: x.rolling(60, min_periods=20).median().shift(1))
    rk = v.groupby(p.df.di.values).rank(pct=True)
    s["liq"] = np.where(rk.isna(), "na", np.where(rk < 1 / 3, "low", np.where(rk < 2 / 3, "mid", "high")))
    s["regime_cut_lo"], s["regime_cut_hi"] = q[0], q[1]
    return s
