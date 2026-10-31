"""Point-in-time state features on the research panel (universe = exchange membership v2).

Scales are not chosen by hand: LOOKBACKS are the median trough-to-peak durations of directional-change
up-swings in the Discovery years (2009-10..2018-12, end-confirmed before 2019): 6 sessions at the
smallest absolute scale with stable counts (5%), and 22/43/67/105/146 sessions at the volatility
scales 4/6/8/12/16 sigma (outputs/phase1b/events/dv_base, recomputed in scripts/phase2a_dataset.py).
LONG = 2 x the longest lookback, used only for distance-from-extreme features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hoseevents import panel as P
from . import kern as K

LOOKBACKS = (6, 22, 43, 67, 105, 146)
LONG = 292
DC_K = 4.0            # smallest volatility scale studied in Phase 1 (state tracker only)
BAND_SWITCH = pd.Timestamp("2013-01-16")   # HOSE 5% -> 7% (Phase 0 change point)


def build_daily(df: pd.DataFrame, in_universe: pd.Series):
    """Return (panel, daily feature DataFrame aligned with panel rows, market series by session)."""
    p = P.build_panel(df, "pit_universe", end=P.V_END, pit_flag=~in_universe)
    d = p.df
    seg = p.seg; r = p.r
    start = K.seg_bounds(seg)
    x = pd.Series(r).groupby(seg).cumsum().to_numpy()
    di = d.di.to_numpy(np.int64)
    fr = d.frame_row.to_numpy()
    val = np.nan_to_num(d.value_match.to_numpy(float), nan=0.0)
    lval = np.log(val + 1e-4)
    raw_close = df.close.to_numpy()[fr]
    ct = df.ct_pct.to_numpy()[fr]
    edge = np.where(d.date.to_numpy() < np.datetime64(BAND_SWITCH), 5.0, 7.0)
    ceil_flag = ct >= edge - 0.5
    floor_flag = ct <= -(edge - 0.5)
    nday = int(df.di.max()) + 2
    one = d.ret_span_sessions.to_numpy() == 1
    mk = pd.Series(r[one]).groupby(di[one]).mean()
    Mday = np.zeros(nday); Mday[mk.index.values + 1] = mk.values; Mday = np.cumsum(Mday)
    Mrow = Mday[di + 1]
    sig = P.pit_vol(p)                     # EWMA, returns strictly before t; NaN in warm-up
    F = {"symbol": d.symbol.to_numpy(), "date": d.date.to_numpy(), "di": di, "seg": seg, "frame_row": fr,
         "x": x, "r": r, "sigma_pit": sig, "log_raw_price": np.log(raw_close), "log_value": lval}
    absr = np.abs(r)
    for L in LOOKBACKS:
        ret = K.lag_diff(x, start, L)
        mret = K.lag_diff(Mrow, start, L)
        F[f"ret_{L}"] = ret
        F[f"rel_{L}"] = ret - mret
        F[f"mkt_{L}"] = mret
        F[f"vol_{L}"] = K.roll_std(r, start, L)
        F[f"liq_{L}"] = K.roll_mean(lval, start, L)
        F[f"upval_{L}"] = K.roll_upshare(r, val, start, L)
        F[f"pvcorr_{L}"] = K.roll_corr(absr, lval, start, L)
        mx, mn = K.roll_max_min(x, start, L)
        F[f"range_{L}"] = mx - mn
        F[f"ceil_{L}"] = K.roll_count(ceil_flag, start, L)
        F[f"floor_{L}"] = K.roll_count(floor_flag, start, L)
    mx, mn = K.roll_max_min(x, start, LONG)
    F["dist_high_long"] = x - mx
    F["dist_low_long"] = x - mn
    F["beta_146"] = K.roll_beta(r, p.mkt, start, 146)
    theta = DC_K * sig
    mode, runup, drawdn, age = K.dc_state(x, seg, theta)
    F["dc_mode"] = mode.astype(float)
    F["dc_runup_z"] = runup / sig
    F["dc_drawdn_z"] = drawdn / sig
    F["dc_age"] = age
    F["hist_rows"] = (np.arange(len(x)) - start + 1).astype(float)
    out = pd.DataFrame(F)
    # derived ratios (still trailing)
    out["vol_contr_6_67"] = out.vol_6 / out.vol_67
    out["vol_contr_22_146"] = out.vol_22 / out.vol_146
    out["range_comp_22"] = out.range_22 / (out.vol_146 * np.sqrt(22))
    out["range_comp_67"] = out.range_67 / (out.vol_146 * np.sqrt(67))
    out["liq_trans_6_67"] = out.liq_6 - out.liq_67
    out["liq_trans_22_146"] = out.liq_22 - out.liq_146
    # cross-sectional, same-day only (PIT): liquidity rank, breadth
    out["liq_rank_67"] = out.groupby("di").liq_67.rank(pct=True)
    ok = out.ret_22.notna()
    br = out[ok].groupby("di").ret_22.apply(lambda v: float((v > 0).mean()) if len(v) >= 50 else np.nan)
    out["breadth_22"] = out.di.map(br)
    return p, out, Mday


# structure candidates: shape of the recent path, volume-price relations, liquidity transitions, causal DC state
STRUCTURE = ["vol_contr_6_67", "vol_contr_22_146", "range_comp_22", "range_comp_67", "liq_trans_6_67", "liq_trans_22_146",
             "upval_22", "upval_67", "pvcorr_22", "pvcorr_67", "dist_high_long", "dist_low_long", "dc_mode", "dc_runup_z",
             "dc_drawdn_z", "dc_age", "ceil_22", "ceil_67", "floor_22"]
# baselines the structures must beat: market regime, liquidity, simple momentum at every lookback, volatility, price level
BASELINE = {
    "regime": ["mkt_22", "mkt_67", "mkt_146", "breadth_22", "beta_146"],
    "liquidity": ["liq_rank_67", "liq_67"],
    "momentum": [f"rel_{L}" for L in LOOKBACKS],
    "volatility": ["vol_22", "vol_67"],
    "price": ["log_raw_price"],
}
DATE_LEVEL = ["mkt_22", "mkt_67", "mkt_146", "breadth_22"]
