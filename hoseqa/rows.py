"""Row-level structural checks, tradability classes, batch-error days and the
sequential (point-in-time) price-consistency pass."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binom

EPS = 1e-7


def structural_flags(df: pd.DataFrame) -> pd.DataFrame:
    p = df[["close", "adjusted_close", "open", "high", "low"]]
    df["f_nonpositive_close"] = (df.close <= 0) | (df.adjusted_close <= 0)
    df["f_nonpositive_ohl"] = (df.open <= 0) | (df.high <= 0) | (df.low <= 0)
    df["f_high_lt_low"] = df.high < df.low
    df["f_close_outside_hl"] = (df.close > df.high + EPS) | (df.close < df.low - EPS)
    df["f_open_outside_hl"] = (df.open > df.high + EPS) | (df.open < df.low - EPS)
    df["f_change_text_unparsed"] = df.ct_abs.isna()
    # tradability (matching session). Zero volume is information (illiquidity), not missing data;
    # but price fields on such rows are NOT trade prices (98.9% equal previous close = reference carry).
    df["is_traded"] = df.volume_match > 0
    df["f_no_trade"] = (df.volume_match == 0) & (df.volume_deal == 0)
    df["f_deal_only"] = (df.volume_match == 0) & (df.volume_deal > 0)
    g = df.groupby("symbol", sort=False)
    same = df.is_traded & ~df.first_record & (df.gap_sessions == 0)
    for c in ["open", "high", "low", "close", "volume_match", "value_match"]:
        same &= df[c].values == g[c].shift(1).values
    df["f_stale_identical"] = same
    return df


def batch_days(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Days on which an OHLC-consistency error type is far more frequent than its pooled rate."""
    n_days = df.di.nunique()
    out = []
    per_day_n = df.groupby("date").size()
    for f in ["f_high_lt_low", "f_close_outside_hl", "f_open_outside_hl", "f_nonpositive_ohl"]:
        sub = df.is_traded  # errors counted on traded rows only (no-trade rows carry reference prices)
        k = df[df[f] & sub].groupby("date").size()
        if k.empty:
            continue
        p0 = (df[f] & sub).sum() / sub.sum()
        n = per_day_n.reindex(k.index)
        pv = pd.Series(binom.sf(k - 1, n, p0), index=k.index)
        sig = k[pv < alpha / n_days]
        for d, kk in sig.items():
            out.append({"date": d, "check": f, "n_errors": int(kk), "n_rows": int(n[d]), "pooled_rate": p0,
                        "pvalue": float(pv[d])})
    return pd.DataFrame(out, columns=["date", "check", "n_errors", "n_rows", "pooled_rate", "pvalue"])


def sequential_price_pass(df: pd.DataFrame, daily_limit: np.ndarray, hose_limit: np.ndarray,
                          ref_move: np.ndarray) -> pd.DataFrame:
    """Walk each symbol forward in time; the decision at row t uses rows <= t, except the
    retrospective spike/level disambiguation which looks at the next traded row (QA only;
    a live scanner must treat such a row as UNCONFIRMED on day t).

    Two witnesses of the day's move:
      m1 = log move of factor-adjusted close vs the last good traded close;
      m2 = log(close / exchange reference price) from change_text (NaN when unavailable or
           when the reference is not corporate-action adjusted on that row).
    Exchange price limits are defined on m2; m1 is what a close-to-close holder earns.
      class 0 OK; 1 NONHOSE_BAND_MOVE (both beyond the HOSE band, within plausible limit);
      2 SUSPECT_PRINT (both beyond the plausible limit, next row reverts);
      3 LEVEL_BREAK (both beyond plausible limit, next row confirms the new level);
      4 REFERENCE_RESET context (first record / after effective gap; no band test);
      5 JUMP_EXPLAINED_BY_REF (m1 beyond plausible limit, m2 within: a corporate action
        missing from CafeF, or an average-price reference regime; return kept, not usable).
    Limits are simple-return fractions, compared symmetrically for up and down moves.
    """
    up_d, dn_d = np.log1p(daily_limit), np.log1p(-daily_limit)
    up_h, dn_h = np.log1p(hose_limit), np.log1p(-hose_limit)
    sym = df.symbol.values
    c = np.where(df.close.values > 0, df.close.values, np.nan)
    lc = np.log(c) + df.log_factor.values
    traded = df.is_traded.values & np.isfinite(lc) & ~df.f_nonpositive_close.values
    reset = df.first_record.values | (df.eff_gap.values > 0)
    di = df.di.values
    n = len(df)
    ret = np.full(n, np.nan)
    span = np.zeros(n, dtype=np.int32)
    cls = np.zeros(n, dtype=np.int8)
    reset_since = np.zeros(n, dtype=bool)

    def beyond(x, up, dn, k):
        return x > up[k] or x < dn[k]

    start = 0
    while start < n:
        end = start
        while end < n and sym[end] == sym[start]:
            end += 1
        last = -1
        pending_reset = False
        i = start
        while i < end:
            if reset[i]:
                pending_reset = True
            if not traded[i]:
                i += 1
                continue
            if last < 0:
                last, cls[i], pending_reset = i, 4, False
                i += 1
                continue
            m1 = lc[i] - lc[last]
            if pending_reset:
                ret[i], span[i], cls[i], reset_since[i] = m1, di[i] - di[last], 4, True
                last, pending_reset = i, False
                i += 1
                continue
            m2 = ref_move[i] if np.isfinite(ref_move[i]) else m1
            b1, b2 = beyond(m1, up_d, dn_d, i), beyond(m2, up_d, dn_d, i)
            if b1 and b2:
                j = i + 1
                while j < end and not traded[j]:
                    j += 1
                if j < end and not reset[j] and not beyond(lc[j] - lc[i], up_d, dn_d, j) and beyond(lc[j] - lc[last], up_d, dn_d, j):
                    cls[i] = 3
                    last = i
                else:
                    cls[i] = 2
                i += 1
                continue
            ret[i], span[i] = m1, di[i] - di[last]
            if b1:
                cls[i] = 5
            elif beyond(m1, up_h, dn_h, i) and beyond(m2, up_h, dn_h, i):
                cls[i] = 1
            last = i
            i += 1
        start = end
    df["ret_log"] = ret
    df["ret_span_sessions"] = span
    df["ret_after_reset"] = reset_since
    df["move_class"] = cls
    return df
