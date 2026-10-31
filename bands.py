"""Empirical discovery of daily price-limit bands from the data itself.

Price limits create a 'pile-up' of observations just below the limit and a cliff
above it. We locate such pile-ups in the histogram of |change vs reference| (%),
without assuming any exchange rule, then:
  * keep peaks that recur in >= min_years calendar years (regular bands),
  * measure for each band the share of hits on 'reference-reset' rows (first
    record / after an effective gap) -> separates first-day bands from daily bands,
  * pick, per month, the dominant daily band (= band of the majority venue).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def find_peaks_ratio(a: np.ndarray, step: float, lo: float = 2.0, hi: float = 45.0, win: float = 1.0,
                     ratio: float = 5.0, minc: int = 10, ex: int = 2) -> list[dict]:
    edges = np.round(np.arange(lo, hi + step, step), 6)
    h, _ = np.histogram(a, edges)
    w = int(round(win / step))
    out = []
    for i in range(len(h)):
        below = h[max(0, i - w):max(0, i - ex)]
        above = h[i + ex + 1:i + w + 1]
        nb = np.r_[below, above]
        bg = float(np.median(nb)) if len(nb) else 0.0
        if h[i] < minc or h[i] < ratio * max(bg, 1.0) or h[i] != h[max(0, i - ex):i + ex + 1].max():
            continue
        mb = float(np.median(below)) if len(below) else 0.0
        ma = float(np.median(above)) if len(above) else 0.0
        out.append({"bin_lo": float(edges[i]), "bin_hi": float(edges[i + 1]), "count": int(h[i]),
                    "ratio_bg": h[i] / max(bg, 1.0), "median_below": mb, "median_above": ma,
                    # a limit has a continuous mass below it and (much) less above it
                    "cliff": (mb >= 1.0) and (ma <= 0.5 * mb)})
    return out


def discover_bands(df: pd.DataFrame, step: float, ratio: float, minc: int, min_years: int) -> dict:
    a = df["ct_pct"].abs()
    years = df["date"].dt.year
    per_year = []
    for y in sorted(years.unique()):
        for p in find_peaks_ratio(a[years == y].dropna().values, step, ratio=ratio, minc=minc):
            p["year"] = int(y)
            per_year.append(p)
    py = pd.DataFrame(per_year)
    py = py[py.cliff].copy()
    # cluster peaks across years (bins within 0.2 pp belong to the same band)
    py = py.sort_values("bin_lo")
    cid, last = [], -9.0
    for v in py.bin_lo:
        if v - last > 0.2:
            cid.append((cid[-1] + 1) if cid else 0)
        else:
            cid.append(cid[-1])
        last = v
    py["cluster"] = cid
    bands = []
    for c, g in py.groupby("cluster"):
        ny = g.year.nunique()
        if ny < min_years:
            continue
        top = g.sort_values("count").iloc[-1]
        bands.append({"cluster": int(c), "band_edge": float(g.bin_hi.max()), "peak_bin_lo": float(g.bin_lo.min()),
                      "peak_bin_hi": float(g.bin_hi.max()), "n_years": int(ny),
                      "years": ",".join(map(str, sorted(g.year.unique()))), "peak_count_max": int(top["count"])})
    bands = pd.DataFrame(bands).sort_values("band_edge").reset_index(drop=True)
    # first-day share: rows whose reference may have been reset
    reset = (df["first_record"] | (df["eff_gap"] > 0)).values
    fd = []
    for _, b in bands.iterrows():
        m = ((a >= b.peak_bin_lo) & (a < b.peak_bin_hi)).values
        fd.append(reset[m].mean() if m.any() else np.nan)
        bands.loc[_, "n_hits"] = int(m.sum())
    bands["reset_share"] = fd
    bands["kind"] = np.where(bands.reset_share >= 0.5, "reference_reset_band", "daily_band")
    bands["label_pct"] = np.round(bands.band_edge * 2) / 2  # display only
    return {"peaks_per_year": py, "bands": bands}


def monthly_dominant_band(df: pd.DataFrame, bands: pd.DataFrame) -> pd.DataFrame:
    a = df["ct_pct"].abs()
    ym = df["date"].dt.to_period("M")
    daily = bands[bands.kind == "daily_band"]
    cnt = {}
    for _, b in daily.iterrows():
        cnt[b.band_edge] = ((a >= b.peak_bin_lo) & (a < b.peak_bin_hi)).groupby(ym).sum()
    t = pd.DataFrame(cnt)
    out = pd.DataFrame({"month": t.index.astype(str), "dominant_band_edge": t.idxmax(axis=1).values,
                        "hits_dominant": t.max(axis=1).values})
    for c in t.columns:
        out[f"hits_{c:g}"] = t[c].values
    return out


def hose_band_changepoint(df: pd.DataFrame, bands: pd.DataFrame) -> dict:
    """Single structural break between the two most-hit daily bands (majority venue).

    Daily counts of limit-like hits in band A vs band B; the split day maximises the
    two-segment binomial log-likelihood. LR statistic vs. no break is reported.
    If only one daily band dominates, no break is returned.
    """
    daily = bands[bands.kind == "daily_band"].sort_values("n_hits", ascending=False)
    if len(daily) < 2:
        return {"bands": [float(daily.band_edge.iloc[0])], "break_date": None}
    A, B = daily.iloc[0], daily.iloc[1]
    a = df["ct_pct"].abs()
    ha = ((a >= A.peak_bin_lo) & (a < A.peak_bin_hi)).groupby(df["date"]).sum()
    hb = ((a >= B.peak_bin_lo) & (a < B.peak_bin_hi)).groupby(df["date"]).sum()
    t = pd.DataFrame({"a": ha, "b": hb}).sort_index()
    ca, cb = t.a.cumsum().values, t.b.cumsum().values
    TA, TB = ca[-1], cb[-1]

    def ll(x, y):
        n = x + y
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(n > 0, x / n, 0.5)
            return np.nan_to_num(x * np.log(np.where(p > 0, p, 1)) + y * np.log(np.where(p < 1, 1 - p, 1)))

    l1 = ll(ca[:-1], cb[:-1]) + ll(TA - ca[:-1], TB - cb[:-1])
    k = int(np.argmax(l1))
    l0 = float(ll(np.array([TA]), np.array([TB]))[0])
    before_a = ca[k] / max(ca[k] + cb[k], 1)
    after_a = (TA - ca[k]) / max(TA - ca[k] + TB - cb[k], 1)
    first, second = (A, B) if before_a > after_a else (B, A)
    return {"bands": [float(first.band_edge), float(second.band_edge)],
            "break_date": str(pd.Timestamp(t.index[k + 1]).date()),
            "lr_stat": float(2 * (l1[k] - l0)),
            "share_first_band_before": float(max(before_a, 1 - before_a)),
            "share_second_band_after": float(max(after_a, 1 - after_a))}


def band_tolerance(df: pd.DataFrame, band_edge_row: np.ndarray, step: float, exclude: np.ndarray) -> dict:
    """Excess of |raw close-to-close move| over the HOSE band on limit-hit rows whose exchange
    reference equals the previous close (pure tick-rounding effect). q99.9 of the excess."""
    a = df["ct_pct"].abs().values
    pc = df["prev_close"].values
    same_ref = np.abs(df["ref_price"].values / pc - 1) < 1e-3
    hit = (a >= band_edge_row - 2 * step) & (a < band_edge_row) & (pc > 0) & (df["gap_sessions"].values == 0) & ~exclude & same_ref
    r = np.abs(df["close"].values[hit] / pc[hit] - 1) * 100
    exc = r - band_edge_row[hit]
    q = np.nanquantile(exc, [0.5, 0.99, 0.999])
    return {"tol_pp": float(max(step, q[2])), "n_hits": int(hit.sum()), "excess_q50": float(q[0]),
            "excess_q99": float(q[1]), "excess_q999": float(q[2])}
