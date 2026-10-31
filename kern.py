"""Numba kernels. Every rolling quantity at row t uses rows of the SAME path segment with index <= t
(trailing, inclusive of t, because features are taken at the close of t). Rows without enough
history in the segment are NaN — there is no full-sample fallback anywhere."""
import numpy as np
from numba import njit


@njit(cache=True)
def seg_bounds(seg):
    n = len(seg)
    start = np.empty(n, np.int64)
    s = 0
    for i in range(n):
        if i > 0 and seg[i] != seg[i - 1]:
            s = i
        start[i] = s
    return start


@njit(cache=True)
def lag_diff(x, start, L):
    """x[t] - x[t-L] within segment."""
    n = len(x); out = np.full(n, np.nan)
    for t in range(n):
        if t - L >= start[t]:
            out[t] = x[t] - x[t - L]
    return out


@njit(cache=True)
def roll_std(r, start, L):
    n = len(r); out = np.full(n, np.nan)
    for t in range(n):
        a = t - L + 1
        if a >= start[t]:
            s = 0.0; ss = 0.0
            for u in range(a, t + 1):
                s += r[u]; ss += r[u] * r[u]
            m = s / L
            v = ss / L - m * m
            out[t] = np.sqrt(v) if v > 0 else 0.0
    return out


@njit(cache=True)
def roll_mean(v, start, L):
    n = len(v); out = np.full(n, np.nan)
    for t in range(n):
        a = t - L + 1
        if a >= start[t]:
            s = 0.0
            for u in range(a, t + 1):
                s += v[u]
            out[t] = s / L
    return out


@njit(cache=True)
def roll_max_min(x, start, L):
    n = len(x); mx = np.full(n, np.nan); mn = np.full(n, np.nan)
    for t in range(n):
        a = t - L + 1
        if a >= start[t]:
            hi = x[a]; lo = x[a]
            for u in range(a + 1, t + 1):
                if x[u] > hi: hi = x[u]
                if x[u] < lo: lo = x[u]
            mx[t] = hi; mn[t] = lo
    return mx, mn


@njit(cache=True)
def roll_upshare(r, val, start, L):
    """share of traded value on up days over the last L rows."""
    n = len(r); out = np.full(n, np.nan)
    for t in range(n):
        a = t - L + 1
        if a >= start[t]:
            up = 0.0; tot = 0.0
            for u in range(a, t + 1):
                tot += val[u]
                if r[u] > 0: up += val[u]
            if tot > 0: out[t] = up / tot
    return out


@njit(cache=True)
def roll_corr(a_, b_, start, L):
    n = len(a_); out = np.full(n, np.nan)
    for t in range(n):
        a = t - L + 1
        if a >= start[t]:
            sa = 0.0; sb = 0.0; saa = 0.0; sbb = 0.0; sab = 0.0
            for u in range(a, t + 1):
                sa += a_[u]; sb += b_[u]; saa += a_[u] * a_[u]; sbb += b_[u] * b_[u]; sab += a_[u] * b_[u]
            va = saa / L - (sa / L) ** 2; vb = sbb / L - (sb / L) ** 2
            if va > 0 and vb > 0:
                out[t] = (sab / L - (sa / L) * (sb / L)) / np.sqrt(va * vb)
    return out


@njit(cache=True)
def roll_beta(r, m, start, L):
    n = len(r); out = np.full(n, np.nan)
    for t in range(n):
        a = t - L + 1
        if a >= start[t]:
            sr = 0.0; sm = 0.0; srm = 0.0; smm = 0.0
            for u in range(a, t + 1):
                sr += r[u]; sm += m[u]; srm += r[u] * m[u]; smm += m[u] * m[u]
            vm = smm / L - (sm / L) ** 2
            if vm > 0:
                out[t] = (srm / L - (sr / L) * (sm / L)) / vm
    return out


@njit(cache=True)
def roll_count(flag, start, L):
    n = len(flag); out = np.full(n, np.nan)
    for t in range(n):
        a = t - L + 1
        if a >= start[t]:
            c = 0
            for u in range(a, t + 1):
                if flag[u]: c += 1
            out[t] = c
    return out


@njit(cache=True)
def dc_state(x, seg, theta):
    """Causal directional-change state at each row (theta may vary by row; NaN theta = not yet armed).
    mode: +1 after a confirmed up-turn, -1 after a confirmed down-turn, 0 before the first event.
    runup = x[t] - lowest x since the last confirmed peak (the unconfirmed rise in progress when mode=-1)
    drawdn = highest x since the last confirmed trough - x[t]
    age = rows since the running extreme that the current state is measured from."""
    n = len(x)
    mode = np.zeros(n, np.int8); runup = np.full(n, np.nan); drawdn = np.full(n, np.nan); age = np.full(n, np.nan)
    i = 0
    while i < n:
        j = i
        while j < n and seg[j] == seg[i]:
            j += 1
        md = 0; hi = x[i]; lo = x[i]; ihi = i; ilo = i
        for t in range(i, j):
            if x[t] > hi: hi = x[t]; ihi = t
            if x[t] < lo: lo = x[t]; ilo = t
            th = theta[t]
            if not np.isnan(th):
                if md <= 0 and x[t] - lo >= th:        # up-turn confirmed
                    md = 1; hi = x[t]; ihi = t
                elif md >= 0 and hi - x[t] >= th:      # down-turn confirmed
                    md = -1; lo = x[t]; ilo = t
            mode[t] = md
            runup[t] = x[t] - lo
            drawdn[t] = hi - x[t]
            age[t] = t - ilo if md <= 0 else t - ihi
        i = j
    return mode, runup, drawdn, age


@njit(cache=True)
def forward_target(seg, di, x, H):
    """For each row t: index j of the last row of the same segment with di[j] <= di[t]+H, valid only
    if the segment is still alive at di[t]+H (some row of the segment has di >= di[t]+H).
    Returns (fwd = x[j]-x[t], j) with NaN / -1 when censored."""
    n = len(x); fwd = np.full(n, np.nan); jj = np.full(n, -1, np.int64)
    i = 0
    while i < n:
        e = i
        while e < n and seg[e] == seg[i]:
            e += 1
        k = i
        for t in range(i, e):
            if k < t: k = t
            goal = di[t] + H
            while k + 1 < e and di[k + 1] <= goal:
                k += 1
            if di[e - 1] >= goal:
                fwd[t] = x[k] - x[t]; jj[t] = k
        i = e
    return fwd, jj


@njit(cache=True)
def forward_excursions(seg, di, x, H):
    """Max favourable / max adverse excursion of the close path over (t, t+H] within the segment of t,
    valid only when the segment is still alive at di[t]+H (same rule as forward_target)."""
    n = len(x); mfe = np.full(n, np.nan); mae = np.full(n, np.nan)
    i = 0
    while i < n:
        e = i
        while e < n and seg[e] == seg[i]:
            e += 1
        for t in range(i, e):
            goal = di[t] + H
            if di[e - 1] < goal:
                continue
            hi = 0.0; lo = 0.0
            k = t + 1
            while k < e and di[k] <= goal:
                d = x[k] - x[t]
                if d > hi: hi = d
                if d < lo: lo = d
                k += 1
            mfe[t] = hi; mae[t] = lo
        i = e
    return mfe, mae
