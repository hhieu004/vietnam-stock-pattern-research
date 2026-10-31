"""Numba kernels: directional change, PELT mean-shift, online GLR detection, surrogates.

All kernels work on flat arrays of a 'path panel': rows sorted by (symbol, date), a
segment id that changes wherever the price path is broken, and per-row values.
"""
from __future__ import annotations

import numpy as np
from numba import njit


# ----------------------------------------------------------------------------- directional change
@njit(cache=True)
def dc_upswings(x, seg, theta):
    """Directional-change upswings on log path x with per-row threshold theta (>0).

    Returns (trough, confirm, peak, end_confirm) row indices.
      trough       : lowest point before the up-move (known only in hindsight as 'the' trough,
                     but it is the running minimum, so it is known at the confirm row)
      confirm      : first row t with x[t] - x[trough] >= theta[t]  -> OBSERVABLE at t
      peak         : highest point of the up-move (retrospective)
      end_confirm  : first row after the peak with x[peak] - x[t] >= theta[t] (observable end);
                     -1 if the segment ends first (swing censored)
    """
    n = len(x)
    tr = np.empty(n, np.int64); cf = np.empty(n, np.int64); pk = np.empty(n, np.int64); ec = np.empty(n, np.int64)
    k = 0
    i = 0
    while i < n:
        s = seg[i]
        j = i
        while j < n and seg[j] == s:
            j += 1
        mode = 0
        hi = x[i]; lo = x[i]; hi_i = i; lo_i = i
        trough = i; conf = i
        for t in range(i, j):
            v = x[t]; th = theta[t]
            if mode == 0:
                if v > hi:
                    hi = v; hi_i = t
                if v < lo:
                    lo = v; lo_i = t
                if v - lo >= th:
                    mode = 1; trough = lo_i; conf = t; hi = v; hi_i = t
                elif hi - v >= th:
                    mode = -1; lo = v; lo_i = t
            elif mode == 1:
                if v > hi:
                    hi = v; hi_i = t
                elif hi - v >= th:
                    tr[k] = trough; cf[k] = conf; pk[k] = hi_i; ec[k] = t; k += 1
                    mode = -1; lo = v; lo_i = t
            else:
                if v < lo:
                    lo = v; lo_i = t
                elif v - lo >= th:
                    mode = 1; trough = lo_i; conf = t; hi = v; hi_i = t
        if mode == 1:  # censored swing at the segment end
            tr[k] = trough; cf[k] = conf; pk[k] = hi_i; ec[k] = -1; k += 1
        i = j
    return tr[:k], cf[:k], pk[:k], ec[:k]


# ----------------------------------------------------------------------------- PELT mean shift
@njit(cache=True)
def _pelt_one(z, beta):
    """PELT for a change in mean of z (unit variance), cost = -(sum)^2/len. Returns change points
    (start indices of segments after the first), relative to z."""
    n = len(z)
    S = np.zeros(n + 1)
    for t in range(n):
        S[t + 1] = S[t] + z[t]
    F = np.full(n + 1, np.inf); F[0] = -beta
    last = np.zeros(n + 1, np.int64)
    R = np.empty(n + 1, np.int64); R[0] = 0; nr = 1
    tmp = np.empty(n + 1, np.int64)
    for t in range(1, n + 1):
        best = np.inf; arg = 0
        for q in range(nr):
            s = R[q]
            d = S[t] - S[s]
            c = F[s] - d * d / (t - s) + beta
            if c < best:
                best = c; arg = s
        F[t] = best; last[t] = arg
        m = 0
        for q in range(nr):
            s = R[q]
            d = S[t] - S[s]
            if F[s] - d * d / (t - s) <= F[t]:
                tmp[m] = s; m += 1
        for q in range(m):
            R[q] = tmp[q]
        R[m] = t; nr = m + 1
    cps = []
    t = n
    while t > 0:
        s = last[t]
        if s > 0:
            cps.append(s)
        t = s
    out = np.empty(len(cps), np.int64)
    for q in range(len(cps)):
        out[q] = cps[len(cps) - 1 - q]
    return out


@njit(cache=True)
def pelt_segments(z, seg, beta_per_log_n, min_len):
    """Run PELT on each path segment with penalty beta = beta_per_log_n * log(n_segment).
    Returns (start, end) row indices (end inclusive) of the resulting regimes. Path segments
    shorter than min_len produce no regimes."""
    n = len(z)
    st = np.empty(n, np.int64); en = np.empty(n, np.int64); k = 0
    i = 0
    while i < n:
        s = seg[i]
        j = i
        while j < n and seg[j] == s:
            j += 1
        L = j - i
        if L >= min_len:
            beta = beta_per_log_n * np.log(L)
            cps = _pelt_one(z[i:j], beta)
            a = i
            for c in cps:
                st[k] = a; en[k] = i + c - 1; k += 1
                a = i + c
            st[k] = a; en[k] = j - 1; k += 1
        i = j
    return st[:k], en[:k]


@njit(cache=True)
def online_glr(z, seg, beta_per_log_n, min_len):
    """Point-in-time change detection: at each row t, using rows since the last detected change
    only, test a single mean change at any split k (generalised likelihood ratio). When the best
    gain exceeds beta (same penalty form as PELT, n = rows seen in that path segment so far,
    floored at min_len), declare a change at k*, detected at t, and restart from k*.
    Returns (change_row, detect_row)."""
    n = len(z)
    cp = np.empty(n, np.int64); dt = np.empty(n, np.int64); k = 0
    i = 0
    while i < n:
        s = seg[i]
        j = i
        while j < n and seg[j] == s:
            j += 1
        s0 = i
        for t in range(i + 1, j):
            nn = t - i + 1
            beta = beta_per_log_n * np.log(max(nn, min_len))
            tot = 0.0
            for u in range(s0, t + 1):
                tot += z[u]
            L = t - s0 + 1
            left = 0.0; best = 0.0; bk = -1
            for u in range(s0, t):
                left += z[u]
                a = u - s0 + 1; b = L - a
                g = left * left / a + (tot - left) * (tot - left) / b - tot * tot / L
                if g > best:
                    best = g; bk = u + 1
            if bk > 0 and best > beta:
                cp[k] = bk; dt[k] = t; k += 1
                s0 = bk
        i = j
    return cp[:k], dt[:k]


# ----------------------------------------------------------------------------- surrogates
@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def sur_shuffle(r, gstart, glen, seed):
    np.random.seed(seed)
    out = r.copy()
    for g in range(len(gstart)):
        a = gstart[g]; L = glen[g]
        for u in range(L - 1, 0, -1):
            v = np.random.randint(0, u + 1)
            tmp = out[a + u]; out[a + u] = out[a + v]; out[a + v] = tmp
    return out


@njit(cache=True)
def sur_block(r, gstart, glen, L_mean, seed):
    """Stationary bootstrap (Politis-Romano) within each group, circular, mean block L_mean."""
    np.random.seed(seed)
    out = np.empty_like(r)
    p = 1.0 / L_mean
    for g in range(len(gstart)):
        a = gstart[g]; L = glen[g]
        t = 0
        pos = np.random.randint(0, L)
        while t < L:
            out[a + t] = r[a + pos]
            t += 1
            if np.random.random() < p:
                pos = np.random.randint(0, L)
            else:
                pos = (pos + 1) % L
    return out


@njit(cache=True)
def sur_sign(r, gstart, glen, seed):
    """Random sign on demeaned returns within group: keeps |r - mean| sequence (volatility
    clustering, timing of large moves) and the group mean; destroys directional dependence."""
    np.random.seed(seed)
    out = np.empty_like(r)
    for g in range(len(gstart)):
        a = gstart[g]; L = glen[g]
        mu = 0.0
        for u in range(L):
            mu += r[a + u]
        mu /= L
        for u in range(L):
            sgn = 1.0 if np.random.random() < 0.5 else -1.0
            out[a + u] = mu + sgn * (r[a + u] - mu)
    return out
