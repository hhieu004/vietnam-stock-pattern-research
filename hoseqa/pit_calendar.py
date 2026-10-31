"""Point-in-time calendar coverage, source-missing days, gaps and batch-OHLC error days (PR 2).

Clearly named PIT replacements for hoseqa.calendar_qa.build_calendar / attach_gaps and hoseqa.rows.batch_days.
The legacy functions are unchanged (archival Phase 3A.1 behaviour). Every output row dated t depends only on
observations dated <= t and on metadata public by t (as-of outputs; checked by prefix and future-perturbation
tests). No function here reads files; inputs are DataFrames.

Sessions are the distinct observed dates (as in the legacy code). Session index i = position in that calendar.

Coverage (replaces 'in span' = first <= t <= LAST record, which used each symbol's final observation):
  recent(i)    symbols whose previous observation is at a session j with i - W <= j < i, W = active_window_sessions
  delisted     a symbol leaves the expected set from the first session dated >= max(effective_date, public_date)
               of a dated delisting record (optional metadata; nothing is assumed without it)
  n_expected   recent(i) not delisted, plus symbols present at i that are not recent (new / returning)
  n_missing    recent, not delisted, not present at i
Assumption (explicit, configurable): a symbol absent for more than W sessions is no longer expected; a
suspension longer than W sessions therefore stops counting as 'missing'. Without delisting metadata a delisted
symbol counts as missing for W sessions.

Source-missing test per session (legacy formula, past-only inputs):
  baseline(i) = median of n_missing over the previous `baseline_window_sessions` sessions, if at least
                `baseline_min_sessions` exist; otherwise the session is NOT assessed (status 'insufficient_history',
                flag <NA>) -- there is no full-sample fallback.
  p = P(Poisson(baseline + 0.5) >= n_missing); flagged if p < threshold and n_missing > baseline + 0.5.
  threshold from an explicit multiple-testing policy (hoseqa.pit_multiple_testing); tests numbered in time order.

Batch-OHLC test per session and check (f_high_lt_low, f_close_outside_hl, f_open_outside_hl, f_nonpositive_ohl):
  k = rows failing the check among traded rows (volume_match > 0); n = traded rows that session.
  p0 = annual calibration snapshot of the error rate (hoseqa.pit_calibration): traded rows of sessions dated
       before 1 January of the session's year only, so the evaluated session's own errors are never in p0.
  p = P(Binomial(n, p0) >= k); flagged if k > 0 and p < threshold. Not assessed if the snapshot has insufficient
  history or n == 0. (The legacy code used all rows of the day as n and the whole-file rate as p0.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binom, poisson

from .pit_calibration import STATUS_OK, CalibrationConfig, build_rate_snapshots, lookup, normalize_snapshots
from .pit_multiple_testing import require_policy

EPS = 1e-7
OHLC_CHECKS = ("f_high_lt_low", "f_close_outside_hl", "f_open_outside_hl", "f_nonpositive_ohl")
ASSESSED, NOT_ASSESSED = "assessed", "insufficient_history"


@dataclass(frozen=True)
class CalendarConfig:
    """Coverage and baseline settings (statistical choices; proposed values in docs/PIT_CALIBRATION.md)."""
    active_window_sessions: int
    baseline_window_sessions: int
    baseline_min_sessions: int
    mass_missing_share: float

    def __post_init__(self):
        for k in ("active_window_sessions", "baseline_window_sessions", "baseline_min_sessions"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{k} must be a positive integer, got {v!r}")
        if self.baseline_min_sessions > self.baseline_window_sessions:
            raise ValueError("baseline_min_sessions cannot exceed baseline_window_sessions")
        if not (0 < self.mass_missing_share <= 1):
            raise ValueError("mass_missing_share must be in (0, 1]")


def _sessions(obs: pd.DataFrame):
    dates = np.sort(pd.to_datetime(obs["date"]).unique())
    di = np.searchsorted(dates, pd.to_datetime(obs["date"]).to_numpy())
    return dates, di


def _delist_index(delistings: pd.DataFrame | None, dates: np.ndarray) -> dict:
    """symbol -> first session index from which the symbol is known to be delisted (effective and public)."""
    if delistings is None or delistings.empty:
        return {}
    need = {"symbol", "effective_date", "public_date"}
    if not need <= set(delistings.columns):
        raise ValueError(f"delistings needs columns {sorted(need)}")
    d = delistings.copy()
    for c in ("effective_date", "public_date"):
        d[c] = pd.to_datetime(d[c], errors="raise")
        if d[c].isna().any():
            raise ValueError(f"delistings.{c} has missing dates; undated metadata cannot be used point in time")
    known = np.maximum(d.effective_date.to_numpy(), d.public_date.to_numpy())
    idx = np.searchsorted(dates, known)                 # first session dated >= known date
    out = {}
    for s, i in zip(d.symbol, idx):
        out[s] = min(out.get(s, len(dates)), int(i))
    return out


def pit_calendar(obs: pd.DataFrame, cfg: CalendarConfig, policy, delistings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-session PIT coverage and source-missing test. obs: one row per (symbol, date) observation."""
    require_policy(policy, "pit_calendar")
    if not isinstance(cfg, CalendarConfig):
        raise TypeError("cfg must be a CalendarConfig")
    o = obs[["symbol", "date"]].copy()
    o["date"] = pd.to_datetime(o["date"])
    if o.duplicated().any():
        raise ValueError("duplicate (symbol, date) observations")
    dates, di = _sessions(o)
    n, W = len(dates), cfg.active_window_sessions
    o["di"] = di
    o = o.sort_values(["symbol", "di"], kind="mergesort")
    sym, d = o.symbol.to_numpy(), o.di.to_numpy()
    nxt = np.r_[d[1:], -1]
    nxt[np.r_[sym[1:] != sym[:-1], True]] = n           # no next observation of the same symbol in the data
    gap_prev = np.r_[-1, d[1:] - d[:-1]]
    first = np.r_[True, sym[1:] != sym[:-1]]
    gap_prev[first] = -1
    dl = _delist_index(delistings, dates)
    stop = np.array([dl.get(s, n) for s in sym]) if dl else np.full(len(sym), n)
    # recent(i): previous observation j with i - W <= j < i  ->  i in (j, min(j + W, next obs, delist)]
    lo = d + 1
    hi = np.minimum(np.minimum(d + W, nxt), stop - 1)
    diff = np.zeros(n + 2, dtype=np.int64)
    ok = hi >= lo
    np.add.at(diff, lo[ok], 1)
    np.add.at(diff, hi[ok] + 1, -1)
    recent = np.cumsum(diff)[:n]
    present = np.bincount(d, minlength=n)
    present_recent = np.bincount(d[(gap_prev >= 1) & (gap_prev <= W) & (d < stop)], minlength=n)
    n_missing = recent - present_recent
    n_expected = recent + (present - present_recent)
    cal = pd.DataFrame({"date": dates, "di": np.arange(n), "n_present": present, "n_recent": recent,
                        "n_expected_asof": n_expected, "n_missing_asof": n_missing})
    cal["missing_share"] = np.where(n_expected > 0, n_missing / np.maximum(n_expected, 1), np.nan)
    base = pd.Series(n_missing, dtype=float).shift(1).rolling(cfg.baseline_window_sessions,
                                                              min_periods=cfg.baseline_min_sessions).median()
    assessed = base.notna().to_numpy()
    cal["missing_baseline"] = base.to_numpy()
    cal["test_status"] = np.where(assessed, ASSESSED, NOT_ASSESSED)
    k = np.cumsum(assessed)
    lam = base.to_numpy() + 0.5
    pv = np.full(n, np.nan)
    pv[assessed] = poisson.sf(n_missing[assessed] - 1, lam[assessed])
    thr = np.full(n, np.nan)
    thr[assessed] = policy.thresholds(k[assessed])
    wf = np.full(n, np.nan)
    wf[assessed] = policy.within_family(k[assessed])
    cal["missing_pvalue"], cal["test_index"], cal["threshold"] = pv, np.where(assessed, k, 0), thr
    cal["within_declared_family"] = wf
    flag = pd.array(np.where(assessed, (pv < thr) & (n_missing > lam), False), dtype="boolean")
    flag[~assessed] = pd.NA
    cal["flag_source_missing"] = flag
    mass = cal.missing_share.to_numpy() >= cfg.mass_missing_share
    f = cal.flag_source_missing.fillna(False).to_numpy(bool)
    cal["missing_tier"] = np.where(~assessed, "NOT_ASSESSED", np.where(~f, "", np.where(mass, "MASS", "PARTIAL")))
    cal["policy"] = policy.name
    return cal


def attach_gaps_pit(obs: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Gap to the previous record of the same symbol, split by the PIT calendar into source-missing sessions,
    sessions that could not be assessed, and effective sessions (absent on days not flagged as source-missing).
    Returns a copy of obs sorted by (symbol, date) with the gap columns added."""
    o = obs.copy()
    o["date"] = pd.to_datetime(o["date"])
    o = o.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    cdates = pd.to_datetime(cal["date"]).to_numpy()
    di = np.searchsorted(cdates, o["date"].to_numpy())
    if (di >= len(cdates)).any() or (cdates[np.minimum(di, len(cdates) - 1)] != o["date"].to_numpy()).any():
        raise ValueError("calendar does not contain every observation date")
    flagged = cal["flag_source_missing"].fillna(False).to_numpy(bool).astype(np.int64)
    unassessed = cal["flag_source_missing"].isna().to_numpy().astype(np.int64)
    cf, cu = np.r_[0, np.cumsum(flagged)], np.r_[0, np.cumsum(unassessed)]
    sym = o.symbol.to_numpy()
    new = np.r_[True, sym[1:] != sym[:-1]]
    prev = np.r_[-1, di[:-1]]
    prev[new] = -1
    lo = np.maximum(prev + 1, 0)
    o["first_record"] = new
    o["gap_sessions"] = np.where(new, 0, di - prev - 1)
    o["gap_source_missing"] = np.where(new, 0, cf[di] - cf[lo])
    o["gap_unassessed"] = np.where(new, 0, cu[di] - cu[lo])
    o["eff_gap"] = o.gap_sessions - o.gap_source_missing
    o["on_source_missing_day"] = flagged[di].astype(bool)
    return o


def ohlc_error_flags(rows: pd.DataFrame) -> pd.DataFrame:
    """Row-level OHLC consistency checks (same definitions as hoseqa.rows.structural_flags; raw OHLC only)."""
    r = pd.DataFrame({"symbol": rows["symbol"].to_numpy(), "date": pd.to_datetime(rows["date"]).to_numpy()})
    o, h, l, c = (rows[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    r["is_traded"] = rows["volume_match"].to_numpy() > 0
    r["f_high_lt_low"] = h < l
    r["f_close_outside_hl"] = (c > h + EPS) | (c < l - EPS)
    r["f_open_outside_hl"] = (o > h + EPS) | (o < l - EPS)
    r["f_nonpositive_ohl"] = (o <= 0) | (h <= 0) | (l <= 0)
    return r


def batch_daily_counts(rows: pd.DataFrame) -> pd.DataFrame:
    """Per session and check: errors among traded rows (events) and traded rows (trials)."""
    f = ohlc_error_flags(rows)
    t = f[f.is_traded]
    dates = np.sort(f.date.unique())
    out = []
    n = t.groupby("date").size().reindex(dates, fill_value=0)
    for ck in OHLC_CHECKS:
        k = t[t[ck]].groupby("date").size().reindex(dates, fill_value=0)
        out.append(pd.DataFrame({"date": dates, "check": ck, "events": k.to_numpy(), "trials": n.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def pit_batch_days(rows: pd.DataFrame, cal_cfg: CalibrationConfig, policy) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PIT batch-OHLC test. Returns (per session x check table, calibration snapshots)."""
    require_policy(policy, "pit_batch_days")
    counts = batch_daily_counts(rows)
    snaps = normalize_snapshots(pd.concat([build_rate_snapshots(counts[counts.check == ck][["date", "events", "trials"]],
                                                                f"batch_error_rate:{ck}", cal_cfg) for ck in OHLC_CHECKS]))
    parts = []
    for ck in OHLC_CHECKS:
        c = counts[counts.check == ck].reset_index(drop=True)
        s = lookup(snaps, f"batch_error_rate:{ck}", c.date)
        c["snapshot_id"], c["p0"], c["snapshot_status"] = s.snapshot_id.to_numpy(), s.value.to_numpy(), s.status.to_numpy()
        parts.append(c)
    t = pd.concat(parts, ignore_index=True)
    t["check_order"] = t.check.map({c: i for i, c in enumerate(OHLC_CHECKS)})
    t = t.sort_values(["date", "check_order"], kind="mergesort").reset_index(drop=True)
    assessed = (t.snapshot_status == STATUS_OK).to_numpy() & (t.trials.to_numpy() > 0)
    k_idx = np.cumsum(assessed)
    pv = np.full(len(t), np.nan)
    ev, tr, p0 = t.events.to_numpy(), t.trials.to_numpy(), t.p0.to_numpy()
    pv[assessed] = binom.sf(ev[assessed] - 1, tr[assessed], p0[assessed])
    thr, wf = np.full(len(t), np.nan), np.full(len(t), np.nan)
    thr[assessed] = policy.thresholds(k_idx[assessed])
    wf[assessed] = policy.within_family(k_idx[assessed])
    t["test_status"] = np.where(assessed, ASSESSED, NOT_ASSESSED)
    t["test_index"] = np.where(assessed, k_idx, 0)
    t["pvalue"], t["threshold"], t["within_declared_family"] = pv, thr, wf
    flag = pd.array(np.where(assessed, (ev > 0) & (pv < thr), False), dtype="boolean")
    flag[~assessed] = pd.NA
    t["flagged"] = flag
    t["policy"] = policy.name
    t = t.rename(columns={"events": "n_errors", "trials": "n_traded"}).drop(columns="check_order")
    return t, snaps


def batch_flag_by_date(batch: pd.DataFrame) -> pd.DataFrame:
    """Session-level summary: batch_ohlc_day True if any check flagged; <NA> if no check flagged and at least
    one check could not be assessed; False otherwise."""
    g = batch.groupby("date")
    any_flag = g.flagged.apply(lambda x: bool(x.fillna(False).any()))
    any_na = g.flagged.apply(lambda x: bool(x.isna().any()))
    v = pd.array(any_flag.to_numpy(), dtype="boolean")
    v[(~any_flag.to_numpy()) & any_na.to_numpy()] = pd.NA
    return pd.DataFrame({"date": any_flag.index, "batch_ohlc_day": v})
