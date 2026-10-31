"""Point-in-time calendar coverage, source-missing days, gaps and batch-OHLC error days (PR 2).

Clearly named PIT replacements for hoseqa.calendar_qa.build_calendar / attach_gaps and hoseqa.rows.batch_days.
The legacy functions are unchanged (archival Phase 3A.1 behaviour). Every output row dated t depends only on
observations dated <= t and on metadata public by t (as-of outputs; checked by prefix and future-perturbation
tests). No function here reads files; inputs are DataFrames.

Sessions are the distinct observed dates (as in the legacy code). Session index i = position in that calendar.

Coverage (replaces 'in span' = first <= t <= LAST record, which used each symbol's final observation):
  recent(i)    symbols whose previous observation is at a session j with i - W <= j < i, W = active_window_sessions
  delisted     a dated delisting record (optional metadata) becomes known at the first session dated
               >= max(effective_date, public_date); it ends the coverage of every EARLIER observation of the
               symbol from that session on (nothing is assumed without metadata)
  re-entry     an observation made on or after a known delisting is a re-entry: it is present on its own session
               and starts a new coverage episode under the same W-session rule (it is not cut by the earlier
               delisting; a later delisting record ends it). Re-entry only resumes SOURCE-COVERAGE expectation;
               it says nothing about exchange membership or eligibility (not inferred here). Counted per
               session in n_reentry_after_delisting. A future re-entry never changes earlier sessions.
  n_expected   recent(i) within a live coverage episode, plus symbols present at i that are not recent
               (new / returning / re-entered)
  n_missing    recent, coverage episode not ended by a known delisting, not present at i
Assumption (explicit, configurable): a symbol absent for more than W sessions is no longer expected; a
suspension longer than W sessions therefore stops counting as 'missing'. Without delisting metadata a delisted
symbol counts as missing for W sessions.

Source-missing test per session (legacy formula, past-only inputs):
  baseline(i) = median of n_missing over the previous `baseline_window_sessions` sessions, if at least
                `baseline_min_sessions` exist; otherwise the session is NOT assessed (status 'insufficient_history',
                flag <NA>) -- there is no full-sample fallback.
  p = P(Poisson(baseline + 0.5) >= n_missing); flagged if p < threshold and n_missing > baseline + 0.5.
  threshold from an explicit multiple-testing policy (hoseqa.pit_multiple_testing); tests numbered in time order.

Diagnostic vs actionable outputs (both tests): the raw outcome is exposed only as diag_* columns
(diag_flag_source_missing, diag_missing_tier; diag_flagged; diag_batch_ohlc_day). QA actions may use only the
action_* columns (action_source_missing, action_missing_tier; action_flagged; action_batch_ohlc_day), which are
True/False only for tests inside a declared FixedFamilyBonferroni family and <NA> / NOT_IN_SCOPE / NOT_ASSESSED
otherwise. There are deliberately no unqualified flag_source_missing, missing_tier or batch_ohlc_day columns.
Gaps (attach_gaps_pit) use the actionable flag, so an outside-family session leaves the gap unresolved.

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
from .pit_multiple_testing import ACTION_SCOPES, actionable, flag_scope, require_policy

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


def _delist_known_index(delistings: pd.DataFrame | None, dates: np.ndarray) -> dict:
    """symbol -> sorted array of session indices at which a delisting becomes known (first session dated
    >= max(effective_date, public_date)). A symbol may have several delisting records (several episodes)."""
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
    out: dict = {}
    for s_, i_ in zip(d.symbol, idx):
        out.setdefault(s_, []).append(int(i_))
    return {k: np.array(sorted(v), dtype=np.int64) for k, v in out.items()}


def _next_known_after(K: np.ndarray | None, d: int, n: int) -> int:
    """First known-delisting session strictly after observation session d (n if none)."""
    if K is None or not len(K):
        return n
    j = np.searchsorted(K, d, side="right")
    return int(K[j]) if j < len(K) else n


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
    dl = _delist_known_index(delistings, dates)
    # coverage episode of each observation: it ends at the first delisting known strictly after it, so an
    # observation made on or after a known delisting (a re-entry) is not cut by that earlier delisting
    stop = np.array([_next_known_after(dl.get(s_), int(x), n) for s_, x in zip(sym, d)]) if dl \
        else np.full(len(sym), n)
    # recent(i): previous observation j with i - W <= j < i  ->  i in (j, min(j + W, next obs, stop(j) - 1)]
    lo = d + 1
    hi = np.minimum(np.minimum(d + W, nxt), stop - 1)
    diff = np.zeros(n + 2, dtype=np.int64)
    ok = hi >= lo
    np.add.at(diff, lo[ok], 1)
    np.add.at(diff, hi[ok] + 1, -1)
    recent = np.cumsum(diff)[:n]
    present = np.bincount(d, minlength=n)
    prev_stop = np.r_[n, stop[:-1]]                     # coverage end of the previous observation of the symbol
    prev_stop[first] = n
    covered = (gap_prev >= 1) & (gap_prev <= W) & (d < prev_stop)
    present_recent = np.bincount(d[covered], minlength=n)
    # re-entry: an observation made on or after a delisting that became known after the symbol's previous
    # observation (for a first observation: any delisting known on or before it)
    first_known = np.array([_next_known_after(dl.get(s_), -1, n) for s_ in sym]) if dl else np.full(len(sym), n)
    reentry = np.where(first, first_known <= d, prev_stop <= d)
    n_missing = recent - present_recent
    n_expected = recent + (present - present_recent)
    cal = pd.DataFrame({"date": dates, "di": np.arange(n), "n_present": present, "n_recent": recent,
                        "n_expected_asof": n_expected, "n_missing_asof": n_missing,
                        "n_reentry_after_delisting": np.bincount(d[reentry], minlength=n)})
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
    fb = flag.fillna(False).to_numpy(bool)
    mass = cal.missing_share.to_numpy() >= cfg.mass_missing_share
    tier = np.where(mass, "MASS", "PARTIAL")
    # diagnostic: raw test outcome, whatever its inferential scope (never a QA action by itself)
    cal["diag_flag_source_missing"] = flag
    cal["diag_missing_tier"] = np.where(~assessed, "NOT_ASSESSED", np.where(~fb, "", tier))
    cal["flag_scope"] = flag_scope(policy, assessed, fb, wf)
    # actionable: only inside a declared family; <NA> / NOT_IN_SCOPE otherwise
    act, sc = actionable(policy, assessed, fb, wf)
    cal["action_scope"] = sc
    cal["action_source_missing"] = act
    ab = act.fillna(False).to_numpy(bool)
    cal["action_missing_tier"] = np.where(~assessed, "NOT_ASSESSED", np.where(sc != ACTION_SCOPES[0], "NOT_IN_SCOPE",
                                                                              np.where(ab, tier, "")))
    cal["policy"] = policy.name
    return cal


GAP_NONE, GAP_RESOLVED, GAP_UNRESOLVED = "no_gap", "resolved", "unresolved"


def attach_gaps_pit(obs: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Gap to the previous record of the same symbol, split by the PIT calendar into source-missing sessions,
    sessions without an actionable status (action_source_missing <NA>: not assessed, outside the declared family,
    or no family claim), and effective sessions (absent on in-family sessions assessed as normal).

    Fail-closed outputs (there is deliberately NO plain `eff_gap` column):
      gap_unresolved_sessions  skipped sessions whose actionable status is <NA>
      gap_status            'no_gap' | 'resolved' (every skipped session actionable) | 'unresolved' (>= 1 is not)
      eff_gap_asof          nullable Int64: gap_sessions - gap_source_missing when resolved; <NA> when unresolved
                            (gap_source_missing counts in-family actionable source-missing sessions only)
      eff_gap_min / _max    bounds: unresolved sessions counted as source-missing (min) or as effective (max)
      eff_gap_positive_asof nullable boolean: True if eff_gap_min > 0, False if eff_gap_max == 0, else <NA>
      on_source_missing_day nullable boolean (actionable): <NA> when the own session has no actionable status
    Sessions without an actionable status are never silently treated as confirmed effective (or as
    source-missing) sessions;
    consumers that need a decision must call require_resolved_gaps() or handle <NA> explicitly.
    Returns a copy of obs sorted by (symbol, date) with the gap columns added."""
    o = obs.copy()
    o["date"] = pd.to_datetime(o["date"])
    o = o.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    cdates = pd.to_datetime(cal["date"]).to_numpy()
    di = np.searchsorted(cdates, o["date"].to_numpy())
    if (di >= len(cdates)).any() or (cdates[np.minimum(di, len(cdates) - 1)] != o["date"].to_numpy()).any():
        raise ValueError("calendar does not contain every observation date")
    fl = cal["action_source_missing"].astype("boolean")          # actionable flag only; <NA> = unresolved
    flagged = fl.fillna(False).to_numpy(bool).astype(np.int64)
    unassessed = fl.isna().to_numpy().astype(np.int64)
    cf, cu = np.r_[0, np.cumsum(flagged)], np.r_[0, np.cumsum(unassessed)]
    sym = o.symbol.to_numpy()
    new = np.r_[True, sym[1:] != sym[:-1]]
    prev = np.r_[-1, di[:-1]]
    prev[new] = -1
    lo = np.maximum(prev + 1, 0)
    gap = np.where(new, 0, di - prev - 1)
    src = np.where(new, 0, cf[di] - cf[lo])
    una = np.where(new, 0, cu[di] - cu[lo])
    o["first_record"] = new
    o["gap_sessions"], o["gap_source_missing"], o["gap_unresolved_sessions"] = gap, src, una
    o["gap_status"] = np.where(gap == 0, GAP_NONE, np.where(una > 0, GAP_UNRESOLVED, GAP_RESOLVED))
    e = pd.array(gap - src, dtype="Int64")
    e[una > 0] = pd.NA
    o["eff_gap_asof"] = e
    o["eff_gap_min"], o["eff_gap_max"] = gap - src - una, gap - src
    pos = pd.array(o["eff_gap_min"].to_numpy() > 0, dtype="boolean")
    pos[(o["eff_gap_min"].to_numpy() <= 0) & (o["eff_gap_max"].to_numpy() > 0)] = pd.NA
    o["eff_gap_positive_asof"] = pos
    own = pd.array(flagged[di].astype(bool), dtype="boolean")
    own[unassessed[di].astype(bool)] = pd.NA
    o["on_source_missing_day"] = own
    return o


class UnresolvedGapError(ValueError):
    """A gap contains sessions without an actionable source-missing status."""


def require_resolved_gaps(gaps: pd.DataFrame) -> pd.DataFrame:
    """Fail-closed accessor for consumers that need confirmed effective gaps: raises if any row is unresolved."""
    bad = gaps["gap_status"] == GAP_UNRESOLVED
    if bad.any():
        raise UnresolvedGapError(f"{int(bad.sum())} gaps include sessions without an actionable source-missing status "
                                 "(not assessed, or outside the declared family); their effective length is unknown")
    return gaps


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
    fb = flag.fillna(False).to_numpy(bool)
    t["diag_flagged"] = flag                                    # diagnostic only
    t["flag_scope"] = flag_scope(policy, assessed, fb, wf)
    act, sc = actionable(policy, assessed, fb, wf)
    t["action_scope"], t["action_flagged"] = sc, act
    t["policy"] = policy.name
    t = t.rename(columns={"events": "n_errors", "trials": "n_traded"}).drop(columns="check_order")
    return t, snaps


def batch_flag_by_date(batch: pd.DataFrame) -> pd.DataFrame:
    """Session-level summary of the batch-OHLC tests, with diagnostic and actionable values kept apart.

      diag_batch_ohlc_day    diagnostic: True if any check's raw test flagged (any scope); <NA> if none flagged
                             and some check was not assessed; else False. Not a QA action.
      action_batch_ohlc_day  actionable: True if any check is an in-family flag (action_flagged True); False only
                             if all checks are in-family and none flagged; <NA> otherwise (any check outside the
                             declared family, under a policy without a family claim, or not assessed).
      n_flags_outside_declared_family  diagnostic count of raw flags outside the declared family.
    There is deliberately no unqualified `batch_ohlc_day` column."""
    g = batch.groupby("date")
    d_any = g.diag_flagged.apply(lambda x: bool(x.fillna(False).any()))
    d_na = g.diag_flagged.apply(lambda x: bool(x.isna().any()))
    a_any = g.action_flagged.apply(lambda x: bool(x.fillna(False).any()))
    a_na = g.action_flagged.apply(lambda x: bool(x.isna().any()))
    n_out = g.flag_scope.apply(lambda x: int((x == "flagged_outside_declared_family").sum()))
    dv = pd.array(d_any.to_numpy(), dtype="boolean")
    dv[(~d_any.to_numpy()) & d_na.to_numpy()] = pd.NA
    av = pd.array(a_any.to_numpy(), dtype="boolean")
    av[(~a_any.to_numpy()) & a_na.to_numpy()] = pd.NA
    return pd.DataFrame({"date": d_any.index, "diag_batch_ohlc_day": dv, "action_batch_ohlc_day": av,
                         "n_flags_outside_declared_family": n_out.to_numpy()})
