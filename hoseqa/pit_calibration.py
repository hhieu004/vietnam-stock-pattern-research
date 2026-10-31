"""Dated, point-in-time QA calibration snapshots (PR 2).

Schedule: one snapshot per parameter and calendar year Y.
  valid_from  = Y-01-01 (a calendar date, known in advance)
  valid_until = (Y+1)-01-01, exclusive; a row dated t uses the snapshot of year(t)
  fit window  = observed sessions with date < valid_from (expanding), optionally only the last
                `max_history_years` calendar years (trailing sensitivity)
  fit_start / fit_end = first / last observed session in the fit window (NaT if the window is empty)
Invariant: fit_end < valid_from for every snapshot (validate_snapshots). A snapshot depends only on rows dated
before its valid_from, so computing it at any later cutoff gives the same values; merge_snapshots refuses to
overwrite an existing snapshot with different content (append-only).

Burn-in: a snapshot whose fit window has fewer than `min_sessions` sessions or fewer than `min_obs` observations
(trials) has status 'insufficient_history' and value NaN. It is never filled from later data; consumers must
treat dependent decisions as not assessed.

This module performs no file input or output; callers pass DataFrames.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

SCHEMA_VERSION = "pit_qa_calibration_v1"
STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient_history"
SNAPSHOT_COLUMNS = ["snapshot_id", "schema_version", "param", "method", "status", "value", "valid_from", "valid_until",
                    "fit_start", "fit_end", "n_sessions", "n_obs", "n_events", "min_sessions", "min_obs",
                    "max_history_years", "config_key"]
ESTIMATORS = ("mle", "jeffreys")


class SnapshotConflict(ValueError):
    """An existing snapshot would be overwritten with different content."""


class SnapshotInvariantError(ValueError):
    """A snapshot violates fit_end < valid_from or the schema."""


@dataclass(frozen=True)
class CalibrationConfig:
    """Burn-in and window settings. The values are statistical choices supplied by the caller (see
    docs/PIT_CALIBRATION.md for the proposed, not yet approved, defaults)."""
    min_sessions: int
    min_obs: int
    estimator: str
    max_history_years: int | None = None          # None = expanding history

    def __post_init__(self):
        for k in ("min_sessions", "min_obs"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"{k} must be a non-negative integer, got {v!r}")
        if self.estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {ESTIMATORS}, got {self.estimator!r}")
        m = self.max_history_years
        if m is not None and (isinstance(m, bool) or not isinstance(m, int) or m < 1):
            raise ValueError(f"max_history_years must be None or a positive integer, got {m!r}")

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def _estimate(events: float, trials: float, estimator: str) -> float:
    if estimator == "mle":
        return events / trials
    return (events + 0.5) / (trials + 1.0)        # Jeffreys-prior posterior mean: never exactly 0 or 1


def build_rate_snapshots(daily: pd.DataFrame, param: str, cfg: CalibrationConfig) -> pd.DataFrame:
    """Annual snapshots of an event rate from per-session counts.

    daily: one row per observed session with columns date (datetime64), events, trials (non-negative numbers).
    Returns one snapshot per calendar year from the first to the last year present in `daily`."""
    if not isinstance(cfg, CalibrationConfig):
        raise TypeError("cfg must be a CalibrationConfig")
    d = daily[["date", "events", "trials"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    if d.date.duplicated().any():
        raise ValueError(f"{param}: duplicate sessions in daily counts")
    if (d[["events", "trials"]] < 0).any().any() or (d.events > d.trials).any():
        raise ValueError(f"{param}: counts must satisfy 0 <= events <= trials")
    d = d.sort_values("date").reset_index(drop=True)
    if d.empty:
        return normalize_snapshots(pd.DataFrame(columns=SNAPSHOT_COLUMNS))
    rows = []
    for y in range(d.date.dt.year.min(), d.date.dt.year.max() + 1):
        vf, vu = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        w = d.date < vf
        if cfg.max_history_years is not None:
            w &= d.date >= pd.Timestamp(f"{y - cfg.max_history_years}-01-01")
        f = d[w]
        n_s, n_o, n_e = int(len(f)), float(f.trials.sum()), float(f.events.sum())
        ok = n_s >= cfg.min_sessions and n_o >= cfg.min_obs and n_o > 0
        rows.append({"snapshot_id": f"{param}|{vf.date()}|{cfg.key()}", "schema_version": SCHEMA_VERSION, "param": param,
                     "method": f"rate:{cfg.estimator}", "status": STATUS_OK if ok else STATUS_INSUFFICIENT,
                     "value": _estimate(n_e, n_o, cfg.estimator) if ok else np.nan,
                     "valid_from": vf, "valid_until": vu,
                     "fit_start": f.date.min() if n_s else pd.NaT, "fit_end": f.date.max() if n_s else pd.NaT,
                     "n_sessions": n_s, "n_obs": n_o, "n_events": n_e, "min_sessions": cfg.min_sessions,
                     "min_obs": cfg.min_obs, "max_history_years": cfg.max_history_years, "config_key": cfg.key()})
    out = normalize_snapshots(pd.DataFrame(rows, columns=SNAPSHOT_COLUMNS))
    validate_snapshots(out)
    return out


SNAPSHOT_DTYPES = {"snapshot_id": object, "schema_version": object, "param": object, "method": object, "status": object,
                   "value": "float64", "valid_from": "datetime64[ns]", "valid_until": "datetime64[ns]",
                   "fit_start": "datetime64[ns]", "fit_end": "datetime64[ns]", "n_sessions": "int64", "n_obs": "float64",
                   "n_events": "float64", "min_sessions": "int64", "min_obs": "int64", "max_history_years": object,
                   "config_key": object}


def normalize_snapshots(s: pd.DataFrame) -> pd.DataFrame:
    """Fixed column order and dtypes (the snapshot schema), independent of which years are present."""
    s = s[SNAPSHOT_COLUMNS].copy()
    for c, t in SNAPSHOT_DTYPES.items():
        s[c] = s[c].astype(t)
    return s.reset_index(drop=True)


def validate_snapshots(s: pd.DataFrame) -> None:
    """Schema and dating invariants; raises SnapshotInvariantError."""
    if list(s.columns) != SNAPSHOT_COLUMNS:
        raise SnapshotInvariantError(f"snapshot columns {list(s.columns)} != {SNAPSHOT_COLUMNS}")
    if s.snapshot_id.duplicated().any():
        raise SnapshotInvariantError("duplicate snapshot_id")
    has_fit = s.fit_end.notna()
    if (pd.to_datetime(s.fit_end[has_fit]) >= pd.to_datetime(s.valid_from[has_fit])).any():
        raise SnapshotInvariantError("fit_end must be strictly earlier than valid_from")
    if (pd.to_datetime(s.fit_start[has_fit]) > pd.to_datetime(s.fit_end[has_fit])).any():
        raise SnapshotInvariantError("fit_start after fit_end")
    if (pd.to_datetime(s.valid_until) <= pd.to_datetime(s.valid_from)).any():
        raise SnapshotInvariantError("valid_until must be after valid_from")
    bad = s.status.ne(STATUS_OK) & s.value.notna()
    if bad.any() or (s.status.eq(STATUS_OK) & s.value.isna()).any():
        raise SnapshotInvariantError("value must be NaN exactly when status is not 'ok'")
    if not s.status.isin([STATUS_OK, STATUS_INSUFFICIENT]).all():
        raise SnapshotInvariantError("unknown status")


def snapshots_asof(s: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Snapshots already in force on `cutoff` (valid_from <= cutoff)."""
    return normalize_snapshots(s[pd.to_datetime(s.valid_from) <= pd.Timestamp(cutoff)])


def lookup(s: pd.DataFrame, param: str, dates) -> pd.DataFrame:
    """For each date, the snapshot of `param` in force on that date (valid_from <= date < valid_until).
    Raises if a date has no snapshot; asserts fit_end < valid_from <= date."""
    p = s[s.param == param].set_index(pd.to_datetime(s[s.param == param].valid_from).dt.year)
    dd = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    yrs = dd.dt.year
    miss = sorted(set(yrs) - set(p.index))
    if miss:
        raise KeyError(f"{param}: no snapshot for years {miss}")
    r = p.loc[yrs.to_numpy()].reset_index(drop=True)
    has_fit = r.fit_end.notna()
    if (pd.to_datetime(r.fit_end[has_fit]) >= dd[has_fit]).any() or (pd.to_datetime(r.valid_from) > dd).any():
        raise SnapshotInvariantError(f"{param}: snapshot fitted on data not strictly before its use")
    return r


def _same(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    return a == b


def merge_snapshots(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Append-only merge. Snapshots already present must be identical in every column; otherwise SnapshotConflict
    (an earlier snapshot is never recomputed or overwritten with later observations)."""
    validate_snapshots(new)
    if existing is None or existing.empty:
        return new.reset_index(drop=True)
    validate_snapshots(existing)
    old = existing.set_index("snapshot_id")
    for _, r in new.iterrows():
        if r.snapshot_id in old.index:
            o = old.loc[r.snapshot_id]
            diff = [c for c in SNAPSHOT_COLUMNS[1:] if not _same(o[c], r[c])]
            if diff:
                raise SnapshotConflict(f"snapshot {r.snapshot_id} differs in {diff}; existing snapshots are immutable")
    add = new[~new.snapshot_id.isin(old.index)]
    out = normalize_snapshots(pd.concat([existing, add], ignore_index=True))
    validate_snapshots(out)
    return out
