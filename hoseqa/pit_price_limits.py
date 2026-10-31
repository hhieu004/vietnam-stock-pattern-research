"""Point-in-time regulatory price-limit regimes, tick sizes and price-band checks (PR 3).

Replaces future-fitted empirical band assumptions (legacy hoseqa.bands discovery, the fitted HOSE change point and
the hard-coded legacy breakpoint dates) with a dated, evidence-labelled reference table
(metadata/price_limit_regimes.csv, metadata/tick_size_regimes.csv; loaded by hosemeta.price_limits).

A regime row can decide a historical session t, evaluated at time `asof` (default: t itself), only if ALL hold:
  * venue, instrument category and session type match (an unknown venue stays UNKNOWN_VENUE: no default venue);
  * effective_start <= t <= effective_end (open end allowed);
  * its evidence_status ranks at least `min_evidence` (a required argument; there is no default);
  * it was public by `asof`: public_date <= asof. A row whose known public_date is after `asof` is INVISIBLE at that
    asof (it leaves no trace in the output, so as-of results cannot reveal later documents). A row without an
    established public_date gives UNKNOWN_PUBLIC_DATE unless the caller explicitly passes
    allow_public_at_effective=True (documented assumption: a rule in force is displayed on the price board from its
    effective session);
  * no other eligible row with a different limit covers t (otherwise CONFLICT);
  * t <= confirmed_through, the last date a dated source confirms the rule; later dates are UNVERIFIED_CONTINUATION.
    confirmed_through is a research-completeness bound (the confirming source may postdate t: a reconstructed
    historical fact, not market information); it never changes a rule's value, only whether it is released as OK.
Only state OK yields `limit_pct`; every other state keeps the matched value only in `limit_pct_candidate`
(diagnostic). A later document can never backdate a rule: public_date is the date the rule itself was public, taken
from contemporaneous sources; retrospective sources leave it empty.

This module performs no file I/O and does not import the legacy band discovery.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EVIDENCE_RANK = {"UNVERIFIED": 0, "SECONDARY_RETROSPECTIVE": 1, "SECONDARY_CONTEMPORANEOUS": 2, "PRIMARY_VERIFIED": 3}
VENUES = ("HOSE", "HNX", "UPCOM")
SESSION_TYPES = ("regular", "first_trading_day", "resumption_after_suspension")
CATEGORIES = ("equity",)

OK = "OK"
UNKNOWN_VENUE = "UNKNOWN_VENUE"
UNKNOWN_NO_RULE = "UNKNOWN_NO_RULE"
UNKNOWN_EVIDENCE = "UNKNOWN_EVIDENCE_BELOW_MIN"
UNKNOWN_PUBLIC_DATE = "UNKNOWN_PUBLIC_DATE"
UNVERIFIED_CONTINUATION = "UNVERIFIED_CONTINUATION"
CONFLICT = "CONFLICT"
UNKNOWN_SESSION_TYPE = "UNKNOWN_SESSION_TYPE"
STATES = (OK, UNKNOWN_VENUE, UNKNOWN_NO_RULE, UNKNOWN_EVIDENCE, UNKNOWN_PUBLIC_DATE, UNVERIFIED_CONTINUATION, CONFLICT,
          UNKNOWN_SESSION_TYPE)

LIMIT_COLUMNS = ["regime_id", "venue", "instrument_category", "session_type", "limit_pct", "effective_start",
                 "effective_end", "public_date", "public_date_basis", "confirmed_through", "document_ref", "source_urls",
                 "evidence_status", "reviewer_notes"]
TICK_COLUMNS = ["tick_id", "venue", "instrument_category", "price_from_vnd", "price_to_vnd", "tick_vnd", "effective_start",
                "effective_end", "public_date", "public_date_basis", "confirmed_through", "document_ref", "source_urls",
                "evidence_status", "reviewer_notes"]
DATE_COLUMNS = ("effective_start", "effective_end", "public_date", "confirmed_through")


class RegimeError(ValueError):
    """The regime table violates the schema or an evidence rule."""


@dataclass(frozen=True)
class RegimeTable:
    """A validated regime table. Only validate_limit_regimes / validate_tick_regimes create it, so retrospective
    diagnostics (e.g. empirically discovered bands) cannot be passed to the lookups by accident."""
    kind: str
    df: pd.DataFrame


def _dates(s: pd.Series, col: str) -> pd.Series:
    s = s.fillna("").astype(str).str.strip()
    bad = s.ne("") & ~s.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
    if bad.any():
        raise RegimeError(f"{col}: non-ISO dates {sorted(set(s[bad]))}")
    try:
        return pd.to_datetime(s.replace("", None), format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError) as e:
        raise RegimeError(f"{col}: invalid date: {e}") from None


def _validate_common(raw: pd.DataFrame, columns, id_col, kind) -> pd.DataFrame:
    if list(raw.columns) != list(columns):
        raise RegimeError(f"{kind}: columns {list(raw.columns)} != {list(columns)}")
    d = raw.copy()
    if d[id_col].isna().any() or d[id_col].duplicated().any():
        raise RegimeError(f"{kind}: {id_col} must be present and unique")
    if not d.venue.isin(VENUES).all():
        raise RegimeError(f"{kind}: unknown venue(s) {sorted(set(d.venue) - set(VENUES))}")
    if not d.instrument_category.isin(CATEGORIES).all():
        raise RegimeError(f"{kind}: unknown instrument_category")
    if not d.evidence_status.isin(list(EVIDENCE_RANK)).all():
        raise RegimeError(f"{kind}: unknown evidence_status {sorted(set(d.evidence_status) - set(EVIDENCE_RANK))}")
    for c in DATE_COLUMNS:
        d[c] = _dates(d[c], c)
    if (d.source_urls.fillna("").astype(str).str.strip() == "").any():
        raise RegimeError(f"{kind}: every row needs at least one source URL")
    undated = d.effective_start.isna() & (d.evidence_status != "UNVERIFIED")
    if undated.any():
        raise RegimeError(f"{kind}: rows without effective_start must be UNVERIFIED: {list(d[id_col][undated])}")
    if (d.effective_end.notna() & d.effective_start.notna() & (d.effective_end < d.effective_start)).any():
        raise RegimeError(f"{kind}: effective_end before effective_start")
    ct = d.confirmed_through
    if (ct.notna() & d.effective_start.notna() & (ct < d.effective_start)).any() or \
            (ct.notna() & d.effective_end.notna() & (ct > d.effective_end)).any():
        raise RegimeError(f"{kind}: confirmed_through outside the effective window")
    no_basis = d.public_date.notna() & (d.public_date_basis.fillna("").astype(str).str.strip() == "")
    if no_basis.any():
        raise RegimeError(f"{kind}: public_date needs a public_date_basis")
    retro_public = d.public_date.notna() & d.evidence_status.isin(["SECONDARY_RETROSPECTIVE", "UNVERIFIED"])
    if retro_public.any():
        raise RegimeError(f"{kind}: a retrospective or unverified source cannot establish a public_date (no backdating): "
                          f"{list(d[id_col][retro_public])}")
    d["evidence_rank"] = d.evidence_status.map(EVIDENCE_RANK).astype(int)
    return d.reset_index(drop=True)


def validate_limit_regimes(raw: pd.DataFrame) -> RegimeTable:
    d = _validate_common(raw, LIMIT_COLUMNS, "regime_id", "price_limit_regimes")
    if not d.session_type.isin(SESSION_TYPES).all():
        raise RegimeError("price_limit_regimes: unknown session_type")
    d["limit_pct"] = pd.to_numeric(d.limit_pct, errors="raise").astype(float)
    if ((d.limit_pct <= 0) | (d.limit_pct >= 100)).any():
        raise RegimeError("price_limit_regimes: limit_pct must be in (0, 100)")
    return RegimeTable("limits", d)


def validate_tick_regimes(raw: pd.DataFrame) -> RegimeTable:
    d = _validate_common(raw, TICK_COLUMNS, "tick_id", "tick_size_regimes")
    d["price_from_vnd"] = pd.to_numeric(d.price_from_vnd, errors="raise").astype(float)
    d["price_to_vnd"] = pd.to_numeric(d.price_to_vnd.replace("", np.nan), errors="raise").astype(float).fillna(np.inf)
    d["tick_vnd"] = pd.to_numeric(d.tick_vnd, errors="raise").astype(float)
    if (d.tick_vnd <= 0).any() or (d.price_to_vnd <= d.price_from_vnd).any():
        raise RegimeError("tick_size_regimes: tick_vnd > 0 and price_from < price_to required")
    return RegimeTable("ticks", d)


def _need(table, kind):
    if not isinstance(table, RegimeTable) or table.kind != kind:
        raise TypeError(f"a validated RegimeTable of kind '{kind}' is required (use validate_*_regimes)")


def _min_rank(min_evidence) -> int:
    if min_evidence not in EVIDENCE_RANK:
        raise ValueError(f"min_evidence must be one of {list(EVIDENCE_RANK)} (no default), got {min_evidence!r}")
    return EVIDENCE_RANK[min_evidence]


def _resolve(t: pd.DataFrame, venue, dates, asof, rank, allow_public_at_effective, value_col, extra_mask=None):
    """Core state machine over the (few) rows of a filtered regime table. Returns per-query arrays."""
    n = len(dates)
    v = np.asarray(venue, dtype=object)
    d = pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[ns]")
    a = d if asof is None else pd.to_datetime(pd.Series(np.broadcast_to(asof, n) if np.ndim(asof) == 0 else asof)) \
        .to_numpy("datetime64[ns]")
    state = np.where(np.isin(v, VENUES), UNKNOWN_NO_RULE, UNKNOWN_VENUE).astype(object)
    cand = np.full(n, np.nan)
    rid = np.full(n, "", dtype=object)
    ev = np.full(n, "", dtype=object)
    pub = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    best = np.full(n, -1)                            # best stage reached: 0 match, 1 evidence ok, 2 public, 3 confirmed
    n_ok = np.zeros(n, int)
    ok_val = np.full(n, np.nan)
    conflict = np.zeros(n, bool)
    for _, r in t.iterrows():
        if pd.isna(r.effective_start):
            continue                                  # undated rows never apply
        m = (v == r.venue) & (d >= r.effective_start.to_datetime64())
        if pd.notna(r.effective_end):
            m &= d <= r.effective_end.to_datetime64()
        if extra_mask is not None:
            m &= extra_mask(r)
        if pd.notna(r.public_date):
            m &= a >= r.public_date.to_datetime64()      # published after asof: invisible (no trace in as-of output)
        if not m.any():
            continue
        e_ok = bool(r.evidence_rank >= rank)
        if pd.notna(r.public_date):
            p_ok = np.ones(n, bool)                       # visible rows with a known public date are public by asof
        elif allow_public_at_effective:
            p_ok = a >= r.effective_start.to_datetime64()
        else:
            p_ok = np.zeros(n, bool)
        c_ok = (d <= r.confirmed_through.to_datetime64()) if pd.notna(r.confirmed_through) else np.zeros(n, bool)
        stage = np.where(p_ok, np.where(c_ok, 3, 2), 1) if e_ok else np.zeros(n, int)
        upd = m & (stage > best)
        cand[upd], rid[upd], ev[upd], best[upd] = r[value_col], r.iloc[0], r.evidence_status, stage[upd]
        pub[upd] = r.public_date.to_datetime64() if pd.notna(r.public_date) else np.datetime64("NaT", "ns")
        elig = m & e_ok & p_ok                       # eligible rows: evidence + public
        clash = elig & (n_ok > 0) & ~np.isclose(ok_val, r[value_col], equal_nan=False)
        conflict |= clash
        first = elig & (n_ok == 0)
        ok_val[first] = r[value_col]
        n_ok += elig
    st = np.select([best == 0, best == 1, best == 2, best == 3],
                   [UNKNOWN_EVIDENCE, UNKNOWN_PUBLIC_DATE, UNVERIFIED_CONTINUATION, OK], default=state)
    st = np.where(conflict, CONFLICT, st)
    st = np.where(np.isin(v, VENUES), st, UNKNOWN_VENUE)
    val = np.where(st == OK, cand, np.nan)
    return st, val, cand, rid, ev, pub, a


def lookup_limits(table: RegimeTable, venue, dates, *, min_evidence: str, session_type="regular", category="equity",
                  asof=None, allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Regulatory price limit (percent) per (venue, date) as known at `asof` (default: the date itself)."""
    _need(table, "limits")
    rank = _min_rank(min_evidence)
    n = len(dates)
    venue = np.broadcast_to(np.asarray(venue, dtype=object), (n,)) if np.ndim(venue) == 0 else np.asarray(venue, dtype=object)
    if len(venue) != n:
        raise ValueError("venue and dates must have the same length")
    t = table.df[(table.df.session_type == session_type) & (table.df.instrument_category == category)]
    st, val, cand, rid, ev, pub, a = _resolve(t, venue, dates, asof, rank, allow_public_at_effective, "limit_pct")
    if session_type not in SESSION_TYPES:
        st = np.where(st == UNKNOWN_VENUE, st, UNKNOWN_SESSION_TYPE)
        val = np.full(n, np.nan)
    return pd.DataFrame({"date": pd.to_datetime(pd.Series(dates)).to_numpy(), "asof": a, "venue": venue,
                         "session_type": session_type, "state": st, "limit_pct": val, "limit_pct_candidate": cand,
                         "regime_id": rid, "evidence_status": ev, "public_date": pub})


def plausible_max_limit(table: RegimeTable, dates, *, min_evidence: str, venues=VENUES, session_type="regular",
                        asof=None, allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Cross-venue maximum of the regular-session limit (a plausibility bound, NOT a venue-specific limit).
    OK only if every listed venue is OK on the date; otherwise the state lists the failing venues."""
    parts = [lookup_limits(table, v, dates, min_evidence=min_evidence, session_type=session_type, asof=asof,
                           allow_public_at_effective=allow_public_at_effective) for v in venues]
    vals = np.vstack([p.limit_pct.to_numpy() for p in parts])
    cands = np.vstack([p.limit_pct_candidate.to_numpy() for p in parts])
    states = np.vstack([p.state.to_numpy() for p in parts])
    all_ok = (states == OK).all(axis=0)
    bad = [",".join(f"{venues[i]}={states[i, j]}" for i in range(len(venues)) if states[i, j] != OK)
           for j in range(states.shape[1])]
    with np.errstate(all="ignore"):
        cmax = np.where(np.isnan(cands).all(axis=0), np.nan, np.nanmax(np.where(np.isnan(cands), -np.inf, cands), axis=0))
    return pd.DataFrame({"date": parts[0].date, "asof": parts[0].asof, "state": np.where(all_ok, OK, "INCOMPLETE"),
                         "failing_venues": np.where(all_ok, "", bad),
                         "plausible_max_pct": np.where(all_ok, vals.max(axis=0), np.nan),
                         "plausible_max_pct_candidate": cmax})


def lookup_ticks(table: RegimeTable, venue, dates, price_vnd, *, min_evidence: str, category="equity", asof=None,
                 allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Tick size (VND) per (venue, date, price in VND) as known at `asof`."""
    _need(table, "ticks")
    rank = _min_rank(min_evidence)
    n = len(dates)
    venue = np.broadcast_to(np.asarray(venue, dtype=object), (n,)) if np.ndim(venue) == 0 else np.asarray(venue, dtype=object)
    p = np.asarray(price_vnd, dtype=float)
    t = table.df[table.df.instrument_category == category]
    st, val, cand, rid, ev, pub, a = _resolve(
        t, venue, dates, asof, rank, allow_public_at_effective, "tick_vnd",
        extra_mask=lambda r: np.isfinite(p) & (p >= r.price_from_vnd) & (p < r.price_to_vnd))
    st = np.where(np.isfinite(p) | (st == UNKNOWN_VENUE), st, UNKNOWN_NO_RULE)
    val = np.where(st == OK, val, np.nan)
    return pd.DataFrame({"date": pd.to_datetime(pd.Series(dates)).to_numpy(), "asof": a, "venue": venue,
                         "price_vnd": p, "state": st, "tick_vnd": val, "tick_vnd_candidate": cand, "tick_id": rid,
                         "evidence_status": ev, "public_date": pub})


def price_band(ref_price, limit_pct):
    """Unrounded ceiling and floor: ref * (1 +/- limit/100). NaN limit -> NaN band."""
    ref = np.asarray(ref_price, dtype=float)
    lim = np.asarray(limit_pct, dtype=float) / 100.0
    return ref * (1 + lim), ref * (1 - lim)


def band_check(rows: pd.DataFrame, limits: RegimeTable, ticks: RegimeTable, *, min_evidence: str, price_unit_vnd: float,
               allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Per-row regulatory band check. rows: date, venue, ref_price, close (prices in units of `price_unit_vnd` VND) and
    optionally session_type (default 'regular').

    tolerance_frac = tick / reference price: an analytic, conservative one-tick allowance for rounding of the limit
    prices (the exchange rounding direction is not modelled). It is used only when the tick size is OK.
    beyond_band_asof (nullable): |close/ref - 1| > limit + tolerance; <NA> unless both the limit and the tick are OK
    (no statistical tolerance and no default venue). excess_over_band_frac is diagnostic (limit OK, no tolerance)."""
    if not (isinstance(price_unit_vnd, (int, float)) and price_unit_vnd > 0):
        raise ValueError("price_unit_vnd must be a positive number (e.g. 1000 for prices in thousand VND)")
    r = rows.reset_index(drop=True)
    sess = r["session_type"] if "session_type" in r.columns else pd.Series("regular", index=r.index)
    out = []
    for stype, idx in sess.groupby(sess).groups.items():
        g = r.loc[idx]
        lim = lookup_limits(limits, g.venue.to_numpy(object), g.date.to_numpy(), min_evidence=min_evidence,
                            session_type=stype, allow_public_at_effective=allow_public_at_effective)
        lim.index = idx
        out.append(lim)
    lim = pd.concat(out).sort_index()
    ref = r.ref_price.to_numpy(float)
    tk = lookup_ticks(ticks, r.venue.to_numpy(object), r.date.to_numpy(), ref * price_unit_vnd, min_evidence=min_evidence,
                      allow_public_at_effective=allow_public_at_effective)
    ceil_, floor_ = price_band(ref, lim.limit_pct.to_numpy())
    move = np.where(ref > 0, r.close.to_numpy(float) / np.where(ref > 0, ref, np.nan) - 1, np.nan)
    tol = tk.tick_vnd.to_numpy() / (ref * price_unit_vnd)
    lp = lim.limit_pct.to_numpy() / 100.0
    decided = np.isfinite(lp) & np.isfinite(tol) & np.isfinite(move)
    beyond = pd.array(np.abs(move) > lp + tol, dtype="boolean")
    beyond[~decided] = pd.NA
    return pd.DataFrame({"date": r.date.to_numpy(), "venue": r.venue.to_numpy(object), "session_type": sess.to_numpy(),
                         "limit_state": lim.state.to_numpy(), "limit_pct": lim.limit_pct.to_numpy(),
                         "regime_id": lim.regime_id.to_numpy(), "ceiling": ceil_, "floor": floor_,
                         "tick_state": tk.state.to_numpy(), "tick_vnd": tk.tick_vnd.to_numpy(), "tolerance_frac": tol,
                         "move_frac": move, "excess_over_band_frac": np.abs(move) - lp, "beyond_band_asof": beyond})


def find_conflicts(table: RegimeTable, *, min_evidence: str) -> pd.DataFrame:
    """Pairs of rows (same venue, category, session type; evidence >= min) whose effective windows overlap with a
    different value. Undated rows are listed separately as UNDATED."""
    rank = _min_rank(min_evidence)
    val = "limit_pct" if table.kind == "limits" else "tick_vnd"
    key = ["venue", "instrument_category"] + (["session_type"] if table.kind == "limits" else [])
    d = table.df[table.df.evidence_rank >= rank]
    out = []
    for _, g in d[d.effective_start.notna()].groupby(key):
        rows = list(g.itertuples())
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if table.kind == "ticks" and not (a.price_from_vnd < b.price_to_vnd and b.price_from_vnd < a.price_to_vnd):
                    continue
                a_end = a.effective_end if pd.notna(a.effective_end) else pd.Timestamp.max
                b_end = b.effective_end if pd.notna(b.effective_end) else pd.Timestamp.max
                if a.effective_start <= b_end and b.effective_start <= a_end and getattr(a, val) != getattr(b, val):
                    out.append({"kind": "OVERLAP_CONFLICT", "a": a[1], "b": b[1]})
    idc = "regime_id" if table.kind == "limits" else "tick_id"
    for rid in d[d.effective_start.isna()][idc]:
        out.append({"kind": "UNDATED", "a": rid, "b": ""})
    return pd.DataFrame(out, columns=["kind", "a", "b"])


def coverage_report(table: RegimeTable, start, end, *, min_evidence: str, session_type="regular",
                    allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Calendar-day intervals of each lookup state per venue between start and end (asof = date)."""
    days = pd.date_range(start, end, freq="D")
    rows = []
    for v in VENUES:
        lk = lookup_limits(table, v, days, min_evidence=min_evidence, session_type=session_type,
                           allow_public_at_effective=allow_public_at_effective)
        key = lk.state + "|" + lk.limit_pct_candidate.astype(str) + "|" + lk.regime_id
        grp = (key != key.shift()).cumsum()
        for _, g in lk.groupby(grp):
            rows.append({"venue": v, "session_type": session_type, "from": g.date.iloc[0].date(), "to": g.date.iloc[-1].date(),
                         "state": g.state.iloc[0], "limit_pct": g.limit_pct.iloc[0],
                         "limit_pct_candidate": g.limit_pct_candidate.iloc[0], "regime_id": g.regime_id.iloc[0]})
    return pd.DataFrame(rows)
