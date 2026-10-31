"""Point-in-time regulatory price-limit regimes, tick sizes and price-band checks (PR 3).

Replaces future-fitted empirical band assumptions (legacy hoseqa.bands discovery, the fitted HOSE change point and
the hard-coded legacy breakpoint dates) with dated, evidence-labelled reference tables loaded by hosemeta.price_limits:
  metadata/price_limit_regimes.csv    rules (value, effective window, date the rule itself was public, evidence)
  metadata/tick_size_regimes.csv      tick schedules (same provenance columns)
  metadata/regime_confirmations.csv   VERIFICATION evidence: dated sources stating a rule was still in force through
                                      some date, each with its own source_published date

Two separate outputs per query (session t evaluated at `asof`, default t):

1. ACTIONABLE AS-OF STATE (`state`, `limit_pct` / `tick_vnd`) uses only what was available at `asof`:
   * venue / category / session type match; an unknown venue is UNKNOWN_VENUE (no default venue, ever);
   * the row is visible at asof: a row whose known public_date is after asof is INVISIBLE (no trace in the output);
     a row without an established public_date gives UNKNOWN_PUBLIC_DATE unless allow_public_at_effective=True
     (explicit, documented assumption: a rule in force is displayed on the price board from its effective session);
   * effective_start <= t; the row's effective_end is honoured only if the END itself was public by asof
     (end_known_date <= asof, from the row's own provenance). An end published after asof is invisible, exactly like
     a rule published after asof: the rule continues as known at asof. A recorded end whose public date is not
     established gives UNKNOWN_EXPIRY_PUBLIC_DATE for t > effective_end (fail closed), unless
     allow_public_at_effective=True (then the end counts as public from the session after effective_end). Rows are
     resolved independently: no row's presence (e.g. a later successor) changes how another row is read, so adding or
     removing any row published after asof cannot change an as-of result;
   * evidence_status >= `min_evidence` (required; no default);
   * no other eligible row with a different value covers t (CONFLICT);
   * `continuation_policy` (required; no default; decision P1 is OPEN) says how continuation is treated:
       'presume_until_superseded'               the latest rule public at asof is presumed in force until a
                                                superseding rule is public (verification evidence ignored);
       'require_confirmation_published_by_asof' OK only if a confirmation whose source was published by asof states
                                                the rule was in force through t; else UNCONFIRMED_AS_OF.
   Later verification documents therefore never change an earlier actionable result.
   Only state OK releases a value; other states keep the matched value in `*_candidate` (diagnostic).

2. RETROSPECTIVE ARCHIVAL VIEW (`retro_*`, diagnostic only, never actionable) uses every row and every confirmation
   regardless of publication date: retro_value, retro_state (RETRO_CONFIRMED / RETRO_UNCONFIRMED / RETRO_<state>),
   retro_confirmed_through, and retro_differs (archival value differs from the actionable as-of value).

A retrospective or unverified source can never establish a rule's public_date (no backdating). This module performs
no file I/O and does not import the legacy band discovery.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EVIDENCE_RANK = {"UNVERIFIED": 0, "SECONDARY_RETROSPECTIVE": 1, "SECONDARY_CONTEMPORANEOUS": 2, "PRIMARY_VERIFIED": 3}
VENUES = ("HOSE", "HNX", "UPCOM")
SESSION_TYPES = ("regular", "first_trading_day", "resumption_after_suspension")
CATEGORIES = ("equity",)
CONTINUATION_POLICIES = ("presume_until_superseded", "require_confirmation_published_by_asof")

OK = "OK"
UNKNOWN_VENUE = "UNKNOWN_VENUE"
UNKNOWN_NO_RULE = "UNKNOWN_NO_RULE"
UNKNOWN_EVIDENCE = "UNKNOWN_EVIDENCE_BELOW_MIN"
UNKNOWN_PUBLIC_DATE = "UNKNOWN_PUBLIC_DATE"
UNKNOWN_EXPIRY_PUBLIC_DATE = "UNKNOWN_EXPIRY_PUBLIC_DATE"
UNCONFIRMED_AS_OF = "UNCONFIRMED_AS_OF"
CONFLICT = "CONFLICT"
UNKNOWN_SESSION_TYPE = "UNKNOWN_SESSION_TYPE"
STATES = (OK, UNKNOWN_VENUE, UNKNOWN_NO_RULE, UNKNOWN_EVIDENCE, UNKNOWN_PUBLIC_DATE, UNKNOWN_EXPIRY_PUBLIC_DATE,
          UNCONFIRMED_AS_OF, CONFLICT, UNKNOWN_SESSION_TYPE)
RETRO_ASOF = np.datetime64("2200-01-01", "ns")      # "everything known" for the archival view

LIMIT_COLUMNS = ["regime_id", "venue", "instrument_category", "session_type", "limit_pct", "effective_start",
                 "effective_end", "public_date", "public_date_basis", "end_known_date", "end_known_basis", "document_ref",
                 "source_urls", "evidence_status", "reviewer_notes"]
TICK_COLUMNS = ["tick_id", "venue", "instrument_category", "price_from_vnd", "price_to_vnd", "tick_vnd", "effective_start",
                "effective_end", "public_date", "public_date_basis", "end_known_date", "end_known_basis", "document_ref",
                "source_urls", "evidence_status", "reviewer_notes"]
CONFIRMATION_COLUMNS = ["confirmation_id", "target_kind", "target_id", "confirmed_through", "source_published",
                        "source_published_basis", "source_ref", "source_urls", "evidence_status", "notes"]
DATE_COLUMNS = ("effective_start", "effective_end", "public_date", "end_known_date")


class RegimeError(ValueError):
    """A reference table violates the schema or an evidence rule."""


@dataclass(frozen=True)
class RegimeTable:
    """A validated regime table with its confirmations. Only validate_limit_regimes / validate_tick_regimes create
    it, so retrospective diagnostics (e.g. empirically discovered bands) cannot be passed to the lookups."""
    kind: str
    df: pd.DataFrame
    confirmations: pd.DataFrame


def _dates(s: pd.Series, col: str) -> pd.Series:
    s = s.fillna("").astype(str).str.strip()
    bad = s.ne("") & ~s.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
    if bad.any():
        raise RegimeError(f"{col}: non-ISO dates {sorted(set(s[bad]))}")
    try:
        return pd.to_datetime(s.replace("", None), format="%Y-%m-%d", errors="raise").astype("datetime64[ns]")
    except (ValueError, TypeError) as e:
        raise RegimeError(f"{col}: invalid date: {e}") from None


def _blank(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip() == ""


def _validate_rows(raw: pd.DataFrame, columns, id_col, kind) -> pd.DataFrame:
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
    if _blank(d.source_urls).any():
        raise RegimeError(f"{kind}: every row needs at least one source URL")
    undated = d.effective_start.isna() & (d.evidence_status != "UNVERIFIED")
    if undated.any():
        raise RegimeError(f"{kind}: rows without effective_start must be UNVERIFIED: {list(d[id_col][undated])}")
    if (d.effective_end.notna() & d.effective_start.notna() & (d.effective_end < d.effective_start)).any():
        raise RegimeError(f"{kind}: effective_end before effective_start")
    if (d.public_date.notna() & _blank(d.public_date_basis)).any():
        raise RegimeError(f"{kind}: public_date needs a public_date_basis")
    if (d.end_known_date.notna() & (d.effective_end.isna() | _blank(d.end_known_basis))).any():
        raise RegimeError(f"{kind}: end_known_date needs an effective_end and an end_known_basis")
    retro_public = d.public_date.notna() & d.evidence_status.isin(["SECONDARY_RETROSPECTIVE", "UNVERIFIED"])
    if retro_public.any():
        raise RegimeError(f"{kind}: a retrospective or unverified source cannot establish a public_date (no backdating): "
                          f"{list(d[id_col][retro_public])}")
    d["evidence_rank"] = d.evidence_status.map(EVIDENCE_RANK).astype(int)
    return d.reset_index(drop=True)


def _validate_confirmations(raw: pd.DataFrame | None, rows: pd.DataFrame, id_col: str, kind: str) -> pd.DataFrame:
    if raw is None:
        raw = pd.DataFrame(columns=CONFIRMATION_COLUMNS)
    if list(raw.columns) != CONFIRMATION_COLUMNS:
        raise RegimeError(f"confirmations: columns {list(raw.columns)} != {CONFIRMATION_COLUMNS}")
    c = raw[raw.target_kind == kind].copy()
    if c.confirmation_id.duplicated().any():
        raise RegimeError("confirmations: confirmation_id must be unique")
    if not c.target_id.isin(rows[id_col]).all():
        raise RegimeError(f"confirmations: unknown target_id(s) {sorted(set(c.target_id) - set(rows[id_col]))}")
    if not c.evidence_status.isin(list(EVIDENCE_RANK)).all():
        raise RegimeError("confirmations: unknown evidence_status")
    for col in ("confirmed_through", "source_published"):
        c[col] = _dates(c[col], col)
        if c[col].isna().any():
            raise RegimeError(f"confirmations: {col} is required")
    if (_blank(c.source_published_basis) | _blank(c.source_urls)).any():
        raise RegimeError("confirmations: source_published_basis and source_urls are required")
    t = rows.set_index(id_col).loc[c.target_id]
    start, end = t.effective_start.to_numpy(), t.effective_end.to_numpy()
    if pd.isna(start).any() or (c.confirmed_through.to_numpy() < start).any() or \
            (~pd.isna(end) & (c.confirmed_through.to_numpy() > end)).any():
        raise RegimeError("confirmations: confirmed_through must lie inside the target's effective window")
    c["evidence_rank"] = c.evidence_status.map(EVIDENCE_RANK).astype(int)
    return c.reset_index(drop=True)


def validate_limit_regimes(raw: pd.DataFrame, confirmations: pd.DataFrame | None = None) -> RegimeTable:
    d = _validate_rows(raw, LIMIT_COLUMNS, "regime_id", "price_limit_regimes")
    if not d.session_type.isin(SESSION_TYPES).all():
        raise RegimeError("price_limit_regimes: unknown session_type")
    d["limit_pct"] = pd.to_numeric(d.limit_pct, errors="raise").astype(float)
    if ((d.limit_pct <= 0) | (d.limit_pct >= 100)).any():
        raise RegimeError("price_limit_regimes: limit_pct must be in (0, 100)")
    return RegimeTable("limits", d, _validate_confirmations(confirmations, d, "regime_id", "limits"))


def validate_tick_regimes(raw: pd.DataFrame, confirmations: pd.DataFrame | None = None) -> RegimeTable:
    d = _validate_rows(raw, TICK_COLUMNS, "tick_id", "tick_size_regimes")
    d["price_from_vnd"] = pd.to_numeric(d.price_from_vnd, errors="raise").astype(float)
    d["price_to_vnd"] = pd.to_numeric(d.price_to_vnd.replace("", np.nan), errors="raise").astype(float).fillna(np.inf)
    d["tick_vnd"] = pd.to_numeric(d.tick_vnd, errors="raise").astype(float)
    if (d.tick_vnd <= 0).any() or (d.price_to_vnd <= d.price_from_vnd).any():
        raise RegimeError("tick_size_regimes: tick_vnd > 0 and price_from < price_to required")
    return RegimeTable("ticks", d, _validate_confirmations(confirmations, d, "tick_id", "ticks"))


def _need(table, kind):
    if not isinstance(table, RegimeTable) or table.kind != kind:
        raise TypeError(f"a validated RegimeTable of kind '{kind}' is required (use validate_*_regimes)")


def _min_rank(min_evidence) -> int:
    if min_evidence not in EVIDENCE_RANK:
        raise ValueError(f"min_evidence must be one of {list(EVIDENCE_RANK)} (no default), got {min_evidence!r}")
    return EVIDENCE_RANK[min_evidence]


def _policy(p) -> str:
    if p not in CONTINUATION_POLICIES:
        raise ValueError(f"continuation_policy must be one of {CONTINUATION_POLICIES} (no default; decision P1 is open), "
                         f"got {p!r}")
    return p


def _resolve(table: RegimeTable, rows_mask, venue, d, a, rank, allow_pub, value_col, policy, extra_mask=None,
             retro=False):
    """State machine for queries (venue[i], date d[i], asof a[i]); returns per-query arrays. Each row is read on its
    own (no cross-row logic), so rows invisible at asof cannot influence the result. retro=True: archival view in
    which every recorded end is honoured."""
    t, conf = table.df, table.confirmations
    n = len(d)
    v = np.asarray(venue, dtype=object)
    vok = np.isin(v, VENUES)
    cand = np.full(n, np.nan)
    rid = np.full(n, "", dtype=object)
    ev = np.full(n, "", dtype=object)
    why = np.full(n, "", dtype=object)                 # reason for stage 1 (public date or expiry public date)
    conf_thr = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    best = np.full(n, -1)                  # 0 matched, 1 evidence ok, 2 public ok, 3 confirmation/policy ok
    n_el = np.zeros(n, int)
    el_val = np.full(n, np.nan)
    conflict = np.zeros(n, bool)
    sub = t[rows_mask]
    for _, r in sub.iterrows():
        if pd.isna(r.effective_start):
            continue                       # undated rows never apply
        m = vok & (v == r.venue) & (d >= r.effective_start.to_datetime64())
        if extra_mask is not None:
            m &= extra_mask(r)
        if pd.notna(r.public_date):
            m &= a >= r.public_date.to_datetime64()          # published after asof: invisible
        expiry_unknown = np.zeros(n, bool)
        if pd.notna(r.effective_end):
            after = d > r.effective_end.to_datetime64()
            if retro:
                ended = after
            elif pd.notna(r.end_known_date):
                ended = after & (a >= r.end_known_date.to_datetime64())   # end published after asof: invisible
            elif allow_pub:
                ended = after & (a > r.effective_end.to_datetime64())
            else:
                ended = np.zeros(n, bool)
                expiry_unknown = after                            # end recorded, its public date not established
            m &= ~ended
        if not m.any():
            continue
        e_ok = bool(r.evidence_rank >= rank)
        if pd.notna(r.public_date):
            p_ok = np.ones(n, bool)
        elif allow_pub:
            p_ok = a >= r.effective_start.to_datetime64()
        else:
            p_ok = np.zeros(n, bool)
        p_ok = p_ok & ~expiry_unknown
        cr = conf[(conf.target_id == r.iloc[0]) & (conf.evidence_rank >= rank)]
        thr = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        for c in cr.itertuples():
            vis = a >= c.source_published.to_datetime64()
            thr = np.where(vis & (np.isnat(thr) | (thr < c.confirmed_through.to_datetime64())),
                           c.confirmed_through.to_datetime64(), thr)
        confirmed = ~np.isnat(thr) & (d <= thr)
        c_ok = confirmed if policy == "require_confirmation_published_by_asof" else np.ones(n, bool)
        stage = np.where(p_ok, np.where(c_ok, 3, 2), 1) if e_ok else np.zeros(n, int)
        upd = m & (stage > best)
        cand[upd], rid[upd], ev[upd], best[upd], conf_thr[upd] = r[value_col], r.iloc[0], r.evidence_status, stage[upd], thr[upd]
        why[upd] = np.where(expiry_unknown[upd], UNKNOWN_EXPIRY_PUBLIC_DATE, UNKNOWN_PUBLIC_DATE)
        elig = m & e_ok & p_ok
        conflict |= elig & (n_el > 0) & ~np.isclose(el_val, r[value_col])
        el_val[elig & (n_el == 0)] = r[value_col]
        n_el += elig
    st = np.select([best == 0, best == 1, best == 2, best == 3],
                   [UNKNOWN_EVIDENCE, why, UNCONFIRMED_AS_OF, OK], default=UNKNOWN_NO_RULE).astype(object)
    st = np.where(conflict, CONFLICT, st)
    st = np.where(vok, st, UNKNOWN_VENUE)
    val = np.where(st == OK, cand, np.nan)
    return st, val, cand, rid, ev, conf_thr


def _queries(venue, dates, asof):
    n = len(dates)
    v = np.broadcast_to(np.asarray(venue, dtype=object), (n,)) if np.ndim(venue) == 0 else np.asarray(venue, dtype=object)
    if len(v) != n:
        raise ValueError("venue and dates must have the same length")
    d = pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[ns]")
    if asof is None:
        a = d.copy()
    else:
        a = pd.to_datetime(pd.Series(np.broadcast_to(np.asarray(asof, dtype=object), (n,)) if np.ndim(asof) == 0 else asof)) \
            .to_numpy("datetime64[ns]")
    return v, d, a


def _with_retro(table, mask, v, d, a, rank, allow_pub, value_col, policy, extra=None):
    st, val, cand, rid, ev, thr = _resolve(table, mask, v, d, a, rank, allow_pub, value_col, policy, extra)
    rst, rval, rcand, rrid, _, rthr = _resolve(table, mask, v, d, np.full(len(d), RETRO_ASOF), rank, allow_pub, value_col,
                                              "require_confirmation_published_by_asof", extra, retro=True)
    retro_state = np.where(rst == OK, "RETRO_CONFIRMED", np.where(rst == UNCONFIRMED_AS_OF, "RETRO_UNCONFIRMED",
                                                                  np.char.add("RETRO_", rst.astype(str))))
    retro_value = np.where(np.isin(rst, [OK, UNCONFIRMED_AS_OF]), rcand, np.nan)
    differs = ~((np.isnan(retro_value) & np.isnan(val)) | np.isclose(retro_value, val, equal_nan=False))
    return st, val, cand, rid, ev, thr, retro_state, retro_value, rrid, rthr, differs


def lookup_limits(table: RegimeTable, venue, dates, *, min_evidence: str, continuation_policy: str,
                  session_type: str = "regular", category: str = "equity", asof=None,
                  allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Regulatory price limit (percent) per (venue, date) as known at `asof` (default: the date itself), plus the
    separate retrospective archival view (retro_* columns, diagnostic only)."""
    _need(table, "limits")
    rank, policy = _min_rank(min_evidence), _policy(continuation_policy)
    v, d, a = _queries(venue, dates, asof)
    mask = (table.df.session_type == session_type) & (table.df.instrument_category == category)
    st, val, cand, rid, ev, thr, rs, rv, rrid, rthr, diff = _with_retro(table, mask, v, d, a, rank,
                                                                         allow_public_at_effective, "limit_pct", policy)
    if session_type not in SESSION_TYPES:
        st = np.where(st == UNKNOWN_VENUE, st, UNKNOWN_SESSION_TYPE)
        val = np.full(len(d), np.nan)
    return pd.DataFrame({"date": d, "asof": a, "venue": v, "session_type": session_type, "state": st, "limit_pct": val,
                         "limit_pct_candidate": cand, "regime_id": rid, "evidence_status": ev,
                         "asof_confirmed_through": thr, "retro_state": rs, "retro_limit_pct": rv,
                         "retro_regime_id": rrid, "retro_confirmed_through": rthr, "retro_differs": diff})


def plausible_max_limit(table: RegimeTable, dates, *, min_evidence: str, continuation_policy: str, venues=VENUES,
                        session_type="regular", asof=None, allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Cross-venue maximum of the regular-session limit (a plausibility bound, NOT a venue-specific limit).
    OK only if every listed venue is OK on the date; otherwise the state lists the failing venues."""
    parts = [lookup_limits(table, v, dates, min_evidence=min_evidence, continuation_policy=continuation_policy,
                           session_type=session_type, asof=asof, allow_public_at_effective=allow_public_at_effective)
             for v in venues]
    vals = np.vstack([p.limit_pct.to_numpy() for p in parts])
    cands = np.vstack([p.limit_pct_candidate.to_numpy() for p in parts])
    states = np.vstack([p.state.to_numpy() for p in parts])
    all_ok = (states == OK).all(axis=0)
    bad = [",".join(f"{venues[i]}={states[i, j]}" for i in range(len(venues)) if states[i, j] != OK)
           for j in range(states.shape[1])]
    cmax = np.where(np.isnan(cands).all(axis=0), np.nan, np.nanmax(np.where(np.isnan(cands), -np.inf, cands), axis=0))
    return pd.DataFrame({"date": parts[0].date, "asof": parts[0].asof, "state": np.where(all_ok, OK, "INCOMPLETE"),
                         "failing_venues": np.where(all_ok, "", bad),
                         "plausible_max_pct": np.where(all_ok, vals.max(axis=0), np.nan),
                         "plausible_max_pct_candidate": cmax})


def lookup_ticks(table: RegimeTable, venue, dates, price_vnd, *, min_evidence: str, continuation_policy: str,
                 category: str = "equity", asof=None, allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Tick size (VND) per (venue, date, price in VND) as known at `asof`, plus the retrospective view."""
    _need(table, "ticks")
    rank, policy = _min_rank(min_evidence), _policy(continuation_policy)
    v, d, a = _queries(venue, dates, asof)
    p = np.asarray(price_vnd, dtype=float)
    ext = lambda r: np.isfinite(p) & (p >= r.price_from_vnd) & (p < r.price_to_vnd)  # noqa: E731
    st, val, cand, rid, ev, thr, rs, rv, rrid, rthr, diff = _with_retro(
        table, table.df.instrument_category == category, v, d, a, rank, allow_public_at_effective, "tick_vnd", policy, ext)
    return pd.DataFrame({"date": d, "asof": a, "venue": v, "price_vnd": p, "state": st, "tick_vnd": val,
                         "tick_vnd_candidate": cand, "tick_id": rid, "evidence_status": ev, "asof_confirmed_through": thr,
                         "retro_state": rs, "retro_tick_vnd": rv, "retro_tick_id": rrid, "retro_confirmed_through": rthr,
                         "retro_differs": diff})


def price_band(ref_price, limit_pct):
    """Unrounded ceiling and floor: ref * (1 +/- limit/100). NaN limit -> NaN band."""
    ref = np.asarray(ref_price, dtype=float)
    lim = np.asarray(limit_pct, dtype=float) / 100.0
    return ref * (1 + lim), ref * (1 - lim)


def band_check(rows: pd.DataFrame, limits: RegimeTable, ticks: RegimeTable, *, min_evidence: str,
               continuation_policy: str, price_unit_vnd: float, allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Per-row regulatory band check.

    rows: date, venue, session_type, ref_price, close (prices in units of `price_unit_vnd` VND). session_type is
    REQUIRED for every row: one of SESSION_TYPES or 'unknown'. There is no default: a row whose session type is
    missing, 'unknown' or unrecognised gets limit_state UNKNOWN_SESSION_TYPE (first-trading-day and resumption
    classification must come from dated listing/suspension evidence, never from an assumption of 'regular').

    tolerance_frac = tick / reference price: an analytic, conservative one-tick allowance for rounding of the limit
    prices (the exchange rounding direction is not modelled), used only when the tick size is OK.
    beyond_band_asof (nullable): |close/ref - 1| > limit + tolerance; <NA> unless the limit AND the tick are OK.
    excess_over_band_frac is diagnostic (limit OK, no tolerance)."""
    if not (isinstance(price_unit_vnd, (int, float)) and not isinstance(price_unit_vnd, bool) and price_unit_vnd > 0):
        raise ValueError("price_unit_vnd must be a positive number (e.g. 1000 for prices in thousand VND)")
    if "session_type" not in rows.columns:
        raise ValueError("rows must carry an explicit session_type column (regular / first_trading_day / "
                         "resumption_after_suspension / unknown); 'regular' is never assumed")
    r = rows.reset_index(drop=True)
    sess = r["session_type"].astype(object).where(r["session_type"].notna(), "unknown")
    sess = sess.where(sess.isin(SESSION_TYPES), "unknown")
    out = []
    for stype, idx in sess.groupby(sess).groups.items():
        g = r.loc[idx]
        lim = lookup_limits(limits, g.venue.to_numpy(object), g.date.to_numpy(), min_evidence=min_evidence,
                            continuation_policy=continuation_policy, session_type=stype,
                            allow_public_at_effective=allow_public_at_effective)
        lim.index = idx
        out.append(lim)
    lim = pd.concat(out).sort_index()
    ref = r.ref_price.to_numpy(float)
    tk = lookup_ticks(ticks, r.venue.to_numpy(object), r.date.to_numpy(), ref * price_unit_vnd, min_evidence=min_evidence,
                      continuation_policy=continuation_policy, allow_public_at_effective=allow_public_at_effective)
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


def coverage_report(table: RegimeTable, start, end, *, min_evidence: str, continuation_policy: str,
                    session_type="regular", allow_public_at_effective: bool = False) -> pd.DataFrame:
    """Intervals of identical as-of lookup results per venue over WEEKDAYS (Mon-Fri) between start and end, asof =
    date. Weekdays are not necessarily exchange trading sessions (holidays and closures are not removed)."""
    days = pd.bdate_range(start, end)
    rows = []
    for v in VENUES:
        lk = lookup_limits(table, v, days, min_evidence=min_evidence, continuation_policy=continuation_policy,
                           session_type=session_type, allow_public_at_effective=allow_public_at_effective)
        key = lk.state + "|" + lk.limit_pct_candidate.astype(str) + "|" + lk.regime_id + "|" + lk.retro_state
        grp = (key != key.shift()).cumsum()
        for _, g in lk.groupby(grp):
            rows.append({"venue": v, "session_type": session_type, "from": g.date.iloc[0].date(), "to": g.date.iloc[-1].date(),
                         "n_weekdays": len(g), "state": g.state.iloc[0], "limit_pct": g.limit_pct.iloc[0],
                         "limit_pct_candidate": g.limit_pct_candidate.iloc[0], "regime_id": g.regime_id.iloc[0],
                         "retro_state": g.retro_state.iloc[0]})
    return pd.DataFrame(rows)
