"""Point-in-time corporate-action detection, forward-cumulative adjustment and causal return reconstruction (PR 4).

Pure functions on explicit DataFrames. No file I/O, no global inputs, no CafeF `adjusted_close`. The legacy
hoseqa/adjustment.py (backward adjustment from the CafeF ratio) is archival and unchanged; nothing here imports it.
Full mathematical description: docs/CORPORATE_ACTIONS_PIT.md.

OBSERVATIONS (per symbol, per market session t; decision time = end of session t)
  C_t  raw close (price units, e.g. thousand VND). On no-trade rows (volume_match = 0) the close field is the carried
       reference, not a trade price.
  R_t  exchange reference price of session t (from change_text: R_t = close - change; parsed by the caller). NaN if
       unparseable.
  B_t  witness base: the price from which the exchange derives R_t when nothing happens. `ref_basis` (explicit per row,
       from dated metadata supplied by the caller; never inferred): 'prev_close' -> C_{t-1}; 'prev_average' -> the
       previous session's average price (column avg_price, previous row must be traded); 'unknown' -> no witness.
  Dated corporate-action evidence (validate_ca_evidence): ex_date, terms, published_date (= known date of the
       document), evidence_status. Evidence is visible at asof only if published_date <= asof (no backdating; an
       unknown published_date is never visible as of any date) and evidence_status >= min_evidence.

REFERENCE WITNESS
  g_t = log(R_t / B_t). A discontinuity exists iff |R_t - B_t| > ref_tolerance_abs (explicit; covers tick rounding of
  the exchange reference and the change_text precision). The witness is UNRELIABLE (factor UNKNOWN) on: first
  observation, a missing session before t (gap / suspension), a venue change, a dated reset context (first trading
  day, relisting, resumption, transfer), missing / non-positive reference or base, unknown ref_basis, a stale base (the
  previous no-trade row's close differs from its own reference), an uninformative reference on a traded row (R_t == C_t
  while R_t != B_t: change_text '0'; resolvable only by visible evidence whose implied reference equals R_t), or a close
  outside the plausible band around R_t (optional ref_limit_frac).

STATES (column ca_state; category column ca_category)                               continuity factor log_k
  NO_DISCONTINUITY                         ordinary market movement                  0 (established by the witness)
  CONFIRMED_CORPORATE_ACTION               confirmed: discontinuity + visible evidence
                                           whose implied reference matches R_t      g_t
  REFERENCE_DISCONTINUITY_UNKNOWN_CAUSE    discontinuity, no visible evidence       policy (below)
  CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED   evidence visible, implied reference not
                                           computable (split combined, 'other')     policy (below)
  EVIDENCE_REFERENCE_MISMATCH              evidence implies another reference      UNKNOWN
  EVIDENCE_WITHOUT_DISCONTINUITY           evidence visible, reference unchanged    UNKNOWN
  CONTRADICTORY_EVIDENCE                   same action type, different terms        UNKNOWN
  UNRELIABLE_REFERENCE                     see above                                UNKNOWN
  INSUFFICIENT_INFORMATION                 invalid close, unknown venue, date not
                                           in the supplied session calendar         UNKNOWN
  unexplained_gap_policy (required; no default; open decision C1):
    'unknown'                       UNKNOWN for both policy states;
    'reference_implied_continuity'  log_k = g_t (the exchange's own adjustment) for both, except a POSITIVE gap without
                                    evidence stays UNKNOWN. This is a price-continuity convention, never a claim that a
                                    corporate action occurred, and never a total return.
  UNKNOWN is NaN. Nothing is filled with 0 (log) or 1.0 (ratio).

RETURNS (no double counting; per consecutive-session row i, then summed over a traded-to-traded span (j, t])
  raw_i   = log(C_i / C_{i-1})                     (NaN unless row i follows i-1 in the session calendar)
  cont_i  = raw_i - log_k_i                        price continuity (exchange-reference convention)
  split_i = log(C_i * m_i / C_{i-1})               share-count-only adjustment (m from evidence; raw_i if no event)
  tr_i    = log((C_i * m_i + D_i) / C_{i-1})       cash-inclusive total shareholder return, ex-date credit convention
  ret_X(t) = sum_{i in (j, t]} X_i, NaN if any term is NaN. Each event's factor enters exactly once (on its own row).
  split_i / tr_i are identified only for NO_DISCONTINUITY and CONFIRMED events without rights or 'other' components.

LEVELS (forward-cumulative, anchored)
  level_continuity_t = C_t * exp(-sum_{i in segment, s < i <= t} log_k_i). A new segment starts at every row whose
  log_k is UNKNOWN (incl. the first row). A factor at t changes levels only on or after t; levels are comparable only
  within a segment (level_segment).

EVIDENCE ATTACHMENT
  A document attaches to a row only if the row's date EQUALS its ex_date (same symbol). An ex_date that is not a market
  session (weekend, holiday), or a session without a row for the symbol, is never moved to another session: the
  document stays PENDING (event table, state EVIDENCE_EX_DATE_NOT_OBSERVED, with the reason) and the next observed
  row is classified without it (factor UNKNOWN unless its own reference witness establishes no discontinuity).

EVIDENCE VALIDATION
  validate_ca_evidence returns an immutable ValidatedEvidence. Every entry point re-validates from the raw evidence
  columns (CA_EVIDENCE_COLUMNS exactly): evidence_rank and parsed dates are always recomputed; a frame carrying derived
  or extra columns (e.g. a supplied evidence_rank) is rejected.

AS-OF, VINTAGES AND FINAL VIEW (separate APIs)
  classify_asof / build_pit_series / reconstruct_series: DECISION-TIME ONLY (each row with evidence visible at its own
      decision time). The only feature-ready outputs (feature_safe = True). reconstruct_series fails closed on anything
      else (RevisionNotFeatureSafe).
  classify_cutoff_vintage(c): earlier rows re-classified with evidence published <= c (feature_safe = False).
  revision_series_at(c):      returns/levels under that vintage, every value column prefixed rev_ (knowledge_time = c);
                              usable only by a computation performed at time >= c, never as the value of an earlier row.
  event_table_asof(c):        per-cutoff bitemporal event table (vintages with known_date <= c) for later integration.
  final_classification():     all evidence regardless of publication; final_* columns with final_known_date.
  final_ / retro_ / rev_ columns are rejected by every decision-time entry point.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pit_price_limits import EVIDENCE_RANK, VENUES

ROW_REQUIRED = ("symbol", "date", "venue", "close", "ref_price", "volume_match", "ref_basis")
ROW_OPTIONAL = {"avg_price": np.nan, "reset_context": "", "ref_limit_frac": np.nan}
REF_BASES = ("prev_close", "prev_average", "unknown")
RESET_CONTEXTS = ("", "first_trading_day", "relisting", "resumption_after_suspension", "venue_transfer", "other_reset")
UNEXPLAINED_GAP_POLICIES = ("unknown", "reference_implied_continuity")

# Legacy / CafeF-vintage columns that must never enter the primary path.
FORBIDDEN_COLUMNS = frozenset({"adjusted_close", "prev_adjusted_close", "log_ratio_cafef", "ratio_dlr", "ratio_dlr_robust",
                               "ratio_z", "ratio_step", "log_factor", "cafef_residual", "cafef_residual_dev",
                               "implied_factor_k", "factor_step", "event_class", "adj_open", "adj_high", "adj_low",
                               "adj_close"})
RETROSPECTIVE_PREFIXES = ("final_", "retro_", "rev_")

CA_EVIDENCE_COLUMNS = ["evidence_id", "symbol", "ex_date", "action_type", "cash_vnd_per_share", "stock_ratio",
                       "split_ratio", "rights_ratio", "rights_price_vnd", "published_date", "published_basis",
                       "source_ref", "evidence_status", "notes"]
ACTION_TYPES = ("cash_dividend", "stock_dividend", "bonus_issue", "stock_split", "reverse_split", "rights_issue", "other")
_TERMS = ("cash_vnd_per_share", "stock_ratio", "split_ratio", "rights_ratio", "rights_price_vnd")
_GROUP = {"cash_dividend": "cash", "stock_dividend": "stock_dividend", "bonus_issue": "bonus_issue",
          "stock_split": "split", "reverse_split": "split", "rights_issue": "rights", "other": "other"}

NO_DISCONTINUITY = "NO_DISCONTINUITY"
CONFIRMED = "CONFIRMED_CORPORATE_ACTION"
UNKNOWN_CAUSE = "REFERENCE_DISCONTINUITY_UNKNOWN_CAUSE"
NOT_IDENTIFIED = "CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED"
MISMATCH = "EVIDENCE_REFERENCE_MISMATCH"
EVIDENCE_NO_DISC = "EVIDENCE_WITHOUT_DISCONTINUITY"
CONTRADICTORY = "CONTRADICTORY_EVIDENCE"
UNRELIABLE = "UNRELIABLE_REFERENCE"
INSUFFICIENT = "INSUFFICIENT_INFORMATION"
EX_DATE_NOT_OBSERVED = "EVIDENCE_EX_DATE_NOT_OBSERVED"     # event table only: evidence whose session is not yet observed
STATES = (NO_DISCONTINUITY, CONFIRMED, UNKNOWN_CAUSE, NOT_IDENTIFIED, MISMATCH, EVIDENCE_NO_DISC, CONTRADICTORY,
          UNRELIABLE, INSUFFICIENT)
CATEGORY = {NO_DISCONTINUITY: "ordinary_market_movement", CONFIRMED: "confirmed_corporate_action",
            UNKNOWN_CAUSE: "reference_discontinuity_unknown_cause", NOT_IDENTIFIED: "insufficient_information",
            MISMATCH: "insufficient_information", EVIDENCE_NO_DISC: "insufficient_information",
            CONTRADICTORY: "insufficient_information", UNRELIABLE: "unreliable_reference",
            INSUFFICIENT: "insufficient_information", EX_DATE_NOT_OBSERVED: "insufficient_information"}

REASONS = {
    "CLOSE_INVALID": "close missing or non-positive",
    "UNKNOWN_VENUE": "venue not in HOSE/HNX/UPCOM",
    "DATE_NOT_IN_SESSIONS": "row date (or previous row date) not in the supplied session calendar",
    "FIRST_OBSERVATION": "first row of the symbol: no previous close (reference may be a listing reset)",
    "AFTER_GAP": "previous row is not the previous market session (missing session, suspension, delisting)",
    "VENUE_TRANSFER": "venue differs from the previous row",
    "RESET_CONTEXT": "dated reset context supplied by the caller (first day, relisting, resumption, transfer)",
    "REF_MISSING": "reference price unavailable (change_text unparsed)",
    "REF_NONPOSITIVE": "reference price <= 0",
    "REF_BASIS_UNKNOWN": "exchange reference convention for this row is unknown",
    "BASE_UNAVAILABLE": "witness base missing or non-positive (previous close / previous average)",
    "BASE_STALE": "previous no-trade row's close differs from its own reference (carried price unreliable)",
    "REF_UNINFORMATIVE": "traded row with reference == close but != base (change_text '0'): reference not observed",
    "CLOSE_BEYOND_REF_LIMIT": "close outside the plausible band around the reference: reference or close erroneous",
    "REF_UNINFORMATIVE_RESOLVED_BY_EVIDENCE": "reference == close, but visible evidence implies exactly that reference",
    "EX_DATE_NOT_A_MARKET_SESSION": "pending evidence: ex_date is not in the market-session calendar (never redated)",
    "NO_SYMBOL_ROW_ON_EX_DATE": "pending evidence: ex_date is a market session without a row for the symbol",
    "EX_DATE_AFTER_CUTOFF": "pending evidence: ex_date is after the cutoff (published in advance)",
    "EVIDENCE_PUBLICATION_UNKNOWN": "final view used evidence without an established publication date",
    "POSITIVE_GAP_UNEXPLAINED": "reference above base without evidence: not accepted as a continuity factor",
    "POLICY_UNKNOWN": "unexplained_gap_policy='unknown': discontinuity factor left UNKNOWN",
    "FORMULA_ORDER_AMBIGUOUS": "cash + stock event: both formula orders checked against the reference",
    "TR_NOT_IDENTIFIED": "total shareholder return not identified (rights / other / unknown components)",
    "SPLIT_NOT_IDENTIFIED": "share-count adjustment not identified",
    "NO_PREVIOUS_TRADE": "no earlier traded row in the symbol",
    "SPAN_UNKNOWN": "span contains a row whose factor or consecutive-session link is UNKNOWN",
}


class CafefAdjustmentRejected(ValueError):
    """CafeF adjusted_close (or a quantity derived from it) was offered to the primary PIT path."""


class CAEvidenceError(ValueError):
    pass


class RevisionNotFeatureSafe(ValueError):
    """A cutoff vintage / revision (later knowledge applied to earlier rows) was offered to the feature path."""


@dataclass(frozen=True, eq=False)
class ValidatedEvidence:
    """Result of validate_ca_evidence. Entry points re-validate `raw` (never trust `table`), so neither a mutated table
    nor a hand-made frame with an evidence_rank column can bypass validation."""
    raw: pd.DataFrame
    table: pd.DataFrame

    def __len__(self):
        return len(self.table)


@dataclass(frozen=True)
class CAParams:
    """All choices are explicit (no defaults). Values used by the tests are test settings, not approved choices."""
    ref_tolerance_abs: float          # price units; |R - B| above this is a discontinuity (open decision C2)
    price_unit_vnd: float             # VND per price unit (evidence terms are in VND)
    min_evidence: str                 # EVIDENCE_RANK key (open decision E1, shared with PR 3)
    unexplained_gap_policy: str       # UNEXPLAINED_GAP_POLICIES (open decision C1)

    def __post_init__(self):
        for k in ("ref_tolerance_abs", "price_unit_vnd"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
                raise ValueError(f"{k} must be a positive finite number, got {v!r}")
        if self.min_evidence not in EVIDENCE_RANK:
            raise ValueError(f"min_evidence must be one of {list(EVIDENCE_RANK)}, got {self.min_evidence!r}")
        if self.unexplained_gap_policy not in UNEXPLAINED_GAP_POLICIES:
            raise ValueError(f"unexplained_gap_policy must be one of {UNEXPLAINED_GAP_POLICIES} (no default), "
                             f"got {self.unexplained_gap_policy!r}")


# ------------------------------------------------------------------------------------------------ input guards

def reject_cafef_adjustment(df: pd.DataFrame, what: str = "rows") -> None:
    bad = sorted(c for c in df.columns if c in FORBIDDEN_COLUMNS or "adjusted" in c.lower())
    if bad:
        raise CafefAdjustmentRejected(f"{what}: CafeF adjusted_close-derived columns are not allowed in the PIT path: {bad}")


def reject_retrospective(df: pd.DataFrame, what: str = "input") -> None:
    bad = sorted(c for c in df.columns if c.startswith(RETROSPECTIVE_PREFIXES))
    if bad:
        raise ValueError(f"{what}: retrospective/final columns must never feed as-of outputs: {bad}")


def _dates(s: pd.Series, col: str) -> pd.Series:
    s = s.astype(str).str.strip()
    blank = s.isin(["", "nan", "NaT", "None"])
    bad = ~blank & ~s.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    if bad.any():
        raise CAEvidenceError(f"{col}: non-ISO dates {sorted(set(s[bad]))}")
    return pd.to_datetime(s.where(~blank, None), format="%Y-%m-%d")


def _num(s: pd.Series, col: str) -> pd.Series:
    s = s.astype(str).str.strip()
    out = pd.to_numeric(s.where(~s.isin(["", "nan", "None"]), None), errors="coerce")
    if (out.isna() & ~s.isin(["", "nan", "None"])).any():
        raise CAEvidenceError(f"{col}: non-numeric values")
    return out.astype(float)


def validate_ca_evidence(raw) -> ValidatedEvidence:
    """Validate dated corporate-action evidence. Terms are per PRE-event share; cash and rights price in VND;
    stock_ratio = new shares per old share (stock dividend / bonus issue); split_ratio = post-event shares per pre-event
    share (> 1 split, < 1 reverse split); rights_ratio = rights shares per old share. published_date is the publication
    date of THIS document (blank = unknown: never visible as of any date)."""
    if raw is None:
        raw = pd.DataFrame(columns=CA_EVIDENCE_COLUMNS)
    if isinstance(raw, ValidatedEvidence):
        raw = raw.raw
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("evidence must be a DataFrame with CA_EVIDENCE_COLUMNS or a ValidatedEvidence")
    reject_cafef_adjustment(raw, "evidence")
    if list(raw.columns) != CA_EVIDENCE_COLUMNS:
        raise CAEvidenceError(f"evidence columns {list(raw.columns)} != {CA_EVIDENCE_COLUMNS} (derived columns such as "
                              "evidence_rank are recomputed from evidence_status, never accepted)")
    raw = raw.copy()
    e = raw.copy()
    for c in ("evidence_id", "symbol", "action_type", "published_basis", "source_ref", "evidence_status", "notes"):
        e[c] = e[c].fillna("").astype(str).str.strip()
    if (e.evidence_id == "").any() or e.evidence_id.duplicated().any():
        raise CAEvidenceError("evidence_id must be present and unique")
    if (e.symbol == "").any():
        raise CAEvidenceError("symbol is required")
    if not e.action_type.isin(ACTION_TYPES).all():
        raise CAEvidenceError(f"unknown action_type {sorted(set(e.action_type) - set(ACTION_TYPES))}")
    if not e.evidence_status.isin(list(EVIDENCE_RANK)).all():
        raise CAEvidenceError("unknown evidence_status")
    if e.source_ref.str.contains("adjusted_close", case=False).any():
        raise CafefAdjustmentRejected("evidence derived from CafeF adjusted_close is not allowed")
    if (e.source_ref == "").any():
        raise CAEvidenceError("source_ref is required")
    e["ex_date"] = _dates(e.ex_date, "ex_date")
    if e.ex_date.isna().any():
        raise CAEvidenceError("ex_date is required")
    e["published_date"] = _dates(e.published_date, "published_date")
    if (e.published_date.notna() & (e.published_basis == "")).any():
        raise CAEvidenceError("published_date needs a published_basis")
    for c in _TERMS:
        e[c] = _num(e[c], c)
    need = {"cash_dividend": ("cash_vnd_per_share",), "stock_dividend": ("stock_ratio",), "bonus_issue": ("stock_ratio",),
            "stock_split": ("split_ratio",), "reverse_split": ("split_ratio",),
            "rights_issue": ("rights_ratio", "rights_price_vnd"), "other": ()}
    for t, cols in need.items():
        m = e.action_type == t
        for c in _TERMS:
            present = e.loc[m, c].notna()
            if c in cols and not present.all():
                raise CAEvidenceError(f"{t}: {c} is required")
            if c not in cols and present.any():
                raise CAEvidenceError(f"{t}: {c} must be blank (one action per row; same-date actions = separate rows)")
    pos = lambda c, t: e.loc[e.action_type == t, c]  # noqa: E731
    if (pos("cash_vnd_per_share", "cash_dividend") <= 0).any() or (pos("stock_ratio", "stock_dividend") <= 0).any() \
            or (pos("stock_ratio", "bonus_issue") <= 0).any() or (pos("rights_ratio", "rights_issue") <= 0).any() \
            or (pos("rights_price_vnd", "rights_issue") < 0).any():
        raise CAEvidenceError("terms must be positive")
    if (pos("split_ratio", "stock_split") <= 1).any() or not pos("split_ratio", "reverse_split").between(0, 1, "neither").all():
        raise CAEvidenceError("split_ratio must be > 1 for stock_split and in (0, 1) for reverse_split")
    e["evidence_rank"] = e.evidence_status.map(EVIDENCE_RANK).astype(int)
    return ValidatedEvidence(raw=raw.reset_index(drop=True), table=e.reset_index(drop=True))


# ------------------------------------------------------------------------------------------------ row preparation

def _session_array(sessions) -> np.ndarray:
    sess = np.sort(pd.to_datetime(pd.Series(sessions)).unique()).astype("datetime64[ns]")
    if len(sess) == 0:
        raise ValueError("sessions: an explicit market session calendar is required")
    return sess


def _prepare(rows: pd.DataFrame, sessions, params: CAParams) -> pd.DataFrame:
    reject_cafef_adjustment(rows)
    reject_retrospective(rows, "rows")
    miss = [c for c in ROW_REQUIRED if c not in rows.columns]
    if miss:
        raise ValueError(f"rows: missing required columns {miss}")
    d = rows.copy()
    for c, v in ROW_OPTIONAL.items():
        if c not in d.columns:
            d[c] = v
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    if d.duplicated(["symbol", "date"]).any():
        raise ValueError("rows: duplicate (symbol, date)")
    d["reset_context"] = d.reset_context.fillna("").astype(str)
    if not d.ref_basis.isin(REF_BASES).all():
        raise ValueError(f"ref_basis must be one of {REF_BASES}")
    if not d.reset_context.isin(RESET_CONTEXTS).all():
        raise ValueError(f"reset_context must be one of {RESET_CONTEXTS}")
    for c in ("close", "ref_price", "volume_match", "avg_price", "ref_limit_frac"):
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    sess = _session_array(sessions)
    dv = d.date.to_numpy(dtype="datetime64[ns]")
    pos = np.searchsorted(sess, dv)
    found = (pos < len(sess)) & (sess[np.minimum(pos, len(sess) - 1)] == dv)
    d["si"] = np.where(found, pos, -1)
    sym = d.symbol.to_numpy()
    first = np.r_[True, sym[1:] != sym[:-1]]
    d["first_row"] = first
    sh = lambda c, fill=np.nan: np.where(first, fill, np.r_[fill, d[c].to_numpy()[:-1]])  # noqa: E731
    d["prev_close"] = sh("close").astype(float)
    d["prev_ref"] = sh("ref_price").astype(float)
    d["prev_avg"] = sh("avg_price").astype(float)
    d["prev_vol"] = sh("volume_match").astype(float)
    d["prev_venue"] = sh("venue", None)
    d["prev_si"] = sh("si", -1).astype(int)
    d["traded"] = d.volume_match.fillna(0).to_numpy() > 0
    d["contiguous"] = ~first & (d.si >= 0) & (d.prev_si >= 0) & (d.si == d.prev_si + 1)
    tol = params.ref_tolerance_abs
    C, R = d.close.to_numpy(), d.ref_price.to_numpy()
    base = np.where(d.ref_basis == "prev_close", d.prev_close,
                    np.where((d.ref_basis == "prev_average") & (d.prev_vol > 0), d.prev_avg, np.nan)).astype(float)
    d["base_price"] = base
    with np.errstate(invalid="ignore", divide="ignore"):
        d["ref_gap_log"] = np.where((R > 0) & (base > 0), np.log(R / base), np.nan)
    codes: dict[str, np.ndarray] = {}
    codes["CLOSE_INVALID"] = ~(C > 0)
    codes["UNKNOWN_VENUE"] = ~d.venue.isin(VENUES).to_numpy()
    codes["DATE_NOT_IN_SESSIONS"] = (d.si < 0).to_numpy() | (~first & (d.prev_si < 0).to_numpy())
    codes["FIRST_OBSERVATION"] = first
    codes["AFTER_GAP"] = ~first & ~d.contiguous.to_numpy() & ~codes["DATE_NOT_IN_SESSIONS"]
    codes["VENUE_TRANSFER"] = ~first & (d.venue.to_numpy() != d.prev_venue.to_numpy())
    codes["RESET_CONTEXT"] = (d.reset_context != "").to_numpy()
    codes["REF_MISSING"] = np.isnan(R)
    codes["REF_NONPOSITIVE"] = R <= 0
    codes["REF_BASIS_UNKNOWN"] = (d.ref_basis == "unknown").to_numpy()
    codes["BASE_UNAVAILABLE"] = ~first & ~codes["REF_BASIS_UNKNOWN"] & ~(base > 0)
    codes["BASE_STALE"] = ((d.ref_basis == "prev_close").to_numpy() & ~first & ~(d.prev_vol.to_numpy() > 0)
                           & (np.abs(d.prev_close.to_numpy() - d.prev_ref.to_numpy()) > tol))
    codes["REF_UNINFORMATIVE"] = d.traded.to_numpy() & (np.abs(R - C) <= 1e-9 * np.maximum(1.0, np.abs(C))) \
        & (np.abs(R - base) > tol)
    lim = d.ref_limit_frac.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        codes["CLOSE_BEYOND_REF_LIMIT"] = np.isfinite(lim) & (R > 0) & (np.abs(C / R - 1) > lim + tol / R)
    for k in codes:
        codes[k] = np.nan_to_num(codes[k].astype(float), nan=0).astype(bool)
    d["_insufficient"] = codes["CLOSE_INVALID"] | codes["UNKNOWN_VENUE"] | codes["DATE_NOT_IN_SESSIONS"]
    unrel = np.zeros(len(d), bool)
    for k in ("FIRST_OBSERVATION", "AFTER_GAP", "VENUE_TRANSFER", "RESET_CONTEXT", "REF_MISSING", "REF_NONPOSITIVE",
              "REF_BASIS_UNKNOWN", "BASE_UNAVAILABLE", "BASE_STALE", "REF_UNINFORMATIVE", "CLOSE_BEYOND_REF_LIMIT"):
        unrel |= codes[k]
    d["_unreliable"] = unrel & ~d._insufficient.to_numpy()
    others = unrel & ~codes["REF_UNINFORMATIVE"]
    d["_uninformative_only"] = codes["REF_UNINFORMATIVE"] & ~others & ~d._insufficient.to_numpy()
    rs = np.full(len(d), "", dtype=object)
    for k, m in codes.items():
        rs = np.where(m, np.where(rs == "", k, rs + "|" + k), rs)
    d["_base_reasons"] = rs
    d["_disc"] = np.abs(R - base) > tol
    with np.errstate(invalid="ignore", divide="ignore"):
        d["_halfwidth"] = tol / R + tol / base
    return d


def _map_evidence(d: pd.DataFrame, ev: pd.DataFrame, sess: np.ndarray, horizon=None) -> pd.DataFrame:
    """Attach each evidence row to the row of its symbol whose date EQUALS ex_date (row index; -1 = pending). Pending
    evidence is never moved to another session; pending_reason says why (relative to the observation horizon)."""
    ev = ev.copy()
    ev["row"] = -1
    ev["pending_reason"] = ""
    if ev.empty:
        return ev
    key = pd.Series(d.index.to_numpy(), index=pd.MultiIndex.from_arrays([d.symbol.to_numpy(), d.date.to_numpy()]))
    hit = key.reindex(pd.MultiIndex.from_arrays([ev.symbol.to_numpy(), ev.ex_date.to_numpy()]))
    ev["row"] = hit.fillna(-1).to_numpy().astype(int)
    hz = pd.Timestamp(horizon) if horizon is not None else (d.date.max() if len(d) else pd.Timestamp.min)
    in_cal = np.isin(ev.ex_date.to_numpy(dtype="datetime64[ns]"), sess)
    pend = ev.row.to_numpy() < 0
    ev["pending_reason"] = np.where(~pend, "",
                                    np.where(ev.ex_date > hz, "EX_DATE_AFTER_CUTOFF",
                                             np.where(~in_cal, "EX_DATE_NOT_A_MARKET_SESSION", "NO_SYMBOL_ROW_ON_EX_DATE")))
    return ev


# ------------------------------------------------------------------------------------------------ evidence composition

def _compose(e: pd.DataFrame, unit: float) -> dict:
    """Combine the visible evidence rows of one event. Same action group with different terms -> contradictory."""
    out = {"contradictory": False, "groups": set(), "D": 0.0, "s": 0.0, "m_split": 1.0, "r": 0.0, "p": 0.0,
           "ids": "|".join(sorted(e.evidence_id)), "types": "|".join(sorted(set(e.action_type))),
           "sources": " || ".join(sorted(set(e.source_ref))), "status": e.evidence_status.iloc[e.evidence_rank.argmin()],
           "known": e.published_date.max() if e.published_date.notna().all() else pd.NaT,
           "pub_unknown": bool(e.published_date.isna().any())}
    for t, g in e.groupby("action_type"):
        terms = g[list(_TERMS)].to_numpy(dtype=float)
        same = np.all([np.allclose(np.nan_to_num(terms[0], nan=-1), np.nan_to_num(x, nan=-1), rtol=1e-12, atol=1e-12)
                       for x in terms])
        if not same:
            out["contradictory"] = True
        r0 = g.iloc[0]
        grp = _GROUP[t]
        if grp == "split" and "split" in out["groups"]:
            out["contradictory"] = True                         # a split and a reverse split on one date
        out["groups"].add(grp)
        if t == "cash_dividend":
            out["D"] = r0.cash_vnd_per_share / unit
        elif t in ("stock_dividend", "bonus_issue"):
            out["s"] += r0.stock_ratio
        elif grp == "split":
            out["m_split"] = r0.split_ratio
        elif t == "rights_issue":
            out["r"], out["p"] = r0.rights_ratio, r0.rights_price_vnd / unit
    gs = out["groups"]
    out["share_mult"] = (out["m_split"] if "split" in gs else 1.0 + out["s"]) \
        if not ({"rights", "other"} & gs) and not ("split" in gs and len(gs) > 1) else np.nan
    out["tr_identified"] = bool(np.isfinite(out["share_mult"])) and not out["contradictory"]
    return out


def _implied_refs(c: dict, B: float) -> tuple[list, bool]:
    """Exchange-style theoretical reference(s) for the composed event. Empty list = not identified. These are
    arithmetic identities for single-component events (cash: B - D; stock/bonus: B/(1+s); split: B/m; rights: TERP
    (B + p r)/(1 + r)); for combined events they are modelling conventions, used only as a consistency check."""
    gs = c["groups"]
    if "other" in gs or ("split" in gs and len(gs) > 1):
        return [], False
    if "split" in gs:
        return [B / c["m_split"]], False
    D, s, r, p = c["D"], c["s"], c["r"], c["p"]
    if "rights" in gs:
        return [(B - D + p * r) / (1 + s + r)], False
    stock = bool({"stock_dividend", "bonus_issue"} & gs)
    if "cash" in gs and stock:
        return [(B - D) / (1 + s), B / (1 + s) - D], True
    if "cash" in gs:
        return [B - D], False
    return [B / (1 + s)], False


# ------------------------------------------------------------------------------------------------ core classification

def _classify(d: pd.DataFrame, ev: pd.DataFrame, qrow: np.ndarray, qasof: np.ndarray, params: CAParams,
              final: bool = False) -> pd.DataFrame:
    """Classify queries (row index qrow[k] evaluated at asof qasof[k]). Market inputs come from row qrow[k] and its
    previous row only; evidence visibility depends on asof (published_date <= asof, rank >= min_evidence). final=True:
    every evidence row is visible (retrospective)."""
    n = len(qrow)
    rank = EVIDENCE_RANK[params.min_evidence]
    tol, unit = params.ref_tolerance_abs, params.price_unit_vnd
    R = d.ref_price.to_numpy()[qrow]
    B = d.base_price.to_numpy()[qrow]
    g = d.ref_gap_log.to_numpy()[qrow]
    insuff = d._insufficient.to_numpy()[qrow]
    unrel = d._unreliable.to_numpy()[qrow]
    uninf = d._uninformative_only.to_numpy()[qrow]
    disc = d._disc.to_numpy()[qrow]
    hw = d._halfwidth.to_numpy()[qrow]
    state = np.full(n, "", dtype=object)
    logk = np.full(n, np.nan)
    basis = np.full(n, "", dtype=object)
    extra = np.full(n, "", dtype=object)
    cols = {k: np.full(n, v, dtype=object) for k, v in
            (("evidence_ids", ""), ("evidence_types", ""), ("evidence_sources", ""), ("evidence_status", ""))}
    ev_known = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    cash = np.full(n, np.nan)
    mult = np.full(n, np.nan)
    tr_id = np.zeros(n, bool)
    has_ev = np.zeros(n, bool)
    comp: dict[int, dict] = {}
    if not ev.empty:
        evm = ev[(ev.row >= 0) & (ev.evidence_rank >= rank)]
        by_row = {int(r): g_ for r, g_ in evm.groupby("row")}
        for k in np.where(np.isin(qrow, list(by_row)))[0]:
            e = by_row[int(qrow[k])]
            if not final:
                e = e[e.published_date.notna() & (e.published_date.to_numpy(dtype="datetime64[ns]") <= qasof[k])]
            if e.empty:
                continue
            c = _compose(e, unit)
            comp[k] = c
            has_ev[k] = True
            cols["evidence_ids"][k], cols["evidence_types"][k] = c["ids"], c["types"]
            cols["evidence_sources"][k], cols["evidence_status"][k] = c["sources"], c["status"]
            ev_known[k] = c["known"] if pd.notna(c["known"]) else np.datetime64("NaT", "ns")
            if c["pub_unknown"]:
                extra[k] = (extra[k] + "|" if extra[k] else "") + "EVIDENCE_PUBLICATION_UNKNOWN"
    policy_implied = params.unexplained_gap_policy == "reference_implied_continuity"
    for k in range(n):
        if insuff[k]:
            state[k] = INSUFFICIENT
            continue
        c = comp.get(k)
        if unrel[k] and not (uninf[k] and c is not None and not c["contradictory"]):
            state[k] = UNRELIABLE
            continue
        if c is not None and c["contradictory"]:
            state[k] = CONTRADICTORY
            continue
        if unrel[k]:
            # reference == close on a traded row (ambiguous witness): only matching dated evidence resolves it
            cands, ambiguous = _implied_refs(c, B[k])
            if cands and any(abs(R[k] - x) <= tol for x in cands):
                state[k], logk[k], basis[k] = CONFIRMED, g[k], "reference_confirmed_by_evidence"
                cash[k], mult[k], tr_id[k] = c["D"], c["share_mult"], c["tr_identified"]
                extra[k] = (extra[k] + "|" if extra[k] else "") + "REF_UNINFORMATIVE_RESOLVED_BY_EVIDENCE"
            else:
                state[k] = UNRELIABLE
            continue
        if not disc[k]:
            if c is not None:
                state[k] = EVIDENCE_NO_DISC
            else:
                state[k], logk[k], basis[k] = NO_DISCONTINUITY, 0.0, "reference_witness_no_discontinuity"
                cash[k], mult[k], tr_id[k] = 0.0, 1.0, True
            continue
        if c is None:
            state[k] = UNKNOWN_CAUSE
            if not policy_implied:
                extra[k] = (extra[k] + "|" if extra[k] else "") + "POLICY_UNKNOWN"
            elif g[k] > 0:
                extra[k] = (extra[k] + "|" if extra[k] else "") + "POSITIVE_GAP_UNEXPLAINED"
            else:
                logk[k], basis[k] = g[k], "reference_only_unexplained"
            continue
        cands, ambiguous = _implied_refs(c, B[k])
        if not cands:
            state[k] = NOT_IDENTIFIED
            if policy_implied:
                logk[k], basis[k] = g[k], "reference_only_evidence_unidentified"
            else:
                extra[k] = (extra[k] + "|" if extra[k] else "") + "POLICY_UNKNOWN"
            continue
        if any(abs(R[k] - x) <= tol for x in cands):
            state[k], logk[k], basis[k] = CONFIRMED, g[k], "reference_confirmed_by_evidence"
            cash[k], mult[k], tr_id[k] = c["D"], c["share_mult"], c["tr_identified"]
            if ambiguous:
                extra[k] = (extra[k] + "|" if extra[k] else "") + "FORMULA_ORDER_AMBIGUOUS"
        else:
            state[k] = MISMATCH
    base_r = d._base_reasons.to_numpy()[qrow]
    reasons = np.where(extra == "", base_r, np.where(base_r == "", extra, base_r + "|" + extra))
    tr_id &= np.isfinite(logk)
    return pd.DataFrame({
        "row": qrow, "symbol": d.symbol.to_numpy()[qrow], "date": d.date.to_numpy()[qrow], "asof": qasof,
        "decision_time": d.date.to_numpy()[qrow], "ca_state": state,
        "ca_category": pd.Series(state).map(CATEGORY).to_numpy(), "ca_reasons": reasons,
        "ref_gap_log": g, "log_k": logk, "log_k_halfwidth": np.where(np.isfinite(logk), hw, np.nan),
        "factor_basis": basis, **cols, "evidence_known_date": ev_known, "has_visible_evidence": has_ev,
        "cash_price_units": np.where(tr_id, cash, np.nan), "share_multiplier": np.where(tr_id, mult, np.nan),
        "tr_identified": tr_id, "split_identified": tr_id.copy(),
    })


_ROW_OUT = ["symbol", "date", "venue", "close", "ref_price", "volume_match", "base_price", "traded", "contiguous", "si"]


def _evidence_table(evidence) -> pd.DataFrame:
    """Always re-validate from raw columns (ranks recomputed); see ValidatedEvidence."""
    return validate_ca_evidence(evidence).table


def _check_params(params):
    if not isinstance(params, CAParams):
        raise TypeError("params must be a CAParams (no defaults)")


def _classified_frame(d, ev, qasof, params, status, feature_safe):
    out = _classify(d, ev, np.arange(len(d)), qasof, params)
    out = pd.concat([d[_ROW_OUT].reset_index(drop=True), out.drop(columns=["row", "symbol", "date"])], axis=1)
    out["pit_status"] = status
    out["knowledge_time"] = pd.to_datetime(qasof)
    out["feature_safe"] = feature_safe
    return out


def classify_asof(rows: pd.DataFrame, evidence, *, sessions, params: CAParams) -> pd.DataFrame:
    """DECISION-TIME corporate-action classification: each row with evidence visible at its own decision time
    (knowledge_time = row date). This is the causal series and the only feature-safe classification."""
    _check_params(params)
    d = _prepare(rows, sessions, params)
    ev = _map_evidence(d, _evidence_table(evidence), _session_array(sessions))
    return _classified_frame(d, ev, d.date.to_numpy(dtype="datetime64[ns]"), params, "decision_time", True)


def classify_cutoff_vintage(rows: pd.DataFrame, evidence, cutoff, *, sessions, params: CAParams) -> pd.DataFrame:
    """CUTOFF VINTAGE (revision): every row dated <= cutoff re-classified with evidence published <= cutoff. Earlier
    rows may reflect knowledge learned after their own date, so the result is NOT feature-safe (feature_safe = False;
    reconstruct_series refuses it). Rows dated after the cutoff raise."""
    _check_params(params)
    c = pd.Timestamp(cutoff)
    d = _prepare(rows, sessions, params)
    if (d.date > c).any():
        raise ValueError("rows dated after the cutoff are not allowed in a cutoff vintage (no future data)")
    ev = _map_evidence(d, _evidence_table(evidence), _session_array(sessions), c)
    return _classified_frame(d, ev, np.full(len(d), np.datetime64(c, "ns")), params, "cutoff_vintage", False)


def final_classification(rows: pd.DataFrame, evidence: pd.DataFrame | None, *, sessions, params: CAParams) -> pd.DataFrame:
    """RETROSPECTIVE diagnostic: every evidence row, regardless of publication date. Columns are prefixed final_ and
    carry final_known_date = max(decision date, publication dates used) (NaT if a used document's publication date is
    unknown). Never an input to as-of features (reconstruct_series rejects final_ columns)."""
    _check_params(params)
    d = _prepare(rows, sessions, params)
    ev = _map_evidence(d, _evidence_table(evidence), _session_array(sessions))
    far = np.full(len(d), np.datetime64("2200-01-01", "ns"))
    f = _classify(d, ev, np.arange(len(d)), far, params, final=True).drop(columns=["row", "asof", "symbol", "date"])
    kd = np.where(f.has_visible_evidence & pd.isna(f.evidence_known_date), np.datetime64("NaT", "ns"),
                  np.maximum(d.date.to_numpy(dtype="datetime64[ns]"),
                             np.where(pd.isna(f.evidence_known_date), d.date.to_numpy(dtype="datetime64[ns]"),
                                      f.evidence_known_date.to_numpy(dtype="datetime64[ns]"))))
    f = f.add_prefix("final_")
    f["final_known_date"] = pd.to_datetime(kd)
    return pd.concat([d[["symbol", "date"]].reset_index(drop=True), f], axis=1)


# ------------------------------------------------------------------------------------------------ returns and levels

_SERIES_NEED = ("symbol", "date", "close", "traded", "contiguous", "si", "ca_state", "log_k", "cash_price_units",
                "share_multiplier", "tr_identified", "split_identified")


def reconstruct_series(classified: pd.DataFrame) -> pd.DataFrame:
    """FEATURE PATH. Per-row return components, traded-to-traded returns and forward-cumulative continuity levels from
    a DECISION-TIME classification (classify_asof). Fails closed (RevisionNotFeatureSafe) on cutoff vintages or any
    frame not marked decision_time / feature_safe with knowledge_time == date; rejects final_/retro_/rev_ and
    CafeF-adjusted columns."""
    for c in ("pit_status", "feature_safe", "knowledge_time"):
        if c not in classified.columns:
            raise RevisionNotFeatureSafe(f"reconstruct_series needs classify_asof output (missing {c})")
    ok = (classified.pit_status == "decision_time").to_numpy() & (classified.feature_safe.to_numpy() == True)  # noqa: E712
    ok &= (pd.to_datetime(classified.knowledge_time) == pd.to_datetime(classified.date)).to_numpy()
    if not ok.all():
        raise RevisionNotFeatureSafe("only decision-time classifications (knowledge_time == date) are feature-safe; "
                                     "use revision_series_at for cutoff vintages")
    return _reconstruct(classified)


def _reconstruct(classified: pd.DataFrame) -> pd.DataFrame:
    reject_retrospective(classified, "reconstruct_series")
    reject_cafef_adjustment(classified, "reconstruct_series")
    miss = [c for c in _SERIES_NEED if c not in classified.columns]
    if miss:
        raise ValueError(f"reconstruct_series needs classify_asof output; missing {miss}")
    d = classified.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True).copy()
    sym = d.symbol.to_numpy()
    first = np.r_[True, sym[1:] != sym[:-1]]
    C = d.close.to_numpy(dtype=float)
    prevC = np.where(first, np.nan, np.r_[np.nan, C[:-1]])
    link = d.contiguous.to_numpy(bool) & (C > 0) & (prevC > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(link, np.log(C / prevC), np.nan)
        lk = d.log_k.to_numpy(dtype=float)
        cont = raw - lk
        ident = d.split_identified.to_numpy(bool) & np.isfinite(lk)
        m = d.share_multiplier.to_numpy(dtype=float)
        D = d.cash_price_units.to_numpy(dtype=float)
        split = np.where(ident, np.log(C * m / prevC), np.nan)
        tr_ok = d.tr_identified.to_numpy(bool) & np.isfinite(lk)
        tr = np.where(tr_ok, np.log((C * m + D) / prevC), np.nan)
    d["raw_log_i"], d["cont_log_i"], d["split_log_i"], d["tr_log_i"] = raw, cont, split, tr
    # traded-to-traded spans (j, t]
    traded = d.traded.to_numpy(bool) & (C > 0)
    n = len(d)
    idx = np.arange(n)
    last_tr = np.where(traded, idx, -1)
    last_tr = pd.Series(last_tr).where(last_tr >= 0).groupby(sym).ffill().to_numpy()
    prev_tr = np.where(first, np.nan, np.r_[np.nan, last_tr[:-1]])
    j = np.where(traded & np.isfinite(prev_tr), prev_tr, np.nan)
    jj = np.where(np.isfinite(j), j, 0).astype(int)
    reasons = np.where(traded & ~np.isfinite(j), "NO_PREVIOUS_TRADE", "").astype(object)

    def span(x):
        bad = ~np.isfinite(x)
        cs = np.cumsum(np.where(bad, 0.0, x))
        cb = np.cumsum(bad)
        s = cs - cs[jj]
        nb = cb - cb[jj]
        return np.where(np.isfinite(j) & (nb == 0), s, np.nan), np.isfinite(j) & (nb > 0)

    for name, x in (("ret_raw", raw), ("ret_continuity", cont), ("ret_split_adjusted", split), ("ret_total", tr)):
        d[name], unk = span(x)
        if name == "ret_continuity":
            reasons = np.where(unk, np.where(reasons == "", "SPAN_UNKNOWN", reasons + "|SPAN_UNKNOWN"), reasons)
        if name == "ret_total":
            nt = np.isfinite(d.ret_continuity.to_numpy()) & ~np.isfinite(d[name].to_numpy())
            reasons = np.where(nt, np.where(reasons == "", "TR_NOT_IDENTIFIED", reasons + "|TR_NOT_IDENTIFIED"), reasons)
    d["ret_span_sessions"] = np.where(np.isfinite(j), d.si.to_numpy() - d.si.to_numpy()[jj], np.nan)
    d["ret_reasons"] = reasons
    # forward-cumulative continuity level, new segment at every UNKNOWN factor / broken link
    brk = first | ~np.isfinite(lk) | ~link
    seg = pd.Series(brk.astype(int)).groupby(sym).cumsum().to_numpy()        # segment number within the symbol
    step = np.where(brk, 0.0, lk)
    cum = pd.Series(step).groupby([sym, seg]).cumsum().to_numpy()
    d["level_segment"] = seg
    d["level_continuity"] = np.where(C > 0, C * np.exp(-cum), np.nan)
    d["level_basis"] = "forward_from_segment_start"
    return d


def build_pit_series(rows, evidence, *, sessions, params: CAParams) -> pd.DataFrame:
    """FEATURE PATH: classify_asof + reconstruct_series (decision-time only; no asof argument by design)."""
    return reconstruct_series(classify_asof(rows, evidence, sessions=sessions, params=params))


_REV_KEEP = ("symbol", "date")


def revision_series_at(rows, evidence, knowledge_time, *, sessions, params: CAParams) -> pd.DataFrame:
    """REVISION-ONLY series: rows dated <= knowledge_time classified and reconstructed with evidence published <=
    knowledge_time. Every derived column is prefixed rev_ (incl. rev_knowledge_time, rev_feature_safe = False); rev_
    columns are rejected by the feature path. A value here may be used only by a computation performed at a time >=
    knowledge_time (e.g. a lookback statistic dated knowledge_time), never as the historical value of an earlier row."""
    v = classify_cutoff_vintage(rows, evidence, knowledge_time, sessions=sessions, params=params)
    r = _reconstruct(v)
    out = r[list(_REV_KEEP)].copy()
    rest = r.drop(columns=list(_REV_KEEP)).add_prefix("rev_")
    return pd.concat([out, rest], axis=1)


# ------------------------------------------------------------------------------------------------ per-cutoff event table

EVENT_TABLE_COLUMNS = ["cutoff", "symbol", "event_date", "decision_time", "known_date", "valid_until", "ca_state",
                       "ca_category", "log_k", "log_k_halfwidth", "factor_basis", "evidence_ids", "evidence_types",
                       "evidence_sources", "evidence_status", "evidence_known_date", "cash_price_units",
                       "share_multiplier", "tr_identified", "pit_status", "ca_reasons"]


def event_table_asof(rows: pd.DataFrame, evidence: pd.DataFrame | None, cutoff, *, sessions,
                     params: CAParams) -> pd.DataFrame:
    """Per-cutoff bitemporal corporate-action event table (interface for the later pipeline-integration PR).

    Uses only rows dated <= cutoff and evidence published <= cutoff. One row per (event, vintage): the decision-time
    vintage (known_date = event_date) and one more each time later-published evidence (<= cutoff) changes the
    classification (pit_status REVISED_BY_LATER_EVIDENCE). A feature at time t may use a vintage only if
    known_date <= t. Events = rows that are not NO_DISCONTINUITY in some vintage, plus evidence whose ex-date session is
    not attached to an observed row (EVIDENCE_EX_DATE_NOT_OBSERVED; ca_reasons gives EX_DATE_NOT_A_MARKET_SESSION,
    NO_SYMBOL_ROW_ON_EX_DATE or EX_DATE_AFTER_CUTOFF). Pending evidence is never attached to another session."""
    c = pd.Timestamp(cutoff)
    r = rows[pd.to_datetime(rows["date"]) <= c]
    _check_params(params)
    ev = _evidence_table(evidence)
    ev = ev[ev.published_date.notna() & (ev.published_date <= c)].reset_index(drop=True)
    d = _prepare(r, sessions, params)
    sess = _session_array(sessions)
    ev = _map_evidence(d, ev, sess[sess <= np.datetime64(c, "ns")], c)
    dd = d.date.to_numpy(dtype="datetime64[ns]")
    qr, qa = [np.arange(len(d))], [dd]
    if not ev.empty:
        m = ev[(ev.row >= 0)]
        pub = m.published_date.to_numpy(dtype="datetime64[ns]")
        later = pub > dd[m.row.to_numpy()]
        qr.append(m.row.to_numpy()[later])
        qa.append(pub[later])
    qrow, qasof = np.concatenate(qr), np.concatenate(qa)
    out = _classify(d, ev, qrow, qasof, params)
    out = out.sort_values(["row", "asof"], kind="mergesort")
    out = out.drop_duplicates(["row", "asof"])
    key = ["ca_state", "log_k", "evidence_ids", "factor_basis", "ca_reasons"]
    changed = np.zeros(len(out), bool)
    for k in key:
        x = out[k].to_numpy(dtype=object)
        px = np.r_[None, x[:-1]]
        both_nan = pd.isna(x) & pd.isna(px)
        changed |= ~both_nan & (x != px)
    keep = (out.row != out.row.shift()).to_numpy() | changed
    out = out[keep]
    ev_rows = out.groupby("row").ca_state.transform(lambda s: (s != NO_DISCONTINUITY).any())
    out = out[ev_rows.to_numpy()].copy()
    out["valid_until"] = out.groupby("row").asof.shift(-1)
    out = out.rename(columns={"date": "event_date", "asof": "known_date"})
    out["pit_status"] = np.where(out.known_date == out.event_date, "AS_OF_EVENT_DATE", "REVISED_BY_LATER_EVIDENCE")
    out["cutoff"] = c
    pend = ev[ev.row < 0] if not ev.empty else ev
    if len(pend):
        p = pd.DataFrame({"cutoff": c, "symbol": pend.symbol.to_numpy(), "event_date": pend.ex_date.to_numpy(),
                          "decision_time": pd.NaT, "known_date": pend.published_date.to_numpy(), "valid_until": pd.NaT,
                          "ca_state": EX_DATE_NOT_OBSERVED, "ca_category": CATEGORY[EX_DATE_NOT_OBSERVED],
                          "log_k": np.nan, "log_k_halfwidth": np.nan, "factor_basis": "",
                          "evidence_ids": pend.evidence_id.to_numpy(), "evidence_types": pend.action_type.to_numpy(),
                          "evidence_sources": pend.source_ref.to_numpy(), "evidence_status": pend.evidence_status.to_numpy(),
                          "evidence_known_date": pend.published_date.to_numpy(), "cash_price_units": np.nan,
                          "share_multiplier": np.nan, "tr_identified": False, "pit_status": "EX_DATE_NOT_OBSERVED",
                          "ca_reasons": pend.pending_reason.to_numpy()})
        out = pd.concat([out, p], ignore_index=True) if len(out) else p
    out = out.reindex(columns=EVENT_TABLE_COLUMNS)
    return out.sort_values(["symbol", "event_date", "known_date"], kind="mergesort").reset_index(drop=True)
