"""Point-in-time corporate-action detection, forward-cumulative adjustment and causal return reconstruction (PR 4).

Pure functions on explicit DataFrames. No file I/O, no global inputs, no CafeF `adjusted_close`. The legacy
hoseqa/adjustment.py (backward adjustment from the CafeF ratio) is archival and unchanged; nothing here imports it.
Full description, mathematics and the ASTRA remediation record: docs/CORPORATE_ACTIONS_PIT.md.

POINT-IN-TIME GUARANTEES ARE CONDITIONAL ON TRUSTWORTHY INPUT VINTAGES. The module can only check the provenance it is
given (row_available_at, knowledge_time, feature_safe, pit_status, evidence available_at); it cannot authenticate a
document or prove that a supplied price row was not revised later. `input_vintage` (required) records which basis the
caller asserts, and every output carries input_vintage_basis.

DECISION CLOCK (F5)
  Each market session t has a decision instant: date(t) + params.decision_time_local in Asia/Ho_Chi_Minh. Everything
  used for session t must have been available by that instant.
  * Evidence with a verified timestamp (available_at, ISO 8601 with UTC offset, plus available_at_basis) is available
    from the first session whose decision instant is >= available_at.
  * Date-only evidence (published_date only) is conservatively available from the FIRST SESSION AFTER published_date.
  * No published_date: never available as of any session (final view only).
  * Rights rules (validate_rights_rules) follow the same date-only rule on public_date.

OBSERVATIONS (per symbol and session t)
  C_t close (price units); on no-trade rows the carried reference. R_t exchange reference price (close - change).
  B_t witness base by explicit per-row ref_basis: 'prev_close' -> C_{t-1}; 'prev_average' -> previous average price
  (avg_price, previous row traded); 'unknown' -> no witness.

REFERENCE WITNESS
  g_t = log(R_t / B_t); discontinuity iff |R_t - B_t| > ref_tolerance_abs. Unreliability flags (each evaluated
  independently): FIRST_OBSERVATION, AFTER_GAP, VENUE_TRANSFER, RESET_CONTEXT, REF_MISSING, REF_NONPOSITIVE,
  REF_BASIS_UNKNOWN, BASE_UNAVAILABLE, BASE_STALE, REF_UNINFORMATIVE, CLOSE_BEYOND_REF_LIMIT. Visible evidence may
  resolve REF_UNINFORMATIVE ONLY when it is the sole flag (F1).

EVIDENCE (validate_ca_evidence; E3)
  One row = one document's statement about one action. document_id identifies the document, action_id the corporate
  action; a document may describe several actions, an action may be described by several documents. Same action: all
  effective documents must agree (else CONTRADICTORY); a document may supersede an earlier document of the same action
  (supersedes_document_id), from its own availability. Distinct actions on one date are composed, never collapsed;
  two actions with identical type and terms that are not listed together in at least one document are AMBIGUOUS
  (fail closed). Terms are per PRE-EVENT share: cash (VND), stock_ratio (new shares per old share), split_ratio
  (post-event shares per pre-event share), rights_ratio (rights shares per old share), rights subscription price (VND).
  A document attaches to the row whose date EQUALS its ex_date; otherwise it stays pending (never redated).

IMPLIED REFERENCE (E1, E2)  -- only single-group events; everything else is NOT_IDENTIFIED (UNKNOWN)
  cash            R* = B - sum(D)                (value conservation per pre-event share)
  stock / bonus   R* = B / (1 + sum(s))
  split           R* = B / m
  rights          R* from a dated, visible, venue-specific rights rule (validate_rights_rules) by the position of the
                  subscription price vs the threshold B (below / at / above): 'adjust_terp' -> (B + p r)/(1 + r),
                  'no_adjustment' -> B. No applicable rule -> UNKNOWN. No rule is committed in this repository.
  combined groups (e.g. cash + stock), 'other' actions, several rights actions -> NOT_IDENTIFIED.

STATES: NO_DISCONTINUITY, CONFIRMED_CORPORATE_ACTION, REFERENCE_DISCONTINUITY_UNKNOWN_CAUSE,
  CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED, EVIDENCE_REFERENCE_MISMATCH, EVIDENCE_WITHOUT_DISCONTINUITY,
  CONTRADICTORY_EVIDENCE, UNRELIABLE_REFERENCE, INSUFFICIENT_INFORMATION (+ EVIDENCE_EX_DATE_NOT_OBSERVED in the event
  table). Continuity factor log_k: 0 for NO_DISCONTINUITY (witness), g_t for CONFIRMED, unexplained_gap_policy (C1)
  for UNKNOWN_CAUSE / NOT_IDENTIFIED, NaN otherwise. Nothing is silently filled with 0 or 1.0.

ENTITLEMENTS (E4, E5)
  CONFIRMED cash / stock / split: m (shares per pre-event share) and D (cash per pre-event share) from evidence,
  entitlement_basis = 'evidence_confirmed'. NO_DISCONTINUITY: no entitlement is VERIFIED; under
  entitlement_absence_policy (required; C8) 'assume_none_within_tolerance' m = 1, D = 0 with entitlement_basis =
  'assumed_none_within_tolerance' (entitlement_verified = False); under 'unknown' they are NaN.

RETURNS (per consecutive-session link; F1, F2)
  link_i  previous row in the supplied frame is the previous market session and the row recorded at classification
  raw_i   = log(C_i / C_{i-1});  cont_i = raw_i - log_k_i
  split_i = log(m_i C_i / C_{i-1});  gent_i = log((m_i C_i + D_i) / C_{i-1})     (all NaN without link_i)
  ret_X(t) = sum over the traded-to-traded span (j, t]; NaN if any term is NaN.
  ret_gross_entitlement is a single-period gross entitlement return per link (ex-date accrual); summing it over a span
  or over time gives a HYPOTHETICAL index that reinvests every entitlement at the ex-date close. It is not investor
  P&L: payment dates, taxes, delivery, tradability and rights decisions are not modelled. entitlement_account()
  gives the cash-retaining buy-and-hold alternative (also hypothetical).

APIS
  classify_asof / build_pit_series / reconstruct_series(sessions=...): decision-time only, the feature path.
  classify_cutoff_vintage / revision_series_at (rev_*): revisions, not feature-safe.
  event_table_asof(c): bitemporal event table; membership and valid_until are vintage-local, so the table at t equals
      the as-of-t projection of any later table.
  final_classification (final_*): retrospective diagnostic.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pit_price_limits import EVIDENCE_RANK, VENUES

TZ = "Asia/Ho_Chi_Minh"
ROW_REQUIRED = ("symbol", "date", "venue", "close", "ref_price", "volume_match", "ref_basis")
ROW_OPTIONAL = {"avg_price": np.nan, "reset_context": "", "ref_limit_frac": np.nan, "row_available_at": ""}
PROVENANCE_COLUMNS = ("knowledge_time", "feature_safe", "pit_status", "row_available_at")
INPUT_VINTAGES = ("verified_per_row", "caller_asserted_pit")
REF_BASES = ("prev_close", "prev_average", "unknown")
RESET_CONTEXTS = ("", "first_trading_day", "relisting", "resumption_after_suspension", "venue_transfer", "other_reset")
UNEXPLAINED_GAP_POLICIES = ("unknown", "reference_implied_continuity")
ENTITLEMENT_ABSENCE_POLICIES = ("unknown", "assume_none_within_tolerance")

FORBIDDEN_COLUMNS = frozenset({"adjusted_close", "prev_adjusted_close", "log_ratio_cafef", "ratio_dlr", "ratio_dlr_robust",
                               "ratio_z", "ratio_step", "log_factor", "cafef_residual", "cafef_residual_dev",
                               "implied_factor_k", "factor_step", "event_class", "adj_open", "adj_high", "adj_low",
                               "adj_close"})
RETROSPECTIVE_PREFIXES = ("final_", "retro_", "rev_")

CA_EVIDENCE_COLUMNS = ["document_id", "action_id", "supersedes_document_id", "symbol", "ex_date", "action_type",
                       "cash_vnd_per_share", "stock_ratio", "split_ratio", "rights_ratio", "rights_price_vnd",
                       "published_date", "published_basis", "available_at", "available_at_basis", "source_ref",
                       "evidence_status", "notes"]
ACTION_TYPES = ("cash_dividend", "stock_dividend", "bonus_issue", "stock_split", "reverse_split", "rights_issue", "other")
_TERMS = ("cash_vnd_per_share", "stock_ratio", "split_ratio", "rights_ratio", "rights_price_vnd")
_GROUP = {"cash_dividend": "cash", "stock_dividend": "stock", "bonus_issue": "stock", "stock_split": "split",
          "reverse_split": "split", "rights_issue": "rights", "other": "other"}
_DOC_FIELDS = ("published_date", "published_basis", "available_at", "available_at_basis", "source_ref", "evidence_status")

RIGHTS_RULE_COLUMNS = ["rule_id", "venue", "effective_start", "effective_end", "public_date", "public_date_basis",
                       "end_known_date", "end_known_basis", "threshold_basis", "below_threshold", "at_threshold", "above_threshold", "source_ref",
                       "evidence_status", "notes"]
RIGHTS_OUTCOMES = ("adjust_terp", "no_adjustment")

NO_DISCONTINUITY = "NO_DISCONTINUITY"
CONFIRMED = "CONFIRMED_CORPORATE_ACTION"
UNKNOWN_CAUSE = "REFERENCE_DISCONTINUITY_UNKNOWN_CAUSE"
NOT_IDENTIFIED = "CORPORATE_ACTION_FACTOR_NOT_IDENTIFIED"
MISMATCH = "EVIDENCE_REFERENCE_MISMATCH"
EVIDENCE_NO_DISC = "EVIDENCE_WITHOUT_DISCONTINUITY"
CONTRADICTORY = "CONTRADICTORY_EVIDENCE"
UNRELIABLE = "UNRELIABLE_REFERENCE"
INSUFFICIENT = "INSUFFICIENT_INFORMATION"
EX_DATE_NOT_OBSERVED = "EVIDENCE_EX_DATE_NOT_OBSERVED"
STATES = (NO_DISCONTINUITY, CONFIRMED, UNKNOWN_CAUSE, NOT_IDENTIFIED, MISMATCH, EVIDENCE_NO_DISC, CONTRADICTORY,
          UNRELIABLE, INSUFFICIENT)
CATEGORY = {NO_DISCONTINUITY: "ordinary_market_movement", CONFIRMED: "confirmed_corporate_action",
            UNKNOWN_CAUSE: "reference_discontinuity_unknown_cause", NOT_IDENTIFIED: "insufficient_information",
            MISMATCH: "insufficient_information", EVIDENCE_NO_DISC: "insufficient_information",
            CONTRADICTORY: "insufficient_information", UNRELIABLE: "unreliable_reference",
            INSUFFICIENT: "insufficient_information", EX_DATE_NOT_OBSERVED: "insufficient_information"}

UNRELIABILITY_CODES = ("FIRST_OBSERVATION", "AFTER_GAP", "VENUE_TRANSFER", "RESET_CONTEXT", "REF_MISSING",
                       "REF_NONPOSITIVE", "REF_BASIS_UNKNOWN", "BASE_UNAVAILABLE", "BASE_STALE", "REF_UNINFORMATIVE",
                       "CLOSE_BEYOND_REF_LIMIT")
INSUFFICIENCY_CODES = ("CLOSE_INVALID", "UNKNOWN_VENUE", "DATE_NOT_IN_SESSIONS")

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
    "REF_UNINFORMATIVE_RESOLVED_BY_EVIDENCE": "sole flag REF_UNINFORMATIVE; visible evidence implies exactly R_t",
    "EX_DATE_NOT_YET_OBSERVED": "pending evidence: the ex_date session has not been observed yet",
    "EX_DATE_NOT_A_MARKET_SESSION": "pending evidence: ex_date is not in the market-session calendar (never redated)",
    "NO_SYMBOL_ROW_ON_EX_DATE": "pending evidence: ex_date is a market session without a row for the symbol",
    "EVIDENCE_PUBLICATION_UNKNOWN": "final view used evidence without an established availability",
    "POSITIVE_GAP_UNEXPLAINED": "reference above base without evidence: not accepted as a continuity factor",
    "POLICY_UNKNOWN": "unexplained_gap_policy='unknown': factor left UNKNOWN",
    "DOCUMENTS_DISAGREE": "effective documents of the same action state different terms",
    "ACTION_EX_DATE_CONFLICT": "effective documents of the same action name different ex-dates",
    "AMBIGUOUS_MULTIPLICITY": "several actions with identical type and terms not listed together in any document",
    "ACTION_AMENDED_BY_BELOW_MIN_EVIDENCE": "the only effective document of an action is below min_evidence",
    "COMBINED_EVENT_FORMULA_UNSUPPORTED": "several action groups on one date: no verified combined reference formula",
    "OTHER_ACTION_UNSUPPORTED": "action type 'other': reference effect not identified",
    "MULTIPLE_RIGHTS_UNSUPPORTED": "several rights actions on one date",
    "RIGHTS_RULE_UNAVAILABLE": "no dated, visible, venue-specific rights rule applies",
    "RIGHTS_RULE_CONFLICT": "applicable rights rules disagree",
    "RIGHTS_NO_ADJUSTMENT_RULE": "rights rule: no reference adjustment for this subscription price",
    "CASH_NOT_BELOW_BASE": "cash entitlement >= witness base",
    "IMPLIED_REFERENCE_INVALID": "theoretical reference non-finite, non-positive or not distinguishable from zero",
    "EFFECT_WITHIN_TOLERANCE": "evidence-implied reference change is within the tolerance",
    "ENTITLEMENT_ABSENCE_NOT_VERIFIED": "no evidence; absence of entitlements not verified (policy 'unknown')",
    "ENTITLEMENT_RETURN_NOT_IDENTIFIED": "gross entitlement return not identified for the span",
    "NO_PREVIOUS_TRADE": "no earlier traded row in the symbol",
    "PREDECESSOR_NOT_SUPPLIED": "the classified predecessor of this row is not in the supplied frame",
    "SPAN_UNKNOWN": "span contains a row whose factor or consecutive-session link is UNKNOWN",
}


class CafefAdjustmentRejected(ValueError):
    """CafeF adjusted_close (or a quantity derived from it) was offered to the primary PIT path."""


class CAEvidenceError(ValueError):
    pass


class RevisionNotFeatureSafe(ValueError):
    """A cutoff vintage / revision (later knowledge applied to earlier rows) was offered to the feature path."""


class InputProvenanceError(ValueError):
    """Input rows carry provenance that contradicts decision-time use (later knowledge, revised values, unsafe flag)."""


class ClassificationIntegrityError(ValueError):
    """A classified frame no longer matches the sequence it was classified on (deleted, reordered or revised rows)."""


@dataclass(frozen=True)
class CAParams:
    """All choices are explicit (no defaults). Values used by the tests are test settings, not approved choices."""
    ref_tolerance_abs: float          # price units (open decision C2)
    price_unit_vnd: float             # VND per price unit
    min_evidence: str                 # EVIDENCE_RANK key (E1)
    unexplained_gap_policy: str       # C1
    entitlement_absence_policy: str   # C8
    decision_time_local: str          # 'HH:MM' Asia/Ho_Chi_Minh (C9)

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
        if self.entitlement_absence_policy not in ENTITLEMENT_ABSENCE_POLICIES:
            raise ValueError(f"entitlement_absence_policy must be one of {ENTITLEMENT_ABSENCE_POLICIES} (no default), "
                             f"got {self.entitlement_absence_policy!r}")
        if not isinstance(self.decision_time_local, str) or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d",
                                                                             self.decision_time_local):
            raise ValueError(f"decision_time_local must be 'HH:MM' (Asia/Ho_Chi_Minh), got {self.decision_time_local!r}")

    @property
    def decision_offset(self) -> pd.Timedelta:
        h, m = self.decision_time_local.split(":")
        return pd.Timedelta(hours=int(h), minutes=int(m))


# ------------------------------------------------------------------------------------------------ guards and parsing

def reject_cafef_adjustment(df: pd.DataFrame, what: str = "rows") -> None:
    bad = sorted(c for c in df.columns if c in FORBIDDEN_COLUMNS or "adjusted" in str(c).lower())
    if bad:
        raise CafefAdjustmentRejected(f"{what}: CafeF adjusted_close-derived columns are not allowed in the PIT path: {bad}")


def reject_retrospective(df: pd.DataFrame, what: str = "input") -> None:
    bad = sorted(c for c in df.columns if str(c).startswith(RETROSPECTIVE_PREFIXES))
    if bad:
        raise ValueError(f"{what}: retrospective/final columns must never feed as-of outputs: {bad}")


_BLANK = ("", "nan", "NaT", "None", "<NA>")


def _dates(s: pd.Series, col: str, err=CAEvidenceError) -> pd.Series:
    s = s.astype(str).str.strip()
    blank = s.isna() | s.isin(_BLANK)                     # true missing values (pandas 3) are blank too
    bad = ~blank & ~s.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    if bad.any():
        raise err(f"{col}: non-ISO dates {sorted(set(s[bad]))}")
    return pd.to_datetime(s.where(~blank, None), format="%Y-%m-%d")


_TS_RE = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?([+-]\d{2}:\d{2}|Z)"


def _timestamps(s: pd.Series, col: str, err=CAEvidenceError) -> pd.Series:
    """ISO 8601 timestamps WITH an explicit UTC offset -> tz-aware (Asia/Ho_Chi_Minh). Blank -> NaT."""
    s = s.astype(str).str.strip()
    blank = s.isna() | s.isin(_BLANK)                     # true missing values (pandas 3) are blank too
    bad = ~blank & ~s.str.fullmatch(_TS_RE)
    if bad.any():
        raise err(f"{col}: timestamps must be ISO 8601 with a UTC offset, got {sorted(set(s[bad]))[:3]}")
    out = pd.Series(pd.NaT, index=s.index, dtype=f"datetime64[ns, {TZ}]")
    if (~blank).any():
        out[~blank] = pd.to_datetime(s[~blank], utc=True).dt.tz_convert(TZ)
    return out


def _num(s: pd.Series, col: str) -> pd.Series:
    s = s.astype(str).str.strip()
    blank = s.isna() | s.isin(_BLANK)
    out = pd.to_numeric(s.where(~blank, None), errors="coerce")
    if (out.isna() & ~blank).any():
        raise CAEvidenceError(f"{col}: non-numeric values")
    if np.isinf(out.astype(float)).any():
        raise CAEvidenceError(f"{col}: non-finite values (inf) are not valid economic terms")
    return out.astype(float)


def _date_labels(values, what: str, err=ValueError) -> pd.Series:
    """B1: session labels must be canonical DATE-ONLY, timezone-naive dates. A time of day, a timezone, a missing or a
    malformed value is rejected BEFORE any decision-clock arithmetic (the decision instant is date + clock)."""
    s = pd.Series(values).reset_index(drop=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            t = pd.to_datetime(s, errors="coerce")
    except (ValueError, TypeError) as exc:
        raise err(f"{what}: unparseable session labels ({exc})") from None
    if not pd.api.types.is_datetime64_any_dtype(t) or getattr(t.dt, "tz", None) is not None:
        raise err(f"{what}: session labels must be timezone-naive dates")
    if t.isna().any():
        raise err(f"{what}: missing or malformed session labels")
    if (t != t.dt.normalize()).any():
        raise err(f"{what}: session labels must be date-only (a time of day was supplied)")
    return t.astype("datetime64[ns]")


def _session_array(sessions) -> np.ndarray:
    sess = np.sort(_date_labels(sessions, "sessions").unique()).astype("datetime64[ns]")
    if len(sess) == 0:
        raise ValueError("sessions: an explicit market session calendar is required")
    return sess


def _decision_instants(dates, params: CAParams) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(dates)).tz_localize(TZ) + params.decision_offset


def _first_session_available(sess: np.ndarray, params: CAParams, ts: pd.Series, date_only: pd.Series) -> np.ndarray:
    """First session at whose decision instant the item is available: verified timestamp -> first session with
    instant >= ts; date-only -> first session strictly after the date; neither -> NaT."""
    inst = _decision_instants(sess, params)
    out = np.full(len(ts), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    has_ts = ts.notna().to_numpy()
    if has_ts.any():
        p = inst.searchsorted(pd.DatetimeIndex(ts[has_ts]), side="left")
        ok = p < len(sess)
        v = np.full(int(has_ts.sum()), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        v[ok] = sess[p[ok]]
        out[has_ts] = v
    dd = ~has_ts & date_only.notna().to_numpy()
    if dd.any():
        p = np.searchsorted(sess, date_only[dd].to_numpy(dtype="datetime64[ns]"), side="right")
        ok = p < len(sess)
        v = np.full(int(dd.sum()), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        v[ok] = sess[p[ok]]
        out[dd] = v
    return out


# ------------------------------------------------------------------------------------------------ evidence

@dataclass(frozen=True, eq=False)
class ValidatedEvidence:
    """Result of validate_ca_evidence. Entry points re-validate `raw` (never trust `table`)."""
    raw: pd.DataFrame
    table: pd.DataFrame

    def __len__(self):
        return len(self.table)


def validate_ca_evidence(raw) -> ValidatedEvidence:
    """Validate dated corporate-action evidence (schema CA_EVIDENCE_COLUMNS exactly; see module docstring)."""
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
    raw = raw.copy().reset_index(drop=True)
    e = raw.copy()
    for c in ("document_id", "action_id", "supersedes_document_id", "symbol", "action_type", "published_basis",
              "available_at_basis", "source_ref", "evidence_status", "notes"):
        e[c] = e[c].astype(object).fillna("").astype(str).str.strip()
    if (e.document_id == "").any() or (e.action_id == "").any():
        raise CAEvidenceError("document_id and action_id are required")
    if e.duplicated(["document_id", "action_id"]).any():
        raise CAEvidenceError("(document_id, action_id) must be unique: one statement per document and action")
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
    for a, g in e.groupby("action_id"):
        if g.symbol.nunique() > 1 or g.action_type.nunique() > 1:
            raise CAEvidenceError(f"action {a}: symbol and action_type must be the same in every document")
    e["ex_date"] = _dates(e.ex_date, "ex_date")
    if e.ex_date.isna().any():
        raise CAEvidenceError("ex_date is required")
    e["published_date"] = _dates(e.published_date, "published_date")
    if (e.published_date.notna() & (e.published_basis == "")).any():
        raise CAEvidenceError("published_date needs a published_basis")
    e["available_at"] = _timestamps(e.available_at, "available_at")
    if (e.available_at.notna() & (e.available_at_basis == "")).any():
        raise CAEvidenceError("available_at needs an available_at_basis (e.g. verified publication timestamp)")
    if (e.available_at.notna() & e.published_date.isna()).any():
        raise CAEvidenceError("available_at requires a published_date")
    loc_day = e.available_at.dt.tz_localize(None).dt.normalize()
    if (e.available_at.notna() & (loc_day < e.published_date)).any():
        raise CAEvidenceError("available_at (local date) cannot precede the document's published_date")
    for d_, g in e.groupby("document_id"):
        for f in _DOC_FIELDS:
            if g[f].astype(str).nunique() > 1:
                raise CAEvidenceError(f"document {d_}: {f} must be identical on every row of the document")
    sup = e.supersedes_document_id
    for i in np.where(sup != "")[0]:
        tgt = e[(e.document_id == sup[i]) & (e.action_id == e.action_id[i])]
        if sup[i] == e.document_id[i] or tgt.empty:
            raise CAEvidenceError(f"{e.document_id[i]}: supersedes_document_id must name another document of the "
                                  "same action")
        tp, sp = tgt.published_date.iloc[0], e.published_date[i]
        if pd.isna(sp) or (pd.notna(tp) and sp < tp):
            raise CAEvidenceError(f"{e.document_id[i]}: a superseding document must be dated on/after the superseded one")
    # B3: one edge per (document, action) node -> (superseded document, same action); every node is walked, so the
    # check does not depend on row order or on other actions of the same document
    edge = {(d_, a_): (s_, a_) for d_, a_, s_ in zip(e.document_id, e.action_id, sup) if s_}
    for start in edge:
        seen, cur = set(), start
        while cur in edge:
            if cur in seen:
                raise CAEvidenceError(f"supersession cycle in action {start[1]}")
            seen.add(cur)
            cur = edge[cur]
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
                raise CAEvidenceError(f"{t}: {c} must be blank (one action per row)")
    pos = lambda c, t: e.loc[e.action_type == t, c]  # noqa: E731
    if (pos("cash_vnd_per_share", "cash_dividend") <= 0).any() or (pos("stock_ratio", "stock_dividend") <= 0).any() \
            or (pos("stock_ratio", "bonus_issue") <= 0).any() or (pos("rights_ratio", "rights_issue") <= 0).any() \
            or (pos("rights_price_vnd", "rights_issue") < 0).any():
        raise CAEvidenceError("terms must be positive")
    if (pos("split_ratio", "stock_split") <= 1).any() or not pos("split_ratio", "reverse_split").between(0, 1, "neither").all():
        raise CAEvidenceError("split_ratio must be > 1 for stock_split and in (0, 1) for reverse_split")
    e["evidence_rank"] = e.evidence_status.map(EVIDENCE_RANK).astype(int)
    return ValidatedEvidence(raw=raw, table=e)


def _evidence_table(evidence) -> pd.DataFrame:
    """Always re-validate from raw columns (ranks recomputed)."""
    return validate_ca_evidence(evidence).table


@dataclass(frozen=True, eq=False)
class RightsRules:
    raw: pd.DataFrame
    table: pd.DataFrame


def validate_rights_rules(raw) -> RightsRules:
    """Dated, venue-specific rights-issue reference rules (E2). threshold_basis must be 'witness_base' (the threshold
    is the reference basis B of the ex-date). For a subscription price below / at / above the threshold, each rule
    states 'adjust_terp' or 'no_adjustment'. NO RULE IS COMMITTED IN THIS REPOSITORY; without an applicable rule every
    rights issue is NOT_IDENTIFIED.

    Expiry has its own provenance: end_known_date / end_known_basis date the publication of the END itself. As of a
    session, an effective_end is honoured only from the first session after end_known_date (date-only rule); an
    effective_end WITHOUT end_known_date is retrospectively learned metadata: honoured only in the final view, never in
    as-of decisions (the rule continues as known; a differing, visible successor then gives RIGHTS_RULE_CONFLICT)."""
    if raw is None:
        raw = pd.DataFrame(columns=RIGHTS_RULE_COLUMNS)
    if isinstance(raw, RightsRules):
        raw = raw.raw
    if not isinstance(raw, pd.DataFrame) or list(raw.columns) != RIGHTS_RULE_COLUMNS:
        raise CAEvidenceError(f"rights rules must have columns {RIGHTS_RULE_COLUMNS}")
    raw = raw.copy().reset_index(drop=True)
    r = raw.copy()
    for c in ("rule_id", "venue", "public_date_basis", "end_known_basis", "threshold_basis", "below_threshold", "at_threshold",
              "above_threshold", "source_ref", "evidence_status", "notes"):
        r[c] = r[c].astype(object).fillna("").astype(str).str.strip()
    if (r.rule_id == "").any() or r.rule_id.duplicated().any():
        raise CAEvidenceError("rule_id must be present and unique")
    if not r.venue.isin(VENUES).all():
        raise CAEvidenceError("rights rules: unknown venue")
    if not (r.threshold_basis == "witness_base").all():
        raise CAEvidenceError("rights rules: only threshold_basis='witness_base' is supported")
    for c in ("below_threshold", "at_threshold", "above_threshold"):
        if not r[c].isin(RIGHTS_OUTCOMES).all():
            raise CAEvidenceError(f"rights rules: {c} must be one of {RIGHTS_OUTCOMES}")
    if not r.evidence_status.isin(list(EVIDENCE_RANK)).all() or (r.source_ref == "").any():
        raise CAEvidenceError("rights rules: evidence_status and source_ref are required")
    for c in ("effective_start", "effective_end", "public_date", "end_known_date"):
        r[c] = _dates(r[c], c)
    if r.effective_start.isna().any() or r.public_date.isna().any() or (r.public_date_basis == "").any():
        raise CAEvidenceError("rights rules: effective_start, public_date and public_date_basis are required")
    if (r.effective_end.notna() & (r.effective_end < r.effective_start)).any():
        raise CAEvidenceError("rights rules: effective_end before effective_start")
    if (r.end_known_date.notna() & (r.effective_end.isna() | (r.end_known_basis == ""))).any():
        raise CAEvidenceError("rights rules: end_known_date needs an effective_end and an end_known_basis")
    if (r.end_known_date.notna() & (r.end_known_date < r.public_date)).any():
        raise CAEvidenceError("rights rules: end_known_date cannot precede the rule's public_date")
    r["evidence_rank"] = r.evidence_status.map(EVIDENCE_RANK).astype(int)
    return RightsRules(raw=raw, table=r)


def assert_rights_rules_append_only(previous, current) -> RightsRules:
    """Historical rights-rule CONTRACT (ASTRA second audit). A rights-rule table is an append-only, versioned record:
    every rule row that was ever supplied (a previously validated table) must reappear UNCHANGED in any later table;
    nothing may be removed or rewritten. A later-learned change (e.g. an extension of a known effective_end) must be a
    NEW row (new rule_id) with its own public_date / end_known_date provenance, never an overwrite of the old row. This
    function enforces the contract between two supplied versions; it cannot prove that a single current snapshot was
    available historically -- a snapshot without its version history is not evidence of historical availability."""
    prev, cur = validate_rights_rules(previous), validate_rights_rules(current)
    norm = lambda t: t.raw.astype(object).fillna("").astype(str).apply(lambda c: c.str.strip()).set_index("rule_id")  # noqa: E731
    p_, c_ = norm(prev), norm(cur)
    missing = sorted(set(p_.index) - set(c_.index))
    if missing:
        raise CAEvidenceError(f"rights rules are append-only: previously supplied rule(s) removed {missing}")
    changed = sorted(r for r in p_.index if not p_.loc[r].equals(c_.loc[r]))
    if changed:
        raise CAEvidenceError(f"rights rules are append-only: previously supplied rule(s) rewritten {changed}; "
                              "record a later-learned change as a new dated rule row")
    return cur


def _rules_table(rules) -> pd.DataFrame:
    return validate_rights_rules(rules).table


# ------------------------------------------------------------------------------------------------ rows

def _check_params(params, input_vintage):
    if not isinstance(params, CAParams):
        raise TypeError("params must be a CAParams (no defaults)")
    if input_vintage not in INPUT_VINTAGES:
        raise ValueError(f"input_vintage must be one of {INPUT_VINTAGES} (no default), got {input_vintage!r}")


def _validate_provenance(d: pd.DataFrame, params: CAParams, input_vintage: str) -> None:
    """F3: upstream provenance is validated, never overwritten. Raises InputProvenanceError on contradiction."""
    if "feature_safe" in d.columns and not (d.feature_safe.astype(object) == True).all():  # noqa: E712
        raise InputProvenanceError("input rows marked feature_safe = False (or unknown) cannot enter the feature path")
    if "pit_status" in d.columns and not (d.pit_status == "decision_time").all():
        raise InputProvenanceError("input rows with pit_status other than 'decision_time' (e.g. a revision vintage)")
    if "knowledge_time" in d.columns:
        # Schema: an input knowledge_time is a DATE-ONLY session label (the decision session the row belongs to). A
        # time-of-day or timezone is never truncated: availability instants belong in row_available_at, which is
        # compared with the decision instant. Anything else is rejected (fail closed).
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)          # unparseable labels become NaT and are rejected
                kt = pd.to_datetime(d.knowledge_time, errors="coerce")
        except (ValueError, TypeError) as exc:
            raise InputProvenanceError(f"input knowledge_time unparseable as a date-only label: {exc}") from None
        if not pd.api.types.is_datetime64_any_dtype(kt) or getattr(kt.dt, "tz", None) is not None:
            raise InputProvenanceError("input knowledge_time must be a date-only session label; put availability "
                                       "timestamps in row_available_at")
        if kt.isna().any():
            raise InputProvenanceError("input knowledge_time missing or unparseable")
        if (kt != kt.dt.normalize()).any():
            raise InputProvenanceError("input knowledge_time carries a time of day: it must be a date-only session "
                                       "label (use row_available_at for availability instants)")
        if (kt != d.date).any():
            raise InputProvenanceError("input knowledge_time differs from the row date: later knowledge in the input")
    av = _timestamps(d.row_available_at.fillna(""), "row_available_at", InputProvenanceError)
    inst = _decision_instants(d.date, params)
    late = av.notna().to_numpy() & (av.to_numpy() > inst.to_numpy())
    if late.any():
        raise InputProvenanceError(f"{int(late.sum())} row(s) became available after their session's decision "
                                   "instant (retrospectively revised input)")
    if input_vintage == "verified_per_row" and av.isna().any():
        raise InputProvenanceError("input_vintage='verified_per_row' requires row_available_at on every row")
    d["row_available_at"] = av


def _prepare(rows: pd.DataFrame, sessions, params: CAParams, input_vintage: str) -> pd.DataFrame:
    reject_cafef_adjustment(rows)
    reject_retrospective(rows, "rows")
    miss = [c for c in ROW_REQUIRED if c not in rows.columns]
    if miss:
        raise ValueError(f"rows: missing required columns {miss}")
    d = rows.copy()
    for c, v in ROW_OPTIONAL.items():
        if c not in d.columns:
            d[c] = v
    d["date"] = _date_labels(d["date"], "rows.date", InputProvenanceError).to_numpy()
    d = d.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    if d.duplicated(["symbol", "date"]).any():
        raise InputProvenanceError("rows: duplicate (symbol, date) -- several vintages of one row are not allowed")
    _validate_provenance(d, params, input_vintage)
    d["reset_context"] = d.reset_context.fillna("").astype(str)
    if not d.ref_basis.isin(REF_BASES).all():
        raise ValueError(f"ref_basis must be one of {REF_BASES}")
    if not d.reset_context.isin(RESET_CONTEXTS).all():
        raise ValueError(f"reset_context must be one of {RESET_CONTEXTS}")
    for c in ("close", "ref_price", "volume_match", "avg_price", "ref_limit_frac"):
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    sess = _session_array(sessions)
    d["si"] = _session_index(sess, d.date)
    sym = d.symbol.to_numpy()
    first = np.r_[True, sym[1:] != sym[:-1]]
    sh = lambda c, fill=np.nan: np.where(first, fill, np.r_[fill, d[c].to_numpy()[:-1]])  # noqa: E731
    d["prev_date"] = pd.to_datetime(np.where(first, np.datetime64("NaT", "ns"),
                                             np.r_[np.datetime64("NaT", "ns"), d.date.to_numpy()[:-1]]))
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
    insuff = np.zeros(len(d), bool)
    for k in INSUFFICIENCY_CODES:
        insuff |= codes[k]
    unrel = np.zeros(len(d), bool)
    for k in UNRELIABILITY_CODES:
        unrel |= codes[k]
    # F1: every other flag evaluated independently; REF_UNINFORMATIVE is resolvable only when it is the sole flag
    others = np.zeros(len(d), bool)
    for k in UNRELIABILITY_CODES:
        if k != "REF_UNINFORMATIVE":
            others |= codes[k]
    d["_insufficient"] = insuff
    d["_unreliable"] = unrel & ~insuff
    d["_uninformative_only"] = codes["REF_UNINFORMATIVE"] & ~others & ~insuff
    rs = np.full(len(d), "", dtype=object)
    for k, m in codes.items():
        rs = np.where(m, np.where(rs == "", k, rs + "|" + k), rs)
    d["_base_reasons"] = rs
    d["_disc"] = np.abs(R - base) > tol
    with np.errstate(invalid="ignore", divide="ignore"):
        d["_halfwidth"] = tol / R + tol / base
    d["input_vintage_basis"] = "verified_row_available_at" if input_vintage == "verified_per_row" else "caller_asserted"
    return d


def _session_index(sess: np.ndarray, dates) -> np.ndarray:
    dv = pd.to_datetime(pd.Series(dates)).to_numpy(dtype="datetime64[ns]")
    pos = np.searchsorted(sess, dv)
    found = (pos < len(sess)) & (sess[np.minimum(pos, len(sess) - 1)] == dv)
    return np.where(found, pos, -1)


def _attach(d: pd.DataFrame, ev: pd.DataFrame, sess: np.ndarray, params: CAParams) -> pd.DataFrame:
    """Exact (symbol, ex_date) attachment (-1 = pending) and availability session of each evidence row."""
    ev = ev.copy()
    ev["avail"] = _first_session_available(sess, params, ev.available_at, ev.published_date) if len(ev) else \
        np.array([], dtype="datetime64[ns]")
    ev["row"] = -1
    if ev.empty:
        return ev
    key = pd.Series(d.index.to_numpy(), index=pd.MultiIndex.from_arrays([d.symbol.to_numpy(), d.date.to_numpy()]))
    hit = key.reindex(pd.MultiIndex.from_arrays([ev.symbol.to_numpy(), ev.ex_date.to_numpy()]))
    ev["row"] = hit.fillna(-1).to_numpy().astype(int)
    return ev


# ------------------------------------------------------------------------------------------------ composition

def _effective_docs(ev: pd.DataFrame, action: str, k, final: bool) -> pd.DataFrame:
    """Documents of an action effective at decision session k: available (final: all), not superseded by an available
    document of the same action."""
    a = ev[ev.action_id == action]
    vis = a if final else a[a.avail.notna() & (a.avail.to_numpy(dtype="datetime64[ns]") <= k)]
    sup = set(vis.supersedes_document_id[vis.supersedes_document_id != ""])
    return vis[~vis.document_id.isin(sup)]


def _compose(ev: pd.DataFrame, row_idx: int, row_date, k, rank: int, unit: float, final: bool) -> dict | None:
    """Compose the actions attached to row row_idx as known at k. None = no usable evidence."""
    attached = ev[ev.row == row_idx]
    if attached.empty:
        return None
    reasons, actions, docs_used = [], [], []
    for a in sorted(attached.action_id.unique()):
        eff_all = _effective_docs(ev, a, k, final)
        if eff_all.empty:
            continue
        eff = eff_all[eff_all.evidence_rank >= rank]
        if eff.empty:
            allv = ev[ev.action_id == a]
            vis = allv if final else allv[allv.avail.notna() & (allv.avail.to_numpy(dtype="datetime64[ns]") <= k)]
            if (eff_all.supersedes_document_id != "").any() and (vis.evidence_rank >= rank).any():
                # a usable document was superseded by a document below min_evidence: fail closed, do not ignore
                reasons.append("ACTION_AMENDED_BY_BELOW_MIN_EVIDENCE")
                actions.append({"action_id": a, "group": "unusable", "type": eff_all.action_type.iloc[0], "terms": None,
                                "docs": set(eff_all.document_id)})
                docs_used.append(eff_all)
            continue
        on_row = eff.ex_date == pd.Timestamp(row_date)
        if not on_row.any():
            continue                                             # amended to another ex-date
        docs_used.append(eff)
        if not on_row.all():
            reasons.append("ACTION_EX_DATE_CONFLICT")
        terms = eff[list(_TERMS)].to_numpy(dtype=float)
        same = all(np.allclose(np.nan_to_num(terms[0], nan=-1), np.nan_to_num(x, nan=-1), rtol=1e-12, atol=1e-12)
                   for x in terms)
        if not same:
            reasons.append("DOCUMENTS_DISAGREE")
        actions.append({"action_id": a, "group": _GROUP[eff.action_type.iloc[0]], "type": eff.action_type.iloc[0],
                        "terms": terms[0], "docs": set(eff.document_id)})
    if not actions:
        return None
    used = pd.concat(docs_used)
    c = {"reasons": reasons, "groups": {x["group"] for x in actions}, "actions": actions,
         "document_ids": "|".join(sorted(set(used.document_id))), "action_ids": "|".join(sorted({x["action_id"] for x in actions})),
         "types": "|".join(sorted({x["type"] for x in actions})), "sources": " || ".join(sorted(set(used.source_ref))),
         "status": used.evidence_status.iloc[int(used.evidence_rank.argmin())],
         "avail": used.avail.max() if used.avail.notna().all() else pd.NaT,
         "avail_unknown": bool(used.avail.isna().any())}
    # E3: distinct actions are composed; identical-term actions not co-listed in one document are ambiguous
    for g in ("cash", "stock", "split"):
        acts = [x for x in actions if x["group"] == g]
        if g == "split" and len(acts) > 1:
            reasons.append("AMBIGUOUS_MULTIPLICITY")
        for i in range(len(acts)):
            for j in range(i + 1, len(acts)):
                if np.allclose(np.nan_to_num(acts[i]["terms"], nan=-1), np.nan_to_num(acts[j]["terms"], nan=-1)) \
                        and not (acts[i]["docs"] & acts[j]["docs"]):
                    reasons.append("AMBIGUOUS_MULTIPLICITY")
    c["contradictory"] = any(r in reasons for r in ("DOCUMENTS_DISAGREE", "ACTION_EX_DATE_CONFLICT",
                                                    "AMBIGUOUS_MULTIPLICITY"))
    T = lambda x, col: x["terms"][_TERMS.index(col)]  # noqa: E731
    c["D"] = sum(T(x, "cash_vnd_per_share") for x in actions if x["group"] == "cash") / unit
    c["s"] = sum(T(x, "stock_ratio") for x in actions if x["group"] == "stock")
    sp = [x for x in actions if x["group"] == "split"]
    c["m_split"] = T(sp[0], "split_ratio") if sp else 1.0
    rt = [x for x in actions if x["group"] == "rights"]
    c["rights"] = [(T(x, "rights_ratio"), T(x, "rights_price_vnd") / unit) for x in rt]
    c["reasons"] = list(dict.fromkeys(reasons))
    return c


def _rights_outcome(rules: pd.DataFrame, venue, date, k, rank: int, p: float, B: float, final: bool):
    """(outcome or None, reason)."""
    if rules.empty:
        return None, "RIGHTS_RULE_UNAVAILABLE"
    r = rules[(rules.venue == venue) & (rules.effective_start <= date) & (rules.evidence_rank >= rank)]
    past_end = r.effective_end.notna() & (r.effective_end < date)
    if final:
        r = r[~past_end]                                         # retrospective view: every recorded end
    else:
        r = r[r.avail.notna() & (r.avail.to_numpy(dtype="datetime64[ns]") <= k)]
        past_end = past_end.loc[r.index]
        end_known = r.end_avail.notna() & (r.end_avail.to_numpy(dtype="datetime64[ns]") <= k)
        r = r[~(past_end & end_known)]                           # an end counts only once its own publication is known
    if r.empty:
        return None, "RIGHTS_RULE_UNAVAILABLE"
    pos = "at_threshold" if abs(p - B) <= 1e-9 * max(1.0, abs(B)) else ("below_threshold" if p < B else "above_threshold")
    outs = set(r[pos])
    if len(outs) > 1:
        return None, "RIGHTS_RULE_CONFLICT"
    return outs.pop(), ""


def _implied_ref(c: dict, B: float, venue, date, k, rules: pd.DataFrame, rank: int, final: bool):
    """(R* or None, reason, entitlements_identified). Single-group events only (E1/E2)."""
    gs = c["groups"]
    if "unusable" in gs:
        return None, "ACTION_AMENDED_BY_BELOW_MIN_EVIDENCE", False
    if "other" in gs:
        return None, "OTHER_ACTION_UNSUPPORTED", False
    if len(gs) > 1:
        return None, "COMBINED_EVENT_FORMULA_UNSUPPORTED", False
    g = next(iter(gs))
    if g == "cash":
        return (B - c["D"], "", True) if c["D"] < B else (None, "CASH_NOT_BELOW_BASE", False)
    if g == "stock":
        return B / (1 + c["s"]), "", True
    if g == "split":
        return B / c["m_split"], "", True
    if len(c["rights"]) > 1:
        return None, "MULTIPLE_RIGHTS_UNSUPPORTED", False
    r, p = c["rights"][0]
    out, why = _rights_outcome(rules, venue, date, k, rank, p, B, final)
    if out is None:
        return None, why, False
    if out == "no_adjustment":
        return B, "RIGHTS_NO_ADJUSTMENT_RULE", False
    return (B + p * r) / (1 + r), "", False


def _valid_implied(res, B: float, tol: float):
    """B4: a theoretical reference must be a finite, positive price distinguishable from zero (> tolerance) and the
    base must be finite and positive; otherwise the event is NOT_IDENTIFIED."""
    Rs, why, ident = res
    if Rs is None:
        return res
    if not (np.isfinite(B) and B > 0 and np.isfinite(Rs) and Rs > tol):
        return None, "IMPLIED_REFERENCE_INVALID", False
    return res


# ------------------------------------------------------------------------------------------------ core classification

def _add(s, code):
    return code if not s else (s if code in s.split("|") else s + "|" + code)


def _classify(d: pd.DataFrame, ev: pd.DataFrame, rules: pd.DataFrame, qrow: np.ndarray, qasof: np.ndarray,
              params: CAParams, final: bool = False) -> pd.DataFrame:
    """Classify queries (row qrow[j] evaluated at decision session qasof[j]). Market inputs: the row and its previous
    row only. Evidence and rules: available by qasof[j] (final=True: everything)."""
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
    dates = d.date.to_numpy()[qrow]
    venues = d.venue.to_numpy()[qrow]
    state = np.full(n, "", dtype=object)
    logk = np.full(n, np.nan)
    basis = np.full(n, "", dtype=object)
    extra = np.full(n, "", dtype=object)
    cols = {k: np.full(n, "", dtype=object) for k in ("document_ids", "action_ids", "evidence_types",
                                                      "evidence_sources", "evidence_status")}
    ev_avail = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    ev_avail_unknown = np.zeros(n, bool)
    cash = np.full(n, np.nan)
    mult = np.full(n, np.nan)
    ent_basis = np.full(n, "", dtype=object)
    has_ev = np.zeros(n, bool)
    implied = ev.row.to_numpy() if len(ev) else np.array([], int)
    policy_implied = params.unexplained_gap_policy == "reference_implied_continuity"
    assume_none = params.entitlement_absence_policy == "assume_none_within_tolerance"
    for j in range(n):
        c = None
        if len(ev) and (implied == qrow[j]).any():
            c = _compose(ev, int(qrow[j]), dates[j], qasof[j], rank, unit, final)
        if c is not None:
            has_ev[j] = True
            cols["document_ids"][j], cols["action_ids"][j] = c["document_ids"], c["action_ids"]
            cols["evidence_types"][j], cols["evidence_sources"][j] = c["types"], c["sources"]
            cols["evidence_status"][j] = c["status"]
            ev_avail[j] = c["avail"] if pd.notna(c["avail"]) else np.datetime64("NaT", "ns")
            ev_avail_unknown[j] = c["avail_unknown"]
            for r_ in c["reasons"]:
                extra[j] = _add(extra[j], r_)
            if c["avail_unknown"]:
                extra[j] = _add(extra[j], "EVIDENCE_PUBLICATION_UNKNOWN")
        if insuff[j]:
            state[j] = INSUFFICIENT
            continue
        if unrel[j]:
            # F1: only a SOLE REF_UNINFORMATIVE flag can be resolved, and only by matching, uncontradicted evidence
            if uninf[j] and c is not None and not c["contradictory"]:
                Rs, why, ident = _valid_implied(_implied_ref(c, B[j], venues[j], dates[j], qasof[j], rules, rank, final), B[j], tol)
                if Rs is not None and abs(R[j] - Rs) <= tol and abs(Rs - B[j]) > tol:
                    state[j], logk[j], basis[j] = CONFIRMED, g[j], "reference_confirmed_by_evidence"
                    extra[j] = _add(extra[j], "REF_UNINFORMATIVE_RESOLVED_BY_EVIDENCE")
                    if ident:
                        cash[j], mult[j], ent_basis[j] = _entitlements(c)
                    continue
            state[j] = UNRELIABLE
            continue
        if c is not None and c["contradictory"]:
            state[j] = CONTRADICTORY
            continue
        if c is None:
            if not disc[j]:
                state[j], logk[j], basis[j] = NO_DISCONTINUITY, 0.0, "reference_witness_no_discontinuity"
                if assume_none:
                    cash[j], mult[j], ent_basis[j] = 0.0, 1.0, "assumed_none_within_tolerance"
                else:
                    extra[j] = _add(extra[j], "ENTITLEMENT_ABSENCE_NOT_VERIFIED")
                continue
            state[j] = UNKNOWN_CAUSE
            if not policy_implied:
                extra[j] = _add(extra[j], "POLICY_UNKNOWN")
            elif g[j] > 0:
                extra[j] = _add(extra[j], "POSITIVE_GAP_UNEXPLAINED")
            else:
                logk[j], basis[j] = g[j], "reference_only_unexplained"
            continue
        Rs, why, ident = _valid_implied(_implied_ref(c, B[j], venues[j], dates[j], qasof[j], rules, rank, final), B[j], tol)
        if why:
            extra[j] = _add(extra[j], why)
        if Rs is None:
            state[j] = NOT_IDENTIFIED
            if policy_implied and np.isfinite(g[j]):
                logk[j], basis[j] = g[j], "reference_only_evidence_unidentified"
            else:
                extra[j] = _add(extra[j], "POLICY_UNKNOWN")
            continue
        if abs(R[j] - Rs) <= tol:
            state[j], logk[j], basis[j] = CONFIRMED, g[j], "reference_confirmed_by_evidence"
            if abs(Rs - B[j]) <= tol and why != "RIGHTS_NO_ADJUSTMENT_RULE":
                extra[j] = _add(extra[j], "EFFECT_WITHIN_TOLERANCE")
            if ident:
                cash[j], mult[j], ent_basis[j] = _entitlements(c)
        elif not disc[j]:
            state[j] = EVIDENCE_NO_DISC
        else:
            state[j] = MISMATCH
    base_r = d._base_reasons.to_numpy()[qrow]
    reasons = np.array([_join(a, b) for a, b in zip(base_r, extra)], dtype=object)
    ident = np.isfinite(cash) & np.isfinite(mult)
    return pd.DataFrame({
        "row": qrow, "symbol": d.symbol.to_numpy()[qrow], "date": dates, "asof": qasof, "decision_time": dates,
        "ca_state": state, "ca_category": pd.Series(state).map(CATEGORY).to_numpy(), "ca_reasons": reasons,
        "ref_gap_log": g, "log_k": logk, "log_k_halfwidth": np.where(np.isfinite(logk), hw, np.nan),
        "factor_basis": basis, **cols, "evidence_available_session": ev_avail,
        "evidence_availability_unknown": ev_avail_unknown, "has_visible_evidence": has_ev,
        "entitlement_cash_price_units": cash, "entitlement_share_multiplier": mult, "entitlement_basis": ent_basis,
        "entitlement_identified": ident, "entitlement_verified": ent_basis == "evidence_confirmed",
    })


def _entitlements(c):
    m = c["m_split"] if "split" in c["groups"] else 1.0 + c["s"]
    if not (np.isfinite(m) and m > 0 and np.isfinite(c["D"]) and c["D"] >= 0):
        return np.nan, np.nan, ""                                # B4: never 'verified' with non-finite terms
    return c["D"], m, "evidence_confirmed"


def _join(a, b):
    if not a:
        return b
    if not b:
        return a
    return a + "|" + b


_ROW_OUT = ["symbol", "date", "venue", "close", "ref_price", "volume_match", "base_price", "traded", "contiguous", "si",
            "prev_date", "prev_close", "row_available_at", "input_vintage_basis"]


def _classified_frame(d, ev, rules, qasof, params, status, feature_safe):
    out = _classify(d, ev, rules, np.arange(len(d)), qasof, params)
    out = pd.concat([d[_ROW_OUT].reset_index(drop=True), out.drop(columns=["row", "symbol", "date"])], axis=1)
    out["pit_status"] = status
    out["knowledge_time"] = pd.to_datetime(qasof)
    out["feature_safe"] = feature_safe
    return out


def _load(rows, evidence, rights_rules, sessions, params, input_vintage, horizon=None):
    _check_params(params, input_vintage)
    d = _prepare(rows, sessions, params, input_vintage)
    sess = _session_array(sessions)
    ev = _attach(d, _evidence_table(evidence), sess, params)
    rules = _rules_table(rights_rules)
    no_ts = pd.Series(pd.NaT, index=rules.index, dtype=f"datetime64[ns, {TZ}]")
    empty = np.array([], dtype="datetime64[ns]")
    rules = rules.assign(avail=_first_session_available(sess, params, no_ts, rules.public_date) if len(rules) else empty,
                         end_avail=_first_session_available(sess, params, no_ts, rules.end_known_date) if len(rules)
                         else empty)
    return d, ev, rules, sess


def classify_asof(rows: pd.DataFrame, evidence, *, sessions, params: CAParams, input_vintage: str,
                  rights_rules=None) -> pd.DataFrame:
    """DECISION-TIME classification: each row with evidence available by its own session's decision instant
    (knowledge_time = row date). The causal series; feature_safe = True CONDITIONAL on the input vintage."""
    d, ev, rules, _ = _load(rows, evidence, rights_rules, sessions, params, input_vintage)
    return _classified_frame(d, ev, rules, d.date.to_numpy(dtype="datetime64[ns]"), params, "decision_time", True)


def classify_cutoff_vintage(rows: pd.DataFrame, evidence, cutoff, *, sessions, params: CAParams, input_vintage: str,
                            rights_rules=None) -> pd.DataFrame:
    """CUTOFF VINTAGE (revision): rows dated <= cutoff with evidence available by the cutoff session's decision instant.
    NOT feature-safe."""
    _date_labels([cutoff], "cutoff")                             # B1: date-only label (validated, value unchanged)
    c = pd.Timestamp(cutoff)
    if (pd.to_datetime(rows["date"]) > c).any():
        raise ValueError("rows dated after the cutoff are not allowed in a cutoff vintage (no future data)")
    d, ev, rules, _ = _load(rows, evidence, rights_rules, sessions, params, input_vintage)
    return _classified_frame(d, ev, rules, np.full(len(d), np.datetime64(c, "ns")), params, "cutoff_vintage", False)


def final_classification(rows: pd.DataFrame, evidence, *, sessions, params: CAParams, input_vintage: str,
                         rights_rules=None) -> pd.DataFrame:
    """RETROSPECTIVE diagnostic with every evidence row and rule. final_* columns; final_known_date = max(date,
    availability sessions used) (NaT if any used document has unknown availability). Never a feature input."""
    d, ev, rules, _ = _load(rows, evidence, rights_rules, sessions, params, input_vintage)
    far = np.full(len(d), np.datetime64("2200-01-01", "ns"))
    f = _classify(d, ev, rules, np.arange(len(d)), far, params, final=True).drop(columns=["row", "asof", "symbol", "date"])
    dd = d.date.to_numpy(dtype="datetime64[ns]")
    ea = f.evidence_available_session.to_numpy(dtype="datetime64[ns]")
    kd = np.where(np.isnat(ea), dd, np.maximum(dd, ea))
    kd = np.where(f.evidence_availability_unknown.to_numpy(), np.datetime64("NaT", "ns"), kd)
    f = f.add_prefix("final_")
    f["final_known_date"] = pd.to_datetime(kd)
    return pd.concat([d[["symbol", "date"]].reset_index(drop=True), f], axis=1)


# ------------------------------------------------------------------------------------------------ returns and levels

_SERIES_NEED = ("symbol", "date", "close", "traded", "contiguous", "prev_date", "prev_close", "ca_state", "log_k",
                "entitlement_cash_price_units", "entitlement_share_multiplier", "entitlement_identified")


def reconstruct_series(classified: pd.DataFrame, *, sessions) -> pd.DataFrame:
    """FEATURE PATH. Returns and forward-cumulative levels from a DECISION-TIME classification. Fails closed on
    revisions (RevisionNotFeatureSafe) and on frames whose adjacency or predecessor values differ from what was
    classified (ClassificationIntegrityError); recomputes session adjacency from `sessions`."""
    for c in ("pit_status", "feature_safe", "knowledge_time"):
        if c not in classified.columns:
            raise RevisionNotFeatureSafe(f"reconstruct_series needs classify_asof output (missing {c})")
    ok = (classified.pit_status == "decision_time").to_numpy() & (classified.feature_safe.to_numpy() == True)  # noqa: E712
    ok &= (pd.to_datetime(classified.knowledge_time) == pd.to_datetime(classified.date)).to_numpy()
    if not ok.all():
        raise RevisionNotFeatureSafe("only decision-time classifications (knowledge_time == date) are feature-safe; "
                                     "use revision_series_at for cutoff vintages")
    return _reconstruct(classified, sessions)


def _reconstruct(classified: pd.DataFrame, sessions) -> pd.DataFrame:
    reject_retrospective(classified, "reconstruct_series")
    reject_cafef_adjustment(classified, "reconstruct_series")
    miss = [c for c in _SERIES_NEED if c not in classified.columns]
    if miss:
        raise ValueError(f"reconstruct_series needs classify_asof output; missing {miss}")
    d = classified.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True).copy()
    if d.duplicated(["symbol", "date"]).any():
        raise ClassificationIntegrityError("duplicate (symbol, date) in the classified frame")
    sess = _session_array(sessions)
    sym = d.symbol.to_numpy()
    first = np.r_[True, sym[1:] != sym[:-1]]
    dates = pd.to_datetime(d.date).to_numpy(dtype="datetime64[ns]")
    frame_prev = np.where(first, np.datetime64("NaT", "ns"), np.r_[np.datetime64("NaT", "ns"), dates[:-1]])
    cls_prev = pd.to_datetime(d.prev_date).to_numpy(dtype="datetime64[ns]")
    C = d.close.to_numpy(dtype=float)
    prevC = np.where(first, np.nan, np.r_[np.nan, C[:-1]])
    # F2: interior rows must keep the predecessor they were classified with (no deletions / reordering / revisions)
    interior = ~first
    if (interior & ~((frame_prev == cls_prev) | (np.isnat(frame_prev) & np.isnat(cls_prev)))).any():
        raise ClassificationIntegrityError("the classified frame lost rows (or was reordered): a row's predecessor "
                                           "differs from the one it was classified with")
    pc = d.prev_close.to_numpy(dtype=float)
    if (interior & ~(np.isclose(prevC, pc, rtol=0, atol=1e-12) | (np.isnan(prevC) & np.isnan(pc)))).any():
        raise ClassificationIntegrityError("a predecessor's close differs from the value used at classification")
    head_cut = first & ~np.isnat(cls_prev)                       # truncated head: predecessor not supplied
    si = _session_index(sess, d.date)
    prev_si = np.where(first, -1, np.r_[-1, si[:-1]])
    link = ~first & (si >= 0) & (prev_si >= 0) & (si == prev_si + 1) & d.contiguous.to_numpy(bool) & (C > 0) & (prevC > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(link, np.log(C / prevC), np.nan)
        lk = d.log_k.to_numpy(dtype=float)
        cont = raw - lk
        ident = link & d.entitlement_identified.to_numpy(bool) & np.isfinite(lk)
        m = d.entitlement_share_multiplier.to_numpy(dtype=float)
        D = d.entitlement_cash_price_units.to_numpy(dtype=float)
        split = np.where(ident, np.log(C * m / prevC), np.nan)
        gent = np.where(ident, np.log((C * m + D) / prevC), np.nan)
    d["link"] = link
    d["raw_log_i"], d["cont_log_i"], d["split_log_i"], d["gross_entitlement_log_i"] = raw, cont, split, gent
    traded = d.traded.to_numpy(bool) & (C > 0)
    n = len(d)
    idx = np.arange(n)
    last_tr = np.where(traded, idx, -1)
    last_tr = pd.Series(last_tr).where(last_tr >= 0).groupby(sym).ffill().to_numpy()
    prev_tr = np.where(first, np.nan, np.r_[np.nan, last_tr[:-1]])
    j = np.where(traded & np.isfinite(prev_tr), prev_tr, np.nan)
    jj = np.where(np.isfinite(j), j, 0).astype(int)
    reasons = np.where(traded & ~np.isfinite(j), np.where(head_cut, "PREDECESSOR_NOT_SUPPLIED", "NO_PREVIOUS_TRADE"),
                       "").astype(object)

    def span(x):
        bad = ~np.isfinite(x)
        cs = np.cumsum(np.where(bad, 0.0, x))
        cb = np.cumsum(bad)
        return np.where(np.isfinite(j) & (cb - cb[jj] == 0), cs - cs[jj], np.nan), np.isfinite(j) & (cb - cb[jj] > 0)

    for name, x in (("ret_raw", raw), ("ret_continuity", cont), ("ret_split_adjusted", split),
                    ("ret_gross_entitlement", gent)):
        d[name], unk = span(x)
        if name == "ret_continuity":
            reasons = np.array([_add(r, "SPAN_UNKNOWN") if u else r for r, u in zip(reasons, unk)], dtype=object)
        if name == "ret_gross_entitlement":
            nt = np.isfinite(d.ret_continuity.to_numpy()) & ~np.isfinite(d[name].to_numpy())
            reasons = np.array([_add(r, "ENTITLEMENT_RETURN_NOT_IDENTIFIED") if u else r for r, u in zip(reasons, nt)],
                               dtype=object)
    d["ret_span_sessions"] = np.where(np.isfinite(j), si - si[jj], np.nan)
    d["ret_reasons"] = reasons
    # per-link quantity vs span: one link = single-period gross entitlement; several links (no-trade sessions in
    # between) = chained links, i.e. a hypothetical reinvestment at each intermediate ex-date close
    d["gross_entitlement_link_basis"] = "single_link_gross_entitlement_ex_date_accrual"
    span = d.ret_span_sessions.to_numpy()
    has = np.isfinite(d.ret_gross_entitlement.to_numpy())
    d["ret_gross_entitlement_basis"] = np.where(~has, "", np.where(span == 1, "single_link_gross_entitlement_ex_date_accrual",
                                                                     "chained_links_hypothetical_reinvested_ex_date_close"))
    brk = first | ~np.isfinite(lk) | ~link
    seg = pd.Series(brk.astype(int)).groupby(sym).cumsum().to_numpy()
    step = np.where(brk, 0.0, lk)
    cum = pd.Series(step).groupby([sym, seg]).cumsum().to_numpy()
    d["level_segment"] = seg
    d["level_continuity"] = np.where(C > 0, C * np.exp(-cum), np.nan)
    d["level_basis"] = "forward_from_segment_start"
    ibrk = first | ~np.isfinite(gent)
    iseg = pd.Series(ibrk.astype(int)).groupby(sym).cumsum().to_numpy()
    icum = pd.Series(np.where(ibrk, 0.0, gent)).groupby([sym, iseg]).cumsum().to_numpy()
    d["index_segment"] = iseg
    d["index_reinvested_hypothetical"] = np.exp(icum)
    d["index_basis"] = "hypothetical_reinvested_at_ex_date_close"
    return d


def build_pit_series(rows, evidence, *, sessions, params: CAParams, input_vintage: str, rights_rules=None) -> pd.DataFrame:
    """FEATURE PATH: classify_asof + reconstruct_series (decision-time only; no asof argument by design)."""
    return reconstruct_series(classify_asof(rows, evidence, sessions=sessions, params=params,
                                            input_vintage=input_vintage, rights_rules=rights_rules), sessions=sessions)


def revision_series_at(rows, evidence, knowledge_time, *, sessions, params: CAParams, input_vintage: str,
                       rights_rules=None) -> pd.DataFrame:
    """REVISION-ONLY series (rev_* columns, rev_knowledge_time, rev_feature_safe = False); see module docstring."""
    v = classify_cutoff_vintage(rows, evidence, knowledge_time, sessions=sessions, params=params,
                                input_vintage=input_vintage, rights_rules=rights_rules)
    r = _reconstruct(v, sessions)
    out = r[["symbol", "date"]].copy()
    return pd.concat([out, r.drop(columns=["symbol", "date"]).add_prefix("rev_")], axis=1)


def entitlement_account(series: pd.DataFrame, symbol: str, start_date) -> pd.DataFrame:
    """HYPOTHETICAL cash-retaining buy-and-hold account for one symbol from start_date (1 share held at the start
    close): shares *= m and cash += D * shares_before on each ex-date row; cash is retained uninvested (no interest, tax,
    payment delay, delivery or tradability modelled). value_ratio = (shares * C + cash) / C_start. Fails closed (NaN
    from the first row whose entitlements or link are not identified)."""
    reject_retrospective(series, "entitlement_account")
    need = ("pit_status", "feature_safe", "knowledge_time", "prev_date", "prev_close", "link", "entitlement_identified",
            "entitlement_cash_price_units", "entitlement_share_multiplier", "close")
    miss = [c for c in need if c not in series.columns]
    if miss:
        raise RevisionNotFeatureSafe(f"entitlement_account needs a build_pit_series output (missing {miss})")
    start = pd.Timestamp(_date_labels([start_date], "start_date").iloc[0])
    s = series[(series.symbol == symbol) & (pd.to_datetime(series.date) >= start)]
    s = s.sort_values("date").reset_index(drop=True)
    if s.empty:
        raise ValueError("no rows for the account")
    # B2: provenance -- decision-time, feature-safe rows only (no revisions)
    ok_prov = (s.pit_status == "decision_time").to_numpy() & (s.feature_safe.to_numpy() == True)  # noqa: E712
    ok_prov &= (pd.to_datetime(s.knowledge_time) == pd.to_datetime(s.date)).to_numpy()
    if not ok_prov.all():
        raise RevisionNotFeatureSafe("entitlement_account accepts decision-time, feature-safe rows only")
    # B2: completeness -- every row after the start must keep the predecessor (date and close) it was classified
    # with, so a filtered frame cannot silently drop an entitlement row (e.g. a no-trade ex-date)
    pd_ = pd.to_datetime(s.prev_date).to_numpy(dtype="datetime64[ns]")[1:]
    dt_ = pd.to_datetime(s.date).to_numpy(dtype="datetime64[ns]")[:-1]
    pc_, c_ = s.prev_close.to_numpy(dtype=float)[1:], s.close.to_numpy(dtype=float)[:-1]
    if len(s) > 1 and not ((pd_ == dt_).all() and np.allclose(pc_, c_, rtol=0, atol=1e-12)):
        raise ClassificationIntegrityError("entitlement_account: the supplied history is not the complete classified "
                                           "sequence (rows missing, reordered or revised)")
    shares, cash, ok = 1.0, 0.0, True
    out = []
    for i, r in s.iterrows():
        if i > 0:
            ok = ok and bool(r.link) and bool(r.entitlement_identified)
            if ok:
                cash += r.entitlement_cash_price_units * shares
                shares *= r.entitlement_share_multiplier
        out.append({"date": r.date, "shares": shares if ok else np.nan, "cash": cash if ok else np.nan,
                    "value_ratio": (shares * r.close + cash) / s.close.iloc[0] if ok else np.nan})
    o = pd.DataFrame(out)
    o["account_basis"] = "hypothetical_buy_and_hold_cash_retained_ex_date_accrual"
    return o


# ------------------------------------------------------------------------------------------------ per-cutoff event table

EVENT_TABLE_COLUMNS = ["cutoff", "symbol", "event_date", "decision_time", "known_date", "valid_until", "ca_state",
                       "ca_category", "log_k", "log_k_halfwidth", "factor_basis", "document_ids", "action_ids",
                       "evidence_types", "evidence_sources", "evidence_status", "evidence_available_session",
                       "entitlement_cash_price_units", "entitlement_share_multiplier", "entitlement_basis",
                       "pit_status", "ca_reasons"]
_VINTAGE_KEY = ["ca_state", "log_k", "document_ids", "action_ids", "factor_basis", "ca_reasons",
                "entitlement_cash_price_units", "entitlement_share_multiplier", "entitlement_basis"]


def event_table_asof(rows: pd.DataFrame, evidence, cutoff, *, sessions, params: CAParams, input_vintage: str,
                     rights_rules=None) -> pd.DataFrame:
    """Per-cutoff bitemporal event table (F4). Uses rows dated <= cutoff, evidence and rules available by the cutoff
    session's decision instant, and the session calendar up to the cutoff.

    Row vintages: one per change of classification (decision vintage at the event date; revisions at the availability
    session of later evidence / rules). A vintage is a member iff it is not NO_DISCONTINUITY, or an earlier vintage of
    the same row was a member (the return to ordinary is recorded). Membership and dedup depend only on earlier
    vintages and valid_until is the next member's known_date if <= cutoff, else NaT, so table(t) equals the as-of-t
    projection of any later table: rows with known_date <= t, valid_until > t replaced by NaT.
    Pending vintages (EVIDENCE_EX_DATE_NOT_OBSERVED) per document-action whose ex-date row is not observed:
    EX_DATE_NOT_YET_OBSERVED until the ex-date's first session >= ex_date, then EX_DATE_NOT_A_MARKET_SESSION /
    NO_SYMBOL_ROW_ON_EX_DATE; ends when the row is observed or the document is superseded."""
    _date_labels([cutoff], "cutoff")                             # B1: date-only label (validated, value unchanged)
    c = pd.Timestamp(cutoff)
    cn = np.datetime64(c, "ns")
    r = rows[pd.to_datetime(rows["date"]) <= c]
    d, ev, rules, sess = _load(r, evidence, rights_rules, sessions, params, input_vintage)
    sess = sess[sess <= cn]
    ev = ev[ev.avail.notna() & (ev.avail.to_numpy(dtype="datetime64[ns]") <= cn)].reset_index(drop=True)
    rules = rules[rules.avail.notna() & (rules.avail.to_numpy(dtype="datetime64[ns]") <= cn)]
    dd = d.date.to_numpy(dtype="datetime64[ns]")
    qr, qa = [np.arange(len(d))], [dd]
    rule_av = np.r_[rules.avail.to_numpy(dtype="datetime64[ns]"), rules.end_avail.to_numpy(dtype="datetime64[ns]")]
    rule_av = rule_av[~np.isnat(rule_av) & (rule_av <= cn)]
    for i in np.unique(ev.row[ev.row >= 0]) if len(ev) else []:
        acts = set(ev.action_id[ev.row == i])
        av = ev.avail[ev.action_id.isin(acts)].to_numpy(dtype="datetime64[ns]")
        if (ev.action_type[ev.action_id.isin(acts)] == "rights_issue").any():
            av = np.r_[av, rule_av]
        av = np.unique(av[av > dd[i]])
        qr.append(np.full(len(av), i))
        qa.append(av)
    qrow, qasof = np.concatenate(qr).astype(int), np.concatenate(qa).astype("datetime64[ns]")
    out = _classify(d, ev, rules, qrow, qasof, params)
    out = out.sort_values(["row", "asof"], kind="mergesort").drop_duplicates(["row", "asof"]).reset_index(drop=True)
    keep = np.zeros(len(out), bool)
    member_seen = {}
    prev_sig, prev_row = None, None
    for i_, rr in enumerate(out.itertuples(index=False)):
        sig = tuple("nan" if (isinstance(getattr(rr, k), float) and np.isnan(getattr(rr, k))) else getattr(rr, k)
                    for k in _VINTAGE_KEY)
        if rr.row != prev_row:
            prev_sig = None
        changed = sig != prev_sig
        prev_sig, prev_row = sig, rr.row
        if not changed:
            continue
        if rr.ca_state != NO_DISCONTINUITY or member_seen.get(rr.row, False):
            keep[i_] = True
            member_seen[rr.row] = True
    out = out[keep].copy()
    out["valid_until"] = out.groupby("row").asof.shift(-1)
    out = out.rename(columns={"date": "event_date", "asof": "known_date"})
    out["pit_status"] = np.where(out.known_date == out.event_date, "AS_OF_EVENT_DATE", "REVISED_BY_LATER_EVIDENCE")
    out["cutoff"] = c
    pend = _pending_vintages(d, ev, sess, c)
    out = pd.concat([out, pend], ignore_index=True) if len(pend) else out
    out = out.reindex(columns=EVENT_TABLE_COLUMNS)
    out["valid_until"] = pd.to_datetime(out.valid_until)
    return out.sort_values(["symbol", "event_date", "known_date", "document_ids"], kind="mergesort").reset_index(drop=True)


def _pending_vintages(d, ev, sess, c) -> pd.DataFrame:
    if ev.empty:
        return pd.DataFrame(columns=EVENT_TABLE_COLUMNS)
    cn = np.datetime64(c, "ns")
    dd = d.date.to_numpy(dtype="datetime64[ns]")
    recs = []
    for e in ev.itertuples(index=False):
        a = np.datetime64(e.avail, "ns")
        sup = ev[(ev.action_id == e.action_id) & (ev.supersedes_document_id == e.document_id)]
        s_end = sup.avail.min() if len(sup) else pd.NaT
        s_end = np.datetime64(s_end, "ns") if pd.notna(s_end) else np.datetime64("NaT", "ns")
        x = np.datetime64(e.ex_date, "ns")
        segs = []
        if e.row >= 0:
            if a < dd[e.row]:
                segs.append((a, dd[e.row], "EX_DATE_NOT_YET_OBSERVED"))
        else:
            p = np.searchsorted(sess, x, side="left")
            t_obs = sess[p] if p < len(sess) else np.datetime64("NaT", "ns")
            if np.isnat(t_obs):
                segs.append((a, np.datetime64("NaT", "ns"), "EX_DATE_NOT_YET_OBSERVED"))
            else:
                why = "NO_SYMBOL_ROW_ON_EX_DATE" if t_obs == x else "EX_DATE_NOT_A_MARKET_SESSION"
                if a < t_obs:
                    segs.append((a, t_obs, "EX_DATE_NOT_YET_OBSERVED"))
                segs.append((max(a, t_obs), np.datetime64("NaT", "ns"), why))
        for st, en, why in segs:
            if not np.isnat(s_end):
                if s_end <= st:
                    continue
                if np.isnat(en) or s_end < en:
                    en = s_end
            recs.append({"cutoff": c, "symbol": e.symbol, "event_date": e.ex_date, "decision_time": pd.NaT,
                         "known_date": pd.Timestamp(st), "valid_until": pd.Timestamp(en) if not np.isnat(en) and en <= cn
                         else pd.NaT, "ca_state": EX_DATE_NOT_OBSERVED, "ca_category": CATEGORY[EX_DATE_NOT_OBSERVED],
                         "log_k": np.nan, "log_k_halfwidth": np.nan, "factor_basis": "", "document_ids": e.document_id,
                         "action_ids": e.action_id, "evidence_types": e.action_type, "evidence_sources": e.source_ref,
                         "evidence_status": e.evidence_status, "evidence_available_session": pd.Timestamp(a),
                         "entitlement_cash_price_units": np.nan, "entitlement_share_multiplier": np.nan,
                         "entitlement_basis": "", "pit_status": "PENDING", "ca_reasons": why})
    return pd.DataFrame(recs, columns=EVENT_TABLE_COLUMNS)
