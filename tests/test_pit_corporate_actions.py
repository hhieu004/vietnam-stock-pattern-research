"""PR 4: point-in-time corporate-action detection, forward-cumulative adjustment and causal return integrity.

All inputs are SYNTHETIC (tests/synthetic_corporate_actions.py; dates 2015-2016). Evidence rows are synthetic
('SYNTHETIC ...' source refs). Tolerance, evidence level and gap policies below are TEST SETTINGS, not approved
choices (C1, C2, E1 are open)."""
import ast
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from hoseqa import pit_corporate_actions as CA  # noqa: E402
import synthetic_corporate_actions as SC  # noqa: E402

S = SC.SESSIONS
E = S[30]                                      # default ex-date of single-symbol scenarios
EV = "SECONDARY_CONTEMPORANEOUS"
TOL = 0.051                                    # half a 0.1 tick + change_text precision (test setting)


def P(policy="unknown", **kw):
    return CA.CAParams(**{"ref_tolerance_abs": TOL, "price_unit_vnd": SC.UNIT_VND, "min_evidence": EV,
                          "unexplained_gap_policy": policy, **kw})


PS, PR = P("unknown"), P("reference_implied_continuity")


def EVD(rows=()):
    return CA.validate_ca_evidence(rows if isinstance(rows, pd.DataFrame) else SC.ev_frame(rows))


def CL(rows, ev=(), params=PS, **kw):
    return CA.classify_asof(rows, EVD(ev), sessions=S, params=params, **kw)


def CV(rows, ev=(), cutoff=None, params=PS):
    return CA.classify_cutoff_vintage(rows, EVD(ev), cutoff, sessions=S, params=params)


def SER(rows, ev=(), params=PS, **kw):
    return CA.reconstruct_series(CL(rows, ev, params, **kw))


def at(df, d, sym=None):
    x = df[df.date == pd.Timestamp(d)]
    if sym is not None:
        x = x[x.symbol == sym]
    assert len(x) == 1
    return x.iloc[0]


def one(events=None, p0=50.0, seed=1, n=60, **kw):
    return SC.make_symbol("X", 0, n, p0, seed, events or {}, **kw)


def prev_row(rows, d):
    return rows[rows.date < pd.Timestamp(d)].iloc[-1]


# ================================================================ cash dividends: reference reset vs total return

def test_cash_dividend_reference_reset_vs_cash_inclusive_return():
    rows = one({30: SC.cash(2_000)})
    B, x = prev_row(rows, E).close, at(rows, E)
    assert abs(x.ref_price - (B - 2.0)) < 1e-9
    ev = [SC.ev_row("X-C", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000)]
    s = at(SER(rows, ev), E)
    assert s.ca_state == CA.CONFIRMED and s.ca_category == "confirmed_corporate_action"
    assert np.isclose(s.log_k, np.log(x.ref_price / B))
    assert np.isclose(s.ret_continuity, np.log(x.close / x.ref_price))           # price continuity
    assert np.isclose(s.ret_total, np.log((x.close + 2.0) / B))                  # cash-inclusive, ex-date credit
    assert np.isclose(s.ret_split_adjusted, np.log(x.close / B))                 # no share-count change
    assert np.isclose(s.ret_raw, np.log(x.close / B))
    assert s.ret_total > s.ret_raw and not np.isclose(s.ret_total, s.ret_continuity, atol=1e-6)
    # continuity minus total = log(C B / ((B - D)(C + D))): second order, never labelled total return
    assert np.isclose(s.ret_continuity - s.ret_total, np.log(x.close * B / ((B - 2.0) * (x.close + 2.0))))


def test_cash_dividend_without_evidence_is_not_a_corporate_action():
    rows = one({30: SC.cash(2_000)})
    s = at(SER(rows), E)
    assert s.ca_state == CA.UNKNOWN_CAUSE and s.ca_category == "reference_discontinuity_unknown_cause"
    assert np.isnan(s.log_k) and np.isnan(s.ret_continuity) and np.isnan(s.ret_total) and np.isnan(s.ret_split_adjusted)
    assert np.isfinite(s.ret_raw) and "POLICY_UNKNOWN" in s.ca_reasons and "SPAN_UNKNOWN" in s.ret_reasons
    r = at(SER(rows, params=PR), E)                       # explicit reference-implied continuity convention
    assert r.ca_state == CA.UNKNOWN_CAUSE and r.factor_basis == "reference_only_unexplained"
    assert np.isclose(r.ret_continuity, np.log(at(rows, E).close / at(rows, E).ref_price))
    assert np.isnan(r.ret_total) and np.isnan(r.ret_split_adjusted) and "TR_NOT_IDENTIFIED" in r.ret_reasons


# ================================================================ splits, reverse splits, stock dividends

@pytest.mark.parametrize("name,fn,p0,ev_kw,m", [
    ("split", SC.split(2), 50.0, dict(action_type="stock_split", split_ratio=2), 2.0),
    ("reverse", SC.split(0.1), 5.0, dict(action_type="reverse_split", split_ratio=0.1), 0.1),
    ("stock_div", SC.stock(0.2), 50.0, dict(action_type="stock_dividend", stock_ratio=0.2), 1.2),
    ("bonus", SC.stock(0.5), 50.0, dict(action_type="bonus_issue", stock_ratio=0.5), 1.5)])
def test_share_count_events(name, fn, p0, ev_kw, m):
    rows = one({30: fn}, p0=p0)
    t = ev_kw.pop("action_type")
    ev = [SC.ev_row("X-E", "X", E, t, S[25], **ev_kw)]
    s = SER(rows, ev)
    r, B, x = at(s, E), prev_row(rows, E).close, at(rows, E)
    assert r.ca_state == CA.CONFIRMED and r.share_multiplier == m
    assert np.isclose(r.ret_split_adjusted, np.log(x.close * m / B)) and np.isclose(r.ret_total, r.ret_split_adjusted)
    assert np.isclose(r.ret_continuity, np.log(x.close / x.ref_price))
    assert abs(r.ret_continuity - r.ret_split_adjusted) <= r.log_k_halfwidth + 1e-12   # tick rounding only
    i = s.index[s.date == E][0]
    assert s.level_segment[i] == s.level_segment[i - 1]                                # no break at a known event
    assert np.isclose(np.log(s.level_continuity[i] / s.level_continuity[i - 1]), r.ret_continuity)


# ================================================================ rights issues and mixed events

def test_rights_issue_continuity_identified_total_return_not():
    rows = one({30: SC.rights(0.2, 10_000)}, p0=30.0)
    ev = [SC.ev_row("X-R", "X", E, "rights_issue", S[10], rights_ratio=0.2, rights_price_vnd=10000)]
    r = at(SER(rows, ev), E)
    assert r.ca_state == CA.CONFIRMED and np.isfinite(r.ret_continuity)
    assert np.isnan(r.ret_total) and np.isnan(r.ret_split_adjusted) and np.isnan(r.share_multiplier)
    assert not r.tr_identified and "TR_NOT_IDENTIFIED" in r.ret_reasons


def test_mixed_events_where_economic_factor_is_not_identified():
    mix = lambda B: (B - 1.0 + 10.0 * 0.2) / (1 + 0.1 + 0.2)  # noqa: E731  cash + stock + rights
    rows = one({30: mix}, p0=30.0)
    ev = [SC.ev_row("M1", "X", E, "cash_dividend", S[10], cash_vnd_per_share=1000),
          SC.ev_row("M2", "X", E, "stock_dividend", S[10], stock_ratio=0.1),
          SC.ev_row("M3", "X", E, "rights_issue", S[10], rights_ratio=0.2, rights_price_vnd=10000)]
    r = at(SER(rows, ev), E)
    assert r.ca_state == CA.CONFIRMED and np.isnan(r.ret_total) and np.isnan(r.ret_split_adjusted)
    other = [SC.ev_row("O1", "X", E, "other", S[10]), SC.ev_row("O2", "X", E, "cash_dividend", S[10], cash_vnd_per_share=1000)]
    for params, finite in ((PS, False), (PR, True)):
        o = at(SER(one({30: SC.cash(3_000)}, p0=30.0), other, params), E)
        assert o.ca_state == CA.NOT_IDENTIFIED and np.isfinite(o.ret_continuity) == finite and np.isnan(o.ret_total)
    sp = [SC.ev_row("SP", "X", E, "stock_split", S[10], split_ratio=2), SC.ev_row("SD", "X", E, "stock_dividend", S[10], stock_ratio=0.1)]
    assert at(SER(one({30: lambda B: B / 2.2}), sp), E).ca_state == CA.NOT_IDENTIFIED


def test_multiple_events_one_date_cash_plus_stock():
    rows = one({30: lambda B: (B - 1.0) / 1.1}, p0=30.0)
    ev = [SC.ev_row("C1", "X", E, "cash_dividend", S[20], cash_vnd_per_share=1000),
          SC.ev_row("C2", "X", E, "stock_dividend", S[21], stock_ratio=0.1)]
    r, B, x = at(SER(rows, ev), E), prev_row(rows, E).close, at(rows, E)
    assert r.ca_state == CA.CONFIRMED and "FORMULA_ORDER_AMBIGUOUS" in r.ca_reasons
    assert np.isclose(r.ret_total, np.log((x.close * 1.1 + 1.0) / B))
    assert np.isclose(r.ret_split_adjusted, np.log(x.close * 1.1 / B))
    assert r.evidence_ids == "C1|C2" and r.evidence_known_date == S[21]


# ================================================================ zero volume, missing sessions, suspensions, stale refs

def test_event_on_zero_volume_day_counted_once():
    rows = one({30: SC.cash(2_000)}, no_trade=(29, 30))
    ev = [SC.ev_row("X-C", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000)]
    s = SER(rows, ev)
    e = at(s, E)
    assert e.ca_state == CA.CONFIRMED and not e.traded and np.isnan(e.ret_continuity)     # no return on no-trade rows
    t = at(s, S[31])
    C28, C31 = at(rows, S[28]).close, at(rows, S[31]).close
    assert t.ret_span_sessions == 3
    assert np.isclose(t.ret_continuity, np.log(C31 / C28) - e.log_k)                      # factor enters exactly once
    assert np.isclose(t.ret_total, np.log(C31 / C28) + np.log((at(rows, E).close + 2.0) / at(rows, S[29]).close)
                      - np.log(at(rows, E).close / at(rows, S[29]).close))


def test_missing_session_and_suspension_are_unreliable_not_events():
    rows = one(drop=(30,))
    r = at(SER(rows), S[31])
    assert r.ca_state == CA.UNRELIABLE and "AFTER_GAP" in r.ca_reasons and np.isnan(r.ret_continuity)
    assert np.isnan(r.ret_raw)                                                 # no link across a missing session
    s = SER(rows)
    assert s.level_segment[s.date == S[31]].iloc[0] == s.level_segment[s.date == S[29]].iloc[0] + 1
    sus = one(drop=range(20, 40)).copy()
    sus.loc[sus.date == S[40], "reset_context"] = "resumption_after_suspension"
    r2 = at(SER(sus), S[40])
    assert r2.ca_state == CA.UNRELIABLE and "RESET_CONTEXT" in r2.ca_reasons and "AFTER_GAP" in r2.ca_reasons


def test_evidence_inside_a_gap_stays_pending_and_is_never_attached():
    rows = one({}, drop=range(28, 33))
    ev = [SC.ev_row("G", "X", S[30], "stock_split", S[20], split_ratio=2)]
    r = at(SER(rows, ev), S[33])
    assert r.ca_state == CA.UNRELIABLE and "AFTER_GAP" in r.ca_reasons and np.isnan(r.log_k)
    assert r.evidence_ids == "" and not r.has_visible_evidence                  # not attached to the next row
    t = CA.event_table_asof(rows, EVD(ev), S[40], sessions=S, params=PS)
    p = t[t.evidence_ids == "G"]
    assert list(p.ca_state) == [CA.EX_DATE_NOT_OBSERVED] and list(p.ca_reasons) == ["NO_SYMBOL_ROW_ON_EX_DATE"]


def test_stale_reference_base():
    rows = one(no_trade=(29,)).copy()
    rows.loc[rows.date == S[29], "close"] = rows.loc[rows.date == S[29], "ref_price"] + 1.0   # carried price != ref
    rows.loc[rows.date == S[30], "ref_price"] = rows.loc[rows.date == S[29], "ref_price"].iloc[0]
    r = at(SER(rows), E)
    assert r.ca_state == CA.UNRELIABLE and "BASE_STALE" in r.ca_reasons


# ================================================================ large genuine jumps; erroneous references

@pytest.mark.parametrize("params", [PS, PR])
def test_large_genuine_jump_is_not_a_corporate_action(params):
    rows = one(jump={30: 1.25})
    r = at(SER(rows, params=params), E)
    assert r.ca_state == CA.NO_DISCONTINUITY and r.log_k == 0 and np.isclose(r.ret_continuity, r.ret_raw)
    assert r.ret_raw > np.log(1.2) and np.isclose(r.ret_total, r.ret_raw)
    lim = rows.assign(ref_limit_frac=0.07)
    r2 = at(SER(lim, params=params), E)
    assert r2.ca_state == CA.UNRELIABLE and "CLOSE_BEYOND_REF_LIMIT" in r2.ca_reasons and np.isnan(r2.ret_continuity)


def test_erroneous_reference_prices():
    rows = one().copy()
    B = prev_row(rows, E).close
    bad = rows.copy(); bad.loc[bad.date == E, "ref_price"] = round(B * 0.8, 1)        # wrong reference, normal close
    assert at(SER(bad.assign(ref_limit_frac=0.07), params=PR), E).ca_state == CA.UNRELIABLE
    s = at(SER(bad), E)
    assert s.ca_state == CA.UNKNOWN_CAUSE and np.isnan(s.log_k)                         # strict: never a CA
    r = at(SER(bad, params=PR), E)                    # documented limitation: within-band error is indistinguishable
    assert r.ca_state == CA.UNKNOWN_CAUSE and r.factor_basis == "reference_only_unexplained" and np.isnan(r.ret_total)
    up = rows.copy(); up.loc[up.date == E, "ref_price"] = round(B * 1.1, 1)
    u = at(SER(up, params=PR), E)
    assert np.isnan(u.log_k) and "POSITIVE_GAP_UNEXPLAINED" in u.ca_reasons
    miss = rows.copy(); miss.loc[miss.date == E, "ref_price"] = np.nan
    assert "REF_MISSING" in at(SER(miss), E).ca_reasons
    neg = rows.copy(); neg.loc[neg.date == E, "ref_price"] = -1.0
    assert "REF_NONPOSITIVE" in at(SER(neg), E).ca_reasons


def test_uninformative_reference_needs_matching_evidence():
    rows = one({30: SC.cash(2_000)}).copy()
    rows.loc[rows.date == E, "close"] = rows.loc[rows.date == E, "ref_price"]          # change_text '0' on ex-date
    r = at(SER(rows, params=PR), E)
    assert r.ca_state == CA.UNRELIABLE and "REF_UNINFORMATIVE" in r.ca_reasons and np.isnan(r.log_k)
    ok = at(SER(rows, [SC.ev_row("U", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000)]), E)
    assert ok.ca_state == CA.CONFIRMED and "REF_UNINFORMATIVE_RESOLVED_BY_EVIDENCE" in ok.ca_reasons
    no = at(SER(rows, [SC.ev_row("U", "X", E, "cash_dividend", S[20], cash_vnd_per_share=4000)]), E)
    assert no.ca_state == CA.UNRELIABLE


def test_evidence_reference_mismatch_and_evidence_without_discontinuity():
    rows = one({30: SC.cash(2_000)})
    m = at(SER(rows, [SC.ev_row("W", "X", E, "cash_dividend", S[20], cash_vnd_per_share=5000)]), E)
    assert m.ca_state == CA.MISMATCH and np.isnan(m.log_k)
    flat = one()
    w = at(SER(flat, [SC.ev_row("W", "X", E, "stock_split", S[20], split_ratio=2)]), E)
    assert w.ca_state == CA.EVIDENCE_NO_DISC and np.isnan(w.log_k) and np.isnan(w.ret_continuity)


# ================================================================ venue transfer, delisting / relisting, first day

def test_first_observation_venue_transfer_and_relisting():
    rows = one().copy()
    f = at(SER(rows), S[0])
    assert f.ca_state == CA.UNRELIABLE and "FIRST_OBSERVATION" in f.ca_reasons and "NO_PREVIOUS_TRADE" in f.ret_reasons
    vt = rows.copy(); vt.loc[vt.date >= E, "venue"] = "HNX"
    r = at(SER(vt), E)
    assert r.ca_state == CA.UNRELIABLE and "VENUE_TRANSFER" in r.ca_reasons and np.isnan(r.ret_continuity)
    rel = one(n=90, drop=range(30, 60)).copy()
    rel.loc[rel.date == S[60], "reset_context"] = "relisting"
    q = at(SER(rel), S[60])
    assert q.ca_state == CA.UNRELIABLE and {"AFTER_GAP", "RESET_CONTEXT"} <= set(q.ca_reasons.split("|"))
    ftd = rows.copy(); ftd.loc[ftd.date == E, "reset_context"] = "first_trading_day"
    assert at(SER(ftd), E).ca_state == CA.UNRELIABLE


def test_insufficient_information_states():
    rows = one().copy()
    v = rows.copy(); v.loc[v.date == E, "venue"] = "XYZ"
    assert at(SER(v), E).ca_state == CA.INSUFFICIENT
    b = rows.copy(); b.loc[b.date == E, "ref_basis"] = "unknown"
    assert "REF_BASIS_UNKNOWN" in at(SER(b), E).ca_reasons
    c = rows.copy(); c.loc[c.date == E, "close"] = 0.0
    assert at(SER(c), E).ca_state == CA.INSUFFICIENT
    sess = S[S != S[30]]
    r = CA.classify_asof(rows, EVD(), sessions=sess, params=PS)
    assert at(r, E).ca_state == CA.INSUFFICIENT and "DATE_NOT_IN_SESSIONS" in at(r, E).ca_reasons


def test_previous_average_reference_convention():
    """HNX-like convention: the reference is the previous session's average price. The basis is explicit per row."""
    rows = one().copy()
    rows["avg_price"] = (rows.close * 1.01).round(1)
    nxt = rows.close.shift(1).isna()
    rows["ref_price"] = np.where(nxt, rows.ref_price, rows.avg_price.shift(1))
    rows["ref_basis"] = "prev_average"
    assert at(CL(rows), E).ca_state == CA.NO_DISCONTINUITY
    wrong = rows.assign(ref_basis="prev_close")
    assert at(CL(wrong, params=PR), E).ca_state == CA.UNKNOWN_CAUSE          # the convention matters
    nt = rows.copy(); nt.loc[nt.date == S[29], "volume_match"] = 0
    assert "BASE_UNAVAILABLE" in at(CL(nt), E).ca_reasons                    # no average without a trade


# ================================================================ duplicate, contradictory, late and weak evidence

def test_duplicate_and_contradictory_evidence():
    rows = one({30: SC.cash(2_000)})
    dup = [SC.ev_row("D1", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000),
           SC.ev_row("D2", "X", E, "cash_dividend", S[22], cash_vnd_per_share=2000)]
    assert at(CL(rows, dup), E).ca_state == CA.CONFIRMED
    con = [SC.ev_row("K1", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000),
           SC.ev_row("K2", "X", E, "cash_dividend", S[22], cash_vnd_per_share=2500)]
    c = at(SER(rows, con, params=PR), E)
    assert c.ca_state == CA.CONTRADICTORY and np.isnan(c.log_k) and np.isnan(c.ret_continuity)
    sr = [SC.ev_row("K3", "X", E, "stock_split", S[20], split_ratio=2), SC.ev_row("K4", "X", E, "reverse_split", S[20], split_ratio=0.5)]
    assert at(CL(one({30: SC.split(2)}), sr), E).ca_state == CA.CONTRADICTORY


def test_late_published_evidence_cannot_backdate():
    rows = one({30: SC.split(2)})
    late = [SC.ev_row("L", "X", E, "stock_split", S[45], split_ratio=2)]
    base = SER(rows)
    with_late = SER(rows, late)
    assert_frame_equal(base, with_late)                                      # decision-time series unchanged
    assert at(with_late, E).ca_state == CA.UNKNOWN_CAUSE
    for c in (S[30], S[44]):
        assert_frame_equal(CV(rows[rows.date <= c], late, c), CV(rows[rows.date <= c], (), c))
    v = CV(rows[rows.date <= S[45]], late, S[45])
    assert at(v, E).ca_state == CA.CONFIRMED and at(v, E).pit_status == "cutoff_vintage"
    t = CA.event_table_asof(rows, EVD(late), S[50], sessions=S, params=PS)
    t = t[t.event_date == E]
    assert list(t.ca_state) == [CA.UNKNOWN_CAUSE, CA.CONFIRMED]
    assert list(t.known_date) == [E, S[45]] and list(t.pit_status) == ["AS_OF_EVENT_DATE", "REVISED_BY_LATER_EVIDENCE"]
    assert t.valid_until.iloc[0] == S[45] and pd.isna(t.valid_until.iloc[1])
    assert CA.event_table_asof(rows, EVD(late), S[44], sessions=S, params=PS).query("event_date == @E").shape[0] == 1


def test_weak_or_undated_evidence():
    rows = one({30: SC.cash(2_000)})
    weak = [SC.ev_row("W", "X", E, "cash_dividend", S[20], status="UNVERIFIED", cash_vnd_per_share=2000)]
    assert at(CL(rows, weak), E).ca_state == CA.UNKNOWN_CAUSE
    assert at(CL(rows, weak, P(min_evidence="UNVERIFIED")), E).ca_state == CA.CONFIRMED
    undated = [SC.ev_row("N", "X", E, "cash_dividend", None, cash_vnd_per_share=2000)]
    assert at(CL(rows, undated), E).ca_state == CA.UNKNOWN_CAUSE              # never visible as of any date
    f = at(CA.final_classification(rows, EVD(undated), sessions=S, params=PS), E)
    assert f.final_ca_state == CA.CONFIRMED and pd.isna(f.final_known_date)
    assert "EVIDENCE_PUBLICATION_UNKNOWN" in f.final_ca_reasons
    assert CA.event_table_asof(rows, EVD(undated), S[59], sessions=S, params=PS).evidence_ids.eq("").all()


@pytest.mark.parametrize("bad,err", [
    (dict(action_type="cash_dividend"), "required"),
    (dict(action_type="cash_dividend", cash_vnd_per_share=1000, stock_ratio=0.1), "blank"),
    (dict(action_type="stock_split", split_ratio=0.5), "split_ratio"),
    (dict(action_type="reverse_split", split_ratio=2), "split_ratio"),
    (dict(action_type="cash_dividend", cash_vnd_per_share=-5), "positive"),
    (dict(action_type="merger", cash_vnd_per_share=1), "action_type")])
def test_evidence_validation(bad, err):
    t = bad.pop("action_type")
    with pytest.raises(CA.CAEvidenceError, match=err):
        EVD([SC.ev_row("V", "X", E, t, S[20], **bad)])


def test_evidence_validation_dates_and_ids():
    r = SC.ev_row("V", "X", E, "cash_dividend", S[20], cash_vnd_per_share=1000)
    with pytest.raises(CA.CAEvidenceError, match="unique"):
        EVD([r, r])
    with pytest.raises(CA.CAEvidenceError, match="published_basis"):
        EVD([{**r, "published_basis": ""}])
    with pytest.raises(CA.CAEvidenceError, match="ISO"):
        EVD([{**r, "ex_date": "30/03/2015"}])


# ================================================================ closely spaced events, composition, no double counting

def test_closely_spaced_events_and_no_double_counting():
    rows = one({30: SC.cash(1_000), 31: SC.stock(0.1), 33: SC.split(2)}, no_trade=(32,))
    ev = [SC.ev_row("E1", "X", S[30], "cash_dividend", S[20], cash_vnd_per_share=1000),
          SC.ev_row("E2", "X", S[31], "stock_dividend", S[20], stock_ratio=0.1),
          SC.ev_row("E3", "X", S[33], "stock_split", S[20], split_ratio=2)]
    s = SER(rows, ev)
    assert (s.set_index("date").loc[S[30:34], "ca_state"].isin([CA.CONFIRMED, CA.NO_DISCONTINUITY])).all()
    assert list(s.set_index("date").loc[[S[30], S[31], S[33]], "ca_state"]) == [CA.CONFIRMED] * 3
    i29, i34 = s.index[s.date == S[29]][0], s.index[s.date == S[34]][0]
    lk = s.log_k.to_numpy()
    total_k = lk[i29 + 1:i34 + 1].sum()
    # span 31 -> 33 crosses the no-trade day 32 and the event on 33: exactly one application of each factor
    t33 = at(s, S[33])
    assert t33.ret_span_sessions == 2
    assert np.isclose(t33.ret_continuity, np.log(t33.close / at(rows, S[31]).close) - lk[s.index[s.date == S[32]][0]] - t33.log_k)
    # summed continuity returns over the run = change in the forward level; = raw change minus each factor once
    run = s.ret_continuity.to_numpy()[i29 + 1:i34 + 1]
    run = run[np.isfinite(run)].sum()
    assert np.isclose(run, np.log(s.level_continuity[i34] / s.level_continuity[i29]))
    assert np.isclose(run, np.log(s.close[i34] / s.close[i29]) - total_k)
    assert np.isclose(at(s, S[34]).ref_gap_log, 0.0)                        # day after an event: base already ex


def test_factor_composition_and_round_trip():
    rows, evr = SC.make_panel()
    s = CA.build_pit_series(rows, EVD(evr), sessions=S, params=PS)
    for _, g in s.groupby(["symbol", "level_segment"]):
        lk = g.log_k.to_numpy()
        cum = np.r_[0.0, np.cumsum(lk[1:])]
        assert np.allclose(g.close.to_numpy(), g.level_continuity.to_numpy() * np.exp(cum), rtol=1e-12)   # round trip
        assert np.isclose(np.exp(cum[-1]), np.prod(np.exp(lk[1:])))                                       # composition
        tr = g[g.traded & g.ret_continuity.notna()]
        if len(tr) > 1:
            lv = g.set_index("date").level_continuity
            assert np.allclose(np.cumsum(tr.ret_continuity.to_numpy()[1:]),
                               np.log(lv[tr.date.iloc[1:]].to_numpy() / lv[tr.date.iloc[0]]), atol=1e-10)


def test_forward_adjustment_never_revises_earlier_levels():
    rows = one({30: SC.split(2)}, n=60)
    a = SER(rows)                                                        # event UNKNOWN (no evidence)
    b = SER(rows, [SC.ev_row("F", "X", E, "stock_split", S[10], split_ratio=2)])
    pre = a.date < E
    assert_frame_equal(a[pre].reset_index(drop=True), b[pre].reset_index(drop=True))
    assert np.allclose(b.level_continuity[pre], b.close[pre])          # anchored at the first row: levels = raw closes
    post = b.date >= E
    assert np.allclose(b.level_continuity[post], b.close[post] * 2, rtol=0.01)


# ================================================================ PIT invariance

PANEL_CUTS = [S[59], S[60], S[61], S[120], S[200], S[229], S[230], S[300], S[380], S[479]]


@pytest.fixture(scope="module")
def panel():
    return SC.make_panel()


@pytest.mark.parametrize("c", PANEL_CUTS)
@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
def test_prefix_invariance(panel, c, params):
    rows, evr = panel
    ev = EVD(evr)
    full = CA.build_pit_series(rows, ev, sessions=S, params=params)
    pre = CA.build_pit_series(rows[rows.date <= c], ev, sessions=S, params=params)
    assert_frame_equal(full[full.date <= c].reset_index(drop=True), pre)
    assert_frame_equal(CA.event_table_asof(rows, ev, c, sessions=S, params=params),
                       CA.event_table_asof(rows[rows.date <= c], ev, c, sessions=S, params=params))


@pytest.mark.parametrize("c", PANEL_CUTS[:-1])
@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
def test_future_ohlcv_and_metadata_perturbation(panel, c, params):
    rows, evr = panel
    rows2, evr2 = SC.perturb_after(rows, evr, c)
    ev, ev2 = EVD(evr), EVD(evr2)
    a = CA.build_pit_series(rows, ev, sessions=S, params=params)
    b = CA.build_pit_series(rows2, ev2, sessions=S, params=params)
    assert_frame_equal(a[a.date <= c].reset_index(drop=True), b[b.date <= c].reset_index(drop=True))
    assert_frame_equal(CA.event_table_asof(rows, ev, c, sessions=S, params=params),
                       CA.event_table_asof(rows2, ev2, c, sessions=S, params=params))
    pa, pb = rows[rows.date <= c], rows2[rows2.date <= c]
    assert_frame_equal(CA.classify_cutoff_vintage(pa, ev, c, sessions=S, params=params),
                       CA.classify_cutoff_vintage(pb, ev2, c, sessions=S, params=params))


@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
def test_later_verification_cannot_change_earlier_actionable_outputs(panel, params):
    rows, evr = panel
    ev = EVD(evr)
    base = CA.build_pit_series(rows, ev, sessions=S, params=params)
    later = []
    for k, r in base[base.ca_state != CA.NO_DISCONTINUITY].iterrows():         # verification of every event, later
        pub = S[min(S.get_loc(r.date) + 7, len(S) - 1)]
        later.append(SC.ev_row(f"LV{k}", r.symbol, r.date, "cash_dividend", pub, cash_vnd_per_share=1000))
        later.append(SC.ev_row(f"LW{k}", r.symbol, r.date, "stock_split", pub, status="PRIMARY_VERIFIED", split_ratio=2))
    ev2 = EVD(pd.concat([evr, SC.ev_frame(later)], ignore_index=True))
    assert_frame_equal(base, CA.build_pit_series(rows, ev2, sessions=S, params=params))
    for c in PANEL_CUTS:
        t1 = CA.event_table_asof(rows, ev, c, sessions=S, params=params)
        t2 = CA.event_table_asof(rows, ev2, c, sessions=S, params=params)
        keep = lambda t: t[t.pit_status != "REVISED_BY_LATER_EVIDENCE"].drop(columns="valid_until")  # noqa: E731
        assert_frame_equal(keep(t1[~t1.evidence_ids.str.contains("LV|LW")]).reset_index(drop=True),
                           keep(t2).reset_index(drop=True))     # decision-time vintages identical
        new = t2[t2.evidence_ids.str.contains("LV|LW")]
        assert (new.pit_status == "REVISED_BY_LATER_EVIDENCE").all() and (new.known_date > new.event_date).all()


def test_cutoff_vintage_rejects_future_rows(panel):
    rows, evr = panel
    with pytest.raises(ValueError, match="after the cutoff"):
        CA.classify_cutoff_vintage(rows, EVD(evr), S[100], sessions=S, params=PS)


# ================================================================ no silent fills; final view separated

def test_no_silent_fill_of_unknown_factors(panel):
    rows, evr = panel
    for params in (PS, PR):
        c = CA.classify_asof(rows, EVD(evr), sessions=S, params=params)
        established = c.ca_state.isin([CA.NO_DISCONTINUITY, CA.CONFIRMED]) | c.factor_basis.str.startswith("reference_only")
        assert c.log_k[~established].isna().all() and c.log_k[established].notna().all()
        assert not (c.log_k[c.ca_state != CA.NO_DISCONTINUITY] == 0).any()     # 0 only where established
        assert c.share_multiplier[~c.tr_identified].isna().all() and c.cash_price_units[~c.tr_identified].isna().all()
        assert set(c.ca_state) <= set(CA.STATES)
    strict = CA.classify_asof(rows, EVD(evr), sessions=S, params=PS)
    assert strict.log_k[strict.ca_state == CA.UNKNOWN_CAUSE].isna().all()


def test_final_classification_never_feeds_asof(panel):
    rows, evr = panel
    ev = EVD(evr)
    f = CA.final_classification(rows, ev, sessions=S, params=PS)
    a = CA.classify_asof(rows, ev, sessions=S, params=PS)
    assert (f.final_known_date.dropna() >= f.date[f.final_known_date.notna()]).all()
    diff = f.final_ca_state != a.ca_state
    assert diff.any() and (f.final_known_date[diff] > f.date[diff]).all()     # only late evidence differs
    mixed = pd.concat([a, f.drop(columns=["symbol", "date"])], axis=1)
    with pytest.raises(ValueError, match="retrospective"):
        CA.reconstruct_series(mixed)
    with pytest.raises(ValueError, match="retrospective"):
        CA.classify_asof(mixed[["symbol", "date", "venue", "close", "ref_price", "volume_match", "final_log_k"]]
                         .assign(ref_basis="prev_close"), ev, sessions=S, params=PS)


# ================================================================ CafeF adjusted_close rejection; static checks

def test_cafef_adjusted_close_is_rejected_in_the_primary_path(panel):
    rows, evr = panel
    with pytest.raises(CA.CafefAdjustmentRejected):
        CA.classify_asof(rows.assign(adjusted_close=rows.close), EVD(evr), sessions=S, params=PS)
    for col in ("adj_close", "log_ratio_cafef", "ratio_dlr_robust", "log_factor", "my_adjusted_px"):
        with pytest.raises(CA.CafefAdjustmentRejected):
            CA.classify_asof(rows.assign(**{col: 1.0}), EVD(evr), sessions=S, params=PS)
    c = CA.classify_asof(rows, EVD(evr), sessions=S, params=PS)
    with pytest.raises(CA.CafefAdjustmentRejected):
        CA.reconstruct_series(c.assign(adjusted_close=1.0))
    bad = SC.ev_frame([SC.ev_row("Z", "A", S[60], "cash_dividend", S[40], cash_vnd_per_share=1)])
    bad.loc[0, "source_ref"] = "inferred from CafeF adjusted_close ratio step"
    with pytest.raises(CA.CafefAdjustmentRejected):
        CA.validate_ca_evidence(bad)
    with pytest.raises(CA.CafefAdjustmentRejected):
        CA.validate_ca_evidence(SC.ev_frame([]).assign(adjusted_close=[]))


def test_module_static_no_io_no_legacy_no_adjusted_close_use():
    src = (ROOT / "hoseqa/pit_corporate_actions.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ""
            names = [a.name for a in node.names]
            assert not any(x in (mod, *names) for x in ("adjustment", "pipeline", "io", "bands", "rows", "universe",
                                                       "calendar_qa", "hosefeat", "hoseevents", "os", "sqlite3",
                                                       "pathlib", "glob", "pickle"))
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            fname = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            assert fname not in ("open", "read_csv", "read_sql", "read_pickle", "read_parquet", "read_text",
                                 "read_bytes", "to_csv", "to_sql", "to_pickle", "to_parquet")
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("adjusted_close", "prev_adjusted_close")
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            assert node.slice.value not in ("adjusted_close", "prev_adjusted_close")
    assert "outputs/adj_events" not in src


def test_parameters_are_required():
    with pytest.raises(TypeError):
        CA.CAParams()  # noqa
    with pytest.raises(ValueError, match="no default"):
        P("presume")
    with pytest.raises(ValueError, match="min_evidence"):
        P(min_evidence="SOMETIMES")
    with pytest.raises(ValueError, match="ref_tolerance_abs"):
        P(ref_tolerance_abs=0)
    rows = one()
    with pytest.raises(TypeError):
        CA.classify_asof(rows, EVD(), sessions=S, params=None)
    with pytest.raises(ValueError, match="calendar"):
        CA.classify_asof(rows, EVD(), sessions=[], params=PS)
    with pytest.raises(TypeError):
        CA.classify_asof(rows, [{"evidence_id": "x"}], sessions=S, params=PS)
    with pytest.raises(TypeError):
        CA.classify_asof(rows, EVD(), sessions=S, params=PS, asof=S[10])          # no asof on the feature path
    with pytest.raises(ValueError, match="missing required"):
        CA.classify_asof(rows.drop(columns=["ref_basis"]), EVD(), sessions=S, params=PS)


def test_event_table_schema_and_pending_evidence(panel):
    rows, evr = panel
    extra = SC.ev_frame([SC.ev_row("PEND", "A", S[470], "cash_dividend", S[100], cash_vnd_per_share=900)])
    ev = EVD(pd.concat([evr, extra], ignore_index=True))
    t = CA.event_table_asof(rows, ev, S[200], sessions=S, params=PS)
    assert list(t.columns) == CA.EVENT_TABLE_COLUMNS
    assert (t.known_date.dropna() <= S[200]).all() and (t.event_date.dropna() <= S[470]).all()
    p = t[t.ca_state == CA.EX_DATE_NOT_OBSERVED]
    assert list(p.evidence_ids) == ["PEND"] and p.log_k.isna().all()
    assert not t.ca_state.eq(CA.NO_DISCONTINUITY).all()


# ================================================================ GPT-6 review round 1 (c666209)
# Finding 1: an ex_date that is not an observed market session must never be promoted on a later session.

FRI_MON = pd.to_datetime(["2014-12-31", "2015-01-02", "2015-01-05", "2015-01-06"])      # Wed, Fri, Mon, Tue (synthetic)


def _fri_mon(close_mon=50.0):
    return pd.DataFrame({"symbol": "X", "date": FRI_MON, "venue": "HOSE", "close": [100.0, 100.0, close_mon, close_mon],
                         "ref_price": [100.0, 100.0, 50.0, close_mon], "volume_match": 1000, "ref_basis": "prev_close"})


def _sat_split(eid="SAT", ex="2015-01-03", pub="2015-01-02", **kw):
    return SC.ev_row(eid, "X", ex, "stock_split", pub, split_ratio=2, **kw)


@pytest.mark.parametrize("close_mon", [50.0, 51.0], ids=["ref_equals_close", "informative_ref"])
@pytest.mark.parametrize("ex_date", ["2015-01-03", "2015-01-01"], ids=["saturday", "weekday_holiday"])
def test_gpt6_non_session_ex_date_is_never_promoted(close_mon, ex_date):
    """GPT-6 counterexample: Friday 2015-01-02 and Monday 2015-01-05 are consecutive sessions; the evidence names a
    non-session ex-date (Saturday, or a weekday holiday absent from the calendar). Before the fix the Monday row was
    CONFIRMED with log_k = log(1/2). Now the document stays pending and is not attached to Monday."""
    rows, ev = _fri_mon(close_mon), [_sat_split(ex=ex_date)]
    for params in (PS, PR):
        m = at(CA.build_pit_series(rows, EVD(ev), sessions=FRI_MON, params=params), "2015-01-05")
        assert m.ca_state != CA.CONFIRMED and m.evidence_ids == "" and not m.has_visible_evidence
        assert np.isnan(m.ret_split_adjusted) and np.isnan(m.ret_total) and np.isnan(m.share_multiplier)
        if params is PS:
            assert np.isnan(m.log_k) and np.isnan(m.ret_continuity)
        f = at(CA.final_classification(rows, EVD(ev), sessions=FRI_MON, params=params), "2015-01-05")
        assert f.final_ca_state != CA.CONFIRMED and f.final_evidence_ids == ""
        assert_frame_equal(CA.build_pit_series(rows, EVD(ev), sessions=FRI_MON, params=params),
                           CA.build_pit_series(rows, EVD(), sessions=FRI_MON, params=params))
    t = CA.event_table_asof(rows, EVD(ev), "2015-01-06", sessions=FRI_MON, params=PS)
    p = t[t.evidence_ids == "SAT"]
    assert list(p.ca_state) == [CA.EX_DATE_NOT_OBSERVED] and list(p.ca_reasons) == ["EX_DATE_NOT_A_MARKET_SESSION"]
    assert p.log_k.isna().all() and p.decision_time.isna().all()
    assert not ((t.event_date == pd.Timestamp("2015-01-05")) & (t.ca_state == CA.CONFIRMED)).any()


def test_missing_symbol_row_on_a_market_session():
    rows = one({31: SC.split(2)}, drop=(30,))
    ev = [SC.ev_row("MS", "X", S[30], "stock_split", S[20], split_ratio=2)]
    r = at(SER(rows, ev, PR), S[31])
    assert r.ca_state == CA.UNRELIABLE and "AFTER_GAP" in r.ca_reasons and r.evidence_ids == "" and np.isnan(r.log_k)
    p = CA.event_table_asof(rows, EVD(ev), S[40], sessions=S, params=PS).query("evidence_ids == 'MS'")
    assert list(p.ca_reasons) == ["NO_SYMBOL_ROW_ON_EX_DATE"]


def test_ex_date_correction_known_later():
    """Wrong (Saturday) ex-date published Friday; a correction naming Monday is published Wednesday. Monday's decision-time
    classification cannot use the correction; the event table revises Monday only from Wednesday; the wrong document
    stays pending."""
    rows = _fri_mon(51.0)
    sess = FRI_MON.append(pd.to_datetime(["2015-01-07", "2015-01-08"]))
    rows = pd.concat([rows, pd.DataFrame({"symbol": "X", "date": sess[-2:], "venue": "HOSE", "close": 51.0,
                                          "ref_price": 51.0, "volume_match": 1000, "ref_basis": "prev_close"})])
    wrong, fix = _sat_split(), _sat_split("FIX", ex="2015-01-05", pub="2015-01-07")
    a = CA.build_pit_series(rows, EVD([wrong]), sessions=sess, params=PS)
    b = CA.build_pit_series(rows, EVD([wrong, fix]), sessions=sess, params=PS)
    assert_frame_equal(a, b)                                                   # correction published after Monday
    assert at(b, "2015-01-05").ca_state == CA.UNKNOWN_CAUSE
    t = CA.event_table_asof(rows, EVD([wrong, fix]), "2015-01-08", sessions=sess, params=PS)
    mon = t[t.event_date == pd.Timestamp("2015-01-05")]
    assert list(mon.ca_state) == [CA.UNKNOWN_CAUSE, CA.CONFIRMED]
    assert list(mon.known_date) == list(pd.to_datetime(["2015-01-05", "2015-01-07"]))
    assert list(t[t.evidence_ids == "SAT"].ca_reasons) == ["EX_DATE_NOT_A_MARKET_SESSION"]
    t6 = CA.event_table_asof(rows, EVD([wrong, fix]), "2015-01-06", sessions=sess, params=PS)
    assert not (t6.ca_state == CA.CONFIRMED).any()


def test_advance_notice_ex_date_after_cutoff_is_pending():
    rows = one({30: SC.split(2)})
    ev = [SC.ev_row("ADV", "X", S[30], "stock_split", S[20], split_ratio=2)]
    p = CA.event_table_asof(rows, EVD(ev), S[25], sessions=S, params=PS).query("evidence_ids == 'ADV'")
    assert list(p.ca_reasons) == ["EX_DATE_AFTER_CUTOFF"] and list(p.known_date) == [S[20]]
    assert at(SER(rows, ev), E).ca_state == CA.CONFIRMED                       # exact session match: attached


# Finding 2: evidence_rank (or any derived column) must never bypass validation.

def _forged():
    raw = SC.ev_frame([SC.ev_row("FG", "X", E, "stock_split", S[20], status="UNVERIFIED", split_ratio=2)])
    return raw.assign(evidence_rank=3)


def _entry_points(rows, ev, params):
    yield lambda: CA.classify_asof(rows, ev, sessions=S, params=params)
    yield lambda: CA.build_pit_series(rows, ev, sessions=S, params=params)
    yield lambda: CA.event_table_asof(rows, ev, S[59], sessions=S, params=params)
    yield lambda: CA.classify_cutoff_vintage(rows, ev, S[59], sessions=S, params=params)
    yield lambda: CA.revision_series_at(rows, ev, S[59], sessions=S, params=params)
    yield lambda: CA.final_classification(rows, ev, sessions=S, params=params)


def test_gpt6_forged_evidence_rank_is_rejected_everywhere():
    rows = one({30: SC.split(2)})
    pv = P(min_evidence="PRIMARY_VERIFIED")
    for call in _entry_points(rows, _forged(), pv):
        with pytest.raises(CA.CAEvidenceError, match="evidence_rank"):
            call()
    good = EVD(_forged().drop(columns="evidence_rank"))
    good.table["evidence_rank"] = 3                                     # tampering with the validated table: ignored
    good.table["evidence_status"] = "PRIMARY_VERIFIED"
    r = at(CA.classify_asof(rows, good, sessions=S, params=pv), E)
    assert r.ca_state == CA.UNKNOWN_CAUSE and r.evidence_ids == ""          # rank recomputed from the raw status
    assert at(CA.classify_asof(rows, good, sessions=S, params=P(min_evidence="UNVERIFIED")), E).ca_state == CA.CONFIRMED
    with pytest.raises(AttributeError):
        good.raw = _forged()                                                 # frozen


@pytest.mark.parametrize("mutate,err", [
    (lambda r: r.assign(evidence_status="BOGUS"), "evidence_status"),
    (lambda r: r.assign(published_basis=""), "published_basis"),
    (lambda r: r.assign(source_ref=""), "source_ref"),
    (lambda r: r.assign(ex_date="2015/03/30"), "ISO"),
    (lambda r: r.assign(split_ratio=""), "required"),
    (lambda r: r.drop(columns="notes"), "columns"),
    (lambda r: r.assign(extra_col=1), "columns")])
def test_malformed_evidence_fails_at_every_entry_point(mutate, err):
    rows = one({30: SC.split(2)})
    raw = SC.ev_frame([SC.ev_row("MF", "X", E, "stock_split", S[20], split_ratio=2)])
    bad = mutate(raw)
    for call in _entry_points(rows, bad, PS):
        with pytest.raises(CA.CAEvidenceError, match=err):
            call()
    v = EVD(raw)
    object.__setattr__(v, "raw", bad)                    # even a tampered ValidatedEvidence is re-validated
    for call in _entry_points(rows, v, PS):
        with pytest.raises(CA.CAEvidenceError, match=err):
            call()


# Finding 3: cutoff-vintage revisions must never be passed off as feature-ready historical returns.

def test_gpt6_cutoff_vintage_cannot_become_feature_ready():
    """Event on day 10, evidence first published day 20. No feature-safe value for day 10 may reflect day-20
    information; the revision exists only in rev_ columns tied to its knowledge time."""
    rows = SC.make_symbol("X", 0, 40, 50.0, 1, {10: SC.split(2)})
    ev = EVD([SC.ev_row("L", "X", S[10], "stock_split", S[20], split_ratio=2)])
    upto = rows[rows.date <= S[20]]
    feat = CA.build_pit_series(rows, ev, sessions=S, params=PS)
    d10 = at(feat, S[10])
    assert d10.ca_state == CA.UNKNOWN_CAUSE and np.isnan(d10.ret_continuity) and bool(d10.feature_safe)
    assert (feat.knowledge_time == feat.date).all() and (feat.pit_status == "decision_time").all()
    assert_frame_equal(feat, CA.build_pit_series(rows, EVD(), sessions=S, params=PS))
    with pytest.raises(TypeError):
        CA.build_pit_series(upto, ev, sessions=S, params=PS, asof=S[20])
    vint = CA.classify_cutoff_vintage(upto, ev, S[20], sessions=S, params=PS)
    assert at(vint, S[10]).ca_state == CA.CONFIRMED and not vint.feature_safe.any()
    with pytest.raises(CA.RevisionNotFeatureSafe):
        CA.reconstruct_series(vint)
    for forged in (vint.assign(pit_status="decision_time"),                            # relabelled vintage
                   vint.assign(pit_status="decision_time", feature_safe=True),          # knowledge_time still day 20
                   CA.classify_asof(upto, ev, sessions=S, params=PS).assign(knowledge_time=S[20]),
                   CA.classify_asof(upto, ev, sessions=S, params=PS).drop(columns="pit_status")):
        with pytest.raises(CA.RevisionNotFeatureSafe):
            CA.reconstruct_series(forged)
    rev = CA.revision_series_at(rows[rows.date <= S[20]], ev, S[20], sessions=S, params=PS)
    assert all(c in ("symbol", "date") or c.startswith("rev_") for c in rev.columns)
    r10 = at(rev, S[10])
    assert np.isfinite(r10.rev_ret_continuity) and not r10.rev_feature_safe and r10.rev_knowledge_time == S[20]
    with pytest.raises(ValueError, match="retrospective"):
        CA.reconstruct_series(feat.merge(rev, on=["symbol", "date"]))
    with pytest.raises(ValueError, match="retrospective"):
        CA.classify_asof(rows.merge(rev[["symbol", "date", "rev_log_k"]], on=["symbol", "date"]), ev, sessions=S,
                         params=PS)
    with pytest.raises(ValueError, match="after the cutoff"):
        CA.revision_series_at(rows, ev, S[20], sessions=S, params=PS)


# ================================================================ legacy sources unchanged

LEGACY_SHA256 = {
    "hoseqa/adjustment.py": "24e367c98b0d428c71a13a384cd95d532a0a4828434a7aa786474a70abeabf25",
    "hoseqa/pipeline.py": "650fd6f50e57c3b242962714f84a07dadc1b1dfc1bf893f1290cad210577d15b",
    "hoseqa/io.py": "eab113ac75d9f442a079632aa37c6e4a072550ea099af9a6560826770cf5219a",
    "hoseqa/rows.py": "01f282c83bf6aeb1ef516169c6f317477198398d1ca8cd8ff237d3bd71d1875d",
    "hosefeat/obs.py": "12778325515ba0663792d15e28e6a738291daf67533f9ff94d296971a1e838b2",
    "hoseevents/panel.py": "5f9b5a8d6259c7d5cd553215adfbaee5e251fe603d69c2d1fbc5c7824df962fd",
    "hoseqa/pit_price_limits.py": "6d0b5c3c65989a140bf46aad66a508a309176b74148b9b35d5d5d5499eac2e30",
    "hoseqa/pit_calendar.py": "28b3064987b546c2e7975265cf97d3595d080e710b115f76bda2bf7abb6ace93",
}


@pytest.mark.parametrize("path", sorted(LEGACY_SHA256))
def test_legacy_and_earlier_pit_sources_unchanged(path):
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == LEGACY_SHA256[path]
