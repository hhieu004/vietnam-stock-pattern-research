"""PR 4: point-in-time corporate-action detection, forward-cumulative adjustment and causal return integrity.

All inputs are SYNTHETIC (tests/synthetic_corporate_actions.py; dates 2014-2016). Evidence rows and rights rules are
synthetic ('SYNTHETIC ...' source refs). Tolerance, evidence level, decision clock and policies below are TEST
SETTINGS, not approved choices (C1, C2, C8, C9, E1 are open). Sections marked ASTRA-F* / ASTRA-E* are red-to-green
regression tests for the ASTRA audit of 09ea70a (counterexamples reproduced on that commit before the fix)."""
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
IV = "caller_asserted_pit"
ASSUME, NOT_VERIFIED = "assume_none_within_tolerance", "unknown"


def P(policy="unknown", absence=ASSUME, clock="15:00", **kw):
    return CA.CAParams(**{"ref_tolerance_abs": TOL, "price_unit_vnd": SC.UNIT_VND, "min_evidence": EV,
                          "unexplained_gap_policy": policy, "entitlement_absence_policy": absence,
                          "decision_time_local": clock, **kw})


PS, PR = P("unknown"), P("reference_implied_continuity")


def EVD(rows=()):
    return CA.validate_ca_evidence(rows if isinstance(rows, pd.DataFrame) else SC.ev_frame(rows))


def CL(rows, ev=(), params=PS, rules=None, sessions=S):
    return CA.classify_asof(rows, EVD(ev), sessions=sessions, params=params, input_vintage=IV, rights_rules=rules)


def CV(rows, ev=(), cutoff=None, params=PS):
    return CA.classify_cutoff_vintage(rows, EVD(ev), cutoff, sessions=S, params=params, input_vintage=IV)


def SER(rows, ev=(), params=PS, rules=None, sessions=S):
    return CA.build_pit_series(rows, EVD(ev), sessions=sessions, params=params, input_vintage=IV, rights_rules=rules)


def ET(rows, ev, cutoff, params=PS, rules=None, sessions=S):
    return CA.event_table_asof(rows, EVD(ev), cutoff, sessions=sessions, params=params, input_vintage=IV,
                               rights_rules=rules)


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


def manual(sym, closes, refs, vols=None, start=0, venue="HOSE", **cols):
    n = len(closes)
    return pd.DataFrame({"symbol": sym, "date": S[start:start + n], "venue": venue, "close": closes, "ref_price": refs,
                         "volume_match": vols if vols is not None else [1000] * n, "ref_basis": "prev_close", **cols})


# ================================================================ cash dividends: reference reset vs gross entitlement

def test_cash_dividend_reference_reset_vs_gross_entitlement_return():
    rows = one({30: SC.cash(2_000)})
    B, x = prev_row(rows, E).close, at(rows, E)
    assert abs(x.ref_price - (B - 2.0)) < 1e-9
    s = at(SER(rows, [SC.ev_row("X-C", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000)]), E)
    assert s.ca_state == CA.CONFIRMED and s.ca_category == "confirmed_corporate_action"
    assert s.entitlement_basis == "evidence_confirmed" and s.entitlement_verified
    assert np.isclose(s.log_k, np.log(x.ref_price / B))
    assert np.isclose(s.ret_continuity, np.log(x.close / x.ref_price))
    assert np.isclose(s.ret_gross_entitlement, np.log((x.close + 2.0) / B))           # single-period, ex-date accrual
    assert np.isclose(s.ret_split_adjusted, np.log(x.close / B))
    assert s.ret_gross_entitlement > s.ret_raw and not np.isclose(s.ret_gross_entitlement, s.ret_continuity, atol=1e-6)
    assert np.isclose(s.ret_continuity - s.ret_gross_entitlement, np.log(x.close * B / ((B - 2.0) * (x.close + 2.0))))
    assert s.ret_gross_entitlement_basis == "single_link_gross_entitlement_ex_date_accrual"   # one-session span


def test_cash_dividend_without_evidence_is_not_a_corporate_action():
    rows = one({30: SC.cash(2_000)})
    s = at(SER(rows), E)
    assert s.ca_state == CA.UNKNOWN_CAUSE and np.isnan(s.log_k)
    assert np.isnan(s.ret_continuity) and np.isnan(s.ret_gross_entitlement) and np.isfinite(s.ret_raw)
    assert "POLICY_UNKNOWN" in s.ca_reasons and "SPAN_UNKNOWN" in s.ret_reasons
    r = at(SER(rows, params=PR), E)
    assert r.ca_state == CA.UNKNOWN_CAUSE and r.factor_basis == "reference_only_unexplained"
    assert np.isclose(r.ret_continuity, np.log(at(rows, E).close / at(rows, E).ref_price))
    assert np.isnan(r.ret_gross_entitlement) and "ENTITLEMENT_RETURN_NOT_IDENTIFIED" in r.ret_reasons


@pytest.mark.parametrize("fn,p0,ev_kw,m", [
    (SC.split(2), 50.0, dict(action_type="stock_split", split_ratio=2), 2.0),
    (SC.split(0.1), 5.0, dict(action_type="reverse_split", split_ratio=0.1), 0.1),
    (SC.stock(0.2), 50.0, dict(action_type="stock_dividend", stock_ratio=0.2), 1.2),
    (SC.stock(0.5), 50.0, dict(action_type="bonus_issue", stock_ratio=0.5), 1.5)],
    ids=["split", "reverse", "stock_div", "bonus"])
def test_share_count_events(fn, p0, ev_kw, m):
    rows = one({30: fn}, p0=p0)
    t = ev_kw.pop("action_type")
    s = SER(rows, [SC.ev_row("X-E", "X", E, t, S[25], **ev_kw)])
    r, B, x = at(s, E), prev_row(rows, E).close, at(rows, E)
    assert r.ca_state == CA.CONFIRMED and r.entitlement_share_multiplier == m
    assert np.isclose(r.ret_split_adjusted, np.log(x.close * m / B)) and np.isclose(r.ret_gross_entitlement, r.ret_split_adjusted)
    assert np.isclose(r.ret_continuity, np.log(x.close / x.ref_price))
    assert abs(r.ret_continuity - r.ret_split_adjusted) <= r.log_k_halfwidth + 1e-12
    i = s.index[s.date == E][0]
    assert s.level_segment[i] == s.level_segment[i - 1]
    assert np.isclose(np.log(s.level_continuity[i] / s.level_continuity[i - 1]), r.ret_continuity)


# ================================================================ zero volume, gaps, suspensions, stale bases

def test_event_on_zero_volume_day_counted_once():
    rows = one({30: SC.cash(2_000)}, no_trade=(29, 30))
    s = SER(rows, [SC.ev_row("X-C", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000)])
    e = at(s, E)
    assert e.ca_state == CA.CONFIRMED and not e.traded and np.isnan(e.ret_continuity)
    t = at(s, S[31])
    C28, C31 = at(rows, S[28]).close, at(rows, S[31]).close
    assert t.ret_span_sessions == 3 and np.isclose(t.ret_continuity, np.log(C31 / C28) - e.log_k)


def test_missing_session_and_suspension_are_unreliable_not_events():
    rows = one(drop=(30,))
    r = at(SER(rows), S[31])
    assert r.ca_state == CA.UNRELIABLE and "AFTER_GAP" in r.ca_reasons and np.isnan(r.ret_raw)
    s = SER(rows)
    assert s.level_segment[s.date == S[31]].iloc[0] == s.level_segment[s.date == S[29]].iloc[0] + 1
    sus = one(drop=range(20, 40)).copy()
    sus.loc[sus.date == S[40], "reset_context"] = "resumption_after_suspension"
    r2 = at(SER(sus), S[40])
    assert r2.ca_state == CA.UNRELIABLE and {"RESET_CONTEXT", "AFTER_GAP"} <= set(r2.ca_reasons.split("|"))


def test_stale_reference_base():
    rows = one(no_trade=(29,)).copy()
    rows.loc[rows.date == S[29], "close"] = rows.loc[rows.date == S[29], "ref_price"] + 1.0
    rows.loc[rows.date == S[30], "ref_price"] = rows.loc[rows.date == S[29], "ref_price"].iloc[0]
    assert "BASE_STALE" in at(SER(rows), E).ca_reasons


# ================================================================ large genuine jumps; erroneous references

@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
def test_large_genuine_jump_is_not_a_corporate_action(params):
    rows = one(jump={30: 1.25})
    r = at(SER(rows, params=params), E)
    assert r.ca_state == CA.NO_DISCONTINUITY and r.log_k == 0 and np.isclose(r.ret_continuity, r.ret_raw)
    assert r.ret_raw > np.log(1.2)
    r2 = at(SER(rows.assign(ref_limit_frac=0.07), params=params), E)
    assert r2.ca_state == CA.UNRELIABLE and "CLOSE_BEYOND_REF_LIMIT" in r2.ca_reasons


def test_erroneous_reference_prices():
    rows = one().copy()
    B = prev_row(rows, E).close
    bad = rows.copy(); bad.loc[bad.date == E, "ref_price"] = round(B * 0.8, 1)
    assert at(SER(bad.assign(ref_limit_frac=0.07), params=PR), E).ca_state == CA.UNRELIABLE
    assert at(SER(bad), E).ca_state == CA.UNKNOWN_CAUSE
    r = at(SER(bad, params=PR), E)               # documented limitation: within-band error indistinguishable
    assert r.factor_basis == "reference_only_unexplained" and np.isnan(r.ret_gross_entitlement)
    up = rows.copy(); up.loc[up.date == E, "ref_price"] = round(B * 1.1, 1)
    assert "POSITIVE_GAP_UNEXPLAINED" in at(SER(up, params=PR), E).ca_reasons
    miss = rows.copy(); miss.loc[miss.date == E, "ref_price"] = np.nan
    assert "REF_MISSING" in at(SER(miss), E).ca_reasons


def test_uninformative_reference_needs_matching_evidence():
    rows = one({30: SC.cash(2_000)}).copy()
    rows.loc[rows.date == E, "close"] = rows.loc[rows.date == E, "ref_price"]
    r = at(SER(rows, params=PR), E)
    assert r.ca_state == CA.UNRELIABLE and "REF_UNINFORMATIVE" in r.ca_reasons
    ok = at(SER(rows, [SC.ev_row("U", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000)]), E)
    assert ok.ca_state == CA.CONFIRMED and "REF_UNINFORMATIVE_RESOLVED_BY_EVIDENCE" in ok.ca_reasons
    no = at(SER(rows, [SC.ev_row("U", "X", E, "cash_dividend", S[20], cash_vnd_per_share=4000)]), E)
    assert no.ca_state == CA.UNRELIABLE


def test_evidence_reference_mismatch_and_evidence_without_discontinuity():
    m = at(SER(one({30: SC.cash(2_000)}), [SC.ev_row("W", "X", E, "cash_dividend", S[20], cash_vnd_per_share=5000)]), E)
    assert m.ca_state == CA.MISMATCH and np.isnan(m.log_k)
    w = at(SER(one(), [SC.ev_row("W", "X", E, "stock_split", S[20], split_ratio=2)]), E)
    assert w.ca_state == CA.EVIDENCE_NO_DISC and np.isnan(w.ret_continuity)


# ================================================================ venue transfer, relisting, first day, insufficient

def test_first_observation_venue_transfer_and_relisting():
    rows = one().copy()
    f = at(SER(rows), S[0])
    assert "FIRST_OBSERVATION" in f.ca_reasons and "NO_PREVIOUS_TRADE" in f.ret_reasons
    vt = rows.copy(); vt.loc[vt.date >= E, "venue"] = "HNX"
    assert "VENUE_TRANSFER" in at(SER(vt), E).ca_reasons
    rel = one(n=90, drop=range(30, 60)).copy()
    rel.loc[rel.date == S[60], "reset_context"] = "relisting"
    assert {"AFTER_GAP", "RESET_CONTEXT"} <= set(at(SER(rel), S[60]).ca_reasons.split("|"))
    ftd = rows.copy(); ftd.loc[ftd.date == E, "reset_context"] = "first_trading_day"
    assert at(SER(ftd), E).ca_state == CA.UNRELIABLE


def test_insufficient_information_states():
    rows = one().copy()
    v = rows.copy(); v.loc[v.date == E, "venue"] = "XYZ"
    assert at(SER(v), E).ca_state == CA.INSUFFICIENT
    c = rows.copy(); c.loc[c.date == E, "close"] = 0.0
    assert at(SER(c), E).ca_state == CA.INSUFFICIENT
    r = CL(rows, sessions=S[S != S[30]])
    assert "DATE_NOT_IN_SESSIONS" in at(r, E).ca_reasons


def test_previous_average_reference_convention():
    rows = one().copy()
    rows["avg_price"] = (rows.close * 1.01).round(1)
    rows["ref_price"] = np.where(rows.close.shift(1).isna(), rows.ref_price, rows.avg_price.shift(1))
    rows["ref_basis"] = "prev_average"
    assert at(CL(rows), E).ca_state == CA.NO_DISCONTINUITY
    assert at(CL(rows.assign(ref_basis="prev_close"), params=PR), E).ca_state == CA.UNKNOWN_CAUSE
    nt = rows.copy(); nt.loc[nt.date == S[29], "volume_match"] = 0
    assert "BASE_UNAVAILABLE" in at(CL(nt), E).ca_reasons


# ================================================================ late, weak, undated evidence; validation

def test_late_published_evidence_cannot_backdate():
    rows = one({30: SC.split(2)})
    late = [SC.ev_row("L", "X", E, "stock_split", S[45], split_ratio=2)]           # date-only -> available S[46]
    assert_frame_equal(SER(rows), SER(rows, late))
    for c in (S[30], S[45]):
        assert_frame_equal(CV(rows[rows.date <= c], late, c), CV(rows[rows.date <= c], (), c))
    v = CV(rows[rows.date <= S[46]], late, S[46])
    assert at(v, E).ca_state == CA.CONFIRMED and at(v, E).pit_status == "cutoff_vintage"
    t = ET(rows, late, S[50])
    t = t[(t.event_date == E) & (t.pit_status != "PENDING")]
    assert list(t.ca_state) == [CA.UNKNOWN_CAUSE, CA.CONFIRMED] and list(t.known_date) == [E, S[46]]
    assert t.valid_until.iloc[0] == S[46] and pd.isna(t.valid_until.iloc[1])


def test_weak_or_undated_evidence():
    rows = one({30: SC.cash(2_000)})
    weak = [SC.ev_row("W", "X", E, "cash_dividend", S[20], status="UNVERIFIED", cash_vnd_per_share=2000)]
    assert at(CL(rows, weak), E).ca_state == CA.UNKNOWN_CAUSE
    assert at(CL(rows, weak, P(min_evidence="UNVERIFIED")), E).ca_state == CA.CONFIRMED
    undated = [SC.ev_row("N", "X", E, "cash_dividend", None, cash_vnd_per_share=2000)]
    assert at(CL(rows, undated), E).ca_state == CA.UNKNOWN_CAUSE
    f = at(CA.final_classification(rows, EVD(undated), sessions=S, params=PS, input_vintage=IV), E)
    assert f.final_ca_state == CA.CONFIRMED and pd.isna(f.final_known_date)
    assert "EVIDENCE_PUBLICATION_UNKNOWN" in f.final_ca_reasons
    assert ET(rows, undated, S[59]).document_ids.eq("").all()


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


# ================================================================ closely spaced events, composition, levels

def test_closely_spaced_events_and_no_double_counting():
    rows = one({30: SC.cash(1_000), 31: SC.stock(0.1), 33: SC.split(2)}, no_trade=(32,))
    ev = [SC.ev_row("E1", "X", S[30], "cash_dividend", S[20], cash_vnd_per_share=1000),
          SC.ev_row("E2", "X", S[31], "stock_dividend", S[20], stock_ratio=0.1),
          SC.ev_row("E3", "X", S[33], "stock_split", S[20], split_ratio=2)]
    s = SER(rows, ev)
    assert list(s.set_index("date").loc[[S[30], S[31], S[33]], "ca_state"]) == [CA.CONFIRMED] * 3
    i29, i34 = s.index[s.date == S[29]][0], s.index[s.date == S[34]][0]
    lk = s.log_k.to_numpy()
    t33 = at(s, S[33])
    assert t33.ret_span_sessions == 2
    assert np.isclose(t33.ret_continuity, np.log(t33.close / at(rows, S[31]).close) - lk[i29 + 3] - t33.log_k)
    run = s.ret_continuity.to_numpy()[i29 + 1:i34 + 1]
    run = run[np.isfinite(run)].sum()
    assert np.isclose(run, np.log(s.level_continuity[i34] / s.level_continuity[i29]))
    assert np.isclose(run, np.log(s.close[i34] / s.close[i29]) - lk[i29 + 1:i34 + 1].sum())


def test_factor_composition_and_round_trip():
    rows, evr = SC.make_panel()
    s = SER(rows, evr)
    for _, g in s.groupby(["symbol", "level_segment"]):
        lk = g.log_k.to_numpy()
        cum = np.r_[0.0, np.cumsum(lk[1:])]
        assert np.allclose(g.close.to_numpy(), g.level_continuity.to_numpy() * np.exp(cum), rtol=1e-12)
        assert np.isclose(np.exp(cum[-1]), np.prod(np.exp(lk[1:])))


def test_forward_adjustment_never_revises_earlier_levels():
    rows = one({30: SC.split(2)})
    a = SER(rows)
    b = SER(rows, [SC.ev_row("F", "X", E, "stock_split", S[10], split_ratio=2)])
    pre = a.date < E
    assert_frame_equal(a[pre].reset_index(drop=True), b[pre].reset_index(drop=True))
    assert np.allclose(b.level_continuity[b.date >= E], b.close[b.date >= E] * 2, rtol=0.01)


# ================================================================ PIT invariance on the multi-symbol panel

PANEL_CUTS = [S[59], S[60], S[61], S[120], S[200], S[229], S[231], S[300], S[380], S[479]]


@pytest.fixture(scope="module")
def panel():
    return SC.make_panel()


@pytest.mark.parametrize("c", PANEL_CUTS)
@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
def test_prefix_invariance(panel, c, params):
    rows, evr = panel
    full = SER(rows, evr, params)
    pre = SER(rows[rows.date <= c], evr, params)
    assert_frame_equal(full[full.date <= c].reset_index(drop=True), pre)
    assert_frame_equal(ET(rows, evr, c, params), ET(rows[rows.date <= c], evr, c, params))


@pytest.mark.parametrize("c", PANEL_CUTS[:-1])
@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
def test_future_ohlcv_and_metadata_perturbation(panel, c, params):
    rows, evr = panel
    rows2, evr2 = SC.perturb_after(rows, evr, c)
    a, b = SER(rows, evr, params), SER(rows2, evr2, params)
    assert_frame_equal(a[a.date <= c].reset_index(drop=True), b[b.date <= c].reset_index(drop=True))
    assert_frame_equal(ET(rows, evr, c, params), ET(rows2, evr2, c, params))
    assert_frame_equal(CV(rows[rows.date <= c], evr, c, params), CV(rows2[rows2.date <= c], evr2, c, params))


@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
def test_later_verification_cannot_change_decision_time_outputs(panel, params):
    rows, evr = panel
    base = SER(rows, evr, params)
    later = []
    for k, r in base[base.ca_state != CA.NO_DISCONTINUITY].iterrows():
        pub = S[min(S.get_loc(r.date) + 7, len(S) - 1)]
        later.append(SC.ev_row(f"LV{k}", r.symbol, r.date, "cash_dividend", pub, cash_vnd_per_share=1000))
        later.append(SC.ev_row(f"LW{k}", r.symbol, r.date, "stock_split", pub, status="PRIMARY_VERIFIED", split_ratio=2))
    ev2 = pd.concat([evr, SC.ev_frame(later)], ignore_index=True)
    assert_frame_equal(base, SER(rows, ev2, params))


def test_cutoff_vintage_rejects_future_rows(panel):
    rows, evr = panel
    with pytest.raises(ValueError, match="after the cutoff"):
        CV(rows, evr, S[100])


# ================================================================ no silent fills; final view; CafeF; static; params

def test_no_silent_fill_of_unknown_factors(panel):
    rows, evr = panel
    for params in (PS, PR, P(absence=NOT_VERIFIED)):
        c = CL(rows, evr, params)
        established = c.ca_state.isin([CA.NO_DISCONTINUITY, CA.CONFIRMED]) | c.factor_basis.str.startswith("reference_only")
        assert c.log_k[~established].isna().all() and c.log_k[established].notna().all()
        assert not (c.log_k[c.ca_state != CA.NO_DISCONTINUITY] == 0).any()
        assert c.entitlement_share_multiplier[~c.entitlement_identified].isna().all()
        assert c.entitlement_cash_price_units[~c.entitlement_identified].isna().all()
        assert set(c.ca_state) <= set(CA.STATES)


def test_final_classification_never_feeds_asof(panel):
    rows, evr = panel
    f = CA.final_classification(rows, EVD(evr), sessions=S, params=PS, input_vintage=IV)
    a = CL(rows, evr)
    diff = f.final_ca_state != a.ca_state
    assert diff.any() and (f.final_known_date[diff] > f.date[diff]).all()
    with pytest.raises(ValueError, match="retrospective"):
        CA.reconstruct_series(pd.concat([a, f.drop(columns=["symbol", "date"])], axis=1), sessions=S)


def test_cafef_adjusted_close_is_rejected_in_the_primary_path(panel):
    rows, evr = panel
    for col in ("adjusted_close", "adj_close", "log_ratio_cafef", "ratio_dlr_robust", "log_factor", "my_adjusted_px"):
        with pytest.raises(CA.CafefAdjustmentRejected):
            CL(rows.assign(**{col: 1.0}), evr)
    with pytest.raises(CA.CafefAdjustmentRejected):
        CA.reconstruct_series(CL(rows, evr).assign(adjusted_close=1.0), sessions=S)
    bad = SC.ev_frame([SC.ev_row("Z", "A", S[60], "cash_dividend", S[40], cash_vnd_per_share=1)])
    bad.loc[0, "source_ref"] = "inferred from CafeF adjusted_close ratio step"
    with pytest.raises(CA.CafefAdjustmentRejected):
        CA.validate_ca_evidence(bad)


def test_module_static_no_io_no_legacy_no_adjusted_close_use():
    src = (ROOT / "hoseqa/pit_corporate_actions.py").read_text()
    for node in ast.walk(ast.parse(src)):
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
    for bad, msg in ((dict(policy="presume"), "no default"), (dict(absence="maybe"), "entitlement_absence_policy"),
                     (dict(clock="3pm"), "HH:MM"), (dict(min_evidence="SOMETIMES"), "min_evidence"),
                     (dict(ref_tolerance_abs=0), "ref_tolerance_abs")):
        with pytest.raises(ValueError, match=msg):
            P(**bad)
    rows = one()
    with pytest.raises(TypeError):
        CA.classify_asof(rows, EVD(), sessions=S, params=None, input_vintage=IV)
    with pytest.raises(ValueError, match="input_vintage"):
        CA.classify_asof(rows, EVD(), sessions=S, params=PS, input_vintage="trust_me")
    with pytest.raises(TypeError):
        CA.classify_asof(rows, EVD(), sessions=S, params=PS)                               # input_vintage required
    with pytest.raises(ValueError, match="calendar"):
        CA.classify_asof(rows, EVD(), sessions=[], params=PS, input_vintage=IV)
    with pytest.raises(TypeError):
        CA.build_pit_series(rows, EVD(), sessions=S, params=PS, input_vintage=IV, asof=S[10])   # no asof
    with pytest.raises(ValueError, match="missing required"):
        CL(rows.drop(columns=["ref_basis"]))


# ================================================================ GPT-6 round 1 (c666209): exact ex-date, rank, vintages

FRI_MON = pd.to_datetime(["2014-12-31", "2015-01-02", "2015-01-05", "2015-01-06", "2015-01-07", "2015-01-08"])


def _fri_mon(close_mon=50.0):
    return pd.DataFrame({"symbol": "X", "date": FRI_MON, "venue": "HOSE",
                         "close": [100.0, 100.0, close_mon, close_mon, close_mon, close_mon],
                         "ref_price": [100.0, 100.0, 50.0, close_mon, close_mon, close_mon],
                         "volume_match": 1000, "ref_basis": "prev_close"})


@pytest.mark.parametrize("close_mon", [50.0, 51.0], ids=["ref_equals_close", "informative_ref"])
@pytest.mark.parametrize("ex_date", ["2015-01-03", "2015-01-01"], ids=["saturday", "weekday_holiday"])
def test_gpt6_non_session_ex_date_is_never_promoted(close_mon, ex_date):
    rows, ev = _fri_mon(close_mon), [SC.ev_row("SAT", "X", ex_date, "stock_split", "2014-12-31", split_ratio=2)]
    for params in (PS, PR):
        s = SER(rows, ev, params, sessions=FRI_MON)
        m = at(s, "2015-01-05")
        assert m.ca_state != CA.CONFIRMED and m.document_ids == "" and np.isnan(m.ret_gross_entitlement)
        assert_frame_equal(s, SER(rows, (), params, sessions=FRI_MON))
    t = ET(rows, ev, "2015-01-08", sessions=FRI_MON)
    p = t[t.document_ids == "SAT"]
    assert (p.ca_state == CA.EX_DATE_NOT_OBSERVED).all() and p.ca_reasons.iloc[-1] == "EX_DATE_NOT_A_MARKET_SESSION"
    assert not ((t.event_date == pd.Timestamp("2015-01-05")) & (t.ca_state == CA.CONFIRMED)).any()


def test_missing_symbol_row_on_a_market_session():
    rows = one({31: SC.split(2)}, drop=(30,))
    ev = [SC.ev_row("MS", "X", S[30], "stock_split", S[20], split_ratio=2)]
    r = at(SER(rows, ev, PR), S[31])
    assert r.ca_state == CA.UNRELIABLE and r.document_ids == ""
    p = ET(rows, ev, S[40]).query("document_ids == 'MS'")
    assert list(p.ca_reasons) == ["EX_DATE_NOT_YET_OBSERVED", "NO_SYMBOL_ROW_ON_EX_DATE"]
    assert list(p.known_date) == [S[21], S[30]] and p.valid_until.iloc[0] == S[30]


def test_ex_date_correction_by_superseding_document():
    """Wrong (Saturday) ex-date; a superseding document naming Monday is published Wednesday (available Thursday).
    Monday's decision-time classification cannot use it; the event table revises Monday from Thursday and the wrong
    document's pending vintage ends when it is superseded."""
    rows = _fri_mon(51.0)
    wrong = SC.ev_row("SAT", "X", "2015-01-03", "stock_split", "2015-01-02", action="ACT", split_ratio=2)
    fix = SC.ev_row("FIX", "X", "2015-01-05", "stock_split", "2015-01-07", action="ACT", supersedes="SAT", split_ratio=2)
    assert_frame_equal(SER(rows, [wrong], sessions=FRI_MON), SER(rows, [wrong, fix], sessions=FRI_MON))
    t = ET(rows, [wrong, fix], "2015-01-08", sessions=FRI_MON)
    mon = t[(t.event_date == pd.Timestamp("2015-01-05")) & (t.pit_status != "PENDING")]
    assert list(mon.ca_state) == [CA.UNKNOWN_CAUSE, CA.CONFIRMED]
    assert list(mon.known_date) == list(pd.to_datetime(["2015-01-05", "2015-01-08"]))
    sat = t[t.document_ids == "SAT"]
    assert list(sat.ca_reasons) == ["EX_DATE_NOT_A_MARKET_SESSION"] and sat.valid_until.iloc[0] == pd.Timestamp("2015-01-08")


def _forged():
    return SC.ev_frame([SC.ev_row("FG", "X", E, "stock_split", S[20], status="UNVERIFIED", split_ratio=2)]).assign(evidence_rank=3)


def _entry_points(rows, ev, params):
    kw = dict(sessions=S, params=params, input_vintage=IV)
    yield lambda: CA.classify_asof(rows, ev, **kw)
    yield lambda: CA.build_pit_series(rows, ev, **kw)
    yield lambda: CA.event_table_asof(rows, ev, S[59], **kw)
    yield lambda: CA.classify_cutoff_vintage(rows, ev, S[59], **kw)
    yield lambda: CA.revision_series_at(rows, ev, S[59], **kw)
    yield lambda: CA.final_classification(rows, ev, **kw)


def test_gpt6_forged_evidence_rank_is_rejected_everywhere():
    rows = one({30: SC.split(2)})
    pv = P(min_evidence="PRIMARY_VERIFIED")
    for call in _entry_points(rows, _forged(), pv):
        with pytest.raises(CA.CAEvidenceError, match="evidence_rank"):
            call()
    good = EVD(_forged().drop(columns="evidence_rank"))
    good.table["evidence_rank"] = 3
    assert at(CA.classify_asof(rows, good, sessions=S, params=pv, input_vintage=IV), E).ca_state == CA.UNKNOWN_CAUSE
    with pytest.raises(AttributeError):
        good.raw = _forged()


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
    for call in _entry_points(rows, mutate(raw), PS):
        with pytest.raises(CA.CAEvidenceError, match=err):
            call()
    v = EVD(raw)
    object.__setattr__(v, "raw", mutate(raw))
    for call in _entry_points(rows, v, PS):
        with pytest.raises(CA.CAEvidenceError, match=err):
            call()


def test_gpt6_cutoff_vintage_cannot_become_feature_ready():
    rows = SC.make_symbol("X", 0, 40, 50.0, 1, {10: SC.split(2)})
    ev = [SC.ev_row("L", "X", S[10], "stock_split", S[20], split_ratio=2)]
    upto = rows[rows.date <= S[21]]
    feat = SER(rows, ev)
    assert at(feat, S[10]).ca_state == CA.UNKNOWN_CAUSE and (feat.knowledge_time == feat.date).all()
    assert_frame_equal(feat, SER(rows))
    vint = CV(upto, ev, S[21])
    assert at(vint, S[10]).ca_state == CA.CONFIRMED and not vint.feature_safe.any()
    for forged in (vint, vint.assign(pit_status="decision_time"), vint.assign(pit_status="decision_time", feature_safe=True),
                   CL(upto, ev).assign(knowledge_time=S[21]), CL(upto, ev).drop(columns="pit_status")):
        with pytest.raises(CA.RevisionNotFeatureSafe):
            CA.reconstruct_series(forged, sessions=S)
    rev = CA.revision_series_at(upto, EVD(ev), S[21], sessions=S, params=PS, input_vintage=IV)
    assert all(c in ("symbol", "date") or c.startswith("rev_") for c in rev.columns)
    assert np.isfinite(at(rev, S[10]).rev_ret_continuity) and not at(rev, S[10]).rev_feature_safe
    with pytest.raises(ValueError, match="retrospective"):
        CA.reconstruct_series(feat.merge(rev, on=["symbol", "date"]), sessions=S)


# ================================================================ ASTRA-F1: REF_UNINFORMATIVE never overrides other flags

def _uninf_rows():
    rows = one({30: SC.split(2)}).copy()
    rows.loc[rows.date == E, "close"] = rows.loc[rows.date == E, "ref_price"]          # change_text '0' on the ex-date
    return rows


def _with_gap(r):
    return r[r.date != S[29]]


def _with_transfer(r):
    return r.assign(venue=np.where(r.date >= E, "HNX", r.venue))


def _with_reset(r):
    return r.assign(reset_context=np.where(r.date == E, "first_trading_day", ""))


def _with_stale(r):
    r = r.copy()
    r.loc[r.date == S[29], ["volume_match", "close"]] = [0, float(r.loc[r.date == S[29], "ref_price"].iloc[0]) + 1.0]
    return r


@pytest.mark.parametrize("combine,flag", [(_with_gap, "AFTER_GAP"), (_with_transfer, "VENUE_TRANSFER"),
                                          (_with_reset, "RESET_CONTEXT"), (_with_stale, "BASE_STALE")])
def test_astra_f1_uninformative_exception_cannot_mask_other_flags(combine, flag):
    ev = [SC.ev_row("SP", "X", E, "stock_split", S[20], split_ratio=2)]
    sole = at(SER(_uninf_rows(), ev), E)
    assert sole.ca_state == CA.CONFIRMED and sole.ca_reasons.split("|")[0] == "REF_UNINFORMATIVE"
    rows = combine(_uninf_rows())
    rows.loc[rows.date == E, "close"] = rows.loc[rows.date == E, "ref_price"]
    for params in (PS, PR):
        r = at(SER(rows, ev, params), E)
        assert flag in r.ca_reasons and r.ca_state == CA.UNRELIABLE, (flag, r.ca_reasons)
        assert np.isnan(r.log_k) and np.isnan(r.ret_split_adjusted) and np.isnan(r.ret_gross_entitlement)
        assert not r.entitlement_identified


def test_astra_f1_original_counterexample():
    """09ea70a: gap + venue change + R == C with a matching split document was CONFIRMED and split/tr were 0."""
    rows = manual("X", [100.0, 100.0, 50.0], [100.0, 100.0, 50.0]).assign(date=[S[0], S[1], S[3]],
                                                                         venue=["HOSE", "HOSE", "HNX"])
    r = at(SER(rows, [SC.ev_row("SP", "X", S[3], "stock_split", S[0], split_ratio=2)]), S[3])
    assert r.ca_state == CA.UNRELIABLE and np.isnan(r.split_log_i) and np.isnan(r.gross_entitlement_log_i)


def test_astra_f1_every_component_requires_a_valid_link():
    """A confirmed event whose link to the previous row is broken (calendar with an extra session) releases no
    raw, continuity, split-adjusted or gross-entitlement component."""
    rows = one({30: SC.cash(2_000)})
    c = CL(rows, [SC.ev_row("X-C", "X", E, "cash_dividend", S[20], cash_vnd_per_share=2000)])
    extra = S.append(pd.DatetimeIndex([S[29] + pd.Timedelta(days=1)])).sort_values()   # a session between 29 and 30
    s = at(CA.reconstruct_series(c, sessions=extra), E)
    assert s.ca_state == CA.CONFIRMED and s.entitlement_identified and not s.link
    assert np.isnan([s.raw_log_i, s.cont_log_i, s.split_log_i, s.gross_entitlement_log_i]).all()


# ================================================================ ASTRA-F2: row deletion / stale adjacency

def _split_seq():
    rows = manual("Y", [100.0, 100.0, 50.1, 52.0], [100.0, 100.0, 50.0, 50.1])
    return rows, [SC.ev_row("SP2", "Y", S[2], "stock_split", S[0], split_ratio=2)]


def test_astra_f2_deleting_the_split_row_cannot_manufacture_a_return():
    rows, ev = _split_seq()
    c = CL(rows, ev)
    full = CA.reconstruct_series(c, sessions=S)
    assert np.isclose(at(full, S[3]).ret_continuity, np.log(52.0 / 50.1))
    with pytest.raises(CA.ClassificationIntegrityError, match="lost rows"):
        CA.reconstruct_series(c[c.date != S[2]], sessions=S)                   # 09ea70a returned -65.4%


def test_astra_f2_stale_flags_and_revised_values_fail_closed():
    rows, ev = _split_seq()
    c = CL(rows, ev)
    bad = c.copy(); bad.loc[bad.date == S[2], "close"] = 75.0                   # value revised after classification
    with pytest.raises(CA.ClassificationIntegrityError, match="close"):
        CA.reconstruct_series(bad, sessions=S)
    gap = CL(rows[rows.date != S[1]], ev)
    stale = gap.assign(contiguous=True)                                        # stale contiguous flag
    s = CA.reconstruct_series(stale, sessions=S)
    assert np.isnan(at(s, S[2]).ret_raw) and not at(s, S[2]).link
    head = CA.reconstruct_series(c[c.date >= S[2]], sessions=S)               # truncated head is allowed
    assert np.isnan(at(head, S[2]).ret_raw) and "PREDECESSOR_NOT_SUPPLIED" in at(head, S[2]).ret_reasons
    assert np.isclose(at(head, S[3]).ret_continuity, np.log(52.0 / 50.1))
    full = CA.reconstruct_series(c, sessions=S)
    assert_frame_equal(CA.reconstruct_series(c.sample(frac=1, random_state=1), sessions=S), full)   # order-free


# ================================================================ ASTRA-F3: upstream provenance preserved and validated

@pytest.mark.parametrize("upstream", [dict(feature_safe=False), dict(pit_status="cutoff_vintage"),
                                      dict(knowledge_time=pd.Timestamp("2016-06-30"))])
def test_astra_f3_contradictory_upstream_provenance_is_rejected(upstream):
    rows = SC.make_symbol("Z", 0, 10, 50.0, 1)
    with pytest.raises(CA.InputProvenanceError):
        CL(rows.assign(**upstream))
    ok = CL(rows.assign(feature_safe=True, pit_status="decision_time", knowledge_time=rows.date))
    assert ok.feature_safe.all() and (ok.input_vintage_basis == "caller_asserted").all()


@pytest.mark.parametrize("vintage", ["caller_asserted_pit", "verified_per_row"])
@pytest.mark.parametrize("kt,reason", [
    ("{d}", None), ("{d} 00:00:00", None),                       # date-only session label (midnight) accepted
    ("{d} 18:00", "time of day"),                                # GPT-6 325b336: same day, after the 15:00 decision
    ("{d} 14:00", "time of day"),                                # same day, BEFORE the decision: still not a label
    ("{d}T18:00:00+07:00", "row_available_at"),                  # timezone-aware: belongs in row_available_at
    ("{d}T08:00:00Z", "row_available_at"),
    ("{d}T00:00:00+07:00", "row_available_at"),                  # tz-aware midnight is an instant, not a label
    ("not-a-date", "unparseable")])
def test_gpt6_same_day_knowledge_time_is_a_date_label_not_truncated(vintage, kt, reason):
    """Input knowledge_time is a DATE-ONLY session label. A same-date timestamp (even before the decision instant)
    is rejected instead of being truncated to the date and relabelled feature-safe; availability instants belong in
    row_available_at, which is checked against the decision instant. Both input-vintage modes."""
    rows = SC.make_symbol("Z", 0, 10, 50.0, 1)
    rows = rows.assign(knowledge_time=[kt.format(d=x.date()) for x in rows.date])
    if vintage == "verified_per_row":
        rows = rows.assign(row_available_at=rows.date.dt.strftime("%Y-%m-%dT14:00:00+07:00"))
    call = lambda: CA.classify_asof(rows, EVD(), sessions=S, params=PS, input_vintage=vintage)  # noqa: E731
    if reason is None:
        out = call()
        assert out.feature_safe.all() and (out.knowledge_time == out.date).all()
    else:                                                        # rejected for the specific schema reason
        with pytest.raises(CA.InputProvenanceError, match=reason):
            call()
        with pytest.raises(CA.InputProvenanceError, match=reason):
            CA.build_pit_series(rows, EVD(), sessions=S, params=PS, input_vintage=vintage)


def test_astra_f3_row_availability_and_same_row_revisions():
    rows = SC.make_symbol("Z", 0, 10, 50.0, 1)
    at_14 = rows.date.dt.strftime("%Y-%m-%dT14:00:00+07:00")
    v = CA.classify_asof(rows.assign(row_available_at=at_14), EVD(), sessions=S, params=PS,
                         input_vintage="verified_per_row")
    assert (v.input_vintage_basis == "verified_row_available_at").all() and v.row_available_at.notna().all()
    with pytest.raises(CA.InputProvenanceError, match="row_available_at"):
        CA.classify_asof(rows, EVD(), sessions=S, params=PS, input_vintage="verified_per_row")
    revised = rows.assign(row_available_at=at_14)
    revised.loc[5, "row_available_at"] = "2015-03-02T09:00:00+07:00"                 # same row, later vintage
    with pytest.raises(CA.InputProvenanceError, match="retrospectively revised"):
        CA.classify_asof(revised, EVD(), sessions=S, params=PS, input_vintage="verified_per_row")
    after_close = rows.assign(row_available_at=rows.date.dt.strftime("%Y-%m-%dT08:30:00Z"))   # 15:30 local
    with pytest.raises(CA.InputProvenanceError):
        CA.classify_asof(after_close, EVD(), sessions=S, params=PS, input_vintage="verified_per_row")
    dup = pd.concat([rows, rows.iloc[[5]].assign(close=99.0)])
    with pytest.raises(CA.InputProvenanceError, match="duplicate"):
        CL(dup)


# ================================================================ ASTRA-F4: event-table membership is as-of observable

def _project(late, t):
    x = late[late.known_date <= pd.Timestamp(t)].copy()
    x["cutoff"] = pd.Timestamp(t)
    x.loc[x.valid_until > pd.Timestamp(t), "valid_until"] = pd.NaT
    return x.reset_index(drop=True)


def test_astra_f4_later_evidence_cannot_create_earlier_membership():
    rows = SC.make_symbol("W", 0, 40, 50.0, 1)
    late = [SC.ev_row("LT", "W", S[10], "cash_dividend", S[20], cash_vnd_per_share=1000)]
    t15, t30 = ET(rows, late, S[15]), ET(rows, late, S[30])
    assert t15[t15.event_date == S[10]].empty                                  # 09ea70a: membership backdated
    assert_frame_equal(t15, _project(t30, S[15]))
    m = t30[t30.event_date == S[10]]
    assert list(m.known_date) == [S[21]] and list(m.ca_state) == [CA.EVIDENCE_NO_DISC]


def _late_on_ordinary(rows, evr):
    """The ASTRA-F4 pattern on every symbol: a document about a row dated 3 sessions BEFORE each panel cutoff,
    published 5 sessions AFTER it (so membership must not appear in the table at that cutoff)."""
    extra = []
    for s in sorted(rows.symbol.unique()):
        have = set(rows[rows.symbol == s].date)
        for k, c in enumerate(PANEL_CUTS):
            i = S.get_loc(c)
            if S[i - 3] in have and i + 5 < len(S):
                extra.append(SC.ev_row(f"LO{s}{k}", s, S[i - 3], "cash_dividend", S[i + 5], cash_vnd_per_share=500))
    return pd.concat([evr, SC.ev_frame(extra)], ignore_index=True)


@pytest.mark.parametrize("late", [False, True], ids=["panel", "plus_late_docs_on_ordinary_rows"])
@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
def test_astra_f4_table_at_t_equals_projection_of_later_tables(panel, params, late):
    rows, evr = panel
    if late:
        evr = _late_on_ordinary(rows, evr)
    cuts = PANEL_CUTS
    tables = {c: ET(rows, evr, c, params) for c in cuts}
    for i, t in enumerate(cuts):
        for T in cuts[i + 1:]:
            assert_frame_equal(tables[t], _project(tables[T], t), check_dtype=False)
        assert (tables[t].valid_until.dropna() <= t).all() and (tables[t].known_date <= t).all()


# ================================================================ ASTRA-F5: decision clock and availability timestamps

@pytest.mark.parametrize("available_at,confirmed", [
    ("", False),                                        # date-only on the ex-date: next session
    ("{d}T08:30:00+07:00", True), ("{d}T14:59:00+07:00", True), ("{d}T15:00:00+07:00", True),
    ("{d}T15:01:00+07:00", False), ("{d}T07:59:00Z", True), ("{d}T08:01:00Z", False),
    ("{d}T23:00:00+07:00", False)])
def test_astra_f5_publication_after_the_decision_instant_cannot_confirm(available_at, confirmed):
    rows = one({30: SC.split(2)})
    d = str(E.date())
    ev = [SC.ev_row("TS", "X", E, "stock_split", E, available_at=available_at.format(d=d), split_ratio=2)]
    r = at(CL(rows, ev), E)
    assert (r.ca_state == CA.CONFIRMED) == confirmed, (available_at, r.ca_state)
    if not confirmed:
        t = ET(rows, ev, S[35])
        rv = t[(t.event_date == E) & (t.pit_status == "REVISED_BY_LATER_EVIDENCE")]
        assert list(rv.known_date) == [S[31]] and list(rv.ca_state) == [CA.CONFIRMED]


def test_astra_f5_decision_clock_is_explicit():
    rows = one({30: SC.split(2)})
    ev = [SC.ev_row("TS", "X", E, "stock_split", E, available_at=f"{E.date()}T14:50:00+07:00", split_ratio=2)]
    assert at(CL(rows, ev, P(clock="15:00")), E).ca_state == CA.CONFIRMED
    assert at(CL(rows, ev, P(clock="14:45")), E).ca_state == CA.UNKNOWN_CAUSE


@pytest.mark.parametrize("ts,basis,err", [("2015-03-30T09:00:00", "x", "offset"), ("2015-03-30 09:00+07:00", "x", "offset"),
                                          ("2015-03-30T09:00:00+07:00", "", "available_at_basis"),
                                          ("2015-03-01T09:00:00+07:00", "x", "precede")])
def test_astra_f5_timestamp_validation(ts, basis, err):
    r = SC.ev_row("TS", "X", E, "stock_split", "2015-03-02", available_at=ts, split_ratio=2)
    r["available_at_basis"] = basis
    with pytest.raises(CA.CAEvidenceError, match=err):
        EVD([r])


@pytest.mark.parametrize("c", [S[59], S[200], S[300]])
def test_astra_f5_timestamp_perturbation_after_cutoff_instant(panel, c):
    """Documents available after the cutoff session's decision instant (same calendar day, 16:00) change nothing."""
    rows, evr = panel
    extra = [SC.ev_row(f"PM{s}", s, rows[(rows.symbol == s) & (rows.date <= c)].date.iloc[-5], "stock_split", c,
                       available_at=f"{pd.Timestamp(c).date()}T16:00:00+07:00", split_ratio=2) for s in ("A", "B", "C")]
    ev2 = pd.concat([evr, SC.ev_frame(extra)], ignore_index=True)
    assert_frame_equal(ET(rows, evr, c), ET(rows, ev2, c))
    a, b = SER(rows, evr), SER(rows, ev2)
    assert_frame_equal(a[a.date <= c].reset_index(drop=True), b[b.date <= c].reset_index(drop=True))


# ================================================================ ASTRA-E1: no alternative formula; combined -> UNKNOWN

def test_astra_e1_cash_plus_stock_alternative_formula_is_not_confirmed():
    B, D, s = 30.0, 1.0, 0.1
    ev = [SC.ev_row("MC", "M", S[2], "cash_dividend", S[0], cash_vnd_per_share=1000),
          SC.ev_row("MS", "M", S[2], "stock_dividend", S[0], stock_ratio=0.1)]
    for R in (round(B / (1 + s) - D, 1), round((B - D) / (1 + s), 1)):        # 09ea70a confirmed the first
        rows = manual("M", [B, B, R + 0.2], [B, B, R])
        for params in (PS, PR):
            r = at(SER(rows, ev, params), S[2])
            assert r.ca_state == CA.NOT_IDENTIFIED and "COMBINED_EVENT_FORMULA_UNSUPPORTED" in r.ca_reasons
            assert np.isnan(r.ret_gross_entitlement) and not r.entitlement_identified


def test_astra_e1_other_and_combined_split_events_are_unknown():
    other = [SC.ev_row("O1", "X", E, "other", S[10])]
    o = at(SER(one({30: SC.cash(3_000)}, p0=30.0), other), E)
    assert o.ca_state == CA.NOT_IDENTIFIED and "OTHER_ACTION_UNSUPPORTED" in o.ca_reasons and np.isnan(o.log_k)
    sp = [SC.ev_row("SP", "X", E, "stock_split", S[10], split_ratio=2), SC.ev_row("SD", "X", E, "stock_dividend", S[10], stock_ratio=0.1)]
    assert at(SER(one({30: lambda B: B / 2.2}), sp), E).ca_state == CA.NOT_IDENTIFIED


# ================================================================ ASTRA-E2: rights gated on dated venue rules

def _rule(**kw):
    r = {"rule_id": "RR1", "venue": "HOSE", "effective_start": "2014-01-02", "effective_end": "", "public_date": "2014-01-02",
         "public_date_basis": "synthetic", "threshold_basis": "witness_base", "below_threshold": "adjust_terp",
         "at_threshold": "no_adjustment", "above_threshold": "no_adjustment", "source_ref": "SYNTHETIC rule",
         "evidence_status": EV, "notes": "SYNTHETIC"}
    r.update(kw)
    return r


def _rules(*rs):
    return CA.validate_rights_rules(pd.DataFrame(list(rs), columns=CA.RIGHTS_RULE_COLUMNS))


def _rights(p_vnd, R):
    rows = manual("R", [30.0, 30.0, R + 0.2], [30.0, 30.0, R])
    return rows, [SC.ev_row("RI", "R", S[2], "rights_issue", S[0], rights_ratio=0.2, rights_price_vnd=p_vnd)]


@pytest.mark.parametrize("p_vnd,R,state,reason", [
    (10_000, 26.7, CA.CONFIRMED, ""),                                 # below: TERP (30 + 2)/1.2 = 26.67
    (30_000, 30.0, CA.CONFIRMED, "RIGHTS_NO_ADJUSTMENT_RULE"),        # at the threshold: rule says no adjustment
    (35_000, 30.0, CA.CONFIRMED, "RIGHTS_NO_ADJUSTMENT_RULE"),        # above: no adjustment
    (35_000, 30.8, CA.MISMATCH, "RIGHTS_NO_ADJUSTMENT_RULE")])        # above but reference adjusted: mismatch
def test_astra_e2_rights_below_at_above_threshold(p_vnd, R, state, reason):
    rows, ev = _rights(p_vnd, R)
    r = at(SER(rows, ev, rules=_rules(_rule())), S[2])
    assert r.ca_state == state and (reason in r.ca_reasons)
    assert np.isnan(r.ret_gross_entitlement) and np.isnan(r.ret_split_adjusted)      # rights economics: UNKNOWN
    none = at(SER(rows, ev), S[2])                                                    # no rule: fail closed
    assert none.ca_state == CA.NOT_IDENTIFIED and "RIGHTS_RULE_UNAVAILABLE" in none.ca_reasons
    if p_vnd == 35_000:                                     # 09ea70a applied TERP above the reference (log_k > 0)
        assert not (none.ca_state == CA.CONFIRMED)


def test_astra_e2_rule_visibility_venue_and_conflict():
    rows, ev = _rights(10_000, 26.7)
    late = _rules(_rule(public_date=str(S[10].date())))
    assert at(SER(rows, ev, rules=late), S[2]).ca_state == CA.NOT_IDENTIFIED
    t = ET(rows.assign(), ev, S[12], rules=late)
    rv = t[(t.event_date == S[2]) & (t.pit_status == "REVISED_BY_LATER_EVIDENCE")]
    assert list(rv.ca_state) == [CA.CONFIRMED] and list(rv.known_date) == [S[11]]
    assert at(SER(rows, ev, rules=_rules(_rule(venue="HNX"))), S[2]).ca_state == CA.NOT_IDENTIFIED
    assert at(SER(rows, ev, rules=_rules(_rule(effective_start="2015-06-01"))), S[2]).ca_state == CA.NOT_IDENTIFIED
    conflict = _rules(_rule(), _rule(rule_id="RR2", below_threshold="no_adjustment"))
    r = at(SER(rows, ev, rules=conflict), S[2])
    assert r.ca_state == CA.NOT_IDENTIFIED and "RIGHTS_RULE_CONFLICT" in r.ca_reasons
    with pytest.raises(CA.CAEvidenceError, match="threshold_basis"):
        _rules(_rule(threshold_basis="par_value"))


# ================================================================ GPT-6 (f78b5d4): rights-rule expiry provenance

RX = pd.bdate_range("2014-12-01", "2015-03-31")            # synthetic calendar around GPT-6's example date
RT = pd.Timestamp("2015-01-15")
RX_END = {"open": {},
          "end_unknown": dict(effective_end="2014-12-31"),                                   # undated retrospective end
          "end_known_later": dict(effective_end="2014-12-31", end_known_date="2015-02-02",    # end published later
                                  end_known_basis="synthetic"),
          "end_known_after_window": dict(effective_end="2014-12-31", end_known_date="2015-03-20",
                                         end_known_basis="synthetic")}


def _rx_rows():
    i = RX.get_loc(RT)
    dates = RX[i - 2:i + 25]
    close = [30.0, 30.0, 26.9] + [26.9] * 24
    ref = [30.0, 30.0, 26.7] + [26.9] * 24
    return pd.DataFrame({"symbol": "R", "date": dates, "venue": "HOSE", "close": close, "ref_price": ref,
                         "volume_match": 1000, "ref_basis": "prev_close"})


def _rx_ev():
    return EVD([SC.ev_row("RI", "R", RT, "rights_issue", RX[RX.get_loc(RT) - 10], rights_ratio=0.2,
                          rights_price_vnd=10000)])


def _rx_rules(variant, *extra):
    return _rules(_rule(**RX_END[variant]), *extra)


def _rx(fn, variant, params=PS, **kw):
    return fn(_rx_rows(), _rx_ev(), sessions=RX, params=params, input_vintage=IV, rights_rules=_rx_rules(variant), **kw)


def test_gpt6_rights_rule_expiry_counterexample():
    """GPT-6 (f78b5d4): table A = open-ended rule R1 (public 2014-01-02); table B = the same R1 with a later archival
    effective_end 2014-12-31 and NO publication date for that end. At t = 2015-01-15 (B = 30, r = 0.2, p = 10, R = 26.7)
    f78b5d4 returned CONFIRMED for A and NOT_IDENTIFIED for B. Now both are CONFIRMED: the undated end is retrospective."""
    a = at(_rx(CA.classify_asof, "open"), RT)
    b = at(_rx(CA.classify_asof, "end_unknown"), RT)
    assert a.ca_state == CA.CONFIRMED and b.ca_state == CA.CONFIRMED and np.isclose(a.log_k, b.log_k)


@pytest.mark.parametrize("params", [PS, PR], ids=["strict", "ref_implied"])
@pytest.mark.parametrize("variant", ["end_unknown", "end_known_later", "end_known_after_window"])
def test_gpt6_rights_rule_same_row_expiry_insertion_removal(variant, params):
    """Inserting or removing a same-row effective_end whose publication is unknown, or known only after the decision,
    never changes any decision-time output (full classify and series frames)."""
    for fn in (CA.classify_asof, CA.build_pit_series):
        assert_frame_equal(_rx(fn, "open", params), _rx(fn, variant, params))
    for c in (RT, RX[RX.get_loc(RT) + 5]):                    # cutoff vintages before any end is known
        rows = _rx_rows()[_rx_rows().date <= c]
        kw = dict(sessions=RX, params=params, input_vintage=IV)
        assert_frame_equal(CA.classify_cutoff_vintage(rows, _rx_ev(), c, rights_rules=_rx_rules("open"), **kw),
                           CA.classify_cutoff_vintage(rows, _rx_ev(), c, rights_rules=_rx_rules(variant), **kw))


def test_gpt6_rights_rule_known_end_applies_only_from_its_own_availability():
    """end_known_date 2015-02-02 (date-only) is usable from the next session, 2015-02-03. Before: unchanged. From then:
    the rule no longer applies to the 2015-01-15 event (revision), and the event table records exactly that vintage."""
    kw = dict(sessions=RX, params=PS, input_vintage=IV, rights_rules=_rx_rules("end_known_later"))
    rows = _rx_rows()
    before = CA.classify_cutoff_vintage(rows[rows.date <= "2015-02-02"], _rx_ev(), "2015-02-02", **kw)
    after = CA.classify_cutoff_vintage(rows[rows.date <= "2015-02-03"], _rx_ev(), "2015-02-03", **kw)
    assert at(before, RT).ca_state == CA.CONFIRMED and at(after, RT).ca_state == CA.NOT_IDENTIFIED
    assert "RIGHTS_RULE_UNAVAILABLE" in at(after, RT).ca_reasons
    t = CA.event_table_asof(rows, _rx_ev(), "2015-02-10", **kw)
    v = t[(t.event_date == RT) & (t.pit_status != "PENDING")]
    assert list(v.ca_state) == [CA.CONFIRMED, CA.NOT_IDENTIFIED]
    assert list(v.known_date) == list(pd.to_datetime([RT, "2015-02-03"]))
    t_open = CA.event_table_asof(rows, _rx_ev(), "2015-02-10", sessions=RX, params=PS, input_vintage=IV,
                                 rights_rules=_rx_rules("open"))
    t_unknown = CA.event_table_asof(rows, _rx_ev(), "2015-02-10", sessions=RX, params=PS, input_vintage=IV,
                                    rights_rules=_rx_rules("end_unknown"))
    assert_frame_equal(t_open, t_unknown)                    # an undated end never creates a revision vintage


def test_gpt6_rights_rule_undated_end_is_retrospective_only():
    f = lambda v: at(CA.final_classification(_rx_rows(), _rx_ev(), sessions=RX, params=PS, input_vintage=IV,  # noqa: E731
                                               rights_rules=_rx_rules(v)), RT)
    assert f("open").final_ca_state == CA.CONFIRMED
    assert f("end_unknown").final_ca_state == CA.NOT_IDENTIFIED              # archival view honours every end
    assert at(_rx(CA.classify_asof, "end_unknown"), RT).ca_state == CA.CONFIRMED  # as-of view does not


def test_gpt6_rights_rule_end_known_before_decision_is_honoured():
    known = dict(effective_end="2014-12-31", end_known_date="2014-12-31", end_known_basis="synthetic")
    r = at(CA.classify_asof(_rx_rows(), _rx_ev(), sessions=RX, params=PS, input_vintage=IV,
                            rights_rules=_rules(_rule(**known))), RT)
    assert r.ca_state == CA.NOT_IDENTIFIED and "RIGHTS_RULE_UNAVAILABLE" in r.ca_reasons


def test_gpt6_rights_rule_undated_end_with_visible_successor_fails_closed():
    """The old rule continues past an end of unknown publication; a visible successor with a different outcome makes
    the applicable rules disagree -> RIGHTS_RULE_CONFLICT (never silently the old or the new rule)."""
    succ = _rule(rule_id="R2", effective_start="2015-01-01", public_date="2014-12-15", below_threshold="no_adjustment")
    r = at(CA.classify_asof(_rx_rows(), _rx_ev(), sessions=RX, params=PS, input_vintage=IV,
                            rights_rules=_rx_rules("end_unknown", succ)), RT)
    assert r.ca_state == CA.NOT_IDENTIFIED and "RIGHTS_RULE_CONFLICT" in r.ca_reasons


@pytest.mark.parametrize("kw,err", [(dict(end_known_date="2015-01-05", end_known_basis="x"), "effective_end"),
                                    (dict(effective_end="2014-12-31", end_known_date="2015-01-05"), "end_known_basis"),
                                    (dict(effective_end="2014-12-31", end_known_date="2013-06-03", end_known_basis="x"),
                                     "precede")])
def test_gpt6_rights_rule_expiry_validation(kw, err):
    with pytest.raises(CA.CAEvidenceError, match=err):
        _rules(_rule(**kw))


# ================================================================ ASTRA-E3: action vs document identity

def _vnd_params(**kw):
    return P(price_unit_vnd=1.0, ref_tolerance_abs=0.51, **kw)


def _two_cash(R, close=950.0):
    return manual("D", [1000.0, 1000.0, close, close], [1000.0, 1000.0, R, close])


def test_astra_e3_distinct_same_day_distributions_do_not_collapse():
    """ASTRA: B = 1000, two D = 30 entitlements, close 950. One entitlement: 980/1000 (-2%); two: 1010/1000 (+1%)."""
    co_listed = [SC.ev_row("DOC", "D", S[2], "cash_dividend", S[0], action="A1", cash_vnd_per_share=30),
                 SC.ev_row("DOC", "D", S[2], "cash_dividend", S[0], action="A2", cash_vnd_per_share=30)]
    r = at(SER(_two_cash(940.0), co_listed, _vnd_params()), S[2])
    assert r.ca_state == CA.CONFIRMED and r.entitlement_cash_price_units == 60
    assert np.isclose(np.expm1(r.ret_gross_entitlement), 0.01)
    m = at(SER(_two_cash(970.0), co_listed, _vnd_params()), S[2])                # 09ea70a: CONFIRMED with -2%
    assert m.ca_state == CA.MISMATCH and np.isnan(m.ret_gross_entitlement)


def test_astra_e3_ambiguous_multiplicity_and_duplicate_documents():
    separate = [SC.ev_row("D1", "D", S[2], "cash_dividend", S[0], action="A1", cash_vnd_per_share=30),
                SC.ev_row("D2", "D", S[2], "cash_dividend", S[0], action="A2", cash_vnd_per_share=30)]
    for R in (940.0, 970.0):
        a = at(SER(_two_cash(R), separate, _vnd_params()), S[2])
        assert a.ca_state == CA.CONTRADICTORY and "AMBIGUOUS_MULTIPLICITY" in a.ca_reasons
    same_action = [SC.ev_row("D1", "D", S[2], "cash_dividend", S[0], action="A1", cash_vnd_per_share=30),
                   SC.ev_row("D2", "D", S[2], "cash_dividend", S[1], action="A1", cash_vnd_per_share=30)]
    r = at(SER(_two_cash(970.0), same_action, _vnd_params()), S[2])
    assert r.ca_state == CA.CONFIRMED and r.entitlement_cash_price_units == 30 and r.document_ids == "D1|D2"
    assert np.isclose(np.expm1(r.ret_gross_entitlement), -0.02)
    distinct = [SC.ev_row("D1", "D", S[2], "cash_dividend", S[0], action="A1", cash_vnd_per_share=30),
                SC.ev_row("D2", "D", S[2], "cash_dividend", S[0], action="A2", cash_vnd_per_share=20)]
    assert at(SER(_two_cash(950.0), distinct, _vnd_params()), S[2]).entitlement_cash_price_units == 50
    disagree = [SC.ev_row("D1", "D", S[2], "cash_dividend", S[0], action="A1", cash_vnd_per_share=30),
                SC.ev_row("D2", "D", S[2], "cash_dividend", S[0], action="A1", cash_vnd_per_share=20)]
    assert "DOCUMENTS_DISAGREE" in at(SER(_two_cash(970.0), disagree, _vnd_params()), S[2]).ca_reasons


def test_astra_e3_dated_amendment_and_supersession():
    rows = one({30: SC.cash(2_000)})
    d1 = SC.ev_row("D1", "X", E, "cash_dividend", S[10], action="ACT", cash_vnd_per_share=2000)
    d2_late = SC.ev_row("D2", "X", E, "cash_dividend", S[40], action="ACT", supersedes="D1", cash_vnd_per_share=2500)
    assert at(SER(rows, [d1, d2_late]), E).ca_state == CA.CONFIRMED                  # amendment not yet available
    t = ET(rows, [d1, d2_late], S[50])
    rv = t[(t.event_date == E) & (t.pit_status != "PENDING")]
    assert list(rv.ca_state) == [CA.CONFIRMED, CA.MISMATCH] and list(rv.known_date) == [E, S[41]]
    d2_early = {**d2_late, "published_date": str(S[20].date())}
    assert at(SER(rows, [d1, d2_early]), E).ca_state == CA.MISMATCH                 # amendment effective
    moved = SC.ev_row("D3", "X", S[32], "cash_dividend", S[20], action="ACT", supersedes="D1", cash_vnd_per_share=2000)
    m = SER(rows, [d1, moved])
    assert at(m, E).document_ids == "" and at(m, S[32]).document_ids == "D3"          # ex-date amended away
    weak = SC.ev_row("D4", "X", E, "cash_dividend", S[20], action="ACT", supersedes="D1", status="UNVERIFIED",
                     cash_vnd_per_share=2000)
    w = at(SER(rows, [d1, weak]), E)
    assert w.ca_state == CA.NOT_IDENTIFIED and "ACTION_AMENDED_BY_BELOW_MIN_EVIDENCE" in w.ca_reasons


@pytest.mark.parametrize("rows_,err", [
    ([("D1", "A1", "", "cash_dividend", "2015-02-02"), ("D1", "A1", "", "cash_dividend", "2015-02-02")], "unique"),
    ([("D1", "A1", "", "cash_dividend", "2015-02-02"), ("D2", "A1", "", "stock_dividend", "2015-02-02")], "action_type"),
    ([("D1", "A1", "", "cash_dividend", "2015-02-02"), ("D2", "A1", "D9", "cash_dividend", "2015-02-03")], "supersedes"),
    ([("D1", "A1", "", "cash_dividend", "2015-02-02"), ("D2", "A2", "D1", "cash_dividend", "2015-02-03")], "supersedes"),
    ([("D1", "A1", "", "cash_dividend", "2015-02-05"), ("D2", "A1", "D1", "cash_dividend", "2015-02-03")], "on/after"),
    ([("D1", "A1", "D2", "cash_dividend", "2015-02-02"), ("D2", "A1", "D1", "cash_dividend", "2015-02-02")], "cycle"),
    ([("D1", "A1", "", "cash_dividend", "2015-02-02"), ("D1", "A2", "", "cash_dividend", "2015-02-03")], "identical")])
def test_astra_e3_identity_validation(rows_, err):
    rs = []
    for doc, act, sup, typ, pub in rows_:
        kw = {"stock_ratio": 0.1} if typ == "stock_dividend" else {"cash_vnd_per_share": 1000}
        rs.append(SC.ev_row(doc, "X", E, typ, pub, action=act, supersedes=sup, **kw))
    with pytest.raises(CA.CAEvidenceError, match=err):
        EVD(rs)


# ================================================================ ASTRA-E4: index vs cash-retaining account

def test_astra_e4_reinvested_index_vs_cash_retaining_account():
    """ASTRA: 100 -> 90 with D = 10, then 99. Chained gross entitlement index: +10%; cash retained: 109/100 = +9%."""
    rows = manual("E", [100.0, 100.0, 90.0, 99.0], [100.0, 100.0, 90.0, 90.0])
    s = SER(rows, [SC.ev_row("E1", "E", S[2], "cash_dividend", S[0], cash_vnd_per_share=10)], _vnd_params())
    assert np.isclose(np.expm1(s.ret_gross_entitlement.iloc[2] + s.ret_gross_entitlement.iloc[3]), 0.10)
    assert np.isclose(s.index_reinvested_hypothetical.iloc[3], 1.10)
    acct = CA.entitlement_account(s, "E", S[1])
    assert np.isclose(acct.value_ratio.iloc[-1], 1.09) and acct.cash.iloc[-1] == 10
    assert (acct.account_basis == "hypothetical_buy_and_hold_cash_retained_ex_date_accrual").all()
    lab = s.ret_gross_entitlement_basis[s.ret_gross_entitlement.notna()]
    assert (lab == "single_link_gross_entitlement_ex_date_accrual").all()             # all one-session links here
    assert (s.gross_entitlement_link_basis == "single_link_gross_entitlement_ex_date_accrual").all()
    assert (s.index_basis == "hypothetical_reinvested_at_ex_date_close").all()
    assert "ret_total" not in s.columns and "tr_identified" not in s.columns       # no "total shareholder return" label
    unk = CA.entitlement_account(SER(rows, (), _vnd_params()), "E", S[1])
    assert unk.value_ratio.iloc[-2:].isna().all()                                  # unknown entitlement: account fails closed


# ================================================================ ASTRA-E5: assumed zero vs verified absence

def test_astra_e5_assumed_absence_is_not_verified():
    rows = one()
    strict = SER(rows, params=P(absence=NOT_VERIFIED))
    r = at(strict, E)
    assert r.ca_state == CA.NO_DISCONTINUITY and np.isfinite(r.ret_continuity)
    assert np.isnan(r.ret_gross_entitlement) and not r.entitlement_identified
    assert "ENTITLEMENT_ABSENCE_NOT_VERIFIED" in r.ca_reasons and "ENTITLEMENT_RETURN_NOT_IDENTIFIED" in r.ret_reasons
    assumed = at(SER(rows), E)
    assert assumed.entitlement_basis == "assumed_none_within_tolerance" and not assumed.entitlement_verified
    assert np.isfinite(assumed.ret_gross_entitlement)


def test_astra_e5_small_undetected_dividend_does_not_identify_total_return():
    rows = one({30: SC.cash(30)})                                    # 30 VND: below the 0.1-tick reference rounding
    assert np.isclose(at(rows, E).ref_price, prev_row(rows, E).close)
    a = at(SER(rows), E)
    assert a.ca_state == CA.NO_DISCONTINUITY and not a.entitlement_verified
    assert not at(SER(rows, params=P(absence=NOT_VERIFIED)), E).entitlement_identified
    v = at(SER(rows, [SC.ev_row("SM", "X", E, "cash_dividend", S[20], cash_vnd_per_share=30)]), E)
    assert v.ca_state == CA.CONFIRMED and "EFFECT_WITHIN_TOLERANCE" in v.ca_reasons and v.entitlement_verified
    assert np.isclose(v.entitlement_cash_price_units, 0.03)


# ================================================================ event table schema

def test_event_table_schema_and_pending_evidence(panel):
    rows, evr = panel
    extra = SC.ev_frame([SC.ev_row("PEND", "A", S[470], "cash_dividend", S[100], cash_vnd_per_share=900)])
    t = ET(rows, pd.concat([evr, extra], ignore_index=True), S[200])
    assert list(t.columns) == CA.EVENT_TABLE_COLUMNS
    assert (t.known_date <= S[200]).all()
    p = t[t.document_ids == "PEND"]
    assert list(p.ca_reasons) == ["EX_DATE_NOT_YET_OBSERVED"] and pd.isna(p.valid_until.iloc[0])


# ================================================================ ASTRA second audit (7e19b9d): B1-B4, label, contract

@pytest.mark.parametrize("vintage", ["caller_asserted_pit", "verified_per_row"])
@pytest.mark.parametrize("with_kt", [False, True])
@pytest.mark.parametrize("label", ["09:00:00", "00:00:01", "15:00:00", "23:59:59", "tz"])
def test_astra2_b1_session_labels_must_be_date_only(vintage, with_kt, label):
    """ASTRA B1: 09:00 row/calendar labels + 15:00 clock pushed the decision instant to midnight, so data available at
    18:00 passed. Every time-bearing or timezone-aware label is now rejected before any clock arithmetic."""
    rows = SC.make_symbol("Z", 0, 6, 50.0, 1)
    off = pd.Timedelta(label) if label != "tz" else pd.Timedelta(0)
    bad = rows.assign(date=(rows.date + off) if label != "tz" else rows.date.dt.tz_localize("Asia/Ho_Chi_Minh"))
    extra = {"row_available_at": rows.date.dt.strftime("%Y-%m-%dT18:00:00+07:00")} if vintage == "verified_per_row" else {}
    if with_kt:
        extra["knowledge_time"] = rows.date.dt.strftime("%Y-%m-%d")
    with pytest.raises(CA.InputProvenanceError, match="rows.date"):
        CA.classify_asof(bad.assign(**extra), EVD(), sessions=S, params=PS, input_vintage=vintage)
    cal = (S + off) if label != "tz" else S.tz_localize("Asia/Ho_Chi_Minh")
    with pytest.raises(ValueError, match="sessions"):
        CA.classify_asof(rows, EVD(), sessions=cal, params=PS, input_vintage="caller_asserted_pit")


def test_astra2_b1_counterexample_and_other_labels():
    rows = SC.make_symbol("Z", 0, 3, 50.0, 1)
    nine = rows.assign(date=rows.date + pd.Timedelta(hours=9),
                       row_available_at=rows.date.dt.strftime("%Y-%m-%dT18:00:00+07:00"))
    with pytest.raises(CA.InputProvenanceError):                         # 7e19b9d: accepted, feature_safe = True
        CA.classify_asof(nine, EVD(), sessions=S[:3] + pd.Timedelta(hours=9), params=PS, input_vintage="verified_per_row")
    ok = rows.assign(row_available_at=rows.date.dt.strftime("%Y-%m-%dT14:59:59+07:00"))
    assert CA.classify_asof(ok, EVD(), sessions=S, params=PS, input_vintage="verified_per_row").feature_safe.all()
    late = rows.assign(row_available_at=rows.date.dt.strftime("%Y-%m-%dT15:00:01+07:00"))   # second-level offset
    with pytest.raises(CA.InputProvenanceError, match="decision instant"):
        CA.classify_asof(late, EVD(), sessions=S, params=PS, input_vintage="verified_per_row")
    for bad in (rows.assign(date=pd.NaT), rows.assign(date="not-a-date")):
        with pytest.raises(CA.InputProvenanceError, match="rows.date"):
            CL(bad)
    with pytest.raises(ValueError, match="cutoff"):
        CA.event_table_asof(rows, EVD(), "2015-01-07 09:00", sessions=S, params=PS, input_vintage=IV)


def _b2_series(no_trade=True):
    """ASTRA B2: 100 -> 200 (reverse split m = 0.5 on the middle, no-trade session) -> 208."""
    rows = manual("A", [100.0, 100.0, 200.0, 208.0], [100.0, 100.0, 200.0, 200.0],
                  vols=[1000, 1000, 0 if no_trade else 1000, 1000])
    return SER(rows, [SC.ev_row("RS", "A", S[2], "reverse_split", S[0], split_ratio=0.5)], _vnd_params())


def test_astra2_b2_account_rejects_filtered_or_revised_histories():
    s = _b2_series()
    assert np.isclose(CA.entitlement_account(s, "A", S[1]).value_ratio.iloc[-1], 1.04)       # complete: +4%
    with pytest.raises(CA.ClassificationIntegrityError):                # 7e19b9d: series[traded] gave +108%
        CA.entitlement_account(s[s.traded], "A", S[1])
    for bad in (s.assign(feature_safe=False), s.assign(pit_status="cutoff_vintage"),
                s.assign(knowledge_time=S[3]), s.drop(columns="prev_date")):
        with pytest.raises(CA.RevisionNotFeatureSafe):
            CA.entitlement_account(bad, "A", S[1])
    rev = CA.revision_series_at(manual("A", [100.0, 100.0, 200.0, 208.0], [100.0, 100.0, 200.0, 200.0]),
                                EVD(), S[3], sessions=S, params=_vnd_params(), input_vintage=IV)
    with pytest.raises(ValueError, match="retrospective"):
        CA.entitlement_account(rev, "A", S[1])


def test_astra2_b2_omitted_cash_dividend_row_is_rejected():
    rows = manual("E", [100.0, 100.0, 90.0, 99.0], [100.0, 100.0, 90.0, 90.0])
    s = SER(rows, [SC.ev_row("E1", "E", S[2], "cash_dividend", S[0], cash_vnd_per_share=10)], _vnd_params())
    assert np.isclose(CA.entitlement_account(s, "E", S[1]).value_ratio.iloc[-1], 1.09)        # unchanged contract
    with pytest.raises(CA.ClassificationIntegrityError):
        CA.entitlement_account(s[s.date != S[2]], "E", S[1])
    bad = s.copy(); bad.loc[bad.date == S[2], "close"] = 95.0                   # revised value after classification
    with pytest.raises(CA.ClassificationIntegrityError):
        CA.entitlement_account(bad, "E", S[1])


def _b3_rows():
    return [SC.ev_row("D1", "X", S[5], "cash_dividend", S[0], action="A0", cash_vnd_per_share=1000),
            SC.ev_row("D1", "X", S[5], "cash_dividend", S[0], action="AC", supersedes="D2", cash_vnd_per_share=500),
            SC.ev_row("D2", "X", S[6], "cash_dividend", S[0], action="A1", cash_vnd_per_share=700),
            SC.ev_row("D2", "X", S[6], "cash_dividend", S[0], action="AC", supersedes="D1", cash_vnd_per_share=500)]


def test_astra2_b3_cycle_rejected_in_every_permutation():
    import itertools
    rows = _b3_rows()
    for perm in itertools.permutations(range(4)):                      # 7e19b9d accepted 18 of 24 orders
        with pytest.raises(CA.CAEvidenceError, match="cycle"):
            EVD([rows[i] for i in perm])


def test_astra2_b3_valid_evidence_is_permutation_invariant():
    import itertools
    rows = one({30: SC.cash(2_000)})
    ev = [SC.ev_row("D1", "X", E, "cash_dividend", S[10], action="ACT", cash_vnd_per_share=1500),
          SC.ev_row("D2", "X", E, "cash_dividend", S[20], action="ACT", supersedes="D1", cash_vnd_per_share=2000),
          SC.ev_row("D2", "X", S[40], "stock_split", S[20], action="SPL", split_ratio=2)]
    ref = None
    for perm in itertools.permutations(range(3)):
        out = (SER(rows, [ev[i] for i in perm]), ET(rows, [ev[i] for i in perm], S[59]))
        if ref is None:
            ref = out
            assert at(out[0], E).ca_state == CA.CONFIRMED
        else:
            assert_frame_equal(out[0], ref[0])
            assert_frame_equal(out[1], ref[1])


@pytest.mark.parametrize("typ,kw", [("stock_split", {"split_ratio": "inf"}), ("stock_split", {"split_ratio": "-inf"}),
                                    ("reverse_split", {"split_ratio": "nan"}), ("cash_dividend", {"cash_vnd_per_share": "inf"}),
                                    ("stock_dividend", {"stock_ratio": "inf"}), ("bonus_issue", {"stock_ratio": "nan"}),
                                    ("rights_issue", {"rights_ratio": "inf", "rights_price_vnd": 1000}),
                                    ("rights_issue", {"rights_ratio": 0.2, "rights_price_vnd": "inf"})])
def test_astra2_b4_nonfinite_terms_rejected(typ, kw):
    with pytest.raises(CA.CAEvidenceError):
        EVD([SC.ev_row("NF", "X", E, typ, S[20], **kw)])


def test_astra2_b4_extreme_terms_never_verified():
    """7e19b9d: split_ratio = inf with B = 100, R = C = 0.01 was CONFIRMED with entitlement_verified = True. A finite
    but extreme ratio (1e308) gives R* ~ 1e-306: not distinguishable from zero -> NOT_IDENTIFIED, never verified."""
    for close in (0.01, 0.02):                          # R == C (uninformative path) and an informative close
        rows = manual("I", [100.0, 100.0, close], [100.0, 100.0, 0.01])
        for ratio in (1e308, 1e12):
            r = at(SER(rows, [SC.ev_row("BIG", "I", S[2], "stock_split", S[0], split_ratio=ratio)]), S[2])
            assert r.ca_state != CA.CONFIRMED and not r.entitlement_verified and np.isnan(r.entitlement_share_multiplier)
            if close == 0.02:
                assert r.ca_state == CA.NOT_IDENTIFIED and "IMPLIED_REFERENCE_INVALID" in r.ca_reasons
    tiny = manual("T", [100.0, 100.0, 100.0], [100.0, 100.0, 100.0])
    t = at(SER(tiny, [SC.ev_row("TN", "T", S[2], "stock_dividend", S[0], stock_ratio=1e-300)]), S[2])
    assert t.ca_state == CA.CONFIRMED and np.isfinite(t.entitlement_share_multiplier)   # finite, valid -> allowed


def test_astra2_b4_entitlement_guard_is_defence_in_depth():
    """Even if a non-finite term bypassed validation, entitlements are never released or marked verified."""
    for c in ({"groups": {"split"}, "m_split": np.inf, "s": 0.0, "D": 0.0},
              {"groups": {"cash"}, "m_split": 1.0, "s": 0.0, "D": np.nan},
              {"groups": {"stock"}, "m_split": 1.0, "s": -2.0, "D": 0.0}):
        D, m, basis = CA._entitlements(c)
        assert np.isnan(D) and np.isnan(m) and basis == ""


def test_astra2_return_span_label_distinguishes_links_from_chains():
    s = SER(SC.make_symbol("L", 0, 10, 50.0, 1, no_trade=(4,)))
    one_link, chained = at(s, S[3]), at(s, S[5])
    assert one_link.ret_span_sessions == 1 and one_link.ret_gross_entitlement_basis == "single_link_gross_entitlement_ex_date_accrual"
    assert chained.ret_span_sessions == 2 and chained.ret_gross_entitlement_basis == "chained_links_hypothetical_reinvested_ex_date_close"
    assert at(s, S[4]).ret_gross_entitlement_basis == ""                 # no return on the no-trade row
    rows = manual("E", [100.0, 100.0, 90.0, 99.0], [100.0, 100.0, 90.0, 90.0])
    e = SER(rows, [SC.ev_row("E1", "E", S[2], "cash_dividend", S[0], cash_vnd_per_share=10)], _vnd_params())
    assert np.isclose(e.index_reinvested_hypothetical.iloc[3], 1.10)                       # index +10%
    assert np.isclose(CA.entitlement_account(e, "E", S[1]).value_ratio.iloc[-1], 1.09)     # cash retained +9%


def test_astra2_rights_rule_history_is_append_only():
    v1 = _rules(_rule(effective_end="2015-06-30", end_known_date="2015-01-02", end_known_basis="synthetic"))
    extension = _rules(_rule(effective_end="2015-12-31", end_known_date="2015-01-02", end_known_basis="synthetic"))
    with pytest.raises(CA.CAEvidenceError, match="rewritten"):            # overwriting a known end is rejected
        CA.assert_rights_rules_append_only(v1, extension)
    with pytest.raises(CA.CAEvidenceError, match="removed"):
        CA.assert_rights_rules_append_only(v1, _rules(_rule(rule_id="R9")))
    appended = _rules(_rule(effective_end="2015-06-30", end_known_date="2015-01-02", end_known_basis="synthetic"),
                      _rule(rule_id="RR1-EXT", effective_start="2015-07-01", public_date="2015-05-04"))
    assert CA.assert_rights_rules_append_only(v1, appended).table.shape[0] == 2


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
