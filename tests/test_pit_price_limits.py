"""PR 3: dated regulatory price-limit regimes, PIT lookups and safe band checks.

OHLCV inputs are SYNTHETIC (tests/synthetic_market.py). Regime tables are either the committed reference tables
(metadata/*.csv, evidence-labelled) or small SYNTHETIC tables built here to exercise edge cases (ids start with
'SYN-'); synthetic tables are never written to metadata/. The evidence level and continuation policies used below are
test settings, not approved research choices (E1 and P1 are open)."""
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
from hoseqa import pit_price_limits as PL, retro_band_diagnostics as RD  # noqa: E402
from hosemeta import price_limits as M  # noqa: E402
import synthetic_market as SM  # noqa: E402

EV = "SECONDARY_CONTEMPORANEOUS"
PA, PB = PL.CONTINUATION_POLICIES                     # presume_until_superseded, require_confirmation_published_by_asof
L = M.load_limit_regimes()
T = M.load_tick_regimes()
D = lambda *x: pd.to_datetime(list(x))  # noqa: E731
ASOF_COLS = ["date", "asof", "venue", "session_type", "state", "limit_pct", "limit_pct_candidate", "regime_id",
             "evidence_status"]


def LK(table, venue, dates, policy=PA, **kw):
    return PL.lookup_limits(table, venue, dates, min_evidence=kw.pop("min_evidence", EV), continuation_policy=policy, **kw)


def raw_tables():
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)  # noqa: E731
    return rd(M.LIMITS_CSV), rd(M.CONFIRMATIONS_CSV)


def syn_limits(rows, confs=()):
    """SYNTHETIC limit table (+ confirmations) from partial dicts."""
    base = {"instrument_category": "equity", "session_type": "regular", "effective_end": "", "public_date": "",
            "public_date_basis": "", "end_known_date": "", "end_known_basis": "", "document_ref": "SYNTHETIC",
            "source_urls": "synthetic://test", "evidence_status": "SECONDARY_CONTEMPORANEOUS",
            "reviewer_notes": "SYNTHETIC test fixture"}
    out = []
    for i, r in enumerate(rows):
        x = {**base, "regime_id": r.get("regime_id", f"SYN-{i}"), **r}
        if x["public_date"] and not x["public_date_basis"]:
            x["public_date_basis"] = "synthetic"
        if x["end_known_date"] and not x["end_known_basis"]:
            x["end_known_basis"] = "synthetic"
        out.append(x)
    cbase = {"target_kind": "limits", "source_published_basis": "synthetic", "source_ref": "SYNTHETIC",
             "source_urls": "synthetic://test", "evidence_status": "SECONDARY_CONTEMPORANEOUS", "notes": ""}
    cf = [{**cbase, "confirmation_id": f"SYN-C{i}", **c} for i, c in enumerate(confs)]
    return PL.validate_limit_regimes(pd.DataFrame(out)[PL.LIMIT_COLUMNS],
                                     pd.DataFrame(cf, columns=PL.CONFIRMATION_COLUMNS))


def syn_tick_rows(rows, confs=()):
    """SYNTHETIC tick table (+ confirmations) from partial dicts."""
    base = {"instrument_category": "equity", "price_from_vnd": "0", "price_to_vnd": "", "effective_end": "",
            "public_date": "", "public_date_basis": "", "end_known_date": "", "end_known_basis": "",
            "document_ref": "SYNTHETIC", "source_urls": "synthetic://test", "evidence_status": "SECONDARY_CONTEMPORANEOUS",
            "reviewer_notes": "SYNTHETIC"}
    out = []
    for i, r in enumerate(rows):
        x = {**base, "tick_id": r.get("tick_id", f"SYN-T{i}"), **r}
        x["public_date_basis"] = x["public_date_basis"] or ("synthetic" if x["public_date"] else "")
        x["end_known_basis"] = x["end_known_basis"] or ("synthetic" if x["end_known_date"] else "")
        out.append(x)
    cbase = {"target_kind": "ticks", "source_published_basis": "synthetic", "source_ref": "SYNTHETIC",
             "source_urls": "synthetic://test", "evidence_status": "SECONDARY_CONTEMPORANEOUS", "notes": ""}
    cf = [{**cbase, "confirmation_id": f"SYN-TC{i}", **c} for i, c in enumerate(confs)]
    return PL.validate_tick_regimes(pd.DataFrame(out)[PL.TICK_COLUMNS], pd.DataFrame(cf, columns=PL.CONFIRMATION_COLUMNS))


def syn_ticks(tick_vnd=100.0, start="2009-01-02"):
    return syn_tick_rows([{"tick_id": f"SYN-T-{v}", "venue": v, "tick_vnd": str(tick_vnd), "effective_start": start,
                           "public_date": start} for v in PL.VENUES])


# ---------------------------------------------------------------- committed reference tables

def test_reference_tables_validate_and_are_sourced():
    for t, idc in ((L, "regime_id"), (T, "tick_id")):
        d = t.df
        assert d[idc].is_unique and (d.source_urls.str.len() > 0).all()
        assert not (d.public_date.notna() & d.evidence_status.isin(["SECONDARY_RETROSPECTIVE", "UNVERIFIED"])).any()
        assert (d.effective_start.notna() | (d.evidence_status == "UNVERIFIED")).all()
        assert (d.evidence_status != "PRIMARY_VERIFIED").all()       # no official record was inspected in PR 3
    assert "confirmed_through" not in L.df.columns and len(L.confirmations) == 11 and len(T.confirmations) == 3
    assert PL.find_conflicts(L, min_evidence="UNVERIFIED").kind.eq("UNDATED").all()
    assert PL.find_conflicts(T, min_evidence="UNVERIFIED").kind.eq("UNDATED").all()


def _cov(policy):
    cov = PL.coverage_report(L, "2009-10-28", "2023-12-29", min_evidence=EV, continuation_policy=policy)
    return [(r.venue, str(r["from"]), str(r["to"]), r.n_weekdays, r.state, r.limit_pct_candidate, r.retro_state)
            for _, r in cov.iterrows()]


def test_reference_coverage_presume_until_superseded():
    assert _cov(PA) == [
        ("HOSE", "2009-10-28", "2013-01-14", 839, "OK", 5.0, "RETRO_CONFIRMED"),
        ("HOSE", "2013-01-15", "2021-07-05", 2210, "OK", 7.0, "RETRO_CONFIRMED"),
        ("HOSE", "2021-07-06", "2023-12-29", 649, "OK", 7.0, "RETRO_UNCONFIRMED"),
        ("HNX", "2009-10-28", "2013-01-14", 839, "OK", 7.0, "RETRO_CONFIRMED"),
        ("HNX", "2013-01-15", "2013-01-15", 1, "OK", 10.0, "RETRO_CONFIRMED"),
        ("HNX", "2013-01-16", "2023-12-29", 2858, "OK", 10.0, "RETRO_UNCONFIRMED"),
        ("UPCOM", "2009-10-28", "2015-06-30", 1480, "UNKNOWN_EVIDENCE_BELOW_MIN", 10.0, "RETRO_UNKNOWN_EVIDENCE_BELOW_MIN"),
        ("UPCOM", "2015-07-01", "2017-06-20", 515, "OK", 15.0, "RETRO_CONFIRMED"),
        ("UPCOM", "2017-06-21", "2023-12-29", 1703, "OK", 15.0, "RETRO_UNCONFIRMED")]


def test_reference_coverage_require_confirmation():
    got = _cov(PB)
    ok = [(v, f, t) for v, f, t, n, s, c, r in got if s == "OK"]
    assert ok == [("HOSE", "2013-01-11", "2013-01-14"), ("HOSE", "2013-01-15", "2013-01-15"),
                  ("HOSE", "2016-08-22", "2016-09-12"), ("HOSE", "2021-06-30", "2021-07-05"),
                  ("HNX", "2013-01-11", "2013-01-14"), ("HNX", "2013-01-15", "2013-01-15"),
                  ("UPCOM", "2015-07-01", "2015-07-01"), ("UPCOM", "2017-06-20", "2017-06-20")]
    assert {s for _, _, _, _, s, _, _ in got} == {"OK", "UNCONFIRMED_AS_OF", "UNKNOWN_EVIDENCE_BELOW_MIN"}


def test_primary_only_yields_unknown_everywhere():
    for pol in (PA, PB):
        cov = PL.coverage_report(L, "2009-10-28", "2023-12-29", min_evidence="PRIMARY_VERIFIED", continuation_policy=pol)
        assert (cov.state == PL.UNKNOWN_EVIDENCE).all() and cov.limit_pct.isna().all()


def test_min_evidence_and_continuation_policy_are_required():
    with pytest.raises(TypeError):
        PL.lookup_limits(L, "HOSE", D("2012-01-03"), continuation_policy=PA)          # no default min_evidence
    with pytest.raises(TypeError):
        PL.lookup_limits(L, "HOSE", D("2012-01-03"), min_evidence=EV)                 # no default policy (P1 open)
    with pytest.raises(ValueError):
        PL.lookup_limits(L, "HOSE", D("2012-01-03"), min_evidence="SECONDARY", continuation_policy=PA)
    with pytest.raises(ValueError):
        PL.lookup_limits(L, "HOSE", D("2012-01-03"), min_evidence=EV, continuation_policy="retrospective")


# ---------------------------------------------------------------- boundary sessions (2008-08-18, 2013-01-15)

@pytest.mark.parametrize("venue,before,on", [("HOSE", 5.0, 7.0), ("HNX", 7.0, 10.0)])
def test_january_2013_boundary(venue, before, on):
    r = LK(L, venue, D("2013-01-11", "2013-01-14", "2013-01-15", "2013-01-16"))
    assert list(r.state) == ["OK"] * 4 and list(r.limit_pct) == [before, before, on, on]
    assert r.regime_id.iloc[2] == f"{venue}-EQ-REG-2013-01-15"


def test_august_2008_boundary_and_unsupported_earlier_period():
    r = LK(L, "HOSE", D("2008-08-15", "2008-08-18", "2008-08-19"))
    assert list(r.state) == ["UNKNOWN_NO_RULE", "OK", "OK"] and np.isnan(r.limit_pct.iloc[0])


# ---------------------------------------------------------------- publication dates

def test_publication_preceding_effective_date():
    """Announced 2013-01-10 for 2013-01-15: usable for the 2013-01-15 session when evaluated from 2013-01-10 on.
    Evaluated on 2013-01-09, the new rule is invisible and the end of the old rule is not yet knowable."""
    r = LK(L, "HOSE", D("2013-01-15", "2013-01-15", "2013-01-15"), asof=D("2013-01-09", "2013-01-10", "2013-01-14"))
    assert list(r.state) == ["OK", "OK", "OK"] and list(r.limit_pct) == [5.0, 7.0, 7.0]
    assert r.retro_limit_pct.iloc[0] == 7.0 and bool(r.retro_differs.iloc[0])     # archival view differs, diagnostic


def _pub_after(end_known="2011-07-08"):
    return syn_limits([{"venue": "HOSE", "limit_pct": "5", "effective_start": "2011-01-03", "effective_end": "2011-06-30",
                        "public_date": "2011-01-03", "end_known_date": end_known},
                       {"venue": "HOSE", "limit_pct": "6", "effective_start": "2011-07-01", "public_date": "2011-07-08"}])


def test_publication_following_effective_date():
    t = _pub_after()
    r = LK(t, "HOSE", D("2011-06-30", "2011-07-01", "2011-07-07", "2011-07-08"))
    assert list(r.state) == ["OK", "OK", "OK", "OK"] and list(r.limit_pct) == [5, 5, 5, 6]   # as known at asof
    assert list(r.retro_limit_pct) == [5, 6, 6, 6] and list(r.retro_differs) == [False, True, True, False]
    r2 = LK(t, "HOSE", D("2011-07-04"), allow_public_at_effective=True)
    assert r2.limit_pct.iloc[0] == 5                                    # the flag never overrides a known public date
    u = LK(_pub_after(end_known=""), "HOSE", D("2011-07-01", "2011-07-08"))
    # end of unknown publication is retrospective-only: the old rule continues as known; once the differing
    # successor is public, both are eligible -> CONFLICT (fail closed). The archival view honours the end.
    assert list(u.state) == ["OK", "CONFLICT"] and u.limit_pct.iloc[0] == 5 and np.isnan(u.limit_pct.iloc[1])
    assert list(u.retro_limit_pct) == [6, 6]


def test_missing_public_date_is_unknown_unless_assumption_is_explicit():
    t = syn_limits([{"venue": "HNX", "limit_pct": "7", "effective_start": "2010-01-04"}])
    assert LK(t, "HNX", D("2010-05-03")).state.iloc[0] == "UNKNOWN_PUBLIC_DATE"
    r = LK(t, "HNX", D("2010-05-03"), allow_public_at_effective=True)
    assert r.state.iloc[0] == "OK" and r.limit_pct.iloc[0] == 7


def test_future_published_rule_cannot_backdate():
    """A document published in 2015 describing a 2012 rule cannot decide 2012 sessions evaluated in 2012."""
    retro = {"venue": "HOSE", "limit_pct": "6", "effective_start": "2012-01-03", "effective_end": "2012-12-31",
             "public_date": "2015-01-05"}
    with pytest.raises(PL.RegimeError, match="backdating"):
        syn_limits([{**retro, "evidence_status": "SECONDARY_RETROSPECTIVE"}])
    base = {"venue": "HOSE", "limit_pct": "5", "effective_start": "2009-01-05", "effective_end": "2013-01-14",
            "public_date": "2009-01-05"}
    dates = pd.bdate_range("2012-01-03", "2012-12-31")
    for pol in (PA, PB):
        a = LK(syn_limits([base]), "HOSE", dates, policy=pol)[ASOF_COLS]
        b = LK(syn_limits([base, retro]), "HOSE", dates, policy=pol)[ASOF_COLS]
        assert_frame_equal(a, b)
    late = LK(syn_limits([base, retro]), "HOSE", dates[:1], asof="2015-06-01")
    assert late.state.iloc[0] == "CONFLICT" and np.isnan(late.limit_pct.iloc[0])


# ---------------------------------------------------------------- review blocker 1: verification vs as-of action

def _verif_table(confs):
    return syn_limits([{"venue": "HOSE", "limit_pct": "7", "effective_start": "2013-01-15", "public_date": "2013-01-10"}],
                      confs)


@pytest.mark.parametrize("policy", [PA, PB])
def test_later_verification_cannot_change_earlier_actionable_result(policy):
    """Only a 2021 verification of a 2013 rule is introduced, then extended: as-of actions before 2021 never change;
    only the retrospective archival fields do."""
    start = {"target_id": "SYN-0", "confirmed_through": "2013-01-15", "source_published": "2013-01-11"}
    v2021 = {"target_id": "SYN-0", "confirmed_through": "2021-07-05", "source_published": "2021-06-30"}
    v2021b = {**v2021, "confirmed_through": "2023-12-29", "source_published": "2023-12-29"}
    dates = pd.bdate_range("2013-01-14", "2021-06-29")
    base = LK(_verif_table([start]), "HOSE", dates, policy=policy)
    for confs in ([start, v2021], [start, v2021, v2021b], [v2021]):
        pert = LK(_verif_table(confs), "HOSE", dates, policy=policy)
        if confs[0] is start:
            assert_frame_equal(pert[ASOF_COLS], base[ASOF_COLS])
        assert (pert.retro_state[pert.date > "2013-01-15"] == "RETRO_CONFIRMED").all()       # archival view only
    assert (base.retro_state[base.date > "2013-01-15"] == "RETRO_UNCONFIRMED").all()


def test_reference_table_verification_perturbation():
    """Removing every confirmation published on or after 2016-01-01 (the 2016 and 2021 HOSE confirmations, the 2017
    UPCoM one) cannot change any actionable as-of result before 2016-01-01, under either policy."""
    raw, conf = raw_tables()
    keep = pd.to_datetime(conf.source_published) < "2016-01-01"
    cut = PL.validate_limit_regimes(raw, conf[keep])
    dates = pd.bdate_range("2009-10-28", "2015-12-31")
    for v in PL.VENUES:
        for pol in (PA, PB):
            assert_frame_equal(LK(L, v, dates, policy=pol)[ASOF_COLS], LK(cut, v, dates, policy=pol)[ASOF_COLS])
    a, b = LK(L, "HOSE", dates), LK(cut, "HOSE", dates)
    assert (a.retro_state != b.retro_state).any()                    # the archival view does change


def test_policy_b_uses_only_confirmations_published_by_asof():
    t = _verif_table([{"target_id": "SYN-0", "confirmed_through": "2016-09-12", "source_published": "2016-08-22"}])
    r = LK(t, "HOSE", D("2014-06-02", "2014-06-02", "2016-08-22"), policy=PB, asof=D("2014-06-02", "2016-08-22", "2016-08-22"))
    assert list(r.state) == ["UNCONFIRMED_AS_OF", "OK", "OK"]
    assert pd.isna(r.asof_confirmed_through.iloc[0]) and r.asof_confirmed_through.iloc[1] == pd.Timestamp("2016-09-12")


def test_confirmation_validation():
    with pytest.raises(PL.RegimeError, match="effective window"):
        _verif_table([{"target_id": "SYN-0", "confirmed_through": "2012-01-02", "source_published": "2012-01-02"}])
    with pytest.raises(PL.RegimeError, match="unknown target_id"):
        _verif_table([{"target_id": "SYN-9", "confirmed_through": "2014-01-02", "source_published": "2014-01-02"}])
    with pytest.raises(PL.RegimeError, match="required"):
        _verif_table([{"target_id": "SYN-0", "confirmed_through": "2014-01-02", "source_published": ""}])


# ---------------------------------------------------------------- conflicts, venues, special sessions, gaps

def test_conflicting_sources_are_conflict_not_resolved():
    t = syn_limits([{"venue": "HNX", "limit_pct": "7", "effective_start": "2010-01-04", "public_date": "2010-01-04"},
                    {"venue": "HNX", "limit_pct": "10", "effective_start": "2010-06-01", "public_date": "2010-05-20"}])
    r = LK(t, "HNX", D("2010-05-31", "2010-06-01"))
    assert list(r.state) == ["OK", "CONFLICT"] and np.isnan(r.limit_pct.iloc[1])
    assert set(PL.find_conflicts(t, min_evidence=EV).kind) == {"OVERLAP_CONFLICT"}
    t2 = syn_limits([{"venue": "HNX", "limit_pct": "7", "effective_start": "2010-01-04", "public_date": "2010-01-04"},
                     {"venue": "HNX", "limit_pct": "10", "effective_start": "2010-06-01", "evidence_status": "UNVERIFIED"}])
    r2 = LK(t2, "HNX", D("2010-06-01"))
    assert r2.state.iloc[0] == "OK" and r2.limit_pct.iloc[0] == 7         # below-minimum evidence cannot conflict


@pytest.mark.parametrize("venue", [None, "", "UNKNOWN", "hose", "HSX", "nonHOSE_unspecified", np.nan])
def test_unknown_venue_is_never_defaulted(venue):
    r = LK(L, [venue], D("2012-06-01"))
    assert r.state.iloc[0] == "UNKNOWN_VENUE" and np.isnan(r.limit_pct.iloc[0])
    tk = PL.lookup_ticks(T, [venue], D("2017-01-03"), [20000], min_evidence=EV, continuation_policy=PA)
    assert tk.state.iloc[0] == "UNKNOWN_VENUE"


@pytest.mark.parametrize("stype", ["first_trading_day", "resumption_after_suspension"])
def test_special_sessions_unknown_without_dated_evidence(stype):
    r = LK(L, ["HOSE", "HNX", "UPCOM"], D("2012-06-01", "2016-06-01", "2020-06-01"), min_evidence="UNVERIFIED",
           session_type=stype)
    assert (r.state == "UNKNOWN_NO_RULE").all() and r.limit_pct.isna().all()


def test_unknown_session_type():
    assert LK(L, "HOSE", D("2012-06-01"), session_type="periodic_auction").state.iloc[0] == "UNKNOWN_SESSION_TYPE"


def test_gap_between_regimes_is_unknown():
    t = syn_limits([{"venue": "HOSE", "limit_pct": "5", "effective_start": "2010-01-04", "effective_end": "2010-06-30",
                     "public_date": "2010-01-04", "end_known_date": "2010-06-20"},
                    {"venue": "HOSE", "limit_pct": "7", "effective_start": "2010-08-02", "public_date": "2010-06-20"}])
    r = LK(t, "HOSE", D("2010-06-30", "2010-07-15", "2010-08-02"))
    assert list(r.state) == ["OK", "UNKNOWN_NO_RULE", "OK"]


# ---------------------------------------------------------------- cross-venue maximum vs venue-specific limit

def test_plausible_max_separate_from_venue_limit():
    pm = PL.plausible_max_limit(L, D("2012-06-01", "2016-06-01"), min_evidence=EV, continuation_policy=PB,
                                venues=("HOSE", "HNX"))
    assert list(pm.state) == ["INCOMPLETE", "INCOMPLETE"] and pm.plausible_max_pct.isna().all()
    pm2 = PL.plausible_max_limit(L, D("2012-06-01"), min_evidence=EV, continuation_policy=PA, venues=("HOSE", "HNX"))
    assert pm2.state.iloc[0] == "OK" and pm2.plausible_max_pct.iloc[0] == 7.0
    allv = PL.plausible_max_limit(L, D("2012-06-01"), min_evidence=EV, continuation_policy=PA)
    assert allv.state.iloc[0] == "INCOMPLETE" and "UPCOM=UNKNOWN_EVIDENCE_BELOW_MIN" in allv.failing_venues.iloc[0]
    assert LK(L, "HOSE", D("2012-06-01")).limit_pct.iloc[0] == 5.0      # a venue limit is not the cross-venue max


# ---------------------------------------------------------------- ticks and band checks

@pytest.mark.parametrize("price,tick", [(9_999, 10), (10_000, 50), (49_999, 50), (50_000, 100), (120_000, 100)])
def test_hose_tick_brackets_from_2016(price, tick):
    r = PL.lookup_ticks(T, "HOSE", D("2016-09-12"), [price], min_evidence=EV, continuation_policy=PB)
    assert r.state.iloc[0] == "OK" and r.tick_vnd.iloc[0] == tick


def test_ticks_unknown_where_not_verified():
    r = PL.lookup_ticks(T, ["HOSE", "HOSE", "HNX"], D("2015-01-05", "2016-09-11", "2015-01-05"), [20000] * 3,
                        min_evidence="UNVERIFIED", continuation_policy=PA)
    assert (r.state == "UNKNOWN_NO_RULE").all()
    pre = PL.lookup_ticks(T, "HOSE", D("2016-09-12"), [20000], min_evidence=EV, continuation_policy=PA, asof="2016-08-24")
    assert pre.state.iloc[0] == "UNKNOWN_NO_RULE"                    # schedule published 2016-08-25: invisible


def test_price_band_formula():
    c, f = PL.price_band([10.0, 25.0, np.nan], [7.0, 10.0, 7.0])
    assert np.allclose(c[:2], [10.7, 27.5]) and np.allclose(f[:2], [9.3, 22.5]) and np.isnan(c[2])


def _venue(sym):
    """Fixed per-symbol venue (independent of which other symbols exist); some venues unknown."""
    k = int(sym[1:]) if sym[1:].isdigit() else -1
    return "HOSE" if k % 3 == 0 else "HNX" if k % 3 == 1 else None


def _rows(panel, session="regular"):
    """SYNTHETIC band-check input: venue per symbol (some unknown), reference = previous close, explicit session."""
    p = panel.copy()
    p["venue"] = p.symbol.map(_venue)
    p["ref_price"] = p.groupby("symbol").close.shift(1)
    p["session_type"] = session
    return p.dropna(subset=["ref_price"])[["symbol", "date", "venue", "session_type", "ref_price", "close"]] \
        .reset_index(drop=True)


@pytest.fixture(scope="module")
def panel():
    return SM.make_panel()


def BC(rows, ticks, policy=PA):
    return PL.band_check(rows, L, ticks, min_evidence=EV, continuation_policy=policy, price_unit_vnd=1000)


def test_band_check_fails_closed_without_verified_ticks(panel):
    rows = _rows(panel)
    bc = BC(rows, T)
    assert bc.beyond_band_asof.isna().all()                           # 2010-2014: tick schedule not established
    known = bc.limit_state == "OK"
    assert known.any() and bc.excess_over_band_frac[known].notna().all()
    assert (bc.limit_state[rows.venue.isna()] == "UNKNOWN_VENUE").all()


def test_band_check_with_synthetic_ticks(panel):
    rows = _rows(panel)
    bc = BC(rows, syn_ticks())
    ok = (bc.limit_state == "OK") & (bc.tick_state == "OK")
    assert ok.any() and bc.beyond_band_asof[ok].notna().all() and bc.beyond_band_asof[~ok].isna().all()
    exp = np.abs(bc.move_frac) > bc.limit_pct / 100 + bc.tolerance_frac
    assert (bc.beyond_band_asof[ok].astype(bool) == exp[ok]).all()
    hose = bc[(rows.venue == "HOSE") & ok]
    assert set(hose[hose.date < "2013-01-15"].limit_pct) == {5.0} and set(hose[hose.date >= "2013-01-15"].limit_pct) == {7.0}


# ---------------------------------------------------------------- review blocker 2: no silent 'regular' session

def test_band_check_requires_explicit_session_type(panel):
    rows = _rows(panel).drop(columns="session_type")
    with pytest.raises(ValueError, match="session_type"):
        BC(rows, syn_ticks())


@pytest.mark.parametrize("session", [None, np.nan, "", "unknown", "REGULAR", "auction", "first_trading_day",
                                     "resumption_after_suspension"])
def test_unknown_or_special_sessions_never_decide(panel, session):
    """Missing, unknown, unrecognised and (unverified) special session types cannot yield True/False, even with
    known ticks and venue."""
    rows = _rows(panel[panel.symbol.isin(["Q00", "Q01", "Q03"])], session)
    bc = BC(rows, syn_ticks())
    assert bc.beyond_band_asof.isna().all() and bc.limit_pct.isna().all()
    expect = {"first_trading_day": "UNKNOWN_NO_RULE", "resumption_after_suspension": "UNKNOWN_NO_RULE"}.get(
        session, "UNKNOWN_SESSION_TYPE")
    assert set(bc.limit_state) == {expect}


def test_mixed_sessions_decided_only_for_explicit_regular(panel):
    rows = _rows(panel[panel.symbol.isin(["Q00", "Q01", "Q03"])])
    rows.loc[rows.index % 4 == 1, "session_type"] = None
    rows.loc[rows.index % 4 == 2, "session_type"] = "first_trading_day"
    bc = BC(rows, syn_ticks())
    reg = (rows.session_type == "regular").to_numpy()
    assert bc.beyond_band_asof[~reg].isna().all() and bc.beyond_band_asof[reg].notna().all()


CUTOFFS = ["2010-03-31", "2012-12-31", "2013-01-14", "2013-01-15", "2013-01-16", "2014-06-30"]


@pytest.mark.parametrize("c", CUTOFFS)
def test_band_check_prefix_and_future_perturbation(panel, c):
    ticks = syn_ticks()
    up = lambda x: x[x.date <= pd.Timestamp(c)].reset_index(drop=True)  # noqa: E731
    for pol in (PA, PB):
        full = BC(_rows(panel), ticks, pol)
        assert_frame_equal(up(full), BC(_rows(panel[panel.date <= c]), ticks, pol))
        assert_frame_equal(up(BC(_rows(SM.perturb_after(panel, c)), ticks, pol)), up(full))


def _future_rows(c, raw, id_prefix):
    """SYNTHETIC rows all published AFTER cutoff c, with effective dates before, around and after c (successors of the
    reference rules, overlapping rules, ends with late end_known_date)."""
    pub = (pd.Timestamp(c) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    eff = [pd.Timestamp("2008-01-02"), pd.Timestamp(c) - pd.Timedelta(days=30), pd.Timestamp(c) + pd.Timedelta(days=10)]
    rows = []
    for v in PL.VENUES:
        for k, e in enumerate(eff):
            rows.append({**raw.iloc[0].to_dict(), raw.columns[0]: f"{id_prefix}-{v}-{k}", "venue": v,
                         "effective_start": e.strftime("%Y-%m-%d"), "effective_end": "", "public_date": pub,
                         "public_date_basis": "synthetic", "end_known_date": "", "end_known_basis": "",
                         "evidence_status": "SECONDARY_CONTEMPORANEOUS", "reviewer_notes": "SYNTHETIC future-published row"})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("c", CUTOFFS)
def test_regime_table_future_perturbation(c):
    """Rule rows published after the cutoff (any effective dates, including future successors) cannot change any
    actionable as-of column for dates <= cutoff, under either policy."""
    raw, conf = raw_tables()
    extra = _future_rows(c, raw, "SYN-FUT")
    extra["limit_pct"] = ["3", "4", "9"] * len(PL.VENUES)
    pert = PL.validate_limit_regimes(pd.concat([raw, extra], ignore_index=True), conf)
    dates = pd.bdate_range("2009-10-28", c)
    for v in PL.VENUES:
        for pol in (PA, PB):
            assert_frame_equal(LK(L, v, dates, policy=pol)[ASOF_COLS], LK(pert, v, dates, policy=pol)[ASOF_COLS])


@pytest.mark.parametrize("c", CUTOFFS + ["2016-09-30", "2018-06-29"])
def test_tick_table_future_perturbation(c):
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)  # noqa: E731
    raw, conf = rd(M.TICKS_CSV), rd(M.CONFIRMATIONS_CSV)
    extra = _future_rows(c, raw, "SYN-FUT-T")
    extra["price_from_vnd"], extra["price_to_vnd"], extra["tick_vnd"] = "0", "", ["7", "25", "250"] * len(PL.VENUES)
    pert = PL.validate_tick_regimes(pd.concat([raw, extra], ignore_index=True), conf)
    dates = pd.bdate_range("2009-10-28", c)
    cols = ["date", "asof", "venue", "price_vnd", "state", "tick_vnd", "tick_vnd_candidate", "tick_id", "evidence_status"]
    for v in PL.VENUES:
        for price in (9_000, 20_000, 60_000):
            for pol in (PA, PB):
                a = PL.lookup_ticks(T, v, dates, [price] * len(dates), min_evidence=EV, continuation_policy=pol)[cols]
                b = PL.lookup_ticks(pert, v, dates, [price] * len(dates), min_evidence=EV, continuation_policy=pol)[cols]
                assert_frame_equal(a, b)


# ---------------------------------------------------------------- review blocker 3: future unpublished successors

OLD = {"regime_id": "SYN-OLD", "venue": "HOSE", "limit_pct": "5", "effective_start": "2010-01-04",
       "effective_end": "2010-06-30", "public_date": "2010-01-04"}
NEW_FUTURE = {"regime_id": "SYN-NEW", "venue": "HOSE", "limit_pct": "7", "effective_start": "2010-08-02",
              "public_date": "2010-08-02"}


@pytest.mark.parametrize("policy", [PA, PB])
@pytest.mark.parametrize("end_known,expect", [("", "OK"), ("2010-06-20", "UNKNOWN_NO_RULE"),
                                              ("2010-07-20", "OK")])
def test_gpt6_counterexample_future_successor_limits(policy, end_known, expect):
    """GPT-6 counterexample: TABLE A = old rule only; TABLE B = A + a successor published 2010-08-02. Evaluated on
    2010-07-15, A and B must give identical actionable results."""
    old = {**OLD, "end_known_date": end_known}
    confs = [{"target_id": "SYN-OLD", "confirmed_through": "2010-06-30", "source_published": "2010-01-04"}]
    a = LK(syn_limits([old], confs), "HOSE", D("2010-07-15"), policy=policy)
    b = LK(syn_limits([old, NEW_FUTURE], confs), "HOSE", D("2010-07-15"), policy=policy)
    assert_frame_equal(a[ASOF_COLS], b[ASOF_COLS])
    if policy == PA:
        assert a.state.iloc[0] == expect and (a.limit_pct.iloc[0] == 5 if expect == "OK" else np.isnan(a.limit_pct.iloc[0]))
    assert a.retro_state.iloc[0] == "RETRO_UNKNOWN_NO_RULE"          # archival view: the old rule had ended
    late = LK(syn_limits([old, NEW_FUTURE], confs), "HOSE", D("2010-08-02"), policy=PA)
    assert late.limit_pct.iloc[0] == 7 or late.state.iloc[0] == "CONFLICT"


@pytest.mark.parametrize("policy", [PA, PB])
@pytest.mark.parametrize("end_known,expect", [("", "OK"), ("2010-06-20", "UNKNOWN_NO_RULE"),
                                              ("2010-07-20", "OK")])
def test_gpt6_counterexample_future_successor_ticks(policy, end_known, expect):
    old = {"tick_id": "SYN-T-OLD", "venue": "HOSE", "tick_vnd": "100", "effective_start": "2010-01-04",
           "effective_end": "2010-06-30", "public_date": "2010-01-04", "end_known_date": end_known}
    new = {"tick_id": "SYN-T-NEW", "venue": "HOSE", "tick_vnd": "10", "effective_start": "2010-08-02",
           "public_date": "2010-08-02"}
    kw = dict(min_evidence=EV, continuation_policy=policy)
    a = PL.lookup_ticks(syn_tick_rows([old]), "HOSE", D("2010-07-15"), [20_000], **kw)
    b = PL.lookup_ticks(syn_tick_rows([old, new]), "HOSE", D("2010-07-15"), [20_000], **kw)
    cols = ["date", "asof", "venue", "price_vnd", "state", "tick_vnd", "tick_vnd_candidate", "tick_id", "evidence_status"]
    assert_frame_equal(a[cols], b[cols])
    if policy == PA:
        assert a.state.iloc[0] == expect


# ---------------------------------------------------------------- review round 3: same-row expiry metadata

ASOF_ONLY = lambda df: df[[c for c in df.columns if not c.startswith("retro_")]]  # noqa: E731  full actionable frame
SAME = {"venue": "HOSE", "effective_start": "2010-01-04", "public_date": "2010-01-04"}
DAYS = pd.bdate_range("2010-01-04", "2010-12-31")
SAME_CONFS = [{"target_id": "SYN-SAME", "confirmed_through": "2010-03-31", "source_published": "2010-01-04"},
              {"target_id": "SYN-SAME", "confirmed_through": "2010-06-30", "source_published": "2010-05-03"}]
EXPIRY_VARIANTS = {"open_ended": {"effective_end": "", "end_known_date": ""},
                   "end_unknown_publication": {"effective_end": "2010-06-30", "end_known_date": ""},
                   "end_known_after_window": {"effective_end": "2010-06-30", "end_known_date": "2011-03-01"}}


def _same_lim(variant):
    return syn_limits([{**SAME, "regime_id": "SYN-SAME", "limit_pct": "5", **EXPIRY_VARIANTS[variant]}], SAME_CONFS)


def _same_tick(variant):
    return syn_tick_rows([{**SAME, "tick_id": "SYN-SAME", "tick_vnd": "100", **EXPIRY_VARIANTS[variant]}], SAME_CONFS)


def _lt(table, dates, policy, asof=None, **kw):
    return PL.lookup_ticks(table, "HOSE", dates, [20_000] * len(dates), min_evidence=EV, continuation_policy=policy,
                           asof=asof, **kw)


@pytest.mark.parametrize("policy", [PA, PB])
@pytest.mark.parametrize("variant", ["end_unknown_publication", "end_known_after_window"])
def test_gpt6_same_row_expiry_insertion_removal_limits(policy, variant):
    """GPT-6 round-3 counterexample. TABLE A: open-ended rule. TABLE B: the SAME row with a retrospectively recorded
    effective_end (end_known_date blank, or later than every asof queried). Every actionable as-of column (all non-retro
    columns, incl. asof_confirmed_through) must be identical for every session and asof in 2010; only retro_* may
    differ. Inserting and removing the end are the same pair read in both directions."""
    a, b = _same_lim("open_ended"), _same_lim(variant)
    for asof in (None, "2010-12-31", "2010-07-15"):
        dates = DAYS if asof != "2010-07-15" else DAYS[DAYS <= "2010-07-15"]
        ra, rb = LK(a, "HOSE", dates, policy=policy, asof=asof), LK(b, "HOSE", dates, policy=policy, asof=asof)
        assert_frame_equal(ASOF_ONLY(ra), ASOF_ONLY(rb))                 # insertion A->B and removal B->A
        after = (dates > "2010-06-30")
        assert (rb.retro_state[after] == "RETRO_UNKNOWN_NO_RULE").all()  # archival view honours the end
        assert (ra.retro_state[after] != "RETRO_UNKNOWN_NO_RULE").all()
    r = LK(b, "HOSE", D("2010-07-15"), policy=policy)
    assert r.state.iloc[0] == ("OK" if policy == PA else "UNCONFIRMED_AS_OF")
    if policy == PA:
        assert r.limit_pct.iloc[0] == 5


@pytest.mark.parametrize("policy", [PA, PB])
@pytest.mark.parametrize("variant", ["end_unknown_publication", "end_known_after_window"])
def test_gpt6_same_row_expiry_insertion_removal_ticks(policy, variant):
    a, b = _same_tick("open_ended"), _same_tick(variant)
    for asof in (None, "2010-12-31"):
        ra, rb = _lt(a, DAYS, policy, asof), _lt(b, DAYS, policy, asof)
        assert_frame_equal(ASOF_ONLY(ra), ASOF_ONLY(rb))
        assert (rb.retro_state[DAYS > "2010-06-30"] == "RETRO_UNKNOWN_NO_RULE").all()
    assert _lt(b, D("2010-07-15"), policy).state.iloc[0] == ("OK" if policy == PA else "UNCONFIRMED_AS_OF")


@pytest.mark.parametrize("policy", [PA, PB])
@pytest.mark.parametrize("c", ["2010-08-31", "2011-02-28"])
def test_future_known_expiration_full_frame_invariant(policy, c):
    """end_known_date > cutoff: for every session and asof <= cutoff, the FULL actionable frame equals the open-ended
    table, for limits and ticks, and also with allow_public_at_effective=True (a known end_known_date takes precedence
    over the E2 assumption). From end_known_date on, the end is honoured."""
    a_l, b_l = _same_lim("open_ended"), _same_lim("end_known_after_window")
    a_t, b_t = _same_tick("open_ended"), _same_tick("end_known_after_window")
    dates = DAYS[DAYS <= c]
    for kw in ({}, {"allow_public_at_effective": True}):
        assert_frame_equal(ASOF_ONLY(LK(a_l, "HOSE", dates, policy=policy, **kw)),
                           ASOF_ONLY(LK(b_l, "HOSE", dates, policy=policy, **kw)))
        assert_frame_equal(ASOF_ONLY(LK(a_l, "HOSE", dates, policy=policy, asof=c, **kw)),
                           ASOF_ONLY(LK(b_l, "HOSE", dates, policy=policy, asof=c, **kw)))
        assert_frame_equal(ASOF_ONLY(_lt(a_t, dates, policy, None, **kw)), ASOF_ONLY(_lt(b_t, dates, policy, None, **kw)))
        assert_frame_equal(ASOF_ONLY(_lt(a_t, dates, policy, c, **kw)), ASOF_ONLY(_lt(b_t, dates, policy, c, **kw)))
    known = LK(b_l, "HOSE", D("2010-07-15", "2010-07-15"), policy=policy, asof=D("2011-02-28", "2011-03-01"))
    assert list(known.state)[1] == "UNKNOWN_NO_RULE"                       # end public on 2011-03-01: honoured
    assert _lt(b_t, D("2010-07-15"), policy, "2011-03-01").state.iloc[0] == "UNKNOWN_NO_RULE"


def test_e2_assumption_is_the_only_documented_exception():
    """With the explicit (open, E2) assumption allow_public_at_effective=True, an end of unknown publication counts as
    public from the session after effective_end, so A and B differ after the end by assumption, not silently."""
    a, b = _same_lim("open_ended"), _same_lim("end_unknown_publication")
    ra = LK(a, "HOSE", D("2010-06-30", "2010-07-01"), allow_public_at_effective=True)
    rb = LK(b, "HOSE", D("2010-06-30", "2010-07-01"), allow_public_at_effective=True)
    assert list(ra.state) == ["OK", "OK"] and list(rb.state) == ["OK", "UNKNOWN_NO_RULE"]
    tb = _lt(_same_tick("end_unknown_publication"), D("2010-07-01"), PA, None, allow_public_at_effective=True)
    assert tb.state.iloc[0] == "UNKNOWN_NO_RULE"


@pytest.mark.parametrize("policy", [PA, PB])
def test_unknown_publication_end_with_visible_successor_is_conflict(policy):
    """The old rule continues past an end of unknown publication; once a successor with a different value is public,
    both are eligible -> CONFLICT (never silently the new value, never silently the old one)."""
    old = {**OLD, "end_known_date": ""}
    new = {**NEW_FUTURE, "effective_start": "2010-07-01", "public_date": "2010-06-25"}
    confs = [{"target_id": "SYN-OLD", "confirmed_through": "2010-06-30", "source_published": "2010-01-04"}]
    r = LK(syn_limits([old, new], confs), "HOSE", D("2010-06-30", "2010-07-01", "2010-09-01"), policy=policy)
    assert list(r.state) == ["OK", "CONFLICT", "CONFLICT"] and list(r.retro_limit_pct) == [5, 7, 7]
    told = {"tick_id": "SYN-T-OLD", "venue": "HOSE", "tick_vnd": "100", "effective_start": "2010-01-04",
            "effective_end": "2010-06-30", "public_date": "2010-01-04"}
    tnew = {"tick_id": "SYN-T-NEW", "venue": "HOSE", "tick_vnd": "10", "effective_start": "2010-07-01",
            "public_date": "2010-06-25"}
    tc = [{"target_id": "SYN-T-OLD", "confirmed_through": "2010-06-30", "source_published": "2010-01-04"}]
    rt = _lt(syn_tick_rows([told, tnew], tc), D("2010-06-30", "2010-07-01"), policy)
    assert list(rt.state) == ["OK", "CONFLICT"]


def test_randomised_future_metadata_invariance():
    """Random SYNTHETIC tables: adding or removing any rows published after the cutoff never changes an actionable
    as-of column for dates <= cutoff (limits and ticks, both policies)."""
    rng = np.random.default_rng(11)
    cut = pd.Timestamp("2012-06-29")
    days = pd.bdate_range("2009-01-02", "2015-12-31")

    def rand_rows(n, after_cut):
        out = []
        for i in range(n):
            st = days[rng.integers(0, len(days) - 200)]
            en = st + pd.Timedelta(days=int(rng.integers(30, 900))) if rng.random() < 0.6 else None
            pub = (cut + pd.Timedelta(days=int(rng.integers(1, 900)))) if after_cut else \
                min(st, cut) - pd.Timedelta(days=int(rng.integers(0, 60)))
            ek = (pub + pd.Timedelta(days=int(rng.integers(0, 400)))) if (en is not None and rng.random() < 0.7) else None
            if not after_cut and ek is not None and rng.random() < 0.5:
                ek = min(ek, cut)
            out.append({"venue": rng.choice(["HOSE", "HNX"]), "effective_start": st.strftime("%Y-%m-%d"),
                        "effective_end": en.strftime("%Y-%m-%d") if en is not None else "",
                        "public_date": pub.strftime("%Y-%m-%d"),
                        "end_known_date": ek.strftime("%Y-%m-%d") if ek is not None else "",
                        "_v": str(int(rng.choice([5, 7, 10])))})
        return out
    dates = pd.bdate_range("2010-01-04", cut)
    for trial in range(6):
        base, fut = rand_rows(4, False), rand_rows(5, True)
        lim = lambda rows: syn_limits([{**{k: v for k, v in r.items() if k != "_v"}, "regime_id": f"R{i}", "limit_pct": r["_v"]}  # noqa: E731
                                       for i, r in enumerate(rows)])
        tik = lambda rows: syn_tick_rows([{**{k: v for k, v in r.items() if k != "_v"}, "tick_id": f"T{i}", "tick_vnd": r["_v"]}  # noqa: E731
                                          for i, r in enumerate(rows)])
        for v in ("HOSE", "HNX"):
            for pol in (PA, PB):
                assert_frame_equal(LK(lim(base), v, dates, policy=pol)[ASOF_COLS],
                                   LK(lim(base + fut), v, dates, policy=pol)[ASOF_COLS])
                cols = ["date", "state", "tick_vnd", "tick_vnd_candidate", "tick_id"]
                kw = dict(min_evidence=EV, continuation_policy=pol)
                assert_frame_equal(PL.lookup_ticks(tik(base), v, dates, [20_000] * len(dates), **kw)[cols],
                                   PL.lookup_ticks(tik(base + fut), v, dates, [20_000] * len(dates), **kw)[cols])


def test_unknown_public_date_rows_never_override_or_conflict():
    """A row whose public date is not established never ends another rule, never creates a CONFLICT (without the
    explicit assumption) and never replaces an OK value."""
    old = {**OLD, "effective_end": "", "end_known_date": ""}
    undated_pub = {"regime_id": "SYN-UNK", "venue": "HOSE", "limit_pct": "7", "effective_start": "2010-03-01"}
    a = LK(syn_limits([old]), "HOSE", D("2010-04-01"))
    b = LK(syn_limits([old, undated_pub]), "HOSE", D("2010-04-01"))
    assert_frame_equal(a[ASOF_COLS], b[ASOF_COLS]) and a.limit_pct.iloc[0] == 5
    c = LK(syn_limits([old, undated_pub]), "HOSE", D("2010-04-01"), allow_public_at_effective=True)
    assert c.state.iloc[0] == "CONFLICT"                              # explicit assumption: both public, values differ


def test_end_known_validation():
    with pytest.raises(PL.RegimeError, match="end_known_date"):
        syn_limits([{**OLD, "effective_end": "", "end_known_date": "2010-06-20"}])


# ---------------------------------------------------------------- no leakage from legacy band discovery

NEW = ["hoseqa/pit_price_limits.py"]
FORBIDDEN_CALLS = {"open", "read_csv", "read_pickle", "read_parquet", "read_sql", "read_json", "read_excel", "connect",
                   "to_csv", "to_pickle", "to_parquet"}


@pytest.mark.parametrize("path", NEW)
def test_pit_module_static_no_legacy_or_io(path):
    src = (ROOT / path).read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            assert name not in FORBIDDEN_CALLS, name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(n and ("bands" in n or "pipeline" in n or "hosefeat" in n or "retro_band" in n
                                  or n.startswith(("hosemeta", "hoseevents"))) for n in names), names
    for token in ("2013-01-16", "BAND_SWITCH", "hose_band_changepoint", "discover_bands", "adjusted_close"):
        assert token not in src


def _limit_frame():
    """SYNTHETIC QA-style frame with daily limit pile-ups: +/-5% until 2013-01-14, +/-7% from 2013-01-15, and a calm
    first session of the new regime. Illustration only, not evidence."""
    rng = np.random.default_rng(3)
    rows = []
    for d in pd.bdate_range("2010-01-04", "2015-12-31"):
        edge = 5.0 if d < pd.Timestamp("2013-01-15") else 7.0
        x = np.clip(rng.normal(0, 3.0, 80), -edge, edge)
        if d == pd.Timestamp("2013-01-15"):
            x = np.clip(x, -4.0, 4.0)
        rows.append(pd.DataFrame({"date": d, "ct_pct": np.round(x, 2)}))
    f = pd.concat(rows, ignore_index=True)
    f["first_record"], f["eff_gap"] = False, 0
    return f


def test_retrospective_diagnostic_is_labelled_and_cannot_feed_lookups():
    f = _limit_frame()
    diag = RD.legacy_band_diagnostic(f, 0.05, 5.0, 10, 3)
    assert diag["status"] == "retrospective_descriptive" and (diag["bands"].status == "retrospective_descriptive").all()
    cmp_ = RD.compare_changepoint_to_regimes(diag["changepoint"], L, f.date, "HOSE")
    row = cmp_[cmp_.regime_id == "HOSE-EQ-REG-2013-01-15"].iloc[0]
    # descriptive only: the gap is reported, not asserted (the synthetic calm first session did NOT shift the fit)
    assert row.status == "retrospective_descriptive" and isinstance(int(row.sessions_fit_minus_regulatory), int)
    with pytest.raises(TypeError):
        PL.lookup_limits(diag["bands"], "HOSE", D("2013-01-15"), min_evidence=EV, continuation_policy=PA)


# ---------------------------------------------------------------- legacy preservation

LEGACY_SHA256 = {
    "hoseqa/bands.py": "d547691b0f15846835f9b9bb4188194ac07f0f48c5c961f56e2587ad815ddcae",
    "hoseqa/pipeline.py": "650fd6f50e57c3b242962714f84a07dadc1b1dfc1bf893f1290cad210577d15b",
    "hosefeat/state.py": "6b0b5972030db8472b125e5b1ffa0dcf576a35bb8951e97485651977797731cf",
    "scripts/phase3a1_build.py": "b27e22d561f860f837c43cbfa65c2473f9f2c332905e351e3faf06046c301440",
    "scripts/phase3a_build.py": "679ef75281504a5f62625ce6c75c01d093a1ec16ae85f4ebfd2236c8936e1d4e",
    "hoseqa/pit_calendar.py": "28b3064987b546c2e7975265cf97d3595d080e710b115f76bda2bf7abb6ace93",
    "hoseqa/pit_calibration.py": "07929a87bc8149e26082c38b99e590a13b5b120ad67acb4a1afcb4d9054975b2",
    "hoseqa/pit_multiple_testing.py": "98bebd009e4a97d376efe17d96125953044bc91452360fb2b071a45c2d3fdb6e",
}


@pytest.mark.parametrize("path", sorted(LEGACY_SHA256))
def test_existing_sources_unchanged(path):
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == LEGACY_SHA256[path]
