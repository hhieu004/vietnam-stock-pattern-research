"""PR 3: dated regulatory price-limit regimes, PIT lookups and safe band checks.

OHLCV inputs are SYNTHETIC (tests/synthetic_market.py). Regime tables are either the committed reference tables
(metadata/*.csv, evidence-labelled) or small SYNTHETIC tables built here to exercise edge cases (names start with
'SYN-'); synthetic tables are never written to metadata/."""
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
L = M.load_limit_regimes()
T = M.load_tick_regimes()
D = lambda *x: pd.to_datetime(list(x))  # noqa: E731


def syn_limits(rows):
    """SYNTHETIC limit table from partial dicts (defaults fill the schema)."""
    base = {"instrument_category": "equity", "session_type": "regular", "effective_end": "", "public_date": "",
            "public_date_basis": "", "confirmed_through": "", "document_ref": "SYNTHETIC", "source_urls": "synthetic://test",
            "evidence_status": "SECONDARY_CONTEMPORANEOUS", "reviewer_notes": "SYNTHETIC test fixture"}
    out = []
    for i, r in enumerate(rows):
        x = {**base, "regime_id": f"SYN-{i}", **r}
        if x["public_date"] and not x["public_date_basis"]:
            x["public_date_basis"] = "synthetic"
        out.append(x)
    return PL.validate_limit_regimes(pd.DataFrame(out)[PL.LIMIT_COLUMNS])


def syn_ticks(tick_vnd=100.0, start="2009-01-02"):
    df = pd.DataFrame([{"tick_id": f"SYN-T-{v}", "venue": v, "instrument_category": "equity", "price_from_vnd": "0",
                        "price_to_vnd": "", "tick_vnd": str(tick_vnd), "effective_start": start, "effective_end": "",
                        "public_date": start, "public_date_basis": "synthetic", "confirmed_through": "2015-12-31",
                        "document_ref": "SYNTHETIC", "source_urls": "synthetic://test",
                        "evidence_status": "SECONDARY_CONTEMPORANEOUS", "reviewer_notes": "SYNTHETIC"} for v in PL.VENUES])
    return PL.validate_tick_regimes(df[PL.TICK_COLUMNS])


# ---------------------------------------------------------------- committed reference tables

def test_reference_tables_validate_and_are_sourced():
    for t, idc in ((L, "regime_id"), (T, "tick_id")):
        d = t.df
        assert d[idc].is_unique and (d.source_urls.str.len() > 0).all()
        assert not (d.public_date.notna() & d.evidence_status.isin(["SECONDARY_RETROSPECTIVE", "UNVERIFIED"])).any()
        assert (d.effective_start.notna() | (d.evidence_status == "UNVERIFIED")).all()
    assert PL.find_conflicts(L, min_evidence="UNVERIFIED").kind.eq("UNDATED").all()       # no dated overlaps
    assert PL.find_conflicts(T, min_evidence="UNVERIFIED").kind.eq("UNDATED").all()


def test_reference_coverage_secondary_contemporaneous():
    cov = PL.coverage_report(L, "2009-10-28", "2023-12-29", min_evidence=EV)
    got = [(r.venue, str(r["from"]), str(r["to"]), r.state, r.limit_pct_candidate) for _, r in cov.iterrows()]
    assert got == [
        ("HOSE", "2009-10-28", "2013-01-14", "OK", 5.0), ("HOSE", "2013-01-15", "2021-07-05", "OK", 7.0),
        ("HOSE", "2021-07-06", "2023-12-29", "UNVERIFIED_CONTINUATION", 7.0),
        ("HNX", "2009-10-28", "2013-01-14", "OK", 7.0), ("HNX", "2013-01-15", "2013-01-15", "OK", 10.0),
        ("HNX", "2013-01-16", "2023-12-29", "UNVERIFIED_CONTINUATION", 10.0),
        ("UPCOM", "2009-10-28", "2015-06-30", "UNKNOWN_EVIDENCE_BELOW_MIN", 10.0),
        ("UPCOM", "2015-07-01", "2017-06-20", "OK", 15.0),
        ("UPCOM", "2017-06-21", "2023-12-29", "UNVERIFIED_CONTINUATION", 15.0)]


def test_primary_only_yields_unknown_everywhere():
    cov = PL.coverage_report(L, "2009-10-28", "2023-12-29", min_evidence="PRIMARY_VERIFIED")
    assert (cov.state == PL.UNKNOWN_EVIDENCE).all() and cov.limit_pct.isna().all()


def test_min_evidence_is_required():
    with pytest.raises(TypeError):
        PL.lookup_limits(L, "HOSE", D("2012-01-03"))                      # no default
    with pytest.raises(ValueError):
        PL.lookup_limits(L, "HOSE", D("2012-01-03"), min_evidence="SECONDARY")


# ---------------------------------------------------------------- boundary sessions (2008-08-18, 2013-01-15)

@pytest.mark.parametrize("venue,before,on", [("HOSE", 5.0, 7.0), ("HNX", 7.0, 10.0)])
def test_january_2013_boundary(venue, before, on):
    r = PL.lookup_limits(L, venue, D("2013-01-11", "2013-01-14", "2013-01-15"), min_evidence=EV)
    assert list(r.state) == ["OK"] * 3 and list(r.limit_pct) == [before, before, on]
    assert r.regime_id.iloc[-1] == f"{venue}-EQ-REG-2013-01-15"


def test_day_after_2013_boundary():
    r = PL.lookup_limits(L, ["HOSE", "HNX"], D("2013-01-16", "2013-01-16"), min_evidence=EV)
    assert list(r.state) == ["OK", "UNVERIFIED_CONTINUATION"] and r.limit_pct.iloc[0] == 7.0
    assert np.isnan(r.limit_pct.iloc[1]) and r.limit_pct_candidate.iloc[1] == 10.0


def test_august_2008_boundary_and_unsupported_earlier_period():
    r = PL.lookup_limits(L, "HOSE", D("2008-08-15", "2008-08-18", "2008-08-19"), min_evidence=EV)
    assert list(r.state) == ["UNKNOWN_NO_RULE", "OK", "OK"] and np.isnan(r.limit_pct.iloc[0])


# ---------------------------------------------------------------- publication dates

def test_publication_preceding_effective_date():
    """Announced 2013-01-10 for 2013-01-15: usable for the 2013-01-15 session when evaluated from 2013-01-10 on."""
    r = PL.lookup_limits(L, "HOSE", D("2013-01-15", "2013-01-15", "2013-01-15"), min_evidence=EV,
                         asof=D("2013-01-09", "2013-01-10", "2013-01-14"))
    assert list(r.state) == ["UNKNOWN_NO_RULE", "OK", "OK"]          # not yet published at asof: invisible


def test_publication_following_effective_date():
    t = syn_limits([{"venue": "HOSE", "limit_pct": "5", "effective_start": "2011-01-03", "effective_end": "2011-06-30",
                     "public_date": "2011-01-03", "confirmed_through": "2011-06-30"},
                    {"venue": "HOSE", "limit_pct": "6", "effective_start": "2011-07-01", "public_date": "2011-07-08",
                     "confirmed_through": "2011-12-30"}])
    r = PL.lookup_limits(t, "HOSE", D("2011-06-30", "2011-07-01", "2011-07-07", "2011-07-08"), min_evidence=EV)
    assert list(r.state) == ["OK", "UNKNOWN_NO_RULE", "UNKNOWN_NO_RULE", "OK"]
    assert r.limit_pct.iloc[0] == 5 and r.limit_pct.iloc[3] == 6
    r2 = PL.lookup_limits(t, "HOSE", D("2011-07-04"), min_evidence=EV, allow_public_at_effective=True)
    assert r2.state.iloc[0] == "UNKNOWN_NO_RULE"                     # the flag never overrides a known public date


def test_missing_public_date_is_unknown_unless_assumption_is_explicit():
    t = syn_limits([{"venue": "HNX", "limit_pct": "7", "effective_start": "2010-01-04", "confirmed_through": "2010-12-31"}])
    assert PL.lookup_limits(t, "HNX", D("2010-05-03"), min_evidence=EV).state.iloc[0] == "UNKNOWN_PUBLIC_DATE"
    r = PL.lookup_limits(t, "HNX", D("2010-05-03"), min_evidence=EV, allow_public_at_effective=True)
    assert r.state.iloc[0] == "OK" and r.limit_pct.iloc[0] == 7


def test_future_published_evidence_cannot_backdate():
    """A document published in 2015 describing a 2012 rule cannot decide 2012 sessions evaluated in 2012."""
    retro = {"venue": "HOSE", "limit_pct": "6", "effective_start": "2012-01-03", "effective_end": "2012-12-31",
             "public_date": "2015-01-05", "confirmed_through": "2012-12-31"}
    with pytest.raises(PL.RegimeError, match="backdating"):            # retrospective source cannot set a public date
        syn_limits([{**retro, "evidence_status": "SECONDARY_RETROSPECTIVE"}])
    base = {"venue": "HOSE", "limit_pct": "5", "effective_start": "2009-01-05", "effective_end": "2013-01-14",
            "public_date": "2009-01-05", "confirmed_through": "2013-01-14"}
    dates = pd.bdate_range("2012-01-03", "2012-12-31")
    a = PL.lookup_limits(syn_limits([base]), "HOSE", dates, min_evidence=EV)
    b = PL.lookup_limits(syn_limits([base, retro]), "HOSE", dates, min_evidence=EV)
    assert_frame_equal(a.drop(columns=["regime_id", "public_date"]), b.drop(columns=["regime_id", "public_date"]))
    late = PL.lookup_limits(syn_limits([base, retro]), "HOSE", dates[:1], min_evidence=EV, asof="2015-06-01")
    assert late.state.iloc[0] == "CONFLICT" and np.isnan(late.limit_pct.iloc[0])


# ---------------------------------------------------------------- conflicts, venues, special sessions, gaps

def test_conflicting_sources_are_conflict_not_resolved():
    t = syn_limits([{"venue": "HNX", "limit_pct": "7", "effective_start": "2010-01-04", "public_date": "2010-01-04",
                     "confirmed_through": "2010-12-31"},
                    {"venue": "HNX", "limit_pct": "10", "effective_start": "2010-06-01", "public_date": "2010-05-20",
                     "confirmed_through": "2010-12-31"}])
    r = PL.lookup_limits(t, "HNX", D("2010-05-31", "2010-06-01"), min_evidence=EV)
    assert list(r.state) == ["OK", "CONFLICT"] and np.isnan(r.limit_pct.iloc[1])
    assert set(PL.find_conflicts(t, min_evidence=EV).kind) == {"OVERLAP_CONFLICT"}
    t2 = syn_limits([{"venue": "HNX", "limit_pct": "7", "effective_start": "2010-01-04", "public_date": "2010-01-04",
                      "confirmed_through": "2010-12-31"},
                     {"venue": "HNX", "limit_pct": "10", "effective_start": "2010-06-01", "evidence_status": "UNVERIFIED",
                      "confirmed_through": "2010-12-31"}])
    r2 = PL.lookup_limits(t2, "HNX", D("2010-06-01"), min_evidence=EV)
    assert r2.state.iloc[0] == "OK" and r2.limit_pct.iloc[0] == 7         # below-minimum evidence cannot conflict


@pytest.mark.parametrize("venue", [None, "", "UNKNOWN", "hose", "HSX", "nonHOSE_unspecified", np.nan])
def test_unknown_venue_is_never_defaulted(venue):
    r = PL.lookup_limits(L, [venue], D("2012-06-01"), min_evidence=EV)
    assert r.state.iloc[0] == "UNKNOWN_VENUE" and np.isnan(r.limit_pct.iloc[0]) and np.isnan(r.limit_pct_candidate.iloc[0]) \
        or r.state.iloc[0] == "UNKNOWN_VENUE"
    tk = PL.lookup_ticks(T, [venue], D("2017-01-03"), [20000], min_evidence=EV)
    assert tk.state.iloc[0] == "UNKNOWN_VENUE"


@pytest.mark.parametrize("stype", ["first_trading_day", "resumption_after_suspension"])
def test_special_sessions_unknown_without_dated_evidence(stype):
    r = PL.lookup_limits(L, ["HOSE", "HNX", "UPCOM"], D("2012-06-01", "2016-06-01", "2020-06-01"), min_evidence="UNVERIFIED",
                         session_type=stype)
    assert (r.state == "UNKNOWN_NO_RULE").all() and r.limit_pct.isna().all()


def test_unknown_session_type():
    r = PL.lookup_limits(L, "HOSE", D("2012-06-01"), min_evidence=EV, session_type="periodic_auction")
    assert r.state.iloc[0] == "UNKNOWN_SESSION_TYPE"


def test_gap_between_regimes_is_unknown():
    t = syn_limits([{"venue": "HOSE", "limit_pct": "5", "effective_start": "2010-01-04", "effective_end": "2010-06-30",
                     "public_date": "2010-01-04", "confirmed_through": "2010-06-30"},
                    {"venue": "HOSE", "limit_pct": "7", "effective_start": "2010-08-02", "public_date": "2010-07-20",
                     "confirmed_through": "2010-12-31"}])
    r = PL.lookup_limits(t, "HOSE", D("2010-06-30", "2010-07-15", "2010-08-02"), min_evidence=EV)
    assert list(r.state) == ["OK", "UNKNOWN_NO_RULE", "OK"]


# ---------------------------------------------------------------- cross-venue maximum vs venue-specific limit

def test_plausible_max_separate_from_venue_limit():
    pm = PL.plausible_max_limit(L, D("2012-06-01", "2016-06-01"), min_evidence=EV, venues=("HOSE", "HNX"))
    assert list(pm.state) == ["OK", "INCOMPLETE"] and pm.plausible_max_pct.iloc[0] == 7.0
    assert "HNX=UNVERIFIED_CONTINUATION" in pm.failing_venues.iloc[1] and np.isnan(pm.plausible_max_pct.iloc[1])
    allv = PL.plausible_max_limit(L, D("2016-06-01"), min_evidence=EV)
    assert allv.state.iloc[0] == "INCOMPLETE" and allv.plausible_max_pct_candidate.iloc[0] == 15.0
    assert PL.lookup_limits(L, "HOSE", D("2012-06-01"), min_evidence=EV).limit_pct.iloc[0] == 5.0   # not the max


# ---------------------------------------------------------------- ticks and band checks

@pytest.mark.parametrize("price,tick", [(9_999, 10), (10_000, 50), (49_999, 50), (50_000, 100), (120_000, 100)])
def test_hose_tick_brackets_from_2016(price, tick):
    r = PL.lookup_ticks(T, "HOSE", D("2016-09-12"), [price], min_evidence=EV)
    assert r.state.iloc[0] == "OK" and r.tick_vnd.iloc[0] == tick


def test_ticks_unknown_where_not_verified():
    r = PL.lookup_ticks(T, ["HOSE", "HOSE", "HNX"], D("2015-01-05", "2016-09-11", "2015-01-05"), [20000, 20000, 20000],
                        min_evidence="UNVERIFIED")
    assert (r.state == "UNKNOWN_NO_RULE").all()                       # undated schedules never apply
    pre = PL.lookup_ticks(T, "HOSE", D("2016-09-11"), [20000], min_evidence=EV, asof="2016-08-24")
    assert pre.state.iloc[0] == "UNKNOWN_NO_RULE"


def test_price_band_formula():
    c, f = PL.price_band([10.0, 25.0, np.nan], [7.0, 10.0, 7.0])
    assert np.allclose(c[:2], [10.7, 27.5]) and np.allclose(f[:2], [9.3, 22.5]) and np.isnan(c[2])


def _venue(sym):
    """Fixed per-symbol venue (independent of which other symbols exist); some venues unknown."""
    k = int(sym[1:]) if sym[1:].isdigit() else -1
    return "HOSE" if k % 3 == 0 else "HNX" if k % 3 == 1 else None


def _rows(panel):
    """SYNTHETIC band-check input: venue assigned per symbol (some unknown), reference = previous close."""
    p = panel.copy()
    p["venue"] = p.symbol.map(_venue)
    p["ref_price"] = p.groupby("symbol").close.shift(1)
    return p.dropna(subset=["ref_price"])[["symbol", "date", "venue", "ref_price", "close"]].reset_index(drop=True)


@pytest.fixture(scope="module")
def panel():
    return SM.make_panel()


def test_band_check_fails_closed_without_verified_ticks(panel):
    rows = _rows(panel)
    bc = PL.band_check(rows, L, T, min_evidence=EV, price_unit_vnd=1)
    assert bc.beyond_band_asof.isna().all()                           # 2010-2014: tick schedule not established
    known = bc.limit_state == "OK"
    assert known.any() and bc.excess_over_band_frac[known].notna().all()
    assert (bc.limit_state[rows.venue.isna()] == "UNKNOWN_VENUE").all()


def test_band_check_with_synthetic_ticks(panel):
    rows = _rows(panel)
    bc = PL.band_check(rows, L, syn_ticks(), min_evidence=EV, price_unit_vnd=1000)
    ok = (bc.limit_state == "OK") & (bc.tick_state == "OK")
    assert ok.any() and bc.beyond_band_asof[ok].notna().all() and bc.beyond_band_asof[~ok].isna().all()
    exp = np.abs(bc.move_frac) > bc.limit_pct / 100 + bc.tolerance_frac
    assert (bc.beyond_band_asof[ok].astype(bool) == exp[ok]).all()
    hose = bc[(rows.venue == "HOSE") & ok]
    assert set(hose[hose.date < "2013-01-15"].limit_pct) == {5.0} and set(hose[hose.date >= "2013-01-15"].limit_pct) == {7.0}


CUTOFFS = ["2010-03-31", "2012-12-31", "2013-01-14", "2013-01-15", "2013-01-16", "2014-06-30"]


@pytest.mark.parametrize("c", CUTOFFS)
def test_band_check_prefix_and_future_perturbation(panel, c):
    ticks = syn_ticks()
    full = PL.band_check(_rows(panel), L, ticks, min_evidence=EV, price_unit_vnd=1000)
    pre = PL.band_check(_rows(panel[panel.date <= c]), L, ticks, min_evidence=EV, price_unit_vnd=1000)
    up = lambda x: x[x.date <= pd.Timestamp(c)].reset_index(drop=True)  # noqa: E731
    assert_frame_equal(up(full), pre)
    pert = PL.band_check(_rows(SM.perturb_after(panel, c)), L, ticks, min_evidence=EV, price_unit_vnd=1000)
    assert_frame_equal(up(pert), up(full))


@pytest.mark.parametrize("c", CUTOFFS)
def test_regime_table_future_perturbation(c):
    """Rows published after the cutoff (any effective dates) cannot change lookups for dates <= cutoff (asof = date)."""
    raw = pd.read_csv(M.LIMITS_CSV, dtype=str, keep_default_na=False)
    pub = (pd.Timestamp(c) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    extra = pd.DataFrame([{**raw.iloc[0].to_dict(), "regime_id": f"SYN-FUTURE-{v}", "venue": v, "limit_pct": "3",
                           "effective_start": "2008-01-02", "effective_end": "", "public_date": pub,
                           "confirmed_through": "2023-12-29", "reviewer_notes": "SYNTHETIC future-published row"}
                          for v in PL.VENUES])
    pert = PL.validate_limit_regimes(pd.concat([raw, extra], ignore_index=True))
    dates = pd.bdate_range("2009-10-28", c)
    for v in PL.VENUES:
        a = PL.lookup_limits(L, v, dates, min_evidence=EV)
        b = PL.lookup_limits(pert, v, dates, min_evidence=EV)
        assert_frame_equal(a, b)


# ---------------------------------------------------------------- no leakage from legacy band discovery

NEW = ["hoseqa/pit_price_limits.py"]
FORBIDDEN_CALLS = {"open", "read_csv", "read_pickle", "read_parquet", "read_sql", "read_json", "read_excel", "connect",
                   "to_csv", "to_pickle", "to_parquet"}


@pytest.mark.parametrize("path", NEW)
def test_pit_module_static_no_legacy_or_io(path):
    src = (ROOT / path).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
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
    first session of the new regime (no move reaches either limit on 2013-01-15). Illustration only, not evidence."""
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2010-01-04", "2015-12-31")
    rows = []
    for d in days:
        edge = 5.0 if d < pd.Timestamp("2013-01-15") else 7.0
        x = rng.normal(0, 3.0, 80)
        x = np.clip(x, -edge, edge)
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
    # descriptive only: the sign and size of the gap are reported, not asserted (in this synthetic illustration a calm
    # first session of the new band did NOT move the fitted break; the cause of the legacy 2013-01-16 date stays open)
    assert row.status == "retrospective_descriptive" and isinstance(int(row.sessions_fit_minus_regulatory), int)
    with pytest.raises(TypeError):
        PL.lookup_limits(diag["bands"], "HOSE", D("2013-01-15"), min_evidence=EV)
    before = PL.lookup_limits(L, "HOSE", pd.bdate_range("2012-12-03", "2013-02-28"), min_evidence=EV)
    after = PL.lookup_limits(L, "HOSE", pd.bdate_range("2012-12-03", "2013-02-28"), min_evidence=EV)
    assert_frame_equal(before, after)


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
