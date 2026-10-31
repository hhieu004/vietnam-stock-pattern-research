"""PR 2: point-in-time calibration, calendar coverage and batch-OHLC detection. SYNTHETIC data only
(tests/synthetic_market.py). The config values below are test settings, not approved research parameters."""
import ast
import hashlib
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from hoseqa import pit_calendar as PC, pit_calibration as CB, pit_multiple_testing as MT  # noqa: E402
from hoseqa import calendar_qa as LEGACY_CAL, rows as LEGACY_ROWS  # noqa: E402  (legacy, for comparison only)
import synthetic_market as SM  # noqa: E402

CAL_CFG = PC.CalendarConfig(active_window_sessions=63, baseline_window_sessions=21, baseline_min_sessions=5,
                            mass_missing_share=0.5)
FIT_CFG = CB.CalibrationConfig(min_sessions=250, min_obs=1000, estimator="jeffreys")
POLICIES = [MT.PerTestAlpha(0.01), MT.FixedFamilyBonferroni(0.01, 1500), MT.SeenSoFarBonferroni(0.01)]
IN_FAMILY = MT.FixedFamilyBonferroni(0.01, 100_000)   # test setting: every test inside the declared family

# >= 5 cutoffs: burn-in, year boundaries, source-missing days, suspensions, batch-error episodes, delisting metadata
CUTOFFS = {
    "burn_in_first_sessions": "2010-01-08",
    "burn_in_calibration_year": "2010-11-30",
    "suspension_Q03": "2011-03-01",
    "mass_missing_day": "2011-06-15",
    "batch_episode_day": "2011-11-09",
    "year_end": "2011-12-30",
    "year_start_new_snapshot": "2012-01-02",
    "delisting_effective_Q22": "2012-04-02",
    "partial_missing_day": "2012-09-12",
    "suspension_Q07": "2013-01-15",
    "batch_episode_2": "2013-10-02",
    "long_suspension_Q12_beyond_window": "2013-11-29",
    "delisting_not_yet_public_Q23": "2014-09-05",
    "delisting_known_Q24": "2011-10-03",
    "reentry_Q24": "2012-06-01",
    "new_absence_after_reentry_Q24": "2013-04-15",
    "late": "2014-12-30",
}


@pytest.fixture(scope="module")
def panel():
    return SM.make_panel()


def run_all(df, policy=POLICIES[1]):
    cal = PC.pit_calendar(df, CAL_CFG, policy, SM.delistings())
    gaps = PC.attach_gaps_pit(df[["symbol", "date"]], cal)
    batch, snaps = PC.pit_batch_days(df, FIT_CFG, policy)
    return cal, gaps, batch, snaps


def upto(x, c, col="date"):
    return x[pd.to_datetime(x[col]) <= pd.Timestamp(c)].reset_index(drop=True)


@pytest.fixture(scope="module")
def full(panel):
    return {p.name: run_all(panel, p) for p in POLICIES}


# ---------------------------------------------------------------- prefix and future-perturbation invariance

@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: p.name)
@pytest.mark.parametrize("label", list(CUTOFFS))
def test_prefix_invariance(panel, full, policy, label):
    c = CUTOFFS[label]
    cal, gaps, batch, snaps = run_all(panel[panel.date <= c], policy)
    fcal, fgaps, fbatch, fsnaps = full[policy.name]
    assert cal.date.max() == pd.Timestamp(c)
    assert_frame_equal(cal, upto(fcal, c))
    assert_frame_equal(gaps, upto(fgaps, c))
    assert_frame_equal(batch, upto(fbatch, c))
    assert_frame_equal(snaps, CB.snapshots_asof(fsnaps, c))


@pytest.mark.parametrize("label", list(CUTOFFS))
def test_future_perturbation_invariance(panel, full, label):
    c = CUTOFFS[label]
    pert = SM.perturb_after(panel, c)
    assert pert[pert.date > c].shape != panel[panel.date > c].shape          # the future really changed
    pol = POLICIES[1]
    cal, gaps, batch, snaps = run_all(pert, pol)
    fcal, fgaps, fbatch, fsnaps = full[pol.name]
    assert_frame_equal(upto(cal, c), upto(fcal, c))
    assert_frame_equal(upto(gaps, c), upto(fgaps, c))
    assert_frame_equal(upto(batch, c), upto(fbatch, c))
    assert_frame_equal(CB.snapshots_asof(snaps, c), CB.snapshots_asof(fsnaps, c))


def _legacy_calendar(df):
    d = df[["symbol", "date"]].copy()
    d["di"] = np.searchsorted(np.sort(d.date.unique()), d.date.to_numpy())
    return LEGACY_CAL.build_calendar(d, 21, 0.01, 0.5)


def _legacy_batch(df):
    f = PC.ohlc_error_flags(df)
    f["di"] = np.searchsorted(np.sort(f.date.unique()), f.date.to_numpy())
    return LEGACY_ROWS.batch_days(f, 0.01)


def test_harness_detects_full_sample_dependence_in_legacy(panel):
    """Sanity check of the test design: the same random perturbations DO change legacy full-sample outputs
    before the cutoff for some cutoffs, so the invariance tests above can detect future dependence."""
    cal_changed = batch_changed = 0
    for c in CUTOFFS.values():
        pert = SM.perturb_after(panel, c)
        cal_changed += not upto(_legacy_calendar(panel), c).equals(upto(_legacy_calendar(pert), c))
        la, lb = upto(_legacy_batch(panel), c), upto(_legacy_batch(pert), c)
        batch_changed += bool(len(la) or len(lb)) and not la.equals(lb)
    assert cal_changed >= 1 and batch_changed >= 1


def test_targeted_last_observation_dependence(panel):
    """A symbol absent for the W + 20 sessions up to the cutoff: legacy 'in span' (first <= t <= LAST record) depends
    on whether it trades again AFTER the cutoff; the PIT expected set does not."""
    c = pd.Timestamp("2013-06-28")
    s = np.sort(panel.date.unique())
    G = CAL_CFG.active_window_sessions + 20
    gap_start = s[np.searchsorted(s, c.to_datetime64()) - (G - 1)]
    base = panel[~((panel.symbol == "Q05") & (panel.date >= gap_start) & (panel.date <= c))]
    gone = base[~((base.symbol == "Q05") & (base.date > c))]               # never returns
    leg_a, leg_b = upto(_legacy_calendar(base), c), upto(_legacy_calendar(gone), c)
    assert (leg_a.n_in_span != leg_b.n_in_span).sum() >= G - 1           # legacy: depends on later observations
    pit = [upto(PC.pit_calendar(x, CAL_CFG, MT.PerTestAlpha(0.01)), c) for x in (base, gone)]
    assert_frame_equal(pit[0], pit[1])                                      # PIT: identical


def test_targeted_future_errors_change_legacy_rate_not_pit(panel):
    c = pd.Timestamp("2012-12-31")
    bad = panel.copy()
    m = (bad.date > c) & (bad.volume_match > 0)
    bad.loc[m, ["high", "low"]] = bad.loc[m, ["low", "high"]].to_numpy()    # every later traded row has high < low
    la, lb = upto(_legacy_batch(panel), c), upto(_legacy_batch(bad), c)
    assert not la.equals(lb)                                                # legacy pooled rate uses the future
    pa = upto(PC.pit_batch_days(panel, FIT_CFG, MT.PerTestAlpha(0.01))[0], c)
    pb = upto(PC.pit_batch_days(bad, FIT_CFG, MT.PerTestAlpha(0.01))[0], c)
    assert_frame_equal(pa, pb)


# ---------------------------------------------------------------- calibration snapshots

def test_snapshots_dated_strictly_before_use(full):
    _, _, batch, snaps = full["fixed_family_bonferroni"]
    CB.validate_snapshots(snaps)
    fit = snaps.fit_end.notna()
    assert (snaps.fit_end[fit] < snaps.valid_from[fit]).all()
    assert (snaps.valid_from.dt.strftime("%m-%d") == "01-01").all()
    used = batch.merge(snaps[["snapshot_id", "fit_end", "valid_from"]], on="snapshot_id")
    assert len(used) == len(batch)
    assert (used.fit_end.isna() | (used.fit_end < used.date)).all() and (used.valid_from <= used.date).all()


def test_burn_in_is_explicit_and_never_filled(full):
    cal, _, batch, snaps = full["fixed_family_bonferroni"]
    first = snaps[snaps.valid_from == "2010-01-01"]
    assert (first.status == CB.STATUS_INSUFFICIENT).all() and first.value.isna().all() and first.fit_end.isna().all()
    assert (snaps[snaps.valid_from >= "2011-01-01"].status == CB.STATUS_OK).all()
    b10 = batch[batch.date.dt.year == 2010]
    assert (b10.test_status == PC.NOT_ASSESSED).all() and b10.diag_flagged.isna().all() and b10.action_flagged.isna().all() and b10.p0.isna().all()
    assert b10.pvalue.isna().all() and b10.threshold.isna().all() and (b10.test_index == 0).all()
    head = cal.iloc[:CAL_CFG.baseline_min_sessions]
    assert (head.test_status == PC.NOT_ASSESSED).all() and head.diag_flag_source_missing.isna().all() and head.action_source_missing.isna().all()
    assert head.missing_baseline.isna().all() and (head.diag_missing_tier == "NOT_ASSESSED").all() and (head.action_missing_tier == "NOT_ASSESSED").all()
    assert (cal.iloc[CAL_CFG.baseline_min_sessions:].test_status == PC.ASSESSED).all()


def test_insufficient_history_when_thresholds_not_met(panel):
    strict = CB.CalibrationConfig(min_sessions=10_000, min_obs=1, estimator="mle")
    batch, snaps = PC.pit_batch_days(panel, strict, MT.PerTestAlpha(0.01))
    assert (snaps.status == CB.STATUS_INSUFFICIENT).all() and snaps.value.isna().all()
    assert batch.diag_flagged.isna().all() and batch.action_flagged.isna().all() and (batch.test_status == PC.NOT_ASSESSED).all()


def test_trailing_window_option(panel):
    cfg = CB.CalibrationConfig(min_sessions=100, min_obs=100, estimator="mle", max_history_years=1)
    _, snaps = PC.pit_batch_days(panel, cfg, MT.PerTestAlpha(0.01))
    s = snaps[snaps.status == CB.STATUS_OK]
    assert (s.fit_start >= s.valid_from - pd.DateOffset(years=1)).all() and (s.n_sessions <= 262).all()


def test_estimators():
    d = pd.DataFrame({"date": pd.bdate_range("2011-01-03", "2011-12-30"), "events": 0, "trials": 10})
    d = pd.concat([d, pd.DataFrame({"date": [pd.Timestamp("2012-01-02")], "events": [0], "trials": [10]})])
    mle = CB.build_rate_snapshots(d, "x", CB.CalibrationConfig(250, 1000, "mle"))
    jef = CB.build_rate_snapshots(d, "x", CB.CalibrationConfig(250, 1000, "jeffreys"))
    assert mle[mle.valid_from == "2012-01-01"].value.iloc[0] == 0.0
    assert jef[jef.valid_from == "2012-01-01"].value.iloc[0] == pytest.approx(0.5 / (10 * 260 + 1))


def test_merge_snapshots_append_only(panel):
    _, early = PC.pit_batch_days(panel[panel.date <= "2012-06-29"], FIT_CFG, MT.PerTestAlpha(0.01))
    _, late = PC.pit_batch_days(panel, FIT_CFG, MT.PerTestAlpha(0.01))
    merged = CB.merge_snapshots(early, late)                     # earlier snapshots identical -> append later ones
    assert_frame_equal(merged.sort_values("snapshot_id").reset_index(drop=True),
                       late.sort_values("snapshot_id").reset_index(drop=True))
    tampered = early.copy()
    i = tampered.index[tampered.status == CB.STATUS_OK][0]
    tampered.loc[i, "value"] = tampered.loc[i, "value"] * 1.5
    with pytest.raises(CB.SnapshotConflict):
        CB.merge_snapshots(tampered, late)
    refit = late.copy()                                          # an earlier snapshot "recomputed" with later data
    j = refit.index[(refit.valid_from == "2012-01-01") & (refit.status == CB.STATUS_OK)][0]
    refit.loc[j, ["n_sessions", "fit_end"]] = [999, pd.Timestamp("2011-12-30")]
    with pytest.raises(CB.SnapshotConflict):
        CB.merge_snapshots(early, refit)


def test_validate_rejects_bad_dating(full):
    snaps = full["per_test_alpha"][3].copy()
    k = snaps.index[snaps.fit_end.notna()][0]
    bad = snaps.copy(); bad.loc[k, "fit_end"] = bad.loc[k, "valid_from"]
    with pytest.raises(CB.SnapshotInvariantError, match="strictly earlier"):
        CB.validate_snapshots(bad)
    bad2 = snaps.copy(); bad2.loc[k, "value"] = np.nan
    with pytest.raises(CB.SnapshotInvariantError, match="NaN"):
        CB.validate_snapshots(bad2)
    with pytest.raises(CB.SnapshotInvariantError):
        CB.validate_snapshots(snaps.drop(columns="fit_end"))


def test_lookup_refuses_missing_or_future_fitted_snapshots(full):
    snaps = full["per_test_alpha"][3]
    p = "batch_error_rate:f_high_lt_low"
    with pytest.raises(KeyError):
        CB.lookup(snaps, p, [pd.Timestamp("2016-03-01")])
    bad = snaps.copy()
    k = bad.index[(bad.param == p) & (bad.valid_from == "2012-01-01")][0]
    bad.loc[k, "fit_end"] = pd.Timestamp("2012-06-29")
    with pytest.raises(CB.SnapshotInvariantError):
        CB.lookup(bad, p, [pd.Timestamp("2012-03-01")])


def test_count_validation():
    d = pd.DataFrame({"date": pd.to_datetime(["2011-01-03", "2011-01-03"]), "events": [0, 0], "trials": [1, 1]})
    with pytest.raises(ValueError, match="duplicate"):
        CB.build_rate_snapshots(d, "x", FIT_CFG)
    d = pd.DataFrame({"date": pd.to_datetime(["2011-01-03"]), "events": [2], "trials": [1]})
    with pytest.raises(ValueError, match="events <= trials"):
        CB.build_rate_snapshots(d, "x", FIT_CFG)
    with pytest.raises(ValueError):
        CB.CalibrationConfig(min_sessions=250, min_obs=10, estimator="median")
    with pytest.raises(ValueError):
        CB.CalibrationConfig(min_sessions=-1, min_obs=10, estimator="mle")


# ---------------------------------------------------------------- PIT coverage

def test_active_window_drops_long_suspension(panel):
    """Q07 is suspended 2012-12-03..2013-02-28: expected-but-missing for W sessions after its last observation,
    then no longer expected until it returns (explicit, configurable assumption)."""
    W = CAL_CFG.active_window_sessions
    cal = PC.pit_calendar(panel, CAL_CFG, MT.PerTestAlpha(0.01)).set_index("date")
    cal_q = PC.pit_calendar(panel[panel.symbol != "Q07"], CAL_CFG, MT.PerTestAlpha(0.01)).set_index("date")
    q = panel[panel.symbol == "Q07"].date
    last, back = q[q < "2012-12-03"].max(), q[q > "2013-02-28"].min()
    s = cal.index
    i_last, i_back = s.get_loc(last), s.get_loc(back)
    d = cal.n_missing_asof - cal_q.n_missing_asof
    assert (d.iloc[i_last + 1:i_last + 1 + W] == 1).all()
    assert i_last + 1 + W < i_back and (d.iloc[i_last + 1 + W:i_back] == 0).all()
    assert d.iloc[i_back] == 0 and cal.n_expected_asof.iloc[i_back] == cal_q.n_expected_asof.iloc[i_back] + 1


def test_delisting_metadata_used_only_when_effective_and_public(panel):
    with_md = PC.pit_calendar(panel, CAL_CFG, MT.PerTestAlpha(0.01), SM.delistings()).set_index("date")
    no_md = PC.pit_calendar(panel, CAL_CFG, MT.PerTestAlpha(0.01)).set_index("date")
    d = (no_md.n_missing_asof - with_md.n_missing_asof)
    assert d.loc["2012-03-30"] == 0 and d.loc["2012-04-02"] == 1    # Q22: effective 04-02, public 03-15
    assert d.loc["2014-09-05"] == 0 and d.loc["2014-09-10"] == 1    # Q23: effective 09-01 but public only 09-10
    md = SM.delistings(); md.loc[0, "public_date"] = pd.NaT
    with pytest.raises(ValueError, match="undated"):
        PC.pit_calendar(panel, CAL_CFG, MT.PerTestAlpha(0.01), md)


def test_coverage_counts_consistent(full):
    cal = full["per_test_alpha"][0]
    assert ((cal.n_missing_asof >= 0) & (cal.n_missing_asof <= cal.n_expected_asof)).all()
    assert (cal.n_expected_asof >= cal.n_present).all()


def test_duplicate_observations_rejected(panel):
    with pytest.raises(ValueError, match="duplicate"):
        PC.pit_calendar(pd.concat([panel.head(3), panel.head(1)]), CAL_CFG, MT.PerTestAlpha(0.01))


def test_gaps_split_by_pit_flags(full):
    cal, gaps, _, _ = full["fixed_family_bonferroni"]
    assert "eff_gap" not in gaps.columns                            # no plain scalar that could hide unknowns
    res = gaps[gaps.gap_status == PC.GAP_RESOLVED]
    assert (res.eff_gap_asof == res.gap_sessions - res.gap_source_missing).all() and (res.gap_unresolved_sessions == 0).all()
    assert (gaps.gap_source_missing <= gaps.gap_sessions).all() and (gaps.gap_unresolved_sessions <= gaps.gap_sessions).all()
    assert (gaps.eff_gap_min <= gaps.eff_gap_max).all()
    q = gaps[(gaps.symbol == "Q03") & (gaps.date > "2011-04-15")].iloc[0]
    assert q.gap_status == PC.GAP_RESOLVED and q.eff_gap_asof > 40 and q.eff_gap_positive_asof is True or \
        bool(q.eff_gap_positive_asof)


# ---------------------------------------------------------------- unassessed sessions fail closed (review finding 2)

def _burn_in_gap_panel():
    """SYNTHETIC: 6 symbols every session; G is absent on sessions 1-3 (calendar burn-in: not assessed) and on
    sessions 20-22 (assessed)."""
    s = pd.bdate_range("2011-03-01", periods=40)
    rows = [(f"B{k}", d) for k in range(6) for d in s]
    rows += [("G", d) for i, d in enumerate(s) if i not in (1, 2, 3, 20, 21, 22)]
    return pd.DataFrame(rows, columns=["symbol", "date"]), s


def test_burn_in_gap_is_unresolved_and_fails_closed():
    obs, s = _burn_in_gap_panel()
    cal = PC.pit_calendar(obs, CAL_CFG, IN_FAMILY)
    assert cal.diag_flag_source_missing.iloc[:5].isna().all() and cal.action_source_missing.iloc[:5].isna().all()
    gaps = PC.attach_gaps_pit(obs, cal)
    g = gaps[gaps.symbol == "G"].set_index("date")
    early, late = g.loc[s[4]], g.loc[s[23]]
    assert early.gap_sessions == 3 and early.gap_unresolved_sessions == 3 and early.gap_status == PC.GAP_UNRESOLVED
    assert pd.isna(early.eff_gap_asof) and pd.isna(early.eff_gap_positive_asof)
    assert (early.eff_gap_min, early.eff_gap_max) == (0, 3)
    assert late.gap_status == PC.GAP_RESOLVED and late.eff_gap_asof == 3 and bool(late.eff_gap_positive_asof)
    assert gaps.set_index(["symbol", "date"]).on_source_missing_day.loc[("B0", s[0])] is pd.NA
    with pytest.raises(PC.UnresolvedGapError):
        PC.require_resolved_gaps(gaps)
    PC.require_resolved_gaps(gaps[gaps.date > s[5]])                # resolved rows pass
    with pytest.raises((ValueError, TypeError)):                    # silent coercion to "known" values fails
        gaps.eff_gap_asof.to_numpy(dtype=np.int64)
    with pytest.raises((ValueError, TypeError)):
        gaps.eff_gap_positive_asof.to_numpy(dtype=bool)


def test_partially_unassessed_gap_is_unresolved():
    obs, s = _burn_in_gap_panel()
    obs = obs[~((obs.symbol == "G") & obs.date.isin(s[4:8]))]      # gap now spans sessions 1-7: 1-4 not assessed
    cal = PC.pit_calendar(obs, CAL_CFG, IN_FAMILY)
    g = PC.attach_gaps_pit(obs, cal).set_index(["symbol", "date"]).loc[("G", s[8])]
    assert g.gap_sessions == 7 and g.gap_unresolved_sessions == 4 and g.gap_status == PC.GAP_UNRESOLVED
    assert pd.isna(g.eff_gap_asof) and g.eff_gap_min == 3 and bool(g.eff_gap_positive_asof)


# ---------------------------------------------------------------- delisting / re-entry episodes (review finding 1)

def _mini(obs_idx, known_idx, W=3, n=10):
    """SYNTHETIC minimal panel: background symbol BG every session; X observed at obs_idx; delistings of X known
    (effective = public) at the sessions in known_idx."""
    s = pd.bdate_range("2011-03-01", periods=n)
    obs = pd.DataFrame([("BG", d) for d in s] + [("X", s[i]) for i in obs_idx], columns=["symbol", "date"])
    dl = pd.DataFrame({"symbol": ["X"] * len(known_idx), "effective_date": [s[i] for i in known_idx],
                       "public_date": [s[i] for i in known_idx]})
    return obs, dl, PC.CalendarConfig(W, 3, 1, 0.5), s


@pytest.mark.parametrize("obs_idx,known_idx,missing,reentry", [
    ((0, 4, 6), (2,), [0, 1, 0, 0, 0, 1, 0, 1, 1, 1], [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]),        # reviewer example
    ((0, 4, 8), (2, 6), [0, 1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 0, 1, 0, 0, 0, 1, 0]),     # two episodes
    ((3, 5), (1,), [0, 0, 0, 0, 1, 0, 1, 1, 1, 0], [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]),          # known before first obs
    ((0, 2, 4), (2,), [0, 1, 0, 1, 0, 1, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]),       # observed on known day
])
def test_reentry_episodes_exact(obs_idx, known_idx, missing, reentry):
    obs, dl, cfg, s = _mini(obs_idx, known_idx)
    cal = PC.pit_calendar(obs, cfg, MT.PerTestAlpha(0.01), dl)
    assert cal.n_missing_asof.tolist() == missing
    assert cal.n_reentry_after_delisting.tolist() == reentry
    for c in range(len(s)):                                          # prefix invariance at every session
        assert_frame_equal(PC.pit_calendar(obs[obs.date <= s[c]], cfg, MT.PerTestAlpha(0.01), dl), upto(cal, s[c]))
    for c in range(len(s) - 1):                                      # future re-entries/absences cannot revise
        alt = pd.concat([obs[obs.date <= s[c]], pd.DataFrame({"symbol": "X", "date": s[c + 1:]})])
        alt = alt.drop_duplicates()
        assert_frame_equal(upto(PC.pit_calendar(alt, cfg, MT.PerTestAlpha(0.01), dl), s[c]), upto(cal, s[c]))


def test_reentry_on_panel(panel):
    """Q24: delisting known 2011-10-03 -> re-observed from 2012-06-01 -> absent 2013-04-01..30 (< W)."""
    r = SM.EVENTS["reentry_after_delisting"]["Q24"]
    md = SM.delistings()
    cal = PC.pit_calendar(panel, CAL_CFG, MT.PerTestAlpha(0.01), md).set_index("date")
    ref = PC.pit_calendar(panel[panel.symbol != "Q24"], CAL_CFG, MT.PerTestAlpha(0.01),
                          md[md.symbol != "Q24"]).set_index("date")
    contrib = (cal.n_missing_asof - ref.n_missing_asof).reindex(cal.index)
    q = panel[panel.symbol == "Q24"].date
    first_back = q[q >= r["reentry"]].min()
    assert (contrib.loc[r["effective"]:pd.Timestamp(r["reentry"]) - pd.Timedelta(days=1)] == 0).all()
    assert cal.n_reentry_after_delisting.loc[first_back] == 1 and cal.n_reentry_after_delisting.sum() == 1
    absent = contrib.loc[r["absence"][0]:r["absence"][1]]
    assert (absent == 1).all()                                       # new absence after re-entry counts as missing
    assert (cal.n_expected_asof.loc[r["absence"][0]:r["absence"][1]]
            == ref.n_expected_asof.loc[r["absence"][0]:r["absence"][1]] + 1).all()


# ---------------------------------------------------------------- multiple-testing policy (no default)

def test_policy_is_required():
    for fn in (PC.pit_calendar, PC.pit_batch_days):
        assert inspect.signature(fn).parameters["policy"].default is inspect.Parameter.empty
    with pytest.raises(MT.PolicyRequired):
        PC.pit_calendar(SM.make_panel().head(50), CAL_CFG, None)
    with pytest.raises(MT.PolicyRequired):
        PC.pit_batch_days(SM.make_panel().head(50), FIT_CFG, 0.01 / 250)


@pytest.mark.parametrize("bad", [0, 1, -0.1, 1.5, True, "0.01", None])
def test_policy_alpha_validated(bad):
    with pytest.raises(MT.PolicyRequired):
        MT.PerTestAlpha(bad)


def test_policy_thresholds_and_claims():
    k = np.arange(1, 6)
    assert (MT.PerTestAlpha(0.05).thresholds(k) == 0.05).all()
    f = MT.FixedFamilyBonferroni(0.05, 3)
    assert np.allclose(f.thresholds(k), 0.05 / 3) and list(f.within_family(k)) == [1, 1, 1, 0, 0]
    assert np.allclose(MT.SeenSoFarBonferroni(0.05).thresholds(k), 0.05 / k)
    assert "NOT controlled" in MT.SeenSoFarBonferroni(0.05).fwer_claim
    assert "no family-wise" in MT.PerTestAlpha(0.05).fwer_claim
    claim = f.fwer_claim
    assert "nominal/conditional" in claim and "ONLY IF every p-value is valid" in claim and "not confirmed" in claim
    assert "nominal" in MT.PerTestAlpha(0.05).fwer_claim and "conditional on valid p-values" in MT.PerTestAlpha(0.05).fwer_claim
    with pytest.raises(MT.PolicyRequired):
        MT.FixedFamilyBonferroni(0.05, 0)


def test_flag_scope_marks_tests_outside_declared_family(panel):
    small = MT.FixedFamilyBonferroni(0.01, 50)                       # family exhausted early in the sample
    cal = PC.pit_calendar(panel, CAL_CFG, small, SM.delistings())
    batch, _ = PC.pit_batch_days(panel, FIT_CFG, small)
    for t, flag in ((cal, "diag_flag_source_missing"), (batch, "diag_flagged")):
        assert set(t.flag_scope) <= set(MT.SCOPES)
        assert (t.flag_scope[t[flag].isna()] == "not_assessed").all()
        hit = t[t[flag].fillna(False).astype(bool)]
        assert (hit.flag_scope == np.where(hit.within_declared_family == 1, "flagged_within_declared_family",
                                           "flagged_outside_declared_family")).all()
        assert (t[t[flag].eq(False).fillna(False).astype(bool)].flag_scope == "not_flagged").all()
    assert (cal.flag_scope == "flagged_outside_declared_family").any()     # later injected episodes
    assert (batch.flag_scope == "flagged_outside_declared_family").any()
    pt = PC.pit_calendar(panel, CAL_CFG, MT.PerTestAlpha(0.01))
    assert set(pt.flag_scope[pt.diag_flag_source_missing.fillna(False).astype(bool)]) == {"flagged_no_family_claim"}


def test_policy_recorded_on_every_decision(full):
    for name, (cal, _, batch, _) in full.items():
        assert (cal.policy == name).all() and (batch.policy == name).all()
    cal = full["fixed_family_bonferroni"][0]
    a = cal[cal.test_status == PC.ASSESSED]
    assert (a.test_index == np.arange(1, len(a) + 1)).all() and (a.within_declared_family == 1).all()


# ---------------------------------------------------------------- detection sanity (synthetic episodes)

def test_injected_episodes_detected(panel, full):
    cal = full["fixed_family_bonferroni"][0]                          # calendar: ~1300 tests < family 1500
    batch, _ = PC.pit_batch_days(panel, FIT_CFG, IN_FAMILY)           # batch: ~4200 tests, needs a larger family
    c = cal.set_index("date")
    assert (cal.within_declared_family[cal.test_status == PC.ASSESSED] == 1).all()
    for col in ("diag_missing_tier", "action_missing_tier"):
        assert all(c[col].loc[d] == "MASS" for d in SM.EVENTS["mass_missing_days"])
        assert all(c[col].loc[d] == "PARTIAL" for d in SM.EVENTS["partial_missing_days"])
    day = PC.batch_flag_by_date(batch).set_index("date")
    for d in SM.EVENTS["batch_high_lt_low_days"] + SM.EVENTS["batch_open_outside_days"]:
        assert day.diag_batch_ohlc_day.loc[d] == True and day.action_batch_ohlc_day.loc[d] == True  # noqa: E712
    y10 = day[day.index.year == 2010]                                 # burn-in year: not assessed, not "clean"
    assert y10.diag_batch_ohlc_day.isna().all() and y10.action_batch_ohlc_day.isna().all()


def test_no_unqualified_action_columns(full):
    cal, gaps, batch, _ = full["fixed_family_bonferroni"]
    assert not {"flag_source_missing", "missing_tier"} & set(cal.columns)
    assert "flagged" not in batch.columns and "batch_ohlc_day" not in PC.batch_flag_by_date(batch).columns
    assert {"eff_gap", "gap_unassessed"}.isdisjoint(gaps.columns)


# ---------------------------------------------------------------- outside-family flags are diagnostic only (review 2)

EXHAUSTED = MT.FixedFamilyBonferroni(0.01, 120)   # family exhausted in 2010 (calendar) / early 2011 (batch)


@pytest.fixture(scope="module")
def exhausted(panel):
    cal = PC.pit_calendar(panel, CAL_CFG, EXHAUSTED, SM.delistings())
    batch, _ = PC.pit_batch_days(panel, FIT_CFG, EXHAUSTED)
    return cal, batch, PC.batch_flag_by_date(batch), PC.attach_gaps_pit(panel[["symbol", "date"]], cal)


def test_family_exhausted_before_injected_episodes(exhausted):
    cal, batch, _, _ = exhausted
    last_cal = cal[cal.test_index == EXHAUSTED.family_size].date.iloc[0]
    last_batch = batch[batch.test_index == EXHAUSTED.family_size].date.iloc[0]
    episodes = SM.EVENTS["mass_missing_days"] + SM.EVENTS["partial_missing_days"]
    batch_eps = SM.EVENTS["batch_high_lt_low_days"] + SM.EVENTS["batch_open_outside_days"]
    assert last_cal < min(episodes) and last_batch < min(batch_eps)   # every injected episode is after exhaustion


def test_outside_family_missing_days_are_not_actionable(exhausted):
    cal = exhausted[0].set_index("date")
    for d in SM.EVENTS["mass_missing_days"] + SM.EVENTS["partial_missing_days"]:
        r = cal.loc[d]
        assert r.diag_flag_source_missing == True and r.diag_missing_tier in ("MASS", "PARTIAL")   # noqa: E712
        assert r.flag_scope == "flagged_outside_declared_family" and r.action_scope == "outside_declared_family"
        assert r.action_source_missing is pd.NA and r.action_missing_tier == "NOT_IN_SCOPE"
    assert not cal.action_missing_tier.isin(["MASS", "PARTIAL"])[cal.within_declared_family != 1].any()


def test_outside_family_batch_days_are_not_actionable(exhausted):
    _, batch, day, _ = exhausted
    day = day.set_index("date")
    for d in SM.EVENTS["batch_high_lt_low_days"] + SM.EVENTS["batch_open_outside_days"]:
        assert day.diag_batch_ohlc_day.loc[d] == True                  # noqa: E712  diagnostic signal preserved
        assert day.action_batch_ohlc_day.loc[d] is pd.NA                # not returned as an in-family QA flag
        assert day.n_flags_outside_declared_family.loc[d] >= 1
    out = batch[batch.within_declared_family == 0]
    assert out.action_flagged.isna().all() and (out.action_scope == "outside_declared_family").all()
    assert (day.action_batch_ohlc_day.fillna(False) == True).sum() == \
        batch[batch.flag_scope == "flagged_within_declared_family"].date.nunique()           # noqa: E712


def _gaps_spanning(panel, d):
    """(symbol, next observation date) for symbols observed before and after day d but absent on d."""
    on_d = set(panel.symbol[panel.date == d])
    out = []
    for s_, g in panel.groupby("symbol"):
        if s_ in on_d or not (g.date < d).any() or not (g.date > d).any():
            continue
        out.append((s_, g.date[g.date > d].min()))
    return out


def test_outside_family_missing_day_does_not_resolve_gaps(panel, exhausted, full):
    """A gap spanning an outside-family source-missing day stays unresolved instead of using that flag; with an
    in-family decision the same gap is resolved and counts the day as source-missing."""
    d = SM.EVENTS["mass_missing_days"][0]
    spans = _gaps_spanning(panel, d)
    assert len(spans) >= 5
    out = exhausted[3].set_index(["symbol", "date"])
    inn = full["fixed_family_bonferroni"][1].set_index(["symbol", "date"])
    for key in spans:
        assert out.loc[key].gap_status == PC.GAP_UNRESOLVED and pd.isna(out.loc[key].eff_gap_asof)
        assert inn.loc[key].gap_status == PC.GAP_RESOLVED and inn.loc[key].gap_source_missing >= 1


def test_no_family_claim_policies_are_never_actionable(full):
    for name in ("per_test_alpha", "seen_so_far_bonferroni"):
        cal, gaps, batch, _ = full[name]
        assert cal.action_source_missing.isna().all() and set(cal.action_missing_tier) <= {"NOT_IN_SCOPE", "NOT_ASSESSED"}
        assert batch.action_flagged.isna().all() and PC.batch_flag_by_date(batch).action_batch_ohlc_day.isna().all()
        assert cal.diag_flag_source_missing.fillna(False).astype(bool).any()        # diagnostics still visible
        assert (gaps[gaps.gap_sessions > 0].gap_status == PC.GAP_UNRESOLVED).all()  # no actionable gap split


def test_ohlc_flags_match_legacy_definitions(panel):
    new = PC.ohlc_error_flags(panel)
    leg = panel.copy()
    leg["adjusted_close"] = leg.close; leg["ct_abs"] = 0.0; leg["value_match"] = 0.0
    leg["first_record"] = ~leg.symbol.eq(leg.symbol.shift()); leg["gap_sessions"] = 0
    leg = LEGACY_ROWS.structural_flags(leg)
    for c in ("is_traded",) + PC.OHLC_CHECKS:
        assert (new[c].to_numpy() == leg[c].to_numpy()).all(), c


# ---------------------------------------------------------------- static guarantees of the new PIT modules

NEW_MODULES = ["hoseqa/pit_calendar.py", "hoseqa/pit_calibration.py", "hoseqa/pit_multiple_testing.py"]
FORBIDDEN_CALLS = {"open", "read_csv", "read_pickle", "read_parquet", "read_sql", "read_json", "read_excel", "read_table",
                   "connect", "load", "loads", "to_pickle", "to_csv", "to_parquet", "to_sql"}
FORBIDDEN_IMPORTS = {"sqlite3", "pickle", "hoseqa.io", "hoseqa.pipeline", "hoseqa.calendar_qa", "hoseqa.rows",
                     "hoseqa.bands", "hoseqa.adjustment", "hoseqa.universe", "hosefeat", "hosemeta", "hoseevents"}
LEGACY_RELATIVE = {"io", "pipeline", "calendar_qa", "rows", "bands", "adjustment", "universe"}


@pytest.mark.parametrize("path", NEW_MODULES)
def test_new_modules_have_no_input_reads_or_legacy_full_sample_imports(path):
    src = (ROOT / path).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            assert name not in FORBIDDEN_CALLS, f"{path}: call to {name}"
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name not in FORBIDDEN_IMPORTS and not a.name.startswith(("hosemeta", "hosefeat", "hoseevents")), a.name
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in FORBIDDEN_IMPORTS, mod
            if node.level:
                assert mod not in LEGACY_RELATIVE and not {a.name for a in node.names} & LEGACY_RELATIVE, mod
    assert "adjusted_close" not in src
    assert "/home/" not in src and "outputs/" not in src


LEGACY_SHA256 = {   # archival Phase 3A.1 sources (commit 68e74e3) must stay byte-identical
    "hoseqa/calendar_qa.py": "04b94125f6d2d4e1f5b12f1dd3eaa13c8839310f0a9045bad232fe86d8b4dfba",
    "hoseqa/rows.py": "01f282c83bf6aeb1ef516169c6f317477198398d1ca8cd8ff237d3bd71d1875d",
    "hoseqa/pipeline.py": "650fd6f50e57c3b242962714f84a07dadc1b1dfc1bf893f1290cad210577d15b",
    "hoseqa/bands.py": "d547691b0f15846835f9b9bb4188194ac07f0f48c5c961f56e2587ad815ddcae",
    "hoseqa/adjustment.py": "24e367c98b0d428c71a13a384cd95d532a0a4828434a7aa786474a70abeabf25",
    "hoseqa/universe.py": "b23efba5cc64f86b96047ac537021f939e792abe686378017f176a551138d0b7",
    "hoseqa/io.py": "eab113ac75d9f442a079632aa37c6e4a072550ea099af9a6560826770cf5219a",
}


@pytest.mark.parametrize("path", sorted(LEGACY_SHA256))
def test_legacy_qa_sources_unchanged(path):
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == LEGACY_SHA256[path]
