#!/usr/bin/env python3
"""Frozen research-alignment audit, 2019-01-01 .. 2021-12-31 (requested 2026-10-30).

NOT a model-selection exercise: no model is trained, no threshold or scale is changed, no security is
selected by name. Everything is regenerated from frozen definitions and stored walk-forward outputs:

  retrospective/  Directional-change (DC) upswing catalogue with the Phase 1 scale grid exactly as frozen
                  (outputs/phase1b/events/dv_base/meta.json: 11 absolute log thresholds, 8 volatility multiples
                  of the point-in-time EWMA sigma, half-life 60, warm-up 20, same fallback). Trough (start) and
                  peak are RETROSPECTIVE; the confirmation date is the first session the move was observable.
                  Two path panels:
                    HOSE  research universe C (CafeF v1 + Phase 2A v2 PIT membership + 13 documented recovered
                          securities from EasyStock), as in Phase 2C.
                    HNX   EasyStock prices on symbol-days with HNX evidence (graded; see coverage/hnx_evidence.csv).
                  The PELT up-regime catalogue of Phase 1B (HOSE base universe) is copied as an appendix.
  pit/            Point-in-time scores ALREADY STORED by the walk-forward runs (each test year scored by a model
                  trained only on outcomes known before that year's cutoff minus a 22-session embargo):
                    P2B_main   Phase 2B main run (closed q10 hypothesis, universe v2, H 22/43/67/105/146)
                    P2C_C_q10  Phase 2C universe C, q10 target, H 22/43
                    P2C_C_rank Phase 2C universe C, continuous-rank target, H 22/43
                  plus per-date eligibility of every symbol on every observation session (missing predictions).
  outcomes/       Realised forward outcomes per observation (retrospective; kept apart from pit/).
  linkage/        Joins of retrospective events with the PIT scores at observation sessions up to confirmation,
                  top-decile picks with event / outcome flags (false positives), descriptive hit-rate tables.
  coverage/       Coverage by panel / year / symbol, exchange evidence, exclusion register.
No row dated 2024-01-01 or later is read (frames and ES inputs end 2023-12-29).
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); EXT = ROOT.parent / "ext"
from hoseevents import panel as P, kernels as K  # noqa: E402
from hosefeat import state as S  # noqa: E402
from hosemeta import vnx  # noqa: E402
OUT = ROOT / "outputs/audit_2019_2021"
for d in ("retrospective", "pit", "outcomes", "linkage", "coverage"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
W0, W1, HOLD = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31"), pd.Timestamp("2024-01-01")
T0 = time.time(); LOG = {"created_for": "research-alignment audit 2019-2021; frozen before any external benchmark list is seen"}
meta = json.load(open(ROOT / "outputs/phase1b/events/dv_base/meta.json"))
THETAS, KS = meta["thetas"], meta["ks"]; HL, WU = meta["vol_halflife"], meta["vol_warmup"]
LOG["scale_grid_source"] = {"file": "outputs/phase1b/events/dv_base/meta.json", "thetas": THETAS, "ks": KS, "vol_halflife": HL, "vol_warmup": WU}
p0 = json.load(open(ROOT / "outputs/phase0_qa_summary.json"))["hose_band_changepoint"]
BREAK = pd.Timestamp(p0["break_date"])
COLS = ["symbol", "date", "di", "close", "adjusted_close", "value_match", "ct_pct", "ret_log", "ret_span_sessions", "move_class",
        "usable_return", "is_traded", "f_nonhose_year", "qa_severity", "open"]

# ------------------------------------------------------------------ frames
FH = pd.read_parquet(ROOT / "outputs/phase2c/build/frame_C.parquet")
FH = FH[FH.date < HOLD].reset_index(drop=True)   # holdout rows dropped at load
assert FH.date.max() < HOLD
cal = np.sort(FH.date.unique()); cal_i = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))
es = pd.read_csv(EXT / "esall/EasyStock_ToanTT_DEN_2023.csv", dtype={"Ticker": str}, parse_dates=["Date"])
es = es.rename(columns=str.lower).rename(columns={"ticker": "symbol"}); es = es[(es.date < HOLD) & es.symbol.str.fullmatch(r"[A-Z0-9]{3}")]
es = es.sort_values(["symbol", "date"]).reset_index(drop=True)
es["pc"] = es.groupby("symbol").close.shift(1)
est = es[es.volume > 0].copy()
est["pc_tr"] = est.groupby("symbol").close.shift(1)
est["r"] = est.close / est.pc_tr - 1; est["year"] = est.date.dt.year
HNX_BAND = lambda d: np.where(pd.to_datetime(d) < BREAK, 0.07, 0.10)   # HNX band 7% before / 10% after 2013-01-16
# tick tolerance: one 100 VND step (0.1 in thousand-VND units) relative to the previous price; ES prices are adjusted,
# so the tolerance is approximate
est["beyond_hnx"] = est.r.abs() > HNX_BAND(est.date) + 0.1 / est.pc_tr + 0.005
fp = est.groupby(["symbol", "year"]).agg(traded=("r", "size"), beyond_hnx=("beyond_hnx", "sum")).reset_index()
fp["hnx_consistent"] = fp.beyond_hnx <= 2

# ------------------------------------------------------------------ HNX evidence (graded), symbol-day level
V = vnx.load_all()
vh = {rv: set(V[(V.vnx_exchange == "HNX") & (V.review == rv)].symbol) for rv in V.review.unique()}
rev_win = V.groupby("review")[["eff_start", "eff_end"]].first()
cf_syms = set(FH.symbol)
ev_rows = []
# (a) CafeF / recovered symbols on days the v2 membership marks as non-HOSE
nh = FH[FH.exch_status.str.startswith("nonHOSE") & (FH.date >= "2017-01-01")][["symbol", "date", "exch_status"]]
ver = pd.read_csv(ROOT / "metadata/exchange_records_verified.csv")
hnx_ver = set(ver[ver.spell_exchange == "HNX"].symbol)
lvl = np.where((nh.exch_status == "nonHOSE_verified") & nh.symbol.isin(hnx_ver), "A_HNX_verified_record",
               np.where(nh.exch_status == "nonHOSE_verified", "C_nonHOSE_verified_exchange_unspecified", "C_nonHOSE_inferred_HNX_or_UPCoM"))
ev_rows.append(pd.DataFrame({"symbol": nh.symbol.to_numpy(), "date": nh.date.to_numpy(), "hnx_evidence": lvl}))
# (b) symbols outside CafeF: VNX Allshare HNX listing bracketing the window, or one review + consistent fingerprint
others = sorted(set(est.symbol) - cf_syms)
both = vh["2018-01"] & vh["2022-04"]
for s in others:
    yrs = fp[(fp.symbol == s)].set_index("year")
    if s in both:
        a, b = pd.Timestamp(rev_win.loc["2018-01", "eff_start"]), pd.Timestamp(rev_win.loc["2022-04", "eff_end"])
        cons = {y: bool(yrs.hnx_consistent.get(y, False)) for y in range(a.year, b.year + 1)}
        lev = "A_HNX_vnx_2018_and_2022"
    elif s in vh["2018-01"] or s in vh["2022-04"]:
        rv = "2018-01" if s in vh["2018-01"] else "2022-04"
        a, b = pd.Timestamp(rev_win.loc[rv, "eff_start"]), pd.Timestamp(rev_win.loc[rv, "eff_end"])
        cons = {}
        # extend year by year toward 2019-2021 while the fingerprint stays HNX-consistent
        ys = list(range(a.year, 2022)) if rv == "2018-01" else list(range(b.year, 2018, -1))
        for y in ys:
            if bool(yrs.hnx_consistent.get(y, False)):
                cons[y] = True
            else:
                break
        if cons:
            a = min(a, pd.Timestamp(f"{min(cons)}-01-01")); b = max(b, pd.Timestamp(f"{max(cons)}-12-31"))
        lev = f"B_HNX_vnx_{rv}_only_plus_fingerprint"
    else:
        continue
    g = est[(est.symbol == s) & (est.date >= a) & (est.date <= b)]
    g = g[g.year.map(lambda y: cons.get(y, False))]
    if len(g):
        ev_rows.append(pd.DataFrame({"symbol": s, "date": g.date.to_numpy(), "hnx_evidence": lev}))
EVH = pd.concat(ev_rows, ignore_index=True).drop_duplicates(["symbol", "date"])
# HNX frame from ES on the CafeF calendar (all ES traded rows of these symbols; universe = evidence days)
hs = set(EVH.symbol)
R = est[est.symbol.isin(hs) & est.date.isin(cal_i.index) & (est.date >= "2009-10-28")].copy()
R["di"] = cal_i.reindex(R.date).to_numpy().astype(np.int32)
R = R.sort_values(["symbol", "date"]).reset_index(drop=True)
pc = R.groupby("symbol").close.shift(1); pdi = R.groupby("symbol").di.shift(1)
R["ret_log"] = np.log(R.close / pc); R["ret_span_sessions"] = (R.di - pdi).fillna(0).astype(np.int32)
lim = (1 + HNX_BAND(R.date)) ** np.maximum(R.ret_span_sessions, 1) - 1 + 0.1 / pc + 0.005
beyond = (np.expm1(R.ret_log).abs() > lim) & R.ret_log.notna()
R["move_class"] = np.where(R.ret_log.isna(), 4, np.where(beyond, 5, 0)).astype(np.int8)
R["ret_log"] = np.where(R.move_class == 4, np.nan, R.ret_log)
R["usable_return"] = R.move_class == 0
R["ct_pct"] = (R.close / pc - 1) * 100
R["value_match"] = (R.close * R.volume / 1e6).round(2)
R["is_traded"] = True; R["f_nonhose_year"] = False; R["qa_severity"] = 0; R["adjusted_close"] = R.close
R = R.merge(EVH, on=["symbol", "date"], how="left")
R["in_universe"] = R.hnx_evidence.notna()
FX = R[COLS + ["in_universe", "hnx_evidence"]].reset_index(drop=True)
LOG["hnx_frame"] = {"symbols": int(FX.symbol.nunique()), "rows": len(FX), "evidence_rows": FX.hnx_evidence.value_counts().to_dict(),
                    "beyond_band_rows_in_evidence": int(((FX.move_class == 5) & FX.in_universe).sum())}
print("frames", LOG["hnx_frame"], round(time.time() - T0), flush=True)


# ------------------------------------------------------------------ DC detection (frozen kernel and grid)
def detect(F, panel_name, band_fn, ev_col):
    p = P.build_panel(F, "pit_universe", end=HOLD, pit_flag=pd.Series(~F.in_universe.to_numpy(bool)))
    st = P.strata(p, F)
    d = p.df; di = d.di.to_numpy(np.int64); seg = p.seg; fr = d.frame_row.to_numpy()
    sig = P.pit_vol(p, halflife=HL, warmup=WU)
    day_med = pd.Series(sig).groupby(di).transform("median").to_numpy()
    sig_f = np.where(np.isnan(sig), day_med, sig); sig_f = np.where(np.isnan(sig_f), np.nanmedian(sig), sig_f)
    x = pd.Series(p.r).groupby(seg).cumsum().to_numpy()
    edge = band_fn(d.date)
    lim_thr = np.log1p(edge - 0.0015)
    upday = (p.r >= lim_thr).astype(np.int64); cu = np.cumsum(upday)
    seg_last = pd.Series(np.arange(len(d))).groupby(seg).transform("max").to_numpy()
    last_date = d.date.to_numpy()[seg_last]
    close = F.close.to_numpy(); evid = F[ev_col].to_numpy() if ev_col else None
    out = []
    for kind, scs in (("abs", THETAS), ("vol", KS)):
        for s in scs:
            th = np.full(len(d), float(s)) if kind == "abs" else s * sig_f
            tr, cf, pk, ec = K.dc_upswings(x, seg, th)
            A = x[pk] - x[tr]; ac = x[cf] - x[tr]
            cens = ec < 0
            end_reason = np.where(~cens, "", np.where(last_date[tr] >= np.datetime64("2023-12-29"), "research_end_2023-12-29", "path_segment_end"))
            e = pd.DataFrame({
                "panel": panel_name, "scale_kind": kind, "scale": float(s), "symbol": d.symbol.values[tr],
                "start_trough_date": d.date.values[tr], "confirm_date": d.date.values[cf], "peak_date": d.date.values[pk],
                "end_confirm_date": np.where(cens, np.datetime64("NaT"), d.date.values[np.maximum(ec, 0)]),
                "peak_status": np.where(cens, "provisional_swing_not_ended", "final"), "censor_reason": end_reason,
                "sessions_start_to_confirm": di[cf] - di[tr], "sessions_confirm_to_peak": di[pk] - di[cf], "sessions_start_to_peak": di[pk] - di[tr],
                "amp_log_total": A, "amp_log_at_confirm": ac, "amp_log_after_confirm": x[pk] - x[cf],
                "ret_total_pct": np.expm1(A) * 100, "ret_at_confirm_pct": np.expm1(ac) * 100, "ret_confirm_to_peak_pct": np.expm1(x[pk] - x[cf]) * 100,
                "fraction_completed_at_confirm_log": np.where(A > 0, ac / A, np.nan),
                "fraction_completed_at_confirm_price": np.where(A > 0, np.expm1(ac) / np.expm1(A), np.nan),
                "threshold_log_at_confirm": th[cf], "sigma_pit_at_confirm": sig[cf], "sigma_fallback_used": np.isnan(sig[cf]),
                "limit_up_days_start_to_peak": cu[pk] - cu[tr], "limit_up_days_start_to_confirm": cu[cf] - cu[tr],
                "close_at_start": close[fr[tr]], "close_at_confirm": close[fr[cf]], "close_at_peak": close[fr[pk]],
                "regime_at_start": st.regime.values[tr], "liquidity_tercile_at_start": st.liq.values[tr],
                "di_start": di[tr], "di_confirm": di[cf], "di_peak": di[pk]})
            if evid is not None:
                e["exchange_evidence_at_start"] = evid[fr[tr]]; e["exchange_evidence_at_confirm"] = evid[fr[cf]]
            out.append(e)
    E = pd.concat(out, ignore_index=True)
    return E, p, st


EH, pH, _ = detect(FH.assign(_ev=np.where(FH.in_universe, FH.exch_status, "outside_universe")), "HOSE", lambda d: np.where(pd.to_datetime(d) < BREAK, 0.05, 0.07), "_ev")
EH["price_basis"] = np.where(EH.symbol.isin(pd.read_csv(ROOT / "metadata/recovered_hose_spells.csv").symbol), "EasyStock_adjusted_close", "CafeF_raw_close")
EX, pX, _ = detect(FX, "HNX", HNX_BAND, "hnx_evidence")
EX["price_basis"] = "EasyStock_adjusted_close"
E = pd.concat([EH, EX], ignore_index=True)
inw = lambda c: (E[c] >= W0) & (E[c] <= W1)
E = E[inw("start_trough_date") | inw("confirm_date")].copy()
E["window_basis"] = np.where(inw("start_trough_date") & inw("confirm_date"), "start_and_confirm_in_window",
                             np.where(inw("start_trough_date"), "start_in_window_confirm_after", "confirm_in_window_start_before"))
E["scale_label"] = np.where(E.scale_kind == "abs", "abs_" + E.scale.map(lambda v: f"{v:g}"), "vol_k" + E.scale.map(lambda v: f"{v:g}"))
E["event_id"] = E.panel + "|" + E.scale_label + "|" + E.symbol + "|" + pd.to_datetime(E.start_trough_date).dt.strftime("%Y-%m-%d")
assert E.event_id.is_unique
E = E.sort_values(["panel", "scale_kind", "scale", "symbol", "start_trough_date"]).reset_index(drop=True)
E.to_parquet(OUT / "retrospective/dc_events_2019_2021.parquet", index=False)
E.drop(columns=["di_start", "di_confirm", "di_peak"]).to_csv(OUT / "retrospective/dc_events_2019_2021.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
LOG["events"] = {"rows": len(E), "by_panel_scale": {f"{a}|{b}": int(v) for (a, b), v in E.groupby(["panel", "scale_label"]).size().items()},
                 "symbols_by_panel": E.groupby("panel").symbol.nunique().to_dict()}
pel = pd.read_parquet(ROOT / "outputs/phase1b/events/dv_base/events_pelt_real.parquet")
pel = pel[(pel.up) & (((pel.start_date >= W0) & (pel.start_date <= W1)))]
pel.assign(source="Phase 1B PELT mean-shift up-regimes, HOSE base universe (Phase 0 year-level non-HOSE exclusion); start/end are retrospective, no observable confirmation date").to_csv(OUT / "retrospective/appendix_pelt_up_regimes_2019_2021.csv", index=False)
print("events", len(E), round(time.time() - T0), flush=True)

# ------------------------------------------------------------------ PIT scores (stored) and outcomes
RUNS = {"P2B_main": (ROOT / "outputs/phase2b/eval/main/scores.parquet", ROOT / "outputs/phase2b/build/obs_v2.parquet", "v2 (CafeF)", "q10 classification", True),
        "P2C_C_q10": (ROOT / "outputs/phase2c/eval/C_q10/scores.parquet", ROOT / "outputs/phase2c/build/obs_C.parquet", "C (CafeF + recovered)", "q10 classification", False),
        "P2C_C_rank": (ROOT / "outputs/phase2c/eval/C_rank/scores.parquet", ROOT / "outputs/phase2c/build/obs_C.parquet", "C (CafeF + recovered)", "continuous rank (ridge / HGB regression)", False)}
MODELS = ["lr_full", "lr_baseline", "hgb_full", "hgb_baseline", "single_momentum_rel67", "single_momentum_rel22", "single_reversal_rel6",
          "single_market_beta", "single_liquidity_rank", "single_sector_momentum", "single_volatility"]
PITS = {}
oc_cols = lambda Hs: ["symbol", "date", "di", "year", "exch_status"] + [f"{p_}_{H}" for H in Hs for p_ in ("fwd", "fwd_rank", "fwd_mktrel", "leader_q10", "leader_q20", "mfe", "mae", "censor", "known_date")]
for run, (sp, op, univ, target, with_price) in RUNS.items():
    SC = pd.read_parquet(sp); SC = SC[SC.Y.isin([2019, 2020, 2021])]
    Hs = sorted(SC.H.unique())
    ob = pd.read_parquet(op, columns=oc_cols(Hs))
    parts = []
    for H, g in SC.groupby("H"):
        o = ob.loc[g.row.to_numpy(), ["symbol", "date", "di", "exch_status"]].reset_index(drop=True)
        t = pd.concat([o, g[["H", "Y"] + MODELS].reset_index(drop=True)], axis=1)
        t["n_scored_on_date"] = t.groupby("di").symbol.transform("size")
        for m in MODELS:
            t[f"{m}__pct"] = t.groupby("di")[m].rank(pct=True)
        parts.append(t)
    T = pd.concat(parts, ignore_index=True).rename(columns={"Y": "fold_test_year"})
    T.insert(0, "run", run)
    T.to_parquet(OUT / f"pit/pit_scores_{run}.parquet", index=False)
    PITS[run] = T
    oo = ob[ob.year.isin([2019, 2020, 2021])]
    oo.to_parquet(OUT / f"outcomes/forward_outcomes_{run}_universe.parquet", index=False)
    LOG.setdefault("pit_runs", {})[run] = {"scores_file": str(sp.relative_to(ROOT)), "obs_file": str(op.relative_to(ROOT)), "universe": univ, "target": target,
                                           "raw_price_feature_in_baseline": with_price, "horizons": [int(h) for h in Hs], "rows": len(T),
                                           "dates": int(T.di.nunique()), "symbols": int(T.symbol.nunique()), "score_sha256": hashlib.sha256(sp.read_bytes()).hexdigest()}
print("pit", round(time.time() - T0), flush=True)

# ------------------------------------------------------------------ eligibility grid (missing predictions)
D_inu = pd.Series(FH.in_universe.to_numpy())
pD, Dd, _ = S.build_daily(FH, D_inu)
obs_di = [int(v) for v in np.arange(len(cal)) if v % 5 == 0 and W0 <= pd.Timestamp(cal[v]) <= W1]
key = lambda a, b: pd.MultiIndex.from_arrays([a, b])
fr_idx = pd.Series(np.arange(len(FH)), index=key(FH.symbol, FH.di))
dd_idx = pd.Series(np.arange(len(Dd)), index=key(Dd.symbol, Dd.di))
hose_syms = sorted(FH[(FH.date >= W0) & (FH.date <= W1)].symbol.unique())
hnx_syms = sorted(FX[FX.in_universe & (FX.date >= W0) & (FX.date <= W1)].symbol.unique())
grid = pd.DataFrame([(s, d_) for s in hose_syms for d_ in obs_di], columns=["symbol", "di"])
grid["date"] = cal[grid.di.to_numpy()]
fi = fr_idx.reindex(key(grid.symbol, grid.di)).to_numpy(); has = ~np.isnan(fi); fi0 = np.nan_to_num(fi).astype(int)
ddi = dd_idx.reindex(key(grid.symbol, grid.di)).to_numpy(); hasd = ~np.isnan(ddi); dd0 = np.nan_to_num(ddi).astype(int)
inu = FH.in_universe.to_numpy()[fi0]; trd = FH.is_traded.to_numpy()[fi0]; stt = FH.exch_status.to_numpy()[fi0]
hist = Dd.hist_rows.to_numpy()[dd0]; sg = Dd.sigma_pit.to_numpy()[dd0]
first_seen = FH.groupby("symbol").date.min(); last_seen = FH.groupby("symbol").date.max()
reason = np.select(
    [~has & (grid.date < grid.symbol.map(first_seen)), ~has & (grid.date > grid.symbol.map(last_seen)), ~has,
     has & ~inu, has & ~trd, has & ~hasd, hasd & (hist < max(S.LOOKBACKS)), hasd & np.isnan(sg)],
    ["before_first_record", "after_last_record", "no_record_on_session", "outside_HOSE_universe:" + pd.Series(stt).astype(str),
     "not_traded", "return_unusable_or_path_break", "insufficient_history_lt146", "sigma_warmup"], default="eligible")
grid["hose_eligibility"] = reason
for run, T in PITS.items():
    sc = T[T.H == T.H.min()][["symbol", "di"]].drop_duplicates().assign(x=True).set_index(["symbol", "di"]).x
    grid[f"scored_{run}"] = sc.reindex(key(grid.symbol, grid.di)).fillna(False).to_numpy(bool)
grid["recovered_security"] = grid.symbol.isin(pd.read_csv(ROOT / "metadata/recovered_hose_spells.csv").symbol)
# why an eligible session carries no stored prediction (per run, at its shortest horizon)
for run, (sp, op, *_r) in RUNS.items():
    Hmin = int(PITS[run].H.min())
    ob = pd.read_parquet(op, columns=["symbol", "di", f"censor_{Hmin}"]).drop_duplicates(["symbol", "di"]).set_index(["symbol", "di"])[f"censor_{Hmin}"]
    cz = ob.reindex(key(grid.symbol, grid.di)).to_numpy()
    sc_ = grid[f"scored_{run}"].to_numpy()
    grid[f"missing_reason_{run}"] = np.select(
        [sc_, grid.hose_eligibility.to_numpy().astype(str) != "eligible", pd.isna(cz) & grid.recovered_security.to_numpy(), pd.Series(cz).fillna("").to_numpy() != ""],
        ["", grid.hose_eligibility.to_numpy(), "recovered_security_not_in_this_run_universe",
         ("eligible_but_engine_scores_only_rows_with_known_outcome:" + pd.Series(cz).fillna("").astype(str)).to_numpy()], default="unexplained")
gx = pd.DataFrame([(s, d_) for s in hnx_syms for d_ in obs_di], columns=["symbol", "di"]); gx["date"] = cal[gx.di.to_numpy()]
ex_idx = pd.Series(FX.hnx_evidence.to_numpy(), index=key(FX.symbol, FX.di))
gx["hose_eligibility"] = "HNX_panel_symbol:model_universe_is_HOSE_only"
gx["hnx_evidence_on_session"] = ex_idx[~ex_idx.index.duplicated()].reindex(key(gx.symbol, gx.di)).to_numpy()
for run in PITS:
    gx[f"scored_{run}"] = False; gx[f"missing_reason_{run}"] = "HNX_panel_symbol:model_universe_is_HOSE_only"
G = pd.concat([grid.assign(panel="HOSE"), gx.assign(panel="HNX", recovered_security=False)], ignore_index=True)
G.to_parquet(OUT / "pit/eligibility_grid_obs_sessions.parquet", index=False)
chk = G[(G.panel == "HOSE") & (G.hose_eligibility == "eligible")]
LOG["eligibility"] = {"obs_sessions": len(obs_di), "grid_rows": len(G), "hose_reason_counts": G[G.panel == "HOSE"].hose_eligibility.str.split(":").str[0].value_counts().to_dict(),
                      "eligible_but_not_scored_P2C_C_q10": int((~chk.scored_P2C_C_q10).sum()),
                      "missing_reason_counts": {run: G[f"missing_reason_{run}"].str.split(":").str[0].value_counts().to_dict() for run in PITS}, "scored_but_not_eligible_P2C_C_q10": int((G.scored_P2C_C_q10 & (G.hose_eligibility != "eligible")).sum())}
print("grid", LOG["eligibility"], round(time.time() - T0), flush=True)

# ------------------------------------------------------------------ linkage: events x PIT scores up to confirmation
obs_arr = np.array(obs_di)
EL = E[["event_id", "panel", "symbol", "scale_label", "di_start", "di_confirm"]].copy()
# observation sessions: last one <= start, and every one in (start, confirm]
i0 = np.searchsorted(obs_arr, EL.di_start.to_numpy(), side="right") - 1
rows = []
for k_, (eid, pnl, sym, sl, a, c) in enumerate(EL.itertuples(index=False)):
    lo = i0[k_]
    hi = np.searchsorted(obs_arr, c, side="right") - 1
    for j in range(max(lo, 0), hi + 1):
        rows.append((eid, obs_arr[j], "at_or_before_start" if obs_arr[j] <= a else "start_to_confirm"))
L = pd.DataFrame(rows, columns=["event_id", "di", "obs_position"])
L = L.merge(EL[["event_id", "panel", "symbol", "di_start", "di_confirm"]], on="event_id")
L["obs_date"] = cal[L.di.to_numpy()]
L["sessions_obs_to_confirm"] = L.di_confirm - L.di
L["sessions_start_to_obs"] = L.di - L.di_start
gi = G.drop_duplicates(["symbol", "di"]).set_index(["symbol", "di"])
L["eligibility_status"] = gi.hose_eligibility.reindex(key(L.symbol, L.di)).to_numpy()
L.loc[L.panel == "HNX", "eligibility_status"] = "HNX_panel_symbol:model_universe_is_HOSE_only"
LP = []
for run, T in PITS.items():
    for H, g in T.groupby("H"):
        pc_cols = [f"{m}__pct" for m in MODELS]
        gg = g.set_index(["symbol", "di"])[pc_cols + ["n_scored_on_date"]]
        x_ = gg.reindex(key(L.symbol, L.di)).reset_index(drop=True)
        LP.append(pd.concat([L[["event_id", "obs_date", "obs_position", "sessions_obs_to_confirm", "sessions_start_to_obs", "eligibility_status"]].reset_index(drop=True),
                             x_], axis=1).assign(run=run, H=int(H), scored=x_.n_scored_on_date.notna().to_numpy()))
LP = pd.concat(LP, ignore_index=True)
LP.to_parquet(OUT / "linkage/event_pit_scores_to_confirmation.parquet", index=False)
# per event x run x H: was the stock ever scored before confirmation; best decile reached; status if never scored
summ_ev = LP.groupby(["event_id", "run", "H"]).agg(n_obs_sessions=("obs_date", "size"), n_scored=("scored", "sum"),
                                                  lr_full_pct_max_to_confirm=("lr_full__pct", "max"), hgb_full_pct_max_to_confirm=("hgb_full__pct", "max"),
                                                  lr_baseline_pct_max_to_confirm=("lr_baseline__pct", "max"), hgb_baseline_pct_max_to_confirm=("hgb_baseline__pct", "max"),
                                                  first_status=("eligibility_status", "first")).reset_index()
pre = LP[LP.obs_position == "at_or_before_start"].groupby(["event_id", "run", "H"])[["lr_full__pct", "hgb_full__pct", "lr_baseline__pct", "hgb_baseline__pct"]].first()
pre.columns = [c.replace("__pct", "_pct_at_or_before_start") for c in pre.columns]
summ_ev = summ_ev.merge(pre.reset_index(), on=["event_id", "run", "H"], how="left")
summ_ev["never_scored_before_confirm"] = summ_ev.n_scored == 0
summ_ev.to_parquet(OUT / "linkage/event_prediction_summary.parquet", index=False)
summ_ev["panel"] = summ_ev.event_id.str.split("|").str[0]
LOG["linkage"] = {"rows": len(LP), "events_never_scored_share_by_run_panel": {f"{a}|{b}": float(v) for (a, b), v in summ_ev.groupby(["run", "panel"]).never_scored_before_confirm.mean().round(4).items()}}
print("linkage", LOG["linkage"], round(time.time() - T0), flush=True)

# ------------------------------------------------------------------ top-decile picks, outcomes and event flags (false positives)
EHw = pd.concat([EH, ]).copy()          # all HOSE events (not only window) so forward windows near 2021-12 are complete
EHw["scale_label"] = np.where(EHw.scale_kind == "abs", "abs_" + EHw.scale.map(lambda v: f"{v:g}"), "vol_k" + EHw.scale.map(lambda v: f"{v:g}"))
scl = list(EHw.scale_label.drop_duplicates())
conf_by = {sl: EHw[EHw.scale_label == sl].groupby("symbol").di_confirm.apply(lambda v: np.sort(v.to_numpy())).to_dict() for sl in scl}
picks_all, hit_rows = [], []
for run, T in PITS.items():
    oo = pd.read_parquet(OUT / f"outcomes/forward_outcomes_{run}_universe.parquet").set_index(["symbol", "di"])
    for H, g in T.groupby("H"):
        g = g.reset_index(drop=True)
        flags = {}
        for sl in scl:
            cb = conf_by[sl]
            f = np.zeros(len(g), bool)
            for sym, idx in g.groupby("symbol").indices.items():
                arr = cb.get(sym)
                if arr is None:
                    continue
                t = g.di.to_numpy()[idx]
                f[idx] = np.searchsorted(arr, t + H, side="right") > np.searchsorted(arr, t, side="right")
            flags[f"confirm_within_H__{sl}"] = f
        Fl = pd.DataFrame(flags)
        oc = oo.reindex(key(g.symbol, g.di))[[f"fwd_{H}", f"fwd_rank_{H}", f"fwd_mktrel_{H}", f"leader_q10_{H}", f"mae_{H}", f"censor_{H}"]].reset_index(drop=True)
        oc.columns = ["fwd_log", "fwd_rank", "fwd_mktrel", "leader_q10", "mae", "censor"]
        base = pd.concat([g[["symbol", "date", "di"]], oc, Fl], axis=1)
        for m in MODELS:
            top = (g[f"{m}__pct"] > 0.9).to_numpy()
            pk_ = base[top].assign(run=run, H=int(H), model=m, pct=g.loc[top, f"{m}__pct"].to_numpy())
            picks_all.append(pk_)
            for sl in scl:
                c = f"confirm_within_H__{sl}"
                hit_rows.append({"run": run, "H": int(H), "model": m, "scale": sl, "n_picks": int(top.sum()), "n_obs": len(g),
                                 "pick_hit_share": float(base.loc[top, c].mean()), "base_rate_all_scored": float(base[c].mean()),
                                 "false_positive_share": float(1 - base.loc[top, c].mean())})
            hit_rows.append({"run": run, "H": int(H), "model": m, "scale": "label_leader_q10", "n_picks": int(top.sum()), "n_obs": len(g),
                             "pick_hit_share": float(base.loc[top, "leader_q10"].mean()), "base_rate_all_scored": float(base.leader_q10.mean()),
                             "false_positive_share": float(1 - base.loc[top, "leader_q10"].mean())})
PK = pd.concat(picks_all, ignore_index=True)
PK.to_parquet(OUT / "linkage/top_decile_picks_with_outcomes.parquet", index=False)
HT = pd.DataFrame(hit_rows); HT["lift"] = HT.pick_hit_share / HT.base_rate_all_scored
HT.to_csv(OUT / "linkage/top_decile_hit_rates_descriptive.csv", index=False)
print("picks", len(PK), round(time.time() - T0), flush=True)

# ------------------------------------------------------------------ coverage and exclusions
cov = []
for nm, F_ in (("HOSE", FH), ("HNX", FX)):
    f = F_[(F_.date >= W0) & (F_.date <= W1)]
    g = f.groupby([f.symbol, f.date.dt.year]).agg(rows=("di", "size"), traded=("is_traded", "sum"), in_universe=("in_universe", "sum"),
                                                  usable_in_universe=("usable_return", lambda v: int((v & f.loc[v.index, "in_universe"]).sum()))).reset_index()
    g = g.rename(columns={"date": "year"}); g["panel"] = nm
    cov.append(g)
C_ = pd.concat(cov, ignore_index=True); C_.to_csv(OUT / "coverage/coverage_symbol_year.csv", index=False)
C_.groupby(["panel", "year"]).agg(symbols=("symbol", "nunique"), symbols_in_universe=("in_universe", lambda v: int((v > 0).sum())), rows=("rows", "sum"),
                                  in_universe_rows=("in_universe", "sum"), usable_rows=("usable_in_universe", "sum")).reset_index().to_csv(OUT / "coverage/coverage_by_panel_year.csv", index=False)
EVH.assign(year=pd.to_datetime(EVH.date).dt.year).groupby(["symbol", "hnx_evidence", "year"]).size().rename("sessions").reset_index().to_csv(OUT / "coverage/hnx_evidence.csv", index=False)
fp.to_csv(OUT / "coverage/es_symbol_year_band_fingerprint.csv", index=False)
in_win = est[(est.date >= W0) & (est.date <= W1)]
all_es = set(in_win.symbol)
excl = []
for s in sorted(all_es - cf_syms - hs):
    excl.append({"symbol": s, "category": "EasyStock symbol without HOSE or HNX evidence in 2019-2021 (UPCoM, unlisted or unknown exchange)", "action": "excluded from both panels"})
qa = json.load(open(ROOT / "outputs/phase2c/es_qa/es_qa_summary.json"))
for s in qa["non_cafef_hose_like_candidates (heuristic, not added)"]:
    excl.append({"symbol": s, "category": "HOSE-like price-band fingerprint, no documentary HOSE evidence", "action": "not added to HOSE panel (may appear in HNX panel only if VNX lists it on HNX)"})
for s in ("CLG", "HLG", "KHA"):
    excl.append({"symbol": s, "category": "known HOSE security with no usable data in CafeF or EasyStock for its HOSE period", "action": "missing (survivorship gap)"})
for s in qa["coverage_480"]["cafef_symbols_absent_in_es"]:
    excl.append({"symbol": s, "category": "CafeF symbol absent from EasyStock", "action": "HOSE periods covered by CafeF; any non-HOSE (HNX) period of this symbol is not covered"})
nh_cov = FH[FH.exch_status.str.startswith("nonHOSE") & (FH.date >= W0) & (FH.date <= W1)].groupby("symbol").size()
for s, n in nh_cov.items():
    excl.append({"symbol": s, "category": f"CafeF symbol on non-HOSE sessions in window ({n} CafeF rows)",
                 "action": "excluded from HOSE panel; included in HNX panel from EasyStock" if s in hs else "excluded from HOSE panel; no EasyStock data -> not covered"})
pd.DataFrame(excl).to_csv(OUT / "coverage/exclusion_register.csv", index=False)
LOG["coverage"] = {"es_symbols_in_window": len(all_es), "hnx_panel_symbols_in_window": len(hnx_syms), "hose_panel_symbols_in_window": int(FH[(FH.date >= W0) & (FH.date <= W1) & FH.in_universe].symbol.nunique()),
                   "excluded_es_symbols_no_evidence": int(sum(1 for e_ in excl if e_["category"].startswith("EasyStock symbol without")))}
json.dump(LOG, open(OUT / "build_log.json", "w"), indent=1, default=str)
print("done", round(time.time() - T0), flush=True)
