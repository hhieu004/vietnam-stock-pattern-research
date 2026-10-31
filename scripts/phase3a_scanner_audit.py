#!/usr/bin/env python3
"""Phase 3A historical scanner audit on the HOSE/HNX universe X (scheduled every 5th session, test years 2012-2023).

Inputs: frame_X / obs_X (phase3a_build.py), walk-forward scores of X_rank_pe (phase3a_engine.py: frozen Phase 2C rank
specification refit fold by fold, no tuning). Outputs in outputs/phase3a/scanner_audit/, kept in separate files:
  rankings.parquet          every scored stock on every scheduled date: scores, within-date percentiles, exchange, tier
  missing_predictions.parquet  every symbol with a frame record near the date but no score, with the reason
  outcomes.parquet          realised outcomes (retrospective; joined by key only)
  dc_events_X.parquet       DC upswing catalogue on the X paths (frozen Phase 1 scale grid) for false-positive flags
  top_decile_with_outcomes.parquet, summary tables
Also checks that every score could have been produced on its date (feature truncation test is in tests/test_phase3a.py).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hoseevents import panel as P, kernels as K  # noqa: E402
from hosefeat import state as S, kern as KK  # noqa: E402
B = ROOT / "outputs/phase3a/build"; OUT = ROOT / "outputs/phase3a/scanner_audit"; OUT.mkdir(parents=True, exist_ok=True)
RUN = sys.argv[1] if len(sys.argv) > 1 else "X_rank_pe"
MODELS = ["lr_full", "hgb_full", "lr_baseline", "hgb_baseline", "single_momentum_rel67", "single_sector_momentum", "single_liquidity_rank", "single_volatility", "single_market_beta"]
LOG = {"run": RUN}
F = pd.read_parquet(B / "frame_X.parquet")
ob = pd.read_parquet(B / "obs_X.parquet")
SC = pd.read_parquet(ROOT / f"outputs/phase3a/eval/{RUN}/scores.parquet")
cal = np.sort(F.date.unique())
# ---------------- rankings (PIT) ----------------
key = ["symbol", "date", "di", "exchange_at_t", "tier_at_t", "recovered", "liq_67"]
parts = []
for H, s in SC.groupby("H"):
    o = ob.loc[s.row.to_numpy(), key].reset_index(drop=True)
    t = pd.concat([o, s.reset_index(drop=True)[["H", "Y", "label_known"] + [m for m in MODELS if m in s.columns]]], axis=1)
    t["n_scored_on_date"] = t.groupby("di").symbol.transform("size")
    for m in MODELS:
        if m in t.columns:
            t[f"{m}__pct"] = t.groupby("di")[m].rank(pct=True)
    parts.append(t)
RK = pd.concat(parts, ignore_index=True).rename(columns={"Y": "fold_test_year"})
assert (pd.to_datetime(RK.date).dt.year == RK.fold_test_year).all()
RK.drop(columns=["label_known"]).to_parquet(OUT / "rankings.parquet", index=False)
LOG["rankings"] = {"rows": len(RK), "dates": int(RK.di.nunique()), "symbols": int(RK.symbol.nunique()),
                   "by_exchange": RK[RK.H == RK.H.min()].exchange_at_t.value_counts().to_dict()}
# every observation of the test years received a score (prediction eligibility)
ty = ob[ob.year.isin(SC.Y.unique())]
LOG["every_observation_scored"] = {int(H): bool(len(ty) == (SC.H == H).sum()) for H in SC.H.unique()}
# ---------------- missing predictions ----------------
obs_di = np.sort(ob.di.unique()); obs_di = obs_di[np.isin(cal[obs_di].astype("datetime64[Y]").astype(int) + 1970, SC.Y.unique())]
p, D, _ = S.build_daily(F, pd.Series(F.in_universe.to_numpy()))
first = F.groupby("symbol").di.min(); last = F.groupby("symbol").di.max()
grid = []
fr_idx = pd.Series(np.arange(len(F)), index=pd.MultiIndex.from_arrays([F.symbol, F.di]))
dd_idx = pd.Series(np.arange(len(D)), index=pd.MultiIndex.from_arrays([D.symbol, D.di]))
scored = set(zip(RK[RK.H == RK.H.min()].symbol, RK[RK.H == RK.H.min()].di))
for s in F.symbol.unique():
    ds = obs_di[(obs_di >= first[s]) & (obs_di <= last[s])]
    if not len(ds):
        continue
    grid.append(pd.DataFrame({"symbol": s, "di": ds}))
G = pd.concat(grid, ignore_index=True)
fi = fr_idx.reindex(pd.MultiIndex.from_arrays([G.symbol, G.di])).to_numpy(); has = ~np.isnan(fi); f0 = np.nan_to_num(fi).astype(int)
dk = dd_idx.reindex(pd.MultiIndex.from_arrays([G.symbol, G.di])).to_numpy(); hasd = ~np.isnan(dk); d0 = np.nan_to_num(dk).astype(int)
exch = F.exch.to_numpy()[f0]; trd = F.is_traded.to_numpy()[f0]
G["scored"] = [(a, b) in scored for a, b in zip(G.symbol, G.di)]
G["reason"] = np.select([G.scored, ~has, has & (exch == "OUT"), has & ~trd, has & ~hasd, hasd & (D.hist_rows.to_numpy()[d0] < max(S.LOOKBACKS)), hasd & np.isnan(D.sigma_pit.to_numpy()[d0])],
                        ["scored", "no_record_on_session (suspended / not traded / no data)", "exchange_not_HOSE_or_evidenced_HNX (UPCoM, unknown, pre-listing)", "not_traded",
                         "return_unusable_path_break", "insufficient_history_lt146", "sigma_warmup"], default="unexplained")
G["date"] = cal[G.di.to_numpy()]
G["exchange_on_session"] = np.where(has, exch, "")
G[~G.scored].to_parquet(OUT / "missing_predictions.parquet", index=False)
LOG["missing_predictions"] = {"symbol_sessions": len(G), "scored": int(G.scored.sum()), "reasons": G[~G.scored].reason.value_counts().to_dict()}
# ---------------- outcomes (separate) ----------------
oc_cols = ["symbol", "date", "di"] + [f"{p_}_{H}" for H in sorted(SC.H.unique()) for p_ in ("fwd", "fwd_rank", "fwd_mktrel", "leader_q10", "mfe", "mae", "censor", "known_date", "ffw")]
OC = ob[ob.year.isin(SC.Y.unique())][oc_cols]
OC.to_parquet(OUT / "outcomes.parquet", index=False)
# ---------------- DC events on X paths (frozen Phase 1 grid) ----------------
meta = json.load(open(ROOT / "outputs/phase1b/events/dv_base/meta.json"))
d = p.df; di = d.di.to_numpy(np.int64); seg = p.seg
sig = P.pit_vol(p, halflife=meta["vol_halflife"], warmup=meta["vol_warmup"])
dm = pd.Series(sig).groupby(di).transform("median").to_numpy(); sf = np.where(np.isnan(sig), dm, sig); sf = np.where(np.isnan(sf), np.nanmedian(sig), sf)
x = pd.Series(p.r).groupby(seg).cumsum().to_numpy()
ev = []
for kind, scs in (("abs", meta["thetas"]), ("vol", meta["ks"])):
    for sc in scs:
        th = np.full(len(d), float(sc)) if kind == "abs" else sc * sf
        tr, cf, pk, ec = K.dc_upswings(x, seg, th)
        ev.append(pd.DataFrame({"scale_label": (f"abs_{sc:g}" if kind == "abs" else f"vol_k{sc:g}"), "symbol": d.symbol.values[tr], "start_trough_date": d.date.values[tr],
                                "confirm_date": d.date.values[cf], "peak_date": d.date.values[pk], "di_confirm": di[cf], "ret_total_pct": np.expm1(x[pk] - x[tr]) * 100,
                                "ret_at_confirm_pct": np.expm1(x[cf] - x[tr]) * 100, "peak_final": ec >= 0}))
EVX = pd.concat(ev, ignore_index=True); EVX.to_parquet(OUT / "dc_events_X.parquet", index=False)
# ---------------- top decile with outcomes and false-positive flags ----------------
conf = {sl: q.groupby("symbol").di_confirm.apply(lambda v: np.sort(v.to_numpy())).to_dict() for sl, q in EVX.groupby("scale_label")}
OCi = OC.set_index(["symbol", "di"])
tops, summ = [], []
for H in sorted(RK.H.unique()):
    r = RK[RK.H == H].reset_index(drop=True)
    oc = OCi.reindex(pd.MultiIndex.from_arrays([r.symbol, r.di]))[[f"fwd_{H}", f"fwd_mktrel_{H}", f"leader_q10_{H}", f"mae_{H}", f"censor_{H}", f"ffw_{H}"]].reset_index(drop=True)
    oc.columns = ["fwd", "fwd_mktrel", "leader_q10", "mae", "censor", "ffw"]
    flags = {}
    for sl in ("abs_0.2", "abs_0.4", "vol_k4", "vol_k8"):
        f = np.zeros(len(r), bool)
        for sym, idx in r.groupby("symbol").indices.items():
            arr = conf[sl].get(sym)
            if arr is None:
                continue
            t = r.di.to_numpy()[idx]
            f[idx] = np.searchsorted(arr, t + H, side="right") > np.searchsorted(arr, t, side="right")
        flags[f"confirm_within_H__{sl}"] = f
    base = pd.concat([r[["symbol", "date", "di", "exchange_at_t", "tier_at_t"]], oc, pd.DataFrame(flags)], axis=1)
    for m in MODELS:
        if f"{m}__pct" not in r.columns:
            continue
        top = (r[f"{m}__pct"] > 0.9).to_numpy()
        tops.append(base[top].assign(H=H, model=m, pct=r.loc[top, f"{m}__pct"].to_numpy()))
        for ex in ("ALL", "HOSE", "HNX"):
            sel = np.ones(len(r), bool) if ex == "ALL" else (r.exchange_at_t == ex).to_numpy()
            row = {"H": H, "model": m, "exchange": ex, "n_scored": int(sel.sum()), "n_top": int((top & sel).sum()),
                   "top_share_of_exchange": float((top & sel).sum() / max(top.sum(), 1)),
                   "top_unknown_outcome_share": float(base.loc[top & sel, "fwd"].isna().mean()),
                   "top_mean_fwd_mktrel_known": float(base.loc[top & sel].groupby("di").fwd_mktrel.mean().mean()),
                   "top_leader_q10_share": float(base.loc[top & sel, "leader_q10"].mean()),
                   "base_leader_q10_share": float(base.loc[sel, "leader_q10"].mean())}
            for sl in ("abs_0.2", "abs_0.4", "vol_k4", "vol_k8"):
                c = f"confirm_within_H__{sl}"
                row[f"top_hit_{sl}"] = float(base.loc[top & sel, c].mean()); row[f"base_hit_{sl}"] = float(base.loc[sel, c].mean())
            summ.append(row)
pd.concat(tops, ignore_index=True).to_parquet(OUT / "top_decile_with_outcomes.parquet", index=False)
pd.DataFrame(summ).to_csv(OUT / "top_decile_summary_by_exchange.csv", index=False)
cov = RK[RK.H == RK.H.min()].groupby([pd.to_datetime(RK.date).dt.year, "exchange_at_t"]).agg(scored=("symbol", "size"), dates=("di", "nunique"), symbols=("symbol", "nunique")).reset_index()
cov.to_csv(OUT / "coverage_by_year_exchange.csv", index=False)
json.dump(LOG, open(OUT / "audit_log.json", "w"), indent=1, default=str)
print(json.dumps(LOG, indent=1, default=str))
