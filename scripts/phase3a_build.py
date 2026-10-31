#!/usr/bin/env python3
"""Phase 3A: HOSE/HNX point-in-time observation universe with exchange-transfer continuity (universe X).

Rows (all dated before 2024-01-01; nothing later is read into the frame):
  * CafeF symbols: CafeF rows only (one vendor per symbol path, so no level mixing). Exchange of the day:
      HOSE  -> Phase 2B STRICT real-time membership (published records, VNX inside its window, trailing fingerprint);
      HNX   -> dated HNX record (A_record), or VNX Allshare HNX listing in two consecutive reviews with a consistent
               HNX price-band fingerprint (A_vnx), or one review's window + fingerprint (B_vnx);
      other -> outside the universe (path break).
  * 13 recovered HOSE securities: EasyStock rows inside their documented spells (as Phase 2C).
  * Symbols outside CafeF with HNX evidence (A_vnx / B_vnx): EasyStock rows.
Exchange-specific QA: a return is usable if it is inside the band of the exchange it traded on that day (HOSE 5%/7%,
HNX 7%/10%, before/after 2013-01-16, compounded over no-trade gaps, plus one tick and 0.5 pt); CafeF HNX-day returns
that Phase 0 left undefined (classified with the HOSE band) are taken from EasyStock between the same two sessions.
Limit-day features use the exchange's own band edge. Continuity: a path continues across a HOSE<->HNX transfer; it
breaks only on an unusable return or a day outside both exchanges.
Outputs: outputs/phase3a/build/frame_X.parquet, obs_X.parquet, build_log.json, continuity_BSI_VND_2021.csv
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hosefeat import state as S, obs as O, kern as K  # noqa: E402
from hosemeta import vnx  # noqa: E402
T0 = time.time(); OUT = ROOT / "outputs/phase3a/build"; OUT.mkdir(parents=True, exist_ok=True)
HOLD = pd.Timestamp("2024-01-01"); BREAK = pd.Timestamp("2013-01-16"); LOG = {}
src = (ROOT / "scripts/phase2c_build.py").read_text()
g = {"__file__": str(ROOT / "scripts/phase2c_build.py"), "__name__": "p2c_defs"}
exec(compile(src.split("\nsumm = {}\n")[0], "phase2c_build_defs", "exec"), g)
df, R, ind, spells, es_tr, cal, cal_i, COLS, follow = (g[k] for k in ("df", "R", "ind", "spells", "es_tr", "cal", "cal_i", "COLS", "follow"))
M = pd.read_parquet(ROOT / "outputs/phase2b/build/membership_v2_vs_strict.parquet")
assert len(M) == len(df) and (M.symbol.to_numpy() == df.symbol.to_numpy()).all()
keep = (df.date < HOLD).to_numpy()
cf = df[keep].copy(); cf["status_strict"] = M.status_strict.to_numpy()[keep]; cf["in_strict"] = M.in_strict.to_numpy()[keep]
cf["status_v2"] = M.status_v2.to_numpy()[keep]
cf = cf.reset_index(drop=True)
band = lambda d, ex: np.where(ex == "HNX", np.where(pd.to_datetime(d) < BREAK, 0.07, 0.10), np.where(pd.to_datetime(d) < BREAK, 0.05, 0.07))

# ---------------- HNX evidence (symbol-day) ----------------
V = vnx.load_all(); revs = ["2016-10", "2018-01", "2022-04", "2023-10"]
win = V.groupby("review")[["eff_start", "eff_end"]].first().apply(pd.to_datetime)
hnx = {r: set(V[(V.review == r) & (V.vnx_exchange == "HNX")].symbol) for r in revs}
e = es_tr.copy(); e["pc"] = e.groupby("symbol").close.shift(1); e["r"] = e.close / e.pc - 1; e["year"] = e.date.dt.year
e["beyond_hnx"] = e.r.abs() > np.where(e.date < BREAK, 0.07, 0.10) + 0.1 / e.pc + 0.005
fp = e.groupby(["symbol", "year"]).beyond_hnx.sum()
cons = lambda s, y: (s, y) in fp.index and fp.loc[(s, y)] <= 2
spans = []
for a, b in zip(revs[:-1], revs[1:]):
    for s in hnx[a] & hnx[b]:
        spans.append((s, win.loc[a, "eff_start"], min(win.loc[b, "eff_end"], pd.Timestamp("2023-12-29")), "A_vnx"))
for r in revs:
    for s in hnx[r]:
        spans.append((s, win.loc[r, "eff_start"], min(win.loc[r, "eff_end"], pd.Timestamp("2023-12-29")), "B_vnx"))
SP = pd.DataFrame(spans, columns=["symbol", "start", "end", "grade"])
ev = []
for s, gsp in SP.groupby("symbol"):
    d = cal[(cal >= gsp.start.min()) & (cal <= gsp.end.max())]
    if not len(d):
        continue
    t = pd.DataFrame({"date": d}); t["grade"] = None
    for gr in ("B_vnx", "A_vnx"):     # A overrides B
        for _, rw in gsp[gsp.grade == gr].iterrows():
            t.loc[(t.date >= rw.start) & (t.date <= rw.end), "grade"] = gr
    t = t[t.grade.notna()]; t["symbol"] = s
    t = t[[cons(s, y) for y in t.date.dt.year]]
    ev.append(t)
EVH = pd.concat(ev, ignore_index=True)
ver = pd.read_csv(ROOT / "metadata/exchange_records_verified.csv")
rec_hnx = set(ver[ver.spell_exchange == "HNX"].symbol)
# CafeF rows: exchange of the day
ek = pd.Series(EVH.grade.to_numpy(), index=pd.MultiIndex.from_arrays([EVH.symbol, EVH.date]))
ek = ek[~ek.index.duplicated()]
cf_vnx = ek.reindex(pd.MultiIndex.from_arrays([cf.symbol, cf.date])).to_numpy()
# a documented HNX spell (dated public record, v2 'nonHOSE_verified') is a public fact at t and takes precedence over the
# strict real-time HOSE inference, which cannot see records published after the transfer (e.g. the 2021 HOSE->HNX episode)
is_rec = (cf.status_v2 == "nonHOSE_verified") & cf.symbol.isin(rec_hnx)
LOG["strict_HOSE_days_overridden_by_documented_HNX_spell"] = int((is_rec & cf.in_strict).sum())
cf["exch"] = np.where(is_rec, "HNX", np.where(cf.in_strict, "HOSE", np.where(pd.notna(cf_vnx), "HNX", "OUT")))
cf["tier"] = np.where(is_rec, "A_record", np.where(cf.exch == "HOSE", "HOSE_strict", np.where(pd.notna(cf_vnx), cf_vnx, "")))
LOG["cafef_conflicts_HOSE_strict_but_VNX_HNX"] = int((cf.in_strict & pd.notna(cf_vnx)).sum())
# exchange-specific usability for CafeF HNX days
esk = es_tr.set_index(["symbol", "date"]).close
esk = esk[~esk.index.duplicated()]
cf["prev_tr_date"] = cf.date.where(cf.is_traded).groupby(cf.symbol).transform(lambda v: v.ffill().shift(1))
h = (cf.exch == "HNX").to_numpy()
span = np.maximum(cf.ret_span_sessions.to_numpy(), 1)
lim_h = (1 + band(cf.date, np.array(["HNX"] * len(cf)))) ** span - 1 + 0.1 / cf.close.shift(1).fillna(cf.close).to_numpy() + 0.005
r_cf = cf.ret_log.to_numpy()
ok_cf = np.isfinite(r_cf) & (np.abs(np.expm1(r_cf)) <= lim_h)
es_now = esk.reindex(pd.MultiIndex.from_arrays([cf.symbol, cf.date])).to_numpy()
es_prev = esk.reindex(pd.MultiIndex.from_arrays([cf.symbol, cf.prev_tr_date])).to_numpy()
r_es = np.log(es_now / es_prev)
ok_es = np.isfinite(r_es) & (np.abs(np.expm1(r_es)) <= lim_h)
use_es = h & cf.is_traded.to_numpy() & ~ok_cf & ok_es
cf["ret_source"] = np.where(use_es, "EasyStock", "CafeF")
cf["ret_log"] = np.where(use_es, r_es, cf.ret_log)
cf["usable_return"] = np.where(h, cf.is_traded.to_numpy() & (ok_cf | use_es), cf.usable_return)
cf["move_class"] = np.where(h, np.where(cf.usable_return, 0, 5), cf.move_class).astype(np.int8)
cf["value_basis"] = "CafeF_raw"
LOG["cafef_hnx_days"] = {"rows": int(h.sum()), "traded": int((h & cf.is_traded.to_numpy()).sum()), "usable": int((h & cf.usable_return.to_numpy()).sum()),
                         "returns_from_easystock": int(use_es.sum()), "usable_under_phase0_hose_band": int((h & (df.usable_return.to_numpy()[keep])).sum())}
cf = cf.drop(columns=["prev_tr_date", "status_strict", "in_strict", "status_v2"])
# ---------------- recovered securities (Phase 2C rows) ----------------
rr = R.copy(); rr["exch"] = np.where(rr.in_spell, "HOSE", "OUT"); rr["tier"] = np.where(rr.in_spell, "HOSE_documented_recovered", "")
rr["ret_source"] = "EasyStock"; rr["value_basis"] = "EasyStock_adjusted_proxy"
rr = rr[rr.date < HOLD][COLS + ["exch", "tier", "ret_source", "value_basis"]]
# ---------------- HNX symbols outside CafeF (EasyStock) ----------------
others = sorted(set(EVH.symbol) - set(cf.symbol) - set(rr.symbol))
x = es_tr[es_tr.symbol.isin(others) & es_tr.date.isin(cal_i.index) & (es_tr.date >= cal[0])].copy()
x["di"] = cal_i.reindex(x.date).to_numpy().astype(np.int32); x = x.sort_values(["symbol", "date"]).reset_index(drop=True)
pc = x.groupby("symbol").close.shift(1); pdi = x.groupby("symbol").di.shift(1)
x["ret_log"] = np.log(x.close / pc); x["ret_span_sessions"] = (x.di - pdi).fillna(0).astype(np.int32)
gr = ek.reindex(pd.MultiIndex.from_arrays([x.symbol, x.date])).to_numpy()
x["exch"] = np.where(pd.notna(gr), "HNX", "OUT"); x["tier"] = np.where(pd.notna(gr), gr, "")
lim = (1 + band(x.date, x.exch.to_numpy())) ** np.maximum(x.ret_span_sessions, 1) - 1 + 0.1 / pc + 0.005
bey = (np.expm1(x.ret_log).abs() > lim) & x.ret_log.notna()
x["move_class"] = np.where(x.ret_log.isna(), 4, np.where(bey, 5, 0)).astype(np.int8)
x["ret_log"] = np.where(x.move_class == 4, np.nan, x.ret_log); x["usable_return"] = x.move_class == 0
x["ct_pct"] = (x.close / pc - 1) * 100; x["value_match"] = (x.close * x.volume / 1e6).round(2)
x["is_traded"] = True; x["f_nonhose_year"] = False; x["qa_severity"] = 0; x["adjusted_close"] = x.close
x["ret_source"] = "EasyStock"; x["value_basis"] = "EasyStock_adjusted_proxy"
x = x[COLS + ["exch", "tier", "ret_source", "value_basis"]]
# ---------------- frame X ----------------
FX = pd.concat([cf[COLS + ["exch", "tier", "ret_source", "value_basis"]], rr, x], ignore_index=True).sort_values(["symbol", "date"], kind="stable").reset_index(drop=True)
assert FX.date.max() < HOLD
FX["in_universe"] = FX.exch.isin(["HOSE", "HNX"]).to_numpy()
FX["edge_pct"] = band(FX.date, FX.exch.to_numpy()) * 100
FX.to_parquet(OUT / "frame_X.parquet", index=False)
# free memory held by the Phase 2C definitions before the feature build
for k_ in ("Bf", "Ac", "es", "df", "J", "Jc", "B", "T", "k", "rec", "es_tr", "R", "Rf", "esF", "o", "big"):
    g.pop(k_, None)
del cf, rr, x, e, df, M, esk, R, es_tr
import gc; gc.collect()
LOG["frame"] = {"rows": len(FX), "symbols": int(FX.symbol.nunique()), "in_universe_rows": int(FX.in_universe.sum()),
                "by_exch_tier": FX[FX.in_universe].groupby(["exch", "tier"]).size().astype(int).to_dict()}
LOG["frame"]["by_exch_tier"] = {f"{a}|{b}": v for (a, b), v in LOG["frame"]["by_exch_tier"].items()}
print("frame", LOG["frame"], round(time.time() - T0), flush=True)

# ---------------- exchange-specific limit-day features ----------------
_orig = S.build_daily


def build_daily_x(F, inu):
    p, D, Mday = _orig(F, inu)
    fr = D.frame_row.to_numpy(); ct = F.ct_pct.to_numpy()[fr]; edge = F.edge_pct.to_numpy()[fr]
    start = K.seg_bounds(D.seg.to_numpy())
    ce = ct >= edge - 0.5; fl = ct <= -(edge - 0.5)
    for L in S.LOOKBACKS:
        D[f"ceil_{L}"] = K.roll_count(ce, start, L); D[f"floor_{L}"] = K.roll_count(fl, start, L)
    return p, D, Mday


S.build_daily = build_daily_x
inu = pd.Series(FX.in_universe.to_numpy())
ob = O.build_obs(FX, inu, pd.Series((FX.exch + "|" + FX.tier).to_numpy()))
for L in (1, 2, 3):
    ob[f"icb{L}"] = ob.symbol.map(ind[f"icb{L}_code"])
for H in O.HGRID:
    gg = ob.groupby(["di", "icb2"])[f"fwd_{H}"]; s_, c_ = gg.transform("sum"), gg.transform("count")
    ob[f"fwd_indrel_{H}"] = np.where((c_ >= 3) & ob.icb2.notna(), ob[f"fwd_{H}"] - (s_ - ob[f"fwd_{H}"]) / (c_ - 1), np.nan)
ob["recovered"] = ob.symbol.isin(spells.symbol)
ob["exchange_at_t"] = ob.exch_status.str.split("|").str[0]; ob["tier_at_t"] = ob.exch_status.str.split("|").str[1]
ob = follow(ob)                      # EasyStock follow-through outcomes for evaluation of censored windows (any exchange)
assert pd.to_datetime(ob.date).max() < HOLD
ob.to_parquet(OUT / "obs_X.parquet", index=False)
LOG["obs"] = {"rows": len(ob), "symbols": int(ob.symbol.nunique()), "by_exchange": ob.exchange_at_t.value_counts().to_dict(),
              "by_tier": ob.tier_at_t.value_counts().to_dict(), "censor_43": ob.censor_43.value_counts().to_dict()}
print("obs", LOG["obs"], round(time.time() - T0), flush=True)

# ---------------- continuity audit: BSI and VND, 2021 ----------------
p, D, _ = build_daily_x(FX, inu)
a = D[D.symbol.isin(["BSI", "VND"]) & (D.date >= "2021-01-01") & (D.date <= "2021-12-31")][["symbol", "date", "seg", "hist_rows", "r", "frame_row"]].copy()
a["exch"] = FX.exch.to_numpy()[a.frame_row]; a["tier"] = FX.tier.to_numpy()[a.frame_row]; a["ret_source"] = FX.ret_source.to_numpy()[a.frame_row]
a["on_obs_session"] = a.date.isin(set(ob.date))
a["observation_eligible"] = pd.MultiIndex.from_arrays([a.symbol, a.date]).isin(pd.MultiIndex.from_arrays([ob.symbol, ob.date]))
a.drop(columns=["frame_row"]).to_csv(OUT / "continuity_BSI_VND_2021.csv", index=False)
LOG["continuity_BSI_VND_2021"] = {s: {"path_segments_2021": int(q.seg.nunique()), "min_hist_rows": int(q.hist_rows.min()),
                                      "obs_sessions_eligible": int(q[q.on_obs_session].observation_eligible.sum()), "obs_sessions": int(q.on_obs_session.sum()),
                                      "exch_days": q.exch.value_counts().to_dict(), "easystock_returns": int((q.ret_source == "EasyStock").sum())} for s, q in a.groupby("symbol")}
json.dump(LOG, open(OUT / "build_log.json", "w"), indent=1, default=str)
print(json.dumps(LOG["continuity_BSI_VND_2021"], indent=1), "\ndone", round(time.time() - T0))
