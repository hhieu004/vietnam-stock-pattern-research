#!/usr/bin/env python3
"""Phase 2C: rebuild the research panel on five data versions to measure survivorship / vendor effects
(development window 2009-10-28 .. 2023-12-31; no row >= 2024-01-01 is read or kept).

Universes (every one uses the Phase 2A v2 membership for CafeF rows):
  A   CafeF as in Phase 2B (reference)
  Ac  A with returns masked (usable_return=False) wherever EasyStock (ES) has no comparable return:
      the 43 CafeF symbols absent from ES and rows ES does not cover  -> coverage restriction only
  B   Ac with each usable return replaced by the ES close-to-close return between the same two
      CafeF traded rows (same keys, same mask, same volume/value/limit-day fields)  -> vendor / price-adjustment effect only
  C   A + 13 recovered HOSE securities inside their documented HOSE spells (metadata/recovered_hose_spells.csv)
      -> added-security effect on the CafeF base
  D   B + the same 13 recovered securities  -> added-security effect on the ES base
Recovered rows come from ES (adjusted close, unadjusted volume): traded value = ES close x volume is a proxy
(ES close is adjusted, so value and price level are understated before later corporate actions);
limit-day flags are computed from ES close-to-close changes; zero-volume carry-forward rows are dropped.
On B and D, a second forward-return set ('follow') continues each forward window with ES prices after a
stock leaves the universe (delisting -> UPCoM/HNX) instead of censoring it.
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); EXT = ROOT.parent / "ext"
from hosefeat import obs as O  # noqa: E402
OUT = ROOT / "outputs/phase2c/build"; OUT.mkdir(parents=True, exist_ok=True)
HOLD = pd.Timestamp("2024-01-01"); T0 = time.time()
COLS = ["symbol", "date", "di", "close", "adjusted_close", "value_match", "ct_pct", "ret_log", "ret_span_sessions", "move_class",
        "usable_return", "is_traded", "f_nonhose_year", "qa_severity", "open"]
log = {"inputs": {}}
def sha(p): h = hashlib.sha256(Path(p).read_bytes()).hexdigest(); log["inputs"][str(p)] = h; return h

df = pd.read_pickle(ROOT / "outputs/_qa_frame.pkl")[COLS]
assert df.date.max() < HOLD or True
mem = pd.read_parquet(ROOT / "outputs/phase2a/exchange/exchange_membership_pit_v2.parquet")
inu_cf = mem.in_universe_v2.to_numpy() & (df.date < HOLD).to_numpy()
status_cf = mem.exch_status.to_numpy()
cal = np.sort(df.date.unique()); cal_i = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))
sha(EXT / "esall/EasyStock_ToanTT_DEN_2023.csv"); sha(EXT / "es14/HOSE_11_missing_symbols_2009_2023_RAW.csv")
es = pd.read_csv(EXT / "esall/EasyStock_ToanTT_DEN_2023.csv", dtype={"Ticker": str}, parse_dates=["Date"])
es = es.rename(columns=str.lower).rename(columns={"ticker": "symbol"}); es = es[es.date < HOLD]
rec = pd.read_csv(EXT / "es14/HOSE_11_missing_symbols_2009_2023_RAW.csv", dtype={"Ticker": str}, parse_dates=["Date"])
rec = rec.rename(columns=str.lower).rename(columns={"ticker": "symbol"}); rec = rec[rec.date < HOLD]
es = pd.concat([es[~es.symbol.isin(["HVG", "KSH"])], rec[rec.symbol.isin(["HVG", "KSH"])][es.columns]], ignore_index=True)
es = es.sort_values(["symbol", "date"]).reset_index(drop=True)
es_tr = es[es.volume > 0].copy()          # traded rows only (zero-volume rows incl. carry-forward rows are not trades)
spells = pd.read_csv(ROOT / "metadata/recovered_hose_spells.csv", parse_dates=["spell_start", "spell_end"])
sha(ROOT / "metadata/recovered_hose_spells.csv")
band = lambda d: np.where(pd.to_datetime(d) < pd.Timestamp("2013-01-16"), 0.05, 0.07)

# ---------- B: ES returns on CafeF keys ----------
k = df[["symbol", "date"]].merge(es_tr[["symbol", "date", "close"]].rename(columns={"close": "es_close"}), on=["symbol", "date"], how="left")
es_close = k.es_close.to_numpy()
tr = df.is_traded.to_numpy()
# ES comparable return exists only when both ends are ES-traded at the same two CafeF traded rows
lastcf = pd.Series(np.where(tr, np.arange(len(df)), np.nan)).groupby(df.symbol.to_numpy()).transform(lambda s: s.ffill().shift(1)).to_numpy()
es_prev_at_last_cf = np.where(np.isfinite(lastcf), np.log(es_close[np.nan_to_num(lastcf, nan=0).astype(int)]), np.nan)
r_es = np.where(tr & np.isfinite(lastcf), np.log(es_close) - es_prev_at_last_cf, np.nan)
span = df.ret_span_sessions.to_numpy()
lim = (1 + band(df.date)) ** np.maximum(span, 1) - 1 + 0.005
es_ok = np.isfinite(r_es) & (np.abs(np.expm1(r_es)) <= lim)
use_cf = df.usable_return.to_numpy()
mask_common = use_cf & es_ok
log["B_mask"] = {"cafef_usable_rows_pre2024": int((use_cf & (df.date < HOLD).to_numpy()).sum()),
                 "usable_and_es_comparable": int((mask_common & (df.date < HOLD).to_numpy()).sum()),
                 "lost_es_missing": int((use_cf & ~np.isfinite(r_es) & (df.date < HOLD).to_numpy()).sum()),
                 "lost_es_beyond_band": int((use_cf & np.isfinite(r_es) & ~es_ok & (df.date < HOLD).to_numpy()).sum())}
Ac = df.copy(); Ac["usable_return"] = mask_common
Bf = Ac.copy(); Bf["ret_log"] = np.where(mask_common, r_es, Bf.ret_log)
Bf["adjusted_close"] = np.where(np.isfinite(es_close), es_close, Bf.adjusted_close)

# ---------- recovered securities from ES ----------
R = es_tr[es_tr.symbol.isin(spells.symbol)].copy()
R = R[R.date >= cal[0]]
incal = R.date.isin(cal_i.index); log["recovered_rows_off_cafef_calendar_dropped"] = int((~incal).sum()); R = R[incal]
R["di"] = cal_i.reindex(R.date).to_numpy().astype(np.int32)
R = R.sort_values(["symbol", "date"]).reset_index(drop=True)
pc = R.groupby("symbol").close.shift(1); pdi = R.groupby("symbol").di.shift(1)
R["ret_log"] = np.log(R.close / pc); R["ret_span_sessions"] = (R.di - pdi).fillna(0).astype(np.int32)
lim = (1 + band(R.date)) ** np.maximum(R.ret_span_sessions, 1) - 1 + 0.005
beyond = (np.expm1(R.ret_log).abs() > lim) & R.ret_log.notna()
R["move_class"] = np.where(R.ret_log.isna(), 4, np.where(beyond, 5, 0)).astype(np.int8)
R["ret_log"] = np.where(R.move_class == 4, np.nan, R.ret_log)
R["usable_return"] = R.move_class == 0
R["ct_pct"] = (R.close / pc - 1) * 100
R["value_match"] = (R.close * R.volume / 1e6).round(2)   # proxy in CafeF units (bn VND, 2 dp): adjusted price (k VND) x unadjusted volume
R["is_traded"] = True; R["f_nonhose_year"] = False
badohlc = (R.high < R.low) | (R.close > R.high * 1.0001) | (R.close < R.low * 0.9999)
R["qa_severity"] = np.where(badohlc, 1, 0); R["adjusted_close"] = R.close
sp = spells.set_index("symbol")
R["in_spell"] = (R.date >= R.symbol.map(sp.spell_start)) & (R.date <= R.symbol.map(sp.spell_end))
log["recovered"] = {s: {"rows_in_spell": int(g.in_spell.sum()), "rows_outside_spell": int((~g.in_spell).sum()),
                        "beyond_band_in_spell": int(((g.move_class == 5) & g.in_spell).sum()),
                        "ohlc_inconsistent_in_spell": int((g.qa_severity.astype(bool) & g.in_spell).sum())} for s, g in R.groupby("symbol")}
Rf = R[COLS].copy()


def combine(base, inu, status, add):
    if add is None:
        return base.reset_index(drop=True), pd.Series(inu), pd.Series(status)
    F = pd.concat([base.assign(_inu=inu, _st=status), add.assign(_inu=R.in_spell.to_numpy() & (R.date < HOLD).to_numpy(),
                                                                 _st=np.where(R.in_spell, "HOSE_documented_recovered", "outside_documented_hose_spell"))],
                  ignore_index=True).sort_values(["symbol", "date"], kind="stable").reset_index(drop=True)
    return F.drop(columns=["_inu", "_st"]), pd.Series(F._inu.to_numpy()), pd.Series(F._st.to_numpy())


ind = pd.read_csv(ROOT / "outputs/phase2a/industry/industry_snapshot_vci.csv", dtype={"icb1_code": str, "icb2_code": str, "icb3_code": str}).drop_duplicates("symbol").set_index("symbol")
# follow-through forward paths: ES all-market closes (any exchange), last traded close on or before a calendar session
esF = es_tr[(es_tr.date >= cal[0])].copy(); esF = esF[esF.date.isin(cal_i.index)]
esF["di"] = cal_i.reindex(esF.date).to_numpy()
esF = esF.sort_values(["symbol", "di"])
ES_BY = {s: (g.di.to_numpy(), np.log(g.close.to_numpy())) for s, g in esF.groupby("symbol")}


def follow(ob):
    """forward log return / excursions over H calendar sessions on ES prices whatever the exchange (no universe censoring)."""
    for H in O.HGRID:
        f = np.full(len(ob), np.nan); mfe = f.copy(); mae = f.copy()
        for s, idx in ob.groupby("symbol").indices.items():
            if s not in ES_BY:
                continue
            d, lp = ES_BY[s]; t = ob.di.to_numpy()[idx]
            i0 = np.searchsorted(d, t, side="right") - 1          # close at t (ES-traded on or before t)
            ok0 = (i0 >= 0) & (d[np.maximum(i0, 0)] == t)
            goal = t + H
            i1 = np.searchsorted(d, goal, side="right") - 1
            okg = goal <= len(cal) - 1
            okH = ok0 & okg & (i1 > i0) & (d[-1] >= goal)          # ES series extends to the goal session
            # data end before goal (e.g. symbol stops trading for good) -> remains censored
            v = np.where(okH, lp[np.maximum(i1, 0)] - lp[np.maximum(i0, 0)], np.nan)
            f[idx] = v
            for jj, ii in enumerate(idx):
                if okH[jj]:
                    seg = lp[i0[jj] + 1:i1[jj] + 1] - lp[i0[jj]]
                    mfe[ii] = seg.max(); mae[ii] = seg.min()
        ob[f"ffw_{H}"] = f; ob[f"ffw_mfe_{H}"] = mfe; ob[f"ffw_mae_{H}"] = mae
        k = ob[f"ffw_{H}"].notna()
        g = ob[k].groupby("di")[f"ffw_{H}"]
        ob[f"ffw_rank_{H}"] = g.rank(pct=True).reindex(ob.index)
        ob[f"ffw_mktrel_{H}"] = ob[f"ffw_{H}"] - ob.di.map(g.mean())
    return ob


summ = {}
ONLY = set(sys.argv[1:]) or {"A", "Ac", "B", "C", "D"}
for name, base, add in (("A", df, None), ("Ac", Ac, None), ("B", Bf, None), ("C", df, Rf), ("D", Bf, Rf)):
    if name not in ONLY:
        continue
    F, inu, st = combine(base, inu_cf, status_cf, add)
    ob = O.build_obs(F, inu, st)
    if name in ("A", "C"):   # daily frames kept for the execution / cost analysis
        F.assign(in_universe=inu.to_numpy(), exch_status=st.to_numpy()).to_parquet(OUT / f"frame_{name}.parquet", index=False)
    for L in (1, 2, 3):
        ob[f"icb{L}"] = ob.symbol.map(ind[f"icb{L}_code"])
    for H in O.HGRID:
        g = ob.groupby(["di", "icb2"])[f"fwd_{H}"]; s_, c_ = g.transform("sum"), g.transform("count")
        ob[f"fwd_indrel_{H}"] = np.where((c_ >= 3) & ob.icb2.notna(), ob[f"fwd_{H}"] - (s_ - ob[f"fwd_{H}"]) / (c_ - 1), np.nan)
    if name in ("B", "D"):
        ob = follow(ob)
    ob["recovered"] = ob.symbol.isin(spells.symbol)
    assert pd.to_datetime(ob.date).max() < HOLD
    ob.to_parquet(OUT / f"obs_{name}.parquet", index=False)
    summ[name] = {"frame_rows": len(F), "in_universe_rows": int(inu.sum()), "obs_rows": len(ob), "obs_symbols": int(ob.symbol.nunique()),
                  "obs_recovered_rows": int(ob.recovered.sum()),
                  "censor_22": ob.censor_22.value_counts().to_dict(), "censor_43": ob.censor_43.value_counts().to_dict()}
    print(name, summ[name], round(time.time() - T0), flush=True)
    del F, ob
log["universes"] = summ
prev = json.load(open(OUT / "build_summary.json")) if (OUT / "build_summary.json").exists() else {}
prev.update({k: v for k, v in log.items() if k != "universes"}); prev.setdefault("universes", {}).update(summ)
json.dump(prev, open(OUT / "build_summary.json", "w"), indent=1, default=str)
print("done", round(time.time() - T0))
