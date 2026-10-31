#!/usr/bin/env python3
"""Phase 2C: EasyStock (ES) recovery data — QA and reconciliation against CafeF (development window only).

Inputs (raw, untouched): ../ext/esall/EasyStock_ToanTT_DEN_2023.csv, ../ext/es14/HOSE_11_missing_symbols_2009_2023_RAW.csv
Outputs: outputs/phase2c/es_qa/. Any row dated 2024-01-01 or later is dropped at load (holdout lock).
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; EXT = ROOT.parent / "ext"
OUT = ROOT / "outputs/phase2c/es_qa"; OUT.mkdir(parents=True, exist_ok=True)
HOLD = pd.Timestamp("2024-01-01")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
R = {"inputs": {p: sha(EXT / p) for p in ["esall/EasyStock_ToanTT_DEN_2023.csv", "es14/HOSE_11_missing_symbols_2009_2023_RAW.csv"]}}
es = pd.read_csv(EXT / "esall/EasyStock_ToanTT_DEN_2023.csv", dtype={"Ticker": str}, parse_dates=["Date"])
R["rows_at_or_after_2024_dropped"] = int((es.Date >= HOLD).sum()); es = es[es.Date < HOLD]
es = es.rename(columns=str.lower).rename(columns={"ticker": "symbol"}).sort_values(["symbol", "date"]).reset_index(drop=True)
rec = pd.read_csv(EXT / "es14/HOSE_11_missing_symbols_2009_2023_RAW.csv", dtype={"Ticker": str}, parse_dates=["Date"])
rec = rec.rename(columns=str.lower).rename(columns={"ticker": "symbol"})
# 1. the recovery file is a subset of the all-market file for its 9 all-market symbols; HVG/KSH came from other ES exports
m = rec.merge(es, on=["symbol", "date"], how="left", suffixes=("", "_all"))
R["recovery_vs_allmarket"] = {s: {"rows": int(len(g)), "in_allmarket": int(g.close_all.notna().sum()),
                                  "close_equal": int((g.close == g.close_all).sum()), "volume_equal": int((g.volume == g.volume_all).sum())}
                              for s, g in m.groupby("symbol")}
# 2. structure: zero-volume rows and carry-forward
es["prev_close"] = es.groupby("symbol").close.shift(1)
z = es.volume == 0
cf = z & (es.open == es.prev_close) & (es.high == es.prev_close) & (es.low == es.prev_close) & (es.close == es.prev_close)
R["zero_volume_rows"] = int(z.sum()); R["zero_volume_carry_forward_ohlc"] = int(cf.sum())
bad = (es.high < es.low) | (es.close > es.high * 1.0001) | (es.close < es.low * 0.9999) | (es.open > es.high * 1.0001) | (es.open < es.low * 0.9999) | (es[["open", "high", "low", "close"]] <= 0).any(axis=1)
R["ohlc_inconsistent_rows"] = int(bad.sum())
# 3. reconciliation with CafeF on the 480 CafeF symbols
df = pd.read_pickle(ROOT / "outputs/_qa_frame.pkl")[["symbol", "date", "close", "adjusted_close", "adj_close", "volume_match", "is_traded", "ret_log", "usable_return", "ret_span_sessions", "di"]]
df = df[df.date < HOLD]
cal = np.sort(df.date.unique())
J = df.merge(es[["symbol", "date", "open", "high", "low", "close", "volume"]].rename(columns={"close": "es_close", "volume": "es_volume", "open": "es_open", "high": "es_high", "low": "es_low"}),
             on=["symbol", "date"], how="outer", indicator=True)
cfs = set(df.symbol.unique())
Jc = J[J.symbol.isin(cfs)]
R["coverage_480"] = {"cafef_rows": int((Jc._merge != "right_only").sum()), "es_rows": int((Jc._merge != "left_only").sum()),
                     "both": int((Jc._merge == "both").sum()), "cafef_only": int((Jc._merge == "left_only").sum()), "es_only": int((Jc._merge == "right_only").sum()),
                     "cafef_symbols_absent_in_es": sorted(cfs - set(es.symbol))}
B = Jc[Jc._merge == "both"].copy()
tr = B.is_traded.astype(bool) & (B.es_volume > 0)
B["vol_equal"] = B.volume_match == B.es_volume
B["lvl_es_over_cafef_adj"] = B.es_close / B.adjusted_close
B["lvl_es_over_recon_adj"] = B.es_close / B.adj_close
B["lvl_es_over_raw"] = B.es_close / B.close
R["volume_equal_share_traded_both"] = float(B.loc[tr, "vol_equal"].mean())
for c in ("lvl_es_over_cafef_adj", "lvl_es_over_raw"):
    v = B.loc[tr, c]
    R[f"{c}_within_1pct_share"] = float(((v - 1).abs() < 0.01).mean())
# returns: ES close-to-close between consecutive CafeF-traded rows vs our reconstructed return (ret_log)
B = B.sort_values(["symbol", "date"])
T = B[tr].copy()
T["es_r"] = np.log(T.es_close / T.groupby("symbol").es_close.shift(1))
ok = T.usable_return.astype(bool) & T.es_r.notna() & T.ret_log.notna()
d = (T.es_r - T.ret_log)[ok].abs()
R["return_agreement"] = {"rows": int(ok.sum()), "abs_diff_lt_0.1pct": float((d < 0.001).mean()), "abs_diff_lt_0.5pct": float((d < 0.005).mean()),
                         "abs_diff_gt_2pct": float((d > 0.02).mean()), "median_abs_diff": float(d.median())}
T.loc[ok, "ret_diff"] = (T.es_r - T.ret_log)[ok]
big = T[ok & ((T.es_r - T.ret_log).abs() > 0.02)]
big[["symbol", "date", "close", "adj_close", "es_close", "ret_log", "es_r", "volume_match", "es_volume"]].to_csv(OUT / "return_disagreements_gt2pct.csv", index=False)
R["return_disagreement_gt2pct_by_year"] = big.date.dt.year.value_counts().sort_index().to_dict()
R["return_disagreement_gt2pct_top_symbols"] = big.symbol.value_counts().head(15).to_dict()
# CA events: are reconstructed factor steps (Phase 0) where ES and CafeF disagree?
ev = pd.read_csv(ROOT / "outputs/adj_events.csv", parse_dates=["date"])
k = big.merge(ev[["symbol", "date", "event_class"]], on=["symbol", "date"], how="left")
R["gt2pct_disagreements_on_phase0_adjustment_events"] = k.event_class.fillna("no_event").value_counts().to_dict()
# per-year agreement
T["yr"] = T.date.dt.year
R["return_agreement_by_year_lt0.5pct"] = {int(y): float(((g.es_r - g.ret_log).abs()[g.usable_return.astype(bool) & g.es_r.notna()] < 0.005).mean()) for y, g in T.groupby("yr")}
# 4. ES symbols not in CafeF: candidates for missing HOSE listings (fingerprint only; nothing is added on this basis)
o = es[~es.symbol.isin(cfs) & es.symbol.str.fullmatch(r"[A-Z0-9]{3}")].copy()
o = o[o.date >= "2009-10-28"]
o["r"] = o.close / o.prev_close - 1
o = o[(o.volume > 0) & o.prev_close.notna()]
o["yr"] = o.date.dt.year
band = np.where(o.date < "2013-01-16", 0.05, 0.07)
o["beyond_hose_band"] = o.r.abs() > band + 0.005
o["near_hose_limit"] = (o.r.abs() > band - 0.006) & ~o.beyond_hose_band
fy = o.groupby(["symbol", "yr"]).agg(n=("r", "size"), beyond=("beyond_hose_band", "sum"), near=("near_hose_limit", "sum")).reset_index()
fy["hose_like"] = (fy.n >= 120) & (fy.beyond == 0) & (fy.near >= 5)
cand = fy[fy.hose_like].groupby("symbol").yr.agg(lambda v: f"{v.min()}-{v.max()} ({len(v)} yrs)")
sys.path.insert(0, str(ROOT))
from hosemeta import vnx  # noqa: E402
V = vnx.load_all()
vh = V[V.vnx_exchange == "HOSE"]
miss = vh[~vh.symbol.isin(cfs)].groupby("symbol").review.agg(lambda v: ",".join(sorted(v)))
esd = es.groupby("symbol").date.agg(["min", "max", "size"])
R["vnx_hose_listed_but_absent_from_cafef"] = {s: {"vnx_reviews_on_hose": miss[s], "in_easystock": bool(s in esd.index),
                                                  "es_first": str(esd.loc[s, "min"].date()) if s in esd.index else None,
                                                  "es_last": str(esd.loc[s, "max"].date()) if s in esd.index else None} for s in miss.index}
fy.to_csv(OUT / "non_cafef_symbol_year_fingerprint.csv", index=False)
R["non_cafef_es_symbols"] = int(o.symbol.nunique())
R["non_cafef_hose_like_candidates (heuristic, not added)"] = {k: v for k, v in cand.items()}
json.dump(R, open(OUT / "es_qa_summary.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in R.items() if k != "non_cafef_hose_like_candidates (heuristic, not added)"}, indent=1, default=str)[:6000])
print("hose-like candidates:", len(cand))
