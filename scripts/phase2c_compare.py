#!/usr/bin/env python3
"""Phase 2C: descriptive comparison of the rebuilt universes (coverage, labels, forward-return / MAE
distributions, censoring, by year and market regime) and of the model results stored by phase2c_eval.py."""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; BLD = ROOT / "outputs/phase2c/build"; EVD = ROOT / "outputs/phase2c/eval"
OUT = ROOT / "outputs/phase2c/compare"; OUT.mkdir(parents=True, exist_ok=True)
U = ["A", "Ac", "B", "C", "D"]; HS = (22, 43)
cols = ["symbol", "date", "di", "year", "mkt_67", "recovered", "liq_rank_67"] + [f"{p}_{H}" for H in HS for p in ("fwd", "fwd_rank", "leader_q10", "mae", "mfe", "censor", "fwd_mktrel")]
O = {u: pd.read_parquet(BLD / f"obs_{u}.parquet", columns=cols) for u in U}
for u in ("B", "D"):
    f = pd.read_parquet(BLD / f"obs_{u}.parquet", columns=["symbol", "date"] + [f"ffw_{H}" for H in HS] + [f"ffw_mae_{H}" for H in HS])
    O[u] = O[u].merge(f, on=["symbol", "date"])
R = {}
# 1. coverage
cov = pd.DataFrame({u: o.groupby("year").size() for u, o in O.items()}).fillna(0).astype(int)
cov.to_csv(OUT / "obs_rows_by_year.csv")
R["coverage"] = {u: {"obs_rows": len(o), "symbols": int(o.symbol.nunique()), "recovered_rows": int(o.recovered.sum()),
                     "recovered_symbols": int(o[o.recovered].symbol.nunique())} for u, o in O.items()}
rec_y = O["C"][O["C"].recovered].groupby("year").size()
R["recovered_obs_share_by_year_C"] = (rec_y / O["C"].groupby("year").size()).fillna(0).round(4).to_dict()
# 2. label changes on rows common to A
for u in U[1:]:
    m = O["A"].merge(O[u], on=["symbol", "date"], suffixes=("_a", "_u"))
    d = {"common_rows": len(m), "rows_only_in_A": len(O["A"]) - len(m), "rows_only_in_u": len(O[u]) - len(m)}
    for H in HS:
        k = m[f"leader_q10_{H}_a"].notna() & m[f"leader_q10_{H}_u"].notna()
        d[f"q10_flip_share_H{H}"] = float((m.loc[k, f"leader_q10_{H}_a"] != m.loc[k, f"leader_q10_{H}_u"]).mean())
        d[f"rank_abs_change_mean_H{H}"] = float((m[f"fwd_rank_{H}_a"] - m[f"fwd_rank_{H}_u"]).abs().mean())
        d[f"fwd_corr_H{H}"] = float(m[[f"fwd_{H}_a", f"fwd_{H}_u"]].corr().iloc[0, 1])
        d[f"fwd_abs_diff_median_H{H}"] = float((m[f"fwd_{H}_a"] - m[f"fwd_{H}_u"]).abs().median())
        d[f"label_available_lost_H{H}"] = int((m[f"leader_q10_{H}_a"].notna() & m[f"leader_q10_{H}_u"].isna()).sum())
    R[f"labels_A_vs_{u}"] = d
# 3. distributions by universe, year, regime
def q(v):
    v = v.dropna(); return {"n": len(v), "mean": v.mean(), "p05": v.quantile(.05), "p25": v.quantile(.25), "p50": v.median(), "p75": v.quantile(.75), "p95": v.quantile(.95)}
rows = []
for u, o in O.items():
    o = o.assign(regime=np.where(o.mkt_67 > 0, "mkt67_up", "mkt67_down"))
    for H in HS:
        for met in ("fwd", "mae"):
            rows.append({"u": u, "H": H, "metric": met, "by": "all", "level": "all", **q(o[f"{met}_{H}"])})
            for y, g in o.groupby("year"):
                rows.append({"u": u, "H": H, "metric": met, "by": "year", "level": y, **q(g[f"{met}_{H}"])})
            for y, g in o.groupby("regime"):
                rows.append({"u": u, "H": H, "metric": met, "by": "regime", "level": y, **q(g[f"{met}_{H}"])})
            if u in ("C", "D"):
                rows.append({"u": u, "H": H, "metric": met, "by": "recovered", "level": "recovered", **q(o.loc[o.recovered, f"{met}_{H}"])})
                rows.append({"u": u, "H": H, "metric": met, "by": "recovered", "level": "others", **q(o.loc[~o.recovered, f"{met}_{H}"])})
pd.DataFrame(rows).to_csv(OUT / "fwd_mae_distributions.csv", index=False)
# 4. censoring and the follow-through outcome of censored windows
cz = {}
for u in ("B", "D"):
    o = O[u]
    for H in HS:
        c = o[f"censor_{H}"]
        cen = c.isin(["symbol_data_ends", "left_universe", "qa_path_break"])
        fil = cen & o[f"ffw_{H}"].notna()
        cz[f"{u}_H{H}"] = {"censored_rows": int(cen.sum()), "by_cause": c[cen].value_counts().to_dict(), "filled_by_ES_follow": int(fil.sum()),
                           "filled_fwd": q(o.loc[fil, f"ffw_{H}"]), "filled_mae": q(o.loc[fil, f"ffw_mae_{H}"]),
                           "uncensored_fwd": q(o.loc[c == "", f"fwd_{H}"]),
                           "filled_rank_within_date_mean": float(pd.concat([o.loc[c == "", ["di", f"fwd_{H}"]], o.loc[fil, ["di", f"ffw_{H}"]].rename(columns={f"ffw_{H}": f"fwd_{H}"})]).groupby("di")[f"fwd_{H}"].rank(pct=True).loc[o.index[fil]].mean())}
R["censoring_follow"] = cz
# recovered securities' own forward returns vs same-date others (C), and liquidity-rank placement (proxy value)
oc = O["C"]
for H in HS:
    R[f"recovered_C_H{H}"] = {"mean_fwd_rank": float(oc.loc[oc.recovered, f"fwd_rank_{H}"].mean()), "q10_share": float(oc.loc[oc.recovered, f"leader_q10_{H}"].mean()),
                              "mean_liq_rank": float(oc.loc[oc.recovered, "liq_rank_67"].mean()), "n_labelled": int(oc.loc[oc.recovered, f"fwd_{H}"].notna().sum()),
                              "censored": oc.loc[oc.recovered, f"censor_{H}"].value_counts().to_dict()}
json.dump(R, open(OUT / "compare_summary.json", "w"), indent=1, default=float)
# 5. model results (if eval has run)
res = []
for d in sorted(p for p in EVD.iterdir() if (p / "summary.csv").exists()) if EVD.exists() else []:
    S = pd.read_csv(d / "summary.csv"); S["b"] = S.b.fillna("")
    for H in HS:
        s = S[S.H == H]
        def g(a, b, m, f="mean"):
            x = s[(s.a == a) & (s.b == b) & (s.metric == m)]; return float(x[f].iloc[0]) if len(x) else np.nan
        singles = sorted({b for b in s.b if b.startswith("single_")})
        strongest = max(singles + ["lr_baseline", "hgb_baseline"], key=lambda c: g(c, "", "top_mktrel")) if singles else None
        r = {"run": d.name, "H": H}
        for m in ("lr_full", "hgb_full", "lr_baseline", "hgb_baseline"):
            r[f"{m}_auc"] = g(m, "", "auc"); r[f"{m}_ic"] = g(m, "", "ic"); r[f"{m}_top_mktrel"] = g(m, "", "top_mktrel"); r[f"{m}_top_mae"] = g(m, "", "top_mae")
        for k in ("lr", "hgb"):
            r[f"{k}_dAUC"] = g(f"{k}_full", f"{k}_baseline", "auc"); r[f"{k}_dAUC_lo95"] = g(f"{k}_full", f"{k}_baseline", "auc", "lo95")
            r[f"{k}_dIC"] = g(f"{k}_full", f"{k}_baseline", "ic"); r[f"{k}_dIC_lo95"] = g(f"{k}_full", f"{k}_baseline", "ic", "lo95")
            r[f"{k}_dTop"] = g(f"{k}_full", f"{k}_baseline", "top_mktrel"); r[f"{k}_dTop_lo95"] = g(f"{k}_full", f"{k}_baseline", "top_mktrel", "lo95")
        r["strongest_baseline"] = strongest; r["strongest_top_mktrel"] = g(strongest, "", "top_mktrel") if strongest else np.nan
        r["lr_full_vs_strongest_dTop"] = g("lr_full", strongest, "top_mktrel"); r["lr_full_vs_strongest_dTop_lo95"] = g("lr_full", strongest, "top_mktrel", "lo95")
        for sname in ("single_momentum_rel67", "single_sector_momentum", "single_liquidity_rank", "single_volatility"):
            r[f"{sname}_top_mktrel"] = g(sname, "", "top_mktrel"); r[f"{sname}_ic"] = g(sname, "", "ic")
        res.append(r)
if res:
    M = pd.DataFrame(res); M.to_csv(OUT / "model_results_by_run.csv", index=False)
    pd.set_option("display.width", 250); print(M.round(4).T.to_string())
print(json.dumps({k: v for k, v in R.items() if k != "censoring_follow"}, indent=1, default=float)[:5000])
