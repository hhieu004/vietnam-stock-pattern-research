#!/usr/bin/env python3
"""Phase 3A.1: historical eligibility and rankings before (Phase 3A universe X, retrospective membership, QA built on
the full file) and after correction (Xpit: holdout-free QA, point-in-time membership). Descriptive only.
Outputs outputs/phase3a1/compare/."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase3a1/compare"; OUT.mkdir(parents=True, exist_ok=True)
old = pd.read_parquet(ROOT / "outputs/phase3a/build/obs_X.parquet", columns=["symbol", "date", "exchange_at_t", "tier_at_t", "year"])
new = pd.read_parquet(ROOT / "outputs/phase3a1/build/c2023-12-29/obs_Xpit.parquet", columns=["symbol", "date", "exchange_at_t", "conf_at_t", "year"])
R = {}
m = old.merge(new, on=["symbol", "date"], how="outer", suffixes=("_old", "_new"), indicator=True)
R["eligibility"] = {"old_rows": len(old), "new_rows": len(new), "both": int((m._merge == "both").sum()),
                    "only_old": int((m._merge == "left_only").sum()), "only_new": int((m._merge == "right_only").sum())}
R["only_old_by_exchange_tier"] = m[m._merge == "left_only"].groupby(["exchange_at_t_old", "tier_at_t"]).size().astype(int).to_dict()
R["only_new_by_exchange_conf"] = m[m._merge == "right_only"].groupby(["exchange_at_t_new", "conf_at_t"]).size().astype(int).to_dict()
b = m[m._merge == "both"]
R["exchange_changed_on_common_rows"] = int((b.exchange_at_t_old != b.exchange_at_t_new).sum())
yr = m.assign(y=pd.to_datetime(m.date).dt.year).groupby(["y", "_merge"]).size().unstack(fill_value=0)
yr.to_csv(OUT / "eligibility_by_year.csv")
F = pd.read_parquet(ROOT / "outputs/phase3a1/build/c2023-12-29/membership_Xpit.parquet", columns=["symbol", "date", "exch", "pit_basis", "pit_conf", "in_universe"])
Fo = pd.read_parquet(ROOT / "outputs/phase3a/build/frame_X.parquet", columns=["symbol", "date", "exch", "tier"])
mm = Fo.merge(F, on=["symbol", "date"], how="inner", suffixes=("_old", "_new"))
R["membership_days_transition"] = (mm.exch_old + " -> " + mm.exch_new).value_counts().to_dict()
R["membership_old_HNX_by_new_basis"] = mm[mm.exch_old == "HNX"].groupby(["tier", "exch_new", "pit_basis"]).size().astype(int).sort_values(ascending=False).head(15).to_dict()
R["membership_old_HNX_by_new_basis"] = {"|".join(map(str, k)): v for k, v in R["membership_old_HNX_by_new_basis"].items()}
R["membership_days_transition"] = {k: int(v) for k, v in R["membership_days_transition"].items()}
for d_ in ("only_old_by_exchange_tier", "only_new_by_exchange_conf"):
    R[d_] = {"|".join(map(str, k)): v for k, v in R[d_].items()}
# rankings on common rows
def ranks(run, src_obs):
    S = pd.read_parquet(ROOT / f"outputs/phase3a/eval/{run}/scores.parquet")
    o = pd.read_parquet(src_obs, columns=["symbol", "date"])
    S = S.join(o, on="row")
    return S
A = ranks("X_rank_pe", ROOT / "outputs/phase3a/build/obs_X.parquet")
for run in ("Xpit_rank_pe_icb", "Xpit_rank_pe"):
    Bn = ranks(run, ROOT / "outputs/phase3a1/build/c2023-12-29/obs_Xpit.parquet")
    rr = {}
    for H in (22, 43):
        for mdl in ("lr_full", "hgb_full", "lr_baseline", "hgb_baseline", "single_sector_momentum"):
            if mdl not in Bn.columns:
                continue
            a = A[A.H == H][["symbol", "date", mdl]].copy(); bb = Bn[Bn.H == H][["symbol", "date", mdl]].copy()
            a["p"] = a.groupby("date")[mdl].rank(pct=True); bb["p"] = bb.groupby("date")[mdl].rank(pct=True)
            j = a.merge(bb, on=["symbol", "date"], suffixes=("_o", "_n"))
            jac = []
            for d_, g in pd.concat([a.assign(w="o"), bb.assign(w="n")]).groupby("date"):
                to = set(g[(g.w == "o") & (g.p > 0.9)].symbol); tn = set(g[(g.w == "n") & (g.p > 0.9)].symbol)
                if to and tn:
                    jac.append(len(to & tn) / len(to | tn))
            rr[f"H{H}_{mdl}"] = {"common_rows": len(j), "rank_corr_mean": float(j.groupby("date")[["p_o", "p_n"]].corr().xs("p_o", level=1)["p_n"].mean()),
                                 "top_decile_jaccard_mean": float(np.mean(jac))}
    R[f"rankings_X_vs_{run}"] = rr
json.dump(R, open(OUT / "compare_summary.json", "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str)[:6000])
