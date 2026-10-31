#!/usr/bin/env python3
"""Phase 2B evaluation engine (design stage, 2012-2023; holdout locked).

python scripts/phase2b_eval.py <variant> [<variant> ...]     (variants defined in VARIANTS below)

Per variant and horizon, yearly expanding folds trained only on outcomes known before the cutoff minus
a 22-session embargo. Models: LR/HGB on baseline features, LR/HGB on baseline + structure, and
single-factor ranks (direction learned on training data). Test-row scores are stored, then per-date
metrics: AUC of the training label, rank IC (raw, beta-adjusted, industry-relative), and the
predicted top decile's mean forward log return (absolute, minus the equal-weight cross-section,
minus the own-industry mean), share of positive returns, max favourable / adverse excursion and
precision. Uncertainty: moving-block bootstrap over dates (block = H sessions) combined with a
10-group symbol jackknife (se_total = sqrt(se_block^2 + se_jack^2)).
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hosefeat import state as S  # noqa: E402

B = ROOT / "outputs/phase2b/build"; OUTR = ROOT / "outputs/phase2b/eval"
YEARS = range(2012, 2024); EMB = 22; STRIDE = 5; SEED = 0; NJACK = 10
GROUPS = {
    "compression": ["vol_contr_6_67", "vol_contr_22_146", "range_comp_22", "range_comp_67"],
    "liquidity_transition": ["liq_trans_6_67", "liq_trans_22_146"],
    "volume_price": ["upval_22", "upval_67", "pvcorr_22", "pvcorr_67"],
    "extremes": ["dist_high_long", "dist_low_long"],
    "dc_state": ["dc_mode", "dc_runup_z", "dc_drawdn_z", "dc_age"],
    "limit_days": ["ceil_22", "ceil_67", "floor_22"],
    "industry_relative": ["ind_rel_22", "ind_rel_67", "ind_rel_146"],
}
SINGLE = {"momentum_rel67": "rel_67", "momentum_rel22": "rel_22", "reversal_rel6": "rel_6", "market_beta": "beta_146",
          "liquidity_rank": "liq_rank_67", "sector_momentum": "ind_mom_67", "volatility": "vol_67"}
BASEV = dict(universe="v2", industry="icb2", label="q10", target="class", filt="none", censor="drop", hs=(22, 43, 67, 105, 146),
             learners=("lr", "hgb"), ablation=False)
VARIANTS = {
    "main": {},
    "label_q20": dict(label="q20", hs=(22, 43)),
    "label_rank": dict(target="rank", hs=(22, 43)),
    "label_badj": dict(label="badj10", hs=(22, 43)),
    "label_indrel": dict(label="indrel10", hs=(22, 43)),
    "univ_strict": dict(universe="strict", hs=(22, 43)),
    "ind_none": dict(industry="none", hs=(22, 43)),
    "ind_icb1": dict(industry="icb1", hs=(22, 43)),
    "ind_icb3": dict(industry="icb3", hs=(22, 43)),
    "filt_no_ca": dict(filt="no_ca", hs=(22, 43)),
    "filt_qa0": dict(filt="qa0", hs=(22, 43)),
    "filt_no_gaps": dict(filt="no_gaps", hs=(22, 43)),
    "cens_worst": dict(censor="worst", hs=(22, 43)),
    "cens_best": dict(censor="best", hs=(22, 43)),
    "strict_no_industry": dict(universe="strict", industry="none", hs=(22, 43)),
    "ablation": dict(hs=(22, 43), ablation=True),
}


def prepare(cfg):
    obs = pd.read_parquet(B / f"obs_{cfg['universe']}.parquet")
    alldi = pd.read_parquet(B / "membership_v2_vs_strict.parquet", columns=["date"]).date.drop_duplicates().sort_values().to_numpy()
    ind_col = {"none": None, "icb1": "icb1", "icb2": "icb2", "icb3": "icb3"}[cfg["industry"]]
    for L in (22, 67, 146):
        if ind_col is None:
            obs[f"ind_mom_{L}"] = np.nan; obs[f"ind_rel_{L}"] = np.nan; continue
        g = obs.groupby(["di", ind_col])[f"rel_{L}"]
        s, c = g.transform("sum"), g.transform("count")
        loo = (s - obs[f"rel_{L}"]) / (c - 1)
        obs[f"ind_mom_{L}"] = np.where((c >= 3) & obs[ind_col].notna(), loo, np.nan)
        obs[f"ind_rel_{L}"] = obs[f"rel_{L}"] - obs[f"ind_mom_{L}"]
    sector = [] if ind_col is None else ["ind_mom_22", "ind_mom_67", "ind_mom_146"]
    base = sorted({c for v in S.BASELINE.values() for c in v}) + sector
    groups = {k: v for k, v in GROUPS.items() if not (k == "industry_relative" and ind_col is None)}
    struct = [c for v in groups.values() for c in v]
    cols = sorted(set(base + struct + list(SINGLE.values())))
    dl = set(S.DATE_LEVEL)
    XR = pd.DataFrame({c: (obs[c].to_numpy(float) if c in dl else obs.groupby("di")[c].rank(pct=True).to_numpy()) for c in cols}, index=obs.index)
    return obs, XR, alldi, base, groups


def labels_for(obs, cfg, H):
    """training label y, evaluation columns; censored rows handled per cfg['censor']"""
    o = obs
    fr, kd = o[f"fwd_rank_{H}"].copy(), pd.to_datetime(o[f"known_date_{H}"])
    cen = o[f"censor_{H}"]
    fill = cen.isin(["symbol_data_ends", "left_universe", "qa_path_break"]) & kd.notna()
    if cfg["censor"] in ("worst", "best"):
        v = 0.0 if cfg["censor"] == "worst" else 1.0
        # re-rank the date including the bounded rows: bounded rows sit at the bottom (worst) or the top (best)
        tmp = o[f"fwd_{H}"].copy(); tmp[fill] = -np.inf if v == 0 else np.inf
        fr = tmp.groupby(o.di).rank(pct=True)
        fr[tmp.isna()] = np.nan
    q = {"q10": .1, "q20": .2, "badj10": .1, "indrel10": .1}[cfg["label"]]
    if cfg["label"] == "badj10":
        src = o[f"fwd_badj_rank_{H}"]
    elif cfg["label"] == "indrel10":
        src = o[f"fwd_indrel_{H}"].groupby(o.di).rank(pct=True)
    else:
        src = fr
    y = np.where(src.notna(), (src >= 1 - q).astype(float), np.nan)
    return pd.Series(y, index=o.index), fr, kd, fill


def fit_predict(kind, target, Xtr, ytr, Xte, rtr):
    if kind == "lr":
        mu = Xtr.mean(); sd = Xtr.std().replace(0, 1)
        f = lambda X: ((X - mu) / sd).fillna(0.0)
        if target == "rank":
            return Ridge(alpha=1.0).fit(f(Xtr), rtr).predict(f(Xte))
        return LogisticRegression(C=1.0, max_iter=500).fit(f(Xtr), ytr.astype(int)).predict_proba(f(Xte))[:, 1]
    if target == "rank":
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                             l2_regularization=1.0, early_stopping=False, random_state=SEED).fit(Xtr, rtr).predict(Xte)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                          l2_regularization=1.0, early_stopping=False, random_state=SEED).fit(Xtr, ytr.astype(int)).predict_proba(Xte)[:, 1]


def run_variant(name):
    cfg = dict(BASEV); cfg.update(VARIANTS[name])
    out = OUTR / name; out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    obs, XR, alldi, base, groups = prepare(cfg)
    struct = [c for v in groups.values() for c in v]
    models = {"baseline": base, "full": base + struct}
    if cfg["ablation"]:
        for g, cs in groups.items():
            models[f"full_minus_{g}"] = [c for c in base + struct if c not in cs]
            models[f"baseline_plus_{g}"] = base + cs
    filt = {"none": np.ones(len(obs), bool),
            "no_ca": (obs.ca_unconfirmed_in_lookback == 0).to_numpy(),
            "qa0": (obs.qa_severity_t == 0).to_numpy(),
            "no_gaps": (obs.notrade_gaps_in_lookback == 0).to_numpy()}[cfg["filt"]]
    allscores = []
    for H in cfg["hs"]:
        y, fr, kd, fill = labels_for(obs, cfg, H)
        ok = y.notna().to_numpy() & filt
        if cfg["filt"] == "no_ca":
            ok &= (obs[f"ca_unconfirmed_in_fwd_{H}"].fillna(1) == 0).to_numpy()
        D = obs[ok]; dd = pd.to_datetime(D.date)
        # when censored rows are bounded, their outcome is known when the stock leaves (approximated by the horizon date)
        for Y in YEARS:
            cut_e = alldi[np.searchsorted(alldi, np.datetime64(f"{Y}-01-01")) - EMB]
            trm = (dd < cut_e) & (kd[D.index] < cut_e)
            tr, te = D[trm], D[D.year == Y]
            assert kd[tr.index].max() < cut_e
            if len(tr) < 5000 or len(te) == 0:
                continue
            sc = pd.DataFrame({"row": te.index, "H": H, "Y": Y})
            for kind in cfg["learners"]:
                for mname, cols in models.items():
                    if kind == "hgb" and cfg["ablation"] and mname not in ("baseline", "full") and H != 22:
                        continue
                    sc[f"{kind}_{mname}"] = fit_predict(kind, cfg["target"], XR.loc[tr.index, cols], y[tr.index], XR.loc[te.index, cols], fr[tr.index].fillna(0.5))
            for sname, c in SINGLE.items():
                if c.startswith("ind_") and cfg["industry"] == "none":
                    continue
                a = XR.loc[tr.index, c].to_numpy(); yy = y[tr.index].to_numpy(); m = ~np.isnan(a)
                if m.sum() < 1000:
                    continue
                ra = rankdata(a[m]); pos = yy[m] == 1
                if cfg["target"] == "rank":   # direction learned against the training target itself
                    rr = fr[tr.index].to_numpy()[m]; ok2 = ~np.isnan(rr)
                    sgn = 1 if np.corrcoef(ra[ok2], rankdata(rr[ok2]))[0, 1] >= 0 else -1
                else:
                    auc = (ra[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
                    sgn = 1 if auc >= .5 else -1
                sc[f"single_{sname}"] = sgn * XR.loc[te.index, c].fillna(0.5).to_numpy()
            allscores.append(sc)
            print(name, H, Y, len(tr), len(te), round(time.time() - T0, 1), flush=True)
    SC = pd.concat(allscores, ignore_index=True)
    SC.to_parquet(out / "scores.parquet", index=False)
    json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, open(out / "config.json", "w"), indent=1)
    return SC


if __name__ == "__main__":
    for v in sys.argv[1:]:
        run_variant(v)
