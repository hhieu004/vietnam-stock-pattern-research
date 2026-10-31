#!/usr/bin/env python3
"""Phase 3A.1 end-to-end temporal truncation test.

For each historical cutoff c the whole pipeline is rebuilt from source rows dated <= c:
  raw CafeF (SQL WHERE date <= c) -> Phase 0 QA (scripts/phase3a1_qa.py) -> membership -> exchange-specific QA ->
  features -> eligibility (scripts/phase3a1_build.py) -> the walk-forward fold of year(c) refit and used to predict
  every eligible observation dated <= c (frozen Phase 2C rank specification, industry excluded).
Every stage is compared with the full historical reconstruction (cutoff 2023-12-29) on dates <= c.
python scripts/phase3a1_truncation.py 2017-06-30 2019-06-28 2021-04-30
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hosefeat import state as S  # noqa: E402
FULL = "2023-12-29"; QA = ROOT / "outputs/phase3a1/qa"; BLD = ROOT / "outputs/phase3a1/build"; OUT = ROOT / "outputs/phase3a1/truncation"
OUT.mkdir(parents=True, exist_ok=True)


def _load(name, path):
    saved = list(sys.argv); sys.argv = [sys.argv[0]]
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.argv = saved; return m


BUILD = _load("b3a1", ROOT / "scripts/phase3a1_build.py")
EV = _load("ev3a1", ROOT / "scripts/phase2b_eval.py")
S.BASELINE = {k: v for k, v in S.BASELINE.items() if k != "price"}
QCOLS = ["is_traded", "ret_log", "move_class", "usable_return", "qa_severity", "f_nonhose_year", "ct_pct", "value_match"]
MODELS = ["lr_full", "lr_baseline", "hgb_full", "hgb_baseline"]


def diff_mask(x, y):
    if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(x):
        return ~np.isclose(x.astype(float), y.astype(float), atol=1e-10, equal_nan=True)
    return ~((x == y) | (x.isna() & y.isna()))


def describe(dates, c, cal):
    near = cal[max(0, np.searchsorted(cal, np.datetime64(c), side="right") - 60)]
    d = pd.to_datetime(dates)
    return {"rows": int(len(d)), "within_last_60_sessions": int((d >= near).sum()), "by_year": d.dt.year.value_counts().sort_index().to_dict()}


def fold_scores(src, c):
    cfg = dict(EV.BASEV); cfg.update(universe="Xpit", industry="none", target="rank", hs=(22, 43), learners=("lr", "hgb"))
    EV.B = src
    obs, XR, alldi, base, groups = EV.prepare(cfg)
    struct = [x for v in groups.values() for x in v]; models = {"baseline": base, "full": base + struct}
    dd = pd.to_datetime(obs.date); Y = c.year; parts = []
    for H in cfg["hs"]:
        y, fr, kd, fill = EV.labels_for(obs, cfg, H)
        cut_e = alldi[np.searchsorted(alldi, np.datetime64(f"{Y}-01-01")) - EV.EMB]
        trm = y.notna() & (dd < cut_e) & (kd < cut_e)
        tr = obs[trm]; te = obs[(obs.year == Y) & (dd <= c)]
        sc = pd.DataFrame({"symbol": te.symbol.to_numpy(), "date": te.date.to_numpy(), "H": H, "n_train": len(tr)})
        for kind in cfg["learners"]:
            for mname, cols in models.items():
                sc[f"{kind}_{mname}"] = EV.fit_predict(kind, "rank", XR.loc[tr.index, cols], y[tr.index], XR.loc[te.index, cols], fr[tr.index].fillna(0.5))
        parts.append(sc)
    return pd.concat(parts, ignore_index=True), obs


def main(cutoffs):
    full_qa = pd.read_pickle(QA / f"c{FULL}" / "_qa_frame.pkl")
    full_mem = pd.read_parquet(BLD / f"c{FULL}" / "membership_Xpit.parquet")
    full_obs = pd.read_parquet(BLD / f"c{FULL}" / "obs_Xpit.parquet")
    full_sc = pd.read_parquet(ROOT / "outputs/phase3a/eval/Xpit_rank_pe/scores.parquet")
    full_sc = full_sc.merge(full_obs[["symbol", "date"]].reset_index().rename(columns={"index": "row"}), on="row")
    cal = np.sort(full_qa.date.unique())
    feats = sorted(set(sum(S.BASELINE.values(), [])) | set(S.STRUCTURE) | {"hist_rows", "sigma_pit"})
    R = json.load(open(OUT / "truncation_results.json")) if (OUT / "truncation_results.json").exists() else {}
    for c_ in cutoffs:
        c = pd.Timestamp(c_); r = {}
        out_c = BLD / f"c{c_}"
        if not (out_c / "obs_Xpit.parquet").exists():
            BUILD.build(c_, QA / f"c{c_}", out_c)
        Fdates = pd.read_parquet(out_c / "frame_Xpit.parquet", columns=["date"]).date
        pd.DataFrame({"date": np.sort(Fdates.unique())}).to_parquet(out_c / "membership_v2_vs_strict.parquet", index=False)
        # 1-2. raw rows and Phase 0 QA
        q = pd.read_pickle(QA / f"c{c_}" / "_qa_frame.pkl")
        a = full_qa[full_qa.date <= c][["symbol", "date"] + QCOLS].merge(q[["symbol", "date"] + QCOLS], on=["symbol", "date"], how="outer", suffixes=("_f", "_c"), indicator=True)
        r["raw_rows"] = {"full_reconstruction": int((a._merge != "right_only").sum()), "truncated": int((a._merge != "left_only").sum()), "unmatched": int((a._merge != "both").sum())}
        b = a[a._merge == "both"]
        r["qa"] = {}
        for col in QCOLS:
            m = diff_mask(b[f"{col}_f"], b[f"{col}_c"])
            r["qa"][col] = describe(b.date[m], c, cal)
        qs_f = json.load(open(QA / f"c{FULL}" / "phase0_qa_summary.json"))["derived_params"]
        qs_c = json.load(open(QA / f"c{c_}" / "phase0_qa_summary.json"))["derived_params"]
        r["qa_parameters_full_vs_truncated"] = {k: [qs_f.get(k), qs_c.get(k)] for k in qs_f if qs_f.get(k) != qs_c.get(k)}
        # 3. membership
        mc = pd.read_parquet(out_c / "membership_Xpit.parquet")
        mm = full_mem[full_mem.date <= c].merge(mc, on=["symbol", "date"], how="outer", suffixes=("_f", "_c"), indicator=True)
        both = mm[mm._merge == "both"]
        r["membership"] = {"rows_only_full": int((mm._merge == "left_only").sum()), "rows_only_truncated": int((mm._merge == "right_only").sum())}
        for col in ("exch", "in_universe", "pit_conf", "pit_basis"):
            m = diff_mask(both[f"{col}_f"].astype(str), both[f"{col}_c"].astype(str))
            r["membership"][col] = describe(both.date[m], c, cal)
            if col == "pit_basis" and m.any():
                r["membership"]["pit_basis_transitions"] = (both[m][f"{col}_f"].astype(str) + " -> " + both[m][f"{col}_c"].astype(str)).value_counts().head(10).to_dict()
        # 4-5. eligibility and features
        oc = pd.read_parquet(out_c / "obs_Xpit.parquet")
        fo = full_obs[pd.to_datetime(full_obs.date) <= c]
        ko = fo[["symbol", "date"] + feats].merge(oc[["symbol", "date"] + feats], on=["symbol", "date"], how="outer", suffixes=("_f", "_c"), indicator=True)
        r["eligibility"] = {"full_only": describe(ko.date[ko._merge == "left_only"], c, cal), "truncated_only": describe(ko.date[ko._merge == "right_only"], c, cal),
                            "both": int((ko._merge == "both").sum())}
        kb = ko[ko._merge == "both"]; anyd = np.zeros(len(kb), bool); fd = {}
        for f in feats:
            m = diff_mask(kb[f"{f}_f"], kb[f"{f}_c"]); anyd |= m
            if m.any():
                fd[f] = int(m.sum())
        mag = {}
        for f in fd:
            a_ = np.abs(kb[f"{f}_f"].astype(float) - kb[f"{f}_c"].astype(float))
            mag[f] = {"max": float(np.nanmax(a_)), "p99": float(np.nanquantile(a_, .99)), "median": float(np.nanmedian(a_))}
        r["features"] = {"rows_any_feature_differs": describe(kb.date[anyd], c, cal), "by_feature": fd, "abs_diff": mag}
        # 6. predictions of the fold containing c
        sc, _ = fold_scores(out_c, c)
        fs = full_sc[(full_sc.Y == c.year) & (pd.to_datetime(full_sc.date) <= c)]
        pm = fs[["symbol", "date", "H"] + MODELS].merge(sc[["symbol", "date", "H"] + MODELS], on=["symbol", "date", "H"], how="outer", suffixes=("_f", "_c"), indicator=True)
        pb = pm[pm._merge == "both"]
        r["predictions"] = {"full_only": int((pm._merge == "left_only").sum()), "truncated_only": int((pm._merge == "right_only").sum()), "both": int(len(pb)),
                            "n_train_truncated": int(sc.n_train.iloc[0])}
        for mdl in MODELS:
            d = np.abs(pb[f"{mdl}_f"] - pb[f"{mdl}_c"])
            rk = pb.groupby(["date", "H"])[[f"{mdl}_f", f"{mdl}_c"]].rank(pct=True)
            topf, topc = rk[f"{mdl}_f"] > 0.9, rk[f"{mdl}_c"] > 0.9
            r["predictions"][mdl] = {"identical_rows": int((d < 1e-9).sum()), "max_abs_diff": float(d.max()) if len(d) else None,
                                     "rank_corr_mean": float(pb.assign(a=rk[f"{mdl}_f"], b=rk[f"{mdl}_c"]).groupby(["date", "H"])[["a", "b"]].corr().xs("a", level=2)["b"].mean()) if len(pb) else None,
                                     "top_decile_agreement": float((topf == topc).mean()) if len(pb) else None}
        R[c_] = r
        import gc; gc.collect()
        json.dump(R, open(OUT / "truncation_results.json", "w"), indent=1, default=str)
        print(c_, json.dumps({k: (v if k != "qa" else {kk: vv["rows"] for kk, vv in v.items()}) for k, v in r.items() if k not in ("features",)}, default=str)[:2500], flush=True)
    return R


if __name__ == "__main__":
    main(sys.argv[1:])
