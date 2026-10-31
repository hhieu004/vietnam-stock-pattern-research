#!/usr/bin/env python3
"""Phase 3A walk-forward engine with SEPARATED eligibility (infrastructure correction, no new model search).

The frozen Phase 2B engine built each fold's test set after dropping rows whose future label was unknown
(`y.notna()`), so a stock whose outcome was later censored (delisting, transfer, research end) received no score,
something a live scanner could never do. Here the three stages are separate:
  training eligibility   : label known AND outcome-known date < fold cutoff minus a 22-session embargo
                           (identical to the frozen engine: the fitted models are the same);
  prediction eligibility : EVERY observation row of the test year (in the PIT universe, traded at t, enough
                           history, PIT sigma defined) receives a score, whatever its future outcome;
  evaluation eligibility : decided later, in phase3a_metrics.py (known / completed elsewhere / unknown).
Models, features, hyper-parameters, folds and single-factor sign rules are the frozen ones (scripts/phase2b_eval.py).

python scripts/phase3a_engine.py <run> ...      runs: C_rank_pe, C_q10_pe, X_rank_pe (see RUNS)
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hosefeat import state as S  # noqa: E402


def _load(name, path):
    saved = list(sys.argv); sys.argv = [sys.argv[0]]
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.argv = saved; return m


EV = _load("ev3a", ROOT / "scripts/phase2b_eval.py")
S.BASELINE = {k: v for k, v in S.BASELINE.items() if k != "price"}     # as in Phase 2C (ES has no raw price)
OUTR = ROOT / "outputs/phase3a/eval"
RUNS = {
    "C_rank_pe": dict(src=ROOT / "outputs/phase2c/build", universe="C", target="rank", hs=(22, 43), learners=("lr", "hgb")),
    "C_q10_pe": dict(src=ROOT / "outputs/phase2c/build", universe="C", target="class", hs=(22, 43), learners=("lr", "hgb")),
    "X_rank_pe": dict(src=ROOT / "outputs/phase3a/build", universe="X", target="rank", hs=(22, 43), learners=("lr", "hgb")),
    # Phase 3A.1: point-in-time universe built from holdout-free QA; industry snapshot is not PIT -> excluded in the PIT run
    "Xpit_rank_pe": dict(src=ROOT / "outputs/phase3a1/build/c2023-12-29", universe="Xpit", industry="none", target="rank", hs=(22, 43), learners=("lr", "hgb")),
    "Xpit_rank_pe_icb": dict(src=ROOT / "outputs/phase3a1/build/c2023-12-29", universe="Xpit", target="rank", hs=(22, 43), learners=("lr", "hgb")),
}


def run(name):
    r = RUNS[name]; cfg = dict(EV.BASEV); cfg.update({k: v for k, v in r.items() if k != "src"})
    EV.B = r["src"]
    out = OUTR / name; out.mkdir(parents=True, exist_ok=True); T0 = time.time()
    obs, XR, alldi, base, groups = EV.prepare(cfg)
    struct = [c for v in groups.values() for c in v]
    models = {"baseline": base, "full": base + struct}
    dd = pd.to_datetime(obs.date)
    parts = []
    for H in cfg["hs"]:
        y, fr, kd, fill = EV.labels_for(obs, cfg, H)
        lab = y.notna()
        for Y in EV.YEARS:
            cut_e = alldi[np.searchsorted(alldi, np.datetime64(f"{Y}-01-01")) - EV.EMB]
            trm = lab & (dd < cut_e) & (kd < cut_e)
            tr = obs[trm]
            te = obs[obs.year == Y]                     # prediction eligibility: every row, label known or not
            assert kd[tr.index].max() < cut_e
            if len(tr) < 5000 or len(te) == 0:
                continue
            sc = pd.DataFrame({"row": te.index, "H": H, "Y": Y, "label_known": lab[te.index].to_numpy(),
                               "censor": obs.loc[te.index, f"censor_{H}"].to_numpy()})
            for kind in cfg["learners"]:
                for mname, cols in models.items():
                    sc[f"{kind}_{mname}"] = EV.fit_predict(kind, cfg["target"], XR.loc[tr.index, cols], y[tr.index], XR.loc[te.index, cols], fr[tr.index].fillna(0.5))
            for sname, c in EV.SINGLE.items():
                a = XR.loc[tr.index, c].to_numpy(); yy = y[tr.index].to_numpy(); m = ~np.isnan(a)
                if m.sum() < 1000:
                    continue
                ra = rankdata(a[m]); pos = yy[m] == 1
                if cfg["target"] == "rank":
                    rr = fr[tr.index].to_numpy()[m]; ok2 = ~np.isnan(rr)
                    sgn = 1 if np.corrcoef(ra[ok2], rankdata(rr[ok2]))[0, 1] >= 0 else -1
                else:
                    auc = (ra[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
                    sgn = 1 if auc >= .5 else -1
                sc[f"single_{sname}"] = sgn * XR.loc[te.index, c].fillna(0.5).to_numpy()
            parts.append(sc)
            print(name, H, Y, len(tr), len(te), int((~lab[te.index]).sum()), round(time.time() - T0, 1), flush=True)
    SC = pd.concat(parts, ignore_index=True); SC.to_parquet(out / "scores.parquet", index=False)
    json.dump({k: (list(v) if isinstance(v, tuple) else str(v) if isinstance(v, Path) else v) for k, v in {**cfg, "src": r["src"]}.items()}, open(out / "config.json", "w"), indent=1)


if __name__ == "__main__":
    for v in sys.argv[1:]:
        run(v); print("finished", v, flush=True)
