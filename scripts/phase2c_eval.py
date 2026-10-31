#!/usr/bin/env python3
"""Phase 2C survivorship / vendor sensitivity: re-run the frozen Phase 2B engine (same folds, embargo,
learners, hyper-parameters, single-factor baselines, metrics and two-way uncertainty) on the Phase 2C
universes. The only change to the feature set: the raw price level (log_raw_price) is removed from the
baseline in every Phase 2C run, because ES carries adjusted prices only (Phase 2B results with the
feature are kept unchanged for reference).

python scripts/phase2c_eval.py <run> [<run> ...]   e.g.  A_q10 Ac_rank D_follow_q10
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hosefeat import state as S  # noqa: E402

def _load(name, path):
    saved = list(sys.argv); sys.argv = [sys.argv[0]]
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.argv = saved; return m

EV = _load("ev2c", ROOT / "scripts/phase2b_eval.py")
MET = _load("met2c", ROOT / "scripts/phase2b_metrics.py")
MET.EV = EV
S.BASELINE = {k: v for k, v in S.BASELINE.items() if k != "price"}
EV.S = S
EV.B = ROOT / "outputs/phase2c/build"
EV.OUTR = MET.OUTR = ROOT / "outputs/phase2c/eval"
H_RUN = (22, 43)
for U in ("A", "Ac", "B", "C", "D"):
    EV.VARIANTS[f"{U}_q10"] = dict(universe=U, hs=H_RUN)
    EV.VARIANTS[f"{U}_rank"] = dict(universe=U, target="rank", hs=H_RUN)
for U in ("B", "D"):
    EV.VARIANTS[f"{U}_follow_q10"] = dict(universe=f"{U}|follow", hs=H_RUN)
    EV.VARIANTS[f"{U}_follow_rank"] = dict(universe=f"{U}|follow", target="rank", hs=H_RUN)

_prep = EV.prepare


def prepare(cfg):
    u = cfg["universe"]
    if "|follow" not in u:
        return _prep(cfg)
    base = u.split("|")[0]
    obs = pd.read_parquet(EV.B / f"obs_{base}.parquet")
    for H in (22, 43, 67, 105, 146):
        fill = obs[f"fwd_{H}"].isna() & obs[f"ffw_{H}"].notna()
        obs[f"filled_{H}"] = fill
        obs[f"fwd_{H}"] = obs[f"fwd_{H}"].where(~fill, obs[f"ffw_{H}"])
        obs[f"mfe_{H}"] = obs[f"mfe_{H}"].where(~fill, obs[f"ffw_mfe_{H}"])
        obs[f"mae_{H}"] = obs[f"mae_{H}"].where(~fill, obs[f"ffw_mae_{H}"])
        obs.loc[fill, f"censor_{H}"] = ""
        k = obs[f"fwd_{H}"].notna(); g = obs[k].groupby("di")[f"fwd_{H}"]
        obs[f"fwd_rank_{H}"] = g.rank(pct=True).reindex(obs.index)
        obs[f"fwd_mktrel_{H}"] = obs[f"fwd_{H}"] - obs.di.map(g.mean())
        for q in (0.1, 0.2):
            obs[f"leader_q{int(q * 100)}_{H}"] = np.where(k, (obs[f"fwd_rank_{H}"] >= 1 - q).astype(float), np.nan)
        # beta-adjusted and industry-relative versions are recomputed for filled rows from the same ES path
        gi = obs.groupby(["di", "icb2"])[f"fwd_{H}"]; s_, c_ = gi.transform("sum"), gi.transform("count")
        obs[f"fwd_indrel_{H}"] = np.where((c_ >= 3) & obs.icb2.notna(), obs[f"fwd_{H}"] - (s_ - obs[f"fwd_{H}"]) / (c_ - 1), np.nan)
        obs[f"fwd_badj_rank_{H}"] = obs[f"fwd_badj_rank_{H}"].where(~fill, np.nan)
    tmp = EV.B / f"obs_{base}_follow.parquet"
    obs.to_parquet(tmp, index=False)
    c2 = dict(cfg); c2["universe"] = f"{base}_follow"
    return _prep(c2)


EV.prepare = prepare
if __name__ == "__main__":
    for v in sys.argv[1:]:
        EV.run_variant(v)
        MET.evaluate(v)
        print("finished", v, flush=True)
