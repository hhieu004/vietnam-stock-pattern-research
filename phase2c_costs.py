#!/usr/bin/env python3
"""Phase 2C execution and cost sensitivity for models that are ALREADY CLOSED or descriptive (no new
hypothesis is tested here). Uses walk-forward test scores stored by phase2c_eval.py.

For every observation date t and model, the predicted top decile (same rule as the metrics: per-date
score percentile > 0.9) is bought as an equal-weight cohort and sold after H sessions. Each cohort pays one
round trip. Variants:
  entry timing   E0 close t (idealised: the signal uses the close of t) | E1 open t+1 | E2 close t+1
  fill rule      drop_unfilled: names not traded at t+1 drop out of the cohort (capital re-spread);
                 strict_cash: names not traded at t+1 or entered at a limit-up price (E1: open t+1 >= ceiling vs
                 close t; E2: close t+1 at ceiling) keep their slot in cash (0 return)
  liquidity      capital per cohort K in {1, 10, 50} bn VND, split equally; each name capped at 10% of its
                 trailing 22-session median traded value (bn VND) up to t; undeployed capital earns 0
  costs          brokerage per side {0.10, 0.15, 0.25, 0.35}%, sales tax 0.10% on the sell, slippage per side
                 {0, 0.10, 0.25, 0.50}%; 0.5% round trip is only the initial scenario
Reported: gross market-relative excess (top cohort minus the equal-weight eligible cross-section entered the
same way, both before costs) and net absolute return of the long-only cohort after costs. Excess over an
equal-weight market is not executable as such (no single-stock shorting on HOSE).
python scripts/phase2c_costs.py A_rank C_rank
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hosefeat import state as S  # noqa: E402
BLD = ROOT / "outputs/phase2c/build"; EVD = Path(__import__("os").environ.get("EVD", ROOT / "outputs/phase2c/eval")); OUT = ROOT / "outputs/phase2c/costs"; OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["lr_full", "lr_baseline", "hgb_full", "hgb_baseline", "single_momentum_rel67", "single_sector_momentum", "single_liquidity_rank"]
BROK = (0.0010, 0.0015, 0.0025, 0.0035); SLIP = (0.0, 0.0010, 0.0025, 0.0050); TAX = 0.0010; CAPS = (1.0, 10.0, 50.0)


def block_ci(v, b, R=2000, seed=1):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; n = len(v)
    if n < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(seed); out = np.empty(R)
    for i in range(R):
        st = rng.integers(0, max(n - b + 1, 1), int(np.ceil(n / b))); out[i] = v[(st[:, None] + np.arange(b)).ravel()[:n]].mean()
    return float(np.quantile(out, .025)), float(np.quantile(out, .975))


def run(name):
    U = name.split("_")[0]
    F = pd.read_parquet(BLD / f"frame_{U}.parquet")
    obs = pd.read_parquet(BLD / f"obs_{U}.parquet", columns=["symbol", "date", "di", "frame_row", "seg"])
    p, D, _ = S.build_daily(F, pd.Series(F.in_universe.to_numpy()))
    x = D.x.to_numpy(); seg = D.seg.to_numpy(); di = D.di.to_numpy(); fr = D.frame_row.to_numpy()
    n = len(D)
    # next panel row (same segment) and its session
    nxt_same = np.r_[seg[1:] == seg[:-1], False]
    raw_close = F.close.to_numpy(); raw_open = F.open.to_numpy(); ct = F.ct_pct.to_numpy()
    band = np.where(D.date.to_numpy() < np.datetime64("2013-01-16"), 0.05, 0.07)
    val = pd.Series(np.nan_to_num(F.value_match.to_numpy()[fr], nan=0.0))
    medv = val.groupby(seg).transform(lambda s: s.rolling(22, min_periods=5).median()).to_numpy()
    # position of each obs row in D
    pos = pd.Series(np.arange(n), index=pd.MultiIndex.from_arrays([D.symbol, D.di])).reindex(pd.MultiIndex.from_arrays([obs.symbol, obs.di])).to_numpy()
    assert not np.isnan(pos).any(); pos = pos.astype(int)
    SC = pd.read_parquet(EVD / name / "scores.parquet")
    rows, per = [], []
    for H in sorted(SC.H.unique()):
        s = SC[SC.H == H].set_index("row"); i = pos[s.index.to_numpy()]
        # forward path endpoints within the segment: last row with di <= target
        def endpoint(start_i, target_di):
            j = start_i.copy(); ok = np.ones(len(j), bool)
            # binary search per segment via sorted di inside segment: use searchsorted on (seg, di) key
            key = seg.astype(np.int64) * 10_000_000 + di
            tk = seg[start_i].astype(np.int64) * 10_000_000 + target_di
            jj = np.searchsorted(key, tk, side="right") - 1
            ok = (jj > start_i) & (seg[np.maximum(jj, 0)] == seg[start_i])
            # censored if the segment ends before the target session
            seg_end = np.searchsorted(key, seg[start_i].astype(np.int64) * 10_000_000 + 9_999_999, side="right") - 1
            ok &= di[seg_end] >= target_di
            return jj, ok
        t1 = i + 1; has1 = nxt_same[i] & (di[np.minimum(t1, n - 1)] == di[i] + 1)
        t1 = np.minimum(t1, n - 1)
        e0, ok0 = endpoint(i, di[i] + H)
        e1, ok1 = endpoint(t1, di[i] + 1 + H)
        g0 = np.where(ok0, x[e0] - x[i], np.nan)
        ro = raw_open[fr[t1]]; open_gap = np.where(ro > 0, np.log(raw_close[fr[t1]] / np.where(ro > 0, ro, 1.0)), np.nan)            # same-day ratio: basis-consistent
        g2 = np.where(ok1 & has1, x[e1] - x[t1], np.nan)
        g1 = np.where(ok1 & has1, x[e1] - x[t1] + open_gap, np.nan)
        lim_open = (raw_open[fr[t1]] / raw_close[fr[i]] - 1) >= band[t1] - 0.005
        lim_close = ct[fr[t1]] >= band[t1] * 100 - 0.5
        T = pd.DataFrame({"di": di[i], "g0": g0, "g1": g1, "g2": g2, "lim1": lim_open & has1, "lim2": lim_close & has1, "has1": has1, "medv": medv[i]})
        for m in MODELS:
            if m not in s.columns:
                continue
            t = T.assign(sc=s[m].to_numpy())
            t["rs"] = t.groupby("di").sc.rank(pct=True); top = t.rs > 0.9
            for E, col, lim in (("E0_close_t", "g0", None), ("E1_open_t1", "g1", "lim1"), ("E2_close_t1", "g2", "lim2")):
                for nofill in ((False,) if lim is None else (False, True)):
                    r = t[col].copy()
                    if nofill:   # strict: limit-up entry or no trade at t+1 -> that slot stays in cash (0 return)
                        r = r.where(~t[lim], 0.0).where(t.has1, 0.0)
                    mk = r.groupby(t.di).mean()                        # equal-weight eligible cross-section, same entry
                    tp = t[top].assign(r=r[top])
                    # liquidity cap: weight per name = min(K/n_top, 10% * medv); return on full K
                    for K in CAPS + (None,):
                        if K is None:
                            pr = tp.groupby("di").r.mean(); dep = pd.Series(1.0, index=pr.index)
                        else:
                            ntop = tp.groupby("di").r.transform("size")
                            w = np.minimum(K / ntop, 0.10 * tp.medv.fillna(0)) / K
                            w = w.where(tp.r.notna(), 0.0)
                            pr = (w * tp.r.fillna(0)).groupby(tp.di).sum(); dep = w.groupby(tp.di).sum()
                        excess = (pr - mk.reindex(pr.index)).dropna() if K is None else None
                        b = int(np.ceil(H / 5))
                        base = {"run": name, "H": H, "model": m, "entry": E, "fill_rule": "strict_cash" if nofill else "drop_unfilled", "capital_bn": K if K else "uncapped",
                                "dates": int(pr.notna().sum()), "deployed_share": float(dep.mean()),
                                "unfilled_t1_share": float((~t.loc[top, "has1"]).mean()) if E != "E0_close_t" else 0.0,
                                "limit_up_share": float(t.loc[top, lim].mean()) if lim else 0.0,
                                "gross_abs": float(pr.mean())}
                        if excess is not None:
                            lo, hi = block_ci(excess.to_numpy(), b); base.update({"gross_mktrel": float(excess.mean()), "gross_mktrel_lo95": lo, "gross_mktrel_hi95": hi})
                        for br in BROK:
                            for sl in SLIP:
                                rt = 2 * br + TAX + 2 * sl
                                net = pr - rt * dep                     # costs on the deployed part only
                                lo, hi = block_ci(net.to_numpy(), b) if (br, sl) in ((0.0015, 0.0), (0.0015, 0.0025), (0.0035, 0.005)) else (np.nan, np.nan)
                                rows.append({**base, "brokerage_side": br, "slippage_side": sl, "round_trip": rt, "net_abs": float(net.mean()),
                                             "net_abs_lo95": lo, "net_abs_hi95": hi, "net_positive_date_share": float((net > 0).mean())})
        print(name, H, "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / f"costs_{name}.csv", index=False)
    return R


if __name__ == "__main__":
    for v in sys.argv[1:]:
        run(v)
