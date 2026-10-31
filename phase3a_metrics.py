#!/usr/bin/env python3
"""Phase 3A evaluation with separated eligibility.

For a corrected run (phase3a_engine.py) every observation was scored. Evaluation keeps three groups apart:
  known      outcome observed inside the research universe (the frozen engine's only test rows);
  completed  outcome censored in the universe (delisting, transfer, path break) but completed on EasyStock closes
             on any exchange (follow-through, outcome from the close of t);
  unknown    neither; bounded by the date's worst / best known market-relative outcome.
The top decile is formed among ALL scored stocks of the date (what a live scanner would have held).
Writes outputs/phase3a/metrics/<run>/: per_date.parquet, summary.csv, coverage.csv; and for runs with an original
counterpart, comparison.csv (original = frozen labelled-only test set).
python scripts/phase3a_metrics.py C_rank_pe C_q10_pe X_rank_pe
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); EXT = ROOT.parent / "ext"
EVD = ROOT / "outputs/phase3a/eval"; OUTM = ROOT / "outputs/phase3a/metrics"
ORIG = {"C_rank_pe": ROOT / "outputs/phase2c/eval/C_rank", "C_q10_pe": ROOT / "outputs/phase2c/eval/C_q10"}
MODELS = ["lr_full", "lr_baseline", "hgb_full", "hgb_baseline", "single_momentum_rel67", "single_sector_momentum", "single_liquidity_rank", "single_volatility"]
HOLD = pd.Timestamp("2024-01-01")


def es_follow(ob, Hs):
    """forward log return from the close of t over H sessions on EasyStock closes (any exchange); NaN if unavailable."""
    es = pd.read_csv(EXT / "esall/EasyStock_ToanTT_DEN_2023.csv", dtype={"Ticker": str}, parse_dates=["Date"], usecols=["Ticker", "Date", "Close", "Volume"])
    es = es[(es.Date < HOLD) & (es.Volume > 0)].rename(columns={"Ticker": "symbol", "Date": "date", "Close": "close"})
    rec = pd.read_csv(EXT / "es14/HOSE_11_missing_symbols_2009_2023_RAW.csv", dtype={"Ticker": str}, parse_dates=["Date"], usecols=["Ticker", "Date", "Close", "Volume"])
    rec = rec[(rec.Date < HOLD) & (rec.Volume > 0) & rec.Ticker.isin(["HVG", "KSH"])].rename(columns={"Ticker": "symbol", "Date": "date", "Close": "close"})
    es = pd.concat([es[~es.symbol.isin(["HVG", "KSH"])], rec])
    cal = np.sort(pd.read_parquet(ROOT / "outputs/phase2b/build/membership_v2_vs_strict.parquet", columns=["date"]).date.unique())
    cal = cal[cal < np.datetime64(HOLD)]; ci = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))
    es = es[es.date.isin(ci.index)]; es["di"] = ci.reindex(es.date).to_numpy()
    BY = {s: (q.di.to_numpy(), np.log(q.close.to_numpy())) for s, q in es.sort_values(["symbol", "di"]).groupby("symbol")}
    out = {}
    for H in Hs:
        f = np.full(len(ob), np.nan)
        for s, idx in ob.groupby("symbol").indices.items():
            if s not in BY:
                continue
            d, lp = BY[s]; t = ob.di.to_numpy()[idx]
            i0 = np.searchsorted(d, t, side="right") - 1; goal = t + H
            i1 = np.searchsorted(d, goal, side="right") - 1
            ok = (i0 >= 0) & (d[np.maximum(i0, 0)] == t) & (goal <= len(cal) - 1) & (i1 > i0) & (d[-1] >= goal)
            f[idx] = np.where(ok, lp[np.maximum(i1, 0)] - lp[np.maximum(i0, 0)], np.nan)
        out[H] = f
    return out


def block_se(v, b, R=1000, seed=1):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; n = len(v); rng = np.random.default_rng(seed); o = np.empty(R)
    for i in range(R):
        st = rng.integers(0, max(n - b + 1, 1), int(np.ceil(n / b))); o[i] = v[(st[:, None] + np.arange(b)).ravel()[:n]].mean()
    return float(o.std())


def per_date(T, s, top_q=0.9):
    t = T.assign(s=s); g = t.groupby("di")
    t["rs"] = g.s.rank(pct=True); top = t[t.rs > top_q]
    k = t.known
    # AUC / IC on known outcomes only (ranks among known rows)
    tk = t[k].copy(); gk = tk.groupby("di")
    tk["rk"] = gk.s.rank(); tk["fr_rank"] = gk.fwd.rank()
    P = gk.y.sum(); N = gk.size()
    auc = (tk[tk.y == 1].groupby("di").rk.sum() - P * (P + 1) / 2) / (P * (N - P))
    ic = tk.groupby("di")[["rk", "fr_rank"]].corr().xs("rk", level=1)["fr_rank"]
    tp = top.groupby("di")
    res = pd.DataFrame({
        "n_scored": g.size(), "n_known": g.known.sum(), "top_n": tp.size(), "top_unknown_share": 1 - tp.known.mean(),
        "top_completed_share": tp.completed.mean(),
        "auc_known": auc, "ic_known": ic,
        "top_mktrel_known": top[top.known].groupby("di").mktrel.mean(),
        "top_mktrel_followed": top[top.known | top.completed].groupby("di").mktrel_f.mean(),
        "top_mktrel_worst": tp.mktrel_lo.mean(), "top_mktrel_best": tp.mktrel_hi.mean(),
        "top_mae_known": top[top.known].groupby("di").mae.mean()})
    return res[(res.n_known >= 30)]


def evaluate(run):
    cfg = json.load(open(EVD / run / "config.json"))
    SC = pd.read_parquet(EVD / run / "scores.parquet")
    src = Path(cfg["src"]); U = cfg["universe"]; Hs = sorted(SC.H.unique())
    cols = ["symbol", "date", "di", "year", "exch_status"] + [f"{p}_{H}" for H in Hs for p in ("fwd", "fwd_rank", "fwd_mktrel", "leader_q10", "mae", "censor")]
    ob = pd.read_parquet(src / f"obs_{U}.parquet", columns=cols + (["exchange_at_t"] if U.startswith("X") else []))
    FF = es_follow(ob, Hs)
    out = OUTM / run; out.mkdir(parents=True, exist_ok=True)
    rows, cov, cmp_rows, pds = [], [], [], []
    for H in Hs:
        S_ = SC[SC.H == H].set_index("row")
        o = ob.loc[S_.index]
        known = S_.label_known.to_numpy()
        fwd = o[f"fwd_{H}"].to_numpy()
        ff = FF[H][ob.index.get_indexer(S_.index)]
        T = pd.DataFrame({"di": o.di.to_numpy(), "year": o.year.to_numpy(), "known": known, "fwd": fwd, "y": o[f"leader_q10_{H}"].to_numpy(),
                          "mae": o[f"mae_{H}"].to_numpy(), "censor": o[f"censor_{H}"].to_numpy()}, index=S_.index)
        mean_known = T[T.known].groupby("di").fwd.mean()
        T["mktrel"] = T.fwd - T.di.map(mean_known)
        T["completed"] = ~T.known & np.isfinite(ff)
        T["mktrel_f"] = np.where(T.known, T.mktrel, ff - T.di.map(mean_known).to_numpy())
        lo = T[T.known].groupby("di").mktrel.min(); hi = T[T.known].groupby("di").mktrel.max()
        T["mktrel_lo"] = np.where(T.known, T.mktrel, np.where(T.completed, T.mktrel_f, T.di.map(lo)))
        T["mktrel_hi"] = np.where(T.known, T.mktrel, np.where(T.completed, T.mktrel_f, T.di.map(hi)))
        if U.startswith("X"):
            T["exchange"] = o.exchange_at_t.to_numpy()
        # coverage
        c = T.assign(cause=np.where(T.known, "known", T.censor)).groupby(["year", "cause"]).size().rename("rows").reset_index()
        cov.append(c.assign(H=H))
        b = int(np.ceil(H / 5))
        PD = {m: per_date(T, S_[m].to_numpy()) for m in MODELS if m in S_.columns}
        for m, d in PD.items():
            pds.append(d.assign(model=m, H=H).reset_index())
            r = {"H": H, "model": m, "dates": len(d)}
            for c_ in d.columns:
                r[c_] = float(d[c_].mean())
            r["se_top_mktrel_followed"] = block_se(d.top_mktrel_followed.to_numpy(), b)
            if U.startswith("X"):
                tq = T.assign(s=S_[m].to_numpy()); tq["rs"] = tq.groupby("di").s.rank(pct=True)
                tp = tq[tq.rs > 0.9]
                r["top_share_HNX"] = float((tp.exchange == "HNX").mean())
                for ex in ("HOSE", "HNX"):
                    q = tp[(tp.exchange == ex) & tp.known]
                    r[f"top_mktrel_known_{ex}"] = float(q.groupby("di").mktrel.mean().mean()) if len(q) else np.nan
            rows.append(r)
        # comparison with the original labelled-only test set
        if run in ORIG:
            O_ = pd.read_parquet(ORIG[run] / "scores.parquet"); O_ = O_[O_.H == H].set_index("row")
            common = O_.index.intersection(S_.index)
            for m in [m for m in MODELS if m in O_.columns]:
                diff = np.abs(O_.loc[common, m].to_numpy() - S_.loc[common, m].to_numpy())
                To = T.loc[O_.index]
                po = per_date(To, O_[m].to_numpy())
                pc = PD[m]
                j = []
                for di_, grp in T.assign(s=S_[m].to_numpy()).groupby("di"):
                    top_c = set(grp.index[grp.s.rank(pct=True) > 0.9])
                    go = To[To.di == di_]
                    so = O_.loc[go.index, m]
                    top_o = set(so.index[so.rank(pct=True) > 0.9])
                    if top_c and top_o:
                        j.append((len(top_c & top_o) / len(top_c | top_o), len(top_c - top_o) / len(top_c), len(top_c - set(O_.index)) / len(top_c)))
                j = np.array(j)
                dd = (pc.top_mktrel_followed - po.top_mktrel_known).dropna()
                cmp_rows.append({"H": H, "model": m, "scores_identical_on_common_rows": bool(diff.max() < 1e-9), "max_abs_score_diff": float(diff.max()),
                                 "rows_original": len(O_), "rows_corrected": len(S_), "added_rows": len(S_) - len(common),
                                 "top_jaccard_mean": float(j[:, 0].mean()), "top_share_new_vs_original": float(j[:, 1].mean()),
                                 "top_share_previously_unscored": float(j[:, 2].mean()),
                                 "orig_top_mktrel": float(po.top_mktrel_known.mean()), "corr_top_mktrel_known": float(pc.top_mktrel_known.mean()),
                                 "corr_top_mktrel_followed": float(pc.top_mktrel_followed.mean()), "corr_top_mktrel_worst": float(pc.top_mktrel_worst.mean()),
                                 "corr_top_mktrel_best": float(pc.top_mktrel_best.mean()),
                                 "delta_followed_minus_orig": float(dd.mean()), "se_delta": block_se(dd.to_numpy(), b),
                                 "orig_auc": float(po.auc_known.mean()), "corr_auc_known": float(pc.auc_known.mean()),
                                 "orig_ic": float(po.ic_known.mean()), "corr_ic_known": float(pc.ic_known.mean()),
                                 "corr_top_unknown_share": float(pc.top_unknown_share.mean()), "corr_top_completed_share": float(pc.top_completed_share.mean())})
        print(run, H, "done", flush=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.concat(cov).to_csv(out / "coverage.csv", index=False)
    pd.concat(pds).to_parquet(out / "per_date.parquet", index=False)
    if cmp_rows:
        pd.DataFrame(cmp_rows).to_csv(out / "comparison.csv", index=False)


if __name__ == "__main__":
    for r in sys.argv[1:]:
        evaluate(r)
