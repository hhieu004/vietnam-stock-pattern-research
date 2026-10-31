#!/usr/bin/env python3
"""Phase 3A.1: point-in-time HOSE/HNX universe built ONLY from information dated <= cutoff.

python scripts/phase3a1_build.py <cutoff> <qa_dir> <out_dir>
  qa_dir  = output of scripts/phase3a1_qa.py for the same cutoff (Phase 0 QA rebuilt from raw rows <= cutoff)

Membership of every symbol-day is decided from evidence observable on that day:
  documented   dated public record of the listing venue (exchange_records_verified.csv). A record retrieved today
               establishes a past public listing fact; its effective date is the public-availability date of the fact.
               Confidence A: start and end documented; B: one end documented, the other from an observed trading gap
               (2021 temporary transfers) or open (all earlier rows of a documented transfer).
  vnx          latest VNX Allshare review with effective start <= t listing the symbol (presence persists until a
               contrary signal; absence from a later list is not used as proof). HNX additionally needs a trailing
               HNX price-band fingerprint (<= 2 moves beyond the HNX band in the previous 250 traded sessions).
               Confidence B if the review is <= 400 days old, else C.
  fingerprint  CafeF HOSE-export row without a trailing non-HOSE fingerprint (Phase 2B strict test with null rates
               re-estimated each year from earlier data and a point-in-time artefact-day test). Confidence C.
  Days without support are outside the universe (path break). Nothing uses later VNX reviews or calendar-year
  statistics; the old Phase 3A rules (full-year fingerprint, later-review brackets) are not used.
Outputs: frame_Xpit.parquet, obs_Xpit.parquet, membership_Xpit.parquet, build_log.json
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binom
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); EXT = ROOT.parent / "ext"
import hoseguard as GD  # noqa: E402
from hosemeta import exchange as XM, vnx  # noqa: E402
from hosefeat import state as S, obs as O, kern as K  # noqa: E402
BREAK = pd.Timestamp("2013-01-16"); EP2021_START = pd.Timestamp("2021-03-01")
COLS = ["symbol", "date", "di", "close", "adjusted_close", "value_match", "ct_pct", "ret_log", "ret_span_sessions", "move_class",
        "usable_return", "is_traded", "f_nonhose_year", "qa_severity", "open"]


def band(d, ex):
    d = pd.to_datetime(d)
    return np.where(ex == "HNX", np.where(d < BREAK, 0.07, 0.10), np.where(d < BREAK, 0.05, 0.07))


def pit_artefact_days(df):
    """Phase 2A artefact-day test with a point-in-time Bonferroni denominator (days seen so far)."""
    normal = df.move_class.isin([0, 1]) & df.ret_log.notna() & (df.ret_span_sessions == 1) & ~df.ratio_step & (df.prev_volume_match > 0)
    f2b = normal & (df.gap_sessions == 0) & df.ref_price.notna()
    f2 = f2b & ((df.ref_price - df.prev_close).abs() > 0.051)
    d = pd.DataFrame({"date": df.date, "n": f2b, "k": f2}).groupby("date").sum()
    base = (d.k / d.n.where(d.n > 0)).rolling(250, min_periods=60).median().shift(1)
    p = binom.sf(d.k - 1, d.n, base.clip(lower=1e-4))
    nseen = np.arange(1, len(d) + 1)
    return d.index[(p < XM.ALPHA / nseen) & base.notna().to_numpy()]


def trailing_nonhose(df, cutoff):
    XM.reference_artefact_days = pit_artefact_days; XM._ART_CACHE.clear()
    yr = df.date.dt.year.to_numpy(); out = np.zeros(len(df), bool); consts = []
    for Y in range(2010, cutoff.year + 1):
        p1, p2, thr, nsy = XM.expanding_null(df, Y)
        f = XM.trailing_flag_reset(df, p1, p2, thr).to_numpy()
        rows = (yr == Y) | ((Y == 2010) & (yr < 2010))
        out[rows] = f[rows]; consts.append({"year": Y, "p1": p1, "p2": p2, "thr": thr})
    return out, consts


def hnx_consistent(sym, r, pc, dates):
    """trailing (rows <= t) count of moves beyond the HNX band, last 250 traded rows of the symbol"""
    r = np.asarray(r, float); pc = np.asarray(pc, float); dates = np.asarray(dates)
    beyond = (np.abs(r) > band(dates, np.array(["HNX"] * len(r))) + 0.1 / pc + 0.005) & np.isfinite(r)
    s = pd.Series(beyond.astype(int)).groupby(sym).transform(lambda v: v.rolling(250, min_periods=1).sum())
    return (s <= 2).to_numpy()


def vnx_asof(sym, dates, cutoff):
    V = vnx.load_all(); V["eff_start"] = pd.to_datetime(V.eff_start)
    V = V[V.eff_start <= cutoff][["symbol", "eff_start", "vnx_exchange", "review", "source_url"]].sort_values("eff_start")
    q = pd.DataFrame({"symbol": np.asarray(sym), "date": pd.to_datetime(np.asarray(dates)), "_i": np.arange(len(sym))}).sort_values("date")
    m = pd.merge_asof(q, V.rename(columns={"eff_start": "date_v"}), left_on="date", right_on="date_v", by="symbol", direction="backward")
    return m.sort_values("_i").reset_index(drop=True)


def documented(df, cutoff):
    """per-row documented venue from dated records (row-aligned arrays)"""
    ver = pd.read_csv(ROOT / "metadata/exchange_records_verified.csv", parse_dates=["spell_start", "spell_end"])
    n = len(df); ex = np.full(n, "", dtype=object); conf = ex.copy(); eff = np.full(n, np.datetime64("NaT"), "datetime64[ns]")
    pub = eff.copy(); src = ex.copy()
    sym, date = df.symbol.to_numpy(), df.date
    for r in ver.itertuples():
        ms = sym == r.symbol
        if not ms.any():
            continue
        start, cfd = r.spell_start, "A"
        if pd.isna(start) and r.date_precision == "end_only":
            # 2021 temporary-transfer records: the spell starts at the first observed trading gap inside the programme
            # (from 2021-03-01); while no such gap is observable the stock is still on HOSE, so nothing is assigned
            g = df[ms & (date >= EP2021_START).to_numpy() & (date <= r.spell_end).to_numpy() & (df.eff_gap > 0).to_numpy()]
            if not len(g):
                continue
            start, cfd = g.date.iloc[0], "B_start_from_observed_gap"
        elif pd.isna(start):
            cfd = "B_open_start_documented_transfer"
        s0 = start if pd.notna(start) else pd.Timestamp("1900-01-01")
        venue = "HNX" if r.spell_exchange == "HNX" else "nonHOSE_unspecified"
        non = ms & (date >= s0).to_numpy() & (date <= r.spell_end).to_numpy()
        ex[non] = venue; conf[non] = cfd; eff[non] = np.datetime64(s0 if pd.notna(start) else df[ms].date.min()); pub[non] = np.datetime64(pd.Timestamp(r.published)); src[non] = r.source_url
        nxt = ver[(ver.symbol == r.symbol) & (ver.spell_start > r.spell_end)].spell_start.min()
        hos = ms & (date > r.spell_end).to_numpy() & ((date < nxt).to_numpy() if pd.notna(nxt) else True) & (ex == "")
        ex[hos] = "HOSE"; conf[hos] = "A"; eff[hos] = np.datetime64(r.spell_end + pd.Timedelta(days=1)); pub[hos] = np.datetime64(pd.Timestamp(r.published)); src[hos] = r.source_url
    return ex, conf, eff, pub, src


def build(cutoff, qa_dir, out_dir):
    T0 = time.time(); cutoff = GD.check_cutoff(cutoff); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); LOG = {"cutoff": str(cutoff.date())}
    qa = pd.read_pickle(Path(qa_dir) / "_qa_frame.pkl"); GD.assert_before(qa, cutoff)
    qa = qa.sort_values(["symbol", "date"], kind="stable").reset_index(drop=True)
    cal = np.sort(qa.date.unique()); cal_i = pd.Series(np.arange(len(cal)), index=pd.DatetimeIndex(cal))
    # ---- CafeF rows: evidence layers
    tr_non, consts = trailing_nonhose(qa, cutoff)
    d_ex, d_conf, d_eff, d_pub, d_src = documented(qa, cutoff)
    v = vnx_asof(qa.symbol.to_numpy(), qa.date, cutoff)
    pc = qa.groupby("symbol").close.shift(1).to_numpy()
    hcons = hnx_consistent(qa.symbol.to_numpy(), np.expm1(qa.ret_log.to_numpy()), pc, qa.date)
    age = (qa.date - v.date_v).dt.days.to_numpy()
    vconf = np.where(age <= 400, "B", "C")
    ex = np.full(len(qa), "OUT", dtype=object); basis = ex.copy(); conf = np.full(len(qa), "", dtype=object)
    eff = np.full(len(qa), np.datetime64("NaT"), "datetime64[ns]"); pubd = eff.copy(); src = conf.copy()
    has_doc = d_ex != ""
    ex[has_doc] = np.where(d_ex[has_doc] == "nonHOSE_unspecified", "OUT", d_ex[has_doc]); basis[has_doc] = "documented"; conf[has_doc] = d_conf[has_doc]
    eff[has_doc] = d_eff[has_doc]; pubd[has_doc] = d_pub[has_doc]; src[has_doc] = d_src[has_doc]
    rest = ~has_doc
    vh = rest & (v.vnx_exchange.to_numpy() == "HNX") & hcons
    ex[vh] = "HNX"; basis[vh] = "vnx_persistence+hnx_fingerprint"; conf[vh] = vconf[vh]
    fpn = rest & ~vh & tr_non
    basis[fpn] = "nonHOSE_fingerprint_venue_unknown"
    vo = rest & ~vh & ~tr_non & (v.vnx_exchange.to_numpy() == "HOSE")
    ex[vo] = "HOSE"; basis[vo] = "vnx_persistence"; conf[vo] = vconf[vo]
    dflt = rest & ~vh & ~tr_non & ~vo
    ex[dflt] = "HOSE"; basis[dflt] = "cafef_hose_export_no_contrary_fingerprint"; conf[dflt] = "C"
    vm = basis.astype(str).astype(object); m_v = np.isin(vm, ["vnx_persistence+hnx_fingerprint", "vnx_persistence"])
    eff[m_v] = v.date_v.to_numpy()[m_v]; pubd[m_v] = v.date_v.to_numpy()[m_v]; src[m_v] = v.source_url.to_numpy()[m_v]
    cf = qa[COLS + ["prev_volume_match"]].copy()
    cf["exch"], cf["pit_basis"], cf["pit_conf"] = ex, basis, conf
    cf["ev_effective"], cf["ev_public"], cf["ev_source"], cf["vnx_age_days"] = eff, pubd, src, np.where(m_v, age, np.nan)
    # exchange-specific usability on HNX days (CafeF returns; Phase 0 classified them with the HOSE band)
    h = (cf.exch == "HNX").to_numpy()
    span = np.maximum(cf.ret_span_sessions.to_numpy(), 1)
    lim_h = (1 + band(cf.date, np.array(["HNX"] * len(cf)))) ** span - 1 + 0.1 / np.where(np.isfinite(pc), pc, cf.close) + 0.005
    r_cf = cf.ret_log.to_numpy(); ok_cf = np.isfinite(r_cf) & (np.abs(np.expm1(r_cf)) <= lim_h)
    cf["usable_return"] = np.where(h, cf.is_traded.to_numpy() & ok_cf, cf.usable_return)
    cf["move_class"] = np.where(h, np.where(cf.usable_return, 0, 5), cf.move_class).astype(np.int8)
    cf["ret_source"] = "CafeF"; cf["value_basis"] = "CafeF_raw"
    LOG["cafef_basis"] = pd.Series(basis).value_counts().to_dict(); LOG["cafef_conf_in_universe"] = pd.Series(conf[ex != "OUT"]).value_counts().to_dict()
    # ---- EasyStock (<= cutoff only)
    es = GD.read_es(EXT / "esall/EasyStock_ToanTT_DEN_2023.csv", cutoff)
    rec = GD.read_es(EXT / "es14/HOSE_11_missing_symbols_2009_2023_RAW.csv", cutoff)
    es = pd.concat([es[~es.Ticker.isin(["HVG", "KSH"])], rec[rec.Ticker.isin(["HVG", "KSH"])][es.columns]], ignore_index=True)
    es = es.rename(columns=str.lower).rename(columns={"ticker": "symbol"})
    es = es[es.symbol.str.fullmatch(r"[A-Z0-9]{3}") & (es.volume > 0) & es.date.isin(cal_i.index)].sort_values(["symbol", "date"]).reset_index(drop=True)
    spells = pd.read_csv(ROOT / "metadata/recovered_hose_spells.csv", parse_dates=["spell_start", "spell_end"])
    x = es[~es.symbol.isin(set(qa.symbol))].copy().reset_index(drop=True)
    x["di"] = cal_i.reindex(x.date).to_numpy().astype(np.int32)
    pcx = x.groupby("symbol").close.shift(1); pdi = x.groupby("symbol").di.shift(1)
    x["ret_log"] = np.log(x.close / pcx); x["ret_span_sessions"] = (x.di - pdi).fillna(0).astype(np.int32)
    vx = vnx_asof(x.symbol.to_numpy(), x.date, cutoff)
    hx = hnx_consistent(x.symbol.to_numpy(), (x.close / pcx - 1).to_numpy(), pcx.to_numpy(), x.date)
    ax = (x.date - vx.date_v).dt.days.to_numpy()
    sp = spells.set_index("symbol")
    isrec = x.symbol.isin(spells.symbol).to_numpy()
    inspell = isrec & (x.date >= x.symbol.map(sp.spell_start)).to_numpy() & (x.date <= x.symbol.map(sp.spell_end)).to_numpy()
    vhx = ~isrec & (vx.vnx_exchange.to_numpy() == "HNX") & hx
    x["exch"] = np.where(inspell, "HOSE", np.where(vhx, "HNX", "OUT"))
    x["pit_basis"] = np.where(inspell, "documented_recovered_spell", np.where(vhx, "vnx_persistence+hnx_fingerprint", ""))
    x["pit_conf"] = np.where(inspell, np.where(x.symbol == "ATG", "A", "B_start_first_session"), np.where(vhx, np.where(ax <= 400, "B", "C"), ""))
    x["ev_effective"] = pd.Series(x.symbol.map(sp.spell_start).to_numpy(), dtype="datetime64[ns]").where(inspell, pd.Series(vx.date_v.to_numpy(), dtype="datetime64[ns]").where(vhx))
    x["ev_public"] = x.ev_effective
    x["ev_source"] = np.where(inspell, x.symbol.map(sp.end_source_url), np.where(vhx, vx.source_url, ""))
    x["vnx_age_days"] = np.where(vhx, ax, np.nan)
    lim = (1 + band(x.date, x.exch.to_numpy())) ** np.maximum(x.ret_span_sessions, 1) - 1 + 0.1 / pcx + 0.005
    bey = (np.expm1(x.ret_log).abs() > lim) & x.ret_log.notna()
    x["move_class"] = np.where(x.ret_log.isna(), 4, np.where(bey, 5, 0)).astype(np.int8)
    x["ret_log"] = np.where(x.move_class == 4, np.nan, x.ret_log); x["usable_return"] = x.move_class == 0
    x["ct_pct"] = (x.close / pcx - 1) * 100; x["value_match"] = (x.close * x.volume / 1e6).round(2)
    x["is_traded"] = True; x["f_nonhose_year"] = False; x["qa_severity"] = 0; x["adjusted_close"] = x.close; x["prev_volume_match"] = np.nan
    x["ret_source"] = "EasyStock"; x["value_basis"] = "EasyStock_adjusted_proxy"
    KEEP = COLS + ["exch", "pit_basis", "pit_conf", "ev_effective", "ev_public", "ev_source", "vnx_age_days", "ret_source", "value_basis"]
    F = pd.concat([cf[KEEP], x[KEEP]], ignore_index=True).sort_values(["symbol", "date"], kind="stable").reset_index(drop=True)
    GD.assert_before(F, cutoff)
    F["in_universe"] = F.exch.isin(["HOSE", "HNX"]).to_numpy()
    F["edge_pct"] = band(F.date, F.exch.to_numpy()) * 100
    F["tier"] = F.exch + "|" + F.pit_conf.astype(str)
    F.to_parquet(out / "frame_Xpit.parquet", index=False)
    F[["symbol", "date", "exch", "pit_basis", "pit_conf", "ev_effective", "ev_public", "ev_source", "vnx_age_days", "in_universe"]].to_parquet(out / "membership_Xpit.parquet", index=False)
    LOG["frame"] = {"rows": len(F), "symbols": int(F.symbol.nunique()), "in_universe": int(F.in_universe.sum()),
                    "by_exch_conf": {f"{a}|{b}": int(c) for (a, b), c in F[F.in_universe].groupby(["exch", "pit_conf"]).size().items()}}
    LOG["fingerprint_constants"] = consts
    # ---- features and observations (exchange-specific limit edges)
    _orig = S.build_daily

    def build_daily_x(Fr, inu):
        p, D, Mday = _orig(Fr, inu)
        fr = D.frame_row.to_numpy(); ct = Fr.ct_pct.to_numpy()[fr]; edge = Fr.edge_pct.to_numpy()[fr]
        st = K.seg_bounds(D.seg.to_numpy()); ce = ct >= edge - 0.5; fl = ct <= -(edge - 0.5)
        for L in S.LOOKBACKS:
            D[f"ceil_{L}"] = K.roll_count(ce, st, L); D[f"floor_{L}"] = K.roll_count(fl, st, L)
        return p, D, Mday
    S.build_daily = build_daily_x
    try:
        ob = O.build_obs(F, pd.Series(F.in_universe.to_numpy()), pd.Series(F.tier.to_numpy()))
    finally:
        S.build_daily = _orig
    ind = pd.read_csv(ROOT / "outputs/phase2a/industry/industry_snapshot_vci.csv", dtype={"icb1_code": str, "icb2_code": str, "icb3_code": str}).drop_duplicates("symbol").set_index("symbol")
    for L in (1, 2, 3):
        ob[f"icb{L}"] = ob.symbol.map(ind[f"icb{L}_code"])     # current snapshot: NOT point-in-time (flagged; PIT runs use industry='none')
    for H in O.HGRID:
        gg = ob.groupby(["di", "icb2"])[f"fwd_{H}"]; s_, c_ = gg.transform("sum"), gg.transform("count")
        ob[f"fwd_indrel_{H}"] = np.where((c_ >= 3) & ob.icb2.notna(), ob[f"fwd_{H}"] - (s_ - ob[f"fwd_{H}"]) / (c_ - 1), np.nan)
    ob["recovered"] = ob.symbol.isin(spells.symbol)
    ob["exchange_at_t"] = ob.exch_status.str.split("|").str[0]; ob["conf_at_t"] = ob.exch_status.str.split("|").str[1]
    GD.assert_before(ob, cutoff)
    ob.to_parquet(out / "obs_Xpit.parquet", index=False)
    LOG["obs"] = {"rows": len(ob), "symbols": int(ob.symbol.nunique()), "by_exchange": ob.exchange_at_t.value_counts().to_dict(),
                  "by_conf": ob.conf_at_t.value_counts().to_dict()}
    LOG["elapsed_s"] = round(time.time() - T0)
    json.dump(LOG, open(out / "build_log.json", "w"), indent=1, default=str)
    return LOG


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1], sys.argv[2], sys.argv[3]), indent=1, default=str)[:3000])
