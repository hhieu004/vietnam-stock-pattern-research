"""Observation-panel builder shared by Phase 2A/2B (one universe mask in, one observation table out)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hoseevents import panel as P
from . import state as S, kern as K

HGRID = (22, 43, 67, 105, 146)
STRIDE = 5


def build_obs(df: pd.DataFrame, in_universe: pd.Series, status: pd.Series | None = None) -> pd.DataFrame:
    p, F, Mday = S.build_daily(df, in_universe)
    cal = np.sort(df.date.unique()); ncal = len(cal)
    di = F.di.to_numpy(); seg = F.seg.to_numpy(); x = F.x.to_numpy()
    last_di = int(F.di.max())
    beta = F.beta_146.to_numpy()
    fr_all = F.frame_row.to_numpy()
    sym_all = F.symbol.to_numpy()
    # what follows the end of each path segment in the full frame (for censoring causes)
    seg_last = pd.Series(np.arange(len(F))).groupby(seg).transform("max").to_numpy()
    nxt_frame = fr_all[seg_last] + 1
    nxt_ok = nxt_frame < len(df)
    nxt_sym = np.where(nxt_ok, df.symbol.to_numpy()[np.minimum(nxt_frame, len(df) - 1)], "")
    data_ends = ~nxt_ok | (nxt_sym != sym_all)
    inu_arr = in_universe.to_numpy()
    left_univ = np.zeros(len(F), bool)
    # first frame row after the segment's last row that is outside the universe, before the next panel row
    for_rows = np.where(~data_ends)[0]
    nf = nxt_frame[for_rows]
    left_univ[for_rows] = ~inu_arr[nf]
    for H in HGRID:
        fwd, j = K.forward_target(seg, di, x, H)
        mfe, mae = K.forward_excursions(seg, di, x, H)
        F[f"fwd_{H}"] = fwd; F[f"mfe_{H}"] = mfe; F[f"mae_{H}"] = mae
        goal = di + H
        kd = pd.Series(pd.to_datetime(cal[np.minimum(goal, ncal - 1)])); kd[goal >= ncal] = pd.NaT
        F[f"known_date_{H}"] = kd.to_numpy()
        mf = Mday[np.minimum(goal, len(Mday) - 2) + 1] - Mday[di + 1]
        F[f"fwd_badj_{H}"] = fwd - np.where(np.isnan(beta), 1.0, beta) * mf
        cen = np.where(~np.isnan(fwd), "", np.where(goal > last_di, "beyond_research_window",
                       np.where(data_ends, "symbol_data_ends", np.where(left_univ, "left_universe", "qa_path_break"))))
        F[f"censor_{H}"] = cen
    # unconfirmed corporate-action steps (Phase 0 class A03) in the lookback and in each forward window
    from pathlib import Path
    ev = pd.read_csv(Path(__file__).resolve().parents[1] / "outputs/adj_events.csv", parse_dates=["date"])
    a3 = ev[ev.event_class == "UNCONFIRMED_PLAUSIBLE"][["symbol", "date"]]
    pk = pd.Series(np.arange(len(F)), index=pd.MultiIndex.from_arrays([F.symbol, F.date]))
    a3i = pk.reindex(pd.MultiIndex.from_arrays([a3.symbol, a3.date])).dropna().astype(int).to_numpy()
    flag = np.zeros(len(F), bool); flag[a3i] = True; cum = np.cumsum(flag)
    idx = np.arange(len(F)); lb = idx - max(S.LOOKBACKS)
    F["ca_unconfirmed_in_lookback"] = cum - np.where(lb >= 0, cum[np.maximum(lb, 0)], 0)
    for H in HGRID:
        _, j = K.forward_target(seg, di, x, H)
        F[f"ca_unconfirmed_in_fwd_{H}"] = np.where(j >= 0, cum[np.maximum(j, 0)] - cum, np.nan)
    sp = (p.df.ret_span_sessions.to_numpy() > 1).astype(int); cs = np.cumsum(sp)
    F["notrade_gaps_in_lookback"] = cs - np.where(lb >= 0, cs[np.maximum(lb, 0)], 0)
    obs = F[(F.di % STRIDE == 0) & (F.hist_rows >= max(S.LOOKBACKS)) & F.sigma_pit.notna()].copy()
    for H in HGRID:
        k = obs[f"fwd_{H}"].notna()
        g = obs[k].groupby("di")[f"fwd_{H}"]
        obs[f"fwd_rank_{H}"] = g.rank(pct=True).reindex(obs.index)
        obs[f"fwd_mktrel_{H}"] = obs[f"fwd_{H}"] - obs.di.map(g.mean())     # minus equal-weight mean of the eligible cross-section
        obs[f"fwd_badj_rank_{H}"] = obs[k].groupby("di")[f"fwd_badj_{H}"].rank(pct=True).reindex(obs.index)
        for q in (0.1, 0.2):
            obs[f"leader_q{int(q * 100)}_{H}"] = np.where(k, (obs[f"fwd_rank_{H}"] >= 1 - q).astype(float), np.nan)
    if status is not None:
        obs["exch_status"] = status.to_numpy()[obs.frame_row.to_numpy()]
    obs["qa_severity_t"] = df.qa_severity.to_numpy()[obs.frame_row.to_numpy()]
    obs["year"] = pd.to_datetime(obs.date).dt.year
    return obs.drop(columns=["x"]).reset_index(drop=True)
