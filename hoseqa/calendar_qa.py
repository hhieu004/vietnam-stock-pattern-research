"""Market calendar, cross-sectional coverage and source-missing day detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson


def build_calendar(df: pd.DataFrame, window: int, alpha: float, mass_share: float) -> pd.DataFrame:
    """Per-day coverage against the 'in-span' universe.

    n_in_span(t): symbols whose first<=t<=last record date.
    n_missing(t) = n_in_span - n_present. Long suspensions make a slowly moving
    baseline; source omissions create spikes. Baseline = trailing median over
    `window` previous sessions (point-in-time). A day is flagged when
    P(Poisson(baseline+0.5) >= n_missing) < alpha / n_days (Bonferroni).
    """
    dates = np.sort(df["date"].unique())
    n = len(dates)
    present = np.bincount(df["di"].values, minlength=n)
    span = df.groupby("symbol")["di"].agg(["min", "max"]).values
    diff = np.zeros(n + 1, dtype=np.int64)
    np.add.at(diff, span[:, 0], 1)
    np.add.at(diff, span[:, 1] + 1, -1)
    in_span = np.cumsum(diff)[:n]
    missing = in_span - present
    cal = pd.DataFrame({"date": dates, "di": np.arange(n), "n_present": present,
                        "n_in_span": in_span, "n_missing": missing})
    cal["missing_share"] = cal.n_missing / cal.n_in_span
    base = cal["n_missing"].shift(1).rolling(window, min_periods=5).median()
    cal["missing_baseline"] = base
    lam = base.fillna(cal["n_missing"].median()) + 0.5
    cal["missing_pvalue"] = poisson.sf(cal["n_missing"] - 1, lam)
    thr = alpha / n
    cal["flag_source_missing"] = (cal["missing_pvalue"] < thr) & (cal["n_missing"] > lam)
    cal["missing_tier"] = np.where(~cal.flag_source_missing, "",
                                   np.where(cal.missing_share >= mass_share, "MASS", "PARTIAL"))
    cal["year"] = pd.to_datetime(cal.date).dt.year
    return cal


def missing_sensitivity(df: pd.DataFrame, windows=(11, 21, 63), alphas=(0.01, 0.05), mass_share=0.5) -> pd.DataFrame:
    rows = []
    for w in windows:
        for a in alphas:
            c = build_calendar(df, w, a, mass_share)
            f = c[c.flag_source_missing]
            rows.append({"window": w, "alpha": a, "n_flagged_days": len(f),
                         "n_mass": int((f.missing_tier == "MASS").sum()),
                         "dates": ",".join(pd.to_datetime(f.date).dt.strftime("%Y-%m-%d"))})
    return pd.DataFrame(rows)


def attach_gaps(df: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Gap to previous record of the same symbol, split into source-missing and effective sessions."""
    flagged = cal["flag_source_missing"].values.astype(np.int64)
    cum = np.concatenate([[0], np.cumsum(flagged)])  # cum[i] = flagged days with index < i
    sym = df["symbol"].values
    new_sym = np.r_[True, sym[1:] != sym[:-1]]
    di = df["di"].values
    prev_di = np.r_[-1, di[:-1]]
    prev_di[new_sym] = -1
    skipped = np.where(new_sym, 0, di - prev_di - 1)
    skipped_src = np.where(new_sym, 0, cum[di] - cum[np.maximum(prev_di + 1, 0)])
    df["first_record"] = new_sym
    df["gap_sessions"] = skipped
    df["gap_source_missing"] = skipped_src
    df["eff_gap"] = skipped - skipped_src  # sessions the symbol was absent on 'normal' days
    df["on_source_missing_day"] = flagged[di].astype(bool)
    return df
