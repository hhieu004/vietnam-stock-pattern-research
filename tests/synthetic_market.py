"""SYNTHETIC daily OHLCV panel for PIT QA tests. Not market data; never written to disk by the tests.

Deterministic (seeded). Calendar: business days 2010-01-04 .. 2014-12-31 (pre-2024 only). Contains, by design:
  * staggered listings and silent exits (no metadata), plus two exits with dated delisting metadata;
  * suspensions (multi-week absences) and sporadic single-day absences;
  * source-missing days (a large or moderate share of symbols absent on one day);
  * background OHLC errors at a low rate and batch-error episodes (many errors on one day);
  * no-trade rows (volume_match = 0).
`EVENTS` lists the injected episodes so tests can place cutoffs on and around them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SESSIONS = pd.bdate_range("2010-01-04", "2014-12-31")
SYMBOLS = [f"Q{i:02d}" for i in range(36)]

EVENTS = {
    "mass_missing_days": [pd.Timestamp("2011-06-15"), pd.Timestamp("2013-03-20")],
    "partial_missing_days": [pd.Timestamp("2012-09-12"), pd.Timestamp("2014-02-05")],
    "batch_high_lt_low_days": [pd.Timestamp("2011-11-09"), pd.Timestamp("2013-10-02")],
    "batch_open_outside_days": [pd.Timestamp("2012-05-23")],
    "suspensions": {"Q03": ("2011-02-01", "2011-04-15"), "Q07": ("2012-12-03", "2013-02-28"),
                    "Q11": ("2014-06-02", "2014-07-31"),
                    "Q12": ("2013-07-01", "2014-01-31")},                # longer than the active window
    "late_listings": {"Q30": "2010-09-01", "Q31": "2011-07-01", "Q32": "2012-01-03", "Q33": "2013-05-02",
                      "Q34": "2014-03-03", "Q35": "2012-01-02"},
    "silent_exits": {"Q20": "2011-08-31", "Q21": "2013-06-28"},
    "delisted_with_metadata": {"Q22": ("2012-03-30", "2012-04-02", "2012-03-15"),   # last trade, effective, public
                               "Q23": ("2014-08-29", "2014-09-01", "2014-09-10")},
    # delisting (dated metadata) -> later re-observation -> new absence; venue eligibility is NOT implied
    "reentry_after_delisting": {"Q24": {"last_trade": "2011-09-30", "effective": "2011-10-03", "public": "2011-09-20",
                                        "reentry": "2012-06-01", "absence": ("2013-04-01", "2013-04-30")}},
}


def make_panel(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    E = EVENTS
    rows = []
    for k, s in enumerate(SYMBOLS):
        start = pd.Timestamp(E["late_listings"].get(s, "2010-01-04"))
        end = pd.Timestamp("2014-12-31")
        if s in E["silent_exits"]:
            end = pd.Timestamp(E["silent_exits"][s])
        if s in E["delisted_with_metadata"]:
            end = pd.Timestamp(E["delisted_with_metadata"][s][0])
        days = SESSIONS[(SESSIONS >= start) & (SESSIONS <= end)]
        if s in E["reentry_after_delisting"]:
            r = E["reentry_after_delisting"][s]
            a, b = (pd.Timestamp(x) for x in r["absence"])
            days = days[((days <= pd.Timestamp(r["last_trade"])) | (days >= pd.Timestamp(r["reentry"])))
                        & ((days < a) | (days > b))]
        if s in E["suspensions"]:
            a, b = (pd.Timestamp(x) for x in E["suspensions"][s])
            days = days[(days < a) | (days > b)]
        keep = rng.random(len(days)) > 0.01                       # sporadic single-day absences
        days = days[keep]
        p = 10.0 + k
        for d in days:
            p = max(0.5, p * float(np.exp(rng.normal(0, 0.02))))
            o = p * float(np.exp(rng.normal(0, 0.005)))
            h = max(o, p) * (1 + abs(rng.normal(0, 0.01)))
            low = min(o, p) * (1 - abs(rng.normal(0, 0.01)))
            vol = 0 if rng.random() < 0.03 else int(rng.integers(100, 10_000))
            rows.append((s, d, round(o, 2), round(h, 2), round(low, 2), round(p, 2), vol, 0))
    df = pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume_match", "volume_deal"])
    # source-missing days: drop a share of symbols on that day
    for share, key in ((0.6, "mass_missing_days"), (0.25, "partial_missing_days")):
        for d in E[key]:
            on = df.index[df.date == d]
            drop = rng.choice(on, size=int(share * len(on)), replace=False)
            df = df.drop(drop)
    df = df.reset_index(drop=True)
    # background OHLC errors (~0.2% of rows): high < low
    bg = rng.random(len(df)) < 0.002
    df.loc[bg, ["high", "low"]] = df.loc[bg, ["low", "high"]].to_numpy()
    # batch episodes
    for d in E["batch_high_lt_low_days"]:
        on = df.index[(df.date == d) & (df.volume_match > 0)]
        hit = rng.choice(on, size=int(0.4 * len(on)), replace=False)
        df.loc[hit, ["high", "low"]] = df.loc[hit, ["low", "high"]].to_numpy()
    for d in E["batch_open_outside_days"]:
        on = df.index[(df.date == d) & (df.volume_match > 0)]
        hit = rng.choice(on, size=int(0.3 * len(on)), replace=False)
        df.loc[hit, "open"] = df.loc[hit, "high"] * 1.05
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def delistings() -> pd.DataFrame:
    rows = [{"symbol": s, "effective_date": pd.Timestamp(e), "public_date": pd.Timestamp(p)}
            for s, (_, e, p) in EVENTS["delisted_with_metadata"].items()]
    rows += [{"symbol": s, "effective_date": pd.Timestamp(r["effective"]), "public_date": pd.Timestamp(r["public"])}
             for s, r in EVENTS["reentry_after_delisting"].items()]
    return pd.DataFrame(rows)


def perturb_after(df: pd.DataFrame, cutoff, seed: int = 99) -> pd.DataFrame:
    """Arbitrary changes strictly after `cutoff`: drop rows and whole sessions, inject OHLC errors, change prices
    and volumes, add a new symbol, end some symbols early. Rows dated <= cutoff are untouched."""
    rng = np.random.default_rng(seed)
    c = pd.Timestamp(cutoff)
    pre, post = df[df.date <= c], df[df.date > c].copy()
    if post.empty:
        return df.copy()
    post = post[rng.random(len(post)) > 0.2]                                   # drop 20% of later rows
    ds = np.sort(post.date.unique())
    if len(ds) > 1:
        post = post[~post.date.isin(rng.choice(ds, size=max(1, len(ds) // 10), replace=False))]   # drop sessions
    syms = post.symbol.unique()
    if len(syms) > 1:
        post = post[~post.symbol.isin(rng.choice(syms, size=max(1, len(syms) // 4), replace=False))]  # symbols vanish
    err = rng.random(len(post)) < 0.3                                          # many OHLC errors
    post.loc[err, ["high", "low"]] = post.loc[err, ["low", "high"]].to_numpy()
    post["close"] = post["close"] * rng.uniform(0.5, 1.5, len(post))
    post["volume_match"] = np.where(rng.random(len(post)) < 0.3, 0, post["volume_match"])
    later = pd.bdate_range(c + pd.Timedelta(days=1), periods=40)
    new = pd.DataFrame({"symbol": "QNEW", "date": later, "open": 5.0, "high": 4.0, "low": 6.0, "close": 5.0,
                        "volume_match": 1000, "volume_deal": 0})
    return pd.concat([pre, post, new], ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
