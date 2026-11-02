"""SYNTHETIC price/reference paths with injected corporate actions for PR 4 tests. Not market data; nothing is
written to disk. All dates are in 2015-2016 (pre-2024).

Exchange mechanics simulated (a stylised HOSE-like convention, ref_basis = 'prev_close'):
  reference R_i = previous row's close, or round_tick(adjust(previous close)) on an ex-date;
  close C_i = round_tick(R_i * exp(noise)) clipped to R_i * (1 +/- band); no-trade row: C_i = R_i, volume 0.
Prices are in thousand VND (price unit = 1000 VND), tick 0.1 (= 100 VND).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TICK = 0.1
UNIT_VND = 1000.0
SESSIONS = pd.bdate_range("2015-01-05", "2016-12-30")
EV_COLS = ["document_id", "action_id", "supersedes_document_id", "symbol", "ex_date", "action_type",
           "cash_vnd_per_share", "stock_ratio", "split_ratio", "rights_ratio", "rights_price_vnd", "published_date",
           "published_basis", "available_at", "available_at_basis", "source_ref", "evidence_status", "notes"]


def rnd(x):
    return float(np.round(np.round(x / TICK) * TICK, 6))


def cash(D_vnd):
    return lambda B: B - D_vnd / UNIT_VND


def stock(s):
    return lambda B: B / (1 + s)


def split(m):
    return lambda B: B / m


def rights(r, p_vnd):
    return lambda B: (B + p_vnd / UNIT_VND * r) / (1 + r)


def make_symbol(symbol="S1", start=0, n=80, p0=50.0, seed=1, events=None, venue="HOSE", no_trade=(), drop=(),
                band=0.07, sigma=0.015, jump=None):
    """events: {session offset: callable(base) -> theoretical reference}. Offsets are relative to `start` (index into
    SESSIONS). drop: offsets with no row (missing session / suspension). no_trade: offsets traded with volume 0.
    jump: {offset: multiplier} genuine price move of the close relative to the reference (no corporate action; may
    exceed the band, e.g. a data error or an unusual session)."""
    jump = jump or {}
    rng = np.random.default_rng(seed)
    events = events or {}
    out, prev = [], None
    for k in range(n):
        d = SESSIONS[start + k]
        noise = rng.normal(0, sigma)
        if k in drop:
            continue
        if prev is None:
            R = p0
        else:
            R = rnd(events[k](prev)) if k in events else prev
        if k in no_trade:
            C, vol = R, 0
        else:
            C = rnd(np.clip(R * np.exp(noise), R * (1 - band) + TICK, R * (1 + band) - TICK))
            if k in jump:
                C = rnd(R * jump[k])
            if k in events and abs(C - R) < TICK / 2:
                C = rnd(R + TICK)              # avoid an accidental close == reference tie on generated ex-dates
            vol = int(rng.integers(1_000, 50_000))
        out.append({"symbol": symbol, "date": d, "venue": venue, "close": C, "ref_price": R, "volume_match": vol,
                    "ref_basis": "prev_close", "avg_price": C})
        prev = C
    return pd.DataFrame(out)


def ev_row(doc, symbol, ex_date, action_type, published, status="SECONDARY_CONTEMPORANEOUS", action=None,
           supersedes="", available_at="", **terms):
    """One SYNTHETIC statement of document `doc` about action `action` (default: the document id). published is the
    document date (date-only availability = next session); available_at an ISO timestamp with offset."""
    r = {c: "" for c in EV_COLS}
    r.update({"document_id": doc, "action_id": action or doc, "supersedes_document_id": supersedes, "symbol": symbol,
              "ex_date": str(pd.Timestamp(ex_date).date()), "action_type": action_type,
              "published_date": "" if published is None else str(pd.Timestamp(published).date()),
              "published_basis": "" if published is None else "synthetic", "available_at": available_at,
              "available_at_basis": "synthetic timestamp" if available_at else "", "source_ref": f"SYNTHETIC {doc}",
              "evidence_status": status, "notes": "SYNTHETIC"})
    for k, v in terms.items():
        r[k] = str(v)
    return r


def ev_frame(rows):
    return pd.DataFrame(list(rows), columns=EV_COLS)


def make_panel(seed=3):
    """Multi-symbol SYNTHETIC panel (~2 years) with events of every type, no-trade days, gaps, a venue transfer and a
    large genuine jump; plus raw evidence (on-time, late, duplicate, contradictory, missing). Returns rows, evidence."""
    S = SESSIONS
    parts, ev = [], []
    # A: cash dividend (on-time evidence), later 2:1 split (late evidence), then 20% stock dividend (no evidence)
    a = make_symbol("A", 0, 480, 52.0, seed, {60: cash(2_000), 200: split(2), 330: stock(0.2)}, no_trade=(100, 101))
    parts.append(a)
    ev += [ev_row("A-CASH", "A", S[60], "cash_dividend", S[40], action="A-DIV", cash_vnd_per_share=2000),
           ev_row("A-CASH-DUP", "A", S[60], "cash_dividend", S[45], action="A-DIV", cash_vnd_per_share=2000),
           ev_row("A-SPLIT", "A", S[200], "stock_split", S[230], split_ratio=2)]
    # B: rights issue (evidence), reverse split (evidence), suspension gap, resumption
    b = make_symbol("B", 0, 480, 8.0, seed + 1, {90: rights(0.2, 10_000), 250: split(0.1)}, drop=range(300, 320))
    parts.append(b)
    ev += [ev_row("B-RIGHTS", "B", S[90], "rights_issue", S[70], rights_ratio=0.2, rights_price_vnd=10000),
           ev_row("B-REV", "B", S[250], "reverse_split", S[240], split_ratio=0.1)]
    # C: mixed cash + stock same date (two evidence rows), contradictory cash evidence on another date,
    #    an event on a no-trade day, and a large genuine jump without any corporate action
    c = make_symbol("C", 0, 480, 30.0, seed + 2, {120: lambda B: (B - 1.0) / 1.1, 260: cash(1_500), 380: cash(500)},
                    no_trade=(380,), jump={150: 1.25})
    parts.append(c)
    ev += [ev_row("C-MIX-CASH", "C", S[120], "cash_dividend", S[100], cash_vnd_per_share=1000),
           ev_row("C-MIX-STOCK", "C", S[120], "stock_dividend", S[101], stock_ratio=0.1),
           ev_row("C-CASH-1", "C", S[260], "cash_dividend", S[240], action="C-DIV", cash_vnd_per_share=1500),
           ev_row("C-CASH-2", "C", S[260], "cash_dividend", S[241], action="C-DIV", cash_vnd_per_share=1200),
           ev_row("C-NT", "C", S[380], "cash_dividend", S[370], cash_vnd_per_share=500)]
    # D: venue transfer at offset 200 (HNX -> HOSE), closely spaced events (offsets 300, 302), late listing
    d1 = make_symbol("D", 50, 150, 20.0, seed + 3, {100: cash(800)}, venue="HNX")
    d2 = make_symbol("D", 200, 280, float(d1.close.iloc[-1]), seed + 4, {100: cash(500), 102: stock(0.15)})
    parts += [d1, d2]
    ev += [ev_row("D-CASH-HNX", "D", S[150], "cash_dividend", S[140], cash_vnd_per_share=800),
           ev_row("D-CASH", "D", S[300], "cash_dividend", S[290], cash_vnd_per_share=500),
           ev_row("D-STOCK", "D", S[302], "stock_dividend", S[295], stock_ratio=0.15)]
    rows = pd.concat(parts, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    return rows, ev_frame(ev)


def perturb_after(rows, evidence_raw, cutoff, seed=5):
    """Arbitrary changes strictly after cutoff: price/reference edits, dropped rows, a new symbol; plus evidence rows
    published after cutoff (including ex-dates on or before cutoff). Rows dated <= cutoff untouched."""
    rng = np.random.default_rng(seed)
    c = pd.Timestamp(cutoff)
    pre, post = rows[rows.date <= c], rows[rows.date > c].copy()
    post = post[rng.random(len(post)) > 0.15]
    post["close"] = (post.close * rng.uniform(0.6, 1.4, len(post))).round(1)
    post["ref_price"] = (post.ref_price * rng.uniform(0.5, 1.5, len(post))).round(1)
    new = pd.DataFrame({"symbol": "ZNEW", "date": SESSIONS[SESSIONS > c][:30], "venue": "HOSE", "close": 9.9,
                        "ref_price": 9.9, "volume_match": 100, "ref_basis": "prev_close", "avg_price": 9.9})
    out = pd.concat([pre, post, new], ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    pub = SESSIONS[SESSIONS > c][0]
    syms = sorted(rows.symbol.unique())
    extra = []
    for k, s in enumerate(syms):
        d_before = rows[(rows.symbol == s) & (rows.date <= c)].date
        if len(d_before) > 5:
            extra.append(ev_row(f"FUT-{s}-PAST", s, d_before.iloc[-3], "cash_dividend", pub, cash_vnd_per_share=700))
            extra.append(ev_row(f"FUT-{s}-SPLIT", s, d_before.iloc[len(d_before) // 2], "stock_split", pub, split_ratio=3))
        extra.append(ev_row(f"FUT-{s}-FUT", s, SESSIONS[SESSIONS > c][5], "stock_dividend", pub, stock_ratio=0.3))
    ev = pd.concat([evidence_raw, ev_frame(extra)], ignore_index=True)
    return out, ev
