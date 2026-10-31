"""VNX Allshare constituent lists as dated, presence-only exchange evidence.

A constituent row says: at review date R the stock was listed on the printed exchange (HOSE/HNX).
Absence says nothing (VNX Allshare is a filtered subset: free-float, liquidity, listing-age screens).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VNX_DIR = ROOT / "metadata/vnx_allshare"

# effective periods as printed in the source documents; 'assumed' when the extraction did not print one
REVIEWS = {
    "2016-10": {"eff_start": "2016-10-24", "eff_end": "2017-04-21", "eff_source": "printed"},
    "2018-01": {"eff_start": "2018-01-22", "eff_end": "2018-04-20", "eff_source": "printed"},
    "2022-04": {"eff_start": "2022-05-04", "eff_end": "2022-11-04", "eff_source": "assumed (review month 4/2022)"},
    "2023-10": {"eff_start": "2023-11-06", "eff_end": "2024-05-03", "eff_source": "printed"},
}


def parse_file(path: Path) -> pd.DataFrame:
    t = path.read_text(encoding="utf-8")
    src = re.search(r"^# source: (.*)$", t, re.M).group(1).strip()
    rows = []
    for exch in ("HOSE", "HNX"):
        m = re.search(rf"^{exch}: (.*)$", t, re.M)
        for tk in (m.group(1).split() if m else []):
            rows.append({"symbol": tk, "vnx_exchange": exch})
    d = pd.DataFrame(rows)
    d["review"] = path.stem.replace("vnx_", "")
    d["source_url"] = src
    return d


def load_all() -> pd.DataFrame:
    parts = [parse_file(p) for p in sorted(VNX_DIR.glob("vnx_*.txt"))]
    d = pd.concat(parts, ignore_index=True)
    meta = pd.DataFrame.from_dict(REVIEWS, orient="index").rename_axis("review").reset_index()
    d = d.merge(meta, on="review", how="left")
    for c in ("eff_start", "eff_end"):
        d[c] = pd.to_datetime(d[c])
    d["extraction"] = "WebFetch PDF text, model-transcribed; counts self-consistent; cross-checked against CafeF DB"
    return d
