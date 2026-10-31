"""Industry classification from the Vietcap (VCI) snapshots supplied by the user on 2026-10-29.

Provenance: the two GET endpoints that vnstock 5.x `Reference().equity.list_by_industry()` and
`.list_by_exchange()` call (read from the vnstock source, not executed; the PyPI package is
quarantined since 2026-09-24). The user saved the raw JSON in a browser.

What this is: a CURRENT (as of the snapshot) mapping. It is NOT point-in-time: a company's ICB code,
and its exchange, may have been different in earlier years. Level 1 is VCI-customised
(`level1Custom` true for most rows, e.g. 'Banks' 8301 split out of Financials); levels 2-4 follow the
legacy 4-digit ICB tree. Research use: industry level 2 (supersector) as a static attribute, with the
non-PIT status recorded on every row and tested by sensitivity analysis.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "ext/vci_raw"
SEARCH_URL = "https://iq.vietcap.com.vn/api/iq-insight-service/v2/company/search-bar?language=2"
GETALL_URL = "https://trading.vietcap.com.vn/api/price/symbols/getAll"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(raw_dir: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sb_p, ga_p = raw_dir / "search-bar.json", raw_dir / "getAll.json"
    sb = json.loads(sb_p.read_text(encoding="utf-8"))
    rows = []
    for r in sb["data"]:
        o = {"symbol": r.get("code"), "vci_floor": r.get("floor"), "com_type": r.get("comTypeCode"), "is_index": r.get("isIndex"),
             "organ_name_en": r.get("name")}
        for L in range(1, 5):
            v = r.get(f"icbLv{L}") or {}
            o[f"icb{L}_code"] = v.get("code"); o[f"icb{L}_name"] = v.get("name")
            if L == 1:
                o["icb1_vci_custom"] = v.get("level1Custom")
        rows.append(o)
    ind = pd.DataFrame(rows)
    ga = pd.DataFrame(json.loads(ga_p.read_text(encoding="utf-8")))
    ga = ga.rename(columns={"board": "vci_board"})[["symbol", "type", "vci_board", "icbCode2", "organName"]]
    prov = {"snapshot_server_time": sb.get("serverDateTime"), "search_bar_url": SEARCH_URL, "getall_url": GETALL_URL,
            "search_bar_sha256": _sha(sb_p), "getall_sha256": _sha(ga_p), "pit_status": "current snapshot, not point-in-time",
            "supplied_by": "user, browser download 2026-10-29"}
    return ind, ga, prov
