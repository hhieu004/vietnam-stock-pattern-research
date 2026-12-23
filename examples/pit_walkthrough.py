"""A synthetic walk-through of two different clocks in historical research.

Run from the repository root with python -m examples.pit_walkthrough.
No real market inputs or regulatory evidence are required.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import hoseguard as guard
from hoseguard.manifest import make_entry
from hoseqa import pit_price_limits as limits


def observation_demo() -> tuple[list[str], bool]:
    """Read only the earlier observation, then detect a same-size revision."""
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        data = root / "inputs"
        data.mkdir()
        path = data / "observations.csv"
        csv = "date,value\n2018-06-04,101\n2018-06-05,104\n"
        path.write_bytes(csv.encode("ascii"))
        entry = make_entry(
            "demo", path.name, data, "csv", "date",
            vintage="2018-06-05", producer="synthetic-demo",
        )
        manifest = {"manifest_version": 1, "files": [entry],
                    "research_cutoff": str(guard.RESEARCH_CUTOFF.date())}
        (data / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        source = guard.validate_input("demo", data)
        with patch.dict(os.environ, {"HOSE_ACCESS_LOG": str(root / "access.jsonl")}):
            rows = guard.read_csv_until(source, "2018-06-04")
            path.write_bytes(csv.replace("101", "102").encode("ascii"))
            try:
                guard.read_csv_until(source, "2018-06-04")
            except guard.InputRejected as exc:
                if "changed" not in str(exc):
                    raise
                rejected = True
            else:
                rejected = False
        return rows.date.dt.strftime("%Y-%m-%d").tolist(), rejected


def publication_demo(public_date: str = "2018-06-06") -> pd.DataFrame:
    """Hold the session fixed and change only what the researcher could know."""
    rule = {
        "regime_id": "SYN-DEMO", "venue": "HOSE", "instrument_category": "equity",
        "session_type": "regular", "limit_pct": "5", "effective_start": "2018-06-04",
        "effective_end": "", "public_date": public_date, "public_date_basis": "synthetic",
        "end_known_date": "", "end_known_basis": "", "document_ref": "SYNTHETIC",
        "source_urls": "synthetic://example", "evidence_status": "SECONDARY_CONTEMPORANEOUS",
        "reviewer_notes": "Invented example. No historical rule is asserted.",
    }
    table = limits.validate_limit_regimes(pd.DataFrame([rule]))
    return limits.lookup_limits(
        table, "HOSE", ["2018-06-04", "2018-06-04"],
        asof=["2018-06-04", "2018-06-06"],
        min_evidence="SECONDARY_CONTEMPORANEOUS",
        continuation_policy="presume_until_superseded",
    )


def main() -> None:
    dates, rejected = observation_demo()
    print("Observation dates returned at June 4:", ", ".join(dates))
    print("Changed file rejected:", rejected)
    result = publication_demo()
    for row in result.itertuples():
        value = "unknown" if pd.isna(row.limit_pct) else f"{row.limit_pct:g}%"
        print(f"Session {row.date.date()} | as of {row.asof.date()} | {row.state} | {value}")
    if (dates != ["2018-06-04"] or not rejected or
            result.state.tolist() != [limits.UNKNOWN_NO_RULE, limits.OK] or
            not pd.isna(result.limit_pct.iloc[0]) or result.limit_pct.iloc[1] != 5):
        raise RuntimeError("Unexpected synthetic result. Check the version and policies.")


if __name__ == "__main__":
    main()
