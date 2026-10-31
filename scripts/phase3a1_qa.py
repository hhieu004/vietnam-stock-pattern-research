#!/usr/bin/env python3
"""Phase 0 QA rebuilt from raw CafeF rows dated <= cutoff only (end-to-end truncation / holdout-free canonical QA).
python scripts/phase3a1_qa.py <cutoff YYYY-MM-DD> <out_dir>"""
import json, logging, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import hoseguard as G  # noqa: E402
from hoseqa import pipeline  # noqa: E402
logging.basicConfig(level=logging.WARNING)
cut, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
raw = G.raw_copy_until(cut, out / f"raw_until_{cut}.sqlite")
cfg = json.load(open(ROOT / "config/qa_config.json"))
cfg["raw_db_path"] = str(raw); cfg["out_dir"] = str(out); cfg["expected"] = {}
cp = out / "qa_config_cutoff.json"; json.dump(cfg, open(cp, "w"), indent=1)
s = pipeline.run(str(cp))
(out / f"raw_until_{cut}.sqlite").unlink()          # the filtered copy is not kept
print(json.dumps({"cutoff": cut, "derived_params": s["derived_params"], "elapsed_s": s["elapsed_s"]}, default=str))
