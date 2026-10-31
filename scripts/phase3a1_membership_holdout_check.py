#!/usr/bin/env python3
"""Did rows dated >= 2024 change any pre-2024 exchange-membership status in Phase 2A (v2) or Phase 2B (strict)?
Recomputes both on the same QA frame with every row >= 2024-01-01 removed and compares rows < 2024."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hosemeta import exchange as X  # noqa: E402
df = pd.read_pickle(ROOT / "outputs/_qa_frame.pkl")
d = df[df.date < "2024-01-01"].reset_index(drop=True)
v2_old = pd.read_parquet(ROOT / "outputs/phase2a/exchange/exchange_membership_pit_v2.parquet")
M_old = pd.read_parquet(ROOT / "outputs/phase2b/build/membership_v2_vs_strict.parquet")
pre = (df.date < "2024-01-01").to_numpy()
X._ART_CACHE.clear()
v2_new, _ = X.build(d)
X._ART_CACHE.clear()
st_new, _ = X.build_strict(d)
R = {"rows_pre2024": int(pre.sum()),
     "v2_status_differs": int((v2_old.exch_status.to_numpy()[pre] != v2_new.exch_status.to_numpy()).sum()),
     "v2_in_universe_differs": int((v2_old.in_universe_v2.to_numpy()[pre] != (~v2_new.exch_status.str.startswith("nonHOSE")).to_numpy()).sum()) if "in_universe_v2" in v2_old else None,
     "strict_status_differs": int((M_old.status_strict.to_numpy()[pre] != st_new.exch_status.to_numpy()).sum())}
a = pd.DataFrame({"date": d.date, "old": v2_old.exch_status.to_numpy()[pre], "new": v2_new.exch_status.to_numpy()})
dd = a[a.old != a.new]
R["v2_differences_by_transition"] = (dd.old + " -> " + dd.new).value_counts().head(10).to_dict()
R["v2_differences_by_year"] = dd.date.dt.year.value_counts().sort_index().to_dict()
b = pd.DataFrame({"date": d.date, "old": M_old.status_strict.to_numpy()[pre], "new": st_new.exch_status.to_numpy()})
db = b[b.old != b.new]
R["strict_differences_by_transition"] = (db.old + " -> " + db.new).value_counts().head(10).to_dict()
R["strict_differences_by_year"] = db.date.dt.year.value_counts().sort_index().to_dict()
json.dump(R, open(ROOT / "outputs/phase3a1/holdout_influence_on_membership.json", "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
