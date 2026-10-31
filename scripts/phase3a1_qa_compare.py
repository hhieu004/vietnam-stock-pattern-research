#!/usr/bin/env python3
"""Compare a cutoff QA frame with a reference QA frame on rows dated <= cutoff.
python scripts/phase3a1_qa_compare.py <ref_pkl> <cut_pkl> <cutoff> <out_json>"""
import json, sys
import numpy as np, pandas as pd
ref_p, cut_p, cut, out = sys.argv[1], sys.argv[2], pd.Timestamp(sys.argv[3]), sys.argv[4]
COLS = ["is_traded", "ret_log", "ret_span_sessions", "move_class", "usable_return", "log_factor", "qa_severity", "qa_flags", "f_nonhose_year",
        "ratio_step", "f_cafef_adj_unusable", "adj_close", "ct_pct", "value_match"]
a = pd.read_pickle(ref_p); a = a[a.date <= cut][["symbol", "date"] + COLS]
b = pd.read_pickle(cut_p)[["symbol", "date"] + COLS]
assert b.date.max() <= cut
m = a.merge(b, on=["symbol", "date"], how="outer", suffixes=("_ref", "_cut"), indicator=True)
R = {"cutoff": str(cut.date()), "rows_ref": int(len(a)), "rows_cut": int(len(b)), "merge": m._merge.value_counts().to_dict()}
mb = m[m._merge == "both"]
diff = {}
for c in COLS:
    x, y = mb[f"{c}_ref"], mb[f"{c}_cut"]
    if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x) and pd.api.types.is_numeric_dtype(y):
        d = ~((x == y) | (x.isna() & y.isna()) | np.isclose(x.astype(float), y.astype(float), atol=1e-12, equal_nan=True))
    else:
        d = ~((x == y) | (x.isna() & y.isna()))
    diff[c] = {"rows_differ": int(d.sum())}
    if d.sum():
        dd = mb[d]
        diff[c]["by_year"] = dd.date.dt.year.value_counts().sort_index().to_dict()
        diff[c]["last_60_sessions_share"] = float((dd.date >= np.sort(mb.date.unique())[-60]).mean())
        diff[c]["symbols"] = int(dd.symbol.nunique())
R["column_differences"] = diff
json.dump(R, open(out, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in R.items() if k != "column_differences"}, default=str))
print(json.dumps({c: {k: v for k, v in d.items() if k != "by_year"} for c, d in diff.items()}, default=str))
