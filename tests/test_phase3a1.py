"""Phase 3A.1 point-in-time integrity checks."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
B = ROOT / "outputs/phase3a1/build/c2023-12-29"


def test_guard_refuses_holdout_cutoff():
    import hoseguard as G
    with pytest.raises(ValueError):
        G.check_cutoff("2024-01-02")


def test_canonical_inputs_end_before_holdout():
    q = pd.read_pickle(ROOT / "outputs/phase3a1/qa/c2023-12-29/_qa_frame.pkl")
    assert q.date.max() <= pd.Timestamp("2023-12-29")
    for p in ("frame_Xpit.parquet", "obs_Xpit.parquet", "membership_Xpit.parquet"):
        assert pd.to_datetime(pd.read_parquet(B / p, columns=["date"]).date).max() <= pd.Timestamp("2023-12-29")


def test_membership_evidence_effective_on_or_before_date():
    m = pd.read_parquet(B / "membership_Xpit.parquet")
    u = m[m.in_universe & m.pit_basis.isin(["vnx_persistence", "vnx_persistence+hnx_fingerprint", "documented", "documented_recovered_spell"])]
    eff = pd.to_datetime(u.ev_effective)
    assert eff.notna().all()
    assert (eff <= pd.to_datetime(u.date)).all()


def test_access_log_reads_end_before_cutoff():
    for line in open(ROOT / "outputs/access_log.jsonl"):
        r = json.loads(line)
        assert pd.Timestamp(r["max_date"]) <= pd.Timestamp(r["cutoff"]) <= pd.Timestamp("2023-12-29")


def test_truncation_results_recorded_and_bounded():
    R = json.load(open(ROOT / "outputs/phase3a1/truncation/truncation_results.json"))
    assert set(R) >= {"2017-06-30", "2019-06-28", "2021-04-30"}
    for c, r in R.items():
        assert r["raw_rows"]["unmatched"] == 0
        assert r["eligibility"]["truncated_only"]["rows"] == 0          # nothing becomes eligible only in the truncated world
        assert r["predictions"]["lr_full"]["rank_corr_mean"] > 0.999    # known residual: QA parameters (documented)
