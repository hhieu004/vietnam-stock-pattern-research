"""Phase-0 Data Quality pipeline: raw (read-only) -> QA layer (separate SQLite).

Nothing in the raw database is modified. Every exclusion is a reason code with a
severity; the clean layer keeps raw values side by side with derived values.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import adjustment, bands, calendar_qa, io, rows, universe

log = logging.getLogger("hoseqa")

# reason code -> (severity, meaning, action)
RULES = [
    ("C01_MASS_MISSING_DAY", 3, "Ngày thiếu >=50% universe so với baseline (lỗi nguồn)", "Không dùng cho đặc trưng cắt ngang; mọi chuỗi đi qua ngày này được đánh dấu"),
    ("C02_PARTIAL_MISSING_DAY", 2, "Ngày thiếu bất thường một phần universe (kiểm định Poisson, Bonferroni)", "Mã vắng mặt ngày đó = THIẾU NGUỒN, không phải tạm ngừng; không tính là khoảng trống giao dịch"),
    ("C03_REFERENCE_RESET", 1, "Bản ghi đầu tiên hoặc sau khoảng vắng mặt hiệu dụng", "Giá tham chiếu có thể reset; lợi suất qua khoảng trống được giữ nhưng gắn cờ, không kiểm tra biên độ"),
    ("P01_NONPOSITIVE_CLOSE", 3, "Close hoặc adjusted_close <= 0", "Loại khỏi giá/lợi suất"),
    ("P02_NONPOSITIVE_OHL", 2, "Open/High/Low <= 0", "O/H/L không dùng được; close vẫn dùng nếu hợp lệ"),
    ("P03_HIGH_LT_LOW", 2, "High < Low", "H/L không dùng được"),
    ("P04_CLOSE_OUTSIDE_HL", 2, "Close ngoài [Low, High] trên phiên có khớp lệnh", "H/L không dùng được (close đối chiếu được với change_text)"),
    ("P05_OPEN_OUTSIDE_HL", 2, "Open ngoài [Low, High]", "Open không dùng được"),
    ("P06_BATCH_OHLC_DAY", 2, "Ngày có tần suất lỗi OHLC bất thường (kiểm định nhị thức, Bonferroni)", "O/H/L của MỌI mã trong ngày đó không dùng được"),
    ("V01_NO_TRADE", 1, "volume_match=0 và volume_deal=0", "Giá trong dòng là giá tham chiếu mang sang, không phải giá khớp: không tính lợi suất; volume=0 vẫn là thông tin thanh khoản thật"),
    ("V02_DEAL_ONLY", 1, "Chỉ có giao dịch thỏa thuận", "Như V01 cho giá; giữ thông tin thỏa thuận riêng"),
    ("V03_STALE_IDENTICAL", 0, "OHLCV giống hệt phiên trước (có khớp)", "Thông tin; thường là mã rất kém thanh khoản"),
    ("A01_ADJ_REF_CONFIRMED", 0, "Bước điều chỉnh CafeF khớp giá tham chiếu sàn", "Dùng hệ số theo giá tham chiếu (point-in-time)"),
    ("A02_ADJ_RAW_CONFIRMED", 0, "Bước điều chỉnh cần thiết để giải thích biến động giá gốc vượt mọi biên độ", "Dùng hệ số CafeF (đo robust)"),
    ("A03_ADJ_UNCONFIRMED", 1, "Bước điều chỉnh nhỏ, không có nhân chứng độc lập", "Chấp nhận, gắn cờ để phân tích độ nhạy"),
    ("A04_ADJ_AFTER_GAP", 1, "Bước điều chỉnh tại phiên sau khoảng trống, không kiểm chứng được", "Chấp nhận, gắn cờ"),
    ("A06_ADJ_REF_OVERRIDE", 1, "Hệ số CafeF tạo biến động không thể có; giá tham chiếu sàn cho biến động hợp lý", "Dùng hệ số theo giá tham chiếu sàn thay cho CafeF"),
    ("A08_ADJ_REDATED", 1, "Bước CafeF bị bác bỏ nhưng khớp độ lớn với cú nhảy giá gốc cách vài phiên: sự kiện ghi sai ngày", "Dời hệ số sang ngày giá gốc thực sự nhảy"),
    ("A07_ADJ_NEGATIVE_STEP", 1, "Tỷ lệ adj/close giảm vượt ngưỡng làm tròn", "Không áp dụng (điều chỉnh lùi chỉ có thể làm tỷ lệ tăng)"),
    ("A05_ADJ_REJECTED_BREAK", 2, "Bước điều chỉnh CafeF tạo biến động điều chỉnh không thể có trong khi giá gốc bình thường", "KHÔNG áp dụng; adjusted_close CafeF trước ngày này không dùng cho mã đó"),
    ("B01_NONHOSE_BAND_MOVE", 1, "Biến động vượt biên độ HOSE của thời kỳ nhưng trong biên độ hợp lý", "Dấu vân tay sàn khác (HNX/UPCoM); dùng cho suy luận universe"),
    ("B02_SUSPECT_PRINT", 3, "Biến động vượt mọi biên độ hợp lý rồi đảo chiều", "Loại giá dòng này; lợi suất tính bỏ qua dòng"),
    ("B03_LEVEL_BREAK", 2, "Nhảy mức giá vượt mọi biên độ và giữ mức mới", "Không tính lợi suất qua điểm gãy"),
    ("B04_JUMP_EXPLAINED_BY_REF", 2, "Biến động so với close trước vượt mọi biên độ nhưng so với giá tham chiếu sàn thì hợp lệ", "Giữ ret_log nhưng usable_return=False: hoặc CafeF thiếu sự kiện doanh nghiệp, hoặc sàn dùng giá tham chiếu bình quân"),
    ("U01_NONHOSE_REGIME_YEAR", 1, "Mã-năm có bằng chứng thống kê giao dịch ngoài HOSE", "Universe HOSE point-in-time không đảm bảo; loại hoặc phân tích riêng"),
]
SEVERITY = {r[0]: r[1] for r in RULES}


def run(cfg_path: str | Path) -> dict:
    T = time.monotonic()
    cfg = io.load_config(cfg_path)
    raw = Path(cfg["raw_db_path"])
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"config": cfg["_raw"]}

    sha_before = io.file_sha256(raw)
    summary["raw_verify"] = io.verify_raw(raw)
    summary["raw_sha256"] = sha_before
    for k, v in cfg["expected"].items():
        assert summary["raw_verify"][k] == v, f"snapshot mismatch {k}: {summary['raw_verify'][k]} != {v}"
    log.info("raw verified %s", summary["raw_verify"])

    df = io.load_prices(raw)
    g = df.groupby("symbol", sort=False)
    for c in ["close", "adjusted_close", "volume_match"]:
        df["prev_" + c] = g[c].shift(1)

    # --- calendar & gaps
    cal = calendar_qa.build_calendar(df, cfg["missing_baseline_window"], cfg["missing_alpha"], cfg["mass_missing_share"])
    df = calendar_qa.attach_gaps(df, cal)
    summary["missing_sensitivity"] = calendar_qa.missing_sensitivity(df).to_dict("records")
    df.loc[df.first_record, "prev_close"] = np.nan

    # --- structural & tradability
    df = rows.structural_flags(df)
    # change_text '0 (0,00%)' on a row whose close moved: reference == close. Genuine on many
    # ex-dates (close at the adjusted reference), so it is kept, but it cannot by itself
    # override CafeF (see adjustment.classify_steps).
    df["ref_uninformative"] = (df.ct_abs == 0) & ((df.close - df.prev_close).abs() > 0.051)
    bd = rows.batch_days(df, cfg["batch_alpha"])
    batch_dates = set(bd[bd.check.isin(["f_high_lt_low", "f_close_outside_hl", "f_open_outside_hl"])].date)
    df["f_batch_ohlc_day"] = df.date.isin(batch_dates)

    # --- bands (empirical)
    bres = bands.discover_bands(df, cfg["band_hist_step_pct"], cfg["band_peak_ratio"], cfg["band_peak_min_count_year"], cfg["band_min_years"])
    bt = bres["bands"]
    daily = bt[bt.kind == "daily_band"]
    plausible_edge = float(daily.band_edge.max())
    mdom = bands.monthly_dominant_band(df, bt)  # descriptive only
    cp = bands.hose_band_changepoint(df, bt)
    if cp["break_date"]:
        hose_edge = np.where(df.date < pd.Timestamp(cp["break_date"]), cp["bands"][0], cp["bands"][1]).astype(float)
    else:
        hose_edge = np.full(len(df), cp["bands"][0])
    summary["hose_band_changepoint"] = cp

    # --- adjustment ratio
    df = adjustment.ratio_steps(df, cfg["price_rounding_unit"], cfg["ratio_event_z"])
    df["ratio_dlr_robust"] = adjustment.robust_step_sizes(df)
    tol_info = bands.band_tolerance(df, hose_edge, cfg["band_hist_step_pct"], df.ratio_step.values)
    tol_pp = tol_info["tol_pp"]
    summary["band_tolerance"] = tol_info
    ev_tmp = df.loc[df.ratio_step]
    lrefgap = np.log((ev_tmp.ref_price / ev_tmp.prev_close).where(ev_tmp.prev_close > 0))
    tol_ref = adjustment.valley_tolerance((lrefgap + ev_tmp.ratio_dlr).abs().values)
    plaus_row = np.full(len(df), plausible_edge)
    ev = adjustment.classify_steps(df, tol_ref, plaus_row, tol_pp)
    df = adjustment.reconstruct_factor(df, ev)
    z = df.ratio_z.abs()
    summary["ratio_z_plateau"] = {str(t): int((z > t).sum()) for t in [0.5, 1.0, 1.01, 1.5, 2, 5, 10]}

    # --- sequential pass (point-in-time) on reconstructed prices
    daily_lim = np.full(len(df), (plausible_edge + tol_pp) / 100)
    hose_lim = (hose_edge + tol_pp) / 100
    ref_ok = (df.ref_price > 0) & (df.close > 0)
    ref_move = np.log((df.close / df.ref_price).where(ref_ok)).to_numpy(copy=True)
    ev_ref_unadj = ev[ev.accepted & ~ev.event_class.isin(["REF_CONFIRMED", "REF_OVERRIDE"])].index
    ref_move[df.index.get_indexer(ev_ref_unadj)] = np.nan  # reference not CA-adjusted on these rows
    df = rows.sequential_price_pass(df, daily_lim, hose_lim, ref_move)
    # second pass: CafeF steps recorded on the wrong date (rejected step + nearby level break)
    ev = adjustment.redate_rejected(df, ev, (plausible_edge + tol_pp) / 100, cfg["redate_window_records"])
    if (ev.event_class == "REDATED").any():
        df = adjustment.reconstruct_factor(df, ev)
        df = rows.sequential_price_pass(df, daily_lim, hose_lim, ref_move)

    # --- universe fingerprints
    # null years: years whose per-year peaks contain only the HOSE daily band
    py = bres["peaks_per_year"]
    other = daily[daily.band_edge > hose_edge.max() + 0.5]
    yrs_with_other = set()
    for _, b in other.iterrows():
        yrs_with_other |= set(py[(py.bin_lo >= b.peak_bin_lo) & (py.bin_hi <= b.peak_bin_hi)].year)
    null_years = sorted(set(df.date.dt.year.unique()) - yrs_with_other)
    brk_year = pd.Timestamp(cp["break_date"]).year + 1 if cp["break_date"] else int(df.date.dt.year.min())
    null_years = [int(y) for y in null_years if y >= brk_year]  # full years of the current HOSE band only
    fp, fp_meta = universe.regime_fingerprint(df, null_years, cfg["nonhose_alpha"], 0.051)
    # iterate once: re-estimate null rates excluding symbol-years already showing evidence
    fp, fp_meta = universe.regime_fingerprint(df, null_years, cfg["nonhose_alpha"], 0.051, exclude=fp[fp.nonhose_evidence])
    seg = universe.symbol_segments(df)
    tr = universe.infer_transfers(df, fp, seg)
    nh = fp[fp.nonhose_evidence][["symbol", "year"]]
    df["f_nonhose_year"] = pd.MultiIndex.from_arrays([df.symbol, df.date.dt.year]).isin(pd.MultiIndex.from_frame(nh))

    # --- rejected adjustment breaks: CafeF adjusted_close unusable before break
    rej = ev[ev.event_class == "REJECTED_BREAK"]
    df["f_cafef_adj_unusable"] = False
    for s, d in rej.groupby("symbol").date.max().items():
        df.loc[(df.symbol == s) & (df.date < d), "f_cafef_adj_unusable"] = True

    # --- reason codes & usability
    codes = {
        "C01_MASS_MISSING_DAY": df.date.isin(set(cal[cal.missing_tier == "MASS"].date)),
        "C02_PARTIAL_MISSING_DAY": df.date.isin(set(cal[cal.missing_tier == "PARTIAL"].date)),
        "C03_REFERENCE_RESET": df.first_record | (df.eff_gap > 0),
        "P01_NONPOSITIVE_CLOSE": df.f_nonpositive_close,
        "P02_NONPOSITIVE_OHL": df.f_nonpositive_ohl,
        "P03_HIGH_LT_LOW": df.f_high_lt_low,
        "P04_CLOSE_OUTSIDE_HL": df.f_close_outside_hl & df.is_traded,
        "P05_OPEN_OUTSIDE_HL": df.f_open_outside_hl,
        "P06_BATCH_OHLC_DAY": df.f_batch_ohlc_day,
        "V01_NO_TRADE": df.f_no_trade,
        "V02_DEAL_ONLY": df.f_deal_only,
        "V03_STALE_IDENTICAL": df.f_stale_identical,
        "B01_NONHOSE_BAND_MOVE": df.move_class == 1,
        "B02_SUSPECT_PRINT": df.move_class == 2,
        "B03_LEVEL_BREAK": df.move_class == 3,
        "B04_JUMP_EXPLAINED_BY_REF": df.move_class == 5,
        "U01_NONHOSE_REGIME_YEAR": df.f_nonhose_year,
    }
    ecls = pd.Series("", index=df.index)
    ecls.loc[ev.index] = ev.event_class
    for code, cname in [("A01_ADJ_REF_CONFIRMED", "REF_CONFIRMED"), ("A02_ADJ_RAW_CONFIRMED", "RAW_CONFIRMED"),
                        ("A03_ADJ_UNCONFIRMED", "UNCONFIRMED_PLAUSIBLE"), ("A04_ADJ_AFTER_GAP", "AFTER_GAP_UNVERIFIABLE"),
                        ("A05_ADJ_REJECTED_BREAK", "REJECTED_BREAK"), ("A06_ADJ_REF_OVERRIDE", "REF_OVERRIDE"),
                        ("A07_ADJ_NEGATIVE_STEP", "NEGATIVE_STEP"), ("A08_ADJ_REDATED", "REDATED")]:
        codes[code] = ecls == cname
    flags = pd.Series("", index=df.index)
    sev = np.zeros(len(df), dtype=np.int8)
    counts = {}
    for code, m in codes.items():
        m = m.values.astype(bool)
        counts[code] = int(m.sum())
        flags = flags.where(~m, flags + "|" + code)
        sev = np.maximum(sev, np.where(m, SEVERITY[code], 0))
    df["qa_flags"] = flags.str.lstrip("|")
    df["qa_severity"] = sev

    df["usable_close"] = df.is_traded & ~df.f_nonpositive_close & ~df.move_class.isin([2])
    df["usable_open"] = df.usable_close & ~df.f_nonpositive_ohl & ~df.f_open_outside_hl & ~df.f_batch_ohlc_day & ~df.f_high_lt_low
    df["usable_hl"] = df.usable_close & ~df.f_nonpositive_ohl & ~df.f_high_lt_low & ~df.f_close_outside_hl & ~df.f_batch_ohlc_day
    # return: traded-to-traded, reconstructed factor, not across level breaks / suspect rows
    # class 4 (return across a reference reset / suspension) is kept in ret_log but not usable by default
    df["usable_return"] = df.ret_log.notna() & df.move_class.isin([0, 1])
    F = np.exp(df.log_factor)
    for c in ["open", "high", "low", "close"]:
        ok = df["usable_" + ("hl" if c in ("high", "low") else c)]
        df["adj_" + c] = (df[c] * F).where(ok)

    # --- write QA DB
    qa_path = out / cfg["qa_db_name"]
    if qa_path.exists():
        qa_path.unlink()
    con = sqlite3.connect(qa_path)
    keep = ["symbol", "date", "di", "source_file", "open", "high", "low", "close", "adjusted_close", "ref_price", "ct_pct",
            "volume_match", "value_match", "volume_deal", "value_deal", "is_traded", "first_record", "gap_sessions",
            "gap_source_missing", "eff_gap", "log_ratio_cafef", "ratio_z", "log_factor", "cafef_residual_dev",
            "adj_open", "adj_high", "adj_low", "adj_close", "ret_log", "ret_span_sessions", "ret_after_reset",
            "move_class", "usable_close", "usable_open", "usable_hl", "usable_return", "f_cafef_adj_unusable",
            "qa_severity", "qa_flags"]
    cd = df[keep].copy()
    cd["date"] = cd.date.dt.strftime("%Y-%m-%d")
    cd.to_sql("clean_daily", con, index=False, chunksize=100000)
    con.execute("create index ix_cd on clean_daily(symbol,date)")
    con.execute("create index ix_cd_date on clean_daily(date)")
    c2 = cal.copy(); c2["date"] = pd.to_datetime(c2.date).dt.strftime("%Y-%m-%d")
    c2["batch_ohlc_day"] = pd.to_datetime(cal.date).isin(batch_dates).values
    c2.to_sql("qa_calendar", con, index=False)
    e2 = ev.copy()
    for c in ["date", "redated_to"]:
        if c in e2:
            e2[c] = pd.to_datetime(e2[c]).dt.strftime("%Y-%m-%d")
    e2.to_sql("adj_events", con, index=False)
    s2 = seg.copy(); s2["seg_start"] = s2.seg_start.dt.strftime("%Y-%m-%d"); s2["seg_end"] = s2.seg_end.dt.strftime("%Y-%m-%d")
    s2.to_sql("symbol_segments", con, index=False)
    fp.to_sql("regime_fingerprint", con, index=False)
    t2 = tr.copy()
    for c in ["last_fingerprint_hit", "candidate_hose_start"]:
        t2[c] = pd.to_datetime(t2[c]).dt.strftime("%Y-%m-%d")
    t2.to_sql("inferred_transfers", con, index=False)
    bt.to_sql("price_bands", con, index=False)
    mdom.to_sql("hose_band_by_month", con, index=False)
    b2 = bd.copy(); b2["date"] = pd.to_datetime(b2.date).dt.strftime("%Y-%m-%d"); b2.to_sql("batch_error_days", con, index=False)
    pd.DataFrame(RULES, columns=["code", "severity", "meaning", "action"]).assign(n_rows=lambda x: x.code.map(counts)).to_sql("qa_rules", con, index=False)
    derived = {"band_tolerance_pp": tol_pp, "ref_match_tol_log": tol_ref, "plausible_daily_band_edge_pct": plausible_edge,
               "null_years_regime": null_years, **{k: v for k, v in fp_meta.items() if k != "null_years"}}
    pd.DataFrame([{"param": k, "value": json.dumps(v)} for k, v in derived.items()]).to_sql("qa_derived_params", con, index=False)
    con.commit(); con.close()

    sha_after = io.file_sha256(raw)
    assert sha_after == sha_before, "RAW DATABASE CHANGED"
    summary.update({"raw_sha256_after": sha_after, "raw_unchanged": True, "derived_params": derived,
                    "reason_code_counts": counts, "elapsed_s": time.monotonic() - T, "qa_db": str(qa_path)})
    with open(out / "phase0_qa_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    df.to_pickle(out / "_qa_frame.pkl")  # working cache for the report (not a deliverable)
    for name, t in [("adj_events.csv", ev), ("regime_fingerprint.csv", fp), ("symbol_segments.csv", seg), ("inferred_transfers.csv", tr), ("price_bands.csv", bt),
                    ("batch_error_days.csv", bd), ("qa_calendar.csv", cal), ("hose_band_by_month.csv", mdom)]:
        t.to_csv(out / name, index=False, encoding="utf-8-sig")
    log.info("done in %.1fs", summary["elapsed_s"])
    return summary
