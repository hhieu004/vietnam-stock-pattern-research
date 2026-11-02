"""Reproducible mutation harness for PR 4 (hoseqa/pit_corporate_actions.py). SYNTHETIC tests only.

Each mutant is a list of exact (old, new) source replacements applied to a COPY of the module (never the
repository file).
    python scripts/pr4_mutation/mutants.py --list <module.py>          # names of all mutants
    python scripts/pr4_mutation/mutants.py <NAME> <copy/of/module.py>  # apply one mutant to the copy
    bash scripts/pr4_mutation/run_mutants.sh <python> <NAME> [<NAME> ...]
Earlier campaigns' mutants (F*, E*, M*, R*, RX*) are kept for reproducibility; the replaced text must occur exactly
once, so a mutant whose target code changed reports NOT APPLICABLE. Results: scripts/pr4_mutation/RESULTS.md.
"""
import sys

name, path = sys.argv[1:]
s = open(path).read()
CONF2 = '''            state[j], logk[j], basis[j] = CONFIRMED, g[j], "reference_confirmed_by_evidence"
            if abs(Rs - B[j]) <= tol and why != "RIGHTS_NO_ADJUSTMENT_RULE":'''
B3_NEW = (
    "    edge = {(d_, a_): (s_, a_) for d_, a_, s_ in zip(e.document_id, e.action_id, sup) if s_}\n"
    "    for start in edge:\n"
    "        seen, cur = set(), start\n"
    "        while cur in edge:\n"
    "            if cur in seen:\n"
    "                raise CAEvidenceError(f\"supersession cycle in action {start[1]}\")\n"
    "            seen.add(cur)\n"
    "            cur = edge[cur]")
B3_OLD = (
    "    for t_ in e.document_id[sup != \"\"].unique():\n"
    "        seen, cur = set(), t_\n"
    "        while cur:\n"
    "            if cur in seen:\n"
    "                raise CAEvidenceError(\"supersession cycle\")\n"
    "            seen.add(cur)\n"
    "            nxt = e.loc[e.document_id == cur, \"supersedes_document_id\"]\n"
    "            cur = nxt.iloc[0] if len(nxt) else \"\"")
L1_NEW = (
    "    d[\"ret_gross_entitlement_basis\"] = np.where(~has, \"\", np.where(span == 1, \"single_link_gross_entitlement_ex_date_accrual\",\n"
    "                                                                     \"chained_links_hypothetical_reinvested_ex_date_close\"))")
MUT = {
    # ---- ASTRA findings
    "F1a_aggregated_others": [('''    others = np.zeros(len(d), bool)
    for k in UNRELIABILITY_CODES:
        if k != "REF_UNINFORMATIVE":
            others |= codes[k]''', '''    others = unrel & ~codes["REF_UNINFORMATIVE"]''')],
    "F1b_components_without_link": [("        ident = link & d.entitlement_identified.to_numpy(bool) & np.isfinite(lk)",
                                     "        ident = d.entitlement_identified.to_numpy(bool) & np.isfinite(lk)")],
    "F2a_no_predecessor_check": [('''    if (interior & ~((frame_prev == cls_prev) | (np.isnat(frame_prev) & np.isnat(cls_prev)))).any():''',
                                  '''    if False:''')],
    "F2b_trust_stale_contiguous": [("    link = ~first & (si >= 0) & (prev_si >= 0) & (si == prev_si + 1) & d.contiguous.to_numpy(bool) & (C > 0) & (prevC > 0)",
                                    "    link = ~first & d.contiguous.to_numpy(bool) & (C > 0) & (prevC > 0)")],
    "F2c_no_prev_close_check": [("    if (interior & ~(np.isclose(prevC, pc, rtol=0, atol=1e-12) | (np.isnan(prevC) & np.isnan(pc)))).any():",
                                 "    if False:")],
    "F3a_ignore_upstream_flags": [('''    if "feature_safe" in d.columns and not''', '''    if False and "feature_safe" in d.columns and not'''),
                                  ('''    if "pit_status" in d.columns and not''', '''    if False and "pit_status" in d.columns and not'''),
                                  ('''    if "knowledge_time" in d.columns:''', '''    if False:''')],
    "F3b_ignore_late_row_availability": [("    if late.any():", "    if False:")],
    "F3c_knowledge_time_truncated": [("        if (kt != kt.dt.normalize()).any():", "        if False:"),
                                     ("        if (kt != d.date).any():", "        if (kt.dt.normalize() != d.date).any():")],
    "F3d_knowledge_time_tz_accepted": [('        if not pd.api.types.is_datetime64_any_dtype(kt) or getattr(kt.dt, "tz", None) is not None:', "        if False:")],
    "RX1_undated_end_honoured_asof": [('        r = r[~(past_end & end_known)]                           # an end counts only once its own publication is known', "        r = r[~past_end]")],
    "RX2_known_end_never_honoured": [('        r = r[~(past_end & end_known)]                           # an end counts only once its own publication is known', "        pass")],
    "RX3_final_ignores_end": [('        r = r[~past_end]                                         # retrospective view: every recorded end', "        pass")],
    "RX4_event_table_ignores_end_availability": [('    rule_av = np.r_[rules.avail.to_numpy(dtype="datetime64[ns]"), rules.end_avail.to_numpy(dtype="datetime64[ns]")]', '    rule_av = rules.avail.to_numpy(dtype="datetime64[ns]")')],
    "RX5_end_known_same_day": [('                         end_avail=_first_session_available(sess, params, no_ts, rules.end_known_date) if len(rules)', '                         end_avail=rules.end_known_date.to_numpy(dtype="datetime64[ns]") if len(rules)')],
    "F4a_membership_any_vintage": [("        if rr.ca_state != NO_DISCONTINUITY or member_seen.get(rr.row, False):", "        if True:"),
                                   ("    out = out[keep].copy()\n",
                                    "    out = out[keep].copy()\n    out = out[out.groupby(\"row\").ca_state.transform(lambda s: (s != NO_DISCONTINUITY).any()).to_numpy()]\n")],
    "F4b_future_calendar_in_pending": [("    sess = sess[sess <= cn]\n", "")],
    "F5a_date_only_same_day": [('''        p = np.searchsorted(sess, date_only[dd].to_numpy(dtype="datetime64[ns]"), side="right")''',
                                '''        p = np.searchsorted(sess, date_only[dd].to_numpy(dtype="datetime64[ns]"), side="left")''')],
    "F5b_ignore_decision_clock": [("        return pd.Timedelta(hours=int(h), minutes=int(m))", "        return pd.Timedelta(hours=23, minutes=59)")],
    "E1_accept_alternative_formula": [('''    if len(gs) > 1:
        return None, "COMBINED_EVENT_FORMULA_UNSUPPORTED", False''', '''    if gs == {"cash", "stock"}:
        return B / (1 + c["s"]) - c["D"], "", True
    if len(gs) > 1:
        return None, "COMBINED_EVENT_FORMULA_UNSUPPORTED", False''')],
    "E2_rights_without_rule": [('''    out, why = _rights_outcome(rules, venue, date, k, rank, p, B, final)
    if out is None:
        return None, why, False''', '''    out, why = "adjust_terp", ""''')],
    "E3a_no_ambiguity_check": [('''                    reasons.append("AMBIGUOUS_MULTIPLICITY")''', '''                    pass''')],
    "E3b_ignore_supersession": [("    return vis[~vis.document_id.isin(sup)]", "    return vis")],
    "E3c_collapse_same_type": [('''    c["D"] = sum(T(x, "cash_vnd_per_share") for x in actions if x["group"] == "cash") / unit''',
                                '''    c["D"] = max([T(x, "cash_vnd_per_share") for x in actions if x["group"] == "cash"], default=0.0) / unit''')],
    "E4_account_reinvests": [("                cash += r.entitlement_cash_price_units * shares\n",
                              "                shares *= 1 + r.entitlement_cash_price_units / r.close\n")],
    "E5a_absence_always_assumed": [('''    assume_none = params.entitlement_absence_policy == "assume_none_within_tolerance"''', '''    assume_none = True''')],
    "E5b_assumed_reported_verified": [('''"entitlement_verified": ent_basis == "evidence_confirmed",''', '''"entitlement_verified": ident,''')],
    # ---- earlier classes, re-specified on the new code
    "M1_future_fitted_factor": [(CONF2, '''            nx = d.close.to_numpy()[min(qrow[j] + 1, len(d) - 1)]
            state[j], logk[j], basis[j] = CONFIRMED, 0.5 * g[j] + 0.5 * np.log(nx / B[j]), "reference_confirmed_by_evidence"
            if abs(Rs - B[j]) <= tol and why != "RIGHTS_NO_ADJUSTMENT_RULE":''')],
    "M2_backward_accumulation": [("    cum = pd.Series(step).groupby([sym, seg]).cumsum().to_numpy()",
                                  "    cum = -(pd.Series(step).groupby([sym, seg]).transform(\"sum\").to_numpy() - pd.Series(step).groupby([sym, seg]).cumsum().to_numpy())")],
    "M3_post_event_median": [(CONF2, '''            post = d.close.to_numpy()[qrow[j]:qrow[j] + 5]
            state[j], logk[j], basis[j] = CONFIRMED, float(np.median(np.log(post / B[j]))), "reference_confirmed_by_evidence"
            if abs(Rs - B[j]) <= tol and why != "RIGHTS_NO_ADJUSTMENT_RULE":''')],
    "M4_backdated_by_ex_date": [('''    vis = a if final else a[a.avail.notna() & (a.avail.to_numpy(dtype="datetime64[ns]") <= k)]''',
                                 '''    vis = a if final else a[a.ex_date.to_numpy(dtype="datetime64[ns]") <= k]''')],
    "M5_silent_fill_zero": [('''            if not policy_implied:
                extra[j] = _add(extra[j], "POLICY_UNKNOWN")
            elif g[j] > 0:''', '''            if not policy_implied:
                logk[j] = 0.0
                extra[j] = _add(extra[j], "POLICY_UNKNOWN")
            elif g[j] > 0:''')],
    "M6_every_discontinuity_is_ca": [('''            state[j] = UNKNOWN_CAUSE
            if not policy_implied:''', '''            state[j], logk[j] = CONFIRMED, g[j]
            continue
            if not policy_implied:''')],
    "M7_accept_adjusted_close": [('''        raise CafefAdjustmentRejected(f"{what}: CafeF''', '''        return
        raise CafefAdjustmentRejected(f"{what}: CafeF''')],
    "M8_double_count_next_row": [("        cont = raw - lk\n", "        cont = raw - lk - np.where(first, 0.0, np.r_[0.0, np.nan_to_num(lk[:-1])])\n")],
    "M9_close_instead_of_reference": [('''    d["_disc"] = np.abs(R - base) > tol''', '''    d["_disc"] = np.abs(C - base) > tol''')],
    "M10_ignore_contiguity_in_prepare": [('''    d["contiguous"] = ~first & (d.si >= 0) & (d.prev_si >= 0) & (d.si == d.prev_si + 1)''',
                                          '''    d["contiguous"] = ~first & (d.si >= 0) & (d.prev_si >= 0)''')],
    "R1_next_row_attachment": [('''    ev["row"] = hit.fillna(-1).to_numpy().astype(int)
    return ev''', '''    ev["row"] = hit.fillna(-1).to_numpy().astype(int)
    for k in np.where(ev.row.to_numpy() < 0)[0]:
        g = d[(d.symbol == ev.symbol.iat[k]) & (d.date >= ev.ex_date.iat[k])]
        if len(g):
            ev.iat[k, ev.columns.get_loc("row")] = int(g.index[0])
    return ev''')],
    "R2_trust_supplied_rank": [('''def _evidence_table(evidence) -> pd.DataFrame:
''', '''def _evidence_table(evidence) -> pd.DataFrame:
    if isinstance(evidence, pd.DataFrame) and "evidence_rank" in evidence.columns:
        t = validate_ca_evidence(evidence.drop(columns="evidence_rank")).table
        t["evidence_rank"] = evidence["evidence_rank"].to_numpy()
        return t
''')],
    "R2b_trust_validated_table": [('''def _evidence_table(evidence) -> pd.DataFrame:
''', '''def _evidence_table(evidence) -> pd.DataFrame:
    if isinstance(evidence, ValidatedEvidence):
        return evidence.table
''')],
    "R3_feature_guard_removed": [('''    if not ok.all():
        raise RevisionNotFeatureSafe''', '''    if False:
        raise RevisionNotFeatureSafe''')],
    "R3b_knowledge_time_unchecked": [("    ok &= (pd.to_datetime(classified.knowledge_time) == pd.to_datetime(classified.date)).to_numpy()\n", "")],
    "R3c_revision_not_prefixed": [('''    return pd.concat([out, r.drop(columns=["symbol", "date"]).add_prefix("rev_")], axis=1)''',
                                   '''    return pd.concat([out, r.drop(columns=["symbol", "date"])], axis=1)''')],
    # ---- ASTRA second audit (7e19b9d): B1-B4, return-span label, rights-rule history contract
    "B1a_labels_not_validated_7e19b9d": [('    sess = np.sort(_date_labels(sessions, "sessions").unique()).astype("datetime64[ns]")',
                                          '    sess = np.sort(pd.to_datetime(pd.Series(sessions)).unique()).astype("datetime64[ns]")'),
                                         ('    d["date"] = _date_labels(d["date"], "rows.date", InputProvenanceError).to_numpy()',
                                          '    d["date"] = pd.to_datetime(d["date"])')],
    "B1b_time_of_day_allowed": [("    if (t != t.dt.normalize()).any():", "    if False:")],
    "B1c_timezone_allowed": [('    if not pd.api.types.is_datetime64_any_dtype(t) or getattr(t.dt, "tz", None) is not None:\n        raise err(f"{what}: session labels must be timezone-naive dates")',
                              '    if False:\n        raise err(f"{what}: session labels must be timezone-naive dates")')],
    "B2a_account_no_completeness_check": [("    if len(s) > 1 and not ((pd_ == dt_).all() and np.allclose(pc_, c_, rtol=0, atol=1e-12)):", "    if False:")],
    "B2b_account_no_provenance_check": [("    if not ok_prov.all():", "    if False:")],
    "B3_cycle_check_first_row_only_7e19b9d": [(B3_NEW, B3_OLD)],
    "B4a_infinite_terms_accepted": [("    if np.isinf(out.astype(float)).any():", "    if False:")],
    "B4b_implied_reference_unchecked": [("    if not (np.isfinite(B) and B > 0 and np.isfinite(Rs) and Rs > tol):", "    if False:")],
    "B4c_nonfinite_entitlement_released": [('    if not (np.isfinite(m) and m > 0 and np.isfinite(c["D"]) and c["D"] >= 0):', "    if False:")],
    "L1_constant_single_period_label_7e19b9d": [(L1_NEW, '    d["ret_gross_entitlement_basis"] = "single_period_gross_entitlement_ex_date_accrual"')],
    "H1a_rewrite_allowed": [("    if changed:", "    if False:")],
    "H1b_removal_allowed": [("    if missing:\n        raise CAEvidenceError(f\"rights rules are append-only", "    if False:\n        raise CAEvidenceError(f\"rights rules are append-only")],
}
if name == "--list":
    print("\n".join(MUT))
    sys.exit(0)
for a, b in MUT[name]:
    assert s.count(a) == 1, (name, a[:70], s.count(a))
    s = s.replace(a, b)
open(path, "w").write(s)
