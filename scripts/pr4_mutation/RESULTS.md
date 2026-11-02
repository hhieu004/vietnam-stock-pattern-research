# PR 4 mutation results

Reproduce:
```
bash scripts/pr4_mutation/run_mutants.sh <python> <MUTANT> [...]
python scripts/pr4_mutation/mutants.py --list hoseqa/pit_corporate_actions.py
```

## Campaign 5: ASTRA second audit, source 7639731 (12 targeted mutants)

| Mutant | Failing tests (of 218) |
|---|---|
| B1a_labels_not_validated_7e19b9d | 21 |
| B1b_time_of_day_allowed | 17 |
| B1c_timezone_allowed | 4 |
| B2a_account_no_completeness_check | 2 |
| B2b_account_no_provenance_check | 1 |
| B3_cycle_check_first_row_only_7e19b9d | 1 |
| B4a_infinite_terms_accepted | 5 |
| B4b_implied_reference_unchecked | 1 |
| B4c_nonfinite_entitlement_released | 1 |
| H1a_rewrite_allowed | 1 |
| H1b_removal_allowed | 1 |
| L1_constant_single_period_label_7e19b9d | 3 |

**All 12 new targeted mutants were caught** on source `7639731` (tests: `tests/test_pit_corporate_actions.py`, 218 tests). Caught by exactly one test (6): B2b, B3, B4b, B4c, H1a, H1b.

**Not rerun at this SHA:** the 42 earlier mutants (F1a–F5b, E1–E5b, M1–M10, R1–R3c, RX1–RX5). All 42 still apply to this source; their last results (42/42 caught) are for 4e856c3/7e19b9d, whose PIT-relevant logic is unchanged except where B1–B4 added guards.

## Earlier campaigns

The complete 42-mutant campaign (F*, E*, M*, R*, RX*) was last run on 4e856c3 and recorded on 7e19b9d: 42/42 caught. Full tables are in CHANGELOG.md.
