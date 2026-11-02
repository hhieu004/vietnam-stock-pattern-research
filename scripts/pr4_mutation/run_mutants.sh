#!/bin/bash
# Reproducible mutation runner for PR 4. Usage: run_mutants.sh <python> <MUTANT> [<MUTANT> ...]
# Each mutant runs on an isolated temporary copy of the source tree; the repository is never modified.
set -u
PY="$1"; shift
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
for NAME in "$@"; do
  T="$(mktemp -d)"
  cp -r "$REPO/hoseqa" "$REPO/hosefeat" "$REPO/hoseevents" "$REPO/tests" "$T"/
  if ! "$PY" "$REPO/scripts/pr4_mutation/mutants.py" "$NAME" "$T/hoseqa/pit_corporate_actions.py" >/dev/null 2>&1; then
    echo "$NAME: NOT APPLICABLE to this source (replaced text not found exactly once)"; rm -rf "$T"; continue
  fi
  RES=$(cd "$T" && HOSE_DATA_DIR="" "$PY" -m pytest -q -p no:cacheprovider tests/test_pit_corporate_actions.py 2>&1 | tail -1)
  echo "$NAME: $RES"
  rm -rf "$T"
done
