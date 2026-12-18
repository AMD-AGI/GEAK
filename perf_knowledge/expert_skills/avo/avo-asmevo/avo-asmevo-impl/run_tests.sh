#!/usr/bin/env bash
# AsmEvo (avo-asmevo) deterministic test suite: no GPU, no LLM, no kerncap capture.
#   1. pytest tests/                      wrapper gate, integration contract, lineage writer
#   2. pytest asm_layer/backend/tests     lane backend: paired/formal statistics, resource
#                                         model scope, restore contract (CPU only)
#   3. node --test tests/*.test.mjs       orchestration libs, commit gate, smoke phases
# Exit non-zero if any suite fails. Set ASMEVO_SKIP_BACKEND=1 to skip (2) (~70 s).
# GPU tests are manual; see TESTING.md.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rc=0

echo "== AsmEvo (avo-asmevo) Layer-1 deterministic tests =="

if [ -n "${GEAK_PYTHON_BIN:-}" ]; then
  PY="$GEAK_PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  PY=python
fi
echo; echo "-- pytest tests/ ($PY) --"
if "$PY" -c 'import pytest' >/dev/null 2>&1; then
  "$PY" -m pytest -q -p no:cacheprovider "$HERE/tests/" || rc=1
  if [ "${ASMEVO_SKIP_BACKEND:-0}" != "1" ]; then
    echo; echo "-- pytest asm_layer/backend/tests --"
    "$PY" -m pytest -q -p no:cacheprovider "$HERE/asm_layer/backend/tests/" || rc=1
  fi
else
  echo "pytest not found for $PY: install pytest, or set GEAK_PYTHON_BIN to a python that has it."
  rc=1
fi

NODE_BIN="${GEAK_NODE_BIN:-}"
if [ -z "$NODE_BIN" ] && command -v node >/dev/null 2>&1; then
  NODE_BIN="$(command -v node)"
fi
if [ -n "$NODE_BIN" ] && [ "$("$NODE_BIN" -p 'Number(process.versions.node.split(".")[0])')" -ge 18 ]; then
  for test_path in "$HERE"/tests/*.test.mjs; do
    [ -e "$test_path" ] || continue
    echo; echo "-- node: $(basename "$test_path") --"
    "$NODE_BIN" --test "$test_path" || rc=1
  done
else
  echo; echo "-- Node.js >= 18 not found: CANNOT run tests/*.test.mjs --"
  echo "   install Node.js >= 18 (or set GEAK_NODE_BIN); skipping them is not a full pass."
  rc=1
fi

echo
if [ "$rc" -eq 0 ]; then echo "ALL ASMEVO LAYER-1 TESTS PASSED"; else echo "ASMEVO LAYER-1 FAILURES (rc=$rc)"; fi
exit "$rc"
