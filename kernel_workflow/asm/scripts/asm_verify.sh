#!/bin/bash
# asm_verify.sh — build the candidate from <work_dir>/kernel.s (ASM_ROUTE) and verify it
# against K0 on the kerncap capture through the generated-persistent harness.
# This is the ASM COMMANDMENT (build / correctness / benchmark / full-benchmark).
#
# Usage:
#   bash asm_verify.sh <work_dir> --build-only <out.co>  # G0/G1 build only, no GPU
#   bash asm_verify.sh <work_dir> --correctness          # all captured regions vs K0 -> OK/FAIL
#   bash asm_verify.sh <work_dir> --benchmark            # GEAK_RESULT_LATENCY_MS=<ms>
#   bash asm_verify.sh <work_dir> --full-benchmark       # screening GEAK_RESULT_SPEEDUP=<K0/cand>
#   bash asm_verify.sh <work_dir> --formal               # correctness + formal paired ABBA:
#                                                        # A/A calibration, reciprocal role swap,
#                                                        # bootstrap CI (GEAK_RESULT_SPEEDUP_CI_*)
#   bash asm_verify.sh <work_dir>                        # default: --full-benchmark
#
# ASM_ROUTE=patch|auto|rebuild selects the build route (default: meta.json route / auto).
# GPU modes need exactly one GPU in HIP_VISIBLE_DEVICES (gpu_lock.sh sets it).
# Fails closed: no capture => FAIL; the only accepted backend is generated-persistent.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="$(cd "$SCRIPT_DIR/../backend" && pwd)"
GEAK_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
KERNCAP_VENV="${KERNCAP_VENV:-$GEAK_ROOT/perf_knowledge/expert_skills/kerncap/.venv}"

fail() { echo "FAIL"; echo "asm_verify: $*" >&2; exit 2; }

WORK="${1:?usage: asm_verify.sh <work_dir> [--build-only out.co|--correctness|--benchmark|--full-benchmark|--formal]}"
shift || true
[ "$#" -eq 0 ] && set -- --full-benchmark
[ -f "$WORK/meta.json" ] && [ -f "$WORK/ref.co" ] || fail "$WORK is not an asm work dir (run asm_preprocess.sh)"
[ -x "$KERNCAP_VENV/bin/python3" ] || fail "kerncap venv missing; run perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh"

export PATH="$KERNCAP_VENV/bin:${ROCM_PATH:-/opt/rocm}/bin:${ROCM_PATH:-/opt/rocm}/llvm/bin:$PATH"
export PYTHONPATH="$BACKEND:${PYTHONPATH:-}"
export GEAK_ASM_SRC="$BACKEND"

CAPTURE="${GEAK_CAPTURE_DIR:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("capture") or "")' "$WORK/meta.json")}"
[ -n "$CAPTURE" ] && [ -f "$CAPTURE/capture_complete" ] && [ -f "$CAPTURE/kernel.hsaco" ] \
    || fail "no complete kerncap capture (meta.json capture / GEAK_CAPTURE_DIR); synthetic verification is disabled"
export GEAK_CAPTURE_DIR="$CAPTURE"

case "${GEAK_PERF_BACKEND:-generated-persistent}" in
    generated-persistent) export GEAK_PERF_BACKEND=generated-persistent ;;
    *) fail "GEAK_PERF_BACKEND=$GEAK_PERF_BACKEND not allowed; only generated-persistent" ;;
esac
export GEAK_GENERATED_HARNESS_CAPTURE_MODE="${GEAK_GENERATED_HARNESS_CAPTURE_MODE:-symlink}"

ARGS=()
FORMAL=0
for arg in "$@"; do
    case "$arg" in
        --formal) FORMAL=1 ;;
        --benchmark-protocol|paired-abba|screening)
            fail "use --formal for paired-abba evidence" ;;
        *) ARGS+=("$arg") ;;
    esac
done
if [ "$FORMAL" = "1" ]; then
    export GEAK_BENCHMARK_PROTOCOL=paired-abba
    export GEAK_FORMAL_SESSION_ID="${GEAK_FORMAL_SESSION_ID:-geak-$(date +%s)-$$}"
    export GEAK_REALCAP_PAIRED_BLOCKS="${GEAK_REALCAP_PAIRED_BLOCKS:-5}"
    export GEAK_REALCAP_AA_BLOCKS="${GEAK_REALCAP_AA_BLOCKS:-3}"
    export GEAK_REALCAP_BLOCK_HEALTH="${GEAK_REALCAP_BLOCK_HEALTH:-1}"
    export GEAK_GPU_PREFLIGHT="${GEAK_GPU_PREFLIGHT:-1}"
    ARGS=(--correctness --full-benchmark --benchmark-protocol paired-abba)
else
    export GEAK_BENCHMARK_PROTOCOL=screening
fi

python3 "$BACKEND/geak_asm_harness.py" "${ARGS[@]}" --work "$WORK"
