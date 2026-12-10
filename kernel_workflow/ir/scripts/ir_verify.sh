#!/bin/bash
# ir_verify.sh — re-lower <work_dir>/kernel.ir to candidate.co/.s and verify it against K0 on the
# kerncap capture through the generated-persistent harness. This is the IR COMMANDMENT.
#
# Usage:
#   bash ir_verify.sh <work_dir> --build-only <out.co>  # G0 re-lower + G1 static feedback, no GPU
#   bash ir_verify.sh <work_dir> --correctness          # all captured output regions vs K0 -> OK/FAIL
#   bash ir_verify.sh <work_dir> --benchmark            # GEAK_RESULT_LATENCY_MS=<ms>
#   bash ir_verify.sh <work_dir> --full-benchmark       # screening GEAK_RESULT_SPEEDUP=<K0/cand>
#   bash ir_verify.sh <work_dir> --formal               # correctness + formal paired ABBA:
#                                                       # A/A calibration, reciprocal role swap,
#                                                       # bootstrap CI (GEAK_RESULT_SPEEDUP_CI_*)
#   bash ir_verify.sh <work_dir>                        # default: --full-benchmark
#
# GPU modes need exactly one GPU in HIP_VISIBLE_DEVICES (gpu_lock.sh sets it).
# Fails closed: no bound capture => FAIL; the only accepted backend is generated-persistent;
# the triton_source / diff oracles (--exploratory) are refused.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IR_BACKEND="$(cd "$SCRIPT_DIR/../backend" && pwd)"
ASM_BACKEND="$(cd "$SCRIPT_DIR/../../asm/backend" && pwd)"
GEAK_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
KERNCAP_VENV="${KERNCAP_VENV:-$GEAK_ROOT/perf_knowledge/expert_skills/kerncap/.venv}"

fail() { echo "FAIL"; echo "ir_verify: $*" >&2; exit 2; }

WORK="${1:?usage: ir_verify.sh <work_dir> [--build-only out.co|--correctness|--benchmark|--full-benchmark|--formal]}"
shift || true
[ "$#" -eq 0 ] && set -- --full-benchmark
[ -f "$WORK/meta.json" ] && [ -f "$WORK/ref.co" ] && [ -f "$WORK/kernel.ir" ] \
    || fail "$WORK is not an IR work dir (run ir_preprocess.sh)"
[ -x "$KERNCAP_VENV/bin/python3" ] || fail "kerncap venv missing; run perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh"

export PATH="$KERNCAP_VENV/bin:${ROCM_PATH:-/opt/rocm}/bin:${ROCM_PATH:-/opt/rocm}/llvm/bin:$PATH"
export PYTHONPATH="$IR_BACKEND:$ASM_BACKEND:${PYTHONPATH:-}"
export GEAK_IR_SRC="$IR_BACKEND"
export GEAK_ASM_SRC="$ASM_BACKEND"
export TRITON_ALWAYS_COMPILE=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$(cd "$WORK" && pwd)/.triton_cache}"
# Task environment recorded by ir_preprocess (ir_capture.json "env", e.g. the private
# flydsl>=0.2 PYTHONPATH the FlyDSL rebuild needs); "X:" prepends to the current value.
RUNTIME_ENV="$(python3 - "$WORK/meta.json" <<'PY'
import json, shlex, sys
import ir_task
env = json.load(open(sys.argv[1])).get("runtime_env") or {}
for k, v in ir_task.merge_env(env).items():
    print(f"export {k}={shlex.quote(v)}")
PY
)" || fail "cannot read meta.json runtime_env"
eval "$RUNTIME_ENV"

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
BUILD_OUT=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --formal) FORMAL=1 ;;
        --build-only) BUILD_OUT="${2:?--build-only needs <out.co>}"; shift ;;
        --benchmark-protocol*|paired-abba|screening)
            fail "use --formal for paired-abba evidence" ;;
        --exploratory|--perf-backend*|--profile|--emit-realcap-cmd)
            fail "$1 is disabled (kerncap capture + generated-persistent only)" ;;
        *) ARGS+=("$1") ;;
    esac
    shift
done

if [ -n "$BUILD_OUT" ]; then
    python3 - "$WORK" "$BUILD_OUT" <<'PY'
import json, os, shutil, sys
import geak_ir_harness as H
work, out = sys.argv[1:3]
meta = json.load(open(os.path.join(work, "meta.json")))
try:
    cand, lang = H.build_candidate(work, meta.get("arch", "gfx942"), meta)
except Exception as e:  # noqa: BLE001
    print("FAIL"); print(f"ir_verify: build error: {e}", file=sys.stderr); sys.exit(1)
abi = H.abi_mismatch(os.path.join(work, "ref.co"), cand)
if abi:
    print("FAIL"); print(f"ir_verify: {abi}", file=sys.stderr)
    print("GEAK_RESULT_INFRA_STATUS=abi_mismatch")
    sys.exit(1)
fidelity = H._rebuild_fidelity_error(work, cand, os.path.join(work, "ref.co"))
if fidelity:
    print("FAIL"); print(f"ir_verify: {fidelity}", file=sys.stderr)
    print("GEAK_RESULT_INFRA_STATUS=rebuild_not_faithful")
    sys.exit(2)
_feedback, reject = H._emit_static_feedback(work)
if os.path.abspath(cand) != os.path.abspath(out):
    shutil.copyfile(cand, out)
print(f"GEAK_RESULT_BUILD_ROUTE=relower-{lang}")
if reject:
    print("FAIL"); print(f"ir_verify: IR static gate rejected candidate: {reject}", file=sys.stderr)
    print("GEAK_RESULT_INFRA_STATUS=static_reject")
    sys.exit(1)
print(f"ir_verify: built {out}", file=sys.stderr)
print("OK")
PY
    exit $?
fi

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

python3 "$IR_BACKEND/geak_ir_harness.py" "${ARGS[@]}" --perf-backend generated-persistent --work "$WORK"
