#!/bin/bash
# ir_preprocess.sh — Setup steps 0-4 for target_language ir (fail closed). Phase 1: Triton TTGIR.
#
# Usage:
#   bash ir_preprocess.sh <task_dir|kernel.py> <work_dir> [--capture DIR] [--triton-cache DIR]
#                         [--capture-dest DIR] [extra geak_ir_preprocess.py args...]
#
#   Step 0  tools/kerncap/ensure_kerncap.sh must print KERNCAP_READY=1
#   Step 1  kernel.py warmup() JITs once -> kernel.ir (TTGIR), ref.ir, ref.co, ref.s, meta.json
#   Step 2  bind the kerncap capture (identity + quality) to meta.json:
#             existing: --capture, $GEAK_CAPTURE_DIR, or <task_dir>/capture
#             kerncap:  <task_dir>/workload.json {"kernel", "cmd", "dispatch"} captured once into
#                       --capture-dest (default <work_dir>/../capture) under an isolated TRITON_CACHE_DIR
#   Step 3  specialization alignment: semantic_sha(ref.co) must equal semantic_sha(capture
#           kernel.hsaco); otherwise re-align an unedited workspace from the Triton cache
#           (--triton-cache, else <task_dir>/triton_cache). Still different -> oracle_capture_mismatch.
#   Step 4  materialize the generated-persistent harness (cmake build, no GPU launch)
#
# There is no synthetic-input fallback and no triton_source / diff oracle.
# Last stdout lines: GEAK_IR_* key=value records, then GEAK_IR_BASELINE_FROZEN=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IR_BACKEND="$(cd "$SCRIPT_DIR/../backend" && pwd)"
ASM_BACKEND="$(cd "$SCRIPT_DIR/../../asm/backend" && pwd)"
GEAK_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
ENSURE="$GEAK_ROOT/tools/kerncap/ensure_kerncap.sh"

die() { echo "ir_preprocess: $*" >&2; echo "GEAK_IR_BASELINE_FROZEN=0"; exit 1; }

INPUT="${1:?usage: ir_preprocess.sh <task_dir|kernel.py> <work_dir> [--capture dir] [--triton-cache dir]}"
WORK="${2:?missing <work_dir>}"
shift 2
CAPTURE="${GEAK_CAPTURE_DIR:-}"
TRITON_CACHE=""
CAPTURE_DEST=""
EXTRA=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --capture) CAPTURE="${2:?--capture needs a dir}"; shift 2 ;;
        --triton-cache) TRITON_CACHE="${2:?--triton-cache needs a dir}"; shift 2 ;;
        --capture-dest) CAPTURE_DEST="${2:?--capture-dest needs a dir}"; shift 2 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done
if [ -d "$INPUT" ]; then
    TASK="$(cd "$INPUT" && pwd)"
    SRC="$TASK/kernel.py"
else
    SRC="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
    TASK="$(dirname "$SRC")"
fi
[ -f "$SRC" ] || die "no kernel.py in $TASK (Triton source with warmup())"
case "$SRC" in *.py) ;; *) die "phase 1 supports Triton (.py) only: $SRC" ;; esac
[ -n "$TRITON_CACHE" ] || { [ -d "$TASK/triton_cache" ] && TRITON_CACHE="$TASK/triton_cache"; } || true

# Step 0: kerncap hard gate.
ENSURE_OUT="$(bash "$ENSURE" 2>&1)" || true
echo "$ENSURE_OUT" | tail -n 3 >&2
echo "$ENSURE_OUT" | grep -qx "KERNCAP_READY=1" || die "KERNCAP_READY!=1; aborting Setup"
KERNCAP_PY="$(echo "$ENSURE_OUT" | sed -n 's/^KERNCAP_PYTHON=//p' | tail -n 1)"
export PATH="$(dirname "$KERNCAP_PY"):${ROCM_PATH:-/opt/rocm}/bin:${ROCM_PATH:-/opt/rocm}/llvm/bin:$PATH"
export PYTHONPATH="$IR_BACKEND:$ASM_BACKEND:${PYTHONPATH:-}"
export GEAK_IR_SRC="$IR_BACKEND"
export GEAK_ASM_SRC="$ASM_BACKEND"
export GEAK_GENERATED_HARNESS_CAPTURE_MODE="${GEAK_GENERATED_HARNESS_CAPTURE_MODE:-symlink}"
export TRITON_ALWAYS_COMPILE=1

# Step 2a: decide the capture source before any work.
WORKLOAD=""
[ -n "$CAPTURE" ] || CAPTURE="$TASK/capture"
if [ ! -e "$CAPTURE" ]; then
    [ -f "$TASK/workload.json" ] \
        || die "no kerncap capture at '$CAPTURE' and no $TASK/workload.json; synthetic inputs are not allowed"
    WORKLOAD="$TASK/workload.json"
fi

# Step 1: warmup() -> TTGIR + ref.co (own Triton cache so nothing stale is reused).
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
WARM_CACHE="$(mktemp -d /tmp/geak-ir-warmup-cache-XXXXXX)"
trap 'rm -rf "$WARM_CACHE"' EXIT
TRITON_CACHE_DIR="$WARM_CACHE" python3 "$IR_BACKEND/geak_ir_preprocess.py" "$SRC" -o "$WORK" \
    --lang triton "${EXTRA[@]}" >&2 || die "warmup()/preprocess failed"

# Step 2b: bind the capture.
if [ -n "$WORKLOAD" ]; then
    [ -n "$CAPTURE_DEST" ] || CAPTURE_DEST="$(dirname "$WORK")/capture"
    read -r WL_KERNEL WL_DISPATCH < <(python3 -c '
import json,sys; w=json.load(open(sys.argv[1])); print(w["kernel"], int(w.get("dispatch", -1)))' "$WORKLOAD") \
        || die "invalid $WORKLOAD (need kernel, cmd, optional dispatch)"
    mapfile -t WL_CMD < <(python3 -c '
import json,sys; [print(c) for c in json.load(open(sys.argv[1]))["cmd"]]' "$WORKLOAD")
    if [ -e "$CAPTURE_DEST" ]; then
        PREP_OUT="$(bash "$SCRIPT_DIR/ir_prepare_capture.sh" "$WORK" existing "$CAPTURE_DEST")" \
            || die "capture binding failed for $CAPTURE_DEST"
    else
        PREP_OUT="$(cd "$TASK" && bash "$SCRIPT_DIR/ir_prepare_capture.sh" "$WORK" kerncap \
            "$CAPTURE_DEST" "$WL_KERNEL" --language triton --dispatch "$WL_DISPATCH" -- "${WL_CMD[@]}")" \
            || die "kerncap capture failed"
    fi
else
    PREP_OUT="$(bash "$SCRIPT_DIR/ir_prepare_capture.sh" "$WORK" existing "$CAPTURE")" \
        || die "capture binding failed for $CAPTURE"
fi
echo "$PREP_OUT" | tail -n 1 > "$WORK/capture_binding.json"

# Step 3 + 4: specialization alignment, then the harness project.
python3 - "$WORK" "${TRITON_CACHE:-}" <<'PY' || die "specialization alignment / harness generation failed"
import json, os, sys
import capture_provider as C
import geak_asm_harness as h

work, cache = sys.argv[1:3]
binding = json.load(open(os.path.join(work, "capture_binding.json")))
meta_path = os.path.join(work, "meta.json")
capture = json.load(open(meta_path))["capture"]
k0 = os.path.join(capture, "kernel.hsaco")
ref = os.path.join(work, "ref.co")
status = (binding.get("specialization_alignment") or {}).get("status")
if C.code_object_semantic_sha256(ref) == C.code_object_semantic_sha256(k0):
    status = status if status == "realigned" else "aligned"
elif cache:
    status = C.align_triton_specialization(work, capture, cache)["status"]
cap_sha = C.code_object_semantic_sha256(k0)
ref_sha = C.code_object_semantic_sha256(ref)
if ref_sha != cap_sha:
    print("GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch")
    sys.exit(f"ref.co (warmup specialization, alignment={status or 'no_triton_cache'}) is not the "
             f"captured executable (ref={ref_sha[:16]} capture={cap_sha[:16]}): oracle_capture_mismatch")
meta = json.load(open(meta_path))
meta["specialization_status"] = status
meta["ref_co_semantic_sha256"] = ref_sha
json.dump(meta, open(meta_path, "w"), indent=2, sort_keys=True)
ok, why = h._persistent_capture_supported(capture)
if not ok:
    sys.exit(f"capture not supported by the generated-persistent harness: {why}")
binary = h._ensure_generated_persistent_harness(capture, work, ref)
print(f"GEAK_IR_KERNEL_NAME={meta['kernel']}")
print(f"GEAK_IR_LANG={meta['lang']}")
print(f"GEAK_IR_TIER={meta['ir_tier']}")
print(f"GEAK_IR_ARCH={meta.get('arch')}")
print(f"GEAK_IR_TRITON_OPTIONS={json.dumps(meta.get('triton_options') or {}, sort_keys=True)}")
print(f"GEAK_IR_SPECIALIZATION_STATUS={status}")
print(f"GEAK_IR_CAPTURE={capture}")
print(f"GEAK_IR_HARNESS={binary}")
PY
echo "ir_preprocess: work dir ready at $WORK (edit kernel.ir; K0 = capture kernel.hsaco)" >&2
echo "GEAK_IR_BASELINE_FROZEN=1"
