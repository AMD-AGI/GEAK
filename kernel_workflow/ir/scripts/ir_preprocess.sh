#!/bin/bash
# ir_preprocess.sh — Setup steps 0-5 for target_language ir (fail closed).
# Languages: Triton / Gluon (TTGIR), HIP (device LLVM IR of the TU), FlyDSL (LLVM-dialect MLIR).
#
# Usage:
#   bash ir_preprocess.sh <task_dir|source> <work_dir> [--lang triton|gluon|hip|flydsl] [--case C]
#                         [--kernel K] [--capture DIR] [--capture-dest DIR] [--triton-cache DIR]
#                         [extra geak_ir_preprocess.py args...]
#
# Input (ir_multilang_design.md §2): a GEAK task dir (config.yaml source_file_path[0], optional
# ir_capture.json / capture/), or the phase-1 layout (kernel.py + capture/ or workload.json).
# Language: --lang > ir_capture.json ir_lang > config.yaml task_type > source features.
#
#   Step 0  perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh must print KERNCAP_READY=1; resolve task/lang;
#           ir_capture.json "env" is exported for this script and its children (meta.runtime_env)
#   Step 1  lower: triton/gluon warmup() -> TTGIR; hip task build -> TU LLVM IR (+llc ref.co);
#           flydsl warmup(case) with FLYDSL_DUMP_IR -> LLVM-dialect MLIR + embedded ref.co
#   Step 2  bind the kerncap capture (identity + quality):
#             existing: --capture, $GEAK_CAPTURE_DIR, <task>/capture, or an existing --capture-dest
#             kerncap:  ir_capture.json application_command (or phase-1 workload.json), captured
#                       once into --capture-dest (default <work_dir>/../capture)
#   Step 3  baseline alignment: triton/gluon semantic sha (+ Triton cache rebase);
#           hip/flydsl ISA sections equal -> ref.co := capture (realigned); else oracle_capture_mismatch
#   Step 4  rebuild fidelity: the UNEDITED kernel.ir must rebuild ISA-identically to ref.co
#           (HIP: without the all-uselistorder-stripped fallback); else rebuild_not_faithful
#   Step 5  materialize the generated-persistent harness (cmake build, no GPU launch)
#
# Caches stay under the run: Triton warmup cache in <work>/.triton_warmup_cache (removed),
# ML_HIP_TASK_CACHE default <work>/../hip_task_cache, FlyDSL caches under <work>.
# There is no synthetic-input fallback and no triton_source / diff oracle.
# Last stdout lines: GEAK_IR_* key=value records, then GEAK_IR_BASELINE_FROZEN=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IR_BACKEND="$(cd "$SCRIPT_DIR/../backend" && pwd)"
ASM_BACKEND="$(cd "$SCRIPT_DIR/../../asm/backend" && pwd)"
GEAK_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
ENSURE="$GEAK_ROOT/perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh"

die() { echo "ir_preprocess: $*" >&2; echo "GEAK_IR_BASELINE_FROZEN=0"; exit 1; }

INPUT="${1:?usage: ir_preprocess.sh <task_dir|source> <work_dir> [--lang L] [--case C] [--capture dir] ...}"
WORK="${2:?missing <work_dir>}"
shift 2
CAPTURE="${GEAK_CAPTURE_DIR:-}"
TRITON_CACHE=""
CAPTURE_DEST=""
LANG_ARG=""
CASE_ARG=""
KERNEL_ARG=""
EXTRA=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --capture) CAPTURE="${2:?--capture needs a dir}"; shift 2 ;;
        --triton-cache) TRITON_CACHE="${2:?--triton-cache needs a dir}"; shift 2 ;;
        --capture-dest) CAPTURE_DEST="${2:?--capture-dest needs a dir}"; shift 2 ;;
        --lang) LANG_ARG="${2:?--lang needs a value}"; shift 2 ;;
        --case) CASE_ARG="${2:?--case needs a value}"; shift 2 ;;
        --kernel|-k) KERNEL_ARG="${2:?--kernel needs a value}"; shift 2 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done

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

mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"

# Step 0b: task, language, capture spec, environment.
TASK_JSON="$(python3 "$IR_BACKEND/ir_task.py" "$INPUT" ${LANG_ARG:+--lang "$LANG_ARG"} --work "$WORK")" \
    || die "cannot resolve the IR task at $INPUT"
TASK_SH="$(python3 - "$TASK_JSON" <<'PY'
import json, shlex, sys
t = json.loads(sys.argv[1])
for k in ("task_dir", "source", "task_source", "lang", "lang_evidence", "kerncap_language",
          "kernel", "case", "dispatch", "timeout"):
    print(f"T_{k.upper()}={shlex.quote(str(t[k]))}")
print("T_CMD=(" + " ".join(shlex.quote(c) for c in t["capture_command"]) + ")")
for k, v in t["env"].items():
    print(f"export {k}={shlex.quote(v)}")
PY
)" || die "cannot read the resolved task"
eval "$TASK_SH"
[ -n "$CASE_ARG" ] && T_CASE="$CASE_ARG"
[ -n "$KERNEL_ARG" ] && T_KERNEL="$KERNEL_ARG"
TASK="$T_TASK_DIR"
SRC="$T_SOURCE"
IR_LANG="$T_LANG"
echo "ir_preprocess: task=$TASK source=$T_TASK_SOURCE lang=$IR_LANG ($T_LANG_EVIDENCE)" \
     "${T_CASE:+case=$T_CASE} ${T_KERNEL:+kernel=$T_KERNEL}" >&2
[ -n "$TRITON_CACHE" ] || { [ -d "$TASK/triton_cache" ] && TRITON_CACHE="$TASK/triton_cache"; } || true
export ML_HIP_TASK_CACHE="${ML_HIP_TASK_CACHE:-$(dirname "$WORK")/hip_task_cache}"

# Step 2a: decide the capture source before any work.
CAPTURE_MODE=existing
WORKLOAD=""
[ -n "$CAPTURE" ] || CAPTURE="$TASK/capture"
[ -n "$CAPTURE_DEST" ] || CAPTURE_DEST="$(dirname "$WORK")/capture"
if [ ! -e "$CAPTURE" ]; then
    if [ "${#T_CMD[@]}" -gt 0 ]; then
        CAPTURE_MODE=kerncap
    elif [ -f "$TASK/workload.json" ]; then
        CAPTURE_MODE=kerncap
        WORKLOAD="$TASK/workload.json"
        read -r T_KERNEL T_DISPATCH < <(python3 -c '
import json,sys; w=json.load(open(sys.argv[1])); print(w["kernel"], int(w.get("dispatch", -1)))' "$WORKLOAD") \
            || die "invalid $WORKLOAD (need kernel, cmd, optional dispatch)"
        mapfile -t T_CMD < <(python3 -c '
import json,sys; [print(c) for c in json.load(open(sys.argv[1]))["cmd"]]' "$WORKLOAD")
        T_KERNCAP_LANGUAGE=triton
    else
        die "no kerncap capture at '$CAPTURE', no $TASK/ir_capture.json application_command and no" \
            "$TASK/workload.json; synthetic inputs are not allowed"
    fi
    if [ -e "$CAPTURE_DEST" ]; then
        CAPTURE_MODE=existing     # captured once already (e.g. Setup before Validate)
        CAPTURE="$CAPTURE_DEST"
    fi
fi

# Step 1: lower the source to the editable IR + reference code object.
PRE_ARGS=(--lang "$IR_LANG" --task-dir "$TASK")
[ "$IR_LANG" = hip ] && PRE_ARGS+=(--task-source "$T_TASK_SOURCE")
case "$IR_LANG" in hip|flydsl) [ -n "$T_KERNEL" ] && PRE_ARGS+=(--kernel "$T_KERNEL") ;; esac
case "$IR_LANG" in triton|gluon|flydsl) [ -n "$T_CASE" ] && PRE_ARGS+=(--case "$T_CASE") ;; esac
WARM_CACHE="$WORK/.triton_warmup_cache"
rm -rf "$WARM_CACHE" "$WORK/.flydsl_cache"
mkdir -p "$WARM_CACHE"
trap 'rm -rf "$WARM_CACHE"' EXIT
TRITON_CACHE_DIR="$WARM_CACHE" FLYDSL_RUNTIME_CACHE_DIR="$WORK/.flydsl_cache" \
    python3 "$IR_BACKEND/geak_ir_preprocess.py" "$SRC" -o "$WORK" "${PRE_ARGS[@]}" "${EXTRA[@]}" >&2 \
    || die "lowering ($IR_LANG) failed (see the error above)"

# Step 2b: bind the capture (kerncap: the workload runs from the task dir; FlyDSL compiles
# into its own fresh cache so the captured binary is an independent compile).
if [ "$CAPTURE_MODE" = kerncap ]; then
    KL=()
    [ -n "$T_KERNCAP_LANGUAGE" ] && KL=(--language "$T_KERNCAP_LANGUAGE")
    rm -rf "$WORK/.flydsl_capture_cache"
    PREP_OUT="$(cd "$TASK" && FLYDSL_RUNTIME_CACHE_DIR="$WORK/.flydsl_capture_cache" \
        bash "$SCRIPT_DIR/ir_prepare_capture.sh" "$WORK" kerncap "$CAPTURE_DEST" "$T_KERNEL" \
        "${KL[@]}" --dispatch "$T_DISPATCH" --timeout "$T_TIMEOUT" -- "${T_CMD[@]}")" \
        || die "kerncap capture failed"
else
    PREP_OUT="$(bash "$SCRIPT_DIR/ir_prepare_capture.sh" "$WORK" existing "$CAPTURE")" \
        || die "capture binding failed for $CAPTURE"
fi
echo "$PREP_OUT" | tail -n 1 > "$WORK/capture_binding.json"

# Steps 3-5: alignment, rebuild fidelity, harness.
python3 - "$WORK" "${TRITON_CACHE:-}" "$TASK_JSON" "$T_CASE" <<'PY' || die "baseline alignment / rebuild fidelity / harness generation failed"
import json, os, shutil, sys
import capture_provider as C
import geak_asm_harness as h
import geak_ir_harness as H

work, cache, task_json, case = sys.argv[1:5]
task = json.loads(task_json)
binding = json.load(open(os.path.join(work, "capture_binding.json")))
meta_path = os.path.join(work, "meta.json")
capture = json.load(open(meta_path))["capture"]
k0 = os.path.join(capture, "kernel.hsaco")
ref = os.path.join(work, "ref.co")
route = json.load(open(meta_path)).get("lang")
status = (binding.get("specialization_alignment") or {}).get("status")

# Step 3: the frozen oracle must be the captured executable.
if route == "triton":
    if C.code_object_semantic_sha256(ref) == C.code_object_semantic_sha256(k0):
        status = status if status == "realigned" else "aligned"
    elif cache:
        status = C.align_triton_specialization(work, capture, cache)["status"]
else:  # hip / flydsl: capture_provider.align_hip_code_object ran during binding
    if status not in ("aligned", "realigned"):
        status = C.align_hip_code_object(work, capture)["status"]
cap_sha = C.code_object_semantic_sha256(k0)
ref_sha = C.code_object_semantic_sha256(ref)
if ref_sha != cap_sha:
    print("GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch")
    sys.exit(f"ref.co ({task['lang']} lowering, alignment={status or 'none'}) is not the captured "
             f"executable (ref={ref_sha[:16]} capture={cap_sha[:16]}): oracle_capture_mismatch")
meta = json.load(open(meta_path))
meta["specialization_status"] = status
meta["ref_co_semantic_sha256"] = ref_sha
meta["ir_lang"] = task["lang"]
meta["ir_lang_evidence"] = task["lang_evidence"]
meta.setdefault("source_lang", task["lang"])
meta["task_dir"] = task["task_dir"]
meta["task_source"] = task["task_source"]
if case:
    meta["case"] = case
if task.get("env_spec"):
    meta["runtime_env"] = task["env_spec"]
json.dump(meta, open(meta_path, "w"), indent=2, sort_keys=True)

# Step 4: the unedited kernel.ir must rebuild to the captured ISA.
try:
    cand, _route = H.build_candidate(work, meta.get("arch", "gfx942"), meta)
except Exception as exc:  # noqa: BLE001
    sys.exit(f"identity rebuild of the unedited kernel.ir failed: {exc}")
abi = H.abi_mismatch(ref, cand)
if abi:
    print("GEAK_RESULT_INFRA_STATUS=abi_mismatch")
    sys.exit(f"identity rebuild: {abi}")
fidelity = H._rebuild_fidelity_error(work, cand, ref)
if fidelity or not C.hip_isa_equal(cand, ref):
    print("GEAK_RESULT_INFRA_STATUS=rebuild_not_faithful")
    sys.exit(fidelity or "identity rebuild is not ISA-identical to ref.co: rebuild_not_faithful")
meta["rebuild_fidelity"] = "isa_identical"
if meta.get("lang") == "hip" and meta.get("kernel_ir_lines"):
    lo, hi = meta["kernel_ir_lines"]
    lines = open(os.path.join(work, "kernel.ir"), errors="replace").read().splitlines()
    focus = os.path.join(work, "kernel.focus.ll")
    with open(focus, "w") as f:
        f.write(f"; READ-ONLY reference: kernel.ir lines {lo}-{hi} ({meta['kernel']}). "
                "Edit kernel.ir, not this file.\n")
        f.write("\n".join(lines[lo - 1:hi]) + "\n")
    os.chmod(focus, 0o444)
json.dump(meta, open(meta_path, "w"), indent=2, sort_keys=True)

# Step 5: generated-persistent harness.
ok, why = h._persistent_capture_supported(capture)
if not ok:
    sys.exit(f"capture not supported by the generated-persistent harness: {why}")
binary = h._ensure_generated_persistent_harness(capture, work, ref)
print(f"GEAK_IR_KERNEL_NAME={meta['kernel']}")
print(f"GEAK_IR_KERNEL={meta['kernel']}")
print(f"GEAK_IR_LANG={task['lang']}")
print(f"GEAK_IR_SOURCE_LANG={meta.get('source_lang') or task['lang']}")
print(f"GEAK_IR_ROUTE={meta['lang']}")
print(f"GEAK_IR_TIER={meta['ir_tier']}")
print(f"GEAK_IR_ARCH={meta.get('arch')}")
if meta["lang"] == "triton":
    print(f"GEAK_IR_TRITON_OPTIONS={json.dumps(meta.get('triton_options') or {}, sort_keys=True)}")
if meta.get("kernel_ir_lines"):
    print(f"GEAK_IR_KERNEL_IR_LINES={meta['kernel_ir_lines'][0]}-{meta['kernel_ir_lines'][1]}")
print(f"GEAK_IR_SPECIALIZATION_STATUS={status}")
print("GEAK_IR_REBUILD_FIDELITY=isa_identical")
print(f"GEAK_IR_CAPTURE={capture}")
print(f"GEAK_IR_HARNESS={binary}")
PY
echo "ir_preprocess: work dir ready at $WORK (edit kernel.ir; K0 = capture kernel.hsaco)" >&2
echo "GEAK_IR_BASELINE_FROZEN=1"
