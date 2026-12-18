#!/bin/bash
# asm_preprocess.sh — Setup steps 0-3 for target_language asm|binary (fail closed).
#
# Usage:
#   bash asm_preprocess.sh <K0.co|K0.hsaco|kernel.s> <work_dir> [--capture <dir>] [extra args...]
#
#   Step 0  <GEAK>/perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh must print KERNCAP_READY=1
#           (the one kerncap shared with the kernel_workflow binary/asm lane)
#   Step 1  binary: recover kernel.s from K0 (symbolic CFG, S0 byte-exact round-trip gate)
#           asm:    assemble kernel.s; it must round-trip to the captured kernel.hsaco
#   Step 2  capture complete (kerncap); ref.co := capture/kernel.hsaco, byte-identical to K0
#   Step 3  materialize the generated-persistent harness (cmake build, no GPU launch)
#
# The capture comes from --capture, else $GEAK_CAPTURE_DIR, else <dir of input>/capture.
# There is no synthetic-input fallback. The kernel symbol defaults to the first line of a
# sibling <name>.kernels.txt. Remaining args go to backend/geak_asm_preprocess.py.
#
# Produces in <work_dir>: ref.co (K0, never edited), kernel.s (edit this), meta.json
# (incl. capture + asm_rebuild_capable), generated_persistent_harness/.
# Last stdout lines: GEAK_ASM_* key=value records, then GEAK_ASM_BASELINE_FROZEN=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_geak_env.sh
source "$SCRIPT_DIR/_geak_env.sh"
ENSURE="$KERNCAP_DIR/ensure_kerncap.sh"

die() { echo "asm_preprocess: $*" >&2; echo "GEAK_ASM_BASELINE_FROZEN=0"; exit 1; }

INPUT="${1:?usage: asm_preprocess.sh <co_or_s> <work_dir> [--capture dir] [args...]}"
WORK="${2:?missing <work_dir>}"
shift 2
CAPTURE="${GEAK_CAPTURE_DIR:-}"
KERNEL_ARG=()
EXTRA=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --capture) CAPTURE="${2:?--capture needs a dir}"; shift 2 ;;
        -k|--kernel) KERNEL_ARG=(-k "${2:?-k needs a symbol}"); shift 2 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done
[ -f "$INPUT" ] || die "input not found: $INPUT"
INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
[ -n "$CAPTURE" ] || CAPTURE="$(dirname "$INPUT")/capture"

# Step 0: kerncap hard gate.
ENSURE_ARGS=()
[ "${ASMEVO_KERNCAP_INSTALL:-0}" = "1" ] || ENSURE_ARGS=(--check-only)
ENSURE_OUT="$(bash "$ENSURE" "${ENSURE_ARGS[@]}" 2>&1)" || true
echo "$ENSURE_OUT" | tail -n 3 >&2
echo "$ENSURE_OUT" | grep -qx "KERNCAP_READY=1" || die "KERNCAP_READY!=1; aborting Setup"
KERNCAP_PY="$(echo "$ENSURE_OUT" | sed -n 's/^KERNCAP_PYTHON=//p' | tail -n 1)"
export PATH="$(dirname "$KERNCAP_PY"):${ROCM_PATH:-/opt/rocm}/bin:${ROCM_PATH:-/opt/rocm}/llvm/bin:$PATH"
export PYTHONPATH="$BACKEND:${PYTHONPATH:-}"
export GEAK_ASM_SRC="$BACKEND"
export GEAK_GENERATED_HARNESS_CAPTURE_MODE="${GEAK_GENERATED_HARNESS_CAPTURE_MODE:-symlink}"

# Step 2a: capture must exist and be complete (checked before any work).
[ -d "$CAPTURE" ] || die "no kerncap capture at '$CAPTURE' (capture once with 'kerncap extract'); synthetic inputs are not allowed"
CAPTURE="$(cd "$CAPTURE" && pwd -P)"
for f in capture_complete dispatch.json kernarg.bin kernel.hsaco memory_regions.json memory; do
    [ -e "$CAPTURE/$f" ] || die "capture incomplete: missing $CAPTURE/$f"
done

if [ "${#KERNEL_ARG[@]}" -eq 0 ]; then
    for kt in "$(dirname "$INPUT")"/*.kernels.txt; do
        [ -f "$kt" ] || continue
        sym="$(grep -m1 -v '^\s*\(#\|$\)' "$kt" | tr -d '[:space:]')" || true
        [ -n "$sym" ] && KERNEL_ARG=(-k "$sym")
        break
    done
fi

# Step 1: recover / assemble.
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
python3 "$BACKEND/geak_asm_preprocess.py" "$INPUT" -o "$WORK" --branch-policy auto \
    --fallback-policy byte_stable "${KERNEL_ARG[@]}" "${EXTRA[@]}" >&2 \
    || die "preprocess failed (recover/assemble/round-trip gate)"

# Step 2b + 3: bind K0 to the capture, then build the harness project.
python3 - "$INPUT" "$WORK" "$CAPTURE" <<'PY' || die "capture binding / harness generation failed"
import json, os, shutil, sys
import co2s.roundtrip as roundtrip
import geak_asm_harness as h

inp, work, capture = sys.argv[1:4]
k0 = os.path.join(capture, "kernel.hsaco")
ref = os.path.join(work, "ref.co")
meta_path = os.path.join(work, "meta.json")
meta = json.load(open(meta_path))
with open(inp, "rb") as f:
    is_elf = f.read(4) == b"\x7fELF"
if is_elf:
    if open(inp, "rb").read() != open(k0, "rb").read():
        sys.exit(f"K0 {inp} is not byte-identical to {k0}; capture is for another binary")
else:
    rep = roundtrip.verify(k0, os.path.join(work, "kernel.s"), meta.get("arch", "gfx942"))
    if not rep.ok:
        sys.exit(f"kernel.s does not reassemble to the captured K0 ({k0}): {rep}")
# The captured module is the oracle and the patch-route base in both modes.
shutil.copyfile(k0, ref)
bs = meta.get("branch_safety", {})
rebuild_capable = (bs.get("mode") in ("symbolic_cfg", "no_numeric_branches")
                   and meta.get("route") != "patch")
meta["capture"] = capture
meta["input"] = inp
meta["input_kind"] = "binary" if is_elf else "asm"
meta["asm_rebuild_capable"] = bool(rebuild_capable)
json.dump(meta, open(meta_path, "w"), indent=2)
ok, why = h._persistent_capture_supported(capture)
if not ok:
    sys.exit(f"capture not supported by the generated-persistent harness: {why}")
binary = h._ensure_generated_persistent_harness(capture, work, ref)
print(f"GEAK_ASM_KERNEL_NAME={meta['kernel']}")
print(f"GEAK_ASM_ARCH={meta.get('arch')}")
print(f"GEAK_ASM_BRANCH_MODE={bs.get('mode')}")
print(f"GEAK_ASM_REBUILD_CAPABLE={1 if rebuild_capable else 0}")
print(f"GEAK_ASM_CAPTURE={capture}")
print(f"GEAK_ASM_HARNESS={binary}")
PY
echo "asm_preprocess: work dir ready at $WORK (edit kernel.s; ref.co is K0)" >&2
echo "GEAK_ASM_BASELINE_FROZEN=1"
