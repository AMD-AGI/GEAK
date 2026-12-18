#!/bin/bash
# _geak_env.sh — sourced by every asm_layer script. Resolves:
#   ASM_LAYER_DIR  this asm_layer/ directory
#   BACKEND        asm_layer/backend (co2s, regen, realcap, geak_asm_harness.py, ...)
#   GEAK_ROOT      the GEAK checkout holding perf_knowledge/expert_skills/kerncap (the ONE kerncap shared with
#                  the kernel_workflow binary/asm lane; never a copy under asm_layer)
#   KERNCAP_DIR    $GEAK_ROOT/perf_knowledge/expert_skills/kerncap
#   KERNCAP_VENV   $KERNCAP_DIR/.venv unless the caller set it
#   GEAK_GPU_LOCK  GEAK's gpu_lock.sh (via avo-asmevo-impl/kernel_base/scripts)
_ASM_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASM_LAYER_DIR="$(cd "$_ASM_SCRIPTS_DIR/.." && pwd)"
BACKEND="$ASM_LAYER_DIR/backend"
if [ -z "${GEAK_ROOT:-}" ]; then
    _d="$ASM_LAYER_DIR"
    while [ "$_d" != "/" ]; do
        if [ -f "$_d/perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh" ] && [ -d "$_d/perf_knowledge" ]; then
            GEAK_ROOT="$_d"; break
        fi
        _d="$(dirname "$_d")"
    done
fi
if [ -z "${GEAK_ROOT:-}" ] || [ ! -f "$GEAK_ROOT/perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh" ]; then
    echo "asm_layer: cannot locate <GEAK>/perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh above $ASM_LAYER_DIR" >&2
    return 3 2>/dev/null || exit 3
fi
GEAK_ROOT="$(cd "$GEAK_ROOT" && pwd)"
export GEAK_ROOT
KERNCAP_DIR="$GEAK_ROOT/perf_knowledge/expert_skills/kerncap"
KERNCAP_VENV="${KERNCAP_VENV:-$KERNCAP_DIR/.venv}"
GEAK_GPU_LOCK="${GEAK_GPU_LOCK:-$ASM_LAYER_DIR/../kernel_base/scripts/gpu_lock.sh}"
[ -f "$GEAK_GPU_LOCK" ] || GEAK_GPU_LOCK="$GEAK_ROOT/kernel_workflow/scripts/gpu_lock.sh"
export ASM_LAYER_DIR BACKEND KERNCAP_DIR KERNCAP_VENV GEAK_GPU_LOCK
