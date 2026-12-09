#!/bin/bash
# asm_profile.sh — static (no GPU, no profiler) ISA profile of <work_dir>/kernel.s.
#
# Usage: bash asm_profile.sh <work_dir> [-o out.json]
#
# AsmEvo v1 ships static ISA hints only (MIGRATION_DESIGN.md §1: no linex / metrix /
# rocprofv3). Prints instruction-class counts, innermost hot-loop composition (waitcnt
# density, MFMA spacing), the gfx942 resource/occupancy model, a coarse bottleneck
# family and hot-window anchors (GEAK_PROFILE_WINDOW_BEGIN/END). Never uses a GPU.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_geak_env.sh
source "$SCRIPT_DIR/_geak_env.sh"
export PYTHONPATH="$BACKEND:${PYTHONPATH:-}"
WORK="${1:?usage: asm_profile.sh <work_dir> [-o out.json]}"
shift
exec python3 "$BACKEND/asm_static_profile.py" "$WORK" "$@"
