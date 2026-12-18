#!/bin/bash
# asm_build.sh — assemble the edited kernel.s (or spliced window.s) into a
# candidate .co, using the ABI-preserving patch route (auto-fallback to rebuild
# when .text grows). Convenience/debug command; asm_verify.sh also builds.
#
# Usage: bash asm_build.sh <work_dir>
# Needs: llvm-mc + ld.lld on PATH (ROCm container).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_geak_env.sh
source "$SCRIPT_DIR/_geak_env.sh"
[ -x "$KERNCAP_VENV/bin/python3" ] && export PATH="$KERNCAP_VENV/bin:$PATH"
export PATH="${ROCM_PATH:-/opt/rocm}/bin:${ROCM_PATH:-/opt/rocm}/llvm/bin:$PATH"
export PYTHONPATH="$BACKEND:${PYTHONPATH:-}"
export GEAK_ASM_SRC="$BACKEND"

WORK="${1:?usage: asm_build.sh <work_dir>}"

python3 - "$WORK" <<'PY'
import json, os, sys
import geak_asm_harness as H
work = sys.argv[1]
meta = json.load(open(os.path.join(work, "meta.json")))
cand, route = H.build_candidate(work, meta.get("arch", "gfx942"), meta)
print(f"asm_build: candidate={cand} route={route}")
PY
