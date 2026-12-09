#!/bin/bash
# asm_finalize.sh — emit the OPTIMIZED OUTPUT PAIR from an optimized work dir:
#   <out_dir>/<name>.s    the optimized assembly (full source; window spliced in)
#   <out_dir>/<name>.co   the corresponding rebuilt code object (patch/rebuild route)
# and bind the .co to the accepted formal artifact (sha256) of the validation workspace.
#
# Usage: bash asm_finalize.sh <work_dir> <out_dir> [name]
#   name defaults to the kernel symbol from meta.json (else "optimized").
# Needs: llvm-mc + ld.lld. No GPU: identity is checked against realcap_paired_result.json.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_geak_env.sh
source "$SCRIPT_DIR/_geak_env.sh"
[ -x "$KERNCAP_VENV/bin/python3" ] && export PATH="$KERNCAP_VENV/bin:$PATH"
export PATH="${ROCM_PATH:-/opt/rocm}/bin:${ROCM_PATH:-/opt/rocm}/llvm/bin:$PATH"
export PYTHONPATH="$BACKEND:${PYTHONPATH:-}"
export GEAK_ASM_SRC="$BACKEND"

WORK="${1:?usage: asm_finalize.sh <work_dir> <out_dir> [name]}"
OUT="${2:?missing <out_dir>}"
NAME="${3:-}"

python3 - "$WORK" "$OUT" "$NAME" <<'PY'
import hashlib, json, os, shutil, sys, tempfile
import geak_asm_harness as H

work, out, name = sys.argv[1], sys.argv[2], sys.argv[3]
meta = json.load(open(os.path.join(work, "meta.json")))
arch = meta.get("arch", "gfx942")
name = name or meta.get("kernel") or "optimized"
os.makedirs(out, exist_ok=True)

# 1) full optimized .s (resolves windowed mode by splicing window.s into kernel.s)
scratch = tempfile.mkdtemp(prefix="asm_finalize_")
src = H._resolve_source(work, meta, scratch)
out_s = os.path.join(out, name + ".s")
shutil.copyfile(src, out_s)

# 2) corresponding optimized .co (ABI-preserving patch; auto-rebuild if .text grew)
cand, route = H.build_candidate(work, arch, meta)
out_co = os.path.join(out, name + ".co")
shutil.copyfile(cand, out_co)

print(f"asm_finalize: wrote {out_s}")
print(f"asm_finalize: wrote {out_co}  (route={route})")

# 3) Bind the emitted object to the artifact accepted by final paired validation.
# Rebuilding is permitted only when it is byte-identical to that accepted object.
formal_report = os.path.join(work, "realcap_paired_result.json")
if os.path.isfile(formal_report):
    report = json.load(open(formal_report))
    expected = str(report.get("artifact", {}).get("candidate_sha256", ""))
    actual = hashlib.sha256(open(out_co, "rb").read()).hexdigest()
    status = str(report.get("status", "")).lower()
    correctness = str(report.get("correctness", {}).get("status", "")).lower()
    if len(expected) != 64 or actual != expected or status != "accepted" or correctness != "pass":
        print("asm_finalize: formal artifact identity mismatch", file=sys.stderr)
        sys.exit(1)
    speedup = report.get("statistics", {}).get("speedup_estimate")
    print(f"asm_finalize: formal_artifact_sha256={actual}")
    print(f"asm_finalize: correctness=OK GEAK_RESULT_SPEEDUP={speedup}")
    sys.exit(0)

# AsmEvo is capture-only: without the accepted formal report there is no oracle
# evidence for this object, and the synthetic diffverify oracle is not allowed.
print("asm_finalize: no accepted realcap_paired_result.json in the work dir; "
      "AsmEvo finalizes only formally accepted candidates", file=sys.stderr)
sys.exit(1)
PY
