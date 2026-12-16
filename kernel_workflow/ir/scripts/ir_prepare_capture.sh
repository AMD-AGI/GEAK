#!/bin/bash
# ir_prepare_capture.sh — validate/adopt an existing kerncap capture, or create one with kerncap,
# and bind it (identity + quality) to an IR work dir's meta.json.
#
# Usage:
#   ir_prepare_capture.sh WORK existing CAPTURE [DESTINATION]
#   ir_prepare_capture.sh WORK kerncap DESTINATION KERNEL [options] -- COMMAND...
#
# kerncap mode runs the workload under an isolated TRITON_CACHE_DIR and re-aligns an unedited
# Triton workspace onto the captured specialization. kerncap comes from perf_knowledge/expert_skills/kerncap's private venv.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IR_BACKEND="$(cd "$SCRIPT_DIR/../backend" && pwd)"
GEAK_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
KERNCAP_VENV="${KERNCAP_VENV:-$GEAK_ROOT/perf_knowledge/expert_skills/kerncap/.venv}"
[ -x "$KERNCAP_VENV/bin/python3" ] || {
    echo "ir_prepare_capture: kerncap venv missing; run perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh" >&2
    exit 2
}
export PATH="$KERNCAP_VENV/bin:${ROCM_PATH:-/opt/rocm}/bin:$PATH"
export PYTHONPATH="$IR_BACKEND:${PYTHONPATH:-}"

WORK="${1:?usage: ir_prepare_capture.sh WORK existing|kerncap ...}"
MODE="${2:?missing capture mode (existing|kerncap)}"
shift 2

case "$MODE" in
  existing)
    CAPTURE="${1:?existing mode requires CAPTURE}"
    shift
    ARGS=(--work "$WORK" --mode existing --capture "$CAPTURE")
    if [ "$#" -gt 0 ]; then
      ARGS+=(--destination "$1")
      shift
    fi
    [ "$#" -eq 0 ] || {
      echo "ir_prepare_capture: unexpected existing-mode arguments" >&2
      exit 2
    }
    ;;
  kerncap)
    DESTINATION="${1:?kerncap mode requires DESTINATION}"
    KERNEL="${2:?kerncap mode requires KERNEL}"
    shift 2
    ARGS=(--work "$WORK" --mode kerncap --destination "$DESTINATION"
          --kernel "$KERNEL")
    ;;
  *)
    echo "ir_prepare_capture: mode must be existing|kerncap" >&2
    exit 2
    ;;
esac

python3 "$IR_BACKEND/capture_provider.py" "${ARGS[@]}" "$@"
