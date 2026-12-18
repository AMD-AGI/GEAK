#!/bin/bash
# asm_screening_evaluate.sh — screening (non-formal) ASM evaluate with multi-GPU
# failover on infra failure. Screening evidence never enters the lineage by itself.
#
# Usage: asm_screening_evaluate.sh <gpu_id[,gpu_id...]> <work_dir> [--correctness|--full-benchmark ...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_geak_env.sh
source "$SCRIPT_DIR/_geak_env.sh"

# GPU serialization: GEAK's gpu_lock.sh (flock shared with every GEAK workflow on this
# node) wraps backend/gpu_lock.py (per-GPU UUID/BDF flock in <GEAK>/../.avo_gpu_locks
# shared with the binary lane, KFD preflight/drain, command timeout).
GPU_CANDIDATES="${1:?usage: asm_screening_evaluate.sh <gpu_id[,gpu_id...]> <work_dir> [--mode...]}"
WORK="${2:?usage: asm_screening_evaluate.sh <gpu_id[,gpu_id...]> <work_dir> [--mode...]}"
shift 2
MODE_ARGS=("$@")
if [ "${#MODE_ARGS[@]}" -eq 0 ]; then
    MODE_ARGS=(--correctness)
fi

if [ -n "${KERNEL_ENV_SCRIPT:-}" ]; then
    # shellcheck disable=SC1090
    source "$KERNEL_ENV_SCRIPT"
fi

export GEAK_GPU_PREFLIGHT="${GEAK_GPU_PREFLIGHT:-1}"
export GEAK_GPU_PREFLIGHT_STALE_KFD_WAIT_SECONDS="${GEAK_GPU_PREFLIGHT_STALE_KFD_WAIT_SECONDS:-180}"
export GEAK_GPU_LOCK_CMD_TIMEOUT="${GEAK_GPU_LOCK_CMD_TIMEOUT:-3600}"
export GEAK_GPU_LOCK_WAIT="${GEAK_GPU_LOCK_WAIT:-3600}"

IFS=',' read -r -a GPU_LIST <<< "${GEAK_SCREENING_GPU_CANDIDATES:-$GPU_CANDIDATES}"
LAST_RC=70
FAILURES=()
RESULT_JSON="$WORK/realcap_paired_result.json"
STATUS_JSON="$WORK/verify_result.json"
STATUS_FILES=("$RESULT_JSON" "$STATUS_JSON" "$WORK/result.json")
# Only a status file this attempt rewrote describes this attempt: a
# benchmark report left by an earlier mode or GPU must not decide failover.
file_stamp() {
    python3 -c 'import os, sys
try:
    st = os.stat(sys.argv[1])
except OSError:
    print("missing")
else:
    print(f"{st.st_ino}:{st.st_size}:{st.st_mtime_ns}")' "$1"
}
for GPU_ID in "${GPU_LIST[@]}"; do
    GPU_ID="${GPU_ID//[[:space:]]/}"
    [ -n "$GPU_ID" ] || continue
    echo "ASM screening evaluate: trying physical GPU $GPU_ID" >&2
    STAMPS_BEFORE=()
    for candidate in "${STATUS_FILES[@]}"; do
        STAMPS_BEFORE+=("$(file_stamp "$candidate")")
    done
    set +e
    bash "$GEAK_GPU_LOCK" "$GPU_ID" \
        python3 "$BACKEND/gpu_lock.py" \
        --device "$GPU_ID" --timeout "${GEAK_GPU_LOCK_WAIT}" \
        --cmd-timeout "${GEAK_GPU_LOCK_CMD_TIMEOUT}" -- \
        bash "$SCRIPT_DIR/asm_verify.sh" "$WORK" "${MODE_ARGS[@]}"
    RC=$?
    set -e
    LAST_RC=$RC
    STATUS=""
    for i in "${!STATUS_FILES[@]}"; do
        candidate="${STATUS_FILES[$i]}"
        if [ -f "$candidate" ] \
                && [ "$(file_stamp "$candidate")" != "${STAMPS_BEFORE[$i]}" ]; then
            STATUS="$(python3 - "$candidate" <<'PY'
import json
import sys
try:
    payload = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    print("")
else:
    print(str(
        payload.get("status")
        or payload.get("validation_status")
        or ""
    ).lower())
PY
)"
            break
        fi
    done
    FAILOVER=1
    if [ "$RC" -eq 0 ]; then
        case "$STATUS" in
            ""|accepted|passed|no_significant_gain|unstable|ok|success) FAILOVER=0 ;;
        esac
        if [ -z "$STATUS" ]; then
            FAILOVER=0
        fi
    fi
    if [ "$FAILOVER" -eq 0 ]; then
        exit 0
    fi
    if [ "$STATUS" = "infrastructure_unhealthy" ]; then
        echo "ASM screening evaluate: gpu=$GPU_ID infrastructure_unhealthy (rc=$RC); trying next candidate" >&2
    else
        echo "ASM screening evaluate: gpu=$GPU_ID failed rc=$RC status=${STATUS:-missing}; trying next candidate" >&2
    fi
    FAILURES+=("gpu=$GPU_ID rc=$RC status=${STATUS:-missing}")
done

printf 'ASM screening evaluate: all candidate GPUs failed: %s\n' \
    "${FAILURES[*]}" >&2
[ "$LAST_RC" -ne 0 ] || LAST_RC=70
exit "$LAST_RC"
