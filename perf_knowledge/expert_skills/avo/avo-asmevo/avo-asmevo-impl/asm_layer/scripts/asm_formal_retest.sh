#!/bin/bash
# asm_formal_retest.sh — the ONLY entrypoint for ASM formal evidence (pre-commit,
# final validation, retest). Correctness on the kerncap capture + paired ABBA with
# A/A calibration on the generated-persistent harness; writes
# <work_dir>/realcap_paired_result.json. Agents run with GEAK_FORMAL_RETEST_FORBIDDEN=1;
# the orchestrator (lib/formal_control.mjs) runs this script itself.
#
# Usage: asm_formal_retest.sh <gpu_id[,gpu_id...]> <work_dir> [expected_session_id]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_geak_env.sh
source "$SCRIPT_DIR/_geak_env.sh"

# GPU serialization: GEAK's gpu_lock.sh (flock shared with every GEAK workflow on this
# node) wraps backend/gpu_lock.py (per-GPU UUID/BDF flock in <GEAK>/../.avo_gpu_locks
# shared with the binary lane, KFD preflight/drain, command timeout).
GPU_CANDIDATES="${1:?usage: asm_formal_retest.sh <gpu_id[,gpu_id...]> <work_dir> [expected_session_id]}"
WORK="${2:?usage: asm_formal_retest.sh <gpu_id> <work_dir> [expected_session_id]}"
EXPECTED_FORMAL_SESSION_ID="${3:-}"

if [ "${GEAK_FORMAL_RETEST_FORBIDDEN:-0}" = "1" ]; then
    echo "asm_formal_retest: formal sessions are run by the orchestrator; this agent must not start one" >&2
    exit 64
fi

if [ -n "${KERNEL_ENV_SCRIPT:-}" ]; then
    # shellcheck disable=SC1090
    source "$KERNEL_ENV_SCRIPT"
fi

export GEAK_FORMAL_RETEST_ENTRY=1
FORMAL_SESSION_GUARD="$SCRIPT_DIR/formal_session_guard.sh"
GEAK_FORMAL_SESSION_ID="$(bash "$FORMAL_SESSION_GUARD" "$WORK" "$EXPECTED_FORMAL_SESSION_ID")"
export GEAK_FORMAL_SESSION_ID
export GEAK_BENCHMARK_PROTOCOL=paired-abba
export GEAK_REALCAP_PAIRED_BLOCKS="${GEAK_REALCAP_PAIRED_BLOCKS:-5}"
export GEAK_REALCAP_AA_BLOCKS="${GEAK_REALCAP_AA_BLOCKS:-3}"
export GEAK_REALCAP_BLOCK_HEALTH=1
export GEAK_GPU_PREFLIGHT=1
# Stale KFD queues (pid_visible=False) after abrupt HIP/kerncap exits often need
# more than a minute to drain; keep fail-closed but wait longer before giving up.
export GEAK_GPU_PREFLIGHT_STALE_KFD_WAIT_SECONDS="${GEAK_GPU_PREFLIGHT_STALE_KFD_WAIT_SECONDS:-180}"
export GEAK_GPU_FORMAL_STALE_KFD_WAIT_SECONDS="${GEAK_GPU_FORMAL_STALE_KFD_WAIT_SECONDS:-180}"
# A batch whose fclk/mclk leaves the A/A-calibrated level is re-measured in-session;
# the harness default (0.3 of the blocks, 10s apart) allows a single re-measure on 5 blocks.
export GEAK_REALCAP_MAX_REMEASURE_FRACTION="${GEAK_REALCAP_MAX_REMEASURE_FRACTION:-0.6}"
export GEAK_REALCAP_REMEASURE_COOLDOWN_S="${GEAK_REALCAP_REMEASURE_COOLDOWN_S:-30}"
# A session that is clean except for a few contaminated observations (a transient
# spike the in-session re-measure did not replace) says nothing about the candidate
# when every block favoured it; rerun it on the same GPU after a delay.
CONTAM_RETRIES="${GEAK_FORMAL_CONTAMINATION_RETRIES:-2}"
CONTAM_RETRY_DELAY_S="${GEAK_FORMAL_CONTAMINATION_RETRY_DELAY_S:-60}"
CONTAM_MAX_OBS="${GEAK_FORMAL_CONTAMINATION_MAX_OBS:-2}"

if [ -z "${GEAK_REALCAP_SESSION_TIMEOUT:-}" ]; then
    PRECONDITION_CALLS=1
    case "${GEAK_HIP_ABI_PRECONDITION:-1}" in 0|false|no) PRECONDITION_CALLS=0;; esac
    EXPECTED_CALL_SECONDS="${GEAK_REALCAP_EXPECTED_CALL_SECONDS:-30}"
    HEALTH_BOUNDARY_SECONDS="${GEAK_REALCAP_EXPECTED_HEALTH_BOUNDARY_SECONDS:-2}"
    CORRECTNESS_CALLS=2
    REPLAY_CALLS=$((CORRECTNESS_CALLS + PRECONDITION_CALLS + GEAK_REALCAP_AA_BLOCKS + 2 * GEAK_REALCAP_PAIRED_BLOCKS))
    HEALTH_BOUNDARIES=$((2 * (GEAK_REALCAP_AA_BLOCKS + GEAK_REALCAP_PAIRED_BLOCKS)))
    COMPUTED_TIMEOUT=$((300 + REPLAY_CALLS * EXPECTED_CALL_SECONDS + HEALTH_BOUNDARIES * HEALTH_BOUNDARY_SECONDS))
    [ "$COMPUTED_TIMEOUT" -lt 1800 ] && COMPUTED_TIMEOUT=1800
    export GEAK_REALCAP_SESSION_TIMEOUT="$COMPUTED_TIMEOUT"
fi
export GEAK_GPU_LOCK_CMD_TIMEOUT="${GEAK_GPU_LOCK_CMD_TIMEOUT:-$((GEAK_REALCAP_SESSION_TIMEOUT + 300))}"
export GEAK_GPU_LOCK_WAIT="${GEAK_GPU_LOCK_WAIT:-$((GEAK_REALCAP_SESSION_TIMEOUT + 300))}"

# A report left by an earlier attempt or session must never be read as this
# attempt's outcome (e.g. a stale replay_address_conflict would stop failover).
report_stamp() {
    python3 -c 'import os, sys
try:
    st = os.stat(sys.argv[1])
except OSError:
    print("missing")
else:
    print(f"{st.st_ino}:{st.st_size}:{st.st_mtime_ns}")' "$1"
}

IFS=',' read -r -a GPU_LIST <<< "${GEAK_FORMAL_GPU_CANDIDATES:-$GPU_CANDIDATES}"
LAST_RC=70
FAILURES=()
for GPU_ID in "${GPU_LIST[@]}"; do
    GPU_ID="${GPU_ID//[[:space:]]/}"
    [ -n "$GPU_ID" ] || continue
    echo "formal retest: trying physical GPU $GPU_ID" >&2
    CONTAM_ATTEMPT=0
    while :; do
        REPORT="$WORK/realcap_paired_result.json"
        REPORT_BEFORE="$(report_stamp "$REPORT")"
        set +e
        bash "$GEAK_GPU_LOCK" "$GPU_ID" \
            python3 "$BACKEND/gpu_lock.py" \
            --device "$GPU_ID" --timeout "${GEAK_GPU_LOCK_WAIT}" \
            --cmd-timeout "${GEAK_GPU_LOCK_CMD_TIMEOUT}" -- \
            bash "$SCRIPT_DIR/asm_verify.sh" "$WORK" --formal
        RC=$?
        set -e
        LAST_RC=$RC
        REPORT_ARG="$REPORT"
        [ "$(report_stamp "$REPORT")" = "$REPORT_BEFORE" ] && REPORT_ARG=""
        REPORT_FIELDS="$(python3 - "$REPORT_ARG" <<'PY'
import json
import sys
try:
    report = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    report = {}
if not isinstance(report, dict):
    report = {}
health = report.get("health") if isinstance(report.get("health"), dict) else {}
stats = report.get("statistics") if isinstance(report.get("statistics"), dict) else {}
status = str(report.get("status", "")).lower() or "-"
failure_class = str(health.get("failure_class", "")).lower() or "-"
cause = str(stats.get("unstable_cause") or "").lower() or "-"
try:
    contaminated = int(stats.get("contaminated_observations") or 0)
except (TypeError, ValueError):
    contaminated = -1
try:
    all_positive = int(float(stats.get("positive_block_fraction")) >= 1.0)
except (TypeError, ValueError):
    all_positive = 0
reason = " ".join(str(report.get("reason") or health.get("reason") or "").split())
print(status, failure_class, cause, contaminated, all_positive, reason[:200] or "-")
PY
    )"
        read -r STATUS FAILURE_CLASS UNSTABLE_CAUSE CONTAMINATED_OBS ALL_POSITIVE REASON <<< "$REPORT_FIELDS"
        [ "$STATUS" = "-" ] && STATUS=""
        [ "$FAILURE_CLASS" = "-" ] && FAILURE_CLASS=""
        [ "$REASON" = "-" ] && REASON=""
        # Keep this decision in bash (not via importing gpu_lock): contract tests stub
        # gpu_lock.py as a thin process wrapper without the Python helper.
        if [ "$RC" -eq 0 ] && [ "$STATUS" = "unstable" ] \
            && [ "$UNSTABLE_CAUSE" = "contaminated_samples" ] \
            && [ "$ALL_POSITIVE" = "1" ] \
            && [ "$CONTAMINATED_OBS" -ge 1 ] && [ "$CONTAMINATED_OBS" -le "$CONTAM_MAX_OBS" ] \
            && [ "$CONTAM_ATTEMPT" -lt "$CONTAM_RETRIES" ]; then
            CONTAM_ATTEMPT=$((CONTAM_ATTEMPT + 1))
            echo "formal retest: gpu=$GPU_ID unstable (contaminated_samples, $CONTAMINATED_OBS observation(s), all blocks positive); delayed retry $CONTAM_ATTEMPT/$CONTAM_RETRIES in ${CONTAM_RETRY_DELAY_S}s" >&2
            sleep "$CONTAM_RETRY_DELAY_S"
            continue
        fi
        break
    done
    FAILOVER=1
    if [ "$RC" -eq 0 ]; then
        case "$STATUS" in
            accepted|no_significant_gain|unstable) FAILOVER=0 ;;
        esac
    fi
    if [ "$FAILOVER" -eq 0 ]; then
        exit 0
    fi
    if [ "$FAILURE_CLASS" = "replay_address_conflict" ]; then
        # The captured VA conflict is host/process-side; every GPU repeats it.
        echo "formal retest: gpu=$GPU_ID replay_address_conflict (rc=$RC); not failing over" >&2
        [ "$RC" -ne 0 ] || RC=70
        exit "$RC"
    fi
    if [ "$FAILURE_CLASS" = "workspace_contract" ]; then
        # The workspace itself is invalid (unbound capture, wrong oracle); every GPU repeats it.
        echo "formal retest: gpu=$GPU_ID invalid workspace (rc=$RC)${REASON:+: $REASON}; not failing over" >&2
        [ "$RC" -ne 0 ] || RC=70
        exit "$RC"
    fi
    if [ "$STATUS" = "infrastructure_unhealthy" ]; then
        echo "formal retest: gpu=$GPU_ID infrastructure_unhealthy (rc=$RC)${REASON:+: $REASON}; trying next candidate" >&2
    else
        echo "formal retest: gpu=$GPU_ID failed rc=$RC status=${STATUS:-missing}${REASON:+: $REASON}; trying next candidate" >&2
    fi
    FAILURES+=("gpu=$GPU_ID rc=$RC status=${STATUS:-missing}${REASON:+ reason=$REASON}")
done

(IFS='|'; printf 'formal retest: all candidate GPUs failed: %s\n' "${FAILURES[*]}" >&2)
[ "$LAST_RC" -ne 0 ] || LAST_RC=70
exit "$LAST_RC"
