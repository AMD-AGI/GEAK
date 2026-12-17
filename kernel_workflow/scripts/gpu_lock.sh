#!/bin/bash
# GPU lock + per-workspace build isolation wrapper.
# Usage:  cd <workspace> && bash gpu_lock.sh <gpu_id> <command...>
#
# Run EVERY kernel command (compile / correctness / benchmark / profile) through this wrapper,
# invoked from inside the workspace directory. It does three generic things — none kernel-specific:
#
#  1. flock per GPU id  -> multiple engineers can share GPUs safely (exclusive during the command).
#  2. TORCH_EXTENSIONS_DIR = <workspace>/.torch_ext  -> isolates the torch cpp_extension build cache
#     PER WORKSPACE. Without this, torch.utils.cpp_extension.load(name=...) compiles every engineer's
#     DIFFERENT source into ONE global cache (~/.cache/torch_extensions/...), which both serializes
#     all parallel compiles on a single global lock AND lets one engineer benchmark another's .so.
#     Deriving it from $PWD makes each isolated workspace get its own cache. (Honors a caller-set
#     TORCH_EXTENSIONS_DIR if already exported.)
#  3. PYTORCH_ROCM_ARCH = the local GPU's gfx arch only -> avoids compiling for ~9 architectures
#     (huge compile speedup). Runtime perf and correctness are unaffected (the kernel runs on the
#     local arch either way). Honors a caller-set PYTORCH_ROCM_ARCH if already exported.

set -euo pipefail

# The usage line deliberately shows NO concrete ids. It used to read "e.g. 0,1,2,3", and that
# example was copied verbatim into real commands by agents improvising one-off checks -- the
# literal string "0,1,2,3" turned up in 15 invocations from runs that had been allocated neither
# GPU 2 nor 3. An example in a usage line gets read as a default; here the value is never
# defaultable, so it names no ids.
GPU_SPEC="${1:?Usage: gpu_lock.sh <gpu_id|pool|group:<ids>|pool:<n>:<ids>> <command...>   (ids = comma list of the GPUs THIS run was allocated)}"
shift
# Multinode: the pin GEAK_MN_STATE names (mn.py active-pin), its shared card leases and the run
# directory's copy of these tools. On a node (GEAK_MN_HOP) there is no mn.py: the driver's copy
# forwarded the command here and handed over the lease directory.
_MN_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../e2e_workflow/scripts/multi_node/mn.py"
_MN_PIN="" _MN_LEASE_DIR="" _MN_TOOLS=""
if [ -n "${GEAK_MN_HOP:-}" ]; then
    _MN_LEASE_DIR="${GEAK_MN_LEASE_DIR:-}"
elif [ -f "$_MN_PY" ] && [ -n "${GEAK_MN_STATE:-}" ]; then
    IFS=$'\t' read -r _MN_PIN _MN_LEASE_DIR _MN_TOOLS < <(python3 "$_MN_PY" active-pin --lease-dir 2>/dev/null) || true
fi
# The driver of a multinode run sees no GPU: every command runs on a pinned node, "<engine>:<spec>"
# (e.g. decode:3, decode:group:0,1) on that engine's machine and a bare spec on the master.
# Forwarded before anything runs here, to the run directory's copy with the bare spec: the sources
# are checked once, there.
# group: and pool: start a multi-GPU spec, never an engine.
if [ -n "$_MN_PIN" ]; then
    if [ -z "$_MN_TOOLS" ]; then
        echo "ERROR: gpu_lock.sh: the multinode pin $_MN_PIN has no tools_dir; re-run mn.py check with a work_dir." >&2
        exit 2
    fi
    case "$GPU_SPEC" in
        group:*|pool:*) _MN_TARGET=master ;;
        *:*) _MN_TARGET="${GPU_SPEC%%:*}" GPU_SPEC="${GPU_SPEC#*:}" ;;
        *)   _MN_TARGET=master ;;
    esac
    exec env GEAK_MN_STATE="$_MN_PIN" GEAK_MN_LEASE_DIR="$_MN_LEASE_DIR" python3 "$_MN_PY" exec --env \
        --target "$_MN_TARGET" -- bash "$_MN_TOOLS/gpu_lock.sh" "$GPU_SPEC" "$@"
fi
case "$GPU_SPEC" in
    group:*|pool:*) ;;
    *:*)
        echo "ERROR: gpu_lock.sh: '$GPU_SPEC' names an engine, but GEAK_MN_STATE names no multinode pin." >&2
        exit 2
        ;;
esac

# Multi-GPU forms (see "Multi-GPU leases" below): group:<ids> holds exactly those GPUs,
# pool:<n>:<ids> holds any n of them. _SPEC_IDS is the plain id list either way.
case "$GPU_SPEC" in
    group:*) _SPEC_IDS="${GPU_SPEC#group:}"; [ "${1:-}" = "--" ] && shift ;;
    pool:*:*) _SPEC_IDS="${GPU_SPEC#pool:*:}"; [ "${1:-}" = "--" ] && shift ;;
    *) _SPEC_IDS="$GPU_SPEC" ;;
esac

# A command already running under a multi-GPU lease must not request another: its GPUs are
# held by the outer lease, so a nested request would wait on itself or escape the lease.
if [ "${GEAK_GPU_LEASE_ACTIVE:-0}" = "1" ]; then
    echo "ERROR: nested gpu_lock.sh call inside a GPU lease (GPUs ${GEAK_GPU_LEASE_IDS:-?}); run the command directly" >&2
    exit 2
fi

# A lane that gave up on an agent cannot cancel it; it writes .geak_stop into its EVAL_DIR instead
# (stop_lane_work.py --block). The abandoned agent must not take a GPU again, or the next lane queues
# behind work whose result nobody will read.
_stop_dir="$PWD"
while :; do
    if [ -e "$_stop_dir/.geak_stop" ]; then
        echo "GEAK_LANE_STOPPED: $_stop_dir was stopped by its kernel lane ($(head -c 200 "$_stop_dir/.geak_stop" 2>/dev/null))." >&2
        echo "       The lane no longer waits for this work. Run nothing more and return now." >&2
        exit 87
    fi
    [ "$_stop_dir" = "/" ] && break
    _stop_dir="$(dirname "$_stop_dir")"
done

# Source provenance is checked before executing any command and again on exit:
# generated builders can recreate a stale overlay during the command itself.
# Exit 86 invalidates all output from that invocation, even if it printed PASS.
SOURCE_GUARD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/workspace_sources.py"
SOURCE_WORKSPACE="$PWD"
python3 "$SOURCE_GUARD" check --workspace "$SOURCE_WORKSPACE"
_source_audit_size=$(stat -c %s "$SOURCE_WORKSPACE/.geak/invalid_measurements.jsonl" 2>/dev/null || echo 0)
_check_sources_on_exit() {
    local command_status=$?
    trap - EXIT
    python3 "$SOURCE_GUARD" check --workspace "$SOURCE_WORKSPACE" || exit 86
    # A builder may catch a check-input failure and continue, or repair the link
    # later in the same command. Neither makes that invocation's output valid.
    local audit_size
    audit_size=$(stat -c %s "$SOURCE_WORKSPACE/.geak/invalid_measurements.jsonl" 2>/dev/null || echo 0)
    if [ "$audit_size" != "$_source_audit_size" ]; then
        echo "GEAK_SOURCE_INVALID: source validation failed during this command; discard all measurement output." >&2
        exit 86
    fi
    exit "$command_status"
}
trap _check_sources_on_exit EXIT

LOCK_DIR="${KERNEL_EXTRACT_LOCK_DIR:-/tmp/team_gpu_locks}"
# Correlation ids for the use-log, set by an OUTER inv_record.py (Eikos phase 2a). They are passed in,
# never derived from time or PID, and only well-formed values are written. Unset -> the log line is
# byte-identical to before.
_ID_FIELDS=""
[[ "${GEAK_ENGINEER_ID:-}" =~ ^[A-Za-z0-9_.:-]{1,64}$ ]] && _ID_FIELDS+=",\"engineer_id\":\"$GEAK_ENGINEER_ID\""
[[ "${GEAK_RECORDER_INV_ID:-}" =~ ^[A-Za-z0-9_.:-]{1,64}$ ]] && _ID_FIELDS+=",\"recorder_inv_id\":\"$GEAK_RECORDER_INV_ID\""
LOCK_PREFIX="gpu_"
_PIN_WAIT=1200
# Multinode: lock the shared-mount card leases that serving legs and `mn.py exec --gpu` hold, so a
# kernel command never lands on a card GEAK is serving from. A serving leg holds every card of its
# machines for the whole leg (often over 20 min): wait it out.
if [ -n "$_MN_LEASE_DIR" ]; then
    # uname -n is Python's socket.gethostname(), what mn.py pinned: `hostname` may be absent.
    _host="$(uname -n)"
    LOCK_DIR="$_MN_LEASE_DIR"
    # Must name the same file as mn.py's lease_file (<full hostname>.gpu<N>.lock); a test pins it.
    LOCK_PREFIX="${_host}.gpu"
    _PIN_WAIT=86400
    : "${GEAK_GPU_POOL_WAIT:=86400}"
fi
mkdir -p "$LOCK_DIR"

# ---- Allocation fence ---------------------------------------------------------------------------
# GEAK_GPU_ALLOWED (comma list) is the set of GPUs the CALLER was actually allocated. When it is
# set, a <gpu_spec> naming anything outside it is refused. Unset = no fence, so every existing
# caller is unaffected.
#
# Why this exists: the spec arrives as an argv string written by whoever composes the command, and
# in an agent-driven workflow that author is a model. Agents reproduce the usage line's example
# verbatim when improvising a check outside the workflow's normal call sites. The idleness test
# below catches the common case -- a busy foreign card gets skipped -- but it is the wrong
# instrument: it asks "is this GPU free?" when the question is "is this GPU MINE?". A neighbour's
# momentarily-idle card passes idleness and fails ownership, and a run labelled "2 GPUs" silently
# becomes a 3-GPU run, which invalidates the measurement rather than merely slowing it.
#
# Enforced here because this wrapper is the single chokepoint: every compile/correctness/benchmark/
# profile command goes through it by contract, so one check also covers call sites that do not exist
# yet. A hard error rather than a silent intersection -- a caller asking for a GPU it does not own
# has a bug, and quietly running elsewhere would hide it while still producing a number.
if [ -n "${GEAK_GPU_ALLOWED:-}" ]; then
    _bad=""
    for _r in $(echo "$_SPEC_IDS" | tr ',' ' '); do
        case ",${GEAK_GPU_ALLOWED}," in *",${_r},"*) ;; *) _bad="$_bad $_r" ;; esac
    done
    if [ -n "$_bad" ]; then
        echo "ERROR: gpu_lock.sh asked for GPU(s)${_bad} but this run is allocated only [${GEAK_GPU_ALLOWED}]." >&2
        echo "       Use the allocated set: gpu_lock.sh ${GEAK_GPU_ALLOWED} <command...>" >&2
        exit 1
    fi
fi

# ---- GPU selection ------------------------------------------------------------------------------
# <gpu_spec> is either a single id ("2", the historical contract, unchanged) or a POOL ("0,1,2,3").
# With a pool we do not pre-assign a GPU: we take the first one that is BOTH unlocked AND idle,
# retrying until one frees. Static pre-assignment (the old `GPU_LIST[i % n]`) cannot self-balance,
# because the binding is chosen before anyone knows how long a job runs -- in a real 4-GPU run that
# left one GPU with 194 lock calls and another with 0.
#
# The pool is whatever the caller passes, so this scales to 1, 2, 4, 8 ... GPUs with no code change.
#
# IDLENESS (GEAK_GPU_REQUIRE_IDLE=1, the default) is checked against the KERNEL DRIVER via sysfs,
# not against our own locks -- a foreign tenant's job is invisible to flock but will still corrupt
# timings. Measured on an idle MI350X: gpu_busy_percent=0, mem_info_vram_used=284MB; under load:
# 100% / 1837MB. amd-smi is deliberately NOT used here: it returns EMPTY output while another
# process holds the GPU, i.e. it fails exactly when we need it. Set GEAK_GPU_REQUIRE_IDLE=0 to skip
# (e.g. deliberately co-tenanted screening runs). The default is 1 on BOTH paths: pool mode steps to
# another GPU when one is busy, single-GPU mode has nowhere to step and so fails loudly instead.
#
# Environment of the idle check and of the wait for a GPU (all optional):
#   GEAK_GPU_MAX_BUSY_PCT    a GPU is idle when gpu_busy_percent is at most this (default 5).
#   GEAK_GPU_MAX_VRAM_MB     ... and mem_info_vram_used is at most this many MB (default 1024).
#   GEAK_GPU_SETTLE_S        seconds a GPU whose lock was just taken may need to show idle (default 5 in pool
#                            mode, 30 for a single id).
#   GEAK_GPU_POOL_WAIT       seconds a pool or a multi-GPU lease waits for a free and idle GPU (default 1200).
#   GEAK_GPU_WAIT_REPORT_S   seconds between the reports of such a wait on stderr (default 300): which GPUs are
#                            locked by another command and which are free but not idle, with what the idle check
#                            read for those against the two limits above (_gpu_idle_report; gpu_lease.py prints
#                            the same for a group / pool:<n> lease, where the value is at least 1). The report is
#                            also printed once when the wait runs out, whatever this is set to. It only reports;
#                            it changes neither the wait nor the decision.
_gpu_is_idle() {
    local id="$1" dev busy vram
    dev="$(readlink -f "/sys/class/drm/renderD$((128 + 8 * id))/device" 2>/dev/null)" || return 0
    [ -r "$dev/gpu_busy_percent" ] || return 0   # cannot tell -> do not block the run
    busy="$(cat "$dev/gpu_busy_percent" 2>/dev/null || echo 0)"
    vram="$(( $(cat "$dev/mem_info_vram_used" 2>/dev/null || echo 0) / 1048576 ))"
    [ "${busy:-0}" -le "${GEAK_GPU_MAX_BUSY_PCT:-5}" ] && [ "$vram" -le "${GEAK_GPU_MAX_VRAM_MB:-1024}" ]
}

# gpu_busy_percent is a decaying average: our own previous job's tail clears in a few seconds,
# a foreign tenant does not.
_gpu_settle_idle() {
    local id="$1" timeout="$2" t0=$SECONDS
    while :; do
        _gpu_is_idle "$id" && return 0
        [ "$(( SECONDS - t0 ))" -ge "$timeout" ] && return 1
        sleep 0.25
    done
}

# What _gpu_is_idle reads for each GPU of $@, against its limits: one line per GPU on stdout, then where to look.
# Printed when a wait for an idle card runs out (and now and then while a pool waits). A load from outside this
# container or from a system service (e.g. a GPU stress test run by systemd) shows in these counters, but as no
# process in `amd-smi process`, so a wait that ends here was read as GEAK hanging. Reports only: the decision is
# _gpu_is_idle's, and the values are read again here, a moment after it.
_gpu_idle_report() {
    local id dev busy vram b v
    local max_busy="${GEAK_GPU_MAX_BUSY_PCT:-5}" max_vram="${GEAK_GPU_MAX_VRAM_MB:-1024}"
    for id in "$@"; do
        dev="$(readlink -f "/sys/class/drm/renderD$((128 + 8 * id))/device" 2>/dev/null)" || dev=""
        if [ -z "$dev" ] || [ ! -r "$dev/gpu_busy_percent" ]; then
            echo "  GPU $id idle check: no gpu_busy_percent in sysfs for it; counted as idle"
            continue
        fi
        busy="$(cat "$dev/gpu_busy_percent" 2>/dev/null || echo 0)"
        vram="$(( $(cat "$dev/mem_info_vram_used" 2>/dev/null || echo 0) / 1048576 ))"
        b="ok"; [ "${busy:-0}" -le "$max_busy" ] 2>/dev/null || b="NOT MET"
        v="ok"; [ "$vram" -le "$max_vram" ] 2>/dev/null || v="NOT MET"
        echo "  GPU $id idle check now: busy ${busy:-0}% (limit ${max_busy}%: $b), VRAM used ${vram}MB (limit ${max_vram}MB: $v)"
    done
    echo "  A card that stays over a limit with no process on it (amd-smi process shows none) is loaded from outside" \
         "this container: look for a system service (systemctl list-units | grep -i gpu) or another container."
}

# Name the processes that have GPU $1's lock file open: the holder and any other waiter. flock is
# held by an open file description, which children inherit, so this finds the holder even after the
# process that took the lock is gone. Builtins only, and the caller is skipped: a pinned waiter has
# the file open on fd 200 itself.
_gpu_lock_holders() {   # $1 = gpu id -> lines on stdout
    local target="${LOCK_DIR}/${LOCK_PREFIX}${1}.lock" p f k v argv
    for p in /proc/[0-9]*; do
        [ "${p#/proc/}" = "$BASHPID" ] && continue
        for f in "$p"/fd/*; do
            [ "$f" -ef "$target" ] || continue
            v=""; while read -r k v; do [ "$k" = PPid: ] && break; done < "$p/status"
            mapfile -d '' -t argv < "$p/cmdline"
            f="${argv[*]//$'\n'/ }"
            echo "  GPU $1 lock is open in pid ${p#/proc/} (ppid $v): ${f:0:200}"
            break
        done
    done 2>/dev/null
}

case "$GPU_SPEC" in
  group:*|pool:*:*)
    # Multi-GPU lease: gpu_lease.py acquires the whole group or nothing, after compile setup below.
    GROUP_MODE=1
    GPU_ID="$_SPEC_IDS"
    ;;
  *,*)
    # --- pool mode: block until some lane is free AND idle, then hold it for the whole command ---
    POOL="$(echo "$GPU_SPEC" | tr ',' ' ')"
    # When the wait started. Time spent blocked here is the SCHEDULER'S COST -- the price paid for
    # sharing GPUs instead of pinning one per engineer -- and it used to leave no trace at all: the
    # loop retries on `sleep 0.2` and only writes the use-log AFTER it wins a GPU, so an acquisition
    # that took ten minutes and one that took none were recorded identically.
    _wait_t0=$SECONDS
    _deadline=$(( _wait_t0 + ${GEAK_GPU_POOL_WAIT:-1200} ))
    GPU_ID=""
    while [ -z "$GPU_ID" ]; do
        _locked="" _not_idle=""
        for _g in $POOL; do
            # (1) flock: exclusive lane. Held until this process exits.
            exec {_fd}>"${LOCK_DIR}/${LOCK_PREFIX}${_g}.lock"
            if flock -n -x "$_fd"; then
                # We hold the lane. Only now check idleness -- checking before locking would race.
                if [ "${GEAK_GPU_REQUIRE_IDLE:-1}" = "1" ] \
                   && ! _gpu_settle_idle "$_g" "${GEAK_GPU_SETTLE_S:-5}"; then
                    flock -u "$_fd"; exec {_fd}>&-   # foreign job on this GPU: try the next lane
                    _not_idle="$_not_idle $_g"
                    continue
                fi
                GPU_ID="$_g"; POOL_FD="$_fd"
                # Record which GPU of the pool was actually taken. Without this a pool acquisition
                # is unobservable after the fact: when a foreign tenant holds part of the pool the
                # loop above silently settles for a smaller set, and the run is still filed under
                # its original "N GPUs" label. One append-only line per acquisition makes the real
                # GPU set recoverable. Off unless GEAK_GPU_USE_LOG names a file.
                #
                # wait_s goes on the SAME line rather than into a new file: it is a property of this
                # acquisition, every reader already parses this line, and appending a field stays
                # backward-compatible with logs written before it existed. Nothing is added inside
                # the timed region -- the arithmetic runs after the GPU is already won.
                [ -n "${GEAK_GPU_USE_LOG:-}" ] && \
                    echo "{\"t\":$(date +%s),\"gpu\":$_g,\"pool\":\"$GPU_SPEC\",\"pid\":$$,\"mode\":\"pool\",\"wait_s\":$(( SECONDS - _wait_t0 ))${_ID_FIELDS}}" \
                        >> "$GEAK_GPU_USE_LOG" 2>/dev/null
                break
            fi
            _locked="$_locked $_g"
            exec {_fd}>&-
        done
        if [ -z "$GPU_ID" ]; then
            # Why the last pass took none (before the ERROR line, which stays the last line): at the deadline, and
            # every GEAK_GPU_WAIT_REPORT_S (default 300) seconds of the wait.
            if [ "$SECONDS" -ge "$_deadline" ] || [ "$SECONDS" -ge "${_next_report:=$(( _wait_t0 + ${GEAK_GPU_WAIT_REPORT_S:-300} ))}" ]; then
                _next_report=$(( SECONDS + ${GEAK_GPU_WAIT_REPORT_S:-300} ))
                {
                    echo "NOTE: pool [$GPU_SPEC] after $(( SECONDS - _wait_t0 ))s: lock held by another command on GPU(s) [${_locked# }]," \
                         "lock free but not idle on GPU(s) [${_not_idle# }]"
                    # shellcheck disable=SC2086
                    [ -n "$_not_idle" ] && _gpu_idle_report $_not_idle
                } >&2 || true
            fi
            [ "$SECONDS" -ge "$_deadline" ] && { echo "ERROR: no free+idle GPU in pool [$GPU_SPEC] after ${GEAK_GPU_POOL_WAIT:-1200}s" >&2; exit 1; }
            if [ -z "${_announced:-}" ]; then
                _announced=1
                echo "NOTE: no free+idle GPU in pool [$GPU_SPEC]; waiting up to ${GEAK_GPU_POOL_WAIT:-1200}s" >&2
                for _g in $_locked; do _gpu_lock_holders "$_g" >&2 || true; done
            fi
            sleep 0.2
        fi
    done
    ;;
  *)
    # Single-GPU mode: unchanged from before this change. Falls through to the flock below.
    GPU_ID="$GPU_SPEC"
    ;;
esac

LOCK_FILE="${LOCK_DIR}/${LOCK_PREFIX}${GPU_ID}.lock"

# (0) Reap ORPHANED hung rocm_agent_enumerator procs before running. aiter's import spawns one such
# subprocess per Python process for gfx detection; under GPU/KFD contention they HANG instead of
# exiting (<1s normally). With many parallel kernel jobs they pile up by the hundreds -> kernel
# task-count explosion -> whole-box hang (observed: 561 enumerators / 37k tasks on a swap=0 box).
# We kill ONLY ppid==1 (parent already dead) AND >60s old -> a live, in-use enumerator is never
# touched. Best-effort; must never fail the wrapper (set -e). Opt out with KERNEL_ENV_SKIP_ENUM_REAP=1.
if [ "${KERNEL_ENV_SKIP_ENUM_REAP:-0}" != "1" ]; then
    for _p in $(pgrep -f rocm_agent_enumerator 2>/dev/null || true); do
        _pp="$(ps -o ppid= -p "$_p" 2>/dev/null | tr -d ' ' || true)"
        _et="$(ps -o etimes= -p "$_p" 2>/dev/null | tr -d ' ' || true)"
        if [ "${_pp:-0}" = "1" ] && [ -n "${_et:-}" ] && [ "${_et:-0}" -gt 60 ] 2>/dev/null; then
            kill -9 "$_p" 2>/dev/null || true
        fi
    done
fi

# (2) Per-workspace torch extension build cache (default: a hidden dir in the current workspace).
: "${TORCH_EXTENSIONS_DIR:=$PWD/.torch_ext}"
export TORCH_EXTENSIONS_DIR
mkdir -p "$TORCH_EXTENSIONS_DIR" 2>/dev/null || true

# (3) Compile for the selected GPU's arch only. HIP_VISIBLE_DEVICES does NOT
# filter rocminfo. When the launcher did not already provide a ROCR allocation,
# scope only this rocminfo subprocess to the locked physical GPU. Preserve an
# inherited ROCR mask because GPU_ID is then logical within that allocation.
# Refuse a genuinely mixed-ISA allocation: compiling for one ISA while locked
# to another is a silent wrong-arch result.
# Set KERNEL_ENV_KEEP_ARCH=1 to opt out (intentional multi-arch boxes).
_rocminfo_gpu_gfx_list() {
    if [ -n "${ROCR_VISIBLE_DEVICES:-}" ] || [ -z "${GPU_ID:-}" ]; then
        rocminfo 2>/dev/null
    else
        ROCR_VISIBLE_DEVICES="$GPU_ID" rocminfo 2>/dev/null
    fi | awk '
          /^ *Name: *gfx[0-9a-f]+/ && $2 != "gfx000" { print $2 }
        '
}

_pin_compile_arch() {
    [ "${KERNEL_ENV_KEEP_ARCH:-0}" = "1" ] && return 0
    local gfxs unique n
    gfxs="$(_rocminfo_gpu_gfx_list || true)"
    [ -z "${gfxs:-}" ] && return 0
    unique="$(printf '%s\n' $gfxs | sort -u)"
    n="$(printf '%s\n' $unique | grep -c . || true)"
    if [ "${n:-0}" -gt 1 ]; then
        echo "ERROR: gpu_lock.sh: mixed GPU ISAs in this pool ($unique); refusing to guess PYTORCH_ROCM_ARCH." >&2
        echo "       Run on a homogeneous pool or set KERNEL_ENV_KEEP_ARCH=1 with an explicit PYTORCH_ROCM_ARCH." >&2
        return 1
    fi
    _ARCH="$(printf '%s\n' $unique | head -1)"
    [ -n "${_ARCH:-}" ] && export PYTORCH_ROCM_ARCH="$_ARCH"
    # aiter's native detector spawns rocm_agent_enumerator per process; pinning
    # GPU_ARCHS avoids an enumerator storm as well as redundant multi-ISA builds.
    [ -n "${_ARCH:-}" ] && export GPU_ARCHS="${GPU_ARCHS:-$_ARCH}"
}

if [ -n "${GROUP_MODE:-}" ]; then
    # ---- Multi-GPU leases --------------------------------------------------------------------
    # For jobs that need several GPUs at once (multi-rank ops). gpu_lease.py takes the same
    # per-GPU flock files as the single-GPU paths, all-or-nothing under an allocator lock, so it
    # never holds part of a group while waiting for the rest; older group requests are served
    # first. The command sees HIP_VISIBLE_DEVICES / GEAK_GPU_GROUP = the leased ids. It is
    # stopped after GEAK_GPU_RUN_TIMEOUT seconds (default 900, <0 = no limit), and its process
    # group plus any reparented lease workers under GEAK_GPU_REAP_ROOT (default: this
    # workspace) are killed, so a hung multi-rank job cannot keep the GPUs.
    _pin_compile_arch || exit 1
    _lease_args=(--wait-timeout "${GEAK_GPU_POOL_WAIT:-1200}"
                 --run-timeout "${GEAK_GPU_RUN_TIMEOUT:-900}"
                 --lock-dir "$LOCK_DIR"
                 --reap-root "${GEAK_GPU_REAP_ROOT:-$PWD}")
    case "$GPU_SPEC" in
        group:*) _lease_args+=(--fixed-ids "$_SPEC_IDS") ;;
        *) _n="${GPU_SPEC#pool:}"; _lease_args+=(--pool "$_SPEC_IDS" --count "${_n%%:*}") ;;
    esac
    # The multinode lease dir is shared by every machine of the run.
    [ -n "$_MN_LEASE_DIR" ] && _lease_args+=(--host-scope "$_host")
    if [ "${GEAK_GPU_REQUIRE_IDLE:-1}" = "1" ]; then
        _lease_args+=(--require-idle --max-busy-pct "${GEAK_GPU_MAX_BUSY_PCT:-5}"
                      --max-vram-mb "${GEAK_GPU_MAX_VRAM_MB:-1024}")
    fi
    python3 "$(dirname "$SOURCE_GUARD")/gpu_lease.py" run "${_lease_args[@]}" -- "$@"
elif [ -n "${POOL_FD:-}" ]; then
    # Pool mode: (1) this process ALREADY holds the lane exclusively (and verified it idle).
    # Re-locking the same file from the same process would be a no-op at best, so just run --
    # the lane stays held until we exit, which is what guarantees no two evaluations share a GPU.
    export HIP_VISIBLE_DEVICES="$GPU_ID"
    _pin_compile_arch || exit 1   # (3) after the selected GPU is visible
    "$@" {POOL_FD}>&-   # this shell's copy holds the lane; see `200>&-` below
else
    # Single-GPU mode BLOCKS TOO, and its wait must be measured for the same reason the pool's is.
    # Pinning does not mean "no contention": with 4 engineers over 2 pinned GPUs, two engineers share
    # each card and serialize on exactly this flock. That queueing is the pinned policy's own cost,
    # and comparing a measured pool wait against an assumed-zero pin wait would build the scheduler's
    # advantage into the instrument. Both paths measure, so the comparison is real.
    _wait_t0=$SECONDS
    (
        # (1) flock this GPU (exclusive for the duration of the command).
        if ! flock -n -x 200; then
            echo "NOTE: GPU $GPU_ID lock is busy; waiting up to ${_PIN_WAIT}s" >&2
            _gpu_lock_holders "$GPU_ID" >&2 || true
            flock -x -w "$_PIN_WAIT" 200 || { echo "ERROR: Failed to acquire GPU $GPU_ID lock after ${_PIN_WAIT}s"; exit 1; }
        fi
        # Default 1, matching pool mode above. It was 0 here, so a PINNED engineer skipped the
        # foreign-work check entirely -- not "sampled it once", never ran it. That is how two
        # measurement cells ended up timed on a GPU another tenant was executing on. Both paths ask
        # the same question of the same driver; there is no reason for them to answer differently,
        # and the unsafe default was the one nobody had to opt into. The original rationale for 0
        # was that a single GPU has no alternative to step to, which is true -- but it argues for a
        # loud failure, not for measuring on a contaminated card. Set GEAK_GPU_REQUIRE_IDLE=0 to
        # restore the old behavior for deliberately co-tenanted runs.
        if [ "${GEAK_GPU_REQUIRE_IDLE:-1}" = "1" ] \
           && ! _gpu_settle_idle "$GPU_ID" "${GEAK_GPU_SETTLE_S:-30}"; then
            _gpu_idle_report "$GPU_ID" >&2 || true
            echo "ERROR: GPU $GPU_ID still shows foreign work after ${GEAK_GPU_SETTLE_S:-30}s" \
                 "(busy>${GEAK_GPU_MAX_BUSY_PCT:-5}% or VRAM>${GEAK_GPU_MAX_VRAM_MB:-1024}MB); refusing to measure on it." >&2
            echo "       This is a real co-tenant, not our own decaying tail -- that clears in ~3s." >&2
            echo "       Raise GEAK_GPU_SETTLE_S, or set GEAK_GPU_REQUIRE_IDLE=0 to measure anyway." >&2
            exit 1
        fi
        [ -n "${GEAK_GPU_USE_LOG:-}" ] && \
            echo "{\"t\":$(date +%s),\"gpu\":$GPU_ID,\"pool\":\"$GPU_SPEC\",\"pid\":$$,\"mode\":\"pin\",\"wait_s\":$(( SECONDS - _wait_t0 ))${_ID_FIELDS}}" \
                >> "$GEAK_GPU_USE_LOG" 2>/dev/null
        export HIP_VISIBLE_DEVICES="$GPU_ID"
        _pin_compile_arch || exit 1   # (3) after the selected GPU is visible
        # Not inherited by the command: bash sets no close-on-exec here, so any descendant that
        # outlived it would keep the lock held. This subshell's fd 200 holds it while "$@" runs.
        "$@" 200>&-
    ) 200>"$LOCK_FILE"
fi
