#!/bin/bash
# Thin profiling wrapper: warmup + gpu_lock + detect best available profiler + run it + dump RAW output.
#
# It deliberately does NOT parse or interpret the profiler output. The profile_engineer reads the raw
# artifacts written here and classifies the bottleneck itself, following knowledge/profiling_guide.md
# (which documents how to extract the key metrics + dispatch counts from EACH profiler's format and how
# to degrade gracefully when a field is absent). Keeping the parsing out of this script is what makes it
# portable: it never greps for profiler-/version-specific section names ("System Speed-of-Light",
# "Wavefront", …) or assumes a particular CSV layout, so it keeps working when the toolchain changes.
#
# Usage: bash profile_kernel.sh <gpu_spec> <benchmark_cmd> <output_dir>   (gpu_spec: any gpu_lock.sh form)
#
# Optional env overrides (all have sensible defaults; nothing kernel-specific is hard-coded):
#   PROFILER_PRIORITY  space-separated profiler order to try (default is arch-aware:
#                      gfx1201/gfx1100/gfx115x -> rocprofv3 first; CDNA/other -> rocprof-compute first)
#   WARMUP_RUNS        number of warmup runs before profiling (default: 3)
#   RPC_PROFILE_ARGS   extra args passed to rocprof-compute/omniperf `profile` (default: "--no-roof")
#   RPV3_TRACE_ARGS    args passed to rocprofv3 (default: "--kernel-trace --stats --output-format csv",
#                      plus "--disable-signal-handlers true" for multi-GPU specs)
#   RPROF_ARGS         args passed to legacy rocprof (default: "--stats")
#   METRIX_ARGS        args passed to metrix (default: ""; override per `metrix --help` for this toolchain)
#   ROCPROF_SIGNAL_HANDLERS  rocprofv3's own signal handlers in the profiled process (default: 0, off)
#
# Fault tolerance: a profiler that fails (e.g. a flag was renamed across toolchain versions) no longer
# degrades silently. The failure + a self-heal pointer (which env var to override, where the recipe is)
# is written into profile_report.txt so the engineer can re-run with a corrected arg. See the
# "Profiler failed? — fault-tolerance ladder" section of knowledge/profiling_guide.md.
#
# Output: everything lands under <output_dir>. The single entry point for the profile_engineer is
#   <output_dir>/profile_report.txt   (raw, human/agent-readable; the chosen profiler's full output)
# plus any profiler-native artifacts (e.g. rocprofv3 CSVs) left in <output_dir>/ for deeper parsing.

set -euo pipefail

GPU_ID="${1:?Usage: profile_kernel.sh <gpu_spec> <benchmark_cmd> <output_dir>}"
BENCHMARK_CMD="${2:?Missing benchmark command}"
OUTPUT_DIR="${3:?Missing output directory}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Multinode: the driver sees no GPU, and this wrapper picks the arch and the profiler from the
# machine it runs on. So all of it goes where gpu_lock.sh would send the command ("<engine>:<spec>"
# to that engine's machine, a bare spec to the master; group: and pool: are specs, not engines),
# as the run directory's copy, whose gpu_lock.sh is its sibling there. On a node (GEAK_MN_HOP) it
# runs as is.
_MN_PY="$SCRIPT_DIR/../../e2e_workflow/scripts/multi_node/mn.py"
if [ -z "${GEAK_MN_HOP:-}" ] && [ -f "$_MN_PY" ] && [ -n "${GEAK_MN_STATE:-}" ]; then
    _MN_PIN="" _MN_LEASE_DIR="" _MN_TOOLS=""
    IFS=$'\t' read -r _MN_PIN _MN_LEASE_DIR _MN_TOOLS < <(python3 "$_MN_PY" active-pin --lease-dir 2>/dev/null) || true
    if [ -n "$_MN_PIN" ]; then
        if [ -z "$_MN_TOOLS" ]; then
            echo "ERROR: profile_kernel.sh: the multinode pin $_MN_PIN has no tools_dir; re-run mn.py check with a work_dir." >&2
            exit 2
        fi
        case "$GPU_ID" in
            group:*|pool:*) _MN_TARGET=master ;;
            *:*) _MN_TARGET="${GPU_ID%%:*}" GPU_ID="${GPU_ID#*:}" ;;
            *)   _MN_TARGET=master ;;
        esac
        exec env GEAK_MN_STATE="$_MN_PIN" GEAK_MN_LEASE_DIR="$_MN_LEASE_DIR" python3 "$_MN_PY" exec --env \
            --target "$_MN_TARGET" -- bash "$_MN_TOOLS/profile_kernel.sh" "$GPU_ID" "$BENCHMARK_CMD" "$OUTPUT_DIR"
    fi
fi
GPU_LOCK="$SCRIPT_DIR/gpu_lock.sh"
source "$SCRIPT_DIR/profile_policy.sh"

WARMUP_RUNS="${WARMUP_RUNS:-3}"
# Arch detection masks rocminfo to the requested GPUs, so it needs plain ids, not a group spec.
case "$GPU_ID" in
    group:*) _ARCH_IDS="${GPU_ID#group:}" ;;
    pool:*:*) _ARCH_IDS="${GPU_ID#pool:*:}" ;;
    *) _ARCH_IDS="$GPU_ID" ;;
esac
DETECTED_ARCH="$(GPU_ID="$_ARCH_IDS" profile_detect_arch)"
PROFILER_PRIORITY="${PROFILER_PRIORITY:-$(profiler_priority_for_arch "$DETECTED_ARCH")}"
RPC_PROFILE_ARGS="${RPC_PROFILE_ARGS:---no-roof}"
RPV3_TRACE_ARGS_DEFAULT="--kernel-trace --stats --output-format csv"
# Multi-GPU jobs are multi-rank: rocprofv3's own SIGABRT handler can deadlock a launcher whose
# teardown aborts, so leave signal handling to the application.
case "$GPU_ID" in
    group:*|pool:*:*) RPV3_TRACE_ARGS_DEFAULT="$RPV3_TRACE_ARGS_DEFAULT --disable-signal-handlers true" ;;
esac
RPV3_TRACE_ARGS="${RPV3_TRACE_ARGS:-$RPV3_TRACE_ARGS_DEFAULT}"
# The same deadlock hits a single process that aborts (e.g. while it loads), and the tools that run
# rocprofv3 underneath (rocprof-compute, metrix) take no such flag. The flag only sets this variable
# for the profiled process, and a toolchain that does not read it ignores it.
export ROCPROF_SIGNAL_HANDLERS="${ROCPROF_SIGNAL_HANDLERS:-0}"
RPROF_ARGS="${RPROF_ARGS:---stats}"
METRIX_ARGS="${METRIX_ARGS:-}"

mkdir -p "$OUTPUT_DIR"
REPORT="$OUTPUT_DIR/profile_report.txt"
: > "$REPORT"

# Compile for the local GPU arch only so profiling does not trigger a fresh ~9-arch global rebuild
# (the BENCHMARK_CMD is expected to `cd` into the workspace whose isolated .torch_ext already holds the
# built .so). Generic; honors a caller-set PYTORCH_ROCM_ARCH, and KERNEL_ENV_KEEP_ARCH=1 opts out.
if [ "${KERNEL_ENV_KEEP_ARCH:-0}" != "1" ] && [ -z "${PYTORCH_ROCM_ARCH:-}" ]; then
    [ -n "$DETECTED_ARCH" ] && export PYTORCH_ROCM_ARCH="$DETECTED_ARCH"
fi

echo "=== Profiling setup ==="
echo "GPU: $GPU_ID"
echo "Command: $BENCHMARK_CMD"
echo "Output: $OUTPUT_DIR"
echo "Profiler priority: $PROFILER_PRIORITY"

# Step 1: Warmup to stabilize GPU clocks (all GPU work goes through gpu_lock).
echo ""
echo "=== Warmup ($WARMUP_RUNS runs) ==="
for i in $(seq 1 "$WARMUP_RUNS"); do
    echo "Warmup run $i/$WARMUP_RUNS..."
    bash "$GPU_LOCK" "$GPU_ID" bash -c "$BENCHMARK_CMD" > /dev/null 2>&1 || true
done

# Step 2: Try each installed profiler until one produces real artifacts (csv/json/txt
# from the tool, not just a failure log stuffed into profile_report.txt).
PROFILE_SUCCESS=false
PROFILER=""

# Surface a profiler failure (instead of silently degrading) + tell the engineer how to self-heal:
# which env var to override and where the per-profiler recovery recipe lives.
emit_profiler_failure() {  # <tool> <exit_code> <override_env_var> <raw_log>
    local tool="$1" code="$2" envvar="$3" log="$4"
    {
        echo ""
        echo "!!! PROFILER FAILED: $tool exited $code — its output may be unusable; trying next tool."
        echo ">>> Most likely a CLI/version mismatch (a flag was renamed or removed in this toolchain)."
        echo ">>> Self-heal: run \`$tool --help\` to find the current flag, then re-run this script with"
        echo ">>>   an override, e.g.   $envvar=\"<corrected args>\" bash profile_kernel.sh <gpu> <cmd> <out>"
        echo ">>> Recipe: knowledge/profiling_guide.md  →  \"Profiler failed? — fault-tolerance ladder\"  →  $tool"
        if [ -n "$log" ] && [ -s "$log" ]; then
            echo ">>> Last error lines from $(basename "$log"):"
            tail -n 15 "$log" 2>/dev/null | sed 's/^/    /'
        fi
        echo ""
    } >> "$REPORT"
}

profiler_artifacts_ok() {  # true when the tool left a non-empty csv/json (not just the report)
    local dir="${1:-$OUTPUT_DIR}"
    find "$dir" -type f \( -name '*.csv' -o -name '*.json' \) -size +0 2>/dev/null | grep -q .
}

run_rocprof_compute() {  # rocprof-compute / omniperf: profile -> analyze, dump the FULL analyze text.
    local tool="$1"
    # -n is only a label: rocprof-compute refuses "/" in it, and omniperf also refuses "-", "." and
    # more than 35 characters. An explicit -p is written to as given, and a path with ".." is refused.
    local workload
    workload="$(cd "$OUTPUT_DIR" && pwd)/${tool}_workload"
    # NO `rm` (prompts + blocks autonomous runs): move any stale profiler dir aside, then make fresh.
    [ -e "$workload" ] && mv "$workload" "${workload}.old_$(date +%s)_$$" 2>/dev/null || true
    mkdir -p "$workload"
    echo "=== Profiling with $tool (profile $RPC_PROFILE_ARGS) ==="
    local rc=0
    bash "$GPU_LOCK" "$GPU_ID" \
        "$tool" profile $RPC_PROFILE_ARGS -n workload -p "$workload" -- bash -c "$BENCHMARK_CMD" \
        > "$OUTPUT_DIR/${tool}_profile_raw.log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then emit_profiler_failure "$tool" "$rc" RPC_PROFILE_ARGS "$OUTPUT_DIR/${tool}_profile_raw.log"; return 1; fi
    if [ -d "$workload" ]; then
        echo "=== $tool analyze (full, unparsed) ===" >> "$REPORT"
        bash "$GPU_LOCK" "$GPU_ID" "$tool" analyze -p "$workload" >> "$REPORT" 2>&1 || true
    fi
    if profiler_artifacts_ok "$workload"; then
        PROFILE_SUCCESS=true
        return 0
    fi
    return 1
}

run_rocprofv3() {        # modern profiler: kernel trace + stats CSVs (per-kernel dispatch counts + durations).
    local dir="$OUTPUT_DIR/rocprofv3"
    # NO `rm` (prompts + blocks autonomous runs): move any stale dir aside, then make fresh.
    [ -e "$dir" ] && mv "$dir" "${dir}.old_$(date +%s)_$$" 2>/dev/null || true
    mkdir -p "$dir"
    echo "=== Profiling with rocprofv3 ($RPV3_TRACE_ARGS) ==="
    local rc=0
    bash "$GPU_LOCK" "$GPU_ID" \
        rocprofv3 $RPV3_TRACE_ARGS -d "$dir" -- bash -c "$BENCHMARK_CMD" \
        > "$OUTPUT_DIR/rocprofv3_run.log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then emit_profiler_failure rocprofv3 "$rc" RPV3_TRACE_ARGS "$OUTPUT_DIR/rocprofv3_run.log"; fi
    # Surface every artifact rocprofv3 produced into the report (generic: no fixed filename glob).
    { cat "$OUTPUT_DIR/rocprofv3_run.log"; echo ""; } >> "$REPORT" 2>/dev/null || true
    while IFS= read -r f; do
        { echo ""; echo "=== rocprofv3 artifact: $f ==="; cat "$f"; } >> "$REPORT" 2>/dev/null || true
    done < <(find "$dir" -type f \( -name '*.csv' -o -name '*.json' -o -name '*.txt' \) 2>/dev/null | sort)
    if [ "$rc" -eq 0 ] && profiler_artifacts_ok "$dir"; then
        PROFILE_SUCCESS=true
        return 0
    fi
    return 1
}

run_rocprof() {          # legacy: rocprof --stats (HIP dispatch stats).
    local dir="$OUTPUT_DIR/rocprof"
    [ -e "$dir" ] && mv "$dir" "${dir}.old_$(date +%s)_$$" 2>/dev/null || true
    mkdir -p "$dir"
    local output="$dir/results.csv"
    local log="$OUTPUT_DIR/rocprof_run.log"
    echo "=== Profiling with rocprof ($RPROF_ARGS) ==="
    local rc=0
    bash "$GPU_LOCK" "$GPU_ID" \
        rocprof $RPROF_ARGS -o "$output" bash -c "$BENCHMARK_CMD" \
        > "$log" 2>&1 || rc=$?
    { cat "$log"; echo ""; } >> "$REPORT" 2>/dev/null || true
    if [ "$rc" -ne 0 ]; then emit_profiler_failure rocprof "$rc" RPROF_ARGS "$log"; return 1; fi
    if profiler_artifacts_ok "$dir"; then
        PROFILE_SUCCESS=true
        return 0
    fi
    return 1
}

run_metrix() {           # generic/extensible profiler: env-driven (METRIX_ARGS), harvest any csv/json/txt.
    local dir="$OUTPUT_DIR/metrix"
    # NO `rm` (prompts + blocks autonomous runs): move any stale dir aside, then make fresh.
    [ -e "$dir" ] && mv "$dir" "${dir}.old_$(date +%s)_$$" 2>/dev/null || true
    mkdir -p "$dir"
    echo "=== Profiling with metrix ($METRIX_ARGS) ==="
    local rc=0
    # No hardcoded flags: pass METRIX_ARGS through and hint the output dir via env (ignored if unused).
    bash "$GPU_LOCK" "$GPU_ID" env METRIX_OUTPUT_DIR="$dir" \
        metrix $METRIX_ARGS bash -c "$BENCHMARK_CMD" \
        > "$OUTPUT_DIR/metrix_run.log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then emit_profiler_failure metrix "$rc" METRIX_ARGS "$OUTPUT_DIR/metrix_run.log"; fi
    { cat "$OUTPUT_DIR/metrix_run.log"; echo ""; } >> "$REPORT" 2>/dev/null || true
    while IFS= read -r f; do
        { echo ""; echo "=== metrix artifact: $f ==="; cat "$f"; } >> "$REPORT" 2>/dev/null || true
    done < <(find "$dir" -type f \( -name '*.csv' -o -name '*.json' -o -name '*.txt' \) 2>/dev/null | sort)
    if [ "$rc" -eq 0 ] && profiler_artifacts_ok "$dir"; then
        PROFILE_SUCCESS=true
        return 0
    fi
    return 1
}

for p in $PROFILER_PRIORITY; do
    command -v "$p" &> /dev/null || continue
    case "$p" in
        rocprof-compute|omniperf) run_rocprof_compute "$p" && { PROFILER="$p"; break; } || true ;;
        rocprofv3)                run_rocprofv3 && { PROFILER="$p"; break; } || true ;;
        rocprof)                  run_rocprof && { PROFILER="$p"; break; } || true ;;
        metrix)                   run_metrix && { PROFILER="$p"; break; } || true ;;
    esac
    [ "$PROFILE_SUCCESS" = true ] && break
done

# Final fallback: no profiler available, or the chosen one produced nothing -> benchmark-only.
if [ "$PROFILE_SUCCESS" = false ]; then
    echo ""
    echo "=== Fallback: benchmark-only (no usable profiler output) ==="
    PROFILER="benchmark-only"
    bash "$GPU_LOCK" "$GPU_ID" bash -c "$BENCHMARK_CMD" >> "$REPORT" 2>&1 || true
fi

# Step 3 (OPT-IN): hardware-counter pass. Runs only when PMC_GROUPS is set; the default behavior above is unchanged.
#
#   PMC_GROUPS       ';'-separated counter groups, one rocprofv3 process each, e.g.
#                    "GRBM_GUI_ACTIVE SQ_INSTS_VALU SQ_INSTS_LDS;GRBM_GUI_ACTIVE GL2C_HIT GL2C_MISS"
#                    Keep each group small (<=5): large sets abort with error 38 (exceeds HW capability).
#   PMC_DIRECT_CMD   the FINAL program to profile, as plain words (e.g. "env PYTHONPATH=/ws/_cand_overlay python3
#                    /ws/leg_runner.py --task /ws --mode time --seed 0 --bucket B"). It is exec'd directly under
#                    rocprofv3, with NO `bash -c` and no wrapper script.  Required unless the preflight passes.
#   PMC_DIRECT_CWD   directory to run it from (default: current directory; gpu_lock expects a workspace).
#   PMC_TIMEOUT      seconds per group (default 300). A failed/timed-out group is recorded and never retried.
#
# WHY direct exec: on this ROCm build `rocprofv3 --pmc` deadlocks when anything in the profiled process tree is a
# bash subshell that runs only builtins and exits without exec (`$(cd .. && pwd)`, `( : )`). Wrapper scripts such as
# profile_bucket.sh start with exactly that, so `--pmc -- bash -c "<script>"` hangs before any GPU work. A forked
# child that exec's a program (dirname, python3, ...) is fine. The preflight below detects the hang in <=20 s.
pmc_forksafe_preflight() {   # rc 0 = shell subshells are safe under --pmc, 1 = they hang or the tool is unusable
    local d="$OUTPUT_DIR/pmc/_preflight" rc=0
    mkdir -p "$d"
    timeout 20 rocprofv3 --pmc GRBM_GUI_ACTIVE --output-format csv -d "$d" -- bash -c '( : )' > "$d/log" 2>&1 || rc=$?
    return "$rc"
}

run_pmc_groups() {
    local pmcdir="$OUTPUT_DIR/pmc" jl="$OUTPUT_DIR/pmc/commands.jsonl"
    local timeout_s="${PMC_TIMEOUT:-300}" cwd="${PMC_DIRECT_CWD:-$PWD}"
    mkdir -p "$pmcdir"; : > "$jl"
    command -v rocprofv3 >/dev/null 2>&1 || { echo "=== PMC pass skipped: rocprofv3 not installed ===" | tee -a "$REPORT"; return 0; }
    local -a target
    local mode
    if pmc_forksafe_preflight; then
        mode="wrapper_ok"
        if [ -n "${PMC_DIRECT_CMD:-}" ]; then read -r -a target <<< "$PMC_DIRECT_CMD"; else target=(bash -c "$BENCHMARK_CMD"); fi
    else
        mode="subshell_hang"
        if [ -z "${PMC_DIRECT_CMD:-}" ]; then
            {
                echo ""
                echo "=== PMC pass SKIPPED: rocprofv3 --pmc hangs on bash subshells in this toolchain (preflight rc!=0) ==="
                echo ">>> Wrapping a script in 'rocprofv3 --pmc -- bash -c ...' would deadlock. Re-run with PMC_DIRECT_CMD set to the"
                echo ">>> final program (no shell wrapper), e.g. PMC_DIRECT_CMD=\"env PYTHONPATH=<overlay> python3 <leg_runner.py> ...\""
            } | tee -a "$REPORT"
            printf '{"group":"_preflight","mode":"%s","success":false,"reason":"subshell_hang_no_direct_cmd"}\n' "$mode" >> "$jl"
            return 0
        fi
        read -r -a target <<< "$PMC_DIRECT_CMD"
    fi
    echo "" | tee -a "$REPORT"
    echo "=== PMC pass (mode=$mode, timeout=${timeout_s}s per group) ===" | tee -a "$REPORT"
    local IFS_SAVE="$IFS" n=0 g rc
    IFS=';'; local -a groups=($PMC_GROUPS); IFS="$IFS_SAVE"
    for g in "${groups[@]}"; do
        n=$((n + 1)); rc=0
        local out="$pmcdir/g$n"
        # No `rm`: set a stale dir aside, as the other profilers do.
        [ -e "$out" ] && mv "$out" "${out}.old_$(date +%s)_$$" 2>/dev/null || true
        mkdir -p "$out"
        echo "group g$n: $g"
        ( cd "$cwd" && bash "$GPU_LOCK" "$GPU_ID" timeout "$timeout_s" \
              rocprofv3 --pmc $g --output-format csv -d "$out" -- "${target[@]}" ) > "$pmcdir/g$n.log" 2>&1 || rc=$?
        local ok=false
        [ "$rc" -eq 0 ] && find "$out" -name '*counter_collection.csv' -size +0 2>/dev/null | grep -q . && ok=true
        printf '{"group":"g%s","counters":"%s","mode":"%s","timeout":%s,"returncode":%s,"success":%s,"output_dir":"%s"}\n' \
            "$n" "$g" "$mode" "$timeout_s" "$rc" "$ok" "$out" >> "$jl"
        if [ "$ok" != true ]; then
            echo ">>> g$n FAILED (rc=$rc; 124=timeout, 134=abort, error 38 = too many counters). Not retrying this group. Log: $pmcdir/g$n.log" | tee -a "$REPORT"
        fi
    done
    # Compact per-kernel summary (medians). Optional: never fails the profiling run.
    if command -v python3 >/dev/null 2>&1 && [ -f "$SCRIPT_DIR/pmc_summarize.py" ]; then
        { echo ""; echo "=== PMC summary (per kernel, medians over dispatches) ==="
          python3 "$SCRIPT_DIR/pmc_summarize.py" "$pmcdir"/g*/ 2>&1 || true; } >> "$REPORT"
    fi
    echo "PMC provenance: $jl" | tee -a "$REPORT"
}

if [ -n "${PMC_GROUPS:-}" ]; then
    run_pmc_groups || true
fi

echo ""
echo "=== Profiling complete ==="
echo "Profiler used: ${PROFILER:-benchmark-only}"
echo "Report: $REPORT"
echo "Artifacts:"
find "$OUTPUT_DIR" -maxdepth 2 -type f 2>/dev/null | sort | sed 's/^/  /' || true
