#!/usr/bin/env bash
# Remote server LAUNCHER adapter for bench_e2e.sh.  Sourced, never executed.
#
# One server instance on 1..N pinned GPU machines (tp_span: one TP group, a single
# machine included; pd_disagg: a prefill and a decode engine behind a load balancer).
# The whole leg -- health, profiler, launch, and the client unless it is the backend's
# own (below) -- runs on the driver, where GEAK runs; it reaches every rank over ssh and
# the server over the network. Only WHO starts the server changes; metric and
# acceptance are the single-host ones. Each rank either
# sources adapters/$BACKEND.sh (the copy beside this file) on its own node or runs the
# caller's provided launch script.
#
# Requires the pin the workflow's Setup writes from args.multinode (mn.py check ->
# mn_state.json, as GEAK_MN_STATE; bench_e2e.sh exports it),
# so the baseline and candidate legs land on the same hardware.
#
# HOST/PORT and the serving lock are set at SOURCE time: bench_e2e.sh reads them
# between sourcing this file and calling adapter_launch.

_MN_STATE="${GEAK_MN_STATE:-}"
export GEAK_MN_STATE="$_MN_STATE"
# bench_e2e.sh is copied into $EVAL_DIR without scripts/multi_node; the pin names it.
_MN_DIR="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("mn_dir") or "")' \
            "$_MN_STATE" 2>/dev/null || echo "")"
if [ ! -f "$_MN_DIR/mn.py" ]; then
  echo "!!! multinode launcher: no pinned node set at '${_MN_STATE}' (GEAK_MN_STATE), or it names no mn_dir with mn.py ('$_MN_DIR')." >&2
  echo "    The workflow's Setup writes it from args.multinode (mn.py check)." >&2
  exit 3
fi
# The trace checks are the multinode-traces skill, beside scripts/ in the same GEAK tree.
_MN_TRACES="$_MN_DIR/../../knowledge/multinode_skills/multinode-traces/scripts/mn_traces.py"

# The pin's facts (_MN_HOST/PORT/TOPOLOGY/NNODES/SHARED_FS/LOCK_KEY/PD_ENGINES/LEASES).
# The client dials the master's cluster IP. pd_disagg: one "role=url" line per engine;
# HOST:PORT is the LB, which proxies neither the profiler nor per-engine health. On a
# pin it cannot serve from, leg-env exits non-zero before any lease or lock is taken.
_mn_leg_env="$(python3 "$_MN_DIR/mn.py" leg-env)" || exit 3
eval "$_mn_leg_env"
HOST="$_MN_HOST"
PORT="$_MN_PORT"
export HOST PORT
# Every rank sources its adapter from here (the eval_dir copy on the shared mount).
GEAK_MN_ADAPTERS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GEAK_MN_ADAPTERS

# The bench client runs where its dependencies are. The client adapters (inferencex, agentx)
# import no serving framework and run here, as Hyperloom's rebench does from its sandbox.
# The backend's own client (BENCH_CLIENT=native) imports sglang/vllm/atom, which do not
# import on a machine without a GPU, so it runs on rank0 with this shell's variables and
# functions; mn.py exec drops this host's paths and credentials. RESULT_JSONL and
# PROFILE_DIR are on the shared mount.
eval "_mn_adapter_bench() $(declare -f adapter_bench | sed '1d')"
if [ "${BENCH_CLIENT:-native}" = "native" ]; then
  echo ">>> multinode launcher: BENCH_CLIENT=native runs on rank0; it is not the client or the" \
       "vantage point Hyperloom measures with" >&2
  _mn_client() {
    (
      local _v _scalar='^declare -[^ raA]* '
      for _v in $(compgen -v); do
        [[ $_v =~ ^[A-Z_][A-Z0-9_]*$ && $(declare -p "$_v" 2>/dev/null) =~ $_scalar ]] && export "$_v"
      done
      exec python3 "$_MN_DIR/mn.py" exec --target rank0 --env --script - \
        <<< "$(declare -f)
_mn_adapter_bench $(printf '%q ' "$@")"
    )
  }
else
  _mn_client() { _mn_adapter_bench "$@"; }
fi
# PROF=1 (bench_e2e.sh's fallback when the windowed load ended early) never reaches a client's
# --profile: it is a fresh load with the window opened from here, which spans every rank.
adapter_bench() {
  [ "${3:-0}" = "1" ] || { _mn_client "$@"; return; }
  _mn_client "$1" "$2" 0 >/dev/null 2>&1 &
  local _load=$! _rc=1
  sleep "${PROFILE_WARMUP_SEC:-0}"
  if kill -0 "$_load" 2>/dev/null; then
    adapter_profile_window; _rc=$?
  else
    echo "!!! multinode: the profiling load ended before the window opened" >&2
  fi
  kill "$_load" 2>/dev/null || true; wait "$_load" 2>/dev/null || true
  return "$_rc"
}

[ "$_MN_TOPOLOGY" = "pd_disagg" ] && echo ">>> multinode launcher: pd_disagg topology; client" \
  "endpoint is the load balancer at $HOST:$PORT, engines:" $(echo "$_MN_PD_ENGINES" | tr '\n' ' ')
# The pinned port is the deployment's: bench_e2e.sh's window policy must not clamp it to one no rank binds.
PORT_ENFORCE_RANGE=0
export PORT_ENFORCE_RANGE

# On the shared mount (the /tmp default is per-container), keyed on the pinned
# node set so runs on disjoint pairs do not serialise.
if [ -z "${SERVING_GPU_LOCK:-}" ]; then
  SERVING_GPU_LOCK="${_MN_SHARED_FS}/geak_serving_mn${_MN_LOCK_KEY:+.$_MN_LOCK_KEY}.lock"
  export SERVING_GPU_LOCK
  echo ">>> multinode launcher: serving lock for this node set at $SERVING_GPU_LOCK"
fi

# The TERM handler reaches every rank over ssh; a 10s KILL would orphan them.
SERVER_STOP_GRACE_S="${SERVER_STOP_GRACE_S:-90}"
export SERVER_STOP_GRACE_S

# Trace wait: done once every expected trace is non-empty and the byte total has been
# quiet for SETTLE; quiet for QUIET with traces missing means a rank died.
_MN_TRACE_SETTLE_S=30
_MN_TRACE_QUIET_S=180
_MN_TRACE_TIMEOUT_S=1800
_MN_STOP_PROFILE_TIMEOUT_S=180
_MN_PD_HEALTH_TIMEOUT_S=10

# Load on an engine, from its /metrics: "<requests running> <prompt tokens so far>"
# (vllm:num_requests_running / sglang:num_running_reqs and *:prompt_tokens_total, labelled
# series, summed); empty when it serves no /metrics (sglang without --enable-metrics).
_mn_load() {
  curl -sf -m 5 "$1/metrics" 2>/dev/null \
    | awk '/^(vllm:num_requests_running|sglang:num_running_reqs|atom:requests_running)[{ ]/ {s += $NF; n = 1}
           /^(vllm|sglang|atom):prompt_tokens_total[{ ]/ {p += $NF}
           END {if (n) printf "%d %.0f\n", s, p}'
}

# Best effort: hold the window until every engine is loaded, at most PROFILE_LOAD_WAIT_SEC.
# Loaded is a request running or the prompt-token counter moving since the last poll: at
# concurrency 1 a prefill engine finishes each request between polls and its gauge reads 0.
# The trace gate, not this wait, decides whether the window is usable.
_mn_wait_load() {
  local _wait="${PROFILE_LOAD_WAIT_SEC:-300}" _role _url _n _p _idle _blind=""
  local -A _last=()
  local _deadline=$(( $(date +%s) + _wait ))
  while :; do
    _idle=""
    while IFS='=' read -r _role _url; do
      [ -n "$_url" ] || continue
      _n="" _p=""
      read -r _n _p <<< "$(_mn_load "$_url")"
      if [ -z "$_n" ]; then
        case " $_blind " in *" $_role "*) ;; *) _blind="$_blind $_role"
          echo ">>> multinode: the $_role engine serves no /metrics; not waiting for its load" >&2 ;; esac
      else
        [ "$_n" -ge 1 ] || [ "${_last[$_role]:-$_p}" -lt "$_p" ] || _idle="$_idle $_role"
        _last[$_role]=$_p
      fi
    done <<< "$_MN_PD_ENGINES"
    [ -n "$_idle" ] || return 0
    if [ "$(date +%s)" -ge "$_deadline" ]; then
      echo "!!! multinode: no request running on${_idle} after ${_wait}s; opening the window anyway" >&2
      return 0
    fi
    sleep 1
  done
}

# The profiler window in seconds. ATOM keeps the size guard adapters/atom.sh applies on one
# node (ATOM_PROFILE_WINDOW_MAX_SEC, default 6): with ATOM_PROFILER_MORE every rank buffers its
# whole window in host RAM and exports it at /stop_profile, and a long window on a decode engine
# has run a node out of memory.
_mn_window_s() {
  local _w="${PROFILE_WINDOW_SEC:-20}" _max="${ATOM_PROFILE_WINDOW_MAX_SEC:-6}"
  if [ "${BACKEND:-}" = "atom" ] && [ "$_w" -gt "$_max" ] 2>/dev/null; then
    echo ">>> multinode: clamping the ATOM profile window ${_w}->${_max}s" \
         "(set ATOM_PROFILE_WINDOW_MAX_SEC to override)" >&2
    _w="$_max"
  fi
  echo "$_w"
}

# pd_disagg window: both engines are opened first and closed
# together, so their GPU-time totals describe the same interval. Prints role=url
# for every engine that opened one. Payload knobs read the backend adapter's env names.
_mn_pd_window() {
  local _acts="${SGLANG_PROFILE_ACTIVITIES:-[\"CPU\",\"GPU\"]}"
  local _stack="${SGLANG_PROFILE_WITH_STACK:-false}" _role _url _windowed="" _stop_rc
  _mn_wait_load
  # One directory per engine: both number their ranks TP-0..N.
  while IFS='=' read -r _role _url; do
    [ -n "$_url" ] || continue
    mkdir -p "$PROFILE_DIR/$_role"
    # ATOM takes no request body: its output dir is fixed at launch (mn.py gives each role its
    # own ATOM_TORCH_PROFILER_DIR) and the window is closed by /stop_profile, not by a step count.
    local _body=(-H 'Content-Type: application/json' -d "{\"output_dir\":\"${PROFILE_DIR}/${_role}\",\"num_steps\":${PROFILE_NUM_STEPS},\"record_shapes\":true,\"with_stack\":${_stack},\"activities\":${_acts}}")
    [ "${BACKEND:-}" = "atom" ] && _body=()
    if curl -sf -X POST "${_url}/start_profile" ${_body[@]+"${_body[@]}"} >/dev/null 2>&1; then
      _windowed="${_windowed}${_role}=${_url}"$'\n'
    else
      echo "!!! multinode: /start_profile failed on the $_role engine ($_url)" >&2
    fi
  done <<< "$_MN_PD_ENGINES"
  [ -n "$_windowed" ] || return 1
  # Bounded by TIME and closed explicitly: num_steps counts forward steps, and
  # decode runs ~10x more of them than prefill, so prefill's window would still
  # be open at teardown and write nothing.
  sleep "$(_mn_window_s)"
  # Bounded: a wedged scheduler never answers /stop_profile. Closed on every engine at once:
  # ATOM answers /stop_profile only after its export, so closing one engine after the other
  # keeps the later engine's window open for the whole export of the first.
  local _stops=() _pid
  while IFS='=' read -r _role _url; do
    [ -n "$_url" ] || continue
    (
      _stop_rc=0
      curl -sf -m "$_MN_STOP_PROFILE_TIMEOUT_S" -X POST "${_url}/stop_profile" \
        >/dev/null 2>&1 || _stop_rc=$?
      if [ "$_stop_rc" -eq 28 ]; then
        echo "!!! multinode: the $_role engine did not answer /stop_profile within" \
             "${_MN_STOP_PROFILE_TIMEOUT_S}s; its traces will be missing" >&2
      elif [ "$_stop_rc" -ne 0 ]; then
        echo ">>> multinode: the $_role engine had already closed its window" >&2
      fi
    ) &
    _stops+=("$!")
  done <<< "$_windowed"
  for _pid in "${_stops[@]}"; do wait "$_pid"; done
  printf '%s' "$_windowed"
}

# A field of the pd record's replica-0 engine of a role (mn_launch.json).
_mn_engine() {
  python3 -c 'import json,sys;e=(json.load(open(sys.argv[1])).get("pd") or {}).get("engines") or [];print(next((x.get(sys.argv[3]) or "" for x in e if x.get("role")==sys.argv[2] and not x.get("replica")),""))' \
    "${OUT_DIR:-.}/mn_launch.json" "$1" "$2" 2>/dev/null
}

# adapter_probe_args <phase> <point dir> — serving_probe.py's flags (bench_e2e.sh
# PROFILE_PROBE_POINTS). Requests go to the client port (the LB on pd_disagg, which
# proxies no profiler); the window opens on the engine that runs the point's phase.
# Occupancy: that engine's /metrics (adapter_launch gave the probe leg --enable-metrics).
adapter_probe_args() {
  local _url="$BASE_URL" _dir="$2" _ranks="$TP" _role
  if [ "$_MN_TOPOLOGY" = "pd_disagg" ]; then
    _role=decode; [ "$1" = "PREFILL" ] && _role=prefill
    _url="$(printf '%s\n' "$_MN_PD_ENGINES" | sed -n "s/^$_role=//p" | head -n1)"
    _ranks="$(_mn_engine "$_role" tp)"
    _dir="$2/$_role"
  fi
  if [ -z "$_url" ] || [ -z "$_ranks" ]; then
    echo "!!! multinode: no ${_role:-master} engine url/tp for a $1 probe" \
         "(${OUT_DIR:-.}/mn_launch.json)" >&2
    return 1
  fi
  printf '%s\n' --base-url "$BASE_URL" --profile-url "$_url" \
    --mode multinode --trace-dir "$_dir" --expect-traces "$_ranks" --record-shapes \
    --with-stack "${SGLANG_PROFILE_WITH_STACK:-false}"
  # vllm writes into the profiler dir mn.py launched the engine with, named by the point.
  [ "${BACKEND:-}" = vllm ] && printf '%s\n' --framework vllm \
    --profiler-root "$PROFILE_DIR${_role:+/$_role}" --served-model \
    "$(curl -sf -m 30 "$_url/v1/models" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')"
  # ATOM writes every window into the dir mn.py launched the engine with (<profile>/<role>);
  # the probe links each point's new files out of it. No step counter: the decode window is a
  # short timed one, so each generation must outlast it (no request turns over inside).
  [ "${BACKEND:-}" = atom ] && printf '%s\n' --framework atom \
    --profiler-root "$PROFILE_DIR${_role:+/$_role}" --decode-tokens "${ATOM_PROBE_DECODE_TOKENS:-1024}" --served-model \
    "$(curl -sf -m 30 "$_url/v1/models" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')"
  return 0
}

# adapter_probe_after <phase> <point dir> — the rank-set report of the window the probe
# opened; pd_disagg also writes that engine's ranks/mn_trace_roles.json for pd-mass.
adapter_probe_after() {
  local _ranks="$TP" _role=""
  if [ "$_MN_TOPOLOGY" = "pd_disagg" ]; then
    _role=decode; [ "$1" = "PREFILL" ] && _role=prefill
    _ranks="$(_mn_engine "$_role" tp)"
  fi
  python3 "$_MN_TRACES" trace-gate --profile-dir "$2" --expect-ranks "${_ranks:-$TP}" \
    --nodes "$_MN_NNODES" \
    ${_role:+--launch-json "${OUT_DIR:-.}/mn_launch.json" --role "$_role"}
}

# adapter_profile_window: the backend's version returns on ONE new trace; here
# every rank's trace must finish flushing before the gate runs.
adapter_profile_window() {
  local _expect="$TP"
  local _before _after _deadline _depth=1 _windowed=""
  [ "$_MN_TOPOLOGY" = "pd_disagg" ] && _depth=2
  # ATOM: <profile>/<role>/rank_<N>/<trace>, one directory deeper than sglang's.
  [ "${BACKEND:-}" = "atom" ] && _depth=$(( _depth + 1 ))
  _mn_traces() { find "$PROFILE_DIR" -maxdepth "$_depth" -name '*.trace.json*' "$@" 2>/dev/null; }
  _before=$(_mn_traces | wc -l)

  if [ "$_MN_TOPOLOGY" = "pd_disagg" ]; then
    _windowed="$(_mn_pd_window)"
    if [ -z "$_windowed" ]; then
      echo "!!! multinode: no engine accepted a profiler window" >&2
      return 1
    fi
    # Each engine has its own TP; count only the engines that opened a window.
    local _etp=0 _r
    for _r in $(echo "$_windowed" | cut -d= -f1); do _etp=$(( _etp + $(_mn_engine "$_r" tp || true) + 0 )); done
    [ "$_etp" -gt 0 ] && _expect="$_etp"
    echo ">>> multinode: profiler window closed on $(grep -c = <<< "$_windowed") engine(s);" \
         "expecting $_expect rank trace(s)"
  else
    adapter_profile_window_native || {
      echo "!!! multinode: the profiler window failed on the master rank" >&2
      return 1
    }
  fi

  # Done = every expected file non-empty AND the byte total quiet for
  # _MN_TRACE_SETTLE_S: torch creates each file before streaming into it.
  local _settle="$_MN_TRACE_SETTLE_S" _quiet="$_MN_TRACE_QUIET_S"
  local _interval=5 _bytes _last_bytes=-1 _stable=0 _nochange=0
  _deadline=$(( $(date +%s) + _MN_TRACE_TIMEOUT_S ))
  while [ "$(date +%s)" -lt "$_deadline" ]; do
    _after=$(_mn_traces -size +1c | wc -l)
    _bytes=$(_mn_traces -printf '%s\n' | awk '{s+=$1} END {print s+0}')
    if [ "$_bytes" != "$_last_bytes" ]; then
      _last_bytes="$_bytes"; _stable=0; _nochange=0
    else
      _stable=$(( _stable + _interval )); _nochange=$(( _nochange + _interval ))
    fi
    if [ "$(( _after - _before ))" -ge "$_expect" ] && [ "$_stable" -ge "$_settle" ]; then
      break
    fi
    # Quiet but incomplete: a rank died. Let the gate describe what is there.
    if [ "$_nochange" -ge "$_quiet" ]; then
      echo "!!! multinode: $(( _after - _before ))/$_expect trace(s) and no new" \
           "bytes for ${_quiet}s ($_bytes bytes total); giving up on the rest" >&2
      break
    fi
    sleep "$_interval"
  done
  _after=$(_mn_traces -size +1c | wc -l)
  echo ">>> multinode: $(( _after - _before ))/$_expect rank trace(s) landed in" \
       "$PROFILE_DIR ($(( ${_last_bytes:-0} / 1048576 )) MiB total," \
       "quiet for ${_stable}s)"

  local _launch_json="${OUT_DIR:-.}/mn_launch.json"
  [ "$_MN_TOPOLOGY" = "pd_disagg" ] && [ -f "$_launch_json" ] || _launch_json=""
  PROFILE_DIR="$PROFILE_DIR" TP="$TP" \
    python3 "$_MN_TRACES" trace-gate \
      --profile-dir "$PROFILE_DIR" --expect-ranks "$_expect" \
      --nodes "$_MN_NNODES" \
      ${_launch_json:+--launch-json "$_launch_json" --window-s "$(_mn_window_s 2>/dev/null)"}
  local _rc=$?
  # Non-fatal: a partial set still ranks; the verdict is on disk.
  if [ "$_rc" -ne 0 ]; then
    echo "!!! multinode: the trace set did NOT pass the gate; see" \
         "$PROFILE_DIR/ranks/mn_trace_report.json before trusting the Top-N." >&2
  fi
  # Except an engine that ran nothing in the window: its share would have to come from
  # another window, and the two would not describe one interval. Re-capture instead.
  local _idle_engines
  _idle_engines="$(python3 -c 'import json,sys;print(" ".join(r["role"] for r in json.load(open(sys.argv[1]))["roles"] if r.get("ranks") and not r.get("kernel_events")))' \
                   "$PROFILE_DIR/ranks/mn_trace_roles.json" 2>/dev/null)"
  if [ -n "$_idle_engines" ]; then
    echo "!!! multinode: the $_idle_engines engine(s) ran no GPU kernel in the window; re-capture" \
         "(longer PROFILE_WINDOW_SEC, more load) rather than splice windows" >&2
    return 1
  fi
  [ "$(( _after - _before ))" -gt 0 ]
}

# pd_disagg: the router answers /health before any worker is reachable, so the LB
# AND every engine replica must answer. An engine answering is not yet one the router
# routes to (sglang's router activates it seconds later), so a router serving /readiness
# must report a prefill AND a decode: 503 (or no answer) waits; 404 is a router without it.
# /readiness goes first: it only reads the router's registry, while an sglang engine's
# /health runs a one-token generation, so engines are asked only once the router is ready.
if [ "$_MN_TOPOLOGY" = "pd_disagg" ]; then
  adapter_health() {
    local _url _code
    curl -sf "${BASE_URL}/health" >/dev/null 2>&1 || return 1
    _code=$(curl -s -o /dev/null -w '%{http_code}' --max-time "$_MN_PD_HEALTH_TIMEOUT_S" "${BASE_URL}/readiness")
    case "$_code" in 503|000) return 1 ;; esac
    printf '%s\n' "${_MN_PD_HEALTH:-}" | while read -r _url; do
      [ -n "$_url" ] || continue
      curl -sf --max-time "$_MN_PD_HEALTH_TIMEOUT_S" "${_url}/health" \
        >/dev/null 2>&1 || exit 1
    done
  }
fi

adapter_launch() {
  local _out_dir="${OUT_DIR:-$(pwd)}"
  # Both logs stay OUT of $LOG: bench_e2e.sh greps and size-watches it.
  local _launchlog="$_out_dir/mn_launch.log"
  local _suplog="$_out_dir/mn_supervisor.log"
  # Lease every card of every pinned node (a provided script picks its own cards) through
  # the files `mn.py exec --gpu` leases, so no GEAK kernel task runs on a card this leg serves
  # from. The fds stay open in this shell (and the supervisor) until the leg ends.
  local _lease _fd
  if [ -z "$_MN_LEASES" ]; then
    echo "!!! multinode launcher: the pin $_MN_STATE lists no cards; re-run mn.py check." >&2
    return 2
  fi
  while IFS= read -r _lease; do
    exec {_fd}>"$_lease"
    flock -n "$_fd" && continue
    echo ">>> multinode launcher: waiting for $(basename "$_lease" .lock), leased by a GEAK kernel task"
    flock -w "${SERVING_LOCK_WAIT:-7200}" "$_fd" || {
      echo "!!! multinode launcher: $(basename "$_lease" .lock) still leased after ${SERVING_LOCK_WAIT:-7200}s" >&2
      return 2
    }
  done <<< "$_MN_LEASES"
  # sglang serves /metrics only with --enable-metrics (a provided script gets it through
  # EXTRA_SERVER_ARGS like any accepted flag); the probe then reads the engine, not a log
  # the shared mount delays.
  local _extra="${EXTRA_SERVER_ARGS:-}"
  if [ -n "${PROFILE_PROBE_POINTS:-}" ] && [ "${BACKEND:-sglang}" = "sglang" ]; then
    _extra="$_extra --enable-metrics"
    echo ">>> multinode launcher: probe leg, engines add --enable-metrics (occupancy from /metrics)"
  fi
  echo ">>> multinode launcher: starting $(basename "$_MN_STATE") topology; launch log: $_launchlog"
  ( cd "$_MN_DIR" && EXTRA_SERVER_ARGS="$_extra" python3 mn.py launch ) >> "$_launchlog" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "!!! multinode launcher: launch failed (rc=$rc). Last launch log:" >&2
    tail -n 60 "$_launchlog" >&2 2>/dev/null || true
    echo "!!! multinode launcher: last rank0 log:" >&2
    tail -n 40 "$LOG" >&2 2>/dev/null || true
    return 2
  fi
  grep -E '^>>> multinode (rank|:)' "$_launchlog" 2>/dev/null | tail -n 8 || true

  # The supervisor is the pid bench_e2e.sh owns; its TERM handler reaps the ranks.
  ${SERVER_LAUNCH_PREFIX:-} env \
    OUT_DIR="$_out_dir" \
    PYTHONPATH="$_MN_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    PYTHONUNBUFFERED=1 \
    python3 "$_MN_DIR/mn.py" supervise >> "$_suplog" 2>&1 &
  SERVER_PID=$!

  # A supervisor that died on import must not be handed over as a live server.
  sleep 2
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "!!! multinode launcher: the supervisor exited immediately; see $_suplog" >&2
    tail -n 30 "$_suplog" >&2 2>/dev/null || true
    echo "!!! The ranks may be RUNNING but unsupervised. Reaping them now." >&2
    python3 "$_MN_DIR/mn.py" stop "$_out_dir" >&2 2>&1 || true
    SERVER_PID=""
    return 2
  fi
  echo ">>> multinode launcher: ranks spawned, supervisor pid $SERVER_PID," \
       "endpoint $BASE_URL (cold start is minutes; the health loop decides)."
}
