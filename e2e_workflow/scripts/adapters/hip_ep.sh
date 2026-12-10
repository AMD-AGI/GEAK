#!/usr/bin/env bash
# hip-ep (ROCm/hip-ep), the ONNX Runtime execution provider, as a serving backend.
#
# hip-ep is a batch runtime, not a server: onnxruntime-genai's `model_benchmark` loads the model,
# runs the requested repetitions and exits. So there is no process to poll and no endpoint to
# curl -- adapter_launch holds a placeholder the dispatcher can prove and reap, and adapter_health
# is trivially true. One adapter_bench call is one `model_benchmark` process at ISL/OSL; its p50s
# are the canonical row.
#
# The package under test is HIPEP_PKG, so an A/B passes the candidate the way the contract already
# passes backend state: EXTRA_ENV="HIPEP_PKG=<rebuilt package>". HIPEP_THEROCK / HIPEP_SYSROOT /
# HIPEP_TOOLS come from the environment (tools/hip_ep_e2e/README.md).
#
# The win this backend delivers is in prefill, so a run grading it must select the TTFT axis:
# E2E_METRIC=ttft. On the default output-throughput axis a prefill-only gain reads as 0%.

adapter_default_port() { echo 18099; }

adapter_launch() {
  : > "$LOG"
  echo "[hip_ep] batch runtime: no server to launch; holding a placeholder for teardown" >> "$LOG"
  ${SERVER_LAUNCH_PREFIX:-} sleep "${HIPEP_HOLDER_S:-86400}" >> "$LOG" 2>&1 &
  SERVER_PID=$!
  echo "[hip_ep] holder pid $SERVER_PID; package ${HIPEP_PKG:-<from EXTRA_ENV>}" >> "$LOG"
}

adapter_health() { return 0; }

adapter_bench() {
  local nump="$1" maxc="$2" prof="$3"
  local tools="${HIPEP_TOOLS:?HIPEP_TOOLS must point at tools/hip_ep_e2e}"
  # PROF is ignored: hip-ep's kernel trace is taken by kprof.py over its own run, not by a
  # profiler window on a live server (tools/hip_ep_e2e/kprof.py).
  # The dispatcher holds the serving-GPU lock for this whole leg; bench.py must not re-take it.
  env HIPEP_SERVING_LOCK_HELD=1 ${EXTRA_ENV:-} "${HIPEP_PYTHON:-python3}" "$tools/bench.py" run \
    --model "$MODEL" --result "$RESULT_JSONL" --log "$LOG" \
    --isl "${ISL:-1024}" --osl "${OSL:-128}" --reps "${HIPEP_REPS:-3}"
}
