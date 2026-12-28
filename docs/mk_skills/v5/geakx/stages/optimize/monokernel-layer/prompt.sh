#!/usr/bin/env bash
# Build the prompt for one monokernel-layer attempt and write it to $PROMPT_OUT. Called by engine/campaign/worker.sh.
# Modelled on ../geak-kernel-workflow/prompt.sh (same worker interface, stages/optimize/README.md "The prompt.sh interface").
#
# Worker environment: K TASK_DIR KERNEL_SRC KERNEL_SRC_ALL ATTEMPT BEST_SPEEDUP KEEP_THRESHOLD RUN_DIR EVAL_DIR
#                     ATTEMPT_CAP PROMPT_OUT EXTRA_STEER; from the scheduler: GPU_IDS (as wide as meta.required_gpus),
#                     WORK_ROOT, optional GEAK_ROOT (falls back to four levels up from this file), optional BUDGET.
# TASK_DIR is a frozen layer task (kernel-ut layer path, run/requested_kernel.json level L4) with verdict/ut.json ok.
set -euo pipefail

: "${PROMPT_OUT:?PROMPT_OUT}"
: "${TASK_DIR:?TASK_DIR}"
: "${RUN_DIR:?RUN_DIR}"
: "${GPU_IDS:?GPU_IDS}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEAK_ROOT="${GEAK_ROOT:-$(cd "$HERE/../../../.." && pwd)}"
OMNI_SKILL="$GEAK_ROOT/omni/monokernel/SKILL.md"
WORKLOAD_SCRIPTS="${WORKLOAD_SCRIPTS:-$GEAK_ROOT/geakx/engine/campaign}"
MK_ROOT="${WORK_ROOT:?WORK_ROOT}/tools/geak-mk"
LA="$MK_ROOT/kernel_workflow/layer_author"
LA_JS="$LA/layer_author.js"
COLD="$LA/judge/cold_verify.py"
[ -r "$OMNI_SKILL" ] && [ -f "$LA_JS" ] && [ -f "$COLD" ] || {
  echo "[prompt] Prepare $MK_ROOT as described in $OMNI_SKILL before dispatch." >&2
  exit 2
}

BUDGET="${BUDGET:-4}"
ATTEMPT="${ATTEMPT:-1}"
BEST_SPEEDUP="${BEST_SPEEDUP:-1.0}"
KEEP_THRESHOLD="${KEEP_THRESHOLD:-1.045}"
KERNEL_SRC_ALL="${KERNEL_SRC_ALL:-${KERNEL_SRC:-}}"

# Facts from the frozen task; a malformed task is a blocker, not something to guess around.
FACTS="$(python3 -B - "$TASK_DIR" "$GPU_IDS" <<'PY'
import json, os, re, sys
t, gpu_ids = sys.argv[1], sys.argv[2]
ids = lambda raw: sorted(x.strip() for x in str(raw or "").replace("+", ",").split(",") if x.strip())
try:
    m = json.load(open(os.path.join(t, "meta.json")))
    rk = json.load(open(os.path.join(t, "run", "requested_kernel.json")))
    ut = json.load(open(os.path.join(t, "verdict", "ut.json")))
    ui = json.load(open(os.path.join(t, "verdict", "ut.inputs.json")))
except (OSError, ValueError) as exc:
    sys.exit(f"not a readable frozen layer task: {exc}")
if rk.get("level") != "L4":
    sys.exit("not a layer task (run/requested_kernel.json level != L4)")
if ut.get("ok") is not True:
    sys.exit("verdict/ut.json is not ok: the task is not qualified")
need = int(m.get("required_gpus") or rk.get("required_gpu_count") or m.get("tp") or 1)
if len(ids(gpu_ids)) != need:
    sys.exit(f"GPU_IDS={gpu_ids} has {len(ids(gpu_ids))} GPUs; the task needs exactly {need} (one TP group)")
frozen = (ui.get("env") or {}).get("gpu_ids")
if frozen and ids(frozen) != ids(gpu_ids):   # cold_verify.py G-9: speed verdicts only on the frozen group
    sys.exit(f"GPU_IDS={gpu_ids} is not the task's frozen TP group {frozen} (verdict/ut.inputs.json env.gpu_ids)")
kind = re.sub(r"[^A-Za-z0-9_.-]", "_", str(m.get("layer_kind") or "layer"))   # layer_author.js slug()
print(kind, need, ",".join(m.get("phases") or ["decode"]))
PY
)" || { echo "[prompt] $TASK_DIR: blocked (see the reason above)" >&2; exit 2; }
read -r KIND REQ_GPUS PHASES <<<"$FACTS"

WORK="$RUN_DIR/mk/$KIND"            # layer_author.js W = <eval_dir>/mk/<kind>, eval_dir = RUN_DIR

# Where to start: verdict files only. A new Optimize round once the final verdict is ok; otherwise resume
# (layer_author.js picks the first stage whose verdict is missing / not ok / changed).
START_FROM="$(python3 -B - "$WORK" <<'PY'
import json, os, sys
try:
    ok = json.load(open(os.path.join(sys.argv[1], "verdict", "final.json"))).get("ok") is True
except (OSError, ValueError):
    ok = False
print("optimize" if ok else "")
PY
)"
START_LINE="  start_from   = $START_FROM"
[ -n "$START_FROM" ] || START_LINE="  start_from   = (omit: resume from the verdict files)"

# Prior handoff and the verdict ledger of earlier attempts (what was tried and why it failed).
HANDOFF_TXT="$(python3 -B - "$RUN_DIR" "$WORK" <<'PY'
import json, os, sys
run, work = sys.argv[1], sys.argv[2]
def read(p, n):
    try:
        t = open(p, errors="replace").read()
    except OSError:
        return ""
    return t if len(t) <= n else t[:n] + "\n[...truncated, read the file]\n"
h = read(os.path.join(run, "HANDOFF.md"), 6000)
if h.strip():
    print("### Handoff from the previous attempt\n\n" + h)
rows = []
for st in ("contract", "direct", "optimize", "final"):
    try:
        v = json.load(open(os.path.join(work, "verdict", st + ".json")))
    except (OSError, ValueError):
        continue
    probs = "; ".join(str(x) for x in (v.get("problems") or [])[:3])
    extra = f" status={v.get('status')}" if st == "optimize" else ""
    extra += f" accepted_from={v.get('accepted_from')}" if st == "final" else ""
    rows.append(f"  - {st}: ok={v.get('ok')} no_verdict={v.get('no_verdict')}{extra} {probs[:400]}")
if rows:
    print("\n### Verdicts already on disk (computed by the pinned judge; the only evidence that counts)\n")
    print("\n".join(rows))
PY
)"

cat > "$PROMPT_OUT" <<EOF
Build or improve the whole-layer monokernel of one frozen decoder layer with GEAK's monokernel skill.
This is attempt $ATTEMPT; the best speedup kept on this task so far is ${BEST_SPEEDUP}x against the native layer.

Follow "$OMNI_SKILL". Use the prepared checkout "$MK_ROOT" (run both selfchecks first) and its entry point

  $LA_JS

with the Workflow tool, at top level, with:

  workflow_dir = $LA
  task_dir     = $TASK_DIR
  eval_dir     = $RUN_DIR
  gpu_ids      = $GPU_IDS          (one TP group: $REQ_GPUS GPUs; phases: $PHASES)
$START_LINE
  stop_after   = handback
  budget       = $BUDGET
  exp_root     = $EVAL_DIR
  task         = see "Task" below

## Task

Layer kind '$KIND'. Produce one persistent FlyDSL kernel launch per layer call that passes every gate of the direct
verdict, then optimize it and hand it back. All output of the layer author is in $WORK.
${HANDOFF_TXT}

## Four hard rules

1. **The frozen task is immutable.** Nothing under $TASK_DIR outside kernel_src/ may change by a single byte; the
   judge re-hashes the frozen task on every verdict and refuses a changed task (exit 5), and this worker rejects a
   changed unittest.py or meta.json. Your edits live in the direct workspace and the optimize lane under $WORK.
2. **Only a verdict file is a result.** When the workflow returns, run

     python3 -B "$COLD" verify final --work "$WORK" --check-only

   Exit 0 means $WORK/verdict/final.json is ok and still bound to its lock. A log line, a lane's own speedup or a
   progress note is not a result.
3. **blocked is not failed, and neither is ok.** If the layer's hook has no probe sequences for a declared phase,
   or a precondition is missing, report blocked with the reason.
4. **A judge defect is reported, never patched.** Write \`JUDGE_BUG: <file>:<line> <what>\` in
   $WORK/final_report.md and stop; do not edit anything under $MK_ROOT.

## Applying the result

Only after the check in rule 2 exits 0: the judged kernel tree is $WORK/<accepted_from>/installed/kernel_src, with
accepted_from read from $WORK/verdict/final.json (optimize or direct). Its files must all be editable leaves of this
task ($KERNEL_SRC_ALL); otherwise the worker rejects the attempt, so do not apply it: write BLOCKED with the file
list in HANDOFF.md. If they are, replace the task's kernel_src with it:

  python3 "$WORKLOAD_SCRIPTS/source_tree.py" copy "$WORK/<accepted_from>/installed/kernel_src" "$TASK_DIR/kernel_src"

Then run the native check once and record what it prints (CORRECTNESS / GEAK_GEOMEAN_SPEEDUP):

  python3 "$WORKLOAD_SCRIPTS/run_task_entry.py" "$TASK_DIR"

It judges correctness with the frozen meta.json tol, not the contract's layer_tol; if it fails where the final verdict
passed, say so in HANDOFF.md and leave meta.json alone.

## Finishing

The attempt is capped at ${ATTEMPT_CAP:-?}s and timed externally. The workflow installs a kernel only after its
verdict passed and the next attempt resumes from the verdict files, so an interrupted run loses only the unfinished
stage. Before the cap, write HANDOFF.md in $RUN_DIR: what you tried, what each verdict said, what you would try next.
The noise band of the outer measurement is $KEEP_THRESHOLD; the outer worker owns the KEEP decision.
${EXTRA_STEER:-}
EOF

echo "[prompt] attempt $ATTEMPT start_from=${START_FROM:-resume} -> $PROMPT_OUT ($(wc -c < "$PROMPT_OUT") bytes)"
