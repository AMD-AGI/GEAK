#!/usr/bin/env python3
"""mkut.py -- the thin CLI of the layer UT (kernel-ut layer path). No rule lives here.  # new: cli.md

  scaffold --task T --family F --target mod:Cls --prefix P --model M --kind K --index N --tp TP --tp-groups G
           --contexts C,.. --widths W,.. [--phases decode[,target_verify]] [--framework vllm|sglang] [--env K=V ..]
           [--steps 8] [--ctx-mix C,C,..] [--q-per-req Q] [--verify-num-reqs R,..] [--verify-cases R:C,..]
           [--verify-ctx-mix C,C,..] [--verify-contexts C,..] [--speed-env K=V .. | --deploy-regime JSON]
           [--no-preflight] -- <serve flags>     (method tool: dispatched to layer/tools/scaffold.py, unpinned)
  lint     --task T                       CPU: family, hook lint, cases.json, controls   (method tool: layer/tools/run_ut.py)
  run      --task T --gpu-ids G [--from STEP | --only STEP]    capture generate smoke controls static (advisory; run_ut.py)
  selfcheck | lock ut --task T --gpu-ids G | verify ut --task T --gpu-ids G [--static-only] | explain --task T
  margin   --task COPY --gpu-ids G --out J  Module B calibrate's margin rerun on a scratch COPY (meta.tol = margin tol,
                                          control records popped): static + live ref + stub + task controls + timing;
                                          writes the OLD verify_freeze --out report (M2-1); never writes verdict/
  prune-cache ...                         layer/tools/prune_cache.py
Exit: 0 ok, 1 fail, 2 usage, 3 no_verdict, 4 judge tampered, 5 inputs / env changed (lock / verify).
"""
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
LAYER = os.path.dirname(os.path.abspath(__file__))
JUDGE = os.path.join(LAYER, "judge")
sys.path.insert(0, JUDGE)
import cold_verify as CV  # noqa: E402

def _locked(cmd, gpu_ids):
    if os.environ.get("GEAK_GPU_LEASE_ACTIVE") == "1":
        return cmd
    return ["bash", CV.GPU_LOCK, f"group:{gpu_ids}", "--"] + cmd


# ---- verdict commands ---------------------------------------------------------------------------------------
def _fail(msg):
    print(f"MKUT_ERROR: {msg}")
    return 1


def margin(task, gpu_ids, out, *, verify=None):
    """M2-1 (Module B I-3): the margin rerun of the Contract's calibrate on a scratch COPY of a frozen task (the caller
    wrote meta.tol = margin tol and popped the control records, OLD contract_stage._margin_run). Runs ut_gates.verify
    with no generic control and margin=True (the D-10 freeze ceiling off) and writes ``{**report, no_verdict,
    no_verdict_reason}`` (report = OLD verify_freeze --out: ok, errors, warnings, task_controls, ...). Exit 0 = report
    written, 3 = no_verdict class, 4 = judge tampered, 1 = no report. Runs under the caller's gpu_lock lease, or takes
    one (gpu_lock.sh group:<ids>) when none is active."""
    code, probs, _ = CV.selfcheck()
    if code:
        print("\n".join(probs))
        return code
    if verify is None:
        if os.environ.get("GEAK_GPU_LEASE_ACTIVE") != "1":
            cmd = _locked([sys.executable, "-B", os.path.abspath(__file__), "margin", "--task", task,
                           "--gpu-ids", gpu_ids, "--out", out], gpu_ids)
            return subprocess.call(cmd)
        import ut_gates
        verify = ut_gates.verify
    try:
        body = verify(task, gpu_ids=gpu_ids, controls=[], margin=True)
    except Exception as exc:  # noqa: BLE001 -- a traceback in the judge is a JUDGE_BUG, never a margin verdict
        print(f"MKUT_MARGIN: judge error {type(exc).__name__}: {exc}")
        return 1
    rep = dict(body.get("report") or {})
    rep.update(no_verdict=bool(body.get("no_verdict")), no_verdict_reason=body.get("no_verdict_reason"))
    CV.write_json_atomic(out, rep)
    print("MKUT_MARGIN: " + json.dumps({"ok": rep.get("ok"), "no_verdict": rep["no_verdict"], "out": out}))
    return 3 if rep["no_verdict"] else 0


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    tools = {"scaffold": "scaffold.py", "explain": "explain_ut.py", "lint": "run_ut.py", "run": "run_ut.py",
             "_controls": "run_ut.py"}
    if argv[:1] and argv[0] in tools:    # method tools (MKSLIM-J4 / J5 / J8), same arguments
        tool = tools[argv[0]]
        return subprocess.call([sys.executable, "-B", os.path.join(LAYER, "tools", tool)] + argv)
    serve = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(prog="mkut.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scaffold", add_help=False)
    q = sub.add_parser("margin")
    q.add_argument("--task", required=True)
    q.add_argument("--gpu-ids", required=True)
    q.add_argument("--out", required=True)
    for c in ("lint", "explain", "_controls", "run", "lock", "verify"):
        if c not in ("lock", "verify"):      # dispatched above (help listing only)
            sub.add_parser(c, add_help=False)
            continue
        q = sub.add_parser(c)
        q.add_argument("stage", choices=["ut"])
        q.add_argument("--task", required=True)
        q.add_argument("--gpu-ids", required=True)
        if c == "verify":
            q.add_argument("--static-only", action="store_true")
    sub.add_parser("selfcheck")
    sub.add_parser("prune-cache", add_help=False)
    a, rest = ap.parse_known_args(argv)
    if a.cmd == "prune-cache":
        return subprocess.call([sys.executable, "-B", os.path.join(LAYER, "tools", "prune_cache.py")] + rest + serve)
    if rest:
        ap.error(f"unrecognized arguments: {rest}")
    if a.cmd == "selfcheck":
        return CV.main(["selfcheck"])
    task = os.path.abspath(a.task)
    if a.cmd == "margin":
        return margin(task, a.gpu_ids, os.path.abspath(a.out))
    if a.cmd == "lock":
        import family
        import ut_gates

        def static(t, meta):
            rep = ut_gates.Report()
            ut_gates.run_static(t, meta, rep, ut_gates.graph_regime(t, meta))
            return rep.errors
        try:
            inputs = CV.lock(task, a.gpu_ids, static_check=static, hook_imports=family.hook_task_imports)
        except CV.ColdError as e:
            return _fail(str(e)) and e.code
        print(f"LOCKED: {len(inputs['files'])} files, {len(inputs['dirs'])} dirs -> {task}/verdict/ut.inputs.json")
        return 0
    return CV.main(["verify", "ut", "--task", task, "--gpu-ids", a.gpu_ids] + (["--static-only"] if a.static_only else []))


if __name__ == "__main__":
    sys.exit(main())
