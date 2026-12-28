#!/usr/bin/env python3
"""``mkut.py lint`` / ``mkut.py run`` (UNPINNED method tool; moved verbatim from the pinned mkut.py, MKSLIM-J8).

  lint  --task T                                       CPU: family, hook lint, cases.json, controls
  run   --task T --gpu-ids G [--from STEP | --only STEP]   capture generate smoke controls static (advisory)

The steps an author runs to build and pin a task (``run/freeze_status.json``; ``generate`` writes meta.hooks /
meta.judge / meta.integrity, ``controls`` records the per-control strengths into meta). Decides no verdict: the
verdict is ``verdict/ut.json``, written only by ``mkut.py verify ut`` on a locked snapshot, which re-checks every pin
and record these steps write. ``mkut.py lint`` / ``run`` dispatch here (same arguments); ``_controls`` is the
GPU-leased child of ``run --only controls``.
"""
import ast
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")
# module resolution as when this code ran inside mkut.py (sys.path[0] = layer/, then judge/)
if sys.path and os.path.abspath(sys.path[0] or ".") == os.path.dirname(os.path.abspath(__file__)):
    sys.path[0] = LAYER
sys.path.insert(0, JUDGE)
import cold_verify as CV  # noqa: E402

STEPS = ("capture", "generate", "smoke", "controls", "static")
PINS = ("unittest.py", "mk_ut", "layer_hooks.py", "hooks", "cases.json", "reference_io", "facts", "layer_weights")
FACTS_FLOOR = ("framework", "checkpoint", "kv", "layer")


def _json(p, d=None):
    return CV._json(p, d)


def _w(p, obj):
    CV.write_json_atomic(p, obj)


def _meta(task):
    return _json(os.path.join(task, "meta.json"), {}) or {}


def _locked(cmd, gpu_ids):
    if os.environ.get("GEAK_GPU_LEASE_ACTIVE") == "1":
        return cmd
    return ["bash", CV.GPU_LOCK, f"group:{gpu_ids}", "--"] + cmd


def _env(meta, gpu_ids):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HIP_VISIBLE_DEVICES=str(gpu_ids))
    env.setdefault("GEAK_GPU_RUN_TIMEOUT", CV.RUN_TIMEOUT_DEFAULT)   # gpu_lock.sh group: default kill is 900 s
    env.update({str(k): str(v) for k, v in ((meta.get("regime") or {}).get("env") or {}).items()})
    return env


def _sh(cmd, env, cwd, log):
    with open(log, "w") as fh:
        p = subprocess.run(cmd, env=env, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    with open(log) as fh:
        return p.returncode, fh.read()


def lint(task):
    import family
    meta = _meta(task)
    probs = []
    try:
        fam = family.load_family(os.path.join(task, "run", "family.json"))
    except family.FamilyError as e:
        return [f"family: {p}" for p in e.problems]
    probs += family.lint_hooks(task, meta, fam)
    iface = _json(os.path.join(task, "run", "layer_iface.json"))
    if iface:
        probs += family.resolve_instance(fam, iface)
    try:
        import ut_gates
        probs += ut_gates.manifest_problems(task, meta)
    except (ImportError, AttributeError) as e:
        probs.append(f"TOOL_BUG: ut_gates.manifest_problems unavailable ({e})")
    return probs


def _hooks_record(task):
    p = os.path.join(task, "layer_hooks.py")
    tree = ast.parse(open(p).read())
    return {"module": "layer_hooks.py", "sha256": CV.sha256_file(p),
            "entries": sorted(n.name for n in tree.body if isinstance(n, ast.FunctionDef))}


def step(task, name, gpu_ids, log):
    meta = _meta(task)
    py = [sys.executable, "-B"]
    if name == "capture":
        rc, text = _sh(_locked(py + [os.path.join(task, "mk_ut", "synth_ref.py"), "build", "--task", task, "--force"],
                               gpu_ids), _env(meta, gpu_ids), task, log)
        miss = [f for f in FACTS_FLOOR if not os.path.isfile(os.path.join(task, "facts", f + ".json"))]
        return (rc == 0 and not miss), (f"synth_ref build rc {rc}; facts missing {miss}" if rc or miss else "built")
    if name == "generate":
        import integrity
        meta["hooks"] = _hooks_record(task)
        meta["judge"] = {"ut_manifest_sha": CV.manifest_sha(), "mk_ut_sha": CV.tree_sha(os.path.join(task, "mk_ut"))}
        meta["integrity"] = integrity.pin(task, [r for r in PINS if os.path.exists(os.path.join(task, r))])
        _w(os.path.join(task, "meta.json"), meta)
        probs = lint(task)
        return not probs, "; ".join(probs[:10]) or "pinned"
    if name == "smoke":
        import ut_gates
        rc, text = _sh(_locked(py + ["unittest.py", "--timing-mode", "stub"], gpu_ids), _env(meta, gpu_ids), task, log)
        ok, why = ut_gates.smoke_verdict(text, meta.get("tol"), regime=meta.get("regime"))
        if ok and rc:
            ok, why = False, f"unittest exit {rc}"
        if ok:
            meta.setdefault("numerics", {})["baseline_noise"] = ut_gates.baseline_noise(text)
            _w(os.path.join(task, "meta.json"), meta)
        return ok, why or "PASS"
    if name == "controls":
        rc, text = _sh(_locked(py + [os.path.abspath(__file__), "_controls", "--task", task, "--gpu-ids", str(gpu_ids)],
                               gpu_ids), _env(meta, gpu_ids), task, log)
        return rc == 0, text.strip().splitlines()[-1] if text.strip() else f"rc {rc}"
    import ut_gates
    rep = ut_gates.Report()
    ut_gates.run_static(task, meta, rep, ut_gates.graph_regime(task, meta))
    return rep.ok, "; ".join(rep.errors[:10]) or "PASS"


def controls_record(task, gpu_ids):
    """run --step controls: every control on the stub, recorded into meta (advisory; never a verdict)."""
    import controls
    import ut_gates
    meta = _meta(task)
    rep = ut_gates.Report()
    # MKDRAFT5-2: the author's step may re-record a CHANGED control set (controls.rerecord_problems; an unchanged
    # set is still held to same_caught_set); the cold verify never passes rerecord
    ut_gates.run_gpu(task, meta, rep, graph=ut_gates.graph_regime(task, meta),
                     controls=controls.default_controls(task, meta), gpu_ids=gpu_ids, rerecord=True)
    if rep.ok:
        controls.record_task_controls(task, rep, into="meta")
    print("\n".join(f"[mkut] ERROR {e}" for e in rep.errors))
    print(f"CONTROLS_RECORD: {'PASS' if rep.ok else 'FAIL'} ({len(rep.errors)} errors)")
    return 0 if rep.ok else 1


def run(task, gpu_ids, frm=None, only=None):
    st_path = os.path.join(task, "run", "freeze_status.json")
    st = _json(st_path, {}) or {}
    todo = [only] if only else list(STEPS[STEPS.index(frm):] if frm else STEPS)
    for s in STEPS[STEPS.index(todo[0]):]:
        st.pop(s, None)
    for s in todo:
        t0 = time.time()
        log = os.path.join(task, "run", f"{s}.log")
        try:
            ok, why = step(task, s, gpu_ids, log)
        except Exception as exc:  # noqa: BLE001
            ok, why = False, f"{type(exc).__name__}: {exc}"
        st[s] = {"ok": ok, "detail": str(why)[:4000], "seconds": round(time.time() - t0, 1),
                 "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "log": os.path.relpath(log, task)}
        _w(st_path, st)
        print(f"[mkut] step {s}: {'ok' if ok else 'FAIL'} {str(why)[:600]}", flush=True)
        if not ok:
            return 1
    return 0


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(prog="mkut.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("lint", "_controls", "run"):
        q = sub.add_parser(c)
        q.add_argument("--task", required=True)
        if c in ("_controls", "run"):
            q.add_argument("--gpu-ids", required=True)
        if c == "run":
            g = q.add_mutually_exclusive_group()
            g.add_argument("--from", dest="frm", choices=STEPS)
            g.add_argument("--only", choices=STEPS)
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    if a.cmd == "lint":
        probs = lint(task)
        print("\n".join(probs) or "LINT: clean")
        return 1 if probs else 0
    if a.cmd == "_controls":
        return controls_record(task, a.gpu_ids)
    return run(task, a.gpu_ids, a.frm, a.only)


if __name__ == "__main__":
    sys.exit(main())
