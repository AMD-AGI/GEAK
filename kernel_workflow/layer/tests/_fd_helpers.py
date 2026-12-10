"""Shared by the test_freeze_docker*.py files: import the freeze_docker package (kernel_workflow/layer/freeze_docker)
even when another test put ``scripts/`` (which holds the ``freeze_docker.py`` wrapper) first on sys.path, and build
a fake GEAK source repo whose harness scripts simulate the freeze failures (CPU only)."""

import importlib
import os
import shutil
import subprocess
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
PKG = os.path.join(LAYER, "freeze_docker")


def load():
    mod = sys.modules.get("freeze_docker")
    if mod is not None and os.path.dirname(getattr(mod, "__file__", "") or "") != PKG:
        for k in [k for k in sys.modules if k == "freeze_docker" or k.startswith("freeze_docker.")]:
            del sys.modules[k]
    if sys.path[:1] != [LAYER]:
        sys.path.insert(0, LAYER)
    return importlib.import_module("freeze_docker")


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                           "commit.gpgsign=false"] + list(args), check=True, capture_output=True, text=True).stdout


FAKE_FREEZE_LAYER = r'''
# init accepts "--deploy-regime" (A3; the marker line HarnessCaps reads)
import json, os, sys
STEPS = ("scaffold", "capture", "generate", "pin", "smoke", "controls", "static")
HERE = os.path.dirname(os.path.abspath(__file__))

def jw(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        json.dump(o, fh)

def main(argv):
    flags = []
    if "--" in argv:
        i = argv.index("--"); argv, flags = argv[:i], argv[i + 1:]
    cmd = argv[0]
    a = {}
    env = {}
    i = 1
    while i < len(argv):
        k = argv[i]
        if k == "--env":
            kk, v = argv[i + 1].split("=", 1); env[kk] = v; i += 2
        elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            a[k] = argv[i + 1]; i += 2
        else:
            a[k] = True; i += 1
    task = a["--task"]
    if cmd == "init":
        jw(os.path.join(task, "freeze_spec.json"), {"kind": a["--kind"], "index": int(a["--index"]),
            "prefix": a.get("--prefix", ""), "env": env, "serve_flags": flags, "tol": 0.02,
            "contexts": [int(x) for x in a["--contexts"].split(",")], "gpu_lock": a["--gpu-lock"],
            "framework": {"name": a.get("--framework") or "vllm"},
            "deploy_regime": json.loads(a["--deploy" + "-regime"]) if "--deploy" + "-regime" in a
            else {"serve_flags": flags, "env": env}})
        print("init ok")
        return 0
    spec = json.load(open(os.path.join(task, "freeze_spec.json")))
    eval_dir = os.path.dirname(os.path.dirname(task))
    kind = spec["kind"]
    sp = os.path.join(task, "freeze_status.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {}
    start = a.get("--from")
    if start:
        for s in STEPS[STEPS.index(start):]:
            st.pop(s, None)
    e = spec["env"]
    bug = os.environ.get("FAKE_HARNESS_BUG") and not os.path.exists(os.path.join(HERE, "bugfix.txt"))
    def fail(step, detail, out):
        with open(os.path.join(eval_dir, f"{step}_{kind}.out"), "w") as fh:
            fh.write(out)
        st[step] = {"ok": False, "seconds": 1.0, "detail": detail, "at": "t"}
        jw(sp, st)
        jw(os.path.join(task, "run", "RETURN.json"), {"status": "failed"})
        print(f"[freeze_layer] {step}: FAIL {detail}")
        return 1
    for step in STEPS:
        if st.get(step, {}).get("ok"):
            continue
        if step == "scaffold" and bug:
            return fail(step, "ImportError: cannot import name 'thing'",
                        "Traceback (most recent call last):\nImportError: cannot import name 'thing' from 'harness_lib'\n")
        if step == "capture":
            if spec["prefix"] != "language_model.model.layers.4":
                return fail(step, "KeyError: 'layer weights do not match: missing=[\"self_attn.f_a_proj.weight_scale_inv\"] unexpected=[]'",
                            "Traceback (most recent call last):\nKeyError: \"layer weights do not match: missing=['self_attn.f_a_proj.weight_scale_inv'] unexpected=[]\"\n")
            t = int(os.environ.get("MK_SYNTH_REF_TIMEOUT") or 3600)
            if t < 3600:     # a real capture of the pruned TP4 model takes ~1 h: anything below the default fails
                return fail(step, "synth_ref build exit 1: see out",
                            f"Traceback (most recent call last):\nTimeoutError: pool synth_ref: build exceeded {t}s\n")
        if step == "smoke":
            noise = None
            if e.get("VLLM_ROCM_USE_AITER_MOE") != "0":
                noise = 60.99
            elif e.get("VLLM_ROCM_USE_AITER_LINEAR") != "0":
                noise = 0.031
            elif "--no-enable-prefix-caching" not in flags_of(spec):
                return fail(step, "UT_HARNESS_INCOMPLETE: native refs: eager max_rel_err null",
                            "UT_HARNESS_INCOMPLETE: native refs: eager max_rel_err null\n")
            elif e.get("MK_SORTED_MOE_TOPK") != "1":
                noise = 0.00719
            if noise is not None:
                return fail(step, f"BASELINE_NOISE max_rel_err {noise} is not well below tol 0.02: the native path is nondeterministic",
                            "CORRECTNESS: PASS\nBASELINE_NOISE: " + json.dumps({"max_rel_err": noise, "cases": 96, "tol": 0.02}) + "\n")
            with open(os.path.join(eval_dir, f"smoke_{kind}.out"), "w") as fh:
                fh.write("CORRECTNESS: PASS\nBASELINE_NOISE: {\"max_rel_err\": 0.0, \"cases\": 96, \"tol\": 0.02}\n")
        st[step] = {"ok": True, "seconds": 0.1, "detail": "", "at": "t"}
        jw(sp, st)
        print(f"[freeze_layer] {step}: ok")
    jw(os.path.join(task, "run", "RETURN.json"), {"status": "frozen"})
    print("FREEZE_LAYER: DONE")
    return 0

def flags_of(spec):
    return spec.get("serve_flags") or []

sys.exit(main(sys.argv[1:]))
'''

FAKE_VERIFY = r'''
import sys
print("FREEZE_VERIFY: PASS (0 errors) report=/dev/null")
'''

FAKE_PLAN = r'''
import json, os, sys
argv = sys.argv[1:]
if argv[:1] == ["from-kf"]:
    # from-kf (no overrides): the spec from the pack's meta.json, --prefix / --index when given
    pack, opts = argv[1], {}
    for i, k in enumerate(argv[2:]):
        if k.startswith("--") and 2 + i + 1 < len(argv):
            opts[k] = argv[2 + i + 1]
    meta = json.load(open(os.path.join(pack, "meta.json")))
    spec = {"kind": opts.get("--kind") or meta["layer_kind"],
            "index": int(opts.get("--index") or meta["representative_index"]), "prefix": opts.get("--prefix", ""),
            "env": dict(meta["regime"]["env"]), "serve_flags": list(meta["regime"]["serve_flags"]), "tol": 0.02,
            "contexts": meta["context_buckets"], "gpu_lock": opts["--gpu-lock"],
            "framework": {"name": meta.get("framework", "vllm")},
            "kf": {"deploy_regime": meta["regime"]}, "deploy_regime": meta["regime"]}
    os.makedirs(os.path.dirname(opts["--out"]), exist_ok=True)
    json.dump(spec, open(opts["--out"], "w"))
    print("from-kf ok")
    sys.exit(0)
ev = argv[argv.index("--eval-dir") + 1]
os.makedirs(ev, exist_ok=True)
json.dump({"framework": {"name": "vllm", "commit": "abc"}, "device": {"gfx": "gfx942"},
           "layer_class": "vllm.fake:Layer"}, open(os.path.join(ev, "plan_draft.json"), "w"))
print("plan ok")
'''

FAKE_GPU_LOCK = "#!/bin/bash\nshift\nexec \"$@\"\n"


def fake_source(root, with_pkg=True, deploy_regime=True):
    """A git repo laid out like GEAK with the fake harness (and a copy of the real freeze_docker package);
    ``deploy_regime=False``: a pre-A3 init without ``--deploy-regime``."""
    src = os.path.join(root, "geak_src")
    scripts = os.path.join(src, "kernel_workflow", "layer", "scripts")
    os.makedirs(scripts)
    os.makedirs(os.path.join(src, "kernel_workflow", "scripts"))
    for name, body in (("freeze_layer.py", FAKE_FREEZE_LAYER), ("verify_freeze.py", FAKE_VERIFY),
                       ("freeze_plan.py", FAKE_PLAN)):
        if not deploy_regime:
            body = body.replace('# init accepts "--deploy-regime" (A3; the marker line HarnessCaps reads)', "")
        with open(os.path.join(scripts, name), "w") as fh:
            fh.write(textwrap.dedent(body))
    with open(os.path.join(src, "kernel_workflow", "scripts", "gpu_lock.sh"), "w") as fh:
        fh.write(FAKE_GPU_LOCK)
    if with_pkg:
        shutil.copytree(PKG, os.path.join(src, "kernel_workflow", "layer", "freeze_docker"),
                        ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["git", "init", "-q", src], check=True)
    git(src, "add", "-A")
    git(src, "commit", "-q", "-m", "base")
    return src


def fake_pack(root, index=4, env=None, serve_flags=None, framework="vllm"):
    """A minimal KF L4 info pack (meta.json only) for the fake from-kf."""
    import json
    p = os.path.join(root, "pack")
    os.makedirs(p)
    with open(os.path.join(p, "meta.json"), "w") as fh:
        json.dump({"layer_kind": "kda_moe", "representative_index": index, "context_buckets": [1024, 20480],
                   "framework": framework,
                   "regime": {"env": env if env is not None else {"VLLM_ROCM_USE_AITER": "1"},
                              "serve_flags": serve_flags if serve_flags is not None else
                              ["--tensor-parallel-size", "4", "--max-model-len", "139264"]}}, fh)
    return p


def fake_model(root, prefix="model.language_model", index=4, arch="Glm5NextForConditionalGeneration"):
    import json
    m = os.path.join(root, "model")
    os.makedirs(m)
    names = {f"{prefix}.layers.{i}.{w}": "model-00001.safetensors" for i in range(6)
             for w in ("input_layernorm.weight", "mlp.experts.0.down_proj.weight_scale_inv")}
    names["lm_head.weight"] = "model-00001.safetensors"
    with open(os.path.join(m, "model.safetensors.index.json"), "w") as fh:
        json.dump({"weight_map": names}, fh)
    with open(os.path.join(m, "config.json"), "w") as fh:
        json.dump({"architectures": [arch], "n_routed_experts": 64}, fh)
    return m
