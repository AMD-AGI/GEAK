"""CPU fakes for the direct gate / probe tests (WP2): a stub ref_lib, a tiny frozen task, a workspace."""
import contextlib
import importlib.util
import json
import math
import os
import shutil
import sys
import types

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LA, "judge")
KUT_JUDGE = os.path.join(os.path.dirname(os.path.dirname(LA)), "e2e_workflow", "knowledge",
                         "kernel_extraction_skills", "kernel-ut", "layer", "judge")
SID = ("qkv", "attn", "moe")


def stub_ref_lib():
    """The OLD contract_stage names the probe judge reads (probe.CS_NAMES), minimal CPU versions."""
    m = types.ModuleType("ref_lib")

    class Session:
        def __init__(self, task):
            self.task = os.path.abspath(task)
            with open(os.path.join(self.task, "meta.json")) as fh:
                self.meta = json.load(fh)
            self.tp = int(self.meta.get("tp") or 1)
            self.ranks = list(range(self.tp))

        def step(self, rank, i):
            return {"args": [], "kwargs": {}, "out": None, "extra": {}, "boundaries": {}}

        def boundary(self, rank, i, name, call=0):
            raise KeyError(name)

        def extra(self, rank, i):
            return {}

    def compare(got, ref, num):
        import torch
        g, r = got.double(), ref.double()
        rms = float(r.pow(2).mean().sqrt()) if r.numel() else 0.0
        err = float(((g - r).abs() / (r.abs() + rms + 1e-30)).max()) if r.numel() else 0.0
        if not math.isfinite(err):
            return False, float("inf")
        return err <= float(num.get("tol", 0.0)), err

    def stage_numerics(stage, name):
        return dict((stage.get("numerics") or {}).get(name) or {"tol": 0.02})

    def load_contract(contract):
        with open(os.path.join(contract, "stages.json")) as fh:
            doc = json.load(fh)
        spec = importlib.util.spec_from_file_location("ref_stages_stub", os.path.join(contract, "ref_stages.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return doc, mod

    def effective_stages(doc):
        return list(doc.get("stages") if isinstance(doc, dict) else doc)

    def name_edges(stages):
        edges, seen = {}, []
        for st in stages:
            for i in st.get("inputs") or []:
                for sid, outs in reversed(seen):
                    if i.get("name") in outs:
                        edges[(st["id"], i["name"])] = (sid, i["name"])
                        break
            seen.append((st["id"], [o.get("name") for o in st.get("outputs") or []]))
        return edges

    def kv_write_layout(kw):
        return dict(kw["layout"])

    def kv_elem_offsets(lay, head, pos, which):
        st = lay["kv_strides"]
        o = head * st["head"] + pos * st["pos"] + (st["v_offset"] if which == "v" else 0)
        return list(range(o, o + (lay["qk"] if which == "k" else lay["v"])))

    for k, v in dict(Session=Session, compare=compare, stage_numerics=stage_numerics, load_contract=load_contract,
                     effective_stages=effective_stages, name_edges=name_edges, kv_write_layout=kv_write_layout,
                     kv_elem_offsets=kv_elem_offsets).items():
        setattr(m, k, v)
    real = getattr(_real_ref_lib(), "phase_scope_problems", None)     # absent before MKDRAFT3-LFIX (fail-before)
    if real is not None:
        m.phase_scope_problems = real
    return m


_REAL = []


def _real_ref_lib():
    """The real judge/ref_lib.py (not registered in sys.modules): MKDRAFT3-LFIX B1's phase_scope_problems is the
    judge's own rule, never a stub."""
    if not _REAL:
        spec = importlib.util.spec_from_file_location("_ref_lib_real_for_stub", os.path.join(JUDGE, "ref_lib.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod            # dataclasses resolve their module while it executes
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop(spec.name, None)
        _REAL.append(mod)
    return _REAL[0]


@contextlib.contextmanager
def judge_modules():
    """(direct_gate, probe) loaded fresh with the stub ref_lib; sys.modules restored afterwards."""
    keep = {k: sys.modules.get(k) for k in ("ref_lib", "probe", "direct_gate")}
    try:
        sys.modules["ref_lib"] = stub_ref_lib()
        for name in ("probe", "direct_gate"):
            spec = importlib.util.spec_from_file_location(name, os.path.join(JUDGE, f"{name}.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        yield sys.modules["direct_gate"], sys.modules["probe"]
    finally:
        for k, v in keep.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


HOOKS_OK = '''import os
PROBE_KINDS = {"decode": ("single", "cached", "fresh")}


def setup(h, meta, rank, world):
    pass


def call(args):
    return args


def probe_sequences(env, kind, phase, steps):
    return [{"args": (), "src": None, "window": None}] * steps
'''
HOOKS_STUB = '''def call(args):
    return args


def probe_sequences(env, kind, phase, steps):
    raise NotImplementedError("S3: not ported")
'''


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def make_task(root, *, phases=("decode",), hooks=HOOKS_OK, entries=None, judge_options=None):
    """A tiny frozen-task snapshot (CPU): meta, launcher, hooks, mk_ut/integrity.py (the KUT one), native adapter."""
    t = os.path.join(root, "task")
    os.makedirs(t)
    write(os.path.join(t, "unittest.py"), "print('CORRECTNESS: PASS')\n")
    write(os.path.join(t, "layer_hooks.py"), hooks)
    os.makedirs(os.path.join(t, "mk_ut"))
    shutil.copy2(os.path.join(KUT_JUDGE, "integrity.py"), os.path.join(t, "mk_ut", "integrity.py"))
    write(os.path.join(t, "mk_ut", "rank_exec.py"), "KV_LAYOUT_FILE = 'mk_kv_layout.json'\n")
    write(os.path.join(t, "kernel_src", "mk_adapter.py"), "class MkLayer:\n    pass\n")
    write(os.path.join(t, "cases.json"), "{}\n")
    for d in ("layer_weights", "reference_io"):
        write(os.path.join(t, d, "rank0.json"), "{}\n")
    meta = {"schema": "mk.layer_task/1", "layer_kind": "moe", "tp": 1, "tol": 0.02, "phases": list(phases),
            "candidate_bind": {"file": "kernel_src/mk_adapter.py", "impl_attr": "MkLayer"},
            "hooks": {"module": "layer_hooks.py", "entries": entries if entries is not None else
                      ["setup", "call", "probe_sequences"]},
            "integrity": {}, "judge_options": judge_options or {}}
    write(os.path.join(t, "meta.json"), json.dumps(meta, indent=1))
    return t


def make_runtime(root):
    rt = os.path.join(root, "runtime", "mk_runtime")
    for f in ("__init__.py", "probe.py", "guard.py", "step.py"):
        write(os.path.join(rt, f), f"# shared runtime {f}\n")
    return rt


KERNEL = '''import flydsl
from flydsl import flyc
from stage_qkv import stage_qkv
from stage_attn import stage_attn
from stage_moe import stage_moe


@flyc.kernel
def mk_moe_kernel(x):
    stage_qkv(x)
    stage_attn(x)
    stage_moe(x)
'''


def make_contract(root, stages=SID):
    c = os.path.join(root, "contract")
    doc = {"stages": [{"id": s, "inputs": [{"name": f"{s}_in", "dtype": "bf16", "shape": "[w,4]"}],
                       "outputs": [{"name": f"{s}_out", "dtype": "bf16", "shape": "[w,4]"}]} for s in stages]}
    write(os.path.join(c, "stages.json"), json.dumps(doc))
    write(os.path.join(c, "ref_stages.py"), "STAGE_IO = {}\n")
    return c


def make_ws(dg, task, root, rt, meta_patch=None, stages=SID, kernel=KERNEL):
    ks = os.path.join(root, "ks")
    write(os.path.join(ks, "mk_adapter.py"), "class MkLayer:\n    def forward(self, x):\n        return x\n")
    write(os.path.join(ks, "mk_moe.py"), kernel)
    for s in stages:
        write(os.path.join(ks, f"stage_{s}.py"), f"def stage_{s}(x):\n    return x\n")
    shutil.copytree(rt, os.path.join(ks, "mk_runtime"))
    write(os.path.join(ks, "mk_kv_layout.json"), "{}\n")
    return dg.candidate_ws(task, ks, os.path.join(root, "ws"), meta_patch or {})
