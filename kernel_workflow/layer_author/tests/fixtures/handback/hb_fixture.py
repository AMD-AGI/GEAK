"""A synthetic frozen layer task snapshot + Module B work dir for the handback / walkback / optimize-tool CPU tests
(after OLD tests/test_handback.py HandbackBase, in the new task layout: cases.json, layer_hooks.py SPEC, mk_ut/)."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
LA = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GEAK = os.path.abspath(os.path.join(LA, "..", ".."))
KUT_JUDGE = os.path.join(GEAK, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer", "judge")

KIND = "toy_kind"
ADAPTER = '''"""Candidate adapter."""
import os
import sys

from toyfw.layer import ToyLayer as _Base

_TOY_CASES = (("decode", 1, 1), ("decode", 2, 1))    # not MK_CASES: the drafter tests reuse this adapter
MK_CLAIMS = {"schema": "mk.claims/1", "layers": [3, 7], "max_context": 2050, "layer_prefix": "model.layers.",
             "num_hidden_layers": 8, "identity": {"ints": ["layer_id"], "paths": ["_mk_prefix"]}}


def mk_views(layer, x):
    from mk_step_view import context_of, view_of
    return view_of(x.metadata), context_of(x.metadata, layer._mk_deploy_max)


class MkToyLayer(_Base):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from mk_runtime import claims as mk_claims
        from mk_step_view import max_model_len_of
        self._mk_prefix = mk_claims.ctor_arg(_Base.__init__, args, kwargs, "prefix")
        self._mk_deploy_max = max_model_len_of(None)
        mk_claims.bind_layer(self, _Base, MK_CLAIMS)

    def forward(self, x):
        from mk_runtime import claims as mk_claims
        ok, why, st = mk_claims.admit(self, MK_CLAIMS, _TOY_CASES, lambda: mk_views(self, x))
        if not ok:
            return super().forward(x)
        from mk_runtime import guard
        if not guard.admit(self, os.path.dirname(os.path.abspath(__file__)), {}):
            return super().forward(x)
        return guard.call(self, os.path.dirname(os.path.abspath(__file__)), lambda: x.kernel(), lambda: x)
'''
# the pre-MKHAND1 adapter form (no run-time claims): the tests that show the gate refusing it
ADAPTER_NO_CLAIMS = '''"""Candidate adapter."""
import os
import sys

from toyfw.layer import ToyLayer as _Base


class MkToyLayer(_Base):
    def forward(self, x):
        return super().forward(x)
'''
BIND = {"schema": "mk.bind/1", "target": "toyfw.layer:ToyLayer", "impl": "mk_adapter:MkToyLayer",
        "sites": [{"kind": "module_attr", "at": "toyfw.layer:ToyLayer"}]}
NUM_HIDDEN = 8
READER = os.path.join(LA, "knowledge", "framework_views", "vllm_v0_32", "step_view.py")   # the toy's reference reader
DEPLOY_MAX = 2051       # MKCTX1: == the harness / served maximum == max_context (2048 + 2 eager steps) + 1
KERNEL = "import flydsl\n\n\n@flyc.kernel\ndef mk_toy(x):\n    pass\n"
REFUSALS = [{"what": "LoRA adapters", "reason": "the fused GEMMs have no LoRA path", "fallback": "native"}]
META_PATCH = {"tol": 0.0123, "numerics.layer_tol": 0.0123,
              "numerics.layer_tol_derivation": {"derived": 0.2, "measured": 0.003, "noise": 0.0}}


def w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh, indent=1)


def r(path):
    with open(path) as fh:
        return json.load(fh)


def manifest(widths, ctxs):
    cases, k = [], 0
    for wd in widths:
        for c in ctxs:
            cases.append({"sig": f"w{wd}_ctx{c}", "regime": "decode", "width": wd, "ctx": c, "steps": 7, "seeds": [k],
                          "roles": ["timing", "correctness"]})
            k += 1
    return {"schema": "mk.ut_manifest/1", "dims": ["regime", "width", "ctx"], "seed": 0, "input_source": "prefix",
            "layer_cases": cases, "sequence": {"steps": 5, "min_steps": 4, "from": cases[0]["sig"]},
            "eager_per_sig": 2, "inputs": {"tokens": {"kind": "random_ids", "lo": 1000, "hi": 30000}},
            "weights_source": "checkpoint",
            "workload": {"weighting": "uniform", "weights": {c["sig"]: 0.25 for c in cases}, "evidence": "uniform"},
            "multi_rank": {"tp": 2, "required_gpu_count": 2}}


def hooks_py(widths, ctxs):
    spec = {"target": "toyfw.layer:ToyDecoderLayer", "prefix": "model.layers.3", "contexts": list(ctxs),
            "widths": list(widths)}
    return f'"""toy hooks"""\n# T19: SPEC = {{"x": 1}}\nSPEC = {json.dumps(spec)}\n\n\ndef setup(h, meta, rank, world):\n    pass\n'


def meta():
    return {
        "schema": "mk.layer_task/1", "layer_kind": KIND, "tp": 2, "widths": [1, 2, 4], "context_buckets": [1024, 2048],
        "layer_indices": [3, 7], "representative_index": 3, "tol": 0.02, "numerics": {"baseline_noise": 0.0},
        "candidate_bind": {"kind": "rebind", "target": "toyfw.layer:ToyLayer", "impl_module": "mk_adapter",
                           "impl_attr": "MkToyLayer", "file": "kernel_src/mk_adapter.py"},
        "target_callable": "toyfw.layer:ToyLayer.forward", "framework": {"name": "vllm", "version": "0.32"},
        "regime": {"framework": "vllm", "kv_cache_dtype": "auto",
                   "serve_flags": ["--tensor-parallel-size", "2", "--max-model-len", "2051"], "env": {},
                   "engine": {"max_model_len": 2051}},
        "loaded_formats": {"params": {"w_qkv": [[8, 8], "torch.bfloat16", [8, 1]],
                                      "w_o": [[8, 8], "torch.float8_e4m3fn", [8, 1]]}},
        "phases": ["decode"], "ut_mode": "lite", "input_source": "prefix",
        "mt": {"schema": "mk.mt/1", "phases": ["decode"]}}      # MKCTX1: an MT task (judged contexts per case)


def make_task(root):
    """A frozen task snapshot at ``root`` (meta.integrity pinned with the vendored mk_ut/integrity.py)."""
    task = os.path.join(root, "task")
    w(os.path.join(root, "model", "config.json"), {"num_hidden_layers": NUM_HIDDEN})
    w(os.path.join(task, "meta.json"), dict(meta(), model_path=os.path.join(root, "model")))
    w(os.path.join(task, "facts", "kv.json"),
      {"caches": [{"key": "model.layers.3.self_attn.attn", "block_size": 16, "kv_cache_dtype": "bfloat16"}]})
    w(os.path.join(task, "facts", "layer.json"), {"out": {"shape": [2, 8], "dtype": "torch.bfloat16"}})
    w(os.path.join(task, "cases.json"), manifest([1, 2, 4], [1024, 2048]))
    w(os.path.join(task, "run", "ut_result.json"),
      {"schema": "mk.layer_ut_result/2", "status": "frozen", "verdict_sha": "v" * 64, "required_gpu_count": 2,
       "ut_mode": "lite", "input_source": "prefix"})
    w(os.path.join(task, "run", "requested_kernel.json"), {"level": "L4", "required_gpu_count": 2})
    w(os.path.join(task, "unittest.py"), "print('stub')\n")
    w(os.path.join(task, "layer_hooks.py"), hooks_py([1, 2, 4], [1024, 2048]))
    w(os.path.join(task, "kernel_src", "mk_adapter.py"), ADAPTER)
    os.makedirs(os.path.join(task, "mk_ut"), exist_ok=True)
    for n in ("integrity.py", "CONSTANTS.json"):
        shutil.copy2(os.path.join(KUT_JUDGE, n), os.path.join(task, "mk_ut", n))
    w(os.path.join(task, "mk_ut", "__init__.py"), "")
    import importlib.util
    spec = importlib.util.spec_from_file_location("hb_fx_integrity", os.path.join(task, "mk_ut", "integrity.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.pin(task, ["cases.json", "layer_hooks.py", "facts", "mk_ut", "unittest.py"])
    return task


def kernel_src(dst, extra="", adapter=None):
    w(os.path.join(dst, "mk_adapter.py"), ADAPTER if adapter is None else adapter)
    w(os.path.join(dst, "mk_bind.json"), BIND)
    os.makedirs(os.path.join(dst, "mk_runtime"), exist_ok=True)
    for f in ("claims.py", "bind.py", "step.py", "__init__.py", "abi.py", "opaque.py"):
        shutil.copy2(os.path.join(LA, "runtime", "mk_runtime", f), os.path.join(dst, "mk_runtime", f))
    shutil.copy2(READER, os.path.join(dst, "mk_step_view.py"))
    w(os.path.join(dst, f"mk_{KIND}.py"), KERNEL + extra)
    w(os.path.join(dst, "mk_kv_layout.json"), {"cache": "contract"})
    return dst


def make_work(root, task, *, tree_sha):
    """W with contract/, verdict/{contract,direct}.json and direct/installed/kernel_src (the accepted seed)."""
    work = os.path.join(root, "work")
    contract = os.path.join(work, "contract")
    w(os.path.join(contract, "stages.json"),
      {"widths": [1, 2], "stages": [{"id": "norm", "native_op": "rms_norm"}, {"id": "attn", "native_op": "attention"}],
       "numerics": {"layer_tol": 0.0123}})
    w(os.path.join(contract, "refusals.json"), {"schema": "mk_refusals/1", "refusals": REFUSALS})
    ks = kernel_src(os.path.join(work, "direct", "installed", "kernel_src"))
    sha = tree_sha(ks)
    w(os.path.join(work, "verdict", "contract.json"), {"ok": True, "stage": "contract", "problems": [],
                                                       "layer_tol": 0.0123, "meta_patch": META_PATCH})
    w(os.path.join(work, "verdict", "direct.json"),
      {"ok": True, "stage": "direct", "problems": [], "warnings": [], "kernel_src_sha": sha, "speedup": 1.8,
       "launches_per_layer": 1, "native_launches_per_layer": 23,
       "checks": {"l1": {"correctness": "PASS"}}})
    return work, sha


def load_refusals(contract):
    """OLD contract_stage.load_refusals semantics for the tests when the judge's contract_finish is absent."""
    d = r(os.path.join(contract, "refusals.json"))
    return list(d.get("refusals") or []), []


def fake_build(handback, meta, impl=None, layers=None):
    """A stand-in for handback_check.run_model_build (no framework here): the toy model with ``impl`` (default the
    claimed layers of the adapter) as the Mk class."""
    want = [3, 7] if impl is None else list(impl)
    return {"model_class": "toyfw.ToyModel", "num_hidden_layers": NUM_HIDDEN, "deploy_max": DEPLOY_MAX,
            "layers": [{"index": i, "path": f"model.layers.{i}", "is_impl": i in want, "deploy_max": DEPLOY_MAX,
                        "decision": [True, "", i] if i in want else None} for i in range(layers or NUM_HIDDEN)],
            "draft": {"skipped": "toy model has no draft"},
            # MKCA4: both sides eager (the toy task's harness engine and serve flags compile nothing)
            "engine_mode": {"judged": {"source": "meta.regime.engine", "compiled": False, "compilation_mode": "NONE"},
                            "deployed": {"source": "meta.regime.serve_flags", "compiled": False,
                                         "compilation_mode": "NONE", "whole_model_compile": False, "traced_by": [],
                                         "unknown": []}}}
