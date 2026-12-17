"""fw_port B phase 2: the runtime blocks moved into the shims (fw_vllm.py / fw_sglang.py) behave exactly as before.

Each moved block runs on fake OLD-API and NEW-API framework trees twice: the pre-move code (``_pre_shim_reference_b2.py``,
verbatim from 6ad22dfb, run with the globals of its current module overlaid with the verbatim copies of the moved
module-level functions) and the current code (the old names, now delegating to the shims). Every fake framework
callable and every fake torch / numpy call is logged ``(name, args, kwargs)`` with its arguments rendered by
identity (``Magic`` names carry the call counter, so a call made in another order renders differently); logs, results
and the state the blocks leave must be identical. No torch, no numpy, no vLLM / SGLang."""

import contextlib
import dataclasses
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, _HERE)

import _pre_shim_reference_b2 as REF  # noqa: E402
import cases_sglang as CS  # noqa: E402
import cases_vllm as CV  # noqa: E402
import fw_sglang as FS  # noqa: E402
import fw_vllm as FV  # noqa: E402
import layer_capture as LC  # noqa: E402
import prefix_live as PL  # noqa: E402
import ut_contract as UC  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------
# logging fakes
# ---------------------------------------------------------------------------------------------------------------

def _r(v):
    """A comparable rendering of an argument / result."""
    if isinstance(v, Magic):
        return object.__getattribute__(v, "_name")
    if isinstance(v, (list, tuple)):
        return (type(v).__name__,) + tuple(_r(x) for x in v)
    if isinstance(v, dict):
        return {k: _r(x) for k, x in v.items()}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return (type(v).__name__, {f.name: _r(getattr(v, f.name)) for f in dataclasses.fields(v)})
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    return getattr(v, "tag", type(v).__name__)


class Magic:
    """Any attribute is another Magic; a call is logged and returns a new Magic named after the call (``returns``:
    {name: fn(*args, **kwargs)} for the calls whose value matters)."""

    def __init__(self, log, name, returns=None):
        object.__setattr__(self, "_log", log)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_ret", returns if returns is not None else {})

    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        return Magic(self._log, f"{self._name}.{a}", self._ret)

    def __setattr__(self, a, v):
        self._log.append((f"{self._name}.{a}=", _r(v)))

    def __call__(self, *a, **k):
        self._log.append((self._name, _r(a), _r(k)))
        if self._name in self._ret:
            return self._ret[self._name](*a, **k)
        return Magic(self._log, f"{self._name}()#{len(self._log)}", self._ret)

    def _op(self, op, *o):
        self._log.append((f"{self._name}.{op}", _r(o)))
        return Magic(self._log, f"({self._name}{op}#{len(self._log)})", self._ret)

    def __sub__(self, o):
        return self._op("-", o)

    def __add__(self, o):
        return self._op("+", o)

    def __mul__(self, o):
        return self._op("*", o)

    def __floordiv__(self, o):
        return self._op("//", o)

    def __getitem__(self, i):
        return self._op("[]", i)

    def __int__(self):
        return 3

    __index__ = __int__

    def __bool__(self):
        return True

    def __enter__(self):
        self._log.append((f"{self._name}.__enter__",))
        return self

    def __exit__(self, *exc):
        self._log.append((f"{self._name}.__exit__",))
        return False

    def __repr__(self):
        return self._name


def _module(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def _tree(mods):
    """sys.modules entries for ``mods`` ({dotted name: module or None}), every package node created and linked to
    its children; every other module of the same top-level packages hidden."""
    tops = {n.split(".")[0] for n in mods}
    table = {k: None for k in list(sys.modules) if k.split(".")[0] in tops}
    for name in sorted(mods, key=lambda n: n.count(".")):
        parts = name.split(".")
        for i in range(1, len(parts)):
            p = ".".join(parts[:i])
            if table.get(p) is None and p not in mods:
                table[p] = _module(p)
        table[name] = mods[name]
    for name, m in table.items():
        if m is not None and "." in name:
            parent = table.get(name.rsplit(".", 1)[0])
            if parent is not None:
                setattr(parent, name.rsplit(".", 1)[1], m)
    return table


def fake_torch(log, capturing=False, dist_init=False):
    ret = {"torch.cuda.current_device": lambda *a, **k: 0,
           "torch.cuda.is_available": lambda *a, **k: True,
           "torch.cuda.is_current_stream_capturing": lambda *a, **k: capturing,
           "torch.distributed.is_initialized": lambda *a, **k: dist_init,
           "torch.is_tensor": lambda x: isinstance(x, Magic)}
    t = Magic(log, "torch", ret)
    return {"torch": t, "torch.distributed": t.distributed, "torch.cuda": t.cuda}


def fake_vllm(log, new=True, mp_init=False, workspace_done=False):
    """The vLLM names the runtime head / metadata / forward context reach: NEW (vllm.ir, batch invariance, workspace
    manager) or OLD (none of them)."""
    ret = {"vllm.distributed.model_parallel_is_initialized": lambda *a, **k: mp_init}
    M = lambda n: Magic(log, n, ret)   # noqa: E731
    mods = {
        "vllm": _module("vllm"),
        "vllm.config": _module("vllm.config", set_current_vllm_config=M("vllm.config.set_current_vllm_config")),
        "vllm.distributed": _module("vllm.distributed", **{n: M(f"vllm.distributed.{n}") for n in (
            "init_distributed_environment", "initialize_model_parallel", "model_parallel_is_initialized",
            "set_custom_all_reduce")}),
        "vllm.distributed.parallel_state": _module("ps", graph_capture=M("graph_capture")),
        "vllm.engine.arg_utils": _module("vllm.engine.arg_utils", EngineArgs=M("EngineArgs")),
        "vllm.envs": _module("vllm.envs", VLLM_FLOAT32_MATMUL_PRECISION="highest"),
        "vllm.forward_context": _module("fc", set_forward_context=M("set_forward_context")),
        "vllm.v1.attention.backend": _module("vb", CommonAttentionMetadata=CAM),
        "vllm.v1.worker.utils": _module("wu", AttentionGroup=FakeGroupFactory(log)),
        "vllm.v1.kv_cache_interface": _module("kvi", AttentionSpec=AttnSpec),
    }
    if new:
        mods["vllm.ir"] = _module("vllm.ir", set_default_torch_wrap=M("vllm.ir.set_default_torch_wrap"))
        mods["vllm.model_executor.determinism.batch_invariant"] = _module(
            "bi", init_batch_invariance=M("init_batch_invariance"))
        mods["vllm.v1.worker.workspace"] = _module(
            "ws", init_workspace_manager=M("init_workspace_manager"),
            is_workspace_manager_initialized=lambda: workspace_done)
    else:
        mods["vllm.ir"] = None
        mods["vllm.model_executor.determinism.batch_invariant"] = None
        mods["vllm.v1.worker.workspace"] = None
    return mods


@dataclasses.dataclass
class CAM:
    """A CommonAttentionMetadata with the fields the replay passes (+ one it leaves at its default)."""
    query_start_loc: object = None
    query_start_loc_cpu: object = None
    seq_lens: object = None
    seq_lens_cpu_upper_bound: object = None
    num_reqs: object = None
    num_actual_tokens: object = None
    max_query_len: object = None
    max_seq_len: object = None
    block_table_tensor: object = None
    slot_mapping: object = None
    causal: object = None
    positions: object = None
    is_prefilling: object = None
    req_idx: object = None
    _token_to_req_indices_cache: object = None
    encoder_seq_lens: object = None


class AttnSpec:
    def __init__(self, tag, block_size=16):
        self.tag, self.block_size = tag, block_size


class FakeBuilder:
    def __init__(self, log, tag, ws=True):
        self.log, self.tag = log, tag
        if ws:
            self._get_workspace_buffer = lambda: (log.append((f"{tag}._get_workspace_buffer",)), f"ws:{tag}")[1]
            self.set_workspace_buffer = lambda w: log.append((f"{tag}.set_workspace_buffer", w))


class FakeGroup:
    def __init__(self, log, backend, names, spec, gid):
        self.log, self.tag, self.kernel_block_size = log, f"group{gid}", None
        self.metadata_builders = [FakeBuilder(log, f"b{gid}.0"), FakeBuilder(log, f"b{gid}.1", ws=gid % 2 == 0)]

    def build_metadata(self, cm):
        self.log.append((f"{self.tag}.build_metadata", _r(cm)))
        cm._token_to_req_indices_cache = f"t2r:{self.tag}"
        return f"md:{self.tag}"

    def build_metadata_for_cudagraph_capture(self, cm):
        self.log.append((f"{self.tag}.build_metadata_for_cudagraph_capture", _r(cm)))
        return f"mdg:{self.tag}"


class FakeGroupFactory:
    def __init__(self, log):
        self.log = log

    def __call__(self, backend, names, spec, gid):
        self.log.append(("AttentionGroup", _r(backend), _r(names), _r(spec), gid))
        return FakeGroup(self.log, backend, names, spec, gid)


@contextlib.contextmanager
def faked(*tables, numpy_log=None):
    t = {}
    for x in tables:
        t.update(x)
    t = _tree(t)
    if numpy_log is not None:
        t["numpy"] = Magic(numpy_log, "numpy")
    with mock.patch.dict(sys.modules, t):
        yield


ENV = {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29511", "LOCAL_RANK": "1"}


def rebind(fn, module, **overlay):
    """``fn`` (a verbatim pre-move copy) run with the globals of ``module`` (its current home) + ``overlay``."""
    ns = dict(vars(module))
    ns.update(overlay)
    f = types.FunctionType(fn.__code__, ns, fn.__name__, fn.__defaults__, fn.__closure__)
    f.__kwdefaults__ = fn.__kwdefaults__
    return f


def ref_cv(**more):
    """The pre-move module-level vLLM functions, as globals for a rebound pre-move method."""
    return dict(_ir_defaults=REF._ir_defaults, _worker_numerics=REF._worker_numerics,
                init_workspace=REF.init_workspace, common_metadata=REF.common_metadata,
                COMMON_MD_DEFAULTS=REF.COMMON_MD_DEFAULTS, **more)


class _Stop(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------
# vLLM: the runtime head
# ---------------------------------------------------------------------------------------------------------------

def _vllm_task(d):
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump({"ut_mode": "lite"}, fh)
    with open(os.path.join(d, "synth_ref.py"), "w") as fh:
        fh.write("def input_source(t):\n    return 'prefix'\n\ndef load_for(t, m, r):\n    return None, False\n")
    with open(os.path.join(d, "layer_capture.py"), "w") as fh:
        fh.write("TAG = 'lc'\n")
    with open(os.path.join(d, "prefix_live.py"), "w") as fh:
        fh.write("class _Stop(Exception):\n    pass\n\ndef weights_for(*a, **k):\n    raise _Stop('after the runtime')\n")
    return d


class VllmRuntimeTest(unittest.TestCase):
    """LayerEnv.build's runtime head and prefix_live.runtime_init: same calls, same order, same arguments."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        _vllm_task(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build(self, ref, new_api, dist_init, mp_init, **kw):
        log, made = [], []

        class Env(CV.LayerEnv):
            def __init__(self):
                made.append(self)
        meta = {"model_path": "/m", "ut_mode": "lite"}
        args = (self.tmp, meta, 1, 4, "LayerCls")
        kw = dict(dict(prefix="model.layers.3", engine={"kv_cache_dtype": "fp8", "enforce_eager": False}), **kw)
        with faked(fake_torch(log, dist_init=dist_init), fake_vllm(log, new_api, mp_init)), \
                mock.patch.dict(os.environ, ENV):
            if ref:
                fn = rebind(REF.cv_LayerEnv_build, CV, **ref_cv())
                with self.assertRaisesRegex(Exception, "after the runtime"):
                    fn(Env, *args, **kw)
            else:
                with self.assertRaisesRegex(Exception, "after the runtime"):
                    Env.build(*args, **kw)
        (env,) = made
        state = {k: _r(getattr(env, k, "<unset>")) for k in ("task", "rank", "world", "device", "vllm_config", "_cfg")}
        state["lc"] = getattr(env.lc, "TAG", None)
        return log, state

    def test_build_head_identical(self):
        for new_api in (False, True):
            for dist_init in (False, True):
                for mp_init in (False, True):
                    for kw in ({}, {"device": "cuda:5", "default_dtype": None, "custom_all_reduce": False,
                                    "model": "/other"}):
                        with self.subTest(new_api=new_api, dist_init=dist_init, mp_init=mp_init, kw=kw):
                            a = self._build(True, new_api, dist_init, mp_init, **kw)
                            b = self._build(False, new_api, dist_init, mp_init, **kw)
                            self.assertEqual(a, b)
                            self.assertTrue(any(e[0] == "EngineArgs" for e in a[0]), a[0])

    def test_build_head_calls(self):
        log, state = self._build(False, True, False, False)
        names = [e[0] for e in log]
        order = ["torch.cuda.current_device", "torch.device", "torch.set_default_dtype", "EngineArgs",
                 "vllm.config.set_current_vllm_config", "vllm.ir.set_default_torch_wrap",
                 "torch.set_float32_matmul_precision", "init_batch_invariance", "torch.distributed.is_initialized",
                 "vllm.distributed.init_distributed_environment", "vllm.distributed.set_custom_all_reduce",
                 "vllm.distributed.initialize_model_parallel", "init_workspace_manager"]
        self.assertEqual([n for n in names if n in order], order)
        ea = next(e for e in log if e[0] == "EngineArgs")
        self.assertEqual(ea[2], {"model": "/m", "kv_cache_dtype": "fp8", "enforce_eager": True,
                                 "optimization_level": 0})
        ide = next(e for e in log if e[0] == "vllm.distributed.init_distributed_environment")
        self.assertEqual(ide[2], {"world_size": 4, "rank": 1, "local_rank": 1, "backend": "nccl",
                                  "distributed_init_method": "tcp://127.0.0.1:29511"})

    def _runtime_init(self, ref, new_api, dist_init, mp_init):
        log = []
        meta = {"model_path": "/m", "regime": {"engine": {"max_model_len": 4096}}}
        with faked(fake_torch(log, dist_init=dist_init), fake_vllm(log, new_api, mp_init)), \
                mock.patch.dict(os.environ, ENV):
            if ref:
                cvns = types.SimpleNamespace(_ir_defaults=REF._ir_defaults, _worker_numerics=REF._worker_numerics,
                                             init_workspace=REF.init_workspace)
                out = rebind(REF.runtime_init, PL, _load=lambda name: cvns)(meta, 0, 2)
            else:
                out = PL.runtime_init(meta, 0, 2)
        return log, _r(out)

    def test_runtime_init_identical(self):
        for new_api in (False, True):
            for dist_init in (False, True):
                for mp_init in (False, True):
                    with self.subTest(new_api=new_api, dist_init=dist_init, mp_init=mp_init):
                        a = self._runtime_init(True, new_api, dist_init, mp_init)
                        b = self._runtime_init(False, new_api, dist_init, mp_init)
                        self.assertEqual(a, b)
                        names = [e[0] for e in a[0]]
                        self.assertIn("torch.cuda.set_device", names)
                        self.assertNotIn("torch.distributed.is_initialized", names, "unconditional init")

    def test_hooks_are_the_callers_names(self):
        """A patch of cases_vllm._ir_defaults / _worker_numerics / init_workspace still reaches LayerEnv.build (the
        runtime gets this module's names), as before the move."""
        seen = []
        with mock.patch.object(CV, "_ir_defaults", lambda c: seen.append("ir")), \
                mock.patch.object(CV, "_worker_numerics", lambda t: seen.append("num")), \
                mock.patch.object(CV, "init_workspace", lambda d: seen.append("ws")):
            self._build(False, True, False, False)
        self.assertEqual(seen, ["ir", "num", "ws"])

    def test_moved_helpers_identical(self):
        """_ir_defaults / _worker_numerics / init_workspace (delegations) vs the pre-move copies."""
        for new_api in (False, True):
            for done in (False, True):
                out = []
                for fns in ((REF._ir_defaults, REF._worker_numerics, REF.init_workspace),
                            (CV._ir_defaults, CV._worker_numerics, CV.init_workspace)):
                    log = []
                    with faked(fake_torch(log), fake_vllm(log, new_api, workspace_done=done)):
                        cfg = Magic(log, "cfg")
                        res = (_r(fns[0](cfg)), _r(fns[1](sys.modules["torch"])), _r(fns[2]("dev")))
                    out.append((log, res))
                self.assertEqual(out[0], out[1], (new_api, done))


# ---------------------------------------------------------------------------------------------------------------
# vLLM: metadata, builders, forward context
# ---------------------------------------------------------------------------------------------------------------

class Dev:
    type, tag = "cuda", "dev"


def _env(cls, log):
    env = cls()
    env.device, env.layer_name = Dev(), "L.attn"
    env.vllm_config = Magic(log, "vcfg")
    env.layer = Magic(log, "layer")
    env.attn = Magic(log, "attn")
    env.builder = Magic(log, "builder")
    env.index_set_state = {"n": 0}
    env.caches = [types.SimpleNamespace(name=n, module=Magic(log, f"mod.{n}"), group=FakeGroup(log, None, [n], None, i))
                  for i, n in enumerate(("a", "b"))]
    return env


def ref_env():
    """LayerEnv with the pre-move methods, rebound NOW (a test's patches of cases_vllm helpers apply to both)."""
    class RefEnv(CV.LayerEnv):
        pass
    for n in ("profile_run", "init_caches", "build_metadata", "forward_context", "metadata", "forward",
              "capture_context"):
        setattr(RefEnv, n, rebind(getattr(REF, f"cv_LayerEnv_{n}"), CV, **ref_cv()))
    return RefEnv


class VllmMetadataTest(unittest.TestCase):
    def _both(self, run, capturing=False, new_api=True):
        out = []
        for cls in (ref_env(), CV.LayerEnv):
            log = []
            with faked(fake_torch(log, capturing=capturing), fake_vllm(log, new_api), numpy_log=log):
                env = _env(cls, log)
                res = run(env, log)
                state = {k: _r(getattr(env, k, None)) for k in ("_md_last",)}
            out.append((log, _r(res), state))
        self.assertEqual(out[0], out[1])
        return out[1]

    def _multi(self, log):
        M = lambda n: Magic(log, n)   # noqa: E731
        return CV.MultiKV({"a": (M("va"), M("ba")), "b": (M("vb"), M("bb"))}, {"a": M("ta"), "b": M("tb")},
                          {"a": M("sa"), "b": M("sb")}, M("seq_lens"), M("positions"))

    def test_build_metadata(self):
        for graph in (False, True):
            log, res, state = self._both(lambda env, log: env.build_metadata(self._multi(log), graph=graph))
            self.assertEqual(sorted(res), ["a", "b"])
            built = [e[0] for e in log if "build_metadata" in e[0]]
            want = "build_metadata_for_cudagraph_capture" if graph else "build_metadata"
            self.assertEqual(built, [f"group0.{want}", f"group1.{want}"])

    def test_single_cache_metadata(self):
        for msl in (None, 7):
            log, res, _ = self._both(lambda env, log: env.metadata(Magic(log, "sl"), Magic(log, "bt"),
                                                                    Magic(log, "slots"), max_seq_len=msl))
            self.assertIn(("builder.build", ), [e[:1] for e in log])

    def test_forward_context(self):
        def runs(env, log):
            out = [env.forward_context(None), env.forward_context(None, num_tokens=5)]
            kv = self._multi(log)
            out.append(env.forward_context(kv))
            kv.reuse_md = True
            out.append(env.forward_context(kv, num_tokens=2))   # reuse: the builders' last build is kv's
            d = CV.DecodeKV(Magic(log, "cache"), Magic(log, "md"), Magic(log, "slots"), Magic(log, "sl"))
            out.append(env.forward_context(d))
            out.append(env.forward_context(d, num_tokens=9))
            return out
        log, res, _ = self._both(runs)
        calls = [e for e in log if e[0] == "set_forward_context"]
        self.assertEqual(len(calls), 6)
        self.assertEqual([sorted(c[2]) for c in calls[:2]], [["num_tokens"]] * 2, "no slot_mapping keyword")
        self.assertTrue(all("slot_mapping" in c[2] for c in calls[2:]))

    def test_forward_context_capturing(self):
        def runs(env, log):
            kv = self._multi(log)
            kv.md_graph = "mdg"
            return env.forward_context(kv)
        self._both(runs, capturing=True)

    def test_forward_and_profile_run(self):
        def runs(env, log):
            M = lambda n: Magic(log, n)   # noqa: E731
            d = CV.DecodeKV(M("cache"), M("md"), M("slots"), M("sl"))
            out = [env.forward(d, M("pos"), M("h"), residual=M("res")), env.forward(None, M("pos"))]
            multi = self._multi(log)
            multi.md_graph = "mdg"      # built before a capture (prepare_graph)
            out.append(env.forward(multi, M("pos")))
            env.profile_run({"args": [M("x")], "kwargs": {"r": M("r")}, "extra": {"seq_lens": [1, 2]}})
            out.append(env.capture_context())
            return out
        for capturing in (False, True):
            self._both(runs, capturing=capturing)

    def test_init_caches(self):
        def runs(env, log):
            env.ref = {"steps": [{"extra": {}}]}
            env.cache_records = lambda extra: {"a": {"r": "a"}, "b": {"r": "b"}}
            env._kv_layout = lambda mods, specs, cfgs=None: log.append(("_kv_layout", _r(mods), _r(specs),
                                                                         _r(cfgs))) or "layout"
            env.lc = types.SimpleNamespace(
                kv_uses_slot_mapping=lambda s, c: log.append(("uses_slot_mapping", _r(s), _r(c))) or True,
                create_group_builders=lambda g, cfg, dev, kernel_block_size=None, kv_cache_group=None: log.append(
                    ("create_group_builders", _r(g), _r(cfg), _r(dev), kernel_block_size, _r(kv_cache_group))),
                one_layer_kv_group=lambda n, c: log.append(("one_layer_kv_group", n, _r(c))) or f"kvg:{n}",
                is_qsa_ring=lambda m: False)
            found = [("a", "p.a", Magic(log, "ma")), ("b", "p.b", Magic(log, "mb")), ("c", "p.c", Magic(log, "mc"))]
            specs = {"a": AttnSpec("sa", 16), "b": "plain-spec", "c": AttnSpec("sc", 64)}
            env.cache_records = lambda extra: {"a": {}, "b": {}, "c": {}}
            caches = env.init_caches(found, specs, {"a": "cfg.a", "b": "cfg.b", "c": "cfg.c"})
            return [(c.name, c.path, _r(c.group), c.fmt, c.geom) for c in caches] + [env.kv_layout]
        with mock.patch.object(CV, "cache_geometry", lambda rec, spec, slots: {"block_size": 16, "slots": slots,
                                                                                "page_dtype": "u8"}), \
                mock.patch.object(CV, "cache_kv_format", lambda spec, dt, fp8: f"fmt:{dt}"):
            for new_api in (False, True):
                log, res, _ = self._both(runs, new_api=new_api)
        names = [e[0] for e in log]
        # pre-move order kept: AttentionGroup, then the engine-core group, then the builders, then the workspace
        i = names.index("AttentionGroup")
        self.assertEqual(names[i:i + 3], ["AttentionGroup", "one_layer_kv_group", "create_group_builders"])
        self.assertIn("b0.0._get_workspace_buffer", names)
        self.assertIn("b1.0.set_workspace_buffer", names)
        kbs = [e[4] for e in log if e[0] == "create_group_builders"]
        self.assertEqual(kbs, [16, None, 64])

    def test_common_metadata_and_defaults(self):
        self.assertIs(CV.COMMON_MD_DEFAULTS, FV.COMMON_MD_DEFAULTS)
        self.assertEqual(FV.COMMON_MD_DEFAULTS, REF.COMMON_MD_DEFAULTS)
        kw = {f.name: 1 for f in dataclasses.fields(CAM) if f.name != "encoder_seq_lens"}
        self.assertEqual(CV.common_metadata(CAM, kw), REF.common_metadata(CAM, kw))
        for bad in (dict(kw, nope=1), {k: v for k, v in kw.items() if k != "positions"}):
            msgs = []
            for fn in (REF.common_metadata, CV.common_metadata):
                with self.assertRaises(RuntimeError) as cm:
                    fn(CAM, bad)
                msgs.append(str(cm.exception))
            self.assertEqual(msgs[0], msgs[1])
        with self.assertRaises(AttributeError):
            CV.NOT_A_NAME   # noqa: B018  (module __getattr__ answers only COMMON_MD_DEFAULTS)


# ---------------------------------------------------------------------------------------------------------------
# SGLang: worker runtime, ForwardBatch, decode-KV allocation
# ---------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class ServerArgsLegacy:
    model_path: str = ""
    tp_size: int = 1
    load_format: str = "auto"
    disable_cuda_graph: bool = False
    skip_server_warmup: bool = False
    json_model_override_args: str = "{}"
    max_total_tokens: object = None
    max_running_requests: object = None
    swa_full_tokens_ratio: float = 0.8
    kv_cache_dtype: str = "auto"
    tag = "ServerArgs"

    def __post_init__(self):
        _SA_LOG.append(("ServerArgs", _r(dataclasses.asdict(self))))


@dataclasses.dataclass
class ServerArgsPhase:
    model_path: str = ""
    tp_size: int = 1
    load_format: str = "auto"
    disable_decode_cuda_graph: bool = False
    disable_prefill_cuda_graph: bool = False
    skip_server_warmup: bool = False
    json_model_override_args: str = "{}"
    max_total_tokens: object = None
    max_running_requests: object = None
    swa_full_tokens_ratio: float = 0.8
    tag = "ServerArgs"

    def __post_init__(self):
        _SA_LOG.append(("ServerArgs", _r(dataclasses.asdict(self))))


_SA_LOG = []


class _SglStop(Exception):
    pass


class StopLayer:
    tag = "layer"

    def named_modules(self):
        raise _SglStop("at find_attention")


def fake_sglang(log, legacy=True, fail_pool=None):
    M = lambda n: Magic(log, n)   # noqa: E731
    r2t = types.SimpleNamespace(free_slots=[1, 2, 3, 4], req_to_token=M("req_to_token"), tag="r2t")

    class Runner:
        tag = "runner"

        def __init__(self):
            self.model = types.SimpleNamespace(shared_experts_config="sec", model=types.SimpleNamespace(
                layers=[StopLayer(), StopLayer(), StopLayer()]))
            self.attn_backend, self.token_to_kv_pool = M("backend"), M("pool")
            self.req_to_token_pool, self.token_to_kv_pool_allocator = r2t, M("allocator")
            self.spec_algorithm, self.runner_ids = M("spec_algorithm"), M("runner_ids")

        def account_preloaded_weights(self, b):
            log.append(("account_preloaded_weights", b))

    class Worker:
        tag = "worker"

        def __init__(self, sa, gpu_id, nccl_port):
            log.append(("TpModelWorker", _r(sa), gpu_id, nccl_port))
            self.model_runner, self.preloaded_weights_bytes = Runner(), 1234

        def alloc_memory_pool(self):
            log.append(("alloc_memory_pool",))
            if fail_pool is not None:
                raise fail_pool

        def init_attention_backends(self):
            log.append(("init_attention_backends",))

    return {
        "sglang": _module("sglang"),
        "sglang.srt.server_args": _module("sa", ServerArgs=ServerArgsLegacy if legacy else ServerArgsPhase),
        "sglang.srt.runtime_context": _module("rc", publish=M("publish"), SpawnRanks=M("SpawnRanks"),
                                              get_model=M("get_model")),
        "sglang.srt.distributed.bootstrap": _module("bs", init_parallel_runtime=M("init_parallel_runtime")),
        "sglang.srt.distributed": _module("sd", get_tp_group=M("get_tp_group")),
        "sglang.srt.distributed.parallel_state": _module("ps", graph_capture=M("graph_capture")),
        "sglang.srt.managers.tp_worker": _module("tw", TpModelWorker=Worker),
        "sglang.srt.model_executor.forward_batch_info": _module(
            "fbi", ForwardBatch=M("ForwardBatch"), ForwardMode=types.SimpleNamespace(DECODE="DECODE")),
    }


def _sgl_task(d):
    md = os.path.join(d, "model")
    os.makedirs(md)
    with open(os.path.join(md, "config.json"), "w") as fh:
        json.dump({"num_hidden_layers": 8, "layer_types": ["full"] * 8}, fh)
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump({"ut_mode": "lite", "representative_index": 1, "context_buckets": [64], "widths": [1]}, fh)  # width 1: request rows as before X1 (width-scaled rows: test_cases_sglang)
    with open(os.path.join(d, "synth_ref.py"), "w") as fh:
        fh.write("def input_source(t):\n    return 'prefix'\n\ndef load_for(t, m, r):\n    return None, False\n\n"
                 "def index_set_declaration(t, m):\n    return {}\n")
    with open(os.path.join(d, "prefix_live_sglang.py"), "w") as fh:
        fh.write(f"def pinned_model(meta, task):\n    return {md!r}, 3\n")
    return d


class SglangRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        _sgl_task(self.tmp)
        UC.reset()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        UC.reset()

    def _build(self, ref, legacy, engine, **kw):
        log, made = [], []
        _SA_LOG.clear()

        class Env(CS.LayerEnv):
            def __init__(self):
                made.append(self)
        err = []
        with faked(fake_torch(log), fake_sglang(log, legacy)), mock.patch.dict(os.environ, ENV), \
                contextlib.redirect_stderr(_Err(err)):
            args = (self.tmp, {"ut_mode": "lite"}, 1, 2)
            if ref:
                fn = rebind(REF.cs_LayerEnv_build, CS, alloc_memory_pool=REF.alloc_memory_pool,
                            NO_KV_MEMORY=REF.NO_KV_MEMORY)
                with self.assertRaisesRegex(_SglStop, "find_attention"):
                    fn(Env, *args, engine=engine, **kw)
            else:
                with self.assertRaisesRegex(_SglStop, "find_attention"):
                    Env.build(*args, engine=engine, **kw)
        (env,) = made
        info = dict(env.prefix_info)
        info.pop("worker_s")       # wall time
        state = {k: _r(getattr(env, k, "<unset>")) for k in (
            "device", "index", "server_args", "worker", "runner", "shared_experts", "get_model", "layer", "backend",
            "pool", "r2t", "alloc", "_free_req_rows", "tp_group", "ctor_record", "restore")}
        return log + list(_SA_LOG), state, info, "".join(err)

    def test_build_runtime_identical(self):
        for legacy in (True, False):
            for engine in ({}, {"kv_cache_dtype": "fp8_e4m3", "not_a_field": 1}):
                for kw in ({}, {"max_total_tokens": 999, "default_dtype": None}):
                    with self.subTest(legacy=legacy, engine=engine, kw=kw):
                        a = self._build(True, legacy, engine, **kw)
                        b = self._build(False, legacy, engine, **kw)
                        self.assertEqual(a, b)
                        names = [e[0] for e in a[0]]
                        for n in ("publish", "init_parallel_runtime", "TpModelWorker", "alloc_memory_pool",
                                  "init_attention_backends", "get_tp_group", "ServerArgs"):
                            self.assertIn(n, names)
        self.assertIn("not passed: ['not_a_field']", self._build(False, True, {"kv_cache_dtype": "fp8", "not_a_field": 1})[3])

    def test_worker_import_precedes_the_worker_s_clock(self):
        # review fix: TpModelWorker is imported before t0 (worker_s times the worker, not the import), as at 6ad22dfb
        import time as _time
        real_time = _time.time
        for ref in (True, False):
            ev = []

            class TW(types.ModuleType):
                def __getattribute__(self, n):
                    if n == "TpModelWorker":
                        ev.append("import")
                    return super().__getattribute__(n)
            log = []
            sg = fake_sglang(log, False)
            Base = sg["sglang.srt.managers.tp_worker"].TpModelWorker

            class Worker(Base):
                def __init__(self, *a, **k):
                    ev.append("ctor")
                    super().__init__(*a, **k)
            tw = TW("tw")
            tw.TpModelWorker = Worker
            sg["sglang.srt.managers.tp_worker"] = tw

            class Env(CS.LayerEnv):
                def __init__(self):
                    pass
            with faked(fake_torch(log), sg), mock.patch.dict(os.environ, ENV), \
                    mock.patch("time.time", lambda: (ev.append("clock"), real_time())[1]), \
                    contextlib.redirect_stderr(_Err([])):
                args = (self.tmp, {"ut_mode": "lite"}, 1, 2)
                fn = (rebind(REF.cs_LayerEnv_build, CS, alloc_memory_pool=REF.alloc_memory_pool,
                             NO_KV_MEMORY=REF.NO_KV_MEMORY) if ref else Env.build.__func__)
                with self.assertRaises(_SglStop):
                    fn(Env, *args, engine={})
            i_ctor = ev.index("ctor")
            i_clock = max(i for i, e in enumerate(ev[:i_ctor]) if e == "clock")
            self.assertLess(ev.index("import"), i_clock, (ref, ev))

    def test_build_hooks_are_the_callers_names(self):
        seen = []
        real = CS.eager_kwargs
        with mock.patch.object(CS, "eager_kwargs", lambda f: seen.append("eager") or real(f)), \
                mock.patch.object(CS, "alloc_memory_pool", lambda w, t: seen.append("pool")):
            self._build(False, True, {})
        self.assertEqual(seen, ["eager", "pool"])

    def test_alloc_memory_pool_identical(self):
        for exc in (None, ValueError("would leave no GPU memory for the KV cache"), ValueError("bad config")):
            out = []
            for fn in (REF.alloc_memory_pool, CS.alloc_memory_pool):
                log = []
                torch = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=MemoryError))
                w = types.SimpleNamespace(alloc_memory_pool=lambda: (log.append("a"), (_ for _ in ()).throw(exc)
                                                                      if exc else None))
                try:
                    fn(w, torch)
                    out.append((log, None))
                except Exception as e:  # noqa: BLE001
                    out.append((log, type(e).__name__, str(e)))
            self.assertEqual(out[0], out[1])
        self.assertEqual(CS.NO_KV_MEMORY, REF.NO_KV_MEMORY)

    def _kv_env(self, log, ref):
        env = (RefSglEnv if ref else CS.LayerEnv)()
        env.device = "dev"
        env.runner = types.SimpleNamespace(spec_algorithm="spec", runner_ids=Magic(log, "runner_ids"))
        env.r2t = types.SimpleNamespace(free_slots=[1, 2, 3, 5], tag="r2t")
        env._free_req_rows = [1, 2, 3, 5]
        env.alloc = Magic(log, "allocator", {"allocator.alloc": lambda n: None if n > 100 else Magic(log, f"ids{n}")})
        return env

    def test_decode_kv_helpers_identical(self):
        def runs(env, log):
            out = [env._req_row(), env._req_row(), _r(env._alloc_tokens(7))]
            env.release_req_rows([2, 9])
            # review fix: the state right after the release (the rows drained below would hide a dropped sync)
            out.append((list(env._free_req_rows), list(env.r2t.free_slots)))
            out.append(_r(env.make_fb([4, 5], [10, 11], Magic(log, "out_full"))))
            out.append(_r(env.capture_context()))
            for bad in (lambda: env._alloc_tokens(1000), lambda: [env._req_row() for _ in range(9)]):
                try:
                    bad()
                except RuntimeError as e:
                    out.append(str(e))
            return out, list(env._free_req_rows), list(env.r2t.free_slots)
        res = []
        for ref in (True, False):
            log = []
            with faked(fake_torch(log), fake_sglang(log)):
                env = self._kv_env(log, ref)
                res.append((runs(env, log), log))
        self.assertEqual(res[0], res[1])
        self.assertIn("out of request rows", res[1][0][0][-1])
        rows, slots = res[1][0][0][3]
        self.assertIn(2, slots, "a released row goes back to the pool's free_slots")
        self.assertIn(2, rows)
        self.assertIn("no 1000 free tokens", res[1][0][0][-2])
        fb = [e for e in res[1][1] if e[0] == "ForwardBatch"]
        self.assertEqual(len(fb), 1)
        self.assertEqual(sorted(fb[0][2]), sorted(
            ["forward_mode", "batch_size", "input_ids", "req_pool_indices", "seq_lens", "seq_lens_cpu", "orig_seq_lens",
             "out_cache_loc", "seq_lens_sum", "return_logprob", "positions", "spec_algorithm", "global_forward_mode"]))

    def test_free_req_rows(self):
        self.assertEqual(FS.free_req_rows(types.SimpleNamespace(free_slots=[3, 4]), 9), [3, 4])
        self.assertEqual(FS.free_req_rows(types.SimpleNamespace(), 4), [1, 2, 3])


class _Err:
    def __init__(self, sink):
        self.sink = sink

    def write(self, s):
        self.sink.append(s)

    def flush(self):
        pass


class RefSglEnv(CS.LayerEnv):
    pass


for _n in ("release_req_rows", "_req_row", "_alloc_tokens", "make_fb", "capture_context"):
    setattr(RefSglEnv, _n, rebind(getattr(REF, f"cs_LayerEnv_{_n}"), CS))


class ContractTableTest(unittest.TestCase):
    def test_new_hooks_are_listed(self):
        for shim, names in (("fw_vllm", ("runtime", "ir_defaults", "worker_numerics", "init_workspace",
                                         "common_metadata", "single_cache_builder", "cache_group",
                                         "share_builder_workspace", "decode_group_metadata", "single_cache_metadata",
                                         "forward_context", "graph_capture_context")),
                            ("fw_sglang", ("harness_server_args", "publish_runtime", "start_worker",
                                           "alloc_memory_pool", "decode_forward_batch", "take_req_row",
                                           "give_req_rows", "alloc_tokens", "free_req_rows", "tp_group"))):
            listed = {n for per in UC.CONCEPTS.values() for n in per.get(shim, ())}
            self.assertFalse(set(names) - listed, (shim, sorted(set(names) - listed)))

    def test_reference_is_the_pre_move_source(self):
        """The reference file is ``git show 6ad22dfb`` of the moved code (when the commit is reachable)."""
        import subprocess
        root = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
        r = subprocess.run(["git", "-C", root, "cat-file", "-e", "6ad22dfb"], capture_output=True)
        if r.returncode != 0:
            self.skipTest("6ad22dfb not in this repository")
        src = subprocess.run(["git", "-C", root, "show", "6ad22dfb:kernel_workflow/layer/scripts/cases_vllm.py"],
                             capture_output=True, text=True).stdout
        import inspect
        import textwrap
        body = inspect.getsource(REF.cv_LayerEnv_build).split("\n", 1)[1]
        self.assertIn(textwrap.indent(body, "    ").strip()[:2000], src)
        self.assertIn(inspect.getsource(REF.common_metadata), src)


if __name__ == "__main__":
    unittest.main()
