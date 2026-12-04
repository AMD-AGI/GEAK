"""fw_port B: the framework-interface code moved into the shims (fw_vllm.py / fw_sglang.py) behaves exactly as before.

Each moved function runs on fake OLD-API and NEW-API module trees (vLLM: KVCacheSpec vs KVCacheLayerConfig API;
SGLang: launcher with / without ``--disable-cuda-graph``, dataclass vs Struct ServerArgs) three ways: the pre-move code
(``_pre_shim_reference.py``, verbatim from 3a88ac94), the old public name (``layer_capture.*`` / ``frameworks.*`` /
``freeze_layer.*`` delegations) and the shim itself. Every fake framework callable logs ``(name, args, kwargs)``; the
logs (same framework calls, same order, same arguments) and the results must be identical. Plus: an unknown
interface raises ``UnknownInterface``, a task probe.json that disagrees is refused, the scaffold's probe gate, the
by-path loading of vendored shims. No torch, no vLLM / SGLang."""

import argparse
import contextlib
import dataclasses
import importlib.util
import json
import os
import re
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

import _pre_shim_reference as REF  # noqa: E402
import frameworks as FW  # noqa: E402
import freeze_layer as FL  # noqa: E402
import fw_sglang as FS  # noqa: E402
import fw_vllm as FV  # noqa: E402
import layer_capture as LC  # noqa: E402
import ut_contract as UC  # noqa: E402

_PARENTS = ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.core", "vllm.v1.attention",
            "vllm.v1.attention.backends", "vllm.engine", "vllm.utils")
_KNOWN = ("vllm.v1.worker.gpu.attn_utils", "vllm.v1.worker.utils", "vllm.v1.kv_cache_interface",
          "vllm.v1.core.kv_cache_planning", "vllm.v1.attention.backends.utils", "vllm.engine.arg_utils",
          "vllm.utils.argparse_utils", "vllm.model_executor.layers.attention")


@contextlib.contextmanager
def fake_vllm(mods):
    """sys.modules with fake parents + ``mods``; every other vllm.* module is hidden (its import fails)."""
    table = {p: types.ModuleType(p) for p in _PARENTS}
    for k in list(sys.modules):
        if k == "vllm" or k.startswith("vllm."):
            table.setdefault(k, None)
    for name in _KNOWN:
        table[name] = None
    table.update(mods)
    with mock.patch.dict(sys.modules, table):
        yield


def _mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


class Log(list):
    def fn(self, name, result=None, params=None):
        """A logging callable named ``name`` with exactly the parameters ``params`` (its signature is what the
        harness inspects)."""
        params = params or ("*args",)
        fname = re.sub(r"\W", "_", name.split(".")[-1])
        src = (f"def {fname}({', '.join(params)}):\n"
               f"    _log.append(({name!r}, _bound(locals())))\n"
               f"    return _result(locals())\n")
        ns = {"_log": self, "_bound": lambda loc: {k: _sig(v) for k, v in loc.items()},
              "_result": result if callable(result) else (lambda loc: result)}
        exec(src, ns)
        return ns[fname]


def _sig(v):
    """A comparable rendering of an argument (fake objects by their tag)."""
    if isinstance(v, (list, tuple)):
        return type(v)(_sig(x) for x in v)
    if isinstance(v, dict):
        return {k: _sig(x) for k, x in v.items()}
    return getattr(v, "tag", v) if not isinstance(v, (int, float, str, bool, type(None))) else v


class AttentionSpec:
    def __init__(self, tag, block_size=16, uses_slot_mapping=True):
        self.tag, self.block_size, self.uses_slot_mapping = tag, block_size, uses_slot_mapping


@dataclasses.dataclass(frozen=True)
class ManagerConfig:
    manager_cls: type = object
    params: object = None
    tag: str = "mgr"


@dataclasses.dataclass(frozen=True)
class LayerConfig:
    manager_config: ManagerConfig
    spec: object
    tag: str = "cfg"


class Layout:
    def __init__(self, name):
        self.name = name


def vllm_tree(log, new, both_customize=False):
    """Fake vLLM module tree of the NEW (layer configs) or OLD (specs) KV-cache API; every callable logs."""
    a, b = AttentionSpec("a"), AttentionSpec("b", 4)
    sw = ManagerConfig(params=types.SimpleNamespace(sliding_window=128), tag="swa")
    cfgs = {"l.a": LayerConfig(ManagerConfig(), a, "cfg.a"), "l.b": LayerConfig(sw, b, "cfg.b")}

    class KVCacheGroup:     # new: specs per layer
        tag = "KVCacheGroup"

        def __init__(self, specs):
            self.kv_cache_specs, self.tag = dict(specs), "G[" + ",".join(specs) + "]"

        @property
        def layer_names(self):
            return list(self.kv_cache_specs)

        @classmethod
        def from_layers(cls, layer_configs):
            log.append(("KVCacheGroup.from_layers", _sig(layer_configs)))
            return cls({n: c.spec for n, c in layer_configs.items()})

    class KVCacheGroupSpec:  # old: one spec per group
        def __init__(self, names, spec):
            self.layer_names, self.kv_cache_spec, self.tag = list(names), spec, "GS[" + ",".join(names) + "]"

    class AttentionGroup:
        tag = "AttentionGroup"
        if new:
            def create_metadata_builders(self, vllm_config, device, kernel_block_size=None, num_metadata_builders=1,
                                         kv_cache_group=None):
                log.append(("create_metadata_builders", _sig([vllm_config, device, kernel_block_size,
                                                              kv_cache_group])))
        else:
            def create_metadata_builders(self, vllm_config, device, kernel_block_size=None, num_metadata_builders=1):
                log.append(("create_metadata_builders", _sig([vllm_config, device, kernel_block_size])))

    def groups(vllm_config, arg):
        return [KVCacheGroup({"l.a": a}), KVCacheGroup({"l.b": b})] if new else [KVCacheGroupSpec(["l.a"], a),
                                                                               KVCacheGroupSpec(["l.b"], b)]

    def resolve(loc):
        loc["vllm_config"].cache_config.kv_cache_layout = "L"
    mods = {}
    if new:
        mods["vllm.v1.worker.gpu.attn_utils"] = _mod(
            "au", get_kv_cache_layer_configs=log.fn("get_kv_cache_layer_configs", cfgs, ("vllm_config",)))
        mods["vllm.v1.worker.utils"] = _mod(
            "wu", AttentionGroup=AttentionGroup,
            customize_layer_config=log.fn(
                "customize_layer_config", lambda loc: dataclasses.replace(loc["cfg"], spec=AttentionSpec("custom"),
                                                                          tag="cfg.custom"),
                ("backend", "cfg", "layer_name")),
            customize_attention_spec=log.fn("wu.customize_attention_spec", AttentionSpec("c3"),
                                            ("backend", "spec", "layer_name")))
        mods["vllm.v1.kv_cache_interface"] = _mod("kvi", AttentionSpec=AttentionSpec, KVCacheGroup=KVCacheGroup)
        mods["vllm.v1.core.kv_cache_planning"] = _mod("p", get_global_kv_cache_groups=log.fn(
            "get_global_kv_cache_groups", lambda loc: groups(loc["vllm_config"], None), ("vllm_config", "layer_configs")))
        mods["vllm.v1.attention.backends.utils"] = _mod(
            "bu", get_supported_kv_cache_layouts=log.fn("get_supported_kv_cache_layouts", [Layout("LBNHC")],
                                                        ("backends",)),
            resolve_kv_cache_layout=log.fn("resolve_kv_cache_layout", resolve,
                                           ("vllm_config", "supported_layouts", "layer_configs")))
    else:
        au = dict(get_kv_cache_spec=log.fn("get_kv_cache_spec", {"l.a": a, "l.b": b}, ("vllm_config",)),
                  customize_attention_spec=log.fn("au.customize_attention_spec", AttentionSpec("c2"),
                                                  ("backend", "spec")))
        mods["vllm.v1.worker.gpu.attn_utils"] = _mod("au", **au)
        wu = {"AttentionGroup": AttentionGroup}
        if both_customize:
            wu["customize_attention_spec"] = log.fn("wu.customize_attention_spec", AttentionSpec("c3"),
                                                    ("backend", "spec", "layer_name"))
        mods["vllm.v1.worker.utils"] = _mod("wu", **wu)
        mods["vllm.v1.kv_cache_interface"] = _mod("kvi", AttentionSpec=AttentionSpec, KVCacheGroupSpec=KVCacheGroupSpec)
        mods["vllm.v1.core.kv_cache_planning"] = _mod("p", get_global_kv_cache_groups=log.fn(
            "get_global_kv_cache_groups", lambda loc: groups(loc["vllm_config"], None),
            ("vllm_config", "kv_cache_specs")))
        mods["vllm.v1.attention.backends.utils"] = _mod(
            "bu", get_supported_kv_cache_layouts=log.fn("get_supported_kv_cache_layouts", [Layout("LBNHC")],
                                                        ("backends",)),
            resolve_kv_cache_layout=log.fn("resolve_kv_cache_layout", resolve,
                                           ("vllm_config", "supported_layouts", "kv_cache_specs")))
    return mods, AttentionGroup


class _KVModule:
    def __init__(self, log, new, spec):
        self.tag = "mod"
        if new:
            self.get_kv_cache_config = log.fn("get_kv_cache_config", LayerConfig(ManagerConfig(), spec, "cfg.own"),
                                              ("vllm_config",))
        else:
            self.get_kv_cache_spec = log.fn("get_kv_cache_spec(module)", spec, ("vllm_config",))
        self.get_attn_backend = log.fn("get_attn_backend", types.SimpleNamespace(tag="BK"), ())


def _vcfg():
    cc = types.SimpleNamespace(kv_cache_layout=None)
    cc.get_resolved_kv_cache_layout = lambda: ("resolved", cc.kv_cache_layout)
    return types.SimpleNamespace(cache_config=cc, tag="vcfg")


def _summ(x):
    """A comparable rendering of a result."""
    if isinstance(x, dict):
        return {k: _summ(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_summ(v) for v in x]
    return getattr(x, "tag", x)


def kv_scenario(impl, log, new, both_customize=False):
    """Every moved KV-cache function, in the order cases_vllm / prefix_live call them. Returns (results, log)."""
    mods, AttentionGroup = vllm_tree(log, new, both_customize)
    out = {}
    with fake_vllm(mods):
        vc = _vcfg()
        specs, configs = impl.vllm_kv_layer_configs(vc)
        out["specs"], out["configs"] = _summ(specs), _summ(configs)
        out["module"] = _summ(impl.module_kv_spec(_KVModule(log, new, AttentionSpec("raw")), vc, "model.layers.4.attn"))
        served = impl.vllm_served_kv(vc, specs, configs)
        out["served"] = _summ(served)
        out["groups"] = [_summ(impl.kv_group_specs(g)) for _s, g in served.values()]
        out["layout"] = impl.vllm_resolve_kv_layout(vc, ["B1"], list(specs.values()),
                                                     list(configs.values()) if configs else None)
        for n in specs:
            cfg = configs.get(n) if configs else None
            out[f"window.{n}"] = impl.manager_sliding_window(cfg)
            out[f"slots.{n}"] = impl.kv_uses_slot_mapping(specs[n], cfg)
            out[f"served_slots.{n}"] = impl.kv_served_uses_slot_mapping(specs[n], cfg, served[n][1])
            g1 = impl.one_layer_kv_group(n, cfg)
            out[f"group1.{n}"] = _summ(g1)
            impl.create_group_builders(AttentionGroup(), vc, "dev", 16, kv_cache_group=g1)
            impl.create_group_builders(AttentionGroup(), vc, "dev", None)
    return out, list(log)


class KvShimEquivalenceTest(unittest.TestCase):
    def setUp(self):
        UC.reset()

    def _three(self, new, both_customize=False):
        got = {}
        for name, impl in (("pre-move", REF), ("layer_capture", LC), ("fw_vllm", FV)):
            got[name] = kv_scenario(impl, Log(), new, both_customize)
        return got

    def test_new_api_same_calls(self):
        got = self._three(True)
        self.assertEqual(got["layer_capture"], got["pre-move"])
        self.assertEqual(got["fw_vllm"], got["pre-move"])
        res, log = got["fw_vllm"]
        self.assertIn(("customize_layer_config", {"backend": "BK", "cfg": "cfg.own", "layer_name": "model.layers.4.attn"}),
                      log)
        self.assertEqual(res["window.l.b"], 128)
        self.assertEqual(UC.ran("fw_vllm")["kv_api"]["value"], "layer_configs")
        self.assertIs(UC.ran("fw_vllm")["builders_take_group"]["value"], True)

    def test_old_api_same_calls(self):
        got = self._three(False)
        self.assertEqual(got["layer_capture"], got["pre-move"])
        self.assertEqual(got["fw_vllm"], got["pre-move"])
        res, log = got["fw_vllm"]
        self.assertEqual(res["module"], ["c2", None])            # 2-arg customize_attention_spec of attn_utils
        self.assertNotIn("KVCacheGroup.from_layers", [c[0] for c in log])
        ran = UC.ran("fw_vllm")
        self.assertEqual((ran["kv_api"]["value"], ran["group_specs"]["value"], ran["global_groups_arg"]["value"],
                          ran["resolve_layout_arg"]["value"], ran["customize_spec_arg"]["value"]),
                         ("spec", "single_spec", "kv_cache_specs", "kv_cache_specs", "backend_spec"))

    def test_attn_utils_customize_wins_as_before(self):
        """customize_attention_spec in both modules: the harness always took attn_utils' (detector order)."""
        got = self._three(False, both_customize=True)
        self.assertEqual(got["fw_vllm"], got["pre-move"])
        self.assertEqual(got["fw_vllm"][0]["module"], ["c2", None])
        self.assertEqual(FV.cap_customize_spec.__name__, "cap_customize_spec")

    def test_silent_fallbacks_kept_and_recorded(self):
        log = Log()
        with fake_vllm({}):     # no vLLM KV module at all: grouping / layouts give None as before
            for impl in (REF, FV):
                self.assertIsNone(impl.vllm_served_kv("c", {}, None))
                self.assertIsNone(impl.vllm_resolve_kv_layout(_vcfg(), [], [], None))
        self.assertEqual(UC.ran("fw_vllm")["global_groups_arg"]["value"], "absent")
        bad = types.SimpleNamespace(get_kv_cache_config=log.fn("get_kv_cache_config",
                                                               LayerConfig(ManagerConfig(), AttentionSpec("own")),
                                                               ("vllm_config",)),
                                    get_attn_backend=log.fn("get_attn_backend", "BK", ()))

        def boom(backend, cfg, layer_name):
            raise ValueError("customisation failed")
        with fake_vllm({"vllm.v1.worker.utils": _mod("wu", customize_layer_config=boom)}):
            self.assertEqual(REF.module_kv_spec(bad, "c", "x")[0].tag, "own")
            self.assertEqual(FV.module_kv_spec(bad, "c", "x")[0].tag, "own")
        self.assertEqual(UC.ran("fw_vllm")["customize_config"]["value"], "failed")


class UnknownInterfaceTest(unittest.TestCase):
    def setUp(self):
        UC.reset()

    def test_vllm_branches_without_a_known_variant(self):
        with fake_vllm({"vllm.v1.worker.gpu.attn_utils": _mod("au")}):
            with self.assertRaises(UC.UnknownInterface) as cm:
                FV.vllm_kv_layer_configs("c")
        self.assertEqual(cm.exception.cap, "kv_api")
        with self.assertRaises(UC.UnknownInterface):
            FV.kv_group_specs(types.SimpleNamespace(layer_names=["x"]))
        with self.assertRaises(UC.UnknownInterface):
            FV.module_kv_spec(types.SimpleNamespace(), "c")
        planning = _mod("p", get_global_kv_cache_groups=lambda vllm_config, groups_of_something: [])
        with fake_vllm({"vllm.v1.core.kv_cache_planning": planning}):
            with self.assertRaises(UC.UnknownInterface) as cm:
                FV.vllm_served_kv("c", {}, None)
        self.assertEqual(cm.exception.cap, "global_groups_arg")
        with fake_vllm({"vllm.utils.argparse_utils": _mod("a"), "vllm.utils": _mod("u")}):
            self.assertIsNone(FV.cap_arg_parser()[0])
        # an UnknownInterface is a RuntimeError: callers that handled the old RuntimeError still do
        self.assertTrue(issubclass(UC.UnknownInterface, RuntimeError))

    def test_sglang_branches_without_a_known_variant(self):
        p = argparse.ArgumentParser(add_help=False)
        p.add_argument("--model-path")
        with self.assertRaises(UC.UnknownInterface) as cm:
            FS.sglang_eager_flags(p)
        self.assertEqual(cm.exception.cap, "eager_flags")
        with self.assertRaises(UC.UnknownInterface):
            FS.eager_kwargs({"disable_decode_cuda_graph"})


class _Removed(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} was removed in SGLang 1.0")


def sgl_parser(legacy, phase=True):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--model-path", required=True)
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--attention-backend", default=None)
    if legacy == "ok":
        p.add_argument("--disable-cuda-graph", action="store_true")
    elif legacy == "removed":
        p.add_argument("--disable-cuda-graph", action=_Removed, nargs="?", default=argparse.SUPPRESS)
    if phase:
        p.add_argument("--disable-decode-cuda-graph", action="store_true")
        p.add_argument("--disable-prefill-cuda-graph", action="store_true")
        p.add_argument("--cuda-graph-backend-decode", choices=["full", "disabled"])
    return p


class SglangShimEquivalenceTest(unittest.TestCase):
    FLAGS = ["--tp-size", "4", "--kv-cache-dtype", "fp8_e4m3", "--attention-backend", "triton",
             "--cuda-graph-backend-decode", "full", "--disable-cuda-graph", "--port", "1"]

    def setUp(self):
        UC.reset()

    def _run(self, parser, impl):
        with mock.patch.object(impl, "_sgl_parser", return_value=parser):
            out = {"eager": impl.sglang_eager_flags(), "eager_p": impl.sglang_eager_flags(parser),
                   "cmd": impl.sglang_serve_command("/m", 4, 7, self.FLAGS, 4096, python="py"),
                   "cmd_given": impl.sglang_serve_command("/m", 2, 7, ["--tp", "2"], 10, eager_flags=["--x"])}
            if not isinstance(parser, Exception):
                out["eng"] = impl.sglang_engine_kwargs(["--kv-cache-dtype", "fp8_e4m3", "--bogus"], "/m")
                out["regime"] = impl.sglang_deployed_regime(["--disable-decode-cuda-graph"], {"A": "1"}, "/m", 4)
        return out

    def test_frameworks_delegations_equal_pre_move(self):
        for legacy in ("ok", "removed", None):
            with self.subTest(legacy=legacy):
                p = sgl_parser(legacy)
                self.assertEqual(self._run(p, FW), self._run(p, REF))
        self.assertEqual(UC.ran("fw_sglang")["eager_flags"]["value"], "per_phase")

    def test_no_sglang_keeps_the_legacy_flag(self):
        boom = ImportError("no sglang")
        with mock.patch.object(FW, "_sgl_parser", side_effect=boom), \
                mock.patch.object(REF, "_sgl_parser", side_effect=boom):
            self.assertEqual(FW.sglang_eager_flags(), REF.sglang_eager_flags())
        self.assertEqual(UC.ran("fw_sglang")["eager_flags"]["value"], "legacy")

    def test_decode_eager_and_controls_unchanged(self):
        for eng in ({}, {"disable_cuda_graph": True}, {"cuda_graph_backend_decode": "full"},
                    {"cuda_graph_config": '{"decode": {"backend": "disabled"}}'}):
            self.assertEqual(FW.sglang_decode_eager(eng), REF.sglang_decode_eager(eng))
        self.assertEqual(FW.SGLANG.control_bodies, {"skip_all_reduce": REF.SGL_SKIP_ALL_REDUCE,
                                                    "kv_scale": REF.SGL_KV_SCALE})
        self.assertEqual((FW.SGL_LEGACY_EAGER, FW.SGL_PHASE_EAGER, FW.SGL_GRAPH_SELECTORS, FW._SGL_DROP),
                         (REF.SGL_LEGACY_EAGER, REF.SGL_PHASE_EAGER, REF.SGL_GRAPH_SELECTORS, REF._SGL_DROP))

    def test_harness_worker_server_args(self):
        @dataclasses.dataclass
        class Old:
            model_path: str = ""
            tp_size: int = 1
            disable_cuda_graph: bool = False
            kv_cache_dtype: str = "auto"

        class New:
            __struct_fields__ = ("model_path", "tp_size", "disable_decode_cuda_graph", "disable_prefill_cuda_graph",
                                 "kv_cache_dtype")
        engine = {"kv_cache_dtype": "fp8_e4m3", "port": 1, "argparse_only": 3, "disable_decode_cuda_graph": True}
        for cls in (Old, New, type("X", (), {})):
            ref_fields, fields = REF.server_args_fields(cls), FS.server_args_field_set(cls)
            self.assertEqual(fields, ref_fields)
            harness = dict(model_path="/m", tp_size=4, **FS.eager_kwargs(fields))
            self.assertEqual(harness, dict(model_path="/m", tp_size=4, **REF.eager_kwargs(ref_fields)))
            self.assertEqual(FS.server_args_kwargs(fields, engine, harness),
                             REF.server_args_kwargs(ref_fields, engine, harness))
        self.assertEqual(FS.ENGINE_DROP, REF._ENGINE_DROP)
        self.assertEqual(UC.ran("fw_sglang")["eager_field"]["value"], "legacy")   # fields None: as before


class VllmCommandEquivalenceTest(unittest.TestCase):
    def setUp(self):
        UC.reset()

    def test_serve_command_and_multimodal(self):
        d = tempfile.mkdtemp()
        try:
            with open(os.path.join(d, "config.json"), "w") as fh:
                json.dump({"vision_config": {}}, fh)
            self.assertEqual(FW.is_multimodal(d), REF.is_multimodal(d))
            self.assertTrue(FW.is_multimodal(d))
        finally:
            shutil.rmtree(d)
        for args, text_only in ((["--kv-cache-dtype", "fp8", "-O0"], False), (["--max-model-len=9"], True),
                                (["--limit-mm-per-prompt", "x"], True)):
            self.assertEqual(FW.serve_command("/m", 4, 8000, args, 2048, text_only=text_only),
                             REF.serve_command("/m", 4, 8000, args, 2048, text_only=text_only))
        self.assertEqual(FW.VLLM_CAPTURE_FLAGS, ("--tensor-parallel-size", "--enforce-eager", "-O0", "--max-model-len"))

    def _engine_tree(self, log, new_parser_home):
        @dataclasses.dataclass
        class EngineArgs:
            model: str = ""
            enforce_eager: bool = False
            kv_cache_dtype: str = "auto"
            moe_backend: str = None

            @staticmethod
            def add_cli_args(p):
                log.append(("EngineArgs.add_cli_args", type(p).__name__))
                p.add_argument("--model")
                p.add_argument("--enforce-eager", action="store_true")
                p.add_argument("--kv-cache-dtype", default="auto")
                p.add_argument("--moe-backend", default=None)
                return p

            @classmethod
            def from_cli_args(cls, ns):
                log.append(("EngineArgs.from_cli_args", sorted(vars(ns).items())))
                return cls(model=ns.model, enforce_eager=ns.enforce_eager, kv_cache_dtype=ns.kv_cache_dtype,
                           moe_backend=ns.moe_backend)

        class FlexibleArgumentParser(argparse.ArgumentParser):
            pass
        mods = {"vllm.engine.arg_utils": _mod("ea", EngineArgs=EngineArgs)}
        if new_parser_home:
            mods["vllm.utils.argparse_utils"] = _mod("au", FlexibleArgumentParser=FlexibleArgumentParser)
            mods["vllm.utils"] = _mod("u")
        else:
            mods["vllm.utils"] = _mod("u", FlexibleArgumentParser=FlexibleArgumentParser)
        return mods

    def test_engine_kwargs_and_regime(self):
        flags = ["--kv-cache-dtype", "fp8", "--moe-backend", "aiter", "--compilation-config", "{}", "--port", "1"]
        for home in (True, False):
            with self.subTest(argparse_utils=home):
                logs = []
                for impl in (REF, FL):
                    log = Log()
                    with fake_vllm(self._engine_tree(log, home)):
                        res = (impl.engine_kwargs(flags, "/m"), impl.deployed_regime(flags, {"E": "1"}, "/m", 4))
                    logs.append((res, list(log)))
                self.assertEqual(logs[0], logs[1])
                self.assertEqual(UC.ran("fw_vllm")["arg_parser"]["value"], "argparse_utils" if home else "utils")
        with mock.patch.object(FL, "engine_kwargs", return_value={"enforce_eager": True}):
            self.assertTrue(FL.deployed_regime([], {}, "/m", 4)["enforce_eager"])   # the delegation honours FL's name


class ProbeJsonTest(unittest.TestCase):
    def setUp(self):
        UC.reset()
        self.d = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.d, "probe"))
        p = mock.patch.dict(os.environ, {"MK_TASK_DIR": self.d})
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        UC.reset()
        shutil.rmtree(self.d)

    def _probe(self, framework, **caps):
        with open(os.path.join(self.d, "probe", "probe.json"), "w") as fh:
            json.dump({"framework": framework, "capabilities": {k: {"value": v} for k, v in caps.items()}}, fh)
        UC.reset()

    def _kv(self):
        log = Log()
        mods, _ = vllm_tree(log, True)
        with fake_vllm(mods):
            return FV.vllm_kv_layer_configs("c")

    def test_agreeing_probe_passes(self):
        self._probe("vllm", kv_api="layer_configs", module_kv=None)
        self.assertEqual(sorted(self._kv()[0]), ["l.a", "l.b"])

    def test_disagreeing_probe_is_refused(self):
        self._probe("vllm", kv_api="spec")
        with self.assertRaises(UC.ProbeMismatch) as cm:
            self._kv()
        self.assertIn("kv_api", str(cm.exception))

    def test_unknown_in_the_probe_or_another_framework_is_not_compared(self):
        self._probe("vllm", kv_api=None)
        self._kv()
        self._probe("sglang", kv_api="spec")
        self._kv()

    def test_per_object_capability_not_compared(self):
        self._probe("vllm", module_kv="spec")
        m = types.SimpleNamespace(get_kv_cache_config=lambda c: None)
        with fake_vllm({}):
            self.assertEqual(FV.module_kv_spec(m, "c"), (None, None))

    def test_refusal_is_not_swallowed_by_the_customise_fallback(self):
        """Review B1: on the spec path (old API) the customisation sits in the deliberate silent fallback; a probe
        mismatch of ``customize_spec`` / ``customize_spec_arg`` must still be refused there, as on the config path."""
        for cap, rec in (("customize_spec", "worker_utils"), ("customize_spec_arg", "layer_name")):
            self._probe("vllm", **{cap: rec})
            log = Log()
            mods, _ = vllm_tree(log, False)
            with fake_vllm(mods):
                for impl in (FV, LC):
                    with self.assertRaises(UC.ProbeMismatch) as cm:
                        impl.module_kv_spec(_KVModule(log, False, AttentionSpec("raw")), "c", "x")
                    self.assertIn(cap, str(cm.exception))
        self._probe("vllm", customize_config="absent")       # the config path (new API) refuses the same way
        log = Log()
        mods, _ = vllm_tree(log, True)
        with fake_vllm(mods):
            with self.assertRaises(UC.ProbeMismatch):
                FV.module_kv_spec(_KVModule(log, True, AttentionSpec("raw")), "c", "x")
        self._probe("vllm", customize_spec="attn_utils", customize_spec_arg="backend_spec")   # agreeing: as before
        log = Log()
        mods, _ = vllm_tree(log, False)
        with fake_vllm(mods):
            self.assertEqual(FV.module_kv_spec(_KVModule(log, False, AttentionSpec("raw")), "c", "x")[0].tag, "c2")

    def test_customise_failure_still_falls_back(self):
        """Only the framework call's own failure keeps the module's spec (recorded), as before the move."""
        self._probe("vllm", customize_spec="attn_utils")

        def boom(backend, spec):
            raise ValueError("customisation failed")
        m = types.SimpleNamespace(get_kv_cache_spec=lambda c: AttentionSpec("own"), get_attn_backend=lambda: "BK")
        with fake_vllm({"vllm.v1.worker.gpu.attn_utils": _mod("au", customize_attention_spec=boom),
                        "vllm.v1.kv_cache_interface": _mod("kvi", AttentionSpec=AttentionSpec)}):
            self.assertEqual(FV.module_kv_spec(m, "c", "x")[0].tag, "own")
        self.assertEqual(UC.ran("fw_vllm")["customize_spec"]["value"], "failed")

    def test_sglang_probe(self):
        self._probe("sglang", eager_flags="legacy")
        with self.assertRaises(UC.ProbeMismatch):
            FS.sglang_eager_flags(sgl_parser("removed"))
        self.assertEqual(FS.sglang_eager_flags(sgl_parser("ok")), ["--disable-cuda-graph"])


class ScaffoldProbeTest(unittest.TestCase):
    def _rec(self, **verdict):
        v = {"status": "ok", "missing": [], "rejected_flags": [], "reasons": []}
        v.update(verdict)
        return {"framework": "sglang", "verdict": v}

    def test_gate(self):
        self.assertEqual(FL.probe_gate(self._rec()), (True, ""))
        ok, note = FL.probe_gate(self._rec(status="block", rejected_flags=["--disable-cuda-graph"],
                                           reasons=["launcher rejects harness flags ['--disable-cuda-graph']"]))
        self.assertFalse(ok)
        self.assertIn("--disable-cuda-graph", note)
        self.assertIn("probe/probe.json", note)
        ok, note = FL.probe_gate(self._rec(status="block", missing=["cases_vllm.py:810 vllm.x:get_kv_cache_spec"],
                                           reasons=["1 framework names / imports the harness needs are missing"]))
        self.assertFalse(ok)
        self.assertIn("get_kv_cache_spec", note)
        for warn in (dict(status="block", call_keywords=[{"keyword": "k"}], reasons=["1 harness keyword arguments"]),
                     dict(status="degrade", unknown_interfaces=["kv_api"], reasons=["unknown interfaces ['kv_api']"]),
                     dict(status="inconclusive", reasons=["no GPU visible"])):
            ok, note = FL.probe_gate(self._rec(**warn))
            self.assertTrue(ok, warn)
            self.assertIn("probe warning", note)
        ok, note = FL.probe_gate(None, "Traceback ...")
        self.assertTrue(ok)
        self.assertIn("no probe.json", note)

    def _driver(self, td):
        d = FL.Driver.__new__(FL.Driver)
        d.task, d.spec, d.fw, d.kind = td, {"env": {}, "tp_groups": "0-3"}, FW.SGLANG, "k"
        return d

    def test_driver_runs_this_trees_probe_and_fails_on_hard_evidence(self):
        td = tempfile.mkdtemp()
        seen = []

        def fake_run(cmd, **kw):
            seen.append(cmd)
            out = cmd[cmd.index("--out") + 1]
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w") as fh:
                json.dump(self._rec(status="block", rejected_flags=["--disable-cuda-graph"], reasons=["rejects"]), fh)
            return types.SimpleNamespace(returncode=4, stdout="FW_PROBE: block", stderr="")
        try:
            with mock.patch.object(FL.subprocess, "run", side_effect=fake_run), \
                    mock.patch.dict(os.environ, {"MK_FW_PROBE": ""}):
                ok, note = self._driver(td)._probe()
            self.assertFalse(ok)
            self.assertIn("--disable-cuda-graph", note)
            cmd = seen[0]
            self.assertEqual(cmd[1:3], [os.path.join(FL.HERE, "fw_probe.py"), "static"])
            self.assertEqual(cmd[cmd.index("--scripts") + 1], FL.HERE)
            self.assertEqual(cmd[cmd.index("--task") + 1], td)
            self.assertEqual(cmd[cmd.index("--framework") + 1], "sglang")
            with mock.patch.object(FL.subprocess, "run", side_effect=AssertionError("ran")), \
                    mock.patch.dict(os.environ, {"MK_FW_PROBE": "off"}):
                self.assertEqual(self._driver(td)._probe(), (True, ""))
        finally:
            shutil.rmtree(td)

    def test_skipped_probe_leaves_no_stale_probe_json(self):
        """Review B1: ``MK_FW_PROBE=off`` on a re-scaffold removes the earlier scaffold's probe.json (rank processes
        would otherwise refuse against another image's record)."""
        td = tempfile.mkdtemp()
        try:
            out = os.path.join(td, FL.PROBE_DIR, FL.PROBE_FILE)
            os.makedirs(os.path.dirname(out))
            with open(out, "w") as fh:
                json.dump({"framework": "vllm", "capabilities": {"kv_api": {"value": "layer_configs"}}}, fh)
            with mock.patch.object(FL.subprocess, "run", side_effect=AssertionError("ran")), \
                    mock.patch.dict(os.environ, {"MK_FW_PROBE": "off"}):
                self.assertEqual(self._driver(td)._probe(), (True, ""))
            self.assertFalse(os.path.exists(out))
            self.assertIsNone(UC.probe_caps(td, "vllm"))
        finally:
            shutil.rmtree(td)

    def test_probe_dir_is_not_pinned_nor_in_meta(self):
        import task_scaffold as TS
        self.assertNotIn("probe", TS.PINNED + TS.LITE_PINNED)


class LoadingTest(unittest.TestCase):
    def test_vendored_modules_load_their_own_shims_by_path(self):
        td = tempfile.mkdtemp()
        try:
            for f in ("layer_capture.py",) + FW.SHIM_FILES:
                shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(td, f))
            spec = importlib.util.spec_from_file_location("_t_layer_capture", os.path.join(td, "layer_capture.py"))
            lc = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(lc)
            shim = lc._fw_vllm()
            self.assertEqual(os.path.realpath(shim.__file__), os.path.realpath(os.path.join(td, "fw_vllm.py")))
            # the registered names stay the scripts dir's (registered only if absent)
            self.assertEqual(os.path.realpath(sys.modules["fw_vllm"].__file__),
                             os.path.realpath(os.path.join(_SCRIPTS, "fw_vllm.py")))
            # the task copy's own ut_contract (loaded by path next to it) caches the task copy of the shim
            self.assertIs(lc._sibling("ut_contract").load_sibling("fw_vllm", os.path.join(td, "x.py")), shim)
            self.assertEqual(os.path.realpath(lc._sibling("ut_contract").__file__),
                             os.path.realpath(os.path.join(td, "ut_contract.py")))
            self.assertIs(UC.load_sibling("fw_vllm", os.path.join(_SCRIPTS, "x.py")), FV)
            with self.assertRaises(ImportError):
                UC.load_sibling("fw_nothing", os.path.join(td, "x.py"))
        finally:
            shutil.rmtree(td)

    def test_one_ut_contract_instance_per_file(self):
        """Review B1: with the scripts dir's ut_contract / fw_vllm imported first (this test module does), a task's
        layer_capture loaded by path and the task's fw_vllm it loads share ONE ut_contract (path-keyed registry)."""
        td = tempfile.mkdtemp()
        try:
            for f in ("layer_capture.py", "frameworks.py") + FW.SHIM_FILES:
                shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(td, f))
            self.assertIs(sys.modules["ut_contract"], UC)
            self.assertIs(sys.modules["fw_vllm"], FV)
            spec = importlib.util.spec_from_file_location("_t1_layer_capture", os.path.join(td, "layer_capture.py"))
            lc = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(lc)
            uc, fv = lc._sibling("ut_contract"), lc._fw_vllm()
            self.assertEqual(os.path.realpath(uc.__file__), os.path.realpath(os.path.join(td, "ut_contract.py")))
            self.assertIsNot(uc, UC)
            self.assertIs(fv.UC, uc)
            self.assertIs(sys.modules[UC.alias("ut_contract", os.path.join(td, "ut_contract.py"))], uc)
            self.assertIs(fv.UC.ProbeMismatch, uc.ProbeMismatch)
            spec = importlib.util.spec_from_file_location("_t1_frameworks", os.path.join(td, "frameworks.py"))
            fw = importlib.util.module_from_spec(spec)
            sys.modules["_t1_frameworks"] = fw          # its dataclasses resolve annotations through sys.modules
            spec.loader.exec_module(fw)
            self.assertIs(fw._UC, uc)
            self.assertIs(fw.shim_of("vllm"), fv)
            self.assertIs(fw.shim_of("sglang").UC, uc)
            # the scripts dir's copies stay one instance too
            self.assertIs(sys.modules[UC.alias("ut_contract", UC.__file__)], UC)
            self.assertIs(FV.UC, UC)
            self.assertIs(FW._UC, UC)
            self.assertIs(FS.UC, UC)
        finally:
            sys.modules.pop("_t1_frameworks", None)
            for k in [k for k in sys.modules if "@" in k and os.path.realpath(td) in k]:
                sys.modules.pop(k, None)
            shutil.rmtree(td)

    def test_ran_record_reaches_the_task(self):
        """Review B1: the variants that ran are written at process exit to ``$MK_SHIM_RAN_DIR/ran.rank<R>.json``
        (merged per rank) and read back for capture_result.json; nothing is written without the env."""
        import subprocess
        td = tempfile.mkdtemp()
        try:
            code = ("import importlib.util, sys\n"
                    f"s = importlib.util.spec_from_file_location('ut_contract', {os.path.join(_SCRIPTS, 'ut_contract.py')!r})\n"
                    "m = importlib.util.module_from_spec(s); s.loader.exec_module(m)\n"
                    "m.note('fw_vllm', sys.argv[1], sys.argv[2], 'ev')\n")
            env = dict(os.environ, RANK="1")
            env.pop(UC.RAN_DIR_ENV, None)
            subprocess.run([sys.executable, "-c", code, "kv_api", "spec"], env=env, check=True)
            self.assertEqual(UC.read_ran(td), {})
            env[UC.RAN_DIR_ENV] = td
            subprocess.run([sys.executable, "-c", code, "kv_api", "spec"], env=env, check=True)
            subprocess.run([sys.executable, "-c", code, "customize_spec", "failed"], env=env, check=True)
            got = UC.read_ran(td)
            self.assertEqual(sorted(got), ["rank1"])
            self.assertEqual(got["rank1"]["fw_vllm"]["kv_api"], {"value": "spec", "evidence": "ev"})
            self.assertEqual(got["rank1"]["fw_vllm"]["customize_spec"]["value"], "failed")
            UC.clear_ran(td)
            self.assertEqual(UC.read_ran(td), {})
            self.assertEqual(os.listdir(td), [])
        finally:
            shutil.rmtree(td)

    def test_shim_of_and_registry(self):
        self.assertIs(FW.shim_of("vllm"), FV)
        self.assertIs(FW.shim_of("sglang"), FS)
        self.assertIs(FW.shim_of(None), FV)
        for fw in (FW.VLLM, FW.SGLANG):
            self.assertTrue(set(FW.SHIM_FILES) <= set(fw.own_files))

    def test_cache_key_and_fingerprint_cover_the_shims(self):
        import synth_ref as SR
        self.assertTrue(set(FW.SHIM_FILES) <= set(SR.GENERATOR_FILES))
        import inspect
        src = inspect.getsource(FL.oracle_fingerprint)
        for f in FW.SHIM_FILES:
            self.assertIn(f'"{f}"', src)

    def test_contract_table_shims_and_doc_in_step(self):
        with open(os.path.join(os.path.dirname(_HERE), "docs", "ut_contract.md")) as fh:
            doc = fh.read()
        shims = {"fw_vllm": FV, "fw_sglang": FS}
        for concept, per in UC.CONCEPTS.items():
            for shim, names in per.items():
                for n in names:
                    self.assertTrue(hasattr(shims[shim], n), (concept, shim, n))
                    self.assertIn(f"`{n}`", doc, (concept, n))
        for shim in shims.values():
            for cap in shim.CAPS:
                self.assertIn(f"`{cap}`", doc, cap)

    def test_shim_docstrings_name_every_capability(self):
        for shim in (FV, FS):
            for cap in shim.CAPS:
                self.assertIn(f"``{cap}``", shim.__doc__, (shim.__name__, cap))


if __name__ == "__main__":
    unittest.main()
