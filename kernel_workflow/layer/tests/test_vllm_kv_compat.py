"""vLLM KV-cache API compatibility shims (layer_capture.vllm_* / module_kv_spec / kv_group_specs / ...): each shim
against a fake of the OLD API (KVCacheSpec: get_kv_cache_spec, groups with kv_cache_spec, specs to the resolver)
and of the NEW one (KVCacheLayerConfig: get_kv_cache_layer_configs, get_kv_cache_config, kv_cache_specs, layer
configs to grouping / resolver, kv_cache_group to create_metadata_builders, manager-level uses_slot_mapping).
No torch, no vLLM: the fakes are plain modules placed in sys.modules."""

import contextlib
import dataclasses
import os
import sys
import types
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

import cases_vllm as CV  # noqa: E402
import layer_capture as LC  # noqa: E402
import prefix_live as PL  # noqa: E402

_PARENTS = ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.core", "vllm.v1.attention",
            "vllm.v1.attention.backends")


@contextlib.contextmanager
def fake_vllm(**mods):
    """sys.modules with fake parents + ``mods`` ({dotted name with '_' for '.': module}); every other vllm.* module
    is hidden (an import of it fails as on a vLLM without it)."""
    table = {p: types.ModuleType(p) for p in _PARENTS}
    for k in list(sys.modules):
        if k == "vllm" or k.startswith("vllm."):
            table.setdefault(k, None)
    for name, m in mods.items():
        table[name] = m
    for name in ("vllm.v1.worker.gpu.attn_utils", "vllm.v1.worker.utils", "vllm.v1.kv_cache_interface",
                 "vllm.v1.core.kv_cache_planning", "vllm.v1.attention.backends.utils"):
        table.setdefault(name, None)
    with mock.patch.dict(sys.modules, table):
        yield


def mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


class AttentionSpec:
    def __init__(self, block_size=16, uses_slot_mapping=True, tag=""):
        self.block_size, self.uses_slot_mapping, self.tag = block_size, uses_slot_mapping, tag


class StateSpec:   # not an attention spec: never customised
    block_size = 4
    uses_slot_mapping = True


@dataclasses.dataclass(frozen=True)
class Manager:
    uses_slot_mapping = True


class RingManager:
    uses_slot_mapping = False


@dataclasses.dataclass(frozen=True)
class ManagerConfig:
    manager_cls: type = Manager
    params: object = None


@dataclasses.dataclass(frozen=True)
class LayerConfig:
    manager_config: ManagerConfig
    spec: object


KVI = dict(AttentionSpec=AttentionSpec)


class LayerConfigsTest(unittest.TestCase):
    def test_new_api_returns_specs_and_configs(self):
        a, b = AttentionSpec(tag="a"), StateSpec()
        cfgs = {"l.a": LayerConfig(ManagerConfig(), a), "l.b": LayerConfig(ManagerConfig(), b)}
        au = mod("au", get_kv_cache_layer_configs=lambda c: cfgs,
                 get_kv_cache_spec=lambda c: self.fail("old API used on a new vLLM"))
        with fake_vllm(**{"vllm.v1.worker.gpu.attn_utils": au}):
            specs, configs = LC.vllm_kv_layer_configs("cfg")
        self.assertEqual(specs, {"l.a": a, "l.b": b})
        self.assertEqual(configs, cfgs)
        self.assertIsNot(configs, cfgs)

    def test_old_api_returns_specs_and_none(self):
        a = AttentionSpec()
        au = mod("au", get_kv_cache_spec=lambda c: {"l.a": a})
        with fake_vllm(**{"vllm.v1.worker.gpu.attn_utils": au}):
            self.assertEqual(LC.vllm_kv_layer_configs("cfg"), ({"l.a": a}, None))


class ModuleSpecTest(unittest.TestCase):
    def test_new_module_customised_with_layer_name(self):
        spec = AttentionSpec(tag="raw")
        seen = []

        def customize_layer_config(backend, cfg, name):
            seen.append((backend, name))
            return dataclasses.replace(cfg, spec=AttentionSpec(tag="custom"))
        m = types.SimpleNamespace(get_kv_cache_config=lambda c: LayerConfig(ManagerConfig(), spec),
                                  get_attn_backend=lambda: "BK")
        wu = mod("wu", customize_layer_config=customize_layer_config)
        with fake_vllm(**{"vllm.v1.worker.utils": wu, "vllm.v1.kv_cache_interface": mod("kvi", **KVI)}):
            s, cfg = LC.module_kv_spec(m, "vcfg", "model.layers.4.attn")
        self.assertEqual(s.tag, "custom")
        self.assertIs(cfg.spec, s)
        self.assertEqual(seen, [("BK", "model.layers.4.attn")])

    def test_new_module_without_cache(self):
        m = types.SimpleNamespace(get_kv_cache_config=lambda c: None, get_attn_backend=lambda: "BK")
        with fake_vllm():
            self.assertEqual(LC.module_kv_spec(m, "vcfg", "x"), (None, None))

    def test_new_module_customisation_failure_keeps_own_spec(self):
        spec = AttentionSpec(tag="raw")
        m = types.SimpleNamespace(get_kv_cache_config=lambda c: LayerConfig(ManagerConfig(), spec),
                                  get_attn_backend=lambda: "BK")
        with fake_vllm():   # no vllm.v1.worker.utils
            s, cfg = LC.module_kv_spec(m, "vcfg", "x")
        self.assertIs(s, spec)

    def test_old_module_two_arg_customisation_from_attn_utils(self):
        spec = AttentionSpec(tag="raw")
        m = types.SimpleNamespace(get_kv_cache_spec=lambda c: spec, get_attn_backend=lambda: "BK")
        au = mod("au", customize_attention_spec=lambda backend, s: AttentionSpec(tag="c2:" + backend))
        with fake_vllm(**{"vllm.v1.worker.gpu.attn_utils": au, "vllm.v1.kv_cache_interface": mod("kvi", **KVI)}):
            s, cfg = LC.module_kv_spec(m, "vcfg", "x")
        self.assertEqual((s.tag, cfg), ("c2:BK", None))

    def test_old_module_three_arg_customisation_from_worker_utils(self):
        spec = AttentionSpec(tag="raw")
        m = types.SimpleNamespace(get_kv_cache_spec=lambda c: spec, get_attn_backend=lambda: "BK")
        wu = mod("wu", customize_attention_spec=lambda backend, s, layer_name: AttentionSpec(tag="c3:" + layer_name))
        with fake_vllm(**{"vllm.v1.worker.gpu.attn_utils": mod("au"), "vllm.v1.worker.utils": wu,
                          "vllm.v1.kv_cache_interface": mod("kvi", **KVI)}):
            s, _ = LC.module_kv_spec(m, "vcfg", "L")
        self.assertEqual(s.tag, "c3:L")

    def test_old_module_non_attention_spec_untouched(self):
        spec = StateSpec()
        m = types.SimpleNamespace(get_kv_cache_spec=lambda c: spec, get_attn_backend=lambda: "BK")
        au = mod("au", customize_attention_spec=lambda backend, s: self.fail("customised a state spec"))
        with fake_vllm(**{"vllm.v1.worker.gpu.attn_utils": au, "vllm.v1.kv_cache_interface": mod("kvi", **KVI)}):
            self.assertIs(LC.module_kv_spec(m, "vcfg", "x")[0], spec)

    def test_kv_specs_records_both_apis_and_errors(self):
        class M:
            def __init__(self, **kw):
                self.kv_cache = types.SimpleNamespace(dim=lambda: 3)
                self.__dict__.update(kw)

        def boom(c):
            raise ValueError("no")
        new = M(get_kv_cache_config=lambda c: LayerConfig(ManagerConfig(), StateSpec()), get_attn_backend=lambda: 1)
        old = M(get_kv_cache_spec=lambda c: StateSpec(), get_attn_backend=lambda: 1)
        bad = M(get_kv_cache_config=boom)
        layer = types.SimpleNamespace(named_modules=lambda: [("a", new), ("b", old), ("c", bad)])
        reg = {"x.a": new, "x.b": old, "x.c": bad}
        vcfg = types.SimpleNamespace(compilation_config=types.SimpleNamespace(static_forward_context=reg))
        with fake_vllm(), mock.patch.object(LC, "spec_summary", lambda s: {"type": type(s).__name__}):
            out = LC.kv_specs(layer, vcfg)
        self.assertEqual(out["x.a"], {"type": "StateSpec"})
        self.assertEqual(out["x.b"], {"type": "StateSpec"})
        self.assertIn("ValueError", out["x.c"]["_error"])

    def test_kv_specs_window_from_manager_params(self):
        class M:
            def __init__(self, cfg):
                self.kv_cache = types.SimpleNamespace(dim=lambda: 3)
                self.get_kv_cache_config = lambda c: cfg
                self.get_attn_backend = lambda: 1
        swa = LayerConfig(ManagerConfig(params=types.SimpleNamespace(sliding_window=128)), StateSpec())
        full = LayerConfig(ManagerConfig(params=types.SimpleNamespace()), StateSpec())
        a, b = M(swa), M(full)
        layer = types.SimpleNamespace(named_modules=lambda: [("a", a), ("b", b)])
        vcfg = types.SimpleNamespace(compilation_config=types.SimpleNamespace(static_forward_context={"x.a": a,
                                                                                                    "x.b": b}))
        with fake_vllm(), mock.patch.object(LC, "spec_summary", lambda s: {"cls": type(s).__name__}):
            out = LC.kv_specs(layer, vcfg)
        self.assertEqual(out["x.a"], {"cls": "StateSpec", "sliding_window": 128})
        self.assertEqual(out["x.b"], {"cls": "StateSpec"})
        self.assertIsNone(LC.manager_sliding_window(None))
        self.assertIsNone(LC.manager_sliding_window(LayerConfig(ManagerConfig(params=types.SimpleNamespace(
            sliding_window=0)), None)))


class Group:   # new KVCacheGroup
    def __init__(self, specs):
        self.kv_cache_specs = dict(specs)

    @property
    def layer_names(self):
        return list(self.kv_cache_specs)


class OldGroup:   # old KVCacheGroupSpec
    def __init__(self, names, spec):
        self.layer_names, self.kv_cache_spec = list(names), spec


class GroupsTest(unittest.TestCase):
    def test_kv_group_specs_all_shapes(self):
        a, b = AttentionSpec(tag="a"), AttentionSpec(tag="b")
        self.assertEqual(LC.kv_group_specs(Group({"x": a, "y": b})), {"x": a, "y": b})
        uni = types.SimpleNamespace(kv_cache_specs={"x": a, "y": b})
        self.assertEqual(LC.kv_group_specs(OldGroup(["x", "y"], uni)), {"x": a, "y": b})
        self.assertEqual(LC.kv_group_specs(OldGroup(["x", "y"], a)), {"x": a, "y": a})

    def test_served_new_api_takes_configs(self):
        a, b = AttentionSpec(tag="a"), AttentionSpec(tag="b")
        cfgs = {"x": LayerConfig(ManagerConfig(), a), "y": LayerConfig(ManagerConfig(), b)}
        seen = []

        def get_global_kv_cache_groups(vllm_config, layer_configs):
            seen.append(layer_configs)
            return [Group({"x": AttentionSpec(tag="x32")}), Group({"y": b})]
        planning = mod("p", get_global_kv_cache_groups=get_global_kv_cache_groups)
        with fake_vllm(**{"vllm.v1.core.kv_cache_planning": planning}):
            out = LC.vllm_served_kv("cfg", {"x": a, "y": b}, cfgs)
            with self.assertRaises(RuntimeError):
                LC.vllm_served_kv("cfg", {"x": a, "y": b}, None)
        self.assertEqual(seen, [[cfgs]])
        self.assertEqual(out["x"][0].tag, "x32")
        self.assertIs(out["y"][0], b)
        self.assertIsInstance(out["y"][1], Group)

    def test_served_old_api_takes_specs(self):
        a = AttentionSpec(tag="a")
        seen = []

        def get_global_kv_cache_groups(vllm_config, kv_cache_specs):
            seen.append(kv_cache_specs)
            return [OldGroup(["x"], a)]
        planning = mod("p", get_global_kv_cache_groups=get_global_kv_cache_groups)
        with fake_vllm(**{"vllm.v1.core.kv_cache_planning": planning}):
            out = LC.vllm_served_kv("cfg", {"x": a}, None)
        self.assertEqual(seen, [[{"x": a}]])
        self.assertIs(out["x"][0], a)

    def test_served_without_api(self):
        with fake_vllm():
            self.assertIsNone(LC.vllm_served_kv("cfg", {}, None))
        with fake_vllm(**{"vllm.v1.core.kv_cache_planning": mod("p")}):
            self.assertIsNone(LC.vllm_served_kv("cfg", {}, None))

    def test_prefix_live_served_specs(self):
        a, b = AttentionSpec(tag="a"), AttentionSpec(tag="b")
        cfgs = {"x": LayerConfig(ManagerConfig(), a), "y": LayerConfig(ManagerConfig(), b)}
        g = Group({"x": a, "y": b})
        planning = mod("p", get_global_kv_cache_groups=lambda vllm_config, layer_configs: [g])
        groups = {}
        with fake_vllm(**{"vllm.v1.core.kv_cache_planning": planning}):
            self.assertEqual(PL.served_specs("cfg", {"x": a, "y": b}, cfgs, groups=groups), {"x": a, "y": b})
        self.assertEqual(groups, {"x": g, "y": g})
        planning = mod("p", get_global_kv_cache_groups=lambda vllm_config, layer_configs: [Group({"x": a})])
        with fake_vllm(**{"vllm.v1.core.kv_cache_planning": planning}):
            with self.assertRaises(PL.PrefixError):
                PL.served_specs("cfg", {"x": a, "y": b}, cfgs)
        with fake_vllm():
            self.assertEqual(PL.served_specs("cfg", {"x": a}), {"x": a})


class Layout:
    def __init__(self, name):
        self.name = name


class ResolveLayoutTest(unittest.TestCase):
    def _cfg(self, preset=None):
        cc = types.SimpleNamespace(kv_cache_layout=preset)
        cc.get_resolved_kv_cache_layout = lambda: ("resolved", cc.kv_cache_layout)
        return types.SimpleNamespace(cache_config=cc)

    def _bu(self, seen, new):
        def supported(backends):
            seen.append(("supported", list(backends)))
            return [Layout("LBNHC"), Layout("BLHNC")]
        if new:
            def resolve(vllm_config, supported_layouts, layer_configs=None):
                seen.append(("resolve", supported_layouts, layer_configs))
                vllm_config.cache_config.kv_cache_layout = "L"
        else:
            def resolve(vllm_config, supported_layouts, kv_cache_specs=None):
                seen.append(("resolve", supported_layouts, kv_cache_specs))
                vllm_config.cache_config.kv_cache_layout = "L"
        return mod("bu", get_supported_kv_cache_layouts=supported, resolve_kv_cache_layout=resolve)

    def test_new_api_gets_layer_configs(self):
        seen, cfg = [], self._cfg()
        with fake_vllm(**{"vllm.v1.attention.backends.utils": self._bu(seen, True)}):
            out = LC.vllm_resolve_kv_layout(cfg, ["B1"], ["s"], ["c"])
            with self.assertRaises(RuntimeError):
                LC.vllm_resolve_kv_layout(self._cfg(), ["B1"], ["s"], None)
        self.assertEqual(out, ("resolved", "L"))
        self.assertEqual(seen[:2], [("supported", ["B1"]), ("resolve", [["LBNHC", "BLHNC"]], ["c"])])

    def test_old_api_gets_specs(self):
        seen, cfg = [], self._cfg()
        with fake_vllm(**{"vllm.v1.attention.backends.utils": self._bu(seen, False)}):
            LC.vllm_resolve_kv_layout(cfg, ["B1"], ["s"], ["c"])
        self.assertEqual(seen[1], ("resolve", [["LBNHC", "BLHNC"]], ["s"]))

    def test_preset_layout_not_resolved(self):
        seen = []
        with fake_vllm(**{"vllm.v1.attention.backends.utils": self._bu(seen, True)}):
            self.assertEqual(LC.vllm_resolve_kv_layout(self._cfg("P"), ["B1"], ["s"], None), ("resolved", "P"))
        self.assertEqual(seen, [])

    def test_no_layouts(self):
        with fake_vllm():
            self.assertIsNone(LC.vllm_resolve_kv_layout(self._cfg(), [], [], None))


class SlotsBuildersTest(unittest.TestCase):
    def test_uses_slot_mapping(self):
        self.assertTrue(LC.kv_uses_slot_mapping(AttentionSpec()))
        self.assertFalse(LC.kv_uses_slot_mapping(AttentionSpec(uses_slot_mapping=False)))
        self.assertTrue(LC.kv_uses_slot_mapping(AttentionSpec(), LayerConfig(ManagerConfig(), None)))
        self.assertFalse(LC.kv_uses_slot_mapping(AttentionSpec(), LayerConfig(ManagerConfig(RingManager), None)))
        self.assertFalse(LC.kv_uses_slot_mapping(AttentionSpec(uses_slot_mapping=False),
                                                 LayerConfig(ManagerConfig(), None)))
        self.assertTrue(LC.kv_uses_slot_mapping(object()))

    def test_served_slot_flag_against_group(self):
        cfg, ring = LayerConfig(ManagerConfig(), None), LayerConfig(ManagerConfig(RingManager), None)
        g_on, g_off = types.SimpleNamespace(uses_slot_mapping=True), types.SimpleNamespace(uses_slot_mapping=False)
        self.assertTrue(LC.kv_served_uses_slot_mapping(AttentionSpec(), cfg, g_on))
        self.assertFalse(LC.kv_served_uses_slot_mapping(AttentionSpec(), ring, g_off))
        self.assertFalse(LC.kv_served_uses_slot_mapping(AttentionSpec(uses_slot_mapping=False), cfg, g_off))
        # older vLLM: KVCacheGroupSpec has no flag (decided per spec), or no group known -> the per-layer rule
        self.assertFalse(LC.kv_served_uses_slot_mapping(AttentionSpec(uses_slot_mapping=False), None,
                                                        OldGroup(["x"], AttentionSpec())))
        self.assertTrue(LC.kv_served_uses_slot_mapping(AttentionSpec(), None, None))
        # a self-addressed spec in a slot-mapped group: the worker writes a mapping the harness would not
        with self.assertRaises(ValueError):
            LC.kv_served_uses_slot_mapping(AttentionSpec(uses_slot_mapping=False), cfg, g_on)
        with self.assertRaises(ValueError):
            LC.kv_served_uses_slot_mapping(AttentionSpec(), cfg, g_off)

    def test_cache_geometry_slot_flag(self):
        rec = {"key": "k", "block_size": 16, "kv_window": [{"pages": types.SimpleNamespace(shape=(2, 16, 8),
                                                                                         dtype="u8")}]}
        self.assertTrue(CV.cache_geometry(rec, AttentionSpec())["uses_slot_mapping"])
        self.assertFalse(CV.cache_geometry(rec, AttentionSpec(uses_slot_mapping=False))["uses_slot_mapping"])
        self.assertFalse(CV.cache_geometry(rec, AttentionSpec(), False)["uses_slot_mapping"])

    def test_one_layer_group(self):
        seen = []

        class KVCacheGroup:
            @classmethod
            def from_layers(cls, layer_configs):
                seen.append(layer_configs)
                return "G"
        c = LayerConfig(ManagerConfig(), AttentionSpec())
        with fake_vllm(**{"vllm.v1.kv_cache_interface": mod("kvi", KVCacheGroup=KVCacheGroup)}):
            self.assertEqual(LC.one_layer_kv_group("x", c), "G")
            self.assertIsNone(LC.one_layer_kv_group("x", None))
        with fake_vllm(**{"vllm.v1.kv_cache_interface": mod("kvi")}):
            self.assertIsNone(LC.one_layer_kv_group("x", c))
        self.assertEqual(seen, [{"x": c}])

    def test_create_group_builders(self):
        class NewGroup:
            def create_metadata_builders(self, vllm_config, device, kernel_block_size=None, num_metadata_builders=1,
                                         kv_cache_group=None):
                self.args = (vllm_config, device, kernel_block_size, kv_cache_group)

        class OldGroup_:
            def create_metadata_builders(self, vllm_config, device, kernel_block_size=None, num_metadata_builders=1):
                self.args = (vllm_config, device, kernel_block_size)
        g = LC.create_group_builders(NewGroup(), "c", "d", 16, kv_cache_group="KG")
        self.assertEqual(g.args, ("c", "d", 16, "KG"))
        self.assertEqual(LC.create_group_builders(NewGroup(), "c", "d", None).args, ("c", "d", None, None))
        self.assertEqual(LC.create_group_builders(OldGroup_(), "c", "d", 16, kv_cache_group="KG").args, ("c", "d", 16))


class _Backend:
    def __init__(self, name):
        self.name = name


class _KVModule:
    def __init__(self, backend):
        self._b = backend

    def get_attn_backend(self):
        return self._b


def _layout_cfg():
    cc = types.SimpleNamespace(kv_cache_layout=None)
    cc.get_resolved_kv_cache_layout = lambda: ("resolved", cc.kv_cache_layout)
    return types.SimpleNamespace(cache_config=cc)


def _layout_mod(seen, new):
    """backends.utils fake: get_supported_kv_cache_layouts + resolve_kv_cache_layout of the new (layer_configs) or
    old (kv_cache_specs) signature, recording what the resolver received."""
    def supported(backends):
        return [Layout("LBNHC")]
    if new:
        def resolve(vllm_config, supported_layouts, layer_configs=None):
            seen.append(("layer_configs", list(layer_configs)))
            vllm_config.cache_config.kv_cache_layout = "L"
    else:
        def resolve(vllm_config, supported_layouts, kv_cache_specs=None):
            seen.append(("kv_cache_specs", list(kv_cache_specs)))
            vllm_config.cache_config.kv_cache_layout = "L"
    return mod("bu", get_supported_kv_cache_layouts=supported, resolve_kv_cache_layout=resolve)


_KVI_VIEWS = dict(KVCacheTensor=object, compute_layout_strides=lambda *a, **k: None,
                  create_kv_cache_views=lambda *a, **k: None)


def _single_env(layer_name="x"):
    env = CV.LayerEnv.__new__(CV.LayerEnv)
    env.lc, env.vllm_config = LC, _layout_cfg()
    env.attn, env.layer_name = _KVModule(_Backend("B")), layer_name
    return env


class SingleCachePlanTest(unittest.TestCase):
    """``LayerEnv._single_cache_plan``: the served spec (model-wide grouping) and the layout resolved from it, through
    the layer-config API of a new vLLM and the spec API of an old one."""

    def test_new_api_resolves_served_spec_in_layer_config(self):
        own, served = AttentionSpec(16, tag="own"), AttentionSpec(32, tag="served")
        cfg = LayerConfig(ManagerConfig(), own)
        grouped, seen = [], []

        def get_global_kv_cache_groups(vllm_config, layer_configs):
            grouped.append(layer_configs)
            return [Group({"x": served})]
        au = mod("au", get_kv_cache_layer_configs=lambda c: {"x": cfg},
                 get_kv_cache_spec=lambda c: self.fail("old API used on a new vLLM"))
        env = _single_env()
        with fake_vllm(**{"vllm.v1.worker.gpu.attn_utils": au,
                          "vllm.v1.core.kv_cache_planning": mod("p", get_global_kv_cache_groups=get_global_kv_cache_groups),
                          "vllm.v1.kv_cache_interface": mod("kvi", **_KVI_VIEWS),
                          "vllm.v1.attention.backends.utils": _layout_mod(seen, True)}):
            plan = env._single_cache_plan()
            self.assertIs(env._single_cache_plan(), plan)     # computed once
        self.assertIs(plan[0], served)
        self.assertEqual(plan[1], ("resolved", "L"))
        self.assertEqual(grouped, [[{"x": cfg}]])
        self.assertEqual(seen, [("layer_configs", [dataclasses.replace(cfg, spec=served)])])
        self.assertIs(seen[0][1][0].manager_config, cfg.manager_config)

    def test_old_api_resolves_served_spec(self):
        own, served = AttentionSpec(16, tag="own"), AttentionSpec(32, tag="served")
        seen = []
        au = mod("au", get_kv_cache_spec=lambda c: {"x": own})
        planning = mod("p", get_global_kv_cache_groups=lambda vllm_config, kv_cache_specs: [OldGroup(["x"], served)])
        env = _single_env()
        with fake_vllm(**{"vllm.v1.worker.gpu.attn_utils": au, "vllm.v1.core.kv_cache_planning": planning,
                          "vllm.v1.kv_cache_interface": mod("kvi", **_KVI_VIEWS),
                          "vllm.v1.attention.backends.utils": _layout_mod(seen, False)}):
            plan = env._single_cache_plan()
        self.assertEqual(plan, (served, ("resolved", "L")))
        self.assertEqual(seen, [("kv_cache_specs", [served])])

    def test_layer_not_grouped_or_no_attention(self):
        a = AttentionSpec()
        au = mod("au", get_kv_cache_spec=lambda c: {"y": a})
        planning = mod("p", get_global_kv_cache_groups=lambda vllm_config, kv_cache_specs: [OldGroup(["y"], a)])
        mods = {"vllm.v1.worker.gpu.attn_utils": au, "vllm.v1.core.kv_cache_planning": planning,
                "vllm.v1.kv_cache_interface": mod("kvi", **_KVI_VIEWS),
                "vllm.v1.attention.backends.utils": _layout_mod([], False)}
        with fake_vllm(**mods):
            self.assertEqual(_single_env("x")._single_cache_plan(), (None, None))
            env = _single_env("y")
            env.attn = None
            self.assertEqual(env._single_cache_plan(), (None, None))

    def test_missing_apis_give_no_plan(self):
        a = AttentionSpec()
        au = mod("au", get_kv_cache_spec=lambda c: {"x": a})
        planning = mod("p", get_global_kv_cache_groups=lambda vllm_config, kv_cache_specs: [OldGroup(["x"], a)])
        kvi = mod("kvi", **_KVI_VIEWS)
        for missing in ("vllm.v1.worker.gpu.attn_utils", "vllm.v1.core.kv_cache_planning",
                        "vllm.v1.kv_cache_interface"):
            mods = {"vllm.v1.worker.gpu.attn_utils": au, "vllm.v1.core.kv_cache_planning": planning,
                    "vllm.v1.kv_cache_interface": kvi, "vllm.v1.attention.backends.utils": _layout_mod([], False)}
            del mods[missing]
            with self.subTest(missing=missing), fake_vllm(**mods):
                try:    # the suite's conftest turns an escaping (or chained) ModuleNotFoundError into a skip
                    plan = _single_env()._single_cache_plan()
                except ImportError as e:
                    plan = f"ImportError: {e}"
                self.assertEqual(plan, (None, None))


class InitCachesTest(unittest.TestCase):
    """``LayerEnv.init_caches`` with and without layer configs: the layout resolver's input, the slot-mapping flag
    (manager's on a new vLLM), the one-layer engine-core group handed to the builders of a new vLLM only."""

    class AttentionGroup:
        def __init__(self, backend, names, spec, gid):
            self.backend, self.names, self.spec, self.gid = backend, names, spec, gid
            self.metadata_builders = []

        def create_metadata_builders(self, vllm_config, device, kernel_block_size=None, num_metadata_builders=1,
                                     kv_cache_group=None):
            self.built = (kernel_block_size, kv_cache_group)

    class KVCacheGroup:
        @classmethod
        def from_layers(cls, layer_configs):
            return ("G",) + tuple(layer_configs)

    @staticmethod
    def _rec(key, bs):
        return {"key": key, "block_size": bs,
                "kv_window": [{"pages": types.SimpleNamespace(shape=(2, bs, 8), dtype="torch.bfloat16")}]}

    def _run(self, configs, specs, seen, new):
        env = _single_env()
        env.device = "cpu"
        env.cache_records = lambda extra: {"x": self._rec("x", 16), "y": self._rec("y", 4)}
        env.ref = {"steps": [{"extra": {}}]}
        found = [("x", "m.x", _KVModule(_Backend("B1"))), ("y", "m.y", _KVModule(_Backend("B2")))]
        kvi = mod("kvi", AttentionSpec=AttentionSpec, **({"KVCacheGroup": self.KVCacheGroup} if new else {}))
        torch_mod = sys.modules.get("torch") or types.ModuleType("torch")
        with fake_vllm(**{"vllm.v1.worker.utils": mod("wu", AttentionGroup=self.AttentionGroup),
                          "vllm.v1.kv_cache_interface": kvi,
                          "vllm.v1.attention.backends.utils": _layout_mod(seen, new)}), \
                mock.patch.dict(sys.modules, {"torch": torch_mod}):
            return env, env.init_caches(found, specs, configs)

    def test_new_api(self):
        a, b = AttentionSpec(16, tag="a"), AttentionSpec(4, tag="b")
        cfgs = {"x": LayerConfig(ManagerConfig(), a), "y": LayerConfig(ManagerConfig(RingManager), b)}
        seen = []
        env, caches = self._run(cfgs, {"x": a, "y": b}, seen, True)
        self.assertEqual(seen, [("layer_configs", [cfgs["x"], cfgs["y"]])])
        self.assertEqual(env.kv_layout, ("resolved", "L"))
        self.assertEqual([c.name for c in caches], ["x", "y"])
        self.assertEqual([c.uses_slot_mapping for c in caches], [True, False])
        self.assertEqual(caches[0].group.built, (16, ("G", "x")))
        self.assertEqual(caches[1].group.built, (4, ("G", "y")))
        self.assertEqual([c.fmt for c in caches], ["bf16", "bf16"])

    def test_old_api(self):
        a, b = AttentionSpec(16, tag="a"), AttentionSpec(4, uses_slot_mapping=False, tag="b")
        seen = []
        env, caches = self._run(None, {"x": a, "y": b}, seen, False)
        self.assertEqual(seen, [("kv_cache_specs", [a, b])])
        self.assertEqual([c.uses_slot_mapping for c in caches], [True, False])
        self.assertEqual(caches[0].group.built, (16, None))

    def test_refuses_cache_set_mismatch(self):
        a = AttentionSpec(16)
        env = _single_env()
        env.cache_records = lambda extra: {"x": self._rec("x", 16)}
        env.ref = {"steps": [{"extra": {}}]}
        with fake_vllm(**{"vllm.v1.worker.utils": mod("wu", AttentionGroup=self.AttentionGroup),
                          "vllm.v1.kv_cache_interface": mod("kvi", AttentionSpec=AttentionSpec)}), \
                mock.patch.dict(sys.modules, {"torch": sys.modules.get("torch") or types.ModuleType("torch")}):
            with self.assertRaises(RuntimeError):
                env.init_caches([("x", "m.x", _KVModule("B")), ("y", "m.y", _KVModule("B"))], {"x": a, "y": a})


if __name__ == "__main__":
    unittest.main()
