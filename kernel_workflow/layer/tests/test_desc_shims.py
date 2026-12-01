"""CPU tests of the desc shims (W1, ``mk.desc/1``): ``layer/shims/sglang/mimo_v2_full_moe.py`` and
``layer/shims/vllm/deepseek_v4_csa_moe.py`` with fake framework objects (no torch / SGLang / vLLM), their AST
declarations and registry (``scripts/desc_shims.py``), the DSv4 shim's capability probe of the installed aiter's
all-reduce numerics (fake aiter trees), and a READS check: every framework name a shim declares in ``DESC_READS``
exists in each framework source tree found (``resolve_source``, AST only).

Source trees: ``MK_DESC_SHIM_TREES`` (``<framework>=<dir>`` items separated by ``os.pathsep``; ``<dir>`` holds the
top-level package) plus the defaults below and the installed package (``importlib.util.find_spec``, not imported) --
in the SGLang image that is the image's own ``/sgl-workspace/sglang/python``. A tree that is absent is skipped; a
framework with no tree at all skips its READS test."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_LAYER = os.path.dirname(_HERE)
for p in (os.path.join(_LAYER, "scripts"), os.path.join(_LAYER, "runtime"), _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import desc_shims as DS  # noqa: E402
from mk_runtime import desc as D  # noqa: E402
from test_desc import FakeT  # noqa: E402

MK = "/nfs/data/dev_ji/avo/monokernel_dev"
V = f"{MK}/_scratch/ver_robust"
DEFAULT_TREES = {"sglang": [f"{V}/src/sglang-385262cabb/python"],
                 "vllm": [f"{V}/src/vllm-5aea30579", f"{MK}/vllm"]}
MIMO = DS.shim_path("sglang", "mimo_v2.full_moe")
DSV4 = DS.shim_path("vllm", "deepseek_v4.csa_moe")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trees(framework):
    """{label: src root} of the source trees of ``framework`` present here."""
    out = {}
    for item in os.environ.get("MK_DESC_SHIM_TREES", "").split(os.pathsep):
        fw, _, d = item.partition("=")
        if fw == framework and os.path.isdir(d):
            out[f"env:{d}"] = d
    for d in DEFAULT_TREES[framework]:
        if os.path.isdir(os.path.join(d, framework)):
            out[d] = d
    try:
        spec = importlib.util.find_spec(framework)
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        root = os.path.dirname(list(spec.submodule_search_locations)[0])
        out.setdefault(f"installed:{root}", root)
    return out


class RegistryTest(unittest.TestCase):
    def test_both_shims_declare_their_contract(self):
        got = {(fw, fam): decl for fw, fam, _, decl in DS.available()}
        self.assertIn(("sglang", "mimo_v2.full_moe"), got)
        self.assertIn(("vllm", "deepseek_v4.csa_moe"), got)
        for (fw, fam), decl in got.items():
            self.assertEqual(decl["FRAMEWORK"], fw)
            self.assertEqual(decl["FAMILY"], fam)
            self.assertTrue(decl["TARGET"].startswith(fw + "."))
            self.assertEqual(len(decl["VERSIONS"]["versions"]), 2)
            self.assertEqual(set(decl["VERSIONS"]["src_commits"]), set(decl["VERSIONS"]["versions"]))
            self.assertTrue(all(len(c) == 40 for c in decl["VERSIONS"]["src_commits"].values()))
            self.assertTrue(decl["DESC_READS"])
        sgl = got[("sglang", "mimo_v2.full_moe")]
        self.assertEqual(sgl["VERSIONS"]["src_commits"], {
            "0.5.23.dev20261115+gd33d81fa9a": "22e1cb6d98476a936dad7e7e336b0d59f5055cbe",
            "0.5.23.dev20261126+g512127045d": "385262cabbae1ce315ce0576e0219b4e56f29288"})
        self.assertEqual(sgl["NATIVE"]["ar"]["round"], "trunc")
        self.assertNotIn("NATIVE", got[("vllm", "deepseek_v4.csa_moe")])     # probed, not a literal

    def test_find_by_task(self):
        meta = {"framework": {"name": "sglang"}, "candidate_bind": {"target": "sglang.srt.models.mimo_v2:MiMoV2DecoderLayer"}}
        fam, path, _ = DS.for_task(meta, "full_moe")
        self.assertEqual((fam, path), ("mimo_v2.full_moe", MIMO))
        self.assertIsNone(DS.for_task(meta, "dense_mlp"))
        self.assertIsNone(DS.for_task(dict(meta, framework={"name": "vllm"}), "full_moe"))
        self.assertIsNone(DS.for_task({"framework": {"name": "sglang"}}, "full_moe"))
        self.assertEqual(DS.for_task({"framework": {"name": "vllm"}, "candidate_bind": {
            "target": "vllm.models.deepseek_v4.amd.model:DeepseekV4DecoderLayer"}}, "csa_moe")[0], "deepseek_v4.csa_moe")

    def test_shim_rel_matches_the_runtime(self):
        self.assertEqual(DS.shim_rel("sglang", "mimo_v2.full_moe"), D.shim_rel("sglang", "mimo_v2.full_moe"))
        self.assertEqual(DS.shim_rel("sglang", "mimo_v2.full_moe"), "mk_shims/sglang/mimo_v2_full_moe.py")
        self.assertEqual((DS.SHIM_DIR, DS.DESC_FILE, DS.DESC_ABI), (D.SHIM_DIR, D.SPEC_FILE, D.ABI))

    def test_import_loads_no_framework(self):
        """A shim imports nothing heavy at import (the guard loads it by path inside the serving process)."""
        code = ("import importlib.util, sys\n"
                "for i, p in enumerate(sys.argv[1:]):\n"
                "    s = importlib.util.spec_from_file_location(f's{i}', p); m = importlib.util.module_from_spec(s)\n"
                "    s.loader.exec_module(m)\n"
                "print(sorted(n for n in ('torch', 'sglang', 'vllm', 'aiter', 'flydsl', 'mk_runtime') if n in sys.modules))")
        r = subprocess.run([sys.executable, "-c", code, MIMO, DSV4], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "[]")


class Pool:
    def __init__(self, k, v, dtype=None):
        self.k, self.v, self.dtype = k, v, dtype

    def get_key_buffer(self, lid):
        assert lid == 7
        return self.k

    def get_value_buffer(self, lid):
        assert lid == 7
        return self.v


def fake_sglang(pool, r2t, world=4):
    """sys.modules entries for the two SGLang modules the MiMo shim imports."""
    fc = types.ModuleType("sglang.srt.model_executor.forward_context")
    fc.get_token_to_kv_pool = lambda: pool
    fc.get_req_to_token_pool = lambda: types.SimpleNamespace(req_to_token=r2t)
    ps = types.ModuleType("sglang.srt.distributed.parallel_state")
    ps.get_tp_group = lambda: types.SimpleNamespace(world_size=world)
    return {"sglang.srt.model_executor.forward_context": fc, "sglang.srt.distributed.parallel_state": ps}


def i64(ptr):
    return FakeT("torch.int64", (1,), (1,), 8, ptr)


class MimoShimTest(unittest.TestCase):
    def setUp(self):
        self.S = load(MIMO, "_t_mimo_shim")
        self.layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(attn=types.SimpleNamespace(layer_id=7)))
        self.fb = types.SimpleNamespace(out_cache_loc=i64(0x1000), seq_lens=i64(0x2000), req_pool_indices=i64(0x3000))

    def describe(self, bt=140001, kdtype="torch.float8_e4m3fnuz", pool_dtype=None, **kw):
        k = FakeT(kdtype, (1000, 1, 192), (192, 192, 1), 1, 0x7f0000000000)
        v = FakeT(kdtype, (1000, 1, 128), (128, 128, 1), 1, 0x7f1000000000)
        r2t = FakeT("torch.int32", (49, bt), (bt, 1), 4, 0x7f2000000000)
        with mock.patch.dict(sys.modules, fake_sglang(Pool(k, v, pool_dtype), r2t)):
            return self.S.describe(self.layer, self.fb, **kw), self.S.tensors(self.layer)

    def test_matches(self):
        self.assertTrue(self.S.matches("0.5.23.dev20261115+gd33d81fa9a"))
        self.assertTrue(self.S.matches("0.5.23.dev20261126+g512127045d"))
        for v in ("0.5.24.dev20261201+g0123456789", "0.5.23", None, 5):
            self.assertFalse(self.S.matches(v))

    def test_describe_new_and_old_rows(self):
        for bt in (140001, 140004):
            d, t = self.describe(bt=bt)
            self.assertEqual(sorted(t), ["k_cache", "req_to_token", "v_cache"])
            self.assertEqual((d["width"], d["tp_world"]), (1, 4))         # defaults: out_cache_loc, the TP group
            self.assertEqual(D.field(d, "index.kv.table_row_stride"), bt)
            self.assertEqual((d["cache"]["k"]["fmt"], d["cache"]["k"]["block_size"], d["cache"]["k"]["stride"]),
                             ("fp8_e4m3fnuz", 1, [192, 192, 1]))
            self.assertEqual((d["index"]["kv"]["slot_es"], d["index"]["kv"]["seq_es"], d["index"]["kv"]["rows_es"],
                              d["index"]["kv"]["table_es"]), (8, 8, 8, 4))
            self.assertEqual(d["native"]["ar"]["round"], "trunc")
            self.assertEqual(D.validate(d), [])
        self.assertNotEqual(D.key_tag(self.describe(bt=140001)[0]), D.key_tag(self.describe(bt=140004)[0]))

    def test_explicit_width_and_uint8_store(self):
        d, _ = self.describe(width=1, tp_world=4)
        self.assertEqual((d["width"], d["tp_world"]), (1, 4))
        # a uint8 store: the pool's logical dtype names the format
        d, _ = self.describe(kdtype="torch.uint8", pool_dtype="torch.float8_e4m3fnuz")
        self.assertEqual(d["cache"]["k"]["fmt"], "fp8_e4m3fnuz")
        self.assertEqual(D.validate(d), [])
        # an unknown store with no logical dtype: no format -> refused by validate
        d, _ = self.describe(kdtype="torch.uint8")
        self.assertTrue(any("unsupported fmt None" in p for p in D.validate(d)))

    def test_bf16_pools_refused_by_an_fp8_build(self):
        k = FakeT("torch.bfloat16", (1000, 1, 192), (192, 192, 1), 2, 0x7f0000000000)
        v = FakeT("torch.bfloat16", (1000, 1, 128), (128, 128, 1), 2, 0x7f1000000000)
        r2t = FakeT("torch.int32", (49, 140001), (140001, 1), 4, 0x7f2000000000)
        with mock.patch.dict(sys.modules, fake_sglang(Pool(k, v), r2t)):
            d = self.S.describe(self.layer, self.fb)
        self.assertEqual(D.validate(d), [])          # intrinsically fine
        p = D.validate(d, {"supports": {"cache.k.fmt": ["fp8_e4m3fnuz"]}})
        self.assertTrue(any("cache.k.fmt 'bf16' not supported" in x for x in p), p)

    def test_renamed_field_raises(self):
        layer = types.SimpleNamespace(self_attn=types.SimpleNamespace())
        with mock.patch.dict(sys.modules, fake_sglang(Pool(None, None), None)):
            with self.assertRaises(AttributeError):
                self.S.describe(layer, self.fb)


def fake_aiter(root, flags, py):
    os.makedirs(os.path.join(root, "jit"))
    os.makedirs(os.path.join(root, "dist", "device_communicators"))
    with open(os.path.join(root, "jit", "optCompilerConfig.json"), "w") as fh:
        json.dump({"module_custom_all_reduce": {"flags_extra_hip": flags}}, fh)
    if py is not None:
        with open(os.path.join(root, "dist", "device_communicators", "custom_all_reduce.py"), "w") as fh:
            fh.write(py)
    return root


DSV4_SPECS = {   # role -> (module path, shape, stride, dtype, es)
    "swa": ("swa_cache_layer", (40, 64, 584), (37440, 584, 1), "torch.uint8", 1),
    "compressed": ("", (40, 64, 584), (37440, 584, 1), "torch.uint8", 1),
    "idx_key": ("indexer.k_cache", (40, 64, 132), (8640, 132, 1), "torch.uint8", 1),
    "state": ("compressor.state_cache", (40, 4, 2048), (8208, 2048, 1), "torch.float32", 4),
    "idx_state": ("indexer.compressor.state_cache", (40, 4, 512), (2160, 512, 1), "torch.float32", 4),
}


def dsv4_layer(slot_dtype="torch.int64", bt_es=4, record=584):
    """A fake DeepseekV4DecoderLayer: layer.attn with the five cache modules, and attn_metadata by prefix."""
    attn = types.SimpleNamespace(prefix="model.layers.3.attn", compress_ratio=4, topk_indices_buffer=None)
    attn.indexer = types.SimpleNamespace(k_cache=types.SimpleNamespace(prefix="model.layers.3.attn.indexer.k_cache",
                                                                       compress_ratio=4),
                                         compressor=types.SimpleNamespace(state_cache=types.SimpleNamespace(
                                             prefix="model.layers.3.attn.indexer.compressor.state_cache",
                                             block_size=4)))
    attn.compressor = types.SimpleNamespace(state_cache=types.SimpleNamespace(
        prefix="model.layers.3.attn.compressor.state_cache", block_size=4))
    attn.swa_cache_layer = types.SimpleNamespace(prefix="model.layers.3.attn.swa")
    md = {}
    for i, (role, (path, shape, stride, dt, es)) in enumerate(DSV4_SPECS.items()):
        mod = attn
        for part in [p for p in path.split(".") if p]:
            mod = getattr(mod, part)
        if role in ("swa", "compressed"):
            shape = shape[:2] + (record,)
        mod.kv_cache = FakeT(dt, shape, stride, es, 0x7f0000000000 + (i << 32))
        slot = FakeT(slot_dtype, (1,), (1,), 8 if slot_dtype == "torch.int64" else 4, 0x1000 + i)
        bt = FakeT("torch.int32" if bt_es == 4 else "torch.int64", (1, 16), (16, 1), bt_es, 0x2000 + i)
        m = types.SimpleNamespace(slot_mapping=slot, num_decode_tokens=1)
        if role == "idx_key":
            m.decode = types.SimpleNamespace(block_table=bt)          # the indexer's decode metadata
        else:
            m.block_table = bt
        if role == "swa":
            m.decode_swa_indices = FakeT("torch.int32", (1, 128), (128, 1), 4, 0x3000)
            m.decode_swa_lens = FakeT("torch.int32", (1,), (1,), 4, 0x3100)
        md[mod.prefix] = m
    return types.SimpleNamespace(attn=attn), md


class DSv4ShimTest(unittest.TestCase):
    def setUp(self):
        self.S = load(DSV4, "_t_dsv4_shim")

    def test_matches(self):
        self.assertTrue(self.S.matches("0.32.1rc1.dev602+g5d35ce393.rocm100"))
        self.assertTrue(self.S.matches("0.34.1rc1.dev173+g5aea30579.rocm100"))
        self.assertFalse(self.S.matches("0.35.0"))

    def test_describe_five_caches(self):
        layer, md = dsv4_layer()
        d = self.S.describe(layer, md, tp_world=4)
        self.assertEqual(d["width"], 1)
        c = d["cache"]
        self.assertEqual({r: c[r]["fmt"] for r in c}, {"swa": "fp8_ds_mla_584", "compressed": "fp8_ds_mla_584",
                                                       "idx_key": "idx_fp8_132", "state": "fp32_state",
                                                       "idx_state": "fp32_state"})
        self.assertEqual({r: (c[r]["entries_per_page"], c[r]["block_size"]) for r in c},
                         {"swa": (64, 64), "compressed": (64, 256), "idx_key": (64, 256), "state": (4, 4),
                          "idx_state": (4, 4)})
        self.assertEqual((c["compressed"]["page_bytes"], c["state"]["page_bytes"], c["idx_key"]["page_bytes"]),
                         (37440, 32832, 8640))
        ix = d["index"]
        self.assertEqual({r: (ix[r]["slot_es"], ix[r]["table_es"]) for r in ix}, {r: (8, 4) for r in DSV4_SPECS})
        self.assertEqual(sorted(ix["swa"]["extra"]), ["decode_swa_indices", "decode_swa_lens"])
        self.assertEqual(ix["swa"]["extra"]["decode_swa_lens"]["es"], 4)
        self.assertEqual(D.validate(d), [])
        self.assertEqual(sorted(self.S.tensors(layer)), sorted(
            ["attn", "attn.swa_cache_layer", "attn.indexer.k_cache", "attn.compressor.state_cache",
             "attn.indexer.compressor.state_cache"]))

    def test_negatives(self):
        layer, md = dsv4_layer(record=576)          # a record format change (no scale bytes)
        p = D.validate(self.S.describe(layer, md, tp_world=4))
        self.assertTrue(any("last dim 576 != fmt fp8_ds_mla_584 record 584" in x for x in p), p)
        layer, md = dsv4_layer(slot_dtype="torch.int32")      # a slot element size the kernel did not build for
        d = self.S.describe(layer, md, tp_world=4)
        self.assertEqual(D.validate(d), [])
        p = D.validate(d, {"supports": {"index.state.slot_es": [8]}})
        self.assertEqual(p, ["index.state.slot_es 4 not supported by this build ([8])"])
        layer, md = dsv4_layer()
        md.pop(layer.attn.indexer.k_cache.prefix)
        with self.assertRaises(KeyError):
            self.S.describe(layer, md, tp_world=4)
        with self.assertRaises(TypeError):
            self.S.describe(layer, [md], tp_world=4)

    def test_native_probe(self):
        with tempfile.TemporaryDirectory() as t:
            old = fake_aiter(os.path.join(t, "old"), [], "def custom_all_reduce(): pass  # ar_ll_gfx9\n")
            new = fake_aiter(os.path.join(t, "new"),
                             ["f'-DOPUS_FP32_to_BF16_DEFAULT={os.environ.get(\"OPUS_FP32_to_BF16_DEFAULT\", 5)}'"],
                             "def _should_fly_oneshot(): pass\nLAMPORT = 1\n")
            rta = fake_aiter(os.path.join(t, "rta"), ["-DOPUS_FP32_to_BF16_DEFAULT=4"], None)
            o, n, r = (self.S.native(x)["ar"] for x in (old, new, rta))
            self.assertEqual((o["round"], o["order"]), ("trunc", "self_first"))
            self.assertTrue(o["verified"])
            self.assertEqual((n["round"], n["order"], n["verified"]), ("rne", "rank_asc", False))
            self.assertIn("unverified until the W4 GPU probe", n["note"])
            self.assertNotIn("round", r)                    # mode 4 (rta): no declaration -> the guard refuses
            self.assertNotIn("order", r)                    # file unreadable
            self.assertEqual(self.S.native(os.path.join(t, "none")), {"ar": {}})
        no_aiter = mock.patch.dict(sys.modules)
        with no_aiter:
            sys.modules.pop("aiter", None)
            with mock.patch.object(sys, "path", [os.path.join(t, "nowhere")]):
                self.assertEqual(self.S.native(), {"ar": {}})     # no aiter on sys.path: no declaration
            with tempfile.TemporaryDirectory() as t:              # located on sys.path (by file, never imported)
                fake_aiter(os.path.join(t, "aiter"), ["-DOPUS_FP32_to_BF16_DEFAULT=5"],
                           "def _should_fly_oneshot(): pass\n")
                open(os.path.join(t, "aiter", "__init__.py"), "w").close()
                with mock.patch.object(sys, "path", ["", t]):
                    self.assertEqual((self.S.native()["ar"]["round"], self.S.native()["ar"]["order"]),
                                     ("rne", "rank_asc"))

    def test_aiter_root_from_sys_modules_and_deleted_cwd(self):
        """Review fix: the imported ``aiter`` module (``sys.modules``: editable installs, meta-path finders, namespace
        packages that no ``sys.path`` scan finds) locates the package first -- by its ``__path__``, else its
        ``__file__``; a fake without either falls back to the scan; a deleted cwd skips the ``""`` entry instead of
        raising (the shim is loaded at admit: NATIVE is computed at import)."""
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(sys.modules):
            ed = fake_aiter(os.path.join(t, "src", "aiter"), ["-DOPUS_FP32_to_BF16_DEFAULT=1"], None)  # no __init__
            for mod in (types.SimpleNamespace(__path__=[os.path.join(t, "gone"), ed]),
                        types.SimpleNamespace(__file__=os.path.join(ed, "__init__.py"))):
                if not hasattr(mod, "__path__"):
                    open(os.path.join(ed, "__init__.py"), "w").close()
                sys.modules["aiter"] = mod
                with mock.patch.object(sys, "path", [os.path.join(t, "nowhere")]):
                    self.assertEqual(self.S._aiter_root(), ed)
                    self.assertEqual(self.S.native()["ar"]["round"], "trunc")
            sys.modules["aiter"] = types.SimpleNamespace()        # a stub without a location: the sys.path scan
            with mock.patch.object(sys, "path", [os.path.join(t, "src")]):
                self.assertEqual(self.S._aiter_root(), ed)
            sys.modules.pop("aiter")

            def gone():
                raise FileNotFoundError(2, "cwd deleted")
            with mock.patch.object(os, "getcwd", gone), mock.patch.object(sys, "path", ["", os.path.join(t, "src")]):
                self.assertEqual(self.S._aiter_root(), ed)
            with mock.patch.object(os, "getcwd", gone), mock.patch.object(sys, "path", [""]):
                self.assertIsNone(self.S._aiter_root())


class ReadsTest(unittest.TestCase):
    """Every DESC_READS name of a shim in every source tree of its framework found here (AST; no import)."""

    def check(self, path, framework):
        decl = DS.declared(path)
        found = trees(framework)
        if not found:
            self.skipTest(f"no {framework} source tree here")
        for label, root in sorted(found.items()):
            with self.subTest(tree=label):
                self.assertEqual(DS.resolve_source(decl["DESC_READS"], root), [])

    def test_mimo_reads_in_every_sglang_tree(self):
        self.check(MIMO, "sglang")

    def test_dsv4_reads_in_every_vllm_tree(self):
        self.check(DSV4, "vllm")

    def test_resolver_reports_missing(self):
        with tempfile.TemporaryDirectory() as t:
            os.makedirs(os.path.join(t, "fw", "m"))
            with open(os.path.join(t, "fw", "m", "x.py"), "w") as fh:
                fh.write("class B:\n    y: int\nclass A(B):\n    def __init__(self):\n        self.z = 1\n"
                         "def f(): pass\n")
            reads = {"fw.m.x": ["A.z", "A.y", "f", "A.w", ("g", "f"), ("g", None)], "fw.m.nope": ["q"]}
            self.assertEqual(DS.resolve_source(reads, t), ["fw.m.nope: no source file under " + t, "fw.m.x:A.w"])


if __name__ == "__main__":
    unittest.main()
