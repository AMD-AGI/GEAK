"""CPU tests of the W1 (``mk.desc/1``) second slice: the vLLM DeepSeek-V4 csa_moe desc kernel -- a cache-table
build spec (``desc_shims.caches_spec``: the shim's ``CACHES`` / ``TENSOR_KEYS`` x the build's mk_guard.json tensor
specs, no build parameters), the all-reduce rounding as ONE build constant driven by the Contract
(``desc_shims.ar_sites`` / ``set_ar_round``, cross-checked by ``ar_numerics``), ``guard_retrofit --desc
vllm/deepseek_v4.csa_moe`` on a toy E1-like kernel_src, and the guard's verdicts with the real (vendored) DSv4 shim
on fake attention metadata / caches (``FakeT``) for both shim versions: the vLLM 0.32 build (aiter: trunc) and the
0.34 build (aiter 0.1.29: rne, source-read). Negative controls: a plain ``--kv-cache-dtype fp8_e4m3`` cache and an
int32 slot mapping are refused (layout ``desc: ...``), a numerics mismatch is refused (framework ``numerics``);
positive: matching numerics are admitted. A DSv4 kernel without mk_desc.json keeps the V3 / U5 path."""

import json
import os
import shutil
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_LAYER = os.path.dirname(_HERE)
for p in (os.path.join(_LAYER, "scripts"), os.path.join(_LAYER, "runtime"), _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import desc_shims as DS  # noqa: E402
import fuse_gate as FG  # noqa: E402
import guard_retrofit as GR  # noqa: E402
import stage_templates as ST  # noqa: E402
from mk_runtime import desc as D  # noqa: E402
from test_desc import FakeT  # noqa: E402
from test_desc_shims import DSV4_SPECS, dsv4_layer, fake_aiter, load  # noqa: E402
from test_mk_guard import G, GuardBase  # noqa: E402

OLD = "0.32.1rc1.dev602+g5d35ce393.rocm100"
NEW = "0.34.1rc1.dev173+g5aea30579.rocm100"
FAMILY = "deepseek_v4.csa_moe"
TARGET = "vllm.models.deepseek_v4.amd.model:DeepseekV4DecoderLayer"
BIND = {"kind": "rebind", "target": TARGET, "impl_module": "mk_adapter", "impl_attr": "MkDeepseekV4DecoderLayer",
        "file": "kernel_src/mk_adapter.py"}
FW_NEW = {"name": "vllm", "commit": "5aea30579", "src_commit": "5aea30579ad672c3c35be43112b7a1f7b293a09e",
          "version": NEW}
FACTS = [  # the n2_e1 task's facts/kv.json caches (value profiles dropped)
    {"key": "model.layers.4.attn", "path": "attn", "block_size": 256, "tokens_per_entry": 4, "page_shape": [64, 584],
     "page_dtype": "uint8", "kv_cache_dtype": "torch.uint8", "value_format": "bytes:fp8_ds_mla"},
    {"key": "model.layers.4.attn.indexer.k_cache", "path": "attn.indexer.k_cache", "block_size": 256,
     "tokens_per_entry": 4, "page_shape": [64, 132], "page_dtype": "uint8", "kv_cache_dtype": "torch.uint8",
     "value_format": "fp8_e4m3fnuz"},
    {"key": "model.layers.4.attn.indexer.compressor.state_cache", "path": "attn.indexer.compressor.state_cache",
     "block_size": 4, "tokens_per_entry": 1, "page_shape": [4, 512], "page_dtype": "float32",
     "kv_cache_dtype": "torch.float32", "value_format": "fp32"},
    {"key": "model.layers.4.attn.swa_cache", "path": "attn.swa_cache_layer", "block_size": 64, "tokens_per_entry": 1,
     "page_shape": [64, 584], "page_dtype": "uint8", "kv_cache_dtype": "torch.uint8",
     "value_format": "bytes:fp8_ds_mla"},
    {"key": "model.layers.4.attn.compressor.state_cache", "path": "attn.compressor.state_cache", "block_size": 4,
     "tokens_per_entry": 1, "page_shape": [4, 2048], "page_dtype": "float32", "kv_cache_dtype": "torch.float32",
     "value_format": "fp32"},
]
MK_CSA_MOE = textwrap.dedent("""\
    import stage_attn as _attn_mod
    HIDDEN = 4096
    # the bf16 store of both in-kernel all-reduces
    AR_ROUND = "rne"   # E1 as frozen (its Contract says trunc)


    def build(width, n_blocks, tag=""):
        dtag = globals().get("__mk_desc_tag__")
        return f"mk_csa_moe_w{width}_b{n_blocks}{tag}" + (f"_{dtag}" if dtag else "")
    """)
STAGE_ATTN = "ENT_PER_BLK = 64\nREC = 576\n"
STAGE_SHARED_DOWN = ("AR = False                      # tp > 1: the standalone launcher all-reduces\n"
                     "AR_ROUND = ''                   # \"rne\" | \"trunc\" (\"\" without one)\n")
ADAPTER = textwrap.dedent("""\
    from mk_runtime import desc as _D
    from mk_runtime import guard
    import mk_csa_moe as K
    HID = K.HIDDEN


    class MkDeepseekV4DecoderLayer:
        def forward(self, x):
            if not guard.admit(self, "ks", lambda: {}, init=lambda: None, group=None, desc=lambda: None):
                return x
            return guard.call(self, "ks", lambda: _D.variant("ks", {}, None).build(1, 304), lambda: x)
    """)


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def _r(path):
    with open(path) as fh:
        return json.load(fh)


def _stages(attn="trunc", experts="trunc"):
    return {"layer_kind": "csa_moe", "stages": [
        {"id": "hc_attn", "inputs": [], "outputs": []},
        {"id": "attn", "inputs": [], "outputs": [], "allreduce": {"round": attn}},
        {"id": "shared_down", "inputs": [], "outputs": []},
        {"id": "experts_ar", "inputs": [], "outputs": [], "allreduce": {"round": experts}}]}


class Toy(unittest.TestCase):
    """An E1-like DSv4 csa_moe task (vLLM 0.34 stamp) + its trunc Contract + an installed kernel_src whose entry
    rounds the all-reduce RNE (the frozen E1 build)."""

    def setUp(self):
        G.reset()
        D.reset()
        self.addCleanup(G.reset)
        self.addCleanup(D.reset)
        self.d = tempfile.mkdtemp(prefix="mk_desc_dsv4_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.task = os.path.join(self.d, "task")
        _w(os.path.join(self.task, "meta.json"), {"framework": FW_NEW, "layer_kind": "csa_moe",
                                                  "candidate_bind": BIND, "tp": 4, "widths": [1]})
        _w(os.path.join(self.task, "facts", "kv.json"), {"schema": "mk.facts/1", "multi_cache": True, "caches": FACTS})
        self.contract = self.contract_with()
        self.src = os.path.join(self.d, "inst", "kernel_src")
        os.makedirs(self.src)
        for name, text in (("mk_csa_moe.py", MK_CSA_MOE), ("stage_attn.py", STAGE_ATTN),
                           ("stage_shared_down.py", STAGE_SHARED_DOWN), ("mk_adapter.py", ADAPTER)):
            with open(os.path.join(self.src, name), "w") as fh:
                fh.write(text)
        ST.vendor_runtime(self.src)

    def contract_with(self, attn="trunc", experts="trunc", name="contract"):
        c = os.path.join(self.d, name)
        _w(os.path.join(c, "stages.json"), _stages(attn, experts))
        return c

    def retrofit(self, name, contract=None, **kw):
        out = os.path.join(self.d, "out", name, "kernel_src")
        return GR.retrofit(self.src, self.task, out, contract or self.contract, **kw), out


class ArConstantTest(Toy):
    def test_sites(self):
        self.assertEqual(DS.ar_sites(self.src, "mk_csa_moe"), [("mk_csa_moe", "AR_ROUND", "rne")])  # AR False: none
        with open(os.path.join(self.src, "stage_experts_ar.py"), "w") as fh:     # a template stage with its AR on
            fh.write("AR = True\nAR_ROUND = 'trunc'\n")
        with open(os.path.join(self.src, "stage_input_ar.py"), "w") as fh:       # rounding=NAME to an AR call
            fh.write("import mk_ar\nROUNDING = \"trunc\"\n\n\ndef f():\n"
                     "    return mk_ar.allreduce_sum(n_elems=1, rounding=ROUNDING)\n")
        self.assertEqual(sorted(DS.ar_sites(self.src, "mk_csa_moe")),
                         [("mk_csa_moe", "AR_ROUND", "rne"), ("stage_experts_ar", "AR_ROUND", "trunc"),
                          ("stage_input_ar", "ROUNDING", "trunc")])
        # review fix: ar_numerics (the gate's desc static rule) is NOT widened by the extra sites -- as at eac2abbf it
        # reads the Contract, the entry's AR_ROUND and rounding="..." literals only; set_ar_round writes the others
        num, seen, probs = DS.ar_numerics(self.src, None, "mk_csa_moe")
        self.assertEqual((num, seen, probs), ({"ar_round": "rne"}, {"rne": ["mk_csa_moe.AR_ROUND"]}, []))

    def test_non_ar_rounding_name_is_not_a_site(self):
        """Review fix: a ``rounding=NAME`` of a non-AR store (callee without allreduce, module AR not True) is not an
        all-reduce site and set_ar_round never rewrites it; in a module whose ``AR`` is True any call's is one."""
        p = os.path.join(self.src, "stage_hc_norm.py")
        text = ("import mk_runtime.device as d\nSTORE_ROUND = 'trunc'\n\n\ndef f(v):\n"
                "    return d.from_f32(v, 'bf16', rounding=STORE_ROUND)\n")
        with open(p, "w") as fh:
            fh.write(text)
        rne_c = self.contract_with("rne", "rne", "contract_rne")
        self.assertEqual(DS.ar_sites(self.src, "mk_csa_moe"), [("mk_csa_moe", "AR_ROUND", "rne")])
        self.assertEqual(DS.set_ar_round(self.src, rne_c, "mk_csa_moe"), ("rne", [], []))
        r, ch, probs = DS.set_ar_round(self.src, self.contract, "mk_csa_moe")      # trunc: only the entry changes
        self.assertEqual((r, [c["module"] for c in ch], probs), ("trunc", ["mk_csa_moe"], []))
        self.assertEqual(open(p).read(), text)
        with open(p, "w") as fh:            # the same call in a module that declares its AR on: a site
            fh.write("AR = True\n" + text)
        self.assertIn(("stage_hc_norm", "STORE_ROUND", "trunc"), DS.ar_sites(self.src, "mk_csa_moe"))

    def test_contract_round_domain(self):
        """Review fix: a Contract round outside mk_runtime.device.ROUNDINGS (rta, a placeholder, a quote) is refused
        before anything is written."""
        self.assertEqual(DS.AR_ROUNDINGS, DS.literals(os.path.join(_LAYER, "runtime", "mk_runtime",
                                                                   "device.py"))["ROUNDINGS"])
        p = os.path.join(self.src, "mk_csa_moe.py")
        before = open(p).read()
        for bad in ("rta", "<fit>", 'rne"; import os; "', 5):
            c = self.contract_with(bad, bad, "bad")
            self.assertEqual(DS.contract_ar_round(c)[0], None)
            r, ch, probs = DS.set_ar_round(self.src, c, "mk_csa_moe")
            self.assertEqual((r, ch), (None, []))
            self.assertIn("is not one of ('rne', 'trunc')", probs[0])
            self.assertEqual(open(p).read(), before)
            res, out = self.retrofit("bad", c, desc=f"vllm/{FAMILY}", force=True)
            self.assertFalse(res["ok"])
            self.assertFalse(os.path.exists(out))

    def test_frozen_e1_is_ambiguous_against_its_contract(self):
        num, seen, probs = DS.ar_numerics(self.src, self.contract, "mk_csa_moe")
        self.assertEqual(num, {})
        self.assertEqual(seen["rne"], ["mk_csa_moe.AR_ROUND"])
        self.assertEqual(sorted(seen["trunc"]), ["contract attn.allreduce.round", "contract experts_ar.allreduce.round"])

    def test_set_ar_round(self):
        p = os.path.join(self.src, "mk_csa_moe.py")
        before = open(p).read()
        r, ch, probs = DS.set_ar_round(self.src, self.contract, "mk_csa_moe")
        self.assertEqual((r, probs), ("trunc", []))
        self.assertEqual(ch, [{"module": "mk_csa_moe", "const": "AR_ROUND", "old": "rne", "new": "trunc"}])
        self.assertEqual(open(p).read(), before.replace('AR_ROUND = "rne"', 'AR_ROUND = "trunc"'))   # value only
        self.assertEqual(DS.ar_numerics(self.src, self.contract, "mk_csa_moe")[0], {"ar_round": "trunc"})
        self.assertEqual(DS.set_ar_round(self.src, self.contract, "mk_csa_moe")[1], [])            # idempotent
        # the shared_down template's switched-off AR_ROUND '' is not a site and is never written
        self.assertEqual(open(os.path.join(self.src, "stage_shared_down.py")).read(), STAGE_SHARED_DOWN)

    def test_set_ar_round_refuses(self):
        p = os.path.join(self.src, "mk_csa_moe.py")
        before = open(p).read()
        for c, why in ((self.contract_with("rne", "trunc", "mixed"), "disagree"),
                       (self.contract_with(None, None, "none"), "states allreduce.round"),
                       (os.path.join(self.d, "nope"), "no Contract")):
            r, ch, probs = DS.set_ar_round(self.src, c, "mk_csa_moe")
            self.assertEqual(ch, [])
            self.assertIn(why, probs[0])
        with open(p, "w") as fh:
            fh.write(before.replace('AR_ROUND = "rne"', 'AR_ROUND = "r" + "ne"'))
        r, ch, probs = DS.set_ar_round(self.src, self.contract, "mk_csa_moe")
        self.assertIn("no all-reduce rounding constant", probs[0])
        os.remove(p)
        self.assertIn("no all-reduce rounding constant", DS.set_ar_round(self.src, self.contract, "mk_csa_moe")[2][0])


class CachesSpecTest(Toy):
    def test_spec_from_the_shim_and_the_build_layout(self):
        decl = DS.declared(DS.shim_path("vllm", FAMILY))
        self.assertEqual(set(decl["CACHES"]), set(decl["TENSOR_KEYS"]))
        doc = FG.guard_doc(self.task, self.contract, self.src)
        spec, p = DS.caches_spec(self.src, "vllm", FAMILY, "mk_csa_moe", decl, doc, tp_world=4, widths=[1])
        self.assertEqual(p, [])
        self.assertEqual(spec["build_params"], {})
        s = spec["supports"]
        self.assertEqual({r: s[f"cache.{r}.fmt"] for r in decl["CACHES"]},
                         {"swa": ["fp8_ds_mla_584"], "compressed": ["fp8_ds_mla_584"], "idx_key": ["idx_fp8_132"],
                          "state": ["fp32_state"], "idx_state": ["fp32_state"]})
        self.assertEqual({r: (s[f"cache.{r}.entries_per_page"], s[f"cache.{r}.block_size"]) for r in decl["CACHES"]},
                         {"swa": ([64], [64]), "compressed": ([64], [256]), "idx_key": ([64], [256]),
                          "state": ([4], [4]), "idx_state": ([4], [4])})
        self.assertEqual(s["cache.compressed.page_bytes"], {"min": 64 * 584, "multiple_of": 16})
        self.assertEqual({k: v for k, v in s.items() if k.startswith("index.swa.")},
                         {"index.swa.slot_es": [8], "index.swa.table_es": [4]})
        self.assertEqual((s["width"], s["tp_world"]), ([1], [4]))
        # the fake layer's descriptor (the five caches as the shim describes them) validates
        layer, md = dsv4_layer()
        self.assertEqual(D.validate(load(DS.shim_path("vllm", FAMILY), "_t_dsv4_c").describe(layer, md, tp_world=4),
                                    spec), [])

    def test_no_spec(self):
        decl = DS.declared(DS.shim_path("vllm", FAMILY))
        doc = FG.guard_doc(self.task, self.contract, self.src)
        doc["tensors"].pop("attn.indexer.k_cache")
        spec, p = DS.caches_spec(self.src, "vllm", FAMILY, "mk_csa_moe", decl, doc)
        self.assertIsNone(spec)
        self.assertIn("idx_key: no mk_guard.json tensor spec 'attn.indexer.k_cache'", p[0])
        spec, p = DS.caches_spec(self.src, "sglang", "mimo_v2.full_moe", "mk_full_moe",
                                 DS.declared(DS.shim_path("sglang", "mimo_v2.full_moe")), doc)
        self.assertIsNone(spec)
        self.assertIn("declares no CACHES", p[0])
        spec, p = DS.caches_spec(self.src, "vllm", FAMILY, "mk_nope", decl, FG.guard_doc(self.task, self.contract,
                                                                                         self.src))
        self.assertIn("entry 'mk_nope'", p[0])


class RetrofitTest(Toy):
    def test_trunc_and_rne_rebuilds(self):
        before = FG.tree_sha(self.src)
        rne_c = self.contract_with("rne", "rne", "contract_rne")
        for name, c, want in (("trunc", self.contract, "trunc"), ("rne", rne_c, "rne")):
            r, out = self.retrofit(name, c, desc=f"vllm/{FAMILY}")
            self.assertTrue(r["ok"], r["problems"])
            self.assertEqual(FG.tree_sha(self.src), before)                           # the source never written
            self.assertEqual(DS.literals(os.path.join(out, "mk_csa_moe.py"))["AR_ROUND"], want)
            self.assertEqual(r["desc_info"]["ar_round_set"],
                             [] if want == "rne" else [{"module": "mk_csa_moe", "const": "AR_ROUND", "old": "rne",
                                                        "new": "trunc"}])
            # review fix: a rewrite is a device change flagged at the top level (re-gate), like runtime_refreshed_device
            if want == "rne":
                self.assertNotIn("source_changed_device", r)
            else:
                self.assertEqual(r["source_changed_device"], ["mk_csa_moe.AR_ROUND: rne->trunc"])
            g = _r(os.path.join(out, "mk_guard.json"))
            self.assertEqual((g["numerics"], g["desc"]["build_param_dims"], g["desc"]["shim"]["file"]),
                             ({"ar_round": want}, [], "mk_shims/vllm/deepseek_v4_csa_moe.py"))
            self.assertEqual(g["tensors"]["attn"]["stride"], [None, 584, 1])           # V3 tensor specs unchanged
            spec = _r(os.path.join(out, "mk_desc.json"))
            self.assertEqual((spec["entry"], spec["build_params"], spec["numerics"]["ar_round"],
                              spec["numerics"]["constants"]), ("mk_csa_moe", {}, want, ["mk_csa_moe.AR_ROUND"]))
            self.assertEqual(open(os.path.join(out, "mk_shims", "vllm", "deepseek_v4_csa_moe.py")).read(),
                             open(DS.shim_path("vllm", FAMILY)).read())
            self.assertEqual(r["guard"]["desc"]["vendored_is_shared"], True)
            self.assertEqual(r["guard"]["desc"]["spec_problems"], [])
            self.assertEqual(D.load_spec(out)[1], [])

    def test_ambiguous_contract_refused(self):
        r, out = self.retrofit("mixed", self.contract_with("rne", "trunc", "mixed"), desc=f"vllm/{FAMILY}")
        self.assertFalse(r["ok"])
        self.assertIn("disagree on allreduce.round", r["problems"][0])
        self.assertFalse(os.path.exists(out))

    def test_old_path_unchanged(self):
        r, out = self.retrofit("v3")
        self.assertTrue(r["ok"], r["problems"])
        self.assertNotIn("desc_info", r)
        for f in ("mk_desc.json", "mk_shims"):
            self.assertFalse(os.path.exists(os.path.join(out, f)))
        self.assertEqual(open(os.path.join(out, "mk_csa_moe.py")).read(), MK_CSA_MOE)       # AR_ROUND untouched
        g = _r(os.path.join(out, "mk_guard.json"))
        want = FG.guard_doc(self.task, self.contract, self.src)
        want.update(generated_by="guard_retrofit", retrofit_of=self.src)
        self.assertEqual(g, json.loads(json.dumps(want)))

    def test_static_rules(self):
        r, out = self.retrofit("trunc", desc=f"vllm/{FAMILY}")
        self.assertTrue(r["ok"], r["problems"])
        ws = os.path.dirname(out)
        for f in ("meta.json",):
            shutil.copy(os.path.join(self.task, f), os.path.join(ws, f))
        # the vendored (shared) DSv4 shim passes the adapter's static rules (no importlib, no framework code run)
        self.assertEqual([x for x in FG.static_problems(ws, BIND) if "mk_shims" in x], [])
        self.assertEqual(FG.desc_static_problems(ws, BIND, self.contract), [])
        # numerics: the build (trunc) against an rne Contract is ambiguous at the gate
        self.assertIn("ambiguous", FG.desc_static_problems(ws, BIND, self.contract_with("rne", "rne", "c2"))[0])
        # an adapter launching the entry imported directly
        with open(os.path.join(out, "mk_adapter.py"), "a") as fh:
            fh.write("\n\ndef _bad():\n    return K.build(1, 304)\n")
        self.assertTrue(any("launches the entry module mk_csa_moe imported directly" in x
                            for x in FG.desc_static_problems(ws, BIND, self.contract)))


class Layer:
    """A fake DeepseekV4DecoderLayer instance (the guard keeps its per-instance cache on it)."""

    def __init__(self, attn):
        self.attn = attn


def plain_fp8_layer():
    """vLLM 0.34 --kv-cache-dtype fp8_e4m3: plain per-tensor fp8 rows [pages, 64, 512] for the SWA / main caches."""
    layer, md = dsv4_layer()
    for m in (layer.attn, layer.attn.swa_cache_layer):
        t = m.kv_cache
        m.kv_cache = FakeT("torch.float8_e4m3fn", (40, 64, 512), (32768, 512, 1), 1, t.data_ptr())
    return layer, md


class GuardTest(Toy, GuardBase):
    """The retrofitted toy kernel under the guard with the real vendored DSv4 shim, both shim versions."""

    def setUp(self):
        Toy.setUp(self)
        env = {k: v for k, v in os.environ.items() if k not in (G.ALLOW_ENV, G.STRICT_ENV, G.REPORT_ENV)}
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        self.ks = {}
        rne_c = self.contract_with("rne", "rne", "contract_rne")
        for name, c in (("trunc", self.contract), ("rne", rne_c)):
            r, out = self.retrofit(name, c, desc=f"vllm/{FAMILY}")
            self.assertTrue(r["ok"], r["problems"])
            self.ks[name] = out
        t = tempfile.mkdtemp(prefix="aiter_", dir=self.d)
        self.aiter = {   # the two images' aiter builds (desc shim native() probes them)
            OLD: fake_aiter(os.path.join(t, "old"), [], "def custom_all_reduce(): pass  # ar_ll_gfx9\n"),
            NEW: fake_aiter(os.path.join(t, "new"), ["-DOPUS_FP32_to_BF16_DEFAULT=5"],
                            "def _should_fly_oneshot(): pass\n")}

    def image(self, version):
        """Installed vLLM ``version`` and its aiter: the vendored shims' NATIVE as probed there."""
        self.installed(version)
        for ks in self.ks.values():
            mod, err = D.load_shim(ks)
            self.assertIsNone(err)
            p = mock.patch.object(mod, "NATIVE", mod.native(self.aiter[version]))
            p.start()
            self.addCleanup(p.stop)

    def run_admit(self, name, layer, md):
        ks = self.ks[name]
        shim, _ = D.load_shim(ks)
        spec = D.load_spec(ks)[0]
        owner = Layer(layer.attn)

        def dsc():
            return shim.describe(owner, md, width=1, tp_world=4)
        ok, err = self.admit(ks, lambda: shim.tensors(owner), owner=owner, desc=dsc,
                             init=lambda: D.variant(ks, spec, dsc()))
        return ok, err, dsc

    def test_new_image_numerics(self):
        self.image(NEW)
        ok, err, _ = self.run_admit("trunc", *dsv4_layer())         # E1 as its Contract says: refused
        self.assertFalse(ok)
        self.assertIn("numerics: built with ar_round 'trunc', the installed framework's native ar.round is 'rne'", err)
        self.assertEqual(self.engaged[0]["category"], "framework")
        G.reset()
        ok, err, dsc = self.run_admit("rne", *dsv4_layer())          # rebuilt from the rne-fitted Contract: admitted
        self.assertTrue(ok, err)
        tag = D.key_tag(dsc())
        self.assertEqual(self.engaged[0]["desc"], f"ok {tag}")
        K = D.variant(self.ks["rne"], D.load_spec(self.ks["rne"])[0], dsc())
        self.assertEqual((K.AR_ROUND, K.build(1, 304)), ("rne", f"mk_csa_moe_w1_b304_{tag}"))

    def test_old_image_numerics(self):
        self.image(OLD)
        ok, err, _ = self.run_admit("trunc", *dsv4_layer())
        self.assertTrue(ok, err)
        G.reset()
        ok, err, _ = self.run_admit("rne", *dsv4_layer())
        self.assertFalse(ok)
        self.assertIn("numerics: built with ar_round 'rne', the installed framework's native ar.round is 'trunc'", err)

    def test_numerics_not_skipped_by_allow(self):
        self.image(NEW)
        with mock.patch.dict(os.environ, {G.ALLOW_ENV: "1"}):
            ok, err, _ = self.run_admit("trunc", *dsv4_layer())
        self.assertFalse(ok)
        self.assertIn("numerics: built with ar_round 'trunc'", err)

    def test_plain_fp8_cache_refused(self):
        self.image(NEW)
        ok, err, _ = self.run_admit("rne", *plain_fp8_layer())
        self.assertFalse(ok)
        self.assertEqual(self.engaged[0]["category"], "layout")
        self.assertIn("desc: cache.swa.fmt 'fp8_e4m3' not supported by this build (['fp8_ds_mla_584'])", err)
        self.assertIn("desc: cache.compressed.fmt 'fp8_e4m3' not supported by this build", err)
        self.assertTrue(self.engaged[0]["desc"].startswith("desc: "), self.engaged[0])

    def test_int32_slot_refused(self):
        self.image(NEW)
        ok, err, _ = self.run_admit("rne", *dsv4_layer(slot_dtype="torch.int32"))
        self.assertFalse(ok)
        self.assertEqual(self.engaged[0]["category"], "layout")
        self.assertIn("desc: index.swa.slot_es 4 not supported by this build ([8])", err)

    def test_uncovered_version_refused(self):
        self.image(NEW)
        G.reset()
        self.installed("0.35.0")
        ok, err, _ = self.run_admit("rne", *dsv4_layer())
        self.assertFalse(ok)
        self.assertIn("is not covered by desc shim deepseek_v4.csa_moe", err)

    def test_absent_decode_swa_fields(self):
        """vLLM leaves ``decode_swa_indices`` / ``decode_swa_lens`` None outside a decode batch (the E1 kernel never
        reads them): still a valid descriptor, admitted (another key tag)."""
        self.image(NEW)
        layer, md = dsv4_layer()
        m = md[layer.attn.swa_cache_layer.prefix]
        m.decode_swa_indices, m.decode_swa_lens = None, None
        ok, err, dsc = self.run_admit("rne", layer, md)
        self.assertTrue(ok, err)
        self.assertEqual(dsc()["index"]["swa"]["extra"], {})

    def test_relayout_key(self):
        """Another page padding is the same build (strides are run-time arguments): one key tag per layout, no
        build parameter."""
        layer, md = dsv4_layer()
        S = load(DS.shim_path("vllm", FAMILY), "_t_dsv4_g")
        a = S.describe(layer, md, tp_world=4)
        t = layer.attn.kv_cache
        layer.attn.kv_cache = FakeT(t.dtype, t.shape, (37504,) + tuple(t.stride()[1:]), 1, t.data_ptr())
        b = S.describe(layer, md, tp_world=4)
        spec = D.load_spec(self.ks["rne"])[0]
        self.assertEqual((D.validate(a, spec), D.validate(b, spec)), ([], []))
        self.assertNotEqual(D.key_tag(a), D.key_tag(b))
        self.assertEqual(D.build_params(b, spec), {})


class ShimFmtTest(unittest.TestCase):
    def test_fmt_from_the_cache_dtype(self):
        S = load(DS.shim_path("vllm", FAMILY), "_t_dsv4_f")
        d = S.describe(*dsv4_layer(), tp_world=4)
        self.assertEqual(d["cache"]["swa"]["fmt"], "fp8_ds_mla_584")
        d = S.describe(*plain_fp8_layer(), tp_world=4)
        self.assertEqual((d["cache"]["swa"]["fmt"], d["cache"]["compressed"]["fmt"], d["cache"]["idx_key"]["fmt"]),
                         ("fp8_e4m3", "fp8_e4m3", "idx_fp8_132"))
        self.assertEqual(sorted(S.tensors(dsv4_layer()[0])), sorted(S.TENSOR_KEYS.values()))
        self.assertEqual(set(S.TENSOR_KEYS), set(DSV4_SPECS))


if __name__ == "__main__":
    unittest.main()
