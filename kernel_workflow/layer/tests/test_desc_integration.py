"""CPU tests of the W1 (``mk.desc/1``) integration around the descriptor runtime: ``desc_shims`` (the mk_desc.json of a
decode_attention parameter block, the build's all-reduce numerics, the mk_guard.json desc additions),
``guard_retrofit --desc`` (and its old path unchanged), ``fuse_gate`` (prepare's ``write_desc``, the static rule for a
vendored shim, ``guard.desc`` records), ``handback`` (support.json framework list, init.py shim pick) and the guard's
support.json list check -- on a toy MiMo-like kernel_src (no torch / flydsl / SGLang). End to end: the retrofitted toy
kernel is admitted by the guard for the old (140004) and new (140001) req_to_token rows and built per layout."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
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
import handback as H  # noqa: E402
import stage_templates as ST  # noqa: E402
from mk_runtime import desc as D  # noqa: E402
from test_desc import mimo_desc  # noqa: E402
from test_mk_guard import G, SGL_ATTN_TEMPLATE, SGL_FW, SGL_LAYOUT, GuardBase, Owner, sgl_tensors  # noqa: E402

TARGET = "sglang.srt.models.mimo_v2:MiMoV2DecoderLayer"
BIND = {"kind": "rebind", "target": TARGET, "impl_module": "mk_adapter", "impl_attr": "MkMiMoV2DecoderLayer",
        "file": "kernel_src/mk_adapter.py"}
NEW = "0.5.23.dev20261126+g512127045d"
STAGE_ATTN = textwrap.dedent("""\
    # --- parameters (params.py renders this block from op_spec.json) -------------
    WIDTH = 1                       # decode rows per call
    N_Q_HEADS = 16
    N_KV_HEADS = 1
    QK_DIM = 192
    V_DIM = 128
    KV_FMT = 'fp8_e4m3fnuz'
    BLOCK_SIZE = 1
    BT_STRIDE = 140004              # block_table row stride in int32 elements
    BT_ROWS = 'req_pool'
    KV_PAGE_STRIDE = 192
    KV_HEAD_STRIDE = 192
    KV_X = 0
    KV_SPLIT = True
    KV_V_PAGE_STRIDE = 128
    KV_V_HEAD_STRIDE = 128
    # --- end of parameters -------------------------------------------------------
    SEQ_BYTES = 8
    PAGE_BYTES = KV_PAGE_STRIDE
    ROW_BYTES = BT_STRIDE * 4
    """)
MK_FULL_MOE = textwrap.dedent("""\
    import stage_attn as _attn_mod
    AR_ROUND = "trunc"


    def kernel_name(width):
        tag = globals().get("__mk_desc_tag__")
        return f"mk_full_moe_w{width}" + (f"_{tag}" if tag else "")
    """)
ADAPTER = "class MkMiMoV2DecoderLayer:\n    pass\n"
GOOD_ADAPTER = textwrap.dedent("""\
    from mk_runtime import desc as _D
    from mk_runtime import guard
    import mk_full_moe as K
    WIDTHS = (1,)
    HIDDEN = K.HIDDEN


    class MkMiMoV2DecoderLayer:
        def forward(self, x):
            if not guard.admit(self, "ks", lambda: {}, init=lambda: None, desc=lambda: None):
                return x
            K_ = _D.variant("ks", {}, None)
            return K_.build(1)
    """)


class Toy(unittest.TestCase):
    """A MiMo-like layer task + Contract + installed kernel_src (old image: row 140004)."""

    def setUp(self):
        G.reset()
        D.reset()
        self.addCleanup(G.reset)
        self.addCleanup(D.reset)
        self.d = tempfile.mkdtemp(prefix="mk_desc_int_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.task, self.contract = os.path.join(self.d, "task"), os.path.join(self.d, "contract")
        self.meta = {"framework": SGL_FW, "layer_kind": "full_moe", "candidate_bind": BIND, "tp": 4}
        _w(os.path.join(self.task, "meta.json"), self.meta)
        _w(os.path.join(self.task, "facts", "kv.json"), {"caches": []})
        _w(os.path.join(self.contract, "stages.json"), {"layer_kind": "full_moe", "stages": [
            {"id": "input_ar", "inputs": [], "outputs": [], "allreduce": {"round": "trunc"}},
            {"id": "attn", "inputs": [], "outputs": [], "template": SGL_ATTN_TEMPLATE,
             "kv_write": {"layout": SGL_LAYOUT, "numerics": {"tol": 0.125}}}]})
        ws = os.path.join(self.d, "inst")
        shutil.copytree(self.task, ws)
        self.src = os.path.join(ws, "kernel_src")
        os.makedirs(self.src)
        for name, text in (("stage_attn.py", STAGE_ATTN), ("mk_full_moe.py", MK_FULL_MOE), ("mk_adapter.py", ADAPTER)):
            with open(os.path.join(self.src, name), "w") as fh:
                fh.write(text)
        FG.write_kv_layout(ws, self.contract)
        ST.vendor_runtime(self.src)
        with open(os.path.join(self.src, "mk_runtime", "guard.py"), "w") as fh:     # a stale vendored guard
            fh.write("# stale\n")
        with open(os.path.join(self.src, "mk_runtime", "gone.py"), "w") as fh:      # no longer in the runtime
            fh.write("# gone\n")

    def retrofit(self, name="kernel_src", **kw):
        """(guard_retrofit.retrofit result, its --out)."""
        out = os.path.join(self.d, "out", name)
        return GR.retrofit(self.src, self.task, out, self.contract, **kw), out


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def _r(path):
    with open(path) as fh:
        return json.load(fh)


class DescSpecTest(Toy):
    def test_spec_from_the_parameter_block(self):
        self.assertEqual(DS.template_modules(self.src), ["stage_attn"])
        spec, p = DS.desc_spec(self.src, "sglang", "mimo_v2.full_moe", "mk_full_moe", tp_world=4)
        self.assertEqual(p, [])
        self.assertEqual(spec["build_params"], {"stage_attn": {
            "BT_STRIDE": "index.kv.table_row_stride", "KV_PAGE_STRIDE": "cache.k.page_stride",
            "KV_HEAD_STRIDE": "cache.k.stride.1", "KV_V_PAGE_STRIDE": "cache.v.page_stride",
            "KV_V_HEAD_STRIDE": "cache.v.stride.1"}})
        self.assertEqual(spec["defaults"]["stage_attn"]["BT_STRIDE"], 140004)
        sup = spec["supports"]
        self.assertEqual((sup["cache.k.fmt"], sup["cache.k.block_size"], sup["cache.k.tail_shape"],
                          sup["cache.v.tail_shape"], sup["cache.v.role"], sup["index.kv.table_es"],
                          sup["index.kv.slot_es"], sup["index.kv.seq_es"], sup["index.kv.rows_es"], sup["tp_world"]),
                         (["fp8_e4m3fnuz"], [1], [[1, 192]], [[1, 128]], ["v"], [4], [8], [8], [8], [4]))
        self.assertEqual(spec["shim"]["file"], "mk_shims/sglang/mimo_v2_full_moe.py")
        # the spec is a valid mk.desc/1 build spec and both images' layouts validate against it
        with open(os.path.join(self.src, "mk_desc.json"), "w") as fh:
            json.dump(spec, fh)
        sp, probs = D.load_spec(self.src)
        self.assertEqual(probs, [])
        for bt in (140004, 140001):
            self.assertEqual(D.validate(mimo_desc(bt=bt), sp), [])
        self.assertTrue(any("cache.k.fmt 'bf16'" in x for x in D.validate(mimo_desc(bt=140001, k=_bf16k()), sp)))

    def test_unsupported_template_layouts_get_no_spec(self):
        for old, new, want in (("KV_SPLIT = True", "KV_SPLIT = False", "only split K / V"),
                               ("BLOCK_SIZE = 1", "BLOCK_SIZE = 16", "only token-row pools"),
                               ("KV_X = 0", "KV_X = 8", "x-packed K"),
                               ("BT_ROWS = 'req_pool'", "BT_ROWS = ''", "only a req_pool table")):
            with self.subTest(edit=new):
                p = os.path.join(self.src, "stage_attn.py")
                with open(p, "w") as fh:
                    fh.write(STAGE_ATTN.replace(old, new))
                spec, probs = DS.desc_spec(self.src, "sglang", "mimo_v2.full_moe", "mk_full_moe")
                self.assertIsNone(spec)
                self.assertTrue(any(want in x for x in probs), probs)
        shutil.copy(os.path.join(self.src, "stage_attn.py"), os.path.join(self.src, "stage_attn2.py"))
        with open(os.path.join(self.src, "stage_attn.py"), "w") as fh:
            fh.write(STAGE_ATTN)
        spec, probs = DS.desc_spec(self.src, "sglang", "mimo_v2.full_moe", "mk_full_moe")
        self.assertIsNone(spec)
        self.assertIn("2 decode_attention parameter blocks", probs[0])
        spec, probs = DS.desc_spec(self.src, "vllm", "deepseek_v4.csa_moe", "mk_full_moe")
        self.assertIsNone(spec)            # DSv4: no decode_attention LAYOUT

    def test_numerics(self):
        self.assertEqual(DS.ar_numerics(self.src, self.contract, "mk_full_moe")[0], {"ar_round": "trunc"})
        with open(os.path.join(self.src, "mk_full_moe.py"), "a") as fh:
            fh.write("X = dict(rounding='rne')\n")
        num, seen, probs = DS.ar_numerics(self.src, self.contract, "mk_full_moe")
        self.assertEqual(num, {})
        self.assertIn("ambiguous", probs[0])
        self.assertEqual(DS.ar_numerics(self.src, None, "nope")[0], {"ar_round": "rne"})

    def test_desc_guard_frees_only_the_table_row(self):
        doc = FG.guard_doc(self.task, self.contract, self.src)
        spec, _ = DS.desc_spec(self.src, "sglang", "mimo_v2.full_moe", "mk_full_moe")
        g = DS.desc_guard(doc, spec, {"ar_round": "trunc"})
        self.assertEqual(doc["tensors"]["req_to_token"]["stride"], [140004, 1])        # input untouched
        self.assertEqual(g["tensors"]["req_to_token"]["stride"], [None, 1])
        self.assertEqual(g["tensors"]["k_cache"]["stride"], doc["tensors"]["k_cache"]["stride"])
        self.assertEqual(g["desc"], {"abi": "mk.desc/1", "spec": "mk_desc.json", "shim": spec["shim"],
                                     "build_param_dims": ["req_to_token.stride[0]"]})
        self.assertEqual(g["numerics"], {"ar_round": "trunc"})


def _bf16k():
    from test_desc import FakeT
    return FakeT("torch.bfloat16", (1000, 1, 192), (192, 192, 1), 2, 0x7f0000000000)


class RetrofitTest(Toy, GuardBase):
    def setUp(self):
        Toy.setUp(self)
        env = {k: v for k, v in os.environ.items() if k not in (G.ALLOW_ENV, G.STRICT_ENV, G.REPORT_ENV)}
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def test_desc_retrofit(self):
        before = FG.tree_sha(self.src)
        r, out = self.retrofit(desc="sglang/mimo_v2.full_moe")
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(FG.tree_sha(self.src), before)
        # mk_runtime refreshed: every file the shared runtime's, the stale one overwritten, the extra one removed
        rt = os.path.join(out, "mk_runtime")
        want = sorted(f for f in os.listdir(ST.RUNTIME_DIR) if f.endswith(".py"))
        self.assertEqual(sorted(f for f in os.listdir(rt) if f.endswith(".py")), want)
        for f in want:
            self.assertEqual(open(os.path.join(rt, f)).read(), open(os.path.join(ST.RUNTIME_DIR, f)).read(), f)
        self.assertIn("-mk_runtime/gone.py", r["runtime_removed"])
        # the shim vendored, byte-identical
        self.assertEqual(open(os.path.join(out, "mk_shims", "sglang", "mimo_v2_full_moe.py")).read(),
                         open(DS.shim_path("sglang", "mimo_v2.full_moe")).read())
        g = _r(os.path.join(out, "mk_guard.json"))
        self.assertEqual((g["desc"]["shim"]["file"], g["numerics"], g["tensors"]["req_to_token"]["stride"]),
                         ("mk_shims/sglang/mimo_v2_full_moe.py", {"ar_round": "trunc"}, [None, 1]))
        self.assertEqual(g["framework"]["version"], SGL_FW["version"])
        self.assertEqual(_r(os.path.join(out, "mk_desc.json"))["defaults"]["stage_attn"]["BT_STRIDE"], 140004)
        self.assertEqual(r["guard"]["spec_problems"], [])
        self.assertEqual(r["guard"]["desc"]["vendored_is_shared"], True)
        # end to end: the guard admits it on the new image's 140001 row (shim VERSIONS) and the old one's 140004
        for version, bt, tensors in ((NEW, 140001, _new_tensors()), (SGL_FW["version"], 140004, sgl_tensors())):
            G.reset()
            self.installed(version)
            d = mimo_desc(bt=bt)
            d["native"] = {"ar": {"round": "trunc", "order": "self_first"}}
            ok, err = self.admit(out, tensors, desc=lambda d=d: d,
                                 init=lambda d=d: D.variant(out, D.load_spec(out)[0], d))   # the adapter's init
            self.assertTrue(ok, err)
            self.assertEqual(self.engaged[0]["desc"], f"ok {D.key_tag(d)}")
            K = D.variant(out, D.load_spec(out)[0], d)
            self.assertEqual((K._attn_mod.BT_STRIDE, K._attn_mod.ROW_BYTES), (bt, bt * 4))
            self.assertEqual(K.kernel_name(1), f"mk_full_moe_w1_{D.key_tag(d)}")
        # a version the shim does not cover: refused (no ALLOW)
        G.reset()
        self.installed("0.5.24.dev20261201+g0123456789")
        ok, err = self.admit(out, _new_tensors(), desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertIn("is not covered by desc shim mimo_v2.full_moe", err)

    def test_old_path_unchanged(self):
        r, out = self.retrofit()
        self.assertTrue(r["ok"], r["problems"])
        self.assertNotIn("desc", r)
        # W5: a retrofit refreshes the vendored runtime files the shared runtime has (guard.py here); a file the
        # shared runtime lacks is left alone and nothing is removed (only --desc makes the runtime equal file for file)
        self.assertEqual(r["runtime_refreshed"], ["mk_runtime/guard.py"])
        self.assertNotIn("runtime_removed", r)
        self.assertEqual(open(os.path.join(out, "mk_runtime", "guard.py")).read(),
                         open(os.path.join(ST.RUNTIME_DIR, "guard.py")).read())
        self.assertTrue(os.path.isfile(os.path.join(out, "mk_runtime", "gone.py")))
        self.assertFalse(os.path.exists(os.path.join(out, "mk_desc.json")))
        self.assertFalse(os.path.exists(os.path.join(out, "mk_shims")))
        g = _r(os.path.join(out, "mk_guard.json"))
        self.assertNotIn("desc", g)
        self.assertNotIn("numerics", g)
        want = FG.guard_doc(self.task, self.contract, self.src)
        want.update(generated_by="guard_retrofit", retrofit_of=self.src)
        self.assertEqual(g, json.loads(json.dumps(want)))

    def test_bad_desc(self):
        r, out = self.retrofit(desc="sglang/nope")
        self.assertFalse(r["ok"])
        self.assertIn("no shim", r["problems"][0])
        self.assertFalse(os.path.exists(out))
        r, out = self.retrofit(desc="vllm/deepseek_v4.csa_moe")
        self.assertFalse(r["ok"])
        self.assertTrue(any("the task's framework is 'sglang'" in p or "the shim is for" in p for p in r["problems"]))
        self.assertFalse(os.path.exists(out))


def _new_tensors():
    from test_desc_guard import new_tensors
    return new_tensors()


class FuseGateTest(Toy):
    def ws(self):
        ws = os.path.join(self.d, "ws")
        shutil.copytree(self.task, ws)
        shutil.copytree(self.src, os.path.join(ws, "kernel_src"))
        FG.write_guard(ws, self.contract)
        return ws

    def test_write_desc(self):
        ws = self.ws()
        before = _r(os.path.join(ws, "kernel_src", "mk_guard.json"))
        rec = FG.write_desc(ws, self.meta, "full_moe", self.contract)
        self.assertEqual(rec["problems"], [])
        self.assertEqual((rec["stage"], rec["module"], rec["desc_file"]), ("attn", "stage_attn", "kernel_src/mk_desc.json"))
        g = _r(os.path.join(ws, "kernel_src", "mk_guard.json"))
        self.assertEqual({k: v for k, v in g.items() if k not in ("desc", "numerics", "tensors")},
                         {k: v for k, v in before.items() if k != "tensors"})
        self.assertEqual(g["numerics"], {"ar_round": "trunc"})
        self.assertTrue(os.path.isfile(os.path.join(ws, "kernel_src", "mk_shims", "sglang", "mimo_v2_full_moe.py")))
        rec2, _ = FG.guard_record(ws, BIND)
        self.assertEqual(rec2["desc"]["versions"], ["0.5.23.dev20261115+gd33d81fa9a", NEW])
        self.assertEqual((rec2["desc"]["vendored_is_shared"], rec2["desc"]["spec_problems"]), (True, []))

    def test_no_shim_or_no_template_writes_nothing(self):
        for meta, contract in ((dict(self.meta, candidate_bind=dict(BIND, target="sglang.srt.models.qwen3:X")),
                                self.contract),
                               (dict(self.meta, framework=dict(SGL_FW, name="vllm")), self.contract),
                               (self.meta, None)):
            ws = self.ws()
            g = open(os.path.join(ws, "kernel_src", "mk_guard.json")).read()
            self.assertIsNone(FG.write_desc(ws, meta, "full_moe", contract))
            self.assertEqual(open(os.path.join(ws, "kernel_src", "mk_guard.json")).read(), g)
            self.assertFalse(os.path.exists(os.path.join(ws, "kernel_src", "mk_desc.json")))
            self.assertFalse(os.path.exists(os.path.join(ws, "kernel_src", "mk_shims")))
            rec, _ = FG.guard_record(ws, BIND)
            self.assertNotIn("desc", rec)                       # the V3 record keeps its keys
            shutil.rmtree(ws)
        c2 = os.path.join(self.d, "c2")
        _w(os.path.join(c2, "stages.json"), {"stages": [{"id": "attn", "template": {"op": "paged_attention"}}]})
        ws = self.ws()
        self.assertIsNone(FG.write_desc(ws, self.meta, "full_moe", c2))

    def test_static_rule_for_vendored_shims(self):
        ws = self.ws()
        self.assertEqual(FG.static_problems(ws, BIND), [])
        FG.write_desc(ws, self.meta, "full_moe", self.contract)
        self.assertEqual(FG.static_problems(ws, BIND), [])         # the shared shim: the adapter's import rules
        p = os.path.join(ws, "kernel_src", "mk_shims", "sglang", "mimo_v2_full_moe.py")
        with open(p, "a") as fh:
            fh.write("\n# edited\n")
        probs = FG.static_problems(ws, BIND)
        self.assertTrue(probs and all("mk_shims/sglang/mimo_v2_full_moe.py" in x for x in probs), probs)
        rec, warns = FG.guard_record(ws, BIND)
        self.assertFalse(rec["desc"]["vendored_is_shared"])
        self.assertTrue(any("is not the shared desc shim" in w for w in warns))

    def test_write_desc_at_prepare_before_the_entry_exists(self):
        """Review fix: prepare runs before the fusion engineer writes mk_<kind>.py (a fresh task's kernel_src: the
        adapter, mk_runtime and the filled template stage): mk_desc.json / the guard keys are still written."""
        ws = self.ws()
        ks = os.path.join(ws, "kernel_src")
        os.remove(os.path.join(ks, "mk_full_moe.py"))
        self.assertEqual(sorted(f for f in os.listdir(ks) if f.endswith(".py")), ["mk_adapter.py", "stage_attn.py"])
        rec = FG.write_desc(ws, self.meta, "full_moe", self.contract)
        self.assertEqual(rec["problems"], [])
        spec = _r(os.path.join(ks, "mk_desc.json"))
        self.assertEqual((spec["entry"], spec["defaults"]["stage_attn"]["BT_STRIDE"]), ("mk_full_moe", 140004))
        g = _r(os.path.join(ks, "mk_guard.json"))
        self.assertEqual((g["numerics"], g["tensors"]["req_to_token"]["stride"]), ({"ar_round": "trunc"}, [None, 1]))
        # the entry is checked once the kernel exists: at admit (load_spec) and by the gate's desc static rule
        self.assertIn("entry 'mk_full_moe' is not a user module", " ".join(D.load_spec(ks)[1]))
        self.assertTrue(any("kernel_src/mk_full_moe.py cannot be read" in x
                            for x in FG.desc_static_problems(ws, BIND, self.contract)))

    def test_ambiguous_numerics_writes_nothing(self):
        """Review fix: an ambiguous all-reduce rounding (Contract trunc, a filled module rounding="rne") writes no
        mk_desc.json and no desc key (the kernel stays a V3 kernel) instead of a desc key without numerics."""
        ws = self.ws()
        ks = os.path.join(ws, "kernel_src")
        with open(os.path.join(ks, "stage_attn.py"), "a") as fh:
            fh.write("AR = dict(rounding=\"rne\")\n")
        g = open(os.path.join(ks, "mk_guard.json")).read()
        rec = FG.write_desc(ws, self.meta, "full_moe", self.contract)
        self.assertIn("ambiguous", rec["problems"][0])
        self.assertEqual(open(os.path.join(ks, "mk_guard.json")).read(), g)
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_desc.json")))
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_shims")))

    def test_desc_static_rule_not_widened_by_ar_sites(self):
        """Review fix (DSv4 slice): ``desc_shims.ar_sites`` (a MiMo ``stage_input_ar.ROUNDING`` passed as
        ``rounding=ROUNDING`` to the all-reduce) is used only by ``set_ar_round``; the gate's desc static rule /
        prepare numerics (``ar_numerics``) keep the eac2abbf sources -- Contract, the entry's AR_ROUND, rounding="..."
        literals -- so a MiMo desc kernel's verdict does not change with such a module (agreeing or not)."""
        ws = self.ws()
        ks = os.path.join(ws, "kernel_src")
        rec = FG.write_desc(ws, self.meta, "full_moe", self.contract)
        self.assertEqual(rec["problems"], [])
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write(GOOD_ADAPTER)
        base = FG.desc_static_problems(ws, BIND, self.contract)
        self.assertEqual(base, [])
        for r in ("trunc", "rne"):
            with open(os.path.join(ks, "stage_input_ar.py"), "w") as fh:
                fh.write(f"import mk_ar\nROUNDING = {r!r}\n\n\ndef f():\n"
                         "    return mk_ar.allreduce_sum(n_elems=1, rounding=ROUNDING)\n")
            self.assertIn(("stage_input_ar", "ROUNDING", r), DS.ar_sites(ks, "mk_full_moe"))
            self.assertEqual(FG.desc_static_problems(ws, BIND, self.contract), base, r)
            self.assertEqual(DS.ar_numerics(ks, self.contract, "mk_full_moe")[:3:2], ({"ar_round": "trunc"}, []))

    def test_desc_static_rule(self):
        """Review fix (high): the gate's desc static rule -- the adapter builds through desc.variant, passes desc= to
        admit, never launches the directly imported entry; the entry reads __mk_desc_tag__; WIDTHS within
        supports.width; mk_guard.json numerics the build's. A V3 kernel gets nothing."""
        ws = self.ws()
        ks = os.path.join(ws, "kernel_src")
        self.assertEqual(FG.desc_static_problems(ws, BIND, self.contract), [])       # V3 kernel: no rule
        FG.write_desc(ws, self.meta, "full_moe", self.contract)

        def adapter(text):
            with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
                fh.write(text)
            return FG.desc_static_problems(ws, BIND, self.contract)
        self.assertEqual(adapter(GOOD_ADAPTER), [])
        for edit, want in (
                (("_D.variant(", "_D.load_spec("), "never calls it"),
                (("return K_.build(1)", "return K.build(1)"), "launches the entry module mk_full_moe imported directly"),
                ((", desc=lambda: None", ""), "guard.admit without desc="),
                (("WIDTHS = (1,)", "WIDTHS = (1, 2)"), "WIDTHS [1, 2] outside mk_desc.json supports.width [1]")):
            probs = adapter(GOOD_ADAPTER.replace(*edit))
            self.assertTrue(any(want in x for x in probs), (edit, probs))
        probs = adapter(GOOD_ADAPTER.replace("from mk_runtime import desc as _D", "from mk_runtime.desc import variant")
                        .replace("_D.variant(", "variant("))
        self.assertEqual(probs, [])
        probs = adapter(GOOD_ADAPTER.replace("import mk_full_moe as K", "from mk_full_moe import build")
                        .replace("return K_.build(1)", "return build(1)"))
        self.assertTrue(any("imported directly" in x for x in probs), probs)
        adapter(GOOD_ADAPTER)
        with open(os.path.join(ks, "mk_full_moe.py"), "w") as fh:
            fh.write(MK_FULL_MOE.replace('globals().get("__mk_desc_tag__")', "None"))
        self.assertTrue(any("never reads __mk_desc_tag__" in x for x in FG.desc_static_problems(ws, BIND, self.contract)))
        with open(os.path.join(ks, "mk_full_moe.py"), "w") as fh:
            fh.write(MK_FULL_MOE.replace('AR_ROUND = "trunc"', 'AR_ROUND = "rne"'))
        self.assertTrue(any("ambiguous" in x for x in FG.desc_static_problems(ws, BIND, self.contract)))
        self.assertTrue(any("numerics {'ar_round': 'trunc'} != the build's {'ar_round': 'rne'}" in x
                            for x in FG.desc_static_problems(ws, BIND, None)))

    def test_desc_runtime_record(self):
        rows = [{"leg": "l1", "desc": "ok abc"}, {"leg": "l1", "desc": "ok abc"}, {"leg": "probe", "desc": "ok def"},
                {"leg": "census"}]
        self.assertEqual(FG.desc_runtime(rows), {"legs": {"l1": ["ok abc"], "probe": ["ok def"]},
                                                 "key_tags": ["abc", "def"], "validate": "ok"})
        rows.append({"leg": "hollow", "desc": "desc: cache.k.fmt 'fp8_e4m3fnuz' not supported"})
        self.assertEqual(FG.desc_runtime(rows)["validate"], "refused")
        self.assertEqual(FG.desc_runtime([{"leg": "l1"}])["validate"], "no_decision")
        # guard_runtime copies a decision's desc field only when it has one
        work = os.path.join(self.d, "work")
        _w(os.path.join(work, "guard", "l1", "guard.rank0.json"), {"rank": 0, "decisions": [
            {"phase": "admit", "admitted": True, "desc": "ok abc"}, {"phase": "admit", "admitted": True}]})
        rt = FG.guard_runtime(work)
        self.assertEqual([r.get("desc") for r in rt], ["ok abc", None])
        self.assertNotIn("desc", rt[1])


OTHER = "0.5.24.dev20261201+g0123456789"     # an SGLang build no desc shim lists


class VersionCoverageTest(Toy):
    """Cross-review fix (high): desc mode only for a task whose meta.framework.version the shim's VERSIONS lists; any
    other build keeps the V3 stamp path byte for byte (negative control) and prepare.json says why."""

    def ws(self, meta=None):
        ws = os.path.join(self.d, "ws")
        shutil.rmtree(ws, ignore_errors=True)
        shutil.copytree(self.task, ws)
        if meta is not None:
            _w(os.path.join(ws, "meta.json"), meta)
        shutil.copytree(self.src, os.path.join(ws, "kernel_src"))
        FG.write_guard(ws, self.contract)
        return ws

    def test_covers(self):
        decl = DS.declared(DS.shim_path("sglang", "mimo_v2.full_moe"))
        self.assertTrue(DS.covers(decl, SGL_FW["version"]))
        self.assertTrue(DS.covers(decl, NEW))
        for v in (OTHER, None, "", SGL_FW["version"] + " "):
            self.assertFalse(DS.covers(decl, v), v)
        self.assertFalse(DS.covers({}, NEW))
        self.assertFalse(DS.covers({"VERSIONS": ["x"]}, "x"))           # not the declared form

    def test_uncovered_version_writes_nothing(self):
        meta = dict(self.meta, framework=dict(SGL_FW, version=OTHER))
        ws = self.ws(meta)
        ks = os.path.join(ws, "kernel_src")
        before = {f: open(os.path.join(ks, f), "rb").read() for f in os.listdir(ks) if f.endswith((".json", ".py"))}
        rec = FG.write_desc(ws, meta, "full_moe", self.contract)
        self.assertEqual(set(rec), {"shim", "skipped", "versions"})
        self.assertIn(f"version {OTHER!r} not in desc shim sglang/mimo_v2.full_moe VERSIONS", rec["skipped"])
        self.assertIn("DESC_READS", rec["skipped"])
        self.assertEqual({f: open(os.path.join(ks, f), "rb").read() for f in os.listdir(ks)
                          if f.endswith((".json", ".py"))}, before)
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_desc.json")))
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_shims")))
        g = _r(os.path.join(ks, "mk_guard.json"))
        self.assertNotIn("desc", g)
        self.assertNotIn("numerics", g)
        self.assertEqual(g["tensors"]["req_to_token"]["stride"], [140004, 1])
        self.assertEqual(g["framework"]["version"], OTHER)               # the V3 stamp of its own build
        rec2, _ = FG.guard_record(ws, BIND)
        self.assertNotIn("desc", rec2)
        # control: a covered version on the same files gets desc mode
        ws = self.ws()
        self.assertEqual(FG.write_desc(ws, self.meta, "full_moe", self.contract)["problems"], [])
        self.assertIn("desc", _r(os.path.join(ws, "kernel_src", "mk_guard.json")))


class PrepareRequalifyTest(Toy):
    """A real ``fuse_gate prepare --direct`` (template fill faked: the toy decode_attention module) on a desc-shim
    task, then ``requalify seed`` with a pre-W1 kernel_src (no mk_desc.json) and ``check --static-only``: the seed
    carries the V3 mk_guard.json prepare writes without desc, no mk_desc.json / mk_shims, and the static verdict is
    the pre-W1 one (``write_desc`` disabled)."""

    def setUp(self):
        super().setUp()
        import requalify as RQ
        self.RQ = RQ
        os.makedirs(os.path.join(self.task, "kernel_src"), exist_ok=True)
        with open(os.path.join(self.task, "kernel_src", "mk_adapter.py"), "w") as fh:
            fh.write("# task stub adapter\n")
        self.sroot = os.path.join(self.d, "stage_tasks")
        _w(os.path.join(self.sroot, "attn", "op_spec.json"),
           {"template": {"op": "decode_attention", "ok": True, "version": 1, "sha256": "x"}})

        def fake_fill(task_dir, ws, force=False):
            ks = os.path.join(ws, "kernel_src")
            os.makedirs(ks, exist_ok=True)
            with open(os.path.join(ks, "stage_attn.py"), "w") as fh:
                fh.write(STAGE_ATTN)
            return {"ok": True, "problems": [], "template": "decode_attention", "version": 1, "sha256": "x"}
        p = mock.patch.object(ST, "fill", fake_fill)
        p.start()
        self.addCleanup(p.stop)
        self.old = os.path.join(self.d, "old_ks")          # the pre-W1 installed kernel (fresh runtime vendored)
        shutil.copytree(self.src, self.old)
        shutil.rmtree(os.path.join(self.old, "mk_runtime"))
        ST.vendor_runtime(self.old)

    def prepared(self, name):
        out = os.path.join(self.d, name)
        with contextlib.redirect_stdout(io.StringIO()):
            r = FG.prepare(self.task, out, direct=True, contract=self.contract, stage_root=self.sroot, force=True)
        self.assertTrue(r["ok"], r["problems"])
        return r

    def seed_and_check(self, r):
        ws = r["workspace"]
        s = self.RQ.seed(self.task, self.old, ws)
        self.assertTrue(s["ok"], s)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            g = FG.check(self.task, ws, phase="direct", static_only=True, contract=self.contract)
        return s, g

    def test_seed_of_a_pre_w1_kernel_is_a_v3_kernel(self):
        r = self.prepared("desc")
        self.assertEqual(r["desc"]["problems"], [])                 # prepare ran in desc mode
        ks = os.path.join(r["workspace"], "kernel_src")
        self.assertIn("desc", _r(os.path.join(ks, "mk_guard.json")))
        s, g = self.seed_and_check(r)
        self.assertEqual(s["guard_desc_dropped"], {"how": "regenerated",
                                                   "build_param_dims": ["req_to_token.stride[0]"]})
        self.assertIn("mk_desc.json", s["removed"])
        self.assertIn("mk_shims", s["removed"])
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_desc.json")))
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_shims")))
        doc = _r(os.path.join(ks, "mk_guard.json"))
        self.assertFalse({"desc", "numerics"} & set(doc))
        self.assertEqual(doc["tensors"]["req_to_token"]["stride"], [140004, 1])
        self.assertFalse(any("desc" in p for p in g["problems"]), g["problems"])
        self.assertEqual(FG.desc_static_problems(r["workspace"], BIND, self.contract), [])
        # the pre-W1 control: prepare without write_desc, the same seed and check
        with mock.patch.object(FG, "write_desc", return_value=None):
            r0 = self.prepared("v3")
        self.assertNotIn("desc", r0)
        ks0 = os.path.join(r0["workspace"], "kernel_src")
        s0, g0 = self.seed_and_check(r0)
        self.assertNotIn("guard_desc_dropped", s0)
        doc0 = _r(os.path.join(ks0, "mk_guard.json"))
        self.assertEqual({k: v for k, v in doc.items() if k != "task"}, {k: v for k, v in doc0.items() if k != "task"})
        self.assertEqual(sorted(os.listdir(ks)), sorted(os.listdir(ks0)))
        self.assertEqual((g["ok"], g["checks"]), (g0["ok"], g0["checks"]))
        strip = lambda ps, w: [p.replace(w, "<ws>") for p in ps]      # noqa: E731
        self.assertEqual(strip(g["problems"], r["workspace"]), strip(g0["problems"], r0["workspace"]))
        # the hazard: keeping prepare's desc mk_guard.json for the old kernel fails the static check (desc rule)
        r1 = self.prepared("kept")
        with mock.patch.object(self.RQ, "non_desc_guard", return_value=None):
            s1, g1 = self.seed_and_check(r1)
        probs = FG.desc_static_problems(r1["workspace"], BIND, self.contract)
        self.assertTrue(any("mk_desc.json is missing" in p for p in probs), probs)

    def test_a_desc_kernel_keeps_desc_mode(self):
        """Control: an old kernel_src that IS a desc kernel (has mk_desc.json) keeps prepare's desc mk_guard.json."""
        with open(os.path.join(self.old, "mk_desc.json"), "w") as fh:
            fh.write("{}\n")
        r = self.prepared("desc")
        s, _ = self.seed_and_check(r)
        self.assertNotIn("guard_desc_dropped", s)
        self.assertIn("desc", _r(os.path.join(r["workspace"], "kernel_src", "mk_guard.json")))

    def test_uncovered_version_prepare_json_records_the_skip(self):
        meta = dict(self.meta, framework=dict(SGL_FW, version=OTHER))
        _w(os.path.join(self.task, "meta.json"), meta)
        r = self.prepared("other")
        self.assertIn("not in desc shim sglang/mimo_v2.full_moe VERSIONS", r["desc"]["skipped"])
        pj = _r(os.path.join(self.d, "other", "prepare.json"))
        self.assertEqual(pj["desc"]["skipped"], r["desc"]["skipped"])
        ks = os.path.join(r["workspace"], "kernel_src")
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_desc.json")))
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_shims")))
        self.assertNotIn("desc", _r(os.path.join(ks, "mk_guard.json")))
        s, g = self.seed_and_check(r)
        self.assertNotIn("guard_desc_dropped", s)
        self.assertNotIn("desc_uncovered", s)                     # a V3 old kernel: nothing to warn about
        self.assertFalse(any(w.startswith("desc:") for w in s["warnings"]), s["warnings"])

    def test_desc_kernel_on_an_uncovered_version_warns_at_seed(self):
        """Round-2 review (low): an old DESC kernel requalified on a task whose framework version the shim does not
        cover (prepare skipped desc) is flagged by the seed, not only by every GPU leg refusing."""
        with open(os.path.join(self.old, "mk_desc.json"), "w") as fh:
            fh.write("{}\n")
        _w(os.path.join(self.task, "meta.json"), dict(self.meta, framework=dict(SGL_FW, version=OTHER)))
        r = self.prepared("other")
        s, _ = self.seed_and_check(r)
        self.assertEqual(s["desc_uncovered"], r["desc"]["skipped"])
        self.assertTrue(any(w.startswith("desc: the old kernel is a desc kernel") and "has no desc key" in w
                            for w in s["warnings"]), s["warnings"])
        # control: the same desc kernel on a covered version -- no warning
        _w(os.path.join(self.task, "meta.json"), self.meta)
        s0, _ = self.seed_and_check(self.prepared("covered"))
        self.assertNotIn("desc_uncovered", s0)
        self.assertFalse(any(w.startswith("desc:") for w in s0["warnings"]), s0["warnings"])


class HandbackTest(Toy):
    def handback(self):
        out = os.path.join(self.d, "hb", "kernel_src")
        r = GR.retrofit(self.src, self.task, out, self.contract, desc="sglang/mimo_v2.full_moe")
        self.assertTrue(r["ok"], r["problems"])
        return os.path.dirname(out)

    def test_support_framework_list(self):
        hb = self.handback()
        fw = H.desc_framework(os.path.join(hb, "kernel_src"))
        self.assertEqual(fw, [{"name": "sglang", "versions": ["0.5.23.dev20261115+gd33d81fa9a", NEW],
                               "src_commits": {"0.5.23.dev20261115+gd33d81fa9a": "22e1cb6d98476a936dad7e7e336b0d59f5055cbe",
                                               NEW: "385262cabbae1ce315ce0576e0219b4e56f29288"},
                               "shim": "mk_shims/sglang/mimo_v2_full_moe.py"}])
        self.assertIsNone(H.desc_framework(self.src))
        rs = H.freeze_refusals(["decode"], [1], 4096, 4, fw)
        self.assertEqual(rs[0]["what"], f"sglang other than 0.5.23.dev20261115+gd33d81fa9a, {NEW}")
        self.assertEqual(H.freeze_refusals(["decode"], [1], 4096, 4, SGL_FW)[0]["what"],
                         f"sglang other than {SGL_FW['version']}")                     # the dict path, unchanged
        # schema: a list only for a desc kernel
        sup = {"framework": fw}
        self.assertFalse([p for p in H._schema_problems(sup, desc=True) if "framework" in p])
        self.assertIn("support.json: framework is list", H._schema_problems(sup))
        self.assertTrue(any("non-empty list of {name" in p for p in H._schema_problems({"framework": []}, desc=True)))
        self.assertIn("support.json: framework is dict", H._schema_problems({"framework": SGL_FW}, desc=True))
        # guard_problems: the list must be the vendored shim's
        p, _ = H.guard_problems(hb, BIND, {"framework": fw})
        self.assertFalse([x for x in p if "framework" in x], p)
        bad = [dict(fw[0], versions=[NEW])]
        p, _ = H.guard_problems(hb, BIND, {"framework": bad})
        self.assertTrue(any("is not the vendored desc shim's" in x for x in p), p)

    def test_guard_load_spec_checks_the_list(self):
        hb = self.handback()
        ks = os.path.join(hb, "kernel_src")
        fw = H.desc_framework(ks)
        for support, want in (({"framework": fw}, None),
                              ({"framework": [dict(fw[0], versions=[NEW])]}, "!= the vendored desc shim's"),
                              ({"framework": []}, "framework is an empty list")):
            with self.subTest(support=support):
                _w(os.path.join(hb, "support.json"), support)
                G.reset()
                probs = G.load_spec(ks)["problems"]
                if want is None:
                    self.assertEqual(probs, [])
                else:
                    self.assertTrue(any(want in x for x in probs), probs)
        # a list next to a kernel without the desc key
        out = os.path.join(self.d, "hb2", "kernel_src")
        GR.retrofit(self.src, self.task, out, self.contract)
        _w(os.path.join(self.d, "hb2", "support.json"), {"framework": fw})
        G.reset()
        self.assertTrue(any("support.json framework is a list" in x for x in G.load_spec(out)["problems"]))

    def test_init_py(self):
        old = H.init_py("full_moe")
        self.assertNotIn("_desc_shim", old)
        self.assertEqual(old, H.init_py("full_moe", desc=False))
        hb = self.handback()
        ks = os.path.join(hb, "kernel_src")
        _w(os.path.join(hb, "support.json"), {"framework": H.desc_framework(ks)})
        with open(os.path.join(hb, "init.py"), "w") as fh:
            fh.write(H.init_py("full_moe", desc=True))
        code = ("import importlib.util, json, sys\n"
                "from importlib import metadata\n"
                "real = metadata.version\n"
                "metadata.version = lambda n: sys.argv[2] if n == 'sglang' else real(n)\n"
                "s = importlib.util.spec_from_file_location('hb_init', sys.argv[1]); m = importlib.util.module_from_spec(s)\n"
                "s.loader.exec_module(m)\n"
                "r = m.prepare(None)\n"
                "print(json.dumps({'r': r, 'kernel_imported': 'mk_full_moe' in sys.modules}))\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("MK_")}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for version, refused in (("0.5.24.dev20261201+g0123456789", True), (NEW, False)):
            p = subprocess.run([sys.executable, "-c", code, os.path.join(hb, "init.py"), version], capture_output=True,
                               text=True, timeout=120, env=env)
            self.assertEqual(p.returncode, 0, p.stderr)
            got = json.loads(p.stdout.strip().splitlines()[-1])
            if refused:
                self.assertEqual(got, {"r": {"refused": f"sglang other than 0.5.23.dev20261115+gd33d81fa9a, {NEW}"},
                                       "kernel_imported": False})
                self.assertIn("[mk_guard] REFUSED framework: sglang other than", p.stderr)
            else:
                self.assertEqual(got, {"r": None, "kernel_imported": True})


if __name__ == "__main__":
    unittest.main()
