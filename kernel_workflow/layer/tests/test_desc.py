"""CPU tests of mk_runtime.desc (W1, ``mk.desc/1``): the descriptor read off duck-typed tensors, its static key, the
framework-neutral layout check ``validate`` (negatives + positive control), ``mk_desc.json`` loading and the
per-layout module instances of ``variant`` (toy kernel_src: no torch / flydsl).

``RealMimoVariantTest`` runs only where flydsl is installed (mk-vllm-001): an IMPORT-ONLY ``variant`` of a copy of the
real old SGLang MiMo full_moe kernel_src (``MK_DESC_MIMO_KS``, default ``$R/tmp/w1/old_kernel_src``) for BT_STRIDE
140004 vs 140001 -- nothing is compiled or launched."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest

_LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RUNTIME = os.path.join(_LAYER, "runtime")
if _RUNTIME not in sys.path:
    sys.path.insert(0, _RUNTIME)

from mk_runtime import desc as D  # noqa: E402


class FakeT:
    """The tensor metadata the descriptor reads."""

    def __init__(self, dtype, shape, stride, es, ptr=0x7f0000000000):
        self.dtype, self.shape, self._stride, self._es, self._ptr = dtype, tuple(shape), tuple(stride), es, ptr

    def stride(self):
        return self._stride

    def element_size(self):
        return self._es

    def data_ptr(self):
        return self._ptr


def mimo_desc(bt=140004, rows=49, k_ptr=0x7f0000000000, v_ptr=0x7f1000000000, k=None, v=None, table=None,
              kfmt=None):
    """The SGLang MiMo full_moe layout (old image: req_to_token row 140004; new: 140001)."""
    kb = k or FakeT("torch.float8_e4m3fnuz", (1000, 1, 192), (192, 192, 1), 1, k_ptr)
    vb = v or FakeT("torch.float8_e4m3fnuz", (1000, 1, 128), (128, 128, 1), 1, v_ptr)
    r2t = table or FakeT("torch.int32", (rows, bt), (bt, 1), 4, 0x7f2000000000)
    return D.make(1, 4, [D.cache_desc("k", kb, fmt=kfmt), D.cache_desc("v", vb, fmt=kfmt)],
                  [D.index_desc("kv", slot=FakeT("torch.int64", (1,), (1,), 8, 0x7f3000000000),
                                seq_lens=FakeT("torch.int64", (1,), (1,), 8, 0x7f3000001000), table=r2t,
                                rows=FakeT("torch.int64", (1,), (1,), 8, 0x7f3000002000))],
                  native={"ar": {"round": "trunc", "order": "rank_asc"}})


MIMO_SPEC = {
    "schema": "mk.desc/1", "shim": {"framework": "sglang", "family": "mimo_v2.full_moe"}, "entry": "mk_entry",
    "build_params": {"stage_attn": {"BT_STRIDE": "index.kv.table_row_stride", "KV_PAGE_STRIDE": "cache.k.page_stride",
                                    "KV_FMT": "cache.k.fmt"}},
    "supports": {"cache.k.fmt": ["fp8_e4m3fnuz"], "cache.v.fmt": ["fp8_e4m3fnuz"], "cache.k.tail_shape": [[1, 192]],
                 "cache.v.tail_shape": [[1, 128]], "cache.k.block_size": [1], "index.kv.table_es": [4],
                 "index.kv.slot_es": [8], "index.kv.table_row_stride": {"min": 1}},
    "defaults": {"stage_attn": {"BT_STRIDE": 140004, "KV_PAGE_STRIDE": 192, "KV_FMT": "fp8_e4m3fnuz"}}}

STAGE_ATTN = textwrap.dedent("""\
    KV_FMT = 'fp8_e4m3fnuz'         # KV cache element format
    BT_STRIDE = 140004              # block_table row stride in int32 elements
    KV_PAGE_STRIDE = 192            # cache elements between consecutive pages
    ESIZE = 1 if KV_FMT.startswith("fp8") else 2
    PAGE_BYTES = KV_PAGE_STRIDE * ESIZE
    ROW_BYTES = BT_STRIDE * 4


    def addr(r):
        return r * BT_STRIDE
    """)
MK_ENTRY = textwrap.dedent("""\
    import stage_attn as _attn_mod
    from stage_attn import BT_STRIDE, PAGE_BYTES, addr
    TAG = __mk_desc_tag__ if "__mk_desc_tag__" in globals() else None
    DERIVED = BT_STRIDE + PAGE_BYTES


    def kernel_name():
        return "mk_toy_" + str(TAG)
    """)
MK_STAGE_ATTN = "from stage_attn import BT_STRIDE, ESIZE  # noqa\nHOST_ROW = BT_STRIDE\n"
MK_ADAPTER = "raise RuntimeError('the adapter is never part of a variant')\n"


def toy_ks(root, spec=MIMO_SPEC):
    ks = os.path.join(root, "kernel_src")
    os.makedirs(ks)
    for name, src in (("stage_attn.py", STAGE_ATTN), ("mk_entry.py", MK_ENTRY), ("mk_stage_attn.py", MK_STAGE_ATTN),
                      ("mk_adapter.py", MK_ADAPTER)):
        with open(os.path.join(ks, name), "w") as fh:
            fh.write(src)
    with open(os.path.join(ks, D.SPEC_FILE), "w") as fh:
        json.dump(spec, fh, indent=1)
    return ks


class ImportTest(unittest.TestCase):
    def test_pure_python_at_import(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import mk_runtime.desc; "
                "print(sorted(m for m in ('torch', 'flydsl') if m in sys.modules))")
        r = subprocess.run([sys.executable, "-c", code, _RUNTIME], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual(r.stdout.strip(), "[]")


class DescriptorTest(unittest.TestCase):
    def test_fields_and_json(self):
        d = mimo_desc()
        self.assertEqual(D.field(d, "index.kv.table_row_stride"), 140004)
        self.assertEqual(D.field(d, "cache.k.page_stride"), 192)
        self.assertEqual(D.field(d, "cache.k.stride.1"), 192)
        self.assertEqual(D.field(d, "cache.v.page_bytes"), 128)
        self.assertEqual(D.field(d, "cache.k.fmt"), "fp8_e4m3fnuz")
        self.assertEqual((D.field(d, "width"), D.field(d, "tp_world"), D.field(d, "abi")), (1, 4, "mk.desc/1"))
        self.assertEqual(D.field(d, "index.kv.table_es"), 4)
        with self.assertRaises(KeyError):
            D.field(d, "index.kv.nope")
        with self.assertRaises(KeyError):
            D.field(d, "cache.k.stride.7")
        self.assertEqual(json.loads(json.dumps(d)), d)
        self.assertEqual(D.cache_desc("x", FakeT("torch.uint8", (3, 64, 584), (37440, 584, 1), 1))["fmt"], None)
        c = D.cache_desc("swa", FakeT("torch.uint8", (3, 64, 584), (37440, 584, 1), 1), fmt="fp8_ds_mla_584",
                         block_size=256, entries_per_page=64)
        self.assertEqual((c["page_bytes"], c["entries_per_page"], c["block_size"]), (37440, 64, 256))
        with self.assertRaises(ValueError):
            D.make(1, 1, [D.cache_desc("k", FakeT("torch.bfloat16", (2, 8), (8, 1), 2))] * 2, [])

    def test_static_key_ignores_pointers_and_sizes_differs_on_stride(self):
        a = mimo_desc()
        b = mimo_desc(rows=7, k_ptr=0x1000, v_ptr=0x2000)
        b["native"] = {"ar": {"round": "rne"}}       # numerics: never part of the key
        self.assertEqual(D.static_key(a), D.static_key(b))
        self.assertEqual(D.key_tag(a), D.key_tag(b))
        self.assertNotIn(str(0x7f0000000000), D.static_key(a))
        self.assertNotIn("ptr", D.static_key(a))
        self.assertRegex(D.key_tag(a), r"^[0-9a-f]{10}$")
        c = mimo_desc(bt=140001)
        self.assertNotEqual(D.static_key(a), D.static_key(c))
        self.assertNotEqual(D.key_tag(a), D.key_tag(c))
        # a page stride change (padded K page) is a new key as well
        e = mimo_desc(k=FakeT("torch.float8_e4m3fnuz", (1000, 1, 192), (256, 192, 1), 1))
        self.assertNotEqual(D.key_tag(a), D.key_tag(e))
        self.assertEqual(json.loads(D.static_key(a))["index"]["kv"]["table_row_stride"], 140004)


class ValidateTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="mk_desc_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.ks = toy_ks(self.d)
        self.spec, probs = D.load_spec(self.ks)
        self.assertEqual(probs, [])

    def test_positive_control(self):
        for bt in (140004, 140001):
            self.assertEqual(D.validate(mimo_desc(bt=bt), self.spec), [])
        self.assertEqual(D.validate(mimo_desc()), [])            # intrinsic only
        self.assertEqual(D.build_params(mimo_desc(bt=140001), self.spec),
                         {"stage_attn": {"BT_STRIDE": 140001, "KV_FMT": "fp8_e4m3fnuz", "KV_PAGE_STRIDE": 192}})
        # DSv4-style record formats are intrinsic-valid on their padded pages
        caches = [D.cache_desc("swa", FakeT("torch.uint8", (9, 64, 584), (37440, 584, 1), 1, 0x10000),
                               fmt="fp8_ds_mla_584", block_size=64),
                  D.cache_desc("idx_key", FakeT("torch.uint8", (9, 64, 132), (8640, 132, 1), 1, 0x20000),
                               fmt="idx_fp8_132", block_size=256, entries_per_page=64),
                  D.cache_desc("state", FakeT("torch.float32", (9, 4, 2048), (8208, 2048, 1), 4, 0x30000),
                               fmt="fp32_state", block_size=4)]
        idx = [D.index_desc("swa", slot=FakeT("torch.int64", (1,), (1,), 8),
                            table=FakeT("torch.int32", (4, 16), (16, 1), 4),
                            extra={"decode_swa_lens": FakeT("torch.int32", (1,), (1,), 4)})]
        self.assertEqual(D.validate(D.make(1, 4, caches, idx)), [])

    def test_unsupported_fmt(self):
        # an fp8_e4m3fn (OCP) cache where the build supports only fnuz
        d = mimo_desc(k=FakeT("torch.float8_e4m3fn", (1000, 1, 192), (192, 192, 1), 1))
        p = D.validate(d, self.spec)
        self.assertTrue(any("cache.k.fmt 'fp8_e4m3' not supported by this build" in x for x in p), p)
        # a byte view without fmt=: no format at all
        d = mimo_desc(k=FakeT("torch.uint8", (1000, 1, 192), (192, 192, 1), 1))
        p = D.validate(d)
        self.assertTrue(any("cache.k: unsupported fmt None" in x for x in p), p)
        # a build supporting only bf16
        bf = dict(self.spec, supports={"cache.k.fmt": ["bf16"]})
        self.assertTrue(any("not supported by this build (['bf16'])" in x for x in D.validate(mimo_desc(), bf)))
        # an unknown format name, and a dtype the format does not accept
        d = mimo_desc()
        d["cache"]["k"]["fmt"] = "fp4_mx"
        self.assertTrue(any("unsupported fmt 'fp4_mx'" in x for x in D.validate(d)))
        d = mimo_desc(k=FakeT("torch.bfloat16", (1000, 1, 192), (192, 192, 1), 2), kfmt="fp8_e4m3fnuz")
        p = D.validate(d)
        self.assertTrue(any("dtype torch.bfloat16 is not fmt fp8_e4m3fnuz" in x for x in p), p)
        self.assertTrue(any("element size 2 != fmt fp8_e4m3fnuz 1 B" in x for x in p), p)
        rec = D.make(1, 1, [D.cache_desc("swa", FakeT("torch.uint8", (9, 64, 600), (38400, 600, 1), 1),
                                         fmt="fp8_ds_mla_584")], [])
        self.assertTrue(any("last dim 600 != fmt fp8_ds_mla_584 record 584" in x for x in D.validate(rec)))

    def test_inner_stride_not_contiguous(self):
        d = mimo_desc(k=FakeT("torch.float8_e4m3fnuz", (1000, 1, 192), (384, 384, 2), 1))
        p = D.validate(d, self.spec)
        self.assertTrue(any("cache.k: inner stride not contiguous" in x for x in p), p)
        d = mimo_desc(v=FakeT("torch.float8_e4m3fnuz", (1000, 2, 64), (128, 1, 2), 1))
        self.assertTrue(any("cache.v: inner stride not contiguous" in x for x in D.validate(d)))
        # page stride shorter than a page
        d = mimo_desc(k=FakeT("torch.float8_e4m3fnuz", (1000, 1, 192), (128, 192, 1), 1))
        self.assertTrue(any("page stride 128 < one page" in x for x in D.validate(d)))
        # table inner stride
        d = mimo_desc(table=FakeT("torch.int32", (49, 140001), (1, 49), 4))
        self.assertTrue(any("index.kv.table: inner stride 49 not contiguous" in x for x in D.validate(d)))

    def test_k_and_v_same_buffer(self):
        p = D.validate(mimo_desc(k_ptr=0x5000, v_ptr=0x5000), self.spec)
        self.assertTrue(any("cache.k and cache.v: same buffer" in x and "K and V same buffer" in x for x in p), p)

    def test_other_roles_may_share_a_base_pointer(self):
        """Review fix: only the DISTINCT_ROLES pairs (K / V) must be distinct allocations; vLLM's hybrid allocator
        may hand several cache groups (DSv4 swa / compressed / indexer) views of one tensor."""
        rec = FakeT("torch.uint8", (100, 64, 584), (37440, 584, 1), 1, 0x9000)
        d = D.make(1, 4, [D.cache_desc("swa", rec, fmt="fp8_ds_mla_584", block_size=64),
                          D.cache_desc("compressed", rec, fmt="fp8_ds_mla_584", block_size=256, entries_per_page=64)],
                   [])
        self.assertEqual([x for x in D.validate(d) if "same buffer" in x], [])
        self.assertEqual(D.DISTINCT_ROLES, (("k", "v"),))

    def test_table_row_stride_too_small(self):
        d = mimo_desc(table=FakeT("torch.int32", (49, 140004), (140001, 1), 4))
        p = D.validate(d, self.spec)
        self.assertTrue(any("table row stride 140001 < needed 140004" in x for x in p), p)
        sp = dict(self.spec, supports={"index.kv.table_row_stride": {"min": 140004}})
        self.assertTrue(any("140001 < build minimum 140004" in x for x in D.validate(mimo_desc(bt=140001), sp)))

    def test_elem_sizes_and_constraints(self):
        d = mimo_desc()
        d["index"]["kv"]["slot_es"] = 2
        d["index"]["kv"]["dtypes"]["slot"] = "torch.int16"
        p = D.validate(d, self.spec)
        self.assertTrue(any("index.kv.slot: unsupported elem size 2 B" in x for x in p), p)
        self.assertTrue(any("index.kv.slot_es 2 not supported by this build ([8])" in x for x in p), p)
        d = D.make(1, 1, [], [D.index_desc("kv", seq_lens=FakeT("torch.float32", (1,), (1,), 4))])
        self.assertTrue(any("index.kv.seq_lens: unsupported elem size 4 B / dtype torch.float32" in x
                            for x in D.validate(d)))
        for rule, v, want in (({"max": 100}, 140004, "> build maximum 100"),
                              ({"multiple_of": 4}, 140004, None), ({"multiple_of": 4}, 140001, "not a multiple of 4"),
                              ({"min": 1, "max": 1 << 20, "multiple_of": 1}, 140001, None)):
            sp = dict(self.spec, supports={"index.kv.table_row_stride": rule})
            got = [x for x in D.validate(mimo_desc(bt=v), sp) if "table_row_stride" in x]
            self.assertEqual(bool(got), want is not None, (rule, v, got))
            if want:
                self.assertIn(want, got[0])
        sp = dict(self.spec, supports={"index.kv.nothing": [1]})
        self.assertTrue(any("index.kv.nothing: missing in the descriptor" in x for x in D.validate(mimo_desc(), sp)))
        self.assertTrue(any("abi" in x for x in D.validate(dict(mimo_desc(), abi="mk.desc/0"))))
        self.assertEqual(D.validate("nope"), ["not a mk.desc/1 descriptor (str)"])

    def test_build_params_must_be_static(self):
        sp = dict(self.spec, build_params={"stage_attn": {"BT_STRIDE": "cache.k.ptr"}})
        self.assertTrue(any("not a static desc field path" in x for x in D.validate(mimo_desc(), sp)))


class LoadSpecTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="mk_desc_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)

    def spec_problems(self, **kw):
        root = tempfile.mkdtemp(dir=self.d)
        ks = toy_ks(root, dict(MIMO_SPEC, **kw))
        return D.load_spec(ks)[1]

    def test_problems(self):
        self.assertEqual(self.spec_problems(), [])
        self.assertIn("is not a mk.desc/1 document", self.spec_problems(schema="mk.desc/0")[0])
        self.assertTrue(any("entry 'mk_adapter'" in x for x in self.spec_problems(entry="mk_adapter")))
        self.assertTrue(any("'stage_nope' is not a user module" in x
                            for x in self.spec_problems(build_params={"stage_nope": {"X": "width"}})))
        # a derived (non-literal) constant cannot be a build parameter; nor a missing one
        p = self.spec_problems(build_params={"stage_attn": {"PAGE_BYTES": "cache.k.page_bytes",
                                                            "NOPE": "cache.k.page_stride"}})
        self.assertTrue(any("stage_attn.PAGE_BYTES: its top-level assignment (line 5) is not a literal" in x for x in p), p)
        self.assertTrue(any("stage_attn.NOPE: 0 top-level assignment(s)" in x for x in p), p)
        self.assertTrue(any("not a static desc field path" in x
                            for x in self.spec_problems(build_params={"stage_attn": {"BT_STRIDE": "index.kv.ptr.table"}})))
        self.assertTrue(any("formats ['fp4']" in x for x in self.spec_problems(supports={"cache.k.fmt": ["fp4"]})))
        self.assertTrue(any("is not a list or" in x for x in self.spec_problems(supports={"width": {"lo": 1}})))
        self.assertTrue(any("shim is not" in x for x in self.spec_problems(shim={"framework": "sglang"})))
        ks = os.path.join(self.d, "empty")
        os.makedirs(ks)
        self.assertEqual(D.load_spec(ks), (None, [f"mk_desc.json missing in {ks}"]))


class VariantTest(unittest.TestCase):
    NAMES = ("stage_attn", "mk_entry", "mk_stage_attn", "mk_adapter")

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="mk_desc_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.ks = toy_ks(self.d)
        self.spec, probs = D.load_spec(self.ks)
        self.assertEqual(probs, [])
        D.reset()
        self.addCleanup(D.reset)
        saved = {n: sys.modules[n] for n in self.NAMES if n in sys.modules}
        path = list(sys.path)

        def restore():
            for n in self.NAMES:
                sys.modules.pop(n, None)
            sys.modules.update(saved)
            sys.path[:] = path
        self.addCleanup(restore)

    def test_function_level_imports_bind_the_instance(self):
        # a stage's lazy ``import mk_lds`` at trace / call time (after the load's sys.modules overlay is gone) must
        # reach THIS instance's module and state, never the original: the GPU found the E1 MiMo stages' lazy import
        # of mk_lds binding the original module's empty arena list (a second SharedAllocator -> FlyDSL refusal)
        files = {"mk_arena.py": "ACTIVE = []\n",
                 "mk_lazyonly.py": "ORIGIN = 'lazy'\n",
                 "stage_lazy.py": ("def get():\n    import mk_arena\n    return mk_arena\n\n\n"
                                   "def get_from():\n    from mk_arena import ACTIVE\n    return ACTIVE\n\n\n"
                                   "def only():\n    import mk_lazyonly as L\n    return L\n\n\n"
                                   "def other():\n    import json\n    return json\n"),
                 "mk_entry2.py": "import mk_arena\nimport stage_lazy\n"}
        for f, src in files.items():
            with open(os.path.join(self.ks, f), "w") as fh:
                fh.write(src)
        names = ("mk_arena", "mk_lazyonly", "stage_lazy", "mk_entry2")
        saved = {n: sys.modules[n] for n in names if n in sys.modules}

        def restore():
            for n in names:
                sys.modules.pop(n, None)
            sys.modules.update(saved)
        self.addCleanup(restore)
        sys.path.insert(0, self.ks)
        import mk_arena as orig_arena   # noqa: E402 -- the original, as the adapter's sys.path import loads it
        d = mimo_desc(bt=140001)
        e = D.variant(self.ks, self.spec, d, module="mk_entry2")
        before = dict(sys.modules)
        inst_arena = e.mk_arena
        self.assertIsNot(inst_arena, orig_arena)
        self.assertIs(e.stage_lazy.get(), inst_arena)                 # import X inside a function
        self.assertIs(e.stage_lazy.get_from(), inst_arena.ACTIVE)     # from X import y inside a function
        self.assertIsNot(e.stage_lazy.get_from(), orig_arena.ACTIVE)
        lazy = e.stage_lazy.only()                                    # a module only ever imported lazily
        self.assertEqual(getattr(lazy, D.TAG_ATTR, None), D.key_tag(d))
        self.assertIsNot(lazy, sys.modules.get("mk_lazyonly"))
        self.assertIs(e.stage_lazy.only(), lazy)                      # loaded once into the instance
        import json as _json
        self.assertIs(e.stage_lazy.other(), _json)                    # everything else: the real import
        self.assertIs(sys.modules["mk_arena"], orig_arena)            # originals untouched
        self.assertEqual({k: v for k, v in sys.modules.items() if k in names},
                         {k: v for k, v in before.items() if k in names})
        # another layout: its own instance modules, its own state
        e2 = D.variant(self.ks, self.spec, mimo_desc(bt=140004), module="mk_entry2")
        self.assertIsNot(e2.stage_lazy.get(), inst_arena)
        self.assertIs(e2.stage_lazy.get(), e2.mk_arena)

    def test_import_cycle_between_user_modules(self):
        # a back-import while a module is still executing (an import cycle) gets the partly initialised instance
        # module, as a normal import does (review of 30faf420: it recursed until RecursionError)
        for form in ("import mk_cA\n\n\ndef f():\n    return mk_cA.X\n", "from mk_cA import X\n\n\ndef f():\n    return X\n"):
            with self.subTest(form=form.splitlines()[0]):
                D.reset()
                for f, src in (("mk_cA.py", "X = 1\nimport stage_cB\nY = stage_cB.f()\n"), ("stage_cB.py", form)):
                    with open(os.path.join(self.ks, f), "w") as fh:
                        fh.write(src)
                saved = {n: sys.modules.pop(n) for n in ("mk_cA", "stage_cB") if n in sys.modules}
                self.addCleanup(lambda saved=saved: (sys.modules.pop("mk_cA", None), sys.modules.pop("stage_cB", None),
                                                     sys.modules.update(saved)))
                d = mimo_desc(bt=140001)
                a = D.variant(self.ks, self.spec, d, module="mk_cA")
                self.assertEqual((a.X, a.Y, a.stage_cB.f()), (1, 1, 1))
                self.assertEqual(getattr(a.stage_cB, D.TAG_ATTR), D.key_tag(d))
                self.assertNotIn("mk_cA", sys.modules)

    def test_two_layouts_two_instances_originals_untouched(self):
        # the originals, loaded the normal way (the adapter's sys.path import)
        sys.path.insert(0, self.ks)
        import mk_entry as orig_entry   # noqa: E402
        import stage_attn as orig_attn  # noqa: E402
        before = {n: sys.modules[n] for n in ("stage_attn", "mk_entry")}
        snap = {n: dict(vars(m)) for n, m in before.items()}
        path = list(sys.path)
        meta = list(sys.meta_path)
        a = D.variant(self.ks, self.spec, mimo_desc(bt=140004))
        b = D.variant(self.ks, self.spec, mimo_desc(bt=140001))
        self.assertIsNot(a, b)
        self.assertIsNot(a, orig_entry)
        self.assertEqual((a.BT_STRIDE, a.PAGE_BYTES, a.DERIVED), (140004, 192, 140196))
        self.assertEqual((b.BT_STRIDE, b.DERIVED), (140001, 140193))
        self.assertEqual(a._attn_mod.ROW_BYTES, 140004 * 4)       # derived at import inside the instance
        self.assertEqual(b._attn_mod.ROW_BYTES, 140001 * 4)
        self.assertEqual(b.addr(2), 280002)                       # function globals = the instance's
        self.assertIsNot(a._attn_mod, b._attn_mod)
        self.assertIsNot(b._attn_mod, orig_attn)
        self.assertEqual(a.__mk_desc_tag__, D.key_tag(mimo_desc(bt=140004)))
        self.assertEqual(b.TAG, D.key_tag(mimo_desc(bt=140001)))
        self.assertEqual(b._attn_mod.__mk_desc_tag__, b.TAG)
        self.assertEqual(b.kernel_name(), "mk_toy_" + D.key_tag(mimo_desc(bt=140001)))
        # the original file path: same directory (FlyDSL user functions), line numbers kept
        self.assertEqual(b.addr.__code__.co_filename, os.path.join(self.ks, "stage_attn.py"))
        self.assertEqual(b.addr.__code__.co_firstlineno, orig_attn.addr.__code__.co_firstlineno)
        self.assertEqual(b.__file__, os.path.join(self.ks, "mk_entry.py"))
        # originals untouched; sys.modules / sys.path / meta_path restored exactly
        for n, m in before.items():
            self.assertIs(sys.modules[n], m)
            self.assertEqual(dict(vars(m)), snap[n])
        self.assertEqual(orig_attn.BT_STRIDE, 140004)
        self.assertFalse(hasattr(orig_attn, "__mk_desc_tag__"))
        self.assertNotIn("mk_stage_attn", sys.modules)
        self.assertEqual(sys.path, path)
        self.assertEqual(sys.meta_path, meta)
        # same layout (other pointers) -> the cached instance
        self.assertIs(D.variant(self.ks, self.spec, mimo_desc(bt=140001, k_ptr=0x1, v_ptr=0x2)), b)
        # another module joins the same instance (its by-value import binds the instance's stage_attn)
        h = D.variant(self.ks, self.spec, mimo_desc(bt=140001), module="mk_stage_attn")
        self.assertEqual((h.BT_STRIDE, h.HOST_ROW), (140001, 140001))
        self.assertEqual(h.__mk_desc_tag__, b.TAG)
        self.assertIs(D.variant(self.ks, self.spec, mimo_desc(bt=140001), module="mk_stage_attn"), h)
        self.assertEqual(D.variant(self.ks, self.spec, mimo_desc(bt=140004), module="mk_stage_attn").HOST_ROW, 140004)
        self.assertNotIn("mk_stage_attn", sys.modules)
        self.assertEqual(len(D.variants()), 2)
        self.assertEqual(sorted(v["modules"] for v in D.variants().values()),
                         [["mk_entry", "mk_stage_attn", "stage_attn"]] * 2)

    def test_not_loaded_before_stays_absent(self):
        self.assertFalse(any(n in sys.modules for n in self.NAMES))
        m = D.variant(self.ks, self.spec, mimo_desc(bt=140001))
        self.assertEqual(m.BT_STRIDE, 140001)
        self.assertFalse(any(n in sys.modules for n in self.NAMES))
        self.assertNotIn(self.ks, sys.path)

    def test_refusals_and_failed_builds(self):
        with self.assertRaises(D.DescError) as cm:
            D.variant(self.ks, self.spec, mimo_desc(k_ptr=0x5000, v_ptr=0x5000))
        self.assertIn("same buffer", str(cm.exception))
        self.assertEqual(D.variants(), {})
        with self.assertRaises(D.DescError):
            D.variant(self.ks, self.spec, mimo_desc(), module="mk_adapter")
        # a module that raises at import: nothing cached, sys.modules unchanged
        with open(os.path.join(self.ks, "mk_broken.py"), "w") as fh:
            fh.write("import stage_attn\nraise ImportError('boom')\n")
        mods = set(sys.modules)
        with self.assertRaises(ImportError):
            D.variant(self.ks, self.spec, mimo_desc(), module="mk_broken")
        self.assertEqual(set(sys.modules), mods)
        self.assertEqual(D.variants(), {})

    def test_thread_safe(self):
        out, errs = [], []

        def go(bt):
            try:
                out.append((bt, D.variant(self.ks, self.spec, mimo_desc(bt=bt))))
            except Exception as e:  # noqa: BLE001
                errs.append(e)
        ts = [threading.Thread(target=go, args=(140001 + (i % 3),)) for i in range(12)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(errs, [])
        by = {}
        for bt, m in out:
            self.assertEqual(m.BT_STRIDE, bt)
            by.setdefault(bt, set()).add(id(m))
        self.assertEqual({k: len(v) for k, v in by.items()}, {140001: 1, 140002: 1, 140003: 1})


def _mimo_ks():
    return os.environ.get("MK_DESC_MIMO_KS") or \
        "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/robust2/tmp/w1/old_kernel_src"


@unittest.skipUnless(os.path.isfile(os.path.join(_mimo_ks(), "stage_attn.py")), "no copy of the old MiMo kernel_src")
class RealMimoVariantTest(unittest.TestCase):
    """Import only: the old SGLang MiMo full_moe (``$V/runs/n1_r1/old_kernel_src`` copy) specialised for the old
    (140004) and new (140001) ``req_to_token`` row. Needs flydsl + torch (mk-vllm-001); compiles nothing."""

    def test_bt_stride_140004_vs_140001(self):
        import flydsl  # noqa: F401  -- the kernel modules import it at the top (skipped by conftest when absent)
        import torch   # noqa: F401
        ks = _mimo_ks()
        spec = {"schema": "mk.desc/1", "shim": {"framework": "sglang", "family": "mimo_v2.full_moe"},
                "entry": "mk_full_moe",
                "build_params": {"stage_attn": {"BT_STRIDE": "index.kv.table_row_stride",
                                                "KV_PAGE_STRIDE": "cache.k.page_stride",
                                                "KV_HEAD_STRIDE": "cache.k.stride.1",
                                                "KV_V_PAGE_STRIDE": "cache.v.page_stride",
                                                "KV_V_HEAD_STRIDE": "cache.v.stride.1",
                                                "BLOCK_SIZE": "cache.k.block_size", "KV_FMT": "cache.k.fmt"}},
                "supports": {"cache.k.fmt": ["fp8_e4m3fnuz"], "index.kv.table_es": [4]}}
        tmp = tempfile.mkdtemp(prefix="mk_desc_real_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        ks2 = os.path.join(tmp, "kernel_src")
        shutil.copytree(ks, ks2, ignore=shutil.ignore_patterns("__pycache__"))
        with open(os.path.join(ks2, D.SPEC_FILE), "w") as fh:
            json.dump(spec, fh)
        sp, probs = D.load_spec(ks2)
        self.assertEqual(probs, [])
        D.reset()
        self.addCleanup(D.reset)
        user = set(D.user_modules(ks2))
        before = {n: sys.modules.get(n) for n in user}
        old, new = mimo_desc(bt=140004), mimo_desc(bt=140001)
        a = D.variant(ks2, sp, old)
        b = D.variant(ks2, sp, new)
        ha = D.variant(ks2, sp, old, module="mk_stage_attn")
        hb = D.variant(ks2, sp, new, module="mk_stage_attn")
        self.assertEqual({n: sys.modules.get(n) for n in user}, before)
        for m, h, bt in ((a, ha, 140004), (b, hb, 140001)):
            att = m._attn_mod
            self.assertEqual(att.BT_STRIDE, bt)
            self.assertEqual(h.BT_STRIDE, bt)                      # mk_stage_attn's by-value import
            self.assertIs(sys.modules.get("stage_attn"), before["stage_attn"])
            self.assertEqual((att.PAGE_BYTES, att.HEAD_BYTES, att.V_PAGE_BYTES, att.ESIZE), (192, 192, 128, 1))
            self.assertEqual((att.KVEC, att.VVEC), (16, 8))       # the template's load widths for this layout
            self.assertEqual(att.__mk_desc_tag__, D.key_tag(old if bt == 140004 else new))
            self.assertEqual(att.stage_attn.__code__.co_filename, os.path.join(ks2, "stage_attn.py"))
            self.assertIs(m.stage_attn, att.stage_attn)            # mk_full_moe's from-import binds the instance
        self.assertIsNot(a._attn_mod, b._attn_mod)
        self.assertIsNot(a._router_mod, b._router_mod)
        # a padded K page (200 elements): the derived load width is recomputed at the instance's import
        pad = D.variant(ks2, sp, mimo_desc(bt=140001, k=FakeT("torch.float8_e4m3fnuz", (1000, 1, 192),
                                                              (200, 192, 1), 1)))
        self.assertEqual((pad._attn_mod.KV_PAGE_STRIDE, pad._attn_mod.PAGE_BYTES, pad._attn_mod.KVEC), (200, 200, 8))
        self.assertEqual(len(D.variants()), 3)
        self.assertEqual({n: sys.modules.get(n) for n in user}, before)


if __name__ == "__main__":
    unittest.main()
