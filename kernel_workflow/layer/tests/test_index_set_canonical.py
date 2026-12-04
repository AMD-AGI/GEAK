"""CPU tests (T6b-N1): the harness's index-set rule.

A constructor-supplied integer [rows, k] buffer that a submodule fills with a SET of indices in a run-dependent
order (DSv4's indexer top-k into the parent's ``topk_indices_buffer``) makes an order-dependent consumer
nondeterministic. The rule, found from the capture alone (no model or buffer names): after the module that
writes such a buffer its rows [:n] are put in one canonical order (ascending, -1 padding last), in the capture
(``layer_capture.IndexSetTracker``, evidence in ``extra["index_sets"]``) and on every replay leg
(``cases_vllm.index_set_hooks`` from ``layer_capture.index_set_declaration``); verify / freeze carry and check it.

Covered: D1 canonical form (identity on vLLM's short-context fill, negatives last, no host sync); D2 recorder
(writer canonicalised + evidence, non-writer holder untouched, non-set write untouched, nothing done outside a
recorded call, install path); D3 declaration; D4 LayerEnv hooks (order-independent output, fused / renamed
writer); D5 verify_freeze checks, freeze_layer meta / op_spec; identity guards (a layer
without candidates records a payload byte-identical to the pre-N1 code).

``MK_N1_SCRIPTS`` selects the scripts dir under test (default: this tree); pointing it at the pre-N1 copy makes
every behaviour test fail or error (the identity guards compare pre vs that dir and pass either way).
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_TREE = os.path.join(os.path.dirname(_HERE), "scripts")
_SCRIPTS = os.path.abspath(os.environ.get("MK_N1_SCRIPTS") or _TREE)
_PRE = os.path.abspath(os.environ.get("MK_N1_PRE")
                       or os.path.join(os.environ.get("MK_DEV_DATA") or "<dev>", "fc_test_v3/T6/pre_n1/scripts"))
sys.path.insert(0, _TREE)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _rio(task):
    """``check_reference_io``'s ``load``: the fixture's reference_io/rank{r}.pt (the live reference's structure)."""
    return lambda r: torch.load(os.path.join(task, "reference_io", f"rank{r}.pt"), map_location="cpu", weights_only=False)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mod(name, scripts=None):
    scripts = scripts or _SCRIPTS
    tag = "pre" if scripts == _PRE else "sel"
    key = f"_n1_{tag}_{name}"
    if key not in sys.modules:
        saved = list(sys.path)
        try:
            sys.modules[key] = _load(key, os.path.join(scripts, f"{name}.py"))
        finally:
            sys.path[:] = saved
    return sys.modules[key]


if HAVE_TORCH:
    LC = _mod("layer_capture")

    class _Indexer(nn.Module):
        """Writes a permuted SET into rows [:n] of the shared buffer (a new order each call), or, with
        ``dup``, rows with a repeated index (not a set)."""

        def __init__(self, buf, dup=False):
            super().__init__()
            self.buf, self.dup, self.calls = buf, dup, 0

        def forward(self, x):
            n, k = x.shape[0], self.buf.shape[1]
            g = torch.Generator().manual_seed(100 + self.calls)
            self.calls += 1
            for r in range(n):
                vals = torch.arange(k, dtype=self.buf.dtype) * 3 + r
                if k > 2:
                    vals[-1] = -1                     # one padding slot
                if self.dup:
                    vals[1] = vals[0]
                self.buf[r] = vals[torch.randperm(k, generator=g)]
            return x

    class _Attn(nn.Module):
        """Holds the buffer, calls its indexer, then consumes the rows in index order (order dependent)."""

        def __init__(self, buf, dup=False, indexer=True):
            super().__init__()
            self.topk = buf
            self.indexer = _Indexer(buf, dup) if indexer else None
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, x):
            if self.indexer is not None:
                self.indexer(x)
            n = x.shape[0]
            rows = self.topk[:n].float()
            wts = torch.arange(1, rows.shape[1] + 1, dtype=torch.float32)
            return x + (rows * wts).sum(-1, keepdim=True) * self.w

    class _Holder(nn.Module):
        """Holds the buffer, never writes it."""

        def __init__(self, buf):
            super().__init__()
            self.buf = buf

        def forward(self, x):
            return x * 1.0

    class _Layer(nn.Module):
        def __init__(self, vllm_config=None, prefix="", topk_buf=None, dup=False, indexer=True):
            super().__init__()
            self.attn = _Attn(topk_buf, dup, indexer)
            self.other = _Holder(topk_buf)
            self.mlp = nn.Linear(2, 2)

        def forward(self, x):
            return self.mlp(self.other(self.attn(x)))

    class _BoundaryWriterLayer(nn.Module):
        """The writer is a direct child (so also a recording boundary) and returns a view of the rows it
        wrote: its boundary output is only canonical if the tracker's post-hook runs before the boundary's."""

        class _W(nn.Module):
            def __init__(self, buf):
                super().__init__()
                self.buf, self.inner = buf, _Indexer(buf)

            def forward(self, x):
                self.inner.forward(x)            # a plain call: the write is this module's
                return self.buf[: x.shape[0]]

        def __init__(self, buf):
            super().__init__()
            self.idx = self._W(buf)
            self.lin = nn.Linear(2, 2)

        def forward(self, x):
            rows = self.idx(x).float()
            return self.lin(x) + (rows * torch.arange(1, rows.shape[1] + 1)).sum(-1, keepdim=True)

    class _Plain(nn.Module):
        """No constructor-supplied buffer (MiMo / Qwen-like)."""

        def __init__(self, vllm_config=None, prefix=""):
            super().__init__()
            self.a = nn.Linear(2, 2)
            self.b = nn.Linear(2, 2)

        def forward(self, x):
            return self.b(self.a(x))


def _canonical(rows):
    big = torch.iinfo(rows.dtype).max
    s = torch.where(rows < 0, big, rows).sort(-1).values
    return torch.where(s == big, -1, s)


def _ev(written=True, set_like=True, holders=("attn.indexer",), rows=1, width=4, canon=False):
    return {"holders": list(holders) if written else [], "written": written,
            "set_like": set_like if written else None, "was_canonical": canon if written and set_like else None,
            "rows": rows, "width": width}


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CanonicalFormTest(unittest.TestCase):
    def test_sorted_negatives_last_only_first_n(self):
        b = torch.tensor([[5, -1, 1, 3], [7, 2, -1, -1], [9, 8, 7, 6]], dtype=torch.int32)
        out = LC.canonical_index_rows_(b, 2)
        self.assertIs(out, b)
        self.assertEqual(b.tolist(), [[1, 3, 5, -1], [2, 7, -1, -1], [9, 8, 7, 6]])   # row 2 untouched
        self.assertEqual(b.dtype, torch.int32)

    def test_identity_on_the_short_context_fill(self):
        # vLLM's _fill_short_context_topk_indices: [0, 1, ..., m-1, -1, ...]
        rows = torch.full((3, 8), -1, dtype=torch.int32)
        for r, m in enumerate((0, 3, 8)):
            rows[r, :m] = torch.arange(m, dtype=torch.int32)
        b = rows.clone()
        LC.canonical_index_rows_(b, 3)
        self.assertTrue(torch.equal(b, rows))

    def test_other_dtypes_and_n_bounds(self):
        b = torch.tensor([[3, 1, -7, 2]], dtype=torch.int64)
        LC.canonical_index_rows_(b, 5)                 # n clamped to the rows
        self.assertEqual(b.tolist(), [[1, 2, 3, -1]])
        c = torch.tensor([[3, 1]], dtype=torch.int32)
        LC.canonical_index_rows_(c, 0)
        self.assertEqual(c.tolist(), [[3, 1]])

    def test_no_host_sync(self):
        """CUDA-graph capture safe: no .item(), no tensor truth value, no host copy."""
        def boom(*a, **k):
            raise AssertionError("host sync in canonical_index_rows_")
        b = torch.tensor([[4, -1, 2, 9], [1, 0, -1, 5]], dtype=torch.int32)
        with mock.patch.object(torch.Tensor, "item", boom), mock.patch.object(torch.Tensor, "__bool__", boom), \
                mock.patch.object(torch.Tensor, "tolist", boom), mock.patch.object(torch.Tensor, "cpu", boom), \
                mock.patch.object(torch.Tensor, "__int__", boom), mock.patch.object(torch.Tensor, "numpy", boom):
            LC.canonical_index_rows_(b, 2)
        self.assertEqual(b.tolist(), [[2, 4, 9, -1], [0, 1, 5, -1]])

    def test_set_like(self):
        self.assertTrue(LC.index_rows_set_like(torch.tensor([[3, -1, 1], [0, 2, -1]])))
        self.assertFalse(LC.index_rows_set_like(torch.tensor([[3, 3, 1]])))       # duplicate
        self.assertFalse(LC.index_rows_set_like(torch.tensor([[3, -2, 1]])))      # another negative value
        self.assertTrue(LC.index_rows_set_like(torch.tensor([[-1, -1, 4]])))      # repeated padding is fine
        self.assertTrue(LC.is_index_buffer(torch.zeros(2, 3, dtype=torch.int32)))
        for t in (torch.zeros(2, 3), torch.zeros(4, dtype=torch.int32), torch.zeros(2, 3, dtype=torch.bool)):
            self.assertFalse(LC.is_index_buffer(t))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class RecorderTest(unittest.TestCase):
    """D2: the capture canonicalises a written index set after its writer, records evidence, touches nothing else."""

    def _record(self, layer, buf, x, steps=2, **kw):
        rec = LC.BoundaryRecorder(layer, max_steps=steps, index_sets={"topk_indices_buffer": buf}, **kw).install()
        outs = [layer(x) for _ in range(steps)]
        rec.remove()
        return rec, outs

    def test_writer_canonicalised_with_evidence(self):
        buf = torch.full((6, 4), 77, dtype=torch.int32)
        layer = _Layer(topk_buf=buf)
        x = torch.ones(2, 2)
        rec, outs = self._record(layer, buf, x)
        ev = dict(rec.steps[0]["extra"]["index_sets"]["topk_indices_buffer"])
        ids = ev.pop("ids", None)   # T6c2 A1: the canonical rows of the step (test_index_set_ids.py)
        self.assertEqual(ev, {"holders": ["attn.indexer"], "written": True, "set_like": True,
                              "was_canonical": False, "rows": 2, "width": 4})
        if ids is not None:
            self.assertTrue(torch.equal(ids, _canonical(ids.clone())))
        self.assertTrue(torch.equal(buf[:2], _canonical(buf[:2].clone())))
        self.assertTrue((buf[2:] == 77).all())                       # rows past n never touched
        # the consumer saw the canonical order: both recorded steps give the same output
        self.assertTrue(torch.equal(rec.steps[0]["out"], rec.steps[1]["out"]))
        # the attn holder (it contains the writer) and the non-writer holder are not writers
        self.assertEqual(rec.steps[1]["extra"]["index_sets"]["topk_indices_buffer"]["holders"], ["attn.indexer"])
        self.assertEqual(sorted(rec._iset.holders["topk_indices_buffer"]), ["attn", "attn.indexer", "other"])

    def test_non_writer_untouched(self):
        buf = torch.tensor([[5, 1, -1, 3], [9, 0, 2, -1]], dtype=torch.int32)
        before = buf.clone()
        layer = _Layer(topk_buf=buf, indexer=False)
        rec, _ = self._record(layer, buf, torch.ones(2, 2), steps=1)
        self.assertTrue(torch.equal(buf, before))                    # holders that do not write: no mutation
        ev = rec.steps[0]["extra"]["index_sets"]["topk_indices_buffer"]
        self.assertEqual((ev["written"], ev["holders"], ev["set_like"]), (False, [], None))
        self.assertEqual(LC.index_set_declaration(rec.payload()), {})

    def test_non_set_write_untouched(self):
        buf = torch.zeros(4, 4, dtype=torch.int32)
        layer = _Layer(topk_buf=buf, dup=True)
        rec, _ = self._record(layer, buf, torch.ones(1, 2), steps=1)
        written = layer.attn.indexer
        g = torch.Generator().manual_seed(100)
        vals = torch.arange(4, dtype=torch.int32) * 3
        vals[-1], vals[1] = -1, vals[0]
        self.assertEqual(written.calls, 1)
        self.assertTrue(torch.equal(buf[0], vals[torch.randperm(4, generator=g)]))   # as the writer left it
        ev = rec.steps[0]["extra"]["index_sets"]["topk_indices_buffer"]
        self.assertEqual((ev["written"], ev["set_like"], ev["holders"]), (True, False, ["attn.indexer"]))
        self.assertEqual(LC.index_set_declaration(rec.payload()), {})

    def test_nothing_outside_a_recorded_call(self):
        """The profile / warmup calls (selector False) and calls after the recorder is full: no read, no write."""
        buf = torch.zeros(4, 4, dtype=torch.int32)
        layer = _Layer(topk_buf=buf)
        rec = LC.BoundaryRecorder(layer, max_steps=1, index_sets={"t": buf}, select=lambda a, k: False).install()
        layer(torch.ones(1, 2))
        self.assertFalse(torch.equal(buf[:1], _canonical(buf[:1].clone())))
        self.assertEqual(rec.steps, [])

    def test_boundary_writer_output_is_canonical(self):
        """The tracker's hooks are registered before the boundary hooks: a writer that is itself a boundary
        and returns a view of the buffer records the canonical rows as its boundary output."""
        buf = torch.full((4, 4), 77, dtype=torch.int32)
        layer = _BoundaryWriterLayer(buf)
        rec, _ = self._record(layer, buf, torch.ones(2, 2), steps=2)
        self.assertEqual(rec.steps[0]["extra"]["index_sets"]["topk_indices_buffer"]["holders"], ["idx"])
        for st in rec.steps:
            got = st["boundaries"]["idx"][0]["out"]
            self.assertTrue(torch.equal(got, _canonical(got.clone())), got)
        self.assertTrue(torch.equal(rec.steps[0]["boundaries"]["idx"][0]["out"],
                                    rec.steps[1]["boundaries"]["idx"][0]["out"]))

    def test_extra_callback_kept(self):
        buf = torch.zeros(4, 4, dtype=torch.int32)
        layer = _Layer(topk_buf=buf)
        rec, _ = self._record(layer, buf, torch.ones(1, 2), steps=1, extra=lambda *a: {"seq_lens": [3]})
        ex = rec.steps[0]["extra"]
        self.assertEqual(ex["seq_lens"], [3])
        self.assertTrue(ex["index_sets"]["topk_indices_buffer"]["written"])

    def test_install_path_takes_the_constructor_buffer(self):
        mod = types.ModuleType("_mk_n1_fake_model")
        mod.Layer = type("Layer", (_Layer,), {"layer_idx": 5})
        sys.modules[mod.__name__] = mod
        self.addCleanup(sys.modules.pop, mod.__name__, None)
        with tempfile.TemporaryDirectory() as out:
            LC.install(f"{mod.__name__}:Layer", out, layer_indices=[5], max_steps=1, dump_weights=True)
            buf = torch.zeros(8, 4, dtype=torch.int32)
            layer = mod.Layer(None, prefix="model.layers.5", topk_buf=buf)
            layer(torch.ones(1, 2))          # attaches the recorder (the profile run in a server)
            layer(torch.ones(1, 2))          # recorded, full -> saved
            ref = torch.load(os.path.join(out, "reference_io", "rank0.pt"), weights_only=False)
            with open(os.path.join(out, "layer_weights", "ctor.json")) as fh:
                ctor = json.load(fh)
        self.assertEqual(ctor["extras"]["topk_buf"], {"shape": [8, 4], "dtype": "int32", "share_id": 0})
        self.assertEqual(ref["steps"][0]["extra"]["index_sets"]["topk_buf"]["holders"], ["attn.indexer"])
        self.assertTrue(torch.equal(buf[:1], _canonical(buf[:1].clone())))
        self.assertEqual(LC.index_set_declaration(ref),
                         {"topk_buf": {"rule": "sorted_rows_negative_last", "writers": ["attn.indexer"], "width": 4}})


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class DeclarationTest(unittest.TestCase):
    def test_union_of_writers_and_exclusions(self):
        steps = [{"extra": {"index_sets": {"a": _ev(holders=["x.indexer"]), "b": _ev(written=False),
                                           "c": _ev(set_like=False)}}},
                 {"extra": {"index_sets": {"a": _ev(holders=["x.indexer.op"]), "b": _ev(written=False),
                                           "c": _ev()}}},
                 {"extra": {"index_sets": {"a": _ev(written=False), "b": _ev(written=False),
                                           "c": _ev()}}}]
        d = LC.index_set_declaration({"steps": steps})
        self.assertEqual(d, {"a": {"rule": "sorted_rows_negative_last", "writers": ["x.indexer", "x.indexer.op"],
                                   "width": 4}})
        self.assertEqual(LC.index_set_declaration(steps), d)       # a step list too

    def test_none_without_evidence_or_hookable_writer(self):
        self.assertEqual(LC.index_set_declaration({"steps": [{"extra": {"kv_window": []}}, {}]}), {})
        self.assertEqual(LC.index_set_declaration([{"extra": {"index_sets": {"a": _ev(holders=[""])}}}]), {})


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ProblemsTest(unittest.TestCase):
    """D5: evidence consistent across steps and ranks; canonicalised-but-undeclared is an error."""

    def _steps(self, *evs):
        return [{"extra": {"index_sets": e}} if e is not None else {} for e in evs]

    def test_clean(self):
        r = self._steps({"a": _ev()}, {"a": _ev(written=False)})
        errs, notes, decl = LC.index_set_problems([r, r])
        self.assertEqual((errs, notes), ([], []))
        self.assertEqual(list(decl), ["a"])
        self.assertEqual(LC.index_set_problems([[{}], [{}]]), ([], [], {}))

    def test_errors_and_notes(self):
        errs, _, _ = LC.index_set_problems([self._steps({"a": _ev()}, None)])
        self.assertTrue(any("not in [1]" in e for e in errs), errs)
        errs, _, _ = LC.index_set_problems([self._steps({"a": _ev()}, {"b": _ev()})])
        self.assertTrue(any("['b']" in e for e in errs), errs)
        errs, notes, _ = LC.index_set_problems([self._steps({"a": _ev()}, {"a": _ev(set_like=False)})])
        self.assertTrue(any("'a'" in e and "not declared" in e for e in errs), errs)
        self.assertTrue(any("'a'" in n and "not an index set" in n for n in notes), notes)
        errs, notes, _ = LC.index_set_problems([self._steps({"a": _ev(set_like=False)})])
        self.assertEqual(errs, [])                                   # never canonicalised: a note only
        self.assertTrue(any("'a'" in n for n in notes))
        errs, _, _ = LC.index_set_problems([self._steps({"a": _ev()}),
                                            self._steps({"a": _ev(holders=["y.indexer"])})])
        self.assertTrue(any(e.startswith("rank1:") and "declaration" in e for e in errs), errs)

    def _vf(self, meta_sets, ranks=None):
        VF = _mod("verify_freeze")
        with tempfile.TemporaryDirectory() as task:
            os.makedirs(os.path.join(task, "reference_io"))
            out = torch.ones(1, 4)
            for r, evs in enumerate(ranks or [[{"a": _ev()}, {"a": _ev(written=False)}]] * 2):
                steps = self._steps(*evs)
                for s in steps:
                    s.update(args=[], kwargs={}, out=out)
                torch.save({"layer_index": 1, "steps": steps}, os.path.join(task, "reference_io", f"rank{r}.pt"))
            rep = VF.Report()
            meta = {"tp": 2, "context_buckets": []}
            if meta_sets is not None:
                meta["index_sets"] = meta_sets
            VF.check_reference_io(task, meta, rep, need_kv=False, load=_rio(task))
            return rep

    def test_verify_freeze_meta_must_match(self):
        decl = {"a": {"rule": "sorted_rows_negative_last", "writers": ["attn.indexer"], "width": 4}}
        rep = self._vf(None)
        self.assertTrue(any("meta.index_sets is missing" in e for e in rep.errors), rep.errors)
        rep = self._vf(json.loads(json.dumps(decl)))
        self.assertEqual([e for e in rep.errors if "index sets" in e], [])
        self.assertEqual(rep.info["index_sets"], decl)
        rep = self._vf({"a": dict(decl["a"], writers=["attn"])})
        self.assertTrue(any("!= the declaration" in e for e in rep.errors), rep.errors)
        rep = self._vf(decl, ranks=[[{"a": _ev()}], [{"a": _ev(set_like=False)}]])
        self.assertTrue(any("index sets: rank1" in e for e in rep.errors), rep.errors)
        self.assertTrue(any("'a'" in w for w in rep.warnings), rep.warnings)

    def test_verify_freeze_no_evidence_no_change(self):
        rep = self._vf(None, ranks=[[None, None]] * 2)
        self.assertEqual([e for e in rep.errors if "index" in e], [])
        self.assertNotIn("index_sets", rep.info)
        rep = self._vf({"a": {"rule": "sorted_rows_negative_last", "writers": ["x"], "width": 4}},
                       ranks=[[None]] * 2)
        self.assertTrue(any("!= the declaration" in e for e in rep.errors), rep.errors)   # declared, not captured


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class FreezeLayerTest(unittest.TestCase):
    def test_meta_and_op_spec(self):
        FL = _mod("freeze_layer")
        ref = {"steps": [{"extra": {"index_sets": {"a": _ev()}}}]}
        decl = FL.index_sets_spec(ref)
        self.assertEqual(decl, {"a": {"rule": "sorted_rows_negative_last", "writers": ["attn.indexer"], "width": 4}})
        self.assertIsNone(FL.index_sets_spec({"steps": [{"extra": {}}]}))
        old = {"numerics": {"x": 1}, "tol": 0.02}
        self.assertFalse(FL.keeps_numerics(old, {"tol": 0.02, "index_sets": decl}))
        self.assertTrue(FL.keeps_numerics(old, {"tol": 0.02}))
        with tempfile.TemporaryDirectory() as root:
            task = os.path.join(root, "layers", "t")
            os.makedirs(task)
            lite = {"ut_mode": "lite", "input_source": "prefix"}
            with open(os.path.join(task, "freeze_spec.json"), "w") as fh:
                json.dump(dict(lite, kind="k"), fh)
            with open(os.path.join(task, "meta.json"), "w") as fh:
                json.dump(dict(lite, tp=1, index_sets=decl), fh)
            op = FL.Driver(task).result()["layers"][0]["op_spec"]
        self.assertEqual(op["index_sets"], decl)


# -- D4: replay hooks in LayerEnv (the multi-cache replay fakes of test_multicache_replay) -----------------------

try:
    import test_multicache_replay as MR
    HAVE_MR = MR.HAVE_VLLM
except Exception:
    HAVE_MR = False


def _task_shim(task, scripts):
    with open(os.path.join(task, "layer_capture.py"), "w") as fh:
        fh.write("import importlib.util as _u\n"
                 f"_s = _u.spec_from_file_location('_mk_n1_lc', {os.path.join(scripts, 'layer_capture.py')!r})\n"
                 "_m = _u.module_from_spec(_s)\n_s.loader.exec_module(_m)\n"
                 "globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})\n\n\n"
                 "def vllm_postprocess(layer):\n    return None\n")
    _lite_shim(task)


_LITE_SR = """import os
import torch
_D = os.path.dirname(os.path.abspath(__file__))


def _ref(rank=0):
    return torch.load(os.path.join(_D, "reference_io", f"rank{int(rank)}.pt"), map_location="cpu", weights_only=False)


def input_source(task):
    return "prefix"


def load_for(task, meta, rank):
    return _ref(rank), False


def index_set_declaration(task, meta=None):
    import importlib.util as _u
    s = _u.spec_from_file_location("_mk_lite_lc", os.path.join(_D, "layer_capture.py"))
    m = _u.module_from_spec(s)
    s.loader.exec_module(m)
    return m.index_set_declaration(_ref(0))
"""

_LITE_PL = """import json
import os
import torch
_D = os.path.dirname(os.path.abspath(__file__))


def weights_for(meta, device, task=None):
    p = torch.load(os.path.join(_D, "layer_weights", "rank0.pt"), map_location="cpu", weights_only=False)
    c = os.path.join(_D, "layer_weights", "ctor.json")
    ctor = None
    if os.path.isfile(c):
        with open(c) as fh:
            ctor = json.load(fh)
    return p, ctor, None, {"index": None}
"""


def _lite_shim(task):
    """Make a fixture task UT-lite prefix for ``LayerEnv.build``: meta.ut_mode lite and synth_ref / prefix_live stand-ins
    serving the fixture's reference_io / layer_weights as the live reference and the checkpoint's layer L."""
    mp = os.path.join(task, "meta.json")
    meta = {}
    if os.path.isfile(mp):
        with open(mp) as fh:
            meta = json.load(fh)
    meta.update(ut_mode="lite", input_source="prefix")
    with open(mp, "w") as fh:
        json.dump(meta, fh)
    for name, src in (("synth_ref", _LITE_SR), ("prefix_live", _LITE_PL)):
        with open(os.path.join(task, f"{name}.py"), "w") as fh:
            fh.write(src)


if HAVE_MR:
    class _IdxLayer(MR._Layer):
        """The multi-cache fake layer plus an indexer that writes a permuted set into the ctor buffer and an
        order-dependent read of it."""
        WITH_INDEXER = True

        def __init__(self, vllm_config, prefix, topk_buf=None, streams=None, flag=False):
            super().__init__(vllm_config, prefix, topk_buf=topk_buf, streams=streams, flag=flag)
            if self.WITH_INDEXER:
                self.attn.indexer = _Indexer(topk_buf)

        def forward(self, x, positions):
            if self.WITH_INDEXER:
                self.attn.indexer(x)
            out = super().forward(x, positions)
            rows = self.topk_buf[: x.shape[0]].float()
            return out + (rows * torch.arange(1, rows.shape[1] + 1)).sum(-1, keepdim=True)

    class _FusedLayer(_IdxLayer):
        WITH_INDEXER = False

    class _BypassLayer(_IdxLayer):
        """Keeps the declared writer module (as a rebind subclass does) but writes the rows itself."""

        def forward(self, x, positions):
            ix = self.attn.indexer
            _Indexer.forward(ix, x)              # not ix(x): the module's hooks never run
            out = MR._Layer.forward(self, x, positions)
            rows = self.topk_buf[: x.shape[0]].float()
            return out + (rows * torch.arange(1, rows.shape[1] + 1)).sum(-1, keepdim=True)

    class _OuterHolderLayer(_IdxLayer):
        """``attn`` also holds the buffer (the outer holder / consumer, as DSv4's attention does)."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.attn.topk = self.topk_buf


@unittest.skipUnless(HAVE_MR, "needs torch + vllm (CPU)")
class ReplayHookTest(unittest.TestCase):
    """D4: LayerEnv.build canonicalises a declared index set after its writer, on every call."""

    def _task(self, root, writers=("attn.indexer",), declare=True):
        task = os.path.join(root, "t")
        MR._write_task(task)
        _task_shim(task, _SCRIPTS)
        p = os.path.join(task, "reference_io", "rank0.pt")
        ref = torch.load(p, weights_only=False)
        if declare:
            for s in ref["steps"]:
                s["extra"]["index_sets"] = {"topk_buf": _ev(holders=writers, width=2)}
        torch.save(ref, p)
        return task

    def _build(self, task, cls):
        CV = _mod("cases_vllm")
        err = io.StringIO()
        with MR._fake_vllm(MR._cfg()) as _, contextlib.redirect_stderr(err):
            env = CV.LayerEnv.build(task, {"model_path": "m"}, 0, 1, cls, prefix=MR.P, engine={},
                                    default_dtype=None, device="cpu")
        return env, err.getvalue()

    def _outs(self, env, cfg=None, n=3):
        outs = []
        with MR._fake_vllm(MR._cfg()):
            from vllm.forward_context import set_forward_context
            for _ in range(n):
                with torch.no_grad(), set_forward_context(None, env.vllm_config, num_tokens=1):
                    outs.append(env.layer(torch.ones(1, 4), torch.tensor([3])))
        return outs

    def test_writer_hooked_output_order_independent(self):
        with tempfile.TemporaryDirectory() as root:
            env, _ = self._build(self._task(root), _IdxLayer)
            outs = self._outs(env)
            buf = env.ctor_extras["topk_buf"]
        self.assertTrue(all(torch.equal(o, outs[0]) for o in outs), outs)   # the writer's order no longer shows
        self.assertTrue(torch.equal(buf[:1], _canonical(buf[:1].clone())))
        self.assertEqual(env.index_set_hooked, {"topk_buf": ["attn.indexer"]})

    def test_no_declaration_no_hook(self):
        with tempfile.TemporaryDirectory() as root:
            env, err = self._build(self._task(root, declare=False), _IdxLayer)
            hooks = len(env.layer.attn.indexer._forward_hooks)
        self.assertEqual(hooks, 0)
        self.assertEqual(getattr(env, "index_set_hooked", {}), {})
        self.assertNotIn("index set", err)

    def test_renamed_writer_falls_back_to_holders_and_fused_writer_notes(self):
        with tempfile.TemporaryDirectory() as root:
            env, err = self._build(self._task(root, writers=["attn.old_name"]), _IdxLayer)
            outs = self._outs(env)
        self.assertTrue(all(torch.equal(o, outs[0]) for o in outs), outs)
        self.assertEqual(env.index_set_hooked, {"topk_buf": ["attn.indexer"]})
        self.assertIn("not found", err)
        with tempfile.TemporaryDirectory() as root:
            env, err = self._build(self._task(root), _FusedLayer)       # no module holds the buffer
            self.assertEqual(env.index_set_hooked, {})
            self.assertIn("NOT canonicalised", err)
            self.assertIn("topk_buf", err)


    def test_bypassed_writer_notes_once(self):
        """F1: the declared writer exists but does not run -> one stderr note per buffer, recorded on the env."""
        with tempfile.TemporaryDirectory() as root:
            env, err0 = self._build(self._task(root), _BypassLayer)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self._outs(env)
        text = err0 + err.getvalue()          # the build's profile run may already be the first such call
        self.assertEqual(env.index_set_hooked, {"topk_buf": ["attn.indexer"]})
        self.assertEqual(env.index_set_unfired, {"topk_buf": ["attn.indexer"]})
        self.assertEqual(text.count("did not run"), 1, text)
        self.assertIn("topk_buf", text)

    def test_fired_writer_no_unfired_note(self):
        with tempfile.TemporaryDirectory() as root:
            env, err0 = self._build(self._task(root), _IdxLayer)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self._outs(env)
        self.assertEqual(env.index_set_unfired, {})
        self.assertNotIn("did not run", err0 + err.getvalue())

    def test_holder_fallback_hooks_innermost_only(self):
        """F2: with the writer name not found, the outer holder (the consumer) is not hooked."""
        with tempfile.TemporaryDirectory() as root:
            env, err = self._build(self._task(root, writers=["attn.old_name"]), _OuterHolderLayer)
            outs = self._outs(env)
        self.assertEqual(env.index_set_hooked, {"topk_buf": ["attn.indexer"]})
        self.assertEqual(len(env.layer.attn._forward_hooks), 0)
        self.assertIn("innermost", err)
        self.assertTrue(all(torch.equal(o, outs[0]) for o in outs), outs)


# -- identity guards ---------------------------------------------------------------------------------------------

@unittest.skipUnless(HAVE_TORCH and os.path.isdir(_PRE), "needs torch and the pre-N1 scripts")
class IdentityGuardTest(unittest.TestCase):
    """A layer without index-set candidates records byte-identical payloads with the pre-N1 and the selected code."""

    def _payload(self, lc, make, ctor=None):
        torch.manual_seed(0)
        layer = make()
        rec = lc.BoundaryRecorder(layer, max_steps=2, extra=lambda *a: {"seq_lens": torch.tensor([3])}).install()
        for i in range(2):
            layer(torch.full((1, 2), float(i)))
        f = io.BytesIO()
        torch.save(rec.payload(), f)
        return f.getvalue()

    def test_no_ctor_layer(self):
        pre = _mod("layer_capture", _PRE)
        self.assertEqual(self._payload(pre, _Plain), self._payload(LC, _Plain))

    def test_ctor_layer_without_integer_rank2_buffer(self):
        """Constructor extras that are not candidates (a float buffer, a flag): no tracker, same payload."""
        out = []
        for lc in (_mod("layer_capture", _PRE), LC):
            cls = type("CtorPlain", (_Plain,), {"__init__": lambda self, vllm_config=None, prefix="", scale=None,
                                                flag=False: _Plain.__init__(self, vllm_config, prefix)})
            lc.wrap_init(cls)
            out.append(self._payload(lc, lambda: cls(None, "p", scale=torch.ones(2, 2), flag=True)))
        self.assertEqual(out[0], out[1])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class NoCandidateGuardTest(unittest.TestCase):
    """Path-independent identity guard: without an integer rank-2 constructor tensor the recorder has no
    tracker, registers only the boundary hooks and writes no ``index_sets`` key."""

    def _check(self, make):
        layer = make()
        rec = LC.BoundaryRecorder(layer, max_steps=2, extra=lambda *a: {"seq_lens": torch.tensor([3])}).install()
        nchild = len(list(layer.named_children()))
        nhooks = len(rec._handles)
        for i in range(2):
            layer(torch.full((1, 2), float(i)))
        rec.remove()
        self.assertIsNone(getattr(rec, "_iset", None))
        self.assertEqual(nhooks, 2 + 2 * nchild)
        for st in rec.steps:
            self.assertNotIn("index_sets", st.get("extra") or {})
        self.assertEqual(sorted(rec.steps[0]["extra"]), ["seq_lens"])

    def test_no_ctor_layer(self):
        self._check(_Plain)

    def test_ctor_layer_without_integer_rank2_buffer(self):
        cls = type("CtorPlain2", (_Plain,), {"__init__": lambda self, vllm_config=None, prefix="", scale=None,
                                             idx=None, flag=False: _Plain.__init__(self, vllm_config, prefix)})
        LC.wrap_init(cls)
        # float rank-2, integer rank-1: neither is a candidate
        self._check(lambda: cls(None, "p", scale=torch.ones(2, 2), idx=torch.zeros(4, dtype=torch.int32), flag=True))


if __name__ == "__main__":
    unittest.main()
