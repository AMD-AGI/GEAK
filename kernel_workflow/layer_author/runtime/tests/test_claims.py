"""CPU tests of mk_runtime.claims (MKHAND1): a support claim is enforced at run time -- only the claimed layers (by
identity, never by call shape) and only contexts within max_context run the kernel; under graph capture only a
deployment whose every replay is within max_context captures the kernel."""

import io
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mk_runtime import claims as C  # noqa: E402

CLAIMS = {"schema": C.SCHEMA, "layers": [1, 2, 3], "max_context": 8192, "layer_prefix": "model.layers.",
          "num_hidden_layers": 4, "identity": {"ints": ["layer_id"], "paths": ["prefix", "attn.layer_name"]}}
CASES = (("decode", 1, 1), ("decode", 4, 1))


def src(i=None, path=None, **more):
    ints = {} if i is None else {"layer_id": i}
    paths = {} if path is None else {"prefix": path}
    paths.update({k: v for k, v in more.items() if isinstance(v, str)})
    ints.update({k: v for k, v in more.items() if not isinstance(v, str)})
    return {"ints": ints, "paths": paths}


def dview(T=1):
    return {"mode": "decode", "T": T, "R": T, "Q": 1, "problem": None, "draft": None, "topk": 1, "ragged": False,
            "source": "test"}


def cview(ctx=100, bound=8000, problem=None):
    return {"ctx": ctx, "ctx_bound": bound, "problem": problem, "source": "test"}


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Base:
    def __init__(self, idx, prefix, name=None):
        self.layer_id, self.prefix = idx, prefix
        self.attn = NS(layer_name=(prefix + ".attn") if name is None else name)


class Mk(Base):
    def __init__(self, idx, prefix, name=None):
        super().__init__(idx, prefix, name)
        self.err = io.StringIO()
        C.bind_layer(self, Base, CLAIMS, stream=self.err)


class ClaimsSchema(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(C.claims_problems(CLAIMS), [])

    def test_bad(self):
        for k, v in (("layers", []), ("max_context", 0), ("layer_prefix", "model.layers"), ("num_hidden_layers", 3),
                     ("schema", "x"), ("extra", 1)):
            self.assertTrue(C.claims_problems(dict(CLAIMS, **{k: v})), k)


class Identity(unittest.TestCase):
    def test_claimed(self):
        self.assertEqual(C.layer_decision(CLAIMS, src(2, "model.layers.2"))[:2], (True, ""))

    def test_unclaimed_layer_refused(self):          # T03 layer 2 / T11 layer 0
        ok, why, idx = C.layer_decision(CLAIMS, src(0, "model.layers.0"))
        self.assertFalse(ok)
        self.assertEqual(idx, 0)
        self.assertIn("not in support.json layers", why)

    def test_draft_numbered_0_under_other_prefix(self):       # T19 MTP: layer_id 0, prefix model.layers.0
        c = dict(CLAIMS, layers=[0, 1], layer_prefix="language_model.model.layers.")
        ok, why, _ = C.layer_decision(c, src(0, "model.layers.0"))
        self.assertFalse(ok)
        self.assertIn("not under", why)

    def test_draft_index_beyond_target(self):        # T11 MTP layer 78 with the same prefix
        ok, why, _ = C.layer_decision(dict(CLAIMS, layers=[1, 2, 3]), src(4, "model.layers.4"))
        self.assertFalse(ok)
        self.assertIn("num_hidden_layers", why)

    def test_sources_disagree(self):
        ok, why, _ = C.layer_decision(CLAIMS, src(1, "model.layers.2"))
        self.assertFalse(ok)
        self.assertIn("disagree", why)

    def test_no_path_source(self):                   # an index alone cannot tell a draft layer
        ok, why, _ = C.layer_decision(CLAIMS, src(1))
        self.assertFalse(ok)
        self.assertIn("no module path", why)

    def test_prefix_anchored(self):
        for p in ("xmodel.layers.1", "model.layers.1x", "model.layers.", "mtp.model.layers.1"):
            self.assertFalse(C.layer_decision(CLAIMS, src(1, p))[0], p)
        self.assertTrue(C.layer_decision(CLAIMS, src(1, "model.layers.1.self_attn.attn"))[0])

    def test_bool_is_not_an_index(self):
        self.assertFalse(C.layer_decision(CLAIMS, src(True, "model.layers.1"))[0])

    def test_bind_layer_demotes_unclaimed(self):
        a, b, d = Mk(1, "model.layers.1"), Mk(0, "model.layers.0"), Mk(9, "model.layers.9")
        self.assertIs(type(a), Mk)
        self.assertIs(type(b), Base)
        self.assertIs(type(d), Base)
        self.assertIn('"claim": "layer"', b.err.getvalue())

    def test_declared_chains(self):
        self.assertEqual(type(Mk(1, "model.layers.1", name="model.layers.2.attn")).__name__, "Base")   # disagree
        o = Base(1, "model.layers.1")
        del o.attn
        self.assertFalse(C.admit_layer(o, CLAIMS)[0])                    # a chain that does not resolve
        self.assertIn("identity", C.claims_problems(dict(CLAIMS, identity={"ints": ["layer_id"]}))[0])
        self.assertTrue(C.claims_problems(dict(CLAIMS, identity={"ints": [], "paths": [""]})))
        self.assertEqual(C.sources_of(Base(2, "model.layers.2"), CLAIMS),
                         {"ints": {"layer_id": 2}, "paths": {"prefix": "model.layers.2",
                                                            "attn.layer_name": "model.layers.2.attn"}})

    def test_ctor_arg(self):
        def init(self, config, layer_id, quant=None, prefix=""):
            pass
        self.assertEqual(C.ctor_arg(init, ("c", 3), {"prefix": "model.layers.3"}, "prefix"), "model.layers.3")
        self.assertEqual(C.ctor_arg(init, ("c", 3, None, "p.3"), {}, "prefix"), "p.3")
        self.assertEqual(C.ctor_arg(init, ("c", 3), {}, "prefix"), "")
        self.assertEqual(C.ctor_arg(init, ("c", 3), {}, "layer_id"), 3)

    def test_bind_layer_keeps_a_subclass_of_mk(self):
        class Draft(Mk):                              # an EAGLE-style subclass defined after the bind
            def forward(self):
                return "draft override"
        d = Draft(0, "model.layers.0")
        self.assertIs(type(d), Draft)                  # not demoted: its override survives
        self.assertFalse(C.admit_layer(d, CLAIMS)[0])  # and the identity still refuses every call

    def test_bind_layer_wrong_base(self):
        class Other:
            pass
        with self.assertRaises(TypeError):
            C.bind_layer(Mk.__new__(Mk), Other, CLAIMS, src(0, "model.layers.0"))

    def test_sources_raise_refuses(self):
        def boom():
            raise AttributeError("renamed")
        o = Base(1, "model.layers.1")
        self.assertEqual(C.admit_layer(o, CLAIMS, boom)[0], False)

    def test_cached(self):
        o = Base(1, "model.layers.1")
        calls = []

        def s():
            calls.append(1)
            return src(1, "model.layers.1")
        for _ in range(3):
            self.assertTrue(C.admit_layer(o, CLAIMS, s)[0])
        self.assertEqual(len(calls), 1)


class Context(unittest.TestCase):
    def test_eager_within(self):
        self.assertIsNone(C.context_problem(CLAIMS, cview(8192), under_capture=False))

    def test_eager_above(self):                      # T11: 8256 clamp -> must be native above 8192
        self.assertIn("> max_context", C.context_problem(CLAIMS, cview(8193), under_capture=False))

    def test_eager_unknown(self):
        self.assertIsNotNone(C.context_problem(CLAIMS, cview(None), under_capture=False))
        self.assertIsNotNone(C.context_problem(CLAIMS, cview(1, problem="no seq_lens_cpu"), under_capture=False))
        self.assertIsNotNone(C.context_problem(CLAIMS, None, under_capture=False))
        self.assertIsNotNone(C.context_problem(CLAIMS, dict(cview(), extra=1), under_capture=False))
        self.assertIsNotNone(C.context_problem(CLAIMS, cview(-1), under_capture=False))

    def test_capture_bound(self):
        self.assertIsNone(C.context_problem(CLAIMS, cview(1, 8192), under_capture=True))
        self.assertIn("graph capture", C.context_problem(CLAIMS, cview(1, 32767), under_capture=True))
        self.assertIn("graph capture", C.context_problem(CLAIMS, cview(1, None), under_capture=True))


class Capturing(unittest.TestCase):
    def test_compile_tracing_counts(self):
        saved = sys.modules.get("torch")
        fake = type(sys)("torch")
        fake.compiler = NS(is_compiling=lambda: True)
        fake.cuda = NS(is_current_stream_capturing=lambda: False)
        sys.modules["torch"] = fake
        try:
            self.assertTrue(C.capturing())
            fake.compiler = NS(is_compiling=lambda: False)
            self.assertFalse(C.capturing())
            fake.cuda = NS(is_current_stream_capturing=lambda: True)
            self.assertTrue(C.capturing())
            del fake.compiler
            fake.cuda = NS(is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("no cuda")))
            self.assertFalse(C.capturing())
        finally:
            if saved is None:
                del sys.modules["torch"]
            else:
                sys.modules["torch"] = saved


class ReviewFixes(unittest.TestCase):
    def setUp(self):
        C._LOGGED.clear()
        C._LOUD.clear()
        del C.DEFERRED[:]

    def test_context_refusal_logged_once_per_layer(self):           # M-1
        err = io.StringIO()
        lay = Base(1, "model.layers.1")
        for ctx in range(9000, 9050):
            C.admit(lay, CLAIMS, CASES, (dview(1), cview(ctx)), stream=err)
        self.assertEqual(err.getvalue().count('"claim": "context"'), 1)

    def test_compiling_refuses_without_views_or_io(self):            # M-2
        saved = sys.modules.get("torch")
        fake = type(sys)("torch")
        fake.compiler = NS(is_compiling=lambda: True)
        fake.cuda = NS(is_current_stream_capturing=lambda: False)
        sys.modules["torch"] = fake
        err = io.StringIO()

        def views():
            raise AssertionError("views read while tracing")
        try:
            ok, why, st = C.admit(Base(1, "model.layers.1"), CLAIMS, CASES, views, stream=err)
        finally:
            if saved is None:
                del sys.modules["torch"]
            else:
                sys.modules["torch"] = saved
        self.assertFalse(ok)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(C.DEFERRED, [C.COMPILE_REFUSAL])
        C.admit(Base(1, "model.layers.1"), CLAIMS, CASES, (dview(1), cview()), stream=err)   # next eager call
        self.assertIn("[mk_claims] REFUSED torch.compile", err.getvalue())

    def test_per_phase_max_context(self):                             # M-3
        c = dict(CLAIMS, max_context=32768, max_context_by_phase={"decode": 8192})
        self.assertIsNotNone(C.context_problem(c, cview(20000, 8192), under_capture=False, phase="decode"))
        self.assertIsNone(C.context_problem(c, cview(20000, 8192), under_capture=False, phase="target_verify"))
        self.assertIsNotNone(C.context_problem(c, cview(1, 32767), under_capture=True, phase="decode"))
        self.assertTrue(C.claims_problems(dict(CLAIMS, max_context_by_phase={"decode": 0})))


class Admit(unittest.TestCase):
    def setUp(self):
        C._LOGGED.clear()
        C._LOUD.clear()

    def run_admit(self, layer, view, cv, cap=False):
        err = io.StringIO()
        orig = C.capturing
        C.capturing = lambda: cap
        try:
            return C.admit(layer, CLAIMS, CASES, lambda: (view, cv), stream=err), err
        finally:
            C.capturing = orig

    def test_ok(self):
        (ok, why, st), _ = self.run_admit(Base(1, "model.layers.1"), dview(4), cview(4000))
        self.assertTrue(ok)
        self.assertEqual(tuple(st), ("decode", 4, 4, 1))

    def test_order_identity_first(self):
        (ok, why, st), err = self.run_admit(Base(0, "model.layers.0"), {"mode": "prefill"}, None)
        self.assertFalse(ok)
        self.assertIsNone(st)
        self.assertIn('"claim": "layer"', err.getvalue())

    def test_width(self):
        (ok, why, st), err = self.run_admit(Base(1, "model.layers.1"), dview(2), cview())
        self.assertFalse(ok)
        self.assertIn('"claim": "step"', err.getvalue())

    def test_draft(self):
        v = dict(dview(1), draft="draft decode", problem="draft decode")
        (ok, why, st), _ = self.run_admit(Base(1, "model.layers.1"), v, cview())
        self.assertFalse(ok)

    def test_context(self):
        (ok, why, st), err = self.run_admit(Base(1, "model.layers.1"), dview(1), cview(9000))
        self.assertFalse(ok)
        self.assertIn('"claim": "context"', err.getvalue())
        self.assertNotIn("[mk_claims]", err.getvalue())

    def test_capture_loud_once(self):
        lay = Base(1, "model.layers.1")
        (ok, _, _), err = self.run_admit(lay, dview(1), cview(1, 32767), cap=True)
        self.assertFalse(ok)
        (ok2, _, _), err2 = self.run_admit(Base(2, "model.layers.2"), dview(1), cview(1, 32767), cap=True)
        self.assertFalse(ok2)
        self.assertIn("[mk_claims] REFUSED graph capture", err.getvalue())
        self.assertNotIn("[mk_claims]", err2.getvalue())

    def test_capture_strict_raises(self):
        os.environ[C.STRICT_ENV] = "1"
        try:
            with self.assertRaises(C.ClaimRefusal):
                self.run_admit(Base(1, "model.layers.1"), dview(1), cview(1, 32767), cap=True)
        finally:
            del os.environ[C.STRICT_ENV]

    def test_capture_within_bound(self):
        (ok, _, _), _ = self.run_admit(Base(1, "model.layers.1"), dview(1), cview(1, 8192), cap=True)
        self.assertTrue(ok)

    def test_views_not_read_for_unclaimed(self):
        def boom():
            raise AssertionError("views read for an unclaimed layer")
        ok, why, st = C.admit(Base(0, "model.layers.0"), CLAIMS, CASES, boom, stream=io.StringIO())
        self.assertFalse(ok)

    def test_views_raise_native(self):
        def boom():
            raise KeyError("attn_metadata")
        ok, why, st = C.admit(Base(1, "model.layers.1"), CLAIMS, CASES, boom, stream=io.StringIO())
        self.assertFalse(ok)
        self.assertIn("could not be read", why)

    def test_views_tuple(self):
        ok, _, _ = C.admit(Base(1, "model.layers.1"), CLAIMS, CASES, (dview(1), cview()), stream=io.StringIO())
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
