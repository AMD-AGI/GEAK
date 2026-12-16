"""CPU tests of the guard's desc-kernel path (W1, ``mk.desc/1``): mk_guard.json ``desc`` = ``{abi, spec, shim}``.

A desc kernel (the SGLang MiMo full_moe spec of test_mk_guard with the ``req_to_token`` row a build parameter:
stride ``[null, 1]``) is admitted on the NEW image's 140001 row when the vendored shim's ``VERSIONS`` holds the
installed version, refused when it does not (``MK_ALLOW_FRAMEWORK_MISMATCH=1`` still skips only that comparison),
refused on a numerics disagreement (shim ``NATIVE.ar.round`` vs mk_guard.json ``numerics.ar_round``; never skipped),
and refused with ``desc:`` layout reasons on the descriptor negatives. The engagement line gains a trailing ``desc``
key for desc kernels only; without the ``desc`` key the decision / engagement are the V3 ones (test_mk_guard.py)."""

import json
import os
import shutil
import sys
import textwrap
import unittest
from unittest import mock

_TESTS = os.path.dirname(os.path.abspath(__file__))
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

from test_mk_guard import G, FakeT, FakeTPGroup, GuardBase, Owner, _r, _w, sgl_tensors  # noqa: E402
from test_desc import MK_ENTRY, STAGE_ATTN, mimo_desc  # noqa: E402
from mk_runtime import desc as D  # noqa: E402
import test_mk_guard_w5 as W5  # noqa: E402

OLD = "0.5.23.dev20261115+gd33d81fa9a"
NEW = "0.5.23.dev20261126+g512127045d"
OTHER = "0.5.24.dev20261201+g0123456789"
SHIM_FILE = "mk_shims/sglang/mimo_v2_full_moe.py"
SHIM = textwrap.dedent('''\
    """Toy desc shim: the guard reads FRAMEWORK / FAMILY / VERSIONS / NATIVE / matches only."""
    FRAMEWORK = "sglang"
    FAMILY = "mimo_v2.full_moe"
    VERSIONS = {versions!r}
    NATIVE = {native!r}
    {matches}
    ''')
DESC_SPEC = {
    "schema": "mk.desc/1", "shim": {"framework": "sglang", "family": "mimo_v2.full_moe"}, "entry": "mk_entry",
    "build_params": {"stage_attn": {"BT_STRIDE": "index.kv.table_row_stride", "KV_PAGE_STRIDE": "cache.k.page_stride",
                                    "KV_FMT": "cache.k.fmt"}},
    "supports": {"cache.k.fmt": ["fp8_e4m3fnuz"], "cache.v.fmt": ["fp8_e4m3fnuz"], "index.kv.table_es": [4],
                 "cache.k.tail_shape": [[1, 192]], "cache.v.tail_shape": [[1, 128]]},
    "defaults": {"stage_attn": {"BT_STRIDE": 140004, "KV_PAGE_STRIDE": 192, "KV_FMT": "fp8_e4m3fnuz"}}}


NO_NUMERICS = object()      # desc_ks: write no mk_guard.json numerics


def new_tensors():
    """The new SGLang image's tensors: req_to_token rows of 140001."""
    t = sgl_tensors()
    t["req_to_token"] = FakeT("torch.int32", (49, 140001), (140001, 1), 4, 0x7f2000000000)
    return t


def _build(ks, d):
    """A desc adapter's init: the kernel built through desc.variant for the descriptor ``d`` (or its callable)."""
    D.variant(ks, D.load_spec(ks)[0], d() if callable(d) else d)


class DescGuardBase(GuardBase):
    def admit(self, ks, tensors, owner=None, build=True, **kw):
        """GuardBase.admit; with a descriptor and no ``init=``, an init that builds ``desc.variant`` for it (what a
        desc adapter's init does: admit then requires the admitted layout's variant). ``build=False``: no init."""
        d = kw.get("desc")
        if build and d is not None and "init" not in kw:
            kw["init"] = lambda: _build(ks, d)
        return super().admit(ks, tensors, owner, **kw)

    def desc_ks(self, versions=(OLD, NEW), native=None, numerics=None, matches="", spec=None):
        """The MiMo kernel_src of test_mk_guard made a desc kernel: mk_desc.json, a vendored toy shim, the build-param
        dim (req_to_token stride[0]) null, mk_guard.json desc + numerics (default ``{"ar_round": "trunc"}``, the
        toy shim's NATIVE; ``NO_NUMERICS``: none)."""
        shutil.rmtree(os.path.join(self.d, "sgl"), ignore_errors=True)     # one desc kernel per call
        D.reset()
        ks = self.sgl_ks()
        for name, src in (("stage_attn.py", STAGE_ATTN), ("mk_entry.py", MK_ENTRY)):
            with open(os.path.join(ks, name), "w") as fh:
                fh.write(src)
        _w(os.path.join(ks, "mk_desc.json"), spec or DESC_SPEC)
        os.makedirs(os.path.join(ks, os.path.dirname(SHIM_FILE)), exist_ok=True)
        with open(os.path.join(ks, SHIM_FILE), "w") as fh:
            fh.write(SHIM.format(versions=list(versions),
                                 native=native if native is not None else {"ar": {"round": "trunc",
                                                                                  "order": "rank_asc"}},
                                 matches=matches))
        doc = _r(os.path.join(ks, "mk_guard.json"))
        doc["tensors"]["req_to_token"]["stride"] = [None, 1]
        doc["desc"] = {"abi": "mk.desc/1", "spec": "mk_desc.json",
                       "shim": {"framework": "sglang", "family": "mimo_v2.full_moe", "file": SHIM_FILE}}
        if numerics is None:
            numerics = {"ar_round": "trunc"}
        if numerics is not NO_NUMERICS:
            doc["numerics"] = numerics
        _w(os.path.join(ks, "mk_guard.json"), doc)
        G.reset()
        return ks


class DescFrameworkTest(DescGuardBase):
    def test_admitted_on_new_bt_stride_when_versions_hold_installed(self):
        ks = self.desc_ks(numerics={"ar_round": "trunc"})
        self.installed(NEW)
        d = mimo_desc(bt=140001)
        ok, err = self.admit(ks, new_tensors(), desc=lambda: d)
        self.assertTrue(ok, err)
        self.assertEqual(err, "")
        e = self.engaged[0]
        self.assertEqual((e["event"], e["framework_check"], e["layout"], e["installed"]), ("engaged", "match", "ok", NEW))
        self.assertEqual(list(e), list(G.ENGAGE_KEYS) + ["desc"])     # trailing, desc kernels only
        from mk_runtime import desc as D
        self.assertEqual(e["desc"], f"ok {D.key_tag(d)}")
        self.assertEqual(G.status()["framework"][os.path.abspath(ks)]["numerics"], "ok")
        # the old image too (same kernel_src, the other row width)
        G.reset()
        self.installed(OLD)
        ok, err = self.admit(ks, sgl_tensors(), desc=mimo_desc(bt=140004))
        self.assertTrue(ok, err)
        self.assertEqual(self.engaged[0]["desc"], f"ok {D.key_tag(mimo_desc(bt=140004))}")

    def test_refused_when_version_not_in_versions(self):
        ks = self.desc_ks(versions=(OLD,))
        self.installed(NEW)
        ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertIn("[mk_guard] REFUSED framework", err)
        self.assertIn(f"installed sglang {NEW} is not covered by desc shim mimo_v2.full_moe", err)
        e = self.engaged[0]
        self.assertEqual((e["event"], e["category"], e["framework_check"]), ("refused", "framework", "mismatch"))
        # unknown installed version: refused as well
        G.reset()
        self.installed(None)
        with mock.patch.dict(sys.modules, {"sglang": None}):
            ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertEqual(self.engaged[0]["framework_check"], "unknown")
        # ALLOW skips the version comparison only
        G.reset()
        self.installed(NEW)
        with mock.patch.dict(os.environ, {G.ALLOW_ENV: "1"}):
            ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertTrue(ok, err)
        self.assertIn("framework check SKIPPED", err)
        self.assertEqual(self.engaged[0]["framework_check"], "skipped")

    def test_shim_matches_function_is_used(self):
        ks = self.desc_ks(versions=(), matches="def matches(installed):\n    return installed.endswith('+g0123456789')\n")
        self.installed(OTHER)
        ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertTrue(ok, err)
        G.reset()
        self.installed(NEW)
        self.assertFalse(self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))[0])

    def test_refused_on_numerics_mismatch(self):
        ks = self.desc_ks(native={"ar": {"round": "rne", "order": "rank_asc"}}, numerics={"ar_round": "trunc"})
        self.installed(NEW)
        ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertIn("numerics: built with ar_round 'trunc', the installed framework's native ar.round is 'rne'", err)
        e = self.engaged[0]
        self.assertEqual((e["category"], e["framework_check"]), ("framework", "mismatch"))
        # never skipped by ALLOW
        G.reset()
        with mock.patch.dict(os.environ, {G.ALLOW_ENV: "1"}):
            ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertIn("numerics: built with ar_round", err)
        # no declaration = unverifiable = refused; no numerics in mk_guard.json = nothing to compare
        ks2 = self.desc_ks(native={}, numerics={"ar_round": "trunc"})
        self.assertFalse(self.admit(ks2, new_tensors(), desc=mimo_desc(bt=140001))[0])
        ks3 = self.desc_ks(native={}, numerics=NO_NUMERICS)
        self.assertTrue(self.admit(ks3, new_tensors(), desc=mimo_desc(bt=140001))[0])

    def test_spec_problems(self):
        ks = self.desc_ks(numerics={"ar_bits": 3})
        ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertIn("numerics.ar_bits: no shim NATIVE declaration", err)
        for edit, want in ((lambda d: d["desc"].update(abi="mk.desc/9"), "desc.abi 'mk.desc/9'"),
                           (lambda d: d["desc"]["shim"].update(file="../outside.py"), "is not a file inside kernel_src"),
                           (lambda d: d["desc"]["shim"].update(family="other"), "FAMILY 'mimo_v2.full_moe' != "),
                           (lambda d: d["desc"].update(spec="nope.json"), "nope.json missing")):
            ks = self.desc_ks()
            self.edit(os.path.join(ks, "mk_guard.json"), edit)
            self.installed(NEW)
            ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
            self.assertFalse(ok, want)
            self.assertIn("REFUSED spec", err)
            self.assertIn(want, err)
        # a shim that fails to load
        ks = self.desc_ks()
        with open(os.path.join(ks, SHIM_FILE), "a") as fh:
            fh.write("raise RuntimeError('broken shim')\n")
        G.reset()
        ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertIn("could not be loaded (RuntimeError: broken shim)", err)


class DescLayoutTest(DescGuardBase):
    def setUp(self):
        super().setUp()
        self.ks = self.desc_ks()
        self.installed(NEW)

    def refused(self, d, want, tensors=None):
        G.reset()
        ok, err = self.admit(self.ks, tensors or new_tensors(), desc=d)
        self.assertFalse(ok, want)
        self.assertIn("[mk_guard] REFUSED layout", err)
        self.assertIn(want, err)
        e = self.engaged[0]
        self.assertEqual(e["category"], "layout")
        self.assertTrue(e["reason"].startswith("layout: desc: ") or "; desc: " in e["reason"], e["reason"])
        self.assertTrue(e["desc"].startswith("desc: "), e["desc"])
        return err

    def test_negatives(self):
        self.refused(mimo_desc(bt=140001, k=FakeT("torch.float8_e4m3fn", (1000, 1, 192), (192, 192, 1), 1)),
                     "desc: cache.k.fmt 'fp8_e4m3' not supported by this build")
        self.refused(mimo_desc(bt=140001, k=FakeT("torch.float8_e4m3fnuz", (1000, 1, 192), (384, 384, 2), 1)),
                     "desc: cache.k: inner stride not contiguous")
        self.refused(mimo_desc(bt=140001, k_ptr=0x7f0000000000, v_ptr=0x7f0000000000), "K and V same buffer")
        self.refused(mimo_desc(table=FakeT("torch.int32", (49, 140004), (140001, 1), 4)),
                     "desc: index.kv.table: table row stride 140001 < needed 140004")
        self.refused(None, "desc: no descriptor passed")
        self.refused(lambda: 1 / 0, "desc: the descriptor could not be built (ZeroDivisionError")

    def test_bf16_only_spec(self):
        _w(os.path.join(self.ks, "mk_desc.json"), dict(DESC_SPEC, supports={"cache.k.fmt": ["bf16"]}))
        self.refused(mimo_desc(bt=140001), "desc: cache.k.fmt 'fp8_e4m3fnuz' not supported by this build (['bf16'])")

    def test_the_tensor_checks_still_run(self):
        # the descriptor is fine, the K pool is not what mk_kv_layout.json says: refused by the V3 check
        bad = new_tensors()
        bad["k_cache"] = FakeT("torch.float8_e4m3fnuz", (1000, 1, 192), (256, 192, 1), 1)
        G.reset()
        ok, err = self.admit(self.ks, bad, desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertIn("k_cache: stride [256, 192, 1], spec [192, 192, 1]", err)
        self.assertTrue(self.engaged[0]["desc"].startswith("ok "))

    def test_first_call_refusal_keeps_desc(self):
        G.reset()
        o = Owner(3)
        ok, _ = self.admit(self.ks, new_tensors(), owner=o, desc=mimo_desc(bt=140001))
        self.assertTrue(ok)
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            out = G.call(o, self.ks, lambda: 1 / 0, lambda: "native")
        self.assertEqual(out, "native")
        lines = G.parse_engagement(err.getvalue())["lines"]
        self.assertEqual(lines[-1]["event"], "refused")
        self.assertTrue(lines[-1]["desc"].startswith("ok "))


class DescBuiltTest(DescGuardBase):
    """Review fix (high): mk_guard.json frees the table row stride, so an admission needs the admitted layout's
    ``desc.variant`` built for this kernel_src (after init, or at the checks without init) -- an adapter that passes
    ``desc=`` but launches the entry module imported directly (the Contract's BT_STRIDE) is refused (layout)."""

    def setUp(self):
        super().setUp()
        self.ks = self.desc_ks()
        self.installed(NEW)

    def test_init_that_does_not_build_the_variant_is_refused(self):
        o = Owner(5)

        def init():
            o.state = "built without desc.variant"     # e.g. `import mk_entry as K` (BT_STRIDE 140004)
        d = mimo_desc(bt=140001)
        ok, err = self.admit(self.ks, new_tensors(), owner=o, desc=d, init=init)
        self.assertFalse(ok)
        self.assertIn("[mk_guard] REFUSED layout", err)
        self.assertIn(f"desc: layout {D.key_tag(d)} was not built through desc.variant", err)
        e = self.engaged[0]
        self.assertEqual((e["event"], e["category"], e["init"]), ("refused", "layout", "ok"))
        self.assertTrue(e["desc"].startswith(f"desc: layout {D.key_tag(d)} was not built"), e["desc"])
        self.assertFalse(hasattr(o, "state"))                  # what init added is discarded
        self.assertFalse(G.admit(o, self.ks, new_tensors(), desc=d))     # for good

    def test_variant_for_another_layout_or_kernel_src_does_not_count(self):
        _build(self.ks, mimo_desc(bt=140004))                  # the build-time layout, not the live one
        ok, err = self.admit(self.ks, new_tensors(), desc=mimo_desc(bt=140001), init=lambda: None)
        self.assertFalse(ok)
        self.assertIn("was not built through desc.variant", err)

    def test_without_init_the_variant_must_exist_at_the_checks(self):
        d = mimo_desc(bt=140001)
        ok, err = self.admit(self.ks, new_tensors(), desc=d, build=False)
        self.assertFalse(ok)
        self.assertIn("was not built through desc.variant", err)
        self.assertEqual(self.engaged[0]["category"], "layout")
        G.reset()
        _build(self.ks, d)
        ok, err = self.admit(self.ks, new_tensors(), desc=d, build=False)
        self.assertTrue(ok, err)
        self.assertEqual(self.engaged[0]["desc"], f"ok {D.key_tag(d)}")

    def test_collective_one_rank_unbuilt_refuses_every_rank(self):
        import threading
        sh = {"vals": [1, 1], "calls": [0, 0], "barrier": threading.Barrier(2)}
        d = mimo_desc(bt=140001)
        res = {}

        def rank(r):
            o = Owner(7)
            init = (lambda: _build(self.ks, d)) if r == 0 else (lambda: None)
            # rank 1 runs after rank 0 built the (process-wide) variant: use a second kernel_src copy for rank 1
            res[r] = G.admit(o, self.ks if r == 0 else self.ks1, new_tensors(), init=init,
                             group=FakeTPGroup(r, sh), desc=d)
        self.ks1 = os.path.join(self.d, "sgl1")
        shutil.copytree(self.ks, self.ks1)
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            ts = [threading.Thread(target=rank, args=(r,)) for r in (0, 1)]
            [t.start() for t in ts]
            [t.join(30) for t in ts]
        self.assertEqual(res, {0: False, 1: False})


class RelayoutTest(DescGuardBase):
    """Review fix (low): a layout met after admission goes through guard.relayout -- validate + build + variant
    check, agreed over the TP group; any failure refuses the instance for good on every rank, never raises."""

    def setUp(self):
        super().setUp()
        self.ks = self.desc_ks()
        self.installed(NEW)
        self.o = Owner(9)
        ok, err = self.admit(self.ks, new_tensors(), owner=self.o, desc=mimo_desc(bt=140001))
        self.assertTrue(ok, err)

    def relayout(self, d, build=None, owner=None, **kw):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ok = G.relayout(owner or self.o, self.ks, d, build or (lambda: _build(self.ks, d)), **kw)
        self.lines = G.parse_engagement(err.getvalue())["lines"]
        return ok, err.getvalue()

    def test_new_valid_layout_is_built_and_runs(self):
        d = mimo_desc(bt=140004)
        ok, _ = self.relayout(lambda: d)
        self.assertTrue(ok)
        self.assertIn((os.path.abspath(self.ks), D.key_tag(d)), D.variants())
        self.assertEqual(self.lines, [])
        self.assertTrue(G.admit(self.o, self.ks, new_tensors(), desc=d))     # still admitted

    def test_invalid_or_raising_describe_refuses_for_good(self):
        for d, want in ((mimo_desc(table=FakeT("torch.int32", (49, 140004), (140001, 1), 4)), "table row stride"),
                        (lambda: 1 / 0, "the descriptor could not be built (ZeroDivisionError")):
            G.reset()
            o = Owner(9)
            self.assertTrue(self.admit(self.ks, new_tensors(), owner=o, desc=mimo_desc(bt=140001))[0])
            ok, err = self.relayout(d, owner=o, build=lambda: self.fail("never built"))
            self.assertFalse(ok)
            self.assertIn("[mk_guard] REFUSED relayout", err)
            self.assertIn(want, err)
            self.assertEqual((self.lines[-1]["event"], self.lines[-1]["category"]), ("refused", "layout"))
            self.assertFalse(G.admit(o, self.ks, new_tensors(), desc=mimo_desc(bt=140001)))   # native for good
            self.assertFalse(self.relayout(mimo_desc(bt=140004), owner=o)[0])
            dec = G.status()["decisions"][-1]
            self.assertEqual((dec["phase"], dec["admitted"]), ("relayout", False))

    def test_build_failure_or_unbuilt_refuses_and_discards(self):
        d = mimo_desc(bt=140004)

        def bad():
            self.o.half = 1
            raise RuntimeError("PeerGroup failed")
        ok, err = self.relayout(d, build=bad)
        self.assertFalse(ok)
        self.assertIn("relayout build: RuntimeError: PeerGroup failed", err)
        self.assertEqual(self.lines[-1]["category"], "init")
        self.assertFalse(hasattr(self.o, "half"))
        G.reset()
        o = Owner(9)
        self.assertTrue(self.admit(self.ks, new_tensors(), owner=o, desc=mimo_desc(bt=140001))[0])
        ok, err = self.relayout(mimo_desc(bt=140002), owner=o, build=lambda: None)
        self.assertFalse(ok)
        self.assertIn("was not built through desc.variant", err)

    def test_capture_not_admitted_and_non_desc(self):
        with mock.patch.object(G, "_capturing", return_value=True):
            self.assertFalse(self.relayout(mimo_desc(bt=140004))[0])
        self.assertTrue(G.admit(self.o, self.ks, new_tensors(), desc=mimo_desc(bt=140001)))   # not cached
        self.assertFalse(self.relayout(mimo_desc(bt=140004), owner=Owner(9))[0])     # never admitted
        shutil.rmtree(os.path.join(self.d, "sgl"))
        ks = self.sgl_ks()          # a V3 kernel: no relayout
        G.reset()
        self.installed(OLD)
        o = Owner(9)
        self.assertTrue(GuardBase.admit(self, ks, sgl_tensors(), owner=o)[0])
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(G.relayout(o, ks, mimo_desc(bt=140004), lambda: None))
        self.assertNotIn("_mk_guard_desc", o.__dict__)

    def test_collective_one_rank_invalid_refuses_every_rank(self):
        import contextlib
        import io
        import threading
        sh = {"vals": [1, 1], "calls": [0, 0], "barrier": threading.Barrier(2)}
        owners = {0: Owner(9), 1: Owner(9)}
        res = {}
        with contextlib.redirect_stderr(io.StringIO()):
            for r in (0, 1):
                self.assertTrue(G.admit(owners[r], self.ks, new_tensors(), desc=mimo_desc(bt=140001),
                                        init=lambda: _build(self.ks, mimo_desc(bt=140001))))

            def rank(r):
                d = mimo_desc(bt=140004) if r == 0 else mimo_desc(
                    table=FakeT("torch.int32", (49, 140004), (140001, 1), 4))
                res[r] = G.relayout(owners[r], self.ks, d, lambda: _build(self.ks, d), group=FakeTPGroup(r, sh))
            ts = [threading.Thread(target=rank, args=(r,)) for r in (0, 1)]
            [t.start() for t in ts]
            [t.join(30) for t in ts]
        self.assertEqual(res, {0: False, 1: False})
        self.assertNotIn((os.path.abspath(self.ks), D.key_tag(mimo_desc(bt=140004))), D.variants())   # never built
        self.assertEqual(sh["calls"], [1, 1])


class RelayoutLayer:
    """A desc adapter on a thread TP rank: admit (init = variant + PeerGroup on the TP group) for the first layout,
    ``guard.relayout`` for a later one -- whose build, like the retrofitted MiMo adapter's ``_mk_state``, builds the
    variant and a NEW PeerGroup (``all_gather_object`` on the same group) -- then ``guard.call``."""
    KS = HOST = None
    LOCK = None
    BUILD_FAIL = {}         # rank -> exception raised by the relayout build BEFORE its PeerGroup
    BUILD_FAIL_AFTER = {}   # rank -> exception raised by the relayout build AFTER its PeerGroup
    RUN_FAIL = {}           # rank -> exception raised by the first kernel call on the relayout variant
    INPLACE = False         # True: the build adds its state IN PLACE (``states[key] = pg``, the real MiMo adapter)

    def __init__(self, group):
        self.layer_id, self.group, self.states, self.fp = 9, group, {}, None

    def _state(self, d, relay):
        r = self.group.rank()
        with RelayoutLayer.LOCK:
            _build(RelayoutLayer.KS, d)
        if relay and r in RelayoutLayer.BUILD_FAIL:
            raise RelayoutLayer.BUILD_FAIL[r]
        pg = RelayoutLayer.HOST.PeerGroup(rank=r, world_size=self.group.size(), device="cpu", buffers={"p": 64},
                                          group=self.group)
        if relay and r in RelayoutLayer.BUILD_FAIL_AFTER:
            raise RelayoutLayer.BUILD_FAIL_AFTER[r]
        if RelayoutLayer.INPLACE:
            self.states[D.key_tag(d)] = pg
        else:
            self.states = dict(self.states, **{D.key_tag(d): pg})

    def _run(self, tag, relay):
        if relay and self.group.rank() in RelayoutLayer.RUN_FAIL:
            raise RelayoutLayer.RUN_FAIL[self.group.rank()]
        return ["kernel", tag]

    def forward(self, d):
        ks, tag, native = RelayoutLayer.KS, D.key_tag(d), "native"
        if self.fp is None:
            if not G.admit(self, ks, new_tensors(), init=lambda: self._state(d, False), group=lambda: self.group,
                           desc=d):
                return native
            self.fp = tag
        elif self.fp != tag:
            if not G.relayout(self, ks, lambda: d, lambda: self._state(d, True), group=lambda: self.group):
                return native
            self.fp = tag
        elif not G.admit(self, ks, new_tensors(), desc=d):
            return native
        return G.call(self, ks, lambda: self._run(tag, tag != self.first), lambda: native)


class RelayoutCollectiveTest(W5.HostBase):
    """Cross-review fix (high): ``guard.relayout`` has admit's init rules -- the build's collectives on the TP group
    are interposed (a rank failing before its PeerGroup exchange never meets the others' all_gather_object: every
    rank native, no hang, every rank the same collective sequence), the PeerGroups a refused relayout built are
    closed, and the new variant's first call runs under the agreed first-call refusal rule."""

    D1, D2 = mimo_desc(bt=140001), mimo_desc(bt=140004)

    def setUp(self):
        super().setUp()
        import threading
        self.ks = DescGuardBase.desc_ks(self)
        self.installed(NEW)
        RelayoutLayer.KS, RelayoutLayer.LOCK = self.ks, threading.Lock()
        RelayoutLayer.BUILD_FAIL, RelayoutLayer.BUILD_FAIL_AFTER, RelayoutLayer.RUN_FAIL = {}, {}, {}
        RelayoutLayer.INPLACE = False
        self.addCleanup(setattr, RelayoutLayer, "INPLACE", False)
        self.host = RelayoutLayer.HOST = self.load_host(W5.fake_dist())
        self.addCleanup(lambda: [x.close() for x in self.host.live_groups()])

    def run_ranks(self, world):
        """Per rank: two calls on D1 (admit), three on D2 (relayout)."""
        seq = [self.D1, self.D1, self.D2, self.D2, self.D2]

        def make(g):
            lay = RelayoutLayer(g)
            lay.first = D.key_tag(self.D1)
            return lay
        slots = W5.Slots(world, 10)
        layers = [make(W5.SlotGroup(r, slots)) for r in range(world)]
        outs, errs = [None] * world, []

        def go(r):
            try:
                outs[r] = [layers[r].forward(d) for d in seq]
            except BaseException as e:  # noqa: BLE001
                errs.append((r, e))
                slots.b.abort()
        import contextlib
        import io
        import threading
        import time
        err = io.StringIO()
        t0 = time.monotonic()
        with contextlib.redirect_stderr(err):
            ts = [threading.Thread(target=go, args=(r,)) for r in range(world)]
            [t.start() for t in ts]
            [t.join(30) for t in ts]
        self.assertFalse(any(t.is_alive() for t in ts), "a rank hung")
        self.assertEqual(errs, [])
        self.assertEqual(slots.mismatch, [])                         # every collective paired with its own kind
        self.assertTrue(all(lg == slots.log[0] for lg in slots.log), slots.log)   # same sequence on every rank
        self.assertLess(time.monotonic() - t0, 10)
        return outs, layers, err.getvalue(), slots

    def relayout_decs(self):
        return {d["rank"]: d for d in G.status()["decisions"] if d.get("phase") == "relayout"}

    K1, K2 = ["kernel", D.key_tag(D1)], ["kernel", D.key_tag(D2)]
    # admit: checks, pre-check, gather, init, first call; then the D1 call (no collective)
    ADMIT = ["min", "min", "gather", "min", "min"]

    def test_control_all_ranks_relayout_and_run(self):
        outs, layers, err, slots = self.run_ranks(4)
        self.assertEqual(outs, [[self.K1, self.K1, self.K2, self.K2, self.K2]] * 4)
        # relayout: a new layout, pre-check, gather, the build's agreement, the new variant's first call
        self.assertEqual(slots.log[0], self.ADMIT + ["min", "min", "gather", "min", "min"])
        self.assertEqual(slots.gathers, [2] * 4)
        self.assertEqual(len(self.host.live_groups()), 8)
        self.assertEqual(self.relayout_decs(), {})
        self.assertEqual(G.parse_engagement(err)["verdict"], "engaged")

    def test_one_rank_failing_before_the_exchange_every_rank_native_no_hang(self):
        for world, bad in ((2, 1), (4, 2)):
            with self.subTest(world=world):
                G.reset()
                for x in self.host.live_groups():
                    x.close()
                RelayoutLayer.BUILD_FAIL = {bad: MemoryError("HIP out of memory before the PeerGroup")}
                outs, layers, err, slots = self.run_ranks(world)
                self.assertEqual(outs, [[self.K1, self.K1, "native", "native", "native"]] * world)
                # a new layout, then the failing rank's build agreement paired with the others' pre-check
                self.assertEqual(slots.log[0], self.ADMIT + ["min", "min"])
                self.assertEqual(slots.gathers, [1] * world)            # nobody entered the relayout's exchange
                ds = self.relayout_decs()
                self.assertEqual(ds[bad]["engagement"]["category"], "init")
                self.assertIn("relayout build: MemoryError", ds[bad]["init_error"])
                for r in set(range(world)) - {bad}:
                    self.assertTrue(ds[r]["aborted_by_peer"], ds[r])
                    self.assertEqual(ds[r]["engagement"]["category"], "peer")
                    self.assertIn("before this rank's all_gather_object", ds[r]["peer_error"])
                self.assertEqual(len(self.host.live_groups()), world)  # only admit's groups (held by the layers)
                self.assertEqual(self.hip.n["open"] - self.hip.n["close"], world * (world - 1) * 2)

    def test_without_interposition_the_relayout_build_mismatches(self):
        """The hazard: with nothing interposed the failing rank's agreement meets the others' gather."""
        RelayoutLayer.BUILD_FAIL = {1: MemoryError("boom")}
        with mock.patch.object(G, "COLLECTIVES", ()):
            with self.assertRaises(AssertionError):
                self.run_ranks(2)

    def test_failure_after_the_exchange_closes_the_new_groups(self):
        RelayoutLayer.BUILD_FAIL_AFTER = {1: RuntimeError("launcher build failed")}
        outs, layers, err, slots = self.run_ranks(2)
        self.assertEqual(outs, [[self.K1, self.K1, "native", "native", "native"]] * 2)
        self.assertEqual(slots.log[0], self.ADMIT + ["min", "min", "gather", "min"])
        ds = self.relayout_decs()
        self.assertEqual({r: ds[r]["groups_closed"] for r in (0, 1)}, {0: 1, 1: 1})
        self.assertEqual([ds[r]["engagement"]["category"] for r in (0, 1)], ["peer", "init"])
        live = self.host.live_groups()
        self.assertEqual(len(live), 2)                                 # admit's groups stay (the layers hold them)
        self.assertEqual({id(x) for x in live}, {id(lay.states[D.key_tag(self.D1)]) for lay in layers})
        self.assertTrue(all(set(lay.states) == {D.key_tag(self.D1)} for lay in layers))   # build's state discarded

    def test_first_call_after_relayout_failing_refuses_every_rank(self):
        self.first_call_case()

    def first_call_case(self):
        RelayoutLayer.RUN_FAIL = {0: RuntimeError("DSLCompileError on the new variant")}
        outs, layers, err, slots = self.run_ranks(2)
        self.assertEqual(outs, [[self.K1, self.K1, "native", "native", "native"]] * 2)
        # relayout ok, then the first call's agreement and the release barrier
        self.assertEqual(slots.log[0], self.ADMIT + ["min", "min", "gather", "min", "min", "min"])
        ds = self.relayout_decs()
        self.assertEqual({r: (ds[r]["first_call"], ds[r]["admitted"]) for r in (0, 1)},
                         {0: (True, False), 1: (True, False)})
        self.assertIn("first call: RuntimeError: DSLCompileError", ds[0]["init_error"])
        self.assertIn("another TP rank refused", ds[1]["peer_error"])
        self.assertEqual({r: ds[r]["groups_closed"] for r in (0, 1)}, {0: 1, 1: 1})
        self.assertEqual(len(self.host.live_groups()), 2)
        self.assertEqual(G.parse_engagement(err)["verdict"], "refused")
        return outs, layers, ds

    def test_inplace_state_failure_after_the_exchange_closes_the_new_groups(self):
        """Round-2 review (medium): the build adds its PeerGroup IN PLACE to an existing dict attribute (the real
        MiMo adapter's ``self._mk_states[key] = ...``): the entry is undone and the new group closed on every rank."""
        RelayoutLayer.INPLACE = True
        RelayoutLayer.BUILD_FAIL_AFTER = {1: RuntimeError("launcher build failed")}
        outs, layers, err, slots = self.run_ranks(2)
        self.assertEqual(outs, [[self.K1, self.K1, "native", "native", "native"]] * 2)
        self.assertEqual(slots.log[0], self.ADMIT + ["min", "min", "gather", "min"])
        ds = self.relayout_decs()
        self.assertEqual({r: (ds[r]["groups_closed"], ds[r].get("groups_kept")) for r in (0, 1)},
                         {0: (1, None), 1: (1, None)})
        self.assertTrue(all(set(lay.states) == {D.key_tag(self.D1)} for lay in layers))   # in-place entry undone
        self.assertIn(f"states[{D.key_tag(self.D2)!r}]", ds[0]["init_discarded"])
        live = self.host.live_groups()
        self.assertEqual({id(x) for x in live}, {id(lay.states[D.key_tag(self.D1)]) for lay in layers})

    def test_first_call_after_relayout_failing_inplace(self):
        RelayoutLayer.INPLACE = True
        outs, layers, ds = self.first_call_case()
        self.assertEqual({r: ds[r].get("groups_kept") for r in (0, 1)}, {0: None, 1: None})
        self.assertTrue(all(set(lay.states) == {D.key_tag(self.D1)} for lay in layers))


_GLOO_RELAYOUT = r'''
import json, os, sys, time
from datetime import timedelta
from importlib import metadata
sys.path[:0] = [os.environ["MK_T_TESTS"]]
import torch
import torch.distributed as dist
import test_desc_guard as DG
G, D = DG.G, DG.D
metadata.version = lambda name: DG.NEW
rank, world = int(os.environ["MK_T_RANK"]), int(os.environ["MK_T_WORLD"])
dist.init_process_group("gloo", init_method="file://" + os.environ["MK_T_STORE"], rank=rank, world_size=world,
                        timeout=timedelta(seconds=int(os.environ["MK_T_TIMEOUT"])))
tp = dist.new_group(list(range(world)), backend="gloo")
FAIL, KS = int(os.environ["MK_T_FAIL"]), os.environ["MK_T_KS"]


class Layer:
    layer_id = 9

    def __init__(self):
        self.states, self.fp = {}, None

    def state(self, d, relay):
        DG._build(KS, d)
        if relay and rank == FAIL:
            raise MemoryError("HIP out of memory before the relayout PeerGroup exchange")
        out = [None] * world
        dist.all_gather_object(out, {"rank": rank}, group=tp)       # the new PeerGroup's handle exchange
        self.states = dict(self.states, **{D.key_tag(d): [o["rank"] for o in out]})

    def forward(self, d):
        tag = D.key_tag(d)
        if self.fp is None:
            if not G.admit(self, KS, DG.new_tensors(), init=lambda: self.state(d, False), group=tp, desc=d):
                return "native"
        elif self.fp != tag:
            if not G.relayout(self, KS, lambda: d, lambda: self.state(d, True), group=tp):
                return "native"
        elif not G.admit(self, KS, DG.new_tensors(), desc=d):
            return "native"
        self.fp = tag
        return G.call(self, KS, lambda: ["kernel", tag, self.states[tag]], lambda: "native")


d1, d2 = DG.mimo_desc(bt=140001), DG.mimo_desc(bt=140004)
lay = Layer()
outs = [lay.forward(d) for d in (d1, d1)]
t0 = time.monotonic()
outs += [lay.forward(d) for d in (d2, d2, d2)]
secs = time.monotonic() - t0
rel = [x for x in G.status()["decisions"] if x.get("phase") == "relayout"]
print("RESULT " + json.dumps({"outs": outs, "secs": secs, "tags": [D.key_tag(d1), D.key_tag(d2)],
                              "category": rel[-1]["engagement"]["category"] if rel else None,
                              "restored": not hasattr(dist.all_gather_object, "_mk_guard_interposer")}), flush=True)
dist.barrier(group=tp)
dist.destroy_process_group()
'''


@unittest.skipIf(W5._torch is None, "torch not installed (container suites run this)")
class GlooRelayoutTest(DescGuardBase):
    """Four real gloo ranks: rank 1's relayout build raises before the all_gather_object the others enter."""

    TIMEOUT = 30

    def setUp(self):
        super().setUp()
        self.ks = self.desc_ks()

    def run_ranks(self, fail):
        import subprocess
        script = os.path.join(self.d, "gloo_relayout.py")
        with open(script, "w") as fh:
            fh.write(_GLOO_RELAYOUT)
        env = dict(os.environ, MK_T_TESTS=_TESTS, MK_T_KS=self.ks, MK_T_STORE=os.path.join(self.d, f"store_{fail}"),
                   MK_T_FAIL=str(fail), MK_T_WORLD="4", MK_T_TIMEOUT=str(self.TIMEOUT), PYTHONDONTWRITEBYTECODE="1",
                   HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(k, None)
        ps = [subprocess.Popen([sys.executable, script], env=dict(env, MK_T_RANK=str(r)), text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE) for r in range(4)]
        res = []
        try:
            for p in ps:
                out, err = p.communicate(timeout=180)
                self.assertEqual(p.returncode, 0, err[-3000:])
                res.append(json.loads(out.split("RESULT ", 1)[1]))
        finally:
            for p in ps:
                if p.poll() is None:
                    p.kill()
        return res

    def test_rank1_relayout_build_fails_before_the_exchange_every_rank_native_fast(self):
        res = self.run_ranks(fail=1)
        t1 = res[0]["tags"][0]
        self.assertEqual([r["outs"] for r in res], [[["kernel", t1, [0, 1, 2, 3]]] * 2 + ["native"] * 3] * 4)
        self.assertEqual([r["category"] for r in res], ["peer", "init", "peer", "peer"])
        self.assertTrue(all(r["restored"] for r in res))
        self.assertLess(max(r["secs"] for r in res), self.TIMEOUT / 2)

    def test_control_all_ranks_relayout_engaged(self):
        res = self.run_ranks(fail=-1)
        t1, t2 = res[0]["tags"]
        self.assertEqual([r["outs"] for r in res],
                         [[["kernel", t1, [0, 1, 2, 3]]] * 2 + [["kernel", t2, [0, 1, 2, 3]]] * 3] * 4)
        self.assertEqual([r["category"] for r in res], [None] * 4)


class NumericsRequiredTest(DescGuardBase):
    """Review fix (medium): a desc kernel whose shim declares NATIVE.ar.round must record the build's ar_round
    (unless the build is single-rank), else the comparison would be skipped silently."""

    def test_missing_ar_round_is_a_spec_problem(self):
        ks = self.desc_ks(numerics=NO_NUMERICS)
        self.installed(NEW)
        ok, err = self.admit(ks, new_tensors(), desc=mimo_desc(bt=140001))
        self.assertFalse(ok)
        self.assertIn("REFUSED spec", err)
        self.assertIn("numerics.ar_round missing: the shim declares NATIVE.ar.round 'trunc'", err)
        ks = self.desc_ks(numerics=NO_NUMERICS, spec=dict(DESC_SPEC, supports=dict(DESC_SPEC["supports"],
                                                                                  tp_world=[1])))
        d = mimo_desc(bt=140001)
        d["tp_world"] = 1
        ok, err = self.admit(ks, new_tensors(), desc=d)
        self.assertTrue(ok, err)


class OldPathUnchangedTest(GuardBase):
    def test_no_desc_key_no_desc_field(self):
        ks = self.sgl_ks()
        self.installed(OLD)
        ok, err = self.admit(ks, sgl_tensors())
        self.assertTrue(ok, err)
        self.assertEqual(list(self.engaged[0]), list(G.ENGAGE_KEYS))
        dec = G.status()["decisions"][-1]
        self.assertNotIn("desc", dec)
        self.assertNotIn("numerics", G.status()["framework"][os.path.abspath(ks)])
        self.assertNotIn("desc", G.load_spec(ks))
        # a descriptor passed to a kernel without the desc key is a misconfiguration: refused (layout)
        G.reset()
        ok, err = self.admit(ks, sgl_tensors(), desc=mimo_desc())
        self.assertFalse(ok)
        self.assertIn("desc: the adapter passed a descriptor but mk_guard.json has no desc key", err)
        self.assertEqual(list(self.engaged[0]), list(G.ENGAGE_KEYS))

    def test_shared_guard_loaded_by_path_finds_desc(self):
        """fuse_gate loads the shared guard standalone (no package): the desc helpers load desc.py by path."""
        import importlib.util
        path = os.path.join(os.path.dirname(_TESTS), "runtime", "mk_runtime", "guard.py")
        spec = importlib.util.spec_from_file_location("_mk_guard_test_standalone", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod._desc_mod().ABI, "mk.desc/1")


if __name__ == "__main__":
    unittest.main()
