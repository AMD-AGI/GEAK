"""CPU tests of mk_runtime.guard (V3: framework stamp + runtime KV layout self-check) and of fuse_gate's guard spec
writer / record, on duck-typed tensors with the real SGLang MiMo full_moe and vLLM DSv4 csa_moe specs."""

import contextlib
import importlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS = os.path.join(_LAYER, "scripts")
_RUNTIME = os.path.join(_LAYER, "runtime")
for p in (_SCRIPTS, _RUNTIME):
    if p not in sys.path:
        sys.path.insert(0, p)

import fuse_gate as FG  # noqa: E402
from mk_runtime import guard as G  # noqa: E402

SGL_FW = {"name": "sglang", "commit": "d33d81fa9a", "src_commit": "22e1cb6d98476a936dad7e7e336b0d59f5055cbe",
          "image_digest": "sha256:2a5de3284b645fb0a7d92fbed57a630b7172f525b84fb7fe73bf3b44935a106d",
          "version": "0.5.23.dev20261115+gd33d81fa9a"}
VLLM_FW = {"name": "vllm", "commit": "5d35ce393", "src_commit": "f09d5e30c35862c19a17dd1706147d29d1f7c4f4",
           "image_digest": "sha256:0c030ba9e2e5fd2f45f2a048a1c8bb239d9674b63297166b79e258b4ce65c6cc",
           "version": "0.32.1rc1.dev602+g5d35ce393.rocm100"}
SGL_LAYOUT = {"kv_strides": {"page": 192, "head": 192, "pos": 0, "v_offset": 0}, "kv_fmt": "fp8_e4m3fnuz",
              "kv_heads": 1, "qk": 192, "v": 128, "block_size": 1, "v_strides": {"page": 128, "head": 128, "pos": 0}}
SGL_ATTN_TEMPLATE = {"op": "decode_attention", "deploy": {"kv_cache_stride": [192, 192, 1], "v_cache_stride": [128, 128, 1],
                                                          "block_table_stride": 140004, "block_size": 1},
                     "op_params": {"bt_rows": "req_pool", "bt_stride": 140004}}
DSV4_CACHES = [
    {"key": "model.layers.4.attn", "path": "attn", "block_size": 256, "page_shape": [64, 584], "page_dtype": "uint8",
     "kv_cache_dtype": "torch.uint8", "value_format": "bytes:fp8_ds_mla", "tokens_per_entry": 4},
    {"key": "model.layers.4.attn.indexer.k_cache", "path": "attn.indexer.k_cache", "block_size": 256,
     "page_shape": [64, 132], "page_dtype": "uint8", "kv_cache_dtype": "torch.uint8", "value_format": "fp8_e4m3fnuz",
     "tokens_per_entry": 4},
    {"key": "model.layers.4.attn.indexer.compressor.state_cache", "path": "attn.indexer.compressor.state_cache",
     "block_size": 4, "page_shape": [4, 512], "page_dtype": "float32", "kv_cache_dtype": "torch.float32",
     "value_format": "fp32", "tokens_per_entry": 1},
    {"key": "model.layers.4.attn.swa_cache", "path": "attn.swa_cache_layer", "block_size": 64, "page_shape": [64, 584],
     "page_dtype": "uint8", "kv_cache_dtype": "torch.uint8", "value_format": "bytes:fp8_ds_mla", "tokens_per_entry": 1},
    {"key": "model.layers.4.attn.compressor.state_cache", "path": "attn.compressor.state_cache", "block_size": 4,
     "page_shape": [4, 2048], "page_dtype": "float32", "kv_cache_dtype": "torch.float32", "value_format": "fp32",
     "tokens_per_entry": 1}]
# vLLM's page_size_bytes (padded pages): the server's stride(0) in elements
DSV4_PAGE_BYTES = {"attn": 37440, "attn.indexer.k_cache": 8640, "attn.indexer.compressor.state_cache": 8640,
                   "attn.swa_cache_layer": 37440, "attn.compressor.state_cache": 32832}


class FakeT:
    """The tensor metadata the guard reads."""

    def __init__(self, dtype, shape, stride, es, ptr=0x7f0000000000):
        self.dtype, self.shape, self._stride, self._es, self._ptr = dtype, tuple(shape), tuple(stride), es, ptr

    def stride(self):
        return self._stride

    def element_size(self):
        return self._es

    def data_ptr(self):
        return self._ptr

    def dim(self):
        return len(self.shape)


def sgl_tensors(rows=1000, k_ptr=0x7f0000000000, v_ptr=0x7f1000000000):
    return {"k_cache": FakeT("torch.float8_e4m3fnuz", (rows, 1, 192), (192, 192, 1), 1, k_ptr),
            "v_cache": FakeT("torch.float8_e4m3fnuz", (rows, 1, 128), (128, 128, 1), 1, v_ptr),
            "req_to_token": FakeT("torch.int32", (49, 140004), (140004, 1), 4, 0x7f2000000000)}


def dsv4_tensors(pages=33, padded=True):
    out = {}
    for i, c in enumerate(DSV4_CACHES):
        es = 4 if c["page_dtype"] == "float32" else 1
        inner = c["page_shape"][1]
        s0 = DSV4_PAGE_BYTES[c["path"]] // es if padded else c["page_shape"][0] * inner
        out[c["path"]] = FakeT(f"torch.{c['page_dtype']}", [pages] + c["page_shape"], (s0, inner, 1), es,
                               0x7f0000000000 + i * (1 << 32))
    return out


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def _r(path):
    with open(path) as fh:
        return json.load(fh)


class Owner:
    def __init__(self, lid=0):
        self.layer_id = lid


class GuardBase(unittest.TestCase):
    def setUp(self):
        G.reset()
        self.d = tempfile.mkdtemp(prefix="mk_guard_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.addCleanup(G.reset)
        env = {k: v for k, v in os.environ.items() if k not in (G.ALLOW_ENV, G.STRICT_ENV, G.REPORT_ENV)}
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def installed(self, version):
        """Patch importlib.metadata.version: the installed framework is ``version`` (None: not installed)."""
        from importlib import metadata

        def fake(name):
            if version is None:
                raise metadata.PackageNotFoundError(name)
            return version
        p = mock.patch.object(metadata, "version", side_effect=fake)
        p.start()
        self.addCleanup(p.stop)

    def task(self, name, fw, caches=None, layout=None, template=None):
        """A layer task dir (meta.json + facts/kv.json) and a contract; returns (task, contract)."""
        t = os.path.join(self.d, name, "task")
        _w(os.path.join(t, "meta.json"), {"framework": fw})
        _w(os.path.join(t, "facts", "kv.json"), {"caches": caches or []})
        c = os.path.join(self.d, name, "contract")
        stages = []
        if layout is not None:
            stages.append({"id": "attn", "inputs": [], "outputs": [], "template": template,
                           "kv_write": {"layout": layout, "numerics": {"tol": 0.125}}})
        _w(os.path.join(c, "stages.json"), {"layer_kind": name, "stages": stages})
        return t, c

    def sgl_ks(self):
        t, c = self.task("sgl", SGL_FW, layout=SGL_LAYOUT, template=SGL_ATTN_TEMPLATE)
        ks = os.path.join(self.d, "sgl", "ws", "kernel_src")
        os.makedirs(ks)
        for f in ("meta.json",):
            shutil.copy(os.path.join(t, f), os.path.join(self.d, "sgl", "ws", f))
        shutil.copytree(os.path.join(t, "facts"), os.path.join(self.d, "sgl", "ws", "facts"))
        FG.write_kv_layout(os.path.join(self.d, "sgl", "ws"), c)
        FG.write_guard(os.path.join(self.d, "sgl", "ws"), c)
        return ks

    def dsv4_ks(self):
        t, c = self.task("dsv4", VLLM_FW, caches=DSV4_CACHES)
        ws = os.path.join(self.d, "dsv4", "ws")
        shutil.copytree(t, ws)
        FG.write_kv_layout(ws, c)
        FG.write_guard(ws, c)
        return os.path.join(ws, "kernel_src")

    def admit(self, ks, tensors, owner=None, **kw):
        """(admitted, stderr without the engagement lines); the engagement lines (U3.2) go to self.engaged."""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ok = G.admit(owner or Owner(), ks, tensors, **kw)
        text = err.getvalue()
        self.engaged = G.parse_engagement(text)["lines"]
        return ok, "".join(x for x in text.splitlines(True) if not x.startswith(G.ENGAGE_TAG + "{"))

    def edit(self, path, fn):
        d = _r(path)
        fn(d)
        _w(path, d)
        G.reset()


class ImportTest(unittest.TestCase):
    def test_pure_python_at_import(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import mk_runtime.guard; "
                "print(sorted(m for m in ('torch', 'flydsl') if m in sys.modules))")
        r = subprocess.run([sys.executable, "-c", code, _RUNTIME], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual(r.stdout.strip(), "[]")

    def test_commit_parity_with_freeze_plan(self):
        with open(os.path.join(_SCRIPTS, "freeze_plan.py")) as fh:
            self.assertIn(f'r"{G._VERSION_RE.pattern}"', fh.read())
        for v, c in (("0.32.1rc1.dev602+g5d35ce393.rocm100", "5d35ce393"),
                     ("0.5.23.dev20261115+gd33d81fa9a", "d33d81fa9a"),
                     ("0.5.23.dev144+g285579b62.d20261115", "285579b62"), ("3.8.0", None)):
            self.assertEqual(G._commit_of(v), c)
            m = re.search(r"\+g([0-9a-f]{7,40})", v)
            self.assertEqual(m.group(1) if m else None, c)


class FrameworkTest(GuardBase):
    def test_match_mismatch_unknown(self):
        ks = self.sgl_ks()
        self.installed(SGL_FW["version"])
        self.assertEqual(self.admit(ks, sgl_tensors()), (True, ""))
        G.reset()
        with mock.patch("importlib.metadata.version", return_value="0.5.23.dev20261126+g512127045d"):
            ok, err = self.admit(ks, sgl_tensors())
        self.assertFalse(ok)
        self.assertIn("[mk_guard] REFUSED framework", err)
        self.assertIn("installed sglang 0.5.23.dev20261126+g512127045d, built and checked for sglang "
                      "0.5.23.dev20261115+gd33d81fa9a", err)
        G.reset()
        from importlib import metadata
        # no dist metadata and no imported module to read __version__ from (a container may have imported sglang)
        with mock.patch.object(metadata, "version", side_effect=metadata.PackageNotFoundError("sglang")), \
                mock.patch.dict(sys.modules, {"sglang": None}):
            ok, err = self.admit(ks, sgl_tensors())
        self.assertFalse(ok)
        self.assertIn("version unknown", err)
        self.assertEqual(G.status()["framework"][os.path.abspath(ks)]["status"], "unknown")

    def test_module_version_fallback_and_commit_stamp(self):
        from importlib import metadata
        with mock.patch.object(metadata, "version", side_effect=metadata.PackageNotFoundError("x")), \
                mock.patch.dict(sys.modules, {"toyfw": type("M", (), {"__version__": "1.0+gabcdef12"})}):
            inst = G.installed_framework("toyfw")
        self.assertEqual((inst["version"], inst["commit"], inst["how"]), ("1.0+gabcdef12", "abcdef12", "toyfw.__version__"))
        self.assertEqual(G.check_framework({"name": "toyfw", "commit": "abcdef1"}, inst)["status"], "match")
        self.assertEqual(G.check_framework({"name": "toyfw", "commit": "abcdef9"}, inst)["status"], "mismatch")
        self.assertEqual(G.check_framework({}, inst)["status"], "no_stamp")
        # src_commit is never compared (a source checkout, not the installed package)
        self.assertEqual(G.check_framework(dict(SGL_FW, src_commit="0" * 40),
                                           {"version": SGL_FW["version"]})["status"], "match")

    def test_refusal_logged_once_over_calls_and_owners(self):
        ks = self.sgl_ks()
        self.installed("0.5.23.dev20261126+g512127045d")
        a, b = Owner(1), Owner(2)
        errs = [self.admit(ks, sgl_tensors(), o)[1] for o in (a, b, a, b)]
        self.assertEqual(sum(e.count("REFUSED framework") for e in errs), 1)
        self.assertEqual([d["owner"] for d in G.status()["decisions"]], ["Owner#1", "Owner#2"])   # cached after

    def test_allow_env_skips_only_the_framework(self):
        ks = self.sgl_ks()
        self.installed("0.5.23.dev20261126+g512127045d")
        for val, admitted in (("0", False), ("true", False), ("yes", False), ("1", True)):
            G.reset()
            with self.subTest(val=val), mock.patch.dict(os.environ, {G.ALLOW_ENV: val}):
                ok, err = self.admit(ks, sgl_tensors())
                self.assertEqual(ok, admitted, err)
                if admitted:
                    self.assertIn("framework check SKIPPED (MK_ALLOW_FRAMEWORK_MISMATCH=1)", err)
                    self.assertEqual(G.status()["framework"][os.path.abspath(ks)]["status"], "skipped")
                    self.assertEqual(G.status()["framework"][os.path.abspath(ks)]["would_be"], "mismatch")
        # the layout is never skipped
        G.reset()
        bad = sgl_tensors()
        bad["k_cache"] = FakeT("torch.float8_e4m3fnuz", (1000, 1, 192), (256, 192, 1), 1)
        with mock.patch.dict(os.environ, {G.ALLOW_ENV: "1"}):
            ok, err = self.admit(ks, bad)
        self.assertFalse(ok)
        self.assertIn("REFUSED layout", err)

    def test_strict_raises(self):
        ks = self.sgl_ks()
        self.installed("0.5.23.dev20261126+g512127045d")
        with mock.patch.dict(os.environ, {G.STRICT_ENV: "1"}), self.assertRaises(G.GuardRefusal), \
                contextlib.redirect_stderr(io.StringIO()):
            G.admit(Owner(), ks, sgl_tensors())

    def test_prepare_caches_the_process_verdict(self):
        ks = self.sgl_ks()
        self.installed(SGL_FW["version"])
        r = G.prepare(ks, ctx=None)
        self.assertEqual((r["framework"], r["problems"]), ("match", []))
        from importlib import metadata
        with mock.patch.object(metadata, "version", side_effect=AssertionError("not re-read")):
            self.assertEqual(self.admit(ks, sgl_tensors()), (True, ""))

    def test_report_file_per_rank(self):
        ks = self.sgl_ks()
        self.installed("0.5.23.dev20261126+g512127045d")
        rep = os.path.join(self.d, "rep")
        with mock.patch.dict(os.environ, {G.REPORT_ENV: rep, "RANK": "3"}):
            self.admit(ks, sgl_tensors())
        files = os.listdir(rep)
        self.assertEqual(files, [f"guard.rank3.pid{os.getpid()}.json"])
        d = _r(os.path.join(rep, files[0]))
        self.assertEqual(d["rank"], 3)
        self.assertEqual(d["decisions"][0]["framework"], "mismatch")
        self.assertFalse(d["decisions"][0]["admitted"])
        rt = FG.guard_runtime(os.path.join(self.d))  # not a gate_work layout: nothing
        self.assertEqual(rt, [])
        os.makedirs(os.path.join(self.d, "gw", "guard"))
        shutil.move(rep, os.path.join(self.d, "gw", "guard", "l1"))
        rt = FG.guard_runtime(os.path.join(self.d, "gw"))
        self.assertEqual([(x["leg"], x["rank"], x["admitted"], x["framework"]) for x in rt], [("l1", 3, False, "mismatch")])


    def test_a_new_check_drops_earlier_reports(self):
        """gpu_checks clears <gate_work>/guard: guard.runtime never mixes an earlier check's decisions in."""
        work = os.path.join(self.d, "gate_work")
        _w(os.path.join(work, "guard", "l1", "guard.rank0.pid1.json"),
           {"rank": 0, "decisions": [{"phase": "admit", "owner": "old", "admitted": False}]})
        _w(os.path.join(work, "keep.log"), {})
        self.assertEqual(len(FG.guard_runtime(work)), 1)
        seen = []

        def legs(unittest, fresh, done, *a):
            d, e = fresh("l1")
            seen.append(e["MK_GUARD_REPORT"])
            done(d, e)
            return {}, [], [], {}
        ws = os.path.join(self.d, "ws")
        os.makedirs(ws)
        with mock.patch.object(FG.SS, "_lock_cmd", lambda task: (["lock"], {})), \
                mock.patch.object(FG, "_gpu_legs", legs):
            FG.gpu_checks(ws, ws, "toy", [], "fuse", False, work)
        self.assertEqual(seen, [os.path.join(work, "guard", "l1")])
        self.assertEqual(FG.guard_runtime(work), [])
        self.assertTrue(os.path.isfile(os.path.join(work, "keep.log")))

class LayoutTest(GuardBase):
    def setUp(self):
        super().setUp()
        self.installed(SGL_FW["version"])
        self.ks = self.sgl_ks()

    def refused(self, tensors, needle):
        ok, err = self.admit(self.ks, tensors)
        self.assertFalse(ok, needle)
        self.assertIn("REFUSED", err)
        self.assertIn(needle, err)
        G.reset()

    def test_sglang_spec_written_from_the_contract(self):
        doc = _r(os.path.join(self.ks, "mk_guard.json"))
        self.assertEqual(doc["framework"], SGL_FW)
        self.assertTrue(doc["kv_split"])
        self.assertEqual(doc["kv_dims"], {"kv_heads": 1, "qk": 192, "v": 128})
        t = doc["tensors"]
        self.assertEqual(sorted(t), ["k_cache", "req_to_token", "v_cache"])
        self.assertEqual((t["k_cache"]["tail_shape"], t["k_cache"]["stride"]), ([1, 192], [192, 192, 1]))
        self.assertEqual((t["v_cache"]["tail_shape"], t["v_cache"]["stride"]), ([1, 128], [128, 128, 1]))
        self.assertEqual(t["req_to_token"]["stride"], [140004, 1])
        self.assertEqual(t["k_cache"]["dtype"], ["torch.float8_e4m3fnuz", "torch.uint8"])

    def test_untouched_admitted_uint8_view_too(self):
        self.assertEqual(self.admit(self.ks, sgl_tensors()), (True, ""))
        G.reset()
        t = sgl_tensors()
        t["k_cache"] = FakeT("torch.uint8", (1000, 1, 192), (192, 192, 1), 1)
        self.assertEqual(self.admit(self.ks, t), (True, ""))

    def test_each_tensor_property(self):
        for key, bad, needle in (
                ("k_cache", FakeT("torch.bfloat16", (9, 1, 192), (192, 192, 1), 2), "dtype torch.bfloat16"),
                ("k_cache", FakeT("torch.float8_e4m3fnuz", (9, 2, 192), (384, 192, 1), 1), "shape [9, 2, 192]"),
                ("k_cache", FakeT("torch.float8_e4m3fnuz", (9, 192), (192, 1), 1), "rank 2"),
                ("v_cache", FakeT("torch.float8_e4m3fnuz", (9, 1, 128), (256, 128, 1), 1), "v_strides.page 128"),
                ("req_to_token", FakeT("torch.int32", (49, 131076), (131076, 1), 4), "stride [131076, 1]"),
                ("req_to_token", FakeT("torch.int64", (49, 140004), (140004, 1), 8), "dtype torch.int64"),
                ("k_cache", FakeT("torch.float8_e4m3fnuz", (9, 1, 192), (192, 192, 1), 1, 0x7f0000000003), "aligned")):
            with self.subTest(needle=needle):
                t = sgl_tensors()
                t[key] = bad
                self.refused(t, needle)

    def test_missing_extra_unreadable(self):
        t = sgl_tensors()
        del t["req_to_token"]
        self.refused(t, "did not pass: ['req_to_token']")
        t = dict(sgl_tensors(), block_table=FakeT("torch.int32", (4, 8), (8, 1), 4))
        self.refused(t, "does not cover: ['block_table']")

        def boom():
            raise AttributeError("'MHATokenToKVPool' object has no attribute 'get_key_buffer'")
        self.refused(boom, "could not be read (AttributeError")

    def test_kv_split_needs_two_buffers(self):
        self.refused(sgl_tensors(v_ptr=0x7f0000000000), "are one buffer")

    def test_tensors_callable_evaluated_once(self):
        n = []
        o = Owner()

        def fn():
            n.append(1)
            return sgl_tensors()
        for _ in range(5):
            self.assertTrue(self.admit(self.ks, fn, o)[0])
        self.assertEqual(len(n), 1)

    def test_stride_edit_in_mk_kv_layout_refuses(self):
        """C3 (literal): one stride of mk_kv_layout.json changed -> refused (the tensors are unchanged)."""
        self.edit(os.path.join(self.ks, "mk_kv_layout.json"), lambda d: d["kv_strides"].update(page=320))
        ok, err = self.admit(self.ks, sgl_tensors())
        self.assertFalse(ok)
        self.assertIn("REFUSED", err)
        self.assertIn("kv_strides.page 320", err)
        for edit, needle in ((lambda d: d["v_strides"].update(page=256), "v_strides.page 256"),
                             (lambda d: d.update(kv_fmt="bf16"), "kv_fmt"),
                             (lambda d: d.update(block_size=16), "block_size"),
                             (lambda d: d.pop("v_strides"), "no v_strides")):
            self.setUp()
            with self.subTest(needle=needle):
                self.edit(os.path.join(self.ks, "mk_kv_layout.json"), edit)
                ok, err = self.admit(self.ks, sgl_tensors())
                self.assertFalse(ok, needle)
                self.assertIn(needle, err)

    def test_every_stride_edit_in_mk_kv_layout_refuses(self):
        """C3 literal, every field: head with one kv head, pos with block_size 1, v_offset of a split layout change
        no address the kernel forms, yet the kernel baked the recorded values in -> mk_kv_layout.json must still
        equal mk_guard.json kv_layout_record, else refused."""
        self.assertEqual(_r(os.path.join(self.ks, "mk_guard.json"))["kv_layout_record"],
                         {k: SGL_LAYOUT[k] for k in ("kv_strides", "v_strides", "block_size", "kv_fmt")})
        for key, f, val in (("kv_strides", "head", 96), ("kv_strides", "pos", 7), ("kv_strides", "v_offset", 4),
                            ("v_strides", "head", 64), ("v_strides", "pos", 3), ("kv_strides", "page", 320),
                            ("v_strides", "page", 256)):
            self.setUp()
            with self.subTest(field=f"{key}.{f}"):
                self.edit(os.path.join(self.ks, "mk_kv_layout.json"), lambda d: d[key].update({f: val}))
                ok, err = self.admit(self.ks, sgl_tensors())
                self.assertFalse(ok)
                self.assertIn(f"mk_kv_layout.json {key}.{f} {val} != the layout mk_guard.json records", err)

    def test_kv_layout_record_needed_and_never_edited(self):
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.pop("kv_layout_record"))
        self.refused(sgl_tensors(), "mk_guard.json has no kv_layout_record")
        self.setUp()
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d["kv_layout_record"]["kv_strides"].update(pos=1))
        self.refused(sgl_tensors(), "mk_kv_layout.json kv_strides.pos 0 != the layout mk_guard.json records (1)")

    def test_stride_edit_in_mk_guard_refuses(self):
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d["tensors"]["req_to_token"].update(stride=[140000, 1]))
        self.refused(sgl_tensors(), "stride [140004, 1], spec [140000, 1]")
        self.setUp()
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d["tensors"]["k_cache"].update(stride=[320, 192, 1]))
        ok, err = self.admit(self.ks, sgl_tensors())
        self.assertFalse(ok)
        self.assertIn("mk_kv_layout.json and mk_guard.json disagree", err)

    def test_no_spec_refuses(self):
        os.remove(os.path.join(self.ks, "mk_guard.json"))
        self.refused(sgl_tensors(), "mk_guard.json missing")

    def test_handback_support_json_must_agree(self):
        hb = os.path.dirname(self.ks)
        kvl = _r(os.path.join(self.ks, "mk_kv_layout.json"))
        tens = _r(os.path.join(self.ks, "mk_guard.json"))["tensors"]
        sup = {"phases": ["decode"], "framework": dict(SGL_FW),
               "kv_layout": dict({k: v for k, v in kvl.items() if k != "why"}, runtime_check=tens)}
        _w(os.path.join(hb, "support.json"), sup)
        G.reset()
        self.assertEqual(self.admit(self.ks, sgl_tensors()), (True, ""))
        G.reset()
        # the KF keys the guard does not read (e.g. tp / required_gpu_count) never change admission
        _w(os.path.join(hb, "support.json"), dict(sup, tp=[4], ep=[1], required_gpu_count=4))
        self.assertEqual(self.admit(self.ks, sgl_tensors()), (True, ""))
        G.reset()
        _w(os.path.join(hb, "support.json"), dict(sup, framework=dict(SGL_FW, version="0.5.23.dev20261126+g512127045d")))
        self.refused(sgl_tensors(), "support.json framework.version")
        kl = json.loads(json.dumps(sup["kv_layout"]))
        kl["kv_strides"]["page"] = 320
        _w(os.path.join(hb, "support.json"), dict(sup, kv_layout=kl))
        self.refused(sgl_tensors(), "support.json kv_layout.kv_strides")


class DerivedLayoutTest(unittest.TestCase):
    """The mapping kv_strides / v_strides / block_size -> tensors on other layouts."""

    def lay(self, **kw):
        d = {"kv_strides": {"page": 64, "head": 64, "pos": 16, "v_offset": 8}, "kv_fmt": "bf16", "block_size": 4}
        d.update(kw)
        return G.derived_layout(d, {"kv_dims": {"kv_heads": 1, "qk": 8, "v": 8}})

    def test_vllm_plain_page(self):
        d, p = self.lay()
        self.assertEqual(p, [])
        # [pages, block, heads, K|V row]: K at pos*16 + j, V at pos*16 + 8 + j
        self.assertEqual(G._layout_problems("kv", "kv", [3, 4, 1, 16], [64, 16, 64, 1], d, "tensor"), [])
        self.assertEqual(G._layout_problems("kv", "kv", [3, 1, 4, 16], [64, 64, 16, 1], d, "tensor"), [])
        # LHBNC-like: K / V outermost, page stride of the block axis is not 64
        got = G._layout_problems("kv", "kv", [2, 3, 4, 1, 8], [3 * 32, 32, 8, 8, 1], d, "tensor")
        self.assertTrue(any("page stride" in x for x in got), got)
        # block_size: positions per page
        got = G._layout_problems("kv", "kv", [3, 2, 1, 16], [64, 16, 64, 1], d, "tensor")
        self.assertTrue(any("block_size 4" in x for x in got), got)

    def test_missing_dims(self):
        d, p = G.derived_layout({"kv_strides": {"page": 1, "head": 1, "pos": 0, "v_offset": 0}, "kv_fmt": "bf16",
                                 "block_size": 1}, {})
        self.assertIsNone(d)
        self.assertTrue(any("kv_dims" in x for x in p))
        self.assertEqual(G.derived_layout({"cache": "contract", "why": "x"}, {}), (None, []))


class SharedPageAdmitTest(GuardBase):
    """admit on Contract layouts without a canonical shape (K and V share a page / x-packed K / MLA latent):
    mk_guard.json pins only the page stride (page_stride); the in-page offsets are the mk_kv_layout.json check."""
    LAYOUTS = {
        # vLLM GQA plain page [pages, block, heads, K|V]
        "shared": ({"kv_strides": {"page": 64, "head": 64, "pos": 16, "v_offset": 8}, "kv_fmt": "bf16",
                    "kv_heads": 1, "qk": 8, "v": 8, "block_size": 4},
                   ("torch.bfloat16", (3, 4, 1, 16), (64, 16, 64, 1), 2)),
        # vLLM ROCM_ATTN x-packed: K [qk/x, block, x] then V [v, block] at v_offset; the page viewed as
        # [pages, 4 chunks, block, x] (the block dim has stride pos)
        "xpacked": ({"kv_strides": {"page": 64, "head": 64, "pos": 4, "v_offset": 32, "x": 4, "x_stride": 16,
                                    "v_pos": 1, "v_dim": 4}, "kv_fmt": "bf16", "kv_heads": 1, "qk": 8, "v": 8,
                     "block_size": 4},
                    ("torch.bfloat16", (3, 4, 4, 4), (64, 16, 4, 1), 2)),
        # MLA latent cache [blocks, block_size, kv_lora + rope], v 0 (contract_draft.mla_kv_write_decl)
        "mla": ({"kv_strides": {"page": 9216, "head": 0, "pos": 576, "v_offset": 0}, "kv_fmt": "bf16",
                 "kv_heads": 1, "qk": 576, "v": 0, "block_size": 16},
                ("torch.bfloat16", (8, 16, 576), (9216, 576, 1), 2)),
    }

    def setUp(self):
        super().setUp()
        self.installed(VLLM_FW["version"])

    def ks(self, name, layout):
        t, c = self.task(name, VLLM_FW, layout=layout)
        ws = os.path.join(self.d, name, "ws")
        shutil.copytree(t, ws)
        FG.write_kv_layout(ws, c)
        FG.write_guard(ws, c)
        return os.path.join(ws, "kernel_src")

    def test_canonical_admitted_wrong_page_stride_refused(self):
        for name, (lay, (dt, shape, stride, es)) in self.LAYOUTS.items():
            with self.subTest(layout=name):
                ks = self.ks(name, lay)
                spec = _r(os.path.join(ks, "mk_guard.json"))["tensors"]["kv_cache"]
                self.assertEqual((spec["page_stride"], spec["role"]), (lay["kv_strides"]["page"], "kv"))
                self.assertNotIn("stride", spec)
                self.assertEqual(G.load_spec(ks)["problems"], [])
                self.assertEqual(self.admit(ks, {"kv_cache": FakeT(dt, shape, stride, es)}), (True, ""))
                G.reset()
                bad = (stride[0] * 2,) + tuple(stride[1:])
                ok, err = self.admit(ks, {"kv_cache": FakeT(dt, shape, bad, es)})
                self.assertFalse(ok)
                self.assertIn(f"page stride {bad[0]}, spec page_stride {stride[0]}", err)
                G.reset()

    def test_page_stride_edits_refuse(self):
        lay = self.LAYOUTS["shared"][0]
        dt, shape, stride, es = self.LAYOUTS["shared"][1]
        ks = self.ks("shared", lay)
        self.edit(os.path.join(ks, "mk_guard.json"), lambda d: d["tensors"]["kv_cache"].update(page_stride=128))
        ok, err = self.admit(ks, {"kv_cache": FakeT(dt, shape, stride, es)})
        self.assertFalse(ok)
        self.assertIn("mk_guard.json kv_cache page stride 128 != mk_kv_layout.json kv_strides.page 64", err)
        # a wrong in-page layout under the right page stride: the mk_kv_layout.json check
        G.reset()
        ks = self.ks("shared2", lay)
        ok, err = self.admit(ks, {"kv_cache": FakeT(dt, (3, 4, 1, 8), (64, 16, 64, 1), es)})
        self.assertFalse(ok)
        self.assertIn("kernel offsets not in the tensor", err)


class Dsv4Test(GuardBase):
    def setUp(self):
        super().setUp()
        self.installed(VLLM_FW["version"])
        self.ks = self.dsv4_ks()

    def test_spec_from_facts(self):
        doc = _r(os.path.join(self.ks, "mk_guard.json"))
        self.assertEqual(doc["framework"], VLLM_FW)
        self.assertEqual(doc["kv_layout_source"], "facts/kv.json")
        t = doc["tensors"]
        self.assertEqual(sorted(t), sorted(c["path"] for c in DSV4_CACHES))
        self.assertEqual((t["attn"]["stride"], t["attn"]["min_stride0"], t["attn"]["tail_shape"]),
                         ([None, 584, 1], 37376, [64, 584]))
        self.assertEqual((t["attn.compressor.state_cache"]["stride"], t["attn.compressor.state_cache"]["min_stride0"],
                          t["attn.compressor.state_cache"]["elem_bytes"]), ([None, 2048, 1], 8192, 4))
        self.assertEqual(_r(os.path.join(self.ks, "mk_kv_layout.json"))["cache"], "contract")

    def test_padded_and_plain_pages_admitted(self):
        self.assertEqual(self.admit(self.ks, dsv4_tensors(padded=True)), (True, ""))
        G.reset()
        self.assertEqual(self.admit(self.ks, dsv4_tensors(padded=False)), (True, ""))

    def test_refusals(self):
        for key, bad, needle in (
                ("attn", FakeT("torch.uint8", (33, 64, 576), (37440, 576, 1), 1), "shape [33, 64, 576]"),
                ("attn", FakeT("torch.uint8", (33, 64, 584), (37000, 584, 1), 1), "page stride 37000 < 37376"),
                ("attn.compressor.state_cache", FakeT("torch.bfloat16", (33, 4, 2048), (4104, 2048, 1), 2), "dtype"),
                ("attn.swa_cache_layer", FakeT("torch.uint8", (33, 584, 64), (37440, 1, 584), 1), "shape")):
            with self.subTest(needle=needle):
                t = dsv4_tensors()
                t[key] = bad
                ok, err = self.admit(self.ks, t)
                self.assertFalse(ok)
                self.assertIn(needle, err)
                G.reset()

    def test_stride_edit_in_mk_guard_refuses(self):
        """C3 for DSv4 (mk_kv_layout.json has no strides): one stride of mk_guard.json tensors changed -> refused."""
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d["tensors"]["attn"].update(stride=[None, 576, 1]))
        ok, err = self.admit(self.ks, dsv4_tensors())
        self.assertFalse(ok)
        self.assertIn("attn: stride [37440, 584, 1], spec [None, 576, 1]", err)

    def test_block_size_explicit(self):
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d["tensors"]["attn"].update(block_size=128))
        ok, err = self.admit(self.ks, dsv4_tensors())
        self.assertFalse(ok)
        self.assertIn("spec block_size 128", err)


class GateRecordTest(GuardBase):
    ADAPTER = '''import os
import sys
_KS = os.path.dirname(os.path.abspath(__file__))
{imp}
from toyfw.layer import ToyLayer as _Base


class MkToyLayer(_Base):
    def forward(self, x):
        if not {call}:
            return super().forward(x)
        return x

    def _mk_kv(self):
        return {{}}
'''

    def test_detects_the_call_forms(self):
        for imp, call, n in (("from mk_runtime import guard", "guard.admit(self, _KS, self._mk_kv)", 1),
                             ("from mk_runtime import guard as MG", "MG.admit(self, _KS, lambda: self._mk_kv())", 1),
                             ("import mk_runtime.guard as G", "G.admit(self, _KS, {})", 1),
                             ("from mk_runtime.guard import admit", "admit(self, _KS, self._mk_kv)", 1),
                             ("import os as guard", "True", 0)):
            with self.subTest(imp=imp):
                import ast
                lines, imports = FG._guard_calls(ast.parse(self.ADAPTER.format(imp=imp, call=call)))
                self.assertEqual(len(lines), n)
                self.assertEqual(imports, n == 1)

    def test_record_only(self):
        ks = self.sgl_ks()
        ws = os.path.dirname(ks)
        bind = {"file": "kernel_src/mk_adapter.py", "impl_attr": "MkToyLayer"}
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write(self.ADAPTER.format(imp="import os", call="True"))
        rec, w = FG.guard_record(ws, bind)
        self.assertEqual(rec["adapter_calls"], [])
        self.assertTrue(rec["spec"])
        self.assertEqual(rec["spec_problems"], [])
        self.assertIn("does not call mk_runtime.guard.admit", w[0])
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write(self.ADAPTER.format(imp="from mk_runtime import guard", call="guard.admit(self, _KS, self._mk_kv)"))
        rec, w = FG.guard_record(ws, bind)
        # U5: a pre-U5 spec (no weights) and a call without init= are recorded as warnings, never problems
        self.assertEqual((len(rec["adapter_calls"]), rec["init_calls"], rec["spec_weights"]), (1, [], None))
        self.assertEqual(len(w), 4)
        self.assertIn("declares no weights", w[0])
        self.assertIn("without init=", w[1])
        self.assertIn("without group=", w[2])          # U5 review: a per-rank decision
        self.assertIn("through guard.call", w[3])      # U5 review: the first launch unguarded
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write(self.ADAPTER.format(imp="from mk_runtime import guard",
                                         call="guard.admit(self, _KS, self._mk_kv, init=lambda: None, group=None)")
                     .replace("        return x\n", "        return guard.call(self, _KS, lambda: x, lambda: None)\n", 1))
        self.edit(os.path.join(ks, "mk_guard.json"), lambda d: d.update(weights=[]))
        rec, w = FG.guard_record(ws, bind)
        self.assertEqual((len(rec["adapter_calls"]), len(rec["init_calls"]), rec["spec_weights"], w), (1, 1, 0, []))
        self.assertEqual((len(rec["group_calls"]), len(rec["first_calls"])), (1, 1))
        self.assertEqual(rec["spec_tensors"], ["k_cache", "req_to_token", "v_cache"])
        self.edit(os.path.join(ks, "mk_kv_layout.json"), lambda d: d["kv_strides"].update(page=320))
        rec, w = FG.guard_record(ws, bind)
        self.assertTrue(rec["spec_problems"])
        self.assertIn("guard: spec problems", w[0])

    def test_static_rules_accept_the_one_line(self):
        ks = self.sgl_ks()
        ws = os.path.dirname(ks)
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write(self.ADAPTER.format(imp="from mk_runtime import guard",
                                         call="guard.admit(self, _KS, lambda: self._mk_kv())"))
        self.assertEqual(FG.static_problems(ws, {"file": "kernel_src/mk_adapter.py", "impl_attr": "MkToyLayer"}), [])

    def test_shape_flags_a_runtime_without_guard_and_vendor_fixes_it(self):
        import stage_templates as ST
        ks = os.path.join(self.d, "old", "kernel_src")
        shutil.copytree(os.path.join(_RUNTIME, "mk_runtime"), os.path.join(ks, "mk_runtime"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        os.remove(os.path.join(ks, "mk_runtime", "guard.py"))
        bind = {"file": "kernel_src/mk_adapter.py", "impl_attr": "MkToyLayer"}
        p = FG.shape_problems(os.path.dirname(ks), {}, "toy", bind, [], "optimize")
        self.assertIn("shape: kernel_src/mk_runtime/guard.py is not the shared runtime's", p)
        self.assertEqual(ST.vendor_runtime(ks), [os.path.join(ks, "mk_runtime", "guard.py")])
        p = FG.shape_problems(os.path.dirname(ks), {}, "toy", bind, [], "optimize")
        self.assertNotIn("shape: kernel_src/mk_runtime/guard.py is not the shared runtime's", p)

    def test_prepare_writes_the_guard_next_to_the_kv_layout(self):
        t, c = self.task("sgl", SGL_FW, layout=SGL_LAYOUT, template=SGL_ATTN_TEMPLATE)
        ws = os.path.join(self.d, "w2")
        os.makedirs(os.path.join(ws, "kernel_src"))
        shutil.copy(os.path.join(t, "meta.json"), ws)
        kv = FG.write_kv_layout(ws, c)
        gp = FG.write_guard(ws, c)
        self.assertEqual(os.path.dirname(kv), os.path.dirname(gp))
        # mk_kv_layout.json keeps its keys (the harness contract, KvLayoutRecordTest)
        self.assertNotIn("tensors", _r(kv))
        self.assertEqual(_r(gp)["schema"], "mk.guard/1")


# ---------------------------------------------------------------------------
# U5: weight paths + init inside the guard; U3.2: the engagement line
# ---------------------------------------------------------------------------

W13 = "ffn.experts.routed_experts|w13_weight.storage.data"
DSV4_WEIGHTS = [
    {"path": "attn_norm.weight", "dtype": "torch.bfloat16", "shape": [4096], "stride": [1]},
    {"path": W13, "dtype": "torch.uint8", "shape": [256, 2048, 1024], "stride": [2097152, 1, 2048]}]


class NS:
    """An attribute bag (a module / a triton Tensor wrapper)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeNativeLayer:
    """The framework layer: a deterministic native forward."""

    def __init__(self, renamed=False, w13_shape=(256, 2048, 1024)):
        self.layer_id = 4
        self.attn_norm = NS(weight=FakeT("torch.bfloat16", (4096,), (1,), 2))
        w13 = FakeT("torch.uint8", w13_shape, (2097152, 1, 2048), 1)
        experts = NS(w13_weight_triton=NS(storage=NS(data=w13))) if renamed else NS(w13_weight=NS(storage=NS(data=w13)))
        self.ffn = NS(experts=NS(routed_experts=experts))

    def forward(self, x):
        return [round(v * 1.5 - 0.25, 6) for v in x]


INIT_CALLS = []


class MkFakeLayer(FakeNativeLayer):
    """The adapter: the one line + the init hook (U5)."""
    KS = None
    INIT_ERROR = None

    def _mk_kv(self):
        return dsv4_tensors()

    def _mk_init(self):
        INIT_CALLS.append(id(self))            # outside the layer: the guard drops what init adds to it
        self._mk_state = {"launcher": "half-built"}
        if self.INIT_ERROR:
            raise self.INIT_ERROR
        self._mk_state["ok"] = True

    def forward(self, x):
        if not G.admit(self, self.KS, self._mk_kv, init=lambda: self._mk_init()):
            return super().forward(x)
        return ["kernel", self._mk_state["ok"]]


class WeightsInitTest(GuardBase):
    def setUp(self):
        super().setUp()
        self.installed(VLLM_FW["version"])
        self.ks = self.dsv4_ks()
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.update(weights=DSV4_WEIGHTS))
        MkFakeLayer.KS = self.ks
        MkFakeLayer.INIT_ERROR = None
        self.addCleanup(setattr, MkFakeLayer, "INIT_ERROR", None)
        INIT_CALLS.clear()
        self.x = [0.1, -2.0, 3.25, 7.0]
        self.native = FakeNativeLayer().forward(self.x)       # the unguarded native path

    def run_layer(self, layer, calls=1):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            outs = [layer.forward(self.x) for _ in range(calls)]
        return outs, err.getvalue()

    def test_all_paths_ok_engaged(self):
        layer = MkFakeLayer()
        outs, err = self.run_layer(layer, 3)
        self.assertEqual(outs, [["kernel", True]] * 3)
        self.assertEqual(INIT_CALLS.count(id(layer)), 1)
        p = G.parse_engagement(err)
        self.assertEqual((p["verdict"], p["kind"], len(p["lines"])), ("engaged", "engaged", 1))
        e = p["lines"][0]
        self.assertEqual(list(e), list(G.ENGAGE_KEYS))
        self.assertEqual((e["framework"], e["installed"], e["stamp"], e["framework_check"], e["spec"], e["layout"],
                          e["weights"], e["init"], e["category"], e["reason"], e["fallback"]),
                         ("vllm", VLLM_FW["version"], VLLM_FW["version"], "match", "ok", "ok", "ok", "ok", None, None,
                          "none"))
        self.assertNotIn("REFUSED", err)

    def refused(self, layer, category, needle):
        outs, err = self.run_layer(layer, 3)
        self.assertEqual(outs, [self.native] * 3)                # bit-identical to the unguarded native path
        p = G.parse_engagement(err)
        self.assertEqual((p["verdict"], p["kind"], len(p["lines"])), ("refused", f"refused_{category}", 1))
        e = p["lines"][0]
        self.assertEqual((e["fallback"], e["category"]), ("native", category))
        self.assertIn(needle, e["reason"])
        self.assertIn(f"REFUSED {category}", err)
        return e, err

    def test_renamed_weight_path_refused_native(self):
        layer = MkFakeLayer.__new__(MkFakeLayer)
        FakeNativeLayer.__init__(layer, renamed=True)
        e, _ = self.refused(layer, "weights", f"{W13}: missing")
        self.assertIn("has no 'w13_weight'", e["weights"])
        self.assertEqual((e["layout"], e["init"], e["framework_check"]), ("ok", "not_run", "match"))
        self.assertNotIn(id(layer), INIT_CALLS)                # the kernel never initialised

    def test_wrong_shape_refused_native(self):
        layer = MkFakeLayer.__new__(MkFakeLayer)
        FakeNativeLayer.__init__(layer, w13_shape=(256, 2048, 512))
        e, _ = self.refused(layer, "weights", "shape [256, 2048, 512], built for [256, 2048, 1024]")
        self.assertNotIn(id(layer), INIT_CALLS)

    def test_wrong_dtype_and_stride_refused(self):
        for attr, bad, needle in (("dtype", "torch.int8", "dtype torch.int8"),
                                  ("_stride", (2097152, 2048, 1), "stride [2097152, 2048, 1]")):
            with self.subTest(attr=attr):
                G.reset()
                layer = MkFakeLayer()
                setattr(layer.ffn.experts.routed_experts.w13_weight.storage.data, attr, bad)
                self.refused(layer, "weights", needle)

    def test_init_exception_refused_state_discarded_no_retry(self):
        MkFakeLayer.INIT_ERROR = RuntimeError("the layer has no thing; point the w13 path at it")
        layer = MkFakeLayer()
        e, err = self.refused(layer, "init", "RuntimeError: the layer has no thing")
        self.assertEqual(INIT_CALLS.count(id(layer)), 1)        # no silent retry
        self.assertFalse(hasattr(layer, "_mk_state"))           # the half-built state is gone
        self.assertEqual(e["weights"], "ok")
        self.assertIn("state discarded: ['_mk_state'", err)
        d = G.status()["decisions"][-1]
        self.assertEqual((d["admitted"], d["init"], d["init_discarded"]), (False, "refused", ["_mk_state"]))

    def test_strict_still_raises(self):
        with mock.patch.dict(os.environ, {G.STRICT_ENV: "1"}):
            layer = MkFakeLayer.__new__(MkFakeLayer)
            FakeNativeLayer.__init__(layer, renamed=True)
            with self.assertRaises(G.GuardRefusal), contextlib.redirect_stderr(io.StringIO()):
                layer.forward(self.x)
            G.reset()
            MkFakeLayer.INIT_ERROR = ValueError("boom")
            with self.assertRaises(G.GuardRefusal) as cm, contextlib.redirect_stderr(io.StringIO()):
                MkFakeLayer().forward(self.x)
            self.assertIsInstance(cm.exception.__cause__, ValueError)

    def test_undeclared_weights_behave_as_before(self):
        """C2 style: a pre-U5 spec (no weights key) admits exactly as V3 did; the line says undeclared."""
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.pop("weights"))
        layer = MkFakeLayer.__new__(MkFakeLayer)
        FakeNativeLayer.__init__(layer, renamed=True)          # not declared: not checked
        outs, err = self.run_layer(layer)
        self.assertEqual(outs, [["kernel", True]])
        self.assertEqual(G.parse_engagement(err)["lines"][0]["weights"], "undeclared")
        G.reset()
        ok, rest = self.admit(self.ks, dsv4_tensors())          # V3's call form (no init): unchanged
        self.assertEqual((ok, rest), (True, ""))
        self.assertEqual(self.engaged[0]["init"], "none")

    def test_bad_weights_spec_is_a_spec_problem(self):
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.update(weights=[{"dtype": "torch.uint8"}]))
        self.refused(MkFakeLayer(), "spec", "weights[0] has no path")

    def test_capture_defers_the_first_decision(self):
        cap = {"on": True}
        fake_torch = NS(cuda=NS(is_current_stream_capturing=lambda: cap["on"]))
        layer = MkFakeLayer()
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            outs, err = self.run_layer(layer)
            self.assertEqual((outs, err, G.status()["decisions"]), ([self.native], "", []))
            cap["on"] = False
            outs, err = self.run_layer(layer)
        self.assertEqual(outs, [["kernel", True]])
        self.assertEqual(G.parse_engagement(err)["kind"], "engaged")

    def test_per_rank_override(self):
        w = [dict(DSV4_WEIGHTS[1], per_rank={"1": {"shape": [256, 2048, 512]}})]
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.update(weights=w))
        with mock.patch.dict(os.environ, {"RANK": "0"}):
            self.assertEqual(self.run_layer(MkFakeLayer())[0], [["kernel", True]])
        G.reset()
        with mock.patch.dict(os.environ, {"RANK": "1"}):
            self.assertEqual(self.run_layer(MkFakeLayer())[0], [self.native])

    def test_one_line_per_process_and_event(self):
        a, b = MkFakeLayer(), MkFakeLayer()
        bad = MkFakeLayer.__new__(MkFakeLayer)
        FakeNativeLayer.__init__(bad, renamed=True)
        bad.layer_id = 9
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            for layer in (a, b, bad, a, bad):
                layer.forward(self.x)
        p = G.parse_engagement(err.getvalue())
        self.assertEqual([x["event"] for x in p["lines"]], ["engaged", "refused"])
        self.assertEqual(p["verdict"], "refused")


class FakeTPGroup:
    """A TP group of threads (rank(), size(), mk_all_min): the guard's collective decision without torch."""

    def __init__(self, rank, shared):
        self.r, self.sh = rank, shared

    def rank(self):
        return self.r

    def size(self):
        return len(self.sh["vals"])

    def mk_all_min(self, v):
        self.sh["calls"][self.r] += 1
        self.sh["vals"][self.r] = v
        self.sh["barrier"].wait()
        m = min(self.sh["vals"])
        self.sh["barrier"].wait()
        return m


class MkTPLayer(FakeNativeLayer):
    """The adapter with group= and guard.call (the U5 review fixes)."""
    KS = None
    INIT_FAIL = {}     # rank -> exception raised by init
    RUN_FAIL = {}      # rank -> exception raised by the first kernel call
    RUNS = {}

    def __init__(self, group, **kw):
        super().__init__(**kw)
        self.group = group
        MkTPLayer.RUNS[id(self)] = 0

    def _mk_init(self):
        self._mk_state = {"rank": self.group.rank()}
        err = MkTPLayer.INIT_FAIL.get(self.group.rank())
        if err:
            raise err

    def _mk_run(self):
        MkTPLayer.RUNS[id(self)] += 1        # outside the layer: the guard undoes the layer's attributes
        err = MkTPLayer.RUN_FAIL.get(self.group.rank())
        if err and MkTPLayer.RUNS[id(self)] == 1:
            raise err
        return ["kernel", self._mk_state["rank"]]

    def forward(self, x):
        if not G.admit(self, self.KS, dsv4_tensors, init=lambda: self._mk_init(), group=lambda: self.group):
            return super().forward(x)
        return G.call(self, self.KS, lambda: self._mk_run(), lambda: FakeNativeLayer.forward(self, x))


class CollectiveTest(GuardBase):
    """Review fixes: the decision is agreed by every TP rank (group=), the first kernel call is guarded (guard.call),
    init's replaced attributes are restored, a BaseException in init still caches the refusal."""

    def setUp(self):
        super().setUp()
        self.installed(VLLM_FW["version"])
        self.ks = self.dsv4_ks()
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.update(weights=DSV4_WEIGHTS))
        MkTPLayer.KS = self.ks
        MkTPLayer.INIT_FAIL, MkTPLayer.RUN_FAIL = {}, {}
        self.x = [0.1, -2.0, 3.25, 7.0]
        self.native = FakeNativeLayer().forward(self.x)

    def ranks(self, world=2, calls=3, make=None):
        """Run ``calls`` forwards on ``world`` thread ranks; returns (outputs per rank, layers, stderr)."""
        import threading
        sh = {"vals": [None] * world, "calls": [0] * world, "barrier": threading.Barrier(world, timeout=20)}
        layers = [(make or (lambda g: MkTPLayer(g)))(FakeTPGroup(r, sh)) for r in range(world)]
        outs, errs = [None] * world, []

        def go(r):
            try:
                outs[r] = [layers[r].forward(self.x) for _ in range(calls)]
            except BaseException as e:  # noqa: BLE001
                errs.append(e)
                sh["barrier"].abort()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ts = [threading.Thread(target=go, args=(r,)) for r in range(world)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(30)
        self.assertEqual(errs, [])
        self.sh = sh
        return outs, layers, err.getvalue()

    def decisions(self):
        return sorted((d for d in G.status()["decisions"] if d.get("phase") == "admit"),
                      key=lambda d: (d["rank"], d["time"]))

    def test_all_ok_engaged_on_every_rank(self):
        with mock.patch.dict(os.environ, {"RANK": "7"}):
            outs, layers, err = self.ranks()
        self.assertEqual(outs, [[["kernel", 0]] * 3, [["kernel", 1]] * 3])
        ds = self.decisions()
        self.assertEqual([(d["rank"], d["global_rank"], d["world"], d["peer"], d["admitted"]) for d in ds],
                         [(0, 7, 2, "ok", True), (1, 7, 2, "ok", True)])
        self.assertEqual(ds[0]["engagement"]["peer"], "ok")
        self.assertEqual(self.sh["calls"], [3, 3])        # checks, init, first call: once each, then no collective

    def test_init_exception_on_one_rank_makes_every_rank_native(self):
        MkTPLayer.INIT_FAIL = {1: MemoryError("HIP out of memory (scratch)")}
        outs, layers, err = self.ranks()
        self.assertEqual(outs, [[self.native] * 3, [self.native] * 3])
        for lay in layers:
            self.assertFalse(hasattr(lay, "_mk_state"))
        ds = {d["rank"]: d for d in self.decisions()}
        self.assertEqual((ds[1]["engagement"]["category"], ds[0]["engagement"]["category"]), ("init", "peer"))
        self.assertIn("another TP rank refused at init", ds[0]["peer_error"])
        self.assertEqual(self.sh["calls"], [2, 2])

    def test_weights_refused_on_one_rank_no_init_anywhere(self):
        w = [dict(DSV4_WEIGHTS[1], per_rank={"1": {"shape": [256, 2048, 512]}})]
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.update(weights=w))
        with mock.patch.dict(os.environ, {"RANK": "0"}):      # per_rank is looked up by the TP rank, not RANK
            outs, layers, err = self.ranks()
        self.assertEqual(outs, [[self.native] * 3, [self.native] * 3])
        ds = {d["rank"]: d for d in self.decisions()}
        self.assertEqual((ds[0]["init"], ds[1]["init"]), ("not_run", "not_run"))
        self.assertEqual((ds[1]["engagement"]["category"], ds[0]["engagement"]["category"]), ("weights", "peer"))
        self.assertEqual(self.sh["calls"], [1, 1])

    def test_first_call_exception_is_a_refusal_on_every_rank(self):
        MkTPLayer.RUN_FAIL = {1: RuntimeError("flydsl: DSLCompileError MLIR verification failed")}
        outs, layers, err = self.ranks()
        self.assertEqual(outs, [[self.native] * 3, [self.native] * 3])
        self.assertEqual([MkTPLayer.RUNS[id(lay)] for lay in layers], [1, 1])      # no retry
        for lay in layers:
            self.assertFalse(hasattr(lay, "_mk_state"))
            self.assertEqual(lay.__dict__["_mk_guard"][1], False)
        p = G.parse_engagement(err)
        self.assertEqual(p["verdict"], "refused")
        last = {d["rank"]: d for d in self.decisions()}
        self.assertTrue(last[1]["first_call"])
        self.assertTrue(last[1]["engagement"]["init"].startswith("first call: RuntimeError: flydsl"))
        self.assertEqual(last[0]["engagement"]["category"], "peer")

    def test_single_process_first_call_and_strict(self):
        g = FakeTPGroup(0, {"vals": [None], "calls": [0], "barrier": None})
        MkTPLayer.RUN_FAIL = {0: ValueError("trace failed")}
        layer = MkTPLayer(g)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            outs = [layer.forward(self.x) for _ in range(3)]
        self.assertEqual(outs, [self.native] * 3)
        self.assertEqual([x["event"] for x in G.parse_engagement(err.getvalue())["lines"]], ["engaged", "refused"])
        self.assertIn("REFUSED init rank 0: first call: ValueError: trace failed", err.getvalue())
        self.assertEqual(g.sh["calls"], [0])                 # world 1: no collective
        G.reset()
        with mock.patch.dict(os.environ, {G.STRICT_ENV: "1"}), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(G.GuardRefusal) as cm:
                MkTPLayer(g).forward(self.x)
        self.assertIsInstance(cm.exception.__cause__, ValueError)

    def test_unreadable_group_refuses_locally(self):
        def bad():
            raise AttributeError("no tp group")
        layer = MkFakeLayer()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ok = G.admit(layer, self.ks, dsv4_tensors, group=bad)
        self.assertFalse(ok)
        e = G.parse_engagement(err.getvalue())["lines"][0]
        self.assertEqual(e["category"], "peer")
        self.assertIn("the TP group could not be read", e["reason"])

    def test_init_replacing_an_attribute_is_undone(self):
        """Review P1: an init that overwrites an existing attribute and raises leaves the native path unchanged."""
        class Scaled(FakeNativeLayer):
            alpha = None

            def __init__(self):
                super().__init__()
                self.alpha = 1.5
                self.bias = -0.25

            def native(self, x):
                return [round(v * self.alpha + self.bias, 6) for v in x]

            def forward(self, x):
                def init():
                    self.alpha = 99.0
                    del self.bias
                    self._mk_state = {}
                    raise RuntimeError("late failure")
                if not G.admit(self, MkTPLayer.KS, dsv4_tensors, init=init):
                    return self.native(x)
                return ["kernel"]
        want = Scaled().native(self.x)
        layer = Scaled()
        with contextlib.redirect_stderr(io.StringIO()):
            got = layer.forward(self.x)
        self.assertEqual(got, want)
        self.assertEqual((layer.alpha, layer.bias, hasattr(layer, "_mk_state")), (1.5, -0.25, False))
        self.assertEqual(sorted(G.status()["decisions"][-1]["init_discarded"]), ["_mk_state", "alpha", "bias"])

    def test_base_exception_in_init_caches_the_refusal(self):
        """Review P2: KeyboardInterrupt in init is re-raised, but the state is gone and the refusal is cached."""
        MkFakeLayer.INIT_ERROR = KeyboardInterrupt()
        self.addCleanup(setattr, MkFakeLayer, "INIT_ERROR", None)
        MkFakeLayer.KS = self.ks
        INIT_CALLS.clear()
        layer = MkFakeLayer()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                layer.forward(self.x)
            self.assertFalse(hasattr(layer, "_mk_state"))
            self.assertEqual(layer.forward(self.x), self.native)
        self.assertEqual(INIT_CALLS.count(id(layer)), 1)


class EngagementParseTest(GuardBase):
    """U3.2: engaged, refused-version, refused-layout and no line at all are told apart."""

    def lines(self, installed, tensors, ranks=(0, 1, 2, 3), prefix=""):
        out = []
        for r in ranks:
            G.reset()
            with mock.patch("importlib.metadata.version", return_value=installed), \
                    mock.patch.dict(os.environ, {"RANK": str(r)}):
                self.admit(self.ks, tensors)
            out += [f"{prefix.format(r=r)}{G.engagement_line(e)}" for e in self.engaged]
        return "\n".join(["INFO server starting"] + out + ["INFO ready"])

    def setUp(self):
        super().setUp()
        self.ks = self.sgl_ks()

    def test_four_cases(self):
        bad = sgl_tensors()
        bad["k_cache"] = FakeT("torch.float8_e4m3fnuz", (1000, 1, 192), (256, 192, 1), 1)
        logs = {"engaged": self.lines(SGL_FW["version"], sgl_tensors(), prefix="(TP{r} pid=1) "),
                "refused_version": self.lines("0.5.23.dev20261126+g512127045d", sgl_tensors()),
                "refused_layout": self.lines(SGL_FW["version"], bad),
                "no_line": "INFO server starting\n[mk_guard] REFUSED nothing here\nINFO ready"}
        got = {k: G.parse_engagement(v, world=4) for k, v in logs.items()}
        self.assertEqual({k: (v["verdict"], v["kind"]) for k, v in got.items()},
                         {"engaged": ("engaged", "engaged"), "refused_version": ("refused", "refused_framework"),
                          "refused_layout": ("refused", "refused_layout"), "no_line": ("no_line", "no_line")})
        self.assertEqual(got["engaged"]["ranks"], {0: "engaged", 1: "engaged", 2: "engaged", 3: "engaged"})
        self.assertEqual(got["refused_version"]["lines"][0]["framework_check"], "mismatch")
        self.assertEqual(got["refused_layout"]["lines"][0]["framework_check"], "match")
        self.assertIn("page stride 256", got["refused_layout"]["reasons"][0])
        self.assertEqual(got["no_line"]["missing_ranks"], [0, 1, 2, 3])
        # a TP worker without its line: partial, never engaged
        part = self.lines(SGL_FW["version"], sgl_tensors(), ranks=(0, 1, 3))
        self.assertEqual((G.parse_engagement(part, world=4)["verdict"], G.parse_engagement(part, world=4)["missing_ranks"]),
                         ("partial", [2]))

    def test_allow_env_reports_skipped(self):
        with mock.patch.dict(os.environ, {G.ALLOW_ENV: "1"}):
            p = G.parse_engagement(self.lines("0.5.23.dev20261126+g512127045d", sgl_tensors(), ranks=(0,)))
        self.assertEqual((p["verdict"], p["lines"][0]["framework_check"]), ("engaged", "skipped"))

    def test_gate_records_engagement(self):
        work = os.path.join(self.d, "gate_work")
        rep = os.path.join(work, "guard", "l1")
        with mock.patch.dict(os.environ, {G.REPORT_ENV: rep, "RANK": "0"}), \
                mock.patch("importlib.metadata.version", return_value="0.5.23.dev20261126+g512127045d"):
            self.admit(self.ks, sgl_tensors())
        _w(os.path.join(work, "probe", "rank1.json"), {})
        with open(os.path.join(work, "probe", "rank1.log"), "w") as fh:
            fh.write("noise\n" + G.engagement_line(self.engaged[0]) + "\n")
        rec = FG.guard_engagement(work)
        self.assertEqual(rec["verdict"], "refused")
        self.assertEqual(rec["legs"]["l1"]["kind"], "refused_framework")
        self.assertEqual((rec["logs"]["lines"], rec["logs"]["kind"]), (1, "refused_framework"))
        rt = FG.guard_runtime(work)
        self.assertEqual((rt[0]["weights"], rt[0]["init"], rt[0]["engagement"]["event"]), ("undeclared", "none", "refused"))
        self.assertEqual(FG.guard_engagement(os.path.join(self.d, "empty"))["verdict"], "no_line")


class GuardWeightsDocTest(GuardBase):
    def test_from_contract_kernel_paths_and_layer_weights(self):
        t, c = self.task("dsv4", VLLM_FW, caches=DSV4_CACHES)
        idx = {"params": {"attn_norm.weight": [[4096], "bfloat16", [1]], "attn._wqa_wkv_scale": [[12, 32], "float32", [32, 1]]},
               "buffers": {}, "attrs": {},
               "deep": {W13: [[256, 2048, 1024], "uint8", [2097152, 1, 2048]]},
               "aliases": {"attn.fused_wqa_wkv.weight_scale_inv": "attn._wqa_wkv_scale"}}
        _w(os.path.join(t, "layer_weights", "rank0.json"), idx)
        idx1 = json.loads(json.dumps(idx))
        idx1["params"]["attn_norm.weight"] = [[2048], "bfloat16", [1]]
        _w(os.path.join(t, "layer_weights", "rank1.json"), idx1)
        _w(os.path.join(c, "stages.json"), {"layer_kind": "csa_moe", "stages": [
            {"id": "hc_attn", "inputs": [], "outputs": [], "weights": ["attn_norm.weight", "no.such.weight"]},
            {"id": "attn", "inputs": [], "outputs": [], "weights": ["attn.fused_wqa_wkv.weight_scale_inv"]}]})
        ks = os.path.join(self.d, "ks")
        os.makedirs(ks)
        with open(os.path.join(ks, "stage_experts_ar.py"), "w") as fh:
            fh.write(f"W13_PATH = {W13!r}  # w13\nB13_PATH = ''\nOTHER = 'x.y'\n")
        doc = FG.guard_doc(t, c, ks)
        w = {x["path"]: x for x in doc["weights"]}
        self.assertEqual(sorted(w), sorted(["attn_norm.weight", "attn.fused_wqa_wkv.weight_scale_inv", W13]))
        self.assertEqual((w[W13]["dtype"], w[W13]["shape"], w[W13]["stride"]),
                         ("torch.uint8", [256, 2048, 1024], [2097152, 1, 2048]))
        self.assertIn("kernel_src/stage_experts_ar.py W13_PATH", w[W13]["source"])
        self.assertIn("alias of attn._wqa_wkv_scale", w["attn.fused_wqa_wkv.weight_scale_inv"]["source"])
        self.assertEqual(w["attn_norm.weight"]["per_rank"], {"1": {"dtype": "torch.bfloat16", "shape": [2048], "stride": [1]}})
        self.assertEqual([u["path"] for u in doc["weights_unresolved"]], ["no.such.weight"])
        # U5 review: the paths an adapter reads only in code (MK_GUARD_WEIGHTS) and --weight-path extras
        idx["params"]["self_attn.attn.k_scale"] = [[], "float32", []]
        idx["params"]["self_attn.attn.v_scale"] = [[], "float32", []]
        _w(os.path.join(t, "layer_weights", "rank0.json"), idx)
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write("MK_GUARD_WEIGHTS = ('self_attn.attn.k_scale', '')\n")
        doc3 = FG.guard_doc(t, c, ks, ["self_attn.attn.v_scale", "self_attn.attn.k_scale"])
        w3 = {x["path"]: x for x in doc3["weights"]}
        self.assertEqual((w3["self_attn.attn.k_scale"]["dtype"], w3["self_attn.attn.k_scale"]["shape"]),
                         ("torch.float32", []))
        self.assertIn("kernel_src/mk_adapter.py MK_GUARD_WEIGHTS", w3["self_attn.attn.k_scale"]["source"])
        self.assertIn("declared (--weight-path)", w3["self_attn.attn.k_scale"]["source"])
        self.assertEqual(w3["self_attn.attn.v_scale"]["source"], "declared (--weight-path)")
        self.assertEqual(len(doc3["weights"]), len(doc["weights"]) + 2)
        os.remove(os.path.join(ks, "mk_adapter.py"))
        # no layer_weights index: no weights key (undeclared), the rest unchanged
        shutil.rmtree(os.path.join(t, "layer_weights"))
        doc2 = FG.guard_doc(t, c, ks)
        self.assertNotIn("weights", doc2)
        self.assertEqual(doc2["tensors"], doc["tensors"])


try:
    import torch as _torch
except Exception:  # noqa: BLE001 -- venv_ci has no torch
    _torch = None


@unittest.skipIf(_torch is None, "torch not installed (container suites run this)")
class TorchWeightsInitTest(GuardBase):
    """U5 on real torch modules / tensors (CPU): refused + native output bit-identical to the unguarded native path."""

    def setUp(self):
        super().setUp()
        torch = _torch
        self.installed(VLLM_FW["version"])
        self.ks = self.dsv4_ks()

        class Native(torch.nn.Module):
            def __init__(self, renamed=False, rows=8):
                super().__init__()
                g = torch.Generator().manual_seed(7)
                self.proj = torch.nn.Linear(16, rows, bias=False)
                with torch.no_grad():
                    self.proj.weight.copy_(torch.randn(rows, 16, generator=g))
                if renamed:
                    self.proj.weight_triton = self.proj.weight

            def forward(self, x):
                return torch.nn.functional.linear(x, self.proj.weight) * 0.5 + 1.0

        test = self

        class Mk(Native):
            fail = None

            def _mk_init(self):
                self.register_buffer("_mk_scratch", torch.zeros(4))
                self._mk_state = {"ok": True}
                if Mk.fail:
                    raise Mk.fail

            def forward(self, x):
                if not G.admit(self, test.ks, lambda: test.tensors, init=lambda: self._mk_init()):
                    return super().forward(x)
                return x.new_full((x.shape[0], 8), 99.0)

        self.Native, self.Mk = Native, Mk
        caches = {}
        for c in DSV4_CACHES:
            dt = torch.float32 if c["page_dtype"] == "float32" else torch.uint8
            n = c["page_shape"][0] * c["page_shape"][1]
            caches[c["path"]] = torch.zeros(3 * n, dtype=dt).as_strided([3] + c["page_shape"], (n, c["page_shape"][1], 1))
        self.tensors = caches
        self.x = torch.randn(3, 16, generator=torch.Generator().manual_seed(1))

    def spec(self, path, shape):
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.update(weights=[
            {"path": path, "dtype": "torch.float32", "shape": shape, "stride": [16, 1]}]))

    def run_mk(self, layer):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            y = layer(self.x)
        return y, G.parse_engagement(err.getvalue())

    def test_engaged_and_refusals(self):
        torch = _torch
        native = self.Native()(self.x)
        self.spec("proj.weight", [8, 16])
        y, p = self.run_mk(self.Mk())
        self.assertEqual(p["kind"], "engaged")
        self.assertTrue(bool((y == 99.0).all()))
        for name, path, shape, fail, kind in (("renamed", "proj.weight", [8, 16], None, "refused_weights"),
                                              ("shape", "proj.weight", [8, 32], None, "refused_weights"),
                                              ("init", "proj.weight", [8, 16], RuntimeError("init boom"), "refused_init")):
            with self.subTest(name=name):
                G.reset()
                self.spec(path, shape)
                self.Mk.fail = fail
                layer = self.Mk()
                if name == "renamed":
                    # the framework moved the weight: proj.weight is gone, proj.weight_triton holds it
                    layer = self.Mk(renamed=True)
                    del layer.proj.weight
                    layer.proj.weight = layer.proj.weight_triton
                    self.spec("proj.weight_old", [8, 16])
                y, p = self.run_mk(layer)
                self.Mk.fail = None
                self.assertEqual(p["kind"], kind)
                self.assertTrue(torch.equal(y, native))                # bit-identical
                self.assertNotIn("_mk_scratch", dict(layer.named_buffers()))
                self.assertFalse(hasattr(layer, "_mk_state"))


_TP_WORKER = r'''
import json, os, sys
from importlib import metadata
sys.path[:0] = [os.environ["MK_T_TESTS"]]
import torch
import torch.distributed as dist
import test_mk_guard as T
G = T.G
metadata.version = lambda name: T.VLLM_FW["version"]
rank = int(os.environ["MK_T_RANK"])
dist.init_process_group("gloo", init_method="file://" + os.environ["MK_T_STORE"], rank=rank, world_size=2)
T.MkTPLayer.KS = os.environ["MK_T_KS"]
T.MkTPLayer.INIT_FAIL = {1: MemoryError("HIP out of memory")} if os.environ["MK_T_CASE"] == "init" else {}
T.MkTPLayer.RUN_FAIL = {1: RuntimeError("compile failed")} if os.environ["MK_T_CASE"] == "run" else {}
x = [0.1, -2.0, 3.25, 7.0]
layer = T.MkTPLayer(dist.group.WORLD)
outs = [layer.forward(x) for _ in range(3)]
d = [d for d in G.status()["decisions"] if d.get("phase") == "admit"][-1]
print("RESULT " + json.dumps({"outs": outs, "native": T.FakeNativeLayer().forward(x), "rank": d["rank"],
                              "category": d["engagement"]["category"], "peer": d["peer"],
                              "state": hasattr(layer, "_mk_state")}))
dist.destroy_process_group()
'''


@unittest.skipIf(_torch is None, "torch not installed (container suites run this)")
class TorchCollectiveTest(GuardBase):
    """Review fix: two real gloo ranks (torch.distributed, CPU): one rank's init / first-call failure makes both
    native (the TP cpu group all-reduce of the decision)."""

    def test_two_gloo_ranks(self):
        self.installed(VLLM_FW["version"])
        ks = self.dsv4_ks()
        self.edit(os.path.join(ks, "mk_guard.json"), lambda d: d.update(weights=DSV4_WEIGHTS))
        script = os.path.join(self.d, "tp_worker.py")
        with open(script, "w") as fh:
            fh.write(_TP_WORKER)
        for case, cat in (("ok", None), ("init", ("peer", "init")), ("run", ("peer", "init"))):
            with self.subTest(case=case):
                store = os.path.join(self.d, f"store_{case}")
                env = dict(os.environ, MK_T_TESTS=os.path.dirname(os.path.abspath(__file__)), MK_T_KS=ks,
                           MK_T_STORE=store, MK_T_CASE=case, PYTHONDONTWRITEBYTECODE="1", HIP_VISIBLE_DEVICES="",
                           CUDA_VISIBLE_DEVICES="")
                env.pop("RANK", None)
                ps = [subprocess.Popen([sys.executable, script], env=dict(env, MK_T_RANK=str(r)), text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE) for r in (0, 1)]
                res = []
                for p in ps:
                    out, err = p.communicate(timeout=240)
                    self.assertEqual(p.returncode, 0, err[-2000:])
                    res.append(json.loads(out.split("RESULT ", 1)[1]))
                self.assertEqual([r["rank"] for r in res], [0, 1])
                if cat is None:
                    self.assertEqual([r["outs"] for r in res], [[["kernel", 0]] * 3, [["kernel", 1]] * 3])
                    self.assertEqual([r["peer"] for r in res], ["ok", "ok"])
                else:
                    self.assertEqual([r["outs"] for r in res], [[r["native"]] * 3 for r in res])
                    self.assertEqual(tuple(r["category"] for r in res), cat)
                    self.assertEqual([r["state"] for r in res], [False, False])


@unittest.skipUnless(shutil.which("patch"), "no patch binary")
class RetrofitTest(GuardBase):
    ADAPTER = ("import os\nimport sys\n_KS = os.path.dirname(os.path.abspath(__file__))\n\n"
               "from toyfw.layer import ToyLayer as _Base\n\n\nclass MkToyLayer(_Base):\n"
               "    def forward(self, x):\n        if x is None:\n            return super().forward(x)\n"
               "        return x\n")

    def setUp(self):
        super().setUp()
        import guard_retrofit as GR
        self.GR = GR
        self.t, self.c = self.task("sgl", SGL_FW, layout=SGL_LAYOUT, template=SGL_ATTN_TEMPLATE)
        _w(os.path.join(self.t, "meta.json"), {"framework": SGL_FW, "candidate_bind": {
            "file": "kernel_src/mk_adapter.py", "impl_attr": "MkToyLayer", "target": "toyfw.layer:ToyLayer"}})
        self.src = os.path.join(self.t, "kernel_src")
        shutil.copytree(os.path.join(_RUNTIME, "mk_runtime"), os.path.join(self.src, "mk_runtime"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        os.remove(os.path.join(self.src, "mk_runtime", "guard.py"))
        with open(os.path.join(self.src, "mk_adapter.py"), "w") as fh:
            fh.write(self.ADAPTER)
        FG.write_kv_layout(self.t, self.c)
        b = self.ADAPTER.replace("from toyfw.layer import ToyLayer as _Base\n",
                                 "from toyfw.layer import ToyLayer as _Base\nfrom mk_runtime import guard\n").replace(
            "        if x is None:\n", "        if x is None or not guard.admit(self, _KS, lambda: {}):\n")
        da, db = os.path.join(self.d, "pa", "a"), os.path.join(self.d, "pa", "b")
        for d, src in ((da, self.ADAPTER), (db, b)):
            os.makedirs(d)
            with open(os.path.join(d, "mk_adapter.py"), "w") as fh:
                fh.write(src)
        r = subprocess.run(["diff", "-u", "a/mk_adapter.py", "b/mk_adapter.py"], cwd=os.path.dirname(da),
                           capture_output=True, text=True)
        self.patch = os.path.join(self.d, "adapter.diff")
        with open(self.patch, "w") as fh:
            fh.write(r.stdout)

    def test_retrofit_a_copy(self):
        before = FG.tree_sha(self.src)
        out = os.path.join(self.d, "c3", "kernel_src")
        r = self.GR.retrofit(self.src, self.t, out, self.c, self.patch)
        self.assertTrue(r["ok"], r)
        self.assertEqual(FG.tree_sha(self.src), before)                  # the source is never written
        self.assertEqual(r["runtime_added"], ["mk_runtime/guard.py"])
        doc = _r(os.path.join(out, "mk_guard.json"))
        self.assertEqual((doc["generated_by"], doc["framework"]), ("guard_retrofit", SGL_FW))
        self.assertEqual(_r(os.path.join(out, "mk_kv_layout.json")), _r(os.path.join(self.src, "mk_kv_layout.json")))
        self.assertEqual(len(r["guard"]["adapter_calls"]), 1)
        self.assertEqual(r["guard"]["spec_problems"], [])
        self.installed(SGL_FW["version"])
        self.assertEqual(self.admit(out, sgl_tensors()), (True, ""))
        # refuses an existing out (without --force) and an out inside the source
        self.assertIn("exists", self.GR.retrofit(self.src, self.t, out, self.c)["problems"][0])
        self.assertIn("outside", self.GR.retrofit(self.src, self.t, os.path.join(self.src, "x"), self.c)["problems"][0])

    def test_retrofit_declares_the_old_weight_paths(self):
        """U5: weights from the OLD Contract + the kernel's *_PATH constants + the OLD task's layer_weights; on the old
        stamp with every path present the retrofitted kernel is admitted exactly as before (C2 style)."""
        _w(os.path.join(self.t, "layer_weights", "rank0.json"),
           {"params": {"mlp.experts.w13_weight": [[256, 1024, 4096], "float8_e4m3fnuz", [4194304, 4096, 1]]},
            "buffers": {}, "attrs": {}, "deep": {}})
        with open(os.path.join(self.src, "stage_experts.py"), "w") as fh:
            fh.write("W13_PATH = 'mlp.experts.w13_weight'\nB13_PATH = ''\n")
        out = os.path.join(self.d, "c3w", "kernel_src")
        r = self.GR.retrofit(self.src, self.t, out, self.c, self.patch)
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["weights"], r["weights_unresolved"]), (1, []))
        doc = _r(os.path.join(out, "mk_guard.json"))
        self.assertEqual(doc["weights"][0]["path"], "mlp.experts.w13_weight")
        self.assertEqual(r["guard"]["spec_weights"], 1)
        self.installed(SGL_FW["version"])
        layer = NS(layer_id=3, mlp=NS(experts=NS(w13_weight=FakeT("torch.float8_e4m3fnuz", (256, 1024, 4096),
                                                                     (4194304, 4096, 1), 1))))
        self.assertEqual(self.admit(out, sgl_tensors(), owner=layer), (True, ""))
        G.reset()
        moved = NS(layer_id=3, mlp=NS(experts=NS(w13_weight_new=layer.mlp.experts.w13_weight)))
        ok, err = self.admit(out, sgl_tensors(), owner=moved)
        self.assertFalse(ok)
        self.assertIn("REFUSED weights", err)

    def test_a_patch_that_does_not_apply(self):
        with open(os.path.join(self.src, "mk_adapter.py"), "w") as fh:
            fh.write("class Other:\n    pass\n")
        out = os.path.join(self.d, "c3b", "kernel_src")
        r = self.GR.retrofit(self.src, self.t, out, self.c, self.patch)
        self.assertFalse(r["ok"])
        self.assertIn("does not apply", r["problems"][0])
        self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
