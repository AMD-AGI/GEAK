"""sparse_latent_attn chain verify (q_per_req Q > 1): the FlyDSL build of the standalone launcher (CPU, compile only;
needs flydsl).

For every bench shape the stage is filled ONCE (WIDTH 1, the copy decode and verify launches share) and its launcher
built for gfx942 with ``COMPILE_ONLY=1`` in a fresh subprocess (own FlyDSL cache / dump dir):

- verify W 7 (R 1 x Q 7) and W 28 (R 4 x Q 7): build without a private (scratch spill) segment;
- decode identity: width 4 launched with an explicit ``q_per_req=1`` is the same ISA as without it (Q 1 emits the
  decode code), and the W 7 verify ISA differs from the W 7 decode one (the table row is i // Q);
- a Q that does not divide the width is refused before any IR is built.

Plus ``mk_stage.run`` on the bench's verify handle (CPU tensors, compile-only launch): the launcher gets
``q_per_req`` = the handle's Q and each table's row stride (tables with one row per request), the flags scratch has
a region per token row; a decode handle launches exactly as before.

Skipped without flydsl; run in a FlyDSL image (e.g. mk-vllm-001) with HIP_VISIBLE_DEVICES empty.
"""

import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)
LAYER = os.path.normpath(os.path.join(TDIR, "..", "..", ".."))
RUNTIME = os.path.join(LAYER, "runtime")

HAVE_FLYDSL = importlib.util.find_spec("flydsl") is not None
STRIDES = {"c_swa_bt": 40, "c_cmp_bt": 12, "c_ik_bt": 20, "c_cst_bt": 300, "c_ist_bt": 301}

_CHILD = r"""
import importlib.util, json, os, sys
tdir, runtime, ks, name, launch_w, q, explicit, strides = sys.argv[1:9]
launch_w, q, explicit, strides = int(launch_w), int(q), explicit == "1", json.loads(strides)
sys.dont_write_bytecode = True
sys.path.insert(0, runtime)
def load(key, path):
    spec = importlib.util.spec_from_file_location(key, path); m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m; spec.loader.exec_module(m); return m
P = load("_slat_cv_params", os.path.join(tdir, "params.py"))
M = load("_slat_cv_model", os.path.join(tdir, "op_model.py"))
r = P.derive(M.op_spec(name), M.op_params(name))
assert r["ok"], r["reasons"]
rv = P.derive(M.op_spec(name, width=launch_w), M.op_params(name), width=launch_w, q_per_req=q)
assert rv["ok"], rv["reasons"]
assert {k: v for k, v in rv["params"].items() if k != "WIDTH"} == {k: v for k, v in r["params"].items() if k != "WIDTH"}
with open(os.path.join(ks, "stage_sparse_latent_attn.py"), "w") as fh:
    fh.write(P.fill(P.template_source(), r["params"]))
sys.path.insert(0, ks)
import stage_sparse_latent_attn as SL
rs = {k: strides[k] for k in SL.BT_ARGS}
try:
    SL.sparse_latent_attn_launcher(launch_w, 8, bt_row_strides=rs, q_per_req=launch_w + 1)
    raise SystemExit("a q_per_req that does not divide the width was not refused")
except ValueError as e:
    assert "q_per_req" in str(e), e
kw = {"q_per_req": q} if (q != 1 or explicit) else {}
SL.sparse_latent_attn_launcher(launch_w, 8, bt_row_strides=rs, **kw)(*([0] * (len(SL.ARG_NAMES) + 1)))
print("MK_BUILT")
"""

_HOST_CHILD = r"""
import importlib.util, json, os, shutil, sys, types
tdir, runtime, ks, name = sys.argv[1:5]
sys.dont_write_bytecode = True
def load(key, path):
    spec = importlib.util.spec_from_file_location(key, path); m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m; spec.loader.exec_module(m); return m
P = load("_slat_cvh_params", os.path.join(tdir, "params.py"))
M = load("_slat_cvh_model", os.path.join(tdir, "op_model.py"))
r = P.derive(M.op_spec(name), M.op_params(name))
with open(os.path.join(ks, "stage_sparse_latent_attn.py"), "w") as fh:
    fh.write(P.fill(P.template_source(), r["params"]))
shutil.copy(os.path.join(tdir, "mk_stage.py"), os.path.join(ks, "mk_stage.py"))
shutil.copytree(os.path.join(runtime, "mk_runtime"), os.path.join(ks, "mk_runtime"),
                ignore=shutil.ignore_patterns("__pycache__"))
sys.path.insert(0, ks)
import mk_stage as MS
MS.torch.cuda.current_stream = lambda *a, **k: types.SimpleNamespace(cuda_stream=0)
launched = []
real = MS.sparse_latent_attn_launcher
def spy(width, nb, **kw):
    launched.append([width, nb, kw])
    return real(width, nb, **kw)
MS.sparse_latent_attn_launcher = spy
layer = M.Layer(name, "cpu")
res = {}
for R, q in ((1, 7), (4, 7), (2, 3)):
    T = R * q
    cl = M.row_contexts(140, R)
    kv = M.make_kv(name, 0, T, "cpu", ctx_list=cl, q_per_req=q); M.bind(layer, kv)
    ins = M.make_inputs(name, 0, T, "cpu", ctx_list=cl, q_per_req=q)
    out, = MS.run(layer, **dict(ins, kv=kv))
    assert tuple(out.shape) == (T, MS.HIDDEN), out.shape
    res[f"{R}x{q}"] = {"launch": launched[-1], "tables": {n: list(t.shape) for n, t in kv.tables.items()},
                       "flags": [int(v["flags"].numel()) for k, v in MS._STATE.items() if len(k) == 3 and k[2] == T]}
    if R > 1:
        short = M.make_kv(name, 0, q, "cpu", ctx_list=cl[:1], q_per_req=q); M.bind(layer, short)
        try:
            MS.run(layer, **dict(ins, kv=short)); raise SystemExit("a one-request table for R > 1 was not refused")
        except RuntimeError as e:
            assert "verify step" in str(e), e
        M.bind(layer, kv)
    kv.q_per_req = q + 1
    try:
        MS.run(layer, **dict(ins, kv=kv)); raise SystemExit("a Q that does not divide the rows was not refused")
    except RuntimeError as e:
        assert "q_per_req" in str(e), e
    kv.q_per_req = q
kd = M.make_kv(name, 140, 4, "cpu"); M.bind(layer, kd)
MS.run(layer, **dict(M.make_inputs(name, 140, 4, "cpu"), kv=kd))
res["decode4"] = {"launch": launched[-1]}
k1 = M.make_kv(name, 140, 1, "cpu"); M.bind(layer, k1)
MS.run(layer, **dict(M.make_inputs(name, 140, 1, "cpu"), kv=k1))
res["decode1"] = {"launch": launched[-1], "flags1": [int(v["flags"].numel()) for k, v in MS._STATE.items() if len(k) == 2]}
print("MK_HOST " + json.dumps(res))
"""


def _isa(root):
    files = sorted(glob.glob(os.path.join(root, "dump", "**", "*final_isa.s"), recursive=True))
    text = "".join(open(f).read() for f in files)
    pv = [int(v) for v in re.findall(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", text)]
    body = "\n".join(ln for ln in text.splitlines() if ln.startswith("\t") and not ln.lstrip().startswith((".", ";")))
    return files, pv, body


def _env(root, **extra):
    return dict(os.environ, COMPILE_ONLY="1", ARCH="gfx942", FLYDSL_DUMP_IR="1",
                FLYDSL_DUMP_DIR=os.path.join(root, "dump"), FLYDSL_RUNTIME_CACHE_DIR=os.path.join(root, "cache"),
                FLYDSL_RUNTIME_ENABLE_CACHE="0", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
                PYTHONDONTWRITEBYTECODE="1", **extra)


def _root():
    root = tempfile.mkdtemp(prefix="slat_verify_compile_")
    for d in ("kernel_src", "dump", "cache"):
        os.makedirs(os.path.join(root, d))
    return root


@unittest.skipUnless(HAVE_FLYDSL, "flydsl")
class VerifyCompileTest(unittest.TestCase):
    def test_verify_widths_build(self):
        spec = importlib.util.spec_from_file_location("_slat_cv_model_parent", os.path.join(TDIR, "op_model.py"))
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        # (launch width, q, explicit q=1)
        builds = [(n, w, q, ex) for n in M.shape_names()
                  for w, q, ex in ((7, 7, 0), (28, 7, 0), (7, 1, 0), (4, 1, 0), (4, 1, 1))]
        running = []
        for b in builds:
            root = _root()
            p = subprocess.Popen([sys.executable, "-c", _CHILD, TDIR, RUNTIME, os.path.join(root, "kernel_src"), b[0],
                                  str(b[1]), str(b[2]), str(b[3]), json.dumps(STRIDES)], env=_env(root),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            running.append((b, root, p))
        isa = {}
        try:
            for b, root, p in running:
                out, err = p.communicate(timeout=3600)
                with self.subTest(shape=b[0], width=b[1], q=b[2], explicit=b[3]):
                    self.assertEqual(p.returncode, 0, (out[-2000:], err[-4000:]))
                    self.assertIn("MK_BUILT", out)
                    files, pv, body = _isa(root)
                    self.assertTrue(files and pv, "no final ISA / private segment size")
                    self.assertEqual(max(pv), 0, f"{b}: scratch spill {pv}")
                    isa[b] = body
        finally:
            for _, root, p in running:
                if p.poll() is None:
                    p.kill()
                shutil.rmtree(root, ignore_errors=True)
        for n in M.shape_names():
            with self.subTest(shape=n, check="Q 1 is the decode code; Q 7 is not"):
                self.assertEqual(isa[(n, 4, 1, 1)], isa[(n, 4, 1, 0)])
                self.assertNotEqual(isa[(n, 7, 7, 0)], isa[(n, 7, 1, 0)])
                self.assertNotEqual(isa[(n, 28, 7, 0)], isa[(n, 7, 7, 0)])

    def test_mk_stage_run_verify(self):
        name = "all_r8_noovl_fnuz_g1"
        root = _root()
        try:
            r = subprocess.run([sys.executable, "-c", _HOST_CHILD, TDIR, RUNTIME, os.path.join(root, "kernel_src"),
                                name], env=_env(root, MK_STAGE_BLOCKS="8"), capture_output=True, text=True,
                               timeout=3600)
            self.assertEqual(r.returncode, 0, (r.stdout[-2000:], r.stderr[-4000:]))
            res = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("MK_HOST ")).split(" ", 1)[1])
        finally:
            shutil.rmtree(root, ignore_errors=True)
        flags1 = res["decode1"]["flags1"][0]
        for key, (R, q) in (("1x7", (1, 7)), ("4x7", (4, 7)), ("2x3", (2, 3))):
            with self.subTest(case=key):
                w, nb, kw = res[key]["launch"]
                self.assertEqual((w, nb, kw["q_per_req"]), (R * q, 8, q))
                self.assertEqual(sorted(kw["bt_row_strides"]), ["c_cmp_bt", "c_cst_bt", "c_swa_bt"])
                for k, role in (("c_swa_bt", "window"), ("c_cmp_bt", "compressed"),
                                ("c_cst_bt", "compressor_state")):
                    shape = res[key]["tables"][f"sparse_attn.{role}"]
                    self.assertEqual(shape[0], R)                         # one table row per request
                    self.assertEqual(kw["bt_row_strides"][k], shape[1])
                self.assertEqual(res[key]["flags"], [R * q * flags1])    # a flags region per token row
        w, nb, kw = res["decode4"]["launch"]
        self.assertEqual((w, nb, sorted(kw)), (4, 8, ["bt_row_strides"]))   # decode: no q_per_req passed
        self.assertEqual(res["decode1"]["launch"], [1, 8, {}])


if __name__ == "__main__":
    unittest.main()
