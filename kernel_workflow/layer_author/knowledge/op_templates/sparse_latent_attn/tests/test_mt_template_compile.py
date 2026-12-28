"""sparse_latent_attn width R > 1: the FlyDSL build of the standalone launcher at widths 1 and 4 (CPU, compile only;
needs flydsl).

For every bench shape of ``op_model.py`` (window / all / indexer variants) the stage is filled from the template,
imported from a private ``kernel_src`` and its launcher built for gfx942 with ``COMPILE_ONLY=1`` (no GPU, no launch)
in a fresh subprocess (its own FlyDSL cache / dump dir): width 1 and width 4 (row strides of five different
block tables), and width 1 launched from the copy filled at WIDTH 4 (one filled copy serves every width: the
width-1 build of either copy is the same ISA). Each build must succeed without a private (scratch spill) segment.
The width-4 build without the row strides is refused before any IR is built.

Skipped without flydsl; run in a FlyDSL image (e.g. mk-vllm-001) with HIP_VISIBLE_DEVICES empty. Each build takes
~10-15 s; the builds run in parallel subprocesses.
"""

import glob
import importlib.util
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

# block-table row strides (int32 elements) of the width-4 builds: all different, so a mixed-up table shows in the IR
STRIDES = {"c_swa_bt": 40, "c_cmp_bt": 12, "c_ik_bt": 20, "c_cst_bt": 300, "c_ist_bt": 301}

# The child: derive + fill the stage at ``fill_w``, import it from a private kernel_src dir and build the
# standalone launcher at ``launch_w`` (8 blocks) without executing it.
_CHILD = r"""
import importlib.util, json, os, sys
tdir, runtime, ks, name, fill_w, launch_w, strides = sys.argv[1:8]
fill_w, launch_w, strides = int(fill_w), int(launch_w), json.loads(strides)
sys.dont_write_bytecode = True
sys.path.insert(0, runtime)
def load(key, path):
    spec = importlib.util.spec_from_file_location(key, path); m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m; spec.loader.exec_module(m); return m
P = load("_slat_c_params", os.path.join(tdir, "params.py"))
M = load("_slat_c_model", os.path.join(tdir, "op_model.py"))
r = P.derive(M.op_spec(name, width=fill_w), M.op_params(name), width=fill_w)
assert r["ok"], r["reasons"]
with open(os.path.join(ks, "stage_sparse_latent_attn.py"), "w") as fh:
    fh.write(P.fill(P.template_source(), r["params"]))
sys.path.insert(0, ks)
import stage_sparse_latent_attn as SL
assert SL.WIDTH == fill_w
assert SL.flags_bytes(launch_w) == launch_w * SL.flags_bytes()
if launch_w > 1:
    try:
        SL.sparse_latent_attn_launcher(launch_w, 8)
        raise SystemExit("width > 1 without row strides was not refused")
    except ValueError as e:
        assert "row stride" in str(e), e
    rs = {k: strides[k] for k in SL.BT_ARGS}
    SL.sparse_latent_attn_launcher(launch_w, 8, bt_row_strides=rs)(*([0] * (len(SL.ARG_NAMES) + 1)))
else:
    SL.sparse_latent_attn_launcher(launch_w, 8)(*([0] * (len(SL.ARG_NAMES) + 1)))
print("MK_BUILT " + json.dumps({"bt_args": list(SL.BT_ARGS)}))
"""


# The host child: fill the stage + mk_stage into a private kernel_src (with mk_runtime), then mk_stage.run on the
# synthetic bench at widths 1 and 4 (CPU tensors; the launch is compile-only, the stream a stand-in).
_HOST_CHILD = r"""
import importlib.util, json, os, shutil, sys, types
tdir, runtime, ks, name = sys.argv[1:5]
sys.dont_write_bytecode = True
def load(key, path):
    spec = importlib.util.spec_from_file_location(key, path); m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m; spec.loader.exec_module(m); return m
P = load("_slat_h_params", os.path.join(tdir, "params.py"))
M = load("_slat_h_model", os.path.join(tdir, "op_model.py"))
r = P.derive(M.op_spec(name), M.op_params(name))
assert r["ok"], r["reasons"]
with open(os.path.join(ks, "stage_sparse_latent_attn.py"), "w") as fh:
    fh.write(P.fill(P.template_source(), r["params"]))
shutil.copy(os.path.join(tdir, "mk_stage.py"), os.path.join(ks, "mk_stage.py"))
shutil.copytree(os.path.join(runtime, "mk_runtime"), os.path.join(ks, "mk_runtime"),
                ignore=shutil.ignore_patterns("__pycache__"))
sys.path.insert(0, ks)
import torch
import mk_stage as MS
MS.torch.cuda.current_stream = lambda *a, **k: types.SimpleNamespace(cuda_stream=0)
launched = []
real = MS.sparse_latent_attn_launcher
def spy(width, nb, **kw):
    launched.append((width, nb, kw.get("bt_row_strides")))
    return real(width, nb, **kw)
MS.sparse_latent_attn_launcher = spy
layer = M.Layer(name, "cpu")
res = {}
for w in (1, 4):
    kv = M.make_kv(name, 100, w, "cpu"); M.bind(layer, kv)
    ins = M.make_inputs(name, 100, w, "cpu")
    out, = MS.run(layer, **dict(ins, kv=kv))
    assert tuple(out.shape) == (w, MS.HIDDEN), out.shape
    res[w] = {"launch": [launched[-1][0], launched[-1][1], launched[-1][2]],
              "flags": [int(v["flags"].numel()) for k, v in MS._STATE.items() if (len(k) == 2) == (w == 1)],
              "tables": {n: list(t.shape) for n, t in kv.tables.items()}}
    if w > 1:
        bad = dict(ins); pn = M.SHAPES[name]["ports"]; bad[pn["pos"]] = ins[pn["pos"]][:2]
        try:
            MS.run(layer, **dict(bad, kv=kv)); raise SystemExit("short positions were not refused")
        except RuntimeError as e:
            assert "one position per decode row" in str(e), e
        k1 = M.make_kv(name, 100, 1, "cpu"); M.bind(layer, k1)
        try:
            MS.run(layer, **dict(ins, kv=k1)); raise SystemExit("a one-row table at width 4 was not refused")
        except RuntimeError as e:
            assert "reads row r" in str(e), e
print("MK_HOST " + json.dumps(res))
"""


def _isa_facts(text):
    vg = [int(v) for v in re.findall(r"\.amdhsa_next_free_vgpr\s+(\d+)", text)]
    pv = [int(v) for v in re.findall(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", text)]
    return vg, pv


@unittest.skipUnless(HAVE_FLYDSL, "flydsl")
class WidthCompileTest(unittest.TestCase):
    def _start(self, name, fill_w, launch_w):
        import json
        root = tempfile.mkdtemp(prefix="slat_width_compile_")
        ks, dump, cache = (os.path.join(root, d) for d in ("kernel_src", "dump", "cache"))
        for d in (ks, dump, cache):
            os.makedirs(d)
        env = dict(os.environ, COMPILE_ONLY="1", ARCH="gfx942", FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=dump,
                   FLYDSL_RUNTIME_CACHE_DIR=cache, FLYDSL_RUNTIME_ENABLE_CACHE="0", HIP_VISIBLE_DEVICES="",
                   CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.Popen([sys.executable, "-c", _CHILD, TDIR, RUNTIME, ks, name, str(fill_w), str(launch_w),
                              json.dumps(STRIDES)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True)
        return root, p

    def test_widths_build(self):
        spec = importlib.util.spec_from_file_location("_slat_c_model_parent", os.path.join(TDIR, "op_model.py"))
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        builds = [(n, fw, lw) for n in M.shape_names() for fw, lw in ((1, 1), (1, 4), (4, 1))]
        running = [(b, *self._start(*b)) for b in builds]
        isa = {}
        try:
            for b, root, p in running:
                out, err = p.communicate(timeout=1800)
                with self.subTest(shape=b[0], fill_width=b[1], launch_width=b[2]):
                    self.assertEqual(p.returncode, 0, (out[-2000:], err[-4000:]))
                    self.assertIn("MK_BUILT", out)
                    files = sorted(glob.glob(os.path.join(root, "dump", "**", "*final_isa.s"), recursive=True))
                    self.assertTrue(files, "no final ISA dumped")
                    text = "".join(open(f).read() for f in files)
                    vg, pv = _isa_facts(text)
                    self.assertTrue(vg and pv, "no .amdhsa_next_free_vgpr / private segment in the ISA")
                    self.assertEqual(max(pv), 0, f"{b}: scratch spill {pv}")
                    isa[b] = "\n".join(ln for ln in text.splitlines()
                                       if ln.startswith("\t") and not ln.lstrip().startswith((".", ";")))
        finally:
            for _, root, p in running:
                if p.poll() is None:
                    p.kill()
                shutil.rmtree(root, ignore_errors=True)
        for n in M.shape_names():
            if all((n, fw, lw) in isa for fw, lw in ((1, 1), (1, 4), (4, 1))):
                with self.subTest(shape=n, check="one copy serves every width"):
                    self.assertEqual(isa[(n, 4, 1)], isa[(n, 1, 1)])
                    self.assertNotEqual(isa[(n, 1, 4)], isa[(n, 1, 1)])

    def test_mk_stage_run_widths(self):
        """mk_stage.run at widths 1 and 4 on the bench's KV handle: width 1 launches as before (no row strides, the
        old scratch key), width 4 launches with each table's row stride and a 4-region flags scratch; positions
        that are not one per row and a one-row table at width 4 are refused."""
        import json
        name = "all_r8_noovl_fnuz_g1"
        root = tempfile.mkdtemp(prefix="slat_host_")
        ks, dump, cache = (os.path.join(root, d) for d in ("kernel_src", "dump", "cache"))
        for d in (ks, dump, cache):
            os.makedirs(d)
        env = dict(os.environ, COMPILE_ONLY="1", ARCH="gfx942", FLYDSL_DUMP_DIR=dump, FLYDSL_RUNTIME_CACHE_DIR=cache,
                   FLYDSL_RUNTIME_ENABLE_CACHE="0", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
                   PYTHONDONTWRITEBYTECODE="1", MK_STAGE_BLOCKS="8")
        try:
            r = subprocess.run([sys.executable, "-c", _HOST_CHILD, TDIR, RUNTIME, ks, name], env=env,
                               capture_output=True, text=True, timeout=1800)
            self.assertEqual(r.returncode, 0, (r.stdout[-2000:], r.stderr[-4000:]))
            res = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("MK_HOST ")).split(" ", 1)[1])
        finally:
            shutil.rmtree(root, ignore_errors=True)
        self.assertEqual(res["1"]["launch"], [1, 8, None])
        w4 = res["4"]
        self.assertEqual(w4["launch"][:2], [4, 8])
        rs = w4["launch"][2]
        self.assertEqual(sorted(rs), ["c_cmp_bt", "c_cst_bt", "c_swa_bt"])
        for k, role in (("c_swa_bt", "window"), ("c_cmp_bt", "compressed"), ("c_cst_bt", "compressor_state")):
            shape = w4["tables"][f"sparse_attn.{role}"]
            self.assertEqual(shape[0], 4)
            self.assertEqual(rs[k], shape[1])
        self.assertEqual(w4["flags"], [4 * res["1"]["flags"][0]])


if __name__ == "__main__":
    unittest.main()
