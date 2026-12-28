"""hc_stream W8 order switches: the FlyDSL build of every order combination (CPU, compile only; needs flydsl).

For the DeepSeek-V4 bench shape (``dsv4_hc4_h4096_trunc``, n = 4, H 4096) and each of the four (post_order,
collapse_order) device orders -- (x_first, fma_seq) = the v1 build, (s0_first, fma_seq), (x_first, aiter_dpp4),
(s0_first, aiter_dpp4) -- the stage is filled from the template, built for gfx942 with ``COMPILE_ONLY=1`` (no GPU,
no launch) in a fresh subprocess (its own FlyDSL cache / dump dir under a temp dir), and its final ISA is read:
the build succeeds and ``.amdhsa_next_free_vgpr`` is within ``params.estimate`` (the number derive budgets with).
The op_model bench shapes are unchanged (adding an on-value shape would change test_params' shape tests); this
covers the FlyDSL types, op signatures and lowering of the on values that test_orders' numeric stand-in does not.
Skipped without flydsl (venv_ci); run in a FlyDSL image (e.g. mk-vllm-001) with HIP_VISIBLE_DEVICES empty.
"""

import glob
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)
LAYER = os.path.normpath(os.path.join(TDIR, "..", "..", ".."))
RUNTIME = os.path.join(LAYER, "runtime")
DSV4 = "dsv4_hc4_h4096_trunc"
COMBOS = [("x_first", "fma_seq"), ("s0_first", "fma_seq"), ("x_first", "aiter_dpp4"), ("s0_first", "aiter_dpp4")]

HAVE_FLYDSL = importlib.util.find_spec("flydsl") is not None

# The child: derive + fill the stage for one combination, import it from a private kernel_src dir and build the
# standalone launcher (width 1, 4 blocks) without executing it.
_CHILD = r"""
import importlib.util, json, os, sys
tdir, runtime, ks, name, po, co = sys.argv[1:7]
sys.dont_write_bytecode = True
sys.path.insert(0, runtime)
def load(key, path):
    spec = importlib.util.spec_from_file_location(key, path); m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m; spec.loader.exec_module(m); return m
P = load("_hc_c_params", os.path.join(tdir, "params.py"))
M = load("_hc_c_model", os.path.join(tdir, "op_model.py"))
op = M.op_params(name)
op.update({"post_order": po, "collapse_order": co})
r = P.derive(M.op_spec(name), op)
assert r["ok"], r["reasons"]
with open(os.path.join(ks, "stage_hc_stream.py"), "w") as fh:
    fh.write(P.fill(P.template_source(), r["params"]))
sys.path.insert(0, ks)
import stage_hc_stream as SH
assert (SH.POST_ORDER, SH.COLLAPSE_ORDER) == (po, co), (SH.POST_ORDER, SH.COLLAPSE_ORDER)
SH.hc_stream_launcher(1, 4)(*([0] * 14))
print("MK_ESTIMATE " + json.dumps(r["estimate"]))
"""


@unittest.skipUnless(HAVE_FLYDSL, "flydsl")
class OrderCompileTest(unittest.TestCase):
    def _build(self, po, co):
        root = tempfile.mkdtemp(prefix="hc_order_compile_")
        ks, dump, cache = (os.path.join(root, d) for d in ("kernel_src", "dump", "cache"))
        for d in (ks, dump, cache):
            os.makedirs(d)
        env = dict(os.environ, COMPILE_ONLY="1", ARCH="gfx942", FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=dump,
                   FLYDSL_RUNTIME_CACHE_DIR=cache, FLYDSL_RUNTIME_ENABLE_CACHE="0", HIP_VISIBLE_DEVICES="",
                   CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, "-c", _CHILD, TDIR, RUNTIME, ks, DSV4, po, co], env=env,
                           capture_output=True, text=True, timeout=1800)
        return root, r

    def test_every_order_combination_builds_within_the_estimate(self):
        import json
        import shutil
        vgprs, code = {}, {}
        for po, co in COMBOS:
            with self.subTest(post_order=po, collapse_order=co):
                root, r = self._build(po, co)
                try:
                    self.assertEqual(r.returncode, 0, (r.stdout[-2000:], r.stderr[-4000:]))
                    est = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("MK_ESTIMATE "))
                                     .split(" ", 1)[1])
                    isa = sorted(glob.glob(os.path.join(root, "dump", "**", "*final_isa.s"), recursive=True))
                    self.assertTrue(isa, "no final ISA dumped")
                    text = "".join(open(p).read() for p in isa)
                    got = [int(v) for v in re.findall(r"\.amdhsa_next_free_vgpr\s+(\d+)", text)]
                    self.assertTrue(got, "no .amdhsa_next_free_vgpr in the ISA")
                    vgprs[(po, co)] = max(got)
                    code[(po, co)] = "\n".join(ln for ln in text.splitlines()
                                               if ln.startswith("\t") and not ln.lstrip().startswith((".", ";")))
                    self.assertLessEqual(max(got), int(est["vgpr"]), (po, co, got, est))
                finally:
                    shutil.rmtree(root, ignore_errors=True)
        # each on value builds different instructions from the v1 build (else this test did not exercise it)
        if len(code) == len(COMBOS):
            v1 = code[("x_first", "fma_seq")]
            for combo in COMBOS[1:]:
                self.assertNotEqual(code[combo], v1, combo)
        print("hc_stream order builds (gfx942, next_free_vgpr):", vgprs, file=sys.stderr)


if __name__ == "__main__":
    unittest.main()
