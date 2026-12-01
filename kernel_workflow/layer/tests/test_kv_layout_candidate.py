"""R5: a Contract-built kernel's candidate legs get the Contract's KV layout; native legs keep the task's replay layout.

CPU tests of the pieces: fuse_gate prepare writes kernel_src/mk_kv_layout.json (not with --from-layer-task), check warns
(verdict unchanged) when it is missing or the task's harness predates it; mp_harness._leg_env sets MK_KV_LAYOUT=contract
only on the candidate overlay of a task whose kernel_src declares it (never inherited, never from meta.regime.env);
cases_vllm.contract_kv_requested reads it.
The GPU side (LayerEnv.planned_kv cleared -> the plain block-outermost cache) is checked by the R5 runs
(<dev>/ut_lite_fu2/patches/R5.md)."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import cases_vllm as CV  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except ImportError:  # a CPU box without torch: the torch tests skip, as elsewhere in the suite
    HAVE_TORCH = False
import fuse_gate as G  # noqa: E402
import mp_harness as mp  # noqa: E402

STAGES = {"stages": [
    {"id": "attn", "kind": "compute", "inputs": [], "outputs": [],
     "kv_write": {"numerics": {"tol": 0.0},
                  "layout": {"kv_strides": {"page": 4096, "head": 2048, "pos": 8, "v_offset": 2048},
                             "kv_fmt": "bf16", "kv_heads": 1, "qk": 128, "v": 128, "block_size": 16}}}]}


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="kvlay_")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def task(self, marker=None, harness_aware=True):
        """A task dir with kernel_src/ (and its mk_kv_layout.json when ``marker``) and the two overlays."""
        t = os.path.join(self.root, "task")
        os.makedirs(os.path.join(t, "kernel_src"), exist_ok=True)
        os.makedirs(os.path.join(t, "_cand_overlay"), exist_ok=True)
        os.makedirs(os.path.join(t, "baseline_overlay"), exist_ok=True)
        if marker is not None:
            with open(os.path.join(t, "kernel_src", mp.KV_LAYOUT_FILE), "w") as fh:
                fh.write(marker if isinstance(marker, str) else json.dumps(marker))
        with open(os.path.join(t, "mp_harness.py"), "w") as fh:
            fh.write("KV_LAYOUT_FILE = 'mk_kv_layout.json'\n" if harness_aware else "# vendored before R5\n")
        return t


class CandidateKvLayout(_Tmp):
    def test_only_the_candidate_overlay_of_a_declaring_kernel_src_asks_for_the_contract_layout(self):
        t = self.task({"cache": "contract"})
        self.assertEqual(mp.candidate_kv_layout(os.path.join(t, "_cand_overlay")), "contract")
        self.assertEqual(mp.candidate_kv_layout(os.path.join(t, "_cand_overlay") + "/"), "contract")
        self.assertIsNone(mp.candidate_kv_layout(os.path.join(t, "baseline_overlay")))
        self.assertIsNone(mp.candidate_kv_layout("/ovl"))
        self.assertIsNone(mp.candidate_kv_layout(None))

    def test_no_file_no_override(self):
        t = self.task(None)
        self.assertIsNone(mp.candidate_kv_layout(os.path.join(t, "_cand_overlay")))

    def test_a_bad_declaration_is_refused_not_ignored(self):
        t = self.task({"cache": "planned"})
        with self.assertRaises(RuntimeError):
            mp.candidate_kv_layout(os.path.join(t, "_cand_overlay"))
        t = self.task("{not json")
        with self.assertRaises(RuntimeError):
            mp.candidate_kv_layout(os.path.join(t, "_cand_overlay"))

    def test_leg_env_sets_it_on_the_candidate_leg_only_and_never_inherits_it(self):
        t = self.task({"cache": "contract"})
        meta = {"tp": 1, "regime": {"env": {mp.KV_LAYOUT_ENV: "contract"}}}
        with mock.patch.dict(os.environ, {mp.KV_LAYOUT_ENV: "contract"}):
            _, native = mp._leg_env(meta, os.path.join(t, "baseline_overlay"), devices=["0"])
            _, cand = mp._leg_env(meta, os.path.join(t, "_cand_overlay"), devices=["0"])
        self.assertNotIn(mp.KV_LAYOUT_ENV, native)       # neither from the caller nor from meta.regime.env
        self.assertEqual(cand[mp.KV_LAYOUT_ENV], "contract")
        t2 = os.path.join(self.root, "t2")
        shutil.copytree(t, t2)
        os.remove(os.path.join(t2, "kernel_src", mp.KV_LAYOUT_FILE))
        with mock.patch.dict(os.environ, {mp.KV_LAYOUT_ENV: "contract"}):
            _, stub = mp._leg_env({"tp": 1}, os.path.join(t2, "_cand_overlay"), devices=["0"])
        self.assertNotIn(mp.KV_LAYOUT_ENV, stub)          # the Freeze stub: the task's replay layout, as before

    def test_the_same_names_in_cases_vllm_and_fuse_gate(self):
        self.assertEqual(CV.KV_LAYOUT_ENV, mp.KV_LAYOUT_ENV)
        self.assertEqual(G.KV_LAYOUT_FILE, mp.KV_LAYOUT_FILE)
        self.assertIn(G.KV_LAYOUT_DOC["cache"], mp.KV_LAYOUTS)

    def test_cases_vllm_reads_the_request(self):
        self.assertTrue(CV.contract_kv_requested({"MK_KV_LAYOUT": "contract"}))
        self.assertFalse(CV.contract_kv_requested({}))
        self.assertFalse(CV.contract_kv_requested({"MK_KV_LAYOUT": "planned"}))
        with mock.patch.dict(os.environ, {"MK_KV_LAYOUT": "contract"}):
            self.assertTrue(CV.contract_kv_requested())

    def test_layer_env_build_clears_planned_kv_after_choosing_it(self):
        # source order: the request overrides the planned layout (lite-prefix), nothing else
        import inspect
        src = inspect.getsource(CV.LayerEnv.build)
        i, j = src.index("self.planned_kv = "), src.index("self.kv_contract = contract_kv_requested()")
        self.assertLess(i, j)
        self.assertIn("if self.kv_contract:\n            self.planned_kv = False", src[j:])


class FuseGateKvLayout(_Tmp):
    def test_write_records_the_contract_strides(self):
        c = os.path.join(self.root, "contract")
        os.makedirs(c)
        with open(os.path.join(c, "stages.json"), "w") as fh:
            json.dump(STAGES, fh)
        ws = os.path.join(self.root, "ws")
        p = G.write_kv_layout(ws, c)
        doc = json.load(open(p))
        self.assertEqual(p, os.path.join(ws, "kernel_src", "mk_kv_layout.json"))
        self.assertEqual(doc["cache"], "contract")
        self.assertEqual(doc["kv_strides"]["v_offset"], 2048)
        self.assertEqual(doc["block_size"], 16)
        self.assertEqual(json.load(open(G.write_kv_layout(os.path.join(self.root, "ws2"), None)))["cache"], "contract")
        self.assertEqual(json.load(open(G.write_kv_layout(os.path.join(self.root, "ws3"),
                                                          os.path.join(self.root, "nope"))))["cache"], "contract")

    def test_check_warns_without_the_file_or_with_a_pre_r5_harness(self):
        t = self.task(None)
        w = G.kv_layout_warnings(t)
        self.assertEqual(len(w), 1)
        self.assertIn("mk_kv_layout.json missing", w[0])
        t = self.task({"cache": "contract"}, harness_aware=False)
        w = G.kv_layout_warnings(t)
        self.assertEqual(len(w), 1)
        self.assertIn("vendored before R5", w[0])
        t = self.task({"cache": "contract"}, harness_aware=True)
        self.assertEqual(G.kv_layout_warnings(t), [])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ContractLegCacheTest(unittest.TestCase):
    """The same captured pages through decode_kv / fresh_kv: a planned leg (engine layout: a K/V-outermost strided view)
    and a candidate leg with MK_KV_LAYOUT=contract (planned_kv cleared as LayerEnv.build does) hold the SAME logical KV;
    only the candidate's is the plain contiguous block-outermost tensor the Contract's kv_strides address."""

    class _Env:
        device = "cpu"

        def __init__(self, planned):
            self.planned_kv = planned
            self.calls = []

        def metadata(self, seq_lens, bt, slots):
            return None

        def planned_cache(self, n_blocks, page_shape, dtype):
            self.calls.append(int(n_blocks))
            raw = torch.zeros([page_shape[0], int(n_blocks)] + list(page_shape[1:]), dtype=dtype)
            return raw.transpose(0, 1)

    def env(self, environ):
        """planned_kv as LayerEnv.build leaves it on a planned task for a leg with ``environ``."""
        e = self._Env(True)
        e.kv_contract = CV.contract_kv_requested(environ)
        if e.kv_contract:
            e.planned_kv = False
        return e

    def test_decode_kv_same_logical_pages_contract_strides_only_on_the_candidate(self):
        p = torch.randn(3, 2, 16, 8, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
        kw = {"seq_len": 40, "first_block": 0, "block_ids": torch.tensor([5, 6, 7]), "pages": p}
        native, cand = self.env({}), self.env({CV.KV_LAYOUT_ENV: "contract"})
        kn = CV.LayerEnv.decode_kv(native, [kw], [7], 16, list(p.shape[1:]))
        kc = CV.LayerEnv.decode_kv(cand, [kw], [7], 16, list(p.shape[1:]))
        self.assertEqual((native.calls, cand.calls), ([4], []))
        self.assertTrue(torch.equal(kn.cache, kc.cache))                  # same logical KV
        self.assertFalse(kn.cache.is_contiguous())
        self.assertTrue(kc.cache.is_contiguous())
        # the Contract's addressing (page = 2*16*8 elements, V half at +16*8) reads the captured pages only on the candidate
        page, voff = 2 * 16 * 8, 16 * 8
        flat_c = torch.as_strided(kc.cache, (kc.cache.numel(),), (1,), 0)
        flat_n = torch.as_strided(kn.cache, (kn.cache.numel(),), (1,), 0)
        self.assertTrue(torch.equal(flat_c[1 * page + voff:1 * page + 2 * voff].view(16, 8), p[1, 1]))
        self.assertFalse(torch.equal(flat_n[1 * page + voff:1 * page + 2 * voff].view(16, 8), p[1, 1]))

    def test_fresh_kv_follows_the_same_rule(self):
        seed = [torch.randn(2, 2, 16, 8, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)]
        native, cand = self.env({}), self.env({CV.KV_LAYOUT_ENV: "contract"})
        kn = CV.LayerEnv.fresh_kv(native, [20], 16, [2, 16, 8], 2, seed=seed)
        kc = CV.LayerEnv.fresh_kv(cand, [20], 16, [2, 16, 8], 2, seed=seed)
        self.assertEqual((native.calls, cand.calls), ([3], []))
        self.assertTrue(torch.equal(kn.cache, kc.cache))
        self.assertTrue(kc.cache.is_contiguous())
        self.assertFalse(kn.cache.is_contiguous())


if __name__ == "__main__":
    unittest.main()
