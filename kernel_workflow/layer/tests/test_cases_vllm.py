"""CPU tests of the vLLM-free parts of cases_vllm (block planning, step selection)."""

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import cases_vllm as CV  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


class CompactBlocksTest(unittest.TestCase):
    def test_one_sequence_matches_the_mimo_layout(self):
        # seq_len 1025, block 16, window of 128 tokens: logical blocks 56..64 -> compact 0..8, scratch 9.
        kw = {"seq_len": 1025, "first_block": (1025 - 128) // 16}
        n, scratch, rows = CV.compact_blocks([kw], 16)
        self.assertEqual((n, scratch, rows), (10, 9, [(56, 64, 0)]))

    def test_batch_gets_disjoint_compact_ranges(self):
        kws = [{"seq_len": 33, "first_block": 0}, {"seq_len": 20, "first_block": 1}]
        n, scratch, rows = CV.compact_blocks(kws, 16)
        self.assertEqual(rows, [(0, 2, 0), (1, 1, 3)])
        self.assertEqual((n, scratch), (5, 4))

    @unittest.skipUnless(HAVE_TORCH, "needs torch")
    def test_block_table_points_outside_windows_at_scratch(self):
        kws = [{"seq_len": 33, "first_block": 1}, {"seq_len": 20, "first_block": 1}]
        n, scratch, rows = CV.compact_blocks(kws, 16)
        bt = CV.block_table(rows, scratch, 3, torch, "cpu")
        self.assertEqual(bt.tolist(), [[scratch, 0, 1], [scratch, 2, scratch]])


class StepsNearTest(unittest.TestCase):
    def test_selects_by_bucket_and_width(self):
        def step(*lens):
            return {"extra": {"kv_window": [{"seq_len": n} for n in lens]}}
        ref = {"steps": [step(1025), step(1026), step(20481), step(1025, 1030), step(900)]}
        self.assertEqual(CV.steps_near(ref, 1024), [0, 1])
        self.assertEqual(CV.steps_near(ref, 20480), [2])
        self.assertEqual(CV.steps_near(ref, 1024, width=2), [3])


class IrDefaultsTest(unittest.TestCase):
    def test_sets_what_the_worker_sets(self):
        # Without it MiMo's RMSNorm ran native torch, not aiter, and missed the capture by ~0.5%.
        import types
        from unittest import mock
        calls = []
        ir = types.ModuleType("vllm.ir")
        ir.set_default_torch_wrap = lambda v: calls.append(("torch_wrap", v))
        fake = types.ModuleType("vllm")
        fake.ir = ir
        prio = types.SimpleNamespace(set_default=lambda: calls.append(("priority",)))
        cfg = types.SimpleNamespace(kernel_config=types.SimpleNamespace(ir_op_priority=prio),
                                    compilation_config=types.SimpleNamespace(ir_enable_torch_wrap=True))
        with mock.patch.dict(sys.modules, {"vllm": fake, "vllm.ir": ir}):
            CV._ir_defaults(cfg)
        self.assertEqual(calls, [("priority",), ("torch_wrap", True)])


class ReplayFrameworkStateTest(unittest.TestCase):
    def _fake_vllm(self, calls):
        import types

        class Op:
            def __init__(self, name):
                self.name, self.impls = name, {"aiter": 1, "vllm_c": 1, "native": 1}

            def set_default(self, prio):
                calls.append((self.name, prio))

        ir = types.ModuleType("vllm.ir")
        ir.set_default_torch_wrap = lambda v: calls.append(("torch_wrap", v))
        op = types.ModuleType("vllm.ir.op")
        op.IrOp = types.SimpleNamespace(registry={"rms_norm": Op("rms_norm")})
        plat = types.ModuleType("vllm.platforms")
        plat.current_platform = types.SimpleNamespace(import_ir_kernels=lambda: None)
        fake = types.ModuleType("vllm")
        fake.ir, ir.op = ir, op
        return {"vllm": fake, "vllm.ir": ir, "vllm.ir.op": op, "vllm.platforms": plat}

    def test_sets_the_captured_priorities(self):
        from unittest import mock
        calls = []
        with mock.patch.dict(sys.modules, self._fake_vllm(calls)):
            CV._replay_framework_state({"ir_op_priority": {"rms_norm": ["vllm_c", "native"]},
                                        "ir_torch_wrap": False})
        self.assertEqual(calls, [("rms_norm", ["vllm_c", "native"]), ("torch_wrap", False)])

    def test_unknown_op_or_provider_is_an_error_and_old_captures_are_left_alone(self):
        from unittest import mock
        calls = []
        with mock.patch.dict(sys.modules, self._fake_vllm(calls)):
            with self.assertRaises(RuntimeError):
                CV._replay_framework_state({"ir_op_priority": {"silu": ["native"]}})
            with self.assertRaises(RuntimeError):
                CV._replay_framework_state({"ir_op_priority": {"rms_norm": ["cutlass"]}})
            CV._replay_framework_state(None)
            CV._replay_framework_state({})
        self.assertEqual(calls, [])


@unittest.skipUnless(HAVE_TORCH and torch.cuda.is_available(), "needs torch and a GPU (LayerEnv.forward syncs the device)")
class ForwardTest(unittest.TestCase):
    def test_eager_call_leaves_the_inputs_alone(self):
        # The decoder layer adds into residual in place and returns it; a second call on the same
        # case must see the original inputs.
        import contextlib
        import types
        from unittest import mock

        def layer(hidden, residual):
            residual.add_(hidden)
            return hidden * 2, residual

        env = CV.LayerEnv()
        env.layer, env.vllm_config = layer, None
        fc = types.ModuleType("vllm.forward_context")
        fc.set_forward_context = lambda *a, **k: contextlib.nullcontext()
        h, r = torch.ones(2), torch.ones(2)
        with mock.patch.dict(sys.modules, {"vllm.forward_context": fc}):
            out1 = env.forward(None, h, r)
            out2 = env.forward(None, h, r)
        self.assertEqual(r.tolist(), [1.0, 1.0])
        self.assertEqual(out1[1].tolist(), out2[1].tolist())
        self.assertNotEqual(out1[1].data_ptr(), r.data_ptr())


def _step(seq_len, first_block=0, bs=32, hidden=None, residual=None):
    import torch
    h = torch.full((1, 8), 0.5) if hidden is None else hidden
    return {"args": [torch.tensor([seq_len - 1]), h, residual], "kwargs": {},
            "out": (h * 2, h * 3),
            "extra": {"block_size": bs, "kv_block_dim": 0, "slot_mapping": torch.tensor([7 * bs + (seq_len - 1) % bs]),
                      "kv_window": [{"seq_len": seq_len, "first_block": first_block, "block_ids": [],
                                     "pages": torch.zeros(1, 2, 4, dtype=torch.uint8)}]}}


class _FakeEnv:
    """decode_kv / forward as LayerEnv's, on CPU, recording what the cases asked for."""

    def __init__(self, steps):
        self.ref = {"steps": steps}
        self.device = torch.device("cpu")
        self.kv_calls = []

    def decode_kv(self, kws, offs, bs, page_shape, *, cache=None, pages=True):
        self.kv_calls.append({"seq_len": kws[0]["seq_len"], "new_cache": cache is None, "pages": pages})
        return CV.DecodeKV(torch.zeros(2) if cache is None else cache, None, None, torch.tensor([kws[0]["seq_len"]]))

    def fresh_kv(self, seq_lens, bs, page_shape, bps, *, cache=None, seed=None):
        self.kv_calls.append({"fresh": list(seq_lens), "new_cache": cache is None, "bps": bps,
                              "seed": None if seed is None else [tuple(p.shape) for p in seed]})
        return CV.DecodeKV(torch.zeros(2) if cache is None else cache, None, None, torch.tensor(seq_lens))

    def forward(self, kv, positions, hidden, residual):
        return hidden * 2, hidden * 3


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class DecoderCasesTest(unittest.TestCase):
    def _cases(self, steps, contexts=(1024,)):
        c = CV.DecoderCases("/nonexistent", target="m:C", prefix="p", contexts=list(contexts), widths=[1])
        c.env = _FakeEnv(steps)
        return c

    def test_consecutive_run_stops_at_a_layout_change(self):
        steps = [_step(1025 + i) for i in range(4)] + [_step(1029, first_block=1)] + [_step(1056), _step(1057)]
        self.assertEqual(CV.consecutive_run(steps, list(range(7)), 32, 8), [0, 1, 2, 3])
        # 1056 -> 1057 crosses into a new last block (token 1056 is block 33).
        self.assertFalse(CV.follows(steps[5], steps[6], 32))

    def test_sequence_seeds_the_cache_once(self):
        c = self._cases([_step(1025 + i) for i in range(7)])
        c.fresh_steps = 0
        seq = c.sequence_cases(None, None)
        self.assertEqual(len(seq), 5)
        self.assertEqual([k["new_cache"] for k in c.env.kv_calls], [True] + [False] * 4)
        self.assertEqual([k["pages"] for k in c.env.kv_calls], [True] + [False] * 4)
        caches = {id(s["args"][2].cache) for s in seq}
        self.assertEqual(len(caches), 1)

    def test_fresh_sequence_steps_read_the_captured_pages(self):
        steps = [_step(1025 + i) for i in range(5)]
        steps[0]["extra"]["window"] = 10
        c = self._cases(steps)
        seq = c.sequence_cases(None, None)
        fresh = seq[5:]
        # window 10 caps the run at 9 steps; block 32 -> one block per sequence.
        self.assertEqual(len(fresh), 9)
        calls = [k for k in c.env.kv_calls if "fresh" in k]
        self.assertEqual([k["fresh"] for k in calls], [[t] for t in range(1, 10)])
        # Every step its own cache, seeded with the window's first page (no step reads another's writes).
        self.assertEqual([k["new_cache"] for k in calls], [True] * 9)
        self.assertEqual({tuple(k["seed"]) for k in calls}, {((1, 2, 4),)})
        self.assertEqual({k["bps"] for k in calls}, {1})
        self.assertEqual(len({id(f["args"][2].cache) for f in fresh}), 9)
        self.assertEqual([int(f["args"][0][0][0]) for f in fresh], list(range(9)))
        self.assertTrue(all(f["ref"] is None for f in fresh))
        self.assertIsNone(fresh[0]["args"][0][2])
        self.assertFalse(torch.equal(fresh[0]["args"][0][1], fresh[1]["args"][0][1]))

    def test_fresh_sequence_default_crosses_two_blocks(self):
        c = self._cases([_step(1025 + i) for i in range(5)])
        self.assertEqual(len(c.fresh_sequence()), 2 * 32 + 2)
        last = [k for k in c.env.kv_calls if "fresh" in k][-1]
        self.assertEqual(last["bps"], 3)
        # A one-page window is repeated to fill the three blocks.
        self.assertEqual(last["seed"], [(3, 2, 4)])

    def test_fresh_steps_get_the_fresh_tol(self):
        c = self._cases([_step(1025 + i) for i in range(5)])
        meta = {"tol": 0.02, "numerics": {"layer_tol": 0.02, "layer_tol_derivation": {"derived": 0.3}}}
        seq = c.sequence_cases(None, meta)
        self.assertTrue(all("tol" not in s for s in seq[:5]))
        self.assertEqual({s["tol"] for s in seq[5:]}, {0.08})

    def test_fresh_tol(self):
        lt = {"layer_tol": 0.02}
        self.assertAlmostEqual(CV.fresh_tol({"numerics": lt}), 0.08)
        self.assertAlmostEqual(CV.fresh_tol({"numerics": dict(lt, layer_tol_derivation={"derived": 0.05})}), 0.05)
        self.assertAlmostEqual(CV.fresh_tol({"numerics": dict(lt, fresh_tol=0.03)}), 0.03)
        self.assertAlmostEqual(CV.fresh_tol({"tol": 0.01}), 0.04)
        self.assertIsNone(CV.fresh_tol({}))
        self.assertIsNone(CV.fresh_tol(None))

    def test_sequence_refuses_too_few_steps(self):
        c = self._cases([_step(1025), _step(1026), _step(1027)])
        with self.assertRaises(RuntimeError):
            c.sequence_cases(None, None)

    def test_missing_bucket_is_an_error(self):
        c = self._cases([_step(1025)], contexts=(1024, 20480))
        with self.assertRaises(RuntimeError):
            c.timing_cases(None, None)

    def test_random_keeps_ints_and_none_and_matches_rms(self):
        hid = torch.randn(1, 4096, dtype=torch.bfloat16) * 0.03
        c = self._cases([_step(1025, hidden=hid)])
        a, kw, kv = c.random_shapes(None, None)[0]["make_inputs"](torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(a[0], torch.tensor([1024])))
        self.assertIsNone(a[2])
        self.assertEqual((a[1].shape, a[1].dtype), (hid.shape, hid.dtype))
        self.assertFalse(torch.equal(a[1], hid))
        self.assertAlmostEqual(float(a[1].float().pow(2).mean().sqrt()), 0.03, delta=0.005)
        p, q = c.independence_pair(None, None)
        self.assertFalse(torch.equal(p[0][1], q[0][1]))

    def test_eager_refs_are_the_captured_outputs(self):
        c = self._cases([_step(1025 + i) for i in range(4)])
        eager = c.eager_cases(None, None)
        self.assertEqual(len(eager), 2)
        self.assertTrue(torch.equal(eager[0]["ref"][1], torch.full((1, 8), 1.5)))

    def test_replay_fills_static_buffers(self):
        c = self._cases([_step(1025 + i) for i in range(4)])
        r = c.replay(None, None)
        self.assertEqual(len(r["cases"]), 3)
        for case in r["cases"]:
            self.assertIsNone(case["ref"])
            r["fill"](case)
            r["run"]()
            out = r["read_out"]()
            self.assertTrue(torch.equal(out[0], case["_vals"][0] * 2))



@unittest.skipUnless(HAVE_TORCH, "needs torch")
class LiteOnlyTest(unittest.TestCase):
    """LayerEnv.build refuses a ut_mode dump task and a UT-lite input_source capture one (the development tree's)."""

    def _build(self, meta_json, source="prefix"):
        import json
        import tempfile
        import types
        from unittest import mock
        sr = types.SimpleNamespace(input_source=lambda t: source, load_for=lambda t, m, r: (None, False))
        with tempfile.TemporaryDirectory() as task:
            with open(os.path.join(task, "meta.json"), "w") as fh:
                json.dump(meta_json, fh)
            with mock.patch.object(CV, "_load", lambda t, n: sr if n == "synth_ref" else None):
                with self.assertRaises(NotImplementedError) as cm:
                    CV.LayerEnv.build(task, {}, 0, 1, None, prefix="p", engine={})
        return str(cm.exception)

    def test_dump_task_refused(self):
        self.assertIn("development tree", self._build({}))
        self.assertIn("development tree", self._build({"ut_mode": "dump"}))

    def test_capture_input_source_refused(self):
        self.assertIn("development tree", self._build({"ut_mode": "lite"}, source="capture"))


if __name__ == "__main__":
    unittest.main()
