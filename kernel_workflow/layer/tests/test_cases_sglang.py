"""CPU tests of the SGLang layer harness (cases_sglang.py) and capture (layer_capture_sglang.py).

No SGLang import: the SGLang objects a decoder layer sees (OwedOutput, ForwardBatch, ResidualStream, the
token pool) are faked with the attributes the code reads. The GPU path is exercised by the frozen task's
smoke / verify_freeze runs."""

import importlib.util
import os
import shutil
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

if torch is not None:
    import cases_sglang as CS
    import layer_capture_sglang as LCS


def _owed(value):
    owed = types.SimpleNamespace(group=types.SimpleNamespace(unique_name="tp:0"), complete_sum=None,
                                 reduce_to_dp_local=None)
    type(owed).__name__  # noqa: B018
    c = types.SimpleNamespace(value=value, owed=owed, update=types.SimpleNamespace())
    return types.SimpleNamespace(contribution=c)


class _Decode:
    def is_decode(self):
        return True


class _Extend:
    def is_decode(self):
        return False


@unittest.skipIf(torch is None, "needs torch")
class ConfigTest(unittest.TestCase):
    def test_truncated_config(self):
        cfg = {"num_hidden_layers": 4, "hybrid_layer_pattern": [0, 1, 1, 0], "moe_layer_freq": [0, 1, 1, 1],
               "other": [1, 2], "text_config": {"num_hidden_layers": 4, "x": [1, 2, 3, 4]}}
        o = CS.truncated_config(cfg, 3)
        self.assertEqual(o["num_hidden_layers"], 3)
        self.assertEqual(o["hybrid_layer_pattern"], [0, 1, 1])
        self.assertEqual(o["moe_layer_freq"], [0, 1, 1])
        self.assertNotIn("other", o)
        self.assertEqual(o["text_config"], {"num_hidden_layers": 3, "x": [1, 2, 3]})
        with self.assertRaises(ValueError):
            CS.truncated_config(cfg, 5)

    def test_req_rows_scale_with_the_widest_batch(self):
        """X1: handback's width-2 fallback copy of a width-1 task ran out of the worker's 256 request rows."""
        self.assertEqual(CS.LayerEnv._req_rows_needed({"widths": [1]}), CS.HARNESS_REQ_ROWS)
        self.assertEqual(CS.LayerEnv._req_rows_needed({}), CS.HARNESS_REQ_ROWS)
        self.assertEqual(CS.LayerEnv._req_rows_needed({"widths": [2]}), 2 * CS.HARNESS_REQ_ROWS)
        self.assertEqual(CS.LayerEnv._req_rows_needed({"widths": [1, 4]}), 4 * CS.HARNESS_REQ_ROWS)

    def test_tokens_needed_covers_two_steps_per_bucket(self):
        n = CS.LayerEnv._tokens_needed({"context_buckets": [1024, 20480, 131072], "widths": [1]})
        self.assertGreater(n, 2 * (1024 + 20480 + 131072))


@unittest.skipIf(torch is None, "needs torch")
class ServerArgsKwargsTest(unittest.TestCase):
    """ServerArgs kwargs by feature detection: a dataclass (older SGLang) or a msgspec Struct
    (``__struct_fields__``, newer), and the eager switch from the fields that exist."""

    @staticmethod
    def _dataclass(*names):
        import dataclasses
        return dataclasses.make_dataclass("ServerArgs", [(n, object, dataclasses.field(default=None)) for n in names])

    @staticmethod
    def _struct(*names):
        return type("ServerArgs", (), {"__struct_fields__": tuple(names)})

    BASE = ("model_path", "tp_size", "load_format", "skip_server_warmup", "json_model_override_args",
            "max_total_tokens", "max_running_requests", "swa_full_tokens_ratio", "kv_cache_dtype",
            "attention_backend", "context_length")

    def test_fields_of_a_dataclass_and_of_a_struct(self):
        self.assertEqual(CS.server_args_fields(self._dataclass("a", "b")), {"a", "b"})
        self.assertEqual(CS.server_args_fields(self._struct("a", "c")), {"a", "c"})
        self.assertIsNone(CS.server_args_fields(type("X", (), {})))

    def test_eager_kwargs(self):
        self.assertEqual(CS.eager_kwargs(None), {"disable_cuda_graph": True})
        self.assertEqual(CS.eager_kwargs({"disable_cuda_graph", "disable_decode_cuda_graph",
                                          "disable_prefill_cuda_graph"}), {"disable_cuda_graph": True})
        self.assertEqual(CS.eager_kwargs({"disable_decode_cuda_graph", "disable_prefill_cuda_graph"}),
                         {"disable_decode_cuda_graph": True, "disable_prefill_cuda_graph": True})
        with self.assertRaises(RuntimeError):
            CS.eager_kwargs({"disable_decode_cuda_graph"})

    def _harness(self, fields):
        return dict(model_path="/m", tp_size=4, load_format="auto", **CS.eager_kwargs(fields),
                    skip_server_warmup=True, json_model_override_args="{}", max_total_tokens=10,
                    max_running_requests=CS.HARNESS_REQ_ROWS, swa_full_tokens_ratio=1.0)

    def test_struct_server_args_drop_non_fields_and_capture_graph_switches(self):
        cls = self._struct(*(self.BASE + ("disable_cuda_graph", "disable_decode_cuda_graph",
                                          "disable_prefill_cuda_graph", "cuda_graph_backend_decode")))
        fields = CS.server_args_fields(cls)
        engine = {"kv_cache_dtype": "fp8_e4m3", "attention_backend": "triton", "context_length": 131336,
                  "tp_size": 4, "disable_decode_cuda_graph": True, "disable_prefill_cuda_graph": True,
                  "cuda_graph_backend_decode": "full", "mamba_max_states_per_path": None, "config": "x.yaml"}
        kw, dropped = CS.server_args_kwargs(fields, engine, self._harness(fields))
        self.assertEqual(dropped, ["config", "mamba_max_states_per_path"])
        self.assertTrue(set(kw) <= fields)
        self.assertIs(kw["disable_cuda_graph"], True)
        for k in ("disable_decode_cuda_graph", "disable_prefill_cuda_graph", "cuda_graph_backend_decode"):
            self.assertNotIn(k, kw)                       # the harness worker's eagerness is its own
        self.assertEqual((kw["kv_cache_dtype"], kw["attention_backend"]), ("fp8_e4m3", "triton"))
        self.assertEqual(kw["model_path"], "/m")

    def test_without_the_global_field_the_per_phase_fields_are_set(self):
        cls = self._dataclass(*(self.BASE + ("disable_decode_cuda_graph", "disable_prefill_cuda_graph")))
        fields = CS.server_args_fields(cls)
        kw, dropped = CS.server_args_kwargs(fields, {"kv_cache_dtype": "auto"}, self._harness(fields))
        self.assertEqual(dropped, [])
        self.assertNotIn("disable_cuda_graph", kw)
        self.assertTrue(kw["disable_decode_cuda_graph"] and kw["disable_prefill_cuda_graph"])
        cls(**kw)                                         # the constructor takes exactly these

    def test_unknown_fields_pass_everything_as_before(self):
        engine = {"kv_cache_dtype": "fp8_e4m3", "disable_cuda_graph": False, "port": 1}
        kw, dropped = CS.server_args_kwargs(None, engine, self._harness(None))
        self.assertEqual(dropped, [])
        self.assertEqual(kw["kv_cache_dtype"], "fp8_e4m3")
        self.assertIs(kw["disable_cuda_graph"], True)
        self.assertNotIn("port", kw)

    def test_a_missing_harness_field_is_an_error(self):
        fields = set(self.BASE + ("disable_cuda_graph",)) - {"swa_full_tokens_ratio"}
        with self.assertRaises(RuntimeError):
            CS.server_args_kwargs(fields, {}, self._harness(fields))


@unittest.skipIf(torch is None, "needs torch")
class OwnTest(unittest.TestCase):
    def test_metadata_tensors_are_owned(self):
        shared = torch.zeros(3)

        class Rail:
            def __init__(self):
                self.kv_indptr, self.kv_indices = shared, torch.arange(3)

        md = types.SimpleNamespace(kv_indptr=shared, num_kv_splits=torch.ones(1), windows={"swa": Rail()},
                                   extra={}, max_extend_len=None)
        own = CS._own(md, torch)
        shared.fill_(7)                          # the backend reuses its buffer for the next batch
        self.assertEqual(own.kv_indptr.tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(own.windows["swa"].kv_indptr.tolist(), [0.0, 0.0, 0.0])
        self.assertIsNot(own.windows["swa"], md.windows["swa"])
        self.assertIsNone(own.max_extend_len)


@unittest.skipIf(torch is None, "needs torch")
class RecorderTest(unittest.TestCase):
    def _layer(self):
        class Attn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.v_scale_folded = True

            def forward(self, x):
                return x * 2

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = Attn()
                self.mlp = torch.nn.Identity()
                self.layer_id = 5

            def forward(self, positions, hidden_states, forward_batch):
                part = hidden_states.contribution.value
                st = forward_batch.residual_stream
                st.residual = st.residual + part          # what attn_boundary.prepare writes
                h = self.self_attn(st.residual)
                return _owed(self.mlp(h))
        return Layer()

    def test_normalized_step(self):
        layer = self._layer()
        rec = LCS.SglRecorder(layer, boundaries=["self_attn", "mlp"], max_steps=2).install()
        res0, part = torch.ones(1, 4), torch.full((1, 4), 0.5)
        fb = types.SimpleNamespace(forward_mode=_Decode(), residual_stream=types.SimpleNamespace(residual=res0))
        layer(torch.tensor([7]), _owed(part), fb)
        fb_prefill = types.SimpleNamespace(forward_mode=_Extend(), residual_stream=types.SimpleNamespace(residual=res0))
        layer(torch.tensor([7, 8]), _owed(torch.ones(2, 4)), fb_prefill)       # not recorded (prefill)
        self.assertEqual(len(rec.steps), 1)
        st = rec.steps[0]
        pos, p_in, r_in = st["args"]
        self.assertEqual((pos.tolist(), p_in.tolist(), r_in.tolist()), ([7], part.tolist(), res0.tolist()))
        self.assertEqual(st["kwargs"], {})
        branch, r_out = st["out"]
        self.assertEqual(r_out.tolist(), [[1.5] * 4])
        self.assertEqual(branch.tolist(), [[3.0] * 4])
        self.assertEqual(st["stream_in"]["group"], "tp:0")
        self.assertFalse(st["stream_in"]["complete_sum"])
        self.assertEqual(st["boundaries"]["self_attn"][0]["out"].tolist(), [[3.0] * 4])
        p = rec.payload()
        self.assertEqual(p["call_names"], ["positions", "hidden_states", "residual"])
        self.assertEqual(p["framework"]["layer_flags"], {"self_attn.v_scale_folded": True})

    def test_layer_flags_roundtrip(self):
        layer = self._layer()
        LCS.apply_layer_flags(layer, {"self_attn.v_scale_folded": False})
        self.assertFalse(layer.self_attn.v_scale_folded)
        self.assertEqual(LCS.layer_flags(layer), {"self_attn.v_scale_folded": False})

    def test_kv_window_extra_reads_the_token_pool(self):
        layer = self._layer()
        attn = layer.self_attn
        attn.tp_k_head_num, attn.qk_head_dim, attn.layer_id, attn.sliding_window_size = 1, 3, 5, -1
        attn.k_scale, attn.v_scale, attn.k_scale_float, attn.v_scale_float = torch.tensor(1.0), torch.tensor(1.0), 1.0, 1.0
        k = torch.arange(10 * 3, dtype=torch.uint8).view(10, 1, 3)
        v = (100 + torch.arange(10 * 2, dtype=torch.uint8)).view(10, 1, 2)
        pool = types.SimpleNamespace(layers_mapping={5: (1, False)}, get_key_buffer=lambda i: k,
                                     get_value_buffer=lambda i: v, full_to_swa_index_mapping=None)
        r2t = torch.zeros(4, 16, dtype=torch.int32)
        r2t[2, :4] = torch.tensor([3, 7, 1, 9], dtype=torch.int32)
        fake = types.ModuleType("sglang.srt.model_executor.forward_context")
        fake.get_token_to_kv_pool = lambda: pool
        fake.get_req_to_token_pool = lambda: types.SimpleNamespace(req_to_token=r2t)
        fake.get_attn_backend = lambda: types.SimpleNamespace(max_kv_splits=16, forward_metadata=None)
        mods = {n: types.ModuleType(n) for n in ("sglang", "sglang.srt", "sglang.srt.model_executor")}
        mods["sglang.srt.model_executor"].forward_context = fake
        saved = {n: sys.modules.get(n) for n in list(mods) + [fake.__name__]}
        sys.modules.update(mods)
        sys.modules[fake.__name__] = fake
        try:
            fb = types.SimpleNamespace(seq_lens=torch.tensor([4]), req_pool_indices=torch.tensor([2]),
                                       out_cache_loc=torch.tensor([9]))
            rec = LCS.kv_window_extra()(layer, (torch.tensor([3]), None, fb), {}, None)
        finally:
            for n, m in saved.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m
        self.assertNotIn("_error", rec, rec.get("_error"))
        (w,) = rec["kv_window"]
        self.assertEqual((w["seq_len"], w["first_block"], w["block_ids"].tolist()), (4, 0, [3, 7, 1, 9]))
        self.assertEqual(tuple(w["pages"].shape), (4, 1, 1, 5))
        self.assertEqual(w["pages"][1, 0, 0].tolist(), k[7, 0].tolist() + v[7, 0].tolist())
        self.assertEqual((rec["block_size"], rec["kv_block_dim"], rec["window"]), (1, 0, None))
        self.assertEqual(rec["slot_mapping"].tolist(), [9])


@unittest.skipIf(torch is None, "needs torch")
class DecoderCasesTest(unittest.TestCase):
    def test_follows_is_one_token(self):
        def st(L):
            return {"extra": {"kv_window": [{"seq_len": L, "first_block": 0}]}}
        self.assertTrue(CS.DecoderCases._follows(st(10), st(11)))
        self.assertFalse(CS.DecoderCases._follows(st(10), st(12)))
        self.assertFalse(CS.DecoderCases._follows(st(10), {"extra": {}}))

    def test_vllm_helpers_reused(self):
        self.assertIs(CS.steps_near, CS.cv.steps_near)
        self.assertTrue(issubclass(CS.DecoderCases, CS.cv.DecoderCases))


_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
VCS = None      # variant_harness/cases_sglang.py (ReplayLayoutTest.setUpClass)


def _load_variant(d):
    """``scripts/variant_harness/cases_sglang.py`` -- handback's variant-only replay fix (``handback.VARIANT_FIXES``;
    the vendored ``scripts/cases_sglang.py`` stays the frozen tasks' copy) -- loaded the way a handback variant task
    holds it: in a flat dir beside the other harness files it loads by path (``d``: links to this tree's)."""
    for f in os.listdir(_SCRIPTS):
        if f.endswith(".py") and f != "cases_sglang.py":
            os.symlink(os.path.join(_SCRIPTS, f), os.path.join(d, f))
    shutil.copy2(os.path.join(_SCRIPTS, "variant_harness", "cases_sglang.py"), os.path.join(d, "cases_sglang.py"))
    spec = importlib.util.spec_from_file_location("_variant_cases_sglang", os.path.join(d, "cases_sglang.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _layout_env(index_k=True, ps=4):
    """A LayerEnv with only what decode_kv / _layout_ids read: an allocator handing out ascending whole pages,
    request rows, and recorders for the seeding calls."""
    env = VCS.LayerEnv.__new__(VCS.LayerEnv)
    env.index_k = (None, ps, 1) if index_k else None
    nxt = {"tok": 100 * ps, "row": 1}

    def alloc(n):                     # fw_sglang.alloc_tokens: whole pages, the first n rows returned
        want = -(-int(n) // ps) * ps
        out = torch.arange(nxt["tok"], nxt["tok"] + want, dtype=torch.int64)
        nxt["tok"] += want
        return out[:int(n)]

    def row():
        nxt["row"] += 1
        return nxt["row"] - 1
    env._alloc_tokens, env._req_row = alloc, row
    env.r2t = types.SimpleNamespace(req_to_token=torch.zeros(8, 256, dtype=torch.int64))
    env.seeded, env.seeded_index = [], []
    env._layer_rows = lambda ids: ids
    env._seed = lambda rows, pages: env.seeded.append(rows.clone())
    env._seed_index_k = lambda ids, kw: env.seeded_index.append(LCS.index_k_pages_of(ids, ps))
    env._kv = lambda token_ids, req_rows, lens: types.SimpleNamespace(token_ids=token_ids, req_rows=req_rows,
                                                                      lens=lens)
    return env


def _recycled(ps=4):
    """Captured locations of one 23-token row on recycled pages (the live reference's layout of handback's width-5
    row 0 at ctx 8192, scaled down): positions 0..11 on pages 9..11, 12..19 on pages 2..3, 20..22 on page 20."""
    return torch.cat([torch.arange(9 * ps, 12 * ps), torch.arange(2 * ps, 4 * ps), torch.arange(20 * ps, 20 * ps + 3)])


@unittest.skipIf(torch is None, "needs torch")
class ReplayLayoutTest(unittest.TestCase):
    """A DSA layer's replay KV in the capture's physical order: the indexer's canonical top-k sorts physical slots, so
    the sparse attention sums in the layout's order (handback GLM-5.3 dense width-5 fallback, ctx 8192: row 0 sat on
    recycled pages and its replay on ascending fresh pages was ~0.5 % off; the capture's layout replayed exactly).
    The fix is variant-only (handback's variants; the frozen tasks' vendored copy, scripts/cases_sglang.py, is not
    changed): it is tested from scripts/variant_harness/cases_sglang.py."""

    @classmethod
    def setUpClass(cls):
        global VCS
        cls._d = tempfile.mkdtemp(prefix="variant_harness_")
        VCS = _load_variant(cls._d)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._d, ignore_errors=True)

    def test_the_vendored_copy_is_the_base(self):
        self.assertFalse(hasattr(CS.LayerEnv, "_layout_ids"))
        self.assertTrue(hasattr(VCS.LayerEnv, "_layout_ids"))

    def assert_same_order(self, ids, cap):
        n = int(cap.shape[0])
        a, b = ids[:n], cap
        self.assertTrue(torch.equal(a.unsqueeze(0) < a.unsqueeze(1), b.unsqueeze(0) < b.unsqueeze(1)))

    def test_layout_follows_the_captured_page_order(self):
        env, cap = _layout_env(), _recycled()
        ids = env._layout_ids(cap, 23)
        self.assertEqual(ids.shape[0], 23)
        self.assertEqual(LCS.index_k_pages_of(ids, 4).shape[0], 6)          # page aligned, one page per 4 positions
        self.assertEqual(len(set(ids.tolist())), 23)
        self.assert_same_order(ids, cap)
        self.assertTrue(bool((ids[:23] % 4 == cap % 4).all()))
        self.assertFalse(torch.equal(torch.argsort(ids), torch.arange(23)))     # not the old ascending layout

    def test_spare_positions_follow_the_last_captured_page(self):
        env, cap = _layout_env(), _recycled()
        ids = env._layout_ids(cap, 27)                 # 23 captured + 4 spare (a sequence run past the window)
        self.assert_same_order(ids, cap)
        self.assertEqual(int(ids[23]) // 4, int(ids[22]) // 4)                  # position 23 shares position 22's page
        self.assertTrue(bool((ids[24:] > ids[:24].max()).all()))                 # a new page, after every captured one
        LCS.index_k_pages_of(ids, 4)

    def test_decode_kv_lays_out_a_dsa_row_from_its_block_ids(self):
        env, cap = _layout_env(), _recycled()
        win = {"seq_len": 23, "first_block": 0, "pages": torch.zeros(23, 1, 1, 2), "block_ids": cap}
        kv = env.decode_kv([win, dict(win, block_ids=torch.arange(4 * 40, 4 * 40 + 23))])
        self.assert_same_order(kv.token_ids[0], cap)
        self.assertTrue(torch.equal(torch.argsort(kv.token_ids[1]), torch.arange(23)))
        self.assertEqual([int(x) for x in env.r2t.req_to_token[kv.req_rows[0], :23]], kv.token_ids[0].tolist())
        self.assertTrue(torch.equal(env.seeded[0], kv.token_ids[0]))
        # spare: the layout of a later step of the same rows (its block_ids cover the spare positions)
        later = torch.cat([cap, torch.tensor([cap[-1] + 1, 21 * 4, 21 * 4 + 1])])
        kv = env.decode_kv([win], spare=3, layouts=[later])
        self.assertEqual(kv.token_ids[0].shape[0], 26)
        self.assert_same_order(kv.token_ids[0], later)

    def test_without_index_k_or_block_ids_the_layout_is_the_allocators(self):
        cap = _recycled()
        win = {"seq_len": 23, "first_block": 0, "pages": torch.zeros(23, 1, 1, 2), "block_ids": cap}
        for env, w in ((_layout_env(index_k=False), win), (_layout_env(), {k: v for k, v in win.items()
                                                                           if k != "block_ids"})):
            kv = env.decode_kv([w], spare=2)
            ids = kv.token_ids[0]
            self.assertEqual(ids.tolist(), list(range(int(ids[0]), int(ids[0]) + 25)))

    def test_sequence_run_lays_out_from_the_last_step(self):
        cap = _recycled()
        seen = {}

        def step(L):
            return {"extra": {"kv_window": [{"seq_len": L, "first_block": 0, "block_ids": cap[:L]}]}}

        class Env:
            ref = {"steps": [step(19), step(20), step(21), step(22)]}

            def decode_kv(self, kws, spare=0, layouts=None):
                seen.update(kws=kws, spare=spare, layouts=layouts)
                return "kv0"

            def advance(self, kv, k):
                return f"kv{k}"
        dc = VCS.DecoderCases.__new__(VCS.DecoderCases)
        dc.env, dc.seq_steps, dc.min_seq_steps = Env(), 4, 3
        dc.sigs = lambda: [("w1_ctx16", 1, 16, [0, 1, 2, 3])]
        dc.args = lambda s, kv: kv
        dc.ref_out = lambda s: None
        out = dc._seq_run(dc.sigs())
        self.assertEqual([c["args"] for c in out], ["kv0", "kv1", "kv2", "kv3"])
        self.assertEqual(seen["spare"], 3)
        self.assertTrue(torch.equal(seen["layouts"][0], cap[:22]))


if __name__ == "__main__":
    unittest.main()
