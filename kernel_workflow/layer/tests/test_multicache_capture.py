"""CPU tests (T6a): capture of a decoder layer with several KV caches.

A layer may own several KV-cache modules registered in vLLM's static_forward_context under their prefix
(no ``layer_name``): here a compressed cache (one entry per 4 tokens, slots in entry units, metadata
without seq_lens), a sliding-window cache (``window_size``) whose metadata carries the step's seq_lens,
and a fp32 state cache (``sliding_window``, block 2, no seq_lens), plus a registered module whose cache
stays empty. Every allocated cache is captured with its own geometry; a single-cache layer keeps the
legacy record byte for byte; the reader (verify_freeze.check_reference_io) goes through ``kv_entries``;
cases_vllm refuses a multi-cache reference; the layer constructor's extra arguments are recorded to
``layer_weights/ctor.json``.
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)
# development data (MK_DEV_DATA: the dev data root); absent -> the identity guard is skipped
_BASELINE_LC = os.path.join(os.environ.get("MK_DEV_DATA") or "<dev>", "fc_test_v3/T6/pre_T6a/scripts/layer_capture.py")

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


if HAVE_TORCH:
    import layer_capture as LC

    class _Spec:
        def __init__(self, block_size, tokens_per_state=1, sliding_window=None, dtype=torch.uint8):
            self.block_size, self.tokens_per_state = block_size, tokens_per_state
            self.sliding_window, self.dtype = sliding_window, dtype
            self.page_size_bytes = 64

    class _Cache(nn.Module):
        """A KV-cache module registered by prefix, without layer_name."""

        def __init__(self, prefix, shape=None, dtype=torch.uint8, spec=None, **attrs):
            super().__init__()
            self.prefix = prefix
            n = 1
            for x in shape or ():
                n *= x
            self.kv_cache = (torch.arange(n, dtype=torch.float32).view(*shape).to(dtype)
                             if shape else torch.tensor([]))
            self._spec = spec
            for k, v in attrs.items():
                setattr(self, k, v)

        def get_kv_cache_spec(self, vllm_config):
            if isinstance(self._spec, Exception):
                raise self._spec
            return self._spec

    class _Compressor(nn.Module):
        def __init__(self, p):
            super().__init__()
            self.state_cache = _Cache(p + ".compressor.state_cache", (40, 2, 3), torch.float32,
                                      _Spec(2, 1, 4, torch.float32), sliding_window=4)

    class _Attn(nn.Module):
        def __init__(self, p, idx_spec=None):
            super().__init__()
            self.prefix = p
            self.window_size = 6        # like the real attention: the layer's SWA window, not this cache's
            # compressed: 16 tokens per block = 4 entries x 4 tokens
            self.kv_cache = torch.arange(12 * 4 * 6, dtype=torch.float32).view(12, 4, 6).to(torch.uint8)
            self.swa_cache = _Cache(p + ".swa_cache", (20, 4, 6), spec=_Spec(4, 1, 6), window_size=6)
            self.compressor = _Compressor(p)
            self.indexer = _Cache(p + ".indexer.k_cache", None, spec=idx_spec)   # registered, never allocated

        def get_kv_cache_spec(self, vllm_config):
            return _Spec(16, 4)

    class _Layer(nn.Module):
        def __init__(self, i=2, idx_spec=None):
            super().__init__()
            self.layer_idx = i
            self.attn = _Attn(f"model.layers.{i}.attn", idx_spec)
            self.ffn = nn.Linear(2, 2)

    def _registry(layer):
        return {m.prefix: m for m in layer.modules() if hasattr(m, "prefix") and hasattr(m, "kv_cache")}

    L = 36  # tokens; the decode token is 35
    BT_C = torch.tensor([[5, 2, 9, 0]], dtype=torch.int32)                       # compressed, 16 tok/block
    BT_S = torch.tensor([[0, 1, 3, 7, 10, 11, 12, 13, 4, 0]], dtype=torch.int32)  # swa, 4 tok/block
    BT_T = torch.arange(20, dtype=torch.int32).view(1, 20).clone()               # state, 2 tok/block
    BT_T[0, 16], BT_T[0, 17] = 31, 6
    SLOT_C = 9 * 4 + (35 // 4) % 4     # entry slot: block 9, entry 8 % 4 = 0
    SLOT_S = 4 * 4 + 35 % 4            # token slot in block 4
    SLOT_T = 6 * 2 + 35 % 2

    def _metadata(slot_c=SLOT_C):
        ns = types.SimpleNamespace
        return {
            "model.layers.2.attn": ns(block_table=BT_C.clone(), slot_mapping=torch.tensor([slot_c]), block_size=16,
                                      max_seq_len=L, num_actual_tokens=1),
            "model.layers.2.attn.swa_cache": ns(block_table=BT_S.clone(), slot_mapping=torch.tensor([SLOT_S]),
                                                block_size=4, seq_lens=torch.tensor([L], dtype=torch.int32),
                                                query_start_loc=torch.tensor([0, 1], dtype=torch.int32)),
            "model.layers.2.attn.compressor.state_cache": ns(block_table=BT_T.clone(), block_size=2,
                                                             slot_mapping=torch.tensor([SLOT_T])),
        }

    class _FakeVllm:
        """sys.modules fakes: vllm, vllm.forward_context (attn_metadata + no_compile_layers), vllm.config."""

        def __init__(self, layer, md, cfg=True):
            self.reg = _registry(layer)
            self.ctx = types.SimpleNamespace(attn_metadata=md, no_compile_layers=self.reg)
            fc = types.ModuleType("vllm.forward_context")
            fc.get_forward_context = lambda: self.ctx
            fc.is_forward_context_available = lambda: True
            vc = types.ModuleType("vllm.config")
            self.cfg = types.SimpleNamespace(compilation_config=types.SimpleNamespace(
                static_forward_context=self.reg)) if cfg else None
            vc.get_current_vllm_config_or_none = lambda: self.cfg
            self.mods = {"vllm": types.ModuleType("vllm"), "vllm.forward_context": fc, "vllm.config": vc,
                         "vllm.v1": None, "vllm.v1.kv_cache_interface": None, "vllm.v1.worker.gpu.attn_utils": None}

        def patch(self):
            return mock.patch.dict(sys.modules, self.mods)

    def _capture(layer=None, md=None, cfg=True, window=None, no_ctx=False):
        layer = layer or _Layer()
        f = _FakeVllm(layer, md or _metadata(), cfg)
        if no_ctx:
            def _raise():
                raise AssertionError("Forward context is not set")
            f.mods["vllm.forward_context"].get_forward_context = _raise
            f.mods["vllm.forward_context"].is_forward_context_available = lambda: False
        with f.patch():
            ex = LC.kv_window_extra(window)
            return layer, ex(layer, (), {}, None)

    class _Std(nn.Module):
        """A vLLM Attention-like module: layer_name == its registry key, 4-D cache."""

        def __init__(self, name):
            super().__init__()
            self.layer_name = name
            self.kv_cache = torch.arange(6 * 2 * 4 * 3, dtype=torch.float32).view(6, 2, 4, 3)
            self.sliding_window = None
            self._k_scale = torch.tensor(0.5)

    class _StdLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 1
            self.self_attn = nn.Module()
            self.self_attn.attn = _Std("model.layers.1.self_attn.attn")

    def _std_capture(mod, window=None, no_ctx=False):
        layer = _StdLayer()
        md = types.SimpleNamespace(seq_lens=torch.tensor([10, 3], dtype=torch.int32),
                                   query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
                                   slot_mapping=torch.tensor([0 * 4 + 1, 5 * 4 + 2]), max_seq_len=10,
                                   block_table=torch.tensor([[1, 3, 0, 0], [5, 0, 0, 0]], dtype=torch.int32))
        ctx = types.SimpleNamespace(attn_metadata={"model.layers.1.self_attn.attn": md},
                                    no_compile_layers={"model.layers.1.self_attn.attn": layer.self_attn.attn})
        fc = types.ModuleType("vllm.forward_context")
        fc.get_forward_context = lambda: ctx
        fc.is_forward_context_available = lambda: True
        if no_ctx:
            def _raise():
                raise AssertionError("Forward context is not set")
            fc.get_forward_context, fc.is_forward_context_available = _raise, lambda: False
        vc = types.ModuleType("vllm.config")
        vc.get_current_vllm_config_or_none = lambda: None
        with mock.patch.dict(sys.modules, {"vllm": types.ModuleType("vllm"), "vllm.forward_context": fc,
                                           "vllm.config": vc}):
            return mod.kv_window_extra(window)(layer, (), {}, None)

    def _describe(v):
        """A torch-version-independent frozen form of a record: tensors as [T, dtype, shape, values]."""
        if torch.is_tensor(v):
            return ["T", str(v.dtype), list(v.shape), v.flatten().tolist()]
        if isinstance(v, dict):
            return [[k, _describe(x)] for k, x in v.items()]
        if isinstance(v, list):
            return ["L"] + [_describe(x) for x in v]
        return v

    def _std_pages(ids):
        return _describe(torch.arange(6 * 2 * 4 * 3, dtype=torch.float32).view(6, 2, 4, 3)[ids])

    # The pre-T6a single-cache record of _std_capture, frozen (checked equal to the pre-T6a code's output).
    FROZEN_STD = [
        ["layer_name", "model.layers.1.self_attn.attn"], ["attn_module", "self_attn.attn"],
        ["seq_lens", ["T", "torch.int32", [2], [10, 3]]], ["query_start_loc", ["T", "torch.int32", [3], [0, 1, 2]]],
        ["slot_mapping", ["T", "torch.int64", [2], [1, 22]]], ["max_seq_len", 10],
        ["k_scale", ["T", "torch.float32", [], [0.5]]], ["kv_cache_shape", ["L", 6, 2, 4, 3]],
        ["kv_cache_dtype", "torch.float32"], ["kv_block_dim", 0], ["block_size", 4], ["window", None],
        ["block_table", ["T", "torch.int32", [2, 3], [1, 3, 0, 5, 0, 0]]],
        ["kv_window", ["L",
                       [["seq_len", 10], ["first_block", 0], ["block_ids", ["T", "torch.int64", [3], [1, 3, 0]]],
                        ["pages", None]],
                       [["seq_len", 3], ["first_block", 0], ["block_ids", ["T", "torch.int64", [1], [5]]],
                        ["pages", None]]]]]
    FROZEN_STD[-1][1][1][3][1] = _std_pages([1, 3, 0])
    FROZEN_STD[-1][1][2][3][1] = _std_pages([5])

    def _saved_bytes(obj):
        buf = io.BytesIO()
        torch.save(obj, buf)
        return buf.getvalue()

    def _steps(extra_fn, n=2, out_scale=1.0):
        return [{"args": [torch.ones(1, 4)], "kwargs": {}, "out": torch.ones(1, 4) * out_scale,
                 "extra": extra_fn(i), "boundaries": {}} for i in range(n)]

    def _save_ref(task, rank, steps, layer_index=2):
        d = os.path.join(task, "reference_io")
        os.makedirs(d, exist_ok=True)
        torch.save({"layer": "m:L", "layer_index": layer_index, "boundaries": [], "steps": steps,
                    "skipped": {}, "framework": {}}, os.path.join(d, f"rank{rank}.pt"))

    KEYS = ["model.layers.2.attn", "model.layers.2.attn.swa_cache", "model.layers.2.attn.compressor.state_cache",
            "model.layers.2.attn.indexer.k_cache"]


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class RegistryDiscoveryTest(unittest.TestCase):
    def test_prefix_keyed_modules_without_layer_name_empty_cache_skipped(self):
        layer = _Layer()
        found = LC.kv_cache_layers(layer, _registry(layer))
        self.assertEqual([f[0] for f in found], KEYS[:3])
        self.assertEqual([f[1] for f in found], ["attn", "attn.swa_cache", "attn.compressor.state_cache"])
        all_ = LC.kv_cache_layers(layer, _registry(layer), keep_empty=True)
        self.assertEqual([f[0] for f in all_], KEYS)

    def test_state_tuple_cache_is_not_a_kv_cache(self):
        layer = _Layer()
        layer.attn.indexer.kv_cache = (torch.zeros(3, 2),)       # a Mamba-like state tuple
        self.assertNotIn(KEYS[3], [f[0] for f in LC.kv_cache_layers(layer, _registry(layer), keep_empty=True)])

    def test_find_attention_still_one_cache_and_clear_on_several(self):
        layer = _StdLayer()
        self.assertEqual(LC.find_attention(layer, {})[0], "self_attn.attn")
        with self.assertRaises(ValueError) as cm:
            two = _Layer()
            LC.find_kv_cache(two, _registry(two))
        self.assertIn("3 KV caches", str(cm.exception))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class MultiCacheRecordTest(unittest.TestCase):
    def setUp(self):
        self.layer, self.ex = _capture()
        self.assertNotIn("_error", self.ex, self.ex.get("_error"))
        self.by = {e["key"]: e for e in self.ex["kv_caches"]}

    def test_all_caches_captured_with_step_seq_lens(self):
        self.assertEqual([e["key"] for e in self.ex["kv_caches"]], KEYS)
        self.assertEqual(self.ex["seq_lens"].tolist(), [L])
        self.assertEqual(self.ex["seq_lens_source"], KEYS[1])
        self.assertEqual(self.by[KEYS[3]]["status"], "no_cache")
        for k in KEYS[:3]:
            self.assertNotIn("_error", self.by[k], self.by[k].get("_error"))
        self.assertEqual(self.by[KEYS[0]]["seq_lens_source"], KEYS[1])
        self.assertEqual(self.by[KEYS[1]]["seq_lens_source"], "own")
        self.assertEqual(self.by[KEYS[2]]["seq_lens_source"], KEYS[1])
        self.assertNotIn("layer_name", self.ex, "no legacy top-level record with several caches")

    def test_compressed_cache_geometry_entry_units(self):
        e = self.by[KEYS[0]]
        self.assertEqual((e["block_size"], e["tokens_per_entry"], e["entries_per_block"], e["kv_block_dim"]),
                         (16, 4, 4, 0))
        self.assertEqual(e["block_size_source"], "metadata")
        self.assertEqual(e["tokens_per_entry_source"], "spec")
        # the module's window_size (the layer's SWA window) does not cut the compressed history
        self.assertIsNone(e["window"])
        self.assertEqual(e["window_source"], "compressed_full_history")
        self.assertEqual(len(e["kv_window"][0]["block_ids"]), (L - 1) // e["block_size"] + 1)
        pg = e["kv_window"][0]
        self.assertEqual((pg["seq_len"], pg["first_block"], pg["block_ids"].tolist()), (L, 0, [5, 2, 9]))
        self.assertTrue(torch.equal(pg["pages"], self.layer.attn.kv_cache.index_select(0, torch.tensor([5, 2, 9]))))
        self.assertEqual(e["slot_mapping"].tolist(), [SLOT_C])
        self.assertIn(SLOT_C // e["entries_per_block"], pg["block_ids"].tolist())
        self.assertEqual(e["block_table"].tolist(), [[5, 2, 9]])
        self.assertEqual(e["spec"]["tokens_per_state"], 4)

    def test_window_caches(self):
        s, t = self.by[KEYS[1]], self.by[KEYS[2]]
        self.assertEqual((s["block_size"], s["window"], s["tokens_per_entry"]), (4, 6, 1))
        self.assertEqual(s["kv_window"][0]["block_ids"].tolist(), [13, 4])   # tokens 30..35 -> blocks 7, 8
        self.assertEqual(s["kv_window"][0]["first_block"], 7)
        self.assertEqual((t["block_size"], t["window"], t["entries_per_block"]), (2, 4, 2))
        self.assertEqual(t["kv_window"][0]["block_ids"].tolist(), [31, 6])   # tokens 32..35 -> blocks 16, 17
        self.assertEqual(t["kv_cache_dtype"], "torch.float32")
        self.assertEqual(t["spec"]["sliding_window"], 4)

    def test_spec_failure_recorded_not_fatal(self):
        _, ex = _capture(_Layer(idx_spec=RuntimeError("boom")))
        by = {e["key"]: e for e in ex["kv_caches"]}
        self.assertIn("boom", by[KEYS[3]]["spec"]["_error"])
        self.assertEqual(by[KEYS[0]]["spec"]["block_size"], 16)

    def test_no_config_spec_error_geometry_inferred(self):
        _, ex = _capture(cfg=False)
        e = {x["key"]: x for x in ex["kv_caches"]}[KEYS[0]]
        self.assertIn("_error", e["spec"])
        self.assertEqual((e["block_size"], e["tokens_per_entry"], e["tokens_per_entry_source"]), (16, 4, "inferred"))
        self.assertIsNone(e["window"])                       # inferred compressed: whole history too
        self.assertEqual(e["kv_window"][0]["block_ids"].tolist(), [5, 2, 9])

    def test_cache_geometry_priority(self):
        g = LC.cache_geometry([12, 4, 6], {"block_size": 16, "tokens_per_state": 4}, None)
        self.assertEqual((g["block_size"], g["block_size_source"], g["tokens_per_entry"]), (16, "spec", 4))
        g = LC.cache_geometry([12, 4, 6], None, None)
        self.assertEqual((g["block_size"], g["block_size_source"], g["tokens_per_entry"]), (4, "physical", 1))
        g = LC.cache_geometry([2, 7, 16, 1, 8], None, 32)
        self.assertEqual((g["kv_block_dim"], g["entries_per_block"], g["block_size"]), (1, 16, 32))

    def test_attach_resolves_specs_once(self):
        layer = _Layer()
        f = _FakeVllm(layer, _metadata())
        with f.patch():
            ex = LC.kv_window_extra()
            specs = ex.attach(layer)
            self.assertEqual(specs[KEYS[1]]["sliding_window"], 6)
            self.assertIsNone(specs[KEYS[3]])
            f.cfg = None                             # forward time: no current config
            rec = ex(layer, (), {}, None)
        self.assertEqual({e["key"]: e for e in rec["kv_caches"]}[KEYS[0]]["spec"]["block_size"], 16)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class SingleCacheIdentityTest(unittest.TestCase):
    LEGACY_KEYS = ["layer_name", "attn_module", "seq_lens", "query_start_loc", "slot_mapping", "max_seq_len",
                   "k_scale", "kv_cache_shape", "kv_cache_dtype", "kv_block_dim", "block_size", "window",
                   "block_table", "kv_window"]

    def test_legacy_keys_and_values(self):
        rec = _std_capture(LC)
        self.assertEqual(list(rec), self.LEGACY_KEYS)
        self.assertEqual((rec["layer_name"], rec["attn_module"]), ("model.layers.1.self_attn.attn", "self_attn.attn"))
        self.assertEqual((rec["block_size"], rec["kv_block_dim"], rec["window"]), (4, 0, None))
        self.assertEqual(rec["kv_cache_shape"], [6, 2, 4, 3])
        self.assertEqual(rec["block_table"].tolist(), [[1, 3, 0], [5, 0, 0]])
        self.assertEqual([p["block_ids"].tolist() for p in rec["kv_window"]], [[1, 3, 0], [5]])
        self.assertEqual(sorted(rec["kv_window"][0]), ["block_ids", "first_block", "pages", "seq_len"])

    def test_frozen_pre_t6a_record(self):
        """Always runs: the record equals the frozen pre-T6a one (keys, order, dtypes, shapes, values)."""
        self.assertEqual(_describe(_std_capture(LC)), FROZEN_STD)

    def test_no_forward_context_names_the_cache_first(self):
        rec = _std_capture(LC, no_ctx=True)
        self.assertEqual(list(rec), ["layer_name", "attn_module", "_error"])
        self.assertEqual((rec["layer_name"], rec["attn_module"]), ("model.layers.1.self_attn.attn", "self_attn.attn"))
        self.assertIn("Forward context is not set", rec["_error"])
        _, multi = _capture(no_ctx=True)                 # several caches: no single name to give
        self.assertEqual(list(multi), ["_error"])

    def test_no_kv_module_message_unchanged(self):
        layer = nn.Module()
        layer.lin = nn.Linear(2, 2)
        f = _FakeVllm(layer, {})
        with f.patch():
            self.assertEqual(LC.kv_window_extra()(layer, (), {}, None),
                             {"_error": "no submodule with kv_cache + layer_name"})

    @unittest.skipUnless(os.path.exists(_BASELINE_LC), "pre-T6a layer_capture copy not present")
    def test_byte_identical_to_pre_t6a(self):
        old = _load("_pre_t6a_layer_capture", _BASELINE_LC)
        self.assertEqual(_describe(_std_capture(old)), FROZEN_STD)
        for kw in ({}, {"window": 4}, {"no_ctx": True}):
            self.assertEqual(_saved_bytes(_std_capture(LC, **kw)), _saved_bytes(_std_capture(old, **kw)), kw)

    def test_one_allocated_cache_beside_an_empty_registered_one_is_legacy(self):
        layer = _Layer()
        layer.attn.kv_cache = torch.tensor([])
        layer.attn.compressor.state_cache.kv_cache = torch.tensor([])
        _, rec = _capture(layer)
        self.assertNotIn("kv_caches", rec)
        self.assertEqual(rec["layer_name"], KEYS[1])
        # registered by its prefix (no layer_name): flagged, so the controls replay it per cache as the cases do
        self.assertIs(rec["registered_by_prefix"], True)
        self.assertNotIn("registered_by_prefix", _std_capture(LC))
        self.assertEqual(rec["window"], 6)
        self.assertEqual(rec["kv_window"][0]["block_ids"].tolist(), [13, 4])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class WindowPrecedenceTest(unittest.TestCase):
    def test_legacy_explicit_window_wins(self):
        rec = _std_capture(LC, window=4)          # seq 10: tokens 6..9 -> blocks 1, 2 -> ids 3, 0
        self.assertEqual(rec["window"], 4)
        self.assertEqual((rec["kv_window"][0]["first_block"], rec["kv_window"][0]["block_ids"].tolist()), (1, [3, 0]))

    def test_multi_cache_ignores_an_int_window(self):
        _, ex = _capture(window=2)
        self.assertEqual(ex["window_ignored"], 2)
        self.assertEqual([e.get("window") for e in ex["kv_caches"][:3]], [None, 6, 4])
        self.assertEqual([e["window_source"] for e in ex["kv_caches"][:3]],
                         ["compressed_full_history", "spec", "spec"])
        self.assertNotIn("window_ignored", _capture()[1])

    def test_per_cache_dict_override(self):
        _, ex = _capture(window={KEYS[1]: 2})
        by = {e["key"]: e for e in ex["kv_caches"]}
        self.assertEqual((by[KEYS[1]]["window"], by[KEYS[1]]["window_source"]), (2, "override"))
        self.assertEqual(by[KEYS[1]]["kv_window"][0]["block_ids"].tolist(), [4])      # tokens 34..35 -> block 8
        self.assertIsNone(by[KEYS[0]]["window"])
        self.assertNotIn("window_ignored", ex)

    def test_compressed_cache_with_a_spec_window(self):
        layer = _Layer()
        layer.attn.get_kv_cache_spec = lambda cfg: _Spec(16, 4, 20)
        _, ex = _capture(layer)
        e = ex["kv_caches"][0]
        self.assertEqual((e["window"], e["window_source"]), (20, "spec"))
        pg = e["kv_window"][0]                       # tokens 16..35 -> blocks 1, 2
        self.assertEqual((pg["first_block"], pg["block_ids"].tolist()), (1, [2, 9]))
        import verify_freeze as VF
        with tempfile.TemporaryDirectory() as task:
            _save_ref(task, 0, _steps(lambda i: ex))
            rep = VF.Report()
            VF.check_reference_io(task, {"tp": 1, "context_buckets": [L - 1]}, rep, load=_rio(task))
        self.assertEqual(rep.errors, [])

    def test_module_window_without_spec_for_uncompressed(self):
        m = types.SimpleNamespace(window_size=8)
        self.assertEqual(LC.cache_window(m, None, 1), (8, "module"))
        self.assertEqual(LC.cache_window(m, {"_error": "x"}, 4), (None, "compressed_full_history"))
        self.assertEqual(LC.cache_window(types.SimpleNamespace(), {}, 1), (None, "none"))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class KvEntriesTest(unittest.TestCase):
    def test_legacy_multi_and_errored(self):
        leg = _std_capture(LC)
        (e,) = LC.kv_entries(leg)
        self.assertEqual((e["key"], e["path"], e["tokens_per_entry"], e["entries_per_block"]),
                         ("model.layers.1.self_attn.attn", "self_attn.attn", 1, 4))
        self.assertIs(LC.step_seq_lens(leg), leg["seq_lens"])
        _, ex = _capture()
        self.assertEqual([x["key"] for x in LC.kv_entries(ex)], KEYS)
        self.assertEqual(LC.step_seq_lens(ex).tolist(), [L])
        self.assertEqual(LC.kv_entries({"_error": "x"}), [])
        self.assertEqual(LC.kv_entries({"layer_name": "a", "attn_module": "b", "_error": "no attn_metadata"}), [])
        self.assertEqual(LC.kv_entries(None), [])
        self.assertNotIn("tokens_per_entry", leg, "kv_entries does not mutate the record")


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class VerifyFreezeReferenceIoTest(unittest.TestCase):
    def _check(self, extra):
        import verify_freeze as VF
        with tempfile.TemporaryDirectory() as task:
            _save_ref(task, 0, _steps(lambda i: extra))
            rep = VF.Report()
            VF.check_reference_io(task, {"tp": 1, "context_buckets": [L - 1]}, rep, load=_rio(task))
            return rep

    def test_good_multi_passes(self):
        _, ex = _capture()
        rep = self._check(ex)
        self.assertEqual(rep.errors, [])

    def test_slot_in_tokens_where_entries_expected_fails(self):
        _, ex = _capture(md=_metadata(slot_c=9 * 16 + 35 % 16))   # token slot on the compressed cache
        rep = self._check(ex)
        self.assertTrue(any(KEYS[0] in e and "slot" in e for e in rep.errors), rep.errors)

    def test_pages_vs_block_ids_and_cache_error(self):
        _, ex = _capture()
        cs = [dict(e) for e in ex["kv_caches"]]
        pg = dict(cs[1]["kv_window"][0])
        pg["block_ids"] = torch.tensor([13, 4, 5])
        cs[1] = dict(cs[1], kv_window=[pg])
        cs[2] = dict(cs[2], _error="boom")
        rep = self._check(dict(ex, kv_caches=cs))
        self.assertTrue(any(KEYS[1] in e and "page blocks" in e for e in rep.errors), rep.errors)
        self.assertTrue(any(KEYS[2] in e and "boom" in e for e in rep.errors), rep.errors)

    def test_cache_set_changes_between_steps(self):
        import verify_freeze as VF
        _, ex = _capture()
        bad = dict(ex, kv_caches=[e for e in ex["kv_caches"] if e["key"] != KEYS[2]])
        with tempfile.TemporaryDirectory() as task:
            _save_ref(task, 0, _steps(lambda i: bad if i == 1 else ex))
            rep = VF.Report()
            VF.check_reference_io(task, {"tp": 1, "context_buckets": [L - 1]}, rep, load=_rio(task))
        self.assertTrue(any("rank0 step 1: KV caches" in e and "first step's" in e for e in rep.errors), rep.errors)

    def test_no_pages_anywhere_fails_has_kv(self):
        _, ex = _capture()
        cs = [{k: v for k, v in e.items() if k != "kv_window"} for e in ex["kv_caches"]]
        rep = self._check(dict(ex, kv_caches=cs))
        self.assertTrue(any("no KV window pages" in e for e in rep.errors), rep.errors)

    def test_legacy_passes(self):
        leg = _std_capture(LC)
        import verify_freeze as VF
        with tempfile.TemporaryDirectory() as task:
            _save_ref(task, 0, _steps(lambda i: leg))
            rep = VF.Report()
            VF.check_reference_io(task, {"tp": 1, "context_buckets": [9]}, rep, load=_rio(task))
        self.assertEqual(rep.errors, [])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CasesVllmGuardTest(unittest.TestCase):
    """T6b replaced the blanket multi-cache refusal with per-cache replay: a replayable multi-cache reference
    is selected by steps_near; one holding what the replay cannot rebuild (a cache's capture error) is still
    refused, naming the caches and the reason, before anything is built."""

    def test_multi_cache_reference_selected(self):
        import cases_vllm as CV
        _, ex = _capture()
        self.assertEqual(CV.steps_near({"steps": _steps(lambda i: ex)}, L - 1), [0, 1])

    def test_multi_cache_reference_refused(self):
        import cases_vllm as CV
        _, ex = _capture()
        ex["kv_caches"][1]["_error"] = "kv_cache not allocated"
        with self.assertRaises(NotImplementedError) as cm:
            CV.steps_near({"steps": _steps(lambda i: ex)}, L - 1)
        msg = str(cm.exception)
        self.assertIn("multi-cache", msg)
        self.assertIn("kv_cache not allocated", msg)
        for k in KEYS[:3]:
            self.assertIn(k, msg)

    def test_layer_env_refuses_before_building(self):
        import cases_vllm as CV
        _, ex = _capture()
        ex["kv_caches"][0]["kv_block_dim"] = 1
        sr = types.SimpleNamespace(input_source=lambda t: "prefix",
                                   load_for=lambda t, m, r: ({"steps": _steps(lambda i: ex)}, False))
        with tempfile.TemporaryDirectory() as task:
            with open(os.path.join(task, "meta.json"), "w") as fh:
                json.dump({"ut_mode": "lite", "input_source": "prefix"}, fh)
            with mock.patch.object(CV, "_load", lambda t, n: sr if n == "synth_ref" else None):
                with self.assertRaises(NotImplementedError) as cm:
                    CV.LayerEnv.build(task, {}, 0, 1, None, prefix="p", engine={})
        self.assertIn("multi-cache", str(cm.exception))

    def test_legacy_unchanged(self):
        import cases_vllm as CV
        leg = _std_capture(LC)
        self.assertEqual(CV.steps_near({"steps": _steps(lambda i: leg)}, 9, width=2), [0, 1])


if HAVE_TORCH:
    class _Stream:
        def wait_stream(self, s):
            pass

        def synchronize(self):
            pass

    class _Sub(nn.Module):
        def __init__(self, buf):
            super().__init__()
            self.buf = buf
            self.w = nn.Parameter(torch.ones(2))

    class _CtorLayer(nn.Module):
        def __init__(self, vllm_config, prefix, buf=None, streams=None, flag=False, n=3, obj=None):
            super().__init__()
            self.layer_idx = 5
            self.sub = _Sub(buf if buf is not None else torch.zeros(4, dtype=torch.int32))
            self.buf = self.sub.buf
            self.lin = nn.Linear(2, 2)

        def forward(self, x):
            return self.lin(x)

    class _PlainLayer(nn.Module):
        def __init__(self, vllm_config, prefix=""):
            super().__init__()
            self.layer_idx = 5
            self.lin = nn.Linear(2, 2)

        def forward(self, x):
            return self.lin(x)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CtorExtrasTest(unittest.TestCase):
    def setUp(self):
        self.mod = types.ModuleType("_mk_t6a_fake_model")
        self.mod._CtorLayer = type("_CtorLayer", (_CtorLayer,), {})
        self.mod._PlainLayer = type("_PlainLayer", (_PlainLayer,), {})
        sys.modules[self.mod.__name__] = self.mod
        self.addCleanup(sys.modules.pop, self.mod.__name__, None)

    def test_record(self):
        buf = torch.zeros(7, 3, dtype=torch.int32)
        rec = LC.record_ctor_extras(_CtorLayer.__init__, object(), ("cfg",),
                                    dict(prefix="p", buf=buf, streams=[_Stream(), _Stream()], flag=True,
                                         obj=object()))
        self.assertEqual(rec["extras"], {"buf": {"shape": [7, 3], "dtype": "int32", "share_id": 0},
                                         "streams": {"streams": 2}, "flag": True, "obj": {"unsupported": "object"}})
        self.assertEqual(rec["tensor_ids"], {id(buf)})

    def test_install_writes_ctor_json_and_dump_skips_the_extras(self):
        cls = self.mod._CtorLayer
        with tempfile.TemporaryDirectory() as out:
            LC.install(f"{self.mod.__name__}:_CtorLayer", out, layer_indices=[5], dump_weights=True)
            buf = torch.full((4,), 7, dtype=torch.int32)
            layer = cls(None, prefix="model.layers.5", buf=buf, streams=[_Stream()], flag=False)
            layer(torch.ones(1, 2))
            with open(os.path.join(out, "layer_weights", "ctor.json")) as fh:
                ctor = json.load(fh)
            self.assertEqual(ctor["extras"], {"buf": {"shape": [4], "dtype": "int32", "share_id": 0},
                                              "streams": {"streams": 1}, "flag": False})
            self.assertEqual(ctor["skipped_tensors"], ["attrs:buf"])
            dump = torch.load(os.path.join(out, "layer_weights", "rank0.pt"), weights_only=False)
            self.assertNotIn("sub.buf", dump["attrs"])
            self.assertIn("sub.w", dump["params"])
            self.assertNotIn("buf", dump["attrs"])
            self.assertEqual(dump["ctor_skipped"], ["attrs:buf"])
            path = os.path.join(out, "layer_weights", "rank0.pt")
            # strict restore asks for the left-out constructor tensor unless the caller supplied it
            with self.assertRaises(KeyError) as cm:
                LC.restore_layer_weights(_CtorLayer(None, "p"), path, strict=True)
            self.assertIn("attrs:buf", str(cm.exception))
            res = LC.restore_layer_weights(_CtorLayer(None, "p"), path, strict=False)
            self.assertIn("attrs:buf", res["missing"])
            self.assertNotIn("ctor_supplied", res)
            res = LC.restore_layer_weights(_CtorLayer(None, "p", buf=torch.zeros(4, dtype=torch.int32)),
                                           path, strict=True, ctor_supplied=True)
            self.assertEqual(res["missing"], [])
            self.assertEqual(res["ctor_supplied"], ["attrs:buf"])

    def test_no_extras_no_file_and_dump_unchanged(self):
        cls = self.mod._PlainLayer
        with tempfile.TemporaryDirectory() as out:
            LC.install(f"{self.mod.__name__}:_PlainLayer", out, layer_indices=[5], dump_weights=True)
            layer = cls(None, prefix="model.layers.5")
            layer(torch.ones(1, 2))
            self.assertFalse(os.path.exists(os.path.join(out, "layer_weights", "ctor.json")))
            dump = torch.load(os.path.join(out, "layer_weights", "rank0.pt"), weights_only=False)
            self.assertEqual(sorted(dump), ["attrs", "buffers", "deep", "layer_class", "params"])
            with open(os.path.join(out, "layer_weights", "rank0.json")) as fh:
                self.assertEqual(sorted(json.load(fh)), ["attrs", "buffers", "deep", "layer_class", "nbytes",
                                                         "params"])


if __name__ == "__main__":
    unittest.main()
