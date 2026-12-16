"""CPU tests of the SGLang capture / replay gaps closed in ut-lite-sgl Part A (F1 index sets, F2 constructor
arguments, F3 multi-KV-cache refusal) -- layer_capture_sglang.py / cases_sglang.py.

No SGLang import: the objects an SGLang decoder layer sees (OwedOutput, ForwardBatch, the token pool, the layer
boundary factories) are faked with the attributes the code reads. The GPU path is exercised by the re-frozen
SGLang task's smoke / verify_freeze runs (<dev>/ut_lite_sgl/patches/F6.md)."""

import contextlib
import json
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None

if torch is not None:
    import cases_sglang as CS
    import layer_capture_sglang as LCS
    LC = LCS.lc


def _owed(value):
    owed = types.SimpleNamespace(group=types.SimpleNamespace(unique_name="tp:0"), complete_sum=None,
                                 reduce_to_dp_local=None)
    c = types.SimpleNamespace(value=value, owed=owed, update=types.SimpleNamespace())
    return types.SimpleNamespace(contribution=c)


class _Decode:
    def is_decode(self):
        return True


class _Extend:
    def is_decode(self):
        return False


def _fb(residual, decode=True):
    return types.SimpleNamespace(forward_mode=_Decode() if decode else _Extend(),
                                 residual_stream=types.SimpleNamespace(residual=residual))


def _canonical(rows):
    """sorted ascending, negative (padding) last -- layer_capture's canonical row order."""
    out = []
    for r in rows.tolist():
        pos = sorted(x for x in r if x >= 0)
        out.append(pos + [x for x in r if x < 0])
    return out


if torch is not None:
    class _Indexer(nn.Module):
        """Writes a permuted SET into rows [:n] of the shared buffer (a new order each call)."""

        def __init__(self, buf):
            super().__init__()
            self.buf, self.calls = buf, 0

        def forward(self, x):
            n, k = x.shape[0], self.buf.shape[1]
            g = torch.Generator().manual_seed(100 + self.calls)
            self.calls += 1
            for r in range(n):
                vals = torch.arange(k, dtype=self.buf.dtype) * 3 + r
                vals[-1] = -1
                self.buf[r] = vals[torch.randperm(k, generator=g)]
            return x

    class _SglIndexLayer(nn.Module):
        """An SGLang-shaped decoder layer (positions, hidden(owed), forward_batch) whose attention holds a
        parent-supplied index buffer and consumes its rows order-dependently."""

        def __init__(self, config=None, layer_id=0, quant_config=None, prefix="", topk_buf=None, alt_stream=None):
            super().__init__()
            self.layer_id = layer_id
            self.topk = topk_buf
            self.alt_stream = alt_stream
            self.indexer = _Indexer(topk_buf) if topk_buf is not None else None
            self.mlp = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.mlp.weight.copy_(torch.eye(4))

        def forward(self, positions, hidden_states, forward_batch):
            part = hidden_states.contribution.value
            st = forward_batch.residual_stream
            st.residual = st.residual + part
            h = st.residual
            if self.indexer is not None:
                self.indexer(h)
                n = h.shape[0]
                rows = self.topk[:n].float()
                wts = torch.arange(1, rows.shape[1] + 1, dtype=torch.float32)
                h = h + (rows * wts).sum(-1, keepdim=True)
            return _owed(self.mlp(h))

        @staticmethod
        def stage_facts(cfg, i):
            return {"i": i}

    class _Radix(nn.Module):
        def __init__(self, lid):
            super().__init__()
            self.layer_id, self.tp_k_head_num, self.qk_head_dim = lid, 1, 4

    class _Wrap(nn.Module):
        """A wrapper that LOOKS like an attention (same layer id) around the real one: one cache."""

        def __init__(self, lid):
            super().__init__()
            self.layer_id, self.tp_k_head_num, self.qk_head_dim = lid, 1, 4
            self.attn = _Radix(lid)


@unittest.skipIf(torch is None, "needs torch")
class F1CaptureIndexSetTest(unittest.TestCase):
    def test_recorder_canonicalises_and_records_evidence(self):
        buf = torch.zeros(8, 4, dtype=torch.int32)
        layer = _SglIndexLayer(topk_buf=buf)
        rec = LCS.SglRecorder(layer, boundaries=["mlp"], max_steps=2, index_sets={"topk_buf": buf}).install()
        self.assertIsNotNone(rec._iset)
        res = torch.zeros(3, 4)
        for _ in range(2):
            layer(torch.tensor([5, 6, 7]), _owed(torch.ones(3, 4)), _fb(res))
        self.assertEqual(len(rec.steps), 2)
        for st in rec.steps:
            ev = st["extra"]["index_sets"]["topk_buf"]
            self.assertTrue(ev["written"])
            self.assertTrue(ev["set_like"])
            self.assertEqual(ev["holders"], ["indexer"])
            self.assertEqual(ev["rows"], 3)                     # call_num_tokens: positions.shape[0]
            self.assertEqual(ev["ids"].tolist(), _canonical(ev["ids"]))
        # the buffer the consumer read was canonical (the order-dependent output is the canonical one's)
        self.assertEqual(buf[:3].tolist(), _canonical(buf[:3]))
        decl = LC.index_set_declaration(rec.payload())
        self.assertEqual(list(decl), ["topk_buf"])
        self.assertEqual(decl["topk_buf"]["writers"], ["indexer"])

    def test_prefill_steps_never_begin_the_tracker(self):
        buf = torch.zeros(8, 4, dtype=torch.int32)
        layer = _SglIndexLayer(topk_buf=buf)
        rec = LCS.SglRecorder(layer, boundaries=["mlp"], max_steps=2, index_sets={"topk_buf": buf}).install()
        layer(torch.tensor([5, 6]), _owed(torch.ones(2, 4)), _fb(torch.zeros(2, 4), decode=False))
        self.assertEqual(rec.steps, [])
        self.assertFalse(rec._iset.active)

    def test_index_ids_go_through_the_byte_budget(self):
        buf = torch.zeros(8, 4, dtype=torch.int32)
        layer = _SglIndexLayer(topk_buf=buf)
        rec = LCS.SglRecorder(layer, boundaries=[], max_steps=1, index_sets={"topk_buf": buf},
                              case_byte_limit="16").install()
        layer(torch.tensor([5, 6, 7]), _owed(torch.ones(3, 4)), _fb(torch.zeros(3, 4)))
        ids = rec.steps[0]["extra"]["index_sets"]["topk_buf"]["ids"]
        self.assertIn("_skipped", ids)
        self.assertIn("step0.extra.index_sets.topk_buf.ids", rec.skipped)

    def test_layer_without_candidates_is_unchanged(self):
        """MiMo-like: no constructor tensor -> no tracker, no index_sets key, the same hooks as before."""
        layer = _SglIndexLayer(topk_buf=None)
        rec = LCS.SglRecorder(layer, boundaries=["mlp"], max_steps=1).install()
        self.assertIsNone(rec._iset)
        self.assertEqual(len(rec._handles), 2 + 2)
        layer(torch.tensor([5]), _owed(torch.ones(1, 4)), _fb(torch.zeros(1, 4)))
        self.assertNotIn("extra", rec.steps[0])
        self.assertEqual(LC.index_set_declaration(rec.payload()), {})


def _unrecorded(m):
    """``m`` with no constructor record (a recycled id of a freed recorded layer would carry a stale one)."""
    LC._CTOR.pop(id(m), None)
    LCS._CTOR_ARGS.pop(id(m), None)
    return m


def _env(layer, index=0):
    env = CS.LayerEnv()
    env.lc, env.layer, env.index = LC, layer, index
    return env


@unittest.skipIf(torch is None, "needs torch")
class F1ReplayIndexSetTest(unittest.TestCase):
    def setUp(self):
        LCS.wrap_init_args(_SglIndexLayer)

    def test_hooks_canonicalise_the_constructor_buffer(self):
        buf = torch.zeros(8, 4, dtype=torch.int32)
        layer = _SglIndexLayer(layer_id=0, topk_buf=buf)
        env = _env(layer)
        env.install_index_sets({"topk_buf": {"rule": "sorted_rows_negative_last", "writers": ["indexer"],
                                             "width": 4}})
        self.assertEqual(env.index_set_hooked, {"topk_buf": ["indexer"]})
        layer(torch.tensor([1, 2, 3]), _owed(torch.ones(3, 4)), _fb(torch.zeros(3, 4)))
        self.assertEqual(buf[:3].tolist(), _canonical(buf[:3]))
        self.assertEqual(env.index_set_unfired, {})
        # a stage call (no layer forward): call_tokens sets the row count the writer hook canonicalises
        env.call_tokens(2)
        layer.indexer(torch.zeros(2, 4))
        self.assertEqual(buf[:2].tolist(), _canonical(buf[:2]))

    def test_declared_but_missing_buffer_is_an_error(self):
        layer = _SglIndexLayer(layer_id=0, topk_buf=None)        # built under the recorder, no tensor
        env = _env(layer)
        with self.assertRaises(RuntimeError) as cm:
            env.install_index_sets({"topk_buf": {"writers": ["indexer"]}})
        msg = str(cm.exception)
        self.assertIn("'topk_buf'", msg)
        self.assertIn("no such constructor buffer", msg)
        self.assertIn("['indexer']", msg)

    def test_layer_not_built_under_the_recorder_is_an_error(self):
        layer = _unrecorded(nn.Linear(2, 2))
        env = _env(layer)
        with self.assertRaises(RuntimeError) as cm:
            env.install_index_sets({"topk_buf": {"writers": ["indexer"]}})
        self.assertIn("not built under the constructor recorder", str(cm.exception))

    def test_no_declaration_installs_nothing(self):
        layer = _SglIndexLayer(layer_id=0, topk_buf=None)
        env = _env(layer)
        env.install_index_sets({})
        self.assertEqual((env.index_sets, env.index_set_hooked, env._index_set_handles), ({}, {}, []))
        env.call_tokens(3)               # a no-op without hooks
        self.assertEqual(env.index_set_state, {})


@unittest.skipIf(torch is None, "needs torch")
class F2CtorTest(unittest.TestCase):
    def setUp(self):
        LCS.wrap_init_args(_SglIndexLayer)

    def test_wrap_init_args_keeps_raw_objects_and_descriptors(self):
        buf = torch.zeros(4, 2, dtype=torch.int32)
        qc, stream = object(), types.SimpleNamespace(wait_stream=None, synchronize=None)
        layer = _SglIndexLayer(config={"c": 1}, layer_id=2, quant_config=qc, prefix="p", topk_buf=buf,
                               alt_stream=stream)
        args = LCS.ctor_args(layer)
        self.assertIs(args["quant_config"], qc)
        self.assertIs(args["topk_buf"], buf)
        self.assertIs(args["alt_stream"], stream)
        self.assertEqual(args["prefix"], "p")
        rec = LC._CTOR[id(layer)]
        self.assertEqual(rec["extras"]["topk_buf"], {"shape": [4, 2], "dtype": "int32", "share_id": 0})
        self.assertEqual(rec["extras"]["quant_config"], {"unsupported": "object"})
        self.assertEqual(rec["extras"]["alt_stream"], {"unsupported": "SimpleNamespace"})
        self.assertIs(rec["tensors"]["topk_buf"], buf)
        LCS.wrap_init_args(_SglIndexLayer)       # idempotent: one wrapper each
        self.assertIs(LCS.ctor_args(_SglIndexLayer(layer_id=1))["layer_id"], 1)

    def test_ctor_problems(self):
        t = {"shape": [4, 2], "dtype": "int32", "share_id": 0}
        base = {"config": {"hf_config": {"class": "C", "model_type": "m"}}, "layer_id": 2,
                "quant_config": {"unsupported": "Fp8Config"}, "topk_buf": t}
        self.assertEqual(LCS.ctor_problems(base, dict(base)), [])
        self.assertEqual(LCS.ctor_problems(base, dict(base, prefix="x")), [])   # the caller's prefix
        p = LCS.ctor_problems(base, {k: v for k, v in base.items() if k != "topk_buf"})
        self.assertEqual(p, ["arguments only in the capture: ['topk_buf']"])
        p = LCS.ctor_problems(base, dict(base, alt_stream={"unsupported": "Stream"}))
        self.assertEqual(p, ["arguments only in the replay: ['alt_stream']"])
        p = LCS.ctor_problems(base, dict(base, topk_buf=dict(t, shape=[8, 2])))
        self.assertEqual(p, ["argument 'topk_buf': tensor shape [4, 2] in the capture, [8, 2] in the replay"])
        p = LCS.ctor_problems(base, dict(base, topk_buf=dict(t, dtype="int64", share_id=1)))
        self.assertEqual(len(p), 2)
        self.assertTrue(all("'topk_buf'" in x for x in p))
        p = LCS.ctor_problems(base, dict(base, quant_config={"unsupported": "W8A8Config"}))
        self.assertIn("'quant_config'", p[0])
        p = LCS.ctor_problems(base, dict(base, topk_buf=None))
        self.assertIn("a tensor", p[0])
        self.assertIn("could not record", LCS.ctor_problems({"_error": "x"}, base)[0])
        # tuples written to JSON are lists
        self.assertEqual(LCS.ctor_problems({"w": [1, 2]}, {"w": (1, 2)}), [])

    def test_check_ctor(self):
        buf = torch.zeros(4, 2, dtype=torch.int32)
        layer = _SglIndexLayer(layer_id=5, topk_buf=buf)
        env = _env(layer, index=5)
        rec = json.loads(json.dumps(LC._CTOR[id(layer)]["extras"]))
        self.assertEqual(env.check_ctor({"extras": dict(rec, layer_id=3)}), LC._CTOR[id(layer)]["extras"])
        self.assertEqual(env.check_ctor(None), LC._CTOR[id(layer)]["extras"])   # pre-ctor.json task: unchecked
        with self.assertRaises(RuntimeError) as cm:
            env.check_ctor({"extras": dict(rec, topk_buf=dict(rec["topk_buf"], shape=[8, 2]))})
        self.assertIn("argument 'topk_buf': tensor shape", str(cm.exception))
        env.index = 6
        with self.assertRaises(RuntimeError) as cm:
            env.check_ctor({"extras": rec})
        self.assertIn("'layer_id'", str(cm.exception))
        env2 = _env(_unrecorded(nn.Linear(2, 2)), index=0)
        with self.assertRaises(RuntimeError) as cm:
            env2.check_ctor({"extras": rec})
        self.assertIn("not built under the recorder", str(cm.exception))

    @contextlib.contextmanager
    def _fake_factories(self):
        fac = types.ModuleType("sglang.srt.layers.layer_boundary.factories")
        fac._handed_off = lambda declaration: declaration
        fac.layer_stack = lambda previous_layers, next_layers: contextlib.nullcontext()
        names = ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.layer_boundary")
        mods = {n: types.ModuleType(n) for n in names}
        mods["sglang.srt.layers.layer_boundary"].factories = fac
        saved = {n: sys.modules.get(n) for n in list(mods) + [fac.__name__]}
        sys.modules.update(mods)
        sys.modules[fac.__name__] = fac
        try:
            yield
        finally:
            for n, m in saved.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m

    def _mr(self, qc):
        cfg = types.SimpleNamespace(num_hidden_layers=4)
        return types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=cfg),
                                     model=types.SimpleNamespace(quant_config=qc))

    def _build_env(self):
        env = CS.LayerEnv()
        env.lc, env.index, env.device, env.shared_experts = LC, 2, torch.device("cpu"), None
        env.get_model = lambda: types.SimpleNamespace(override=lambda **k: contextlib.nullcontext())
        return env

    def test_build_layer_passes_the_native_objects(self):
        class Candidate(_SglIndexLayer):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.is_candidate = True
        LCS.wrap_init_args(Candidate)
        buf = torch.zeros(4, 2, dtype=torch.int32)
        qc, stream = object(), types.SimpleNamespace(wait_stream=None, synchronize=None)
        native = _SglIndexLayer(config={"c": 1}, layer_id=2, quant_config=qc, prefix="model.layers.2", topk_buf=buf,
                                alt_stream=stream)
        env = self._build_env()
        with self._fake_factories():
            cand = env._build_layer(Candidate, self._mr(qc), "cand.prefix", native_layer=native)
        self.assertTrue(cand.is_candidate)
        self.assertIs(cand.topk, buf)
        self.assertIs(cand.alt_stream, stream)
        a = LCS.ctor_args(cand)
        self.assertIs(a["quant_config"], qc)
        self.assertEqual((a["prefix"], a["layer_id"]), ("cand.prefix", 2))
        env.layer = cand
        rec = json.loads(json.dumps(LC._CTOR[id(native)]["extras"]))
        env.check_ctor({"extras": rec})               # the candidate's arguments == the capture's

    def test_build_layer_refuses_a_class_that_drops_an_argument(self):
        class Narrow(nn.Module):
            def __init__(self, config=None, layer_id=0, quant_config=None, prefix=""):
                super().__init__()

            @staticmethod
            def stage_facts(cfg, i):
                return {}
        native = _SglIndexLayer(layer_id=2, topk_buf=torch.zeros(4, 2, dtype=torch.int32))
        env = self._build_env()
        with self._fake_factories(), self.assertRaises(RuntimeError) as cm:
            env._build_layer(Narrow, self._mr(None), "p", native_layer=native)
        self.assertIn("['topk_buf']", str(cm.exception))

    def test_build_layer_fallback(self):
        """No recorded raw arguments: config / layer_id / quant_config / prefix from the model, a new stream
        for a recorded alt_stream (CPU: torch.cuda.Stream faked); any other recorded argument refused."""
        env = self._build_env()
        made = []
        saved = torch.cuda.Stream
        torch.cuda.Stream = lambda device=None: made.append(device) or types.SimpleNamespace(tag="new")
        try:
            with self._fake_factories():
                lay = env._build_layer(_SglIndexLayer, self._mr("QC"), "p", native_layer=_unrecorded(nn.Linear(1, 1)),
                                       ctor={"extras": {"config": {}, "layer_id": 2, "alt_stream": {"unsupported": "Stream"}}})
                self.assertEqual(lay.alt_stream.tag, "new")
                self.assertEqual(LCS.ctor_args(lay)["quant_config"], "QC")
                with self.assertRaises(RuntimeError) as cm:
                    env._build_layer(_SglIndexLayer, self._mr("QC"), "p", native_layer=None,
                                     ctor={"extras": {"topk_buf": {"shape": [1, 1], "dtype": "int32", "share_id": 0}}})
                self.assertIn("['topk_buf']", str(cm.exception))
        finally:
            torch.cuda.Stream = saved
        self.assertEqual(len(made), 1)

    def test_native_class_and_target(self):
        mod = types.ModuleType("_sgl_fake_native_mod")

        class Native(nn.Module):
            pass
        Native.__module__, Native.__qualname__ = mod.__name__, "Native"

        class Cand(Native):
            pass
        mod.Native = Cand                    # an overlay rebound the module global
        sys.modules[mod.__name__] = mod
        try:
            self.assertIs(CS.native_class(f"{mod.__name__}:Native"), Native)
            self.assertIs(CS.native_class("no_such_mod_x:Native", Cand), Cand)
            self.assertIsNone(CS.native_class("", None))
        finally:
            sys.modules.pop(mod.__name__, None)
        self.assertEqual(CS.target_of({"target_callable": "a.b:C.forward"}), "a.b:C")
        self.assertEqual(CS.target_of({"candidate_bind": {"target": "x:Y"}, "target_callable": "a:B.forward"}), "x:Y")


@unittest.skipIf(torch is None, "needs torch")
class F3MultiKVTest(unittest.TestCase):
    def _layer(self, *mods):
        layer = nn.Module()
        for i, m in enumerate(mods):
            setattr(layer, f"a{i}", m)
        return layer

    def test_one_attention_and_nested_duplicates(self):
        layer = self._layer(_Radix(5))
        self.assertEqual([n for n, _ in LCS.attention_modules(layer)], ["a0"])
        self.assertEqual(LCS.find_attention(layer)[0], "a0")
        layer = self._layer(_Wrap(5))                       # wrapper + inner: the inner one only
        self.assertEqual([n for n, _ in LCS.attention_modules(layer)], ["a0.attn"])
        self.assertEqual(LCS.find_attention(layer)[0], "a0.attn")
        shared = _Radix(5)                                   # one module reachable twice
        layer = self._layer(shared, shared)
        self.assertEqual(len(LCS.attention_modules(layer)), 1)
        self.assertEqual(LCS.find_attention(nn.Linear(1, 1)), (None, None))

    def test_two_distinct_caches_are_refused(self):
        layer = self._layer(_Radix(5), _Radix(6))
        with self.assertRaises(NotImplementedError) as cm:
            LCS.find_attention(layer)
        self.assertIn(LCS.MULTI_KV, str(cm.exception))
        self.assertIn("('a0', 5)", str(cm.exception))

    def test_same_layer_id_by_pool_buffers(self):
        k1, v1, k2 = torch.zeros(2), torch.zeros(2), torch.zeros(2)
        same = types.SimpleNamespace(get_key_buffer=lambda i: k1, get_value_buffer=lambda i: v1)
        layer = self._layer(_Radix(5), _Radix(5))
        self.assertEqual(LCS.find_attention(layer, same)[0], "a0")       # same layer id, same buffers: one cache
        calls = []

        def kb(i):
            calls.append(i)
            return k1 if len(calls) == 1 else k2
        diff = types.SimpleNamespace(get_key_buffer=kb, get_value_buffer=lambda i: v1)
        with self.assertRaises(NotImplementedError):
            LCS.find_attention(layer, diff)

    def _kv_extra(self, layer):
        k = torch.zeros(10, 1, 3, dtype=torch.uint8)
        pool = types.SimpleNamespace(layers_mapping={}, get_key_buffer=lambda i: k, get_value_buffer=lambda i: k,
                                     full_to_swa_index_mapping=None)
        fake = types.ModuleType("sglang.srt.model_executor.forward_context")
        fake.get_token_to_kv_pool = lambda: pool
        fake.get_req_to_token_pool = lambda: types.SimpleNamespace(req_to_token=torch.zeros(4, 16, dtype=torch.int32))
        fake.get_attn_backend = lambda: types.SimpleNamespace(max_kv_splits=16, forward_metadata=None)
        mods = {n: types.ModuleType(n) for n in ("sglang", "sglang.srt", "sglang.srt.model_executor")}
        mods["sglang.srt.model_executor"].forward_context = fake
        saved = {n: sys.modules.get(n) for n in list(mods) + [fake.__name__]}
        sys.modules.update(mods)
        sys.modules[fake.__name__] = fake
        try:
            fb = types.SimpleNamespace(seq_lens=torch.tensor([2]), req_pool_indices=torch.tensor([1]),
                                       out_cache_loc=torch.tensor([1]))
            return LCS.kv_window_extra()(layer, (torch.tensor([1]), None, fb), {}, None)
        finally:
            for n, m in saved.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m

    def test_capture_records_the_refusal(self):
        rec = self._kv_extra(self._layer(_Radix(5), _Radix(6)))
        self.assertIn(LCS.MULTI_KV, rec["_error"])
        self.assertNotIn("kv_window", rec)
        rec = self._kv_extra(self._layer(_Radix(5)))
        self.assertNotIn("_error", rec)
        self.assertEqual(rec["layer_id"], 5)

    def test_replay_refuses_a_refused_capture(self):
        ref = {"steps": [{"extra": {"_error": f"NotImplementedError('{LCS.MULTI_KV}: 2 distinct ...')"}}]}
        with self.assertRaises(NotImplementedError) as cm:
            CS.refuse_multi_kv(ref)
        self.assertIn("captured step 0", str(cm.exception))
        CS.refuse_multi_kv({"steps": [{"extra": {"kv_window": []}}, {}]})      # a normal capture: no error
        CS.refuse_multi_kv({})


@unittest.skipIf(torch is None, "needs torch")
class AllocOomTest(unittest.TestCase):
    """SGLang's KV-pool refusal under a full GPU is reported as an OOM (the harness's retry-with-fewer-pools path)."""

    def test_mapping(self):
        class W:
            def __init__(self, exc):
                self.exc = exc

            def alloc_memory_pool(self):
                if self.exc:
                    raise self.exc
        CS.alloc_memory_pool(W(None), torch)
        msg = ("Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.85. Raise "
               "--mem-fraction-static above 0.880")
        with self.assertRaises(torch.cuda.OutOfMemoryError) as cm:
            CS.alloc_memory_pool(W(ValueError(msg)), torch)
        self.assertIn("out of memory", str(cm.exception))
        self.assertIn("0.880", str(cm.exception))
        with self.assertRaises(ValueError):
            CS.alloc_memory_pool(W(ValueError("some other configuration error")), torch)
        saved = list(sys.path)
        try:
            import mp_harness           # (it trims sys.path on import: restored below)
        finally:
            sys.path[:] = saved
        self.assertTrue(mp_harness.is_oom(RuntimeError(f"pool candidate: setup; rank 0 exited 1:\n{cm.exception!r}")))


@unittest.skipIf(torch is None, "needs torch")
class ReadsDeclaredTest(unittest.TestCase):
    def test_new_reads_are_declared(self):
        """Every SGLang internal name F1-F3 read is in a SGLANG_READS (asserted in the image by
        test_frameworks_sglang_image)."""
        reads = {}
        for mod in (CS, LCS):
            for m, names in mod.SGLANG_READS.items():
                reads.setdefault(m, set()).update(names)
        self.assertIn("RadixAttention", reads["sglang.srt.layers.radix_attention"])
        self.assertIn("get_token_to_kv_pool", reads["sglang.srt.model_executor.forward_context"])
        self.assertIn("_handed_off", reads["sglang.srt.layers.layer_boundary.factories"])
        self.assertIn("SWAKVPool.get_key_buffer", reads["sglang.srt.mem_cache.swa_memory_pool"])


if __name__ == "__main__":
    unittest.main()
