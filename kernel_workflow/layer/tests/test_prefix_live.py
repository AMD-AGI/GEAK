"""CPU tests of the U10 prefix-live path (no GPU): prefix_live helpers, the prefix manifest, the prefix cache key,
vendoring / pins of a prefix task, facts from in-memory references, freeze_layer's prefix spec rules and
verify_freeze's static prefix checks."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import frameworks as FW  # noqa: E402
import prefix_live as PL  # noqa: E402
import synth_ref as SR  # noqa: E402
import task_scaffold as TS  # noqa: E402
import ut_manifest as UM  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False


def _prefix_task(d, contexts=(1024, 20480), widths=(1,), tp=4):
    meta = {"tp": tp, "ut_mode": "lite", "input_source": "prefix", "context_buckets": list(contexts),
            "widths": list(widths), "model_path": "/models/M", "representative_index": 5,
            "target_callable": "vllm.model_executor.models.m:Layer.forward",
            "candidate_bind": {"target": "vllm.model_executor.models.m:Layer"},
            "regime": {"engine": {"kv_cache_dtype": "fp8"}, "env": {"A": "1"}}}
    os.makedirs(d, exist_ok=True)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    json.dump({"steps": 8}, open(os.path.join(d, "freeze_spec.json"), "w"))
    for f in SR.GENERATOR_FILES + SR.PREFIX_FILES:
        shutil.copy(os.path.join(_SCRIPTS, f), os.path.join(d, f))
    return meta


class ChunksTest(unittest.TestCase):
    def test_cover_and_no_single_token_chunk(self):
        for n in (2, 3, 1024, 8193, 16385, 131072, 20481):
            for cap in (2, 7, 8192, 16384):
                ch = PL.chunks(n, cap)
                self.assertEqual(ch[0][0], 0)
                self.assertEqual(ch[-1][1], n)
                for (a, b), (c, _d) in zip(ch, ch[1:]):
                    self.assertEqual(b, c)
                self.assertTrue(all(b - a >= 2 for a, b in ch), (n, cap, ch))
                self.assertTrue(all(b - a <= max(cap, 3) for a, b in ch), (n, cap, ch))

    def test_131072_at_8192(self):
        self.assertEqual(len(PL.chunks(131072, 8192)), 16)


@unittest.skipUnless(HAVE_TORCH, "torch")
class PrefillEachTest(unittest.TestCase):
    """_prefill_each: one sequence = the old chunks and calls; R > 1 sequences prefilled one at a time (each call sees
    a one-row block table), and the engine's block tables restored afterwards (GLM-5.3: a batched prefill of short
    chunks takes the sparse MLA dense-MHA route whose aiter kernel the image does not ship)."""

    class _Arr:
        def __init__(self, rows):
            self.rows = rows
            self.shape = (len(rows), len(rows[0]))

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, k):
            if isinstance(k, slice):        # a row range (``sequences``)
                return PrefillEachTest._Arr(self.rows[k])
            r, sl = k
            return tuple(self.rows[r][sl])

    class _Cache:
        def __init__(self, name, rows):
            self.name, self.bt = name, rows

    class _Eng:
        def __init__(self, n):
            self.caches = [PrefillEachTest._Cache("a", [[i] for i in range(n)])]
            self.calls = []
            self.seqs = []

        def run(self, toks, starts, accepted=None, *, sequences=None):
            self.calls.append((self.caches[0].bt, [len(t) for t in toks], list(starts)))
            self.seqs.append((toks, list(starts), sequences))

    def test_one_sequence_is_unchanged(self):
        eng = self._Eng(1)
        PL._prefill_each(eng, self._Arr([list(range(10))]), 9, 4)
        self.assertEqual([c[1:] for c in eng.calls], [([4], [0]), ([3], [4]), ([2], [7])])
        self.assertEqual([(a, b) for a, b in PL.chunks(9, 4)], [(0, 4), (4, 7), (7, 9)])

    def test_sequences_one_at_a_time(self):
        eng = self._Eng(2)
        PL._prefill_each(eng, self._Arr([list(range(10)), list(range(10))]), 8, 4)
        self.assertEqual(eng.calls, [([[0]], [4], [0]), ([[0]], [4], [4]), ([[1]], [4], [0]), ([[1]], [4], [4])])
        self.assertEqual(eng.caches[0].bt, [[0], [1]])      # restored

    def test_sequences_rows_align_with_the_call(self):
        # a PLE model reads each call's n-gram history from ``sequences``: row i = the sequence of toks[i]
        for rows in ([list(range(10))], [list(range(10)), list(range(100, 110))]):
            eng = self._Eng(len(rows))
            PL._prefill_each(eng, self._Arr(rows), 8, 4)
            self.assertEqual(len(eng.seqs), 2 * len(rows))
            for toks, starts, seqs in eng.seqs:
                self.assertIsNotNone(seqs)
                self.assertEqual(len(seqs), len(toks))
                for t, s, row in zip(toks, starts, seqs.rows):
                    self.assertEqual(tuple(row[s:s + len(t)]), t)


class TokenTest(unittest.TestCase):
    def test_random_ids_deterministic_and_in_range(self):
        a = PL.token_ids({"kind": "random_ids"}, 7, 2, 300)
        b = PL.token_ids({"kind": "random_ids"}, 7, 2, 300)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(tuple(a.shape), (2, 300))
        self.assertGreaterEqual(int(a.min()), PL.TOKEN_LO)
        self.assertLess(int(a.max()), PL.TOKEN_HI)
        self.assertFalse(torch.equal(a[0], a[1]))
        self.assertFalse(torch.equal(a, PL.token_ids({"kind": "random_ids"}, 8, 2, 300)))

    def test_random_ids_clipped_to_vocab(self):
        a = PL.token_ids({"kind": "random_ids"}, 0, 1, 1000, vocab=2000)
        self.assertLess(int(a.max()), 2000)

    def test_unknown_source_refused(self):
        with self.assertRaises(PL.PrefixError):
            PL.token_ids({"kind": "zeros"}, 0, 1, 10)


@unittest.skipUnless(HAVE_TORCH, "torch")
class TextStreamTest(unittest.TestCase):
    """USER_DECISIONS D2 / D2b: the built-in TEXT (unchanged, no external file) as ONE continuous token stream; each
    sequence a window of consecutive tokens from a seeded offset (history, then decode tokens), cycled token by token."""
    STREAM = list(range(100, 100 + 97))      # a stub tokenisation of TEXT (no tokenizer on CPU)

    def setUp(self):
        self._old = dict(PL._TOK)
        PL._TOK["/stub"] = list(self.STREAM)

    def tearDown(self):
        PL._TOK.clear()
        PL._TOK.update(self._old)

    def test_sha_of_the_constant(self):
        import hashlib
        self.assertEqual(PL.TEXT_SHA256, hashlib.sha256(PL.TEXT.encode("utf-8")).hexdigest())
        # R2: the default record names the cycle_shuffle order; the pre-R2 record (no order) is the cycle stream
        self.assertEqual(PL.text_source("cycle"), {"kind": "text", "sha256": PL.TEXT_SHA256, "chars": len(PL.TEXT)})
        self.assertEqual(PL.text_source(), {"kind": "text", "sha256": PL.TEXT_SHA256, "chars": len(PL.TEXT),
                                            "order": "cycle_shuffle", "split": PL.TEXT_SPLIT,
                                            "sentences": len(PL.text_sentences()), "shuffle_seed": PL.TEXT_SHUFFLE_SEED})
        self.assertFalse(os.path.exists(os.path.join(_SCRIPTS, "prefix_text.txt")))   # D2b: no text file
        self.assertNotIn("prefix_text.txt", FW.PREFIX_OWN_FILES + TS.PREFIX_FILES + SR.PREFIX_FILES)

    def test_continuous_window_history_then_decode(self):
        n, ctx, w = 400, 390, 3                 # longer than the stream: cycled (the pre-R2 cycle order)
        ids = PL.token_ids(PL.text_source("cycle"), 11, w, n, model_dir="/stub")
        self.assertEqual(tuple(ids.shape), (w, n))
        L = len(self.STREAM)
        for i in range(w):
            row = ids[i].tolist()
            off = self.STREAM.index(row[0])
            self.assertEqual(row, [self.STREAM[(off + j) % L] for j in range(n)])
            # the decode tokens are the stream's next tokens after the history (same window, no new offset)
            self.assertEqual(row[ctx], self.STREAM[(off + ctx) % L])

    def test_deterministic_and_seeded(self):
        a = PL.token_ids({"kind": "text"}, 5, 4, 50, model_dir="/stub")
        self.assertTrue(torch.equal(a, PL.token_ids(PL.text_source("cycle"), 5, 4, 50, model_dir="/stub")))
        b = PL.token_ids({"kind": "text"}, 6, 4, 50, model_dir="/stub")
        self.assertFalse(torch.equal(a, b))

    def test_foreign_sha_refused(self):
        with self.assertRaises(PL.PrefixError):
            PL.token_ids({"kind": "text", "sha256": "0" * 64}, 0, 1, 10, model_dir="/stub")

    def test_dev_manifest_defaults_to_text(self):
        m = PL.dev_manifest({"widths": [1], "context_buckets": [1024]})
        self.assertEqual(m["inputs"]["tokens"], PL.text_source())
        self.assertEqual(PL.dev_manifest({"widths": [1]}, "random_ids", [64])["inputs"]["tokens"], {"kind": "random_ids"})


class _StubTok:
    """A CPU stand-in for the model tokenizer: one id per whitespace-separated word (a fixed vocabulary of TEXT's
    words), so a cycle's ids show its sentence order."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        ids = [self.vocab.setdefault(w, 1000 + len(self.vocab)) for w in text.split(" ") if w != ""]
        return {"input_ids": ids}


@unittest.skipUnless(HAVE_TORCH, "torch")
class TextCycleShuffleTest(unittest.TestCase):
    """R2: ``cycle_shuffle`` -- every cycle of the built-in TEXT a seeded permutation of its sentences, still one
    continuous stream (D2) of the built-in text only (D2b); a manifest without ``order`` keeps the pre-R2 stream."""

    def setUp(self):
        self._saved = (dict(PL._TOK), dict(PL._TOKENIZERS), dict(PL._SHUF))
        PL._TOKENIZERS["/stubtok"] = _StubTok()
        PL._TOK.pop("/stubtok", None)
        PL._SHUF.clear()

    def tearDown(self):
        for d, old in zip((PL._TOK, PL._TOKENIZERS, PL._SHUF), self._saved):
            d.clear()
            d.update(old)

    def _sent_ids(self):
        tok = PL._TOKENIZERS["/stubtok"]
        return [tuple(tok(x)["input_ids"]) for x in PL.text_sentences()]

    def test_sentences_cover_text(self):
        sents = PL.text_sentences()
        self.assertGreaterEqual(len(sents), 8)
        self.assertEqual(" ".join(sents), " ".join(PL.re.split(PL.TEXT_SPLIT, PL.TEXT)).strip())

    def test_each_cycle_is_a_permutation_of_the_sentences(self):
        sent = self._sent_ids()
        per_cycle = sum(len(x) for x in sent)
        stream = PL.shuffled_text_stream("/stubtok", 3 * per_cycle).tolist()
        self.assertEqual(len(stream), 3 * per_cycle)
        orders = []
        for c in range(3):
            cyc = stream[c * per_cycle:(c + 1) * per_cycle]
            # the cycle is TEXT's sentences, each exactly once, in the order of randperm(seed + c)
            perm = torch.randperm(len(sent), generator=torch.Generator().manual_seed(PL.TEXT_SHUFFLE_SEED + c)).tolist()
            self.assertEqual(cyc, [t for i in perm for t in sent[i]])
            orders.append(perm)
        self.assertNotEqual(orders[0], orders[1])           # no exact repeat from one cycle to the next

    def test_window_is_consecutive_and_seeded(self):
        src = PL.text_source()
        n, ctx, w = 900, 880, 3
        ids = PL.token_ids(src, 11, w, n, model_dir="/stubtok")
        self.assertEqual(tuple(ids.shape), (w, n))
        period = len(PL.text_tokens("/stubtok"))
        g = torch.Generator(device="cpu").manual_seed(11)
        off = torch.randint(0, period, (w,), generator=g)
        stream = PL.shuffled_text_stream("/stubtok", int(off.max()) + n).tolist()
        for i in range(w):
            self.assertEqual(ids[i].tolist(), stream[int(off[i]):int(off[i]) + n])    # history then decode tokens
            self.assertEqual(ids[i, ctx].item(), stream[int(off[i]) + ctx])
        self.assertTrue(torch.equal(ids, PL.token_ids(src, 11, w, n, model_dir="/stubtok")))   # deterministic
        self.assertFalse(torch.equal(ids, PL.token_ids(src, 12, w, n, model_dir="/stubtok")))

    def test_only_text_tokens(self):
        allowed = set(PL.text_tokens("/stubtok"))
        ids = PL.token_ids(PL.text_source(), 3, 2, 2000, model_dir="/stubtok")
        self.assertTrue(set(ids.flatten().tolist()) <= allowed)

    def test_old_manifest_keeps_the_cycle_stream(self):
        old = {"kind": "text", "sha256": PL.TEXT_SHA256, "chars": len(PL.TEXT)}   # a pre-R2 record (no order)
        toks = PL.text_tokens("/stubtok")
        ids = PL.token_ids(old, 7, 2, 1000, model_dir="/stubtok")
        g = torch.Generator(device="cpu").manual_seed(7)
        off = torch.randint(0, len(toks), (2,), generator=g)
        for i in range(2):
            self.assertEqual(ids[i].tolist(), [toks[(int(off[i]) + j) % len(toks)] for j in range(1000)])
        self.assertEqual(PL._SHUF, {})                       # the shuffled stream was never built

    def test_unknown_order_or_split_refused(self):
        with self.assertRaises(PL.PrefixError):
            PL.token_ids(dict(PL.text_source(), order="reversed"), 0, 1, 10, model_dir="/stubtok")
        with self.assertRaises(PL.PrefixError):
            PL.token_ids(dict(PL.text_source(), split=r"\n"), 0, 1, 10, model_dir="/stubtok")
        with self.assertRaises(PL.PrefixError):
            PL.text_source("reversed")

    def test_manifest_problems_check_the_order(self):
        with tempfile.TemporaryDirectory() as d:
            meta = _prefix_task(d)
            m = UM.generate_prefix(d)
            self.assertEqual(UM.problems(m, meta), [])
            m["inputs"]["tokens"] = PL.text_source("cycle")          # a pre-R2 manifest stays valid
            self.assertEqual(UM.problems(m, meta), [])
            m["inputs"]["tokens"] = dict(PL.text_source(), order="reversed")
            self.assertEqual(len(UM.problems(m, meta)), 1)

    def test_version_bumped(self):
        self.assertEqual(PL.VERSION, "3")


class MetaHelpersTest(unittest.TestCase):
    def test_target_and_layer(self):
        self.assertEqual(PL.target_of({"target_callable": "a.b:C.forward"}), "a.b:C")
        self.assertEqual(PL.target_of({"candidate_bind": {"target": "x:Y"}, "target_callable": "a:B.forward"}), "x:Y")
        with self.assertRaises(PL.PrefixError):
            PL.target_of({})
        self.assertEqual(PL.layer_of({"representative_index": "4"}), 4)

    def test_is_prefix(self):
        self.assertTrue(PL.is_prefix({"ut_mode": "lite", "input_source": "prefix"}))
        self.assertFalse(PL.is_prefix({"ut_mode": "dump", "input_source": "prefix"}))
        self.assertFalse(PL.is_prefix({"ut_mode": "lite"}))
        self.assertTrue(PL.is_prefix({"ut_mode": "lite"}, {"input_source": "prefix"}))

    def test_layer_no(self):
        self.assertEqual(PL._layer_no("language_model.model.layers.5.self_attn.attn"), 5)
        self.assertEqual(PL._layer_no("model.layers.12.attn.swa_cache"), 12)
        self.assertIsNone(PL._layer_no("mtp.attn"))

    def test_native_class_mro(self):
        import types
        mod = types.ModuleType("_pl_fake_mod")
        native = type("Layer", (), {"__module__": "_pl_fake_mod"})
        native.__qualname__ = "Layer"
        sub = type("MkLayer", (native,), {"__module__": "mk_adapter"})
        mod.Layer = sub          # an overlay rebound the class
        sys.modules["_pl_fake_mod"] = mod
        try:
            m, name, cls = PL.native_class("_pl_fake_mod:Layer")
            self.assertIs(cls, native)
            mod.Layer = type("Other", (), {"__module__": "elsewhere"})
            with self.assertRaises(PL.PrefixError):
                PL.native_class("_pl_fake_mod:Layer")
        finally:
            sys.modules.pop("_pl_fake_mod", None)


class ManifestTest(unittest.TestCase):
    def test_generate_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            meta = _prefix_task(d)
            m = UM.generate_prefix(d)
            self.assertEqual(m["input_source"], "prefix")
            self.assertEqual(m["weights_source"], "checkpoint")
            # USER_DECISIONS D2 / D2b: the prefix default is the built-in TEXT, its sha256 recorded
            # R2: a new manifest records the cycle_shuffle order (part of the manifest, so of the reference cache key)
            self.assertEqual(m["inputs"]["tokens"], PL.text_source())
            self.assertEqual(m["inputs"]["tokens"]["order"], "cycle_shuffle")
            self.assertEqual([c["sig"] for c in m["layer_cases"]], ["w1_ctx1024", "w1_ctx20480"])
            self.assertTrue(all(c["steps"] == 7 and not c.get("centered_steps") for c in m["layer_cases"]))
            self.assertEqual(m["generator"]["script"], "prefix_live.py")
            self.assertEqual(m["generator"]["version"], PL.VERSION)
            self.assertEqual(UM.problems(m, meta), [])
            r = UM.generate_prefix(d, tokens="random_ids")
            self.assertEqual(r["inputs"]["tokens"], {"kind": "random_ids", "lo": 1000, "hi": 30000})
            self.assertEqual(UM.problems(r, meta), [])

    def test_compress_edge_case(self):
        with tempfile.TemporaryDirectory() as d:
            meta = _prefix_task(d)
            m = UM.generate_prefix(d, compress_ratios=[4, 128])
            edge = [c for c in m["layer_cases"] if c.get("boundary") == "compress_edge"]
            self.assertEqual(len(edge), 1)
            self.assertEqual(edge[0]["ctx"], 1023)
            self.assertEqual(edge[0]["residues"], {"4": 3, "128": 127})
            self.assertEqual(edge[0]["roles"], ["correctness"])
            self.assertEqual(UM.problems(m, meta), [])
            with self.assertRaises(ValueError):
                UM.generate_prefix(d, compress_ratios=[3])

    def test_problems_prefix_rules(self):
        with tempfile.TemporaryDirectory() as d:
            meta = _prefix_task(d)
            m = UM.generate_prefix(d)
            bad = dict(m, weights_source="real")
            self.assertTrue(any("weights_source" in p for p in UM.problems(bad, meta)))
            bad = json.loads(json.dumps(m))
            bad["inputs"]["tokens"]["kind"] = "zeros"
            self.assertTrue(any("tokens" in p for p in UM.problems(bad, meta)))
            bad = json.loads(json.dumps(m))
            bad["layer_cases"][0]["centered_steps"] = [1]
            self.assertTrue(any("centered" in p for p in UM.problems(bad, meta)))


class CacheKeyTest(unittest.TestCase):
    def test_prefix_key_ignores_derived_facts(self):
        with tempfile.TemporaryDirectory() as d:
            _prefix_task(d)
            json.dump(UM.generate_prefix(d), open(os.path.join(d, "ut_manifest.json"), "w"))
            os.makedirs(os.path.join(d, "facts"))
            json.dump({"shards": {"a": {"bytes": 1}}}, open(os.path.join(d, "facts", "checkpoint.json"), "w"))
            self.assertEqual(SR.input_source(d), "prefix")
            k0, det = SR.cache_key(d)
            self.assertEqual(det["input_source"], "prefix")
            self.assertIn("prefix_live.py", det["generator"])
            self.assertIn("prune_checkpoint.py", det["generator"])
            # facts derived FROM the reference do not move the key
            json.dump({"x": 1}, open(os.path.join(d, "facts", "act_stats.json"), "w"))
            json.dump({"declaration": {}}, open(os.path.join(d, "facts", "index_sets.json"), "w"))
            meta = json.load(open(os.path.join(d, "meta.json")))
            meta["stage_boundaries_captured"] = ["attn", "mlp"]
            meta["compare"] = {"form": "decoder_residual"}
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
            self.assertEqual(SR.cache_key(d)[0], k0)
            # the checkpoint pin, the engine and the manifest do
            json.dump({"shards": {"a": {"bytes": 2}}}, open(os.path.join(d, "facts", "checkpoint.json"), "w"))
            k1 = SR.cache_key(d)[0]
            self.assertNotEqual(k1, k0)
            meta["regime"]["engine"]["kv_cache_dtype"] = "auto"
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
            self.assertNotEqual(SR.cache_key(d)[0], k1)

    def test_capture_manifest_refused(self):
        with tempfile.TemporaryDirectory() as d:
            _prefix_task(d)
            m = UM.generate_prefix(d)
            m.pop("input_source")
            json.dump(m, open(os.path.join(d, "ut_manifest.json"), "w"))
            with self.assertRaises(SR.LiteRefError):
                SR.input_source(d)
            with self.assertRaises(SR.LiteRefError):
                SR.cache_key(d)

    def test_bad_input_source(self):
        with self.assertRaises(SR.LiteRefError):
            SR.input_source({"input_source": "server"})


@unittest.skipUnless(HAVE_TORCH, "torch")
class ReproStatisticsTest(unittest.TestCase):
    def _ref(self, scale, args_shift=0.0):
        steps = []
        for t in range(3):
            pages = torch.arange(32, dtype=torch.float32).reshape(2, 16).to(torch.bfloat16)
            steps.append({"args": [torch.tensor([1024 + t]), torch.ones(1, 8) + args_shift],
                          "kwargs": {}, "out": torch.ones(1, 8) * scale, "boundaries": {"mlp": [{"out": torch.ones(1, 8)}]},
                          "extra": {"seq_lens": torch.tensor([1025 + t]), "kv_window": [{"seq_len": 1025 + t,
                                    "first_block": 0, "pages": pages * (1 if t else scale)}], "key": "c"}})
        return {"layer": "m:L", "layer_index": 1, "boundaries": ["mlp"], "steps": steps, "skipped": {}, "framework": {}}

    def _run(self, a, b):
        with tempfile.TemporaryDirectory() as d:
            _prefix_task(d)
            key = "k" * 64
            dirs = [os.path.join(d, "a"), os.path.join(d, "b")]
            for x, ref in zip(dirs, (a, b)):
                os.makedirs(x)
                for r in range(4):
                    torch.save(ref, os.path.join(x, os.path.basename(SR.cache_path(d, r, key))))
            return SR.repro_statistics(dirs, key, 4, d, {"context_buckets": [1024]})

    def test_same_distribution(self):
        st = self._run(self._ref(1.0), self._ref(1.01))
        self.assertTrue(st["ok"], st)
        self.assertAlmostEqual(st["max_rms_ratio"], 1.01, places=3)
        self.assertEqual(st["ranks"]["0"]["args_identical_steps"], 3)
        self.assertGreater(st["ranks"]["0"]["kv_history_byte_diff_max"]["c"], 0)

    def test_other_distribution_or_schema(self):
        self.assertFalse(self._run(self._ref(1.0), self._ref(1.2))["ok"])
        b = self._ref(1.0)
        b["steps"][0]["out"] = torch.ones(1, 9)
        self.assertFalse(self._run(self._ref(1.0), b)["ok"])
        st = self._run(self._ref(1.0), self._ref(1.0, args_shift=0.5))
        self.assertTrue(st["ok"])           # inputs differ, outputs in distribution: reported, accepted
        self.assertEqual(st["ranks"]["0"]["args_identical_steps"], 0)


class VendorTest(unittest.TestCase):
    def test_lite_files(self):
        self.assertEqual(FW.lite_files({"ut_mode": "lite", "input_source": "prefix"}),
                         ("synth_ref.py", "prefix_live.py", "prune_checkpoint.py"))
        self.assertEqual(FW.lite_files("lite", "prefix"), ("synth_ref.py", "prefix_live.py", "prune_checkpoint.py"))
        with self.assertRaises(ValueError):
            FW.input_source_of({"input_source": "server"})

    def test_vendor_prefix_files(self):
        with tempfile.TemporaryDirectory() as d:
            TS.vendor(os.path.join(d, "b"), runtime=False, ut_mode="lite", input_source="prefix")
            for f in ("synth_ref.py", "prefix_live.py", "prune_checkpoint.py"):
                self.assertTrue(os.path.isfile(os.path.join(d, "b", f)), f)

    def test_pin_covers_prefix_files(self):
        with tempfile.TemporaryDirectory() as d:
            t = os.path.join(d, "t")
            TS.vendor(t, runtime=False, ut_mode="lite", input_source="prefix")
            json.dump({"ut_mode": "lite", "input_source": "prefix"}, open(os.path.join(t, "meta.json"), "w"))
            open(os.path.join(t, "cases.py"), "w").write("# cases\n")
            os.makedirs(os.path.join(t, "facts"))
            os.makedirs(os.path.join(t, "layer_weights"))
            json.dump({"params": {}}, open(os.path.join(t, "layer_weights", "rank0.json"), "w"))
            os.makedirs(os.path.join(t, "reference_io"))
            json.dump({"n_steps": 1}, open(os.path.join(t, "reference_io", "rank0.json"), "w"))
            json.dump({"schema": UM.SCHEMA}, open(os.path.join(t, "ut_manifest.json"), "w"))
            pins = TS.pin(t)
            for f in ("prefix_live.py", "prune_checkpoint.py", "synth_ref.py", "layer_weights", "reference_io",
                      "facts", "ut_manifest.json"):
                self.assertIn(f, pins)


class CheckpointPinTest(unittest.TestCase):
    def test_check_checkpoint(self):
        import prune_checkpoint as PC
        with tempfile.TemporaryDirectory() as d:
            m = os.path.join(d, "M_L2_abc")
            os.makedirs(m)
            open(os.path.join(m, "a.safetensors"), "wb").write(b"x" * 10)
            json.dump({"weight_map": {"model.layers.0.w": "a.safetensors"}}, open(os.path.join(m, PC.INDEX), "w"))
            json.dump({"num_hidden_layers": 2}, open(os.path.join(m, "config.json"), "w"))
            meta = {"model_path": d, "representative_index": 1}
            ck = PL.checkpoint_facts(meta, m, 2)
            self.assertEqual(ck["shards"]["a.safetensors"]["bytes"], 10)
            self.assertIn("sha256", ck["shards"]["a.safetensors"])
            t = os.path.join(d, "task")
            os.makedirs(os.path.join(t, "facts"))
            self.assertEqual(PL.check_checkpoint(t, meta, m), [])           # no pin yet
            json.dump(ck, open(os.path.join(t, "facts", "checkpoint.json"), "w"))
            self.assertEqual(PL.check_checkpoint(t, meta, m, full=True), [])
            open(os.path.join(m, "a.safetensors"), "wb").write(b"y" * 10)   # same size, other bytes
            self.assertEqual(PL.check_checkpoint(t, meta, m), [])
            self.assertTrue(PL.check_checkpoint(t, meta, m, full=True))
            open(os.path.join(m, "a.safetensors"), "wb").write(b"y" * 11)
            self.assertTrue(any("bytes" in p for p in PL.check_checkpoint(t, meta, m)))


@unittest.skipUnless(HAVE_TORCH, "torch")
class FactsFromRefsTest(unittest.TestCase):
    def test_capture_summary_of_dict(self):
        import contract_draft as CD
        ref = {"framework": {"ir_op_priority": {"rms_norm": ["vllm_c"]}}, "steps": [{
            "args": [torch.zeros(1, dtype=torch.int64), torch.zeros(1, 8)], "kwargs": {}, "boundaries": {},
            "extra": {"kv_cache_shape": [5, 2, 16, 4], "kv_block_dim": 0, "block_size": 16,
                      "block_table": torch.zeros(1, 3, dtype=torch.int32)}}]}
        out = CD._capture_summary_read(ref)
        self.assertEqual(out["ir_op_priority"], {"rms_norm": ["vllm_c"]})
        self.assertEqual(out["kv_cache_shape"], [5, 2, 16, 4])
        self.assertEqual(out["block_table_stride"], 3)
        self.assertEqual(CD._capture_summary_read("/nonexistent.pt"), {})


class FreezeSpecTest(unittest.TestCase):
    def _init(self, d, *extra):
        cmd = [sys.executable, os.path.join(_SCRIPTS, "freeze_layer.py"), "init", "--task", d, "--kind", "k",
               "--target", "m:L", "--index", "1", "--layer-indices", "1", "--model", d, "--tp", "4",
               "--tp-groups", "4+5+6+7", "--gpu-pool", "4", "--contexts", "1024", "--gpu-lock", "/bin/true"] + list(extra)
        return subprocess.run(cmd + ["--", "--x"], capture_output=True, text=True)

    def test_lite_defaults_to_prefix_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._init(d, "--ut-mode", "lite")
            self.assertEqual(r.returncode, 0, r.stderr)
            s = json.load(open(os.path.join(d, "freeze_spec.json")))
            self.assertEqual((s["ut_mode"], s["input_source"], s["weights_source"], s["tokens"]),
                             ("lite", "prefix", "checkpoint", "text"))

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertNotEqual(self._init(d, "--ut-mode", "lite", "--weights-source", "real").returncode, 0)
            # dump and capture live only in the development tree
            self.assertNotEqual(self._init(d, "--ut-mode", "dump").returncode, 0)
            self.assertNotEqual(self._init(d, "--ut-mode", "lite", "--input-source", "capture").returncode, 0)
            self.assertFalse(os.path.exists(os.path.join(d, "freeze_spec.json")))

    def test_random_draws(self):
        # D1.3: lite defaults to 8 (the spec gets no key unless given); --random-draws overrides; < 1 refused
        import freeze_layer as FL
        self.assertEqual(FL.random_draws_for({"ut_mode": "lite", "input_source": "prefix"}), 8)
        self.assertEqual(FL.random_draws_for({"ut_mode": "lite", "random_draws": 5}), 5)
        self.assertEqual(FL.random_draws_for({"ut_mode": "lite", "random_draws": 8}), 8)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self._init(d, "--ut-mode", "lite").returncode, 0)
            self.assertNotIn("random_draws", json.load(open(os.path.join(d, "freeze_spec.json"))))
        with tempfile.TemporaryDirectory() as d:
            r = self._init(d, "--ut-mode", "lite", "--random-draws", "8")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.load(open(os.path.join(d, "freeze_spec.json")))["random_draws"], 8)
        with tempfile.TemporaryDirectory() as d:
            self.assertNotEqual(self._init(d, "--ut-mode", "lite", "--random-draws", "0").returncode, 0)

    def test_capture_boundaries(self):
        import freeze_layer as FL
        self.assertIsNone(FL._capture_boundaries({}))
        self.assertEqual(FL._capture_boundaries({"capture_args": ["--boundaries", "a,b"]}), ["a", "b"])
        self.assertEqual(FL._capture_boundaries({"capture_args": ["--boundaries=attn"]}), ["attn"])


class CheckpointLeaseQueueTest(unittest.TestCase):
    """contract_stage._queue_group: a CPU command on a checkpoint task QUEUES for its TP group like gpu_lock.sh (blocking
    flock on the leader), instead of polling and starving behind blocking waiters."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.env = dict(os.environ)
        os.environ.update(KERNEL_EXTRACT_LOCK_DIR=self.d, GEAK_GPU_REQUIRE_IDLE="0")

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env)
        shutil.rmtree(self.d, ignore_errors=True)

    def _hold(self, gpu, seconds):
        return subprocess.Popen(["flock", "-x", os.path.join(self.d, f"gpu_{gpu}.lock"), "sleep", str(seconds)])

    def test_free_waits_and_times_out(self):
        import time
        import contract_stage as CS
        import tp_group_lock as TL
        lease = CS._queue_group([7, 6, 5, 4], 5, TL)
        self.assertEqual(lease.members, [4, 5, 6, 7])
        lease.release()
        p = self._hold(4, 2)
        time.sleep(0.3)
        t0 = time.monotonic()
        lease = CS._queue_group([4, 5, 6, 7], 30, TL)          # queues behind the holder, gets it when it exits
        self.assertIsNotNone(lease)
        self.assertGreater(time.monotonic() - t0, 1.0)
        lease.release()
        p.wait()
        p = self._hold(4, 5)
        time.sleep(0.3)
        self.assertIsNone(CS._queue_group([4, 5, 6, 7], 1, TL))  # deadline
        p.kill()
        p.wait()


class VerifyStaticPrefixTest(unittest.TestCase):
    def test_weight_dump_and_pin_refused(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("verify_freeze", os.path.join(_SCRIPTS, "verify_freeze.py"))
        VF = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(VF)
        with tempfile.TemporaryDirectory() as d:
            meta = _prefix_task(d)
            json.dump(UM.generate_prefix(d), open(os.path.join(d, "ut_manifest.json"), "w"))
            os.makedirs(os.path.join(d, "layer_weights"))
            open(os.path.join(d, "layer_weights", "rank0.pt"), "wb").write(b"x")

            class Rep:
                def __init__(self):
                    self.errors, self.info = [], {}

                def err(self, m):
                    self.errors.append(m)
            rep = Rep()
            VF.check_lite_static(d, meta, rep)
            self.assertTrue(any("weight dump" in e for e in rep.errors), rep.errors)
            self.assertTrue(any("checkpoint.json" in e for e in rep.errors), rep.errors)
            self.assertEqual(rep.info["ut_lite"]["input_source"], "prefix")


if __name__ == "__main__":
    unittest.main()
