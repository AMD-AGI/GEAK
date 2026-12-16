"""CPU tests of stage_probe.py on a per-cache layer (several KV caches: ``cases_vllm.MultiKV``).

A layer whose KV caches are not one paged K / V cache (DeepSeek-V4: a packed sliding-window cache, compressed /
indexer caches) is replayed per cache by the harness: ``DecoderCases._per_cache`` and a ``MultiKV`` per call
(``bufs`` / ``tables`` / ``slots`` keyed by cache name, no ``.cache``). The probe crashed on it in
``build_sequences`` ("'MultiKV' object has no attribute 'cache'", SD-1 self gate, DeepSeek-V4 swa_hashmoe), so a
direct gate on such a layer could never get past the probe leg. Here: a fake per-cache decoder built on the real
cases_vllm helpers (MultiKV, block_table, token_slots, plan_run, follows_caches, consecutive_run) with two caches
of different block sizes. Runs from ``scripts/``: ``python3 -m unittest tests.test_stage_probe_multi``.
"""

import importlib.util
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
_RT = os.path.join(os.path.dirname(os.path.join(os.path.dirname(_HERE), "scripts")), "runtime")
if _RT not in sys.path:
    sys.path.insert(0, _RT)

import torch  # noqa: E402

import layer_capture as LC  # noqa: E402
import stage_probe as SP  # noqa: E402
from mk_runtime import probe as PR  # noqa: E402

PAGE = (4, 6)          # every cache: [block, PAGE] uint8 pages; block size in tokens per cache below
BLOCK = {"swa": 4, "cmp": 8}


def _cv():
    spec = importlib.util.spec_from_file_location("_t_cases_vllm_multi", os.path.join(os.path.join(os.path.dirname(_HERE), "scripts"), "cases_vllm.py"))
    CV = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = CV        # the probe finds follows_caches / consecutive_run through the class's module
    spec.loader.exec_module(CV)
    return CV


CV = _cv()


class Slot:
    def __init__(self, name):
        self.name, self.block_size, self.uses_slot_mapping = name, BLOCK[name], True


def _step(seq_len, fill):
    """A captured decode step of one sequence: per cache, the window from block 0 to the token's block."""
    caches = []
    for name, bs in BLOCK.items():
        n = (seq_len - 1) // bs + 1
        caches.append({"key": name, "path": f"attn.{name}", "block_size": bs, "entries_per_block": bs,
                       "slot_mapping": torch.tensor([seq_len - 1]),
                       "kv_window": [{"seq_len": seq_len, "first_block": 0, "note": "kept",
                                      "pages": torch.full((n,) + PAGE, fill, dtype=torch.uint8)}]})
    return {"args": [torch.zeros(1, 8)], "kwargs": {"positions": torch.tensor([seq_len - 1])}, "out": None,
            "extra": {"kv_caches": caches, "seq_lens": torch.tensor([seq_len], dtype=torch.int32),
                      "block_size": BLOCK["swa"]}}       # the capture's top-level key (the first cache's)


class Env:
    """LayerEnv's per-cache builders (cases_vllm.LayerEnv.run_kv / fresh_multi_kv / _tables / _multi) on CPU."""
    device = "cpu"

    def __init__(self):
        self.caches = [Slot(n) for n in BLOCK]
        self.fresh_calls = 0

    def fresh_kv(self, *a, **k):            # LayerEnv has it (the single-cache builder): never used here
        raise AssertionError("fresh_kv on a per-cache layer")

    def cache_records(self, extra):      # LayerEnv.cache_records: layer_capture.kv_entries, both formats
        return {e.get("key"): e for e in LC.kv_entries(extra) if e.get("status") != "no_cache"}

    def _alloc(self, n_blocks):
        b = torch.zeros((n_blocks,) + PAGE, dtype=torch.uint8)
        return b, b

    def _tables(self, c, rows, scratch, n_logical, seq_lens):
        bt = CV.block_table(rows, scratch, n_logical, torch, "cpu")
        return bt, torch.tensor(CV.token_slots(rows, seq_lens, c.block_size, True), dtype=torch.int64)

    def _multi(self, bufs, tables, slots, seq_lens):
        sl = torch.tensor([int(x) for x in seq_lens], dtype=torch.int32)
        return CV.MultiKV(bufs, tables, slots, sl, (sl - 1).to(torch.int64))

    def run_kv(self, extras):
        recs = [self.cache_records(ex) for ex in extras]
        seqs = [[int(kw["seq_len"]) for kw in next(iter(r.values()))["kv_window"]] for r in recs]
        bufs, plans = {}, {}
        for c in self.caches:
            wins = [r[c.name]["kv_window"] for r in recs]
            n_blocks, scratch, rows, n_logical = CV.plan_run(wins, c.block_size)
            view, bound = self._alloc(n_blocks)
            for kw, (first, last, base) in zip(wins[0], rows):
                bound[base:base + kw["pages"].shape[0]].copy_(kw["pages"])
            bufs[c.name], plans[c.name] = (view, bound), (rows, scratch, n_logical)
        out = []
        for sl in seqs:
            tables, slots = {}, {}
            for c in self.caches:
                tables[c.name], slots[c.name] = self._tables(c, *plans[c.name], sl)
            out.append(self._multi(bufs, tables, slots, sl))
        return out

    def fresh_multi_kv(self, seq_lens, n_max, recs):
        self.fresh_calls += 1
        bufs, tables, slots = {}, {}, {}
        for c in self.caches:
            bps = (int(n_max) - 1) // c.block_size + 1
            w = len(seq_lens)
            rows = [(0, bps - 1, 1 + i * bps) for i in range(w)]      # block 0 = vLLM's null block, unused
            view, bound = self._alloc(w * bps + 2)
            bound.fill_(7)                          # the seeded captured pages
            bufs[c.name] = (view, bound)
            tables[c.name], slots[c.name] = self._tables(c, rows, w * bps + 1, bps, seq_lens)
        return self._multi(bufs, tables, slots, seq_lens)


def _decoder():
    class FakeC:
        _per_cache = True
        io = None
        steps = [_step(9, 1), _step(10, 2), _step(11, 3), _step(30, 4)]
        env = Env()

        def sigs(self):
            return [("w1_ctx9", 1, 9, [0, 1, 2]), ("w1_ctx30", 1, 30, [3])]

        def kv(self, st, cache=None, pages=True):
            return self.env.run_kv([st["extra"]])[0]

        def args(self, st, kv=None):
            return (tuple(st["args"]), dict(st["kwargs"]), kv if kv is not None else self.kv(st))

        def random_args(self, st, g, kv=None):
            return (tuple(torch.randn(1, 8, generator=g) for _ in st["args"]), dict(st["kwargs"]), kv)

    FakeC.__module__ = CV.__name__
    return FakeC()


def _writer(stray=False, skip=()):
    """The layer call: writes 0xAB at every cache's current-token slot (and, ``stray``, one byte elsewhere;
    never into the caches in ``skip``)."""
    def call(args):
        _, _, kv = args
        for n, (_, bound) in kv.bufs.items():
            bs = BLOCK[n]
            for s in (kv.slots[n].reshape(-1).tolist() if n not in skip else []):
                bound[s // bs, (s % bs) % PAGE[0], 0] = 0xAB
            if stray:
                bound[-1, 0, 1] = 0xCD
        PR.put("attn", "x", torch.zeros(1, 8))
    return call


class MultiCacheProbeTest(unittest.TestCase):
    def setUp(self):
        self.C = _decoder()
        self.cases = types.SimpleNamespace(_C=self.C, call=_writer())

    def test_sequences_of_a_per_cache_layer(self):
        seqs = SP.build_sequences(self.cases, None, {}, 3, 2)
        self.assertEqual([c["src"] for c in seqs["single"]], [0, 3])
        self.assertEqual([c["src"] for c in seqs["cached"]], [0, 1, 2])
        bufs = {id(c["args"][2].bufs["swa"][1]) for c in seqs["cached"]}
        self.assertEqual(len(bufs), 1)                                   # one plan for the captured run
        self.assertEqual(seqs["cached"][1]["mwin"]["cmp"], [{"seq_len": 10, "first_block": 0, "n": 2}])
        self.assertEqual(len(seqs["fresh"]), 3)
        self.assertEqual(self.C.env.fresh_calls, 1)                      # fresh: one layout, steps chained
        self.assertEqual(len({id(c["args"][2].bufs["swa"][1]) for c in seqs["fresh"]}), 1)
        self.assertEqual([c["args"][2].seq_lens.tolist() for c in seqs["fresh"]], [[1], [2], [3]])
        self.assertEqual([int(c["args"][2].slots["swa"][0]) for c in seqs["fresh"]], [4, 5, 6])   # block 1 on
        self.assertEqual(int(seqs["fresh"][2]["args"][1]["positions"][0]), 2)

    def test_probe_call_records_every_cache_and_the_reference_extra_reads_it(self):
        seqs = SP.build_sequences(self.cases, None, {}, 3, 1)
        case = seqs["cached"][1]
        rec = SP.probe_call(self.cases, PR, case, None, None)
        self.assertIsNone(rec["exception"])
        kv = rec["kv"]
        self.assertTrue(kv["multi"])
        self.assertEqual(sorted(kv["caches"]), ["cmp", "swa"])
        self.assertEqual(kv["caches"]["swa"]["outside_changed"], 0)
        self.assertEqual(kv["caches"]["swa"]["pre"][0].shape[0], 3)      # blocks 0..2 of the 10-token window
        # the reference's extra: the captured records, each window = the pages the kernel saw before the call
        ex = SP._extra_multi({"kv_caches": self.C.steps[1]["extra"]["kv_caches"], "seq_lens": torch.tensor([10])}, kv)
        swa = [e for e in ex["kv_caches"] if e["key"] == "swa"][0]
        self.assertEqual(swa["kv_window"][0]["note"], "kept")
        self.assertTrue(torch.equal(swa["kv_window"][0]["pages"], kv["caches"]["swa"]["pre"][0]))
        self.assertEqual(int(swa["slot_mapping"][0]), int(case["args"][2].slots["swa"][0]))
        self.assertEqual(swa["entries_per_block"], 4)
        self.assertEqual(ex["seq_lens"].tolist(), [10])
        self.assertTrue(SP._kv_tensors(ex))

    def test_a_write_outside_the_current_blocks_is_a_state_write_problem(self):
        seqs = SP.build_sequences(self.cases, None, {}, 3, 1)
        bad = SP.probe_call(types.SimpleNamespace(_C=self.C, call=_writer(stray=True)), PR, seqs["fresh"][0], None, None)
        self.assertGreater(bad["kv"]["caches"]["swa"]["outside_changed"], 0)
        J = types.SimpleNamespace(kv_lay=None, kv_num=None)
        out = SP.Judge.judge_kv(J, "attn", None, {}, {0: bad})
        self.assertFalse(out["ok"])
        self.assertTrue(any("cache swa" in p and "outside" in p for p in out["problems"]), out["problems"])
        good = SP.probe_call(self.cases, PR, seqs["fresh"][0], None, None)
        self.assertTrue(SP.Judge.judge_kv(J, "attn", None, {}, {0: good})["ok"])

    def test_a_fresh_step_that_skips_a_cache_write_is_a_state_write_problem(self):
        seqs = SP.build_sequences(self.cases, None, {}, 3, 1)
        J = types.SimpleNamespace(kv_lay=None, kv_num=None)
        bad = SP.probe_call(types.SimpleNamespace(_C=self.C, call=_writer(skip=("swa",))), PR, seqs["fresh"][1], None, None)
        bad.update(seq="fresh")
        out = SP.Judge.judge_kv(J, "attn", None, {}, {0: bad})
        self.assertTrue(any("cache swa" in p and "not written" in p for p in out["problems"]), out["problems"])
        self.assertFalse(any("cache cmp" in p for p in out["problems"]), out["problems"])
        seqs = SP.build_sequences(self.cases, None, {}, 3, 1)          # new buffers: the bad call wrote cmp already
        good = SP.probe_call(self.cases, PR, seqs["fresh"][1], None, None)
        good.update(seq="fresh")
        self.assertTrue(SP.Judge.judge_kv(J, "attn", None, {}, {0: good})["ok"])

    def test_fresh_steps_read_the_earlier_writes(self):
        seqs = SP.build_sequences(self.cases, None, {}, 3, 1)
        for c in seqs["fresh"]:
            rec = SP.probe_call(self.cases, PR, c, None, None)
        # step 3 saw the bytes steps 1 and 2 wrote in block 0 of the swa cache
        pre = rec["kv"]["caches"]["swa"]["pre"][0]
        self.assertEqual(pre.shape[0], 1)
        self.assertEqual(int(pre[0, 0, 0]), 0xAB)
        self.assertEqual(int(pre[0, 1, 0]), 0xAB)


def _legacy_step(seq_len, first, fill):
    """A captured step of a layer with ONE cache registered by its prefix: the legacy flat record (top-level
    kv_window / block_size / slot_mapping / layer_name, registered_by_prefix), replayed per cache."""
    n = (seq_len - 1) // BLOCK["swa"] - first + 1
    return {"args": [torch.zeros(1, 8)], "kwargs": {"positions": torch.tensor([seq_len - 1])}, "out": None,
            "extra": {"layer_name": "swa", "registered_by_prefix": True, "block_size": BLOCK["swa"],
                      "slot_mapping": torch.tensor([1000 + seq_len]), "seq_lens": torch.tensor([seq_len], dtype=torch.int32),
                      "block_table": torch.tensor([[90 + k for k in range(first + n)]], dtype=torch.int32),
                      "kv_window": [{"seq_len": seq_len, "first_block": first,
                                     "pages": torch.full((n,) + PAGE, fill, dtype=torch.uint8)}]}}


class LegacyFlatPerCacheTest(unittest.TestCase):
    """swa_hashmoe's case: one cache, flat capture record, replayed per cache (MultiKV)."""

    def setUp(self):
        C = _decoder()
        C.env = Env()
        C.env.caches = [Slot("swa")]
        type(C).steps = [_legacy_step(30, 5, 1), _legacy_step(31, 5, 2), _legacy_step(32, 5, 3)]
        type(C).sigs = lambda self: [("w1_ctx30", 1, 30, [0, 1, 2])]
        self.C = C
        self.cases = types.SimpleNamespace(_C=C, call=_writer())

    def test_the_reference_reads_the_pages_the_kernel_saw(self):
        seqs = SP.build_sequences(self.cases, None, {}, 3, 1)
        for c in seqs["fresh"][:2]:
            rec = SP.probe_call(self.cases, PR, c, None, None)
        ex = SP._extra_multi(dict(self.C.steps[0]["extra"]), rec["kv"])
        w = ex["kv_window"]
        self.assertEqual([(x["seq_len"], x["first_block"], x["pages"].shape[0]) for x in w], [(2, 0, 1)])
        self.assertTrue(torch.equal(w[0]["pages"], rec["kv"]["caches"]["swa"]["pre"][0]))
        self.assertEqual(int(w[0]["pages"][0, 0, 0]), 0xAB)          # step 1's write, not the captured fill
        self.assertEqual(ex["slot_mapping"].tolist(), [5])                 # block 1 (block 0 is the null block)
        self.assertEqual(ex["seq_lens"].tolist(), [2])
        self.assertEqual(ex["block_table"].tolist(), [[0]])
        e = LC.kv_entries(ex)[0]                                     # what ref_stages reads
        self.assertEqual((e["key"], e["kv_window"][0]["first_block"]), ("swa", 0))
        # cached: the captured window geometry, the kernel's pages
        rec = SP.probe_call(self.cases, PR, seqs["cached"][1], None, None)
        ex = SP._extra_multi(dict(self.C.steps[1]["extra"]), rec["kv"])
        self.assertEqual(ex["kv_window"][0]["first_block"], 5)
        self.assertTrue(torch.equal(ex["kv_window"][0]["pages"], rec["kv"]["caches"]["swa"]["pre"][0]))


class _QsaCmp:
    """Stands for vLLM's QSACompressedKeyCache: ``layer_capture.bound_cache_layout`` goes by the class's module and
    name and the module's ``head_size``."""
    head_size = 5


_QsaCmp.__module__, _QsaCmp.__name__ = "vllm.models.qwen4_exp.common.qsa_indexer", "QSACompressedKeyCache"


def _lc_without(*names):
    """A layer_capture module as a task dir frozen before ``names`` existed pins it: this tree's, without them."""
    old = types.ModuleType("_t_layer_capture_pinned_before")
    old.__dict__.update({k: v for k, v in vars(LC).items() if k not in names and not k.startswith("__")})
    return old


class PinnedLayerCaptureTest(unittest.TestCase):
    """``C.env.lc`` is the layer_capture.py pinned in the task dir (``cases_vllm.LayerEnv.build``:
    ``_load(task_dir, "layer_capture")``), not this tree's. The probe asked it for ``bound_cache_layout``
    unconditionally, so the direct gate's probe of a per-cache task frozen before that function existed stopped
    with "AttributeError: module ... has no attribute 'bound_cache_layout'"."""

    def _records(self, lc=None, stray=True):
        C = _decoder()
        C.env = Env()
        if lc is not None:
            C.env.lc = lc
        cases = types.SimpleNamespace(_C=C, call=_writer(stray=stray))
        seqs = SP.build_sequences(cases, None, {}, 3, 1)
        out = []
        for case in (seqs["fresh"][0], seqs["cached"][1]):
            rec = SP.probe_call(cases, PR, case, None, None)
            self.assertIsNone(rec["exception"])
            out.append({n: {k: v for k, v in c.items() if k != "pre"} for n, c in rec["kv"]["caches"].items()})
        return out

    def test_a_task_pinned_before_bound_cache_layout_is_probed_as_before(self):
        old = _lc_without("bound_cache_layout", "is_qsa_ring")
        self.assertFalse(hasattr(old, "bound_cache_layout"))
        for stray in (False, True):
            got = self._records(old, stray)                     # raised AttributeError
            self.assertEqual(got, self._records(None, stray))   # the per-block count, as with no lc at all
            self.assertEqual(got, self._records(LC, stray))     # and as today's lc on a cache that is not a QSA one
        self.assertGreater(self._records(old)[0]["swa"]["outside_changed"], 0)
        self.assertEqual(self._records(old, stray=False)[0]["swa"]["outside_changed"], 0)

    def _qsa_outside(self, lc):
        """One compressed QSA index cache bound as [blocks, entries, 1, head]: 8 tokens per block, 2 per entry. The
        call writes the token's entry (block 1, row 1) and one more row of the same block (row 3)."""
        bs, tpe = 8, 2
        c = types.SimpleNamespace(name="cmp", block_size=bs, uses_slot_mapping=True, tokens_per_entry=tpe,
                                  module=_QsaCmp(), geom={})
        env = types.SimpleNamespace(caches=[c], fresh_kv=None)
        if lc is not None:
            env.lc = lc
        C = types.SimpleNamespace(env=env, sigs=None)
        bound = torch.zeros(3, bs // tpe, 1, _QsaCmp.head_size, dtype=torch.uint8)
        kv = types.SimpleNamespace(bufs={"cmp": (bound, bound)}, tables={"cmp": torch.tensor([[1]])},
                                   slots={"cmp": torch.tensor([1 * bs + 3])}, seq_lens=torch.tensor([4]))

        def call(args):
            bound[1, 1, 0, 0] = 0xAB
            bound[1, 3, 0, 0] = 0xCD

        rec = SP._probe_call_multi(types.SimpleNamespace(_C=C, call=call), PR, {"args": None, "mwin": {}}, kv,
                                   {"exception": None})
        self.assertIsNone(rec["exception"])
        self.assertTrue(rec["kv"]["caches"]["cmp"]["checked"])
        return rec["kv"]["caches"]["cmp"]["outside_changed"]

    def test_with_bound_cache_layout_a_qsa_cache_is_checked_per_entry_row(self):
        self.assertIsNotNone(LC.bound_cache_layout(_QsaCmp(), torch.zeros(3, 4, 1, _QsaCmp.head_size)))
        self.assertEqual(self._qsa_outside(LC), 1)              # row 3 is not the token's entry
        # without the function (and without any lc): per block, the count before the function existed
        self.assertEqual(self._qsa_outside(_lc_without("bound_cache_layout", "is_qsa_ring")), 0)
        self.assertEqual(self._qsa_outside(None), 0)


class EntrySlotsTest(unittest.TestCase):
    def test_a_compressed_record_gets_entry_slots(self):
        rec = {"slot_unit": "entry", "tokens_per_entry": 4, "entries_per_block": 64}
        # token slot = compact block * 256 + pos % 256 -> entry slot = block * 64 + (pos % 256) // 4 where the token
        # closes its entry ((pos % 256 + 1) % 4 == 0), PAD elsewhere (as the capture records it)
        self.assertEqual(SP._entry_slots([2 * 256 + 15, 2 * 256 + 13, -1], 256, rec), [2 * 64 + 3, -1, -1])
        self.assertEqual(SP._entry_slots([77], 256, {"slot_unit": "entry", "tokens_per_entry": 1}), [77])
        self.assertEqual(SP._entry_slots([77], 64, {}), [77])


sys.path.insert(0, _HERE)
import test_stage_probe as TSP  # noqa: E402  (the toy layer)


class IntStepKeyTest(unittest.TestCase):
    """A contract reference may take its step argument as the captured step's index (the drafted DeepSeek-V4
    attn: tag = ("rank", int(i), ...)); the probe's synthetic steps must accept int(). Before: the probe keyed
    them by tuples and every such reference failed as a contract problem."""
    setUp, tearDown = TSP.ToyLayerTest.setUp, TSP.ToyLayerTest.tearDown
    write_contract, judge = TSP.ToyLayerTest.write_contract, TSP.ToyLayerTest.judge

    def test_a_reference_that_takes_int_of_its_step(self):
        self.write_contract(scale_ref="lambda S, i, X, r: (L.f64(X[r]['x']) * (2.0 + 0 * int(i)),)")
        r = self.judge()
        self.assertTrue(r["ok"], r["problems"])
        self.assertGreater(r["stages"]["scale"]["local"]["cases"], 0)

    def test_synthetic_steps_are_ints_past_the_captured_ones(self):
        S = SP.ProbeSession(self.task)
        a = S.add(("probe", "all", "fresh", 0, 0), {0: {"extra": {"k": 1}}})
        b = S.add(("chain", "all", "fresh", 0), {0: {"extra": {"k": 2}}})
        c = S.add(("probe", "all", "fresh", 0, 0), {0: {"extra": {"k": 3}}})   # re-registered: a new step
        self.assertTrue(all(isinstance(x, int) for x in (a, b, c)) and len({a, b, c}) == 3 and min(a, b, c) >= S.n_steps)
        self.assertEqual((S.extra(0, a)["k"], S.extra(0, b)["k"], S.extra(0, c)["k"]), (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
