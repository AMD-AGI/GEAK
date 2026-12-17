"""CPU tests: the Qwen4Exp (Qwen3.8) QSA index caches in capture, replay and the static checks.

A QSA layer has three caches of different block sizes. vLLM's ``_QSAIndexerCache.bind_kv_cache`` binds the two
index caches as ``[blocks, entries, 1, head_size]`` (entry axis 1, not 2); the raw-key cache
(``QSARawKeyCache``) is a ring: one page per request, written at slot ``page * block_size + pos % block_size``;
the compressed-key cache (``QSACompressedKeyCache``) writes one entry per ``tokens_per_entry`` = 4 tokens (slot -1
otherwise). The modules here are stand-ins with the real classes' module and names.

``MK_QSA_SCRIPTS`` selects the scripts dir under test (default: this tree).
"""

import importlib.util
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_TREE = os.path.join(os.path.dirname(_HERE), "scripts")
_SCRIPTS = os.path.abspath(os.environ.get("MK_QSA_SCRIPTS") or _TREE)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

QSA_MOD = "vllm.models.qwen4_exp.common.qsa_indexer"


def _load(name):
    key = f"_qsa_{name}_{abs(hash(_SCRIPTS))}"
    if key not in sys.modules:
        saved = list(sys.path)
        try:
            sys.path.insert(0, _SCRIPTS)
            spec = importlib.util.spec_from_file_location(key, os.path.join(_SCRIPTS, f"{name}.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
        finally:
            sys.path[:] = saved
    return sys.modules[key]


def _module(cls_name, head_size, module=QSA_MOD, kv_cache=None):
    cls = type(cls_name, (), {"__module__": module})
    m = cls()
    m.head_size = head_size
    if kv_cache is not None:
        m.kv_cache = kv_cache
    return m


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")

    def test_bound_layout_of_the_qsa_index_caches(self):
        raw = torch.zeros(259, 4, 1, 140)
        lay = self.LC.bound_cache_layout(_module("QSARawKeyCache", 140), raw)
        self.assertEqual(lay, {"block_axis": 0, "entry_axis": 1, "bound_stride": tuple(raw.stride())})
        cmp = torch.zeros(3, 208, 1, 128)
        self.assertIsNotNone(self.LC.bound_cache_layout(_module("QSACompressedKeyCache", 128), cmp))
        self.assertTrue(self.LC.is_qsa_ring(_module("QSARawKeyCache", 140)))
        self.assertFalse(self.LC.is_qsa_ring(_module("QSACompressedKeyCache", 128)))

    def test_other_caches_have_no_bound_layout(self):
        t = torch.zeros(3, 1, 832, 512)
        self.assertIsNone(self.LC.bound_cache_layout(_module("Attention", 512, "vllm.attention.layer"), t))
        self.assertFalse(self.LC.is_qsa_ring(_module("QSARawKeyCache", 140, "vllm.other")))

    def test_unsupported_binding_refused(self):
        with self.assertRaises(ValueError):
            self.LC.bound_cache_layout(_module("QSARawKeyCache", 140), torch.zeros(259, 1, 4, 140))
        with self.assertRaises(ValueError):
            self.LC.bound_cache_layout(_module("QSARawKeyCache", 128), torch.zeros(259, 4, 1, 140))
        with self.assertRaises(ValueError):
            self.LC.bound_cache_layout(_module("QSAOtherCache", 140), torch.zeros(259, 4, 1, 140))

    def test_entries_on_axis_1(self):
        LC = self.LC
        lay = {"block_axis": 0, "entry_axis": 1, "bound_stride": ()}
        g = LC.cache_geometry([259, 4, 1, 140], {"block_size": 4}, 4, lay)
        self.assertEqual((g["entries_per_block"], g["block_size"], g["tokens_per_entry"]), (4, 4, 1))
        self.assertEqual(g["kv_block_dim"], 0)
        self.assertEqual(g["bound_layout"], lay)
        g = LC.cache_geometry([3, 208, 1, 128], {"block_size": 832}, 832, lay)
        self.assertEqual((g["entries_per_block"], g["block_size"], g["tokens_per_entry"]), (208, 832, 4))
        g = LC.cache_geometry([3, 1, 832, 512], {"block_size": 832}, 832)
        self.assertEqual((g["entries_per_block"], g["block_size"], g["tokens_per_entry"]), (832, 832, 1))
        with self.assertRaises(ValueError):
            LC.cache_geometry([3, 208, 128], {"block_size": 832}, 832, lay)

    def test_non_qsa_unchanged(self):
        LC = self.LC
        for shape, spec, mbs in (([259, 4, 1, 140], {"block_size": 4}, 4), ([3, 1, 832, 512], {"block_size": 832}, None),
                                 ([2, 9, 16, 8, 64], {"block_size": 16}, 16), ([9, 64, 576], {"block_size": 64}, 64)):
            g = LC.cache_geometry(shape, spec, mbs)
            self.assertEqual(g, LC.cache_geometry(shape, spec, mbs, None))
            self.assertNotIn("bound_layout", g)
        # without the layout the raw-key binding reads the head axis (the bug this layout fixes)
        self.assertEqual(LC.cache_geometry([259, 4, 1, 140], {"block_size": 4}, 4)["entries_per_block"], 1)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CaptureRingTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")

    def _record(self, cls_name, kvc, bt, sl, spec):
        m = _module(cls_name, kvc.shape[-1], kv_cache=kvc)
        md = SimpleNamespace(block_table=bt, seq_lens=sl)
        return self.LC._cache_record("k", "self_attn.k", m, md, spec, None, (None, None), torch)

    def test_ring_records_the_one_page(self):
        kvc = torch.arange(9 * 4 * 140, dtype=torch.float32).reshape(9, 4, 1, 140)
        bt = torch.tensor([[3, 0, 0], [5, 0, 0]], dtype=torch.int32)
        e = self._record("QSARawKeyCache", kvc, bt, torch.tensor([1025, 6]), {"block_size": 4})
        self.assertNotIn("_error", e)
        self.assertTrue(e["circular"])
        self.assertEqual(e["entries_per_block"], 4)
        self.assertEqual(e["block_table"].tolist(), [[3], [5]])
        self.assertEqual([(p["first_block"], p["block_ids"].tolist()) for p in e["kv_window"]], [(0, [3]), (0, [5])])
        self.assertTrue(torch.equal(e["kv_window"][0]["pages"], kvc[3:4]))

    def test_ring_without_a_page_refused(self):
        kvc = torch.zeros(9, 4, 1, 140)
        with self.assertRaises(ValueError):
            self._record("QSARawKeyCache", kvc, torch.tensor([[0, 0]], dtype=torch.int32), torch.tensor([7]),
                         {"block_size": 4})

    def test_compressed_cache_is_not_a_ring(self):
        kvc = torch.zeros(4, 208, 1, 128)
        e = self._record("QSACompressedKeyCache", kvc, torch.tensor([[1, 2, 0]], dtype=torch.int32),
                         torch.tensor([1028]), {"block_size": 832})
        self.assertNotIn("circular", e)
        self.assertEqual((e["entries_per_block"], e["tokens_per_entry"]), (208, 4))
        self.assertEqual(e["kv_window"][0]["block_ids"].tolist(), [1, 2])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ReplayLayoutTest(unittest.TestCase):
    def setUp(self):
        try:
            self.CV = _load("cases_vllm")
        except Exception as exc:  # pragma: no cover - cases_vllm needs its own imports
            self.skipTest(f"cases_vllm not importable here: {exc}")

    WINS = [[{"seq_len": 1025, "first_block": 0}, {"seq_len": 6, "first_block": 1}],
            [{"seq_len": 1026, "first_block": 0}, {"seq_len": 7, "first_block": 1}]]

    def test_plan_run_circular(self):
        self.assertEqual(self.CV.plan_run(self.WINS, 4, circular=True), (4, 3, [(0, 0, 1), (0, 0, 2)], 1))
        self.assertEqual(self.CV.plan_run(self.WINS, 4, circular=False), self.CV.plan_run(self.WINS, 4))
        self.assertEqual(self.CV.plan_run(self.WINS, 4, None), self.CV.plan_run(self.WINS, 4))
        with self.assertRaises(TypeError):
            self.CV.plan_run(self.WINS, 4, None, True)          # circular is keyword-only
        with self.assertRaises(ValueError):
            self.CV.plan_run(self.WINS, 4, 2, circular=True)    # ring + verify span

    def test_token_slots_circular(self):
        rows = [(0, 0, 1), (0, 0, 2)]
        self.assertEqual(self.CV.token_slots(rows, [1025, 6], 4, circular=True), [4, 9])
        self.assertEqual(self.CV.token_slots(rows, [1028, 8], 4, True, circular=True), [7, 11])
        self.assertEqual(self.CV.token_slots(rows, [1025, 6], 4, False, circular=True), [-1, -1])
        with self.assertRaises(TypeError):
            self.CV.token_slots(rows, [1025, 6], 4, True, 1, True)
        with self.assertRaises(ValueError):
            self.CV.token_slots(rows, [1025, 6], 4, q=2, circular=True)

    def test_q1_unchanged(self):
        n_blocks, scratch, rows, n_logical = self.CV.plan_run(self.WINS, 4)
        a = self.CV.token_slots(rows, [1026, 7], 4)
        self.assertEqual(a, self.CV.token_slots(rows, [1026, 7], 4, True, 1, circular=False))
        self.assertEqual(a, self.CV.token_slots(rows, [1026, 7], 4, q=1))
        self.assertEqual(rows, [(0, 256, 1), (1, 1, 258)])
        self.assertEqual(a, [(1 + 256) * 4 + 1025 % 4, 258 * 4 + 6 % 4])

    class _Env:
        device = "cpu"

        def __init__(self, CV, caches):
            self.caches = caches
            self._tables = types.MethodType(CV.LayerEnv._tables, self)
            self._multi = types.MethodType(CV.LayerEnv._multi, self)
            self.fresh_multi_kv = types.MethodType(CV.LayerEnv.fresh_multi_kv, self)
            self.run_kv = types.MethodType(CV.LayerEnv.run_kv, self)
            self.allocs = []

        def _alloc(self, c, n_blocks):
            b = torch.zeros((n_blocks, 4, 1, 2))
            self.allocs.append((c.name, n_blocks))
            return b, b

        def cache_records(self, extra):
            self.q = extra["_q"]
            return {k: v for k, v in extra.items() if k != "_q"}

        def _spec_of(self, recs):
            return self.q

    @staticmethod
    def _ring():
        return SimpleNamespace(name="raw", circular=True, block_size=4, uses_slot_mapping=True, geom={})

    def test_fresh_multi_kv_ring_one_page(self):
        env = self._Env(self.CV, [self._ring()])
        recs = {"raw": {"kv_window": [{"pages": torch.ones(1, 4, 1, 2)}, {"pages": torch.ones(1, 4, 1, 2) * 2}]}}
        kv = env.fresh_multi_kv([3, 3], 64, recs)
        self.assertEqual(env.allocs, [("raw", 4)])
        self.assertEqual(kv.slots["raw"].tolist(), [6, 10])
        self.assertEqual(kv.tables["raw"][:, 0].tolist(), [1, 2])
        self.assertEqual(float(kv.bufs["raw"][1][2].max()), 2.0)

    def test_ring_with_verify_refused(self):
        env = self._Env(self.CV, [self._ring()])
        recs = {"raw": {"kv_window": [{"pages": torch.ones(1, 4, 1, 2)}]}}
        with self.assertRaises(ValueError):
            env.fresh_multi_kv([3], 64, recs, q=2, accepted=[1])
        step = {"raw": {"kv_window": [{"seq_len": 5, "first_block": 0, "pages": torch.ones(1, 4, 1, 2)}]},
                "_q": (2, [1])}
        with self.assertRaises(ValueError):
            env.run_kv([step])
        self.assertEqual(env.allocs, [])

    def test_run_kv_ring(self):
        env = self._Env(self.CV, [self._ring()])
        steps = [{"raw": {"kv_window": [{"seq_len": L, "first_block": 0, "pages": torch.ones(1, 4, 1, 2)}]},
                  "_q": (1, None)} for L in (1025, 1026)]
        kvs = env.run_kv(steps)
        self.assertEqual(env.allocs, [("raw", 3)])
        self.assertEqual([kv.slots["raw"].tolist() for kv in kvs], [[4], [5]])
        two = {"raw": {"kv_window": [{"seq_len": 9, "first_block": 0, "pages": torch.ones(2, 4, 1, 2)}]},
               "_q": (1, None)}
        with self.assertRaises(ValueError):
            env.run_kv([two])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class StaticSlotTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(f"_qsa_vf_{abs(hash(_SCRIPTS))}",
                                                      os.path.join(_SCRIPTS, "verify_freeze.py"))
        self.VF = importlib.util.module_from_spec(spec)
        saved = list(sys.path)
        try:
            sys.path.insert(0, _SCRIPTS)
            spec.loader.exec_module(self.VF)
        finally:
            sys.path[:] = saved

    LAY = {"block_axis": 0, "entry_axis": 1, "bound_stride": ()}

    def _cmp(self, seq_len, slot):
        return {"key": "cmp", "block_size": 832, "tokens_per_entry": 4, "entries_per_block": 208,
                "bound_layout": self.LAY, "slot_mapping": torch.tensor([slot]),
                "kv_window": [{"seq_len": seq_len, "first_block": 0, "block_ids": torch.tensor([5, 6]),
                               "pages": torch.zeros(2, 208, 1, 128)}]}

    def _ring(self, seq_len, slot):
        return {"key": "raw", "block_size": 4, "tokens_per_entry": 1, "entries_per_block": 4, "circular": True,
                "bound_layout": self.LAY, "slot_mapping": torch.tensor([slot]),
                "kv_window": [{"seq_len": seq_len, "first_block": 0, "block_ids": torch.tensor([7]),
                               "pages": torch.zeros(1, 4, 1, 140)}]}

    def test_compressed_slots(self):
        P = self.VF._kv_entry_problems
        self.assertEqual(P([self._cmp(1026, -1)], True), [])                 # not the 4th token: no entry
        self.assertEqual(len(P([self._cmp(1026, 1296)], True)), 1)
        self.assertEqual(P([self._cmp(1028, 6 * 208 + 1027 % 832 // 4)], True), [])
        self.assertEqual(len(P([self._cmp(1028, -1)], True)), 1)             # the 4th token must write
        self.assertEqual(len(P([self._cmp(1028, 5 * 208 + 1027 % 832 // 4)], True)), 1)

    def test_ring_slots(self):
        P = self.VF._kv_entry_problems
        self.assertEqual(P([self._ring(1025, 28)], True), [])
        self.assertEqual(P([self._ring(1027, 30)], True), [])
        self.assertEqual(len(P([self._ring(1025, 29)], True)), 1)
        bad = self._ring(1025, 28)
        bad["kv_window"][0]["block_ids"] = torch.tensor([0])
        self.assertTrue(any("page 0" in p for p in P([bad], True)))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class UnsupportedCombinationsTest(unittest.TestCase):
    def test_build_multi_verify_refuses_a_ring(self):
        SP = _load("stage_probe")
        env = SimpleNamespace(caches=[SimpleNamespace(name="raw", circular=True, block_size=4, geom={})])
        with self.assertRaises(ValueError):
            SP._build_multi_verify(None, None, env, None, 0, {}, 1, 2, 3, None, {"fresh": []})

    def test_prefix_engine_ring_with_state_blocks_refused(self):
        PL = _load("prefix_live")
        LC = _load("layer_capture")
        fake = {}
        for name in ("vllm", "vllm.v1"):
            if name not in sys.modules:
                pkg = types.ModuleType(name)
                pkg.__path__ = []
                fake[name] = pkg
        kv = types.ModuleType("vllm.v1.kv_cache_interface")
        kv.KVCacheTensor = kv.compute_layout_strides = kv.create_kv_cache_views = None
        fake["vllm.v1.kv_cache_interface"] = kv
        eng = object.__new__(PL.Engine)
        eng.lc = LC
        eng.free = lambda: None
        eng.caches = [SimpleNamespace(name="raw", module=_module("QSARawKeyCache", 140), bs=4, spec=None)]
        with mock.patch.dict(sys.modules, fake):
            with self.assertRaises(PL.PrefixError):
                eng.alloc(2, 64, state_blocks=2)


if __name__ == "__main__":
    unittest.main()
