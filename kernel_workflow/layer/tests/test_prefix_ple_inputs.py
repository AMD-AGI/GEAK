"""CPU tests: the Qwen4Exp PLE inputs of the prefix engine (``prefix_live.Engine.run``).

vLLM's Qwen3.8 (``vllm.models.qwen4_exp``) has per-layer-embedding (PLE) layers that need two extra model inputs,
``query_start_loc`` and ``ngram_context`` (per request the ``ngram_size - 1`` tokens before this call, left-padded
with ``eos_token_id``), which the worker's model state prepares; without its metadata the PLE short conv returns
silently, so the engine also counts its dispatches per call. The engine here is a bare ``Engine`` (no vehicle, no
caches) with a stub model and a stub ``metadata``.

``MK_PLE_SCRIPTS`` selects the scripts dir under test (default: this tree).
"""

import importlib.util
import os
import sys
import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_TREE = os.path.join(os.path.dirname(_HERE), "scripts")
_SCRIPTS = os.path.abspath(os.environ.get("MK_PLE_SCRIPTS") or _TREE)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

EOS = 248044
QWEN4_MODEL = "vllm.models.qwen4_exp.amd.model"


def _load(name):
    key = f"_ple_{name}_{abs(hash(_SCRIPTS))}"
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


def _fake_vllm():
    """sys.modules entries for the two context managers ``Engine.run`` imports (no vLLM import on CPU)."""
    cfg = types.ModuleType("vllm.config")
    cfg.set_current_vllm_config = lambda *_a, **_k: nullcontext()
    fwd = types.ModuleType("vllm.forward_context")
    fwd.set_forward_context = lambda *_a, **_k: nullcontext()
    mods = {"vllm.config": cfg, "vllm.forward_context": fwd}
    if "vllm" not in sys.modules:
        pkg = types.ModuleType("vllm")
        pkg.__path__ = []
        mods["vllm"] = pkg
    return mods


class _PLELayer:
    def __init__(self):
        self.dispatched = 0

    def _short_conv_dilated_dispatch(self):
        self.dispatched += 1


def _model(module, ple, skip=0):
    """A stub truncated model of class module ``module``: records its calls, dispatches every PLE layer's short conv
    but the last ``skip``."""
    def call(self, input_ids, positions, **kwargs):
        self.calls.append((input_ids, positions, kwargs))
        for m in ple[:len(ple) - skip]:
            m._short_conv_dilated_dispatch()

    cls = type("Qwen4ExpForCausalLM", (), {"__module__": module, "__call__": call})
    m = cls()
    m.calls = []
    return m


def _engine(PL, *, module=QWEN4_MODEL, ple_layer_ids=(1,), n_ple=1, skip=0, rows=1):
    eng = object.__new__(PL.Engine)
    eng.device = "cpu"
    cfg = SimpleNamespace(ngram_size=3, eos_token_id=EOS, ple_layer_ids=list(ple_layer_ids))
    ple = [_PLELayer() for _ in range(n_ple)]
    eng.veh = SimpleNamespace(vcfg=SimpleNamespace(model_config=SimpleNamespace(hf_text_config=cfg)),
                              model=_model(module, ple, skip))
    eng._ple_calls = 0
    eng.ple_hits = dict.fromkeys(getattr(PL, "PLE_HIT_KINDS", ("prefill_first", "prefill_cont", "decode")), 0)
    for m in ple:
        m._short_conv_dilated_dispatch = eng._counted(m._short_conv_dilated_dispatch)
    eng._ple = ple if ple_layer_ids else []
    eng.caches = [SimpleNamespace(name="c", bt=torch.arange(1, rows + 1, dtype=torch.int32).view(rows, 1))]

    def metadata(starts, q, accepted=None):
        qsl = torch.tensor([0] + [int(sum(q[:i + 1])) for i in range(len(q))], dtype=torch.int32)
        pos = torch.cat([torch.arange(int(s), int(s) + x) for s, x in zip(starts, q)])
        eng.md_calls.append((list(starts), list(q), accepted, qsl))
        return {}, {}, pos, qsl

    eng.md_calls = []
    eng.metadata = metadata
    return eng


def _ids(rows, n, base=1000):
    return torch.stack([torch.arange(base + 100 * r, base + 100 * r + n, dtype=torch.int64) for r in range(rows)])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class NgramContextTest(unittest.TestCase):
    def setUp(self):
        self.PL = _load("prefix_live")
        self._mods = mock.patch.dict(sys.modules, _fake_vllm())
        self._mods.start()
        self.addCleanup(self._mods.stop)

    def _ctx(self, eng, i=-1):
        return eng.veh.model.calls[i][2]["ngram_context"].tolist()

    def test_first_chunk_left_padded_with_eos(self):
        eng = _engine(self.PL)
        ids = _ids(1, 10)
        eng.run([ids[0, 0:4]], [0], sequences=ids)
        kw = eng.veh.model.calls[0][2]
        self.assertEqual(sorted(kw), ["ngram_context", "query_start_loc"])
        self.assertEqual(self._ctx(eng), [[EOS, EOS]])
        self.assertEqual(kw["ngram_context"].dtype, torch.int32)
        self.assertIs(kw["query_start_loc"], eng.md_calls[0][3])       # metadata()'s query_start_loc
        eng.run([ids[0, 1:4]], [1], sequences=ids)                      # one token of history
        self.assertEqual(self._ctx(eng), [[EOS, 1000]])

    def test_continuation_reads_the_history(self):
        eng = _engine(self.PL)
        ids = _ids(1, 10)
        eng.run([ids[0, 5:8]], [5], sequences=ids)
        self.assertEqual(self._ctx(eng), [[1003, 1004]])

    def test_each_sequence_its_own_history(self):
        eng = _engine(self.PL, rows=2)
        ids = _ids(2, 10)
        eng.run([ids[0, 6:8], ids[1, 6:8]], [6, 6], sequences=ids)
        self.assertEqual(self._ctx(eng), [[1004, 1005], [1104, 1105]])
        eng.run([ids[0, 0:2], ids[1, 0:2]], [0, 0], sequences=ids)
        self.assertEqual(self._ctx(eng), [[EOS, EOS], [EOS, EOS]])

    def test_prefill_each_rows_aligned(self):
        # R > 1: one sequence per call, ``sequences`` = that sequence's row (not row 0 of the batch)
        eng = _engine(self.PL, rows=2)
        ids = _ids(2, 12)
        self.PL._prefill_each(eng, ids, 8, 4)
        got = [(c[1].tolist(), self._ctx(eng, i)) for i, c in enumerate(eng.veh.model.calls)]
        self.assertEqual(got, [([0, 1, 2, 3], [[EOS, EOS]]), ([4, 5, 6, 7], [[1002, 1003]]),
                               ([0, 1, 2, 3], [[EOS, EOS]]), ([4, 5, 6, 7], [[1102, 1103]])])
        self.assertEqual([c[0].tolist() for c in eng.veh.model.calls][3], [1104, 1105, 1106, 1107])
        # R == 1: the same chunks as before
        eng = _engine(self.PL)
        self.PL._prefill_each(eng, ids[1:2], 8, 4)
        self.assertEqual([self._ctx(eng, i) for i in range(2)], [[[EOS, EOS]], [[1102, 1103]]])

    def test_decode_and_verify_read_the_history(self):
        eng = _engine(self.PL, rows=2)
        ids = _ids(2, 20)
        eng.run([ids[0, 9:10], ids[1, 9:10]], [9, 9], sequences=ids)
        self.assertEqual(self._ctx(eng), [[1007, 1008], [1107, 1108]])
        q0 = ids[0, 10:13].clone()
        q0[2] = 7                                                      # a rejected draft (not in the history)
        eng.run([q0, ids[1, 12:15]], [10, 12], accepted=[1, 2], sequences=ids)
        self.assertEqual(self._ctx(eng), [[1008, 1009], [1110, 1111]])
        self.assertEqual(eng.md_calls[-1][2], [1, 2])

    def test_missing_sequences_refused(self):
        eng = _engine(self.PL, rows=2)
        ids = _ids(2, 10)
        with self.assertRaises(self.PL.PrefixError):
            eng.run([ids[0, 0:4]], [0])
        with self.assertRaises(self.PL.PrefixError):
            eng.run([ids[0, 0:4], ids[1, 0:4]], [0, 0], sequences=ids[0:1])
        self.assertEqual(eng.veh.model.calls, [])

    def test_other_models_get_no_extra_inputs(self):
        ids = _ids(1, 10)
        for kw in (dict(module="vllm.model_executor.models.qwen3_next"), dict(ple_layer_ids=())):
            eng = _engine(self.PL, **kw)
            eng.run([ids[0, 0:4]], [0])                                 # no sequences needed
            eng.run([ids[0, 4:6]], [4], sequences=ids)
            self.assertEqual([c[2] for c in eng.veh.model.calls], [{}, {}])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class PLECountTest(unittest.TestCase):
    def setUp(self):
        self.PL = _load("prefix_live")
        self._mods = mock.patch.dict(sys.modules, _fake_vllm())
        self._mods.start()
        self.addCleanup(self._mods.stop)

    def test_kinds_counted(self):
        self.assertIn("verify", self.PL.PLE_HIT_KINDS)
        eng = _engine(self.PL, n_ple=2)
        ids = _ids(1, 20)
        eng.run([ids[0, 0:4]], [0], sequences=ids)
        eng.run([ids[0, 4:8]], [4], sequences=ids)
        eng.run([ids[0, 8:12]], [8], sequences=ids)
        eng.run([ids[0, 12:13]], [12], sequences=ids)
        eng.run([ids[0, 13:16]], [13], accepted=[1], sequences=ids)
        self.assertEqual(eng.ple_hits, {"prefill_first": 2, "prefill_cont": 4, "decode": 2, "verify": 2})

    def test_count_not_equal_to_ple_layers_refused(self):
        eng = _engine(self.PL, n_ple=2, skip=1)
        ids = _ids(1, 10)
        with self.assertRaises(self.PL.PrefixError) as cm:
            eng.run([ids[0, 0:4]], [0], sequences=ids)
        self.assertIn("ran 1 times for 2 PLE layers", str(cm.exception))

    def test_close_unwraps(self):
        eng = _engine(self.PL, n_ple=1)
        m = eng._ple[0]
        eng.free = lambda: None
        eng._iset, eng._stop = {}, None
        eng.close()
        self.assertEqual(eng._ple, [])
        m._short_conv_dilated_dispatch()
        self.assertEqual((m.dispatched, eng._ple_calls), (1, 0))


if __name__ == "__main__":
    unittest.main()
