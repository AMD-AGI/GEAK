"""MKCA4: the reference context reader of SGLang ca4bedfffa (``knowledge/framework_views/sglang_ca4bedfffa/step_view.py``)
under the ONE definition of MKCTX1 (a step's context = its largest post-step seq_len; $P/CTX1_REPORT.md section 1).

ca4 differs from 0.5.23 s26 where the bound comes from: its ``ForwardBatch`` has no ``req_to_token_pool`` (the pools
live on the attention backend of the published ``ForwardContext``: ``forward_context.get_req_to_token_pool()``), so
the s26 reader would find no row width on ca4 and every verify graph would capture native. And with speculative
decoding on, a request's prefix can pass ``context_len`` (verify reach, overlap lag: up to M + 2Q - 5 on ca4), so
only a batch that says it runs WITHOUT speculative decoding may use ``context_len - 1`` as its decode bound; every
other decode batch and every verify batch is bounded by the request row width of ``req_to_token``, which no write
ever reaches. No reachable pool: no bound (a capture then refuses).
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
FV = HERE.parents[2] / "knowledge" / "framework_views"

from mk_runtime import claims as C  # noqa: E402

N = 8192
H = 75                        # T07's spec headroom (page 64, EAGLE Q 6): row width = M + 75
M = N - H                     # CTX1_RUNBOOK: --context-length 8117 for T07V / T07M
CLAIMS = {"schema": C.SCHEMA, "layers": [2], "max_context": N, "layer_prefix": "model.layers.",
          "num_hidden_layers": 78, "identity": {"ints": ["layer_id"], "paths": ["prefix"]}}
FC_MOD = "sglang.srt.model_executor.forward_context"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class CpuT:
    def __init__(self, vals, width=None):
        self.vals = list(vals)
        self.shape = (len(self.vals),) if width is None else (len(self.vals), width)
        self.device = "cpu"

    def max(self):
        return max(self.vals)


class Mode:
    def __init__(self, name):
        self.name = name

    def is_decode(self):
        return self.name == "DECODE"

    def is_target_verify(self):
        return self.name == "TARGET_VERIFY"


class Algo:
    def __init__(self, name):
        self.name = name

    def is_none(self):
        return self.name == "NONE"


class _FakeForwardContext:
    """sys.modules stand-in for ca4's forward_context: get_req_to_token_pool() of the published context (or the
    assertion ca4 raises when none is published)."""

    def __init__(self, width):
        self.width = width
        self.saved = {}

    def __enter__(self):
        mods = {}
        for name in ("sglang", "sglang.srt", "sglang.srt.model_executor"):
            mods[name] = types.ModuleType(name)
            mods[name].__path__ = []
        fc = types.ModuleType(FC_MOD)
        w = self.width

        def get_req_to_token_pool():
            assert w is not None, "no forward context active"
            return NS(req_to_token=CpuT([0], w))
        fc.get_req_to_token_pool = get_req_to_token_pool
        mods[FC_MOD] = fc
        for k, v in mods.items():
            self.saved[k] = sys.modules.get(k)
            sys.modules[k] = v
        return self

    def __exit__(self, *a):
        for k, v in self.saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def decode(seq_lens, algo="EAGLE"):
    return NS(forward_mode=Mode("DECODE"), seq_lens_cpu=CpuT(seq_lens), out_cache_loc=CpuT([0] * len(seq_lens)),
              spec_info=None, spec_algorithm=None if algo is None else Algo(algo))


def verify(prefixes, Q, ragged=False):
    return NS(forward_mode=Mode("TARGET_VERIFY"), seq_lens_cpu=CpuT(prefixes),
              out_cache_loc=CpuT([0] * (len(prefixes) * Q)), spec_algorithm=Algo("EAGLE"),
              spec_info=NS(draft_token_num=Q, num_tokens_per_req=Q, ragged_verify_layout=ragged))


class Ca4Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = _load(FV / "sglang_ca4bedfffa" / "step_view.py", "_t_ctx_ca4_step_view")

    def cv(self, fb, width=M + H, context_len=M):
        with _FakeForwardContext(width):
            return self.R.context_of(fb, context_len)

    def test_decode_without_spec_bound_is_context_len_minus_one(self):
        cv = self.cv(decode([M - 3, 17], algo="NONE"))
        self.assertEqual((cv["ctx"], cv["ctx_bound"], cv["problem"]), (M - 3, M - 1, None))

    def test_decode_with_spec_bound_is_the_row_width(self):
        # a prefix may pass context_len under EAGLE (verify reach / overlap lag): context_len - 1 is not a bound
        cv = self.cv(decode([M + 5], algo="EAGLE"))
        self.assertEqual((cv["ctx"], cv["ctx_bound"], cv["problem"]), (M + 5, M + H, None))

    def test_decode_unknown_spec_is_not_assumed_off(self):
        self.assertEqual(self.cv(decode([10], algo=None))["ctx_bound"], M + H)

    def test_verify_adds_q_and_bound_is_the_row_width(self):
        cv = self.cv(verify([N - 6, 100], 6))
        self.assertEqual((cv["ctx"], cv["ctx_bound"], cv["problem"]), (N, M + H, None))

    def test_ragged_verify_is_conservative(self):
        fb = verify([N - 6, N - 6], 3, ragged=True)
        fb.out_cache_loc = CpuT([0] * 7)
        self.assertGreaterEqual(self.cv(fb)["ctx"], N)

    def test_no_forward_context_no_bound(self):
        self.assertIsNone(self.cv(verify([10], 6), width=None)["ctx_bound"])
        self.assertIsNone(self.cv(decode([10], algo="EAGLE"), width=None)["ctx_bound"])

    def test_batch_pool_attribute_is_not_the_source(self):
        # ca4's ForwardBatch has no req_to_token_pool; a batch attribute must not stand in for the live pool
        fb = verify([10], 6)
        fb.req_to_token_pool = NS(req_to_token=CpuT([0], 4))
        self.assertEqual(self.cv(fb)["ctx_bound"], M + H)

    def test_not_decode_or_verify_is_a_problem(self):
        fb = decode([10])
        fb.forward_mode = Mode("EXTEND")
        self.assertIsNotNone(self.cv(fb)["problem"])

    def test_no_cpu_seq_lens_is_a_problem(self):
        fb = verify([10], 6)
        fb.seq_lens_cpu = None
        cv = self.cv(fb)
        self.assertIsNone(cv["ctx"])
        self.assertIsNotNone(cv["problem"])

    def test_view_of_matches_the_s26_reader(self):
        # the step view of ca4 reads the same names (SpecInputType, tree_topk / topk, spec_steps, draft_token_num,
        # num_tokens_per_req, ragged_verify_layout): checked in the installed source, so the same functions
        import ast
        s26 = FV / "sglang_v0_5_23" / "step_view.py"
        ca4 = FV / "sglang_ca4bedfffa" / "step_view.py"
        fa = {n.name: ast.dump(n) for n in ast.parse(s26.read_text()).body if isinstance(n, ast.FunctionDef)}
        fb = {n.name: ast.dump(n) for n in ast.parse(ca4.read_text()).body if isinstance(n, ast.FunctionDef)}
        for f in ("view_of", "_chain_problem", "_spec_type", "_view", "_rows", "_int", "_call", "_mode_name"):
            self.assertEqual(fa[f], fb[f], f)


class Ca4ExactBoundary(unittest.TestCase):
    """T07's deployment (EAGLE Q 6, page 64): --context-length N - 75 gives row width N: the largest legal verify
    (context N) runs the kernel, N + 1 never; a verify / decode graph is captured with the kernel at width N and
    native at width N + 1 (--context-length N - 74)."""

    @classmethod
    def setUpClass(cls):
        cls.R = _load(FV / "sglang_ca4bedfffa" / "step_view.py", "_t_ctx_ca4_step_view_b")

    def cp(self, fb, capture, width=M + H, context_len=M):
        with _FakeForwardContext(width):
            return C.context_problem(CLAIMS, self.R.context_of(fb, context_len), under_capture=capture)

    def test_verify_eager(self):
        self.assertIsNone(self.cp(verify([N - 6], 6), False))
        self.assertIn("> max_context", self.cp(verify([N - 5], 6), False))

    def test_verify_capture(self):
        self.assertIsNone(self.cp(verify([1], 6), True))
        self.assertIn("graph capture", self.cp(verify([1], 6), True, width=N + 1, context_len=M + 1))

    def test_decode_capture_under_spec_uses_the_row_width(self):
        self.assertIsNone(self.cp(decode([1]), True))
        self.assertIsNotNone(self.cp(decode([1]), True, width=N + 1, context_len=M + 1))

    def test_decode_capture_without_spec(self):
        self.assertIsNone(self.cp(decode([1], algo="NONE"), True, width=N + 5, context_len=N + 1))
        self.assertIsNotNone(self.cp(decode([1], algo="NONE"), True, width=N + 6, context_len=N + 2))

    def test_capture_without_pool_refuses(self):
        self.assertIsNotNone(self.cp(verify([1], 6), True, width=None))


if __name__ == "__main__":
    unittest.main()
