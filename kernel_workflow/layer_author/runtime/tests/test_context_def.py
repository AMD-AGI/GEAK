"""MKCTX1: ONE definition of a step's context, at the exact boundary.

The context of a step = the largest number of tokens any request of the step holds in its KV once this step's tokens
are written (its post-step ``seq_len``: tokens cached before the step + 1 for a decode step, + Q for a target_verify
step). ``support.json`` ``max_context`` N = the largest such value a judged kernel step reached. A server started with
``--max-model-len M`` (vLLM) / ``--context-length M`` (SGLang, no speculative decoding) never computes a step whose
seq_len is M (the last token is sampled, never forwarded): its decode / verify steps reach at most M - 1
($P/ctx1/facts/FW_OFFBYONE.md). So the deployment bound is M - 1, the harness and the server both run with
M = N + 1, and: the largest legal step (context N) runs the kernel, one token more (N + 1) never does -- eager by the
step's own context, in graphs by the server flag (M = N + 1 captures the kernel, M = N + 2 captures native).
An SGLang verify step (EAGLE / MTP) runs past M (prefix + Q; the overlap scheduler's wasted verify): its bound is the
request row width of req_to_token, which no write ever reaches.
"""

import importlib.util
import io
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
FV = HERE.parents[2] / "knowledge" / "framework_views"

from mk_runtime import claims as C  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SG = _load(FV / "sglang_v0_5_23" / "step_view.py", "_t_ctx_sg_step_view")
VL = _load(FV / "vllm_v0_32" / "step_view.py", "_t_ctx_vl_step_view")
N = 8192
CLAIMS = {"schema": C.SCHEMA, "layers": [1], "max_context": N, "layer_prefix": "model.layers.",
          "num_hidden_layers": 4, "identity": {"ints": ["layer_id"], "paths": ["prefix"]}}


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class CpuT:
    """A CPU int tensor stand-in (shape / max / device): what the SGLang reader may read without a sync."""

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


def vmd(max_seq_len, max_query_len=1):
    return {"model.layers.1.attn": NS(max_seq_len=max_seq_len, max_query_len=max_query_len)}


def sg_decode(seq_lens, width=N + 2):
    return NS(forward_mode=Mode("DECODE"), seq_lens_cpu=CpuT(seq_lens), out_cache_loc=CpuT([0] * len(seq_lens)),
              spec_info=None, req_to_token_pool=NS(req_to_token=CpuT([0], width)))


def sg_verify(prefixes, Q, width, ragged=False):
    si = NS(draft_token_num=Q, ragged_verify_layout=ragged)
    return NS(forward_mode=Mode("TARGET_VERIFY"), seq_lens_cpu=CpuT(prefixes),
              out_cache_loc=CpuT([0] * (len(prefixes) * Q)), spec_info=si,
              req_to_token_pool=NS(req_to_token=CpuT([0], width)))


class VllmReader(unittest.TestCase):
    """vLLM attention metadata ``max_seq_len`` is the post-step length (any batch, uniform or not); the bound of a
    target layer is ``max_model_len - 1`` (decode / verify steps reach at most M - 1)."""

    def test_decode_ctx_is_post_step_seq_len(self):
        self.assertEqual(VL.context_of(vmd(N, 1), N)["ctx"], N)

    def test_verify_ctx_is_post_step_seq_len(self):           # T07V-like Q 6: prefix N-6 + 6 tokens
        self.assertEqual(VL.context_of(vmd(N, 6), N)["ctx"], N)

    def test_mixed_q_needs_no_uniformity(self):
        self.assertEqual(VL.context_of(vmd(N - 3, 6), N)["ctx"], N - 3)

    def test_bound_is_the_server_maximum_minus_one(self):
        self.assertEqual(VL.context_of(vmd(5, 1), N + 1)["ctx_bound"], N)
        self.assertIsNone(VL.context_of(vmd(5, 1), None)["ctx_bound"])

    def test_problem_when_unreadable(self):
        self.assertIsNotNone(VL.context_of({}, N)["problem"])
        self.assertIsNotNone(VL.context_of(vmd(None), N)["problem"])


class SglangReader(unittest.TestCase):
    """SGLang ``seq_lens_cpu``: a DECODE batch's include the new token (post-step); a TARGET_VERIFY batch's are the
    prefix (the step adds Q). Bound: ``context_len - 1`` for a decode batch (no speculative decoding: decode reaches
    at most M - 1); a verify step can run past ``context_len`` (EAGLE reach, overlap lag), so its bound is the request
    row width of ``req_to_token`` -- the framework never writes a position at or beyond it."""

    def test_decode(self):
        cv = SG.context_of(sg_decode([N, 17]), N + 1)
        self.assertEqual((cv["ctx"], cv["ctx_bound"], cv["problem"]), (N, N, None))

    def test_verify_adds_q(self):
        cv = SG.context_of(sg_verify([N - 6, 100], 6, N + 10), N)
        self.assertEqual((cv["ctx"], cv["problem"]), (N, None))

    def test_verify_bound_is_the_row_width(self):
        self.assertEqual(SG.context_of(sg_verify([10], 6, N + 10), N)["ctx_bound"], N + 10)

    def test_verify_ragged_is_conservative(self):
        # 2 requests, 7 verify tokens, ragged: one of them may have 6 -> the largest is bounded by T - R + 1
        fb = sg_verify([N - 6, N - 6], 3, N + 10, ragged=True)
        fb.out_cache_loc = CpuT([0] * 7)
        self.assertGreaterEqual(SG.context_of(fb, N)["ctx"], N)

    def test_verify_without_row_width_has_no_bound(self):
        fb = sg_verify([10], 6, N + 10)
        fb.req_to_token_pool = None
        self.assertIsNone(SG.context_of(fb, N)["ctx_bound"])


class ExactBoundary(unittest.TestCase):
    """The reader + the claims at N and N + 1, eager and under capture (server flag M = N + 1 vs N + 2)."""

    def _cp(self, cv, capture):
        return C.context_problem(CLAIMS, cv, under_capture=capture)

    def test_vllm_eager(self):
        self.assertIsNone(self._cp(VL.context_of(vmd(N), N + 1), False))
        self.assertIn("> max_context", self._cp(VL.context_of(vmd(N + 1), N + 2), False))

    def test_vllm_verify_eager(self):
        self.assertIsNone(self._cp(VL.context_of(vmd(N, 6), N + 1), False))
        self.assertIsNotNone(self._cp(VL.context_of(vmd(N + 1, 6), N + 2), False))

    def test_vllm_capture(self):                                # the server flag decides the graph
        self.assertIsNone(self._cp(VL.context_of(vmd(N + 1, 1), N + 1), True))      # --max-model-len N+1: kernel
        why = self._cp(VL.context_of(vmd(N + 2, 1), N + 2), True)                   # --max-model-len N+2: native
        self.assertIn("graph capture", why)
        self.assertIn(f"<= {N + 1} ", why + " ")

    def test_sglang_decode(self):
        self.assertIsNone(self._cp(SG.context_of(sg_decode([N]), N + 1), False))
        self.assertIsNotNone(self._cp(SG.context_of(sg_decode([N + 1], N + 3), N + 2), False))
        self.assertIsNone(self._cp(SG.context_of(sg_decode([1]), N + 1), True))       # --context-length N+1
        self.assertIsNotNone(self._cp(SG.context_of(sg_decode([1], N + 3), N + 2), True))

    def test_sglang_verify(self):
        self.assertIsNone(self._cp(SG.context_of(sg_verify([N - 6], 6, N + 10), N), False))
        self.assertIsNotNone(self._cp(SG.context_of(sg_verify([N - 5], 6, N + 10), N), False))
        # capture of a verify graph: the row width (M + spec headroom) must be <= N
        self.assertIsNotNone(self._cp(SG.context_of(sg_verify([1], 6, N + 10), N), True))
        self.assertIsNone(self._cp(SG.context_of(sg_verify([1], 6, N), N - 10), True))

    def test_loud_line_names_the_flag(self):
        err = io.StringIO()
        owner = NS()
        C._LOUD.clear()
        try:
            C._loud(owner, self._cp(VL.context_of(vmd(1), N + 2), True), err)
        except C.ClaimRefusal:
            pass
        self.assertIn(f"maximum model length <= {N + 1} ", err.getvalue() + " ")
        self.assertIn("max_context 8192", err.getvalue())


if __name__ == "__main__":
    unittest.main()
