"""CPU tests of mk_runtime.step (phase C delivery): the (phase, T, R, Q) of an SGLang ForwardBatch / vLLM attention
metadata and admit() by (phase, T, Q) triples. Stand-ins mirror SGLang 5d9c956f8e / ca4bedfffa ForwardMode,
EagleVerifyInput (topk, draft_token_num, num_tokens_per_req = -1 auto) and DFlashVerifyInput (ragged_verify_layout),
and vLLM 0.32 DeepseekSparseSWAMetadata (num_decodes / num_decode_tokens / num_prefills / max_decode_query_len)."""

import enum
import io
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mk_runtime import step as S  # noqa: E402

LA = Path(__file__).resolve().parents[2]
FV = LA / "knowledge" / "framework_views"


def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SG = _load(FV / "sglang_v0_5_23" / "step_view.py", "_t_sg_step_view")    # the version-labelled example readers
VL = _load(FV / "vllm_v0_32" / "step_view.py", "_t_vl_step_view")
OLD = _load(Path(__file__).resolve().parent / "fixtures" / "step_ac592ea6.py", "_t_step_old")   # pre-MKSLIM step.py


def sg_step(fb):
    return S.step_of(SG.view_of(fb))


def vl_step(md):
    return S.step_of(VL.view_of(md))

QS = (1, 3, 6, 7)


class ForwardMode(enum.IntEnum):
    EXTEND = enum.auto()
    DECODE = enum.auto()
    MIXED = enum.auto()
    IDLE = enum.auto()
    TARGET_VERIFY = enum.auto()
    DRAFT_EXTEND = enum.auto()

    def is_decode(self):
        return self == ForwardMode.DECODE

    def is_target_verify(self):
        return self == ForwardMode.TARGET_VERIFY


class T:
    """A tensor stand-in: only ``shape`` (step never reads values)."""

    def __init__(self, n):
        self.shape = (n,)

    def tolist(self):          # pragma: no cover -- reading values would be a host sync
        raise AssertionError("step read tensor values")


@dataclass
class EagleVerifyInput:
    draft_token_num: int
    topk: int = 1
    custom_mask: object = None
    num_tokens_per_req: int = -1

    def __post_init__(self):
        if self.num_tokens_per_req < 0:
            self.num_tokens_per_req = self.draft_token_num


@dataclass
class DFlashVerifyInput:
    draft_token_num: int
    topk: int = 1
    num_tokens_per_req: int = -1
    ragged_verify_layout: Optional[object] = None

    def __post_init__(self):
        if self.num_tokens_per_req == -1:
            self.num_tokens_per_req = int(self.draft_token_num)


@dataclass
class ForwardBatch:
    forward_mode: ForwardMode
    out_cache_loc: object
    seq_lens: object
    spec_info: object = None


@dataclass
class SWAMeta:
    num_decodes: int = 0
    num_prefills: int = 0
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0
    max_decode_query_len: int = 1
    slot_mapping: object = field(default=None)


def verify_batch(R, Q, spec=EagleVerifyInput, T_=None, **kw):
    return ForwardBatch(ForwardMode.TARGET_VERIFY, T(R * Q if T_ is None else T_), T(R), spec(draft_token_num=Q, **kw))


class SglangTest(unittest.TestCase):
    def test_decode(self):
        for R in (1, 4, 8):
            st = sg_step(ForwardBatch(ForwardMode.DECODE, T(R), T(R)))
            self.assertEqual(tuple(st), ("decode", R, R, 1))
            self.assertIsNone(st.problem)
            self.assertEqual((st.phase, st.T, st.R, st.Q), ("decode", R, R, 1))
        st = sg_step(ForwardBatch(ForwardMode.DECODE, T(8), T(4)))
        self.assertIn("8 token rows for 4 requests", st.problem)

    def test_verify_per_q(self):
        for Q in QS:
            for spec in (EagleVerifyInput, DFlashVerifyInput):
                for R in (1, 4):
                    with self.subTest(Q=Q, spec=spec.__name__, R=R):
                        st = sg_step(verify_batch(R, Q, spec))
                        self.assertEqual(tuple(st), ("target_verify", R * Q, R, Q))
                        self.assertIsNone(st.problem)
                        self.assertEqual(S.key(st), ("target_verify", R * Q, Q))
                        self.assertEqual(S.tag(st), f"_tv_q{Q}")

    def test_verify_refusals(self):
        cases = [(verify_batch(2, 3, topk=4), "tree verify"),
                 (verify_batch(2, 7, DFlashVerifyInput, ragged_verify_layout=object()), "ragged verify"),
                 (verify_batch(2, 3, T_=7), "T 7 != R 2 x Q 3"),
                 (verify_batch(2, 3, num_tokens_per_req=4), "num_tokens_per_req 4 != draft_token_num 3"),
                 (ForwardBatch(ForwardMode.TARGET_VERIFY, T(6), T(2)), "without spec_info"),
                 (ForwardBatch(ForwardMode.TARGET_VERIFY, T(6), T(2), EagleVerifyInput(draft_token_num=0)),
                  "no tokens per request")]
        for fb, needle in cases:
            with self.subTest(needle=needle):
                st = sg_step(fb)
                self.assertEqual(st.phase, "target_verify")
                self.assertIn(needle, st.problem)
                ok, why = S.admit([("target_verify", 6, 3), ("target_verify", 14, 7)], st)
                self.assertFalse(ok)
                self.assertIn(needle, why)

    def test_only_positive_chain_verify_is_admitted(self):
        """C_review confirmed[5]: SGLang NgramVerifyInput (no ``topk``, ``tree_topk`` -1, a corpus token tree under
        custom_mask) and any verify whose branching is unknown are NOT chain verify (5d9c956f8e / ca4bedfffa)."""
        class SpecInputType(enum.IntEnum):
            EAGLE_VERIFY = 3
            FROZEN_KV_MTP_VERIFY = 5
            DFLASH_VERIFY = 7
            NGRAM_VERIFY = 8
            UNO_VERIFY = 11

        class NgramVerifyInput:          # mirrors ngram_info.NgramVerifyInput: no topk attribute
            spec_input_type = SpecInputType.NGRAM_VERIFY
            custom_mask = object()

            def __init__(self, draft_token_num):
                self.draft_token_num = self.num_tokens_per_req = draft_token_num

            @property
            def tree_topk(self):
                return -1

        class Bare:                      # no type, no topk / tree_topk: branching unknown
            def __init__(self, draft_token_num):
                self.draft_token_num = self.num_tokens_per_req = draft_token_num

        class Uno(Bare):
            spec_input_type = SpecInputType.UNO_VERIFY

        @dataclass
        class Eagle(EagleVerifyInput):   # real EagleVerifyInput: spec_input_type + tree_topk property + spec_steps
            spec_steps: Optional[int] = None
            spec_input_type: object = SpecInputType.EAGLE_VERIFY

            @property
            def tree_topk(self):
                return self.topk

        cases = [(NgramVerifyInput(3), "not a chain verify (spec_input_type NGRAM_VERIFY"),
                 (Uno(3), "spec_input_type UNO_VERIFY"),
                 (Bare(3), "branching unknown"),
                 (Eagle(draft_token_num=3, topk=2, spec_steps=2), "tree verify (spec_info topk 2 > 1)"),
                 (Eagle(draft_token_num=3, topk=1, spec_steps=3), "spec_steps 3 + 1 != 3")]
        for si, needle in cases:
            with self.subTest(si=type(si).__name__, needle=needle):
                st = sg_step(ForwardBatch(ForwardMode.TARGET_VERIFY, T(12), T(4), si))
                self.assertEqual(tuple(st), ("target_verify", 12, 4, 3))
                self.assertIn(needle, st.problem)
                ok, why = S.admit([("target_verify", 12, 3)], st)
                self.assertFalse(ok)
                self.assertIn(needle, why)
        ng = NgramVerifyInput(3)
        ng.spec_input_type = None        # even untyped, tree_topk -1 is an irregular tree
        self.assertIn("tree_topk -1: irregular tree", sg_step(verify_batch(4, 3, lambda **kw: ng)).problem)
        for typ in (SpecInputType.EAGLE_VERIFY, SpecInputType.FROZEN_KV_MTP_VERIFY):
            with self.subTest(typ=typ.name):
                si = Eagle(draft_token_num=3, topk=1, spec_steps=2, spec_input_type=typ)
                self.assertEqual(S.admit([("target_verify", 12, 3)],
                                         sg_step(ForwardBatch(ForwardMode.TARGET_VERIFY, T(12), T(4), si))),
                                 (True, ""))
        dfl = DFlashVerifyInput(draft_token_num=7)
        dfl.spec_input_type = SpecInputType.DFLASH_VERIFY
        self.assertEqual(S.admit([("target_verify", 14, 7)],
                                 sg_step(ForwardBatch(ForwardMode.TARGET_VERIFY, T(14), T(2), dfl))), (True, ""))

    def test_draft_decode_steps_refused(self):
        """F_review confirmed[0]: SGLang EAGLE / frozen-KV MTP draft workers and their draft CUDA-graph runners run the
        draft model as DECODE with a draft spec_info (5d9c956f8e / ca4bedfffa); the target model's DECODE carries none."""
        class SpecInputType(enum.IntEnum):
            EAGLE_DRAFT = 1
            EAGLE_VERIFY = 3
            FROZEN_KV_MTP_DRAFT = 4
            DFLASH_DRAFT = 6
            NGRAM_VERIFY = 8
            UNO_STATE = 9
            UNO_DRAFT = 10
            PP_SPEC_RELAY = 12

        class Spec:
            def __init__(self, t):
                self.spec_input_type, self.topk, self.num_tokens_per_req = t, 1, 1

        class Untyped:
            pass
        for si in [Spec(t) for t in SpecInputType if not t.name.endswith("_VERIFY")] + [Untyped()]:
            with self.subTest(si=getattr(si, "spec_input_type", si).__class__.__name__,
                              t=getattr(getattr(si, "spec_input_type", None), "name", None)):
                fb = ForwardBatch(ForwardMode.DECODE, T(4), T(4), si)
                self.assertIn("draft decode step", S.draft_step(SG.view_of(fb)))
                st = sg_step(fb)
                self.assertEqual(tuple(st), ("decode", 4, 4, 1))
                self.assertIn("is not a verify input", st.problem)
                ok, why = S.admit([("decode", 4, 1)], st)
                self.assertFalse(ok)
                self.assertIn("draft decode step", why)
        for si in (None, Spec(SpecInputType.EAGLE_VERIFY), Spec(SpecInputType.NGRAM_VERIFY)):
            with self.subTest(target_decode=si):
                fb = ForwardBatch(ForwardMode.DECODE, T(4), T(4), si)
                self.assertIsNone(S.draft_step(SG.view_of(fb)))
                self.assertEqual(S.admit([("decode", 4, 1)], sg_step(fb)), (True, ""))
        # draft_step concerns DECODE only: a verify batch / other modes / vLLM metadata are never "draft steps"
        self.assertIsNone(S.draft_step(SG.view_of(ForwardBatch(ForwardMode.TARGET_VERIFY, T(6), T(2), Spec(SpecInputType.EAGLE_DRAFT)))))
        self.assertIsNone(S.draft_step(SG.view_of(ForwardBatch(ForwardMode.EXTEND, T(6), T(2), Spec(SpecInputType.EAGLE_DRAFT)))))
        self.assertIsNone(S.draft_step(VL.view_of(SWAMeta(num_decodes=1, num_decode_tokens=1))))

    def test_other_modes_are_their_own_phase(self):
        for m in (ForwardMode.EXTEND, ForwardMode.MIXED, ForwardMode.IDLE, ForwardMode.DRAFT_EXTEND):
            with self.subTest(mode=m.name):
                st = sg_step(ForwardBatch(m, T(4), T(4)))
                self.assertEqual(st.phase, m.name.lower())
                ok, why = S.admit([("decode", 4, 1)], st)
                self.assertFalse(ok)
                self.assertIn(f"phase {m.name.lower()}", why)


class VllmTest(unittest.TestCase):
    def test_decode_and_verify_per_q(self):
        for Q in QS:
            for R in (1, 4):
                with self.subTest(Q=Q, R=R):
                    md = SWAMeta(num_decodes=R, num_decode_tokens=R * Q, max_decode_query_len=Q)
                    st = vl_step(md)
                    self.assertEqual(tuple(st), ("decode" if Q == 1 else "target_verify", R * Q, R, Q))
                    self.assertIsNone(st.problem)
                    self.assertEqual(tuple(vl_step({"model.layers.0.swa": md, "x": object()})), tuple(st))

    def test_refusals(self):
        st = vl_step(SWAMeta(num_decodes=2, num_decode_tokens=7, max_decode_query_len=4))
        self.assertIn("ragged verify (7 decode tokens over 2 requests)", st.problem)
        st = vl_step(SWAMeta(num_decodes=2, num_decode_tokens=6, max_decode_query_len=4))
        self.assertIn("max query len 4 != 6 / 2", st.problem)
        st = vl_step(SWAMeta(num_decodes=1, num_decode_tokens=1, num_prefills=1, num_prefill_tokens=100))
        self.assertEqual(st.phase, "prefill")
        self.assertFalse(S.admit([("decode", 1, 1)], st)[0])
        self.assertEqual(vl_step(SWAMeta()).phase, "idle")
        self.assertIn("no attention metadata", vl_step({}).problem)
        self.assertIn("no attention metadata", vl_step(None).problem)
        # a framework object handed to step_of directly is not a step view: refused (native), never guessed
        for raw in (SWAMeta(num_decodes=1, num_decode_tokens=1), ForwardBatch(ForwardMode.DECODE, T(1), T(1)), None, {}):
            st = S.step_of(raw)
            self.assertEqual(st.phase, "unknown")
            self.assertFalse(S.admit([("decode", 1, 1)], st)[0])


class AdmitTest(unittest.TestCase):
    def test_forms_of_the_case_list(self):
        st = S.Step("target_verify", 21, 3, 7)
        for cases in ([("decode", 1, 1), ("target_verify", 21, 7)],
                      [{"phase": "decode", "width": 1, "q_per_req": 1},
                       {"phase": "target_verify", "width": 21, "q_per_req": 7}],
                      (("target_verify", 21, 7),)):
            with self.subTest(cases=cases):
                self.assertEqual(S.admit(cases, st), (True, ""))
        self.assertTrue(S.admit((1, 4), S.Step("decode", 4, 4, 1))[0])        # an old adapter's WIDTHS
        self.assertTrue(S.admit((1, 4), ("decode", 4, 4, 1))[0])               # a plain tuple step

    def test_triples_not_widths(self):
        """Decode R 12 and verify R 4 x Q 3 share T 12: only the triple decides."""
        cases = [("decode", 12, 1)]
        self.assertTrue(S.admit(cases, S.Step("decode", 12, 12, 1))[0])
        ok, why = S.admit(cases, S.Step("target_verify", 12, 4, 3))
        self.assertFalse(ok)
        self.assertIn("target_verify T 12 (R 4 x Q 3) is not a supported case", why)
        self.assertFalse(S.admit([("target_verify", 12, 3)], S.Step("target_verify", 12, 3, 4))[0])
        self.assertNotEqual(S.key(S.Step("decode", 12, 12, 1)), S.key(S.Step("target_verify", 12, 4, 3)))
        self.assertEqual(S.tag(S.Step("decode", 12, 12, 1)), "")

    def test_bad_case_lists(self):
        st = S.Step("decode", 2, 2, 1)
        for bad in ([("decode", 2, 2)], [("target_verify", 7, 3)], [("draft", 2, 1)], [True], ["x"]):
            with self.subTest(bad=bad):
                ok, why = S.admit(bad, st)
                self.assertFalse(ok)
                self.assertIn("bad case list", why)
        self.assertEqual(S.admit([], st), (False, "decode T 2 (R 2 x Q 1) is not a supported case"))
        self.assertEqual(S.admit([("decode", 2, 1)], None), (False, "no step"))

    def test_skip_once(self):
        buf = io.StringIO()
        owner = object()
        st = S.Step("target_verify", 8, 1, 8)
        self.assertTrue(S.skip_once(owner, st, "not a supported case", stream=buf))
        self.assertFalse(S.skip_once(owner, st, "not a supported case", stream=buf))
        self.assertTrue(S.skip_once(owner, S.Step("target_verify", 16, 2, 8), "x", stream=buf))
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith('[mk_step] {"event": "skipped"'))
        self.assertNotIn("[mk_guard]", buf.getvalue())     # never an engagement / refusal line


class StdlibOnlyTest(unittest.TestCase):
    def test_no_framework_or_torch_import(self):
        import ast
        tree = ast.parse(Path(S.__file__).read_text())
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual(mods, {"__future__", "sys", "json"})
        src = Path(S.__file__).read_text()
        code = src[src.index('"""', 3) + 3:]          # past the module doc
        for word in ("forward_batch", "forward_mode", "spec_info", "attn_metadata", "num_decodes", "sglang", "vllm"):
            self.assertNotIn(word, code.lower() if word in ("sglang", "vllm") else code, word)

    def test_readers_import_nothing(self):
        import ast
        for m in (SG, VL):
            tree = ast.parse(Path(m.__file__).read_text())
            self.assertFalse([n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))], m.__file__)


if __name__ == "__main__":
    unittest.main()
