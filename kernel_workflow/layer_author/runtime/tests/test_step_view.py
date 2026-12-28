"""MKSLIM: mk_runtime.step is framework-neutral (it classifies a ``mk.step_view/1``); the framework readers are
version-labelled examples (knowledge/framework_views/). Differential: example reader + neutral step == the
pre-MKSLIM step.py (fixtures/step_ac592ea6.py, which read SGLang / vLLM objects itself) on a grid of batches.
Drift: a renamed framework field breaks only the reader (fail closed: refused, native), never mk_runtime.step."""

import enum
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mk_runtime import step as S  # noqa: E402
import test_step as TS  # noqa: E402

SG, VL, OLD = TS.SG, TS.VL, TS.OLD


class SpecInputType(enum.IntEnum):
    EAGLE_DRAFT = 1
    EAGLE_VERIFY = 3
    FROZEN_KV_MTP_DRAFT = 4
    FROZEN_KV_MTP_VERIFY = 5
    DFLASH_VERIFY = 7
    NGRAM_VERIFY = 8
    UNO_VERIFY = 11


class Spec:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _same(a, b):
    return (tuple(a), a.problem, a.topk, bool(a.ragged), a.source) == (tuple(b), b.problem, b.topk, bool(b.ragged),
                                                                        b.source)


def _sglang_grid():
    modes = list(TS.ForwardMode)
    specs = [None, Spec()]
    for t, topk, steps, dtn, ntp, rag in itertools.product(
            [None] + list(SpecInputType), [None, -1, 1, 2], [None, 2, 3], [None, 0, 3], [None, -1, 3, 4],
            [None, object()]):
        kw = {"draft_token_num": dtn, "num_tokens_per_req": ntp, "ragged_verify_layout": rag}
        if t is not None:
            kw["spec_input_type"] = t
        if topk is not None:
            kw["topk"] = topk
        if steps is not None:
            kw["spec_steps"] = steps
        specs.append(Spec(**kw))
    for m, si, (Tn, Rn) in itertools.product(modes, specs, [(None, 2), (6, None), (6, 2), (2, 2), (7, 2), (3, 1)]):
        yield TS.ForwardBatch(m, None if Tn is None else TS.T(Tn), None if Rn is None else TS.T(Rn), si)
    yield TS.ForwardBatch(None, TS.T(1), TS.T(1))


def _vllm_grid():
    for d, dt, p, pt, mq in itertools.product([0, 1, 2, 4], [0, 1, 2, 6, 7, 8], [0, 1], [0, 5], [None, 1, 3, 4]):
        md = TS.SWAMeta(num_decodes=d, num_decode_tokens=dt, num_prefills=p, num_prefill_tokens=pt)
        if mq is None:
            del md.max_decode_query_len
        else:
            md.max_decode_query_len = mq
        yield md
        yield {"layer.0": object(), "layer.1": md}
    yield None
    yield {}


def test_sglang_reader_plus_neutral_step_equals_old():
    n = 0
    for fb in _sglang_grid():
        new, old = S.step_of(SG.view_of(fb)), OLD.step_of(fb)
        assert _same(new, old), (fb, new, old)
        assert S.draft_step(SG.view_of(fb)) == OLD.draft_step(fb)
        for cases in ([("decode", 2, 1)], [("target_verify", 6, 3)], [("decode", 3, 1), ("target_verify", 6, 3)]):
            assert S.admit(cases, new) == OLD.admit(cases, old)
        n += 1
    assert n > 5000


def test_vllm_reader_plus_neutral_step_equals_old():
    n = 0
    for md in _vllm_grid():
        new, old = S.step_of(VL.view_of(md)), OLD.step_of(md)
        assert _same(new, old), (md, new, old)
        for cases in ([("decode", 2, 1)], [("target_verify", 6, 3)], [("decode", 4, 1), ("target_verify", 8, 4)]):
            assert S.admit(cases, new) == OLD.admit(cases, old)
        n += 1
    assert n > 300


def test_views_pass_their_schema():
    for fb in _sglang_grid():
        assert S.check_view(SG.view_of(fb)) == []
    for md in _vllm_grid():
        assert S.check_view(VL.view_of(md)) == []


def test_neutral_rules_hold_against_a_wrong_reader():
    """A reader bug cannot admit an inconsistent step: the neutral rules re-check counts."""
    bad = [{"mode": "decode", "T": 8, "R": 4, "Q": 1}, {"mode": "decode", "T": 4, "R": 4, "Q": 2},
           {"mode": "target_verify", "T": 7, "R": 2, "Q": 3}, {"mode": "target_verify", "T": 6, "R": 2, "Q": 0},
           {"mode": "target_verify", "T": None, "R": 2, "Q": 3}, {"mode": "decode", "T": 4, "R": 4, "Q": 1,
                                                                  "draft": "x"},
           {"mode": "decode", "T": "4", "R": 4}, {"mode": "decode", "T": 4, "R": 4, "extra_key": 1}, {"T": 4}]
    for v in bad:
        st = S.step_of(v)
        ok, why = S.admit([("decode", 4, 1), ("decode", 8, 1), ("target_verify", 6, 3), ("target_verify", 7, 3)], st)
        assert not ok and why, v
    assert S.admit([("decode", 4, 1)], S.step_of({"mode": "decode", "T": 4, "R": 4})) == (True, "")


# -- version drift: the framework renames a field; only the example reader is affected --------------------------

def test_drift_sglang_forward_mode_renamed():
    class FB:                                   # a future ForwardBatch: forward_mode -> mode
        def __init__(self):
            self.mode, self.out_cache_loc, self.seq_lens, self.spec_info = TS.ForwardMode.DECODE, TS.T(4), TS.T(4), None
    v = SG.view_of(FB())
    assert v["problem"] == "no forward_mode"
    st = S.step_of(v)
    assert S.admit([("decode", 4, 1)], st) == (False, "no forward_mode")      # native, not a wrong kernel call


def test_drift_sglang_spec_fields_renamed():
    si = Spec(spec_input_type=SpecInputType.EAGLE_VERIFY, topk=1, num_draft_tokens=3)  # draft_token_num renamed
    fb = TS.ForwardBatch(TS.ForwardMode.TARGET_VERIFY, TS.T(6), TS.T(2), si)
    ok, why = S.admit([("target_verify", 6, 3)], S.step_of(SG.view_of(fb)))
    assert not ok and "no tokens per request" in why
    si2 = Spec(spec_input_type=SpecInputType.EAGLE_VERIFY, branching=1, draft_token_num=3)    # topk renamed
    fb2 = TS.ForwardBatch(TS.ForwardMode.TARGET_VERIFY, TS.T(6), TS.T(2), si2)
    ok, why = S.admit([("target_verify", 6, 3)], S.step_of(SG.view_of(fb2)))
    assert not ok and "branching unknown" in why


def test_drift_vllm_metadata_fields_renamed():
    class Meta:                                 # a future metadata class: num_decodes -> num_decode_reqs
        num_decode_reqs, num_decode_tokens, num_prefills, num_prefill_tokens = 2, 2, 0, 0
    st = S.step_of(VL.view_of(Meta()))
    assert st.phase == "unknown" and not S.admit([("decode", 2, 1)], st)[0]


def test_drift_adapted_reader_needs_no_runtime_edit():
    """What an agent does for the renamed field: adapt the READER (a few lines); mk_runtime.step is untouched."""
    class Meta:
        num_decode_reqs, num_decode_tokens, num_prefills, num_prefill_tokens = 2, 6, 0, 0
        max_query_len = 3

    def adapted_view_of(md):                    # the example with one name changed
        md2 = TS.SWAMeta(num_decodes=md.num_decode_reqs, num_decode_tokens=md.num_decode_tokens)
        md2.max_decode_query_len = md.max_query_len
        return VL.view_of(md2)
    assert S.admit([("target_verify", 6, 3)], S.step_of(adapted_view_of(Meta()))) == (True, "")
