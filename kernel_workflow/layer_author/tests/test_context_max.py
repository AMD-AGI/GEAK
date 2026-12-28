"""MKCTX1 (USER_DECISIONS 2026-12-24 22:07, option 1): support.json ``max_context`` is a length that was really
frozen and checked, and the UT harness and the deployment use the same maximum.

- ``judged_contexts``: per phase, the largest post-step seq_len a judged KERNEL step reached: over the task's manifest
  cases ``max(ctx_list) + min(steps, eager_per_sig) * Q`` (the eager leg judges the first ``eager_per_sig`` recorded
  steps of every case; ``eager_per_sig`` from the task's layer_hooks SPEC, default 2). Not the bucket label (the
  context BEFORE step 0), which is what support.json carried before.
- ``context_max_problems``: the harness engine maximum (meta.regime.engine) == the deployed maximum (the frozen serve
  flags) == max_context + 1 (a server never computes a step whose seq_len equals its flag M). With speculative
  decoding (SGLang EAGLE / MTP) a verify step runs past M: then only harness == deployed is required here and the
  bound is the reader's (req_to_token row width).
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402


def _task(tmp_path, cases, spec_extra=None):
    t = os.path.join(str(tmp_path), "task")
    os.makedirs(t)
    FX.w(os.path.join(t, "cases.json"), {"schema": "mk.ut_manifest/1", "layer_cases": cases})
    spec = {"target": "toyfw.layer:ToyDecoderLayer", "prefix": "model.layers.3", "contexts": [1024, 8185],
            "widths": [1, 4]}
    spec.update(spec_extra or {})
    FX.w(os.path.join(t, "layer_hooks.py"), f'"""h"""\n# a comment: SPEC = {{"x": 1}}\nSPEC = {json.dumps(spec)}\n')
    return t


MT = {"mt": {"schema": "mk.mt/1", "phases": ["decode", "target_verify"]}}      # judged_contexts: MT tasks only


def dcase(w, c, steps=7):
    return {"sig": f"w{w}_ctx{c}", "regime": "decode", "width": w, "ctx": c, "steps": steps, "seeds": [0]}


def vcase(r, q, c, steps=7):
    return {"sig": f"tv_r{r}q{q}_ctx{c}", "regime": "target_verify", "width": r * q, "num_reqs": r, "q_per_req": q,
            "ctx_list": [c] * r, "steps": steps, "seeds": [1]}


def test_judged_uses_eager_steps_not_the_label(tmp_path):
    t = _task(tmp_path, [dcase(1, 1024), dcase(4, 8185)])
    assert HC.judged_contexts(t, MT) == {"decode": 8187}            # default eager_per_sig 2: 8185 + 2


def test_judged_eager_per_sig_all_steps(tmp_path):
    t = _task(tmp_path, [dcase(1, 1024), dcase(4, 8185), {**dcase(4, 8185), "sig": "w4_ctx8185_mix",
                                                         "ctx_list": [1024, 2048, 4096, 8185], "num_reqs": 4}],
              {"eager_per_sig": 7})
    assert HC.judged_contexts(t, MT) == {"decode": 8192}            # 8185 + 7: the case reaches the maximum


def test_judged_short_case_and_verify(tmp_path):
    t = _task(tmp_path, [dcase(1, 8190, steps=2), vcase(4, 6, 8150)], {"eager_per_sig": 7})
    assert HC.judged_contexts(t, MT) == {"decode": 8192, "target_verify": 8192}   # 8190 + 2; 8150 + 7 x 6


def test_judged_missing_manifest_falls_back_to_labels(tmp_path):
    t = os.path.join(str(tmp_path), "none")
    os.makedirs(t)
    assert HC.judged_contexts(t, {"context_buckets": [1024, 8192], "widths": [1]}) == {}


def _meta(fw, engine, flags, spec=False):
    reg = {"framework": fw, "serve_flags": list(flags), "engine": dict(engine)}
    if spec:
        reg["serve_flags"] += ["--speculative-algorithm", "EAGLE", "--speculative-num-draft-tokens", "6"]
    return {"framework": {"name": fw}, "regime": reg}


@pytest.mark.parametrize("fw,key,flag", [("vllm", "max_model_len", "--max-model-len"),
                                         ("sglang", "context_length", "--context-length")])
def test_maximum_consistent(fw, key, flag):
    ok = _meta(fw, {key: 8193}, ["--tp", "2", flag, "8193"])
    assert HC.context_max_problems(ok, {"max_context": 8192}) == []
    assert HC.context_max_problems(_meta(fw, {key: "8193"}, [f"{flag}=8193"]), {"max_context": 8192}) == []


@pytest.mark.parametrize("fw,key,flag", [("vllm", "max_model_len", "--max-model-len"),
                                         ("sglang", "context_length", "--context-length")])
def test_maximum_inconsistent(fw, key, flag):
    mc = {"max_context": 8192}
    # T11 today: harness 8456 from prefix_maxlen, the deployment the model default (no flag)
    assert any("serve flags" in p for p in HC.context_max_problems(_meta(fw, {key: 8456}, ["--tp", "2"]), mc))
    # T15 / P1 today: harness = deployment = 32768 > max_context + 1
    assert any("max_context" in p for p in HC.context_max_problems(_meta(fw, {key: 32768}, [flag, "32768"]), mc))
    # test != deployment
    assert any("harness" in p for p in HC.context_max_problems(_meta(fw, {key: 8194}, [flag, "8193"]), mc))
    # a flag one token short: the largest case cannot be served (no step reaches max_context)
    assert HC.context_max_problems(_meta(fw, {key: 8192}, [flag, "8192"]), mc)
    # no harness maximum recorded
    assert HC.context_max_problems(_meta(fw, {}, [flag, "8193"]), mc)


def test_speculative_needs_harness_equal_deployment_only():
    mc = {"max_context": 8192}
    m = _meta("sglang", {"context_length": 8185}, ["--context-length", "8185"], spec=True)
    assert HC.context_max_problems(m, mc) == []
    m = _meta("sglang", {"context_length": 8496}, ["--context-length", "8185"], spec=True)
    assert HC.context_max_problems(m, mc)
