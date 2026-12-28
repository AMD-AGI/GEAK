"""MKDRAFT5-3 (runbook section 8 gap 2, MKDRAFT4-3): the phase of a sequence / fresh / kv_write case comes from the
CASE, never from the control's name.

Before: ``controls.failing_phases`` parsed the sig after the case name's last ':'; sequence cases are ``seq[i]:``
(empty sig) and the kv_write evidence ``kv_write:<cache>[i]:tv_freshN`` (``mt_cases.parse_sig`` -> None), so a
control caught only on ``sequence`` (``tv_block_skip_last_slot``) never counted for the phase-aimed category.
Now the hook's case carries ``"phase"`` (the step it was built from); the judge's sequence / kv_write checks copy it
into the report entry, and ``failing_phases`` reads it (a sig that parses to ANOTHER phase, or an unknown phase:
no phase, fail closed). The drafter phases work the same way. The SGLang MT harness sets it on its sequence and fresh
steps. Fails on f9412751 (no phase carried, failing_phases parses the sig only)."""
import importlib.util
import os
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def C():
    return _load("_t_cphase_controls", os.path.join(JUDGE, "controls.py"))


def seq(i, err, phase=None, sig=""):
    return dict({"case": f"seq[{i}]:{sig}", "correct": err is None or err <= 0.02, "max_rel_err": err},
                **({"phase": phase} if phase is not None else {}))


def kvw(cache, i, sig, phase=None):
    return dict({"case": f"kv_write:{cache}[{i}]:{sig}", "correct": False, "max_rel_err": None, "kv_code_frac": 0.4},
                **({"phase": phase} if phase is not None else {}))


def test_sequence_only_failures_take_the_case_phase(C):
    rep = {"rank0": {"eager": [], "sequence": [seq(7, 0.37, "target_verify"), seq(1, 0.0, "decode"),
                                               kvw("attn_mqa", 3, "tv_fresh4", "target_verify")]}}
    assert C.failing_phases(rep, ["sequence"]) == ["target_verify"]
    only_kv = {"rank0": {"sequence": [kvw("attn_mqa", 3, "tv_fresh4", "target_verify")]}}
    assert C.failing_phases(only_kv, ["sequence"]) == ["target_verify"]
    on_decode = {"rank0": {"sequence": [seq(2, 0.5, "decode"), kvw("attn_mqa", 1, "fresh1", "decode")]}}
    assert C.failing_phases(on_decode, ["sequence"]) == ["decode"]
    # no phase on the case (an older hook): as before, nothing
    assert C.failing_phases({"rank0": {"sequence": [seq(7, 0.37)]}}, ["sequence"]) == []


def test_phase_never_contradicts_the_sig_and_must_be_known(C):
    bad = {"rank0": {"sequence": [seq(0, 0.5, "target_verify", sig="w2_ctx64")]}}       # sig says decode
    assert C.failing_phases(bad, ["sequence"]) == []
    agree = {"rank0": {"sequence": [seq(0, 0.5, "target_verify", sig="tv_r2q3_ctx64")]}}
    assert C.failing_phases(agree, ["sequence"]) == ["target_verify"]
    for ph in ("verify", "", 3, "TARGET_VERIFY"):
        assert C.failing_phases({"rank0": {"sequence": [seq(0, 0.5, ph)]}}, ["sequence"]) == [], ph


def test_drafter_phases(C):
    rep = {"rank0": {"sequence": [seq(4, 0.3, "draft_decode"), kvw("draft_kv", 2, "", "draft_extend"),
                                  seq(1, 0.0, "draft_extend")]}}
    assert C.failing_phases(rep, ["sequence"]) == ["draft_decode", "draft_extend"]


def test_sequence_only_tv_block_counts_only_on_verify_steps(C):
    """tv_block_skip_last_slot (checks: sequence) satisfies the target_verify-aimed category ONLY if its failures are
    on target_verify steps; the control's name never decides."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_tv_block_sglang as T
    F = _load("_t_cphase_family", os.path.join(JUDGE, "family.py"))
    spec = {"checks": ["sequence"], "category": "tv_block"}
    on_tv = {"rank0": {"eager": [], "sequence": [seq(7, 0.37, "target_verify"),
                                                 kvw("attn_mqa", 3, "tv_fresh4", "target_verify")]}}
    good, s = C.eval_task_control("tv_block_skip_last_slot", spec, False, None, on_tv, False, required=True)
    assert good is True and s["failing_phases"] == ["target_verify"]
    assert T._cat_problems(C, F, {"tv_block_skip_last_slot": dict(s, verdict="ok")},
                           {"tv_block_skip_last_slot": spec}) == []
    on_dec = {"rank0": {"eager": [], "sequence": [seq(7, 0.37, "decode"), kvw("attn_mqa", 3, "fresh4", "decode")]}}
    good, s = C.eval_task_control("tv_block_skip_last_slot", spec, False, None, on_dec, False, required=True)
    assert good is True and s["failing_phases"] == ["decode"]
    probs = T._cat_problems(C, F, {"tv_block_skip_last_slot": dict(s, verdict="ok")}, {"tv_block_skip_last_slot": spec})
    assert probs and "no control caught on a target_verify case" in probs[0]


# ------------------------------------------------------------------------------------------------ rank_exec carries it

@pytest.fixture()
def torch():
    return pytest.importorskip("torch")


@pytest.fixture()
def rx():
    return _load(f"_t_cphase_rx_{os.urandom(4).hex()}", os.path.join(JUDGE, "rank_exec.py"))


@pytest.fixture()
def h():
    return _load(f"_t_cphase_hl_{os.urandom(4).hex()}", os.path.join(JUDGE, "harness_lib.py"))


def test_rank_exec_copies_the_case_phase(torch, rx, h, monkeypatch):
    x = torch.ones(4)
    cases = [{"args": {}, "ref": x, "sig": "", "phase": "target_verify"}, {"args": {}, "ref": x, "sig": "w1_ctx64"}]
    _, rep = rx.check_correct_sequence(h, lambda a: x * 2, cases, 0.01)
    assert rep[0]["phase"] == "target_verify" and "phase" not in rep[1]
    monkeypatch.setattr(rx.KV_CHECK, "correct_kv_cache", lambda pair, ref, fmt: (False, 0.5))
    kc = [{"sig": "tv_fresh1", "args": {}, "seed": x, "phase": "target_verify"}, {"sig": "fresh1", "args": {}, "seed": x}]
    _, rep = rx.check_kv_write(lambda a: None, kc, lambda a: x, "bf16")
    assert rep[0]["phase"] == "target_verify" and "phase" not in rep[1]
    kcm = [{"sig": "tv_fresh1", "args": {}, "seed": {"a": x, "b": x}, "phase": "target_verify"}]
    _, rep = rx.check_kv_write_caches(h, lambda a: None, kcm, lambda a: {"a": x, "b": x}, {"a": "bf16", "b": "bf16"})
    assert [r["phase"] for r in rep] == ["target_verify", "target_verify"]


SHIMS = ("sglang_dsa_decoder/sglang_mt/layer_hooks.py", "decoder_residual_1pool/sglang_mt/layer_hooks.py")


@pytest.mark.parametrize("shim", SHIMS)
def test_sglang_mt_shims_name_their_steps_phase(shim):
    """The SGLang MT shims wrap the (proven, unchanged) cases_sglang_mt class: each sequence run carries the phase of
    its sigs, the verify fresh steps target_verify, the decode fresh steps decode (kv_write_cases reuse fresh_sequence)."""
    import ast
    import types
    path = os.path.join(LAYER, "examples", shim)
    src = open(path).read()
    assert "_install_case_phase(cv.DecoderCases)" in src
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_install_case_phase")
    MT = _load("_t_cphase_mt", os.path.join(JUDGE, "mt_cases.py"))
    cv = types.SimpleNamespace(M=MT, _sig_phase=lambda sig: (MT.parse_sig(sig) or {"phase": MT.DECODE})["phase"])
    ns = {"cv": cv}
    exec(compile(ast.Module([fn], []), path, "exec"), ns)

    class Base:
        def _seq_run(self, sigs):
            return [{"args": i, "ref": None} for i in range(2)]

        def _fresh_verify(self, entry, seed):
            return [{"sig": "tv_fresh1", "args": 0, "ref": None}]

        def fresh_sequence(self, seed=300):
            return [{"sig": "fresh1", "args": 0, "ref": None}] + self._fresh_verify(None, seed)

    ns["_install_case_phase"](Base)
    ns["_install_case_phase"](Base)                    # idempotent
    b = Base()
    assert [c["phase"] for c in b._seq_run([("tv_r2q3_ctx64", 6, 64, [0])])] == ["target_verify"] * 2
    assert [c["phase"] for c in b._seq_run([("w2_ctx64", 2, 64, [0])])] == ["decode"] * 2
    assert [(c["sig"], c["phase"]) for c in b.fresh_sequence()] == [("fresh1", "decode"), ("tv_fresh1", "target_verify")]
