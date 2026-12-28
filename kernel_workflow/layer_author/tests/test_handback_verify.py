"""MKMTP M2-H3: the target_verify fallback / boundary legs of the hand-back (handback_check.gpu_check /
build_variant(verify=) / verify_variant_meta / verify_variant_facts / vllm_tv_variant), CPU only (the GPU legs are
replaced by fakes that see the variant task dirs).

Oracle: OLD kernel_workflow/layer/tests/test_mt_cdelivery_handback.py (GpuVerifyCasesTest, GpuVerifyPartTest,
GpuVerifyVariantFactsTest) and test_vllm_tv_handback.py (OtherQVariantTest, DecodeVariantTest, PlainTaskVariantTest)
@044c6464: the same expected legs, sigs, metas and facts rewrites, adapted to this task layout (cases.json,
layer_hooks.py SPEC, facts/verify.json, the copy's own mk_ut/integrity.pin)."""
import copy
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
TOOLS = os.path.join(os.path.dirname(HERE), "skills", "layer-optimize", "tools")
sys.path.insert(0, TOOLS)

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402
import pack_handback as PK  # noqa: E402

UM = HC.UM
ALGO = {3: "EAGLE", 6: "EAGLE", 7: "DSPARK"}


# ---------------------------------------------------------------------------------------------------------------
# the toy task of hb_fixture with a declared target_verify grid
# ---------------------------------------------------------------------------------------------------------------

class FakeGate:
    """direct_gate.candidate_ws: a copy of the task with kernel_src replaced (meta_patch tol applied)."""

    @staticmethod
    def candidate_ws(task, ks, dst, patch):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        subprocess.run(["cp", "-r", task, dst], check=True)
        subprocess.run(["rm", "-rf", os.path.join(dst, "kernel_src")], check=True)
        subprocess.run(["cp", "-r", ks, os.path.join(dst, "kernel_src")], check=True)
        if patch:
            m = FX.r(os.path.join(dst, "meta.json"))
            m["tol"] = patch["tol"]
            os.remove(os.path.join(dst, "meta.json"))
            FX.w(os.path.join(dst, "meta.json"), m)
        return dst


def worker(q, algorithm, fw="vllm"):
    w = {"spec_algorithm": algorithm, "q_per_req": q, "draft_token_num": q, "topk": 1, "ragged_verify_mode": "static",
         "seq_lens_semantics": "prefix_plus_q" if fw == "vllm" else "prefix_excl_q"}
    if fw == "sglang":
        w["spec_input_class"] = "sglang.srt.speculative.eagle_info:EagleVerifyInput"
        w["spec_steps"] = q - 1
    if algorithm in UM.GAMMA_ALGORITHMS:
        w["gamma"] = q - 1
    return w


def tv_worker(q):
    """A GLM-like vLLM tv1 capture (OLD _vtv_fakes.verify_facts shape, reduced to the keys the rules read)."""
    w = worker(q, "mtp")
    w.update(spec_method="mtp", max_decode_query_len=q, speculative_config_source="engine_args", spec_steps=1,
             gamma=q - 1)
    w["layer_builders"] = {
        "self_attn.indexer.k_cache": [{"cls": "IndexerBuilder", "decode_threshold": q, "num_speculative_tokens": q - 1,
                                       "mtp_decode_qlen": None, "reorder_batch_threshold": None, "segm_rows": 64}],
        "self_attn.attn": [{"cls": "MLABuilder", "reorder_batch_threshold": q, "decode_threshold": None,
                            "num_speculative_tokens": None, "mtp_decode_qlen": q, "varlen_decode_qlen": None,
                            "segm_rows": 32}],
        "self_attn.extra_cache": [{"cls": "QIndepBuilder", "reorder_batch_threshold": 64, "decode_threshold": None,
                                   "num_speculative_tokens": None, "mtp_decode_qlen": None,
                                   "varlen_decode_qlen": None, "segm_rows": 32}]}
    w["prefix_builders"] = {"model.layers.0.self_attn.indexer.k_cache":
                            copy.deepcopy(w["layer_builders"]["self_attn.indexer.k_cache"])}
    return w


def _integrity(task):
    import importlib.util
    spec = importlib.util.spec_from_file_location("hbv_integrity", os.path.join(task, "mk_ut", "integrity.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_verify(e, q, phases=("decode", "target_verify"), num_reqs=(1, 4), fw="vllm", tv=False, body=None):
    """Turn hb_fixture's decode task into a declared target_verify task (meta.mt, cases.json verify cases,
    facts/verify.json from the worker record, run/ut_result phases / cases, re-pinned), then pack the handback."""
    task = e["task"]
    meta = FX.r(os.path.join(task, "meta.json"))
    algo = "mtp" if tv else ALGO.get(q, "EAGLE")
    meta["mt"] = {"schema": "mk.mt/1", "phases": list(phases),
                  "verify": {"q_per_req": q, "num_reqs": list(num_reqs), "algorithm": algo, "topk": 1,
                             "ragged": "static"}}
    meta["phases"] = list(phases)
    meta["framework"] = {"name": fw, "version": "0.32" if fw == "vllm" else "0.5.9"}
    meta["regime"]["framework"] = fw
    if "decode" not in phases:
        meta["widths"] = UM.grid_widths(meta, "target_verify") if hasattr(UM, "grid_widths") else \
            sorted({r * q for r in num_reqs})
    if tv:
        meta["vllm_tv"] = {"schema": "mk.vllm_tv/1", "version": "1", "generation": "tv1", "fixes": ["VLLM-TV"],
                           "controls_not_applicable": {}}
        meta["layer_harness"] = "cases_vllm_mt"
        meta["regime"]["engine"] = {"tensor_parallel_size": 2,
                                    "speculative_config": {"method": "mtp", "num_speculative_tokens": q - 1}}
    elif fw == "sglang":
        meta["regime"]["engine"] = {"tp_size": 2, "speculative_num_draft_tokens": q}
    # MKCTX1: harness == deployed maximum == the judged verify maximum (2048 + 2 eager steps x Q) + 1
    mx = 2048 + 2 * q + 1
    key, flag = ("context_length", "--context-length") if fw == "sglang" else ("max_model_len", "--max-model-len")
    meta["regime"]["engine"][key] = mx
    meta["regime"]["serve_flags"] = ["--tensor-parallel-size", "2", flag, str(mx)]
    os.remove(os.path.join(task, "meta.json"))
    FX.w(os.path.join(task, "meta.json"), meta)
    man = FX.manifest([1, 2, 4], [1024, 2048])
    if "decode" not in phases:
        man["layer_cases"] = []
    k = 100
    for g in UM.deploy_grid(meta):
        if g["phase"] == "target_verify":
            man["layer_cases"].append(UM.make_case(g["phase"], g["R"], g["Q"], g["ctx_list"], steps=7, seeds=[k]))
            k += 1
    man["sequence"]["from"] = man["layer_cases"][0]["sig"]
    man["workload"]["weights"] = {c["sig"]: 0.1 for c in man["layer_cases"]}
    os.remove(os.path.join(task, "cases.json"))
    FX.w(os.path.join(task, "cases.json"), man)
    FX.w(os.path.join(task, "facts", "verify.json"),
         UM.verify_body(body if body is not None else (tv_worker(q) if tv else worker(q, algo, fw)), meta))
    ut = FX.r(os.path.join(task, "run", "ut_result.json"))
    ut.update(phases=UM.phases_of(meta), cases=UM.support_cases(meta))
    FX.w(os.path.join(task, "run", "ut_result.json"), ut)
    if "decode" not in phases:          # the contract of a verify-only task: its T list
        sj = FX.r(os.path.join(e["contract"], "stages.json"))
        sj["widths"] = list(meta["widths"])
        FX.w(os.path.join(e["contract"], "stages.json"), sj)
    _integrity(task).pin(task, ["cases.json", "layer_hooks.py", "facts", "mk_ut", "unittest.py"])
    r = PK.pack(task, e["work"], e["out"])
    assert r["ok"], r["problems"]
    return meta


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(HC, "run_model_build", FX.fake_build)   # MKHAND1: no framework here
    monkeypatch.setattr(HC, "reference_reader", lambda fw: FX.READER)   # MKHAND1: the toy reader
    try:
        import contract_finish
        has_cf = hasattr(contract_finish, "load_refusals")
    except ImportError:
        has_cf = False
    if not has_cf:
        monkeypatch.setattr(HC, "_load_refusals", FX.load_refusals)
    monkeypatch.setattr(HC, "_gate", lambda: FakeGate)
    task = FX.make_task(str(tmp_path))
    work, sha = FX.make_work(str(tmp_path), task, tree_sha=HC.FG.tree_sha)
    return {"task": task, "work": work, "sha": sha, "out": os.path.join(work, "handback"),
            "contract": os.path.join(work, "contract"), "d": str(tmp_path)}


# MKCTX1: the decode context-fallback leg's evidence, as a real adapter prints it
SKIP_CTX = ('[mk_step] {"event": "skipped", "claim": "context", "layer": "MkToyLayer", "index": 3, '
            '"step": ["decode", 1, 1], "reason": "context above max_context", "fallback": "native"}\n')


def _ctx_log(d, log):
    if "fallback_context" in d:
        with open(log, "w") as fh:
            fh.write(SKIP_CTX)


def run_gpu(e, run_result=None, gate_result=None, name="gpu", gate_for=None):
    seen = {"run": [], "gate": []}

    def run(d, log):
        seen["run"].append(d)
        _ctx_log(d, log)
        return dict(run_result or {"correctness": "PASS"}, log=log)

    def gate(d, out):
        seen["gate"].append(d)
        if gate_for is not None:
            return gate_for(d)
        return dict(gate_result or {"ok": True, "launches_per_layer": 1})
    meta = FX.r(os.path.join(e["task"], "meta.json"))
    support = FX.r(os.path.join(e["out"], "support.json"))
    return HC.gpu_check(e["out"], e["task"], meta, support, os.path.join(e["d"], name), run=run, gate=gate,
                        meta_patch=FX.META_PATCH), seen


def _files_sha(root):
    return {rel: HC._sha(os.path.join(root, rel)) for rel in HC._files(root)}


def _vfacts(d):
    return FX.r(os.path.join(d, "facts", "verify.json"))


# ---------------------------------------------------------------------------------------------------------------
# which cases the verify legs run (OLD GpuVerifyCasesTest, verbatim expectations)
# ---------------------------------------------------------------------------------------------------------------

def _cases_meta(q, phases=("decode", "target_verify"), num_reqs=(1, 2, 4)):
    base = {"widths": [1, 2, 4], "context_buckets": [1024, 2048, 4096]}
    if q == 1:
        return base
    out = dict(base, mt={"schema": "mk.mt/1", "phases": list(phases),
                         "verify": {"q_per_req": q, "num_reqs": list(num_reqs), "algorithm": "EAGLE", "topk": 1,
                                    "ragged": "static"}})
    return out


def _cases_support(meta, rs=None):
    q = ((UM.mt_of(meta) or {}).get("verify") or {}).get("q_per_req")
    cs = [c for c in UM.support_cases(meta) if c["phase"] == "decode" or rs is None or c["width"] // q in rs] \
        if UM.mt_of(meta) else None
    s = {"phases": UM.phases_of(meta), "widths": [1, 2], "max_context": 2048}
    if cs:
        s["cases"] = cs
    return s


def test_gpu_verify_cases_q1_is_decode_only():
    meta = _cases_meta(1)
    s = _cases_support(meta)
    assert "cases" not in s
    assert HC.gpu_verify_cases(meta, s) == ([], [])
    assert HC.gpu_cases(meta, s) == ((4, [1024, 2048]), ([1, 2], [1024, 2048]))


@pytest.mark.parametrize("q", [3, 6, 7])
def test_gpu_verify_cases_per_q(q):
    meta = _cases_meta(q)
    fb, bd = HC.gpu_verify_cases(meta, _cases_support(meta))
    assert fb == [("target_verify", 1, q + 1, 1024), ("target_verify", 1, q + 1, 2048),
                  ("target_verify", 5, q, 1024), ("target_verify", 5, q, 2048)]
    assert bd == [("target_verify", 1, q, 1024), ("target_verify", 1, q, 2048),
                  ("target_verify", 4, q, 1024), ("target_verify", 4, q, 2048)]
    # a frozen R the contract dropped is the fallback's R
    fb, _ = HC.gpu_verify_cases(meta, _cases_support(meta, rs={1, 4}))
    assert [c[1] for c in fb if c[2] == q] == [2, 2]
    assert HC._by_q(fb) == [(q, [2], [1024, 2048]), (q + 1, [1], [1024, 2048])]
    # the decode part is unchanged by the verify cases
    assert HC.gpu_cases(meta, _cases_support(meta)) == ((4, [1024, 2048]), ([1, 2], [1024, 2048]))
    # every fallback case is outside support.json (Q or R the handback does not declare: the adapter runs native)
    for s in (_cases_support(meta), _cases_support(meta, rs={1, 4})):
        fb, bd = HC.gpu_verify_cases(meta, s)
        sup = HC.support_triples(s)
        assert all(("target_verify", r * qq, qq) not in sup for _, r, qq, _ in fb)
        assert all(("target_verify", r * qq, qq) in sup for _, r, qq, _ in bd)


# ---------------------------------------------------------------------------------------------------------------
# decode + verify: the legs, the variant tasks (OLD GpuVerifyPartTest.test_verify_legs)
# ---------------------------------------------------------------------------------------------------------------

def test_verify_legs_decode_and_verify_sglang(env):
    q = 7
    make_verify(env, q, fw="sglang")
    before = _files_sha(env["task"])
    r, seen = run_gpu(env)
    assert r["problems"] == [], r["problems"]
    assert (r["fallback"]["width"], r["boundary"]["widths"]) == (4, [1, 2])            # the decode legs
    assert len(seen["run"]) == 4          # decode fallback + MKCTX1 context fallback + verify Q 8 (R 1) + Q 7 (R 5)
    assert len(seen["gate"]) == 2         # decode boundary + verify Q 7 (R 1, 4)
    fv = {x["q_per_req"]: x for x in r["fallback"]["verify"]}
    assert sorted(fv) == [q, q + 1]
    assert (fv[q]["num_reqs"], fv[q + 1]["num_reqs"]) == ([5], [1])
    m8 = FX.r(os.path.join(fv[q + 1]["task"], "meta.json"))
    assert m8["mt"]["phases"] == ["target_verify"] and m8["phases"] == ["target_verify"]
    assert m8["mt"]["verify"]["q_per_req"] == q + 1
    assert m8["widths"] == [q + 1]
    assert m8["tol"] == HC.FALLBACK_TOL
    assert m8["regime"]["engine"] == {"tp_size": 2, "context_length": 2048 + 2 * q + 1}   # spec keys dropped; MKCTX1 max
    assert [w for w in r["warnings"] if "speculative_num_draft_tokens dropped" in w]
    assert HC._kut("mt_cases").meta_problems(m8) == []
    sigs = [c["sig"] for c in FX.r(os.path.join(fv[q + 1]["task"], "cases.json"))["layer_cases"]]
    assert sigs == [f"tv_r1q{q + 1}_ctx1024", f"tv_r1q{q + 1}_ctx2046"]     # MKCTX1: 2 judged steps fit
    m7 = FX.r(os.path.join(fv[q]["task"], "meta.json"))
    assert m7["regime"]["engine"]["speculative_num_draft_tokens"] == q          # same Q: kept
    spec = [ln for ln in open(os.path.join(fv[q]["task"], "layer_hooks.py")) if ln.startswith("SPEC = ")][0]
    assert json.loads(spec[len("SPEC = "):])["widths"] == [5 * q]
    bv = r["boundary"]["verify"][0]
    bm = FX.r(os.path.join(bv["task"], "cases.json"))["layer_cases"]
    assert [c["sig"] for c in bm] == [f"tv_r1q{q}_ctx1024", f"tv_r1q{q}_ctx2048",
                                      f"tv_r4q{q}_ctx1024", f"tv_r4q{q}_ctx2048"]
    assert {(c["regime"], c["q_per_req"]) for c in bm} == {("target_verify", q)}
    assert FX.r(os.path.join(bv["task"], "meta.json"))["tol"] == FX.META_PATCH["tol"]   # the boundary: contract tol
    # the decode variant of an MT task keeps only the decode phase
    dm = FX.r(os.path.join(env["d"], "gpu", "fallback", "task", "meta.json"))
    assert dm["mt"]["phases"] == ["decode"] and dm["phases"] == ["decode"]
    assert "verify" not in dm["mt"]
    assert HC._kut("mt_cases").meta_problems(dm) == []
    # every variant is re-pinned on its own bytes; the frozen task is unchanged
    for d in [fv[q]["task"], fv[q + 1]["task"], bv["task"]]:
        assert _integrity(d).verify_integrity(d, FX.r(os.path.join(d, "meta.json"))) == [], d
        assert HC.variant_admission_problems(d) == [], d
    assert _files_sha(env["task"]) == before


def test_verify_variant_facts_rewritten_for_their_own_declaration(env):
    """OLD GpuVerifyVariantFactsTest: each verify variant carries a facts/verify.json for ITS declaration (num_reqs /
    widths / Q / gamma), the captured worker keys kept, the frozen task's file untouched."""
    q = 7
    make_verify(env, q, num_reqs=(1, 2, 4))
    frozen = _vfacts(env["task"])
    r, _ = run_gpu(env)
    assert r["problems"] == [], r["problems"]
    bv = r["boundary"]["verify"][0]
    assert bv["num_reqs"] == [1, 4]
    vb = _vfacts(bv["task"])
    assert (vb["num_reqs"], vb["widths"], vb["q_per_req"]) == ([1, 4], [q, 4 * q], q)
    assert vb["source"]["handback_variant"]["frozen_num_reqs"] == [1, 2, 4]
    f8 = {x["q_per_req"]: x for x in r["fallback"]["verify"]}[q + 1]
    v8 = _vfacts(f8["task"])
    assert (v8["q_per_req"], v8["draft_token_num"], v8["num_reqs"], v8["widths"]) == (q + 1, q + 1, [1], [q + 1])
    assert v8["gamma"] == q                                # DSPARK: gamma = Q - 1
    for k in ("spec_algorithm", "topk", "ragged_verify_mode", "seq_lens_semantics"):
        assert v8[k] == frozen[k]
    assert [w for w in r["warnings"] if "facts/verify.json rewritten" in w]
    assert _vfacts(env["task"]) == frozen


# ---------------------------------------------------------------------------------------------------------------
# verdicts: a fallback that is not native, a wrong verify kernel at the boundary, no verdict
# ---------------------------------------------------------------------------------------------------------------

def test_verify_verdicts(env):
    q = 7
    make_verify(env, q)
    r, _ = run_gpu(env, {"correctness": "FAIL"}, {"ok": False, "problems": ["hollow: native kernels ran"]})
    p = " ".join(r["problems"])
    assert "gpu fallback: width 4 (outside support.json) is not native" in p                 # old message kept
    # MKCTX1: the Q+1 leg's largest context moves to (maximum - 1) - 2 (Q + 1) = 2048 + 2Q - 2Q - 2 so its 2 judged steps fit
    assert (f"gpu fallback: target_verify R [1] x Q {q + 1} at contexts [1024, 2046] (outside support.json) is not "
            "native byte for byte") in p
    assert "gpu boundary: the MonoKernel did not run (or failed) at widths [1, 2] x contexts" in p
    assert f"gpu boundary: the MonoKernel did not run (or failed) at target_verify R [1, 4] x Q {q} x contexts" in p
    r, _ = run_gpu(env, {"no_verdict": True, "incomplete": "lock"}, {"ok": True, "launches_per_layer": 2},
                   name="gpu2")
    assert r["no_verdict"]
    assert f"no_verdict: gpu fallback: target_verify R [1] x Q {q + 1}" in " ".join(r["problems"])
    assert f"launches per layer at the support boundary target_verify R [1, 4] x Q {q}" in " ".join(r["problems"])


def test_wrong_verify_kernel_is_caught_at_the_boundary(env):
    """A kernel right on decode and wrong on verify: the decode legs pass, the verify boundary gate (its own
    correctness legs on the verify variant) fails -> the hand-back fails. Only the verify variant's gate fails."""
    q = 3
    make_verify(env, q)

    def gate_for(d):
        if FX.r(os.path.join(d, "meta.json"))["mt"]["phases"] == ["target_verify"]:
            return {"ok": False, "launches_per_layer": 1, "problems": ["l1: tv_r4q3_ctx2048 max_abs 0.31 > tol"]}
        return {"ok": True, "launches_per_layer": 1}
    r, seen = run_gpu(env, gate_for=gate_for)
    assert len(r["problems"]) == 1, r["problems"]
    assert r["problems"][0].startswith(f"gpu boundary: the MonoKernel did not run (or failed) at target_verify R "
                                       f"[1, 4] x Q {q}")
    assert r["boundary"]["ok"] is True and r["boundary"]["verify"][0]["ok"] is False
    # and a verify kernel that silently runs native on verify (hollow: 2+ launches) is caught too
    r, _ = run_gpu(env, name="gpu_h", gate_for=lambda d: {"ok": True, "launches_per_layer": (
        23 if FX.r(os.path.join(d, "meta.json"))["mt"]["phases"] == ["target_verify"] else 1)})
    assert any("23 launches per layer at the support boundary target_verify" in p for p in r["problems"])


def test_verify_kernel_running_outside_support_is_caught_by_the_fallback(env):
    """A Q / R outside support.json must run native byte for byte (FALLBACK_TOL): a kernel admitted there (its run
    differs from native) fails only the verify fallback legs."""
    q = 3
    make_verify(env, q)

    def run(d, log):
        _ctx_log(d, log)
        m = FX.r(os.path.join(d, "meta.json"))
        bad = m["mt"]["phases"] == ["target_verify"] and m["mt"]["verify"]["q_per_req"] == q + 1
        return {"correctness": "FAIL" if bad else "PASS", "log": log}
    meta = FX.r(os.path.join(env["task"], "meta.json"))
    support = FX.r(os.path.join(env["out"], "support.json"))
    r = HC.gpu_check(env["out"], env["task"], meta, support, os.path.join(env["d"], "g"), run=run,
                     gate=lambda d, o: {"ok": True, "launches_per_layer": 1}, meta_patch=FX.META_PATCH)
    assert r["problems"] == [f"gpu fallback: target_verify R [1] x Q {q + 1} at contexts [1024, 2046] (outside "
                             f"support.json) is not native byte for byte at tol {HC.FALLBACK_TOL}: FAIL (log "
                             f"{os.path.join(env['d'], 'g', f'fallback_verify_q{q + 1}.log')})"]
    # the Q+1 variant really is outside the handback's declared cases (the adapter's MK_CASES / admit refuse it)
    assert ("target_verify", q + 1, q + 1) not in HC.support_triples(support)


# ---------------------------------------------------------------------------------------------------------------
# verify-only, decode-only
# ---------------------------------------------------------------------------------------------------------------

def test_verify_only_has_no_decode_legs(env):
    make_verify(env, 7, phases=("target_verify",))
    r, seen = run_gpu(env)
    assert r["problems"] == [], r["problems"]
    assert "width" not in r["fallback"] and "widths" not in r["boundary"]
    assert (len(seen["run"]), len(seen["gate"])) == (2, 1)
    assert not os.path.exists(os.path.join(env["d"], "gpu", "fallback"))


def test_decode_only_never_builds_or_admits_a_verify_variant(env, monkeypatch):
    """A decode-only hand-back takes exactly the legs it took before MKMTP (no verify key, no admission call)."""
    assert PK.pack(env["task"], env["work"], env["out"])["ok"]

    def boom(*a, **k):
        raise AssertionError("verify admission on a decode-only task")
    monkeypatch.setattr(HC, "variant_admission_problems", boom)
    r, seen = run_gpu(env)
    assert r["problems"] == [], r["problems"]
    assert "verify" not in r["fallback"] and "verify" not in r["boundary"]
    assert (len(seen["run"]), len(seen["gate"])) == (2, 1)      # + MKCTX1's context fallback leg
    assert sorted(os.listdir(os.path.join(env["d"], "gpu"))) == ["boundary", "fallback", "fallback_context"]


# ---------------------------------------------------------------------------------------------------------------
# vLLM target_verify generation tv1 (OLD test_vllm_tv_handback)
# ---------------------------------------------------------------------------------------------------------------

def _variant(e, verify=None, name="var"):
    notes = []
    dst = os.path.join(e["d"], name, "task")
    q = (verify or {}).get("q_per_req")
    widths = sorted({r * q for r in verify["num_reqs"]}) if verify else [1]
    HC.build_variant(e["task"], os.path.join(e["task"], "kernel_src"), dst, widths, [1024], notes=notes,
                     verify=verify)
    return dst, FX.r(os.path.join(dst, "meta.json")), notes


@pytest.mark.parametrize("qv", [4, 2])
def test_tv1_other_q_variant_marker_and_facts_rewrite(env, qv):
    make_verify(env, 3, tv=True)
    frozen = _vfacts(env["task"])
    frozen_meta = FX.r(os.path.join(env["task"], "meta.json"))
    dst, vm, notes = _variant(env, {"q_per_req": qv, "num_reqs": [1]}, name=f"v{qv}")
    assert vm["vllm_tv"]["variant"] == {"of": os.path.abspath(env["task"]), "phases": ["target_verify"],
                                        "frozen_q": 3, "q": qv}
    assert "speculative_config" not in vm["regime"]["engine"]                   # dropped at another Q
    b = _vfacts(dst)
    assert (b["q_per_req"], b["max_decode_query_len"], b["gamma"], b["spec_steps"]) == (qv, qv, qv - 1,
                                                                                        frozen["spec_steps"])
    assert b["speculative_config_source"] == "vehicle"
    lb, flb = b["layer_builders"], frozen["layer_builders"]
    idx, mla = "self_attn.indexer.k_cache", "self_attn.attn"
    assert (lb[idx][0]["decode_threshold"], lb[idx][0]["num_speculative_tokens"]) == (qv, qv - 1)
    assert lb[mla][0]["reorder_batch_threshold"] == qv
    assert lb["self_attn.extra_cache"] == flb["self_attn.extra_cache"]          # Q-independent kept
    assert b["prefix_builders"]["model.layers.0.self_attn.indexer.k_cache"][0]["decode_threshold"] == qv
    for k in ("cls", "segm_rows", "varlen_decode_qlen"):
        assert lb[mla][0][k] == flb[mla][0][k]
    ch = b["source"]["handback_variant"]["changed"]
    for k in ("q_per_req", "max_decode_query_len", "gamma", "speculative_config_source",
              f"layer_builders.{idx}[0].decode_threshold", f"layer_builders.{idx}[0].num_speculative_tokens",
              f"layer_builders.{mla}[0].reorder_batch_threshold",
              "prefix_builders.model.layers.0.self_attn.indexer.k_cache[0].decode_threshold"):
        assert k in ch, k
    assert "spec_steps" not in ch
    assert not [c for c in ch if "extra_cache" in c]
    assert b["source"]["handback_variant"]["frozen_q_per_req"] == 3
    assert HC.variant_admission_problems(dst) == []                  # the variant's own declaration is consistent
    assert [n for n in notes if "facts/verify.json rewritten" in n]
    assert _vfacts(env["task"]) == frozen
    assert FX.r(os.path.join(env["task"], "meta.json")) == frozen_meta


def test_tv1_same_q_variant_keeps_the_captured_values(env):
    make_verify(env, 3, tv=True)
    dst, vm, _ = _variant(env, {"q_per_req": 3, "num_reqs": [1, 4]})
    assert vm["vllm_tv"]["variant"]["q"] == 3
    assert "speculative_config" in vm["regime"]["engine"]
    b, f = _vfacts(dst), _vfacts(env["task"])
    for k in ("max_decode_query_len", "speculative_config_source", "layer_builders", "prefix_builders", "gamma"):
        assert b[k] == f[k]
    assert HC.variant_admission_problems(dst) == []


def test_tv1_a_bad_capture_stays_refused(env):
    """The rewrite does not launder the capture: a frozen-Q no-spec builder (reorder 1) stays refused."""
    body = tv_worker(3)
    body["layer_builders"]["self_attn.attn"][0]["reorder_batch_threshold"] = 1
    make_verify(env, 3, tv=True, body=body)
    dst, vm, _ = _variant(env, {"q_per_req": 4, "num_reqs": [1]})
    assert any("reorder_batch_threshold 1 < Q 4" in p for p in HC.variant_admission_problems(dst))
    r, seen = run_gpu(env)
    assert any("is not an admissible target_verify task" in p and "reorder_batch_threshold 1" in p
               for p in r["problems"]), r["problems"]
    assert seen == {"run": [], "gate": []}                         # no GPU leg runs an inadmissible variant


def test_tv1_decode_variant(env):
    make_verify(env, 3, tv=True)
    frozen = _vfacts(env["task"])
    dst, vm, _ = _variant(env, None)
    assert vm["mt"]["phases"] == ["decode"] and "verify" not in vm["mt"]
    assert vm["vllm_tv"]["variant"] == {"of": os.path.abspath(env["task"]), "phases": ["decode"], "frozen_q": 3,
                                        "q": 3}
    assert vm["regime"]["engine"]["speculative_config"]["num_speculative_tokens"] == 2          # kept
    assert _vfacts(dst) == frozen                    # the frozen facts kept as evidence
    assert UM.vllm_tv_decode_variant(vm)


def test_tv1_full_gpu_check(env):
    make_verify(env, 3, tv=True)
    r, seen = run_gpu(env)
    assert r["problems"] == [], r["problems"]
    assert (len(seen["run"]), len(seen["gate"])) == (4, 2)      # + MKCTX1's context fallback leg
    for leg in r["fallback"]["verify"] + r["boundary"]["verify"]:
        vm = FX.r(os.path.join(leg["task"], "meta.json"))
        assert vm["vllm_tv"]["variant"]["q"] == leg["q_per_req"]


def test_plain_task_variant_unchanged(env):
    """A task without meta.vllm_tv: no marker, the old (SGLang-style) facts rewrite."""
    make_verify(env, 3)
    frozen = _vfacts(env["task"])
    dst, vm, _ = _variant(env, {"q_per_req": 4, "num_reqs": [1]}, name="plain")
    assert "vllm_tv" not in vm
    b = _vfacts(dst)
    assert b["source"]["handback_variant"]["changed"] == ["q_per_req", "draft_token_num", "num_reqs", "widths",
                                                          "source.meta_mt_verify"]
    assert "max_decode_query_len" not in b and frozen["q_per_req"] == 3
    d2, vm2, _ = _variant(env, None, name="plain_dec")
    assert "vllm_tv" not in vm2


def test_vllm_tv_marker_helper():
    m = {"mt": {"phases": ["decode"]}}
    assert HC.vllm_tv_variant(copy.deepcopy(m), "/t", 3) == m
    m2 = {"mt": {"phases": ["decode"]}, "vllm_tv": {"generation": "tv0"}}
    assert HC.vllm_tv_variant(copy.deepcopy(m2), "/t", 3) == m2
    m3 = {"mt": {"phases": ["decode"]}, "vllm_tv": {"generation": "tv1"}}
    assert HC.vllm_tv_variant(copy.deepcopy(m3), "/t", None) == m3
    assert HC.vllm_tv_variant(copy.deepcopy(m3), "/t", 4)["vllm_tv"]["variant"] == \
        {"of": "/t", "phases": ["decode"], "frozen_q": 4, "q": 4}


def test_vllm_tv_constants_match_the_task_hooks():
    """== the vendored hooks' names (facts_writer VLLM_TV_META_KEY / VLLM_TV_GENERATION and its ``.get("variant")``
    read; OLD cases_vllm_tv.META_KEY / GEN / META_VARIANT, which the T26 task's hooks/cases_vllm_tv.py carries)."""
    p = os.path.join(FX.GEAK, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer", "examples",
                     "shared", "hooks", "facts_writer.py")
    text = open(p).read()
    assert f'VLLM_TV_META_KEY = "{HC.VLLM_TV_META_KEY}"' in text
    assert f'VLLM_TV_GENERATION = "{HC.VLLM_TV_GENERATION}"' in text
    assert f'[VLLM_TV_META_KEY].get("{HC.VLLM_TV_VARIANT}")' in text


def test_ported_tv_rules_equal_the_task_hooks_copy():
    """handback_lib's vllm_tv_problems / vllm_source_problems / verify_body are the facts_writer bodies the tasks vendor
    (both from OLD facts.py @044c6464): same source modulo the module-local name changes."""
    import inspect
    import re
    p = os.path.join(FX.GEAK, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer", "examples",
                     "shared", "hooks", "facts_writer.py")
    text = open(p).read()

    def body(src, name):
        m = re.search(r"^def %s\(.*?(?=^\S)" % name, src, re.S | re.M)
        return m.group(0).rstrip()

    def norm(s):
        s = s.replace("_mt().mt_of(", "mt_of(").replace("_mt().DECODE", "DECODE").replace("_fw_name(", "fw_name(")
        s = s.replace("M = _mt()\n", "").replace("M.mt_of(", "mt_of(").replace("M.VERIFY", "VERIFY")
        s = s.replace('"schema": SCHEMA', '"schema": FACTS_SCHEMA')
        s = s.replace("_verify_grid(meta)", '[e for e in deploy_grid(meta) if e["phase"] == VERIFY]')
        return [ln.strip() for ln in s.splitlines() if ln.strip()]
    for n in ("vllm_tv_problems", "vllm_source_problems", "vllm_fold", "vllm_tv_declared", "vllm_tv_decode_variant",
              "verify_body"):
        assert norm(body(text, n)) == [ln.strip() for ln in inspect.getsource(getattr(UM, n)).splitlines()
                                       if ln.strip()], n


# ---------------------------------------------------------------------------------------------------------------
# refusals: what the variants never launder
# ---------------------------------------------------------------------------------------------------------------

def test_variant_keeps_a_bad_capture_refused(env):
    """OLD test_variant_keeps_a_bad_capture_refused: a topk 2 capture stays refused in the variant; gpu_check then
    runs no GPU leg."""
    body = worker(7, "DSPARK")
    body["topk"] = 2
    make_verify(env, 7, num_reqs=(1, 2, 4), body=body)
    r, seen = run_gpu(env)
    assert any("not an admissible target_verify task" in p and "topk 2" in p for p in r["problems"]), r["problems"]
    assert seen == {"run": [], "gate": []}


def test_variant_without_verify_facts_is_refused(env):
    make_verify(env, 3)
    os.remove(os.path.join(env["task"], "facts", "verify.json"))
    _integrity(env["task"]).pin(env["task"], ["cases.json", "layer_hooks.py", "facts", "mk_ut", "unittest.py"])
    r, seen = run_gpu(env)
    assert any("facts/verify.json missing" in p for p in r["problems"]), r["problems"]
    assert seen == {"run": [], "gate": []}


def test_admission_that_cannot_run_admits_nothing(env, monkeypatch):
    make_verify(env, 3)

    def broken(name):
        raise ImportError("no KUT judge here")
    monkeypatch.setattr(HC, "_kut", broken)
    r, seen = run_gpu(env)
    assert any("could not run" in p for p in r["problems"]), r["problems"]
    assert seen == {"run": [], "gate": []}


def test_tv2_verify_variant_refused(env):
    make_verify(env, 3)
    m = FX.r(os.path.join(env["task"], "meta.json"))
    m["vllm_tv2"] = {"generation": "tv2"}
    os.remove(os.path.join(env["task"], "meta.json"))
    FX.w(os.path.join(env["task"], "meta.json"), m)
    with pytest.raises(ValueError, match="tv2"):
        _variant(env, {"q_per_req": 3, "num_reqs": [1]})


def test_variant_case_problems():
    meta = {"context_buckets": [1024], "widths": [4],
            "mt": {"schema": "mk.mt/1", "phases": ["target_verify"],
                   "verify": {"q_per_req": 4, "num_reqs": [1], "topk": 1, "ragged": "static", "algorithm": "mtp"}}}
    good = {"layer_cases": [UM.make_case("target_verify", 1, 4, [1024], steps=7, seeds=[1])]}
    assert HC.variant_case_problems(good, meta) == []
    bad = {"layer_cases": [UM.make_case("target_verify", 2, 4, [1024, 1024], steps=7, seeds=[1])]}
    assert HC.variant_case_problems(bad, meta)
    dec = {"layer_cases": [UM.make_case("decode", 4, 1, [1024] * 4, steps=7, seeds=[1])]}
    assert HC.variant_case_problems(dec, meta)


@pytest.mark.parametrize("steps", [1, 2])
def test_verify_variant_with_too_few_steps_is_refused(env, steps):
    """Review finding (MKMTP): the variant's cases copy ``steps`` from the frozen verify case; OLD's ut_manifest.problems
    refused a variant whose timing cases run < 4 steps (the sequence check) or a sig with < EAGER_PER_SIG steps, so
    no fallback / boundary verify leg runs a 1-2 step sequence. The frozen task itself passes (its decode cases have
    7 steps), so only the variant check can catch it."""
    make_verify(env, 3)
    mp = os.path.join(env["task"], "cases.json")
    man = FX.r(mp)
    for c in man["layer_cases"]:
        if c["regime"] == "target_verify":
            c["steps"] = steps
    os.remove(mp)
    FX.w(mp, man)
    _integrity(env["task"]).pin(env["task"], ["cases.json", "layer_hooks.py", "facts", "mk_ut", "unittest.py"])
    if steps >= 2:      # the frozen manifest passes the UT rules (steps 1 is refused there already)
        assert HC._kut("ut_gates").ut_manifest_problems(FX.r(mp), FX.r(os.path.join(env["task"], "meta.json"))) == []
    r, seen = run_gpu(env)
    assert any("could not build the variant tasks" in p and "4+ consecutive steps" in p for p in r["problems"]), \
        r["problems"]
    assert seen == {"run": [], "gate": []}

