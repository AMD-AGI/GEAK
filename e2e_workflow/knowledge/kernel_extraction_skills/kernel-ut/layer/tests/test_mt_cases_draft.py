"""MKDRAFT step 2: the drafter case model (mk.mt/2, phases draft_extend / draft_decode) in mt_cases.py.

Every test here fails on the mt_cases.py of 5d284286 (no draft phase there) except the target-equivalence ones,
which guard that target tasks (mk.mt/1 and no mt) are judged exactly as by OLD's mt_cases.py."""
import importlib.util
import inspect
import itertools
import os

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# MKDRAFT2: only the judge copy (vendored into every task as mk_ut/mt_cases.py) carries the drafter model; the hooks
# copy is part of the GPU-proven hooks package and keeps its proven bytes (test_hooks_copy_has_no_drafter_code)
COPIES = {"judge": os.path.join(LAYER, "judge", "mt_cases.py")}
HOOKS_COPY = os.path.join(LAYER, "examples", "shared", "hooks", "mt_cases.py")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module", params=sorted(COPIES))
def M(request):
    return _load(COPIES[request.param], f"_mtc_draft_{request.param}")


def _spec(**kw):
    s = {"phases": ["draft_extend", "draft_decode"], "q_per_req": 6, "draft_chain": 4, "draft_num_reqs": [1, 4],
         "draft_contexts": [1024, 8192], "draft_ctx_mix": [[1024, 8192, 2048, 4096]],
         "draft_seed": {"reuse": True, "width": 2048}, "speculative": {"algorithm": "EAGLE", "topk": 1}}
    s.update(kw)
    return {k: v for k, v in s.items() if v is not None}


def _meta(M, **kw):
    mt = M.mt_meta(_spec(**kw))
    meta = {"context_buckets": [1024, 8192], "mt": mt}
    meta["widths"] = sorted({e["T"] for e in M.deploy_grid(meta)})
    return meta


# ------------------------------------------------------------------------------------------------ sigs / cases

def test_draft_sigs_round_trip(M):
    for ph, R, Q, cl, want in (("draft_extend", 4, 6, [8192] * 4, "de_r4q6_ctx8192"),
                               ("draft_extend", 4, 6, [1024, 8192, 2048, 4096], "de_r4q6_ctx8192_mix"),
                               ("draft_decode", 1, 1, [1024], "dd_r1_ctx1024"),
                               ("draft_decode", 4, 1, [1024, 8192, 2048, 4096], "dd_r4_ctx8192_mix")):
        assert M.sig_for(ph, R, Q, cl) == want
        p = M.parse_sig(want)
        assert (p["phase"], p["R"], p["Q"], p["T"], p["ctx"]) == (ph, R, Q, R * Q, max(cl))
        c = M.make_case(ph, R, Q, cl, steps=2, seeds=[0])
        assert "ctx" not in c and c["regime"] == ph and c["width"] == R * Q and c["ctx_list"] == cl
        assert M.case_problems(c) == []
        assert M.is_mt_case(c)
    assert M.parse_sig("dd_r4_ctx1024_x1")["tag"] == "x1"


def test_draft_decode_and_decode_sigs_differ(M):
    assert M.sig_for("decode", 4, 1, [1024] * 4) != M.sig_for("draft_decode", 4, 1, [1024] * 4)


@pytest.mark.parametrize("case,why", [
    ({"sig": "dd_r4_ctx1024", "regime": "draft_decode", "width": 8, "num_reqs": 4, "q_per_req": 2,
      "ctx_list": [1024] * 4, "steps": 1, "seeds": [0]}, "q_per_req 1"),
    ({"sig": "de_r4q1_ctx1024", "regime": "draft_extend", "width": 4, "num_reqs": 4, "q_per_req": 1,
      "ctx_list": [1024] * 4, "steps": 1, "seeds": [0]}, ">= 2"),
    ({"sig": "dd_r1_ctx1024", "regime": "draft_decode", "width": 1, "ctx": 1024, "steps": 1, "seeds": [0]},
     "MT form"),
    ({"sig": "w4_ctx1024", "regime": "draft_decode", "width": 4, "num_reqs": 4, "q_per_req": 1,
      "ctx_list": [1024] * 4, "steps": 1, "seeds": [0]}, "does not match its shape"),
    ({"sig": "de_r4q6_ctx1024", "regime": "decode", "width": 4, "ctx": 1024, "steps": 1, "seeds": [0]},
     "does not match its shape"),
])
def test_bad_draft_cases_refused(M, case, why):
    probs = M.case_problems(case)
    assert probs and any(why in p for p in probs), probs


def test_bad_draft_sigs_refused(M):
    with pytest.raises(M.CaseError):
        M.sig_for("draft_extend", 4, 1, [1024] * 4)
    with pytest.raises(M.CaseError):
        M.sig_for("draft_decode", 4, 2, [1024] * 4)
    with pytest.raises(M.CaseError):
        M.sig_for("draft", 4, 1, [1024] * 4)


# ------------------------------------------------------------------------------------------------ meta (mk.mt/2)

def test_draft_mt_meta(M):
    mt = M.mt_meta(_spec())
    assert mt == {"schema": "mk.mt/2", "phases": ["draft_extend", "draft_decode"],
                  "draft": {"algorithm": "EAGLE", "q_per_req": 6, "chain": 4, "topk": 1, "ragged": "static",
                            "num_reqs": [1, 4], "ctx_mix": [[1024, 8192, 2048, 4096]], "context_buckets": [1024, 8192],
                            "accept_patterns": ["all", "one"], "seed": {"reuse": True, "width": 2048}}}
    # phase order normalised, one phase alone allowed
    assert M.mt_meta(_spec(phases=["draft_decode", "draft_extend"]))["phases"] == ["draft_extend", "draft_decode"]
    assert M.mt_meta(_spec(phases=["draft_decode"]))["phases"] == ["draft_decode"]
    assert M.mt_meta(_spec(draft_seed={"reuse": False, "width": None}))["draft"]["seed"] == {"reuse": False,
                                                                                          "width": None}


@pytest.mark.parametrize("kw,why", [
    ({"phases": ["decode", "draft_decode"]}, "separate task"),
    ({"phases": ["target_verify", "draft_extend"]}, "separate task"),
    ({"phases": ["draft_extend", "draft_extend"]}, "at most once"),
    ({"phases": []}, "at most once"),
    ({"q_per_req": None}, "needs q_per_req"),
    ({"q_per_req": 1}, "< 2"),
    ({"draft_chain": None}, "needs draft_chain"),
    ({"draft_chain": 0}, "< 1"),
    ({"speculative": {"topk": 2}}, "chain drafts"),
    ({"speculative": {"topk": 1, "num_draft_tokens": 5}}, "!= speculative num_draft_tokens"),
    ({"speculative": {"topk": 1, "ragged": "compact"}}, "ragged"),
    ({"draft_num_reqs": None, "draft_ctx_mix": None}, "needs draft_num_reqs"),
    ({"draft_num_reqs": [4, 4]}, "distinct"),
    ({"draft_seed": None}, "draft_seed"),
    ({"draft_seed": {"reuse": "yes", "width": 2048}}, "draft_seed"),
    ({"draft_seed": {"reuse": True}}, "width"),
    ({"draft_seed": {"reuse": False, "width": 2048}}, "without seed reuse"),
    ({"draft_accept_patterns": ["all", "two"]}, "accept_patterns"),
    ({"draft_accept_patterns": []}, "accept_patterns"),
    ({"verify_num_reqs": [1]}, "target-task key"),
    ({"ctx_mix": [[1, 2]]}, "target-task key"),
])
def test_draft_mt_meta_refusals(M, kw, why):
    with pytest.raises(M.CaseError, match=why.replace("(", r"\(").replace("[", r"\[")):
        M.mt_meta(_spec(**kw))


def test_draft_keys_without_draft_phase_refused(M):
    with pytest.raises(M.CaseError, match="separate task"):
        M.mt_meta({"phases": ["decode"], "draft_chain": 4})


def test_draft_deploy_grid_and_support(M):
    meta = _meta(M)
    grid = M.deploy_grid(meta)
    assert [e["sig"] for e in grid] == [
        "de_r1q6_ctx1024", "de_r1q6_ctx8192", "de_r4q6_ctx1024", "de_r4q6_ctx8192", "de_r4q6_ctx8192_mix",
        "dd_r1_ctx1024", "dd_r1_ctx8192", "dd_r4_ctx1024", "dd_r4_ctx8192", "dd_r4_ctx8192_mix"]
    assert M.support_cases(meta) == [
        {"phase": "draft_extend", "width": 6, "q_per_req": 6}, {"phase": "draft_extend", "width": 24, "q_per_req": 6},
        {"phase": "draft_decode", "width": 1, "q_per_req": 1}, {"phase": "draft_decode", "width": 4, "q_per_req": 1}]
    assert M.grid_widths(meta, "draft_decode") == [1, 4]
    assert M.meta_problems(meta) == []
    assert M.is_draft_meta(meta) and M.is_mt(meta)
    assert M.phases_of(meta) == ["draft_extend", "draft_decode"]


def test_draft_grid_exact_cases(M):
    meta = _meta(M, draft_num_reqs=None, draft_contexts=None, draft_cases=[[1, 1024], [4, 8192]], draft_ctx_mix=None)
    assert [e["sig"] for e in M.deploy_grid(meta)] == ["de_r1q6_ctx1024", "de_r4q6_ctx8192", "dd_r1_ctx1024",
                                                      "dd_r4_ctx8192"]
    assert M.meta_problems(meta) == []


@pytest.mark.parametrize("mutate,why", [
    (lambda m: m["mt"].__setitem__("schema", "mk.mt/1"), "mk.mt/2"),
    (lambda m: m["mt"].__setitem__("phases", ["decode", "draft_decode"]), "separate task"),
    (lambda m: m["mt"].__setitem__("verify", {"q_per_req": 6, "num_reqs": [1]}), "separate task"),
    (lambda m: m.__setitem__("widths", [1, 4]), "draft widths"),
    (lambda m: m["mt"]["draft"].__setitem__("topk", 2), "chain drafts"),
    (lambda m: m["mt"]["draft"].__setitem__("seed", {"reuse": True, "width": None}), "width"),
    (lambda m: m["mt"].pop("draft"), "without meta.mt.draft"),
])
def test_draft_meta_problems(M, mutate, why):
    meta = _meta(M)
    mutate(meta)
    probs = M.meta_problems(meta)
    assert probs and any(why in p for p in probs), probs


def test_target_meta_with_draft_phase_is_not_mk_mt1(M):
    """A mk.mt/1 meta (target) never admits a draft phase: meta_problems names it."""
    meta = {"widths": [1], "context_buckets": [1024], "mt": {"schema": "mk.mt/1", "phases": ["decode", "draft_decode"]}}
    probs = M.meta_problems(meta)
    assert probs and any("mk.mt/2" in p or "separate task" in p for p in probs), probs


# ------------------------------------------------------------------------------------------------ step layout

def test_draft_step_layout(M):
    lay = M.draft_step_layout([100, 200], 3, 2, [100, 200], [3, 1])
    ext, d1, d2 = lay["subs"]
    assert ext["phase"] == "draft_extend" and ext["T"] == 6
    assert ext["positions"] == [100, 101, 102, 200, 201, 202]
    assert ext["select"] == [2, 3]
    assert d1["phase"] == "draft_decode" and d1["positions"] == [103, 201] and d1["T"] == 2
    assert d2["positions"] == [104, 202] and d2["seq_lens"] == [105, 203]
    assert lay["next_prefix"] == [103, 201]
    assert M.accept_of("all", 2, 3) == [3, 3] and M.accept_of("one", 2, 3) == [1, 1]
    for bad in (dict(accept=[4, 1]), dict(accept=[0, 1]), dict(Q=1), dict(chain=0), dict(rule="prefix_rows")):
        kw = dict(ctx_list=[100, 200], Q=3, chain=2, cycle_prefix=[100, 200], accept=[3, 1])
        kw.update(bad)
        with pytest.raises(M.CaseError):
            M.draft_step_layout(**kw)


# ------------------------------------------------------------------------------------------------ copies in sync

DRAFT_DEFS = ("draft_mt_meta", "draft_meta_problems", "draft_step_layout", "accept_of", "is_draft_meta", "case_shape",
              "sig_for", "parse_sig", "make_case", "deploy_grid", "support_cases", "meta_problems", "mt_meta")


def test_hooks_copy_has_no_drafter_code():
    """The proven hooks copy is not touched by the drafter (a new target task vendors the proven bytes)."""
    b = _load(HOOKS_COPY, "_mtc_hooks_copy")
    assert not hasattr(b, "DRAFT_PHASES") and not hasattr(b, "draft_step_layout")
    assert "de_r" not in b.SIG_RE.pattern


# ------------------------------------------------------------------------------------------------ target equivalence

def _target_metas():
    yield {"widths": [1, 4, 8], "context_buckets": [1024, 8192]}
    yield {"widths": [4], "context_buckets": [2048], "mt": {"schema": "mk.mt/1", "phases": ["decode"],
                                                              "ctx_mix": [[1024, 8192, 2048, 4096]]}}
    yield {"widths": [1, 4], "context_buckets": [1024, 8192],
           "mt": {"schema": "mk.mt/1", "phases": ["decode", "target_verify"],
                  "verify": {"q_per_req": 6, "num_reqs": [1, 4], "algorithm": "EAGLE", "topk": 1, "ragged": "static",
                             "ctx_mix": [[1024, 8192, 2048, 4096]]}}}
    yield {"widths": [6, 24], "context_buckets": [1024],
           "mt": {"schema": "mk.mt/1", "phases": ["target_verify"],
                  "verify": {"q_per_req": 6, "num_reqs": [1, 4], "cases": [[1, 1024], [4, 1024]], "topk": 1,
                             "ragged": "static", "algorithm": ""}}}
    yield {"widths": [4], "context_buckets": [1024], "mt": {"schema": "mk.mt/9", "phases": ["decode"]}}
    yield {"widths": [4], "context_buckets": [1024], "mt": {"schema": "mk.mt/1", "phases": ["prefill"]}}


def test_target_tasks_unchanged_vs_old(old_tree):
    """Target metas, specs, cases and sigs: the new module answers exactly as OLD's mt_cases.py (044c6464)."""
    old = _load(os.path.join(old_tree, "kernel_workflow", "layer", "scripts", "mt_cases.py"), "_mtc_old")
    for path in COPIES.values():
        new = _load(path, "_mtc_new_eq")

        def call(m, f, *a, **kw):
            try:
                return ("ok", getattr(m, f)(*a, **kw))
            except Exception as exc:     # same exception type and text
                return (type(exc).__name__, str(exc))
        for meta in _target_metas():
            for f in ("deploy_grid", "support_cases", "meta_problems", "phases_of", "is_mt", "grid_widths"):
                assert call(new, f, meta) == call(old, f, meta), (f, meta)
        for spec in ({"phases": ["decode"], "ctx_mix": [[1, 2]]}, {"phases": ["decode", "target_verify"],
                     "q_per_req": 3, "verify_num_reqs": [1, 4]}, {"phases": ["prefill"]}, {}, {"widths": [1]},
                     {"phases": ["target_verify"], "q_per_req": 1, "verify_num_reqs": [1]}):
            assert call(new, "mt_meta", spec) == call(old, "mt_meta", spec), spec
        sigs = ["w4_ctx1024", "w4_ctx1024_mix", "tv_r4q6_ctx8192", "tv_r1q3_ctx1_mix_x", "x_ctx1", "", None]
        for s in sigs:
            assert call(new, "parse_sig", s) == call(old, "parse_sig", s), s
        for ph, R, Q, cl in itertools.product(("decode", "target_verify", None, "prefill"), (1, 4), (1, 3),
                                              ([1024], [1024, 8192, 2048, 4096])):
            if len(cl) != R:
                continue
            assert call(new, "sig_for", ph, R, Q, cl) == call(old, "sig_for", ph, R, Q, cl)
            r = call(old, "make_case", ph, R, Q, cl, steps=2, seeds=[0, 1])
            assert call(new, "make_case", ph, R, Q, cl, steps=2, seeds=[0, 1]) == r
            if r[0] == "ok":
                for f in ("case_problems", "case_shape", "is_mt_case"):
                    assert call(new, f, r[1]) == call(old, f, r[1]), (f, r[1])
        for case in ({"sig": "w4_ctx1", "regime": "draft", "width": 4, "ctx": 1},
                     {"sig": "w4_ctx1", "regime": "prefill", "width": 4, "ctx": 1},
                     {"sig": "w4_ctx1", "width": 4, "ctx": 1, "q_per_req": 2}):
            assert call(new, "case_problems", case) == call(old, "case_problems", case), case
