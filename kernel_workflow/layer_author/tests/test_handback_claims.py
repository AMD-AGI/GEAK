"""MKHAND1: the hand-back gate refuses a support claim that nothing enforces (CPU; hb_fixture's toy task).

Each test is one way a passing hand-back used to run wrongly or not at all in a real deployment:
- no run-time claims at all (the six accepted rows: T03 layer 2, T11 context > 8192);
- an adapter that reads the call before the claims decide / ignores the context reader / admits every layer;
- a bind that does not reach the layers (T15) or reaches unclaimed / draft layers;
- a layer set wider than what the adapter claims, or a claim outside the frozen group."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
TOOLS = os.path.join(os.path.dirname(HERE), "skills", "layer-optimize", "tools")
sys.path.insert(0, TOOLS)

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402
import pack_handback as PK  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(HC, "run_model_build", FX.fake_build)
    monkeypatch.setattr(HC, "reference_reader", lambda fw: FX.READER)   # MKHAND1: the toy reader
    try:
        import contract_finish  # noqa: F401
        has_cf = hasattr(contract_finish, "load_refusals")
    except ImportError:
        has_cf = False
    if not has_cf:
        monkeypatch.setattr(HC, "_load_refusals", FX.load_refusals)
    task = FX.make_task(str(tmp_path))
    work, sha = FX.make_work(str(tmp_path), task, tree_sha=HC.FG.tree_sha)
    return {"task": task, "work": work, "sha": sha, "out": os.path.join(work, "handback"),
            "contract": os.path.join(work, "contract"), "ks": os.path.join(work, "direct", "installed", "kernel_src")}


def _reseed(e, adapter=None, bind=None, extra_files=None):
    """Replace the accepted kernel_src (and its direct verdict's sha) with a variant."""
    FX.kernel_src(e["ks"], adapter=adapter)
    if bind is not None:
        FX.w(os.path.join(e["ks"], "mk_bind.json"), bind)
    for rel, text in (extra_files or {}).items():
        FX.w(os.path.join(e["ks"], rel), text)
    p = os.path.join(e["work"], "verdict", "direct.json")
    d = FX.r(p)
    d["kernel_src_sha"] = HC.FG.tree_sha(e["ks"])
    FX.w(p, d)


def _check(e, **kw):
    p = os.path.join(e["work"], "verdict", "direct.json")
    return HC.check(e["out"], e["task"], contract=e["contract"], accepting=FX.r(p), accepting_sha=HC._sha(p), **kw)


def _packed_check(e, **kw):
    r = PK.pack(e["task"], e["work"], e["out"])
    assert r["ok"], r["problems"]
    return _check(e, **kw)


def _has(c, text):
    return any(text in p for p in c["problems"])


def test_claims_pass_and_drive_is_real(env):
    c = _packed_check(env)
    assert c["ok"], c["problems"]
    cs = c["claims_drive"]["cases"]
    for k in HC.CLAIMS_REFUSE_CASES:
        assert cs[k]["native"] == 1 and cs[k]["guard"] == 0 and not cs[k]["touched"], (k, cs[k])
    assert cs["claimed_in_range"]["claims_ok"] and cs["claimed_in_range"]["guard"] == 1
    assert cs["claimed_capture_in_bound"]["claims_ok"]
    assert (cs["built_claimed"]["class"], cs["built_unclaimed"]["class"], cs["built_other_prefix"]["class"]) == \
        ("mk", "base", "base")


def test_no_claims_is_a_fail(env):
    """The six accepted hand-backs' form: support.json claims layers / max_context, nothing enforces them."""
    _reseed(env, adapter=FX.ADAPTER_NO_CLAIMS)
    c = _packed_check(env)
    assert not c["ok"]
    assert _has(c, "but nothing enforces them at run time")


def test_missing_runtime_and_bind(env):
    _reseed(env)
    os.remove(os.path.join(env["ks"], "mk_bind.json"))
    os.remove(os.path.join(env["ks"], "mk_runtime", "claims.py"))
    p = os.path.join(env["work"], "verdict", "direct.json")
    FX.w(p, dict(FX.r(p), kernel_src_sha=HC.FG.tree_sha(env["ks"])))
    c = _packed_check(env)
    assert _has(c, "mk_bind.json missing")
    assert _has(c, "kernel_src/mk_runtime/claims.py missing")


def test_stale_runtime_copy(env):
    _reseed(env, extra_files={"mk_runtime/claims.py": "# an older claims.py\n"})
    assert _has(_packed_check(env), "is not the judge's runtime copy")


def test_context_reader_ignored(env):
    """An adapter that hands the claims its own context (always 0) instead of reading the call: the drive's
    context-above and capture cases are admitted -> FAIL (T11's silent clamp)."""
    a = FX.ADAPTER.replace("lambda: mk_views(self, x)",
                           "lambda: (mk_views(self, x)[0], {'ctx': 0, 'ctx_bound': 0, 'problem': None, 'source': 'x'})")
    _reseed(env, adapter=a)
    c = _packed_check(env)
    assert _has(c, "a context above max_context must run native")
    assert _has(c, "deployment bound exceeds max_context must run native")


def test_context_made_up_in_mk_views(env):
    """Review B-2: the constant moved into mk_views (the drive replaces mk_views, so only the AST rule sees it)."""
    a = FX.ADAPTER.replace("    return view_of(x.metadata), context_of(x.metadata, layer._mk_deploy_max)",
                           "    return view_of(x.metadata), {'ctx': 0, 'ctx_bound': 0, 'problem': None, 'source': 'x'}")
    _reseed(env, adapter=a)
    c = _packed_check(env)
    assert _has(c, "does not call the reader's context_of")
    assert _has(c, "'ctx' value made up in the adapter")


def test_context_of_with_a_constant_bound(env):
    a = FX.ADAPTER.replace("context_of(x.metadata, layer._mk_deploy_max)", "context_of(x.metadata, 8193)")
    _reseed(env, adapter=a)
    assert _has(_packed_check(env), "is the only allowed form")


def test_reader_must_be_the_reference(env):
    _reseed(env, extra_files={"mk_step_view.py": open(FX.READER).read().replace(
        "return {\"ctx\": ms,", "return {\"ctx\": 0 * ms,")})
    assert _has(_packed_check(env), "mk_step_view.py context_of is not the reference reader's")


def test_deploy_bound_checked_in_build(env):
    def b(h, m):
        r = FX.fake_build(h, m)
        r["layers"][3]["deploy_max"] = 8193          # hard-coded bound on one Mk layer
        return r
    assert _has(_packed_check(env, build=b), "!= the deployment's maximum context 2051")


def test_identity_index_crosschecked(env):
    def b(h, m):
        r = FX.fake_build(h, m)
        r["layers"][3]["decision"] = [True, "", 7]
        return r
    assert _has(_packed_check(env, build=b), "identity index is not their module path's")


def test_init_signature(env):
    a = FX.ADAPTER.replace("    def __init__(self, *args, **kwargs):\n        super().__init__(*args, **kwargs)",
                           "    def __init__(self, config, prefix=''):\n        super().__init__(config, prefix=prefix)\n        args, kwargs = (config,), {'prefix': prefix}")
    _reseed(env, adapter=a)
    assert _has(_packed_check(env), "must be (self, *args, **kwargs)")


def test_deploy_bound_warning(env):
    c = _packed_check(env, build=lambda h, m: dict(FX.fake_build(h, m), deploy_max=32768))
    assert any("every CUDA graph" in w for w in c["warnings"])


def test_reads_call_before_claims(env):
    a = FX.ADAPTER.replace("        from mk_runtime import claims as mk_claims\n        ok, why",
                           "        _ = x.shape\n        from mk_runtime import claims as mk_claims\n        ok, why")
    _reseed(env, adapter=a)
    c = _packed_check(env)
    assert _has(c, "must run native")


def test_claims_bypassed_for_identity(env):
    """MK_CLAIMS declared, but forward only checks the step (old mk_step.admit): every layer reaches the guard."""
    a = FX.ADAPTER.replace(
        "        ok, why, st = mk_claims.admit(self, MK_CLAIMS, _TOY_CASES, lambda: mk_views(self, x))",
        "        from mk_runtime import step as mk_step\n        ok, why = mk_step.admit(_TOY_CASES, mk_step.step_of(mk_views(self, x)[0]))")
    _reseed(env, adapter=a)
    c = _packed_check(env)
    assert _has(c, "a layer not in support.json layers must run native")
    assert _has(c, "draft model's layer) must run native")


def test_no_demotion(env):
    a = FX.ADAPTER.replace("        mk_claims.bind_layer(self, _Base, MK_CLAIMS)\n", "        mk_claims.admit_layer(self, MK_CLAIMS)  # bind_layer\n")
    _reseed(env, adapter=a)
    c = _packed_check(env)
    assert _has(c, "construction of unclaimed layer gave mk")


def test_claims_differ_from_support(env):
    _reseed(env, adapter=FX.ADAPTER.replace('"max_context": 2050', '"max_context": 4096'))
    c = _packed_check(env)
    assert _has(c, "MK_CLAIMS max_context 4096 != support.json max_context 2050")


def test_num_hidden_layers_checked(env):
    _reseed(env, adapter=FX.ADAPTER.replace('"num_hidden_layers": 8', '"num_hidden_layers": 9'))
    assert _has(_packed_check(env), "num_hidden_layers 9 != the target config's 8")


def test_single_identity_source_warns(env):
    c = _packed_check(env)
    assert any("single source" not in w for w in c["warnings"])
    assert not any("single source" in w for w in c["warnings"])         # toy: layer_id + _mk_prefix


def test_layers_narrowed_by_claims(env):
    """T03's way: the frozen kind group [3, 7], the adapter claims [7] -> support.json layers [7] and a refusal; no
    frozen file edited."""
    _reseed(env, adapter=FX.ADAPTER.replace('"layers": [3, 7]', '"layers": [7]'))
    c = _packed_check(env, build=lambda h, m: FX.fake_build(h, m, impl=[7]))
    assert c["ok"], c["problems"]
    s = FX.r(os.path.join(env["out"], "support.json"))
    assert s["layers"] == [7]
    assert any(r.startswith("layers [3] of the frozen kind group") for r in s["refusals"])


def test_layers_wider_than_frozen(env):
    _reseed(env, adapter=FX.ADAPTER.replace('"layers": [3, 7]', '"layers": [3, 5, 7]'))
    c = _packed_check(env)
    assert _has(c, "MK_CLAIMS layers [5] were never frozen")


def test_support_edit_to_narrow_without_claims_refused(env):
    """Hand-editing support.json layers (the frozen group stays [3, 7]) is still refused: only MK_CLAIMS narrows."""
    PK.pack(env["task"], env["work"], env["out"])
    p = os.path.join(env["out"], "support.json")
    FX.w(p, dict(FX.r(p), layers=[7]))
    assert _has(_check(env), "support.json layers [7] != [3, 7]")


@pytest.mark.parametrize("impl,text", [([], "the Mk class holds layers [] (0)"),            # T15: bind never reached
                                       (list(range(8)), "holds layers [0, 1, 2, 3, 4, 5, 6, 7] (8)"),
                                       ([3], "holds layers [3] (1)")])
def test_model_build_exact(env, impl, text):
    c = _packed_check(env, build=lambda h, m: FX.fake_build(h, m, impl=impl))
    assert _has(c, text)
    assert _has(c, "does not route exactly the claimed layers")


def test_model_build_draft_mk(env):
    def b(h, m):
        r = FX.fake_build(h, m)
        r["draft"] = {"model_class": "toy.Mtp", "layers": [{"index": 0, "path": "model.layers.0", "is_impl": True}]}
        return r
    assert _has(_packed_check(env, build=b), "draft model (toy.Mtp) layers are the Mk class")


def test_model_build_missing_is_a_fail(env):
    c = _packed_check(env, build=lambda h, m: {"error": "no knowledge/framework_views/*/model_build.py matches vllm 0.32"})
    assert _has(c, "the declared bind's reach (exactly the claimed layers become the Mk class) is not shown")


def test_model_build_layer_indices(env):
    """Review m-8: a subset of target-class layers is fine (mixed classes); an index beyond the config is not."""
    assert _packed_check(env, build=lambda h, m: FX.fake_build(h, m, layers=8))["ok"]

    def b(h, m):
        r = FX.fake_build(h, m)
        r["layers"].append(dict(r["layers"][0], index=9, path="model.layers.9", is_impl=False, decision=None))
        return r
    assert _has(_packed_check(env, build=b), "indices beyond config num_hidden_layers 8")


def test_recipe_selection(tmp_path, monkeypatch):
    for d, ver in (("a", "1.0"), ("b", "2.0")):
        FX.w(str(tmp_path / d / "model_build.py"),
             f"def matches(name, version):\n    return name == 'fw' and version == {ver!r}\n")
    monkeypatch.setattr(HC, "MODEL_BUILD_GLOB", str(tmp_path / "*" / "model_build.py"))
    assert HC.model_build_recipe({"name": "fw", "version": "2.0"}).endswith(os.path.join("b", "model_build.py"))
    assert HC.model_build_recipe({"name": "fw", "version": "3.0"}) is None
    assert "no knowledge/framework_views" in HC.run_model_build("/x", {"framework": {"name": "fw", "version": "3"},
                                                                       "candidate_bind": {"target": "a:B"}})["error"]


def test_bind_spec_checked(env):
    _reseed(env, bind=dict(FX.BIND, impl="mk_adapter:Other"))
    assert _has(_packed_check(env), "impl mk_adapter:Other != candidate_bind mk_adapter:MkToyLayer")
    _reseed(env, bind=dict(FX.BIND, sites=[{"kind": "default_arg", "at": "toyfw.m:M.__init__", "param": "c"}]))
    assert _has(_packed_check(env), "sites lack the module_attr site of the target itself")


# MKCTX1: the context functions the gate compares AST for AST include every helper they call (a hand-back must not
# change what the reader reads through a helper the comparison skips)
@pytest.mark.parametrize("reader", ["sglang_v0_5_23/step_view.py", "vllm_v0_32/step_view.py",
                                    "sglang_ca4bedfffa/step_view.py"])      # MKCA4
def test_reader_funcs_cover_the_context_call_closure(reader):
    import ast
    path = os.path.join(os.path.dirname(HERE), "knowledge", "framework_views", reader)
    fns = {n.name: n for n in ast.parse(open(path).read()).body if isinstance(n, ast.FunctionDef)}
    todo, seen = [f for f in ("context_of", "context_len_of", "max_model_len_of") if f in fns], set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += [c.func.id for c in ast.walk(fns[f]) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                 and c.func.id in fns]
    assert seen <= set(HC.READER_FUNCS), sorted(seen - set(HC.READER_FUNCS))


def test_stale_opaque_copy(env):
    """MKCTX1 item 4: mk_runtime/opaque.py runs the claims-first eager forward of a compiled model's layer at every
    call; a hand-back copy that differs (e.g. an op body that skips the claims) is refused like claims.py."""
    _reseed(env, extra_files={"mk_runtime/opaque.py": "# an op that skips the claims\n"})
    assert _has(_packed_check(env), "kernel_src/mk_runtime/opaque.py is not the judge's runtime copy")


def _cases_adapter(cases):
    a = FX.ADAPTER.replace('_TOY_CASES = (("decode", 1, 1), ("decode", 2, 1))    # not MK_CASES: the drafter tests reuse this adapter',
                           f"MK_CASES = {cases!r}")
    a = a.replace("mk_claims.admit(self, MK_CLAIMS, _TOY_CASES,", "mk_claims.admit(self, MK_CLAIMS, MK_CASES,")
    assert "MK_CASES = " in a and "_TOY_CASES" not in a
    return a


def test_claims_drive_verify_only_adapter(env):
    """MKINT1 (review M2): a verify-only adapter (MK_CASES target_verify only, e.g. T07V) is driven with its own
    verify step: refusals still native, the claimed verify step admitted (before: a decode step -> never admitted)."""
    _reseed(env, adapter=_cases_adapter((("target_verify", 8, 2),)))
    c = _packed_check(env)
    cs = c["claims_drive"]["cases"]
    assert cs["claimed_in_range"]["claims_ok"], (cs["claimed_in_range"], c["problems"])
    assert not _has(c, "claims drive:"), c["problems"]
    for k in HC.CLAIMS_REFUSE_CASES:
        assert cs[k]["native"] == 1 and not cs[k]["claims_ok"], (k, cs[k])


def test_claims_drive_every_phase(env):
    """MKINT1 (review M2): an adapter with decode AND target_verify cases is driven on both phases."""
    _reseed(env, adapter=_cases_adapter((("decode", 1, 1), ("target_verify", 8, 2))))
    c = _packed_check(env)
    cs = c["claims_drive"]["cases"]
    assert c["claims_drive"]["phases"] == [["decode", 1, 1], ["target_verify", 8, 2]]
    for k in HC.CLAIMS_REFUSE_CASES + HC.CLAIMS_PASS_CASES:
        assert k in cs and k + "@target_verify" in cs, k
    assert cs["claimed_in_range@target_verify"]["claims_ok"]
    assert not _has(c, "claims drive:"), c["problems"]
