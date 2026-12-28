"""judge/family.py: family lint (F-L1..F-L9), the mini-expression language, resolve_instance, the static family
rules (J-F0/1/2/6/9/10), the hook lint (U-L1..U-L4, U-L6) and the S1.3 offline check over the OLD frozen rows."""
import copy
import glob
import importlib.util
import json
import os
import sys

import pytest

import family as F

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = os.path.join(LAYER, "families")
FIXTURES = os.path.join(LAYER, "tests", "fixtures", "family")
T_ROOT = os.environ.get("MK_T", "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix")
FAMILY_FILES = sorted(p for p in glob.glob(os.path.join(FAMILIES, "*.json")) if not p.endswith("family.schema.json"))


def _fam(name):
    with open(os.path.join(FAMILIES, name + ".json")) as fh:
        return json.load(fh)


def _rules(probs, prefix):
    return [p for p in probs if p.startswith(prefix)]


# ------------------------------------------------------------------------------------------------ family lint

def test_every_family_lints(tmp_path):
    assert len(FAMILY_FILES) == 9          # MKDRAFT-3: + sglang_dsa_draft
    for p in FAMILY_FILES:
        d = F.load_family(p)
        assert d["family"] == os.path.basename(p)[:-5]
        assert F.load_family(p, use_jsonschema=False) == d
        run = tmp_path / "family.json"           # the task's scaffolded byte copy run/family.json
        with open(p, "rb") as fh:
            run.write_bytes(fh.read())
        assert F.load_family(str(run)) == d
        renamed = tmp_path / "other_name.json"
        renamed.write_bytes(run.read_bytes())
        with pytest.raises(F.FamilyError) as ei:
            F.load_family(str(renamed))
        assert any(x.startswith("F-L2") for x in ei.value.problems)


def test_closed_schema_refuses_tol_key(tmp_path):
    d = _fam("decoder_residual_1pool")
    for use_js in (None, False):
        a = copy.deepcopy(d)
        a["compare"]["tol"] = 0.05
        probs = F.lint(a, "decoder_residual_1pool", use_jsonschema=use_js)
        assert any(p.startswith("F-L1: compare:") and "tol" in p for p in probs), probs
        assert any(p.startswith("F-L6: key 'tol'") for p in probs), probs
        b = copy.deepcopy(d)          # an open object of the schema: only F-L6 can see it
        b["frameworks"]["vllm"]["band"] = [0.9, 1.1]
        probs = F.lint(b, "decoder_residual_1pool", use_jsonschema=use_js)
        assert _rules(probs, "F-L6") and not _rules(probs, "F-L1"), probs
        c = copy.deepcopy(d)
        c["negative_controls"]["required_categories"][0]["exempt"] = True
        assert _rules(F.lint(c, "decoder_residual_1pool", use_jsonschema=use_js), "F-L6")
    tmp = copy.deepcopy(d)
    tmp["inputs"]["hidden_states"]["tolerance"] = 1
    path = tmp_path / "decoder_residual_1pool.json"
    path.write_text(json.dumps(tmp))
    with pytest.raises(F.FamilyError) as ei:
        F.load_family(str(path))
    assert any(p.startswith("F-L6") for p in ei.value.problems)
    assert any(p.startswith("F-L1") for p in ei.value.problems)


def test_lint_rules_f_l2_l3_l4_l7_l9():
    d = _fam("sglang_dsa_decoder")
    assert any(p.startswith("F-L2") for p in F.lint(d, "other_name"))
    a = copy.deepcopy(d)
    a["negative_controls"]["controls"][0]["category"] = "diagnostic"
    assert _rules(F.lint(a, "sglang_dsa_decoder"), "F-L3")
    a = copy.deepcopy(d)
    a["negative_controls"]["controls"][0]["target"] = "output:nope"
    assert _rules(F.lint(a, "sglang_dsa_decoder"), "F-L3")
    a = copy.deepcopy(d)
    a["negative_controls"]["required_categories"] = [c for c in a["negative_controls"]["required_categories"]
                                                     if not (isinstance(c, dict) and c["category"].startswith("state:"))]
    assert any("F-L4" in p and "prev_topk_indices" in p for p in F.lint(a, "sglang_dsa_decoder"))
    a = copy.deepcopy(d)
    a["outputs"][1]["compare"]["rule"] = "mined"
    assert _rules(F.lint(a, "sglang_dsa_decoder"), "F-L7")
    a = copy.deepcopy(d)
    a["probe_hints"][0]["carries"] = ["shared_state.nothing"]
    assert _rules(F.lint(a, "sglang_dsa_decoder"), "F-L9")
    a = copy.deepcopy(d)
    a["informativeness"][0]["require"] = "outputs.topk_indices present"
    assert _rules(F.lint(a, "sglang_dsa_decoder"), "F-L5")


def test_record_only_names_signature():
    d = _fam("linear_state_decoder")
    assert not F.lint(d, "linear_state_decoder")
    a = copy.deepcopy(d)
    del a["informativeness"][0]["_status"]
    probs = F.lint(a, "linear_state_decoder")
    assert any(p.startswith("F-L8: informativeness[0]") for p in probs), probs
    b = copy.deepcopy(d)
    b["negative_controls"]["required_categories"][0]["record_only"] = True
    b["negative_controls"]["required_categories"][0]["_src"] = "plan_controls:1284"
    assert any(p.startswith("F-L8: negative_controls.required_categories[0]") for p in
               F.lint(b, "linear_state_decoder"))
    b["negative_controls"]["required_categories"][0]["_src"] = "new, pending S2 (signature S-5)"
    assert not F.lint(b, "linear_state_decoder")


# ------------------------------------------------------------------------------------------------ expressions

ENV = {
    "cfg": {"model_type": "glm_moe_dsa", "index_topk": 2048, "compress_ratios": [0, 4, 128, 4],
            "indexer_types": ["full", "full", "shared", "full"],
            "text_config": {"layer_types": ["full_attention", "linear_attention", "full_attention"]}},
    "facts": {"kv": {"multi_cache": True, "caches": [{"path": "self_attn"}, {"path": "self_attn.indexer.k_cache"}]}},
    "iface": {"tp": 2, "norms": 2, "router": None, "kv_fp8": True,
              "outputs": [{"name": "hidden_states"}, {"name": "topk_indices"}],
              "inputs": {"positions": {"shape": [1], "dtype": "int64"}, "prev_topk_indices": None}},
    "task": {"phases": ["decode", "target_verify"], "steps": 8, "prefix_topk": None},
    "steps": [
        {"index": 0, "phase": "decode", "seq_lens": [1025], "Q": 1, "state_in": {"s": "a"}, "positions": [1024]},
        {"index": 1, "phase": "decode", "seq_lens": [4100], "Q": 1, "state_in": {"s": "b"}, "positions": [127]},
        {"index": 2, "phase": "target_verify", "seq_lens": [9000, 10], "Q": 4, "state_in": {"s": "b"},
         "positions": [5, 6, 7, 8]},
    ],
    "layer_index": 1,
}
EXPRS = [
    ("1 == 1", True), ("'a' != 'b'", True), ("null is null", True), ("iface.router is null", True),
    ("iface.router is not null", False), ("iface.tp > 1", True), ("iface.tp >= 3", False), ("iface.norms <= 2", True),
    ("iface.kv_fp8 == true", True), ("'target_verify' in task.phases", True), ("'prefill' not in task.phases", True),
    ("layer_index == 1", True), ("j == layer_index", True), ("compress_ratio", 4), ("compress_ratio in [4, 128]", True),
    ("index_topk", 2048), ("cfg.indexer_types[j]", "full"), ("cfg.indexer_types[2] == 'shared'", True),
    ("cfg.indexer_types[-1]", "full"), ("cfg.layer_types[j] == 'linear_attention'", True), ("cfg.missing is null", True),
    ("facts.kv.caches.length", 2), ("length(facts.kv.caches)", 2),
    ("facts.kv.caches[1].path matches 'indexer'", True), ("facts.kv.caches[0].path not matches 'indexer'", True),
    ("iface.outputs.topk_indices is not null", True), ("iface.outputs.residual is null", True),
    ("iface.inputs.prev_topk_indices is null", True), ("max(1, 5, 3)", 5), ("min([4, 2, 9])", 2),
    ("max(facts.kv.caches.length, 1)", 2), ("4 * (index_topk + 1)", 8196), ("10 // 3 + 10 % 3", 4), ("-3 + 5", 2),
    ("1.5 * 2", 3.0), ("exists step: max(seq_lens) > index_topk", True), ("every step: min(seq_lens) > 1000", False),
    ("exists step: phase == 'target_verify' and Q == 4", True), ("every ph in task.phases: exists step: phase == ph", True),
    ("every ph in task.phases: exists step: phase == ph and max(seq_lens) >= 4 * (index_topk + 1)", False),
    ("exists step: index >= 1 and state_in.s != steps[0].state_in.s", True),
    ("exists step: exists p in positions: (p + 1) % 128 == 0", True), ("if iface.tp > 1: iface.norms >= 1", True),
    ("if iface.tp > 4: false", True), ("if true: false", False), ("not (iface.tp > 1)", False),
    ("true and not false or false", True), ("iface.tp > 1 and (iface.router is null or iface.norms > 5)", True),
    ("'self' in facts.kv.caches[0].path", True), ("'kv' in facts", True),
    ("every step: phase in ['decode', 'target_verify']", True), ("exists x in []: true", False),
    ("every x in []: false", True), ("iface.router > 1", False), ("task.steps - 1", 7),
    ("min(5, task.steps - 1) - 2", 3), ("task.prefix_topk is not null", False),
    ("if compress_ratio == 128: exists step: false", True),
]


@pytest.mark.parametrize("expr,want", EXPRS)
def test_expr_language(expr, want):
    assert len(EXPRS) >= 40
    got = F.eval_expr(expr, ENV)
    assert got == want and type(got) is type(want), (expr, got)
    assert not F.expr_names_problems(expr)


def test_expr_default_root_and_unknown_names():
    assert F.eval_expr("kv.multi_cache", ENV, "facts") is True
    assert F.eval_expr("indexer_types[j]", ENV, "cfg") == "full"
    assert F.eval_expr("model_type == 'glm_moe_dsa'", ENV, "cfg") is True
    assert F.eval_expr("cli_factor is null or cli_factor == 1", ENV, "cfg") is True
    with pytest.raises(F.ExprError):
        F.eval_expr("foo == 1", ENV)
    assert F.expr_names_problems("outputs.topk_indices is null")
    assert not F.expr_names_problems("outputs.topk_indices is null", root="cfg")
    with pytest.raises(F.ExprError):
        F.eval_expr("iface.tp < 'a'", ENV)


@pytest.mark.parametrize("expr", [
    "__import__('os')", "os.system('ls')", "iface.keys()", "lambda x: x", "x[1+1]", "facts.kv.caches[j+1]",
    "facts.kv['multi_cache']", "facts.kv.caches[index_topk]", "eval('1')", "open('/etc/passwd')", "().__class__",
    "iface.__class__", "(1, 2)", "x if y else z", "[i for i in steps]", "1 < 2 < 3", "a; b", "getattr(x, 'y')",
    "exists step steps", "import os", "a == 1 ==", "max", "exists cfg in steps: true", "exists s: true",
    "'a' + `b`", "x = 1",
])
def test_expr_rejects_python(expr):
    with pytest.raises(F.ExprError):
        F.parse_expr(expr)


# ------------------------------------------------------------------------------------------------ jsonschema fallback

def _mutations(d):
    out = [d]
    a = copy.deepcopy(d)
    del a["call"]
    out.append(a)
    a = copy.deepcopy(d)
    a["unknown_top"] = 1
    out.append(a)
    a = copy.deepcopy(d)
    a["compare"]["form"] = "own"
    out.append(a)
    a = copy.deepcopy(d)
    a["phases_supported"] = "decode"
    out.append(a)
    a = copy.deepcopy(d)
    a["outputs"] = []
    out.append(a)
    a = copy.deepcopy(d)
    a["state"]["kv_pools"][0]["extra_field"] = 1
    a["state"]["kv_pools"][0]["kind"] = "flat"
    out.append(a)
    a = copy.deepcopy(d)
    next(iter(a["inputs"].values()))["draw"] = {"kind": "gauss", "mu": 0}
    out.append(a)
    a = copy.deepcopy(d)
    a["facts_required"] = [{"file": "x.json", "bad": 1}, 3, "no file here"]
    out.append(a)
    a = copy.deepcopy(d)
    a["description"] = "short"
    a["phases_supported"] = ["decode", "decode"]
    out.append(a)
    return out


def test_no_jsonschema_fallback_equivalent(monkeypatch):
    pytest.importorskip("jsonschema")
    schema = F.load_schema()
    n = 0
    for p in FAMILY_FILES:
        with open(p) as fh:
            d = json.load(fh)
        for m in _mutations(d):
            js = F.schema_errors(m, schema, use_jsonschema=True)
            walk = F.schema_errors(m, schema, use_jsonschema=False)
            assert sorted({e[0] for e in js}, key=str) == sorted({e[0] for e in walk}, key=str), (p, js, walk)
            assert bool(js) == bool(walk)
            n += 1
    assert n == 9 * 10          # MKDRAFT-3: 9 families
    monkeypatch.setitem(sys.modules, "jsonschema", None)          # import jsonschema -> ImportError
    for p in FAMILY_FILES:
        with open(p) as fh:
            d = json.load(fh)
        name = os.path.basename(p)[:-5]
        assert F.lint(d, name) == []
        bad = copy.deepcopy(d)
        bad["compare"]["tol"] = 1
        assert _rules(F.lint(bad, name), "F-L1")
    with pytest.raises(ImportError):
        F.schema_errors({}, schema, use_jsonschema=True)


# ------------------------------------------------------------------------------------------------ resolve + J-F rules

def _iface():
    with open(os.path.join(FIXTURES, "iface_decoder_residual_1pool.json")) as fh:
        return json.load(fh)


def test_resolve_instance_good_fixture():
    assert F.resolve_instance(_fam("decoder_residual_1pool"), _iface()) == []


def test_resolve_instance_missing_pool():
    fam = _fam("decoder_residual_1pool")
    a = _iface()
    a["pools"] = []
    probs = F.resolve_instance(fam, a)
    assert any("pool 'attn' declared by the family is not bound" in p for p in probs), probs
    fam2 = _fam("decoder_attn_indexer_2pool")
    b = _iface()
    b["family"] = "decoder_attn_indexer_2pool"
    probs = F.resolve_instance(fam2, b)
    assert any("pool 'index_k' declared by the family is not bound" in p for p in probs), probs
    c = _iface()
    c["pools"].append({"name": "extra", "path": "x", "kind": "paged"})
    assert any("pool 'extra' is not declared" in p for p in F.resolve_instance(fam, c))


def test_resolve_instance_shapes_order_and_null_when():
    fam = _fam("decoder_residual_1pool")
    a = _iface()
    a["inputs"]["residual"] = None
    assert any("input residual is null" in p for p in F.resolve_instance(fam, a))
    a["layer"]["index"] = 0                                             # layer 0: residual None is the family's
    assert not [p for p in F.resolve_instance(fam, a) if "residual" in p]
    b = _iface()
    b["outputs"] = list(reversed(b["outputs"]))
    assert any("output order" in p for p in F.resolve_instance(fam, b))
    c = _iface()
    c["inputs"]["hidden_states"]["shape"] = [4, 5120, 1]
    assert any("hidden_states shape" in p for p in F.resolve_instance(fam, c))
    d = _iface()
    d["call"]["positional"].append("bogus")
    assert any("'bogus' is not in the family signature" in p for p in F.resolve_instance(fam, d))
    e = _iface()
    e["compare"]["form"] = "carried"
    assert any("compare form" in p for p in F.resolve_instance(fam, e))


def _task(tmp_path, meta=None, facts=None, files=None):
    t = tmp_path / "task"
    (t / "facts").mkdir(parents=True)
    (t / "meta.json").write_text(json.dumps(meta or {}))
    for k, v in (facts or {}).items():
        (t / "facts" / k).write_text(json.dumps(v))
    for k, v in (files or {}).items():
        p = t / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(v if isinstance(v, str) else json.dumps(v))
    return str(t)


def test_static_family_rules(tmp_path):
    fam = _fam("decoder_residual_1pool")
    meta = {"framework": {"name": "vllm"}, "representative_index": 1, "tp": 2}
    cfg = {"model_type": "qwen3"}
    facts = {"kv.json": {"multi_cache": False, "caches": [{"path": "self_attn.attn"}]},
             "checkpoint.json": {"layer": 1, "keep_layers": 3}}
    task = _task(tmp_path, meta, facts)
    assert F.static_family_problems(task, meta, fam, _iface(), cfg=cfg) == []
    # J-F0: deploy refusal missing; machine refusal holds; framework
    a = _iface()
    a["refusals_checked"] = []
    assert any(p.startswith("J-F0: deploy refusal not checked") for p in
               F.static_family_problems(task, meta, fam, a, cfg=cfg))
    assert any(p.startswith("J-F0: refused") for p in F.static_family_problems(
        task, meta, fam, _iface(), cfg={"model_type": "qwen3_5", "layer_types": ["x", "linear_attention"]}))
    a = _iface()
    a["refusals_checked"][0]["holds"] = True
    assert any(p.startswith("J-F0: deploy refusal holds") for p in
               F.static_family_problems(task, meta, fam, a, cfg=cfg))
    # J-F1: a phase the family does not support (MKSYNC: linear_state_decoder supports target_verify since the
    # hybrid verify generation; dsa_topk_consumer_vllm is decode-only)
    lin = _fam("dsa_topk_consumer_vllm")
    probs = F.static_family_problems(task, dict(meta, phases=["decode", "target_verify"]), lin, _iface(), cfg=cfg)
    assert any(p.startswith("J-F1: phase 'target_verify'") for p in probs)
    # J-F9: SGLang needs one layer after the target
    sg = _fam("decoder_residual_1pool")
    b = _iface()
    b["framework"]["name"] = "sglang"
    task2 = _task(tmp_path / "x", meta, dict(facts, **{"checkpoint.json": {"layer": 1, "keep_layers": 2}}))
    assert any(p.startswith("J-F9:") for p in F.static_family_problems(task2, meta, sg, b, cfg=cfg))
    # J-F2: per-step record coverage
    task3 = _task(tmp_path / "y", meta, facts, {"reference_io/rank0.json": {
        "schema": "mk.layer_steps/1", "steps": [{"step": 0, "args": {"positions": {}, "hidden_states": {}},
                                                 "out": {"hidden_states": {}, "residual": {}}}]}})
    assert any(p.startswith("J-F2: rank0.json step 0 args missing residual") for p in
               F.static_family_problems(task3, meta, fam, _iface(), cfg=cfg))


def test_static_jf6_jf10(tmp_path):
    fam = _fam("dsv4_hc_vllm")
    meta = {"framework": {"name": "vllm"}, "representative_index": 1, "tp": 2, "mt": {"phases": ["decode"]}}
    cfg = {"model_type": "deepseek_v4", "compress_ratios": [0, 0], "index_topk": 512}
    iface = {"schema": "mk.layer_iface/1", "family": "dsv4_hc_vllm", "framework": {"name": "vllm"},
             "layer": {"index": 1}, "call": {"positional": ["x", "positions", "input_ids", "post_mix", "res_mix",
                                                            "residual"]},
             "inputs": {"x": {"shape": [1, 8], "dtype": "bf16"}, "positions": {"shape": [1], "dtype": "int64"},
                        "input_ids": {"shape": [1], "dtype": "int32"},
                        "post_mix": {"shape": [1, 4, 1], "dtype": "fp32"},
                        "res_mix": {"shape": [1, 4, 4], "dtype": "fp32"},
                        "residual": {"shape": [1, 4, 8], "dtype": "bf16"}},
             "pools": [{"name": "swa", "path": "attn.swa_cache_layer", "kind": "ring"}],
             "outputs": [{"name": "x", "shape": [1, 8], "dtype": "bf16"},
                         {"name": "residual", "shape": [1, 4, 8], "dtype": "bf16"},
                         {"name": "post_mix", "shape": [1, 4, 1], "dtype": "fp32"},
                         {"name": "res_mix", "shape": [1, 4, 4], "dtype": "fp32"}],
             "compare": {"form": "carried"},
             "iface": {"tp": 2, "norms": 4, "router": None, "kv_fp8": True, "attention_sink": True,
                       "attn_output_gate": False, "own_indexer": False, "hash_router": True},
             "refusals_checked": [
                 {"why": r["why"], "holds": False, "evidence": "t"} for r in fam["applies_to"]["refuse_when"]
                 if "deploy" in r]}
    facts = {"kv.json": {"multi_cache": False, "caches": [{"path": "attn.swa_cache_layer", "value_format": "fp8",
                                                           "tokens_per_entry": 1}]},
             "checkpoint.json": {"layer": 1, "keep_layers": 3}}
    task = _task(tmp_path, meta, facts)
    env = F.family_env(task, meta, fam, iface, cfg=cfg)
    assert F.resolve_instance(fam, iface, env=env) == []
    assert F.static_family_problems(task, meta, fam, iface, cfg=cfg) == []
    bad = copy.deepcopy(iface)
    bad["outputs"][2]["shape"] = [1, 4, 4]
    assert any(p.startswith("J-F6: deferred output post_mix shape") for p in
               F.static_family_problems(task, meta, fam, bad, cfg=cfg))
    bad = copy.deepcopy(iface)
    bad["pools"].append({"name": "latent", "path": "attn", "kind": "paged"})
    assert any(p.startswith("J-F10: facts/kv.json fails") for p in
               F.static_family_problems(task, meta, fam, bad, cfg=cfg))
    assert any("ratio_filter" in p for p in F.resolve_instance(fam, bad, env=env))
    task0 = _task(tmp_path / "z", dict(meta, representative_index=0), facts)
    z = copy.deepcopy(iface)
    z["layer"]["index"] = 0
    probs = F.static_family_problems(task0, dict(meta, representative_index=0), fam, z, cfg=cfg)
    assert any(p.startswith("J-F0: layer index 0 < layer_index_min 1") for p in probs)
    assert any(p.startswith("J-F6: deferred inputs") for p in probs)


# ------------------------------------------------------------------------------------------------ hook lint

GOOD_HOOKS = '''"""Hooks for a test task; this docstring may name /abs/elsewhere freely."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def setup(h, meta, rank, world):
    with open(os.path.join(HERE, "cases.json")) as fh:
        return json.load(fh)


def teardown():
    pass


def call(args):
    return args


compare_call = call


def timing_cases(h, meta):
    return []


def random_shapes(h, meta):
    return []


def eager_cases(h, meta):
    return []


def sequence_cases(h, meta):
    return []


def independence_pair(h, meta):
    return None


def kv_rows(layer, args, kwargs):
    return {}


def probe_sequences(env, kind, phase, steps):
    return []
'''


def _hook_task(tmp_path, src=GOOD_HOOKS, meta=None, files=None, controls=None):
    meta = meta if meta is not None else {"compare": {"form": "decoder_residual"}, "phases": ["decode"],
                                          "model_path": "/nfs/models/M"}
    fs = {"layer_hooks.py": src, "cases.json": {"schema": "mk.ut_manifest/1"}}
    fs.update(files or {})
    if controls is not None:
        fs["controls/controls.json"] = controls
    return _task(tmp_path, meta, {"kv.json": {"caches": [{"path": "self_attn.attn"}]}}, fs), meta


def test_hooks_good_and_missing_entry(tmp_path):
    fam = _fam("decoder_residual_1pool")
    task, meta = _hook_task(tmp_path)
    assert F.lint_hooks(task, meta, fam) == []
    task, meta = _hook_task(tmp_path / "b", GOOD_HOOKS.replace("def kv_rows", "def kv_rows_x"))
    assert "hooks: missing entry kv_rows" in F.lint_hooks(task, meta, fam)


def test_hooks_missing_entry(tmp_path):
    fam = _fam("decoder_residual_1pool")
    src = GOOD_HOOKS.replace("compare_call = call\n", "").replace("def setup(", "def _setup(")
    task, meta = _hook_task(tmp_path, src)
    probs = F.lint_hooks(task, meta, fam)
    assert "hooks: missing entry setup" in probs and "hooks: missing entry compare_call" in probs
    task, meta = _hook_task(tmp_path / "c", controls={"my_ctl": {"kind": "custom", "checks": ["eager"]}})
    assert "hooks: missing entry control_body" in F.lint_hooks(task, meta, fam)
    # a family custom control whose when holds requires control_body too (T26 tv controls)
    fam2 = _fam("decoder_attn_indexer_2pool")
    task, meta = _hook_task(tmp_path / "d", meta={"compare": {"form": "decoder_residual"},
                                                  "phases": ["decode", "target_verify"]})
    assert "hooks: missing entry control_body" in F.lint_hooks(task, meta, fam2)
    task, meta = _hook_task(tmp_path / "e", meta={"compare": {"form": "default"}})
    assert F.lint_hooks(task, meta, fam) == []      # no phases -> probe_sequences optional; default form
    task, meta = _hook_task(tmp_path / "f", GOOD_HOOKS.replace("def probe_sequences", "def probe_x"))
    assert "hooks: missing entry probe_sequences" in F.lint_hooks(task, meta, fam)


@pytest.mark.parametrize("line,what", [
    ("import mkut", "import mkut"),
    ("from mk_ut import cold_verify", "mk_ut.cold_verify"),
    ("from mk_ut.ut_gates import verify", "mk_ut.ut_gates.verify"),
    ("import verify_freeze", "import verify_freeze"),
    ("from importlib import reload", "importlib.reload"),
    ("import importlib\nimportlib.reload(json)", "importlib.reload()"),
    ("import sys\nsys.settrace(None)", "sys.settrace()"),
    ("import builtins\nbuiltins.open = None", "builtins patching"),
    ("setattr(__builtins__, 'open', None)", "builtins patching"),
    ("import torch\ntorch._C._set_grad_enabled(False)", "torch._C._set_grad_enabled()"),
    ("import torch as T\nT._C._set_print_stack_traces_on_fatal_signal(True)", "torch._C._set"),
])
def test_hooks_forbidden_import(tmp_path, line, what):
    task, meta = _hook_task(tmp_path, GOOD_HOOKS + "\n" + line + "\n")
    probs = F.lint_hooks(task, meta, _fam("decoder_residual_1pool"))
    assert any(p.startswith("hooks: forbidden") and what in p and "layer_hooks.py:" in p for p in probs), probs


def test_hooks_outside_path(tmp_path):
    fam = _fam("decoder_residual_1pool")
    task, meta = _hook_task(tmp_path, GOOD_HOOKS + "\nW = '/nfs/data/other/weights.bin'\n")
    probs = F.lint_hooks(task, meta, fam)
    assert any(p.startswith("hooks: outside path /nfs/data/other/weights.bin") for p in probs), probs
    ok = GOOD_HOOKS + f"\nA = '{task}/facts/kv.json'\nB = '/nfs/models/M/config.json'\nC = '/dev/null'\n"
    task2, meta2 = _hook_task(tmp_path / "b", ok.replace(task, str(tmp_path / "b" / "task")))
    assert F.lint_hooks(task2, meta2, fam) == []
    task3, meta3 = _hook_task(tmp_path / "c", GOOD_HOOKS + "\nR = 'x/runs_archive/y'\n")
    assert any("runs_archive" in p for p in F.lint_hooks(task3, meta3, fam))
    task4, meta4 = _hook_task(tmp_path / "d", GOOD_HOOKS, files={
        "hooks/__init__.py": "", "hooks/h.py": "P = '/opt/elsewhere/x'\n"})
    assert any("hooks/h.py" in p and "outside path" in p for p in F.lint_hooks(task4, meta4, fam))


@pytest.mark.parametrize("line", [
    "open(os.path.join(HERE, 'cases.json'), 'w').write('{}')",
    "open('cases.json', mode='a')",
    "import torch\ntorch.save({}, os.path.join(HERE, 'reference_io', 'rank0.pt'))",
    "json.dump({}, open('verdict/v.json', 'w'))",
    "import pathlib\npathlib.Path('reference_io/rank0.json').write_text('x')",
    "import shutil\nshutil.copy('a.json', 'cases.json')",
])
def test_hooks_read_cases_json(tmp_path, line):
    """Reading cases.json is the hook's (D-4); writing a judge-owned file is not (U-L4)."""
    fam = _fam("decoder_residual_1pool")
    task, meta = _hook_task(tmp_path)          # GOOD_HOOKS reads cases.json in setup
    assert F.lint_hooks(task, meta, fam) == []
    task, meta = _hook_task(tmp_path / "w", GOOD_HOOKS + "\n" + line + "\n")
    probs = F.lint_hooks(task, meta, fam)
    assert any(p.startswith("hooks: writes judge-owned") for p in probs), probs


def test_hooks_unpinned_import(tmp_path):
    fam = _fam("decoder_residual_1pool")
    src = "from hooks import helper\nimport toplevel_mod\n" + GOOD_HOOKS
    files = {"hooks/__init__.py": "", "hooks/helper.py": "from .sub import util\n",
             "hooks/sub/__init__.py": "", "hooks/sub/util.py": "X = 1\n", "toplevel_mod.py": "Y = 2\n",
             "unused.py": "Z = 3\n"}
    meta = {"compare": {"form": "decoder_residual"}, "integrity": {"hooks/helper.py": "s", "hooks/__init__.py": "s"}}
    task, meta = _hook_task(tmp_path, src, meta=meta, files=files)
    assert F.hook_task_imports(task) == ["hooks/__init__.py", "hooks/helper.py", "hooks/sub/__init__.py",
                                         "hooks/sub/util.py", "toplevel_mod.py"]
    probs = F.lint_hooks(task, meta, fam)
    assert "hooks: imports unpinned task file hooks/sub/util.py" in probs
    assert "hooks: imports unpinned task file toplevel_mod.py" in probs
    assert not any("hooks/helper.py" in p for p in probs)
    meta2 = dict(meta, integrity={"hooks/": "dir-sha", "toplevel_mod.py": "s"})     # a dir key covers its files
    task2, meta2 = _hook_task(tmp_path / "b", src, meta=meta2, files=files)
    assert F.lint_hooks(task2, meta2, fam) == []


def test_hooks_missing_or_broken(tmp_path):
    fam = _fam("decoder_residual_1pool")
    t = _task(tmp_path, {}, {})
    assert F.lint_hooks(t, {}, fam) == ["hooks: missing layer_hooks.py"]
    task, meta = _hook_task(tmp_path / "b", "def setup(:\n")
    assert F.lint_hooks(task, meta, fam)[0].startswith("hooks: layer_hooks.py does not parse")


def test_family_py_has_no_torch_import():
    with open(F.__file__) as fh:
        src = fh.read()
    assert "import torch" not in src and "eval(" not in src.replace("eval_expr(", "").replace("_eval(", "")


# ------------------------------------------------------------------------------------------------ S1.3 OLD rows

# (row, rule, substring) -> reason. Every entry must be used (no stale allowances).
OLD_ALLOW = {
    **{(t, "J-F10", "prefix_topk.json"): "OLD data gap: the GLM-I11 prefix top-k stamp lives in meta.prefix_topk; "
       "OLD capture never wrote facts/prefix_topk.json (the new capture step must)"
       for t in ("T09", "T10", "T11", "T25", "T26")},
    **{(t, "J-F10", "state_layout"): "OLD data gap: OLD facts/kv.json of the linear rows has no state_layout "
       "(only guard_record tasks recorded it); the new capture must write it" for t in ("T16", "T17")},
    **{(t, "resolve", "pool 'index_k'"): "OLD data gap (MKUT8 T07): OLD facts/kv.json of the SGLang DSA rows records "
       "only attn_mqa, while OLD verify judged the index-K write too (fw_sglang_r1.patch_index_k_write, GLM-I7: "
       "kv_write:index_k[*] cases); the new capture must record the index_k cache" for t in ("T06", "T07", "T08")},
}


def _port():
    spec = importlib.util.spec_from_file_location("_port_old_task_iface",
                                                  os.path.join(LAYER, "tools", "port_old_task_iface.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_old_frozen_rows_resolve():
    if not os.path.isdir(os.path.join(T_ROOT, "t6_tree")):
        pytest.skip(f"OLD tree not found under {T_ROOT} (set MK_T)")
    P = _port()
    if not P.frozen_rows(T_ROOT):
        pytest.skip("no OLD freeze_index.jsonl rows")
    res = P.check_all(T_ROOT)
    checked = [r for r in res if not r.get("skipped")]
    assert [r["row"] for r in res if r.get("skipped")] == ["T12"]
    assert len(checked) == 25
    used, bad = set(), []
    for r in checked:
        for p in list(r["resolve"]) + [p for ps in r["rules"].values() for p in ps]:
            key = next((k for k in OLD_ALLOW if k[0] == r["row"] and p.startswith(k[1] + ":") and k[2] in p), None)
            if key is None:
                bad.append(f"{r['row']} ({r['family']}): {p}")
            else:
                used.add(key)
    assert not bad, "\n".join(bad)
    assert used == set(OLD_ALLOW), sorted(set(OLD_ALLOW) - used)
