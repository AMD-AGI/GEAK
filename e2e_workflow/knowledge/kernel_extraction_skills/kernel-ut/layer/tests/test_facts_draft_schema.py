"""MKDRAFT-3 (1): interface/schemas/facts.draft.schema.json and its wiring (tools/check_interface.py, the steps schema).

DRAFTER_DESIGN 2.2 as corrected by section 11: pos0_mask, eps_shared, eh_proj replicated / tp split, the seed width
rule (index_topk + index_kpool - 1), row_map, the seed select name. Every test fails on 68fb3fd5 (no draft schema,
check_interface does not know facts/draft.json, the steps schema refuses the draft phases)."""
import copy
import importlib.util
import json
import os

import pytest

import draft_fixture as DF

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMAS = os.path.join(LAYER, "interface", "schemas")
TOOL = os.path.join(LAYER, "tools", "check_interface.py")


def _ci():
    spec = importlib.util.spec_from_file_location("check_interface_draft_t", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CI = _ci()


def _schema(name):
    with open(os.path.join(SCHEMAS, name)) as fh:
        return json.load(fh)


def _errors(doc, name="facts.draft.schema.json"):
    import jsonschema
    v = jsonschema.Draft202012Validator(_schema(name))
    return sorted(".".join(map(str, e.absolute_path)) + ": " + e.message for e in v.iter_errors(doc))


@pytest.fixture(scope="module")
def M():
    return DF.load_mt()


@pytest.fixture()
def body(M):
    return DF.facts(DF.meta(M), M)


def test_schema_is_valid_and_open():
    import jsonschema
    s = _schema("facts.draft.schema.json")
    jsonschema.Draft202012Validator.check_schema(s)
    assert s["additionalProperties"] is True and s["$id"] == "mk/interface/facts.draft"


def test_design_body_validates(body):
    assert _errors(body) == []
    nr = copy.deepcopy(body)
    nr["seed"] = {"reuse": False, "mechanism": None, "width": None}      # no seed reuse: the reuse keys are not owed
    assert _errors(nr) == []


@pytest.mark.parametrize("path,value,what", [
    (("entry", "pos0_mask"), None, "pos0_mask"),
    (("entry", "eps_shared"), "no", "eps_shared"),
    (("entry", "eh_proj", "tp"), "sharded", "tp"),
    (("entry", "concat_order"), ["h", "e"], "concat_order"),
    (("entry", "form"), "eh_proj(cat(hnorm(h), enorm(e)))", "form"),
    (("topk",), 2, "topk"),
    (("ragged",), "compact", "ragged"),
    (("draft_layer_ids",), [78, 79], "draft_layer_ids"),
    (("q_per_req",), 1, "q_per_req"),
    (("hidden", "recycle"), "post_norm", "recycle"),
    (("logits_rows", "draft_extend"), "last", "draft_extend"),
    (("draft_class",), "DeepseekModelNextN", "draft_class"),
])
def test_wrong_values_are_refused(body, path, value, what):
    d = copy.deepcopy(body)
    o = d
    for k in path[:-1]:
        o = o[k]
    if value is None:
        del o[path[-1]]
    else:
        o[path[-1]] = value
    errs = _errors(d)
    assert errs and any(what in e for e in errs), errs


@pytest.mark.parametrize("key", ["width", "width_rule", "index_kpool", "row_map", "select", "count_rule", "pad",
                                 "chain_reuse"])
def test_seed_reuse_owes_its_keys(body, key):
    d = copy.deepcopy(body)
    del d["seed"][key]
    assert any(key in e for e in _errors(d))


@pytest.mark.parametrize("key", ["seed", "entry", "layer", "kv", "sampling", "logits_rows", "extend_rows_rule",
                                 "source", "widths"])
def test_top_level_keys_required(body, key):
    d = copy.deepcopy(body)
    del d[key]
    assert any(key in e for e in _errors(d))


def test_steps_schema_takes_draft_phases_and_evidence(M):
    st = DF.steps(DF.meta(M), M)
    assert {s["phase"] for s in st["steps"]} == {"draft_extend", "draft_decode"}
    assert _errors(st, "facts.steps.schema.json") == []
    bad = copy.deepcopy(st)
    bad["steps"][1]["seed_distinct_rows"] = -1
    assert _errors(bad, "facts.steps.schema.json")
    bad["steps"][1]["seed_distinct_rows"] = 1
    bad["steps"][0]["phase"] = "draft"
    assert _errors(bad, "facts.steps.schema.json")


def _facts_dir(tmp_path, draft=None):
    d = tmp_path / "facts"
    d.mkdir()
    if draft is not None:
        (d / "draft.json").write_text(json.dumps(draft))
    return str(tmp_path)


def _draft_msgs(rep):
    return [f"{p['where']}: {p['msg']}" for p in rep.problems if "draft.json" in p["where"]]


def test_check_interface_requires_draft_facts_for_a_drafter_task(tmp_path, M):
    meta = DF.meta(M)
    rep = CI.Report(str(tmp_path))
    CI.check_facts(rep, _facts_dir(tmp_path), meta, {})
    assert any("facts/draft.json: missing (required" in m and "mk.mt/2" in m for m in _draft_msgs(rep)), rep.problems


def test_check_interface_validates_draft_facts(tmp_path, M):
    meta = DF.meta(M)
    body = DF.facts(meta, M)
    rep = CI.Report(str(tmp_path))
    CI.check_facts(rep, _facts_dir(tmp_path, body), meta, {})
    assert _draft_msgs(rep) == []
    assert "facts/draft.json" in rep.checked
    body["entry"].pop("pos0_mask")
    t2 = tmp_path / "b"
    t2.mkdir()
    rep = CI.Report(str(t2))
    CI.check_facts(rep, _facts_dir(t2, body), meta, {})
    assert any("pos0_mask" in m for m in _draft_msgs(rep)), rep.problems


def test_check_interface_target_task_unchanged(tmp_path):
    """A target task (mk.mt/1, or no mt) is never asked for facts/draft.json."""
    task = _facts_dir(tmp_path)
    for meta in ({"mt": {"schema": "mk.mt/1", "phases": ["decode"]}}, {}):
        rep = CI.Report(task)
        CI.check_facts(rep, task, meta, {})
        assert _draft_msgs(rep) == []
