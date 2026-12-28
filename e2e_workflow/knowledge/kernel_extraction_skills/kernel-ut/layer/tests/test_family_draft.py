"""MKDRAFT-3 (3): the drafter family families/sglang_dsa_draft.json (DRAFTER_DESIGN 3.2 / 6 / 11) and what the judge
needs for it: family.schema.json phases (draft_extend / draft_decode), family.py's category catalogue and the
``input:<declared input>`` control target, controls.py CATEGORIES (the eight drafter categories). Every test fails on
68fb3fd5 (no such family, phase, category or target form there)."""
import copy
import fnmatch
import json
import os
import sys

import pytest

import draft_fixture as DF

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LAYER, "judge"))
import controls as C  # noqa: E402
import family as F  # noqa: E402
import ut_gates as U  # noqa: E402

PATH = os.path.join(LAYER, "families", "sglang_dsa_draft.json")
DRAFT_CATS = ("entry_norm", "rope", "hidden_align", "seed_row", "seed_count", "seed_fresh", "seed_out",
              "draft_kv_write")
EXISTING_KINDS = ("shift", "roll", "stale_prev_step", "skip_write")
CUSTOM = ("swap_entry_norms", "seed_row0", "seed_count_by_position")


@pytest.fixture(scope="module")
def fam():
    return F.load_family(PATH)


@pytest.fixture(scope="module")
def M():
    return U._mt()


def test_lints_with_and_without_jsonschema(fam):
    assert F.load_family(PATH, use_jsonschema=False) == fam
    assert fam["phases_supported"] == ["draft_extend", "draft_decode"]


def test_schema_phase_enum():
    sch = F.load_schema()
    enum = sch["properties"]["phases_supported"]["items"]["enum"]
    assert enum == ["decode", "target_verify", "draft_extend", "draft_decode"]
    with open(PATH) as fh:
        d = json.load(fh)
    d["phases_supported"] = ["draft_extend", "prefill"]
    assert any(x.startswith("F-L1: phases_supported") for x in F.lint(d, "sglang_dsa_draft"))


def test_catalogue_and_categories_agree(fam):
    for cat in DRAFT_CATS:
        assert cat in F.CATALOGUE and cat in C.CATEGORIES and C.category_ok(cat)
    for c in fam["negative_controls"]["controls"]:
        pats = C.CATEGORIES[c["category"]]
        assert any(fnmatch.fnmatchcase(c["id"], p) for p in pats), (c["id"], pats)


def test_required_categories_of_design_6(fam):
    reqs = {r["category"]: r for r in fam["negative_controls"]["required_categories"]}
    assert set(DRAFT_CATS) | {"tp_allreduce", "norm", "router", "kv_scale"} <= set(reqs)
    assert not any(reqs[c].get("record_only") for c in DRAFT_CATS)
    ids = {c["id"]: c for c in fam["negative_controls"]["controls"]}
    assert set(ids) == {"swap_entry_norms", "seed_row0", "seed_count_by_position", "rope_shift_4096", "rope_shift_1",
                        "hidden_off_by_one", "stale_seed", "corrupt_seed_out", "skip_draft_kv_write"}
    assert {i for i, c in ids.items() if c["kind"] == "custom"} == set(CUSTOM)
    assert all(c["kind"] in EXISTING_KINDS for i, c in ids.items() if i not in CUSTOM)
    assert all(c["required"] for c in ids.values())
    assert (ids["rope_shift_4096"]["params"], ids["rope_shift_1"]["params"]) == ({"amount": 4096}, {"amount": 1})
    assert ids["hidden_off_by_one"]["target"] == "input:hidden_prev" and ids["stale_seed"]["target"] == \
        "deferred_state.seed_topk"


def _env(phases, reuse):
    return {"task": {"phases": list(phases)}, "iface": {},
            "facts": {"draft": {"seed": {"reuse": reuse}, "topk": 1, "ragged": "static"}}}


@pytest.mark.parametrize("phases,reuse,want", [
    (["draft_extend", "draft_decode"], True, {"entry_norm", "rope", "hidden_align", "seed_row", "seed_count",
                                              "seed_fresh", "seed_out", "draft_kv_write"}),
    (["draft_extend", "draft_decode"], False, {"entry_norm", "rope", "hidden_align", "seed_out", "draft_kv_write"}),
    (["draft_decode"], True, {"entry_norm", "rope", "hidden_align", "seed_row", "seed_count", "seed_fresh",
                              "draft_kv_write"}),
    (["draft_extend"], True, {"entry_norm", "rope", "hidden_align", "seed_out", "draft_kv_write"}),
])
def test_category_whens(fam, phases, reuse, want):
    env = _env(phases, reuse)
    got = {r["category"] for r in fam["negative_controls"]["required_categories"]
           if r["category"] in DRAFT_CATS and F._truthy(F.eval_expr(r["when"], env))}
    assert got == want


def _caught():
    return {"verdict": "ok", "fails": True}


def test_category_problems_require_each_drafter_category(fam):
    env = _env(["draft_extend", "draft_decode"], True)
    ids = [c["id"] for c in fam["negative_controls"]["controls"]]
    res = {i: _caught() for i in ids}
    assert C.category_problems(fam, {}, res, {}, {}, env=env) == []
    for drop, cat in (("seed_row0", "seed_row"), ("stale_seed", "seed_fresh"), ("swap_entry_norms", "entry_norm"),
                      ("skip_draft_kv_write", "draft_kv_write"), ("corrupt_seed_out", "seed_out")):
        r = dict(res)
        r[drop] = {"verdict": "fail"}                  # the judge did not catch it
        probs = C.category_problems(fam, {}, r, {}, {}, env=env)
        assert probs == [f"category {cat}: no caught control (tried ['{drop}']): a required category must have a "
                         "negative control the unittest catches"], probs
    r = {i: v for i, v in res.items() if not i.startswith("rope_shift")}
    assert any(p.startswith("category rope: no caught control") for p in C.category_problems(fam, {}, r, {}, {}, env=env))
    one = {i: v for i, v in res.items() if i != "rope_shift_4096"}          # either rope control satisfies rope
    assert C.category_problems(fam, {}, one, {}, {}, env=env) == []


def test_input_target_form():
    with open(PATH) as fh:
        d = json.load(fh)
    assert not [x for x in F.lint(d, "sglang_dsa_draft") if x.startswith("F-L3")]
    bad = copy.deepcopy(d)
    bad["negative_controls"]["controls"][3]["target"] = "input:no_such_input"
    assert any("F-L3: control 'rope_shift_4096' target 'input:no_such_input' names nothing declared" in x
               for x in F.lint(bad, "sglang_dsa_draft"))
    assert F._target_ok("input:positions", d) and not F._target_ok("inputs:positions", d)


def _task(tmp_path, meta, draft):
    t = tmp_path / "task"
    (t / "facts").mkdir(parents=True)
    (t / "facts" / "draft.json").write_text(json.dumps(draft))
    return str(t)


def _iface():
    return {"framework": {"name": "sglang"}, "refusals_checked": [
        {"deploy": "image == 'v0.5.23-rocm720-mi30x-20261126' and gfx == 'gfx942'", "holds": False}]}


def test_static_rules_phase_and_facts(tmp_path, fam, M):
    meta = DF.meta(M)
    body = DF.facts(meta, M)
    cfg = {"model_type": "glm_moe_dsa"}
    task = _task(tmp_path, meta, body)
    probs = F.static_family_problems(task, meta, fam, _iface(), cfg=cfg)
    assert not [p for p in probs if p.startswith(("J-F1", "J-F10", "J-F0: refused"))], probs
    # a target phase is not a drafter family's (J-F1), a draft phase not a target family's
    probs = F.static_family_problems(task, dict(meta, phases=["decode"]), fam, _iface(), cfg=cfg)
    assert any(p.startswith("J-F1: phase 'decode'") for p in probs)
    tgt = F.load_family(os.path.join(LAYER, "families", "sglang_dsa_decoder.json"))
    probs = F.static_family_problems(task, meta, tgt, _iface(), cfg=cfg)
    assert any(p.startswith("J-F1: phase 'draft_extend'") for p in probs)
    # J-F10: facts/draft.json required keys / require; J-F0: refuse_when on the facts
    b = copy.deepcopy(body)
    b["topk"] = 2
    b["entry"].pop("pos0_mask")
    probs = F.static_family_problems(_task(tmp_path / "b", meta, b), meta, fam, _iface(), cfg=cfg)
    assert "J-F10: facts/draft.json has no entry.pos0_mask" in probs
    assert any(p.startswith("J-F10: facts/draft.json fails") for p in probs)
    assert any(p.startswith("J-F0: refused") and "tree drafts" in p for p in probs), probs
    b = copy.deepcopy(body)
    b["draft_layer_ids"] = [78, 79]
    b["sampling"] = {"greedy_only": False, "rejection_sampling": True}
    probs = F.static_family_problems(_task(tmp_path / "c", meta, b), meta, fam, _iface(), cfg=cfg)
    assert sum(p.startswith("J-F0: refused") for p in probs) == 2, probs
    b = copy.deepcopy(body)
    b["seed"]["chain_reuse"] = "after_step0"
    probs = F.static_family_problems(_task(tmp_path / "d", meta, b), meta, fam, _iface(), cfg=cfg)
    assert any(p.startswith("J-F0: refused") and "another shape" in p for p in probs), probs


def test_family_informativeness_is_what_ut_gates_requires(tmp_path, fam, M):
    """The family declares exactly the drafter conditions; on an informative capture they hold, on an
    uninformative one each fails (end to end through ut_gates.draft_informativeness_problems)."""
    assert [r["id"] for r in fam["informativeness"]] == list(U.DRAFT_INFORMATIVENESS)
    meta = DF.meta(M)

    def task(sub, informative):
        t = tmp_path / sub
        (t / "facts").mkdir(parents=True)
        (t / "facts" / "draft.json").write_text(json.dumps(DF.facts(meta, M)))
        (t / "facts" / "steps.json").write_text(json.dumps(DF.steps(meta, M, informative=informative)))
        return str(t)
    assert U.draft_informativeness_problems(task("ok", True), meta, fam) == []
    probs = U.draft_informativeness_problems(task("no", False), meta, fam)
    assert sorted(p.split(":")[1].strip() for p in probs) == ["hidden_rows_differ", "seed_has_pad",
                                                              "seed_rows_differ", "topk_selecting_step"]


def test_target_families_unchanged_by_the_new_forms():
    """Existing families still lint and none uses a drafter category / input: target."""
    for p in sorted(os.listdir(os.path.join(LAYER, "families"))):
        if not p.endswith(".json") or p in ("family.schema.json", "sglang_dsa_draft.json"):
            continue
        d = F.load_family(os.path.join(LAYER, "families", p))
        cats = {r["category"] if isinstance(r, dict) else r for r in d["negative_controls"]["required_categories"]}
        assert not cats & set(DRAFT_CATS), p
        assert not any(str(c.get("target", "")).startswith("input:") for c in d["negative_controls"]["controls"]), p
        assert not set(d["phases_supported"]) & {"draft_extend", "draft_decode"}, p
