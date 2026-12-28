"""MKDRAFT-3 (2): ut_gates for a drafter task (meta.mt.schema mk.mt/2): ``draft_fact_problems`` (meta.mt.draft vs
facts/draft.json), ``draft_steps_problems`` (facts/steps.json), ``draft_informativeness_problems`` (the family's
informativeness on the capture, fail closed) and their wiring (facts_check, run_static S14). A target task (mk.mt/1
or no mt) gets none of them. Every drafter test fails on 68fb3fd5 (none of these functions / rules exist there)."""
import copy
import json
import os
import sys

import pytest

import draft_fixture as DF

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates as U  # noqa: E402

# the drafter informativeness rows of families/sglang_dsa_draft.json (copied: this file must not depend on it)
INF = [
    {"id": "seed_rows_differ", "at": ["capture", "verify"],
     "require": "if 'draft_decode' in task.phases and facts.draft.seed.reuse == true: exists step: phase == "
                "'draft_decode' and num_reqs >= 2 and seed_distinct_rows >= 2"},
    {"id": "seed_has_pad", "at": ["capture"],
     "require": "if 'draft_decode' in task.phases and facts.draft.seed.reuse == true: exists step: phase == "
                "'draft_decode' and seed_rows_with_pad >= 1"},
    {"id": "topk_selecting_step", "at": ["capture", "verify", "probe"],
     "require": "exists step: max(seq_lens) > facts.draft.layer.index_topk"},
    {"id": "entry_norms_differ", "at": ["capture"], "require": "facts.draft.entry.norm_weights_rel > 0.001"},
    {"id": "hidden_rows_differ", "at": ["capture"], "require": "exists step: tokens >= 2 and hidden_distinct_rows >= 2"},
]
FAM = {"family": "x", "informativeness": INF}


@pytest.fixture(scope="module")
def M():
    return U._mt()


@pytest.fixture()
def meta(M):
    return DF.meta(M)


@pytest.fixture()
def body(meta, M):
    return DF.facts(meta, M)


def _set(d, path, value):
    o = d
    for k in path[:-1]:
        o = o[k]
    if value is KeyError:
        del o[path[-1]]
    else:
        o[path[-1]] = value
    return d


# ------------------------------------------------------------------------------------------- draft_fact_problems

def test_is_draft_task(meta, M):
    assert U.is_draft_task(meta, M)
    assert not U.is_draft_task({"mt": {"schema": "mk.mt/1", "phases": ["decode"]}}, M)
    assert not U.is_draft_task({}, M)
    assert not U.is_draft_task(meta, object())          # a case model without the drafter schema: never a drafter


def test_consistent_facts_pass(body, meta, M):
    assert U.draft_fact_problems(body, meta, M) == []
    m2 = DF.meta(M, draft_seed={"reuse": False, "width": None})
    b2 = DF.facts(m2, M)
    assert U.draft_fact_problems(b2, m2, M) == []


def test_missing_body_fails_closed(meta, M):
    p = U.draft_fact_problems(None, meta, M)
    assert len(p) == 1 and "facts/draft.json missing" in p[0]


@pytest.mark.parametrize("path,value,needle", [
    (("q_per_req",), 5, "q_per_req 5 != meta.mt.draft.q_per_req 6"),
    (("chain",), 3, "chain 3 != meta.mt.draft.chain 4"),
    (("topk",), 2, "topk 2 (chain drafts only"),
    (("ragged",), "compact", "ragged 'compact'"),
    (("spec_algorithm",), "DFLASH", "spec_algorithm 'DFLASH'"),
    (("spec_algorithm",), "", "both are required"),                       # MKDRAFT2 review m1
    (("framework",), "vllm", "framework 'vllm'"),
    (("phase",), "draft_decode", "phase 'draft_decode'"),
    (("draft_layer_ids",), [78, 79], "exactly one draft layer"),
    (("extend_rows_rule",), "bonus_first", "extend_rows_rule 'bonus_first'"),
    (("seq_lens_semantics",), "prefix", "seq_lens_semantics 'prefix'"),
    (("seed", "width"), 1024, "seed.width 1024 != meta.mt.draft.seed.width 2048"),
    (("seed", "index_kpool"), 2, "!= layer.index_topk 2048 + seed.index_kpool 2 - 1"),
    (("layer", "index_topk"), 1024, "!= layer.index_topk 1024"),
    (("seed", "reuse"), False, "seed.reuse False != meta.mt.draft.seed.reuse True"),
    (("seed", "row_map"), "first_row", "seed.row_map 'first_row'"),
    (("seed", "chain_reuse"), "after_step0", "seed.chain_reuse 'after_step0'"),
    (("seed", "select"), KeyError, "seed.select missing"),
    (("layer", "own_indexer"), False, "layer.own_indexer False"),
    (("entry", "pos0_mask"), KeyError, "entry.pos0_mask None is not a boolean"),
    (("entry", "eps_shared"), "false", "entry.eps_shared 'false' is not a boolean"),
    (("entry", "concat_order"), ["h", "e"], "concat_order ['h', 'e']"),
    (("entry", "eh_proj", "tp"), "sharded", "entry.eh_proj"),
    (("entry", "eps", "hnorm"), 0, "entry.eps"),
    (("entry", "norm_weights_rel"), KeyError, "entry.norm_weights_rel None"),
    (("hidden", "recycle"), "after_tail", "hidden"),
    (("logits_rows", "draft_decode"), "last", "logits_rows"),
    (("kv", "separate_from_target"), False, "separate from the target"),
    (("sampling", "greedy_only"), None, "sampling"),
    (("num_reqs",), [1, 4, 8], "num_reqs [1, 4, 8] != the draft grid's [1, 4]"),
    (("widths", "draft_decode"), [1], "widths"),
    (("source", "meta_mt_draft", "chain"), 5, "source.meta_mt_draft != meta.mt.draft"),
    (("layer",), KeyError, "no layer"),
])
def test_each_disagreement_is_a_problem(body, meta, M, path, value, needle):
    b = _set(copy.deepcopy(body), path, value)
    probs = U.draft_fact_problems(b, meta, M)
    assert any(needle in p for p in probs), probs


def test_no_reuse_declared_width_refused(M):
    m2 = DF.meta(M, draft_seed={"reuse": False, "width": None})
    b2 = DF.facts(m2, M)
    b2["seed"]["width"] = 2048
    assert any("without seed reuse" in p for p in U.draft_fact_problems(b2, m2, M))


# ------------------------------------------------------------------------------------------- draft_steps_problems

def test_steps(meta, M, body):
    st = DF.steps(meta, M)
    assert U.draft_steps_problems(st, meta, M, body) == []
    # MKDRAFT5-1: without facts/draft.json (no seq_lens rule) the steps' seq_lens cannot be checked: refused
    assert any("seq_lens cannot be checked" in p for p in U.draft_steps_problems(st, meta, M))
    bad = copy.deepcopy(st)
    ext = next(s for s in bad["steps"] if s["phase"] == "draft_extend")
    ext["tokens"] = ext["num_reqs"]                      # an extend step of R rows, not R x Q
    assert any("draft_extend step" in p for p in U.draft_steps_problems(bad, meta, M, body))
    bad = copy.deepcopy(st)
    dec = next(s for s in bad["steps"] if s["phase"] == "draft_decode")
    dec["q_per_req"] = 6
    assert any("draft_decode step" in p for p in U.draft_steps_problems(bad, meta, M, body))
    only = {"steps": [s for s in st["steps"] if s["phase"] == "draft_extend"]}
    assert any("no captured step of the declared draft phase(s) ['draft_decode']" in p
               for p in U.draft_steps_problems(only, meta, M, body))
    mixed = copy.deepcopy(st)
    mixed["steps"][0]["phase"] = "decode"
    assert any("phase 'decode' in a drafter task" in p for p in U.draft_steps_problems(mixed, meta, M, body))


# ------------------------------------------------------------------------------------------- facts_check wiring

# kfix M1: the capture harness stamp (write_cases generator.<fw>_draft) over two stand-in hooks/ files
STAMP_FILES = {"draft_capture_sglang.py": b"# the capture harness\n", "fw_sglang_draft.py": b"# its readers\n"}


def _stamp(hooks):
    import hashlib
    return {"script": "draft_capture_sglang.py", "version": "1",
            "files": {f: hashlib.sha256((hooks / f).read_bytes()).hexdigest() for f in STAMP_FILES}}


def _task(tmp_path, meta, draft=None, steps=None, stamp=True):
    """``stamp`` True: hooks/ holds STAMP_FILES and cases.json the matching generator.sglang_draft; a dict: cases.json
    generator is that dict (hooks/ still written); None/False: neither."""
    t = tmp_path / "task"
    (t / "facts").mkdir(parents=True)
    if stamp:
        (t / "hooks").mkdir()
        for f, b in STAMP_FILES.items():
            (t / "hooks" / f).write_bytes(b)
        gen = {"mt": {}, "sglang_draft": _stamp(t / "hooks")} if stamp is True else stamp
        (t / "cases.json").write_text(json.dumps({"generator": gen}))
    for n in U.FACT_FILES:
        (t / "facts" / f"{n}.json").write_text("{}")
    if steps is not None:
        (t / "facts" / "steps.json").write_text(json.dumps(steps))
    if draft is not None:
        (t / "facts" / "draft.json").write_text(json.dumps(draft))
    (t / "meta.json").write_text(json.dumps(meta))
    return str(t)


def _draft_probs(probs):
    return [p for p in probs if "draft.json" in p or "draft phase" in p or "drafter task" in p
            or "draft_extend step" in p or "draft_decode step" in p]


def test_facts_check_runs_the_draft_rules(tmp_path, meta, body, M):
    t = _task(tmp_path, meta, draft=body, steps=DF.steps(meta, M))
    assert _draft_probs(U.facts_check(t, meta)) == []
    t2 = _task(tmp_path / "b", meta, steps=DF.steps(meta, M))
    assert any("facts/draft.json missing" in p for p in U.facts_check(t2, meta))
    b = copy.deepcopy(body)
    b["chain"] = 3
    t3 = _task(tmp_path / "c", meta, draft=b, steps=DF.steps(meta, M))
    assert any("chain 3 != meta.mt.draft.chain 4" in p for p in U.facts_check(t3, meta))


def test_facts_check_target_task_ignores_draft_facts(tmp_path, body):
    """mk.mt/1 / no-mt tasks: no draft rule runs (a stray facts/draft.json changes nothing)."""
    for meta in ({"mt": {"schema": "mk.mt/1", "phases": ["decode"]}, "widths": [1], "context_buckets": [1024]},
                 {"widths": [1], "context_buckets": [1024]}):
        a = U.facts_check(_task(tmp_path / "a", meta), meta)
        b = U.facts_check(_task(tmp_path / "b", meta, draft=body), meta)
        assert a == b and not _draft_probs(a)
        for d in ("a", "b"):
            import shutil
            shutil.rmtree(tmp_path / d)


# ------------------------------------------------------------------------------------------- informativeness

def _inf_task(tmp_path, meta, M, body=None, informative=True):
    return _task(tmp_path, meta, draft=body if body is not None else DF.facts(meta, M),
                 steps=DF.steps(meta, M, informative=informative))


def test_informative_capture_passes(tmp_path, meta, M):
    assert U.draft_informativeness_problems(_inf_task(tmp_path, meta, M), meta, FAM) == []


def test_uninformative_capture_refused_per_condition(tmp_path, meta, M):
    probs = U.draft_informativeness_problems(_inf_task(tmp_path, meta, M, informative=False), meta, FAM)
    got = sorted(p.split(":")[1].strip() for p in probs)
    assert got == ["hidden_rows_differ", "seed_has_pad", "seed_rows_differ", "topk_selecting_step"], probs
    assert all("does not hold on the capture" in p for p in probs)


def test_entry_norms_equal_refused(tmp_path, meta, M):
    b = DF.facts(meta, M)
    b["entry"]["norm_weights_rel"] = 0.0
    probs = U.draft_informativeness_problems(_inf_task(tmp_path, meta, M, body=b), meta, FAM)
    assert [p.split(":")[1].strip() for p in probs] == ["entry_norms_differ"]


def test_missing_evidence_fails_closed(tmp_path, meta, M):
    st = DF.steps(meta, M)
    for s in st["steps"]:
        s.pop("seed_distinct_rows", None)
    t = _task(tmp_path, meta, draft=DF.facts(meta, M), steps=st)
    probs = U.draft_informativeness_problems(t, meta, FAM)
    assert [p.split(":")[1].strip() for p in probs] == ["seed_rows_differ"]
    t2 = _task(tmp_path / "x", meta, steps=DF.steps(meta, M))           # no facts/draft.json at all
    probs = U.draft_informativeness_problems(t2, meta, FAM)
    assert {"entry_norms_differ", "topk_selecting_step"} <= {p.split(":")[1].strip() for p in probs}


def test_seed_conditions_vacuous_without_reuse_or_decode(tmp_path, M):
    m2 = DF.meta(M, draft_seed={"reuse": False, "width": None})
    st = DF.steps(m2, M)
    for s in st["steps"]:
        s.pop("seed_distinct_rows", None)
        s.pop("seed_rows_with_pad", None)
    t = _task(tmp_path, m2, draft=DF.facts(m2, M), steps=st)
    assert U.draft_informativeness_problems(t, m2, FAM) == []


def test_family_must_declare_each_condition(tmp_path, meta, M):
    t = _inf_task(tmp_path, meta, M)
    fam = {"informativeness": [r for r in INF if r["id"] != "seed_has_pad"]}
    assert any("declares no 'seed_has_pad'" in p for p in U.draft_informativeness_problems(t, meta, fam))
    fam = {"informativeness": [dict(r, record_only=True) if r["id"] == "seed_rows_differ" else r for r in INF]}
    assert any("'seed_rows_differ' is record_only" in p for p in U.draft_informativeness_problems(t, meta, fam))
    assert any("no loaded family" in p for p in U.draft_informativeness_problems(t, meta, None))
    fam = {"informativeness": INF + [{"id": "broken", "at": ["capture"], "require": "nosuchroot.x > 1"}]}
    assert any("broken" in p and "cannot be evaluated" in p for p in U.draft_informativeness_problems(t, meta, fam))


def test_target_task_informativeness_untouched(tmp_path, M):
    for meta in ({"mt": {"schema": "mk.mt/1", "phases": ["decode"]}}, {}, {"mt": {}}):
        assert U.draft_informativeness_problems(str(tmp_path), meta, None) == []


def test_run_static_reports_informativeness_at_s14(tmp_path, meta, M, monkeypatch):
    """run_static calls it right after check_topk_out (gate S14) with the loaded family."""
    calls = []
    for n in ("check_vendored", "check_meta", "check_regime_records", "check_control_strengths", "check_tie_rel",
              "check_framework", "check_hooks", "check_state_guard", "check_lite_static", "check_topk_out",
              "check_preflight_record"):
        monkeypatch.setattr(U, n, lambda *a, **k: None)
    monkeypatch.setattr(U, "check_family_pin", lambda *a, **k: None)
    monkeypatch.setattr(U, "_controls", lambda: type("C", (), {"check_task_controls": staticmethod(
        lambda *a, **k: None)}))
    monkeypatch.setattr(U, "draft_informativeness_problems",
                        lambda task, meta_, fam: calls.append(fam) or ["draft informativeness: x: y"])
    rep = U.Report()
    U.run_static(str(tmp_path), meta, rep, graph=False)
    assert calls == [None]
    assert rep.errors == ["draft informativeness: x: y"] and rep.error_gates == ["S14"]


# ------------------------------------------------------------------------------------------------ MKDRAFT3 G3
# The capture evidence: facts/draft.json "observed" (what the capture harness saw and checked) and the per-step
# evidence fields of facts/steps.json. Missing evidence and evidence that contradicts the facts are refused (each case
# below passes the judge of f908c1b5: no rule there looked at them).

def test_g3_facts_without_observed_refused(tmp_path, body, meta, M):
    b = copy.deepcopy(body)
    del b["observed"]
    p = U.draft_observed_problems(b, meta, M)
    assert len(p) == 1 and "no observed block" in p[0], p
    assert U.draft_fact_problems(b, meta, M) == []          # the declaration check (also a variant's) is unchanged
    assert U.draft_observed_problems(body, meta, M) == [] and U.draft_observed_problems(None, meta, M) == []
    probs = U.facts_check(_task(tmp_path, meta, draft=b, steps=DF.steps(meta, M)), meta)
    assert any("no observed block" in x for x in probs)     # the capture's facts are refused without it


@pytest.mark.parametrize("path,value,needle", [
    (("observed", "draft_calls"), "6", "observed.draft_calls '6' is not a count"),
    (("observed", "checked", "recycle"), None, "observed.checked.recycle None is not a count"),
    (("observed", "checked"), KeyError, "observed.checked.seq_lens_semantics None"),
    (("observed", "checked", "seq_lens_semantics"), 0, "seq_lens_semantics checked on 0"),
    (("observed", "checked", "extend_rows_rule"), 0, "extend_rows_rule checked on 0"),
    (("observed", "checked", "recycle"), 1, "recycle checked on 1 decode step"),
    (("observed", "checked", "row_map"), 0, "row_map checked on no decode step"),
    (("observed", "checked", "count_rule"), 0, "count_rule checked on no decode step"),
    (("observed", "checked", "seed"), 1, "the consumed seed checked on 1 of"),
    (("observed", "extend_steps"), 999, "recorded steps >"),
])
def test_g3_observed_missing_or_short_refused(body, meta, M, path, value, needle):
    b = _set(copy.deepcopy(body), path, value)
    assert any(needle in p for p in U.draft_observed_problems(b, meta, M)), U.draft_observed_problems(b, meta, M)


def test_g3_seed_checks_without_reuse_refused(M):
    m2 = DF.meta(M, draft_seed={"reuse": False, "width": None})
    b2 = DF.facts(m2, M)
    assert U.draft_observed_problems(b2, m2, M) == []
    b2["observed"]["checked"]["row_map"] = 3
    assert any("seed checks ['row_map'] without seed reuse" in p for p in U.draft_observed_problems(b2, m2, M))


def _step(st, phase):
    return next(s for s in st["steps"] if s["phase"] == phase)


@pytest.mark.parametrize("phase,key,value,needle", [
    ("draft_extend", "hidden_distinct_rows", KeyError, "no hidden_distinct_rows"),
    ("draft_decode", "hidden_distinct_rows", KeyError, "no hidden_distinct_rows"),
    ("draft_extend", "hidden_distinct_rows", 0, "hidden_distinct_rows 0 outside 1..tokens"),
    ("draft_extend", "hidden_distinct_rows", 99, "hidden_distinct_rows 99 outside 1..tokens"),
    ("draft_decode", "seed_distinct_rows", KeyError, "no seed_distinct_rows"),
    ("draft_decode", "seed_rows_with_pad", KeyError, "no seed_rows_with_pad"),
    ("draft_decode", "seed_distinct_rows", 0, "seed_distinct_rows 0 outside 1..num_reqs"),
    ("draft_decode", "seed_distinct_rows", 9, "seed_distinct_rows 9 outside 1..num_reqs"),
    ("draft_decode", "seed_rows_with_pad", 9, "seed_rows_with_pad 9 outside 0..num_reqs"),
    ("draft_decode", "seed_distinct_rows", "2", "no seed_distinct_rows"),
    ("draft_extend", "seed_distinct_rows", 1, "a draft_extend step consumes no seed"),
    ("draft_decode", "seq_lens", KeyError, "are not num_reqs"),
    ("draft_extend", "seq_lens", [5, 6], "are not num_reqs"),
])
def test_g3_step_evidence_missing_or_impossible_refused(meta, M, body, phase, key, value, needle):
    st = DF.steps(meta, M)
    assert U.draft_steps_problems(st, meta, M, body) == []
    bad = copy.deepcopy(st)
    s = _step(bad, phase)
    if value is KeyError:
        del s[key]
    else:
        s[key] = value
    probs = U.draft_steps_problems(bad, meta, M, body)
    assert any(needle in p for p in probs), probs


def test_g3_seed_evidence_contradicting_no_reuse_refused(M):
    m2 = DF.meta(M, draft_seed={"reuse": False, "width": None})
    b2 = DF.facts(m2, M)
    st = DF.steps(m2, M)
    assert U.draft_steps_problems(st, m2, M, b2) == []
    _step(st, "draft_decode")["seed_distinct_rows"] = 1
    assert any("facts/draft.json seed.reuse is false" in p for p in U.draft_steps_problems(st, m2, M, b2))
    # facts say reuse false while the declaration says reuse: the facts' word decides which evidence must be there
    st2 = DF.steps(DF.meta(M), M)
    assert any("seed.reuse is false" in p for p in U.draft_steps_problems(st2, DF.meta(M), M, b2))


def test_g3_observed_counts_must_be_the_steps(meta, M, body):
    st = DF.steps(meta, M)
    b = copy.deepcopy(body)
    b["observed"]["decode_steps"] -= 1
    assert any("draft_decode step(s) != facts/draft.json observed.decode_steps" in p
               for p in U.draft_steps_problems(st, meta, M, b))
    short = {"steps": st["steps"][:-1]}                     # evidence from another (shorter) capture
    assert any("observed.decode_steps" in p for p in U.draft_steps_problems(short, meta, M, body))


def test_g3_facts_check_refuses_steps_without_evidence(tmp_path, meta, body, M):
    st = DF.steps(meta, M)
    for s in st["steps"]:
        for k in ("hidden_distinct_rows", "seed_distinct_rows", "seed_rows_with_pad"):
            s.pop(k, None)
    probs = U.facts_check(_task(tmp_path, meta, draft=body, steps=st), meta)
    assert any("no hidden_distinct_rows" in p for p in probs) and any("no seed_distinct_rows" in p for p in probs)
    assert not any("no hidden_distinct_rows" in p
                   for p in U.facts_check(_task(tmp_path / "ok", meta, draft=body, steps=DF.steps(meta, M)), meta))


# ------------------------------------------------------------------------------------------------ kfix M1
# The drafter facts are tied to the stamped capture harness IN THE JUDGE: cases.json generator.*_draft (exactly one),
# its files == hooks/, facts/draft.json observed.script / version == the stamp, observed.graph_capture_calls a count.
# Every refusal below passes the judge of fba35508 (no rule there read the stamp or observed.script / version).

def _harness_probs(probs):
    return [p for p in probs if "generator" in p or "observed.script" in p or "observed.version" in p
            or "graph_capture_calls" in p]


def test_kfix_stamped_capture_passes(tmp_path, meta, body, M):
    t = _task(tmp_path, meta, draft=body, steps=DF.steps(meta, M))
    assert U.draft_harness_problems(t, json.load(open(os.path.join(t, "cases.json"))), body) == []
    assert _draft_probs(U.facts_check(t, meta)) == []


def test_kfix_missing_stamp_refused(tmp_path, meta, body, M):
    for i, stamp in enumerate((None, {"mt": {}}, {"mt": {}, "sglang_draft": "x"},
                               {"mt": {}, "a_draft": {}, "b_draft": {}})):
        t = _task(tmp_path / str(i), meta, draft=body, steps=DF.steps(meta, M), stamp=stamp)
        probs = _harness_probs(U.facts_check(t, meta))
        assert probs and _draft_probs(probs) == probs, (stamp, probs)


def test_kfix_stamp_key_read_generically(tmp_path, meta, body, M):
    """the stamp key is read by its suffix (write_cases: generator.<framework>_draft), never by a framework name"""
    t = tmp_path / "x"
    _task(tmp_path / "x", meta, draft=body, steps=DF.steps(meta, M))
    hooks = t / "task" / "hooks"
    probs = U.facts_check(_task(tmp_path / "y", meta, draft=body, steps=DF.steps(meta, M),
                                stamp={"otherfw_draft": _stamp(hooks)}), meta)
    assert _draft_probs(probs) == []


@pytest.mark.parametrize("edit,needle", [
    (lambda st, h: (h / "fw_sglang_draft.py").write_bytes(b"# edited\n"), "hooks/fw_sglang_draft.py differs"),
    (lambda st, h: (h / "draft_capture_sglang.py").unlink(), "hooks/draft_capture_sglang.py missing"),
    (lambda st, h: st["files"].pop("draft_capture_sglang.py"), "does not hash its own script"),
    (lambda st, h: st["files"].update({"../x.py": "0"}), "is not a hooks/ file"),
    (lambda st, h: st["files"].clear(), "no files"),
    (lambda st, h: st.update(version=1), "version 1"),
    (lambda st, h: st.update(script=""), "script ''"),
])
def test_kfix_stamp_vs_hooks_refused(tmp_path, meta, body, M, edit, needle):
    t = _task(tmp_path, meta, draft=body, steps=DF.steps(meta, M))
    man = json.load(open(os.path.join(t, "cases.json")))
    edit(man["generator"]["sglang_draft"], tmp_path / "task" / "hooks")
    (tmp_path / "task" / "cases.json").write_text(json.dumps(man))
    probs = U.facts_check(t, meta)
    assert any(needle in p for p in probs), probs


@pytest.mark.parametrize("path,value,needle", [
    (("observed", "script"), "hand_written.py", "observed.script 'hand_written.py' != generator.sglang_draft.script"),
    (("observed", "script"), KeyError, "observed.script None"),
    (("observed", "version"), "2", "observed.version '2' != generator.sglang_draft.version '1'"),
    (("observed", "version"), 1, "observed.version 1"),
    (("observed", "version"), KeyError, "observed.version None"),
    (("observed", "graph_capture_calls"), KeyError, "graph_capture_calls None is not a count"),
    (("observed", "graph_capture_calls"), -1, "graph_capture_calls -1 is not a count"),
    (("observed", "graph_capture_calls"), True, "graph_capture_calls True is not a count"),
])
def test_kfix_observed_not_from_the_stamped_harness_refused(tmp_path, meta, body, M, path, value, needle):
    b = _set(copy.deepcopy(body), path, value)
    probs = U.facts_check(_task(tmp_path, meta, draft=b, steps=DF.steps(meta, M)), meta)
    assert any(needle in p for p in probs), probs


def test_kfix_target_task_needs_no_stamp(tmp_path, body):
    """mk.mt/1 / no-mt tasks: the harness tie never runs (no stamp, a stray stamp: the same problems)."""
    for meta in ({"mt": {"schema": "mk.mt/1", "phases": ["decode"]}, "widths": [1], "context_buckets": [1024]},
                 {"widths": [1], "context_buckets": [1024]}):
        a = U.facts_check(_task(tmp_path / "a", meta, stamp=None), meta)
        b = U.facts_check(_task(tmp_path / "b", meta, draft=body, stamp={"x_draft": {}}), meta)
        assert a == b and not _harness_probs(a)
        import shutil
        shutil.rmtree(tmp_path / "a")
        shutil.rmtree(tmp_path / "b")
