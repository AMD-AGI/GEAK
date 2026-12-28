"""MKDRAFT5-1 (MKDRAFT4-4): per-phase seq_lens semantics of a drafter task.

ca4 (observed on GPU, draft4/explore/x3): draft_extend seq_lens = P + Q (``prefix_plus_q``), every draft_decode chain
step j of a cycle seq_lens = P_r + a_r (``chain_base``: constant along the chain; the step at position P + a - 1 + j
gives position - j + 1). facts/draft.json ``seq_lens_semantics`` becomes the per-phase record
{draft_extend, draft_decode}; the legacy single value (prefix_plus_q / prefix_excl_q) stays accepted only as that rule
on BOTH phases, checked exactly as strictly. ``ut_gates.draft_steps_problems`` checks EVERY recorded step's seq_lens
against its positions under the declared rule (before: never checked). The recorder writes the chain index
(``chain_step``) per row and always the per-phase record; the harness ProbeEnv and probe_seq_draft read it per phase.
Fails on 08a35956 (no per-phase rule, no chain_base, no step check)."""
import copy
import importlib.util
import json
import os
import sys
import types

import pytest

import draft_fixture as DF

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates as U  # noqa: E402

CA4 = {"draft_extend": "prefix_plus_q", "draft_decode": "chain_base"}
PSD = os.path.join(LAYER, "examples", "probe_sequences", "probe_seq_draft.py")


@pytest.fixture(scope="module")
def M():
    return U._mt()


@pytest.fixture()
def meta(M):
    return DF.meta(M)


def ca4_steps(meta_, M, sem=CA4):
    """facts/steps.json of a capture whose steps carry positions / chain_step and seq_lens by ``sem`` (per phase)."""
    st = DF.steps(meta_, M)
    d = meta_["mt"]["draft"]
    i = 0
    for e in M.deploy_grid(meta_):
        if e["phase"] != M.DRAFT_EXTEND:
            continue
        lay = M.draft_step_layout(e["ctx_list"], d["q_per_req"], d["chain"], e["ctx_list"], [d["q_per_req"]] * e["R"])
        for s in lay["subs"]:
            row = st["steps"][i]
            rule = sem[s["phase"]] if isinstance(sem, dict) else sem
            row["positions"] = list(s["positions"])
            row["chain_step"] = int(s.get("step") or 0)
            row["seq_lens"] = M.draft_seq_lens(s["phase"], rule, s["positions"], s["R"], s.get("step"))
            i += 1
    return st


def body_with(meta_, M, sem):
    b = DF.facts(meta_, M)
    b["seq_lens_semantics"] = copy.deepcopy(sem)
    return b


# ------------------------------------------------------------------------------------------------ the case model

def test_rules_normalised(M):
    assert M.CHAIN_BASE == "chain_base"
    assert set(M.DRAFT_SEQ_LENS_RULES) == set(M.DRAFT_PHASES)
    assert "chain_base" in M.DRAFT_SEQ_LENS_RULES["draft_decode"]
    assert "chain_base" not in M.DRAFT_SEQ_LENS_RULES["draft_extend"]
    assert M.draft_seq_lens_rules(CA4) == CA4
    assert M.draft_seq_lens_rules("prefix_plus_q") == {"draft_extend": "prefix_plus_q", "draft_decode": "prefix_plus_q"}
    assert M.draft_seq_lens_rules("prefix_excl_q") == {"draft_extend": "prefix_excl_q", "draft_decode": "prefix_excl_q"}
    for bad in ("chain_base", "prefix", None, {}, {"draft_extend": "prefix_plus_q"},
                {"draft_extend": "chain_base", "draft_decode": "chain_base"},
                dict(CA4, decode="prefix_plus_q"), {"draft_extend": "prefix_plus_q", "draft_decode": "prefix"}):
        with pytest.raises(M.CaseError):
            M.draft_seq_lens_rules(bad)


def test_seq_lens_from_positions_match_the_layout(M):
    """Every rule's seq_lens derived from the sub-step's positions == the layout's own values."""
    lay = M.draft_step_layout([10, 40], 3, 4, [10, 40], [3, 1])
    ext, decs = lay["subs"][0], lay["subs"][1:]
    assert M.draft_seq_lens("draft_extend", "prefix_plus_q", ext["positions"], 2) == ext["seq_lens"] == [13, 43]
    assert M.draft_seq_lens("draft_extend", "prefix_excl_q", ext["positions"], 2) == ext["prefix"] == [10, 40]
    with pytest.raises(M.CaseError):
        M.draft_seq_lens("draft_extend", "chain_base", ext["positions"], 2, 0)
    for s in decs:
        j = s["step"]
        assert M.draft_seq_lens("draft_decode", "prefix_plus_q", s["positions"], 2, j) == s["seq_lens"]
        assert M.draft_seq_lens("draft_decode", "prefix_excl_q", s["positions"], 2, j) == s["prefix"]
        assert M.draft_seq_lens("draft_decode", "chain_base", s["positions"], 2, j) == [10 + 3, 40 + 1]   # P + a
    with pytest.raises(M.CaseError):
        M.draft_seq_lens("draft_decode", "chain_base", decs[0]["positions"], 2, None)    # no chain index: refused
    with pytest.raises(M.CaseError):
        M.draft_seq_lens("draft_decode", "chain_base", decs[0]["positions"], 2, 0)
    with pytest.raises(M.CaseError):
        M.draft_seq_lens("draft_extend", "prefix_plus_q", ext["positions"][:-1], 2)       # rows != R x Q


# ------------------------------------------------------------------------------------------------ draft_fact_problems

def test_fact_per_phase_accepted_and_refused(meta, M):
    assert U.draft_fact_problems(body_with(meta, M, CA4), meta, M) == []
    assert U.draft_fact_problems(body_with(meta, M, "prefix_plus_q"), meta, M) == []        # legacy single value
    for bad, needle in (("chain_base", "seq_lens_semantics 'chain_base'"),
                        ({"draft_extend": "prefix_plus_q"}, "seq_lens_semantics"),
                        ({"draft_extend": "chain_base", "draft_decode": "chain_base"}, "seq_lens_semantics"),
                        (dict(CA4, decode="x"), "seq_lens_semantics")):
        probs = U.draft_fact_problems(body_with(meta, M, bad), meta, M)
        assert any(needle in p for p in probs), (bad, probs)


# ------------------------------------------------------------------------------------------------ draft_steps_problems

def test_every_step_checked_under_the_declared_rule(meta, M):
    st, body = ca4_steps(meta, M), body_with(meta, M, CA4)
    assert U.draft_steps_problems(st, meta, M, body) == []
    # the same capture declared with one value for both phases: its decode steps are not prefix + 1
    probs = U.draft_steps_problems(st, meta, M, body_with(meta, M, "prefix_plus_q"))
    assert any("draft_decode step" in p and "seq_lens" in p and "prefix_plus_q" in p for p in probs), probs
    assert not any("draft_extend step" in p for p in probs)
    # legacy single value, consistent steps: accepted (checked as strictly)
    st2 = ca4_steps(meta, M, sem="prefix_plus_q")
    assert U.draft_steps_problems(st2, meta, M, body_with(meta, M, "prefix_plus_q")) == []
    st3 = ca4_steps(meta, M, sem="prefix_excl_q")
    assert U.draft_steps_problems(st3, meta, M, body_with(meta, M, "prefix_excl_q")) == []
    assert U.draft_steps_problems(st3, meta, M, body_with(meta, M, "prefix_plus_q")) != []


@pytest.mark.parametrize("phase,edit,needle", [
    ("draft_extend", lambda s: s.__setitem__("seq_lens", [x + 1 for x in s["seq_lens"]]), "!= prefix_plus_q"),
    ("draft_decode", lambda s: s.__setitem__("seq_lens", [x + 1 for x in s["seq_lens"]]), "!= chain_base"),
    ("draft_decode", lambda s: s.pop("positions"), "positions"),
    ("draft_extend", lambda s: s.pop("positions"), "positions"),
    ("draft_extend", lambda s: s.__setitem__("positions", s["positions"][:-1]), "positions"),
    ("draft_extend", lambda s: s["positions"].__setitem__(1, s["positions"][1] + 5), "positions"),
    ("draft_decode", lambda s: s.pop("chain_step"), "chain_step"),
    ("draft_decode", lambda s: s.__setitem__("chain_step", 0), "chain_step"),
    ("draft_decode", lambda s: s.__setitem__("chain_step", 9), "chain_step"),
    ("draft_decode", lambda s: s.__setitem__("chain_step", "1"), "chain_step"),
    ("draft_extend", lambda s: s.__setitem__("chain_step", 2), "chain_step"),
])
def test_step_check_refuses(meta, M, phase, edit, needle):
    st, body = ca4_steps(meta, M), body_with(meta, M, CA4)
    s = next(x for x in st["steps"] if x["phase"] == phase and x.get("chain_step", 0) in (0, 2))
    edit(s)
    probs = U.draft_steps_problems(st, meta, M, body)
    assert any(needle in p for p in probs), probs


def test_no_rule_no_pass(meta, M):
    """Without a readable seq_lens_semantics the steps cannot be checked: refused (fail closed)."""
    st = ca4_steps(meta, M)
    assert any("seq_lens" in p for p in U.draft_steps_problems(st, meta, M, None))
    assert any("seq_lens" in p for p in U.draft_steps_problems(st, meta, M, body_with(meta, M, "chain_base")))


def test_facts_check_wires_the_step_check(tmp_path, meta, M):
    """The fixture's old combination (facts prefix_excl_q, steps on the case model's prefix + 1) is now refused."""
    t = tmp_path / "task"
    (t / "facts").mkdir(parents=True)
    for n in U.FACT_FILES:
        (t / "facts" / f"{n}.json").write_text("{}")
    st = ca4_steps(meta, M, sem="prefix_plus_q")
    (t / "facts" / "steps.json").write_text(json.dumps(st))
    (t / "facts" / "draft.json").write_text(json.dumps(body_with(meta, M, "prefix_excl_q")))
    (t / "meta.json").write_text(json.dumps(meta))
    probs = U.facts_check(str(t), meta)
    assert any("!= prefix_excl_q" in p for p in probs), probs


# ------------------------------------------------------------------------------------------------ the recorder / env

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def hooks(tmp_path):
    vh = _load("_t_dslp_vh", os.path.join(LAYER, "tools", "vendor_hooks.py"))
    d = tmp_path / "task" / "hooks"
    vh.vendor("sglang", str(d), draft=True)
    before = set(sys.modules)
    yield d
    for k in set(sys.modules) - before:
        sys.modules.pop(k, None)


def test_recorder_rows_carry_chain_step_and_merge_keeps_it(hooks):
    torch = pytest.importorskip("torch")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_draft_capture_sglang as T
    DC = _load(f"_t_dslp_dc_{abs(hash(str(hooks)))}", str(hooks / "draft_capture_sglang.py"))
    p = hooks.parent / "_fake_nextn_dslp.py"
    p.write_text(T.ENTRY_SRC)
    nx = _load(f"_fake_nextn_dslp_{abs(hash(str(p)))}", str(p)).FakeNextN(torch.nn.Parameter(torch.zeros(10, T.H)))
    rec = T._recorder(DC, nx)
    with rec.recording():
        T.run_cycle(nx, T.PREFIX, T.ACCEPT, gen=torch.Generator().manual_seed(0))
    rec.remove()
    assert [r["chain_step"] for r in rec.rows] == [0] + list(range(1, T.CHAIN + 1))
    # both phases agree (prefix_excl_q in the fake): still the per-phase record (never collapsed to one value)
    assert rec.observed(T.KV)["seq_lens_semantics"] == {"draft_extend": "prefix_excl_q", "draft_decode": "prefix_excl_q"}
    steps = {"steps": [{k: r[k] for k in ("phase", "num_reqs", "tokens", "seq_lens")} | {"index": i}
                       for i, r in enumerate(rec.rows)]}
    out = DC.merge_evidence(steps, rec.rows)
    assert [s["chain_step"] for s in out["steps"]] == [0] + list(range(1, T.CHAIN + 1))


def test_probe_env_reads_per_phase(hooks, meta, M):
    t = hooks.parent
    (t / "facts").mkdir()
    H = _load(f"_t_dslp_h_{abs(hash(str(t)))}", str(hooks / "draft_harness_sglang.py"))
    for sem, want in ((CA4, CA4), ("prefix_excl_q", {"draft_extend": "prefix_excl_q", "draft_decode": "prefix_excl_q"})):
        (t / "facts" / "draft.json").write_text(json.dumps({"seq_lens_semantics": sem}))
        env = H.ProbeEnv(types.SimpleNamespace(meta=meta, steps=4), str(t))
        assert env.seq_lens_semantics == want
    for bad in ("chain_base", {"draft_extend": "prefix_plus_q"}, None):
        (t / "facts" / "draft.json").write_text(json.dumps({"seq_lens_semantics": bad}))
        with pytest.raises(Exception, match="seq_lens_semantics"):
            H.ProbeEnv(types.SimpleNamespace(meta=meta, steps=4), str(t))


class _Env:
    def __init__(self, meta_, M, sem):
        self.meta, self.M, self.seq_lens_semantics, self.steps = meta_, M, sem, 0
        self.kv = object()

    def draft_kv(self, prefix, spare):
        return self.kv

    def draft_args(self, sub, kv):
        rule = self.seq_lens_semantics[sub["phase"]] if isinstance(self.seq_lens_semantics, dict) \
            else self.seq_lens_semantics
        sl = self.M.draft_seq_lens(sub["phase"], rule, sub["positions"], sub["R"], sub.get("step"))
        return [list(sub["positions"]), kv], {"seq_lens": sl}

    def positions_of(self, a, kw):
        return a[0]

    def seq_lens_of(self, a, kw):
        return kw["seq_lens"]

    def kv_of(self, a, kw):
        return a[1]


def test_probe_seq_draft_builds_per_phase(meta, M):
    S = _load("_t_dslp_psd", PSD)
    MT = S._mt()
    seq = S.probe_sequences_for(None, _Env(meta, MT, CA4), "cached", "draft_decode", 4)
    dec = [s for s in seq if s["phase"] == "draft_decode"]
    assert dec and all(s["args"][1]["seq_lens"] == [p - s["draft"]["sub"] + 1 for p in s["positions"]] for s in dec)
    # an env whose decode steps carry prefix + 1 while the facts say chain_base: refused
    env = _Env(meta, MT, {"draft_extend": "prefix_plus_q", "draft_decode": "prefix_plus_q"})
    env.seq_lens_semantics = CA4
    env.draft_args = lambda sub, kv: ([list(sub["positions"]), kv], {"seq_lens": list(sub["seq_lens"])})
    with pytest.raises(S.ProbeSeqError, match="built seq_lens"):
        S.probe_sequences_for(None, env, "cached", "draft_decode", 4)
