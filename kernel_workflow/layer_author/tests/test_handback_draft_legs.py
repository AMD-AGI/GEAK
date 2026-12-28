"""MKDRAFT3-hb: the drafter hand-back GPU legs (handback_check.gpu_draft_legs / build_variant(draft=) /
draft_variant_meta / draft_variant_facts / draft_variant_admission_problems / draft_leg_readiness /
gpu_check_draft / draft_fallback_evidence / draft_boundary_evidence), CPU only: the GPU legs are fakes that see the
variant task dirs (and, in one test, the real mk_runtime.step_draft.DraftGate writing the [mk_step] records the
evidence check reads).

FALLBACK legs (other R / Q / chain / context / seed reuse / seed width, first call under capture) must be native
byte for byte AND show the adapter's native routing; BOUNDARY legs (the extreme supported R x contexts, every
supported phase) must pass the gate AND show the kernel's engagement. A leg runs only when everything it needs exists
(variant admissible, kernel_src/mk_runtime/step_draft.py, the KUT-required hook entries, layer_hooks.py DRAFT_HARNESS
driving what the leg needs); otherwise it is refused with the missing item and no GPU leg runs."""
import copy
import io
import json
import os
import subprocess
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LA = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
TOOLS = os.path.join(LA, "skills", "layer-optimize", "tools")
sys.path.insert(0, TOOLS)

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402
import pack_handback as PK  # noqa: E402

UM = HC.UM
DPH = ["draft_extend", "draft_decode"]
Q, CHAIN, W = 3, 2, 2048
DRAFT = {"algorithm": "EAGLE", "q_per_req": Q, "chain": CHAIN, "topk": 1, "ragged": "static", "num_reqs": [1, 2, 4],
         "accept_patterns": ["all", "one"], "seed": {"reuse": True, "width": W}}
ALL_DRIVES = sorted(getattr(HC, "DRAFT_DRIVES", {}))   # getattr: the base revision has none (fail-before log)
RUNTIME = os.path.join(LA, "runtime", "mk_runtime")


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


def draft_meta(phases=DPH, draft=None, buckets=(1024, 2048)):
    m = {"widths": [], "context_buckets": list(buckets),
         "mt": {"schema": "mk.mt/2", "phases": list(phases), "draft": copy.deepcopy(draft or DRAFT)}}
    m["widths"] = sorted({e["T"] for e in UM.deploy_grid(m)})
    return m


def facts_of(meta):
    """facts/draft.json consistent with ``meta`` (the KUT draft fixture's shape: GLM-5.3 NextN on SGLang ca4)."""
    d = meta["mt"]["draft"]
    grid = UM.deploy_grid(meta)
    reuse = bool(d["seed"]["reuse"])
    return {
        "schema": "mk.facts/1", "phase": "draft", "framework": "sglang", "spec_algorithm": "EAGLE",
        "draft_class": "sglang.srt.models.deepseek_nextn:DeepseekModelNextN", "draft_layer_ids": [78],
        "q_per_req": d["q_per_req"], "chain": d["chain"], "num_steps": d["chain"] + 1, "topk": 1, "ragged": "static",
        "seq_lens_semantics": "prefix_excl_q", "extend_rows_rule": "verify_rows",
        "entry": {"form": "eh_proj(cat(enorm(e), hnorm(h)))", "concat_order": ["e", "h"],
                  "eps": {"enorm": 1e-5, "hnorm": 1e-5}, "eps_shared": False, "pos0_mask": False,
                  "eh_proj": {"dtype": "bfloat16", "shape": [6144, 12288], "tp": "replicated"},
                  "norm_weights_rel": 0.37},
        "hidden": {"extend_source": "spec_info.hidden_states", "recycle": "post_final_norm"},
        "seed": ({"reuse": True, "mechanism": "index_share_for_mtp_iteration", "width": d["seed"]["width"],
                  "index_kpool": d["seed"]["width"] - 2047, "dtype": "int32", "pad": -1,
                  "row_map": "last_accepted_row", "select": "dsa_seed_topk_select", "count_rule": "valid_entries",
                  "chain_reuse": "every_decode_step"} if reuse else {"reuse": False, "mechanism": None, "width": None}),
        "logits_rows": {"draft_extend": "selected_per_request", "draft_decode": "all"},
        "layer": {"index_topk": 2048, "own_indexer": True},
        "kv": {"pool": "draft", "separate_from_target": True, "caches": [{"key": "attn_mqa"}, {"key": "index_k"}]},
        "sampling": {"greedy_only": True, "rejection_sampling": False},
        "num_reqs": sorted({e["R"] for e in grid}),
        "widths": {ph: sorted({e["T"] for e in grid if e["phase"] == ph}) for ph in DPH
                   if any(e["phase"] == ph for e in grid)},
        "source": {"meta_mt_draft": copy.deepcopy(d)}}


HOOK_ENTRIES = ("call", "timing_cases", "random_shapes", "eager_cases", "sequence_cases", "independence_pair",
                "kv_rows", "probe_sequences")


def hooks_text(harness="full", entries=HOOK_ENTRIES):
    t = FX.hooks_py([1], [1024])
    for e in entries:
        t += f"\n\ndef {e}(*a, **k):\n    pass\n"
    if harness == "full":
        t += f"\n\nDRAFT_HARNESS = {{\"schema\": \"mk.draft_harness/1\", \"drives\": {json.dumps(ALL_DRIVES)}}}\n"
    elif harness is not None:
        t += f"\n\n{harness}\n"
    return t


def _integrity(task):
    import importlib.util
    spec = importlib.util.spec_from_file_location("hbdl_integrity", os.path.join(task, "mk_ut", "integrity.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_drafter(e, draft=None, harness="full", entries=HOOK_ENTRIES, runtime=True, contract_cases=None):
    """hb_fixture's decode task turned into a declared, admissible DRAFTER task (SGLang, meta.mt mk.mt/2, the draft
    cases, a complete facts/draft.json, the hook entries, DRAFT_HARNESS), packed; ``runtime``: the hand-back
    kernel_src carries mk_runtime/step_draft.py."""
    task = e["task"]
    meta = FX.r(os.path.join(task, "meta.json"))
    dm = draft_meta(draft=draft)
    meta.update(mt=dm["mt"], phases=list(DPH), widths=dm["widths"])
    meta["framework"] = {"name": "sglang", "version": "ca4"}
    meta["regime"]["framework"] = "sglang"
    meta["regime"]["engine"] = {"tp_size": 2, "speculative_num_draft_tokens": Q, "speculative_num_steps": CHAIN + 1,
                                "context_length": 2051}      # MKCTX1: harness == deployed maximum, pinned
    meta["regime"]["serve_flags"] = ["--tp", "2", "--context-length", "2051"]
    os.remove(os.path.join(task, "meta.json"))
    FX.w(os.path.join(task, "meta.json"), meta)
    man = FX.manifest([1], [1024])
    man["layer_cases"] = [UM.make_case(g["phase"], g["R"], g["Q"], g["ctx_list"], steps=7, seeds=[100 + i])
                          for i, g in enumerate(UM.deploy_grid(meta))]
    man["sequence"]["from"] = man["layer_cases"][0]["sig"]
    man["workload"]["weights"] = {c["sig"]: 0.1 for c in man["layer_cases"]}
    os.remove(os.path.join(task, "cases.json"))
    FX.w(os.path.join(task, "cases.json"), man)
    FX.w(os.path.join(task, "facts", "draft.json"), facts_of(meta))
    os.remove(os.path.join(task, "layer_hooks.py"))
    FX.w(os.path.join(task, "layer_hooks.py"), hooks_text(harness, entries))
    ut = FX.r(os.path.join(task, "run", "ut_result.json"))
    ut.update(phases=UM.phases_of(meta), cases=UM.support_cases(meta))
    FX.w(os.path.join(task, "run", "ut_result.json"), ut)
    sj = FX.r(os.path.join(e["contract"], "stages.json"))
    sj["widths"] = list(meta["widths"])
    if contract_cases is not None:
        sj["cases"] = contract_cases
    FX.w(os.path.join(e["contract"], "stages.json"), sj)
    _integrity(task).pin(task, ["cases.json", "layer_hooks.py", "facts", "mk_ut", "unittest.py"])
    # MKCTX1: a drafter phase keeps its bucket label as max_context: the toy adapter claims 2048
    ks = os.path.join(e["work"], "direct", "installed", "kernel_src")
    FX.kernel_src(ks, adapter=FX.ADAPTER.replace('"max_context": 2050', '"max_context": 2048'))
    dv = os.path.join(e["work"], "verdict", "direct.json")
    FX.w(dv, dict(FX.r(dv), kernel_src_sha=HC.FG.tree_sha(ks)))
    r = PK.pack(task, e["work"], e["out"])
    assert r["ok"], r["problems"]
    if runtime:
        FX.w(os.path.join(e["out"], "kernel_src", "mk_runtime", "step_draft.py"),
             open(os.path.join(RUNTIME, "step_draft.py")).read())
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


def skip_line(step, reason="x"):
    return "[mk_step] " + json.dumps({"event": "skipped", "layer": "MkDeepseekModelNextN", "step": step,
                                      "reason": reason, "fallback": "native"}, sort_keys=True)


def leg_steps(leg):
    """The ``[phase, T, R, Q]`` step shapes of a leg (MKDRAFT3-LFIX m1: the evidence matches records to them)."""
    return [[p, r * q, r, q] for p, r, q, _ in leg["cases"]]


def native_log(leg):
    """The log of a fallback leg whose adapter routed every candidate phase native (one record per step shape)."""
    reason = HC.DRAFT_CAPTURE_FIRST if leg["leg"] == "fallback_capture_first" else "not a supported case"
    return "\n".join(skip_line(st, reason) for st in leg_steps(leg)) + "\nCORRECTNESS: PASS\n"


GATE_OK = {"ok": True, "launches_per_layer": 1, "problems": [],
           "checks": {"hollow": {"correctness": "FAIL"}, "census": {"exit": 0}},
           "guard_engagement": {"verdict": "engaged"}}


def run_gpu(e, run_log=native_log, run_result=None, gate_result=None, name="gpu", support_edit=None):
    seen = {"run": [], "gate": []}
    legs = {}

    def run(d, log):
        seen["run"].append(d)
        leg = legs[d]
        with open(log, "w") as fh:
            fh.write(run_log(leg))
        return dict(run_result or {"correctness": "PASS"}, log=log)

    def gate(d, out):
        seen["gate"].append(d)
        return copy.deepcopy(gate_result(legs[d]) if callable(gate_result) else (gate_result or GATE_OK))
    meta = FX.r(os.path.join(e["task"], "meta.json"))
    support = FX.r(os.path.join(e["out"], "support.json"))
    if support_edit is not None:
        support_edit(support)
    orig = HC.build_variant

    def spy(*a, **k):
        d = orig(*a, **k)
        if k.get("draft") is not None:
            legs[d] = k["draft"]
        return d
    HC.build_variant = spy
    try:
        r = HC.gpu_check(e["out"], e["task"], meta, support, os.path.join(e["d"], name), run=run, gate=gate,
                         flat=lambda: {}, meta_patch=FX.META_PATCH)
    finally:
        HC.build_variant = orig
    return r, seen


def _legs(r):
    return {x["leg"]: x for x in r["fallback"]["draft"] + r["boundary"]["draft"]}


def _files_sha(root):
    return {rel: HC._sha(os.path.join(root, rel)) for rel in HC._files(root)}


# ---------------------------------------------------------------------------------------------------------------
# which legs (CPU)
# ---------------------------------------------------------------------------------------------------------------

def _support(meta, keep=None):
    cs = [c for c in UM.support_cases(meta) if keep is None or keep(c)]
    return {"phases": [p for p in DPH if any(c["phase"] == p for c in cs)], "cases": cs, "max_context": 2048}


def test_gpu_draft_legs_both_phases():
    meta = draft_meta()
    legs = HC.gpu_draft_legs(meta, _support(meta))
    by = {x["leg"]: x for x in legs}
    assert list(by) == ["boundary", "fallback_num_reqs", "fallback_q_per_req", "fallback_chain", "fallback_context",
                        "fallback_seed_reuse_off", "fallback_seed_width", "fallback_capture_first"]
    b = by["boundary"]
    assert (b["kind"], b["phases"], b["num_reqs"], b["ctxs"], b["q_per_req"], b["chain"], b["seed"], b["tol"]) == \
        ("boundary", DPH, [1, 4], [1024, 2048], Q, CHAIN, DRAFT["seed"], None)
    assert b["needs"] == ["variant_grid", "extend_as_deployed"]
    sup = HC.support_triples(_support(meta))
    assert all((p, r * q, q) in sup for p, r, q, _ in b["cases"])
    f = by["fallback_num_reqs"]
    assert f["num_reqs"] == [5] and "num_reqs" in f["needs"] and f["tol"] == HC.FALLBACK_TOL
    assert all((p, r * q, q) not in sup for p, r, q, _ in f["cases"])
    assert by["fallback_q_per_req"]["q_per_req"] == Q + 1 and by["fallback_q_per_req"]["needs"][-1] == "q_per_req"
    assert all((p, r * q, q) not in sup for p, r, q, _ in by["fallback_q_per_req"]["cases"] if p == "draft_extend")
    assert by["fallback_chain"]["chain"] == CHAIN + 1
    assert by["fallback_context"]["ctxs"] == [4096] and by["fallback_context"]["num_reqs"] == [1]
    assert by["fallback_seed_reuse_off"]["seed"] == {"reuse": False, "width": None}
    assert by["fallback_seed_width"]["seed"] == {"reuse": True, "width": W + 1}
    assert by["fallback_capture_first"]["needs"][-1] == "capture_first"
    for x in legs:
        if x["kind"] == "fallback":
            assert x["phases"] == DPH and x["tol"] == HC.FALLBACK_TOL and not x.get("refused")


def test_gpu_draft_legs_contract_narrowing():
    meta = draft_meta()
    # a frozen R the contract dropped is the R fallback (no "num_reqs" drive needed: the capture held it)
    legs = {x["leg"]: x for x in HC.gpu_draft_legs(meta, _support(meta, lambda c: c["width"] // c["q_per_req"] != 2))}
    assert legs["fallback_num_reqs"]["num_reqs"] == [2] and "num_reqs" not in legs["fallback_num_reqs"]["needs"]
    # extend narrowed away: the boundary runs draft_decode (its extend native), the fallbacks every frozen phase
    legs = {x["leg"]: x for x in HC.gpu_draft_legs(meta, _support(meta, lambda c: c["phase"] == "draft_decode"))}
    assert legs["boundary"]["phases"] == ["draft_decode"]
    assert legs["boundary"]["needs"] == ["variant_grid", "extend_as_deployed"]
    assert legs["fallback_q_per_req"]["phases"] == DPH
    assert legs["fallback_capture_first"]["phases"] == ["draft_decode"]   # an unsupported phase is never "first"
    # R kept for one phase only: one boundary leg per group of phases holding the R
    legs = {x["leg"]: x for x in HC.gpu_draft_legs(meta, _support(
        meta, lambda c: c["phase"] == "draft_extend" or c["width"] == 1))}
    assert (legs["boundary"]["num_reqs"], legs["boundary"]["phases"]) == ([1], DPH)
    assert (legs["boundary_draft_extend"]["num_reqs"], legs["boundary_draft_extend"]["phases"]) == \
        ([4], ["draft_extend"])
    assert legs["boundary_draft_extend"]["needs"] == ["variant_grid"]
    assert legs["fallback_num_reqs"]["num_reqs"] == [5]


def test_gpu_draft_legs_no_seed_reuse_and_target():
    meta = draft_meta(draft=dict(DRAFT, seed={"reuse": False, "width": None}))
    legs = {x["leg"]: x for x in HC.gpu_draft_legs(meta, _support(meta))}
    assert "fallback_seed_width" not in legs and "fallback_seed_reuse_off" not in legs
    on = legs["fallback_seed_reuse_on"]
    assert on["refused"] and "never invented" in on["refused"][0]
    assert HC.gpu_draft_legs({"widths": [1]}, {"phases": ["decode"], "widths": [1], "max_context": 1024}) == []


# ---------------------------------------------------------------------------------------------------------------
# the variants: meta / facts / cases for their own declaration, admitted by the KUT judge (CPU)
# ---------------------------------------------------------------------------------------------------------------

def test_variants_built_admitted_and_frozen_task_untouched(env):
    make_drafter(env)
    before = _files_sha(env["task"])
    r, seen = run_gpu(env)
    assert r["problems"] == [], r["problems"]
    assert _files_sha(env["task"]) == before
    legs = _legs(r)
    for name, x in legs.items():
        assert HC.draft_variant_admission_problems(x["task"]) == [], name
        vm = FX.r(os.path.join(x["task"], "meta.json"))
        d = vm["mt"]["draft"]
        assert (vm["mt"]["phases"], vm["phases"], d["num_reqs"], d["q_per_req"], d["chain"], d["seed"],
                vm["context_buckets"]) == (x["phases"], x["phases"], x["num_reqs"], x["q_per_req"], x["chain"],
                                           x["seed"], x["ctxs"]), name
        man = FX.r(os.path.join(x["task"], "cases.json"))
        assert [c["sig"] for c in man["layer_cases"]] == [e["sig"] for e in UM.deploy_grid(vm)]
        assert [[c["regime"], c["num_reqs"], c["q_per_req"], c["ctx_list"][0]] for c in man["layer_cases"]] == \
            x["cases"]
        assert all(c["steps"] == 7 for c in man["layer_cases"])
        assert FX.r(os.path.join(x["task"], "meta.json"))["tol"] == (HC.FALLBACK_TOL if x["kind"] == "fallback"
                                                                     else FX.META_PATCH["tol"])
    fq = FX.r(os.path.join(legs["fallback_q_per_req"]["task"], "facts", "draft.json"))
    assert fq["q_per_req"] == Q + 1 and fq["source"]["handback_variant"]["frozen"]["q_per_req"] == Q
    fc = FX.r(os.path.join(legs["fallback_chain"]["task"], "facts", "draft.json"))
    assert (fc["chain"], fc["num_steps"]) == (CHAIN + 1, CHAIN + 2)
    fw = FX.r(os.path.join(legs["fallback_seed_width"]["task"], "facts", "draft.json"))
    assert (fw["seed"]["width"], fw["seed"]["index_kpool"]) == (W + 1, 2)
    fo = FX.r(os.path.join(legs["fallback_seed_reuse_off"]["task"], "facts", "draft.json"))
    assert fo["seed"] == {"reuse": False, "mechanism": None, "width": None}
    # the q / chain variants drop the deployed speculative engine kwargs (the harness reads meta.mt.draft)
    assert "speculative_num_draft_tokens" not in FX.r(os.path.join(legs["fallback_q_per_req"]["task"],
                                                                   "meta.json"))["regime"]["engine"]
    assert FX.r(os.path.join(legs["boundary"]["task"], "meta.json"))["regime"]["engine"][
        "speculative_num_draft_tokens"] == Q
    assert any("speculative_num_draft_tokens" in w for w in r["warnings"])


def test_inadmissible_variant_is_a_problem_and_nothing_runs(env, monkeypatch):
    make_drafter(env)
    f = FX.r(os.path.join(env["task"], "facts", "draft.json"))
    f["entry"]["form"] = "eh_proj(h)"         # a capture that does not hold: every variant keeps it, refused
    os.remove(os.path.join(env["task"], "facts", "draft.json"))
    FX.w(os.path.join(env["task"], "facts", "draft.json"), f)
    r, seen = run_gpu(env)
    assert seen == {"run": [], "gate": []}
    assert any("is not an admissible drafter task" in p and "entry form" in p for p in r["problems"])
    monkeypatch.setattr(HC, "_kut", lambda name: (_ for _ in ()).throw(ImportError("gone")))
    r, seen = run_gpu(env, name="gpu2")
    assert seen == {"run": [], "gate": []}
    assert any("could not run" in p for p in r["problems"])


# ---------------------------------------------------------------------------------------------------------------
# run vs refused ("can really be run"), never passed, never skipped
# ---------------------------------------------------------------------------------------------------------------

def _refused(r):
    return {x["leg"]: x.get("refused") for x in r["fallback"]["draft"] + r["boundary"]["draft"]}


def test_ready_legs_run_every_leg(env):
    make_drafter(env)
    r, seen = run_gpu(env)
    legs = _legs(r)
    assert r["problems"] == [] and "refused" not in r
    assert sorted(seen["run"]) == sorted(x["task"] for x in legs.values() if x["kind"] == "fallback")
    assert seen["gate"] == [legs["boundary"]["task"]]
    assert all(x.get("correctness") == "PASS" for x in r["fallback"]["draft"])


def test_no_step_draft_runtime_refuses_every_leg(env):
    make_drafter(env, runtime=False)
    r, seen = run_gpu(env)
    assert seen == {"run": [], "gate": []} and r["refused"] == "draft legs"
    assert all(any("mk_runtime/step_draft.py" in w for w in why) for why in _refused(r).values())
    assert all(HC.DRAFT_LEGS_REFUSED in p for p in r["problems"])


def test_missing_hook_entries_refuse(env):
    make_drafter(env, entries=[e for e in HOOK_ENTRIES if e not in ("probe_sequences", "kv_rows")])
    r, seen = run_gpu(env)
    assert seen == {"run": [], "gate": []}
    for why in _refused(r).values():
        assert any("no hook entry ['kv_rows', 'probe_sequences']" in w for w in why), why


@pytest.mark.parametrize("harness,needle", [
    (None, "declares no drafter harness"),
    ("DRAFT_HARNESS = make()", "is not a literal"),
    ('DRAFT_HARNESS = {"schema": "x", "drives": []}', "is not a mk.draft_harness/1 declaration"),
    ('DRAFT_HARNESS = {"schema": "mk.draft_harness/1", "drives": "all"}', "is not a list of names"),
    ('DRAFT_HARNESS = {"schema": "mk.draft_harness/1", "drives": ["variant_grid", "everything"]}',
     "unknown drives ['everything']"),
    ('DRAFT_HARNESS = {"schema": "mk.draft_harness/1", "drives": []}\nDRAFT_HARNESS = {}', "2 times"),
])
def test_harness_declaration_refusals(env, harness, needle):
    make_drafter(env, harness=harness)
    r, seen = run_gpu(env)
    assert seen == {"run": [], "gate": []} and r["refused"] == "draft legs"
    for why in _refused(r).values():
        assert any(needle in w for w in why), why


def test_each_leg_refused_for_exactly_the_drives_it_lacks(env):
    drives = ["variant_grid", "extend_as_deployed", "num_reqs", "chain"]
    make_drafter(env, harness=f'DRAFT_HARNESS = {{"schema": "mk.draft_harness/1", "drives": {json.dumps(drives)}}}')
    r, seen = run_gpu(env)
    assert seen == {"run": [], "gate": []}
    ref = _refused(r)
    assert ref["boundary"] is None and ref["fallback_num_reqs"] is None and ref["fallback_chain"] is None
    for leg, drive in (("fallback_q_per_req", "q_per_req"), ("fallback_context", "context"),
                       ("fallback_seed_reuse_off", "seed_reuse"), ("fallback_seed_width", "seed_width"),
                       ("fallback_capture_first", "capture_first")):
        assert ref[leg] == [f"the drafter harness (DRAFT_HARNESS in layer_hooks.py) does not drive ['{drive}'] "
                            f"({drive}: {HC.DRAFT_DRIVES[drive]})"], leg
    assert len(r["problems"]) == 5 and all(p.startswith(f"gpu: {HC.DRAFT_LEGS_REFUSED}") for p in r["problems"])


def test_extend_as_deployed_needed_for_every_decode_leg(env):
    drives = [d for d in ALL_DRIVES if d != "extend_as_deployed"]
    make_drafter(env, harness=f'DRAFT_HARNESS = {{"schema": "mk.draft_harness/1", "drives": {json.dumps(drives)}}}')
    r, _ = run_gpu(env)
    assert all(why and "extend_as_deployed" in why[0] for why in _refused(r).values())


def test_no_seed_reuse_task_stays_refused(env):
    make_drafter(env, draft=dict(DRAFT, seed={"reuse": False, "width": None}))
    r, seen = run_gpu(env)
    assert seen == {"run": [], "gate": []}
    ref = _refused(r)
    assert [k for k, v in ref.items() if v] == ["fallback_seed_reuse_on"]
    assert "task" not in _legs(r)["fallback_seed_reuse_on"]          # never built


def test_full_check_is_refused_not_passed(env):
    """check --gpu (the cold-verify path) of the CPU-clean drafter hand-back: refused while a leg cannot run."""
    make_drafter(env, harness=None, runtime=False)     # runtime=False: the packed handback stays byte-identical
    p = os.path.join(env["work"], "verdict", "direct.json")
    cpu = HC.check(env["out"], env["task"], contract=env["contract"], accepting=FX.r(p), accepting_sha=HC._sha(p))
    assert cpu["ok"], cpu["problems"]
    c = HC.check(env["out"], env["task"], contract=env["contract"], accepting=FX.r(p), accepting_sha=HC._sha(p),
                 gpu=True, work=os.path.join(env["d"], "gpu"))
    assert not c["ok"] and c["gpu"]["refused"] == "draft legs"
    assert any(HC.DRAFT_LEGS_REFUSED in x for x in c["problems"])


# ---------------------------------------------------------------------------------------------------------------
# the GPU execution path on fakes: verdicts and the evidence
# ---------------------------------------------------------------------------------------------------------------

def test_fallback_not_native_fails(env):
    make_drafter(env)
    r, _ = run_gpu(env, run_result={"correctness": "FAIL"})
    assert sum(p.startswith("gpu fallback:") and "is not native byte for byte" in p for p in r["problems"]) == 7


def test_fallback_passing_without_the_adapter_fails(env):
    """A harness that never called the adapter (everything native) passes the comparison: the evidence check
    catches it."""
    make_drafter(env)
    r, _ = run_gpu(env, run_log=lambda leg: "CORRECTNESS: PASS\n")
    assert len(r["problems"]) == 7
    assert all("not proven native by the adapter" in p and "native routing was not observed" in p
               for p in r["problems"])


def test_fallback_with_an_engaged_kernel_fails(env):
    make_drafter(env)
    eng = '[mk_guard] {"event": "engaged", "rank": 0}\n'
    r, _ = run_gpu(env, run_log=lambda leg: eng + native_log(leg))
    assert len(r["problems"]) == 7 and all("[mk_guard] engaged" in p for p in r["problems"])


def test_fallback_evidence_per_phase_and_capture_reason(env):
    make_drafter(env)
    # only the extend routed native: the decode phase is not proven
    r, _ = run_gpu(env, run_log=lambda leg: skip_line(["draft_extend", 3, 1, 3]) + "\n")
    assert all("draft_decode step" in p for p in r["problems"]) and len(r["problems"]) == 7
    # a static refusal (step null) proves a server-property leg (Q / chain / context / seed) native, never an R or
    # the capture-first leg (MKDRAFT3-LFIX m1)
    r, _ = run_gpu(env, run_log=lambda leg: skip_line(None, "chain 3 != the frozen 2") + "\n", name="g2")
    assert len(r["problems"]) == 2, r["problems"]
    assert "fallback_num_reqs " in r["problems"][0] and "does not prove an R / capture leg" in r["problems"][0]
    assert "fallback_capture_first" in r["problems"][1]
    assert "with the reason 'first draft call under graph capture'" in r["problems"][1]
    # capture-first records with another reason do not count
    r, _ = run_gpu(env, run_log=lambda leg: "\n".join(skip_line(st, "other") for st in leg_steps(leg)),
                   name="g3")
    assert len(r["problems"]) == 1 and "fallback_capture_first" in r["problems"][0]


def test_fallback_no_verdict(env):
    make_drafter(env)
    r, _ = run_gpu(env, run_result={"no_verdict": True, "incomplete": "lock"})
    assert r["no_verdict"] and all(p.startswith("no_verdict: gpu fallback") for p in r["problems"])


@pytest.mark.parametrize("gate_result,needle", [
    ({"ok": False, "problems": ["hollow: still PASS"]}, "did not run (or failed)"),
    ({"ok": True, "launches_per_layer": 2, "checks": GATE_OK["checks"], "guard_engagement": {"verdict": "engaged"}},
     "2 launches per layer"),
    (dict(GATE_OK, guard_engagement={"verdict": "no_line"}), "guard engagement 'no_line'"),
    (dict(GATE_OK, guard_engagement=None), "guard engagement None"),
    (dict(GATE_OK, checks={"census": {}}), "no hollow leg"),
    (dict(GATE_OK, checks={"hollow": {}}), "no census leg"),
])
def test_boundary_verdicts(env, gate_result, needle):
    make_drafter(env)
    r, _ = run_gpu(env, gate_result=gate_result)
    assert len(r["problems"]) == 1 and needle in r["problems"][0] and "boundary" in r["problems"][0]


def test_boundary_no_verdict(env):
    make_drafter(env)
    r, _ = run_gpu(env, gate_result={"ok": False, "problems": ["no_verdict: census: lock"]})
    assert r["no_verdict"] and r["problems"][0].startswith("no_verdict: gpu boundary")


def test_real_draftgate_records_satisfy_the_evidence(env, tmp_path):
    """The fake fallback run drives the REAL mk_runtime.step_draft.DraftGate (MK_CASES = support.json cases) on the
    leg's draft steps: its [mk_step] lines are what draft_fallback_evidence reads. Capture-first: the first call of a
    frozen shape under capture."""
    meta = make_drafter(env)
    sys.path.insert(0, os.path.join(LA, "runtime"))
    try:
        from mk_runtime import step_draft as SD
    finally:
        sys.path.pop(0)
    support = FX.r(os.path.join(env["out"], "support.json"))
    frozen = {"q_per_req": Q, "num_reqs": DRAFT["num_reqs"], "seed": DRAFT["seed"], "attention_backend": "be"}

    def log_of(leg):
        SD._SKIPPED.clear()
        gate, owner, buf = SD.DraftGate(support["cases"], frozen), types.SimpleNamespace(), io.StringIO()
        static = None
        if leg["q_per_req"] != Q or leg["chain"] != CHAIN or max(leg["ctxs"]) > support["max_context"]:
            static = "a server property other than the frozen one"
        for p, R, q, _ in leg["cases"]:
            if static:      # the adapter's per-server refusal (the example's _static_refusal), logged once
                SD.skip_once(owner, None, static, buf)
                continue
            T = R * q
            seed = leg["seed"]
            call = {"reuse": bool(seed.get("reuse")) and p == "draft_decode", "attention_backend": "be",
                    "seed": {"dtype": "torch.int32", "dim": 2, "rows": T, "width": seed.get("width")},
                    "seed_out": ({"dtype": "int32", "dim": 2, "rows": R, "width": seed.get("width")}
                                 if seed.get("reuse") else None),       # index share off: no capture buffer
                    "rejection_sampling": False, "all_greedy": True}
            view = {"mode": p, "T": T, "R": R, "Q": q, "drafter": "chain draft step", "source": "sglang"}
            ok, _ = gate.decide(owner, view, call, leg["leg"] == "fallback_capture_first", lambda: True, buf)
            assert not ok, (leg["leg"], p, R)
        return buf.getvalue() + "CORRECTNESS: PASS\n"
    r, seen = run_gpu(env, run_log=log_of)
    assert r["problems"] == [], r["problems"]
    assert len(seen["run"]) == 7


def test_runtime_names_match():
    sys.path.insert(0, os.path.join(LA, "runtime"))
    try:
        from mk_runtime import guard as G
        from mk_runtime import step_draft as SD
    finally:
        sys.path.pop(0)
    assert HC.DRAFT_CAPTURE_FIRST == SD.CAPTURE_FIRST
    assert HC.STEP_LOG_TAG == SD.LOG_TAG + " "
    assert HC.GUARD_LOG_TAG == G.ENGAGE_TAG
    assert HC.DRAFT_STEP_RUNTIME == os.path.join("mk_runtime", "step_draft.py")
    assert os.path.isfile(os.path.join(LA, "runtime", HC.DRAFT_STEP_RUNTIME))


# ---------------------------------------------------------------------------------------------------------------
# MKDRAFT3 integration: the adapter's records come from the RANK processes (kept rank logs, MK_KEEP_RANK_LOGS)
# ---------------------------------------------------------------------------------------------------------------

def test_fallback_evidence_reads_the_kept_rank_logs(tmp_path):
    """The leg log (unittest stdout / stderr) has no [mk_step] line; the rank's kept log has them: proven native."""
    leg = {"leg": "fallback_num_reqs", "phases": ["draft_extend", "draft_decode"], "num_reqs": [1], "q_per_req": 3}
    log = tmp_path / "fallback_num_reqs.log"
    log.write_text("CORRECTNESS: PASS\n--- stderr ---\n")
    assert HC.draft_fallback_evidence(leg, str(log))          # nothing anywhere: not proven
    kept = tmp_path / "fallback_num_reqs.log.ranks" / "pool_correctness"
    kept.mkdir(parents=True)
    (kept / "rank0.log").write_text(skip_line(["draft_extend", 3, 1, 3]) + "\n" + skip_line(["draft_decode", 1, 1, 1]) + "\n")
    assert HC.draft_rank_log_dir(str(log)) == str(log) + ".ranks"
    assert HC.draft_fallback_evidence(leg, str(log)) == []
    (kept / "rank1.err").write_text('[mk_guard] {"event": "engaged", "rank": 1}\n')
    assert any("[mk_guard] engaged" in p for p in HC.draft_fallback_evidence(leg, str(log)))


def test_default_drafter_leg_run_keeps_rank_logs(monkeypatch, tmp_path):
    """gpu_check_draft's default runner asks rank_exec to keep the rank logs next to the leg log; the target legs'
    runner is called without it (unchanged)."""
    seen = []

    def fake_run(cmd, cwd=None, env=None, capture_output=None, text=None):
        seen.append(env)
        return types.SimpleNamespace(returncode=0, stdout="CORRECTNESS: PASS\n", stderr="")
    monkeypatch.setattr(HC.subprocess, "run", fake_run)
    log = str(tmp_path / "x.log")
    HC._run_unittest(str(tmp_path), log)
    assert HC.KEEP_RANK_LOGS_ENV not in seen[-1] or seen[-1][HC.KEEP_RANK_LOGS_ENV] == os.environ.get(HC.KEEP_RANK_LOGS_ENV)
    HC._run_unittest(str(tmp_path), log, extra_env={HC.KEEP_RANK_LOGS_ENV: HC.draft_rank_log_dir(log)})
    assert seen[-1][HC.KEEP_RANK_LOGS_ENV] == log + ".ranks"
    import inspect
    src = inspect.getsource(HC.gpu_check_draft)
    assert "extra_env={KEEP_RANK_LOGS_ENV: draft_rank_log_dir(log)," in src
    assert "KEEP_RANK_LOGS_MAX_ENV: KEEP_RANK_LOGS_NO_CAP}" in src          # MKDRAFT3-LFIX m1: never cut


# ---------------------------------------------------------------------------------------------------------------
# MKDRAFT3-LFIX: per-phase fallback legs (M1), fallback evidence (m1), hook stubs (m3)
# ---------------------------------------------------------------------------------------------------------------

def test_partial_phase_support_gets_per_phase_fallback_legs():
    """/tmp/la_rev/legs.py: extend R {1, 2, 4}, decode R {1}. MKDRAFT-4's case list held a draft_decode fallback at
    R 2; the legs now hold a draft_decode leg ALONE through the adapter at R 2 and 4 (no 'num_reqs' drive: frozen R)."""
    meta = draft_meta()
    legs = {x["leg"]: x for x in HC.gpu_draft_legs(meta, _support(
        meta, lambda c: c["phase"] == "draft_extend" or c["width"] == 1))}
    dd = legs["fallback_num_reqs_draft_decode"]
    assert (dd["kind"], dd["phases"], dd["num_reqs"], dd["axis"], dd["tol"]) == \
        ("fallback", ["draft_decode"], [2, 4], "num_reqs", HC.FALLBACK_TOL)
    assert dd["needs"] == ["variant_grid", "extend_as_deployed"]
    fb, _ = HC.gpu_draft_cases(meta, _support(meta, lambda c: c["phase"] == "draft_extend" or c["width"] == 1))
    old = {(p, r) for p, r, q, c in fb if p == "draft_decode" and r != 5}
    assert old <= {("draft_decode", r) for r in dd["num_reqs"]}          # covers MKDRAFT-4's per-phase cases
    assert "fallback_num_reqs_draft_extend" not in legs                  # the extend supports every frozen R
    # a frozen phase support.json leaves out entirely: that phase alone at every frozen R
    legs = {x["leg"]: x for x in HC.gpu_draft_legs(meta, _support(meta, lambda c: c["phase"] == "draft_decode"))}
    de = legs["fallback_num_reqs_draft_extend"]
    assert (de["phases"], de["num_reqs"], de["needs"]) == (["draft_extend"], [1, 2, 4], ["variant_grid"])
    assert all(q == Q for _, _, q, _ in de["cases"])
    # full support: none
    assert not [x for x in HC.gpu_draft_legs(meta, _support(meta)) if x["leg"].startswith("fallback_num_reqs_")]


def _narrow(support):
    support["cases"] = [c for c in support["cases"] if c["phase"] == "draft_extend" or c["width"] == 1]


def test_per_phase_fallback_leg_runs_through_the_adapter(env):
    make_drafter(env)
    r, seen = run_gpu(env, support_edit=_narrow)
    assert r["problems"] == [], r["problems"]
    dd = _legs(r)["fallback_num_reqs_draft_decode"]
    assert dd["task"] in seen["run"]
    vm = FX.r(os.path.join(dd["task"], "meta.json"))
    assert vm["mt"]["phases"] == ["draft_decode"] == vm["phases"]       # the decode IS a candidate phase
    # the decode leg's evidence: a per-step decode record at R 2 and 4 is required; R 1 records or a static one fail
    r, _ = run_gpu(env, support_edit=_narrow, name="g2", run_log=lambda leg: (
        skip_line(None, "server") if leg["leg"] == "fallback_num_reqs_draft_decode" else native_log(leg)) + "\n")
    assert len(r["problems"]) == 1 and "fallback_num_reqs_draft_decode" in r["problems"][0]
    r, _ = run_gpu(env, support_edit=_narrow, name="g3", run_log=lambda leg: (
        skip_line(["draft_decode", 1, 1, 1]) if leg["leg"] == "fallback_num_reqs_draft_decode" else native_log(leg))
        + "\n")
    assert len(r["problems"]) == 1 and "R [2, 4]" in r["problems"][0]


def test_fallback_evidence_matches_the_legs_shapes(tmp_path):
    log = tmp_path / "l.log"
    leg = {"leg": "fallback_q_per_req", "axis": "q_per_req", "phases": ["draft_extend", "draft_decode"],
           "num_reqs": [1], "q_per_req": Q + 1}
    log.write_text(skip_line(["draft_extend", Q, 1, Q]) + "\n" + skip_line(["draft_decode", 1, 1, 1]) + "\n")
    assert any("draft_extend" in p for p in HC.draft_fallback_evidence(leg, str(log)))   # the frozen Q, not Q + 1
    log.write_text(skip_line(["draft_extend", Q + 1, 1, Q + 1]) + "\n" + skip_line(["draft_decode", 1, 1, 1]) + "\n")
    assert HC.draft_fallback_evidence(leg, str(log)) == []
    log.write_text(skip_line(None, "Q") + "\n")
    assert HC.draft_fallback_evidence(leg, str(log)) == []                 # a server property: static is enough
    for name, axis in (("fallback_num_reqs", "num_reqs"), ("fallback_capture_first", "capture_first")):
        x = dict(leg, leg=name, axis=axis, q_per_req=Q)
        assert HC.draft_fallback_evidence(x, str(log)), name               # never for an R / capture leg
    x = dict(leg, leg="fallback_num_reqs", axis="num_reqs", q_per_req=Q, num_reqs=[5])
    log.write_text(skip_line(["draft_extend", 3, 1, 3]) + "\n" + skip_line(["draft_decode", 1, 1, 1]) + "\n")
    assert len(HC.draft_fallback_evidence(x, str(log))) == 2               # R 1 records do not prove R 5
    log.write_text(skip_line(["draft_extend", 15, 5, 3]) + "\n" + skip_line(["draft_decode", 5, 5, 1]) + "\n")
    assert HC.draft_fallback_evidence(x, str(log)) == []


def test_fallback_evidence_refuses_a_cut_rank_log(tmp_path):
    leg = {"leg": "fallback_num_reqs", "axis": "num_reqs", "phases": ["draft_decode"], "num_reqs": [1], "q_per_req": Q}
    log = tmp_path / "x.log"
    log.write_text("CORRECTNESS: PASS\n")
    kept = tmp_path / "x.log.ranks" / "pool"
    kept.mkdir(parents=True)
    (kept / "rank0.log").write_text(skip_line(["draft_decode", 1, 1, 1]) + "\n")
    assert HC.draft_fallback_evidence(leg, str(log)) == []
    (kept / "rank1.log").write_text("head\n[... 1234 bytes cut by MK_KEEP_RANK_LOGS_MAX_MB ...]\ntail\n")
    assert any("was cut" in p for p in HC.draft_fallback_evidence(leg, str(log)))


def test_rerun_never_reads_an_earlier_runs_rank_logs(env):
    """A stale '.ranks' dir from an earlier run (records of every phase) is removed before the leg runs: a run whose
    own logs prove nothing fails."""
    make_drafter(env)
    work = os.path.join(env["d"], "gpu")
    os.makedirs(work, exist_ok=True)
    meta = FX.r(os.path.join(env["task"], "meta.json"))
    for x in HC.gpu_draft_legs(meta, FX.r(os.path.join(env["out"], "support.json"))):
        kept = os.path.join(HC.draft_rank_log_dir(os.path.join(work, f"{x['leg']}.log")), "old")
        os.makedirs(kept)
        with open(os.path.join(kept, "rank0.log"), "w") as fh:
            fh.write(native_log(x))
    r, _ = run_gpu(env, run_log=lambda leg: "CORRECTNESS: PASS\n")
    assert len(r["problems"]) == 7 and all("native routing was not observed" in p for p in r["problems"])


def test_default_runner_never_cuts_kept_logs():
    import inspect
    src = inspect.getsource(HC.gpu_check_draft)
    assert "KEEP_RANK_LOGS_MAX_ENV: KEEP_RANK_LOGS_NO_CAP" in src
    rank_exec = os.path.join(os.path.dirname(os.path.dirname(LA)), "e2e_workflow", "knowledge",
                             "kernel_extraction_skills", "kernel-ut", "layer", "judge", "rank_exec.py")
    text = open(rank_exec).read()
    assert f'KEEP_RANK_LOGS_MAX_ENV = "{HC.KEEP_RANK_LOGS_MAX_ENV}"' in text
    assert "if cap <= 0 or size <= cap:" in text                          # 0: the whole file is copied
    assert "bytes cut by {KEEP_RANK_LOGS_MAX_ENV} ...]" in text and HC.RANK_LOG_CUT_RE.search(
        "[... 7 bytes cut by MK_KEEP_RANK_LOGS_MAX_MB ...]")


def test_step_draft_runtime_must_be_the_la_runtimes(env):
    make_drafter(env)
    p = os.path.join(env["out"], "kernel_src", "mk_runtime", "step_draft.py")
    with open(p, "a") as fh:
        fh.write("\n# edited by the hand-back\n")
    r, seen = run_gpu(env)
    assert seen == {"run": [], "gate": []} and r["refused"] == "draft legs"
    assert all(any("not byte-identical to the layer_author runtime" in w for w in why) for why in _refused(r).values())


@pytest.mark.parametrize("stub", [
    'def kv_rows(*a, **k):\n    raise NotImplementedError("S3: not ported")\n',
    'def kv_rows(*a, **k):\n    """doc"""\n    raise NotImplementedError\n',
    'def _todo(*a, **k):\n    raise NotImplementedError()\n\n\nkv_rows = _todo\n',
])
def test_not_implemented_hook_entry_counts_as_missing(env, stub):
    make_drafter(env, entries=[e for e in HOOK_ENTRIES if e != "kv_rows"])
    # make_drafter packs the hand-back; the variant copies the task's layer_hooks.py: add the stub there and re-pin
    hp = os.path.join(env["task"], "layer_hooks.py")
    t = open(hp).read() + "\n\n" + stub
    os.remove(hp)
    FX.w(hp, t)
    _integrity(env["task"]).pin(env["task"], ["cases.json", "layer_hooks.py", "facts", "mk_ut", "unittest.py"])
    r, seen = run_gpu(env)
    assert seen == {"run": [], "gate": []} and r["refused"] == "draft legs"
    for why in _refused(r).values():
        assert any("hook entry ['kv_rows'] only raises NotImplementedError" in w for w in why), why


def test_stub_rule_is_the_probes():
    import ast as _ast
    import importlib.util
    spec = importlib.util.spec_from_file_location("_lfix_probe", os.path.join(LA, "judge", "probe.py"))
    pb = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pb
    try:
        spec.loader.exec_module(pb)
    finally:
        sys.modules.pop(spec.name, None)
    for body, stub in (('raise NotImplementedError("x")', True), ("raise NotImplementedError", True),
                       ('"""d"""\n    raise NotImplementedError()', True), ("return []", False),
                       ("raise ValueError('x')", False), ("x = 1\n    raise NotImplementedError", False)):
        src = f"def probe_sequences(env, kind, phase, steps):\n    {body}\n"
        tree = _ast.parse(src)
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(src)
        try:
            ref = any("only raises NotImplementedError" in w for _, w in pb.hook_phase_refusals(fh.name, ["decode"]))
        finally:
            os.remove(fh.name)
        assert HC.hook_entry_is_stub(tree, "probe_sequences") == ref == stub, body
