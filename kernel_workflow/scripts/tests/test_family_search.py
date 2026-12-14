"""Family math and spec validation of family_search.py (docs/config_aware_shared_strategies.md).
The full step loop is exercised end to end by kernel_workflow/scripts/test_config_aware.js."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import family_search as fs  # noqa: E402

MS = [1, 2, 4, 8, 16]


def fam(extra=None):
    return [{"id": f"m{m}", "signature": [m, 2048, 1024], **((extra or [{}] * 5)[i])} for i, m in enumerate(MS)]


def test_metric():
    features, distance = fs.metric(fam())
    assert features == [{"axis": 0, "transform": "log2(x)"}]
    assert distance("m1", "m16") == pytest.approx(1) and distance("m4", "m8") == pytest.approx(0.25)
    features, distance = fs.metric([{"id": "a", "signature": [0, 8]}, {"id": "b", "signature": [3, 8]}])
    assert features[0]["transform"] == "log2(x+1)" and distance("a", "b") == pytest.approx(1)
    assert fs.metric([{"id": "a", "signature": [4, 8]}, {"id": "b", "signature": [4, 8]}])[1]("a", "b") == 0


@pytest.mark.parametrize("slots,weights,want", [
    (1, None, ["m4"]),
    (2, None, ["m1", "m16"]),
    (3, None, ["m1", "m16", "m4"]),
    (2, [{"workload_weight": w, "weight_source": "trace"} for w in (1, 2, 5, 40, 3)], ["m8", "m1"]),
    (1, [{"workload_weight": w} for w in (1, 2, 5, 40, 3)], ["m4"]),
    (1, [{"workload_weight": 1, "weight_source": "trace"}] * 5, ["m4"]),
    (0, None, []),
])
def test_select_representatives(slots, weights, want):
    assert fs.select_representatives(fam(weights), slots)["selected"] == want


def test_noise_band_and_speedup():
    quiet = fs.noise_band([{"case_id": "a", "ms": [1, 1.001, 0.999]}], 0.02, 2, 3)
    assert quiet["status"] == "ok" and quiet["r"] == 3 and quiet["epsilon"] == 0.02
    loud = fs.noise_band([{"case_id": "a", "ms": [1, 1.1, 0.9]}], 0.02, 2, 3)
    assert loud["cv"] == pytest.approx(0.1) and loud["epsilon"] == pytest.approx(0.2)
    assert fs.noise_band([{"case_id": "a", "ms": [1]}], 0.02, 2, 3)["status"] == "cv_unavailable"
    assert fs.noise_band(None, 0.02, 2, 3)["epsilon"] == 0.02
    assert fs.noise_band([{"case_id": "a", "ms": [1, 1.001]}], 0.02, 2, 3)["status"] == "few_repeats"
    assert fs.beats(1.03, 0.02) and not fs.beats(1.02, 0.02) and not fs.beats(None, 0.02)
    assert fs.config_speedup([{"baseline_ms": 2, "candidate_ms": 1}, {"baseline_ms": 1, "candidate_ms": 2}]) == pytest.approx(1)


def test_choose():
    served = {"A": 1, "B": 5, "C": 9}.get
    ch = fs.choose([{"candidate_id": "A", "speedup": 1.30}, {"candidate_id": "B", "speedup": 1.28}], 0.02, served)
    assert ch["best"]["candidate_id"] == "A" and ch["pick"]["candidate_id"] == "B" and ch["equivalent"] == ["A", "B"]
    assert ch["sharing_cost"] == pytest.approx(1.30 / 1.28 - 1)
    far = fs.choose([{"candidate_id": "A", "speedup": 1.30}, {"candidate_id": "C", "speedup": 1.20}], 0.02, served)
    assert far["pick"]["candidate_id"] == "A"
    edge = fs.choose([{"candidate_id": "A", "speedup": 1.03}, {"candidate_id": "C", "speedup": 1.015}], 0.02, served)
    assert edge["pick"]["candidate_id"] == "A"
    assert fs.choose([], 0.02, served) is None and fs.choose([{"candidate_id": "A", "speedup": None}], 0.02, served) is None


@pytest.mark.parametrize("pres,sig,want", [
    ([{"axis": "M", "multiple_of": 16}], [16, 2048, 1024], None),
    ([{"axis": "M", "multiple_of": 16}], [8, 2048, 1024], "not a multiple of 16"),
    ([{"axis": 0, "min": 4}], [2, 2048, 1024], "below 4"),
    ([{"axis": "M", "max": 8}], [16, 2048, 1024], "above 8"),
    ([{"axis": "Q", "min": 1}], [16, 2048, 1024], "unknown axis"),
    ([], [1], None),
])
def test_preconditions(pres, sig, want):
    got = fs.precondition_failure(pres, sig, ["M", "N", "K"])
    assert got is None if want is None else want in got


def test_complementary_wins_and_canon():
    w = fs.complementary_wins({"A": {"c0": 0.5, "c1": 1.0}, "B": {"c0": 1.0, "c1": 0.5}, "C": {"c0": 0.99, "c1": 0.99}}, 0.02)
    assert w == {"A": ["c0"], "B": ["c1"]}
    assert fs.complementary_wins({"A": {"c0": 1.0}, "B": {"c0": 0.99}}, 0.02) == {}
    assert fs.canon({"b": 1, "a": [1, {"d": None, "c": "x"}]}) == fs.canon({"a": [1, {"c": "x", "d": None}], "b": 1})


def state(**spec_extra):
    spec = {"family_id": "gemm", "operator": "gemm", "deployment": {"signature_axes": ["M", "N", "K"]},
            "defaults": {"target_language": "triton"},
            "configs": [{"id": f"m{m}", "kernel_path": f"/t/m{m}", "op_spec": {"op_kind": "gemm", "dtype": "bf16",
                        "layout": "row_major", "abi": "gemm(A,B)"}, "contract": {"graph": {}},
                        "signature": [m, 8, 8]} for m in MS],
            **spec_extra}
    return {"family_dir": "/exp/f", "gpu_count": 2, "spec": spec, "lanes": [], "results": {}, "args": {}}


def test_step_asks_the_planner_first(tmp_path):
    out = fs.step(state(), tmp_path)
    assert out["errors"] == [] and [a["type"] for a in out["actions"]] == ["plan"]
    assert out["actions"][0]["inputs"]["PARTITIONS"][0]["representatives"] == ["m4"]


def test_step_then_runs_lanes_and_writes_the_plan(tmp_path):
    st = state()
    st["results"]["plan:plan"] = None
    out = fs.step(st, tmp_path)
    roles = {a["id"]: a["role"] for a in out["actions"]}
    assert roles == {"m1": "freeze", "m2": "freeze", "m4": "representative", "m8": "freeze", "m16": "freeze"}
    assert (tmp_path / "family_plan.json").exists()


@pytest.mark.parametrize("extra,want", [
    ({"operator": ""}, "operator must be"),
    ({"initial_lanes": 3, "max_lanes": 2}, "exceed max_lanes"),
    ({"fallback": {"callable": "gemm"}}, "fallback must be an object"),
    ({"target": {"expected_gfx": "gfx950"}}, "supplied together"),
])
def test_step_reports_invalid_specs(tmp_path, extra, want):
    out = fs.step(state(**extra), tmp_path)
    assert out["actions"] == [] and any(want in e for e in out["errors"])
    assert not (tmp_path / "family_plan.json").exists()


def test_cli_prints_errors_for_a_missing_state(tmp_path, capsys):
    assert fs.main(["step", "--state", str(tmp_path / "none.json")]) == 2
    assert "family_search failed" in capsys.readouterr().out


def measured_family(incumbent=None):
    st = state()
    config = st["spec"]["configs"][0]
    config.update(contract={"semantics": {"precision": "bf16"}, "graph": {}}, incumbent=incumbent)
    st["spec"]["configs"] = [config]
    ctx, errors = fs.validate(st)
    assert not errors
    family = fs.Family(st, ctx)
    identity = {"oracle_digest": "1" * 64, "harness_digest": "2" * 64, "protocol_digest": "3" * 64,
                "runtime": {"torch": "2.0"}, "hardware": {"gfx": "gfx950", "target": "mi355x"}}
    lane = dict(config_id=config["id"], role="freeze", validation_status="frozen", workspace="/run/w",
                commandment_path="/run/c", baseline_per_case=[{"name": case, "weight": weight, "signature": config["signature"]}
                                                             for case, weight in [("hot", .99), ("cold", .01)]],
                baseline_repeats=[{"case_id": i, "ms": [1, 1, 1]} for i in ["hot", "cold"]],
                oracle_digest=identity["oracle_digest"], harness_identity=identity, family_signature=config["signature"],
                signature_axes=family.axes, timing_basis="device_event")
    family.lanes = [lane]
    family.judge_lanes()
    c = family.configs[0]
    assert family.frozen(c["id"])
    return family, c, lane


def sample_candidate(f, c):
    return {"candidate_id": "cand", "origin": "lane_final", "origin_config": c["id"], "status": "exported",
            "partition_id": f.part_of[c["id"]]["partition_id"], "eligible": [c["id"]], "preconditions": [],
            "artifact": {"source_digest": "a" * 64, "entrypoint": "gemm", "build_identity": {"compiler": "v1"}}}


def receipt(lane, hot=.5, cold=.5):
    return {"status": "pass", "oracle_digest": lane["oracle_digest"], "harness_identity": lane["harness_identity"],
            "timing_basis": "device_event", "executed_source_sha256": "a" * 64, "correctness_source_sha256": "a" * 64,
            "timing_source_sha256": "a" * 64,
            "per_case": [{"case_id": name, "candidate_ms": ms, "baseline_ms": 1, "repeats": 3, "candidate_cv": .01}
                         for name, ms in [("hot", hot), ("cold", cold)]]}


def m512_candidates():
    """Actual M512 export metadata from the representative's final and per-case candidates."""
    f, c, lane = measured_family()
    environment = {"kernel": "7.0.0-38-generic", "numpy": "2.4.2", "os": "Linux", "python": "3.12.3",
                   "torch": "2.10.0+rocm7.2.0.lw.gitb6ee5fde", "triton": "3.8.0+amd.rocm7.2.0.git7cb7b059"}
    deps = {"hip": "7.2.26015", "torch": "2.10.0+rocm7.2.0.gitb6ee5fde", "triton": "3.8.0"}
    lane["harness_identity"]["runtime"].update(deps)
    common = {"environment": environment, "interpreter": "CPython 3.12.3", "language": "python"}
    builds = [{"build": "none (pure Python, eager torch; no JIT/compiled extension)", "dependencies": deps, **common},
              {"build": "none (pure python, eager)", "target_language": "triton", "torch": deps["torch"],
               "triton": deps["triton"], **common}]
    f.cands = []
    for cid, identity in zip(("m512.final", "m512.case1"), builds):
        candidate = sample_candidate(f, c)
        candidate["candidate_id"] = cid
        candidate["artifact"].update(adapter="python_single_file", language="triton", build_identity=identity,
                                     file="/artifacts/kernel.py", source_path="kernel.py")
        f.cands.append(candidate)
    return f


def test_identical_m512_exports_spend_one_replay_per_eligible_config():
    f = m512_candidates()
    f._dedupe()
    first, second = f.cands
    assert second["status"] == "duplicate" and second["reason"] == "same artifact as m512.final"
    actions = f.schedule_replays()
    assert [a["id"] for a in actions] == [f"m512.final@{first['origin_config']}"]
    assert first["artifact"]["build_identity"]["build"] != second["artifact"]["build_identity"]["build"]


@pytest.mark.parametrize("change", [
    {"build": "none (eager with alternate flags)"},
    {"build_options": {"fast_math": True}},
    {"backend_revision": "custom"},
    {"target_language": "gluon"},
    {"hip": "7.1"},
    {"torch": "2.8"},
    {"dependencies": {"custom_extension": "nightly"}},
    {"dependencies": {"torch": "2.0"}},  # conflicts with the flat declaration
    {"environment": {"python": "3.13.0"}},
])
def test_m512_distinct_build_requirements_keep_separate_replays(change):
    f = m512_candidates()
    f.cands[1]["artifact"]["build_identity"].update(change)
    f._dedupe()
    assert all(c["status"] == "exported" for c in f.cands)
    assert len(f.schedule_replays()) == 2


def test_unresolved_hip_and_other_adapters_require_distinct_replays():
    f = m512_candidates()
    f.frozen_info[f.cands[0]["origin_config"]]["harness_identity"]["runtime"].pop("hip")
    f._dedupe()
    assert len(f.schedule_replays()) == 2
    f = m512_candidates()
    for cand in f.cands:
        cand["artifact"]["adapter"] = "compiled_module"
    f._dedupe()
    assert len(f.schedule_replays()) == 2


@pytest.mark.parametrize("change", [
    lambda r: r.pop("oracle_digest"),
    lambda r: r.pop("correctness_source_sha256"),
    lambda r: r.update(timing_source_sha256="f" * 64),
    lambda r: r.update(harness_identity={**r["harness_identity"], "runtime": {"torch": "changed"}}),
    lambda r: r.update(timing_basis="wall"),
    lambda r: r["per_case"].pop(),
    lambda r: r["per_case"][1].update(case_id="hot"),
    lambda r: r["per_case"][1].update(repeats=1),
    lambda r: r["per_case"][1].pop("candidate_cv"),
])
def test_partial_or_incompatible_receipt_cannot_pass(change):
    f, c, lane = measured_family()
    result = receipt(lane)
    change(result)
    assert f.judge_replay(sample_candidate(f, c), c, result)["status"] == "error"


@pytest.mark.parametrize("change", [
    lambda lane: lane["baseline_repeats"][1].update(ms=[1, 1]),
    lambda lane: lane["baseline_repeats"][1].update(case_id="hot"),
    lambda lane: lane.update(family_signature=[99, 8, 8]),
    lambda lane: lane["baseline_per_case"][0].update(signature=[99, 8, 8]),
    lambda lane: lane.update(harness_identity={}),
    lambda lane: lane.update(timing_basis="unknown"),
])
def test_invalid_freeze_excludes_config(change):
    f, c, lane = measured_family()
    change(lane)
    f.judge_lanes()
    assert not f.frozen(c["id"])


def test_freeze_rejects_substituted_requested_case():
    f, c, _ = measured_family()
    c["cases"] = [{"case_id": "hot"}, "other"]
    f.judge_lanes()
    assert not f.frozen(c["id"])


def test_weighted_latency_and_large_noise_band():
    f, c, lane = measured_family()
    cand = sample_candidate(f, c)
    r = f.judge_replay(cand, c, receipt(lane, hot=2, cold=.1))
    assert r["speedup"] == pytest.approx(1 / 1.981)
    assert fs.beats(1 / 3, 1.732) is False and fs.beats(2, 1) is False
    f.cands = [cand]
    f.cell_results = {f.cell(cand, c): r}
    assert f.select_all()[c["id"]]["status"] == "stock"


def test_fastest_absolute_candidate_survives_drift_in_stock_samples():
    f, config, lane = measured_family()
    f.cands, f.cell_results = [], {}
    for name, candidate_ms, stock_sample in [("fast", .8, 1), ("slow", .9, 2)]:
        candidate = {**sample_candidate(f, config), "candidate_id": name}
        result = receipt(lane, hot=candidate_ms, cold=candidate_ms)
        for case in result["per_case"]:
            case["baseline_ms"] = stock_sample
        f.cands.append(candidate)
        f.cell_results[f.cell(candidate, config)] = f.judge_replay(candidate, config, result)
    assert f.select_all()[config["id"]]["selected"] == "fast"


def test_prior_receipt_requires_matching_runtime_build_and_incumbent():
    f, c, lane = measured_family()
    x = sample_candidate(f, c)
    x["artifact"]["prior_artifact_id"] = "a1"
    ev = {**receipt(lane), "repeats": 3, "build_identity": x["artifact"]["build_identity"], "incumbent": None,
          "entrypoint": "gemm", "receipt_version": fs.RECEIPT_VERSION, "case_identity": f.case_identity(c)}
    f.prior_entries = [dict(artifact_id="a1", target="gfx950", signature=c["signature"], contract=f.contract_of(c), evidence=ev)]
    assert f.prior_evidence(x, c)["reused"] == "prior_manifest"
    ev.pop("case_identity")
    assert f.prior_evidence(x, c) is None
    ev["case_identity"] = f.case_identity(c)
    ev.pop("receipt_version")
    assert f.prior_evidence(x, c) is None
    ev.update(receipt_version=fs.RECEIPT_VERSION, entrypoint="other_in_same_module")
    assert f.prior_evidence(x, c) is None
    ev.update(entrypoint="gemm")
    ev["harness_identity"] = {**lane["harness_identity"], "runtime": {"torch": "another"}}
    assert f.prior_evidence(x, c) is None
    ev.update(harness_identity=lane["harness_identity"], build_identity={})
    assert f.prior_evidence(x, c) is None
    ev.update(build_identity=x["artifact"]["build_identity"], incumbent={"source_digest": "b" * 64})
    assert f.prior_evidence(x, c) is None


def test_incumbent_must_be_measured_and_beaten():
    inc = dict(adapter="python_single_file", file="/inc/mod.py", source_path="gemm.py", entrypoint="gemm",
               source_digest="b" * 64)
    f, c, lane = measured_family(inc)
    cand = sample_candidate(f, c)
    f.cands = [cand]
    R = receipt(lane)
    def select():
        f.cell_results = {f.cell(cand, c): f.judge_replay(cand, c, R)}
        return f.select_all()[c["id"]]["status"]
    assert select() == "retain_incumbent"
    R.update(incumbent_correctness_source_sha256=inc["source_digest"], incumbent_timing_source_sha256=inc["source_digest"])
    for row in R["per_case"]:
        row["incumbent_ms"] = .45
    assert select() == "retain_incumbent"
    for row in R["per_case"]:
        row["incumbent_ms"] = .8
    assert select() == "selected"


def test_composition_requires_observed_original_cases_guards_and_fallback():
    f, c, lane = measured_family()
    x = dict(sample_candidate(f, c), origin="composition", parts=["fast","generic"],
             guards=[{"condition":"aligned","strategy":"fast"}], default_strategy="generic")
    R = receipt(lane)
    R["per_case"][0]["branch"] = "fast"
    R["per_case"][1]["branch"] = "generic"
    assert f.judge_replay(x, c, R)["status"] == "error"
    R["guard_checks"] = [{"kind":"boundary","guard_index":0,"matched":True,"branch":"fast","correct":True},
                         {"kind":"fallback","branch":"generic","correct":True},
                         {"kind":"boundary","guard_index":0,"matched":False,"branch":"generic","correct":True}]
    assert f.judge_replay(x, c, R)["status"] == "pass"
    R["guard_checks"][1].update(branch="fast")
    assert f.judge_replay(x, c, R)["status"] == "error"
