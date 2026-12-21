"""Run the scheduler against real snapshots and simulated, source-bound timing receipts."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import family_search as fs
from family_registry import StrategyRegistry
from geak_dispatch import Dispatcher


def scenario(root, run, workload, shapes, **settings):
    spec = {"family_id": f"{workload}_matmul", "workload_id": workload, "operator": "gemm",
            "deployment": {"signature_axes": ["M"]}, "defaults": {"target_language": "python"},
            "configs": [{"id": f"{workload}{m}", "signature": [m], "kernel_path": "/tasks/mm",
                         "op_spec": {"op_kind": "gemm", "abi": "gemm(x)", "layout": "dense", "dtype": "bf16"},
                         "contract": {"graph": {}}} for m in shapes], **settings}
    return {"family_dir": (root / run).as_posix(), "spec": spec, "lanes": [], "results": {},
            "strategy_registry_dir": (root / "registry").as_posix()}


def simulate(state, *, runtime="1", timings=None, weight=1, exporter=None):
    calls = []
    for _ in range(30):
        response = fs.step(state)
        assert not response["errors"], response
        if "final" in response:
            return response["final"], calls
        for job in response["actions"]:
            kind, name = job["type"], job["id"]
            calls.append((kind, name))
            if kind == "lane":
                cfg = job["args"]["family_config"]
                identity = {"oracle_digest": "a"*64, "protocol_digest": "b"*64, "harness_digest": "c"*64,
                            "hardware": {"gfx": "gfx942"}, "runtime": {"version": runtime}}
                state["lanes"].append({"config_id": name, "role": job["role"], "workspace": "/ws",
                    "validation_status": "frozen" if job["role"] == "freeze" else "accepted",
                    "final_patch": "/won.diff", "final_patch_base": "2"*40, "final_speedup": 2,
                    "family_signature": cfg["signature"], "signature_axes": cfg["signature_axes"],
                    "commandment_path": "/ws/cmd", "timing_basis": "events", "oracle_digest": identity["oracle_digest"],
                    "harness_identity": identity, "baseline_per_case": [
                        {"name": "case", "signature": cfg["signature"], "count": weight}],
                    "baseline_repeats": [{"case_id": "case", "ms": [1, 1, 1]}]})
                continue
            inputs = job["inputs"]
            if kind == "plan":
                answer = None
            elif kind == "export" and exporter:
                answer = {"exported": True, "preconditions": [], "artifact": exporter(inputs)}
            elif kind == "export":
                file = Path(inputs["ARTIFACT_DIR"]) / "gemm.py"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(f"def gemm(x):\n    return {name!r}\n")
                answer = {"exported": True, "preconditions": [], "artifact": {
                    "file": file.as_posix(), "source_path": "gemm.py", "entrypoint": "gemm",
                    "source_digest": hashlib.sha256(file.read_bytes()).hexdigest(), "build_identity": {"python": "3"}}}
            else:
                assert kind in ("replay", "generality")
                config = inputs["CONFIG"]
                artifact = inputs["ARTIFACT"]
                sha = artifact["source_digest"]
                directory = Path(inputs.get("REPLAY_DIR") or inputs["EVIDENCE_DIR"])
                directory.mkdir(parents=True, exist_ok=True)
                receipt = {"executed_source_sha256": sha, "entrypoint": artifact["entrypoint"]}
                (directory / "correctness.json").write_text(json.dumps(receipt))
                answer = {**receipt, "status": "pass", "config_id": config["config_id"], "oracle_digest": config["oracle_digest"]}
                if kind == "replay":
                    for i in range(1, 4):
                        (directory / f"timing_{i}.json").write_text(json.dumps({**receipt, "callsite": "run:measure"}))
                    ms = (timings or {}).get(artifact["candidate_id"], .5)
                    answer.update(harness_identity=config["harness_identity"], timing_basis=config["timing_basis"],
                                  correctness_source_sha256=sha, timing_source_sha256=sha,
                                  per_case=[{"case_id": "case", "repeats": 3, "candidate_cv": 0, "candidate_samples_ms": [ms]*3,
                                             "baseline_ms": 1, "candidate_ms": ms}])
                    if inputs["INCUMBENT"] and "incumbent" in (timings or {}):
                        inc = inputs["INCUMBENT"]
                        proof = {"executed_source_sha256": inc["source_digest"], "entrypoint": inc["entrypoint"]}
                        (directory / "incumbent").mkdir()
                        (directory / "incumbent/correctness.json").write_text(json.dumps(proof))
                        for i in range(1, 4):
                            (directory / f"incumbent/timing_{i}.json").write_text(json.dumps({**proof, "callsite": "run:measure"}))
                        answer.update(incumbent_correctness_source_sha256=inc["source_digest"],
                                      incumbent_timing_source_sha256=inc["source_digest"])
                        answer["per_case"][0].update(incumbent_ms=timings["incumbent"],
                                                    incumbent_samples_ms=[timings["incumbent"]]*3)
                    path = directory / "result.json"
                    path.write_text(json.dumps(answer))
                    answer = {"status": "pass", "result_path": str(path)}
            state["results"][f"{kind}:{name}"] = answer
    pytest.fail("scheduler did not terminate")


def selected(path):
    loader = Dispatcher(path)
    return {e["signature"][0]: loader.resolve(e["family_id"], e["target"], e["contract"], e["signature"])(None)
            for e in loader.index.values()}


def test_independent_workloads_and_rollback(tmp_path):
    a = scenario(tmp_path, "a1", "A", [16, 48, 512], specialize_configs="all")
    first, _ = simulate(a)
    active = StrategyRegistry(tmp_path / "registry", "A", "A_matmul")
    assert selected(active.active()) == {m: f"A{m}.final" for m in [16, 48, 512]}
    b = scenario(tmp_path, "b1", "B", [48, 256, 512], specialize_configs=["B256", "B512"])
    second, jobs = simulate(b, timings={"B512.final": .3})
    assert second["summary"]["registry_hits"] == 2
    assert [name for kind, name in jobs if kind == "replay"] == ["B256.final@B256", "B512.final@B512"]
    assert selected(second["active_manifest_path"]) == {48: "A48.final", 256: "B256.final", 512: "B512.final"}
    assert active.active().as_posix() == first["active_manifest_path"]
    updated, _ = simulate(scenario(tmp_path, "a2", "A", [16, 256, 512]))
    assert updated["summary"]["lanes_started"] == 0
    assert selected(active.active()) == {16: "A16.final", 256: "B256.final", 512: "B512.final"}
    assert selected(active.active(rollback=1))[48] == "A48.final"
    assert selected(second["active_manifest_path"])[48] == "A48.final"
    assert simulate(scenario(tmp_path, "a3", "A", [16]))[0]["summary"]["manifest_revision"] == 3


def test_receipt_context_and_repeat_publication(tmp_path):
    st = scenario(tmp_path, "first", "A", [48])
    first, _ = simulate(st)
    assert fs.step(st)["final"] == first
    same, jobs = simulate(scenario(tmp_path, "same", "B", [48]))
    assert same["summary"]["registry_hits"] == 1 and not any(k == "replay" for k, _ in jobs)
    for i, changes in enumerate([{"weight": 3}, {"runtime": "2"}]):
        result, _ = simulate(scenario(tmp_path, f"changed{i}", f"C{i}", [48]), **changes)
        assert result["summary"]["replay_jobs"] == 1 and result["summary"]["lanes_started"] == 0
    with sqlite3.connect(tmp_path / "registry/registry.sqlite3") as db:
        assert db.execute("select count(*) from observations").fetchone()[0] == 3
        assert db.execute("select count(*) from provenance").fetchone()[0] == 4
    incompatible = scenario(tmp_path, "other", "D", [48], deployment={"signature_axes": ["K"]})
    assert simulate(incompatible)[0]["summary"]["lanes_started"] == 1
    artifact = json.loads(Path(first["manifest_path"]).read_text())["artifacts"][0]
    (tmp_path / "registry/packages" / artifact["source_digest"] / "kernel.py").write_text("broken")
    fresh = scenario(tmp_path, "broken", "E", [48])
    assert simulate(fresh)[0]["summary"]["lanes_started"] == 1


def test_prior_winner_and_concurrent_publishers(tmp_path):
    simulate(scenario(tmp_path, "a", "A", [48]))
    active = StrategyRegistry(tmp_path / "registry", "A", "A_matmul")
    left = scenario(tmp_path, "left", "A", [48], specialize_configs="all")
    left["spec"]["configs"][0]["id"] = "challenger"
    right = scenario(tmp_path, "right", "A", [48], specialize_configs="all")
    right["spec"]["configs"][0]["id"] = "concurrent"
    assert fs.step(right)["actions"][0]["type"] == "plan"
    kept, _ = simulate(left, timings={"challenger.final": .495})
    assert selected(kept["active_manifest_path"]) == {48: "A48.final"}
    stale, _ = simulate(right, timings={"concurrent.final": .3})
    assert stale["validation_status"] == "invalid_manifest" and "revision changed" in stale["manifest_errors"][0]
    assert selected(active.active()) == {48: "A48.final"}
    assert selected(simulate(scenario(tmp_path, "retry", "A", [48]))[0]["active_manifest_path"]) == {48: "concurrent.final"}


def test_priority_shape_challenges_a_shared_stock_win(tmp_path):
    first = scenario(tmp_path, "first", "A", [16, 48, 256], replay_budget=4)
    first["spec"]["configs"][2]["priority"] = 1
    result, jobs = simulate(first, timings={"A256.final": .3})
    assert result["summary"]["specialized_lanes"] == 1
    assert selected(result["active_manifest_path"]) == {16: "A48.final", 48: "A48.final", 256: "A256.final"}
    assert ("replay", "A256.final@A256") in jobs and ("replay", "A256.final@A48") not in jobs
    # This workload includes an unseen shape. Only the portable strategy may run there.
    result, jobs = simulate(scenario(tmp_path, "next", "B", [48, 99, 256]))
    assert result["summary"]["lanes_started"] == 0 and result["summary"]["registry_hits"] == 3
    assert [name.split("@")[1] for kind, name in jobs if kind == "replay"] == ["B99"]
    assert selected(result["active_manifest_path"])[99] == "A48.final"


def test_same_workload_local_manifest_and_failed_freeze(tmp_path):
    first, _ = simulate(scenario(tmp_path, "first", "A", [48]))
    second = scenario(tmp_path, "second", "A", [48])
    second["prior_manifest"] = json.loads(Path(first["manifest_path"]).read_text())
    published, _ = simulate(second)
    assert published["summary"]["replay_jobs"] == 0
    failed = scenario(tmp_path, "failed", "A", [48])
    failed["lanes"].append({"config_id": "A48", "role": "freeze", "error": "failed freeze"})
    result, _ = simulate(failed)
    assert result["validation_status"] == "invalid_manifest"
    active = StrategyRegistry(tmp_path / "registry", "A", "A_matmul")
    assert active.active().as_posix() == published["active_manifest_path"]
    assert selected(active.active()) == {48: "A48.final"}


def test_migrate_older_receipts_by_replay(tmp_path):
    original = scenario(tmp_path, "before", "A", [48])
    original.pop("strategy_registry_dir")
    baseline, _ = simulate(original)
    prior = json.loads(Path(baseline["manifest_path"]).read_text())
    receipt = prior["entries"][0]["evidence"]
    receipt.pop("case_identity")
    receipt["receipt_version"] = 2
    migration = scenario(tmp_path, "migration", "A", [48])
    migration["prior_manifest"] = prior
    published, _ = simulate(migration)
    assert published["summary"]["replay_jobs"] == 1
    assert published["summary"]["lanes_started"] == 0
    assert published["summary"]["manifest_revision"] == 2
    other, _ = simulate(scenario(tmp_path, "after", "B", [48]))
    assert other["summary"]["registry_hits"] == 1
    assert selected(other["active_manifest_path"]) == {48: "A48.final"}


def test_fallback_must_resolve_deployed_bytes(tmp_path, monkeypatch):
    deployed = tmp_path / "deployed_family_test.py"
    deployed.write_text("def gemm(x): return 'deployed'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for matched in (True, False):
        st = scenario(tmp_path, str(matched), "A", [48], fallback={"callable": "deployed_family_test:gemm"})
        st["spec"]["configs"][0]["incumbent"] = {
            "entrypoint": "gemm", "source_digest": hashlib.sha256(deployed.read_bytes()).hexdigest() if matched else "5"*64}
        result, _ = simulate(st)
        if matched:
            loader = Dispatcher(result["active_manifest_path"])
            assert loader.resolve("A_matmul", "gfx942", {}, [48])(None) == "deployed"
        else:
            assert "fallback does not match" in result["manifest_errors"][0]


def test_registry_preserves_alternatives_and_rejects_tampering(tmp_path):
    simulate(scenario(tmp_path, "first", "A", [48]))
    second = scenario(tmp_path, "second", "B", [48], specialize_configs="all")
    result, _ = simulate(second, timings={"B48.final": .7})
    assert selected(result["active_manifest_path"]) == {48: "A48.final"}
    # Simulate an interrupted write to the index and ensure invalid evidence cannot skip replay.
    with sqlite3.connect(tmp_path / "registry/registry.sqlite3") as db:
        assert db.execute("select count(distinct strategy) from observations").fetchone()[0] == 2
        db.execute("update observations set evidence='{}' where seq=1")
    third, _ = simulate(scenario(tmp_path, "third", "C", [48]))
    assert selected(third["active_manifest_path"]) == {48: "B48.final"}


def test_revocation_blocks_rollback_and_cross_workload_import(tmp_path):
    result, _ = simulate(scenario(tmp_path, "first", "A", [48]))
    artifact = json.loads(Path(result["manifest_path"]).read_text())["artifacts"][0]
    registry = StrategyRegistry(tmp_path / "registry", "A", "A_matmul")
    registry.revoke(artifact["source_digest"], "failed additional correctness checks")
    with pytest.raises(ValueError, match="revoked artifact"):
        registry.active(rollback=1)
    fresh, _ = simulate(scenario(tmp_path, "second", "B", [48]))
    assert fresh["summary"]["lanes_started"] == 1
    assert selected(fresh["active_manifest_path"]) == {48: "B48.final"}


@pytest.mark.parametrize("measured", [True, False])
def test_retained_incumbent_and_failed_activation(tmp_path, measured):
    st = scenario(tmp_path, "first", "A", [48])
    source = tmp_path / "deployed.py"
    source.write_text("def gemm(x): return 'deployed'")
    st["spec"]["configs"][0]["incumbent"] = {
        "adapter": "python_single_file", "file": str(source), "source_path": "gemm.py",
        "source_digest": hashlib.sha256(source.read_bytes()).hexdigest(), "entrypoint": "gemm"}
    if measured:
        st["spec"]["replay_budget"] = 1
    first, _ = simulate(st, timings={"incumbent": .4} if measured else None)
    assert first["summary"]["replay_jobs"] == (1 if measured else 2)
    assert selected(first["active_manifest_path"]) == {48: "deployed"}
    active = StrategyRegistry(tmp_path / "registry", "A", "A_matmul")
    invalid = scenario(tmp_path, "invalid", "A", [48])
    invalid["spec"]["configs"][0]["incumbent"] = {"file": "missing"}
    result, _ = simulate(invalid)
    assert result["validation_status"] == "invalid_manifest" and selected(active.active()) == {48: "deployed"}


def test_specialization_limits_and_legacy_import(tmp_path):
    for invalid in [{"specialize_configs": ["unknown"]}, {"specialize_configs": "all", "max_lanes": 1},
                    {"specialize_configs": "all", "replay_budget": 1}]:
        assert fs.step(scenario(tmp_path, "bad", "A", [48, 256], **invalid))["errors"]
    st = scenario(tmp_path, "legacy", "A", [48])
    patch = tmp_path / "original.diff"
    patch.write_text("simulated patch")
    entry = {"implementation_id": "gemm:48", "backend": "python", "coverage": {"exact": [[48]]},
             "artifact": {"path": str(patch), "kind": "lane_patch"}}
    st["legacy_catalog"] = {"operator": "gemm", "signature_axes": ["M"],
                            "implementations": [entry, {**entry, "implementation_id": "no_base"}]}
    st["legacy_sources"] = {"gemm:48": {"workspace": str(tmp_path), "base_commit": "3"*40}}
    result, jobs = simulate(st, timings={"legacy.0": .3})
    assert ("replay", "legacy.0@A48") in jobs and selected(result["active_manifest_path"]) == {48: "legacy.0"}
    assert "no_base" in json.loads(Path(result["results_path"]).read_text())["import_errors"][0]
