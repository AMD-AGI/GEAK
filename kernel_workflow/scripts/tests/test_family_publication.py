"""Exercise the real step loop and resolver with portable Python files and simulated GPU receipts."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import family_search as fs
from geak_dispatch import Dispatcher


def test_precision_keys_prior_snapshot_and_missing_artifact(tmp_path):
    configs = [
        {"id": dtype, "signature": [8], "op_spec": {"op_kind": "gemm", "dtype": dtype, "abi": "gemm(x)", "layout": "dense"},
         "contract": {"graph": {}}, "kernel_path": "/work/gemm"}
        for dtype in ("bf16", "fp16")
    ]
    spec = {"family_id": "gemm", "operator": "gemm", "deployment": {"signature_axes": ["M"]},
            "configs": configs, "defaults": {"target_language": "python"}}

    def run(out, prior=None, runtime="A"):
        state = {"family_dir": out.as_posix(), "spec": spec, "lanes": [], "results": {}, "prior_manifest": prior}
        jobs = []
        for _ in range(12):
            res = fs.step(state, out)
            assert not res["errors"]
            if "final" in res:
                assert res["final"]["validation_status"] == "ok", res
                return json.loads((out / "dispatch_manifest.json").read_text()), jobs
            for action in res["actions"]:
                kind, cid = action["type"], action["id"]
                jobs.append((kind, action.get("role")))
                if kind == "lane":
                    identity = {"oracle_digest": "a"*64, "protocol_digest": "b"*64, "harness_digest": "c"*64,
                                "hardware": {"gfx": "gfx942"}, "runtime": {"version": runtime}}
                    state["lanes"].append({"config_id": cid, "role": action["role"], "workspace": "/ws/" + cid,
                        "validation_status": "frozen" if action["role"] == "freeze" else "accepted", "final_speedup": 2,
                        "final_patch": "/wins/" + cid, "final_patch_base": "9"*40, "commandment_path": "/frozen/protocol",
                        "family_signature": [8], "signature_axes": ["M"], "timing_basis": "device_event",
                        "harness_identity": identity, "oracle_digest": identity["oracle_digest"],
                        "baseline_per_case": [{"name": "main", "signature": [8]}], "baseline_repeats": [{"case_id": "main", "ms": [1,1,1]}]})
                    continue
                if kind == "plan":
                    result = None
                elif kind == "export":
                    directory = Path(action["inputs"]["ARTIFACT_DIR"])
                    directory.mkdir(parents=True)
                    path = directory / "impl.py"
                    path.write_text("def gemm(x):\n    return " + repr(cid.split(".")[0]) + "\n")
                    result = {"exported": True, "preconditions": [], "artifact": {"file": path.as_posix(),
                              "source_path": "impl.py", "entrypoint": "gemm", "build_identity": {"language": "python"},
                              "source_digest": hashlib.sha256(path.read_bytes()).hexdigest()}}
                else:
                    assert kind == "replay"
                    inputs = action["inputs"]
                    digest = inputs["ARTIFACT"]["source_digest"]
                    frozen = inputs["CONFIG"]
                    result = {"status": "pass", "oracle_digest": frozen["oracle_digest"], "harness_identity": frozen["harness_identity"],
                              "timing_basis": frozen["timing_basis"], "executed_source_sha256": digest,
                              "correctness_source_sha256": digest, "timing_source_sha256": digest,
                              "per_case": [{"case_id": "main", "repeats": 3, "candidate_cv": 0, "baseline_ms": 1, "candidate_ms": .5}]}
                    directory = Path(inputs["REPLAY_DIR"])
                    directory.mkdir(parents=True, exist_ok=True)
                    receipt = {"executed_source_sha256": digest, "entrypoint": inputs["ARTIFACT"]["entrypoint"]}
                    (directory / "correctness.json").write_text(json.dumps(receipt))
                    for i in range(1, inputs["REPEATS"] + 1):
                        (directory / f"timing_{i}.json").write_text(json.dumps({**receipt, "callsite": "unittest.py:measure"}))
                    path = directory / "result.json"
                    path.write_text(json.dumps(result))
                    result = {"status": "pass", "result_path": str(path)}
                state["results"][kind + ":" + cid] = result
        raise AssertionError("scheduler did not finish")

    first, _ = run(tmp_path / "first")
    assert len(first["entries"]) == 2
    second, jobs = run(tmp_path / "second", first)
    assert ("lane", "representative") not in jobs and ("replay", None) not in jobs
    _, changed = run(tmp_path / "changed", first, runtime="B")
    assert changed.count(("replay", None)) == 2
    # Each revision has a private copy of the verified winner.
    for art in first["artifacts"]:
        Path(art["abs_path"]).unlink()
    d = Dispatcher(tmp_path / "second" / "dispatch_manifest.json")
    for entry in second["entries"]:
        assert entry["target"] == "gfx942"
        assert d.resolve("gemm", "gfx942", entry["contract"], [8])(None) == entry["contract"]["dtype"]
    _, recovered = run(tmp_path / "recovered", first)
    assert recovered.count(("lane", "representative")) == 2
