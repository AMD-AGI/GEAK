"""layer/tools/preflight.py (unpinned): the reduced case is a single-context case even when cases.json carries a
ctx-mix case (MKUT8 T16 TOOL_BUG: KeyError 'ctx')."""
import importlib.util
import os

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pf():
    spec = importlib.util.spec_from_file_location("mk_preflight", os.path.join(LAYER, "tools", "preflight.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_reduced_manifest_skips_ctx_mix():
    man = {"layer_cases": [
        {"sig": "mix_w4", "ctx_list": [1024, 2048], "width": 4, "roles": ["timing"], "steps": 8},
        {"sig": "c8192_w1", "ctx": 8192, "width": 1, "roles": ["timing"], "steps": 8, "seeds": [3, 4]},
        {"sig": "c1024_w4", "ctx": 1024, "width": 4, "roles": ["timing"], "steps": 8}],
        "sequence": {"from": "x"}}
    new = _pf().reduced_manifest(man, steps=2)
    (c,) = new["layer_cases"]
    assert c["sig"] == "c1024_w4" and c["steps"] == 2 and new["sequence"]["from"] == "c1024_w4"


MT_META = {"tp": 2, "phases": ["decode"], "widths": [1, 4], "context_buckets": [1024, 8192],
           "framework": {"name": "vllm"}, "layer_harness": "cases_vllm_mt",
           "mt": {"schema": "mk.mt/1", "phases": ["decode"], "ctx_mix": [[1024, 2048, 4096, 8192]]}}
MT_CASES = {"layer_cases": [
    {"sig": "w1_ctx1024", "regime": "decode", "ctx": 1024, "width": 1, "roles": ["timing"], "steps": 7, "seeds": [0]},
    {"sig": "w4_ctx8192_mix", "regime": "decode", "width": 4, "num_reqs": 4, "q_per_req": 1,
     "ctx_list": [1024, 2048, 4096, 8192], "roles": ["timing"], "steps": 7, "seeds": [4]}],
    "sequence": {"from": "w1_ctx1024"}}


def _mt_task(tmp_path):
    import json
    t = tmp_path / "task"
    (t / "facts").mkdir(parents=True)
    (t / "meta.json").write_text(json.dumps(MT_META))
    (t / "cases.json").write_text(json.dumps(MT_CASES))
    return t


def test_run_applies_generation_skips_and_records(tmp_path, monkeypatch, capsys):
    """MKUT8 T13: `run` on an MT task skips (OLD GENERATION_SKIPS 'mt') and --record writes the P1 record itself."""
    import json
    monkeypatch.delenv("MK_FREEZE_PREFLIGHT", raising=False)
    pf = _pf()
    t = _mt_task(tmp_path)
    (t / "facts" / "capture_summary.json").write_text(json.dumps({"kv_caches": []}))
    assert pf.main(["run", "--task", str(t), "--work", str(tmp_path / "w"), "--record"]) == 0
    out = pf.parse(capsys.readouterr().out)
    assert out["ok"] and "an MT task" in out["skipped"]
    cs = json.loads((t / "facts" / "capture_summary.json").read_text())
    assert cs["kv_caches"] == [] and "an MT task" in cs["preflight"]["skipped"]
    assert not (tmp_path / "w").exists()
    g = pf.generation_of(str(t))
    assert g["mt"] and g["layer_harness"] == "cases_vllm_mt" and not g["sgl_r1"]


def test_forced_mt_copy_deploys_only_the_reduced_case(tmp_path):
    """MK_FREEZE_PREFLIGHT=1 on an MT task: the reduced copy's meta.mt keeps no mix (else the MT harness asks for a
    case the reduced manifest does not hold)."""
    import json
    t = _mt_task(tmp_path)
    case = _pf().make_task(str(t), str(tmp_path / "copy"))
    meta = json.loads((tmp_path / "copy" / "meta.json").read_text())
    assert case["sig"] == "w1_ctx1024"
    assert meta["mt"] == {"schema": "mk.mt/1", "phases": ["decode"]} and meta["phases"] == ["decode"]
    assert meta["widths"] == [1] and meta["context_buckets"] == [1024]
