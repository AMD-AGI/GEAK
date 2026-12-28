"""layer/tools/write_cases.py (CPU): the cases.json of a new-layout task equals OLD's ut_manifest.json for the frozen
rows T13 (vLLM MT), T15 (SGLang MT, r1) and T11 (vLLM MT, prefix top-k stamp) -- every key byte-equal except the
sha256 of the stamped generator files, which are the task's own hooks/ bytes (MKUT8 T13n / T15n built it by hand)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(LAYER, "tests", "fixtures", "old_tasks")
TOOL = os.path.join(LAYER, "tools", "write_cases.py")
SHIM = {"T13": "decoder_residual_1pool/vllm_mt", "T15": "decoder_residual_1pool/sglang_mt",
        "T11": "decoder_attn_indexer_2pool/vllm_mt"}


def make_task(tmp_path, row, steps=8):
    old_meta = json.load(open(os.path.join(OLD, row, "meta.json")))
    fw = old_meta["framework"]["name"]
    task = tmp_path / row
    (task / "mk_ut").mkdir(parents=True)
    example_hooks.copy(fw, task / "hooks")
    for f in ("synth_ref.py", "CONSTANTS.json"):
        shutil.copyfile(os.path.join(LAYER, "judge", f), task / "mk_ut" / f)
    shutil.copyfile(os.path.join(LAYER, "examples", SHIM[row], "layer_hooks.py"), task / "layer_hooks.py")
    meta = {k: old_meta[k] for k in ("context_buckets", "widths", "tp", "mt", "layer_harness", "framework",
                                     "regime") if k in old_meta}
    if "prefix_topk" in old_meta:
        meta["prefix_topk"] = old_meta["prefix_topk"]
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "freeze_spec.json").write_text(json.dumps({"steps": steps, "contexts": meta["context_buckets"]}))
    return task


def run(task, *extra):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", TOOL, "--task", str(task)] + list(extra), capture_output=True,
                          text=True, env=env)


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


@pytest.mark.parametrize("row", ["T13", "T15", "T11"])
def test_equals_old_manifest(tmp_path, row):
    task = make_task(tmp_path, row)
    r = run(task)
    assert r.returncode == 0, r.stdout + r.stderr
    new = json.load(open(task / "cases.json"))
    old = json.load(open(os.path.join(OLD, row, "cases.json")))
    assert {k: v for k, v in new.items() if k != "generator"} == {k: v for k, v in old.items() if k != "generator"}
    gn, go = new["generator"], old["generator"]
    assert sorted(gn) == sorted(go)
    for k in ("script", "version", "synth_ref", "prefix_topk"):
        assert gn.get(k) == go.get(k), k
    for stamp in ("mt", "sglang"):
        if stamp not in go:
            continue
        assert {k: v for k, v in gn[stamp].items() if k != "files"} == \
               {k: v for k, v in go[stamp].items() if k != "files"}
        assert gn[stamp]["files"], stamp
        for f, h in gn[stamp]["files"].items():     # the task's own hooks/ bytes
            assert h == _sha(task / "hooks" / f)
    assert all(c["steps"] == 7 for c in new["layer_cases"])     # freeze_spec.steps 8 -> 7 recorded steps


def test_steps_and_refusals(tmp_path):
    task = make_task(tmp_path, "T13", steps=4)
    r = run(task)
    assert r.returncode == 2 and "at least 4" in r.stdout
    r = run(task, "--steps", "5", "--print")
    assert r.returncode == 0 and not (task / "cases.json").exists()
    assert all(c["steps"] == 5 for c in json.loads(r.stdout)["layer_cases"])
    meta = json.load(open(task / "meta.json"))
    meta["vllm_tv2"] = {"generation": "tv2"}     # vllm_tv (tv1) is ported (test_tools_vllm_tv.py); tv2 is not
    (task / "meta.json").write_text(json.dumps(meta))
    r = run(task, "--steps", "7")
    assert r.returncode == 2 and "not ported" in r.stdout


def test_plain_decode_grid(tmp_path):
    task = make_task(tmp_path, "T13")
    meta = json.load(open(task / "meta.json"))
    meta.pop("mt")
    (task / "meta.json").write_text(json.dumps(meta))
    r = run(task)
    assert r.returncode == 0, r.stdout + r.stderr
    man = json.load(open(task / "cases.json"))
    assert [c["sig"] for c in man["layer_cases"]] == ["w1_ctx1024", "w1_ctx8192", "w4_ctx1024", "w4_ctx8192"]
    assert [c["seeds"] for c in man["layer_cases"]] == [[0], [1], [2], [3]]
    assert "mt" not in man["generator"]


def test_eager_per_sig_from_spec_line(tmp_path):
    """MKCTX1: cases.json records the eager steps the harness judges (layer_hooks SPEC eager_per_sig, DecoderCases'
    constructor argument), not the default, so the manifest says what runs."""
    task = make_task(tmp_path, "T13")
    text = (task / "layer_hooks.py").read_text()
    import re as _re
    m = list(_re.finditer(r"^SPEC = (\{.*\})$", text, _re.M))
    assert len(m) == 1
    spec = json.loads(m[0].group(1))
    spec["eager_per_sig"] = 7
    (task / "layer_hooks.py").write_text(text[:m[0].start(1)] + json.dumps(spec) + text[m[0].end(1):])
    r = run(task)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.load(open(task / "cases.json"))["eager_per_sig"] == 7


def _capped(tmp_path, buckets, mix, cap, steps=8):
    task = make_task(tmp_path, "T13", steps=steps)
    meta = json.load(open(task / "meta.json"))
    meta["context_buckets"] = list(buckets)
    meta["mt"]["ctx_mix"] = [list(mix)]
    (task / "meta.json").write_text(json.dumps(meta))
    spec = json.load(open(task / "freeze_spec.json"))
    spec.update(contexts=list(buckets), max_seq_len=cap)
    (task / "freeze_spec.json").write_text(json.dumps(spec))
    return task


def test_max_seq_len_caps_each_case(tmp_path):
    """MKCTX1: freeze_spec.max_seq_len N (= max_context, the harness / server maximum N + 1): every case records
    min(steps - 1, (N - ctx) / Q) steps, so no recorded step exceeds N and the largest bucket's last step (a judged
    eager step: 2 recorded steps) is exactly N."""
    task = _capped(tmp_path, [1024, 8190], [1024, 2048, 4096, 8185], 8192)
    r = run(task)
    assert r.returncode == 0, r.stdout + r.stderr
    got = {c["sig"]: c["steps"] for c in json.load(open(task / "cases.json"))["layer_cases"]}
    assert got == {"w1_ctx1024": 7, "w1_ctx8190": 2, "w4_ctx1024": 7, "w4_ctx8190": 2, "w4_ctx8185_mix": 7}


@pytest.mark.parametrize("buckets,mix,why", [([1024, 8191], [1024, 8185], "fewer than"),     # 1 step: never judged
                                             ([1024, 8100], [1024, 8100], "reaches"),        # nothing reaches N
                                             ([1024, 8200], [1024, 8185], "above")])         # starts above N
def test_max_seq_len_refusals(tmp_path, buckets, mix, why):
    task = _capped(tmp_path, buckets, mix, 8192)
    r = run(task)
    assert r.returncode != 0 and why in r.stdout, r.stdout + r.stderr


def test_max_seq_len_reached_only_by_unjudged_steps_refused(tmp_path):
    """Review MINOR: the cap must be reached by a case whose last step the eager leg judges (<= eager_per_sig steps):
    buckets 1024 / 8185 (7 steps to 8192, only the first 2 judged) and no 8190 bucket -> refused."""
    task = _capped(tmp_path, [1024, 8185], [1024, 2048, 4096, 8100], 8192)
    r = run(task)
    assert r.returncode != 0 and "judged" in r.stdout, r.stdout + r.stderr
