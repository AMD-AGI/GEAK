"""layer/tools/deploy_meta.py (CPU, stub framework shim): the deployment record OLD init / capture wrote
(Freeze._base_meta) -- regime + engine of the eager capture command, framework, gfx, world size, and the guard / r1 /
prefix top-k declarations from the blocks layer_hooks.py carries (MKUT8 T13n / T15n wrote it by row scripts; the
real shims were checked in the T13 / T15 containers: regime, framework, gfx, sgl_fix, forward_exc_guard equal OLD)."""
import importlib.util
import json
import os
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(LAYER, "tests", "fixtures", "old_tasks")
STUB = '''
def is_multimodal(model_dir):
    return False


def serve_command(model_dir, tp, port, serve_args, max_model_len, text_only=False):
    cmd = ["vllm", "serve", model_dir, "--tensor-parallel-size", str(tp), "--port", str(port),
           "--served-model-name", "mk_capture", "--enforce-eager", "-O0"]
    if "--max-model-len" not in serve_args:
        cmd += ["--max-model-len", str(max_model_len)]
    return cmd + list(serve_args)


def engine_kwargs(argv, model):
    out, i = {}, 0
    while i < len(argv):
        k = argv[i].lstrip("-").replace("-", "_")
        if k in ("port", "served_model_name"):
            i += 2
            continue
        if k == "enforce_eager":
            out[k] = True
            i += 1
            continue
        if k == "O0":
            i += 1
            continue
        out[k] = argv[i + 1]
        i += 2
    return out


def deployed_regime(serve_flags, env, model, tp):
    eng = engine_kwargs(serve_flags, model)
    return {"framework": "vllm", "cuda_graph": True, "enforce_eager": False, "env": dict(env),
            "serve_flags": list(serve_flags), "deployed_engine": eng}
'''


@pytest.fixture()
def DM(monkeypatch):
    spec = importlib.util.spec_from_file_location("_t_deploy_meta", os.path.join(LAYER, "tools", "deploy_meta.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "_dist_version", lambda d: {"vllm": "0.32.1rc1.dev602+g5d35ce393.rocm100",
                                                        "torch": "2.13.0"}.get(d))
    monkeypatch.setattr(m, "_git_head", lambda p: "")
    monkeypatch.setattr(m, "gfx_of", lambda: "gfx942")
    return m


def make_task(tmp_path, shim_text, serve=("--max-model-len", "8200"), extra=None):   # MKCTX1: 8192 + 7 + 1
    old = json.load(open(os.path.join(FIX, "T13", "meta.json")))
    task = tmp_path / "task"
    (task / "hooks").mkdir(parents=True)
    (task / "hooks" / "fw_vllm.py").write_text(STUB)
    (task / "layer_hooks.py").write_text(shim_text)
    meta = {k: old[k] for k in ("model_path", "tp", "context_buckets", "widths", "mt", "layer_harness")}
    meta["regime"] = {"framework": "vllm", "env": {"A": "0"}, "serve_flags": list(serve)}
    meta["framework"] = {"name": "vllm"}
    meta.update(extra or {})
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "freeze_spec.json").write_text(json.dumps({"steps": 8}))
    return task


def test_record_and_declarations(tmp_path, DM):
    task = make_task(tmp_path, "x = 1\n_mk_forward_exc_guard(_C)\n", extra={"quant_scheme_guard": 2})
    meta, summary = DM.build(str(task), image_digest="sha256:abc")
    eng = meta["regime"]["engine"]
    assert eng["enforce_eager"] is True and eng["max_model_len"] == "8200" and eng["tensor_parallel_size"] == "2"
    assert meta["regime"]["env"] == {"A": "0"} and meta["regime"]["deployed_engine"] == {"max_model_len": "8200"}
    fw = meta["framework"]
    assert (fw["name"], fw["commit"], fw["image_digest"]) == ("vllm", "5d35ce393", "sha256:abc")
    assert fw["packages"]["torch"]["version"] == "2.13.0"
    assert meta["gfx"] == "gfx942" and meta["capabilities"] == {"multi_rank": {"world_size": 2}}
    assert meta["forward_exc_guard"] == 1
    assert "quant_scheme_guard" not in meta and any("quant_scheme_guard removed" in n for n in summary["notes"])


def test_prefix_maxlen_mt(tmp_path, DM):
    # no deployed --max-model-len: OLD prefix_maxlen (MT: ctx + steps x Q over the deployed grid + 256)
    task = make_task(tmp_path, "_mk_quant_scheme_guard(cv)\n_mk_prefix_topk(cv)\n", serve=())
    meta, summary = DM.build(str(task))
    assert summary["prefix_maxlen"] == 8192 + 8 + 256
    assert meta["regime"]["engine"]["max_model_len"] == str(8192 + 8 + 256)
    assert meta["quant_scheme_guard"] == 2 and meta["prefix_topk"] == {"rule": "logit_desc_index_asc", "version": 1}
    assert "forward_exc_guard" not in meta
    assert any("image_digest empty" in n for n in summary["notes"])


def test_prefix_topk_gated_off_is_not_declared(tmp_path, DM):
    """MKUT8 T16n: the 2-pool shim carries the prefix top-k block text but gates it with PREFIX_TOPK = False."""
    task = make_task(tmp_path, "PREFIX_TOPK = False        # T19: False\nif PREFIX_TOPK:\n    _mk_prefix_topk(cv)\n",
                     extra={"prefix_topk": {"rule": "logit_desc_index_asc", "version": 1}})
    meta, summary = DM.build(str(task))
    assert "prefix_topk" not in meta and any("prefix_topk removed" in n for n in summary["notes"])


def test_refuses_without_framework(tmp_path, DM, monkeypatch):
    monkeypatch.setattr(DM, "_dist_version", lambda d: None)
    task = make_task(tmp_path, "")
    with pytest.raises(SystemExit, match="not installed"):
        DM.build(str(task))


# MKCTX1 (USER_DECISIONS 2026-12-24 22:07, option 1): the harness maximum == the deployed maximum == max_context + 1,
# max_context = the largest post-step seq_len of the recorded cases (ctx + (steps - 1) x Q: the first freeze step is
# the prefill). A serve-flag maximum that differs is refused before any capture; none pinned is a note.
SPEC7 = 'SPEC = {"target": "x:Y", "prefix": "model.layers.1", "contexts": [1024, 8192], "widths": [1, 4], ' \
        '"eager_per_sig": 7}\n'


def test_context_max_pinned_and_equal(tmp_path, DM):
    task = make_task(tmp_path, SPEC7, serve=("--max-model-len", str(8192 + 7 + 1)))
    meta, summary = DM.build(str(task))
    assert summary["context_max"] == {"largest_seq_len": 8199, "need_flag": 8200, "flag": 8200, "eager_per_sig": 7}
    assert meta["regime"]["engine"]["max_model_len"] == "8200"


@pytest.mark.parametrize("flag", [8456, 8199, 40960])
def test_context_max_flag_differs_refused(tmp_path, DM, flag):
    task = make_task(tmp_path, SPEC7, serve=("--max-model-len", str(flag)))
    with pytest.raises(SystemExit, match="MKCTX1"):
        DM.build(str(task))


def test_context_max_unpinned_is_a_note(tmp_path, DM):
    task = make_task(tmp_path, "x = 1\n", serve=())
    meta, summary = DM.build(str(task))
    assert any("MKCTX1" in n and "pin" in n for n in summary["notes"])


def test_context_max_speculative_not_refused(tmp_path, DM):
    task = make_task(tmp_path, "x = 1\n", serve=("--max-model-len", "40960", "--speculative-config", "{}"))
    meta, summary = DM.build(str(task))
    assert summary["context_max"]["flag"] == 40960
    assert any("MKCTX1" in n and "speculative" in n for n in summary["notes"])


def test_context_max_last_step_not_judged_refused(tmp_path, DM):
    # eager_per_sig 2 (the default) < 7 recorded steps: the largest case's last step (seq_len 8199) is never judged
    task = make_task(tmp_path, SPEC7.replace(', "eager_per_sig": 7', ''), serve=("--max-model-len", "8200"))
    with pytest.raises(SystemExit, match="eager_per_sig"):
        DM.build(str(task))


def test_context_max_with_cap(tmp_path, DM):
    """freeze_spec.max_seq_len 8192: the 8190 bucket records 2 steps (its second, eager-judged, is 8192), the mix 8185
    records 7: largest recorded seq_len 8192, flag 8193, the default eager_per_sig 2 judges it."""
    task = make_task(tmp_path, "x = 1\n", serve=("--max-model-len", "8193"))
    meta = json.loads((task / "meta.json").read_text())
    meta["context_buckets"] = [1024, 8190]
    meta["mt"]["ctx_mix"] = [[1024, 2048, 4096, 8185]]
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "freeze_spec.json").write_text(json.dumps({"steps": 8, "max_seq_len": 8192}))
    meta, summary = DM.build(str(task))
    assert summary["context_max"] == {"largest_seq_len": 8192, "need_flag": 8193, "flag": 8193, "eager_per_sig": None}


def test_context_max_cap_flag_mismatch(tmp_path, DM):
    task = make_task(tmp_path, "x = 1\n", serve=("--max-model-len", "8200"))
    meta = json.loads((task / "meta.json").read_text())
    meta["context_buckets"] = [1024, 8190]
    meta["mt"]["ctx_mix"] = [[1024, 2048, 4096, 8185]]
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "freeze_spec.json").write_text(json.dumps({"steps": 8, "max_seq_len": 8192}))
    with pytest.raises(SystemExit, match="MKCTX1"):
        DM.build(str(task))


def test_context_max_one_judged_case_at_the_maximum_is_enough(tmp_path, DM):
    """The mix (8185 + 7 steps) also ends at 8192 (a reference step, not eager-judged); the 8190 bucket's 2nd step is
    eager-judged at 8192: accepted (T15 pilot shape)."""
    task = make_task(tmp_path, SPEC7.replace(', "eager_per_sig": 7', ''), serve=("--max-model-len", "8193"))
    meta = json.loads((task / "meta.json").read_text())
    meta["context_buckets"] = [1024, 8190]
    meta["mt"]["ctx_mix"] = [[1024, 2048, 4096, 8185]]
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "freeze_spec.json").write_text(json.dumps({"steps": 8, "max_seq_len": 8192}))
    meta, summary = DM.build(str(task))
    assert summary["context_max"]["largest_seq_len"] == 8192 and summary["context_max"]["eager_per_sig"] == 2


def test_context_max_last_flag_wins(tmp_path, DM):
    """Review MINOR-3: argparse keeps the last of a repeated --max-model-len."""
    task = make_task(tmp_path, SPEC7, serve=("--max-model-len", "8200", "--max-model-len", "32768"))
    with pytest.raises(SystemExit, match="32768"):
        DM.build(str(task))
