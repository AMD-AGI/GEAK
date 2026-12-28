"""MKDRAFT-3 (extra): ``mkut.py scaffold --phases draft_extend,draft_decode`` writes a DRAFTER task (meta.mt mk.mt/2
through mt_cases.draft_mt_meta): Q from the serve flags' num_draft_tokens (as the verify path), chain =
--speculative-num-steps - 1, topk 1, the --draft-* grid, accept patterns, the DECLARED seed (required, never assumed).
Mixing draft and target phases / flags is refused. Every existing scaffold output is byte-identical to the
scaffold.py of 68fb3fd5 (run on the same tree). Fails on 68fb3fd5 (no drafter flags there)."""
import json
import os
import subprocess
import sys

import pytest

import draft_fixture as DF

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(LAYER, "tools", "scaffold.py")
BASE_REV = "68fb3fd5"
SERVE = ["--tp", "2", "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "5", "--speculative-eagle-topk",
         "1", "--speculative-num-draft-tokens", "6", "--max-running-requests", "8"]
DRAFT = ["--family", "sglang_dsa_draft", "--prefix", "model.layers.78", "--kind", "draft", "--index", "78",
         "--tp", "2", "--tp-groups", "0+1", "--contexts", "1024,8192", "--widths", "1,4,6,24",
         "--phases", "draft_extend,draft_decode", "--draft-num-reqs", "1,4", "--draft-contexts", "1024,8192",
         "--draft-ctx-mix", "1024,8192,2048,4096", "--draft-seed", "reuse:2048"]
TARGET = "sglang.srt.models.deepseek_nextn:DeepseekModelNextN"
RUNNER = r"""
import os, sys
if os.environ.get("MK_T_BLOCK_MT"):          # a layer copy without judge/mt_cases.py (test_cold_verify_cli's)
    import importlib.abc

    class _Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "mt_cases":
                raise ImportError("mt_cases blocked")
            return None
    sys.meta_path.insert(0, _Block())
src_path, tool = sys.argv[1], sys.argv[2]
sys.path[0] = os.path.dirname(tool)
g = {"__name__": "_scaffold_under_test", "__file__": tool}
exec(compile(open(src_path).read(), tool, "exec"), g)
sys.exit(g["main"](sys.argv[3:]))
"""


def _run(tmp_path, args, serve, src=TOOL, sub="task", env=None, fw="sglang"):
    model = tmp_path / "model"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(json.dumps({"model_type": "glm_moe_dsa"}))
    task = tmp_path / sub
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER)
    r = subprocess.run([sys.executable, "-B", str(runner), str(src), TOOL, "scaffold", "--task", str(task),
                        "--model", str(model), "--framework", fw] + list(args) + ["--"] + list(serve),
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(env or {})),
                       cwd=str(tmp_path))
    return r.returncode, r.stdout + r.stderr, task


def _draft(tmp_path, *extra, serve=SERVE, drop=()):
    args = [x for x in DRAFT]
    for flag in drop:
        i = args.index(flag)
        del args[i:i + 2]
    rc, out, task = _run(tmp_path, ["--target", TARGET] + args + list(extra), serve)
    if rc:
        return rc, out, None, None
    return 0, out, json.loads((task / "meta.json").read_text()), json.loads((task / "freeze_spec.json").read_text())


def test_drafter_task_meta(tmp_path):
    rc, out, meta, spec = _draft(tmp_path)
    assert rc == 0, out
    M = DF.load_mt()
    want = M.draft_mt_meta(DF.spec(draft_ctx_mix=[[1024, 8192, 2048, 4096]]))
    assert meta["mt"] == want and meta["mt"]["schema"] == "mk.mt/2"
    d = meta["mt"]["draft"]
    assert (d["q_per_req"], d["chain"], d["topk"], d["seed"]) == (6, 4, 1, {"reuse": True, "width": 2048})
    assert d["accept_patterns"] == ["all", "one"] and d["algorithm"] == "EAGLE"
    assert meta["phases"] == ["draft_extend", "draft_decode"] and meta["family"]["id"] == "sglang_dsa_draft"
    assert M.meta_problems(meta) == []
    assert spec["draft_chain"] == 4 and spec["draft_seed"] == {"reuse": True, "width": 2048} and spec["q_per_req"] == 6
    assert "draft_num_reqs" in spec and "phases" in spec and "verify_num_reqs" not in spec


def test_drafter_options(tmp_path):
    rc, out, meta, _ = _draft(tmp_path, "--draft-accept-patterns", "one", "--phases", "draft_decode",
                              "--widths", "1,4", drop=("--phases", "--widths", "--draft-seed"))
    assert rc == 1 and "--draft-seed" in out                                   # the seed is never assumed
    rc, out, meta, _ = _draft(tmp_path / "b", "--draft-accept-patterns", "one", "--phases", "draft_decode",
                              "--widths", "1,4", "--draft-seed", "none", drop=("--phases", "--widths", "--draft-seed"))
    assert rc == 0, out
    assert meta["mt"]["phases"] == ["draft_decode"] and meta["mt"]["draft"]["accept_patterns"] == ["one"]
    assert meta["mt"]["draft"]["seed"] == {"reuse": False, "width": None}


@pytest.mark.parametrize("extra,serve,drop,msg", [
    (["--phases", "decode,draft_decode"], SERVE, ("--phases",), "phases"),
    (["--ctx-mix", "1024,2048"], SERVE, (), "--ctx-mix in a drafter task"),
    (["--verify-num-reqs", "1"], SERVE, (), "--verify-num-reqs in a drafter task"),
    ([], ["--tp", "2"], (), "speculative serve flags"),
    (["--q-per-req", "5"], SERVE, (), "--q-per-req 5 != the serve flags' 6"),
    ([], [x if x != "8" else "2" for x in SERVE], (), "> --max-running-requests 2"),
    ([], ["--tp", "2", "--speculative-algorithm", "EAGLE", "--speculative-num-draft-tokens", "6"], (),
     "--speculative-num-steps"),
    ([], SERVE[:7] + ["2"] + SERVE[8:], (), "topk 2"),
    (["--draft-seed", "2048"], SERVE, ("--draft-seed",), "'reuse:<width>'"),
    (["--widths", "1,4"], SERVE, ("--widths",), "meta.widths"),
])
def test_drafter_refusals(tmp_path, extra, serve, drop, msg):
    rc, out, _, _ = _draft(tmp_path, *extra, serve=serve, drop=drop)
    assert rc == 1 and msg in out, out


def test_mixing_refused_in_the_spec_keys():
    """Even under a family that listed both kinds, draft and target phases never share a task."""
    import argparse
    import importlib.util
    sys.path.insert(0, os.path.join(LAYER, "judge"))
    spec = importlib.util.spec_from_file_location("_t_scaffold_draft", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a = argparse.Namespace(ctx_mix=[], verify_num_reqs="", verify_cases="", verify_ctx_mix=[], verify_contexts="",
                           q_per_req=None, draft_num_reqs="1", draft_cases="", draft_contexts="", draft_ctx_mix=[],
                           draft_accept_patterns="", draft_seed="none")
    for ph in (["decode", "draft_decode"], ["target_verify", "draft_extend"]):
        with pytest.raises(ValueError, match="the drafter is a separate task"):
            m._mt_spec_keys(a, SERVE, {}, ph)
    with pytest.raises(ValueError, match="the drafter is a separate task"):      # --draft-* flags on a decode task
        m._mt_spec_keys(a, SERVE, {}, ["decode"])
    out = m._mt_spec_keys(a, SERVE, {}, ["draft_decode"])
    assert out["draft_chain"] == 4 and out["q_per_req"] == 6 and out["phases"] == ["draft_decode"]


def test_target_family_refuses_draft_phases(tmp_path):
    args = [x if x != "sglang_dsa_draft" else "sglang_dsa_decoder" for x in DRAFT]
    rc, out, _ = _run(tmp_path, ["--target", "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer"] + args, SERVE)
    assert rc == 1 and "not in sglang_dsa_decoder.phases_supported" in out


# ------------------------------------------------------------------------------------------- existing outputs

def _tree(d):
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f)
            out[os.path.relpath(p, d)] = open(p, "rb").read()
    return out


EXISTING = {
    "plain_decode": (["--family", "decoder_residual_1pool", "--target",
                      "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer"], ["--tp", "2"]),
    "mt_decode": (["--family", "decoder_residual_1pool", "--target", "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer",
                   "--ctx-mix", "1024,2048,4096,8192", "--env", "SGLANG_USE_AITER=0", "--speed-env",
                   "SGLANG_USE_AITER=1"], ["--tp", "2"]),
    "verify": (["--family", "sglang_dsa_decoder", "--target", "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer",
                "--phases", "decode,target_verify", "--verify-num-reqs", "1,4", "--verify-ctx-mix", "1024,8192"],
               ["--tp", "2", "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3",
                "--max-running-requests", "8"]),
    "verify_only": (["--family", "sglang_dsa_decoder", "--target",
                     "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer", "--phases", "target_verify",
                     "--verify-cases", "1:1024,4:8192", "--widths", "4,16", "--q-per-req", "4"],
                    ["--tp", "2", "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3"]),
    "refused_decode_with_q": (["--family", "decoder_residual_1pool", "--target",
                               "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer", "--q-per-req", "4"], ["--tp", "2"]),
}
COMMON = ["--prefix", "model.layers.1", "--kind", "moe", "--index", "1", "--tp", "2", "--tp-groups", "0+1",
          "--contexts", "1024,8192"]


@pytest.mark.parametrize("name", sorted(EXISTING))
def test_existing_outputs_byte_identical_to_base(tmp_path, name):
    r = subprocess.run(["git", "-C", LAYER, "show", f"{BASE_REV}:./tools/scaffold.py"], capture_output=True,
                       timeout=60)
    if r.returncode != 0:
        pytest.skip(f"no git object {BASE_REV}")
    base = tmp_path / "scaffold_base.py"
    base.write_bytes(r.stdout)
    args, serve = EXISTING[name]
    if "--widths" not in args:
        args = args + ["--widths", "1,4"]
    got = []
    for src, sub in ((str(base), "base"), (TOOL, "new")):
        rc, out, task = _run(tmp_path, args + COMMON, serve, src=src, sub=sub)
        out = out.replace(str(task), "<task>")
        got.append((rc, out, _tree(task) if task.exists() else None))
    (rc0, out0, t0), (rc1, out1, t1) = got
    assert (rc0, out0) == (rc1, out1)
    if t0 is not None:
        t0 = {k: v.replace(str(tmp_path / "base").encode(), b"<task>") for k, v in t0.items()}
        t1 = {k: v.replace(str(tmp_path / "new").encode(), b"<task>") for k, v in t1.items()}
    assert t0 == t1
    assert name.startswith("refused") == (rc0 != 0), out0


def test_plain_decode_scaffold_needs_no_case_model(tmp_path):
    """A non-MT scaffold never imports mt_cases (as before): it works in a layer copy without it."""
    args, serve = EXISTING["plain_decode"]
    rc, out, task = _run(tmp_path, args + COMMON + ["--widths", "1,4"], serve, env={"MK_T_BLOCK_MT": "1"})
    assert rc == 0, out
    rc, out, _ = _run(tmp_path, ["--target", TARGET] + DRAFT, SERVE, sub="d", env={"MK_T_BLOCK_MT": "1"})
    assert rc != 0 and "mt_cases" in out                   # a drafter task does need it


# ------------------------------------------------------------------------------------------- kfix m2
# The control_body stub of a fresh layer_hooks.py is for a DRAFTER task only: every target scaffold -- including a vLLM
# target_verify task whose family declares custom tv_* controls (decoder_attn_indexer_2pool) -- is byte-identical to
# the scaffold.py of f908c1b5 (the base of MKDRAFT3, before the stub). Fails on fba35508 for vllm_verify (the stub).
KFIX_BASE_REV = "f908c1b5"
KFIX_VLLM_SERVE = ["--tensor-parallel-size", "2", "--trust-remote-code", "--max-num-seqs", "64",
                   "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}']
KFIX_TARGETS = {
    "decode": ("sglang", ["--family", "sglang_dsa_decoder", "--target",
                          "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer", "--widths", "1,4"], ["--tp", "2"]),
    "sglang_verify": ("sglang", EXISTING["verify"][0] + ["--widths", "1,4"],
                      EXISTING["verify"][1]),
    "vllm_verify": ("vllm", ["--family", "decoder_attn_indexer_2pool", "--target",
                             "vllm.models.deepseek_v32.amd.model:DeepseekV32DecoderLayer", "--phases",
                             "decode,target_verify", "--q-per-req", "4", "--verify-num-reqs", "1,4",
                             "--verify-ctx-mix", "1024,8192", "--widths", "1,4"], KFIX_VLLM_SERVE),
}


@pytest.mark.parametrize("name", sorted(KFIX_TARGETS))
def test_kfix_target_scaffold_byte_identical_to_f908c1b5(tmp_path, name):
    r = subprocess.run(["git", "-C", LAYER, "show", f"{KFIX_BASE_REV}:./tools/scaffold.py"], capture_output=True,
                       timeout=60)
    assert r.returncode == 0, f"no git object {KFIX_BASE_REV}"          # never skipped: this is the 0-diff proof
    base = tmp_path / "scaffold_base.py"
    base.write_bytes(r.stdout)
    fw, args, serve = KFIX_TARGETS[name]
    got = []
    for src, sub in ((str(base), "base"), (TOOL, "new")):
        rc, out, task = _run(tmp_path, args + COMMON, serve, src=src, sub=sub, fw=fw)
        assert rc == 0, out
        t = {k: v.replace(str(task).encode(), b"<task>") for k, v in _tree(task).items()}
        got.append((out.replace(str(task), "<task>"), t))
    assert got[0] == got[1]
    with open(os.path.join(LAYER, "task_template", "layer_hooks.py"), "rb") as fh:
        assert got[1][1]["layer_hooks.py"] == fh.read()                  # the template bytes, no control_body stub
