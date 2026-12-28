"""MKSLIM4-A: the framework control bodies of tools/plan_controls.py are version-labelled examples
(layer/examples/<fw>/control_bodies_<fw>.py), loaded by plan_controls.framework_controls.

* the tool's own source names no framework module inside a body (no ``from vllm`` / ``from sglang``);
* each example carries a WRITTEN FOR <fw> <version> (commit ...) header, imports no framework, defines the names;
* the bodies every plan path merges are byte for byte the ones of the tool before the move (git object of the base
  rev, as test_materialise_all; skipped without git history) -- the full render-all over the frozen tasks is
  scratch/mkslim4/eq/render_all.py (0 diffs);
* an unknown framework / an example without a required name / a kind with no body: refused, never an empty control;
* MK_CONTROLS_FW_DIR: an adapted copy wins over the shipped example.
"""
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
TOOL = os.path.join(LAYER, "tools", "plan_controls.py")
EX = os.path.join(LAYER, "examples")
BASE_REV = "d677b07b"          # feat/mk_skills_tune before MKSLIM4-A (bodies inline in the tool)
FWS = ("vllm", "sglang")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def P(monkeypatch):
    monkeypatch.delenv("MK_CONTROLS_FW_DIR", raising=False)
    m = _load("_t4_plan_controls", TOOL)
    m._FW_CACHE.clear()
    return m


def _strings(path):
    return [n.value for n in ast.walk(ast.parse(open(path).read()))
            if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def test_tool_bodies_name_no_framework_module():
    bad = [s.strip()[:80] for s in _strings(TOOL) if re.search(r"^\s*(from|import)\s+(vllm|sglang)\b", s, re.M)]
    assert not bad, bad
    src = open(TOOL).read()
    assert not re.search(r"^\s*(from|import)\s+(vllm|sglang)\b", src, re.M)


@pytest.mark.parametrize("fw", FWS)
def test_example_is_labelled_and_pure(fw, P):
    path = os.path.join(EX, fw, f"control_bodies_{fw}.py")
    head = " ".join(open(path).read(2500).split())
    assert "EXAMPLE, NOT A DEPENDENCY" in head
    assert re.search(r"WRITTEN FOR (vLLM|SGLang) \S+ \(commit [0-9a-f]{7,}", head), head[:300]
    tree = ast.parse(open(path).read())
    assert not [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))], "an example body is text only"
    fc = P.framework_controls(fw)
    assert set(fc) >= {"v_scale_suffixes", "control_bodies", "plan_bodies", "label"}
    assert fw in fc["label"] and path in fc["label"]
    for kind, body in {**fc["control_bodies"], **fc["plan_bodies"]}.items():   # each renders to valid Python
        compile(P.render_control("m.x:L", "c", kind, "b", "a.b", 1.5, bodies={kind: body}), kind, "exec")


def _git_show(rev, rel):
    try:
        r = subprocess.run(["git", "-C", LAYER, "show", f"{rev}:./{rel}"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.decode() if r.returncode == 0 else None


def test_bodies_byte_identical_to_the_tool_before_the_move(P, tmp_path):
    src = _git_show(BASE_REV, "tools/plan_controls.py")
    if src is None:
        pytest.skip(f"no git object {BASE_REV} (tarball / shallow clone)")
    f = tmp_path / "plan_controls_base.py"
    f.write_text(src)
    O = _load("_t4_plan_controls_base", str(f))
    v, s = P.framework_controls("vllm"), P.framework_controls("sglang")
    paths = {   # every body dict a plan path merges: base rev composition -> new composition
        "vllm": ({**O._CONTROL_BODIES, **O.FRAMEWORKS["vllm"]["control_bodies"], **O.VLLM_CONTROL_BODIES},
                 {**P._CONTROL_BODIES, **v["control_bodies"], **v["plan_bodies"]}),
        "vllm fw only": ({**O._CONTROL_BODIES, **O.FRAMEWORKS["vllm"]["control_bodies"]},
                         {**P._CONTROL_BODIES, **v["control_bodies"]}),
        "sglang": ({**O._CONTROL_BODIES, **O.FRAMEWORKS["sglang"]["control_bodies"], **O.SGL_EXTRA_CONTROL_BODIES},
                   {**P._CONTROL_BODIES, **s["control_bodies"], **s["plan_bodies"]}),
    }
    for name, (ob, nb) in paths.items():
        assert sorted(ob) == sorted(nb), name
        for kind in ob:
            a = O.render_control("m.x:L", "c", kind, "bug", "self_attn.attn", 1.5, bodies=ob)
            b = P.render_control("m.x:L", "c", kind, "bug", "self_attn.attn", 1.5, bodies=nb)
            assert a == b, (name, kind)
    for fw in FWS:
        assert tuple(O.FRAMEWORKS[fw]["v_scale_suffixes"]) == P.framework_controls(fw)["v_scale_suffixes"]
    assert tuple(O.CACHE_DTYPES_FP8) == tuple(P.framework_fact("vllm", "CACHE_DTYPES_FP8"))
    assert O.LATENT_EVIDENCE == P.framework_fact("vllm", "LATENT_EVIDENCE")


def _task(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    meta = {"tp": 2, "framework": {"name": "trtllm"}, "candidate_bind": {"target": "m.x:L"}}
    (task / "meta.json").write_text(json.dumps(meta))
    loaded = {"params": {"input_layernorm.weight": [[8], "bfloat16"]}}
    return task, meta, loaded


def test_unknown_framework_is_refused_naming_the_skill(P, tmp_path):
    task, meta, loaded = _task(tmp_path)
    with pytest.raises(SystemExit) as e:
        P.generate(str(task), framework="trtllm", target="m.x:L", tp=2, graph=False, kv_cache_dtype="auto",
                   loaded=loaded, meta=meta)
    msg = str(e.value)
    assert "no control-bodies example for framework 'trtllm'" in msg
    assert "references/layer-framework.md" in msg and "MK_CONTROLS_FW_DIR" in msg
    assert not (task / "controls").exists()       # nothing written, never an empty control
    with pytest.raises(SystemExit):
        P.framework_controls("")


def test_example_missing_a_name_is_refused(P, tmp_path, monkeypatch):
    d = tmp_path / "fw"
    d.mkdir()
    (d / "control_bodies_vllm.py").write_text('WRITTEN_FOR = {"vllm": "x"}\nV_SCALE_SUFFIXES = ("._v_scale",)\n'
                                              'CONTROL_BODIES = {}\n')
    monkeypatch.setenv("MK_CONTROLS_FW_DIR", str(d))
    with pytest.raises(SystemExit) as e:
        P.framework_controls("vllm")
    assert "lacks ['PLAN_BODIES']" in str(e.value) and "references/layer-framework.md" in str(e.value)


def test_kind_without_body_is_refused(P):
    with pytest.raises(SystemExit) as e:
        P.render_control("m.x:L", "skip_all_reduce", "skip_all_reduce", "b")     # no framework bodies given
    assert "no body for kind 'skip_all_reduce'" in str(e.value)
    for kind in ("scale", "zero", "drop_sink", "roll_rows", "flag_off"):         # the neutral half stays
        assert "_get(layer, " in P.render_control("m.x:L", "c", kind, "b", "a.b")


def test_override_dir_wins(P, tmp_path, monkeypatch):
    shipped = open(os.path.join(EX, "sglang", "control_bodies_sglang.py")).read()
    d = tmp_path / "fw"
    d.mkdir()
    (d / "control_bodies_sglang_v9.py").write_text(shipped.replace("get_moe_tp_group", "get_moe_ep_group"))
    monkeypatch.setenv("MK_CONTROLS_FW_DIR", str(d))
    fc = P.framework_controls("sglang")
    assert str(d) in fc["label"]
    assert "get_moe_ep_group" in fc["control_bodies"]["skip_all_reduce"]
    (d / "control_bodies_sglang_v10.py").write_text(shipped)     # two candidates: ambiguous label, refused
    P._FW_CACHE.clear()
    with pytest.raises(SystemExit):
        P.framework_controls("sglang")
