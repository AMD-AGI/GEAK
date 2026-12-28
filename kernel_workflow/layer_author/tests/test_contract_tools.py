"""layer-contract/tools (method, unpinned): every tool imports and answers --help on CPU; contract_tool delegates and
refuses the judge's verbs; the tools copy of contract_stage reads a Module A task."""
import json
import os
import subprocess
import sys

import pytest

import contract_fake as CFK

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(LA, "skills", "layer-contract", "tools")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
CLI = ("contract_tool", "contract_stage", "contract_draft", "contract_fit", "contract_identify", "stage_templates")
MODULES = CLI + ("ref_stage_lib", "contract_ref_emit", "contract_ref_emit_attn", "contract_ref_emit_gqa",
                 "contract_ref_emit_hc", "contract_ref_emit_moe", "backend_table", "contract_aliases", "model_source",
                 "frameworks", "contract_sgl_dsv4", "mt_cases", "aiter_tables", "aiter_env", "ut_contract", "fw_vllm", "knowledge_recheck",
                 "fw_sglang")


def _py(*args, cwd=None):
    return subprocess.run([sys.executable, "-B"] + list(args), cwd=cwd or TOOLS, env=ENV, capture_output=True,
                          text=True, timeout=300)


@pytest.mark.parametrize("mod", MODULES)
def test_tool_imports(mod):
    r = _py("-c", f"import sys; sys.path.insert(0, {TOOLS!r}); import {mod}")
    assert r.returncode == 0, r.stderr[-1500:]


@pytest.mark.parametrize("mod", MODULES)
def test_tool_paths_exist(mod):
    """Module-level paths into layer_author/ resolve: a tool moved one directory deeper by the reorg keeps a
    dirname count that lands in skills/ (backend_table: no table loaded; contract_tool: no cold_verify)."""
    code = (f"import sys, os, json; sys.path.insert(0, {TOOLS!r}); import {mod} as M; "
            f"print(json.dumps(sorted((k, v) for k, v in vars(M).items() if isinstance(v, str) and os.path.isabs(v) "
            f"and v.startswith({LA!r}) and not k.startswith('__'))))")
    r = _py("-c", code)
    assert r.returncode == 0, r.stderr[-1500:]
    missing = [(k, v) for k, v in json.loads(r.stdout) if not os.path.exists(v)]
    assert not missing, missing


@pytest.mark.parametrize("cli", CLI)
def test_tool_help(cli):
    r = _py(os.path.join(TOOLS, f"{cli}.py"), "--help")
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]


def test_contract_tool_refuses_judge_verbs():
    for verb in ("calibrate", "finish"):
        r = _py(os.path.join(TOOLS, "contract_tool.py"), verb, "--task", "x")
        assert r.returncode == 2 and "judge" in r.stdout


def test_contract_tool_inspect_reads_module_a_task(tmp_path):
    task = CFK.make_task(str(tmp_path))
    r = _py(os.path.join(TOOLS, "contract_tool.py"), "inspect", "--task", task)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert '"n_steps": 4' in r.stdout


def test_contract_tool_self_check_refs(tmp_path):
    task, c = CFK.make_task(str(tmp_path)), CFK.make_contract(str(tmp_path))
    r = _py(os.path.join(TOOLS, "contract_tool.py"), "check-refs", "--task", task, "--contract", c)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert json.load(open(os.path.join(c, "ref_check.json")))["ok"] is True


def test_tools_leave_no_pycache():
    assert not [d for d, _, _ in os.walk(TOOLS) if d.endswith("__pycache__")]


def test_backend_table_roots_are_the_layer_author_knowledge():
    # MKE2E (T13 on GPU): WF was skills/ (3 dirnames) -> every backend table 'missing', all template fills failed
    import importlib.util
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        "bt_root_check", os.path.join(here, "skills", "layer-contract", "tools", "backend_table.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert os.path.normpath(m.WF) == os.path.normpath(here)
    assert os.path.isdir(m.TABLES) and os.listdir(m.TABLES)
    assert os.path.isdir(m.TEMPLATES) and os.listdir(m.TEMPLATES)


def test_contract_tool_dry_reaches_cold_verify():
    """MKREV: contract_tool.py dry delegates to judge/cold_verify.py (the path was one directory short)."""
    r = _py(os.path.join(TOOLS, "contract_tool.py"), "dry", "--help")
    assert r.returncode == 0 and "--gpu-ids" in r.stdout, r.stdout[-800:] + r.stderr[-800:]


ONE_COPY = {"fw_vllm": "shared/hooks/fw_vllm.py", "ut_contract": "shared/hooks/ut_contract.py",
            "mt_cases": "shared/hooks/mt_cases.py", "fw_sglang": "sglang/hooks/fw_sglang.py"}


@pytest.mark.parametrize("mod", sorted(ONE_COPY))
def test_tool_runs_the_single_kut_copy(mod):
    """MKSLIM WP-A: these tools hold no body of their own; they execute the kernel-ut example copy in their own
    namespace (``__file__`` stays here, so siblings load from this dir). fw_sglang re-binds only cap_eager_flags."""
    kut = os.path.join(os.path.dirname(os.path.dirname(LA)), "e2e_workflow", "knowledge", "kernel_extraction_skills",
                       "kernel-ut", "layer", "examples", *ONE_COPY[mod].split("/"))
    code = (f"import sys, json, types; sys.path.insert(0, {TOOLS!r}); import frameworks, {mod} as M; "
            "fs = [v for v in vars(M).values() if isinstance(v, types.FunctionType) and v.__module__ == M.__name__]; "
            "print(json.dumps([M._KUT_SRC, M.__file__, sorted({f.__code__.co_filename for f in fs}), "
            "frameworks._UC.__file__]))")
    r = _py("-c", code)
    assert r.returncode == 0, r.stderr[-1500:]
    src, here, files, uc = json.loads(r.stdout)
    assert src == os.path.normpath(kut) and os.path.isfile(src)
    assert here == os.path.join(TOOLS, f"{mod}.py") and uc == os.path.join(TOOLS, "ut_contract.py")
    assert files == ([src, here] if mod == "fw_sglang" else [src]), files
    with open(os.path.join(TOOLS, f"{mod}.py")) as fh:
        assert fh.read().count("\ndef ") == (1 if mod == "fw_sglang" else 0)


def test_save_pre_contract_never_writes_a_frozen_task(tmp_path):
    """MKE2E T03 / T19: `contract_tool.py inspect --task $TASK` kept _pre_contract/ inside the frozen task, so
    `cold_verify verify ut-upstream` refused it (UT_CHANGED). A task with verdict/ut.json is never written."""
    import importlib.util
    import json as _json_
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills", "layer-contract", "tools")
    spec = importlib.util.spec_from_file_location("_t_cs_prec", os.path.join(here, "contract_stage.py"))
    cs = importlib.util.module_from_spec(spec)
    import sys as _sys_
    _sys_.path.insert(0, os.path.abspath(here))
    try:
        spec.loader.exec_module(cs)
    finally:
        _sys_.path.remove(os.path.abspath(here))
    task = tmp_path / "task"
    (task / "controls").mkdir(parents=True)
    (task / "meta.json").write_text(_json_.dumps({"numerics": {}}))
    (task / "controls" / "controls.json").write_text("{}")
    (task / "verdict").mkdir()
    (task / "verdict" / "ut.json").write_text(_json_.dumps({"ok": True}))
    assert cs._save_pre_contract(str(task)) is False
    assert not (task / "_pre_contract").exists()
    os.remove(task / "verdict" / "ut.json")                 # an OLD-layout task still gets its snapshot
    assert cs._save_pre_contract(str(task)) is True and (task / "_pre_contract" / "manifest.json").is_file()
