"""Import rules of 00_OVERVIEW §1 for LA/judge (AST scan): never the UT judge, never method tools, never the v4.3.0
e2e scripts; the UT judge is reached by subprocess only."""
import ast
import os

from conftest import JUDGE

UT_JUDGE = {"ut_gates", "mkut", "controls", "controls_rt", "family", "synth_ref", "harness_lib", "leg_runner",
            "overlay_setup", "mt_cases", "integrity", "rank_exec", "compare"}
TOOLS = {"contract_draft", "contract_fit", "contract_identify", "contract_tool", "ref_stage_lib", "stage_templates",
         "prepare_direct", "optimize_task", "pack_handback", "final_report", "isa_resources", "reference_filter",
         "contract_ref_emit", "contract_ref_emit_attn", "contract_ref_emit_gqa", "contract_ref_emit_hc",
         "contract_ref_emit_moe"}
OLD_ONLY = {"fuse_gate", "stage_gate", "stage_probe", "stage_scaffold", "contract_stage", "handback", "layer_compare",
            "mp_harness", "verify_freeze", "freeze_layer", "cases_vllm", "contract_opt_in", "t0fix_profile"}


def _imports(path):
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0], node.lineno


def test_judge_import_rules():
    bad = []
    for n in sorted(os.listdir(JUDGE)):
        if not n.endswith(".py"):
            continue
        for mod, line in _imports(os.path.join(JUDGE, n)):
            if mod in UT_JUDGE | TOOLS | OLD_ONLY:
                bad.append(f"{n}:{line} imports {mod}")
    assert not bad, bad


def test_no_sys_path_into_kut_or_tools():
    bad = []
    for n in sorted(os.listdir(JUDGE)):
        if not n.endswith(".py"):
            continue
        src = open(os.path.join(JUDGE, n)).read()
        for line in src.splitlines():
            if "sys.path" in line and ("KUT" in line or "skills" in line or "e2e_workflow" in line):
                bad.append(f"{n}: {line.strip()}")
    assert not bad, bad
