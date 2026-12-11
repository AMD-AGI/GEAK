"""Static / contract tests for the AsmEvo GEAK integration (no GPU, no agent).

They pin: the binary/asm-only gate in every entry point, the screening-vs-formal
split in the scripts and roles, the single shared kerncap at <GEAK>/perf_knowledge/expert_skills/kerncap,
GEAK gpu_lock reuse, and that avo-source keeps rejecting low-level targets.
"""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest


IMPL = Path(__file__).resolve().parents[1]
GEAK = IMPL.parents[4]
ASM_LAYER = IMPL / "asm_layer"
SCRIPTS = ASM_LAYER / "scripts"
WORKFLOW = (IMPL / "avo_workflow.js").read_text()
RUN_AVO = (IMPL / "run_avo.mjs").read_text()
DIRECTOR = (IMPL / "roles" / "director.md").read_text()
SOURCE_IMPL = GEAK / "perf_knowledge" / "expert_skills" / "avo" / "avo-source" / "avo-source-impl"


def test_workflow_metadata_is_first_statement_and_names_asmevo():
    first = next(line for line in WORKFLOW.splitlines() if line.strip())
    assert first.startswith("export const meta = {")
    assert "name: 'avo-asmevo'" in WORKFLOW


def test_language_mode_is_hard_wired_to_asm():
    assert "const ASM_MODE = true;" in WORKFLOW
    assert "const IR_MODE = false;" in WORKFLOW
    assert "const LANGUAGE_MODE = 'asm';" in WORKFLOW
    assert "const IR_FEEDBACK_REQUESTED = false;" in WORKFLOW
    assert re.search(r"ASMEVO_TARGETS = new Set\(\['binary', 'asm', 'amdgcn', 'gcn'\]\)", WORKFLOW)
    assert "use avo-source for source-level kernels" in WORKFLOW
    assert "const LANGUAGE_SKILL_PATH = `${ASM_WORKFLOW_DIR}/SKILL.md`;" in WORKFLOW
    assert (ASM_LAYER / "SKILL.md").is_file()
    assert (ASM_LAYER / "roles" / "asm_engineer_addendum.md").is_file()


def test_team_and_diverse_are_engine_defaults():
    assert "A.operator != null ? A.operator : 'team'" in WORKFLOW
    assert "A.start_policy != null ? A.start_policy : 'diverse'" in WORKFLOW


def test_geak_relative_defaults():
    assert "WORKFLOW_DIR.split('/').slice(0, -5).join('/')" in WORKFLOW
    assert "`${GEAK_ROOT}-runs/avo-asmevo`" in WORKFLOW
    assert "(WORKFLOW_DIR + '/asm_layer')" in WORKFLOW
    assert "(WORKFLOW_DIR + '/kernel_base')" in WORKFLOW
    assert "(GEAK_ROOT + '/perf_knowledge')" in WORKFLOW
    assert "path.resolve(path.dirname(CFG.scriptPath), '../../../../..')" in RUN_AVO
    assert "-runs/avo-asmevo" in RUN_AVO


def test_node_shim_gate_rejects_source_and_requires_a_capture(tmp_path):
    node = os.environ.get("GEAK_NODE_BIN") or shutil.which("node")
    if not node:
        pytest.skip("node not available")
    kernel = tmp_path / "k"
    kernel.mkdir()
    cap = tmp_path / "cap"
    cap.mkdir()
    (cap / "capture_complete").write_text("")
    base = {"scriptPath": str(IMPL / "avo_workflow.js"),
            "args": {"kernel_path": str(kernel), "workflow_dir": str(IMPL),
                     "exp_root": str(tmp_path / "exp"), "capture_dir": str(cap)}}

    def run(**args):
        cfg = json.loads(json.dumps(base))
        cfg["args"].update(args)
        path = tmp_path / "cfg.json"
        path.write_text(json.dumps(cfg))
        return subprocess.run([node, str(IMPL / "run_avo.mjs"), str(path), "--validate-only"],
                              capture_output=True, text=True, timeout=60)

    ok = run(target_language="binary")
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["engine"] == "avo-asmevo"
    for bad in ("triton", "hip", "ir", ""):
        r = run(target_language=bad)
        assert r.returncode == 2 and "binary|asm only" in r.stderr
    r = run(target_language="asm", capture_dir=str(tmp_path / "missing"))
    assert r.returncode == 2 and "no synthetic-input fallback" in r.stderr


def test_kerncap_is_the_single_shared_copy():
    ensure = GEAK / "perf_knowledge" / "expert_skills" / "kerncap" / "ensure_kerncap.sh"
    assert ensure.is_file()
    assert not list(IMPL.rglob("ensure_kerncap.sh"))
    assert not (ASM_LAYER / "tools").exists()
    env = (SCRIPTS / "_geak_env.sh").read_text()
    assert 'KERNCAP_DIR="$GEAK_ROOT/perf_knowledge/expert_skills/kerncap"' in env
    assert 'KERNCAP_VENV="${KERNCAP_VENV:-$KERNCAP_DIR/.venv}"' in env
    out = subprocess.run(
        ["bash", "-c", f'source "{SCRIPTS}/_geak_env.sh" && echo "$GEAK_ROOT|$KERNCAP_DIR|$GEAK_GPU_LOCK"'],
        capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "GEAK_ROOT"},
        check=True).stdout.strip().split("|")
    assert Path(out[0]) == GEAK
    assert Path(out[1]) == GEAK / "perf_knowledge" / "expert_skills" / "kerncap"
    assert Path(out[2]).resolve() == (IMPL / "kernel_base" / "scripts" / "gpu_lock.sh").resolve()


def test_kerncap_matches_the_binary_lane_branch_when_available():
    probe = subprocess.run(["git", "-C", str(GEAK), "rev-parse", "--verify", "-q",
                            "geak_ir_asm_binary^{commit}"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("geak_ir_asm_binary not available in this clone")
    diff = subprocess.run(["git", "-C", str(GEAK), "diff", "--quiet", "geak_ir_asm_binary",
                           "--", "perf_knowledge/expert_skills/kerncap"])
    assert diff.returncode == 0, "perf_knowledge/expert_skills/kerncap drifted from the binary lane"


def test_asm_scripts_resolve_kerncap_through_geak_env():
    for name in ("asm_preprocess.sh", "asm_verify.sh", "asm_build.sh", "asm_finalize.sh",
                 "asm_formal_retest.sh", "asm_screening_evaluate.sh", "asm_profile.sh"):
        text = (SCRIPTS / name).read_text()
        assert 'source "$SCRIPT_DIR/_geak_env.sh"' in text, name
        assert "asm-workflow" not in text and "workflows/scripts" not in text, name
        assert "../../.." not in text, name


def test_gpu_work_goes_through_geak_gpu_lock_and_the_shared_lock_dir():
    fwd = (IMPL / "kernel_base" / "scripts" / "gpu_lock.sh").read_text()
    assert "kernel_workflow/scripts" in fwd and "gpu_lock.sh" in fwd
    for name in ("asm_formal_retest.sh", "asm_screening_evaluate.sh"):
        text = (SCRIPTS / name).read_text()
        assert 'bash "$GEAK_GPU_LOCK" "$GPU_ID"' in text, name
        assert 'python3 "$BACKEND/gpu_lock.py"' in text, name
    sys.path.insert(0, str(ASM_LAYER / "backend"))
    try:
        env = dict(os.environ)
        env.pop("GEAK_ROOT", None)
        env.pop("AVO_GPU_LOCK_DIR", None)
        env.pop("GEAK_GPU_LOCK_DIR", None)
        out = subprocess.run(
            [sys.executable, "-c", "import gpu_lock; print(gpu_lock._REPO_ROOT); print(gpu_lock._LOCK_DIR)"],
            cwd=str(ASM_LAYER / "backend"), env=env, capture_output=True, text=True, check=True,
        ).stdout.split()
    finally:
        sys.path.pop(0)
    assert Path(out[0]) == GEAK
    assert Path(out[1]) == GEAK.parent / ".avo_gpu_locks"


def test_commandment_screening_and_formal_entry_points_are_separate():
    for key in ("CORRECTNESS", "BENCHMARK", "FULL_BENCHMARK"):
        line = next(l for l in DIRECTOR.splitlines() if l.startswith(f"{key}:"))
        assert "asm_layer" not in line  # uses $ASM_WORKFLOW_DIR, resolved at setup
        assert '"$ASM_WORKFLOW_DIR/scripts/asm_verify.sh"' in line
        assert "--formal" not in line
        assert "gpu_lock.sh" in line or '"$L"' in line
    assert "PROFILE: cd <workspace> && bash \"$ASM_WORKFLOW_DIR/scripts/asm_profile.sh\"" in DIRECTOR
    assert "EVIDENCE CONTRACT: BENCHMARK/FULL_BENCHMARK are screening only" in DIRECTOR
    # The Director never starts a formal session; the orchestrator does.
    assert "Do NOT run anything on a GPU: no `asm_formal_retest.sh`" in DIRECTOR
    assert not re.search(r"^bash \"\$ASM_WORKFLOW_DIR/scripts/asm_formal_retest.sh\"", DIRECTOR, re.M)
    control = (IMPL / "lib" / "formal_control.mjs").read_text()
    assert "'asm_formal_retest.sh'" in control
    assert "ir-workflow" not in DIRECTOR and "IR_WORKFLOW_DIR" not in DIRECTOR
    verify = (IMPL / "roles" / "avo_verify_asm.md").read_text()
    assert "GEAK_RESULT_SCREENING_ONLY=1" in verify and "screening_only=true" in verify


def _fake_work(tmp_path):
    cap = tmp_path / "capture"
    cap.mkdir()
    (cap / "capture_complete").write_text("")
    (cap / "kernel.hsaco").write_bytes(b"\x7fELF")
    work = tmp_path / "work"
    work.mkdir()
    (work / "ref.co").write_bytes(b"\x7fELF")
    (work / "meta.json").write_text(json.dumps({"capture": str(cap), "arch": "gfx942"}))
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    os.symlink(sys.executable, venv / "python3")
    env = {k: v for k, v in os.environ.items()
           if k not in ("GEAK_FORMAL_RETEST_ENTRY", "GEAK_FORMAL_RETEST_FORBIDDEN",
                        "GEAK_CAPTURE_DIR", "GEAK_ROOT")}
    env["KERNCAP_VENV"] = str(tmp_path / "venv")
    return work, env


def test_asm_verify_formal_only_through_formal_retest(tmp_path):
    work, env = _fake_work(tmp_path)
    r = subprocess.run(["bash", str(SCRIPTS / "asm_verify.sh"), str(work), "--formal"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 2 and "must use asm_formal_retest.sh" in r.stderr
    r = subprocess.run(["bash", str(SCRIPTS / "asm_verify.sh"), str(work), "--formal"],
                       capture_output=True, text=True, timeout=60,
                       env={**env, "GEAK_FORMAL_RETEST_ENTRY": "1",
                            "GEAK_FORMAL_RETEST_FORBIDDEN": "1"})
    assert r.returncode == 2 and "run by the orchestrator" in r.stderr
    r = subprocess.run(["bash", str(SCRIPTS / "asm_verify.sh"), str(work),
                        "--full-benchmark", "--benchmark-protocol", "paired-abba"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 2 and "use --formal" in r.stderr


def test_asm_verify_refuses_without_capture_and_other_backends(tmp_path):
    work, env = _fake_work(tmp_path)
    meta = json.loads((work / "meta.json").read_text())
    r = subprocess.run(["bash", str(SCRIPTS / "asm_verify.sh"), str(work), "--correctness"],
                       capture_output=True, text=True, timeout=60,
                       env={**env, "GEAK_PERF_BACKEND": "hip-module"})
    assert r.returncode == 2 and "only generated-persistent" in r.stderr
    meta["capture"] = str(tmp_path / "nowhere")
    (work / "meta.json").write_text(json.dumps(meta))
    r = subprocess.run(["bash", str(SCRIPTS / "asm_verify.sh"), str(work), "--correctness"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 2 and "synthetic verification is disabled" in r.stderr


def test_formal_retest_refuses_inside_agents(tmp_path):
    r = subprocess.run(["bash", str(SCRIPTS / "asm_formal_retest.sh"), "0", str(tmp_path)],
                       capture_output=True, text=True, timeout=60,
                       env={**os.environ, "GEAK_FORMAL_RETEST_FORBIDDEN": "1"})
    assert r.returncode == 64 and "run by the orchestrator" in r.stderr


def test_finalize_needs_an_accepted_formal_report(tmp_path):
    text = (SCRIPTS / "asm_finalize.sh").read_text()
    assert "diffverify" not in text
    assert "realcap_paired_result.json" in text
    assert 'status != "accepted"' in text


def test_preprocess_fails_closed_without_kerncap_or_capture(tmp_path):
    k0 = tmp_path / "k.co"
    k0.write_bytes(b"\x7fELF")
    env = {**os.environ, "KERNCAP_VENV": str(tmp_path / "no_venv")}
    env.pop("GEAK_CAPTURE_DIR", None)
    r = subprocess.run(["bash", str(SCRIPTS / "asm_preprocess.sh"), str(k0), str(tmp_path / "w")],
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode != 0
    assert r.stdout.strip().splitlines()[-1] == "GEAK_ASM_BASELINE_FROZEN=0"
    assert "KERNCAP_READY!=1" in r.stderr


def test_static_profile_needs_no_gpu(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    (work / "meta.json").write_text(json.dumps({"kernel": "kern", "arch": "gfx942"}))
    (work / "kernel.s").write_text(
        "\t.text\nkern:\n\ts_load_dwordx2 s[0:1], s[0:1], 0x0\n\ts_waitcnt lgkmcnt(0)\n"
        "\tv_add_u32 v0, v0, v1\n\ts_endpgm\n")
    r = subprocess.run(["bash", str(SCRIPTS / "asm_profile.sh"), str(work)],
                       capture_output=True, text=True, timeout=60,
                       env={**os.environ, "HIP_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stderr
    assert (work / "asm_static_profile.json").is_file()


def test_kernel_knowledge_reused_by_symlink_without_card_store():
    kb = IMPL / "kernel_base" / "knowledge"
    links = [p for p in kb.iterdir() if p.is_symlink()]
    assert links
    for link in links:
        target = link.resolve()
        assert target.is_file() and (GEAK / "kernel_workflow" / "knowledge") in target.parents
    assert not (kb / "learned").exists()


def test_not_registered_in_expert_skills_index_or_kernel_workflow():
    index = GEAK / "perf_knowledge" / "expert_skills" / "index.yaml"
    if index.is_file():
        assert "avo-asmevo" not in index.read_text()
    for path in (GEAK / "kernel_workflow").glob("*.js"):
        assert "avo-asmevo" not in path.read_text()


def test_avo_source_still_rejects_low_level_targets(tmp_path):
    runner = SOURCE_IMPL / "run_geak_avo.py"
    assert runner.is_file()
    kernel = tmp_path / "k"
    kernel.mkdir()
    for target in ("asm", "binary", "ir"):
        hp = tmp_path / f"{target}.json"
        hp.write_text(json.dumps({"kernel_path": str(kernel), "root_dir": str(tmp_path),
                                  "target_language": target, "exp_root": str(tmp_path / "o")}))
        r = subprocess.run([sys.executable, str(runner), str(hp), str(tmp_path / "o.json"),
                            "--dry-run"], capture_output=True, text=True, timeout=60)
        if target == "binary":
            # avo-source's gate predates `binary`; it must never route to AsmEvo.
            assert "avo-asmevo" not in r.stdout
            continue
        assert r.returncode == 2 and "source-level optimization only" in r.stderr


def test_every_agent_is_forbidden_to_start_formal_sessions():
    # The shim marks every agent; only runFormalRetest's own child flips it back.
    env_block = RUN_AVO[RUN_AVO.index("...agentHeadlessEnv(),"):]
    env_block = env_block[:env_block.index("...extraEnv,")]
    assert "GEAK_FORMAL_RETEST_FORBIDDEN: '1'" in env_block
    control = (IMPL / "lib" / "formal_control.mjs").read_text()
    assert "[FORMAL_RETEST_FORBIDDEN_VAR]: '0'" in control


def _formal_retest_with_reports(tmp_path, reports):
    """Run asm_formal_retest.sh with a fake asm_verify.sh emitting ``reports`` in turn."""
    layer = tmp_path / "asm_layer" / "scripts"
    layer.mkdir(parents=True)
    for name in ("asm_formal_retest.sh", "_geak_env.sh", "formal_session_guard.sh"):
        shutil.copy2(SCRIPTS / name, layer / name)
    seq = tmp_path / "reports.json"
    seq.write_text(json.dumps(reports))
    (layer / "asm_verify.sh").write_text(
        "#!/bin/bash\n"
        "python3 - \"$1\" <<'PY'\n"
        "import json, pathlib, sys\n"
        f"seq = json.loads(pathlib.Path({str(seq)!r}).read_text())\n"
        f"count = pathlib.Path({str(tmp_path / 'calls')!r})\n"
        "n = int(count.read_text()) if count.exists() else 0\n"
        "count.write_text(str(n + 1))\n"
        "report = dict(seq[min(n, len(seq) - 1)], session_id='s1')\n"
        "pathlib.Path(sys.argv[1], 'realcap_paired_result.json').write_text(json.dumps(report))\n"
        "PY\n")
    lock = tmp_path / "lock.sh"
    lock.write_text('#!/bin/bash\nwhile [ "$1" != "--" ]; do shift; done\nshift\nexec "$@"\n')
    geak = tmp_path / "geak"
    (geak / "perf_knowledge" / "expert_skills" / "kerncap").mkdir(parents=True)
    (geak / "perf_knowledge" / "expert_skills" / "kerncap" / "ensure_kerncap.sh").write_text("")
    work = tmp_path / "work"
    work.mkdir()
    env = {**os.environ, "GEAK_ROOT": str(geak), "GEAK_GPU_LOCK": str(lock),
           "GEAK_FORMAL_SESSION_ID": "s1", "GEAK_FORMAL_CONTAMINATION_RETRY_DELAY_S": "0"}
    env.pop("GEAK_FORMAL_RETEST_FORBIDDEN", None)
    r = subprocess.run(["bash", str(layer / "asm_formal_retest.sh"), "3", str(work), "s1"],
                       capture_output=True, text=True, env=env, timeout=60)
    calls = int((tmp_path / "calls").read_text())
    final = json.loads((work / "realcap_paired_result.json").read_text())
    return r, calls, final


def _unstable(cause, contaminated=0, positive=1.0):
    return {"status": "unstable", "statistics": {
        "unstable_cause": cause, "contaminated_observations": contaminated,
        "positive_block_fraction": positive}}


def test_formal_retest_retries_isolated_contamination(tmp_path):
    r, calls, final = _formal_retest_with_reports(
        tmp_path, [_unstable("contaminated_samples", 1), {"status": "accepted", "statistics": {}}])
    assert r.returncode == 0, r.stderr
    assert calls == 2 and final["status"] == "accepted"
    assert "delayed retry 1/2" in r.stderr


@pytest.mark.parametrize("report", [
    _unstable("contaminated_samples", 5),
    _unstable("contaminated_samples", 1, positive=0.8),
    _unstable("bimodal"),
])
def test_formal_retest_keeps_other_unstable_terminal(tmp_path, report):
    r, calls, final = _formal_retest_with_reports(tmp_path, [report])
    assert r.returncode == 0, r.stderr
    assert calls == 1 and final["status"] == "unstable"


def test_formal_retest_contamination_retries_are_bounded(tmp_path):
    r, calls, final = _formal_retest_with_reports(
        tmp_path, [_unstable("contaminated_samples", 2)])
    assert r.returncode == 0, r.stderr
    assert calls == 3 and final["status"] == "unstable"
