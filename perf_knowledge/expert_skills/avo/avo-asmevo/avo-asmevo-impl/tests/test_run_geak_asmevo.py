"""Unit tests for the AsmEvo (avo-asmevo) GEAK handoff: language gate, capture
contract, kerncap readiness, path rules, and the normalized result."""

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


RUNNER_PATH = Path(__file__).resolve().parents[1] / "run_geak_asmevo.py"
SPEC = importlib.util.spec_from_file_location("run_geak_asmevo", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER)

K0 = b"\x7fELF" + b"\x02\x01\x01" + b"fake-gfx942-code-object" * 4


@pytest.fixture(autouse=True)
def kerncap_is_ready(monkeypatch):
    calls = []

    def fake(install=False):
        calls.append(install)
        return True, "ok"

    monkeypatch.setattr(RUNNER, "kerncap_ready", fake)
    return calls


def make_task(tmp_path, *, k0=K0, capture_bytes=None, with_capture=True, extra=()):
    task = tmp_path / "task"
    task.mkdir()
    (task / "kern.co").write_bytes(k0)
    (task / "kern.kernels.txt").write_text("kern_symbol\n")
    if with_capture:
        cap = task / "capture"
        (cap / "memory").mkdir(parents=True)
        for name in ("capture_complete", "dispatch.json", "kernarg.bin",
                     "memory_regions.json"):
            (cap / name).write_text("{}\n")
        (cap / "kernel.hsaco").write_bytes(capture_bytes if capture_bytes is not None else k0)
    for name in extra:
        (task / name).write_bytes(k0)
    return task


def handoff(tmp_path, task, **kw):
    base = {
        "kernel_path": str(task),
        "root_dir": str(tmp_path),
        "exp_root": str(tmp_path / "runs"),
        "target_language": "binary",
        "budget_s": 3600,
        "gpu_ids": "0",
    }
    base.update(kw)
    return base


def test_binary_task_maps_to_asm_layer_and_shared_kerncap(tmp_path, kerncap_is_ready):
    task = make_task(tmp_path)
    config = RUNNER.make_config(handoff(tmp_path, task, gpu_ids=[0, 1]))
    args = config["args"]
    assert args["target_language"] == "binary"
    assert args["asm_object"] == str(task / "kern.co")
    assert args["capture_dir"] == str((task / "capture").resolve())
    assert Path(args["asm_workflow_dir"]) == RUNNER.AVO_DIR / "asm_layer"
    assert Path(args["kernel_workflow_dir"]) == RUNNER.AVO_DIR / "kernel_base"
    assert Path(args["kernel_knowledge_dir"]) == RUNNER.ROOT / "perf_knowledge"
    assert Path(args["geak_root"]) == RUNNER.ROOT
    assert args["ir_mode"] == "false" and args["ir_feedback"] == "false"
    # Team / diverse multi-start are the defaults, as in avo-source.
    assert args["operator"] == "team"
    assert args["start_policy"] == "diverse"
    assert args["gpu_ids"] == "0,1"
    assert args["operator_directions"] == 2 and args["start_k"] == 2
    assert args["apply_to_original"] == "false"
    assert config["scriptPath"] == str(RUNNER.AVO_DIR / "avo_workflow.js")
    # make_config defaults to a check-only kerncap probe; main() allows install.
    assert kerncap_is_ready == [False]
    # The one kerncap lives at <GEAK>/perf_knowledge/expert_skills/kerncap, never under asm_layer.
    assert RUNNER.ENSURE_KERNCAP == RUNNER.ROOT / "perf_knowledge" / "expert_skills" / "kerncap" / "ensure_kerncap.sh"
    assert RUNNER.ENSURE_KERNCAP.is_file()
    assert not list((RUNNER.AVO_DIR / "asm_layer").rglob("ensure_kerncap.sh"))


def test_default_exp_root_sits_next_to_the_checkout(tmp_path):
    task = make_task(tmp_path)
    h = handoff(tmp_path, task)
    h.pop("exp_root")
    args = RUNNER.make_config(h)["args"]
    assert Path(args["exp_root"]) == RUNNER.ROOT.parent / f"{RUNNER.ROOT.name}-runs" / "avo-asmevo"


@pytest.mark.parametrize("target", ["asm", "amdgcn", "gcn", "ASM"])
def test_asm_target_takes_a_kernel_s(tmp_path, target):
    task = make_task(tmp_path)
    (task / "kern.co").unlink()
    (task / "kernel.s").write_text("\t.amdgcn_target \"amdgcn-amd-amdhsa--gfx942\"\n")
    args = RUNNER.make_config(handoff(tmp_path, task, target_language=target))["args"]
    assert args["target_language"] == "asm"
    assert args["asm_object"] == str(task / "kernel.s")


@pytest.mark.parametrize("target,needle", [
    ("triton", "source-level; use avo-source"),
    ("hip", "source-level; use avo-source"),
    ("flydsl", "source-level; use avo-source"),
    ("ir", "has no IR mode"),
    ("llvm-ir", "has no IR mode"),
    ("ttgir", "has no IR mode"),
    ("", "target_language is required"),
    ("cobol", "binary|asm only"),
])
def test_language_gate_rejects_everything_but_binary_and_asm(tmp_path, target, needle):
    task = make_task(tmp_path)
    with pytest.raises(RUNNER.HandoffError, match=needle.replace("|", r"\|")):
        RUNNER.make_config(handoff(tmp_path, task, target_language=target))


def test_missing_target_language_is_rejected(tmp_path):
    task = make_task(tmp_path)
    h = handoff(tmp_path, task)
    h.pop("target_language")
    with pytest.raises(RUNNER.HandoffError, match="target_language is required"):
        RUNNER.make_config(h)


@pytest.mark.parametrize("flag", ["ir_mode", "ir_feedback"])
def test_ir_flags_cannot_sneak_in_through_nested_args(tmp_path, flag):
    task = make_task(tmp_path)
    with pytest.raises(RUNNER.HandoffError, match="no IR mode"):
        RUNNER.make_config(handoff(tmp_path, task, args={flag: "true"}))


def test_missing_capture_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("GEAK_CAPTURE_DIR", raising=False)
    task = make_task(tmp_path, with_capture=False)
    with pytest.raises(RUNNER.HandoffError, match="no kerncap capture"):
        RUNNER.make_config(handoff(tmp_path, task))


def test_incomplete_capture_names_the_missing_files(tmp_path):
    task = make_task(tmp_path)
    (task / "capture" / "capture_complete").unlink()
    (task / "capture" / "kernarg.bin").unlink()
    with pytest.raises(RUNNER.HandoffError, match="capture_complete, kernarg.bin"):
        RUNNER.make_config(handoff(tmp_path, task))


def test_capture_of_another_binary_is_rejected(tmp_path):
    task = make_task(tmp_path, capture_bytes=K0 + b"different")
    with pytest.raises(RUNNER.HandoffError, match="not byte-identical"):
        RUNNER.make_config(handoff(tmp_path, task))


def test_explicit_capture_dir_and_env_fallback(tmp_path, monkeypatch):
    task = make_task(tmp_path)
    moved = tmp_path / "elsewhere"
    (task / "capture").rename(moved)
    with pytest.raises(RUNNER.HandoffError):
        RUNNER.make_config(handoff(tmp_path, task))
    args = RUNNER.make_config(handoff(tmp_path, task, capture_dir=str(moved)))["args"]
    assert args["capture_dir"] == str(moved.resolve())
    monkeypatch.setenv("GEAK_CAPTURE_DIR", str(moved))
    assert RUNNER.make_config(handoff(tmp_path, task))["args"]["capture_dir"] == str(moved.resolve())
    with pytest.raises(RUNNER.HandoffError, match="absolute"):
        RUNNER.make_config(handoff(tmp_path, task, capture_dir="relative/capture"))


def test_ambiguous_or_missing_code_object(tmp_path):
    task = make_task(tmp_path, extra=("other.hsaco",))
    with pytest.raises(RUNNER.HandoffError, match="set asm_object"):
        RUNNER.make_config(handoff(tmp_path, task))
    args = RUNNER.make_config(handoff(tmp_path, task, asm_object="kern.co"))["args"]
    assert args["asm_object"] == str(task / "kern.co")
    (task / "kern.co").unlink()
    (task / "other.hsaco").unlink()
    with pytest.raises(RUNNER.HandoffError, match="no .co/.hsaco"):
        RUNNER.make_config(handoff(tmp_path, task))


def test_non_elf_binary_is_rejected(tmp_path):
    task = make_task(tmp_path, k0=b"not an elf", capture_bytes=b"not an elf")
    with pytest.raises(RUNNER.HandoffError, match="not an ELF"):
        RUNNER.make_config(handoff(tmp_path, task))


def test_kerncap_not_ready_blocks_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(RUNNER, "kerncap_ready",
                        lambda install=False: (False, "no venv at /x"))
    task = make_task(tmp_path)
    with pytest.raises(RUNNER.HandoffError, match="kerncap is not READY.*no venv"):
        RUNNER.make_config(handoff(tmp_path, task))


def test_kerncap_probe_reads_the_ready_line(monkeypatch):
    seen = []

    def run(argv, **_kw):
        seen.append(argv)
        out = "ensure_kerncap: ok\nKERNCAP_PYTHON=/v/bin/python3\nKERNCAP_READY=1\n"
        return subprocess.CompletedProcess(argv, 0, out, "")

    # The autouse fixture replaced RUNNER.kerncap_ready; load a fresh module copy.
    spec = importlib.util.spec_from_file_location("rga_real", RUNNER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.subprocess, "run", run)
    assert mod.kerncap_ready() == (True, "")
    assert seen[-1][-1] == "--check-only"
    assert mod.kerncap_ready(install=True)[0] is True
    assert seen[-1][-1].endswith("ensure_kerncap.sh")

    def not_ready(argv, **_kw):
        return subprocess.CompletedProcess(argv, 1, "KERNCAP_READY=0\n", "ensure_kerncap: stale\n")

    monkeypatch.setattr(mod.subprocess, "run", not_ready)
    assert mod.kerncap_ready() == (False, "ensure_kerncap: stale")


def test_task_paths_inside_the_geak_checkout_are_rejected(tmp_path):
    inside = RUNNER.ROOT / "perf_knowledge" / "expert_skills" / "kerncap" / "tests" / "unit" / "fixtures" / "hsaco"
    assert inside.is_dir()
    with pytest.raises(RUNNER.HandoffError, match="inside the GEAK checkout"):
        RUNNER.make_config(handoff(tmp_path, inside))
    task = make_task(tmp_path)
    with pytest.raises(RUNNER.HandoffError, match="exp_root .* inside the GEAK checkout"):
        RUNNER.make_config(handoff(tmp_path, task, exp_root=str(RUNNER.ROOT / "runs")))


def test_relative_kernel_path_is_rejected(tmp_path):
    with pytest.raises(RUNNER.HandoffError, match="existing absolute directory"):
        RUNNER.make_config(handoff(tmp_path, Path("task")))


def test_root_dir_required_when_default_would_be_filesystem_root(tmp_path):
    task = make_task(tmp_path)
    h = handoff(tmp_path, task)
    h.pop("root_dir")
    if str(RUNNER.ROOT).split("/")[1] == str(tmp_path).split("/")[1]:
        pytest.skip("checkout and tmp share a top-level directory")
    with pytest.raises(RUNNER.HandoffError, match="root_dir is required"):
        RUNNER.make_config(h)


def test_dry_run_cli_prints_config_and_never_launches(tmp_path, monkeypatch, capsys):
    task = make_task(tmp_path)
    hp = tmp_path / "handoff.json"
    hp.write_text(json.dumps(handoff(tmp_path, task)))
    monkeypatch.setattr(RUNNER.subprocess, "run",
                        lambda *a, **k: pytest.fail("dry-run must not start anything"))
    assert RUNNER.main([str(hp), str(tmp_path / "out.json"), "--dry-run"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["args"]["target_language"] == "binary"


def test_cli_rejection_writes_an_error_result(tmp_path):
    task = make_task(tmp_path)
    hp = tmp_path / "handoff.json"
    hp.write_text(json.dumps(handoff(tmp_path, task, target_language="triton")))
    out = tmp_path / "out.json"
    assert RUNNER.main([str(hp), str(out), "--dry-run"]) == 2
    payload = json.loads(out.read_text())
    assert payload["status"] == "error" and payload["engine"] == "avo-asmevo"
    assert "avo-source" in payload["error"]


def _raw(tmp_path, **fields):
    shim = tmp_path / "runs" / "_shim_logs"
    shim.mkdir(parents=True, exist_ok=True)
    (shim / "result.json").write_text(json.dumps({"_shim_run_id": "r1", **fields}))


@pytest.mark.parametrize("validation,status", [
    ("accepted", "ok"), ("no_significant_gain", "no_gain"), ("no_gain", "no_gain"),
    ("reproduction_mismatch", "reproduction_mismatch"),
    ("correctness_failed", "error"), ("infrastructure_unhealthy", "error"),
])
def test_result_normalization(tmp_path, validation, status):
    task = make_task(tmp_path)
    config = RUNNER.make_config(handoff(tmp_path, task))
    config["run_id"] = "r1"
    _raw(tmp_path, validation_status=validation, final_geomean=1.01,
         eval_dir="/e", best_version="avo-v2", num_commits=2,
         output_artifacts=["/e/final_artifacts/optimized.co"])
    result = RUNNER.result_for(config, 0)
    assert result["status"] == status
    assert result["engine"] == "avo-asmevo"
    assert result["validation_status"] == validation
    assert result["best_version"] == "avo-v2"
    assert result["director_validation_path"] == "/e/director_validation.json"
    assert result["target_language"] == "binary"


def test_stale_or_failed_shim_result_is_not_forwarded(tmp_path):
    task = make_task(tmp_path)
    config = RUNNER.make_config(handoff(tmp_path, task))
    config["run_id"] = "r2"
    _raw(tmp_path, validation_status="accepted")
    assert RUNNER.result_for(config, 0)["status"] == "error"
    config["run_id"] = "r1"
    assert RUNNER.result_for(config, 1)["status"] == "error"
