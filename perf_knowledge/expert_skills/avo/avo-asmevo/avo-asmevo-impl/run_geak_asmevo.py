#!/usr/bin/env python3
"""GEAK entry point for AsmEvo (avo-asmevo): binary/asm-level AVO.

Mirrors avo-source's run_geak_avo.py with the language gate inverted: only
``target_language`` ``binary`` (a K0 ``.co``/``.hsaco``) or ``asm`` (a ``kernel.s``)
is accepted, and a complete kerncap capture is mandatory. Everything is checked
before any agent or GPU is used; ``--dry-run`` stops after the checks.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid


AVO_DIR = Path(__file__).resolve().parent
# <GEAK>/perf_knowledge/expert_skills/avo/avo-asmevo/avo-asmevo-impl -> <GEAK>
ROOT = AVO_DIR.parents[4] if len(AVO_DIR.parents) > 4 else AVO_DIR
KERNEL_BASE = AVO_DIR / "kernel_base"
ASM_LAYER = AVO_DIR / "asm_layer"
KERNCAP_DIR = ROOT / "perf_knowledge" / "expert_skills" / "kerncap"
ENSURE_KERNCAP = KERNCAP_DIR / "ensure_kerncap.sh"
# Read from <GEAK>/kernel_workflow/knowledge through one relative symlink each.
LINKED_KNOWLEDGE = (
    "amd_rdna3.md", "amd_rdna4.md", "amd_ryzen.md", "geomean_levers.md",
    "hip_optimization.md", "optimization_strategies.md", "profiling_guide.md",
    "self_monitoring.md", "triton_optimization.md", "wrapper_optimization.md",
)
ASM_LAYER_REQUIRED = (
    "SKILL.md",
    "scripts/_geak_env.sh", "scripts/asm_preprocess.sh", "scripts/asm_verify.sh",
    "scripts/asm_build.sh", "scripts/asm_profile.sh", "scripts/asm_formal_retest.sh",
    "scripts/asm_screening_evaluate.sh", "scripts/asm_finalize.sh",
    "scripts/formal_session_guard.sh",
    "backend/geak_asm_harness.py", "backend/geak_asm_preprocess.py",
    "backend/gpu_lock.py", "backend/resource_model.py",
    "roles/asm_engineer_addendum.md",
)
CAPTURE_REQUIRED = (
    "capture_complete", "dispatch.json", "kernarg.bin", "kernel.hsaco",
    "memory_regions.json", "memory",
)
RUNS_ROOT = ROOT.parent / f"{ROOT.name}-runs"
ENGINE = "avo-asmevo"
ACCEPTED_TARGETS = {"binary", "asm"}
# Aliases the PerfSkills engine understood; normalized to `asm`.
ASM_ALIASES = {"amdgcn", "gcn"}
SOURCE_TARGETS = {
    "triton", "hip", "cpp", "c++", "ck", "flydsl", "tilelang", "python", "cuda",
    "source",
}
IR_TARGETS = {"ir", "llvm-ir", "llvm_ir", "ll", "ttgir"}
OBJECT_SUFFIXES = (".co", ".hsaco")


class HandoffError(ValueError):
    """A handoff that AsmEvo refuses before any agent or GPU is used."""


def load(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def node_binary() -> str:
    for candidate in (
        os.environ.get("GEAK_NODE_BIN"),
        shutil.which("node"),
    ):
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            major = int(subprocess.check_output(
                [candidate, "-p", "process.versions.node.split('.')[0]"],
                text=True,
                timeout=5,
            ).strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        if major >= 18:
            return candidate
    raise RuntimeError("Node.js >=18 not found; set GEAK_NODE_BIN")


def check_geak_layout() -> None:
    """AsmEvo reads these from the GEAK checkout it lives in; fail before any agent starts."""
    required = [
        ROOT / "perf_knowledge",
        ROOT / "kernel_workflow" / "scripts" / "gpu_lock.sh",
        KERNEL_BASE / "scripts" / "gpu_lock.sh",
        KERNEL_BASE / "roles" / "benchmark_engineer.md",
        KERNEL_BASE / "roles" / "profile_engineer.md",
        KERNEL_BASE / "roles" / "tech_lead.md",
        KERNEL_BASE / "knowledge" / "amd_instinct.md",
        *(KERNEL_BASE / "knowledge" / name for name in LINKED_KNOWLEDGE),
        *(ASM_LAYER / rel for rel in ASM_LAYER_REQUIRED),
        ENSURE_KERNCAP,
    ]
    missing = [str(path) for path in required if not path.exists()]
    not_links = [
        name for name in LINKED_KNOWLEDGE
        if (KERNEL_BASE / "knowledge" / name).exists()
        and not (KERNEL_BASE / "knowledge" / name).is_symlink()
    ]
    if not_links:
        raise HandoffError(
            "this checkout did not keep symbolic links (kernel_base/knowledge/"
            + ", ".join(not_links) + "); clone GEAK with symlink support"
        )
    if missing:
        raise HandoffError(
            "AsmEvo must run from inside a complete GEAK checkout; missing: "
            + ", ".join(missing)
        )
    vendored = [p for p in ASM_LAYER.rglob("ensure_kerncap.sh")]
    if vendored:
        raise HandoffError(
            "kerncap must live only at <GEAK>/perf_knowledge/expert_skills/kerncap (shared with the binary "
            f"lane); found a second copy under asm_layer: {vendored[0]}"
        )


def kerncap_ready(install: bool = False) -> tuple[bool, str]:
    """Run <GEAK>/perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh; READY only on KERNCAP_READY=1."""
    argv = ["bash", str(ENSURE_KERNCAP)]
    if not install:
        argv.append("--check-only")
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=1800, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"ensure_kerncap.sh could not run: {exc}"
    lines = proc.stdout.strip().splitlines()
    ready = proc.returncode == 0 and bool(lines) and lines[-1].strip() == "KERNCAP_READY=1"
    detail = (proc.stderr.strip().splitlines() or [""])[-1]
    return ready, detail


def _inside(path: Path, root: Path) -> bool:
    path, root = path.resolve(), root.resolve()
    return path == root or root in path.parents


def resolve_target(handoff: dict, nested: dict) -> str:
    raw = handoff.get("target_language", nested.get("target_language"))
    target = str(raw or "").strip().lower()
    if not target:
        raise HandoffError(
            "target_language is required: AsmEvo accepts 'binary' (a .co/.hsaco code "
            "object) or 'asm' (a kernel.s)")
    if target in ASM_ALIASES:
        return "asm"
    if target in ACCEPTED_TARGETS:
        return target
    if target in IR_TARGETS:
        raise HandoffError(
            f"target_language={target!r} is IR; AsmEvo optimizes binary/asm only and "
            "has no IR mode")
    if target in SOURCE_TARGETS:
        raise HandoffError(
            f"target_language={target!r} is source-level; use avo-source "
            "(perf_knowledge/expert_skills/avo/avo-source) instead")
    raise HandoffError(
        f"unsupported target_language={target!r}; AsmEvo accepts binary|asm only")


def resolve_capture(handoff: dict, nested: dict, kernel: Path) -> Path:
    raw = (handoff.get("capture_dir") or nested.get("capture_dir")
           or os.environ.get("GEAK_CAPTURE_DIR") or "")
    if raw:
        capture = Path(str(raw)).expanduser()
        if not capture.is_absolute():
            raise HandoffError("capture_dir must be an absolute path")
    else:
        capture = kernel / "capture"
    if not capture.is_dir():
        raise HandoffError(
            f"no kerncap capture at {capture}: AsmEvo needs one real captured dispatch "
            "(kerncap extract) as its correctness oracle and has no synthetic-input "
            "fallback; set capture_dir or place it at <kernel_path>/capture")
    capture = capture.resolve()
    missing = [name for name in CAPTURE_REQUIRED if not (capture / name).exists()]
    if missing:
        raise HandoffError(
            f"kerncap capture {capture} is incomplete; missing: {', '.join(missing)}")
    if _inside(capture, ROOT):
        raise HandoffError(
            f"capture_dir {capture} is inside the GEAK checkout {ROOT}; keep task "
            "inputs outside the checkout")
    return capture


def resolve_object(handoff: dict, nested: dict, kernel: Path, target: str,
                   capture: Path) -> Path:
    """K0 (binary) or kernel.s (asm). Explicit `asm_object` wins over discovery."""
    raw = handoff.get("asm_object") or nested.get("asm_object") or ""
    if raw:
        obj = Path(str(raw)).expanduser()
        if not obj.is_absolute():
            obj = kernel / obj
        if not obj.is_file():
            raise HandoffError(f"asm_object {obj} does not exist")
    elif target == "binary":
        found = sorted(
            p for p in kernel.iterdir()
            if p.is_file() and p.suffix in OBJECT_SUFFIXES)
        if not found:
            raise HandoffError(
                f"target_language=binary but {kernel} holds no .co/.hsaco code object")
        if len(found) > 1:
            raise HandoffError(
                f"{kernel} holds {len(found)} code objects "
                f"({', '.join(p.name for p in found)}); set asm_object")
        obj = found[0]
    else:
        obj = kernel / "kernel.s"
        if not obj.is_file():
            found = sorted(p for p in kernel.iterdir() if p.is_file() and p.suffix == ".s")
            if len(found) != 1:
                raise HandoffError(
                    f"target_language=asm needs exactly one .s in {kernel} "
                    "(or asm_object)")
            obj = found[0]
    obj = obj.resolve()
    with obj.open("rb") as fh:
        is_elf = fh.read(4) == b"\x7fELF"
    if target == "binary":
        if not is_elf:
            raise HandoffError(f"{obj} is not an ELF code object (target_language=binary)")
        if obj.read_bytes() != (capture / "kernel.hsaco").read_bytes():
            raise HandoffError(
                f"K0 {obj} is not byte-identical to {capture / 'kernel.hsaco'}; the "
                "capture belongs to another binary")
    elif is_elf:
        raise HandoffError(f"{obj} is an ELF object; use target_language=binary for it")
    return obj


def default_root_dir(*paths: Path) -> str:
    """Agents' working directory when the handoff does not name one."""
    common = os.path.commonpath([str(ROOT), *(str(p.resolve()) for p in paths)])
    if common == os.path.sep:
        raise HandoffError(
            f"root_dir is required: {ROOT} and the task paths share no parent "
            "directory below /, so the default would be the whole filesystem; set "
            "root_dir in the handoff to the directory the agents should work in"
        )
    return common


def make_config(handoff: dict, *, install_kerncap: bool = False) -> dict:
    nested_args = handoff.get("args") or {}
    if not isinstance(nested_args, dict):
        raise HandoffError("args must be a JSON object when provided")
    target = resolve_target(handoff, nested_args)
    low_level_flag = [
        key for key in ("ir_mode", "ir_feedback")
        if str(handoff.get(key) or nested_args.get(key) or "").lower() == "true"
    ]
    if low_level_flag:
        raise HandoffError(f"AsmEvo has no IR mode; remove {', '.join(low_level_flag)}")
    kernel = Path(str(handoff.get("kernel_path") or "")).expanduser()
    if not kernel.is_absolute() or not kernel.is_dir():
        raise HandoffError("kernel_path must be an existing absolute directory")
    kernel = kernel.resolve()
    if _inside(kernel, ROOT):
        raise HandoffError(
            f"kernel_path {kernel} is inside the GEAK checkout {ROOT}; copy the task "
            "outside the checkout (agents and git worktrees must never write into it)")
    check_geak_layout()
    capture = resolve_capture(handoff, nested_args, kernel)
    obj = resolve_object(handoff, nested_args, kernel, target, capture)
    ready, detail = kerncap_ready(install=install_kerncap)
    if not ready:
        raise HandoffError(
            f"kerncap is not READY at {KERNCAP_DIR} ({detail or 'KERNCAP_READY!=1'}); "
            f"run: bash {ENSURE_KERNCAP}")

    exp_root = Path(str(
        handoff.get("exp_root") or RUNS_ROOT / ENGINE
    )).expanduser().resolve()
    if _inside(exp_root, ROOT):
        raise HandoffError(f"exp_root {exp_root} is inside the GEAK checkout {ROOT}")
    args = dict(nested_args)
    for key in (
        "budget_s", "final_phase_reserve_s", "gpu_ids", "task", "operator",
        "operator_directions",
        "early_stop", "min_commits", "max_steps", "verify_repeats",
        "apply_to_original", "use_profiling", "profiling_after_step",
        "start_policy", "start_k", "escalate_workers",
        "kernel_env_script", "eval_dir", "hw", "final_reproduction_tolerance",
        "asm_arch", "asm_pack", "asm_shapes", "asm_window_kernel",
        "asm_window_begin", "asm_window_end", "precommit_paired_blocks",
        "director_paired_blocks", "screening_repeats", "commit_significance_margin",
        "commit_noise_k", "finalize_deadline_frac",
        "formal_infra_retries", "formal_infra_retry_delay_s",
    ):
        if key in handoff:
            args[key] = handoff[key]
    gpu_ids = args.get("gpu_ids", "0")
    if isinstance(gpu_ids, list):
        gpu_ids = ",".join(str(gpu) for gpu in gpu_ids)
    gpu_ids = str(gpu_ids)
    gpu_count = len([gpu for gpu in gpu_ids.split(",") if gpu.strip()])
    args["gpu_ids"] = gpu_ids
    args.setdefault("operator", "team")
    args.setdefault("operator_directions", max(2, gpu_count))
    args.setdefault("start_policy", "diverse")
    args.setdefault("start_k", args["operator_directions"])
    args.setdefault("apply_to_original", "false")
    args.update({
        "kernel_path": str(kernel),
        "capture_dir": str(capture),
        "asm_object": str(obj),
        "target_language": target,
        "workflow_dir": str(AVO_DIR),
        "asm_workflow_dir": str(ASM_LAYER),
        "kernel_workflow_dir": str(KERNEL_BASE),
        "kernel_knowledge_dir": str(ROOT / "perf_knowledge"),
        "geak_root": str(ROOT),
        "exp_root": str(exp_root),
        "ir_mode": "false",
        "ir_feedback": "false",
    })
    root_dir = handoff.get("root_dir") or default_root_dir(kernel, capture, exp_root)
    return {
        "scriptPath": str(AVO_DIR / "avo_workflow.js"),
        "claude_bin": str(
            handoff.get("claude_bin")
            or os.environ.get("GEAK_CLAUDE_BIN")
            or shutil.which("claude")
            or "claude"
        ),
        "claude_home": str(
            handoff.get("claude_home")
            or os.environ.get("GEAK_CLAUDE_HOME")
            or Path.home()
        ),
        "root_dir": str(Path(str(root_dir)).resolve()),
        "model": str(handoff.get("model") or os.environ.get("GEAK_CLAUDE_MODEL")
                     or os.environ.get("CLAUDE_MODEL") or ""),
        "agent_timeout_ms": int(handoff.get("agent_timeout_ms") or 2_400_000),
        "agent_retries": int(handoff.get("agent_retries") or 1),
        "args": args,
    }


def result_for(config: dict, code: int, error: str = "") -> dict:
    raw_path = Path(config["args"]["exp_root"]) / "_shim_logs" / "result.json"
    try:
        raw = load(raw_path) if raw_path.is_file() else {}
    except (OSError, ValueError, json.JSONDecodeError):
        raw = {}
    expected_run_id = str(config.get("run_id") or "")
    if expected_run_id and raw.get("_shim_run_id") != expected_run_id:
        raw = {}
    # A failed shim invocation must never forward a previous campaign's contract
    # from the same exp_root. The raw file is diagnostic only on non-zero exit.
    if code:
        raw = {}
    validation = str(raw.get("validation_status") or "")
    if code or not raw:
        status = "error"
    elif validation == "accepted":
        status = "ok"
    elif validation in {"no_gain", "no_significant_gain"}:
        status = "no_gain"
    elif validation == "reproduction_mismatch":
        status = "reproduction_mismatch"
    else:
        status = "error"
    return {
        "schema_version": 1,
        "status": status,
        "engine": ENGINE,
        "target_language": config["args"].get("target_language", ""),
        "kernel_path": config["args"]["kernel_path"],
        "capture_dir": config["args"].get("capture_dir", ""),
        "eval_dir": raw.get("eval_dir", ""),
        "validation_status": validation or "error",
        "final_speedup": raw.get("final_geomean", 0),
        "final_patch": raw.get("final_patch", ""),
        "output_bundle": raw.get("output_bundle", ""),
        "output_artifacts": raw.get("output_artifacts", []),
        "best_version": raw.get("best_version", ""),
        "num_commits": raw.get("num_commits", 0),
        "committed_geomean": raw.get("committed_geomean", 0),
        "measured_geomean": raw.get("measured_geomean"),
        "steps": raw.get("steps", 0),
        "report_path": raw.get("report_path", ""),
        "formal_report_path": raw.get("formal_report_path", ""),
        "director_validation_path": (
            str(Path(raw["eval_dir"]) / "director_validation.json")
            if raw.get("eval_dir") else ""),
        "raw_result_path": str(raw_path),
        **({"error": error or (
            f"run_avo.mjs exited {code}" if code
            else f"final validation status: {validation or 'missing'}"
        )} if status == "error" else {}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run AsmEvo (avo-asmevo, binary/asm AVO) on GEAK")
    parser.add_argument("handoff", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="validate paths and contract only; no agent, no GPU")
    ns = parser.parse_args(argv)
    try:
        config = make_config(load(ns.handoff), install_kerncap=not ns.dry_run)
        if ns.dry_run:
            print(json.dumps(config, indent=2))
            return 0
        exp = Path(config["args"]["exp_root"])
        exp.mkdir(parents=True, exist_ok=True)
        config["run_id"] = uuid.uuid4().hex
        raw_result = exp / "_shim_logs" / "result.json"
        try:
            raw_result.unlink(missing_ok=True)
        except OSError:
            # The run-id check below still makes an unremovable old contract inert.
            pass
        cfg = exp / "avo_run_config.json"
        cfg.write_text(json.dumps(config, indent=2) + "\n")
        completed = subprocess.run(
            [node_binary(), str(AVO_DIR / "run_avo.mjs"), str(cfg)],
            check=False,
        )
        result = result_for(config, completed.returncode)
        ns.result.parent.mkdir(parents=True, exist_ok=True)
        ns.result.write_text(json.dumps(result, indent=2) + "\n")
        return 0 if result["status"] in {"ok", "no_gain"} else 1
    except Exception as exc:  # noqa: BLE001
        payload = {
            "schema_version": 1, "status": "error",
            "engine": ENGINE, "error": str(exc),
        }
        try:
            ns.result.parent.mkdir(parents=True, exist_ok=True)
            ns.result.write_text(json.dumps(payload, indent=2) + "\n")
        except OSError:
            pass
        print(f"run_geak_asmevo.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
