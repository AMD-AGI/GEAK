#!/usr/bin/env python3
"""HIP task build recipe: GEAK torch-extension task -> exact device LLVM IR.

A HIP Source file in a GEAK task (``src/**/*.cu`` built by
``scripts/task_runner.py compile`` through ``torch.utils.cpp_extension``)
cannot be lowered standalone: the build hipifies ``.cu`` -> ``.hip``, adds
include paths and a long list of macros. This module reproduces the task's own
build and derives the device-IR command from the generated ``build.ninja``:

1. ``materialize_task``: copy the task (without ``build/``) to a cache dir keyed
   by the candidate source digest and place the candidate at its task-relative
   path. The kerncap driver uses the same copy, so ``__FILE__`` strings baked
   into ``.rodata``/``.text`` (assert messages) are identical between the
   captured HSACO and the IR lowered here.
2. ``build_task``: run the task's ``compile_command`` in the copy.
3. ``device_compile_command``: read ``nvcc`` + ``cuda_cflags`` from
   ``build/build.ninja`` and the ``cuda_compile`` edge for the hipified twin.
4. ``emit_device_ir``: re-run that command with ``--offload-device-only
   -emit-llvm -S -Xclang -emit-llvm-uselists``. Use-list order is preserved so
   ``llc`` reproduces hipcc's ISA bit-for-bit (without it register allocation
   and scheduling drift in a few hundred instructions).
"""
from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

IGNORE = shutil.ignore_patterns(
    "build", "__pycache__", ".git", "*.pyc", "*_hip.*", ".ml_*")

# LLVM's IR parser rejects ``uselistorder`` directives on inline-asm callees
# ("invalid type for inline asm constraint string"); they carry no codegen
# relevant order (inline asm is not a Value with a use-list that matters).
_ASM_USELIST = re.compile(r"^\s*uselistorder\s+ptr\s+asm\b.*$", re.M)


def default_cache_root() -> Path:
    root = os.environ.get("ML_HIP_TASK_CACHE")
    if root:
        return Path(root)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "ml_hip_task_cache"


def source_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def materialize_task(task: Path, kernel: Path, rel: str,
                     cache_root: Path | None = None) -> Path:
    """Copy TASK with KERNEL at REL; reuse the copy for the same digest."""
    task = Path(task).resolve()
    kernel = Path(kernel).resolve()
    cache_root = Path(cache_root or default_cache_root())
    cache_root.mkdir(parents=True, exist_ok=True)
    key = source_digest(kernel)
    dest = cache_root / f"{task.name}-{key}"
    if (dest / ".ml_ready").is_file():
        return dest
    tmp = cache_root / f".{task.name}-{key}.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(task, tmp, ignore=IGNORE, symlinks=True)
    # Strip hipify residue the runner would regenerate (stale .hip twins).
    for stale in list(tmp.rglob("*.hip")):
        twin = stale.with_suffix(".cu")
        if twin.is_file():
            stale.unlink()
    target = tmp / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(kernel, target)
    (tmp / ".ml_ready").write_text(key + "\n")
    try:
        os.replace(tmp, dest)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)  # a concurrent writer won
        if not (dest / ".ml_ready").is_file():
            raise
    return dest


def _compile_commands(copy: Path) -> list[str]:
    config = copy / "config.yaml"
    commands: list[str] = []
    if config.is_file():
        key = None
        for line in config.read_text().splitlines():
            if re.match(r"^[A-Za-z_]+:", line):
                key = line.split(":", 1)[0].strip()
                rest = line.split(":", 1)[1].strip()
                if key == "compile_command" and rest:
                    commands.append(rest)
                continue
            if key == "compile_command" and line.strip().startswith("- "):
                commands.append(line.strip()[2:].strip())
    return commands or ["python3 scripts/task_runner.py compile"]


def build_task(copy: Path, timeout: int = 1800) -> None:
    marker = copy / "build" / ".ml_built"
    if marker.is_file() and (copy / "build" / "build.ninja").is_file():
        return
    for command in _compile_commands(copy):
        completed = subprocess.run(
            command, shell=True, cwd=str(copy), capture_output=True,
            text=True, timeout=timeout)
        if completed.returncode != 0:
            raise RuntimeError(
                f"task compile failed ({command}):\n"
                f"{completed.stdout[-2000:]}\n{completed.stderr[-4000:]}")
    if not (copy / "build" / "build.ninja").is_file():
        raise RuntimeError(f"task compile produced no build/build.ninja in {copy}")
    marker.write_text("ok\n")


def _ninja_vars(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z_]+)\s*=\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def hipified_candidates(copy: Path, rel: str) -> list[Path]:
    source = (copy / rel).resolve()
    names = [source]
    if source.suffix in (".cu", ".cuh"):
        names.insert(0, source.with_suffix(".hip"))
    return names


def device_compile_command(copy: Path, rel: str) -> tuple[list[str], Path]:
    """(compiler argv without -c/-o/input, hipified input path)."""
    ninja = (copy / "build" / "build.ninja").read_text()
    variables = _ninja_vars(ninja)
    compiler = variables.get("nvcc")
    if not compiler:
        raise RuntimeError("build.ninja has no nvcc (hipcc) variable")
    wanted = {str(p) for p in hipified_candidates(copy, rel)}
    found = None
    for line in ninja.splitlines():
        m = re.match(r"^build\s+\S+:\s+cuda_compile\s+(\S+)", line)
        if m and str(Path(m.group(1)).resolve()) in wanted:
            found = Path(m.group(1))
            break
    if found is None:
        raise RuntimeError(
            f"no cuda_compile edge for {rel} in build.ninja (looked for {sorted(wanted)})")
    argv = [compiler, *shlex.split(variables.get("cuda_cflags", "")),
            *shlex.split(variables.get("cuda_post_cflags", ""))]
    return argv, found


def strip_asm_uselistorder(text: str) -> str:
    return _ASM_USELIST.sub("", text)


def emit_device_ir(copy: Path, rel: str, out_ll: Path, *, arch: str = "gfx942",
                   timeout: int = 1800) -> list[str]:
    """Emit the exact device LLVM IR the task build compiles. Returns argv."""
    out_ll = Path(out_ll).resolve()
    base, source = device_compile_command(copy, rel)
    if not any(a.startswith("--offload-arch=") for a in base):
        base.append(f"--offload-arch={arch}")
    argv = [*base, "--offload-device-only", "-emit-llvm", "-S",
            "-Xclang", "-emit-llvm-uselists", "-o", str(out_ll), str(source)]
    completed = subprocess.run(argv, cwd=str(copy), capture_output=True,
                               text=True, timeout=timeout)
    if completed.returncode != 0 or not Path(out_ll).is_file():
        raise RuntimeError(f"device IR emit failed:\n{completed.stderr[-4000:]}")
    Path(out_ll).write_text(strip_asm_uselistorder(Path(out_ll).read_text()))
    return argv


def native_code_object(copy: Path, rel: str, out_co: Path, *, arch: str = "gfx942",
                       timeout: int = 1800) -> list[str]:
    """hipcc's own device code object for the same TU (reference only)."""
    out_co = Path(out_co).resolve()
    base, source = device_compile_command(copy, rel)
    argv = [*base, "--offload-device-only", "--no-gpu-bundle-output", "-c",
            "-o", str(out_co), str(source)]
    completed = subprocess.run(argv, cwd=str(copy), capture_output=True,
                               text=True, timeout=timeout)
    if completed.returncode != 0:
        raise RuntimeError(f"native device compile failed:\n{completed.stderr[-4000:]}")
    return argv


def lower_task_source(task: Path, kernel: Path, rel: str, out_ll: Path, *,
                      arch: str = "gfx942") -> dict:
    copy = materialize_task(task, kernel, rel)
    build_task(copy)
    argv = emit_device_ir(copy, rel, out_ll, arch=arch)
    return {"task_copy": str(copy), "task_source": rel,
            "device_ir_command": argv}
