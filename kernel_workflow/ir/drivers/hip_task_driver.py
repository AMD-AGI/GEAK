#!/usr/bin/env python3
"""Run one case of a GEAK HIP (torch-extension) task for kerncap capture.

Usage: hip_task_driver.py CASE KERNEL_PATH TASK_DIR TASK_SOURCE_REL [--iters N]

The task directory is never modified: it is copied (without ``build/``) into a
cache directory keyed by the candidate source digest, the candidate file is
placed at TASK_SOURCE_REL, and the task's own ``scripts/task_runner.py`` builds
and loads the extension (``_load_op``). Inputs come from the runner's own test
cases (``canonical/regime_test_cases.json`` when present) through
``_runtime.build_inputs(seed=42)`` -- the same inputs the task correctness and
performance commands use. CASE is a ``test_case_id`` (e.g. ``c32``) or an index.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1] / "backend"  # GEAK kernel_workflow/ir/backend
sys.path.insert(0, str(_BACKEND))
from hip_task_build import default_cache_root, materialize_task  # noqa: E402


def _load_runner(task: Path):
    sys.path.insert(0, str(task / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "hip_task_runner", task / "scripts" / "task_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_case(cases: list, case: str) -> dict:
    for item in cases:
        if str(item.get("test_case_id")) == case:
            return item
    if case.isdigit() and int(case) < len(cases):
        return cases[int(case)]
    raise SystemExit(f"hip_task_driver: unknown case {case!r}; have "
                     f"{[c.get('test_case_id') for c in cases]}")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    iters = 1
    if "--iters" in argv:
        index = argv.index("--iters")
        iters = int(argv[index + 1])
        del argv[index:index + 2]
    if len(argv) < 4:
        raise SystemExit(__doc__)
    case, kernel, task, rel = argv[:4]
    task_dir = Path(task).resolve()
    kernel_path = Path(kernel).resolve() if kernel else task_dir / rel
    copy = materialize_task(task_dir, kernel_path, rel, default_cache_root())
    runner = _load_runner(copy)  # chdir()s into the copy
    import torch

    fn = runner._load_op()
    tc = select_case(runner._test_cases(), case)
    args, kwargs = runner.rt.build_inputs(tc, seed=42)
    out = None
    for _ in range(max(1, iters)):
        out = fn(*args, **kwargs)
    torch.cuda.synchronize()
    summary = float(out.float().abs().sum()) if torch.is_tensor(out) else 0.0
    print(f"hip_task_driver done case={tc.get('test_case_id')} copy={copy} "
          f"checksum={summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
