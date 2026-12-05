#!/usr/bin/env python3
"""Launch one case of a FlyDSL task for kerncap capture.

Usage: flydsl_task_driver.py CASE KERNEL_PATH TASK_DIR

Imports KERNEL_PATH with TASK_DIR (and the kernel's directory) on sys.path so
task-local packages (``kernels.kernels_common``) resolve, then calls the
FlyDSL multi-level contract hook ``warmup(case)``, which builds and launches
the representative case once.
"""
import importlib.util
import os
import sys


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else None
    src = os.path.abspath(sys.argv[2])
    task = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else os.path.dirname(src)
    for path in (task, os.path.dirname(src)):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(task)
    spec = importlib.util.spec_from_file_location("flydsl_task_kernel", src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flydsl_task_kernel"] = mod
    spec.loader.exec_module(mod)
    out = mod.warmup(case) if case else mod.warmup()
    print("flydsl driver done", case, type(out).__name__)


if __name__ == "__main__":
    main()
