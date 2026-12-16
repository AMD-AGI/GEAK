#!/usr/bin/env python3
"""Launch one ``_gemm_a16_w16_kernel`` harness case for kerncap capture.

Usage: gemm_a16w16_driver.py CASE KERNEL_PATH TASK_DIR

Works for the plain-Triton task and its Gluon port: the task's own
``scripts/harness_run.py`` loads KERNEL_PATH (``_load_kernel``), builds the
regime inputs (``build_inputs``) and launches with the task META.
"""
import os
import sys


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "c2"
    src = sys.argv[2] if len(sys.argv) > 2 else ""
    task = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("ML_TASK_DIR", "")
    if not task:
        raise SystemExit("gemm driver: TASK_DIR (argv[3]) is required")
    sys.path.insert(0, os.path.join(task, "scripts"))
    os.chdir(task)
    import harness_run as H

    cases = {tc["test_case_id"]: tc for tc in H.regime_cases()}
    tc = cases[case]
    M, N, K = tc["M"], tc["N"], tc["K"]
    kern = H._load_kernel(src or H.SOURCE_FILE)
    args = H.build_inputs(M, N, K, seed=42)
    out = H.launch(kern, *args, M, N, K, H.META)
    import torch
    torch.cuda.synchronize()
    print("driver done", case, float(out.float().abs().sum()))


if __name__ == "__main__":
    main()
