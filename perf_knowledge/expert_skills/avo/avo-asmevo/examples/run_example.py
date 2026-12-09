"""Run one portable AsmEvo (avo-asmevo) example.

The K0 code object and its kerncap capture live outside git (``--task-dir``);
this helper stages K0 outside the GEAK checkout, references the capture in
place, and delegates to ``run_geak_asmevo.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


EXAMPLES_DIR = Path(__file__).resolve().parent
# <GEAK>/perf_knowledge/expert_skills/avo/avo-asmevo/examples -> <GEAK>
REPO_ROOT = EXAMPLES_DIR.parents[4]
RUNNER = EXAMPLES_DIR.parent / "avo-asmevo-impl" / "run_geak_asmevo.py"
DEFAULT_OUTPUT_ROOT = REPO_ROOT.parent / f"{REPO_ROOT.name}-runs" / "avo-asmevo-examples"
PASSTHROUGH = ("budget_s", "final_phase_reserve_s", "gpu_ids", "operator",
               "operator_directions", "start_policy", "max_steps", "verify_repeats")
TEMPLATE_ONLY = ("k0_name", "k0_sha256", "kernel_symbol")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="case directory name")
    parser.add_argument("--task-dir", default=os.environ.get("ASMEVO_EXAMPLE_TASK_DIR", ""),
                        help="directory with the K0 code object and capture/")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--budget-s", type=int)
    parser.add_argument("--final-phase-reserve-s", type=int)
    parser.add_argument("--gpu-ids")
    parser.add_argument("--operator", choices=("team", "single"))
    parser.add_argument("--operator-directions", type=int)
    parser.add_argument("--start-policy", choices=("best", "topk", "diverse", "elites"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--verify-repeats", type=int)
    ns = parser.parse_args(argv)

    case_dir = (EXAMPLES_DIR / ns.case).resolve()
    if case_dir.parent != EXAMPLES_DIR or not (case_dir / "handoff.json").is_file():
        parser.error(f"unknown example: {ns.case}")
    if not ns.task_dir:
        parser.error("--task-dir (or ASMEVO_EXAMPLE_TASK_DIR) is required: the K0 and "
                     "its capture are not committed")
    task_dir = Path(ns.task_dir).expanduser().resolve()
    template = json.loads((case_dir / "handoff.json").read_text())
    k0 = task_dir / template["k0_name"]
    capture = task_dir / "capture"
    if not k0.is_file():
        parser.error(f"{k0} not found")
    if sha256(k0) != template["k0_sha256"]:
        parser.error(f"{k0} is not this example's K0 (sha256 mismatch)")
    if not (capture / "capture_complete").is_file():
        parser.error(f"{capture} is not a complete kerncap capture")

    output_root = Path(os.environ.get(
        "ASMEVO_EXAMPLE_RUNS_ROOT", DEFAULT_OUTPUT_ROOT)).expanduser().resolve()
    case_output = output_root / ns.case
    handoff = {k: v for k, v in template.items() if k not in TEMPLATE_ONLY}
    # Staged outside the GEAK checkout even for --dry-run (it is an 18 KB copy), so
    # the wrapper sees the same paths a real launch would.
    staged = case_output / "kernel"
    if staged.exists():
        print(f"reusing staged kernel {staged} (delete it to stage a fresh copy)",
              file=sys.stderr)
    staged.mkdir(parents=True, exist_ok=True)
    if not (staged / k0.name).exists():
        shutil.copy2(k0, staged / k0.name)
    if sha256(staged / k0.name) != template["k0_sha256"]:
        parser.error(f"staged {staged / k0.name} differs from the example K0")
    symbol = template.get("kernel_symbol")
    if symbol:
        (staged / f"{k0.stem}.kernels.txt").write_text(f"{symbol}\n")
    handoff["kernel_path"] = str(staged)
    handoff["capture_dir"] = str(capture)
    configured_exp = Path(str(handoff.get("exp_root") or "runs"))
    handoff["exp_root"] = str(configured_exp if configured_exp.is_absolute()
                              else (case_output / configured_exp).resolve())
    for key in PASSTHROUGH:
        value = getattr(ns, key)
        if value is not None:
            handoff[key] = value
    case_output.mkdir(parents=True, exist_ok=True)
    handoff_path = case_output / "handoff.resolved.json"
    handoff_path.write_text(json.dumps(handoff, indent=2) + "\n")
    cmd = [sys.executable, str(RUNNER), str(handoff_path), str(case_output / "result.json")]
    if ns.dry_run:
        cmd.append("--dry-run")
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
