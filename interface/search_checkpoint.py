# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-use continuation for an interrupted standalone E2E workflow.

The workflow owns the search cursor; the interface owns the handoff, deadline
and pause receipt. Neither validation artifacts nor a result are search state.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

PHASES = ("config", "tune", "head", "kernel", "final")
CHECKPOINT = "search_checkpoint.json"
INTERFACE = Path(__file__).resolve().parent


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _object(data: bytes) -> dict:
    value = json.loads(data)
    if not isinstance(value, dict) or not value:
        raise ValueError("expected a nonempty JSON object")
    return value


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(json.dumps(data).encode())
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _has_cursor(state: dict) -> bool:
    # Ordinary phase state has no dispatch cursor. Losing these counters would
    # silently reset the work budget and replay already evaluated candidates.
    progress = state.get("search_progress")
    return (
        isinstance(progress, dict)
        and progress.get("phases") == ["all"]
        and all(
            type(progress.get(name)) is int and progress[name] >= 0
            for name in ("headDispatched", "dispatched", "milestone", "noImprove")
        )
    )


@dataclass(frozen=True)
class Search:
    receipt: Path
    directory: Path
    identity: str
    deadline: float
    budget_s: int
    marker: dict

    def _snapshot(self) -> tuple[dict, dict]:
        if time.time() >= self.deadline:
            raise ValueError("search budget exhausted")
        path = self.directory / CHECKPOINT
        if path.is_symlink():
            raise ValueError("invalid checkpoint path")
        data = path.read_bytes()
        saved = _object(data)
        state = saved.get("state")
        if (
            saved.get("version") != 1
            or saved.get("identity") != self.identity
            or saved.get("next") not in PHASES
            or not isinstance(state, dict)
            or not _has_cursor(state)
            or state.get("eval_dir") != str(self.directory)
            or not isinstance(state.get("history"), dict)
            or not all(
                isinstance(state.get(key), list)
                for key in (
                    "headQueue",
                    "kernelQueue",
                    "accepted_heads",
                    "accepted_kernels",
                    "pending_integrations",
                )
            )
        ):
            raise ValueError("incompatible search checkpoint")
        return saved, {
            "version": 1,
            "status": "paused",
            "eval_dir": str(self.directory),
            "deadline": self.deadline,
            "budget_s": self.budget_s,
            "checkpoint_sha256": _digest(data),
        }

    def pause(self) -> None:
        _, receipt = self._snapshot()
        _atomic_json(self.receipt, receipt)

    def resume(self, args: dict) -> None:
        saved, expected = self._snapshot()
        if self.marker != expected:
            raise ValueError("pause receipt does not match checkpoint")
        remaining = PHASES[PHASES.index(saved["next"]) :]
        # Profile is a modifier for the remaining tracks, not a second setup.
        args.update(state=saved["state"], phases=",".join((*remaining, "profile")))

    def begin(self, args: dict) -> int:
        """Claim a verified pause only after preflight, immediately before launch."""
        if self.marker:
            _, expected = self._snapshot()
            if (
                self.marker != expected
                or _object(self.receipt.read_bytes()) != expected
            ):
                raise ValueError("pause changed during preflight")
        remaining = min(args["time_budget_s"], int(self.deadline - time.time()))
        if remaining < 1:
            raise ValueError("search deadline passed during preflight")
        # The wrapper enforces the remaining seconds. The workflow also needs
        # the first grant's budget to preserve its reserve and dispatch cutoff.
        args.update(time_budget_s=remaining, search_budget_s=self.budget_s)
        if self.marker:
            self.receipt.unlink()
        return remaining


def prepare(
    flags: set[str],
    handoff: dict,
    result: Path,
    args: dict,
    runtime: list[str] | None,
    workflow: Path,
) -> Search | None:
    """Check the resume against its original inputs before launching any work."""
    resume = "--resume-search" in flags
    if resume and ("--checkpoint-search" in flags or "--dry-run" in flags):
        raise ValueError(
            "--resume-search requires a real continuation, not a fresh or dry run"
        )
    if not resume and ("--checkpoint-search" not in flags or "--dry-run" in flags):
        return None
    receipt = result.with_name(result.name + ".paused.json")
    if receipt.is_symlink() or (not resume and receipt.exists()):
        raise ValueError(
            "unexpected pause receipt; use --resume-search for an existing pause"
        )
    if (
        runtime is None
        or args["tp"] != 1
        or "," in args["gpu_ids"]
        or args.get("multinode")
        or args.get("state")
        or args.get("workload_spec")
        # Fusion reorders slots as regions leave the queue; a serial head
        # count no longer identifies the next slot after a restart.
        or args.get("kernel_fusion") == "true"
        or args.get("ablation_arm") not in (None, "", "A1")
        or args.get("phases", "all") != "all"
    ):
        if resume:
            raise ValueError("unsupported search resume mode")
        return None

    now = time.time()
    marker = _object(receipt.read_bytes()) if resume else {}
    budget_s = marker.get("budget_s") if resume else args.get("time_budget_s")
    if type(budget_s) is not int or budget_s < 1:
        raise ValueError("missing or invalid original search budget")
    deadline = marker.get("deadline") if resume else now + budget_s
    if type(deadline) not in (int, float) or not now + 1 <= deadline < float("inf"):
        raise ValueError("missing or expired search deadline")
    root = Path(args["exp_root"]).resolve()
    directory = marker.get("eval_dir") if resume else args["eval_dir"]
    if not isinstance(directory, str) or not directory:
        raise ValueError("missing evaluation directory")
    path = Path(directory)
    if (
        path.is_symlink()
        or path.resolve().parent != root
        or (
            resume
            and (handoff.get("eval_dir") or os.environ.get("GEAK_EVAL_DIR"))
            and Path(args["eval_dir"]).resolve() != path.resolve()
        )
    ):
        raise ValueError("unexpected evaluation directory")
    args["eval_dir"] = str(path.resolve())
    if not resume and (path / CHECKPOINT).exists():
        raise ValueError("refusing to reuse a search checkpoint on a fresh start")
    devices = {
        name: os.environ.get(name)
        for name in (
            "ROCR_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        )
    }
    # The execution tracker deliberately assigns a fresh nonce to each process.
    config = {
        k: v for k, v in args.items() if k not in ("time_budget_s", "geak_launch_nonce")
    }
    identity = _digest(
        json.dumps(
            [
                handoff,
                config,
                runtime,
                devices,
                [
                    _digest(source.read_bytes())
                    for source in (
                        workflow,
                        INTERFACE / "run_e2e.py",
                        Path(__file__),
                        INTERFACE / "runtime/engine/run_workflow.mjs",
                    )
                ],
                deadline,
                budget_s,
                str(result.resolve()),
            ],
            sort_keys=True,
        ).encode()
    )
    search = Search(receipt, path.resolve(), identity, deadline, budget_s, marker)
    if resume:
        if any(
            (path / name).exists()
            for name in (
                "workflow_return.json",
                "director_e2e_validation.json",
                "runtime_result.json",
            )
        ):
            raise ValueError("workflow already terminal")
        search.resume(args)
    args["_search_identity"] = identity
    return search
