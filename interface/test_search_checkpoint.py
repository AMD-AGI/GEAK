# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU-free process tests: real command, standalone runtime, reaper and SIGTERM."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from interface import search_checkpoint as search

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
RUN = """
import sys
from pathlib import Path
from interface import run_e2e
run_e2e.E2E_SCRIPT = Path(sys.argv[1])
sys.exit(run_e2e.main(sys.argv[2:]))
"""
# No backend calls. Make the state large enough to exceed Linux's argv limit.
WORKFLOW = """
const state = args.state || {
  eval_dir: args.eval_dir, history: { ledger: [] }, headQueue: [], kernelQueue: [],
  accepted_heads: [], accepted_kernels: [], pending_integrations: [],
  search_progress: { phases: ['all'], headDispatched: 0, dispatched: 0, milestone: 0, noImprove: 0 },
  profile_topn_json: 'x'.repeat(150000),
};
const ledger = state.history.ledger;
if (args.search_budget_s !== 90 || args.time_budget_s > 90) throw Error('search budget reset');
if (ledger.length === 0) {
  if (args.phases) throw Error('unexpected phase on first grant');
  ledger.push('setup');
  // A prior container died mid-write with the same PID.
  const fs = await import('node:fs');
  fs.mkdirSync(args.eval_dir, {recursive: true});
  fs.writeFileSync(`${args.eval_dir}/search_checkpoint.json.${process.pid}.tmp`, 'partial');
  saveSearchCheckpoint('head', state);
} else if (ledger.length === 1) {
  if (args.phases !== 'head,kernel,final,profile') throw Error('head cursor lost');
  ledger.push('head');
  saveSearchCheckpoint('kernel', state);
} else {
  if (args.phases !== 'kernel,final,profile' || state.profile_topn_json.length !== 150000 ||
      args.time_budget_s > 90 || ledger.join(',') !== 'setup,head') throw Error('bad resume');
  return { eval_dir: state.eval_dir, baseline_throughput_tok_s: 100,
    final_throughput_tok_s: 100, throughput_speedup: 1, output_parity: 'pass', state };
}
process.kill(process.ppid, 'SIGTERM');
await new Promise(resolve => setTimeout(resolve, 8000));
"""


def _run(tmp, flag, budget=90):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GEAK_")}
    env.update(
        GEAK_AGENT_BACKEND="claude",
        GEAK_NODE_BIN=NODE,
        GEAK_TELEMETRY_WARN="0",
        GEAK_GPU_IDENTITY_JSON=json.dumps({"gfx": "gfx942", "target": "unknown"}),
    )
    return subprocess.run(
        [
            sys.executable,
            "-c",
            RUN,
            str(tmp / "fixture.js"),
            str(tmp / "handoff.json"),
            str(tmp / "result.json"),
            flag,
            "--timeout-s",
            str(budget),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )


@pytest.mark.skipif(
    not NODE or sys.platform != "linux",
    reason="requires Node and Linux process cleanup",
)
def test_two_real_interruptions_then_completion(tmp_path):
    (tmp_path / "fixture.js").write_text(WORKFLOW)
    (tmp_path / "handoff.json").write_text(
        json.dumps(
            {
                "model_path": "/unused/model",
                "framework": "vllm",
                "tp": 1,
                "exp_root": str(tmp_path / "geak"),
                "gpu_type": "mi300x",
            }
        )
    )
    pause = tmp_path / "result.json.paused.json"
    result = tmp_path / "result.json"
    first = _run(tmp_path, "--checkpoint-search")
    assert first.returncode == 0 and pause.exists(), (first.stdout, first.stderr)
    original = json.loads(pause.read_text())
    directory = Path(original["eval_dir"])
    assert not result.exists() and not (directory / "workflow_return.json").exists()
    second = _run(tmp_path, "--resume-search", 7200)
    assert second.returncode == 0 and pause.exists(), (second.stdout, second.stderr)
    next_pause = json.loads(pause.read_text())
    assert original["deadline"] == next_pause["deadline"]
    assert original["budget_s"] == next_pause["budget_s"] == 90
    assert original["eval_dir"] == next_pause["eval_dir"]
    assert original["checkpoint_sha256"] != next_pause["checkpoint_sha256"]
    assert not result.exists() and not (directory / "workflow_return.json").exists()
    last = _run(tmp_path, "--resume-search", 7200)
    assert last.returncode == 0 and result.exists(), (last.stdout, last.stderr)
    assert json.loads(result.read_text())["result_source"] == "workflow_return"
    assert not pause.exists()
    assert _run(tmp_path, "--resume-search").returncode == 2


@pytest.mark.skipif(
    not NODE or sys.platform != "linux",
    reason="requires Node and Linux process cleanup",
)
def test_term_before_setup_is_a_timeout_not_a_pause(tmp_path):
    (tmp_path / "fixture.js").write_text(
        WORKFLOW.replace("saveSearchCheckpoint('head', state);", "")
    )
    (tmp_path / "handoff.json").write_text(
        json.dumps(
            {
                "model_path": "/unused/model",
                "framework": "vllm",
                "exp_root": str(tmp_path / "geak"),
                "gpu_type": "mi300x",
            }
        )
    )
    stopped = _run(tmp_path, "--checkpoint-search")
    assert stopped.returncode == 0, stopped.stderr
    assert not (tmp_path / "result.json.paused.json").exists()
    assert json.loads((tmp_path / "result.json").read_text())["status"] == "timeout"


@pytest.fixture
def boundary(tmp_path):
    directory = tmp_path / "run"
    directory.mkdir()
    args = {
        "tp": 1,
        "gpu_ids": "0",
        "time_budget_s": 60,
        "exp_root": str(tmp_path),
        "eval_dir": str(directory),
    }
    result = tmp_path / "result"

    def start(resume=True, runtime=("claude",), **changed):
        return search.prepare(
            {"--resume-search" if resume else "--checkpoint-search"},
            {},
            result,
            {**args, **changed},
            runtime,
            Path(__file__),
        )

    grant = start(False)
    path = directory / search.CHECKPOINT
    state = {
        "history": {},
        "headQueue": [],
        "kernelQueue": [],
        "accepted_heads": [],
        "accepted_kernels": [],
        "pending_integrations": [],
        "search_progress": {
            "phases": ["all"],
            "headDispatched": 1,
            "dispatched": 2,
            "milestone": 2,
            "noImprove": 1,
        },
        "eval_dir": str(directory),
    }
    path.write_text(
        json.dumps(
            {"version": 1, "identity": grant.identity, "state": state, "next": "kernel"}
        )
    )
    grant.pause()
    return grant, start, path


@pytest.mark.parametrize(
    "damage",
    [
        "terminal",
        "expired",
        "extended",
        "changed_budget",
        "replacement",
        "truncated",
        "another_device",
        "wrong_backend",
        "wrong_program",
        "missing",
        "fresh",
        "multi",
        "native",
    ],
)
def test_resume_refuses_without_consuming_other_work(boundary, damage):
    grant, start, path = boundary
    marker = json.loads(grant.receipt.read_text())
    changed = {}
    if damage == "terminal":
        (grant.directory / "director_e2e_validation.json").write_text("{}")
    elif damage in ("expired", "extended"):
        marker["deadline"] = time.time() + (-1 if damage == "expired" else 500)
        grant.receipt.write_text(json.dumps(marker))
    elif damage == "changed_budget":
        marker["budget_s"] = 600
        grant.receipt.write_text(json.dumps(marker))
    elif damage == "replacement":
        path.write_text(path.read_text().replace('kernel"', 'final"'))
    elif damage == "truncated":
        path.write_text("{")
    elif damage == "missing":
        path.unlink()
    else:
        changed = {
            "another_device": {"gpu_ids": "1"},
            "wrong_backend": {"runtime": ["codex"]},
            "wrong_program": {"model_path": "another"},
            "fresh": {"resume": False},
            "multi": {"tp": 2},
            "native": {"runtime": None},
        }[damage]
    with pytest.raises((ValueError, OSError)):
        start(**changed)
    assert grant.receipt.is_file()


def test_fusion_slots_cannot_resume_from_a_serial_head_count(boundary):
    grant, start, _ = boundary
    with pytest.raises(ValueError, match="unsupported search resume mode"):
        start(kernel_fusion="true")
    assert grant.receipt.is_file()
    grant.receipt.unlink()
    assert start(False, kernel_fusion="true") is None


def test_disabled_modes_and_single_use(boundary):
    grant, start, _ = boundary
    pending = start()
    assert pending.identity == grant.identity
    # Preflight can fail or be interrupted without claiming the pause.
    assert grant.receipt.is_file()
    start().begin({"time_budget_s": 60})
    assert not grant.receipt.exists()
    with pytest.raises(FileNotFoundError):
        pending.begin({"time_budget_s": 60})
    with pytest.raises(FileNotFoundError):
        start()
    assert start(False, runtime=None) is None
    assert start(False, gpu_ids="0,1") is None
    assert start(False, phases="head") is None
    assert start(False, workload_spec={"kind": "agentx_trace_replay"}) is None


def test_off_card_time_and_preflight_count_against_the_same_budget(
    boundary, monkeypatch
):
    grant, start, _ = boundary
    pending = start(time_budget_s=7200)
    monkeypatch.setattr(search.time, "time", lambda: grant.deadline - 13)
    args = {"time_budget_s": 7200}
    assert pending.begin(args) == 13
    assert args == {"time_budget_s": 13, "search_budget_s": 60}


def test_changed_checkpoint_is_not_claimed_after_preflight(boundary):
    grant, start, path = boundary
    pending = start()
    path.write_text(path.read_text().replace('kernel"', 'final"'))
    with pytest.raises(ValueError, match="changed during preflight"):
        pending.begin({"time_budget_s": 60})
    assert grant.receipt.is_file()


@pytest.mark.parametrize(
    "source", ["run_e2e.py", "search_checkpoint.py", "run_workflow.mjs"]
)
def test_resume_rejects_a_changed_runner(boundary, monkeypatch, source):
    grant, start, _ = boundary
    read = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda path: b"changed" if path.name == source else read(path),
    )
    with pytest.raises(ValueError, match="incompatible"):
        start()
    assert grant.receipt.is_file()


def test_phase_state_without_a_search_cursor_cannot_pause(boundary):
    grant, _, path = boundary
    grant.receipt.unlink()
    saved = json.loads(path.read_text())
    del saved["state"]["search_progress"]["headDispatched"]
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="incompatible"):
        grant.pause()
    assert not grant.receipt.exists()
