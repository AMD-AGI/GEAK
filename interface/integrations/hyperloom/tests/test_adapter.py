import asyncio
import json
import subprocess
import time
from pathlib import Path

import component_config
import pytest
import snapshot
from geak_hyperloom import adapter
from hyperloom.contracts.recipe import LaunchConfig
from hyperloom.specialist import agent_import as mb
from hyperloom.specialist.agent_onboarding import component_config as mb_injects
from hyperloom.specialist.agent_spec import AgentSpec
from hyperloom.specialist.component_agent import (
    BRANCH_RUN, DOSSIER_PASS, AgentCheckout, AgentRefused, SplitFailed)

ROOT = Path(__file__).resolve().parents[4]


def git(repo, *args, data=None):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@x", "-C", str(repo), *args], check=True,
                          input=data, capture_output=True, text=True).stdout


@pytest.fixture
def spec(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    git(ws, "init", "-q")
    (ws / "a.py").write_text("a = 1\n")
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "base")
    return AgentSpec(
        model="/models/m", framework="sglang", tp=4, precision="fp8", gpu_type="mi355x", workload={"conc": 8},
        metric="total_token_throughput", server_args="", envs={}, workspace=str(ws), cards=(0, 1, 2, 3), seconds=3600,
        port=30000, client="bench --port 30000 --result-dir r", metric_file="report.json", metric_field="x.y",
        baseline=10.0, deadline=time.time() + 3600, root=git(ws, "rev-parse", "HEAD").strip(),
        served_args="--tp 4", served_envs={"A": "1"})


@pytest.fixture
def checkout(tmp_path):
    """GEAK's checkout, with the parts MB writes in it kept out of the real one."""
    here = tmp_path / "geak"
    here.mkdir()
    for name in ("interface", "geakx"):
        (here / name).symlink_to(ROOT / name)
    return AgentCheckout("src", "0" * 40, here)


def test_config_with_what_mb_injects_validates_and_round_trips(spec, checkout, tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "installed_beside", lambda ws: [])
    assert adapter.ADAPTER.recognises(checkout.path)
    made = adapter.manifest(spec, checkout, BRANCH_RUN)
    config = mb_injects(made.config, spec, tmp_path / "profile.json")
    assert component_config.check(config) == []
    config, notes = adapter.fit_keys(config, checkout.path)
    assert notes == ()
    path = checkout.path / made.config_file
    component_config.write_json(path, config)
    run = component_config.Run(path)
    assert run.outbox == checkout.path / made.snapshots_outbox and run.packages is None
    component_config.write_json(run.launch, {"server_flags": config["server_flags"], "server_env": config["server_env"]})
    snapshot.record_baseline(run)

    table = tmp_path / "t.csv"
    table.write_text("M,N\n1,2\n")
    evidence = tmp_path / "R.md"
    evidence.write_text("ok")
    ws = Path(spec.workspace)
    for n in (2, 3):
        (ws / "a.py").write_text(f"a = {n}\n")
        git(ws, "commit", "-qam", str(n))
        component_config.write_json(run.launch, {"server_flags": "--tp 4 --chunk 8", "server_env": {
            "A": "1", "AITER_CONFIG_GEMM_BF16": str(table)}})
        snapshot.publish(run, f"edit {n}", str(evidence))

    def applied(patches):
        scratch = tmp_path / "scratch"
        git(tmp_path, "clone", "-q", str(ws), str(scratch))
        git(scratch, "checkout", "-q", spec.root)
        for patch in patches:
            git(scratch, "apply", "-", data=patch)
        return git(scratch, "diff")

    assert mb.latest_snapshot(run.outbox) == 2
    kept = mb.read_snapshot(run.outbox, 2, spec.root, applied,
                            mb.ComponentStart(LaunchConfig(server_args="--tp 4", envs={"A": "1"}), config, (), "sglang"))
    assert "+a = 3" in kept.source_patch and "--chunk 8" in kept.server_args
    assert dict(kept.tables) == {str(table): "M,N\n1,2\n"}


def test_refuses_a_map_pass_and_a_session_without_a_client(spec, checkout):
    from dataclasses import replace

    with pytest.raises(AgentRefused, match="map"):
        adapter.manifest(spec, checkout, DOSSIER_PASS)
    with pytest.raises(AgentRefused, match="client"):
        adapter.manifest(replace(spec, client=""), checkout, BRANCH_RUN)


def test_split_keeps_dependents_together(tmp_path):
    held = [{"id": "a", "rank": 1}, {"id": "b", "rank": 2}, {"id": "c", "rank": 3, "depends_on": ["a"]},
            {"id": "d", "rank": 4, "status": "win"}]
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"directions": held}))
    one, two = asyncio.run(adapter.split_directions(tmp_path, path, 2, tmp_path / "out"))
    assert [d["id"] for d in json.loads(one.read_text())["directions"]] == ["a", "c"]
    assert [d["id"] for d in json.loads(two.read_text())["directions"]] == ["b"]
    with pytest.raises(SplitFailed):
        asyncio.run(adapter.split_directions(tmp_path, path, 3, tmp_path / "out"))
