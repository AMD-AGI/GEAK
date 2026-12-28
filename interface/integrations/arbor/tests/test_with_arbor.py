"""The adapter under a real Arbor worker: `PYTHONPATH=<Arbor checkout> pytest interface/integrations/arbor`. Skipped without it.

Git, the worker, the converter, the adapter and the snapshot writer are real; the runner is the stub and the A/B a fake."""
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

pytest.importorskip("arbor.engine")
from arbor.engine import snapshot, task  # noqa: E402
from arbor.tests import conftest as arbor_suite  # noqa: E402
from arbor.tests.test_engine_search import Copy  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "interface" / "tests"))
from slot_case import Slot, commit, git  # noqa: E402

# The worker runs as in Arbor's own suite: its fixtures keep it off the network, the profiler and the cards.
globals().update({k: v for k, v in vars(arbor_suite).items() if type(v).__name__ == "FixtureFunctionDefinition"
                  or hasattr(v, "_pytestfixturefunction")})

GEAK = {"name": "geak", "root": str(ROOT), "manifest": "interface/geak_usage.md", "env": {"runner": "stub"}}


@pytest.fixture
def geak(tmp_path, monkeypatch, capsys):
    """One full copy of a master's order, given to GEAK whose Brain is ``brain``."""
    def make(brain, **more):
        script = tmp_path / "brain.sh"
        script.write_text(brain)
        monkeypatch.setenv("STUB_SCRIPT", str(script))
        copy = Copy(tmp_path, monkeypatch, capsys, **{**GEAK, **more})
        copy.home = copy.home.parent / "geak"
        copy.run_dir = copy.home / copy.oid
        return copy
    return make


BRAIN = f"""set -e
RUN=$(cd .. && pwd)  # the runner starts in the run's work/
cd "$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["workspace"]["path"])' $RUN/task.json)"
echo 'FUSED = True' > fused.py; git add -A
git -c user.name=t -c user.email=t@x commit -qm fused
echo 'm-moe held in E2E' > $RUN/REPORT.md
python3 {ROOT}/interface/snapshot.py --config $RUN/config.json --change 'fused step' --evidence $RUN/REPORT.md
echo later > fused.py; git -c user.name=t -c user.email=t@x commit -qam unjudged
"""


def test_an_admitted_change_reaches_the_master(geak):
    copy = geak(BRAIN)
    report = copy.work()
    assert report["ended"] == "done", report["detail"]
    assert "kept" in report["detail"], report["detail"]
    assert [d["id"] for d in report["directions"]["closed"]] == ["m-moe"], "named by its evidence"
    assert copy.take()["state"] == "taken" and (copy.ws / "fused.py").read_text() == "FUSED = True\n"
    assert (copy.run_dir / "focus.md").is_file()


def test_guidance_off_and_no_candidate(geak):
    copy = geak("true\n", guidance=False)
    report = copy.work()
    assert (report["ended"], "published no candidate" in report["detail"]) == ("done", True), report["detail"]
    assert not (copy.run_dir / "focus.md").exists() and not (copy.run_dir / "directions.md").exists()


@pytest.mark.parametrize("own_file", [False, True])
def test_brain_has_the_credentials_arbor_runs_with(geak, monkeypatch, tmp_path, own_file):
    """Nothing is prepared for it, no other secret comes along, and no value is left in a file."""
    agent, other = uuid.uuid4().hex, uuid.uuid4().hex
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", agent)
    monkeypatch.setenv("GH_TOKEN", other)
    env = {"runner": "stub"}
    if own_file:
        (tmp_path / "own.env").write_text("")
        env["env_file"] = str(tmp_path / "own.env")
    copy = geak(f'[ "${{ANTHROPIC_AUTH_TOKEN:-}}" = "{"" if own_file else agent}" ] && [ -z "${{GH_TOKEN:-}}" ]\n', env=env)
    report = copy.work()
    assert report["ended"] == "done", report["detail"]
    held = [p for p in Path(copy.ready["session"]).parent.rglob("*") if p.is_file() and p.name != "brain.sh"]
    assert held and not [p for p in held if {agent.encode(), other.encode()} & set(re.findall(rb"[0-9a-f]{32}", p.read_bytes()))]


def test_a_blocked_runner_is_a_refusal(geak, monkeypatch):
    monkeypatch.setenv("STUB_RC", "78")
    copy = geak("exit 78\n")
    assert copy.work()["ended"] == "refused"


def test_arbor_reads_packages_and_tables_as_the_writer_left_them(tmp_path):
    """Two packages change, then only the workspace; then one goes back."""
    slot = Slot(tmp_path)
    slot.write()
    done = subprocess.run([sys.executable, str(ROOT / "interface/integrations/arbor/run.py"), "--task", str(slot.run / "task.json")],
                          env={**os.environ, "WORKLOAD_AGENT_RUNNER": "stub"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr

    def publish(change):
        argv = [sys.executable, str(ROOT / "interface/snapshot.py"), "--config", str(slot.run / "config.json"),
                "--change", change, "--evidence", str(slot.evidence)]
        done = subprocess.run(argv, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr

    held = task.Slot(slot.root, tuple(slot.pkgs.values()))
    config = {"docker_container": "@host", "workspace_root": str(slot.ws)}

    def addition(k):
        found = snapshot.read("@host", str(slot.ws), slot.run / "keeps", held)
        assert found.number == k
        return snapshot.addition(config, found, held, {"id": "o"}, tmp_path / f"add{k}", {})

    commit(slot.ws, "a.py", "a = 2\n")
    commit(slot.tmp / "aiter", "k.py", "aiter = 2\n")
    commit(slot.tmp / "other", "k.py", "other = 2\n")
    tuned = tmp_path / "tuned.csv"
    tuned.write_text("t\n")
    slot.launch(AITER_CONFIG_GEMM=f"{slot.table}:{tuned}")
    publish("both")
    first = addition(1)
    assert sorted(p["name"] for p in first["packages"]) == ["aiter", "other"]
    assert "arbor/tables/AITER_CONFIG_GEMM/tuned.csv" in Path(first["patch"]).read_text()
    commit(slot.ws, "a.py", "a = 3\n")
    publish("workspace only")
    second = addition(2)
    assert sorted(p["name"] for p in second["packages"]) == ["aiter", "other"] and "+a = 3" in Path(second["patch"]).read_text()
    commit(slot.tmp / "other", "k.py", "other = 1\n")
    publish("other back")
    assert [p["name"] for p in addition(3)["packages"]] == ["aiter"]
    # The patches rebuild the served trees from the frozen bases.
    tree = snapshot.replay("@host", slot.pkgs["aiter"]["path"], slot.pkgs["aiter"]["base"],
                           Path(addition(3)["packages"][0]["patch"]).read_bytes())
    assert tree == git(slot.tmp / "aiter", "rev-parse", "HEAD^{tree}")
    assert json.loads((slot.run / "keeps/0003/keep.json").read_text())["previous"] == 2
