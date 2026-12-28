import json
import os
import signal
import subprocess
import sys
import time

import pytest
from slot_case import DIRECTIONS, ROOT

import component
import component_config
import run as converter
from component_config import Run, write_json

RUN_PY = ROOT / "interface/integrations/arbor/run.py"


def start(task, *more, script=None, wait=60, **env):
    env = {**os.environ, "WORKLOAD_AGENT_RUNNER": "stub", **env}
    if script:
        path = task.parent.parent / "brain.sh"
        path.write_text(script)
        env["STUB_SCRIPT"] = str(path)
    return subprocess.run([sys.executable, str(RUN_PY), "--task", str(task), *more], env=env, timeout=wait,
                          capture_output=True, text=True)


def record(slot, name):
    return json.loads((slot.run / name).read_text())


def prompt_of(slot, **over):
    path = slot.run / "config.json"
    write_json(path, converter.convert(slot.task(**over), slot.run, "stub"))
    run = Run(path)
    component.write_inputs(run, [])
    return (slot.run / "prompt.md").read_text()


def test_full_copy_reaches_both_direction_files(slot):
    text = prompt_of(slot, guidance={"policy": "guide", "directions": DIRECTIONS,
                                     "findings": [{"type": "DEAD_END", "id": "d1", "claim": "x is slower"}]})
    focus = (slot.run / "focus.md").read_text().splitlines()
    assert focus[0] == "[m-1] Direction 1" and len(focus) == 5
    assert "[m-6] Direction 6" in (slot.run / "directions.md").read_text()
    assert "as the optimization mode (guide)" in text and "DEAD_END d1: x is slower" in text
    assert "Maximize total_throughput. Baseline and current best: 5624.27." in text
    assert "{" not in text.replace("{geak", "")


def test_guidance_off_changes_only_the_hints(slot):
    on = prompt_of(slot, guidance={"policy": "guide", "directions": DIRECTIONS})
    off = prompt_of(slot)
    assert not (slot.run / "focus.md").exists() and not (slot.run / "directions.md").exists()
    assert "GUIDANCE" not in off and "m-1" not in off
    hints = ("GUIDANCE", "directions.md", "Record the mode", "Cite the direction")
    assert [x for x in on.splitlines() if not any(h in x for h in hints)] == off.splitlines()


def test_strict_says_so(slot):
    assert "Stay within the assigned directions" in prompt_of(
        slot, guidance={"policy": "strict", "directions": DIRECTIONS})


def test_a_run_publishes_and_exits_with_its_record(slot):
    script = f"""set -e
cd {slot.ws}; echo 'a = 2' > a.py
git -c user.name=t -c user.email=t@x commit -qam edit
python3 {ROOT}/interface/snapshot.py --config {slot.run}/config.json --change faster --evidence {slot.evidence}
echo 'a = 3' > a.py; git -c user.name=t -c user.email=t@x commit -qam unjudged
"""
    done = start(slot.write(), script=script)
    assert done.returncode == 0, done.stderr
    assert record(slot, "component_exit.json")["reason"] == "done"
    assert record(slot, "component_exit.json")["latest"] == 1
    assert "a = 3" not in (slot.run / "keeps/0001/served.patch").read_text()


def test_deadline_ends_the_run_and_a_restart_keeps_it(slot):
    soon = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3))
    task = slot.write(deadline=soon)
    began = time.time()
    done = start(task, script="sleep 300\n")
    assert done.returncode == 0 and time.time() - began < 15
    assert record(slot, "component_exit.json")["reason"] == "deadline"
    time.sleep(max(0, began + 4 - time.time()))
    again = start(task, script=f"touch {slot.tmp}/started\n")
    assert again.returncode == 0 and not (slot.tmp / "started").exists()


@pytest.mark.parametrize("rc, code", [("78", 2), ("1", 1), ("2", 1), ("143", 1)])
def test_only_a_blocked_runner_is_a_refusal(slot, rc, code):
    done = start(slot.write(), STUB_RC=rc)
    assert done.returncode == code
    assert (slot.run / "component_refused.json").exists() == (code == 2)
    assert not (slot.run / "component_exit.json").exists()


def test_resume_says_so(slot):
    (slot.run / "work").mkdir()
    (slot.run / "work/STATE.md").write_text("open: x\n")
    assert "Resume from STATE.md" in prompt_of(slot)


def test_stopped_by_the_host(slot):
    task = slot.write()
    (slot.tmp / "brain.sh").write_text(f"touch {slot.tmp}/up; sleep 300\n")
    p = subprocess.Popen([sys.executable, str(RUN_PY), "--task", str(task)],
                         env={**os.environ, "WORKLOAD_AGENT_RUNNER": "stub", "STUB_SCRIPT": str(slot.tmp / "brain.sh")})
    until = time.time() + 20
    while not (slot.tmp / "up").exists() and time.time() < until:
        time.sleep(0.1)
    p.send_signal(signal.SIGTERM)
    assert p.wait(20) == 143
    assert not (slot.run / "component_exit.json").exists()


def test_check_starts_nothing_and_names_missing_credentials(slot):
    ok = start(slot.write(), "--check")
    assert ok.returncode == 0 and json.loads(ok.stdout.splitlines()[-1])["ok"]
    assert not (slot.run / "prompt.md").exists()
    cli = slot.tmp / "claude"
    cli.write_text("#!/bin/bash\n")
    cli.chmod(0o755)
    clean = {"WORKLOAD_AGENT_RUNNER": "claude", "HOME": str(slot.tmp), "CLAUDE_BIN": str(cli),
             "ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": "", "CLAUDE_CONFIG_DIR": ""}
    bad = start(slot.write(), "--check", **clean)
    assert bad.returncode == 2 and "credentials" in bad.stdout
    secret = slot.tmp / "agent.env"
    secret.write_text("ANTHROPIC_AUTH_TOKEN=not-a-real-one\n")
    good = start(slot.write(), "--check", **clean, WORKLOAD_AGENT_ENV_FILE=str(secret))
    assert good.returncode == 0 and "not-a-real-one" not in good.stdout + good.stderr


@pytest.mark.parametrize("over, says", [
    ({"schema": "arbor.engine_task/2"}, "arbor.engine_task/1"),
    ({"surprise": 1}, "surprise"),
    ({"snapshot": {"extensions": []}}, "packages/1"),
    ({"snapshot": {"extensions": ["packages/1", "x/9"]}}, "x/9"),
    ({"deadline": "tomorrow"}, "deadline"),
    ({"ruler": {}}, "ruler"),
])
def test_refuses_what_it_does_not_support(slot, over, says):
    done = start(slot.write(**over))
    assert done.returncode == 2 and says in record(slot, "component_refused.json")["reasons"][0]


def test_validator_agrees_with_jsonschema(slot):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(component_config.SCHEMA_FILE.read_text())
    good = converter.convert(slot.task(guidance={"directions": DIRECTIONS}), slot.run)
    cases = [good, {**good, "docker_container": "x"}, {**good, "extra": 1}, {**good, "measurement": {}},
             {**good, "server_env": {"A": 1}}, {k: v for k, v in good.items() if k != "task"},
             {**good, "resources": {"tp": True, "gpu_ids": "0", "port": 1}}]
    for doc in cases:
        assert bool(component_config.violations(doc, schema)) == bool(
            list(jsonschema.Draft202012Validator(schema).iter_errors(doc)))


def test_the_component_names_no_host():
    for name in ("component.py", "component_config.py", "snapshot.py"):
        text = (ROOT / "interface" / name).read_text()
        assert "import arbor" not in text and "hyperloom" not in text.lower()
