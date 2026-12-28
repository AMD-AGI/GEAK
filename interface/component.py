#!/usr/bin/env python3
"""The GEAK Adapter: run Brain as a component of a host.

    python3 interface/component.py --config $RUN/config.json [--check]

It reads config.schema.json's format and nothing host-specific. It runs in place and never
calls Docker. Exit codes: 0 ended (component_exit.json says why) / 2 refused, do not retry
(component_refused.json) / anything else failed: the same command resumes the run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snapshot  # noqa: E402
from component_config import GEAK_ROOT, ConfigError, Run, session_of, write_json  # noqa: E402

EXIT_FILE, REFUSED_FILE = "component_exit.json", "component_refused.json"
EXIT_SCHEMA, REFUSED_SCHEMA = "component.exit/1", "component.refused/1"
DONE, DEADLINE = "done", "deadline"
REFUSED, FAILED = 2, 1
BLOCKED = 78  # geakx/runners/CONTRACT.md: an unmet precondition, never retried
FOCUS_LINES, TITLE_CHARS = 5, 100
GRACE_S = 60.0
_FIELD = re.compile(r"\{([a-z_]+)\}")
#: The same preconditions claude.sh blocks on, read in a shell of their own so no value is printed.
_CREDENTIALS = r"""
if [ -n "${WORKLOAD_AGENT_ENV_FILE:-}" ]; then
  [ -f "$WORKLOAD_AGENT_ENV_FILE" ] || { echo "WORKLOAD_AGENT_ENV_FILE names a file that does not exist"; exit 1; }
  set -a; . "$WORKLOAD_AGENT_ENV_FILE" >/dev/null 2>&1; set +a
fi
BIN="${CLAUDE_BIN:-$(command -v claude 2>/dev/null)}"
for c in /root/.local/bin/claude "$HOME/.local/bin/claude" /usr/local/bin/claude; do
  [ -n "$BIN" ] || { [ -x "$c" ] && BIN="$c"; }
done
[ -n "$BIN" ] && [ -x "$BIN" ] || { echo "no claude executable found: set CLAUDE_BIN"; exit 1; }
SRC="${CLAUDE_SOURCE_CONFIG_DIR:-${CLAUDE_CONFIG_DIR:-$HOME/.claude}}"
[ -f "$SRC/.credentials.json" ] || [ -n "${ANTHROPIC_API_KEY:-}" ] || [ -n "${ANTHROPIC_AUTH_TOKEN:-}" ] \
  || { echo "no usable credentials for the claude runner"; exit 1; }
"""


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _Stopped(BaseException):
    """The host stopped the Adapter: raised out of the wait, which holds the lock a reap needs."""

    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum


# ---- the prompt and the two direction files --------------------------------------------------

def directions(run: Run) -> list[dict]:
    """The plan's directions in the host's order; [] without a plan."""
    plan = run.doc["component"].get("plan")
    if isinstance(plan, str):
        try:
            plan = json.loads((run.path.parent / plan).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"component.plan cannot be read: {exc}") from exc
        if isinstance(plan, dict):
            plan = plan.get("directions")
        if not isinstance(plan, list) or not all(isinstance(d, dict) and d.get("id") for d in plan):
            raise ConfigError("component.plan holds no list of directions, each with an id")
    return plan or []


def _line(text, limit: int | None = None) -> str:
    text = " ".join(str(text or "").split())
    return text if limit is None or len(text) <= limit else text[: limit - 3].rstrip() + "..."


def focus_md(plan: list[dict]) -> str:
    return "".join(f"[{d['id']}] {_line(d.get('title') or d.get('why') or d['id'], TITLE_CHARS)}\n"
                   for d in plan[:FOCUS_LINES])


def directions_md(plan: list[dict], policy: str) -> str:
    said = ("Work only on these directions." if policy == "strict"
            else "These are suggestions. Follow the measurements when they point elsewhere.")
    out = ["# Directions", "", said, ""]
    for d in plan:
        out += [f"## [{d['id']}] {_line(d.get('title') or d['id'])}", ""]
        for key in ("rank", "lane", "kind", "ceiling", "plan", "why"):
            if d.get(key) not in (None, ""):
                out.append(f"- {key}: {_line(d[key])}")
        for key, label in (("ops", "ops"), ("depends_on", "depends on")):
            if d.get(key):
                out.append(f"- {label}: {', '.join(map(str, d[key]))}")
        up = d.get("upstream")
        if up:
            out.append("- upstream (a source reference, not the benchmark image): "
                       + ", ".join(f"{k} {_line(v)}" for k, v in up.items() if v))
        out.append("")
    return "\n".join(out)


def _measurement(m: dict) -> str:
    if m.get("bench"):
        named = [m[k] for k in ("serve", "bench", "quality") if m.get(k)]
        return "Use " + ", ".join(named) + "."
    said = f"Measure with: {m['bench_command']}"
    read = m.get("bench_read")
    return said + (f" (read {read['field']} from {read['file']})" if read else "")


def fields(run: Run, plan: list[dict], resumed: str) -> dict:
    """Every value the template takes; "" for one this run does not have."""
    doc, task, res = run.doc, run.doc["task"], run.doc["resources"]
    pkgs, guide = run.packages or [], doc.get("guidance", {})
    policy = guide.get("policy", "guide")
    order = task.get("order", "")
    if order:
        order = f"Worker order {order}" + (f", full copy of Master order {task['master']}." if task.get("master") else ".")
    else:
        order = "Improve the serving workload below."
    serving = _line(task["model"]) + (f" at {task['model_path']}" if task.get("model_path") else "")
    serving = ", ".join(filter(None, [serving, task["framework"], task.get("workload"),
                                      f"image {task['image']}" if task.get("image") else ""])) + "."
    goal = f"{'Maximize' if task['goal'] == 'max' else 'Minimize'} {task['metric']}."
    base, best = task.get("baseline"), task.get("best")
    if base is not None:
        goal += (f" Baseline and current best: {base:g}." if best in (None, base)
                 else f" Baseline: {base:g}. Current best: {best:g}.")
    findings = "; ".join(f"{f['type']} {f.get('id', '')}: {_line(f['claim'])}".replace(" :", ":")
                         for f in guide.get("findings", []))
    return {
        "geak_root": str(GEAK_ROOT), "work": str(run.work), "resume": resumed, "config": str(run.path),
        "order": order, "serving": serving, "objective": goal,
        "resources": f"TP{res['tp']}, GPUs {res['gpu_ids']}, server port {res['port']}.",
        "deadline": iso(run.deadline),
        "editable": " and ".join([str(run.workspace), *(p["path"] for p in pkgs)]),
        "launch": str(run.launch), "constraints": " ".join(_line(c) for c in task.get("constraints", [])),
        "measurement": _measurement(doc["measurement"]),
        "measurement_notes": " ".join(_line(n) for n in doc["measurement"].get("notes", [])),
        "notes": f"Read {doc['component']['notes']} at each decision: the host updates it during the run."
        if doc["component"].get("notes") else "",
        "profile": f"{doc['component']['profile']} holds the baseline's op shares."
        if doc["component"].get("profile") else "",
        "findings": f"Already established, do not repeat: {findings}" if findings else "",
        "guidance": f"Use {run.session / 'focus.md'} as the optimization mode ({policy})."
        + (" Stay within the assigned directions." if policy == "strict" else "") if plan else "",
        "directions": str(run.session / "directions.md") if plan else "",
        "package_delivery": f"Each changed package ({', '.join(p['name'] for p in pkgs)}) is delivered from its own "
        "repository: commit there too." if pkgs else "",
        "no_packages": "" if pkgs else "Only the workspace can be delivered. Do not depend on a change to another "
        "package.",
        "cite": "Cite the direction IDs you have evidence for." if plan else "",
    }


def template() -> str:
    text = (GEAK_ROOT / "interface" / "geak_usage.md").read_text(encoding="utf-8")
    found = re.search(r"^```prompt\n(.*?)^```$", text, re.S | re.M)
    if not found:
        raise ConfigError("interface/geak_usage.md has no prompt block")
    return found.group(1)


def render(text: str, values: dict) -> str:
    out, dropped = [], False
    for line in text.splitlines():
        names, opens = _FIELD.findall(line), bool(re.match(r"[A-Z]+ ", line))
        empty = any(not values[n] for n in names)
        if opens:
            dropped = empty
        if not empty and not (dropped and line.startswith(" ")):
            out.append(_FIELD.sub(lambda m: values[m.group(1)], line))
    return "\n".join(out) + "\n"


def write_inputs(run: Run, aside: list[str]) -> Path:
    plan = directions(run)
    for name, text in (("focus.md", focus_md(plan)),
                       ("directions.md", directions_md(plan, run.doc.get("guidance", {}).get("policy", "guide")))):
        if plan:
            (run.session / name).write_text(text, encoding="utf-8")
        else:
            (run.session / name).unlink(missing_ok=True)
    resumed = ""
    if (run.work / "STATE.md").is_file():
        resumed = "This run was interrupted. Resume from STATE.md; the deadline has not moved."
        if aside:
            resumed += (f" Snapshot {', '.join(a.strip('.').removesuffix('.tmp') for a in aside)} was not published: "
                        "publish it again if Evaluate had admitted it.")
    prompt = run.session / "prompt.md"
    prompt.write_text(render(template(), fields(run, plan, resumed)), encoding="utf-8")
    return prompt


# ---- the run ----------------------------------------------------------------------------------

def runner(run: Run) -> tuple[str, Path]:
    name = run.doc.get("runner", {}).get("name", "claude")
    return name, GEAK_ROOT / "geakx" / "runners" / f"{name}.sh"


def problems(run: Run) -> list[str]:
    """Why the slot cannot run this config, without starting Brain."""
    found = []
    name, script = runner(run)
    if not script.is_file():
        found.append(f"there is no runner {name} (geakx/runners/{name}.sh)")
    elif name == "claude":
        done = subprocess.run(["bash", "-c", _CREDENTIALS], capture_output=True, text=True)
        if done.returncode:
            found.append(done.stdout.strip() or "the claude runner's environment file cannot be read")
    elif name == "codex" and not (os.environ.get("CODEX_BIN") or shutil.which("codex")):
        found.append("no codex executable found: set CODEX_BIN")
    try:
        directions(run)
    except ConfigError as exc:
        found += exc.reasons
    trees = [("the workspace", run.workspace, run.root, None)]
    trees += [(f"the package {p['name']}", p["path"], p["base"], p["base_tree"]) for p in run.packages or []]
    for label, path, base, tree in trees:
        try:
            held = snapshot._rev(path, base, "tree")
            if tree and held != tree:
                found.append(f"{label}: {base} holds the tree {held}, not {tree}")
        except (snapshot.Refused, OSError):
            found.append(f"{label}: {path} has no commit {base}")
    launch = run.doc["launch"]
    if not run.launch.is_file() and not launch.get("create"):
        found.append(f"the launch file {run.launch} is not there")
    elif run.launch.is_file():
        try:
            snapshot.read_launch(run.launch)
        except snapshot.Refused as exc:
            found.append(str(exc))
    measured = run.doc["measurement"]
    found += [f"measurement.{k}: {measured[k]} is not there" for k in ("serve", "bench", "quality")
              if measured.get(k) and not Path(measured[k]).is_file()]
    return found


def refuse(session: Path, reasons: list[str]) -> int:
    (session / EXIT_FILE).unlink(missing_ok=True)
    write_json(session / REFUSED_FILE, {"schema": REFUSED_SCHEMA, "reasons": reasons, "at": iso(time.time())})
    for reason in reasons:
        print(f"[geak] refused: {reason}", file=sys.stderr)
    return REFUSED


def _end(run: Run, reason: str, detail: str, code: int | None) -> int:
    write_json(run.session / EXIT_FILE, {
        "schema": EXIT_SCHEMA, "reason": reason, "detail": detail, "runner_exit": code,
        "latest": snapshot.latest(run.outbox), "at": iso(time.time())})
    print(f"[geak] ended: {reason}: {detail}")
    return 0


def _group_alive(pgid: int) -> bool:
    """Whether a process of the group still runs. A zombie does not: a container whose first process reaps
    nobody keeps them for good, and killpg still finds them."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _parent, group = stat.read_text().rpartition(")")[2].split()[:3]
        except (OSError, ValueError):
            continue
        if int(group) == pgid and state not in "ZX":
            return True
    return False


def _stop(process, grace: float) -> None:
    """End the runner and everything left in its process group."""
    until = time.monotonic() + grace
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        while _group_alive(process.pid) and time.monotonic() < until:
            time.sleep(0.05)
        until = time.monotonic() + 10
    try:
        process.wait(5)  # reap it
    except subprocess.TimeoutExpired:
        pass


def execute(run: Run) -> int:
    run.session.mkdir(parents=True, exist_ok=True)
    for name in (EXIT_FILE, REFUSED_FILE):
        (run.session / name).unlink(missing_ok=True)
    reasons = problems(run)
    if reasons:
        return refuse(run.session, reasons)
    if not run.launch.is_file():
        write_json(run.launch, {"server_flags": run.doc.get("server_flags", ""),
                                "server_env": run.doc.get("server_env", {})})
    run.work.mkdir(exist_ok=True)
    run.outbox.mkdir(parents=True, exist_ok=True)
    aside = snapshot.reconcile(run.outbox)
    if aside:
        print(f"[geak] set aside, never published: {', '.join(aside)}")
    snapshot.record_baseline(run)
    prompt = write_inputs(run, aside)
    if time.time() >= run.deadline:
        return _end(run, DEADLINE, "the deadline had passed at the start", None)

    name, script = runner(run)
    log = run.session / "runner.log"
    print(f"[geak] runner {name}, until {iso(run.deadline)}, log {log}", flush=True)
    process = subprocess.Popen(["bash", str(script), str(prompt), str(run.work), str(log)], start_new_session=True)
    # The stop signal goes out early enough that the exit record is there by the deadline.
    grace = min(float(run.doc.get("runner", {}).get("grace_seconds", GRACE_S)), (run.deadline - time.time()) / 10)
    stop_at = run.deadline - grace

    def stopped(signum, _frame):
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        raise _Stopped(signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stopped)
    try:
        code = None
        while code is None:
            left = stop_at - time.time()
            if left <= 0:
                _stop(process, grace)
                return _end(run, DEADLINE, "the deadline ended the run", process.returncode)
            try:
                # The wall clock is the deadline's; a wait measures another one, so look again often.
                code = process.wait(min(left, 30))
            except subprocess.TimeoutExpired:
                continue
    except _Stopped as stop:
        _stop(process, min(grace, 10))
        print(f"[geak] stopped by signal {stop.signum}: the same command resumes the run", file=sys.stderr)
        return 128 + stop.signum
    _stop(process, 5)
    if code == 0:
        return _end(run, DONE, "Brain ended its session", code)
    if code == BLOCKED:
        said = [line for line in log.read_text(errors="replace").splitlines() if "BLOCKED" in line] if log.is_file() else []
        return refuse(run.session, [said[-1] if said else f"the runner {name} is blocked (exit {BLOCKED})"])
    print(f"[geak] the runner {name} failed with exit {code}; see {log}", file=sys.stderr)
    return code if 2 < code < 126 else FAILED


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--check", action="store_true", help="say what a start would refuse, without starting Brain")
    a = p.parse_args(argv)
    try:
        run = Run(a.config)
        if a.check:
            reasons = problems(run)
            for reason in reasons:
                print(f"[geak] would refuse: {reason}", file=sys.stderr)
            print(json.dumps({"ok": not reasons, "reasons": reasons}))
            return REFUSED if reasons else 0
        return execute(run)
    except ConfigError as exc:
        if a.check:
            print(json.dumps({"ok": False, "reasons": exc.reasons}))
            return REFUSED
        return refuse(session_of(a.config), exc.reasons)
    except snapshot.Refused as exc:
        # A broken outbox or a repository git cannot read: a failure of the run, not of the config.
        print(f"[geak] failed: {exc}", file=sys.stderr)
        return FAILED


if __name__ == "__main__":
    sys.exit(main())
