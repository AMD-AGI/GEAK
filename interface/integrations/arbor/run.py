#!/usr/bin/env python3
"""Turn Arbor's generic task file (arbor.engine_task/1) into the GEAK config, then start the Adapter.

    python3 interface/integrations/arbor/run.py --task $RUN/task.json [--check]

It reads the task file's documented fields only and imports nothing of Arbor's. The entry
points, environment names and supported versions are declared in interface/geak_usage.md.
Exit codes are the Adapter's (interface/component.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

GEAK_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(GEAK_ROOT / "interface"))
import component  # noqa: E402
from component_config import SCHEMA, ConfigError, check, write_json  # noqa: E402

TASK_SCHEMA = "arbor.engine_task/1"
SNAPSHOT = "component.snapshot/1"
PACKAGES = "packages/1"
CONFIG_FILE = "config.json"
RUNNER_ENV = "WORKLOAD_AGENT_RUNNER"
ENV_FILE_ENV = "WORKLOAD_AGENT_ENV_FILE"
AGENT_ENV = ("ANTHROPIC_", "OPENAI_")
KNOWN = {"schema", "order", "objective", "resources", "deadline", "workspace", "packages", "ruler", "guidance",
         "snapshot", "campaign"}


def _need(doc: dict, *path):
    value = doc
    for key in path:
        if not isinstance(value, dict) or value.get(key) in (None, ""):
            raise ConfigError(f"the task file has no {'.'.join(path)}")
        value = value[key]
    return value


def convert(task: dict, run_dir: Path, runner: str = "claude") -> dict:
    """The GEAK config of the Arbor task ``task``, whose relative paths start at ``run_dir``."""
    if not isinstance(task, dict) or task.get("schema") != TASK_SCHEMA:
        got = task.get("schema") if isinstance(task, dict) else type(task).__name__
        raise ConfigError(f"the task file is {got!r}; this GEAK reads {TASK_SCHEMA}")
    unknown = sorted(set(task) - KNOWN)
    if unknown:
        raise ConfigError(f"the task file has fields this GEAK does not read: {', '.join(unknown)}")
    snapshot = task.get("snapshot") or {}
    if snapshot.get("schema", SNAPSHOT) != SNAPSHOT:
        raise ConfigError(f"the task asks for snapshots as {snapshot['schema']!r}; this GEAK writes {SNAPSHOT}")
    extensions, packages = snapshot.get("extensions") or [], task.get("packages") or []
    other = sorted(set(extensions) - {PACKAGES})
    if other:
        raise ConfigError(f"the task selects snapshot extensions this GEAK does not write: {', '.join(other)}")
    if packages and PACKAGES not in extensions:
        raise ConfigError(f"the task supplies packages to edit but does not select {PACKAGES}: their changes could "
                          "not be delivered")

    def here(path: str) -> str:
        return str((run_dir / path).resolve())

    campaign, order, objective = task.get("campaign") or {}, task.get("order") or {}, _need(task, "objective")
    ruler, workspace = _need(task, "ruler"), _need(task, "workspace")
    _need(task, "ruler", "bench")
    path = _need(task, "workspace", "path")
    guidance = task.get("guidance")
    allowed = campaign.get("sources")
    constraints = list(campaign.get("constraints") or [])
    if allowed:
        constraints.append("Use only these sources: " + ", ".join(allowed) + ".")
    text = {k: str(campaign[k]) for k in ("model_path", "image", "workload") if campaign.get(k)}
    config = {
        "schema": SCHEMA,
        "mode": "component",
        "session": ".",
        "component": {
            "root": _need(task, "workspace", "base"),
            "deadline": _need(task, "deadline"),
            "outbox": snapshot.get("outbox") or "keeps",
        },
        "extensions": {"package_bases": [{k: p.get(k) for k in ("name", "path", "base", "base_tree")}
                                         for p in packages]} if PACKAGES in extensions else {},
        "task": {
            **{k: str(order[v]) for k, v in (("order", "id"), ("master", "master")) if order.get(v)},
            "model": str(campaign.get("model_name") or "the served model"),
            "framework": str(campaign.get("framework") or "the installed serving framework"),
            **text,
            "workspace": path,
            "metric": _need(task, "objective", "metric"),
            "goal": _need(task, "objective", "goal"),
            "baseline": objective.get("baseline"),
            "best": objective.get("best"),
            "constraints": constraints,
            "guarded": list(workspace.get("guarded") or []),
        },
        "resources": {k: _need(task, "resources", k) for k in ("tp", "gpu_ids", "port")},
        "launch": {"file": str(Path(path) / (workspace.get("launch") or "arbor/config.json"))},
        "measurement": {**{k: here(ruler[k]) for k in ("serve", "bench", "quality") if ruler.get(k)},
                        "notes": list(ruler.get("notes") or [])},
        "runner": {"name": runner},
    }
    if guidance is not None:
        config["component"]["plan"] = guidance.get("directions") or []
        config["guidance"] = {"policy": guidance.get("policy") or "guide",
                              "findings": guidance.get("findings") or []}
    reasons = check(config)
    if reasons:
        raise ConfigError(reasons)
    return config


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True)
    p.add_argument("--check", action="store_true", help="convert and check the slot without starting Brain")
    a = p.parse_args(argv)
    path = Path(a.task).resolve()
    try:
        try:
            task = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"the task file {path} cannot be read: {exc}") from exc
        config = convert(task, path.parent, os.environ.get(RUNNER_ENV) or "claude")
    except ConfigError as exc:
        if a.check:
            print(json.dumps({"ok": False, "reasons": exc.reasons}))
            return component.REFUSED
        return component.refuse(path.parent, exc.reasons)
    if os.environ.get(ENV_FILE_ENV):  # the operator's own file: nothing of Arbor's agent is mixed into it
        for name in [n for n in os.environ if n.startswith(AGENT_ENV)]:
            del os.environ[name]
    out = path.parent / CONFIG_FILE
    write_json(out, config)
    return component.main(["--config", str(out), *(["--check"] if a.check else [])])


if __name__ == "__main__":
    sys.exit(main())
