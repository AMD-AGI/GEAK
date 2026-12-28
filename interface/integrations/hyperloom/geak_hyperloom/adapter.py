"""GEAK as a component agent of Hyperloom's multi-branch mode (MB).

MB gives a branch's :class:`AgentSpec`; :func:`geak_config` maps it onto the one config
format GEAK's Adapter reads (``interface/config.schema.json`` of the checkout), which that
checkout validates before MB starts anything. The snapshot each admitted candidate leaves
is MB's common format. MB imports one worktree, so ``packages/1`` is never selected: a
candidate that needs a change to a separately installed package is refused by GEAK's
snapshot writer before it is published.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:  # Hyperloom's package names before and after its multi-branch mode moved into hyperloom
    from hyperloom.specialist.agent_manifest import AgentManifest
    from hyperloom.specialist.component_agent import AgentRefused, ComponentAgent, SplitFailed, shell_line
except ModuleNotFoundError:
    from hyperloom_multibranch.specialist.agent_manifest import AgentManifest
    from hyperloom_multibranch.specialist.component_agent import AgentRefused, ComponentAgent, SplitFailed, shell_line

SCHEMA = "geak.component_config/1"
MARKERS = ("interface/component.py", "interface/config.schema.json", "geakx/SKILL.md")
PYTHON = "python3"
OUTBOX = "keeps"
LAUNCH_FILE = "launch.json"
MAP_FILE = "directions.json"
#: Packages a serving image installs beside the framework, whose changes MB's importer cannot take from a snapshot.
BESIDE = ("aiter", "mori", "amd_kernels")


def is_geak(checkout: Path) -> bool:
    return all((checkout / marker).is_file() for marker in MARKERS)


def installed_beside(workspace: str) -> list[str]:
    """The directories of the installed packages of :data:`BESIDE` that the branch's worktree does not hold."""

    found = []
    for name in BESIDE:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        for place in (spec.submodule_search_locations or []) if spec else []:
            if not Path(place).resolve().is_relative_to(Path(workspace).resolve()):
                found.append(str(Path(place).resolve()))
    return found


def geak_config(spec: Any, checkout: Path, run: Any) -> dict[str, Any]:
    """GEAK's config for ``run`` of the branch ``spec`` names."""

    session = checkout / run.session_dir
    component: dict[str, Any] = {"root": spec.root, "deadline": int(spec.deadline), "outbox": OUTBOX}
    if spec.plan:
        component["plan"] = str(Path(spec.plan).absolute())
    if spec.knowledge:
        component["notes"] = str(Path(spec.knowledge).absolute())
    measurement: dict[str, Any] = {"notes": []}
    if spec.client:
        measurement["bench_command"] = spec.client
        if spec.metric_file and spec.metric_field:
            measurement["bench_read"] = {"file": spec.metric_file, "field": spec.metric_field}
    if spec.client_seconds:
        measurement["notes"].append(f"One measurement may take up to {spec.client_seconds:g} s.")
    constraints = [f"Precision {spec.precision}, GPU type {spec.gpu_type}: do not change them."]
    if spec.source_unkept:
        constraints.append(f"No framework source change can be kept: {spec.source_unkept}.")
    workload = ", ".join(f"{key} {value}" for key, value in spec.workload.items() if isinstance(value, (str, int, float)))
    return {
        "schema": SCHEMA,
        "mode": "component",
        "docker_container": "@host",
        "session": os.path.relpath(session, (checkout / run.config_file).parent),
        "component": component,
        "guidance": {"policy": "guide"},
        "extensions": {},
        "task": {
            "model": Path(spec.model).name or spec.model,
            "model_path": spec.model,
            "framework": spec.framework,
            **({"workload": workload} if workload else {}),
            "workspace": str(Path(spec.workspace).absolute()),
            "metric": spec.metric,
            "goal": "max",
            "baseline": spec.baseline,
            "best": spec.baseline,
            "constraints": constraints,
            "guarded": installed_beside(spec.workspace),
        },
        "resources": {"tp": spec.tp, "gpu_ids": ",".join(map(str, spec.cards)), "port": spec.port},
        "launch": {"file": str(session.absolute() / LAUNCH_FILE), "create": True},
        "server_flags": spec.served_args or shell_line(spec.server_args),
        "server_env": {str(k): str(v) for k, v in (spec.served_envs or spec.envs).items()},
        "measurement": measurement,
        "runner": {"name": "claude"},
    }


def refusals(config: Mapping[str, Any], checkout: Path) -> list[str]:
    """Why the GEAK in ``checkout`` would refuse ``config``: its own schema decides, in a process of its own."""

    script = ("import json, sys; sys.path.insert(0, sys.argv[1]); import component_config; "
              "print(json.dumps(component_config.check(json.load(sys.stdin))))")
    done = subprocess.run([sys.executable, "-c", script, str(checkout / "interface")], input=json.dumps(config),
                          capture_output=True, text=True)
    if done.returncode:
        return [f"GEAK's config check failed: {done.stderr.strip()[-300:]}"]
    return json.loads(done.stdout)


def manifest(spec: Any, checkout: Any, run: Any) -> AgentManifest:
    """The manifest of ``run`` of GEAK in ``checkout``; ``AgentRefused`` with every reason it could not run."""

    if run.stop_at:
        raise AgentRefused([f"GEAK makes no map of its own ({run.stop_at}): give the session's directions another way"])
    path = checkout.path.absolute()
    reasons = [] if spec.client else ["the session gives no client command to measure with"]
    config = geak_config(spec, path, run)
    reasons += [] if reasons else refusals(config, path)
    if reasons:
        raise AgentRefused(reasons)
    launch = f"{PYTHON} interface/component.py --config {shlex.quote(run.config_file)}"
    return AgentManifest.read({
        "source": checkout.source,
        "commit": checkout.commit,
        "install": [f"{PYTHON} -c 'import sys; sys.exit(sys.version_info < (3, 10) and \"GEAK needs Python 3.10\")'"],
        "config_file": run.config_file,
        "config": config,
        "launch": launch,
        "resume": launch,
        "keep": None,
        "config_source": None,
        "summary_field": "",
        "needs": ["anthropic"],
        "ledger": None,
        "snapshots": {"session": run.session_dir},
    })


def fit_keys(config: Mapping[str, Any], checkout: Path) -> tuple[dict[str, Any], tuple[str, ...]]:
    """``config`` without the optional component inputs the checkout's format does not have."""

    known = json.loads((checkout / "interface/config.schema.json").read_text(encoding="utf-8"))
    known = known["properties"]["component"]["properties"]
    component = dict(config.get("component") or {})
    lacking = [key for key in ("profile", "notes") if key in component and key not in known]
    for key in lacking:
        del component[key]
    return {**config, "component": component}, tuple(f"this GEAK has no component.{key}: started without it"
                                                     for key in lacking)


def _open(map_file: Path) -> list[dict]:
    try:
        held = json.loads(map_file.read_text(encoding="utf-8"))["directions"]
        return [d for d in held if d.get("status", "open") == "open"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SplitFailed(f"{map_file} holds no directions: {error}") from error


async def split_directions(checkout: Path, map_file: Path, shares: int, out: Path) -> tuple[Path, ...]:
    """The open directions of ``map_file`` as ``shares`` disjoint plans; what depends on each other stays together."""

    groups: list[list[dict]] = []
    for direction in _open(map_file):
        needs = set(direction.get("depends_on") or [])
        joined = [g for g in groups if any(d["id"] in needs or direction["id"] in (d.get("depends_on") or []) for d in g)]
        groups = [g for g in groups if g not in joined] + [[d for g in joined for d in g] + [direction]]
    if len(groups) < shares:
        raise SplitFailed(f"{map_file} has {len(groups)} independent groups of directions, under {shares} shares")
    groups.sort(key=lambda g: min(d.get("rank", 10**6) for d in g))
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in range(shares):
        path = out / f"share-{number + 1}.json"
        held = [d for group in groups[number::shares] for d in group]
        held.sort(key=lambda d: d.get("rank", 10**6))
        path.write_text(json.dumps({"directions": held}, indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    return tuple(paths)


async def generate_directions(checkout: Path, profile: Path, out: Path) -> Path:
    """One open direction per operator of the root's profile, ranked by its share."""

    try:
        shares = json.loads(profile.read_text(encoding="utf-8"))["shares"]
        ranked = sorted(((float(v), k) for k, v in shares.items() if float(v) >= 1), reverse=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SplitFailed(f"the profile {profile} cannot be read: {error}") from error
    if not ranked:
        raise SplitFailed(f"the profile {profile} has no operator with 1% or more")
    out.write_text(json.dumps({"directions": [
        {"id": f"op-{name}", "title": f"Reduce the time of {name}", "rank": rank, "ops": [name],
         "ceiling": f"{share:g}% of the profile", "status": "open"}
        for rank, (share, name) in enumerate(ranked, 1)]}, indent=2) + "\n", encoding="utf-8")
    return out


ADAPTER = ComponentAgent(
    name="GEAK",
    recognises=is_geak,
    manifest=manifest,
    fit_keys=fit_keys,
    eval_envs=(),
    map_file=MAP_FILE,
    generate_directions=generate_directions,
    split_directions=split_directions,
    dossier_index="GEAK_DOSSIER.md",
    pass_dossier=lambda _checkout, _session: None,
    dossier_notes=lambda _checkout, _dossier: (),
)
