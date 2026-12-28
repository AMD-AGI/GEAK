"""Read and validate the component config (config.schema.json). Standard library only.

The Adapter runs inside whatever image a host serves from, so this validates with the
JSON Schema keywords the format uses instead of requiring the jsonschema package. A
keyword it does not know is an error, never a silent pass.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEAK_ROOT = HERE.parent
SCHEMA_FILE = HERE / "config.schema.json"
SCHEMA = "geak.component_config/1"

_ANNOTATIONS = {"$schema", "$id", "$defs", "title", "description"}
_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


class ConfigError(ValueError):
    """The config cannot be run; ``reasons`` says why, one line each."""

    def __init__(self, reasons):
        self.reasons = [reasons] if isinstance(reasons, str) else list(reasons)
        super().__init__("; ".join(self.reasons))


def violations(value, schema: dict, root: dict | None = None, at: str = "config") -> list[str]:
    """What in ``value`` breaks ``schema``, each line naming the field."""
    root = schema if root is None else root
    if "$ref" in schema:
        target = root
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        return violations(value, target, root, at)
    found: list[str] = []
    for key, want in schema.items():
        if key in _ANNOTATIONS:
            continue
        if key == "type":
            names = [want] if isinstance(want, str) else want
            if not any(_TYPES[n](value) for n in names):
                return [f"{at} must be {' or '.join(names)}"]
        elif key == "const":
            if value != want:
                found.append(f"{at} must be {want!r}, not {value!r}")
        elif key == "enum":
            if value not in want:
                found.append(f"{at} must be one of {', '.join(map(str, want))}, not {value!r}")
        elif key == "pattern":
            if isinstance(value, str) and not re.search(want, value):
                found.append(f"{at} has an invalid value {value!r}")
        elif key == "minLength":
            if isinstance(value, str) and len(value) < want:
                found.append(f"{at} is empty")
        elif key == "minimum":
            if _TYPES["number"](value) and value < want:
                found.append(f"{at} must be at least {want}")
        elif key == "required":
            if isinstance(value, dict):
                found += [f"{at}.{name} is missing" for name in want if name not in value]
        elif key == "properties":
            if isinstance(value, dict):
                for name, sub in want.items():
                    if name in value:
                        found += violations(value[name], sub, root, f"{at}.{name}")
        elif key == "additionalProperties":
            if isinstance(value, dict):
                extra = [n for n in value if n not in schema.get("properties", {})]
                if want is False:
                    found += [f"{at}.{name} is not a field of this format" for name in extra]
                elif isinstance(want, dict):
                    for name in extra:
                        found += violations(value[name], want, root, f"{at}.{name}")
        elif key == "items":
            if isinstance(value, list):
                for i, item in enumerate(value):
                    found += violations(item, want, root, f"{at}[{i}]")
        elif key == "anyOf":
            tries = [violations(value, option, root, at) for option in want]
            if all(tries):
                found.append(" or ".join(t[0] for t in tries))
        else:
            raise ValueError(f"config.schema.json uses a keyword this validator lacks: {key}")
    return found


def epoch(when) -> float:
    """An ISO 8601 time with a zone, or Unix seconds, as Unix seconds."""
    if isinstance(when, (int, float)) and not isinstance(when, bool):
        return float(when)
    try:
        moment = datetime.fromisoformat(str(when).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ConfigError(f"component.deadline is not a time: {when!r}") from exc
    if moment.tzinfo is None:
        raise ConfigError(f"component.deadline names no time zone: {when!r}")
    return moment.timestamp()


def check(doc) -> list[str]:
    """Every reason ``doc`` is not a config the Adapter runs; [] when it is."""
    found = violations(doc, json.loads(SCHEMA_FILE.read_text(encoding="utf-8")))
    if found:
        return found
    try:
        epoch(doc["component"]["deadline"])
    except ConfigError as exc:
        found += exc.reasons
    outbox = doc["component"].get("outbox", "keeps")
    if os.path.isabs(outbox) or ".." in Path(outbox).parts:
        found.append(f"config.component.outbox must stay inside the session: {outbox!r}")
    names = [p["name"] for p in packages(doc) or []]
    if len(set(names)) != len(names):
        found.append("config.extensions.package_bases names a package twice")
    return found


def packages(doc: dict) -> list[dict] | None:
    """The supplied package baselines; None when packages/1 was not selected."""
    return doc.get("extensions", {}).get("package_bases")


class Run:
    """A validated config and where its run keeps its files."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        try:
            self.doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"the config {self.path} cannot be read: {exc}") from exc
        reasons = check(self.doc)
        if reasons:
            raise ConfigError(reasons)
        self.session = (self.path.parent / self.doc.get("session", ".")).resolve()
        self.outbox = self.session / self.doc["component"].get("outbox", "keeps")
        self.work = self.session / "work"
        self.deadline = epoch(self.doc["component"]["deadline"])
        self.root = self.doc["component"]["root"]
        self.workspace = Path(self.doc["task"]["workspace"])
        self.launch = Path(self.doc["launch"]["file"])
        self.packages = packages(self.doc)
        self.baseline = self.session / "baseline.json"


def session_of(path) -> Path:
    """Where a run's records go even when its config is refused: the session it names if that can be read."""
    path = Path(path).resolve()
    try:
        named = json.loads(path.read_text(encoding="utf-8")).get("session", ".")
        return (path.parent / named).resolve() if isinstance(named, str) else path.parent
    except (OSError, ValueError, AttributeError):
        return path.parent


def write_json(path, doc) -> None:
    """Write ``doc`` whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(part, "w", encoding="utf-8") as out:
        out.write(json.dumps(doc, indent=2) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(part, path)
