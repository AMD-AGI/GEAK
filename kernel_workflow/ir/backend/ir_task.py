#!/usr/bin/env python3
"""GEAK IR task resolution (multi-language input contract, ir_multilang_design.md §2).

A GEAK IR task is a task dir::

    <task>/config.yaml        source_file_path / task_type / compile_command ...
    <task>/<source_file_path[0]>  Triton/Gluon/FlyDSL .py with warmup(); HIP .cu/.hip
    <task>/ir_capture.json    how to capture with kerncap (optional)
    <task>/capture/           an existing kerncap capture (optional)

or the phase-1 layout (``kernel.py`` + ``capture/`` / ``workload.json``).

``resolve(input, ir_lang=None, work=None)`` returns everything ``ir_preprocess.sh``
needs. Language priority: explicit ``ir_lang`` -> ``ir_capture.json.ir_lang`` ->
``config.yaml task_type`` -> source features.

CLI: ``python3 ir_task.py <task_dir|source> [--lang L] [--work W]`` prints one JSON object.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

LANGS = ("triton", "gluon", "hip", "flydsl")
HIP_SUFFIXES = (".cu", ".hip", ".cuh", ".cpp", ".cc")
# kerncap --language per IR language: Triton-family captures need the Triton
# path (JIT cache observation); HIP and FlyDSL dispatch through plain HIP.
KERNCAP_LANGUAGE = {"triton": "triton", "gluon": "triton", "hip": "", "flydsl": ""}
TASK_TYPE_LANG = {"hip2hip": "hip", "flydsl2flydsl": "flydsl"}
PLACEHOLDERS = ("case", "kernel_path", "task_dir", "task_source", "work")


class TaskError(RuntimeError):
    pass


def _load_config(task: Path) -> dict:
    path = task / "config.yaml"
    if not path.is_file():
        return {}
    try:
        import yaml
        data = yaml.safe_load(path.read_text()) or {}
    except Exception as exc:  # noqa: BLE001
        raise TaskError(f"cannot parse {path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _load_capture_spec(task: Path) -> dict:
    path = task / "ir_capture.json"
    if not path.is_file():
        return {}
    try:
        spec = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise TaskError(f"invalid {path}: {exc}") from exc
    if not isinstance(spec, dict):
        raise TaskError(f"{path} must hold a JSON object")
    command = spec.get("application_command")
    if command is not None and not (
            isinstance(command, list) and command and all(isinstance(c, str) for c in command)):
        raise TaskError(f"{path}: application_command must be a non-empty list of strings")
    env = spec.get("env") or {}
    if not isinstance(env, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise TaskError(f"{path}: env must map strings to strings")
    bad = [k for k in env if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)]
    if bad:
        raise TaskError(f"{path}: invalid env names {bad}")
    if spec.get("ir_lang") and str(spec["ir_lang"]).lower() not in LANGS:
        raise TaskError(f"{path}: ir_lang must be one of {LANGS}")
    return spec


def _source_features(src: Path) -> str:
    if src.suffix.lower() in HIP_SUFFIXES:
        return "hip"
    if src.suffix.lower() != ".py":
        return "triton"
    text = src.read_text(errors="replace")
    if re.search(r"^\s*(import\s+flydsl|from\s+flydsl\b)", text, re.M):
        return "flydsl"
    if (re.search(r"triton\.experimental(\.gluon)?\s+import\s+gluon|"
                  r"from\s+triton\.experimental\.gluon\b|import\s+triton\.experimental\.gluon",
                  text)
            and re.search(r"@gluon\.jit", text)):
        return "gluon"
    return "triton"


def detect_lang(explicit: str | None, spec: dict, config: dict, src: Path) -> tuple[str, str]:
    """(lang, evidence)."""
    if explicit:
        lang = explicit.lower()
        if lang not in LANGS:
            raise TaskError(f"--lang must be one of {LANGS}, got {explicit!r}")
        return lang, "args.ir_lang"
    if spec.get("ir_lang"):
        return str(spec["ir_lang"]).lower(), "ir_capture.json"
    task_type = str(config.get("task_type") or "").lower()
    if task_type in TASK_TYPE_LANG:
        return TASK_TYPE_LANG[task_type], f"config.yaml task_type={task_type}"
    if task_type == "triton2triton":
        # A Gluon port keeps the triton2triton task type; the source decides.
        lang = _source_features(src)
        return ("gluon" if lang == "gluon" else "triton"), \
            f"config.yaml task_type={task_type} + source"
    return _source_features(src), "source features"


def merge_env(env: dict, base: dict | None = None) -> dict:
    """``ir_capture.json.env`` -> concrete values. A trailing ``:`` prepends to the
    existing value (``"PYTHONPATH": "/x:"``); otherwise the value replaces it."""
    base = os.environ if base is None else base
    out = {}
    for key, value in (env or {}).items():
        if value.endswith(":"):
            old = base.get(key, "")
            out[key] = value[:-1] + (":" + old if old else "")
        else:
            out[key] = value
    return out


def render(command: list[str], values: dict) -> list[str]:
    out = []
    for item in command:
        for name in PLACEHOLDERS:
            item = item.replace("{" + name + "}", str(values.get(name, "")))
        if re.search(r"\{[a-z_]+\}", item):
            raise TaskError(f"unknown placeholder in application_command item {item!r}")
        out.append(item)
    return out


def resolve(input_path: str, ir_lang: str | None = None, work: str | None = None) -> dict:
    path = Path(input_path).expanduser().resolve()
    if path.is_dir():
        task = path
        config = _load_config(task)
        sources = config.get("source_file_path") or []
        if isinstance(sources, str):
            sources = [sources]
        rel = str(sources[0]) if sources else "kernel.py"
        src = (task / rel).resolve()
    else:
        src = path
        task = src.parent
        config = _load_config(task)
        rel = os.path.relpath(src, task)
    if not src.is_file():
        raise TaskError(f"no kernel source {src} (config.yaml source_file_path or kernel.py)")
    spec = _load_capture_spec(task)
    lang, evidence = detect_lang(ir_lang, spec, config, src)
    out = {
        "task_dir": str(task), "source": str(src), "task_source": rel,
        "lang": lang, "lang_evidence": evidence,
        "preprocess_lang": lang,  # geak_ir_preprocess --lang
        "kerncap_language": KERNCAP_LANGUAGE[lang],
        "kernel": str(spec.get("kernel_name") or ""),
        "case": str(spec.get("case") or ""),
        "dispatch": int(spec.get("dispatch_index", -1)),
        "timeout": int(spec.get("timeout_s", 300)),
        "env": merge_env(spec.get("env") or {}),
        "env_spec": dict(spec.get("env") or {}),  # recorded as meta.runtime_env
        "capture_command": [],
    }
    if spec.get("application_command"):
        out["capture_command"] = render(spec["application_command"], {
            "case": out["case"], "kernel_path": str(src), "task_dir": str(task),
            "task_source": rel, "work": work or ""})
        if not out["kernel"]:
            raise TaskError("ir_capture.json needs kernel_name for kerncap")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ir_task")
    p.add_argument("input")
    p.add_argument("--lang", default=None)
    p.add_argument("--work", default=None)
    a = p.parse_args(argv)
    try:
        print(json.dumps(resolve(a.input, a.lang, a.work), sort_keys=True))
    except TaskError as exc:
        print(f"ir_task: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
