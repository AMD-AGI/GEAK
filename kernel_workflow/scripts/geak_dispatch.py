#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve an operator call to the callable a config_aware run selected (dispatch_manifest.json).

Exact lookup only: (family_id, target, contract, signature) must match a manifest entry. Anything
else gets the compatible workload fallback, or None. A matched artifact is imported only after its
sha256 matches the manifest, so a modified file is never run.

    from geak_dispatch import Dispatcher
    d = Dispatcher("/path/to/dispatch_manifest.json")
    fn = d.resolve("gemm_a16w16", "gfx942", {"semantics": "y=xW^T"}, [16, 2048, 1024])
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional


def canon(value: Any) -> str:
    """The same canonical form kernel_workflow.js uses for dispatch keys (sorted keys, no spaces)."""
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canon(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{canon(value[k])}" for k in sorted(value)) + "}"
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return json.dumps(value)


class ManifestError(ValueError):
    pass


def supports(required, supplied):
    """A fallback can constrain a subset of the workload's dispatch contract."""
    if isinstance(required, dict):
        return isinstance(supplied, dict) and all(k in supplied and supports(v, supplied[k])
                                                  for k, v in required.items())
    return canon(required) == canon(supplied)


class Dispatcher:
    def __init__(self, manifest_path: str | Path):
        self.path = Path(manifest_path).resolve()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            raise ManifestError(f"{self.path}: not a dispatch manifest")
        self.revision = data.get("revision")
        self.artifacts = {a["artifact_id"]: a for a in data.get("artifacts", []) if isinstance(a, dict)}
        self.index: dict[tuple, dict] = {}
        for e in data["entries"]:
            key = self.key(e.get("family_id"), e.get("target"), e.get("contract"), e.get("signature"))
            if key in self.index:
                raise ManifestError(f"{self.path}: duplicate dispatch key for config {e.get('config_id')}")
            if e.get("artifact_id") not in self.artifacts:
                raise ManifestError(f"{self.path}: entry {e.get('config_id')} names an unknown artifact")
            self.index[key] = e
        fb = data.get("fallback") or {}
        self.fallback_spec = fb.get("callable") if isinstance(fb, dict) else None
        self.fallback_contract = fb.get("contract") or {}
        self.fallback_family = fb.get("family_id") or data.get("workload_id")
        self.fallback_targets = fb.get("targets")
        if self.fallback_targets is None:
            self.fallback_targets = sorted({e["target"] for e in data["entries"]
                                            if e.get("family_id") == self.fallback_family and e.get("target")})
        self._loaded: dict[str, Callable] = {}

    @staticmethod
    def key(family_id, target, contract, signature) -> tuple:
        c = contract if isinstance(contract, dict) else {}
        contract = {"semantics": None, "graph": None, **c}
        return (canon(family_id), canon(target), canon(contract), canon(list(signature) if signature is not None else None))

    def lookup(self, family_id, target, contract, signature) -> Optional[dict]:
        return self.index.get(self.key(family_id, target, contract, signature))

    def artifact_file(self, artifact: dict) -> Path:
        rel = artifact.get("path")
        if rel and not Path(rel).is_absolute():
            candidate = (self.path.parent / rel).resolve()
            if candidate.is_file():
                return candidate
        if artifact.get("abs_path") and Path(artifact["abs_path"]).is_file():
            return Path(artifact["abs_path"])
        raise ManifestError(f"artifact {artifact.get('artifact_id')}: file not found ({rel or artifact.get('abs_path')})")

    def load(self, artifact_id: str) -> Callable:
        if artifact_id in self._loaded:
            return self._loaded[artifact_id]
        artifact = self.artifacts[artifact_id]
        path = self.artifact_file(artifact)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != artifact.get("source_digest"):
            raise ManifestError(f"artifact {artifact_id}: sha256 {digest} does not match the manifest")
        if path.suffix == ".zip":
            if __package__:
                from .family_package import load_archive
            else:
                from family_package import load_archive
            try:
                fn = load_archive(data, artifact.get("entrypoint"), artifact.get("source_path"))
            except (OSError, TypeError, ValueError) as exc:
                raise ManifestError(f"artifact {artifact_id}: {exc}") from exc
            self._loaded[artifact_id] = fn
            return fn
        name = f"geak_dispatch_{artifact_id}_{digest[:12]}"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ManifestError(f"artifact {artifact_id}: cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            exec(compile(data, str(path), "exec"), module.__dict__)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        fn = getattr(module, artifact.get("entrypoint", ""), None)
        if not callable(fn):
            raise ManifestError(f"artifact {artifact_id}: entrypoint {artifact.get('entrypoint')!r} is not callable")
        self._loaded[artifact_id] = fn
        return fn

    def fallback(self) -> Optional[Callable]:
        if not self.fallback_spec:
            return None
        module_name, _, attr = self.fallback_spec.partition(":")
        if not module_name or not attr:
            raise ManifestError(f"fallback callable must be 'module:function', got {self.fallback_spec!r}")
        fn = importlib.import_module(module_name)
        for part in attr.split("."):
            fn = getattr(fn, part)
        if not callable(fn):
            raise ManifestError(f"fallback {self.fallback_spec!r} is not callable")
        return fn

    def resolve(self, family_id, target, contract, signature) -> Optional[Callable]:
        entry = self.lookup(family_id, target, contract, signature)
        if entry:
            return self.load(entry["artifact_id"])
        if (family_id == self.fallback_family and target in self.fallback_targets
                and supports(self.fallback_contract, contract or {})):
            return self.fallback()
        return None


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Print which artifact a call would dispatch to.")
    p.add_argument("manifest")
    p.add_argument("--family-id", required=True)
    p.add_argument("--target", default=None)
    p.add_argument("--contract", default="null", help="JSON")
    p.add_argument("--signature", required=True, help="JSON list")
    a = p.parse_args()
    d = Dispatcher(a.manifest)
    e = d.lookup(a.family_id, a.target, json.loads(a.contract), json.loads(a.signature))
    print(json.dumps({"revision": d.revision, "entry": e, "fallback": d.fallback_spec}, indent=2))
