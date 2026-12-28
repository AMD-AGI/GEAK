#!/usr/bin/env python3
"""Which serving framework a layer task was frozen on (a NAME only) and the installed package versions.

Framework-neutral (MKSLIM WP-D2b): nothing here imports or names a framework internal. The contract tools key
knowledge (recipes ``frameworks``, backend tables ``knowledge/backends/<framework>/``) by the name this module reads
from the task; how a framework's internals look (attention metadata, KV layout, serve flags, version branches) is
skill text + labelled examples (``layer-contract/references/framework_internals.md``, kernel-ut
``layer/examples/{shared,vllm,sglang}/hooks/fw_*.py``), never code here.

    fw = frameworks.get(frameworks.name_of(meta))      # meta.framework.name -> regime.framework -> "vllm"
    fw.name                                            # "vllm" | "sglang"
    frameworks.installed_package("aiter")              # {"dist", "version", "commit"} | None
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass

DEFAULT = "vllm"


def _ut_contract():
    """``ut_contract.py`` next to this file, by path (``ut_contract.load_sibling``)."""
    path = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ut_contract.py"))
    m = sys.modules.get("ut_contract@" + path)   # one instance per file and process (ut_contract.alias)
    if m is None:
        m = sys.modules.get("ut_contract")
        if m is None or os.path.realpath(getattr(m, "__file__", "") or "") != path:
            spec = importlib.util.spec_from_file_location("ut_contract", path)
            m = importlib.util.module_from_spec(spec)
            sys.modules["ut_contract@" + path] = m
            try:
                spec.loader.exec_module(m)
            except BaseException:
                sys.modules.pop("ut_contract@" + path, None)
                raise
            sys.modules.setdefault("ut_contract", m)
        sys.modules.setdefault("ut_contract@" + path, m)
    return m


_UC = _ut_contract()      # the one ut_contract instance of this dir (the fw_* / mt_cases tools load siblings through it)


@dataclass(frozen=True)
class Framework:
    name: str                    # the name recorded in meta.framework.name (also its distribution name)


# the registered names (examples/<name>/ and knowledge/backends/<name>/ exist for each); DEFAULT first
REGISTRY = {n: Framework(name=n) for n in (DEFAULT, "sglang")}


def get(name=None):
    """The registered framework ``name`` (None / "" -> vLLM); an unknown name exits loudly."""
    n = str(name or DEFAULT).strip().lower()
    if n not in REGISTRY:
        raise SystemExit(f"unknown framework {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[n]


def name_of(meta=None, spec=None, default=DEFAULT):
    """The framework of a task: ``meta.framework.name`` -> ``meta.regime.framework`` -> the same in a
    freeze spec -> ``default``. A task without any framework record is a vLLM task (every task frozen
    before SGLang support existed)."""
    for src in (meta or {}, spec or {}):
        fw = src.get("framework")
        if isinstance(fw, dict) and fw.get("name"):
            return str(fw["name"]).strip().lower()
        if isinstance(fw, str) and fw.strip():
            return fw.strip().lower()
        reg = src.get("regime")
        if isinstance(reg, dict) and reg.get("framework"):
            return str(reg["framework"]).strip().lower()
    return default


def of(meta=None, spec=None, default=DEFAULT):
    return get(name_of(meta, spec, default))


# --- installed package versions (V1): what a Freeze records in meta.framework.packages and what Contract
# draft reads from the drafting image when it is the Freeze image (contract_draft.task_packages).
# canonical package -> the dists it installs as (first installed wins)
PACKAGES = {"aiter": ("amd-aiter", "aiter"), "triton": ("triton", "pytorch-triton-rocm"), "torch": ("torch",)}


def _dist_version(dist):
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:
        return None


def _git_head(path):
    """``git rev-parse HEAD`` of the checkout holding ``path`` ('' when it is none). ``-c safe.directory=*``:
    the image's checkouts are root-owned and the Freeze may run as root in a container where the owner
    differs (plain git then refuses and the hash came out empty)."""
    import subprocess
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", path, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    out = r.stdout.strip()
    return out if r.returncode == 0 and len(out) >= 7 else ""


def _package_checkout(module):
    """The source checkout an editable / in-tree package lives in (``<checkout>/<module>``): its parent when
    that parent is a git work tree, else None (a wheel in site-packages has no commit)."""
    import importlib.util as U
    try:
        spec = U.find_spec(module)
    except (ImportError, ValueError):
        return None
    locs = list(spec.submodule_search_locations or []) if spec is not None else []
    if not locs:
        return None
    parent = os.path.dirname(os.path.abspath(locs[0]))
    return parent if os.path.exists(os.path.join(parent, ".git")) else None


def installed_package(pkg):
    """``{"dist", "version", "commit"}`` of canonical package ``pkg`` (:data:`PACKAGES`) in this environment,
    None when not installed. ``commit``: the git HEAD of its source checkout for an in-tree install (SGLang's
    ``/sgl-workspace/aiter``), else ''."""
    for dist in PACKAGES.get(pkg, ()):
        v = _dist_version(dist)
        if v:
            root = _package_checkout(pkg)
            return {"dist": dist, "version": v, "commit": _git_head(root) if root else ""}
    return None


def hip_version():
    """The HIP runtime version (``MAJOR.MINOR.PATCH`` from ``hip/hip_version.h`` of the ROCm SDK wheel or
    ``$ROCM_PATH`` / ``/opt/rocm``), None when none is found. What the tables cite as ``rocm-sdk``."""
    import importlib.util as U
    import re
    roots = []
    try:
        spec = U.find_spec("_rocm_sdk_core")
        if spec is not None and spec.submodule_search_locations:
            roots.append(list(spec.submodule_search_locations)[0])
    except (ImportError, ValueError):
        pass
    roots += [p for p in (os.environ.get("ROCM_PATH"), "/opt/rocm") if p]
    for r in roots:
        h = os.path.join(r, "include", "hip", "hip_version.h")
        try:
            with open(h) as fh:
                text = fh.read()
        except OSError:
            continue
        got = [re.search(rf"#define\s+HIP_VERSION_{k}\s+(\d+)", text) for k in ("MAJOR", "MINOR", "PATCH")]
        if all(got):
            return ".".join(g.group(1) for g in got)
    return None
