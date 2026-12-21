# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable Python kernel packages shared by export, frozen replay and dispatch."""

from __future__ import annotations

import builtins
import hashlib
import importlib
import importlib.util
import io
import json
import stat
import sys
import tempfile
import zipfile
from importlib import machinery
from pathlib import Path, PurePosixPath

PACKAGE = "kernel_package"
LEGACY = ("python_single_file", "python_reduction")


def checked_path(name):
    """Archive paths use canonical POSIX spelling, including on Windows."""
    if (not isinstance(name, str) or not name or any(c in name for c in ("\\", ":", "\0"))
            or any(not part or part.startswith(".") or part.endswith((" ", "."))
                   or part == "__pycache__" for part in name.split("/"))):
        raise ValueError(f"invalid package path {name!r}")
    path = PurePosixPath(name)
    if path.suffix.lower() in (".pyc", ".pyo", ".so", ".pyd", ".dll", ".hsaco", ".o", ".a"):
        raise ValueError(f"compiled files are unsupported in a Python source package: {name}")
    return path


def pack(source, entrypoint, files):
    """Encode the *whole* verified editable subtree, with no timestamps or host paths."""
    manifest = {"version": 1, "source_path": source, "entrypoint": entrypoint}
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(zipfile.ZipInfo("manifest.json"), json.dumps(manifest, sort_keys=True))
        for name, data in sorted(files.items()):
            checked_path(name)
            archive.writestr(zipfile.ZipInfo("src/" + name), data)
    return output.getvalue()


def unpack(data, entrypoint, source_path=None):
    """Read only regular, uncompressed sources. Never extract archive paths directly."""
    files = {}
    seen = set()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for item in archive.infolist():
                key = item.filename.casefold()
                if (item.filename != item.orig_filename or key in seen or item.compress_type != zipfile.ZIP_STORED
                        or item.flag_bits & 1 or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)):
                    raise ValueError(f"invalid kernel package member {item.filename!r}")
                seen.add(key)
                if item.filename == "manifest.json":
                    continue
                if not item.filename.startswith("src/"):
                    raise ValueError("unexpected file outside package sources")
                name = item.filename[4:]
                checked_path(name)
                files[name] = archive.read(item)
            manifest = json.loads(archive.read("manifest.json"))
    except (zipfile.BadZipFile, KeyError, NotImplementedError) as exc:
        raise ValueError(f"invalid kernel package: {exc}") from exc
    if (not isinstance(manifest, dict) or manifest.get("version") != 1
            or not isinstance(entrypoint, str) or not entrypoint.isidentifier()
            or manifest.get("entrypoint") != entrypoint
            or (source_path is not None and manifest.get("source_path") != source_path)):
        raise ValueError("kernel package metadata does not match the requested entrypoint or source")
    source = checked_path(manifest.get("source_path"))
    entry = source.relative_to(source.parts[0])
    if (entry.as_posix() not in files or entry.suffix != ".py"
            or not all(part.isidentifier() for part in entry.with_suffix("").parts)):
        raise ValueError("kernel package needs an importable Python entry module")
    return source.parts[0], entry.as_posix(), files


def materialize(root, files):
    """Only populate a newly created, private directory, never merge with a sibling."""
    root.mkdir()
    for name, data in files.items():
        path = root / checked_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def load_tree(root, original, entry, entrypoint, hashes):
    """Load under a private namespace, also for lazy imports and same-named sibling modules.

    Use real source files for JITs which inspect __file__ or getsource(). Import aliases
    are local to this package's Python code. Do not change sys.path or bind a global
    'kernel_src' module, which would make two published strategies interfere.
    """
    root = Path(root).resolve()
    namespace = "_geak_" + hashlib.sha256(str(root).encode()).hexdigest()
    local = {Path(name).parts[0].removesuffix(".py") for name in hashes if name.endswith(".py")}

    def package_import(name, globals=None, locals=None, fromlist=(), level=0):
        head, _, rest = name.partition(".")
        if level or (head not in local and head != original):
            return builtins.__import__(name, globals, locals, fromlist, level)
        suffix = rest if head == original else name
        qualified = namespace + ("." + suffix if suffix else "")
        module = builtins.__import__(qualified, globals, locals, fromlist, 0)
        if fromlist or head == original:
            return module
        return sys.modules[namespace + "." + head]

    class Source(machinery.SourceFileLoader):
        def get_code(self, fullname):
            # Bypass stale bytecode, including for helpers imported on the first GPU call.
            path = Path(self.path)
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != hashes.get(path.relative_to(root).as_posix()):
                raise ImportError(f"unverified kernel package source {path}")
            return compile(data, self.path, "exec", dont_inherit=True)

        def exec_module(self, module):
            module.__builtins__ = dict(vars(builtins), __import__=package_import)
            super().exec_module(module)

    directories = {p for name in hashes for p in (root / name).parents if p.is_relative_to(root)}
    for directory in directories:
        sys.path_importer_cache[str(directory)] = machinery.FileFinder(str(directory), (Source, [".py"]))
    init = root / "__init__.py"
    loader = Source(namespace, str(init)) if init.is_file() else None
    spec = machinery.ModuleSpec(namespace, loader, is_package=True)
    spec.submodule_search_locations = [str(root)]
    if loader:
        spec = importlib.util.spec_from_file_location(namespace, init, loader=loader)
    package = importlib.util.module_from_spec(spec)
    sys.modules[namespace] = package
    try:
        if loader:
            loader.exec_module(package)
        parts = list(Path(entry).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        module = importlib.import_module(".".join([namespace, *parts]))
        fn = getattr(module, entrypoint, None)
        if not callable(fn):
            raise TypeError(f"package entrypoint {entrypoint!r} is not callable")
        return fn
    except BaseException:
        for name in list(sys.modules):
            if name == namespace or name.startswith(namespace + "."):
                sys.modules.pop(name, None)
        for directory in directories:
            sys.path_importer_cache.pop(str(directory), None)
        raise


def file_hashes(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def load_archive(data, entrypoint, source_path=None):
    original, entry, files = unpack(data, entrypoint, source_path)
    temporary = tempfile.TemporaryDirectory(prefix="geak-kernel-")
    root = Path(temporary.name) / "src"
    materialize(root, files)
    fn = load_tree(root, original, entry, entrypoint, file_hashes(files))
    # Check the uninstrumented function at isolated import / dispatch. The
    # replay probe on older Python temporarily wraps its code until first call.
    code = getattr(fn, "__code__", None)
    if code is None or code.co_name != entrypoint or Path(code.co_filename).resolve() != (root / entry).resolve():
        raise ValueError(f"define the public Python function {entrypoint!r} in {entry} for execution verification")
    # A callable may outlive its Dispatcher. Keep the files alive for lazy imports.
    sys.modules[fn.__module__].__geak_sources__ = temporary
    return fn
