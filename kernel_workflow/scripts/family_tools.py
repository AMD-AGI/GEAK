#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-family artifact tools (docs/config_aware_shared_strategies.md).

export         reconstruct an optional Git patch and package a standalone Python entrypoint
run-bound      bind an artifact, run a harness command, and verify the invoked Python entrypoint
identity       fingerprint the frozen harness, protocol, device and runtime

Every command prints one JSON object and exits
non-zero with ``FAMILY_TOOLS_ERROR: <reason>`` on stderr when it refuses.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import family_package as package
from workspace_sources import FROZEN, within  # noqa: E402

ADAPTERS = {package.PACKAGE, *package.LEGACY}
ORACLE_FILES = ("unittest.py", "meta.json", "reference_io.pt")
ORACLE_DIRS = ("baseline_src", "baseline_ref", "baseline_overlay")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def relative_source(source_path: str) -> Path:
    rel = Path(source_path)
    if not rel.parts or rel.anchor or ".." in rel.parts or "\\" in source_path:
        raise ValueError(f"source path must be relative and stay inside the workspace: {source_path!r}")
    if {part.lower() for part in rel.parts} & (set(FROZEN) | set(ORACLE_FILES) |
            {".git", ".geak", "cases.py", "leg_runner.py", "harness_lib.py", "commandment.md"}):
        raise ValueError(f"source path is a frozen oracle file: {source_path}")
    return rel


def local_modules(workspace: Path, directory: Path) -> set[str]:
    """Absolute imports can be resolved against the source directory or any package ancestor."""
    names = set()
    while within(directory, workspace):
        for entry in directory.iterdir() if directory.is_dir() else ():
            if entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix == ".py":
                names.add(entry.stem)
            elif entry.is_dir() and (entry / "__init__.py").exists():
                names.add(entry.name)
        if directory == workspace:
            break
        directory = directory.parent
    return names


def check_single_file(text: str, entrypoint: str, workspace_modules: set[str]) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        return [f"source does not parse: {error}"]
    problems = []
    defined = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.AnnAssign,)) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
    if entrypoint not in defined:
        problems.append(f"entrypoint {entrypoint!r} is not defined at module top level")
    dynamic_imports = {"__import__"}
    importlib_aliases = {"importlib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            dynamic_imports.update(a.asname or a.name for a in node.names if a.name == "import_module")
        elif isinstance(node, ast.Import):
            importlib_aliases.update(a.asname or a.name for a in node.names if a.name == "importlib")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            problems.append(f"line {node.lineno}: relative import (from {'.' * node.level}{node.module or ''})")
            continue
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
            [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        if isinstance(node, ast.Call) and (
                isinstance(node.func, ast.Name) and node.func.id in dynamic_imports
                or isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
                and isinstance(node.func.value, ast.Name) and node.func.value.id in importlib_aliases):
            target = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
            if not isinstance(target, ast.Constant) or not isinstance(target.value, str) or target.value.startswith("."):
                problems.append(f"line {node.lineno}: unresolved dynamic import")
            else:
                names.append(target.value)
        for name in names:
            top = name.split(".")[0]
            if top in workspace_modules:
                problems.append(f"line {node.lineno}: imports workspace-local module {top!r}")
    return problems


def patched_source(workspace: Path, patch: Path, base: str, source: str, package_root=None):
    """Apply a patch against its recorded base in a private index and object store."""
    def git(*argv, env=None):
        result = subprocess.run(["git", "-c", "core.splitIndex=false", "-c", "core.fsmonitor=false",
                                 "-C", str(workspace), *argv], env=env, capture_output=True)
        if result.returncode:
            raise ValueError(f"cannot reconstruct patch: {result.stderr.decode(errors='replace').strip()}")
        return result.stdout

    if base == "root":
        base = git("rev-list", "--max-parents=0", "HEAD").decode().strip()
    if not re.fullmatch(r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}", base or ""):
        raise ValueError("patch requires its full recorded Git base commit")
    with tempfile.TemporaryDirectory() as tmp:
        objects = Path(tmp) / "objects"
        objects.mkdir()
        original_objects = git("rev-parse", "--path-format=absolute", "--git-path", "objects").decode().strip()
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"), GIT_OBJECT_DIRECTORY=str(objects),
                   GIT_ALTERNATE_OBJECT_DIRECTORIES=original_objects, GIT_OPTIONAL_LOCKS="0")
        git("read-tree", base, env=env)
        git("apply", "--cached", "--binary", "--whitespace=nowarn", "--", str(patch.resolve(strict=True)), env=env)
        changed = git("diff", "--cached", "--name-only", "-z", base, env=env).split(b"\0")
        if package_root:
            prefix = (package_root + "/").encode()
            if not changed[:-1] or any(not path.startswith(prefix) for path in changed[:-1]):
                raise ValueError("package patch must change only the editable source tree")
            # Read the entire index subtree, including unchanged dependencies. A newer
            # working tree might have different helpers or even a different file set.
            files = {}
            for item in git("ls-files", "--stage", "-z", "--", package_root, env=env).split(b"\0")[:-1]:
                info, path = item.split(b"\t", 1)
                mode, oid, stage = info.split()
                if mode not in (b"100644", b"100755") or stage != b"0" or not path.startswith(prefix):
                    raise ValueError("package requires regular, unambiguous Git sources")
                name = relative_source(path.decode()).relative_to(package_root).as_posix()
                files[name] = git("cat-file", "blob", oid.decode(), env=env)
            return files, base
        if changed != [source.encode(), b""]:
            raise ValueError("single-file export requires exactly one changed source: " + repr(changed[:-1]))
        mode = git("ls-files", "--stage", "--", source, env=env).split(b" ", 1)[0]
        if mode not in (b"100644", b"100755"):
            raise ValueError("patch did not produce a regular source file")
        return git("show", ":" + source, env=env), base


def package_files(root):
    files = {}
    if root.is_symlink() or not root.is_dir():
        raise ValueError("package root must be an editable directory")
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts:
            continue
        if path.is_symlink():
            raise ValueError(f"package contains a symlink: {rel}")
        if path.is_dir():
            continue
        relative_source(rel.as_posix())
        if not path.is_file():
            raise ValueError(f"package member is not a regular file: {rel}")
        files[rel.as_posix()] = path.read_bytes()
    return files


def import_check(source: Path, workspace: Path, entrypoint: str):
    """Exercise the same digest-addressed module import as dispatch, outside the lane's import path."""
    probe = (
        "import sys; sys.path.insert(0, sys.argv[1]); from geak_dispatch import Dispatcher; "
        "d=Dispatcher(sys.argv[2]); d.load('probe')"
    )
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "manifest.json"
        spec.write_text(json.dumps({"entries": [], "artifacts": [{"artifact_id": "probe", "abs_path": str(source),
                        "source_digest": sha256(source), "entrypoint": entrypoint}]}), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                                            if p and not within(Path(p).resolve(), workspace))
        result = subprocess.run([sys.executable, "-B", "-c", probe, str(Path(__file__).resolve().parent), str(spec)],
                                cwd=tmp, env=env, capture_output=True, text=True)
        if result.returncode:
            raise ValueError("artifact failed isolated import: " + result.stderr.strip()[-1200:])


def export(args) -> dict:
    if args.adapter not in ADAPTERS:
        raise ValueError(f"no export adapter {args.adapter!r}; known: {sorted(ADAPTERS)}")
    axes = json.loads(args.signature_axes) if getattr(args, "signature_axes", None) else None
    if axes is not None or args.adapter == "python_reduction":
        if (not isinstance(axes, list) or not axes or not all(isinstance(x, str) and x.strip() for x in axes)
                or len(set(axes)) != len(axes)):
            raise ValueError("expected the workload's distinct, named signature axes")
    workspace = args.workspace.resolve(strict=True)
    rel = relative_source(args.source_path)
    source = (workspace / rel).resolve()
    if not within(source, workspace):
        raise ValueError(f"source {source} is outside {workspace}")
    if source.suffix != ".py":
        raise ValueError(f"{args.adapter} needs a .py source, got {source.name}")
    patch = getattr(args, "patch", None)
    base = getattr(args, "base_commit", None)
    if bool(patch) != bool(base):
        raise ValueError("provide --patch and --base-commit together")
    # A workspace-root entry keeps the standalone-file path. Never sweep the
    # entire task (including its frozen oracle) into a package.
    root = rel.parts[0] if args.adapter == package.PACKAGE and len(rel.parts) > 1 else None
    if root:
        package.checked_path(rel.as_posix())
        if patch:
            files, base = patched_source(workspace, patch, base, rel.as_posix(), root)
        else:
            files = package_files(workspace / root)
        data = package.pack(rel.as_posix(), args.entrypoint, files)
        package.unpack(data, args.entrypoint, rel.as_posix())
        name = "kernel.zip"
    else:
        if patch:
            data, base = patched_source(workspace, patch, base, rel.as_posix())
        else:
            data = source.read_bytes()
        problems = check_single_file(data.decode("utf-8"), args.entrypoint, local_modules(workspace, source.parent))
        if problems:
            raise ValueError("not a self-contained single-file callable: " + "; ".join(problems))
        name = source.name
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / name
    build = json.loads(args.build_identity) if args.build_identity else {}
    if not isinstance(build, dict):
        raise ValueError("--build-identity must be a JSON object")
    build["environment"] = environment_identity("cpu")[1]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / name
        staged.write_bytes(data)
        import_check(staged, workspace, args.entrypoint)
        staged.replace(target)
    adapter = args.adapter if root or args.adapter in package.LEGACY else "python_single_file"
    record = {
        "file": str(target), "source_path": rel.as_posix(), "entrypoint": args.entrypoint,
        "source_digest": sha256(target), "adapter": adapter, "build_identity": build,
    }
    if axes is not None:
        record["signature_axes"] = axes
    if patch:
        record.update(base_commit=base, patch_digest=sha256(patch))
    (out / "artifact.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def bind(args) -> dict:
    artifact = args.file.resolve(strict=True)
    got = sha256(artifact)
    if got != args.digest:
        raise ValueError(f"artifact digest {got} does not match {args.digest}")
    workspace = args.workspace.resolve(strict=True)
    rel = relative_source(args.source_path)
    target = workspace / rel
    if target.is_symlink() or any(p.is_symlink() for p in target.parents if p.is_relative_to(workspace)):
        raise ValueError(f"refusing to write through a symlink: {target}")
    if not within(target.parent.resolve(), workspace):
        raise ValueError(f"source path leaves the workspace: {target}")
    relative_source(target.resolve().relative_to(workspace).as_posix())
    if not target.is_file():
        raise ValueError(f"editable source is missing from the frozen workspace: {target}")
    if artifact.suffix == ".zip":
        data = artifact.read_bytes()
        if hashlib.sha256(data).hexdigest() != args.digest:
            raise ValueError("package changed during binding")
        original, entry, files = package.unpack(data, args.entrypoint)
        # Bind ONE module, even for a sibling with a different source filename.
        # Private modules are never overlaid on a sibling's existing dependencies.
        # Repeated timings in one scratch workspace must bind the same path.
        # Python may reuse a timestamp-based .pyc for two same-size bindings
        # written in the same second.
        directory = target.parent / (".geak-package-" + args.digest)
        root = directory / "src"
        if directory.is_symlink():
            raise ValueError("refusing to bind through a package symlink")
        if directory.exists():
            if package_files(root) != files:
                raise ValueError("previously bound kernel package has changed")
        else:
            directory.mkdir()
            package.materialize(root, files)
        hashes = package.file_hashes(files)
        loader = Path(package.__file__).resolve()
        shim = (f"import runpy as _runpy\n"
                f"{args.entrypoint} = _runpy.run_path({str(loader)!r})['load_tree']("
                f"{str(root)!r}, {original!r}, {entry!r}, {args.entrypoint!r}, {hashes!r})\n")
        with tempfile.NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8", delete=False) as staged:
            staged.write(shim)
        Path(staged.name).replace(target)
        return {"bound": str(root / entry), "sha256": hashes[entry], "root": root,
                "hashes": hashes, "binding_digest": sha256(target)}
    shutil.copyfile(artifact, target)
    bound = sha256(target)
    if bound != args.digest:
        raise ValueError(f"bound file digest {bound} does not match {args.digest}")
    return {"bound": str(target), "sha256": bound}


def run_bound(args):
    """Run in a disposable copy of the config. The receipt comes from the interpreter running the oracle."""
    workspace = args.workspace.resolve(strict=True)
    dest = workspace / relative_source(args.source_path)
    if not dest.is_file():
        raise ValueError("the harness's configured source path does not exist in the frozen copy")
    command = list(args.argv)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise ValueError("supply the frozen harness command after --")
    receipt = args.receipt.resolve()
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.unlink(missing_ok=True)
    binding = bind(args)
    scope = None
    if args.scope:
        match = re.fullmatch(r"([^:]+):([\w.]+|<module>)(?::([1-9]\d*))?", args.scope)
        if not match:
            raise ValueError("--scope must be relative_harness_path:function[:line]")
        site = (workspace / match[1]).resolve(strict=True)
        if not within(site, workspace) or not site.is_file():
            raise ValueError("callsite must be a file in the frozen config's workspace")
        scope = {"file": str(site), "function": match[2], "line": int(match[3]) if match[3] else None}
    with tempfile.TemporaryDirectory() as tmp:
        hook = Path(tmp)
        # Python children launched by gpu_lock or a shell inherit the same private probe.
        probe = Path(__file__).with_name("family_execution_probe.py").resolve()
        (hook / "sitecustomize.py").write_text(f"import runpy\nrunpy.run_path({str(probe)!r})\n", encoding="utf-8")
        env = os.environ.copy()
        if "root" in binding:
            env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.update(GEAK_FAMILY_PROBE=json.dumps({"file": binding["bound"], "digest": binding["sha256"],
                   "entrypoint": args.entrypoint, "observe": args.observe, "scope": scope, "output": tmp}),
                   PYTHONPATH=str(hook) + os.pathsep + env.get("PYTHONPATH", ""))
        result = subprocess.run(command, env=env, cwd=workspace)
        if result.returncode:
            raise ValueError(f"harness command exited {result.returncode}")
        logs = [json.loads(p.read_text(encoding="utf-8")) for p in hook.glob("process-*.json")]
    if not logs or sha256(dest) != binding.get("binding_digest", args.digest):
        raise ValueError("harness did not execute the verified entrypoint from the bound source bytes")
    if "root" in binding and package.file_hashes(package_files(binding["root"])) != binding["hashes"]:
        raise ValueError("bound kernel package changed during execution")
    observed = sorted({name for log in logs for name in log["observed"]})
    evidence = {"executed_source_sha256": args.digest, "entrypoint": args.entrypoint, "observed": observed}
    if args.observe:
        evidence["observed_targets"] = sorted(set(args.observe))
        evidence["probe_id"] = receipt.stem
    if scope:
        evidence["callsite"] = args.scope
    receipt.write_text(json.dumps(evidence) + "\n", encoding="utf-8")
    return evidence


def read_artifact_receipt(path: Path, artifact: dict) -> dict:
    if not isinstance(artifact, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(artifact.get("source_digest", ""))):
        raise ValueError("execution receipts require the expected artifact digest")
    entrypoint = artifact.get("entrypoint")
    if not isinstance(entrypoint, str) or not entrypoint.strip():
        raise ValueError("execution receipts require the expected artifact entrypoint")
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read execution receipt {path}: {exc}") from exc
    if (not isinstance(receipt, dict) or receipt.get("executed_source_sha256") != artifact["source_digest"]
            or receipt.get("entrypoint") != entrypoint):
        raise ValueError(f"execution receipt {path} does not match the artifact digest and entrypoint")
    return receipt


def read_execution_receipts(directory: Path, artifact: dict, repeats: int) -> None:
    """Require one actual correctness execution and all numbered timing callsite receipts."""
    if type(repeats) is not int or repeats < 0:
        raise ValueError("execution receipt repeat count must be a non-negative integer")
    for i in range(repeats + 1):
        path = Path(directory) / (f"timing_{i}.json" if i else "correctness.json")
        receipt = read_artifact_receipt(path, artifact)
        if i and not re.fullmatch(r"[^:]+:(?:[\w.]+|<module>)(?::[1-9]\d*)?", str(receipt.get("callsite") or "")):
            raise ValueError(f"timing execution receipt {path} is missing the verified harness callsite")


def read_branch_receipts(directory: Path, candidate: dict, cases: list, checks: list) -> None:
    """Check each reported branch against the private function called through the packaged wrapper."""
    guards = candidate["guards"]
    indices = {f"_geak_strategy_{i}": i for i in range(len(guards))}
    default = "_geak_strategy_default"
    parts = {name: guards[i]["strategy"] for name, i in indices.items()}
    parts[default] = candidate["default_strategy"]
    for label, rows in (("case", cases), ("check", checks)):
        for i, row in enumerate(rows):
            path = Path(directory) / "branches" / f"{label}_{i}.json"
            receipt = read_artifact_receipt(path, candidate["artifact"])
            if receipt.get("probe_id") != path.stem:
                raise ValueError(f"branch receipt {path} belongs to a different case or guard probe")
            seen = receipt.get("observed")
            if (receipt.get("observed_targets") != sorted(parts) or not isinstance(seen, list)
                    or len(seen) != 1 or not isinstance(seen[0], str) or seen[0] not in parts):
                raise ValueError(f"branch receipt {path} must observe every private strategy and execute exactly one")
            private = seen[0]
            if parts[private] != row.get("branch"):
                raise ValueError(f"branch receipt {path} executed {private}, inconsistent with the reported strategy")
            if label == "check":
                if row.get("kind") == "fallback":
                    valid = private == default
                elif row.get("kind") == "boundary":
                    guard = row.get("guard_index")
                    taken = indices.get(private, len(guards))
                    valid = (type(guard) is int and 0 <= guard < len(guards) and isinstance(row.get("matched"), bool)
                             and (taken == guard if row["matched"] else taken > guard))
                else:
                    valid = False
                if not valid:
                    raise ValueError(f"branch receipt {path} executed {private} on the wrong guard side or fallback")


def protocol_digest(commandment: Path, workspace: Path) -> str:
    protocol = commandment.read_text(encoding="utf-8")
    locations = [(workspace.resolve(), "<workspace>"), (commandment.resolve().parent, "<eval_dir>")]
    for path, marker in sorted(locations, key=lambda item: -len(str(item[0]))):
        for spelling in (str(path), path.as_posix()):
            protocol = protocol.replace(spelling, marker)
    return hashlib.sha256(protocol.encode("utf-8")).hexdigest()


def digest_files(parts) -> str:
    h = hashlib.sha256()
    for label, path in sorted(set(parts)):
        h.update(label.encode("utf-8") + b"\0" + sha256(path).encode() + b"\n")
    return h.hexdigest()


def oracle_digest(commandment: Path, workspace: Path) -> str:
    parts = []
    for name in ORACLE_FILES:
        if (workspace / name).is_file():
            parts.append((name, workspace / name))
    for name in ORACLE_DIRS:
        root = workspace / name
        if root.is_dir():
            parts.extend((p.relative_to(workspace).as_posix(), p) for p in root.rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts)
    captures = workspace / "captures"
    if captures.is_dir():
        parts.extend((p.relative_to(workspace).as_posix(), p) for p in captures.rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)
    return hashlib.sha256((digest_files(parts) + protocol_digest(commandment, workspace)).encode()).hexdigest()


def environment_identity(gpu_id):
    runtime = {"python": platform.python_version(), "os": platform.system(), "kernel": platform.release()}
    # Include DSL and JIT versions without a list of supported backends. A changed
    # environment may replay an old strategy but cannot reuse its measurements.
    packages = sorted((dist.metadata.get("Name") or "", dist.version or "")
                      for dist in importlib.metadata.distributions())
    runtime["python_packages_digest"] = hashlib.sha256(json.dumps(packages).encode()).hexdigest()
    for name in ("torch", "triton", "pytorch-triton-rocm", "numpy"):
        try:
            runtime[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    if gpu_id == "cpu":
        return {"device": "cpu", "gfx": "cpu", "machine": platform.machine(),
                "processor": platform.processor() or platform.machine()}, runtime
    try:
        import torch
    except ImportError as error:
        raise ValueError("GPU identity requires the active ROCm/PyTorch environment") from error
    mask = os.getenv("HIP_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES"))
    index = 0 if mask == str(gpu_id) else int(gpu_id)
    props = torch.cuda.get_device_properties(index)
    arch = str(getattr(props, "gcnArchName", ""))
    if not re.fullmatch(r"gfx[0-9a-f]+", arch.partition(":")[0]):
        raise ValueError("the selected device did not report a ROCm gfx target")
    hardware = {"gfx": arch.split(":")[0], "arch": arch, "device": props.name,
                "compute_units": props.multi_processor_count, "memory": props.total_memory}
    runtime.update(hip=torch.version.hip, torch=torch.__version__)
    driver = Path("/sys/module/amdgpu/version")
    if driver.is_file():
        runtime["driver"] = driver.read_text().strip()
    runtime["env"] = {k: os.environ[k] for k in ("HSA_OVERRIDE_GFX_VERSION", "AMD_SERIALIZE_KERNEL",
                       "HSA_XNACK", "PYTORCH_TUNABLEOP_ENABLED") if k in os.environ}
    return hardware, runtime


def identity(args):
    workspace = args.workspace.resolve(strict=True)
    parts = []
    for name in args.harness_file:
        rel = Path(name)
        if rel.anchor or ".." in rel.parts or not (workspace / rel).is_file():
            raise ValueError(f"expected a frozen workspace-relative harness file, got {name!r}")
        parts.append((rel.as_posix(), workspace / rel))
    hardware, runtime = environment_identity(args.gpu_id)
    return {"oracle_digest": oracle_digest(args.commandment, workspace), "harness_digest": digest_files(parts),
            "protocol_digest": protocol_digest(args.commandment, workspace), "hardware": hardware, "runtime": runtime,
            "harness_files": sorted({name for name, _ in parts})}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--workspace", type=Path, required=True)
    e.add_argument("--source-path", required=True)
    e.add_argument("--entrypoint", required=True)
    e.add_argument("--out-dir", type=Path, required=True)
    e.add_argument("--adapter", default="python_single_file")
    e.add_argument("--build-identity", default="")
    e.add_argument("--signature-axes", help="JSON array of the workload's signature axis names")
    e.add_argument("--patch", type=Path)
    e.add_argument("--base-commit")
    run = sub.add_parser("run-bound")
    run.add_argument("--file", type=Path, required=True)
    run.add_argument("--digest", required=True)
    run.add_argument("--workspace", type=Path, required=True)
    run.add_argument("--source-path", required=True)
    run.add_argument("--entrypoint", required=True)
    run.add_argument("--receipt", required=True, type=Path)
    run.add_argument("--observe", action="append", default=[])
    run.add_argument("--scope", help="require the frozen harness callsite (relative_path:function[:line])")
    run.add_argument("argv", nargs=argparse.REMAINDER)
    ident = sub.add_parser("identity")
    ident.add_argument("--commandment", type=Path, required=True)
    ident.add_argument("--workspace", type=Path, required=True)
    ident.add_argument("--harness-file", action="append", required=True)
    ident.add_argument("--gpu-id", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            print(json.dumps(export(args)))
        elif args.command == "run-bound":
            print(json.dumps(run_bound(args)))
        else:
            print(json.dumps(identity(args)))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"FAMILY_TOOLS_ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
