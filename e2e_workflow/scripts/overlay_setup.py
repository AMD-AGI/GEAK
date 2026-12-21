#!/usr/bin/env python3
"""Build a reversible, COMPOUNDING overlay for an installed package — without editing site-packages.

Why not "copy a subtree + __init__.py onto PYTHONPATH": a regular package (one with __init__.py) on an
earlier path entry FULLY shadows the install — Python does not merge regular packages across path
entries, so every sibling submodule disappears and `import sglang` breaks. The correct, reversible
mechanism is a `sitecustomize.py` (auto-run by Python at interpreter startup, before anything imports
the target) that either (a) injects a PATCHED submodule file into sys.modules under its dotted name,
or (b) REBINDS one attribute of a real module, or of a class in it, when that module is first
imported (monkeypatch), or (c) installs a capture
hook, or (d) registers a deferred installer for a multi-seam package. All are driven by a manifest
so multiple overlays COMPOUND (each accepted kernel appends).

Layout produced:
    <overlay>/sitecustomize.py          # generic, manifest-driven (idempotent)
    <overlay>/_overlay_manifest.json    # modules, rebinds, captures, markers, installers
    <overlay>/_patched/<dotted>.py      # patched submodule sources (for module-inject entries)
    <overlay>/<impl files>              # copied impl modules (for rebind/capture entries)
Launch with:  PYTHONPATH=<overlay>:$PYTHONPATH

Commands:
  add-module    inject a patched submodule file in place of the installed one (whole-file source swap)
                --overlay O --module sglang.srt.layers.activation
                (--patched-file F  |  --patch D  [--src-file S])   # S defaults to the install's file
                If O already patches the module, D applies to that copy, and F is 3-way merged onto it
                (git merge-file) with S, then required, as F's base. A clash exits non-zero.
  add-rebind    rebind module:attr or module:Class.attr -> impl_module.impl_attr (single function/kernel
                swap; the default). Applied when the target module is first imported; a rebind that
                cannot be applied exits the process (code 70) instead of running the stock code.
                --overlay O --target sglang.srt.layers.activation:silu_and_mul
                --impl-module fast_act --impl-attr fast_silu_and_mul [--impl-file fast_act.py]
  add-capture   install a shape/IO capture hook on module:attr (uses capture_shapes.py)
                --overlay O --target sglang...:fn --out <task_dir> [--max 5] [--capture-file capture_shapes.py]
  add-marker    install a marker-only hook on one candidate seam (uses seam_trace.py)
                --overlay O --target sglang...:fn [--marker-file seam_trace.py]
  add-installer register a package's deferred import hooks (package files must already be in O)
                --overlay O --id NAME --module PACKAGE [--callable install]
                [--target MODULE:ATTR ...] [--kernel NAME ...]
  merge         compose complete overlays into a fresh directory, rejecting conflicting hooks/files
                --overlay NEW --from BASE --with INCOMING
  check         print where a module resolves from (run with the overlay on PYTHONPATH)
                --module sglang.srt.layers.activation [--path-only]
  Every add-* takes --from BASE to SEED a new overlay from an existing one, so a candidate overlay is
  "the live stack + ONE entry". Stacking by PYTHONPATH does NOT work: only the first sitecustomize on
  sys.path is imported, so a second overlay dir is silently dead. Use one composed directory.

Back-compat aliases: `monkeypatch` == add-rebind, `copy-subtree` == add-module (file granularity).
Stdlib only.
"""
import argparse, hashlib, importlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

SITECUSTOMIZE = r'''# Auto-generated reversible overlay (e2e_workflow). Drop this dir from PYTHONPATH to revert.
import json, os, sys, importlib, importlib.abc, importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAN = os.path.join(_HERE, "_overlay_manifest.json")
_EMPTY = {"modules": [], "rebinds": [], "markers": [], "captures": []}

# FORK-BOMB GUARD -- do not remove.
# The ROCm/HIP arch probes (rocm_agent_enumerator, rocminfo, offload-arch, hipconfig, ...) are
# themselves python scripts, and they inherit PYTHONPATH from whoever shells out to them. Installing
# an overlay whose hooks import a GPU library (e.g. `aiter`, which probes the arch at import) makes
# that child re-enter THIS file, import the library again, and shell out again -- an unbounded
# recursive process spawn that wedges the whole node (observed: 13.7k processes, load 590, every
# subsequent vLLM launch failing torch.distributed rendezvous with "2/8 clients joined").
# The overlay has no business running inside an arch probe, so no-op there.
_ARGV0 = (sys.argv[0] if sys.argv else "") or ""
_PROBES = {"rocm_agent_enumerator", "rocminfo", "offload-arch", "amdgpu-arch", "hipconfig", "hipcc",
           "hipinfo", "rocm-smi", "rocm_smi.py"}
if os.path.basename(_ARGV0) in _PROBES or os.path.abspath(_ARGV0 or ".").startswith(
        ("/opt/rocm", "/usr/local/rocm")):
    _m = dict(_EMPTY)
else:
    try:
        with open(_MAN) as _fh:
            _m = json.load(_fh)
    except Exception as _e:
        _m = dict(_EMPTY)

# (a) inject patched submodules under their dotted names, through the NORMAL import machinery.
#
# A meta_path FINDER, not an eager exec at interpreter start. Eager exec was wrong twice over:
#   * It executed the patched submodule BEFORE the interpreter had finished starting and before the
#     package's own __init__ ran, so the patched file's imports fired in a different ORDER than a real
#     import would have used. Library state that is built once at first-import (arch probes, tile/config
#     registries, JIT/codegen caches) then gets built from a different entry point. Observed on the
#     aiter FlyDSL MoE seam: the candidate leg (module entry -> eager exec) aborted inside the kernel
#     JIT compiler while the baseline leg (empty manifest -> no eager exec) compiled the same kernel.
#   * It left TWO live module objects for the same dotted name: the package __init__ later imported the
#     real submodule anyway, and any `from a.b import c` binding it made still pointed at the UNPATCHED
#     copy -- so part of the process silently kept calling the original code while the leg was labelled
#     "candidate". That corrupts both parity and speedup results.
# The finder claims the name at the moment something actually imports it: exactly one module object,
# created in the normal order, with the parent attribute bound by Python itself. With an EMPTY manifest
# the finder is still installed and simply claims nothing, so the baseline and candidate legs take
# BYTE-IDENTICAL startup paths -- which is what makes a two-leg timing comparison mean anything.
_MODS = {}
for _e in _m.get("modules", []):
    try:
        _MODS[_e["module"]] = os.path.join(_HERE, _e["file"])
    except Exception as _ex:
        sys.stderr.write("[overlay] bad module entry %r: %r\n" % (_e, _ex))


class _OverlayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, _name, _path=None, _target=None):
        _file = _MODS.get(_name)
        if _file is None:
            return None
        sys.stderr.write("[overlay] injected module %s <- %s\n" % (_name, _file))
        return importlib.util.spec_from_file_location(_name, _file)


sys.meta_path.insert(0, _OverlayFinder())
for _dotted in _MODS:
    if _dotted in sys.modules:   # imported before sitecustomize ran -> the overlay would be a no-op
        sys.stderr.write("[overlay] WARNING %s was already imported before the overlay finder\n" % _dotted)

# Manifest installers register deferred hooks without eagerly importing serving/GPU libraries.
# They run before rebinds, since a rebind can itself import a module the installer must observe.
for _e in _m.get("installers", []):
    try:
        _impl = importlib.import_module(_e["module"])
        getattr(_impl, _e.get("callable", "install"))()
        sys.stderr.write("[overlay] installed %s\n" % _e["id"])
    except Exception as _ex:
        sys.stderr.write("[overlay] installer FAILED %r: %r\n" % (_e, _ex))
        if _e.get("required", True):
            # CPython swallows sitecustomize exceptions and continues. A required installer
            # failure must not quietly turn a candidate into a stock-server measurement.
            sys.stderr.flush()
            os._exit(70)

# (b) rebind single attributes (monkeypatch).
# The target is `module:attr` or `module:Class.attr` -- a dotted path below the module, so a live class
# method (e.g. a model's `Attention.forward`) is rebound in place instead of through a stand-in module
# the server never calls. The rebind is applied right after the target module first executes, not by
# importing it here at interpreter start: an eager import at startup runs the serving stack's imports
# in a different order and from whatever sys.path the interpreter starts with (a task dir holding
# `unittest.py` then shadows the stdlib module the model import needs). A module that is already
# imported is rebound now. A rebind that cannot be applied stops the process: a candidate leg or server
# silently running the stock code would be measured and reported as the candidate.
def _rebind_apply(_e):
    try:
        _modname, _path = _e["target"].split(":", 1)
        _owner = sys.modules[_modname]
        _parts = _path.split(".")
        for _p in _parts[:-1]:
            _owner = getattr(_owner, _p)
        if not hasattr(_owner, _parts[-1]):
            raise AttributeError("%s has no attribute %r" % (_e["target"], _parts[-1]))
        _impl = importlib.import_module(_e["impl_module"])
        setattr(_owner, _parts[-1], getattr(_impl, _e["impl_attr"]))
        sys.stderr.write("[overlay] rebound %s -> %s.%s\n" % (_e["target"], _e["impl_module"], _e["impl_attr"]))
    except Exception as _ex:
        sys.stderr.write("[overlay] rebind FAILED %r: %r\n" % (_e, _ex))
        sys.stderr.flush()
        os._exit(70)


_REBINDS = {}
for _e in _m.get("rebinds", []):
    try:
        _REBINDS.setdefault(_e["target"].split(":", 1)[0], []).append(_e)
    except Exception as _ex:
        sys.stderr.write("[overlay] bad rebind entry %r: %r\n" % (_e, _ex))
        sys.stderr.flush()
        os._exit(70)


class _RebindLoader(importlib.abc.Loader):
    def __init__(self, loader, name):
        self._loader, self._name = loader, name

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        for _e in _REBINDS.pop(self._name, []):
            _rebind_apply(_e)

    def __getattr__(self, attr):
        return getattr(self._loader, attr)


class _RebindFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, _name, _path=None, _target=None):
        if _name not in _REBINDS:
            return None
        for _f in sys.meta_path:
            if _f is self or not hasattr(_f, "find_spec"):
                continue
            _spec = _f.find_spec(_name, _path, _target)
            if _spec is not None:
                break
        else:
            return None
        if _spec.loader is not None and hasattr(_spec.loader, "exec_module"):
            _spec.loader = _RebindLoader(_spec.loader, _name)
        return _spec


for _modname in list(_REBINDS):
    if _modname in sys.modules:
        for _e in _REBINDS.pop(_modname):
            _rebind_apply(_e)
if _REBINDS:
    sys.meta_path.insert(0, _RebindFinder())

# (c) capture hooks (shape/IO oracle recording) go on FIRST, so the capture wrapper is the innermost
# stand-in and is already bound before any marker install imports a module that does
# `from <capture target module> import <attr>` (which would otherwise alias the un-captured function).
for _e in _m.get("captures", []):
    try:
        import capture_shapes
        capture_shapes.install(_e["target"], _e["out"], int(_e.get("max", 5)))
    except Exception as _ex:
        sys.stderr.write("[overlay] capture install FAILED %r: %r\n" % (_e, _ex))

# (d) marker-only hooks used to compare every candidate seam in one trace.
for _e in _m.get("markers", []):
    try:
        import seam_trace
        seam_trace.install(_e["target"])
    except Exception as _ex:
        sys.stderr.write("[overlay] seam marker install FAILED %r: %r\n" % (_e, _ex))
'''


# The runtime before rebinds became deferred and dotted (`module:Class.attr`). Every generation is
# driven by the same manifest, so an overlay built by it is still accepted on merge and upgraded in place.
_PREV_REBIND_BLOCK = '# (b) rebind single attributes (monkeypatch).\nfor _e in _m.get("rebinds", []):\n    try:\n        _modname, _attr = _e["target"].split(":")\n        _t = importlib.import_module(_modname)\n        _impl = importlib.import_module(_e["impl_module"])\n        setattr(_t, _attr, getattr(_impl, _e["impl_attr"]))\n        sys.stderr.write("[overlay] rebound %s -> %s.%s\\n" % (_e["target"], _e["impl_module"], _e["impl_attr"]))\n    except Exception as _ex:\n        sys.stderr.write("[overlay] rebind FAILED %r: %r\\n" % (_e, _ex))\n\n'
_NEW_REBIND_BLOCK = '# (b) rebind single attributes (monkeypatch).\n# The target is `module:attr` or `module:Class.attr` -- a dotted path below the module, so a live class\n# method (e.g. a model\'s `Attention.forward`) is rebound in place instead of through a stand-in module\n# the server never calls. The rebind is applied right after the target module first executes, not by\n# importing it here at interpreter start: an eager import at startup runs the serving stack\'s imports\n# in a different order and from whatever sys.path the interpreter starts with (a task dir holding\n# `unittest.py` then shadows the stdlib module the model import needs). A module that is already\n# imported is rebound now. A rebind that cannot be applied stops the process: a candidate leg or server\n# silently running the stock code would be measured and reported as the candidate.\ndef _rebind_apply(_e):\n    try:\n        _modname, _path = _e["target"].split(":", 1)\n        _owner = sys.modules[_modname]\n        _parts = _path.split(".")\n        for _p in _parts[:-1]:\n            _owner = getattr(_owner, _p)\n        if not hasattr(_owner, _parts[-1]):\n            raise AttributeError("%s has no attribute %r" % (_e["target"], _parts[-1]))\n        _impl = importlib.import_module(_e["impl_module"])\n        setattr(_owner, _parts[-1], getattr(_impl, _e["impl_attr"]))\n        sys.stderr.write("[overlay] rebound %s -> %s.%s\\n" % (_e["target"], _e["impl_module"], _e["impl_attr"]))\n    except Exception as _ex:\n        sys.stderr.write("[overlay] rebind FAILED %r: %r\\n" % (_e, _ex))\n        sys.stderr.flush()\n        os._exit(70)\n\n\n_REBINDS = {}\nfor _e in _m.get("rebinds", []):\n    try:\n        _REBINDS.setdefault(_e["target"].split(":", 1)[0], []).append(_e)\n    except Exception as _ex:\n        sys.stderr.write("[overlay] bad rebind entry %r: %r\\n" % (_e, _ex))\n        sys.stderr.flush()\n        os._exit(70)\n\n\nclass _RebindLoader(importlib.abc.Loader):\n    def __init__(self, loader, name):\n        self._loader, self._name = loader, name\n\n    def create_module(self, spec):\n        return self._loader.create_module(spec)\n\n    def exec_module(self, module):\n        self._loader.exec_module(module)\n        for _e in _REBINDS.pop(self._name, []):\n            _rebind_apply(_e)\n\n    def __getattr__(self, attr):\n        return getattr(self._loader, attr)\n\n\nclass _RebindFinder(importlib.abc.MetaPathFinder):\n    def find_spec(self, _name, _path=None, _target=None):\n        if _name not in _REBINDS:\n            return None\n        for _f in sys.meta_path:\n            if _f is self or not hasattr(_f, "find_spec"):\n                continue\n            _spec = _f.find_spec(_name, _path, _target)\n            if _spec is not None:\n                break\n        else:\n            return None\n        if _spec.loader is not None and hasattr(_spec.loader, "exec_module"):\n            _spec.loader = _RebindLoader(_spec.loader, _name)\n        return _spec\n\n\nfor _modname in list(_REBINDS):\n    if _modname in sys.modules:\n        for _e in _REBINDS.pop(_modname):\n            _rebind_apply(_e)\nif _REBINDS:\n    sys.meta_path.insert(0, _RebindFinder())\n\n'
PREV_SITECUSTOMIZE = SITECUSTOMIZE.replace(_NEW_REBIND_BLOCK, _PREV_REBIND_BLOCK)

# Previous generic runtime, accepted when upgrading an existing manifest-based overlay.
_INSTALLER_START = "# Manifest installers register deferred hooks"
_INSTALLER_END = "# (b) rebind single attributes (monkeypatch)."
LEGACY_SITECUSTOMIZE = (PREV_SITECUSTOMIZE.split(_INSTALLER_START)[0]
                       + _INSTALLER_END + PREV_SITECUSTOMIZE.split(_INSTALLER_END)[1])
# Every generic runtime this tool has written. Any of them can be merged and is upgraded to the current one
# when an entry is added, so an overlay seeded from an older stack never keeps a runtime that cannot apply
# the entries it now carries (an old runtime would skip a `module:Class.attr` rebind).
KNOWN_SITECUSTOMIZE = (SITECUSTOMIZE, PREV_SITECUSTOMIZE, LEGACY_SITECUSTOMIZE)


def installer_module_manifest(overlay, manifest):
    """Expose real installer imports to consumers of the original modules/rebinds contract.

    The runtime imports these modules to register hooks. A package-tree hash in the manifest
    also lets older consumers fingerprint nested Python/HIP sources they do not know to scan.
    Return a new manifest; never modify the source overlay while packaging or merging it.
    """
    if not manifest.get("installers"):
        return manifest
    root = Path(overlay)
    result = dict(manifest)
    modules = [dict(entry) for entry in manifest.get("modules", [])]
    for installer in manifest["installers"]:
        name = installer["module"]
        if not isinstance(name, str) or not all(part.isidentifier() for part in name.split(".")):
            raise ValueError("invalid installer module: " + str(name))
        parts = name.split(".")
        stem = root.joinpath(*parts)
        source = stem / "__init__.py" if stem.is_dir() else stem.with_suffix(".py")
        if not source.is_file():
            raise ValueError("installer module source is missing: " + name)
        tree = root / parts[0]
        paths = []
        if tree.is_dir():
            if tree.is_symlink():
                raise ValueError("installer source symlinks must be materialized: " + str(tree))
            for directory, dirs, files in os.walk(tree):
                dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".torch_ext", ".git"))
                if any((Path(directory) / d).is_symlink() for d in dirs):
                    raise ValueError("installer directory symlinks must be materialized")
                paths.extend(Path(directory) / f for f in sorted(files) if not f.endswith(".pyc"))
        else:
            paths = [source]
        digest = hashlib.sha256()
        for path in sorted(paths):
            if path.is_symlink():
                raise ValueError("installer file symlinks must be materialized: " + str(path))
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        rel = source.relative_to(root).as_posix()
        matches = [entry for entry in modules if entry.get("module") == name]
        if len(matches) > 1 or (matches and matches[0].get("file") != rel):
            raise ValueError("conflicting installer module entry: " + name)
        if matches:
            entry = matches[0]
        else:
            entry = {"module": name, "file": rel}
            modules.append(entry)
        entry["installer_source_sha256"] = digest.hexdigest()
    result["modules"] = modules
    return result


def cmd_add_installer(a):
    """Register a source package's deferred installer; its files already live in the overlay."""
    man = _ensure_overlay(a.overlay, getattr(a, "base", ""))
    runtime = os.path.join(a.overlay, "sitecustomize.py")
    with open(runtime) as handle:
        if handle.read() not in KNOWN_SITECUSTOMIZE:
            raise SystemExit("cannot add an installer to a custom sitecustomize; preserve its hooks first")
    m = _load_man(man)
    entry = {"id": a.id, "module": a.module, "callable": a.callable,
             "required": True, "targets": a.target, "kernels": a.kernel}
    old = [e for e in m.get("installers", []) if e.get("id") == a.id]
    if old and old != [entry]:
        raise SystemExit("installer id already has a different definition: " + a.id)
    if not old:
        m.setdefault("installers", []).append(entry)
    _save_man(man, installer_module_manifest(a.overlay, m))
    with open(runtime, "w") as handle:
        handle.write(SITECUSTOMIZE)
    print("OVERLAY_DIR=" + a.overlay)


def _targets_overlap(left, right):
    left_module, _, left_attr = left.partition(":")
    right_module, _, right_attr = right.partition(":")
    if left_module == right_module:
        return (not left_attr or not right_attr or left_attr == right_attr
                or left_attr.startswith(right_attr + ".") or right_attr.startswith(left_attr + "."))
    return ((not left_attr and right_module.startswith(left_module + "."))
            or (not right_attr and left_module.startswith(right_module + ".")))


def merge_overlays(output, sources):
    """Build a fresh overlay without changing its inputs or silently replacing an existing hook."""
    output = os.path.abspath(output)
    if os.path.exists(output) and (not os.path.isdir(output) or os.listdir(output)):
        raise ValueError("merge output must be absent or empty: " + output)
    kinds = {"modules": "module", "rebinds": "target", "captures": "target",
             "markers": "target", "installers": "id"}
    merged, files, targets = {}, {}, {}
    for source in sources:
        if not source:
            continue
        source = os.path.abspath(source)
        if source == output or os.path.commonpath((source, output)) in (source, output):
            raise ValueError("merge inputs and output must not contain one another")
        with open(os.path.join(source, "_overlay_manifest.json")) as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict):
            raise ValueError("overlay manifest must be an object: " + source)
        with open(os.path.join(source, "sitecustomize.py")) as handle:
            if handle.read() not in KNOWN_SITECUSTOMIZE:
                raise ValueError("custom sitecustomize cannot be merged automatically: " + source)
        manifest = installer_module_manifest(source, manifest)
        for kind, entries in manifest.items():
            if kind not in kinds:
                if kind in merged and merged[kind] != entries:
                    raise ValueError("conflicting manifest metadata: " + kind)
                merged[kind] = entries
                continue
            index = {e[kinds[kind]]: e for e in merged.get(kind, [])}
            for entry in entries:
                key = entry[kinds[kind]]
                if key in index and index[key] != entry:
                    raise ValueError("conflicting overlay entry: " + kind + ":" + key)
                index[key] = entry
                # Installers declare the serving sites they own so another overlay cannot
                # overwrite them by introducing a rebind or whole-module replacement.
                sites = entry.get("targets", []) if kind == "installers" else (
                    [key] if kind in ("modules", "rebinds") else [])
                owner = (kind, key)
                for site in sites:
                    for previous, prev_owner in targets.items():
                        if _targets_overlap(site, previous) and prev_owner != owner:
                            raise ValueError("conflicting overlay target: " + site)
                    targets[site] = owner
            merged[kind] = list(index.values())
        for root, dirs, names in os.walk(source):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".torch_ext", ".git"))
            if any(os.path.islink(os.path.join(root, d)) for d in dirs):
                raise ValueError("overlay directory symlinks must be materialized before merge")
            for name in sorted(names):
                path = os.path.join(root, name)
                rel = os.path.relpath(path, source)
                if rel in ("sitecustomize.py", "_overlay_manifest.json") or name.endswith(".pyc"):
                    continue
                if os.path.islink(path):
                    raise ValueError("overlay file symlinks must be materialized before merge: " + rel)
                if rel in files:
                    with open(files[rel], "rb") as old, open(path, "rb") as new:
                        if old.read() != new.read():
                            raise ValueError("conflicting overlay source file: " + rel)
                files[rel] = path
    parent = os.path.dirname(output)
    os.makedirs(parent, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".overlay_merge_", dir=parent)
    try:
        for rel, source in files.items():
            dest = os.path.join(staging, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(source, dest)
        with open(os.path.join(staging, "_overlay_manifest.json"), "w") as handle:
            json.dump(merged, handle, indent=2)
        with open(os.path.join(staging, "sitecustomize.py"), "w") as handle:
            handle.write(SITECUSTOMIZE)
        os.replace(staging, output)
    finally:
        if os.path.isdir(staging):
            shutil.rmtree(staging)
    return output


def cmd_merge(a):
    try:
        print("OVERLAY_DIR=" + merge_overlays(a.overlay, [a.base, a.incoming]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error))


def module_file(dotted):
    """Absolute path of the installed file backing a dotted module name."""
    spec = importlib.util.find_spec(dotted)
    if not spec or not spec.origin or spec.origin == "namespace":
        raise SystemExit(f"cannot find a file for module {dotted}")
    return spec.origin


def _ensure_overlay(overlay, base=""):
    # Two overlay dirs on PYTHONPATH do NOT compound (only the first sitecustomize is imported), so
    # --from BASE stacks by seeding a copy.
    if base and not os.path.exists(os.path.join(overlay, "_overlay_manifest.json")):
        if os.path.isdir(base):
            shutil.copytree(base, overlay, dirs_exist_ok=True)
    os.makedirs(overlay, exist_ok=True)
    sc = os.path.join(overlay, "sitecustomize.py")
    if os.path.exists(sc):
        with open(sc) as fh:
            current = fh.read()
        if current != SITECUSTOMIZE and current in KNOWN_SITECUSTOMIZE:
            with open(sc, "w") as fh:
                fh.write(SITECUSTOMIZE)
    else:
        with open(sc, "w") as fh:
            fh.write(SITECUSTOMIZE)
    man = os.path.join(overlay, "_overlay_manifest.json")
    if not os.path.exists(man):
        with open(man, "w") as fh:
            json.dump({"modules": [], "rebinds": [], "markers": [], "captures": []}, fh, indent=2)
    return man


def _load_man(man):
    with open(man) as fh:
        return json.load(fh)


def _save_man(man, m):
    with open(man, "w") as fh:
        json.dump(m, fh, indent=2)


def _try_apply(patch, target_file=None, errors=None):
    """Apply a unified diff to target_file: GNU patch, then git apply. Why each attempt failed goes
    to `errors`.

    A failed attempt is undone: GNU patch writes the hunks that apply and exits 1. One that exits 0
    counts only if it changed the file: from inside a git work tree, git apply can skip a path outside
    it and exit 0."""
    errors = [] if errors is None else errors
    if not target_file:
        return False
    before = _read(target_file)
    for args in (["patch", target_file, "-i", patch],
                 ["git", "apply", "--unsafe-paths", f"--directory={os.path.dirname(target_file)}", patch]):
        try:
            r = subprocess.run(args, capture_output=True, text=True)
        except FileNotFoundError:
            errors.append(f"{args[0]}: not installed")
            continue
        for leftover in (target_file + ".orig", target_file + ".rej"):
            if os.path.exists(leftover):
                os.remove(leftover)
        if r.returncode == 0 and _read(target_file) != before:
            return True
        output = (r.stdout + r.stderr).replace("saving rejects to file", "rejects removed:")
        errors.append(f"{args[0]} exited 0 but left the file unchanged" if r.returncode == 0 else
                      f"{args[0]} exit {r.returncode}: " + " ".join(output.split())[-300:])
        with open(target_file, "wb") as fh:
            fh.write(before)
    return False


def _read(path):
    with open(path, "rb") as fh:
        return fh.read()


def _merge_onto(dst, a):
    """3-way merge --patched-file onto this overlay's existing copy, --src-file as the base."""
    if not os.path.isfile(a.src_file):
        raise SystemExit(f"{dst} already exists: --src-file must name the file {a.patched_file} was built from")
    if _read(a.src_file) == _read(dst):     # built from this very copy: take it as it is
        shutil.copy2(a.patched_file, dst)
        return
    try:
        merge = subprocess.run(["git", "merge-file", "-p", "-q", dst, a.src_file, a.patched_file],
                               capture_output=True)
    except FileNotFoundError:
        raise SystemExit(f"cannot merge {a.patched_file} onto {dst}: needs git (git merge-file). "
                         "The copy is unchanged.")
    # git merge-file exits with the number of conflicts (1..127), and negative (255) on an error.
    if not 0 <= merge.returncode < 128:
        raise SystemExit(f"cannot merge {a.patched_file} onto {dst}: git merge-file failed "
                         f"({merge.returncode}): {merge.stderr.decode(errors='replace').strip()}. "
                         "The copy is unchanged.")
    if merge.returncode != 0:
        raise SystemExit(f"cannot merge {a.patched_file} onto {dst}: both change the same lines of "
                         f"{a.src_file}. The copy is unchanged.")
    with open(dst, "wb") as fh:
        fh.write(merge.stdout)


def cmd_add_module(a):
    man = _ensure_overlay(a.overlay, getattr(a, "base", ""))
    patched_dir = os.path.join(a.overlay, "_patched")
    os.makedirs(patched_dir, exist_ok=True)
    dst = os.path.join(patched_dir, a.module + ".py")
    m = _load_man(man)
    # A copy the manifest lists holds an earlier accepted edit of this module: build on it, never
    # replace it. An unlisted one (left by a failed attempt) is loaded by nothing: start over.
    accepted = os.path.exists(dst) and any(e["module"] == a.module for e in m.get("modules", []))
    if a.patched_file and accepted:
        _merge_onto(dst, a)
    elif a.patched_file:
        shutil.copy2(a.patched_file, dst)
    elif accepted and not a.patch:
        raise SystemExit(f"{dst} already holds an accepted edit of {a.module}: give --patch or "
                         "--patched-file to build on it. The copy is unchanged.")
    else:
        if not accepted:
            shutil.copy2(a.src_file or module_file(a.module), dst)
        errors = []
        if a.patch and not _try_apply(a.patch, target_file=dst, errors=errors):
            raise SystemExit(f"failed to apply patch {a.patch} to {dst}: " + "; ".join(errors))
    m["modules"] = [e for e in m.get("modules", []) if e["module"] != a.module]
    m["modules"].append({"module": a.module, "file": os.path.join("_patched", a.module + ".py")})
    _save_man(man, m)
    print(f"OVERLAY_DIR={a.overlay}")
    print(f"add-module {a.module} -> {dst}")
    print(f"launch with: PYTHONPATH={a.overlay}:$PYTHONPATH")


def cmd_add_rebind(a):
    man = _ensure_overlay(a.overlay, getattr(a, "base", ""))
    if a.impl_file:
        shutil.copy2(a.impl_file, os.path.join(a.overlay, os.path.basename(a.impl_file)))
    m = _load_man(man)
    m["rebinds"] = [e for e in m.get("rebinds", []) if e["target"] != a.target]
    m["rebinds"].append({"target": a.target, "impl_module": a.impl_module, "impl_attr": a.impl_attr})
    _save_man(man, m)
    print(f"OVERLAY_DIR={a.overlay}")
    print(f"add-rebind {a.target} -> {a.impl_module}.{a.impl_attr}")
    print(f"launch with: PYTHONPATH={a.overlay}:$PYTHONPATH")


def cmd_add_capture(a):
    man = _ensure_overlay(a.overlay, getattr(a, "base", ""))
    cap = a.capture_file or os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_shapes.py")
    shutil.copy2(cap, os.path.join(a.overlay, "capture_shapes.py"))
    m = _load_man(man)
    m["captures"] = [e for e in m.get("captures", []) if e["target"] != a.target]
    m["captures"].append({"target": a.target, "out": a.out, "max": a.max})
    _save_man(man, m)
    print(f"OVERLAY_DIR={a.overlay}")
    print(f"add-capture {a.target} -> {a.out}")
    print(f"launch with: PYTHONPATH={a.overlay}:$PYTHONPATH")


def cmd_add_marker(a):
    man = _ensure_overlay(a.overlay, getattr(a, "base", ""))
    marker = a.marker_file or os.path.join(os.path.dirname(os.path.abspath(__file__)), "seam_trace.py")
    shutil.copy2(marker, os.path.join(a.overlay, "seam_trace.py"))
    m = _load_man(man)
    m["markers"] = [e for e in m.get("markers", []) if e["target"] != a.target]
    m["markers"].append({"target": a.target})
    _save_man(man, m)
    print(f"OVERLAY_DIR={a.overlay}")
    print(f"add-marker {a.target}")
    print(f"launch with: PYTHONPATH={a.overlay}:$PYTHONPATH")


def cmd_check(a):
    f = module_file(a.module)
    if getattr(a, "path_only", False):
        print(f)
        return
    print(f"{a.module} -> {f}")
    print("OVERLAY_ACTIVE" if os.sep + "_patched" + os.sep in f else
          ("INJECTED" if f.endswith(a.module + ".py") else "INSTALL (overlay not shadowing this module)"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("add-module", "copy-subtree"):
        p = sub.add_parser(name)
        p.add_argument("--overlay", required=True)
        p.add_argument("--module", help="dotted module name to replace, e.g. sglang.srt.layers.activation")
        # back-compat: copy-subtree used --package/--subpath; accept and convert.
        p.add_argument("--package", default="")
        p.add_argument("--subpath", default="")
        p.add_argument("--patched-file", default="")
        p.add_argument("--src-file", default="")
        p.add_argument("--patch", default="")
        p.add_argument("--from", dest="base", default="", help="seed the overlay from this existing overlay dir")
        p.set_defaults(func=_dispatch_add_module)

    for name in ("add-rebind", "monkeypatch"):
        p = sub.add_parser(name)
        p.add_argument("--overlay", required=True)
        p.add_argument("--target", required=True, help="module:attr or module:Class.attr to rebind")
        p.add_argument("--impl-module", required=True, dest="impl_module")
        p.add_argument("--impl-attr", required=True, dest="impl_attr")
        p.add_argument("--impl-file", default="", dest="impl_file")
        p.add_argument("--from", dest="base", default="", help="seed the overlay from this existing overlay dir")
        p.set_defaults(func=cmd_add_rebind)

    p = sub.add_parser("add-capture")
    p.add_argument("--overlay", required=True)
    p.add_argument("--target", required=True, help="module:attr to hook")
    p.add_argument("--out", required=True, help="task dir to flush reference_io.pt + meta.json into")
    p.add_argument("--max", type=int, default=5)
    p.add_argument("--capture-file", default="", dest="capture_file")
    p.add_argument("--from", dest="base", default="", help="seed the overlay from this existing overlay dir")
    p.set_defaults(func=cmd_add_capture)

    p = sub.add_parser("add-marker")
    p.add_argument("--overlay", required=True)
    p.add_argument("--target", required=True, help="module:attr to mark without capturing I/O")
    p.add_argument("--marker-file", default="", dest="marker_file")
    p.add_argument("--from", dest="base", default="", help="seed the overlay from this existing overlay dir")
    p.set_defaults(func=cmd_add_marker)

    p = sub.add_parser("check")
    p.add_argument("--module", required=True)
    p.add_argument("--path-only", action="store_true", dest="path_only")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("add-installer")
    p.add_argument("--overlay", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--module", required=True)
    p.add_argument("--callable", default="install")
    p.add_argument("--target", action="append", default=[])
    p.add_argument("--kernel", action="append", default=[])
    p.add_argument("--from", dest="base", default="")
    p.set_defaults(func=cmd_add_installer)

    p = sub.add_parser("merge")
    p.add_argument("--overlay", required=True)
    p.add_argument("--from", dest="base", default="")
    p.add_argument("--with", dest="incoming", required=True)
    p.set_defaults(func=cmd_merge)

    a = ap.parse_args()
    a.func(a)


def _dispatch_add_module(a):
    # Convert legacy copy-subtree --package/--subpath into a dotted --module if needed.
    if not a.module and a.package and a.subpath:
        sub = a.subpath[:-3] if a.subpath.endswith(".py") else a.subpath
        a.module = a.package + "." + sub.replace(os.sep, ".")
    if not a.module:
        raise SystemExit("add-module requires --module (or legacy --package + --subpath)")
    cmd_add_module(a)


if __name__ == "__main__":
    main()
