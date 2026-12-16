#!/usr/bin/env python3
"""Probe the installed framework's interfaces against a Freeze harness tree; write ``probe.json`` (fw_port A,
DESIGN.md §1.2, schema ``mk.probe/1``). Run it INSIDE the image.

    fw_probe.py static [--framework vllm|sglang] [--scripts DIR] [--task T] [--preset P.args] [--target mod:Class]
                       [--framework-src DIR] [--out probe.json]
    fw_probe.py decode --task T [--out probe.json]          # GPU: one decode step of the prefix model (fw_probe_decode)

``--scripts``: the harness tree probed (default: this file's directory; any tree works, e.g. a pre-port snapshot:
its own READS dicts, imports and capture command are what gets checked). The probing code itself (this file,
``fw_detect``, the shims' capability detectors) always comes from this file's tree.

static sections: ``detected`` (fw_detect), ``inventory`` (framework_reads.check of the probed tree: READS names +
every framework import), ``capture_cli`` (framework_compat.capture_cli: the probed tree's capture-server command
parsed by the installed launcher), ``cli`` (each flag the probed harness itself injects, parsed alone),
``call_keywords`` (keyword arguments the probed harness passes to framework callables vs their signatures),
``config_fields`` (SGLang: harness-set ServerArgs keys vs the installed fields), ``process`` (Python, PYTHONSAFEPATH,
framework ``python -m`` children, task files shadowing stdlib modules, the probed leg env), ``layer`` (target class +
forward signature), ``backends``, ``capabilities`` (the shim's CAPS), ``verdict``. ``detected`` and ``backends``
are also recorded under framework_compat's env_report.json names (``backend`` / ``backend_version`` /
``framework_version`` / ``rocm_version`` / ``flydsl_version`` in ``detected``; top-level ``available_backends`` /
``absent_backends``): see ``env_report_detected`` / ``env_report_backends``.

Record only: nothing here changes a Freeze. Exit 0 = verdict ok, 3 = degrade, 4 = block, 5 = inconclusive (this
environment cannot import / configure the framework: no GPU visible; run the probe where the Freeze runs),
1 = probe error.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "mk.probe/1"
PACKAGE = {"vllm": "vllm", "sglang": "sglang"}
SHIM = {"vllm": "fw_vllm", "sglang": "fw_sglang"}
# ServerArgs keys a pre-registry SGLang harness sets itself when no tree-specific list is found (cases_sglang)
SGL_HARNESS_KEYS = ("model_path", "tp_size", "load_format", "skip_server_warmup", "json_model_override_args",
                    "max_total_tokens", "max_running_requests")
_SPAWN_RE = re.compile(r"sys\.executable\s*,\s*[\"']-m[\"']")
# errors that say THIS environment cannot import / configure the framework (no GPU visible), not that a name is
# missing: a static probe in a CPU-only container reports them as ``inconclusive``; run it where the Freeze runs.
ENV_ERRORS = re.compile(r"No gfx arch found|Failed to infer device type|No HIP GPUs are available|"
                        r"no ROCm-capable device|Found no NVIDIA driver|amdsmi")


def _here():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)


def _short(exc):
    return f"{type(exc).__name__}: {str(exc)[:400]}"


def _load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------------------
# probed-tree checks (subprocess: the probed tree first on sys.path)
# ---------------------------------------------------------------------------------------------------------------

def _imported_names(tree, package):
    """{local name: (module, attr)} of ``from <package>... import x [as y]`` and ``import <package>.m as y``."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == package \
                and not node.level:
            for a in node.names:
                out[a.asname or a.name] = (node.module, a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == package and a.asname:
                    out[a.asname] = (a.name, "")
    return out


def call_keywords(scripts, package, files=None, import_module=importlib.import_module):
    """Keyword arguments the harness passes to framework callables it imported by name (``f(x, k=...)``,
    ``Cls(k=...)``, ``Cls.method(k=...)`` through the imported class) that the installed callable does not take
    (no such parameter and no ``**kwargs``): ``[{file, line, call, keyword, params}]``. Positional arity is not
    checked (default values make it ambiguous)."""
    files = files or sorted(f for f in os.listdir(scripts) if f.endswith(".py"))
    bad, seen = [], {}
    for f in files:
        path = os.path.join(scripts, f)
        try:
            with open(path) as fh:
                tree = ast.parse(fh.read(), filename=path)
        except (OSError, SyntaxError):
            continue
        names = _imported_names(tree, package)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.keywords:
                continue
            fn = node.func
            chain = []
            while isinstance(fn, ast.Attribute):
                chain.insert(0, fn.attr)
                fn = fn.value
            if not isinstance(fn, ast.Name) or fn.id not in names:
                continue
            mod, attr = names[fn.id]
            dotted = ".".join(([attr] if attr else []) + chain)
            key = (mod, dotted)
            if key not in seen:
                seen[key] = _signature_of(mod, dotted, import_module)
            sig = seen[key]
            if sig is None:
                continue
            params, var_kw = sig
            for kw in node.keywords:
                if kw.arg and not var_kw and kw.arg not in params:
                    bad.append({"file": f, "line": node.lineno, "call": f"{mod}:{dotted}", "keyword": kw.arg,
                                "params": params})
    return bad


def _signature_of(mod, dotted, import_module):
    try:
        obj = import_module(mod)
        for part in [p for p in dotted.split(".") if p]:
            obj = getattr(obj, part)
        sig = inspect.signature(obj)
    except Exception:  # noqa: BLE001  (missing names are inventory's job)
        return None
    ps = [p.name for p in sig.parameters.values()]
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    return ps, var_kw


def _server_args_keys(scripts):
    """Keyword names of every ``ServerArgs(...)`` call in the probed tree's SGLang files (+ the fixed harness keys)."""
    keys = set(SGL_HARNESS_KEYS)
    for f in ("cases_sglang.py", "prefix_live_sglang.py"):
        try:
            with open(os.path.join(scripts, f)) as fh:
                tree = ast.parse(fh.read())
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "ServerArgs":
                keys |= {k.arg for k in node.keywords if k.arg}
    return sorted(keys)


def _vendored_stems(scripts):
    """Module names a task vendored by the probed tree's task_scaffold puts in the task dir (its cwd)."""
    stems = set()
    try:
        import frameworks as F
        for fw in getattr(F, "REGISTRY", {}).values():
            stems |= {os.path.splitext(x)[0] for x in fw.own_files}
        for attr in ("LITE_OWN_FILES", "PREFIX_OWN_FILES", "SGLANG_PREFIX_OWN_FILES"):
            stems |= {os.path.splitext(x)[0] for x in getattr(F, attr, ())}
    except Exception:  # noqa: BLE001
        pass
    try:
        with open(os.path.join(scripts, "task_scaffold.py")) as fh:
            text = fh.read()
        if "UNITTEST_SHIM" in text:
            stems.add("unittest")
        stems |= set(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)\.py"', text))
    except OSError:
        pass
    return sorted(stems)


def tree_checks(framework, scripts, deployed):
    """The probed-tree part (run with ``scripts`` first on sys.path)."""
    out = {}
    try:
        if os.path.exists(os.path.join(scripts, "framework_reads.py")):
            import framework_reads as FR
        else:
            FR = _load_path("framework_reads", os.path.join(HERE, "framework_reads.py"))
        out["inventory"] = FR.check(framework, scripts)
        out["inventory"]["reads_source"] = "probed tree" if FR.__file__.startswith(scripts) else "fw_probe tree"
    except Exception as exc:  # noqa: BLE001
        out["inventory"] = {"ok": False, "error": _short(exc), "missing": [], "imports_missing": []}
    try:
        FC = _load_path("_fwp_framework_compat", os.path.join(HERE, "framework_compat.py"))
        out["capture_cli"] = FC.capture_cli(framework, list(deployed))
    except Exception as exc:  # noqa: BLE001
        out["capture_cli"] = {"ok": False, "error": _short(exc)}
    out["cli"] = harness_flags(framework, deployed)
    try:
        out["call_keywords"] = call_keywords(scripts, PACKAGE[framework])
    except Exception as exc:  # noqa: BLE001
        out["call_keywords"] = [{"error": _short(exc)}]
    if framework == "sglang":
        out["server_args_keys"] = _server_args_keys(scripts)
    try:
        with open(os.path.join(scripts, "mp_harness.py")) as fh:
            out["leg_env_safe_path"] = "PYTHONSAFEPATH" in fh.read()
    except OSError:
        out["leg_env_safe_path"] = None
    out["vendored_stems"] = _vendored_stems(scripts)
    return out


def harness_flags(framework, deployed):
    """``{flags: {flag: {accepted, message}}}``: each flag the probed harness adds to the capture-server command
    (not the deployed ones), parsed ALONE by the installed launcher's parser."""
    import contextlib
    import io
    try:
        import frameworks as F
        if framework == "sglang":
            cmd = F.sglang_serve_command("/model", 4, 30000, list(deployed), 4096)
        else:
            cmd = F.serve_command("/model", 4, 8000, list(deployed), 4096)
    except SystemExit as exc:
        return {"error": f"building the capture command exited {exc.code}"}
    except Exception as exc:  # noqa: BLE001
        return {"error": _short(exc)}
    start = cmd.index("--model-path") if "--model-path" in cmd else (3 if cmd[:2] == ["vllm", "serve"] else 0)
    flags = [c for c in cmd[start:] if c.startswith("-") and c not in deployed]
    res = {"command": cmd, "flags": {}}
    if framework != "sglang":
        return res          # vLLM: the whole command is parsed by capture_cli (one parser, no removed-flag actions)
    _here_fallback()
    import fw_sglang as S
    try:
        parser = S._parser()
    except Exception as exc:  # noqa: BLE001
        res["error"] = _short(exc)
        return res
    for fl in flags:
        argv = ["--model-path", "/nonexistent", fl]
        i = cmd.index(fl)
        if i + 1 < len(cmd) and not cmd[i + 1].startswith("-") and fl not in S.LEGACY_EAGER + S.PHASE_EAGER:
            argv.append(cmd[i + 1])
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                _, unknown = parser.parse_known_args(argv)
            ok, msg = not unknown, (f"unknown {unknown}" if unknown else "")
        except SystemExit:
            ok, msg = False, (err.getvalue().strip().splitlines() or [""])[-1]
        res["flags"][fl] = {"accepted": ok, "message": msg}
    return res


def _here_fallback():
    """Make this tree's own modules (fw_sglang ...) importable after the probed tree."""
    if HERE not in sys.path:
        sys.path.append(HERE)


def run_tree_checks(framework, scripts, deployed, timeout=900):
    """``tree_checks`` in a fresh interpreter with ``scripts`` first on sys.path."""
    cmd = [sys.executable, os.path.abspath(__file__), "_tree", "--framework", framework, "--scripts", scripts,
           "--deployed-json", json.dumps(list(deployed))]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd="/")
    except subprocess.TimeoutExpired:
        return {"error": f"probed-tree checks timed out after {timeout} s"}
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("FW_PROBE_TREE: ")]
    if not lines:
        return {"error": f"probed-tree checks exited {r.returncode}: {(r.stderr or '')[-1500:]}"}
    return json.loads(lines[-1][len("FW_PROBE_TREE: "):])


# ---------------------------------------------------------------------------------------------------------------
# installed-framework checks (this process)
# ---------------------------------------------------------------------------------------------------------------

def spawns_module_children(framework):
    """Files of the installed framework that start ``sys.executable -m ...`` children (they inherit the caller's
    cwd: a task dir with a module named like a stdlib module shadows it there when PYTHONSAFEPATH is off)."""
    spec = importlib.util.find_spec(PACKAGE[framework])
    roots = list(spec.submodule_search_locations or []) if spec else []
    hits = []
    for root in roots:
        for dp, _dn, fns in os.walk(root):
            for fn in fns:
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dp, fn)
                try:
                    with open(p, errors="replace") as fh:
                        if _SPAWN_RE.search(fh.read()):
                            hits.append(os.path.relpath(p, os.path.dirname(root)))
                except OSError:
                    continue
    return sorted(hits)


def process_section(framework, tree):
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    shadow = sorted(set(tree.get("vendored_stems") or ()) & stdlib)
    try:
        spawners = spawns_module_children(framework)
    except Exception as exc:  # noqa: BLE001
        spawners = [f"error: {_short(exc)}"]
    safe_supported = hasattr(sys.flags, "safe_path")       # PYTHONSAFEPATH support (3.11+), probed, not dated
    rec = {"python": platform.python_version(), "safe_path_supported": safe_supported,
           "spawns_module_children": spawners[:20], "spawns_module_children_n": len(spawners),
           "task_shadows_stdlib": shadow, "leg_env_safe_path": tree.get("leg_env_safe_path"), "hazards": []}
    if shadow and spawners and not tree.get("leg_env_safe_path"):
        rec["hazards"].append({
            "id": "cwd_shadows_stdlib",
            "detail": (f"the task dir vendors {shadow} (stdlib names) and {framework} starts `python -m` children "
                       f"({len(spawners)} files, e.g. {spawners[0]}) that inherit the rank's cwd = the task dir; the "
                       "probed harness legs do not set PYTHONSAFEPATH" +
                       ("" if safe_supported else " (and this Python < 3.11 ignores PYTHONSAFEPATH)"))})
    return rec


def config_fields(framework, tree):
    if framework != "sglang":
        return None
    _here()
    import fw_sglang as S
    try:
        kind, fields = S.server_args_fields()
    except Exception as exc:  # noqa: BLE001
        return {"error": _short(exc)}
    want = tree.get("server_args_keys") or []
    return {"class": "ServerArgs", "kind": kind, "count": len(fields or []),
            "harness_keys": want, "harness_keys_missing": sorted(set(want) - set(fields or []))}


def layer_section(target):
    if not target:
        return None
    mod, _, cls = target.partition(":")
    cls = cls.split(".")[0]           # meta.target_callable may name the method (mod:Class.forward)
    rec = {"target": target, "importable": False}
    try:
        obj = getattr(importlib.import_module(mod), cls)
        rec["importable"] = True
        fwd = getattr(obj, "forward", None)
        rec["forward"] = [p for p in inspect.signature(fwd).parameters] if fwd else None
        rec["mro"] = [f"{k.__module__}:{k.__qualname__}" for k in obj.__mro__[:6]]
    except Exception as exc:  # noqa: BLE001
        rec["error"] = _short(exc)
    return rec


def backends_section():
    out = {}
    for name in ("aiter", "triton", "flydsl"):
        try:
            importlib.import_module(name)
            out[name] = {"ok": True}
        except Exception as exc:  # noqa: BLE001
            out[name] = {"ok": False, "error": _short(exc)}
    try:
        from aiter.ops.flydsl import is_flydsl_available   # noqa: PLC0415  (GEAK preflight rule)
        out["flydsl"]["available"] = bool(is_flydsl_available())
    except Exception as exc:  # noqa: BLE001
        out["flydsl"].setdefault("available_error", _short(exc))
    return out


# probe.json -> env_report.json (framework_compat, U3.3: the e2e preflight's field names). Where this probe records
# the same thing, it also records it under the env_report name (DESIGN.md §1.3; record only):
#   detected.name -> backend; detected.version -> backend_version, framework_version; frameworks.hip_version()
#   major.minor -> rocm_version; the top-level flydsl dist (backends.flydsl.ok) -> flydsl_version;
#   backends.{aiter,triton}.ok, backends.flydsl.available (aiter.ops.flydsl.is_flydsl_available(): the e2e meaning
#   of "flydsl"), hipblaslt-bench / ckProfiler on PATH -> available_backends / absent_backends {probe, remedy,
#   mandated_by}. image_digest, src_commit, src_commit_source, packages, python already have the env_report names.
ENV_BACKENDS = ("aiter", "triton", "flydsl", "hipblaslt", "ck")     # framework_compat.OPTIONAL_BACKENDS
_ENV_EXES = {"hipblaslt": "hipblaslt-bench", "ck": "ckProfiler"}


def _compat():
    return _load_path("_fwp_framework_compat", os.path.join(HERE, "framework_compat.py"))


def env_report_detected(det, hip=None, flydsl=None):
    """The env_report-named fields of a detection record (``hip``: ``frameworks.hip_version()``; ``flydsl``: the
    top-level flydsl dist version), merged into ``detected`` by :func:`static`."""
    hip = str(hip or "")
    return {"backend": str(det.get("name") or ""), "backend_version": str(det.get("version") or ""),
            "framework_version": str(det.get("version") or ""),
            "rocm_version": ".".join(hip.split(".")[:2]) if hip else "", "flydsl_version": flydsl or None}


def env_report_backends(backends, which=None):
    """``(available_backends, absent_backends)`` in env_report's form from :func:`backends_section` (+ the two
    command-line tools e2e probes), same backend names and the same flydsl meaning."""
    import shutil
    which = which or shutil.which
    try:
        remedy = dict(_compat().REMEDY)
    except Exception:  # noqa: BLE001
        remedy = {}
    avail, absent = [], {}
    for b in ENV_BACKENDS:
        rec = (backends or {}).get(b) or {}
        if b in _ENV_EXES:
            path = which(_ENV_EXES[b])
            ok, how = bool(path), f"command -v {_ENV_EXES[b]} -> {path or 'not found'}"
        elif b == "flydsl":
            ok = bool(rec.get("available"))
            how = (f"aiter.ops.flydsl.is_flydsl_available() -> {ok}" if "available" in rec
                   else f"import aiter.ops.flydsl -> {rec.get('available_error') or 'not probed'}")
        else:
            ok = bool(rec.get("ok"))
            how = f"import {b} ok" if ok else f"import {b} -> {rec.get('error') or 'not probed'}"
        if ok:
            avail.append(b)
        else:
            absent[b] = {"probe": how, "remedy": remedy.get(b, ""), "mandated_by": ""}
    return avail, absent


def capabilities(framework):
    """The capability vector of the framework's shim (``frameworks.shim_of``: the registry's ``shim_module``)."""
    _here()
    import ut_contract as UC
    try:
        import frameworks as F
        name, shim = F.get(framework).shim_module, F.shim_of(framework)
    except Exception:  # noqa: BLE001  (a registry without shim_module: this tree's shim by name)
        name = SHIM[framework]
        shim = importlib.import_module(name)
    return UC.evaluate(name, shim.CAPS)


def verdict(rec):
    """``{status: ok|degrade|inconclusive|block, missing, unknown_interfaces, hazards, reasons}``. block: a name / import the
    harness needs is missing, the launcher rejects the capture command or a harness flag, a harness keyword is not
    taken, a harness ServerArgs key is not a field. degrade: guarded imports missing, unknown capabilities, hazards.
    """
    reasons, block = [], False
    inv = rec.get("inventory") or {}
    allm = list(inv.get("missing") or []) + list(inv.get("imports_missing") or [])
    inconclusive = [m for m in allm if ENV_ERRORS.search(m)]
    missing = [m for m in allm if not ENV_ERRORS.search(m)]
    if inv.get("error"):
        reasons.append(f"inventory error: {inv['error']}")
        block = True
    if missing:
        reasons.append(f"{len(missing)} framework names / imports the harness needs are missing")
        block = True
    if inconclusive:
        reasons.append(f"{len(inconclusive)} names could not be imported in this environment (no GPU visible)")
    cc = rec.get("capture_cli") or {}
    if cc and not cc.get("ok"):
        if ENV_ERRORS.search(str(cc.get("error") or "")):
            inconclusive.append(f"capture command: {cc.get('error')}")
            reasons.append("capture command not checkable in this environment (no GPU visible)")
        else:
            reasons.append(f"capture command: {cc.get('error') or 'not eager'}")
            block = True
    rejected = [f for f, v in ((rec.get("cli") or {}).get("flags") or {}).items() if not v.get("accepted")]
    if rejected:
        reasons.append(f"launcher rejects harness flags {rejected}")
        block = True
    kw = [x for x in (rec.get("call_keywords") or []) if "keyword" in x]
    if kw:
        reasons.append(f"{len(kw)} harness keyword arguments are not parameters of the installed callables")
        block = True
    cf = rec.get("config_fields") or {}
    if cf.get("harness_keys_missing"):
        reasons.append(f"harness ServerArgs keys not fields: {cf['harness_keys_missing']}")
        block = True
    caps = rec.get("capabilities") or {}
    unknown = sorted(k for k, v in caps.items() if v.get("value") is None and not ENV_ERRORS.search(str(v.get("evidence"))))
    inconclusive += [f"capability {k}: {v.get('evidence')}" for k, v in sorted(caps.items())
                     if v.get("value") is None and ENV_ERRORS.search(str(v.get("evidence")))]
    hazards = [h["id"] for h in (rec.get("process") or {}).get("hazards") or []]
    guarded = list(inv.get("imports_missing_guarded") or [])
    if unknown:
        reasons.append(f"unknown interfaces {unknown}")
    if hazards:
        reasons.append(f"hazards {hazards}")
    if guarded:
        reasons.append(f"{len(guarded)} guarded imports missing (the harness degrades there)")
    status = ("block" if block else "inconclusive" if inconclusive else
              "degrade" if unknown or hazards or guarded else "ok")
    return {"status": status, "missing": missing, "inconclusive": inconclusive, "guarded_missing": guarded,
            "unknown_interfaces": unknown,
            "hazards": hazards, "rejected_flags": rejected, "call_keywords": kw, "reasons": reasons}


def static(framework=None, scripts=HERE, task=None, preset=None, target=None, framework_src=None):
    _here()
    import fw_detect as FD
    t0 = time.time()
    det = FD.detect(framework_src=framework_src)
    name = FD.resolve_name(framework, det=det, default="")
    if not name:
        raise SystemExit("no framework detected and none given")
    deployed, meta = [], {}
    if preset:
        import framework_compat as FC
        init_args, deployed = FC.read_preset(preset)
        if not target and "--target" in init_args:
            target = init_args[init_args.index("--target") + 1]
    if task:
        try:
            with open(os.path.join(task, "meta.json")) as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            try:
                with open(os.path.join(task, "freeze_spec.json")) as fh:
                    meta = json.load(fh)
            except (OSError, ValueError):
                meta = {}
        deployed = deployed or list((meta.get("regime") or {}).get("serve_flags") or meta.get("serve_flags") or [])
        target = target or meta.get("target_callable") or meta.get("target")
    scripts = os.path.abspath(scripts)
    tree = run_tree_checks(name, scripts, deployed)
    rec = {"schema": SCHEMA, "created_by": "fw_probe.py", "level": "static", "framework": name, "detected": det,
           "harness": {"scripts": scripts, "files": _tree_files(scripts)},
           "inventory": tree.get("inventory"), "capture_cli": tree.get("capture_cli"), "cli": tree.get("cli"),
           "call_keywords": tree.get("call_keywords"), "tree_error": tree.get("error")}
    rec["config_fields"] = config_fields(name, tree)
    rec["process"] = process_section(name, tree)
    rec["layer"] = layer_section(target)
    rec["backends"] = backends_section()
    # the env_report (U3.3) names of what detected / backends record (DESIGN.md §1.3)
    try:
        import frameworks as F
        hip = F.hip_version() if hasattr(F, "hip_version") else None
    except Exception:  # noqa: BLE001
        hip = None
    try:
        fly = _compat()._dist_version("flydsl")
    except Exception:  # noqa: BLE001
        fly = None
    rec["detected"] = dict(det, **env_report_detected(det, hip, fly))
    rec["available_backends"], rec["absent_backends"] = env_report_backends(rec["backends"])
    try:
        rec["capabilities"] = capabilities(name)
    except Exception as exc:  # noqa: BLE001
        rec["capabilities"] = {}
        rec["capabilities_error"] = _short(exc)
    if tree.get("error"):
        rec["inventory"] = rec["inventory"] or {"ok": False, "error": tree["error"]}
    rec["verdict"] = verdict(rec)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def _tree_files(scripts):
    import hashlib
    out = {}
    for f in sorted(os.listdir(scripts)):
        if f.endswith(".py"):
            with open(os.path.join(scripts, f), "rb") as fh:
                out[f] = hashlib.sha256(fh.read()).hexdigest()[:16]
    return out


def write(path, rec):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    os.replace(tmp, path)


EXIT = {"ok": 0, "degrade": 3, "block": 4, "inconclusive": 5}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_tree"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("--framework", required=True)
        ap.add_argument("--scripts", required=True)
        ap.add_argument("--deployed-json", default="[]")
        a = ap.parse_args(argv[1:])
        sys.path.insert(0, os.path.abspath(a.scripts))
        res = tree_checks(a.framework, os.path.abspath(a.scripts), json.loads(a.deployed_json))
        print("FW_PROBE_TREE: " + json.dumps(res, default=str))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("static")
    s.add_argument("--framework", default="")
    s.add_argument("--scripts", default=HERE)
    s.add_argument("--task", default="")
    s.add_argument("--preset", default="")
    s.add_argument("--target", default="")
    s.add_argument("--framework-src", default="")
    s.add_argument("--out", default="")
    d = sub.add_parser("decode")
    d.add_argument("--task", required=True)
    d.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "decode":
        _here()
        import fw_probe_decode as PD
        return PD.main(["--task", a.task] + (["--out", a.out] if a.out else []))
    rec = static(a.framework or None, a.scripts, a.task or None, a.preset or None, a.target or None,
                 a.framework_src or None)
    out = a.out or (os.path.join(a.task, "probe", "probe.json") if a.task else "")
    if out:
        write(out, rec)
    v = rec["verdict"]
    print(f"FW_PROBE: {v['status']} " + "; ".join(v["reasons"]) + (f" report={out}" if out else ""))
    return EXIT.get(v["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
