#!/usr/bin/env python3
"""Is a candidate framework image usable by the layer workflow? Run it INSIDE the image (N3b).

    framework_compat.py --framework vllm|sglang [--out DIR] [--preset ARGS] [--src-commit C | --framework-src DIR]
                        [--no-tests] [--known-failures FILE] [--reads-json FILE] [--scripts DIR]
                        [--smoke-freeze ARGS --gpus 0+1+2+3 [--gpu-lock PATH]]

Checks, in order (each recorded in ``<out>/compat.json``; a short verdict in ``<out>/verdict.txt`` and on stdout):

1. ``versions``: the installed framework (version, wheel commit, source commit and where it came from), aiter /
   triton / torch / flydsl / hip / python, ``IMAGE_DIGEST``; and ``alignment``: the V1 verdict
   (``backend_table.alignment``, the rule Contract draft applies) of EVERY backend table of that framework against
   this image, as if a Freeze in this image recorded it.
2. ``inventory``: the READS inventory (``framework_reads.check``: every declared internal name and every unguarded
   framework import of the scripts resolves here) and ``capture_cli``: the capture-server command the Freeze builds
   (``frameworks.serve_command`` / ``sglang_serve_command`` with the preset's deployed flags) parsed the way the
   Freeze parses it (``freeze_layer.engine_kwargs`` / ``frameworks.sglang_engine_kwargs``), and eager.
3. ``tests``: ``pytest -m "not gpu"`` of ``layer/tests`` (counts and failing ids; ``--known-failures`` lists ids
   already known to fail, reported apart).
4. ``smoke`` (only with ``--smoke-freeze``): ``freeze_layer.py init`` of that preset (its ``--framework-info``
   replaced by this image's) and ``run --only scaffold --only capture --only generate --only pin --only smoke``:
   no controls, no static, no verify_freeze. Every GPU step takes the GPU lock itself (``--gpu-lock`` /
   ``GPU_LOCK``; the TP group ``--gpus``), so it queues behind other users.

Besides ``compat.json`` it writes ``<out>/env_report.json`` (U3.3): the image check in the shape of GEAK e2e's preflight
``env_report.json`` (``e2e_workflow/knowledge/preflight.md``; same field names and types where they overlap:
``backend`` / ``backend_version`` / ``framework_version`` / ``rocm_version``, ``gfx`` / ``device_target`` /
``device_name`` / ``physical_cu_count`` (``scripts/gpu_identity.py``, the e2e Director's probe), ``trace_sources``,
``available_backends`` / ``absent_backends`` (the e2e probes of the optional backends), ``limitations``, ``verdict``
ok|degrade|block, ``blockers``) plus this check's own fields (``alignment``, ``reads`` with the capability probes this
build takes, ``cpu_tests``, ``smoke``, ``compat_verdict``), so the e2e path and the layer workflow share one image
check.

Verdict: ``ok`` | ``names missing`` | ``capture command rejected`` | ``tests failed`` | ``smoke failed`` |
``alignment check failed`` (the tables could not be checked at all) | ``tables misaligned`` (advisory: Contract will flag version_mismatch and run fit-params), with the first error.
Exit 0 = ok, 2 = only tables misaligned, 1 = anything else.

Task-less: the framework comes from ``importlib.metadata``, the digest from ``IMAGE_DIGEST`` (if set), the source
commit from the git checkout the package lives in (SGLang images ship ``/sgl-workspace/sglang``), else
``--src-commit`` / ``--framework-src``, else the wheel's ``+g<hash>`` (recorded as such).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE_STEPS = ("scaffold", "capture", "generate", "pin", "smoke")
DIST = {"vllm": "vllm", "sglang": "sglang"}
# distribution names of the packages (older trees' frameworks.py has no PACKAGES)
_DISTS = {"aiter": ("amd-aiter", "aiter"), "triton": ("triton", "pytorch-triton-rocm"), "torch": ("torch",)}


def _scripts(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def _short(exc):
    return f"{type(exc).__name__}: {str(exc)[:400]}"


# ---------------------------------------------------------------------------------------------------------------
# 1. versions + alignment
# ---------------------------------------------------------------------------------------------------------------

def _dist_version(dist):
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:  # noqa: BLE001
        return None


def _git_head(path):
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", path, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    out = r.stdout.strip()
    return out if r.returncode == 0 and len(out) >= 7 else ""


def _package_dir(module):
    import importlib.util as U
    try:
        spec = U.find_spec(module)
    except (ImportError, ValueError):
        return None
    locs = list(spec.submodule_search_locations or []) if spec is not None else []
    return os.path.abspath(locs[0]) if locs else None


def source_commit(framework, version, src_commit=None, framework_src=None):
    """``(commit, source)`` of the framework source this image runs."""
    if src_commit:
        return src_commit, "--src-commit"
    if framework_src:
        c = _git_head(framework_src)
        if c:
            return c, f"git HEAD of {framework_src}"
    d = _package_dir(framework)
    if d:
        c = _git_head(d)
        if c:
            return c, f"git HEAD of the checkout holding {d}"
    m = re.search(r"\+g([0-9a-f]{7,40})", version or "")
    if m:
        return m.group(1), "the installed wheel's +g hash (no source checkout in the image)"
    return "", "unknown"


def versions(framework, src_commit=None, framework_src=None):
    import frameworks as F
    version = _dist_version(DIST[framework]) or ""
    m = re.search(r"\+g([0-9a-f]{7,40})", version)
    sc, how = source_commit(framework, version, src_commit, framework_src)
    pk = {}
    for p in ("aiter", "triton", "torch"):
        got = F.installed_package(p) if hasattr(F, "installed_package") else None
        if got is None:
            for dist in getattr(F, "PACKAGES", {}).get(p) or _DISTS.get(p, (p,)):
                v = _dist_version(dist)
                if v:
                    got = {"dist": dist, "version": v, "commit": ""}
                    break
        if got:
            pk[p] = got
    fly = _dist_version("flydsl")
    hip = F.hip_version() if hasattr(F, "hip_version") else None
    return {"framework": {"name": framework, "version": version, "commit": m.group(1) if m else version,
                          "src_commit": sc, "src_commit_source": how,
                          "image_digest": os.environ.get("IMAGE_DIGEST", "")},
            "packages": pk, "flydsl": fly, "hip": hip,
            "python": platform.python_version()}


def alignment(framework, ver):
    """V1 alignment of every backend table (and op) of ``framework`` against this image."""
    import backend_table as BT
    task_fw = {k: ver["framework"][k] for k in ("name", "version", "commit", "src_commit", "image_digest")}
    src = f"image {ver['framework']['image_digest'] or '(IMAGE_DIGEST unset)'}"
    task_pk = {}
    for p in ("aiter", "triton", "torch"):
        got = ver["packages"].get(p)
        task_pk[p] = ({"version": got["version"], "commit": got.get("commit") or "", "source": src} if got
                      else {"unknown": f"{p} is not installed in this image"})
    task_pk["hip"] = ({"version": ver["hip"], "commit": "", "source": src} if ver.get("hip")
                      else {"unknown": "no hip_version.h found"})
    tables = []
    for fw, name in BT._all_tables():
        if fw != framework:
            continue
        t = BT.load(name, fw)
        ops = {}
        for op in sorted((t.get("ops") or {})):
            a = BT.alignment(t, op, task_fw, task_pk)
            ops[op] = {"aligned": a["aligned"], "framework": a["framework"]["verdict"],
                       "packages": [{k: p.get(k) for k in ("package", "verdict", "table", "task", "why")}
                                    for p in a["packages"] if p["verdict"] != "aligned"]}
        src = t.get("source") or {}
        # informational: the table was read on this very build (its source.installed names this version); the V1
        # verdict above still compares commits only
        inst = str(src.get("installed") or "")
        tables.append({"table": name, "source_commit": src.get("commit"),
                       "aligned": all(o["aligned"] for o in ops.values()),
                       "read_on_this_build": bool(ver["framework"]["version"]) and ver["framework"]["version"] in inst,
                       "ops": ops})
    return {"task_side": {"framework": task_fw, "packages": task_pk}, "tables": tables,
            "aligned": sum(t["aligned"] for t in tables), "total": len(tables)}


# ---------------------------------------------------------------------------------------------------------------
# 2. inventory + capture command
# ---------------------------------------------------------------------------------------------------------------

def read_preset(path):
    """(freeze_layer init args, deployed serve flags after ``--``) of a preset ``.args`` file (one arg per line)."""
    with open(path) as fh:
        args = [x for x in fh.read().split("\n") if x != ""]
    if "--" in args:
        i = args.index("--")
        return args[:i], args[i + 1:]
    return args, []


def _preset_value(args, flag):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def inventory(framework, scripts, reads_json=None):
    import framework_reads as FR
    reads = None
    if reads_json:
        with open(reads_json) as fh:
            raw = json.load(fh)
        reads = {m: [tuple(e) if isinstance(e, list) else e for e in v] for m, v in raw.items()}
    try:
        res = FR.check(framework, scripts, reads=reads)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": _short(exc), "missing": [], "imports_missing": []}
    res["name_set"] = reads_json or "declared"
    return res


def capture_cli(framework, deployed, model="/model"):
    """Build the Freeze's capture-server command and parse it as the Freeze does (``_base_meta``)."""
    import frameworks as F
    err = io.StringIO()
    out = {"ok": False}
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            if framework == "sglang":
                cmd = F.sglang_serve_command(model, 4, 30000, list(deployed), 4096)
                flags = F.serve_cmd_flags(cmd, "sglang")
                eng, unknown = F.sglang_engine_kwargs(flags, model)
                eager = (F.sglang_decode_eager(eng) if hasattr(F, "sglang_decode_eager")
                         else bool(eng.get("disable_cuda_graph")))
                out.update(unknown_flags=list(unknown or []))
            else:
                import freeze_layer as FL
                cmd = F.serve_command(model, 4, 8000, list(deployed), 4096)
                flags = F.serve_cmd_flags(cmd, "vllm")
                eng = FL.engine_kwargs(flags, model)
                eager = bool(eng.get("enforce_eager"))
        out.update(ok=bool(eager), eager=bool(eager), command=cmd)
        if not eager:
            out["error"] = "the capture command parses but is not eager"
    except SystemExit as exc:          # argparse's parser.error
        msg = err.getvalue().strip().splitlines()
        out.update(error=f"the installed launcher rejects the capture command (exit {exc.code}): "
                         f"{msg[-1] if msg else ''}")
    except Exception as exc:  # noqa: BLE001
        out.update(error=_short(exc))
    return out


# ---------------------------------------------------------------------------------------------------------------
# 3. CPU tests
# ---------------------------------------------------------------------------------------------------------------

_FAILED_RE = re.compile(r"^(?:FAILED|ERROR|SUBFAILED(?:\(.*?\))?) (\S+)")
_SUMMARY_RE = re.compile(r"(\d+) (passed|failed|skipped|errors?|subtests passed|subtests failed|xfailed|xpassed)")


def norm_id(node):
    """A pytest node id without its directory (``tests/test_x.py::C::t`` -> ``test_x.py::C::t``)."""
    path, sep, rest = node.partition("::")
    return os.path.basename(path) + sep + rest


def run_tests(tests_dir, log, known=(), timeout=5400):
    env = dict(os.environ, HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not gpu", "-rfE", tests_dir]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env,
                           cwd=os.path.dirname(os.path.dirname(tests_dir)))
        text, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as exc:
        text, rc = f"{exc.stdout or ''}\nTIMEOUT after {timeout} s", -1
    with open(log, "w") as fh:
        fh.write(text)
    # pytest's summary line ("N passed, M skipped ... in 12.3s"; warnings may follow it on some Pythons)
    tail = [ln for ln in reversed(text.splitlines()) if _SUMMARY_RE.search(ln) and " in " in ln][:1] or [""]
    counts = {}
    for n, k in _SUMMARY_RE.findall(tail[0]):
        counts[k.replace(" ", "_")] = int(n)
    failed = sorted({norm_id(m.group(1)) for m in map(_FAILED_RE.match, text.splitlines()) if m})
    new = [f for f in failed if f not in set(known)]
    return {"command": " ".join(cmd), "exit": rc, "seconds": round(time.time() - t0, 1), "counts": counts,
            "summary": tail[0], "failed_ids": failed, "known_failed": [f for f in failed if f in set(known)],
            "new_failed": new, "log": log, "ok": rc in (0, 1) and not new and rc != -1 and bool(counts)}


# ---------------------------------------------------------------------------------------------------------------
# 4. freeze smoke
# ---------------------------------------------------------------------------------------------------------------

def smoke(scripts, preset, gpus, out_dir, ver, gpu_lock, framework, timing_reruns=2):
    """``freeze_layer init`` + ``run --only`` capture..smoke of ``preset`` on TP group ``gpus`` (e.g. 0+1+2+3)."""
    init_args, deployed = read_preset(preset)
    pool = gpus.split("+")[0]
    subst = {"@GL@": gpu_lock, "@TPG@": gpus, "@POOL@": pool}
    args = []
    for a in init_args:
        for k, v in subst.items():
            a = a.replace(k, v)
        args.append(a)
    fw_info = dict(ver["framework"])
    fw_info.pop("src_commit_source", None)
    fw_info["packages"] = ver["packages"]
    if "--framework-info" in args:
        args[args.index("--framework-info") + 1] = json.dumps(fw_info)
    else:
        args += ["--framework-info", json.dumps(fw_info)]
    kind = _preset_value(args, "--kind") or "layer"
    task = os.path.join(out_dir, "smoke", "eval", "layers", f"{kind}_task")
    if os.path.exists(task):
        shutil.rmtree(task)
    os.makedirs(os.path.dirname(task), exist_ok=True)
    vis = gpus.replace("+", ",")
    env = dict(os.environ, HIP_VISIBLE_DEVICES=vis, GEAK_GPU_ALLOWED=vis, GPU_POOL=pool, GPU_LOCK=gpu_lock,
               MK_TP_GROUPS=gpus, PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("GEAK_GPU_POOL_WAIT", "7200")
    env.setdefault("MK_POOL_PARALLEL", "6")
    env.pop("MK_PREFIX_WEIGHTS_CACHE", None)
    log = os.path.join(out_dir, "smoke.log")
    res = {"preset": preset, "gpus": gpus, "task": task, "log": log, "steps": list(SMOKE_STEPS), "ok": False}
    t0 = time.time()
    fl = os.path.join(scripts, "freeze_layer.py")
    with open(log, "w") as fh:
        fh.write(f"START {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} task={task} gpus={gpus}\n")
        fh.flush()
        r = subprocess.run([sys.executable, fl, "init", "--task", task] + args + ["--"] + deployed,
                           stdout=fh, stderr=subprocess.STDOUT, env=env)
        if r.returncode != 0:
            res.update(error=f"freeze_layer init exited {r.returncode} (see {log})", seconds=round(time.time() - t0))
            return res
        run = [sys.executable, fl, "run", "--task", task]
        for s in SMOKE_STEPS:
            run += ["--only", s]
        r = subprocess.run(run, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=task)
        status = _status(task)
        res["timing_reruns"] = 0
        # a smoke that failed on the stub timing band only (another job on the box) is rerun as it is (--only smoke),
        # up to ``timing_reruns`` times; the band itself is never touched. This extends ut_freeze.sh's rule (every
        # reason "noisy GPU") to freeze_layer's "timing contended" reason, whose own message says to rerun the smoke
        # when the box is quieter (see timing_only)
        while (r.returncode != 0 and res["timing_reruns"] < timing_reruns
               and timing_only((status.get("smoke") or {}).get("detail"))
               and all((status.get(x) or {}).get("ok") for x in SMOKE_STEPS[:-1])):
            res["timing_reruns"] += 1
            fh.write(f"[framework_compat] smoke failed on the timing band only: rerun {res['timing_reruns']}/"
                     f"{timing_reruns}\n")
            fh.flush()
            r = subprocess.run([sys.executable, fl, "run", "--task", task, "--only", "smoke"], stdout=fh,
                               stderr=subprocess.STDOUT, env=env, cwd=task)
            status = _status(task)
    res["exit"] = r.returncode
    res["seconds"] = round(time.time() - t0)
    res["status"] = {s: {k: (status.get(s) or {}).get(k) for k in ("ok", "seconds", "detail")} for s in SMOKE_STEPS
                     if s in status}
    bad = next((s for s in SMOKE_STEPS if not (status.get(s) or {}).get("ok")), None)
    res["ok"] = r.returncode == 0 and bad is None
    if not res["ok"]:
        d = (status.get(bad) or {}).get("detail") if bad else None
        res["error"] = f"{bad or 'run'}: {str(d)[:600] if d else f'exit {r.returncode}, step not recorded'}"
        res["timing_only"] = bad == "smoke" and timing_only(d)
    return res


def _status(task):
    try:
        with open(os.path.join(task, "freeze_status.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def timing_only(detail):
    """Whether a smoke step's failure detail names only the stub timing band, i.e. every correctness check passed:
    every reason is freeze_layer's ``noisy GPU`` (the reason ut_freeze.sh reruns on) or ``timing contended`` (wider
    than ut_freeze.sh: freeze_layer's own message for it says "rerun --from smoke when the box is quieter")."""
    if not detail:
        return False
    reasons, depth, cur = [], 0, ""
    text = str(detail)
    i = 0
    while i < len(text):              # freeze_layer.smoke_verdict joins its reasons with "; " outside parentheses
        ch = text[i]
        depth += (ch in "([") - (ch in ")]")
        if depth == 0 and text.startswith("; see ", i):   # the step's output file and tail follow: not reasons
            break
        if depth == 0 and text.startswith("; ", i):
            reasons.append(cur)
            cur, i = "", i + 2
            continue
        cur += ch
        i += 1
    reasons.append(cur)
    reasons = [x for x in reasons if x and not x.startswith("see ")]
    return bool(reasons) and all(x.startswith("case ") and ("timing contended" in x or "noisy GPU" in x)
                                 for x in reasons)


# ---------------------------------------------------------------------------------------------------------------
# 5. env_report.json (U3.3): the e2e preflight's image report, plus this check's fields
# ---------------------------------------------------------------------------------------------------------------

ENV_REPORT_SCHEMA = "mk.env_report/1"
# The e2e preflight env_report fields this file writes, with their JSON types (e2e_workflow/knowledge/preflight.md
# "Output"; framework_version / rocm_version from e2e_workflow.js SETUP_SCHEMA). REQUIRED ones are always written;
# the others only when this check established them (physical_cu_count needs a GPU agent: never guessed).
E2E_FIELDS = {"backend": str, "backend_version": str, "framework_version": str, "rocm_version": str,
              "model": str, "model_arch_class": str, "model_dtype": str,
              "gfx": str, "device_target": str, "device_name": str, "physical_cu_count": int,
              "gpu_ids": list, "trace_sources": list, "available_backends": list, "absent_backends": dict,
              "limitations": list, "verdict": str, "blockers": list}
E2E_REQUIRED = ("backend", "backend_version", "framework_version", "rocm_version", "model", "model_arch_class",
                "model_dtype", "gfx", "device_target", "device_name", "gpu_ids", "trace_sources",
                "available_backends", "absent_backends", "limitations", "verdict", "blockers")
# This check's own fields (not in the e2e report).
MK_FIELDS = {"schema": str, "source": str, "image_digest": str, "src_commit": str, "src_commit_source": str,
             "packages": dict, "python": str, "flydsl_version": (str, type(None)), "alignment": dict, "reads": dict,
             "capture_cli": dict, "cpu_tests": dict, "smoke": dict, "compat_verdict": list,
             "first_error": (str, type(None)), "compat_json": str, "model_architecture": str}
# The e2e report's model_arch_class is a category the Director assigns (hybrid_mamba_moe, deepseek_mla, ...: the
# Architect routes on it, expert skills match it); this check has no such mapping, so it writes "unknown" there and
# the HF class (config.json architectures[0]) in its own model_architecture. model_dtype uses the e2e short form.
_E2E_DTYPES = {"bfloat16": "bf16", "bf16": "bf16", "float16": "fp16", "fp16": "fp16", "half": "fp16",
               "float32": "fp32", "fp32": "fp32", "float": "fp32"}


def e2e_dtype(torch_dtype):
    """config.json ``torch_dtype`` in the e2e report's short form (bf16 / fp16 / fp32 / fp8), else 'unknown'."""
    d = str(torch_dtype or "").replace("torch.", "").lower()
    if d.startswith(("float8", "fp8")):
        return "fp8"
    return _E2E_DTYPES.get(d, "unknown")
ENV_VERDICTS = ("ok", "degrade", "block")
# The optional backends the e2e preflight probes (probe 5), with the same probes: flydsl is
# aiter.ops.flydsl.is_flydsl_available() (the e2e meaning: aiter's FlyDSL wrapper), not the top-level package the
# monokernel templates import (that one is ``flydsl_version`` here).
OPTIONAL_BACKENDS = ("aiter", "triton", "flydsl", "hipblaslt", "ck")
REMEDY = {
    "aiter": "install the image's amd-aiter build (the workflow never installs anything)",
    "triton": "install the image's triton build",
    "flydsl": "FlyDSL needs BOTH the top-level `flydsl` package AND a flydsl-enabled amd_aiter build that ships "
              "aiter/ops/flydsl/ (preflight.md probe 5)",
    "hipblaslt": "install hipblaslt-bench (offline GEMM tuning)",
    "ck": "install ckProfiler (CK instance sweep)",
}
_BLOCKER_REMEDY = {
    "names missing": "a framework internal the harness reads moved: port it with a capability-probed shim and "
                     "declare the alternative in the reader's *_READS (DESIGN.md section 7); never key it on the "
                     "version",
    "capture command rejected": "the installed launcher rejects the Freeze's capture command: probe the launcher's "
                                "flags (frameworks.sglang_eager_flags pattern) and declare them",
    "tests failed": "read pytest.log; a new failure on this image is a harness / knowledge drift to fix or to add "
                    "to the image's known-failure list with its reason",
    "smoke failed": "read smoke.log and the first failing freeze step",
    "alignment check failed": "the backend tables could not be compared with this image (see alignment_error)",
}

_PROBE_SRC = r"""
import importlib.util, json, shutil
out = {}
def mod(name):
    try:
        m = __import__(name)
        return True, f"import {name} ok"
    except Exception as e:
        return False, f"import {name} -> {type(e).__name__}: {str(e)[:160]}"
out["aiter"] = mod("aiter")
out["triton"] = mod("triton")
try:
    import aiter.ops.flydsl as f
    ok = bool(f.is_flydsl_available())
    v = getattr(f, "installed_flydsl_version", None)
    out["flydsl"] = (ok, "aiter.ops.flydsl.is_flydsl_available() -> %s%s" % (ok, f" (flydsl {v})" if ok and v else ""))
except Exception as e:
    out["flydsl"] = (False, f"import aiter.ops.flydsl -> {type(e).__name__}: {str(e)[:160]}")
for k, exe in (("hipblaslt", "hipblaslt-bench"), ("ck", "ckProfiler"), ("rocprofv3", "rocprofv3")):
    p = shutil.which(exe)
    out[k] = (bool(p), f"command -v {exe} -> {p or 'not found'}")
print("MK_PROBES " + json.dumps(out))
"""


def probe_backends(gfx=None, timeout=600):
    """``{name: (available, probe text)}`` of the e2e preflight's optional-backend probes (+ ``rocprofv3``), run in a
    child python (a failing import cannot hurt this process). ``GPU_ARCHS`` is pinned to ``gfx`` when known and unset
    (as the e2e adapters do: aiter's arch detection needs a GPU agent otherwise)."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if gfx and gfx != "unknown" and not env.get("GPU_ARCHS"):
        env["GPU_ARCHS"] = gfx
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE_SRC], capture_output=True, text=True, timeout=timeout,
                           env=env, cwd="/")
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("MK_PROBES ")]
        if line:
            return {k: (bool(v[0]), str(v[1])) for k, v in json.loads(line[-1][len("MK_PROBES "):]).items()}
        err = (r.stderr or r.stdout).strip().splitlines()
        msg = f"probe exited {r.returncode}: {err[-1] if err else ''}"
    except subprocess.TimeoutExpired:
        msg = f"probe timed out after {timeout} s"
    return {k: (False, msg) for k in OPTIONAL_BACKENDS + ("rocprofv3",)}


def device_identity(scripts, timeout=120):
    """The e2e Director's GPU identity (``scripts/gpu_identity.py`` of this tree: one homogeneous rocminfo agent ->
    gfx / target / marketing name / physical CU count), or ``{"error": ...}`` (no GPU agent visible, no rocminfo, no
    helper). Read-only: rocminfo enumerates agents, nothing runs on a GPU."""
    helper = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(scripts)))), "scripts",
                          "gpu_identity.py")
    if not os.path.isfile(helper):
        return {"error": f"no {helper}"}
    try:
        r = subprocess.run([sys.executable, helper], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": _short(exc)}
    if r.returncode == 0:
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            pass
    err = (r.stderr or r.stdout).strip().splitlines()
    return {"error": err[-1] if err else f"gpu_identity.py exited {r.returncode}"}


def model_info(preset):
    """``(model, HF architecture, torch dtype)`` of a preset's ``--model`` (its config.json ``architectures[0]`` /
    ``torch_dtype``), '' / 'unknown' when there is no preset or no readable config. ``env_report`` maps them to the
    e2e fields (``model_architecture``; ``model_dtype`` short form; ``model_arch_class`` stays 'unknown')."""
    if not preset:
        return "", "unknown", "unknown"
    model = _preset_value(read_preset(preset)[0], "--model") or ""
    arch = dtype = "unknown"
    try:
        with open(os.path.join(model, "config.json")) as fh:
            cfg = json.load(fh)
        arch = str((cfg.get("architectures") or ["unknown"])[0])
        dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "unknown")
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return model, arch, dtype


def env_report(rep, probes, ident, model=("", "unknown", "unknown"), gpus="", compat_json=""):
    """The env_report.json document of one framework_compat run ``rep`` (pure: ``probes`` = ``probe_backends()``,
    ``ident`` = ``device_identity()``)."""
    ver = rep.get("versions") or {}
    fw = ver.get("framework") or {}
    v = list(rep.get("verdict") or ["names missing"])
    hip = str(ver.get("hip") or "")
    out = {"backend": str(fw.get("name") or rep.get("framework") or ""),
           "backend_version": str(fw.get("version") or ""),
           "framework_version": str(fw.get("version") or ""),
           "rocm_version": ".".join(hip.split(".")[:2]) if hip else "",
           "model": model[0], "model_arch_class": "unknown", "model_dtype": e2e_dtype(model[2]),
           "model_architecture": str(model[1] or "unknown")}
    lim, blockers = [], []
    if ident.get("error"):
        out.update(gfx="unknown", device_target="unknown", device_name="unknown")
        lim.append(f"GPU identity unknown ({ident['error']}): gfx / device_target / physical_cu_count not "
                   "established (run with the device nodes mounted)")
    else:
        out.update(gfx=str(ident.get("gfx") or "unknown"), device_target=str(ident.get("target") or "unknown"),
                   device_name=str(ident.get("marketing_name") or "unknown"))
        if isinstance(ident.get("physical_cu_count"), int) and ident["physical_cu_count"] > 0:
            out["physical_cu_count"] = int(ident["physical_cu_count"])
    out["gpu_ids"] = [g for g in str(gpus or "").replace(",", "+").split("+") if g]
    out["trace_sources"] = ["torch"] + (["rocprofv3"] if (probes.get("rocprofv3") or (False,))[0] else [])
    if "rocprofv3" not in out["trace_sources"]:
        lim.append("rocprofv3 absent: torch-trace only")
    avail, absent = [], {}
    for b in OPTIONAL_BACKENDS:
        ok, how = probes.get(b) or (False, "not probed")
        if ok:
            avail.append(b)
        else:
            absent[b] = {"probe": how, "remedy": REMEDY[b], "mandated_by": ""}
    out["available_backends"], out["absent_backends"] = avail, absent
    if not ver.get("flydsl"):
        lim.append("the top-level flydsl package is not installed: the monokernel op templates (FlyDSL) cannot "
                   "build kernels on this image")
    al = rep.get("alignment") or {}
    if al and al.get("aligned", 0) < al.get("total", 0):
        lim.append(f"{al['total'] - al['aligned']} of {al['total']} backend tables misaligned with this image: "
                   "Contract draft flags version_mismatch; fit-params refits the template stages whose check-refs "
                   "fails")
    inv = rep.get("inventory") or {}
    if inv.get("imports_missing_guarded"):
        lim.append(f"{len(inv['imports_missing_guarded'])} guarded framework imports missing (the code degrades "
                   "there): " + "; ".join(inv["imports_missing_guarded"][:3]))
    for name in v:
        if name in _BLOCKER_REMEDY:
            blockers.append({"check": name, "error": str(rep.get("first_error") or "") if name == v[0] else "",
                             "remedy": _BLOCKER_REMEDY[name]})
    out["limitations"] = lim
    out["verdict"] = "block" if blockers else ("degrade" if lim or absent else "ok")
    out["blockers"] = blockers
    # this check's own fields
    out.update(schema=ENV_REPORT_SCHEMA, source="kernel_workflow/layer/scripts/framework_compat.py",
               image_digest=str(fw.get("image_digest") or ""), src_commit=str(fw.get("src_commit") or ""),
               src_commit_source=str(fw.get("src_commit_source") or ""), packages=dict(ver.get("packages") or {}),
               python=str(ver.get("python") or ""), flydsl_version=ver.get("flydsl"))
    out["alignment"] = ({"aligned": al.get("aligned"), "total": al.get("total"),
                         "misaligned": [t["table"] for t in al.get("tables") or [] if not t.get("aligned")]}
                        if al else {"error": rep.get("alignment_error")} if rep.get("alignment_error") else {})
    out["reads"] = ({k: inv.get(k) for k in ("ok", "declared", "modules", "missing", "imports_missing",
                                            "imports_missing_guarded", "undeclared_imports", "probes", "error")
                     if k in inv} if inv else {})
    cli = rep.get("capture_cli") or {}
    out["capture_cli"] = {k: cli.get(k) for k in ("ok", "eager", "error", "deployed_from") if k in cli}
    t = rep.get("tests") or {}
    out["cpu_tests"] = ({k: t.get(k) for k in ("ok", "counts", "new_failed", "known_failed", "summary", "log")}
                        if t else {})
    sm = rep.get("smoke") or {}
    out["smoke"] = ({k: sm.get(k) for k in ("ok", "preset", "gpus", "seconds", "timing_reruns", "error", "log")
                     if k in sm} if sm else {})
    out["compat_verdict"] = v
    out["first_error"] = None if v == ["ok"] else (str(rep.get("first_error")) if rep.get("first_error") else None)
    out["compat_json"] = compat_json
    return out


def env_report_problems(doc):
    """Schema problems of an env_report document (field names / JSON types of ``E2E_FIELDS`` + ``MK_FIELDS``)."""
    p = [f"missing {k}" for k in E2E_REQUIRED if k not in doc]
    for k, typ in list(E2E_FIELDS.items()) + list(MK_FIELDS.items()):
        if k in doc and not isinstance(doc[k], typ) or (k in doc and typ is int and isinstance(doc[k], bool)):
            p.append(f"{k}: {type(doc[k]).__name__}, want {typ}")
    if doc.get("verdict") not in ENV_VERDICTS:
        p.append(f"verdict {doc.get('verdict')!r} not in {ENV_VERDICTS}")
    for k in ("gpu_ids", "trace_sources", "available_backends", "limitations"):
        if not all(isinstance(x, str) for x in doc.get(k) or []):
            p.append(f"{k}: items must be strings")
    for name, ab in (doc.get("absent_backends") or {}).items():
        if not (isinstance(ab, dict) and all(isinstance(ab.get(x), str) for x in ("probe", "remedy", "mandated_by"))):
            p.append(f"absent_backends.{name} must be {{probe, remedy, mandated_by}} strings")
    for b in doc.get("blockers") or []:
        if not (isinstance(b, dict) and isinstance(b.get("remedy"), str) and b.get("remedy")):
            p.append("every blocker needs a remedy")
    if doc.get("verdict") == "block" and not doc.get("blockers"):
        p.append("verdict block without blockers")
    return p


# ---------------------------------------------------------------------------------------------------------------

def verdict(rep):
    v, first = [], None
    inv = rep.get("inventory") or {}
    if inv and not inv.get("ok"):
        v.append("names missing")
        first = first or (inv.get("error") or (inv.get("missing") or inv.get("imports_missing") or [""])[0])
    cli = rep.get("capture_cli") or {}
    if cli and not cli.get("ok"):
        v.append("capture command rejected")
        first = first or cli.get("error")
    t = rep.get("tests") or {}
    if t and not t.get("ok"):
        v.append("tests failed")
        first = first or ((t.get("new_failed") or [t.get("summary")])[0])
    s = rep.get("smoke") or {}
    if s and not s.get("ok"):
        v.append("smoke failed")
        first = first or s.get("error")
    if rep.get("alignment_error"):      # no table was checked: never an "ok" by omission
        v.append("alignment check failed")
        first = first or f"alignment: {rep['alignment_error']}"
    al = rep.get("alignment") or {}
    if al and al.get("aligned", 0) < al.get("total", 0):
        v.append("tables misaligned")
        if not first:
            bad = [x["table"] for x in al["tables"] if not x["aligned"]]
            first = f"{len(bad)} of {al['total']} tables: {', '.join(bad[:6])}{' ...' if len(bad) > 6 else ''}"
    return (v or ["ok"]), first


UNDECLARED_SHOWN = 10


def text_verdict(rep):
    v, first = rep["verdict"], rep.get("first_error")
    ver = rep.get("versions") or {}
    fw = ver.get("framework") or {}
    lines = [f"FRAMEWORK_COMPAT: {' + '.join(v)}",
             f"  {fw.get('name')} {fw.get('version')} src_commit {fw.get('src_commit')} "
             f"({fw.get('src_commit_source')}) digest {fw.get('image_digest') or '-'}",
             "  packages: " + ", ".join(f"{k} {x.get('version')}" for k, x in (ver.get("packages") or {}).items())
             + f", flydsl {ver.get('flydsl')}, hip {ver.get('hip')}, python {ver.get('python')}"]
    if rep.get("alignment_error"):
        lines.append(f"  tables aligned: CHECK FAILED ({rep['alignment_error']})")
    al = rep.get("alignment") or {}
    if al:
        same = sum(bool(t.get("read_on_this_build")) for t in al.get("tables") or [])
        lines.append(f"  tables aligned: {al.get('aligned')}/{al.get('total')}"
                     + (f" ({same} name this exact build in source.installed: the source commit of a wheel-only "
                        "image is its +g hash; pass --src-commit when the checkout is known)" if same else ""))
    inv = rep.get("inventory") or {}
    if inv:
        lines.append(f"  inventory: {inv.get('declared')} names declared, {len(inv.get('missing') or [])} missing, "
                     f"{len(inv.get('imports_missing') or [])} unguarded imports missing, "
                     f"{len(inv.get('imports_missing_guarded') or [])} guarded imports missing, "
                     f"{len(inv.get('undeclared_imports') or [])} unguarded imports undeclared")
        und = inv.get("undeclared_imports") or []
        for x in und[:UNDECLARED_SHOWN]:
            lines.append(f"    UNDECLARED {x} (resolved through the import check; declare it in the file's READS)")
        if len(und) > UNDECLARED_SHOWN:
            lines.append(f"    ... {len(und) - UNDECLARED_SHOWN} more undeclared (inventory.undeclared_imports in "
                         "compat.json; a tree without READS dicts lists every import)")
        for x in (inv.get("missing") or []) + (inv.get("imports_missing") or []):
            lines.append(f"    MISSING {x}")
    cli = rep.get("capture_cli") or {}
    if cli:
        lines.append(f"  capture command: {'ok (eager)' if cli.get('ok') else 'FAIL ' + str(cli.get('error'))}")
    t = rep.get("tests") or {}
    if t:
        lines.append(f"  tests: {t.get('summary')} (new failures {len(t.get('new_failed') or [])}, "
                     f"known {len(t.get('known_failed') or [])})")
        for x in t.get("new_failed") or []:
            lines.append(f"    FAILED {x}")
    s = rep.get("smoke") or {}
    if s:
        lines.append(f"  freeze smoke: {'PASS' if s.get('ok') else 'FAIL ' + str(s.get('error'))} "
                     f"({s.get('seconds')} s, {s.get('timing_reruns', 0)} timing reruns"
                     f"{'; timing band only: every correctness check passed' if s.get('timing_only') else ''})")
    if rep.get("env_report"):
        lines.append(f"  env_report: {rep['env_report']} (e2e preflight shape)")
    if first and v != ["ok"]:
        lines.append(f"  first error: {first}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--framework", required=True, choices=sorted(DIST))
    ap.add_argument("--out", default="", help="directory for compat.json / verdict.txt / logs")
    ap.add_argument("--scripts", default=HERE, help="the layer scripts to check (default: this file's directory)")
    ap.add_argument("--preset", default="", help="freeze preset .args (deployed flags for the capture-command check)")
    ap.add_argument("--src-commit", default="")
    ap.add_argument("--framework-src", default="")
    ap.add_argument("--reads-json", default="", help="check this {module: [names]} set instead of the declared one")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--known-failures", default="", help="file of test ids known to fail (one per line, # comments)")
    ap.add_argument("--smoke-freeze", default="", help="preset .args to freeze-smoke (capture + generate + smoke)")
    ap.add_argument("--gpus", default="", help="TP group of the smoke, e.g. 0+1+2+3")
    ap.add_argument("--gpu-lock", default=os.environ.get("GPU_LOCK", ""))
    ap.add_argument("--smoke-timing-reruns", type=int, default=2,
                    help="reruns of a smoke that failed on the stub timing band only ('noisy GPU' / 'timing "
                         "contended' reasons; ut_freeze.sh reruns on 'noisy GPU' only)")
    ap.add_argument("--no-env-report", action="store_true",
                    help="do not write env_report.json (the e2e-preflight-shaped image report)")
    a = ap.parse_args(argv)
    scripts = os.path.abspath(a.scripts)
    _scripts(scripts)
    out = os.path.abspath(a.out or os.path.join(os.getcwd(), f"compat_{a.framework}"))
    os.makedirs(out, exist_ok=True)
    if a.smoke_freeze and not (a.gpus and a.gpu_lock):
        ap.error("--smoke-freeze needs --gpus and --gpu-lock (or GPU_LOCK)")
    # the CPU checks import the framework without a GPU (the smoke sets its own HIP_VISIBLE_DEVICES = --gpus)
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    rep = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "scripts": scripts,
           "framework": a.framework}
    try:
        rep["versions"] = versions(a.framework, a.src_commit or None, a.framework_src or None)
    except Exception as exc:  # noqa: BLE001
        rep["versions"] = {"error": _short(exc), "framework": {"name": a.framework}}
    if not (rep["versions"].get("framework") or {}).get("version"):
        rep["verdict"], rep["first_error"] = ["names missing"], f"{a.framework} is not installed here"
    else:
        try:
            rep["alignment"] = alignment(a.framework, rep["versions"])
        except Exception as exc:  # noqa: BLE001
            rep["alignment_error"] = _short(exc)
        rep["inventory"] = inventory(a.framework, scripts, a.reads_json or None)
        preset = a.preset or a.smoke_freeze
        deployed = read_preset(preset)[1] if preset else []
        model = (_preset_value(read_preset(preset)[0], "--model") if preset else None) or "/model"
        rep["capture_cli"] = capture_cli(a.framework, deployed, model)
        rep["capture_cli"]["deployed_from"] = preset or "(none)"
        if not a.no_tests:
            known = []
            if a.known_failures:
                with open(a.known_failures) as fh:
                    known = [norm_id(ln.split("#")[0].strip()) for ln in fh if ln.split("#")[0].strip()]
            rep["tests"] = run_tests(os.path.join(os.path.dirname(scripts), "tests"),
                                     os.path.join(out, "pytest.log"), known)
        if a.smoke_freeze:
            rep["smoke"] = smoke(scripts, os.path.abspath(a.smoke_freeze), a.gpus, out, rep["versions"],
                                 a.gpu_lock, a.framework, a.smoke_timing_reruns)
        rep["verdict"], rep["first_error"] = verdict(rep)
    # U3.3: the same image check as an e2e-preflight-shaped env_report.json
    if not a.no_env_report:
        try:
            ident = device_identity(scripts)
            probes = probe_backends(ident.get("gfx"))
            preset = a.preset or a.smoke_freeze
            doc = env_report(rep, probes, ident, model_info(preset), a.gpus,
                             os.path.join(out, "compat.json"))
            rep["env_report"] = os.path.join(out, "env_report.json")
            with open(rep["env_report"], "w") as fh:
                json.dump(doc, fh, indent=1, default=str)
        except Exception as exc:  # noqa: BLE001 -- the report is an extra: never hides the compat verdict
            rep["env_report_error"] = _short(exc)
    rep["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(out, "compat.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    txt = text_verdict(rep)
    with open(os.path.join(out, "verdict.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)
    print(f"report: {os.path.join(out, 'compat.json')}")
    v = rep["verdict"]
    return 0 if v == ["ok"] else 2 if v == ["tables misaligned"] else 1


if __name__ == "__main__":
    sys.exit(main())
