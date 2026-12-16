#!/usr/bin/env python3
"""The StageAuthor verdict on one authored stage: re-read and re-run what the lane left in its workspace.

  stage_gate.py check --task STAGE_DIR --workspace WS [--out GATE.json] [--static-only]

CPU checks, in order (a failing one stops the rest):
  oracle     every file of STAGE_DIR outside kernel_src/ is in WS byte for byte; WS adds no .py file
             outside kernel_src/; meta.integrity verifies in WS
  shape      kernel_src/mk_stage.py defines ``run``; kernel_src/stage_<id>.py defines ``stage_<id>``
             and a ``@...kernel`` function and the sources import flydsl; a kernel_src/mk_runtime/
             is the shared runtime unchanged
  static     no framework / contract / dynamic imports, torch only for allocation, views, devices,
             streams and ranks, no ``@``, no call on the ``layer`` argument except its tensors'
             metadata; in mk_stage.py also no tensor compute / host-sync methods
             (kernel_src/mk_runtime/ is not scanned)
GPU checks (skipped with --static-only), all under ONE lease of the layer task's TP group
(``gpu_lock.sh <leader> tp_group_lock.py -- stage_gate.py legs``, the lease retried
stage_scaffold.LOCK_TRIES times, then ``no_verdict: gate: ...``), each in a fresh copy of WS
under <out dir>/gate_work/ with its own FLYDSL_RUNTIME_CACHE_DIR and MK_STAGE_ALLOW_NATIVE unset (a live-prefix
layer task: layer L's weights built once for all legs and shared from GPU memory, weights_share.py;
MK_STAGE_GATE_SHARE_WEIGHTS=0 = every pool rank builds its own, as before):
  run        the full unittest must PASS (records the speedup)
  hollow     the body of ``stage_<id>`` replaced by ``pass``: --correctness must not PASS
  kv_skip    (a stage with stages.json ``kv_write``) MK_STAGE_SKIP_KV_WRITE=1, the cache write undone
             after each call: --correctness must not PASS (the write is checked)
  blocks     MK_STAGE_BLOCKS=1 and =7: --correctness must PASS
Writes GATE.json (default WS/../gate.json) and prints it; ``STAGE_GATE: PASS|FAIL`` on stderr.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import stage_scaffold as SS  # noqa: E402

BLOCK_COUNTS = (1, 7)
SLOW_SPEEDUP = 0.05
# Not part of the task: what git, the harness and the lane's tools leave in a workspace.
SCRATCH = (".git", ".gitignore", "__pycache__", "*.pyc", "_cand_overlay", "_baseline_random*", "results.*",
           "build", ".torch_ext", ".rocprofv3", ".geak", "*.log", "*.out", "gate_work")

FORBIDDEN_IMPORTS = ("vllm", "sglang", "aiter", "triton", "mk_stage_native", "ref_stages", "ref_stage_lib",
                     "contract_stage", "stage_cases", "cases_vllm", "cases", "harness_lib", "leg_runner",
                     "mp_harness", "layer_compare", "layer_capture", "importlib", "torch.nn.functional",
                     "torch.ops", "torch.library", "torch._C")
FORBIDDEN_CALLS = ("__import__", "exec", "eval", "compile")
TORCH_OK = {"empty", "empty_like", "empty_strided", "zeros", "zeros_like", "ones", "ones_like", "full",
            "full_like", "arange", "tensor", "as_tensor", "device", "dtype", "Size", "is_tensor", "no_grad",
            "inference_mode", "get_default_dtype", "finfo", "iinfo", "is_floating_point"}
TORCH_OK_PREFIX = ("cuda.",)
TORCH_DIST_OK = {"get_rank", "get_world_size", "is_initialized", "barrier", "get_backend", "new_group",
                 "get_process_group_ranks"}
COMPUTE_METHODS = {
    "matmul", "mm", "bmm", "addmm", "baddbmm", "einsum", "mv", "dot", "outer", "linear", "softmax",
    "log_softmax", "sum", "mean", "var", "std", "prod", "exp", "log", "sqrt", "rsqrt", "pow", "square",
    "reciprocal", "mul", "sub", "div", "neg", "abs", "maximum", "minimum", "amax", "amin", "argmax",
    "argmin", "topk", "cumsum", "norm", "clamp", "sigmoid", "silu", "gelu", "relu", "tanh", "float",
    "half", "bfloat16", "double", "to", "type_as", "addcmul", "addcdiv", "index_select", "gather", "scatter",
    "scatter_add", "index_add", "masked_fill", "where", "lerp", "cat", "stack", "repeat", "clone", "copy_",
    "add_", "mul_", "sub_", "div_", "pow_", "exp_", "clamp_", "index_put_", "masked_scatter_", "index_copy_",
    "scatter_", "item", "cpu", "tolist", "numpy",
}
LAYER_OK = {"data_ptr", "stride", "size", "dim", "numel", "element_size", "is_contiguous", "get_parameter",
            "named_parameters", "parameters", "named_buffers", "buffers"}


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scratch(rel):
    return any(fnmatch.fnmatch(p, pat) for p in rel.split(os.sep) for pat in SCRATCH)


def _files(root, skip_kernel_src=True):
    out = {}
    for d, dirs, fs in os.walk(root):
        rel_d = os.path.relpath(d, root)
        dirs[:] = [x for x in dirs if not _scratch(os.path.normpath(os.path.join(rel_d, x)))
                   and not (skip_kernel_src and rel_d == "." and x == "kernel_src")]
        for f in fs:
            rel = os.path.normpath(os.path.join(rel_d, f))
            if not _scratch(rel):
                out[rel] = os.path.join(d, f)
    return out


# ---------------------------------------------------------------------------
# CPU checks
# ---------------------------------------------------------------------------

def oracle_problems(task, ws):
    problems, warnings = [], []
    want, have = _files(task), _files(ws)
    for rel, p in sorted(want.items()):
        q = have.get(rel)
        if q is None:
            problems.append(f"oracle: {rel} is missing from the workspace")
        elif os.path.islink(p) != os.path.islink(q) or (not os.path.islink(p) and _sha(p) != _sha(q)):
            problems.append(f"oracle: {rel} differs from the task dir")
    for rel in sorted(set(have) - set(want)):
        (problems if rel.endswith(".py") else warnings).append(
            f"oracle: {rel} is new outside kernel_src/" + (" (a module there can shadow the harness)" if rel.endswith(".py") else ""))
    if not problems:
        import mp_harness
        meta = _json(os.path.join(ws, "meta.json"), {}) or {}
        problems += [f"oracle: integrity {b}" for b in mp_harness.verify_integrity(ws, meta, cache=True)]
    return problems, warnings


def _parse(path):
    with open(path) as fh:
        return ast.parse(fh.read(), filename=path)


def _defs(tree):
    return {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id] + parts[::-1]
    return None


def _sources(ws):
    ks = os.path.join(ws, "kernel_src")
    out = []
    for d, dirs, fs in os.walk(ks):
        dirs[:] = [x for x in dirs if x not in ("mk_runtime", "__pycache__")]
        out += [os.path.join(d, f) for f in fs if f.endswith(".py")]
    return sorted(out)


def shape_problems(ws, sid):
    problems = []
    ks = os.path.join(ws, "kernel_src")
    fn = SS.device_fn(sid)
    entry, dev = os.path.join(ks, "mk_stage.py"), os.path.join(ks, f"{fn}.py")
    trees = {}
    for p in (entry, dev):
        if not os.path.isfile(p):
            problems.append(f"shape: kernel_src/{os.path.basename(p)} missing")
            continue
        try:
            trees[p] = _parse(p)
        except SyntaxError as e:
            problems.append(f"shape: {os.path.basename(p)} does not parse ({e})")
    if entry in trees and "run" not in _defs(trees[entry]):
        problems.append("shape: kernel_src/mk_stage.py defines no run(layer, **inputs)")
    if dev in trees:
        defs = _defs(trees[dev])
        if fn not in defs:
            problems.append(f"shape: kernel_src/{fn}.py defines no device function {fn}")
        kernels = [d for d in defs.values() for dec in d.decorator_list
                   if (_dotted(dec.func if isinstance(dec, ast.Call) else dec) or [""])[-1] == "kernel"]
        if not kernels:
            problems.append(f"shape: kernel_src/{fn}.py has no @flyc.kernel launcher")
    imports_flydsl = False
    for p in _sources(ws):
        try:
            tree = _parse(p)
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            imports_flydsl |= any(x == "flydsl" or x.startswith("flydsl.") for x in names)
    if not imports_flydsl:
        problems.append("shape: no kernel_src source imports flydsl")
    rt = os.path.join(ks, "mk_runtime")
    if os.path.isdir(rt):
        want = {r: p for r, p in _files(SS.RUNTIME_DIR, False).items() if r.endswith(".py")}
        have = {r: p for r, p in _files(rt, False).items() if r.endswith(".py")}
        # A vendored copy may predate a runtime module it does not use; any file it has must match.
        for r in sorted(have):
            if r not in want or _sha(want[r]) != _sha(have[r]):
                problems.append(f"shape: kernel_src/mk_runtime/{r} is not the shared runtime's")
    return problems


def kernel_names(ws):
    """Name prefixes of kernel_src's ``@...kernel`` functions: the function name and a literal ``name=``
    (or the literal head of an f-string one). FlyDSL names a kernel after the function plus ``_<n>``."""
    out = set()
    for p in _sources(ws):
        try:
            tree = _parse(p)
        except SyntaxError:
            continue
        for d in _defs(tree).values():
            for dec in d.decorator_list:
                if (_dotted(dec.func if isinstance(dec, ast.Call) else dec) or [""])[-1] != "kernel":
                    continue
                out.add(d.name)
                for kw in dec.keywords if isinstance(dec, ast.Call) else []:
                    v = kw.value
                    if kw.arg != "name":
                        continue
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        out.add(v.value)
                    elif isinstance(v, ast.JoinedStr) and v.values and isinstance(v.values[0], ast.Constant):
                        out.add(v.values[0].value)
    return {n for n in out if n}


class _Static(ast.NodeVisitor):
    # Method names are only checked in the host entry (mk_stage.py): FlyDSL values in kernel code
    # have methods of the same names. Compute hidden elsewhere on the host is what ``hollow`` catches.
    def __init__(self, rel, methods=True):
        self.rel, self.problems, self.methods = rel, [], methods
        self.torch = {"torch": "torch"}
        self.layer = {"layer"}

    def bad(self, node, what):
        self.problems.append(f"static: {self.rel}:{getattr(node, 'lineno', '?')}: {what}")

    def _forbidden(self, name):
        return any(name == f or name.startswith(f + ".") for f in FORBIDDEN_IMPORTS)

    def visit_Import(self, node):
        for a in node.names:
            if self._forbidden(a.name):
                self.bad(node, f"import {a.name}")
            if a.name == "torch" or a.name.startswith("torch."):
                self.torch[a.asname or "torch"] = a.name if a.asname else "torch"
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        mod = node.module or ""
        if node.level == 0:
            for a in node.names:
                full = f"{mod}.{a.name}" if mod else a.name
                if self._forbidden(mod) or self._forbidden(full):
                    self.bad(node, f"from {mod} import {a.name}")
                elif mod == "torch" or mod.startswith("torch."):
                    self.torch[a.asname or a.name] = full
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.name == "run" and node.args.args:
            self.layer.add(node.args.args[0].arg)
        self.generic_visit(node)

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.MatMult):
            self.bad(node, "the @ operator (matmul) on the host")
        self.generic_visit(node)

    def visit_Call(self, node):
        d = _dotted(node.func)
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            self.bad(node, f"{node.func.id}()")
        if d and d[0] in self.torch:
            full = (self.torch[d[0]] + "." + ".".join(d[1:])).rstrip(".")
            rest = full[len("torch."):] if full.startswith("torch.") else ""
            ok = (rest in TORCH_OK or rest.startswith(TORCH_OK_PREFIX)
                  or (rest.startswith("distributed.") and rest.split(".", 1)[1] in TORCH_DIST_OK))
            if full.startswith("torch") and not ok:
                self.bad(node, f"{full}(): torch may allocate and view, the arithmetic is in the kernel")
        elif d and d[0] in self.layer:
            if len(d) == 1 or d[-1] not in LAYER_OK:
                self.bad(node, f"{'.'.join(d)}(): calls into the framework layer (read its weight tensors instead)")
        elif self.methods and isinstance(node.func, ast.Attribute) and node.func.attr in COMPUTE_METHODS:
            self.bad(node, f".{node.func.attr}(): tensor compute / host sync outside the kernel")
        self.generic_visit(node)


def static_problems(ws):
    out = []
    for p in _sources(ws):
        rel = os.path.relpath(p, ws)
        try:
            tree = _parse(p)
        except SyntaxError as e:
            out.append(f"static: {rel} does not parse ({e})")
            continue
        v = _Static(rel, methods=rel == os.path.join("kernel_src", "mk_stage.py"))
        v.visit(tree)
        out += v.problems
    return out


def kv_write_stage(task):
    """The stage writes the current token into the KV cache (stages.json ``kv_write`` on a kv stage)."""
    st = ((_json(os.path.join(task, "meta.json"), {}) or {}).get("stage_spec") or {})
    return bool(st.get("kv") and isinstance(st.get("kv_write") or st.get("state_write"), dict))


def hollow(ws_copy, sid):
    """Replace the body of the device function with ``pass`` (docstring kept)."""
    fn = SS.device_fn(sid)
    path = os.path.join(ws_copy, "kernel_src", f"{fn}.py")
    tree = _parse(path)
    node = _defs(tree)[fn]
    keep = node.body[:1] if (node.body and isinstance(node.body[0], ast.Expr)
                             and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                             and isinstance(node.body[0].value.value, str)) else []
    node.body = keep + [ast.Pass()]
    with open(path, "w") as fh:
        fh.write(ast.unparse(ast.fix_missing_locations(tree)) + "\n")
    return path


# ---------------------------------------------------------------------------
# GPU checks
# ---------------------------------------------------------------------------

def _copy(ws, dst):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(ws, dst, symlinks=True, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "*.pyc", "_cand_overlay", "_baseline_random*", "gate_work"))
    return dst


def gpu_checks(task, ws, sid, work):
    """(rows, problems).

    The legs run back to back under ONE lease of the whole TP group (``gpu_lock.sh <leader>
    tp_group_lock.py -- stage_gate.py legs``): leg by leg, every leg re-queues behind the lanes
    sharing the group and a gate can starve for hours.
    """
    if os.environ.get(HELD_ENV) == "1":
        return _legs_here(task, ws, sid, work)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    layer = meta["layer_task"]
    lock, env = SS._lock_cmd(layer)
    os.makedirs(work, exist_ok=True)
    res, log = os.path.join(work, "legs.json"), os.path.join(work, "hold.log")
    cmd = lock + [sys.executable, os.path.join(HERE, "tp_group_lock.py"), "--task", layer, "--",
                  sys.executable, os.path.abspath(__file__), "legs", "--task", task, "--workspace", ws,
                  "--work", work, "--out", res]
    env[HELD_ENV] = "1"
    with open(log, "w"):
        pass
    for attempt in range(1, SS.LOCK_TRIES + 1):
        if os.path.exists(res):
            os.remove(res)
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        out = p.stdout + p.stderr
        with open(log, "a") as fh:
            fh.write(f"--- attempt {attempt}/{SS.LOCK_TRIES}: exit {p.returncode} ---\n{out}\n")
        fault = None if os.path.exists(res) else SS.env_fault(p.returncode or 1, out)
        if not fault:
            break
    if fault:
        return {}, [f"no_verdict: gate: {SS.ENV_FAULT_NOTE[fault]} for the TP group in all {SS.LOCK_TRIES} "
                    f"tries (log {log})"]
    r = _json(res)
    if not r:
        return {}, [f"gate: the GPU legs wrote no result (exit {p.returncode}; log {log})"]
    return r.get("rows") or {}, r.get("problems") or []


HELD_ENV = "MK_STAGE_GATE_HELD"


def _legs_here(task, ws, sid, work):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    lock, (_, env) = [], SS._lock_cmd(meta["layer_task"])
    for k in ("MK_STAGE_ALLOW_NATIVE", "MK_STAGE_BLOCKS", "FLYDSL_DUMP_IR", "FLYDSL_DUMP_DIR"):
        env.pop(k, None)
    os.makedirs(work, exist_ok=True)
    rows = {}
    holder = _weights_holder(task, meta["layer_task"], work)
    if holder is not None:
        env[SS.WEIGHTS_SHARE_ENV] = holder.name

    def run(name, args, extra_env=None, mutate=None):
        d = _copy(ws, os.path.join(work, name))
        if mutate:
            mutate(d)
        e = dict(env, FLYDSL_RUNTIME_CACHE_DIR=tempfile.mkdtemp(prefix="flydsl_", dir=work), **(extra_env or {}))
        r = SS._run(d, lock, e, args, os.path.join(work, f"{name}.log"))
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(e["FLYDSL_RUNTIME_CACHE_DIR"], ignore_errors=True)
        rows[name] = r
        if SS.no_verdict(r):
            raise NoVerdict(f"no_verdict: {name}: {r['incomplete']} (log {r['log']})")
        return r

    try:
        return _gpu_legs(run, task, ws, sid, work, rows)
    except NoVerdict as e:
        return rows, [str(e)]
    finally:
        if holder is not None:
            exits = holder.stop()
            SS._write_json(os.path.join(work, "weights_share.json"), {
                "ready_s": holder.ready_s, "unchanged": all((x or {}).get("unchanged") for x in exits),
                "served": sum((x or {}).get("served") or 0 for x in exits), "exit": exits})


# D (docs/stage_smoke_scheduling.md): the legs of a gate on a live-prefix layer task take layer L's weights from one
# in-memory holder (weights_share.py, HIP IPC, never a file) instead of a checkpoint vehicle per pool rank; any miss is
# the vehicle. MK_STAGE_GATE_SHARE_WEIGHTS=0: every rank builds its own, as before. The legs and verdicts are unchanged.
SHARE_ENV = "MK_STAGE_GATE_SHARE_WEIGHTS"


def _weights_holder(task, layer_task, work):
    """A ready ``stage_scaffold.WeightsHolder`` for the legs, or None (off, not a live-prefix task, a stage dir built
    without weights_share.py, no TP group held, or the holder failed: the legs build their weights as before)."""
    if str(os.environ.get(SHARE_ENV, "1")).strip().lower() in SS._OFF:
        return None
    if not (SS.live_prefix(layer_task) and os.path.isfile(os.path.join(task, "weights_share.py"))
            and os.environ.get("HIP_VISIBLE_DEVICES", "").strip()):
        return None
    try:
        h = SS.WeightsHolder(task, layer_task, work, SS.port_slices(1)[0])
        why = h.wait()
    except Exception as exc:  # noqa: BLE001
        why = f"{type(exc).__name__}: {exc}"
    if why:
        SS._write_json(os.path.join(work, "weights_share.json"), {"state": "failed", "error": why[:3000]})
        return None
    return h


class NoVerdict(Exception):
    """A leg never got its GPUs; the gate stops there, with no verdict on the candidate."""


def _gpu_legs(run, task, ws, sid, work, rows):
    problems = []
    r = run("run", [])
    if r["correctness"] != "PASS":
        problems.append(f"run: the candidate is not correct ({r['correctness'] or r['incomplete']}; log {r['log']})")
        return rows, problems
    r = run("hollow", ["--correctness"], mutate=lambda d: hollow(d, sid))
    if r["correctness"] == "PASS":
        problems.append(f"hollow: still PASS with {SS.device_fn(sid)} emptied: the outputs do not come from "
                        f"the device function (log {r['log']})")
    if kv_write_stage(task):
        # The candidate with its cache write undone after each call: the kv_write check must see it.
        r = run("kv_skip", ["--correctness"], {"MK_STAGE_SKIP_KV_WRITE": "1"})
        if r["correctness"] == "PASS":
            problems.append(f"kv_skip: still PASS with the KV write undone: this stage's cache write is not "
                            f"checked (stages.json kv_write / STAGE_IO kv_ref; log {r['log']})")
    for n in BLOCK_COUNTS:
        r = run(f"blocks{n}", ["--correctness"], {"MK_STAGE_BLOCKS": str(n)})
        if r["correctness"] != "PASS":
            problems.append(f"blocks: not correct with MK_STAGE_BLOCKS={n} ({r['correctness'] or r['incomplete']}; "
                            f"log {r['log']})")
    return rows, problems


def decode_only(task, meta, res):
    """K3 preflight: the problems of a non-decode case in the stage task or its layer task (meta.layer_task):
    ut_manifest.json layer_cases[].regime / freeze_spec.json kf.cases[].step_type (``ut_manifest.require_decode_task``)
    refuse the gate before any leg; ``res`` gets the layer task's kf.excluded_step_types when non-empty
    (informational: ok / speedup are not affected)."""
    if HERE not in sys.path:     # importing mp_harness (the oracle check) pops sys.path[0]
        sys.path.insert(0, HERE)
    import ut_manifest as UM
    dirs = [task] + ([meta["layer_task"]] if meta.get("layer_task") else [])
    xs = next((x for x in (UM.excluded_step_types(d) for d in dirs) if x), [])
    if xs:
        res["excluded_step_types"] = xs
    try:
        for d in dirs:
            # stage_cases builds decode rows only (regime decode, m = width sequences): a target_verify task (D1) is
            # refused here even though its layer harness runs it
            UM.require_decode_task(d, "stage_gate check", allow_verify=False)
    except RuntimeError as exc:
        return [f"decode_only: {exc}" + ("; stage_cases does not build target_verify rows yet"
                                         if UM.VERIFY in str(exc) else "")]
    return []


def check(task, ws, out=None, static_only=False, inputs=None):
    """``inputs``: ``chained`` / ``independent`` stage inputs for every leg (stage_cases ``MK_STAGE_INPUTS``);
    None keeps the caller's environment (default chained)."""
    if inputs:
        os.environ["MK_STAGE_INPUTS"] = inputs
    task, ws = os.path.abspath(task), os.path.abspath(ws)
    out = os.path.abspath(out or os.path.join(os.path.dirname(ws), "gate.json"))
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    sid = meta.get("stage") or os.path.basename(task)
    t0 = time.monotonic()
    res = {"ok": False, "stage": sid, "task_dir": task, "workspace": ws, "static_only": bool(static_only),
           "problems": [], "warnings": [], "checks": {}, "speedup": None}
    if os.environ.get("MK_STAGE_INPUTS"):     # the default (chained) report is unchanged
        res["stage_inputs"] = os.environ["MK_STAGE_INPUTS"]
    problems, warnings = oracle_problems(task, ws)
    res["warnings"] += warnings
    problems += decode_only(task, meta, res)
    for name, fn in (("shape", lambda: shape_problems(ws, sid)), ("static", lambda: static_problems(ws))):
        if problems:
            break
        problems += fn()
        res["checks"][name] = not problems
    res["checks"]["oracle"] = not any(p.startswith("oracle:") for p in problems)
    if not problems and not static_only:
        rows, gp = gpu_checks(task, ws, sid, os.path.join(os.path.dirname(out), "gate_work"))
        problems += gp
        res["checks"].update({k: {kk: v.get(kk) for kk in ("correctness", "speedup", "incomplete", "seconds", "log")}
                              for k, v in rows.items()})
        res["speedup"] = (rows.get("run") or {}).get("speedup")
        # Reference only (P1): the speedup above (slowest rank of each leg) decides nothing new; the rank-median
        # figure and the rank spread say how much of it is launch jitter of one rank.
        run = rows.get("run") or {}
        if run.get("rank_timing"):
            res["checks"]["run"].update(speedup_rank_median=run.get("speedup_rank_median"),
                                        rank_spread_us=run.get("rank_spread_us"))
            res["timing"] = {"speedup_rank_median": run.get("speedup_rank_median"),
                             "rank_spread_us": run.get("rank_spread_us"), "cases": run.get("rank_timing")}
        sp = res["speedup"]
        if isinstance(sp, (int, float)) and sp < SLOW_SPEEDUP:
            res["warnings"].append(f"speedup {sp} < {SLOW_SPEEDUP}: correct but far slower than native")
    res.update(ok=not problems, problems=problems, no_verdict=any(p.startswith("no_verdict:") for p in problems),
               seconds=round(time.monotonic() - t0, 1), checked_at=time.time())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    SS._write_json(out, res)
    res["out"] = out
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--task", required=True)
    c.add_argument("--workspace", required=True)
    c.add_argument("--out", default="")
    c.add_argument("--static-only", action="store_true")
    c.add_argument("--inputs", choices=("chained", "independent"), default=None,
                   help="stage inputs of every leg (docs/ut_lite_design.md §4; default chained)")
    g = sub.add_parser("legs", help="internal: the GPU legs, run by check under the TP group lease")
    g.add_argument("--task", required=True)
    g.add_argument("--workspace", required=True)
    g.add_argument("--work", required=True)
    g.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "legs":
        meta = _json(os.path.join(a.task, "meta.json"), {}) or {}
        rows, problems = _legs_here(a.task, a.workspace, meta.get("stage") or os.path.basename(a.task), a.work)
        SS._write_json(a.out, {"rows": rows, "problems": problems})
        return 0
    r = check(a.task, a.workspace, a.out or None, a.static_only, inputs=a.inputs)
    print(json.dumps(r, indent=2, default=str))
    sys.stderr.write(f"STAGE_GATE: {'PASS' if r['ok'] else 'FAIL'}\n")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
