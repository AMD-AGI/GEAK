#!/usr/bin/env python3
"""Direct gate of Module B (DG-1..DG-12): the cold judge of one layer kernel candidate.  # new: judge_specs.md §6

Moved from OLD ``kernel_workflow/layer/scripts/fuse_gate.py`` (+ the parts of ``stage_gate.py``,
``stage_scaffold.py``, ``isa_resources.py`` and ``desc_shims.py`` it calls), route=direct only. Each moved function
carries ``# from: <OLD file>:<func>:<line> @044c6464`` (a tag without ``cut:`` = AST-identical body).

  check(task, ws, phase="direct"|"optimize", contract, meta_patch, work, gpu_ids)  -> the stage body

Order (OLD ``check``:3546 + ``_gpu_legs_direct``:3368): DG-1 oracle (the workspace = the frozen task outside
kernel_src/, ``meta.json`` = the task's + ``meta_patch``) -> DG-2 phase (+ S-16: a declared phase without hook
``probe_sequences`` is ``blocked``) -> DG-3 shape -> DG-4 static -> [GPU] DG-5 L1 (ISA dumped) -> DG-6 resources ->
(L1 failed: DG-9 probe, stop) -> DG-7 hollow -> DG-8 census -> DG-9 probe -> DG-10 backend refusal -> DG-11 speed
(warning) -> DG-12 verdict. Phase optimize (OLD ``_gpu_legs``:3260): L1 + hollow + census (+ resources + probe with
``meta.judge_options.optimize_full_gate``, S-13).

Cut vs OLD: phase fuse and L0 (stage dirs), the lane seal / t0fix profile stamp, ``guard_record`` / ``weights_scan``
records (S-22, record only in OLD), ``install`` (S-20). The GPU legs run inside the caller's lease
(``gpu_lock.sh group:<ids>`` around cold_verify): no nested lock and no ``tp_group_lock.py`` (D-9, as KUT).
CLI (internal, the census rank processes): ``direct_gate.py census-rank|census-ranks --task T --out D``.
"""
from __future__ import annotations

import argparse
import ast
import csv
import fnmatch
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
THIS = os.path.abspath(__file__)
LA = os.path.dirname(HERE)
C = json.load(open(os.path.join(HERE, "CONSTANTS.json")))

# from: kernel_workflow/layer/scripts/fuse_gate.py:PHASES:158 @044c6464 cut: "fuse" (route=direct only); values from CONSTANTS.json
PHASES = ("optimize", "direct")
TEMPLATE_FILLS = "template_fills.json"
# phase direct: what one gfx942 workgroup of a persistent kernel may use
DIRECT_LIMITS = dict(C["DIRECT_LIMITS"])
SCRATCH_BYTES_MAX = C["SCRATCH_BYTES_MAX"]
DIRECT_FIRST_STEP = {
    "oracle": "restore the pinned files of the workspace (only kernel_src/ is yours)",
    "compile": "fix the shape / static / build problem first; if mk_runtime is not the shared runtime, prepare again",
    "blocked": "the frozen task has no probe sequences for a declared phase (hook probe_sequences): the task must be "
               "re-frozen with them (kernel-ut); nothing in kernel_src/ can fix it",
}
LINKED = ("layer_weights", "reference_io")
OPTIONAL_LINKED = ("cache",)
FRAMEWORK_IMPORTS = ("vllm", "sglang")
SENTINEL = "spin_kernel"
SENTINEL_CYCLES = 100000
CENSUS_REPLAYS = C["CENSUS_REPLAYS"]
CENSUS_WARMUP = C["CENSUS_WARMUP"]
CENSUS_STACK_WAIT_S = 5.0
CENSUS_TAIL_CHARS = 1500
CENSUS_TIMEOUT_S = 1800
RUNTIME_OPTIONAL = tuple(C["RUNTIME_OPTIONAL"])
SLOW_SPEEDUP = C["SLOW_SPEEDUP"]
RUNTIME_DIR = os.path.join(LA, "runtime", "mk_runtime")

# from: kernel_workflow/layer/scripts/stage_gate.py:SCRATCH:60 @044c6464 cut: + fuse_gate.SCRATCH:172 extras, + "mk_ut/__pycache__"-style caches handled by __pycache__
SG_SCRATCH = (".git", ".gitignore", "__pycache__", "*.pyc", "_cand_overlay", "_baseline_random*", "results.*",
              "build", ".torch_ext", ".rocprofv3", ".geak", "*.log", "*.out", "gate_work")
SCRATCH = SG_SCRATCH + ("_calibrate.lock", "_fuse_*", "kernel_src.installing", "kernel_src.old_*")
COPY_IGNORE = (".git", "__pycache__", "*.pyc", "_cand_overlay", "_baseline_random*", "gate_work",
               ".torch_ext", ".rocprofv3", "build", "*.so", "*.o")
# from: kernel_workflow/layer/scripts/stage_gate.py:FORBIDDEN_IMPORTS:63 @044c6464 cut: + the new names of the harness / judge modules (DG-4: mk_ut, layer_hooks, hooks, rank_exec, synth_ref, controls_rt, overlay_setup, ut_gates, cold_verify, mkut, ref_lib, tol_rule, contract_finish, direct_gate)
FORBIDDEN_IMPORTS = ("vllm", "sglang", "aiter", "triton", "mk_stage_native", "ref_stages", "ref_stage_lib",
                     "contract_stage", "stage_cases", "cases_vllm", "cases", "harness_lib", "leg_runner",
                     "mp_harness", "layer_compare", "layer_capture", "importlib", "torch.nn.functional",
                     "torch.ops", "torch.library", "torch._C",
                     "mk_ut", "layer_hooks", "hooks", "rank_exec", "synth_ref", "controls_rt", "overlay_setup",
                     "ut_gates", "cold_verify", "mkut", "ref_lib", "tol_rule", "contract_finish", "direct_gate")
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
# from: kernel_workflow/layer/scripts/stage_scaffold.py:LOCK_TRIES:185 @044c6464
LOCK_TRIES = 4
LOCK_TIMEOUT_RE = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool"
                             r"|GPU \S+ still shows foreign work after)"
                             r"|GPU_GROUP: FAIL GPU \d+ of TP group .* (still locked after|shows foreign work)")
IPC_FAULT_RE = re.compile(r"hipIpcOpenMemHandle\b.*invalid device pointer")
ENV_FAULT_NOTE = {"lock": "GPU lock wait timed out", "ipc": "GPU IPC handle open failed"}
INSPECT_FAULT_RE = re.compile(r"Model architectures \[[^\]]*\] failed to be inspected")
# from: kernel_workflow/layer/scripts/fuse_gate.py:KV_LAYOUT_FILE:436 @044c6464
KV_LAYOUT_FILE = "mk_kv_layout.json"
GUARD_FILE = "mk_guard.json"
ENGAGE_LOG_CAP = 64 << 20     # bytes of leg logs scanned for engagement lines
# from: kernel_workflow/layer/scripts/fuse_gate.py:DESC_LAUNCH:2109 @044c6464
DESC_LAUNCH = ("build", "kernel_name")      # entry-module functions a launch goes through (desc static rule)
# from: kernel_workflow/layer/scripts/desc_shims.py:_ROUNDING_KW:285 @044c6464
_ROUNDING_KW = re.compile(r"""\brounding\s*=\s*['"](\w+)['"]""")
DESC_FILE = "mk_desc.json"      # == mk_runtime.desc.SPEC_FILE
# from: kernel_workflow/layer/scripts/fuse_gate.py:HARNESS_SCHEMA:2239 @044c6464 cut: + the module names the new rank runtime registers (layer_hooks, mk_ut_*)
HARNESS_SCHEMA = 1
HARNESS_SWAP = "cases.<_C.>env.layer -> fuse_gate._HarnessStub"
_EMPTY_GRAPH = "CUDA Graph is empty"
_SURFACE_HARNESS_MODS = ("cases", "cases_sglang", "cases_vllm", "mp_harness", "harness_lib", "layer_capture",
                         "layer_capture_sglang", "layer_compare",
                         "layer_hooks", "mk_ut_rank_exec", "mk_ut_compare", "mk_ut_integrity", "cases_vllm_mt",
                         "cases_sglang_mt")
_SURFACE_READY = ("Tensor", "TensorBase", "harness:", "env")
WINDOW_KEEP = ("phase", "stub", "empty_graph", "absent", "error", "regime")
DECODE_REGIME = "decode"
_ERROR_LINE_RE = re.compile(r"^Traceback \(most recent call last\)|\b\w*(?:Error|Exception)\b")
CENSUS_ERROR_SCAN = 1 << 20
# from: kernel_workflow/layer/scripts/stage_gate.py:REPORT_LINE:636 @044c6464
REPORT_LINE = "CORRECTNESS_REPORT: "    # mp_harness: the per-case report of a correctness run (json, <= 20000 chars)
_CASE_RX = re.compile(r'"case":\s*"((?:[^"\\]|\\.)*)",\s*"correct":\s*(true|false|null)')
_DECODE_CASE_RX = re.compile(r"^(?:w\d+_ctx\d+|fresh\d+$)")
# new: MKDRAFT-4 (drafter case sigs, KUT mt_cases.SIG_RE: de_r{R}q{Q}_ctx{C}.. / dd_r{R}_ctx{C}..)
_DRAFT_CASE_RX = re.compile(r"^(de)_r\d+q\d+_ctx\d+|^(dd)_r\d+_ctx\d+")
# new: DG-11 (U-R1): the speed lines in the new space form and the OLD colon / equals form
SPEED_RE = re.compile(r"^GEAK_GEOMEAN_SPEEDUP[ :=]+([0-9.eE+-]+)\s*$", re.M)
WEIGHTED_RE = re.compile(r"^GEAK_WEIGHTED_SPEEDUP[ :=]+([0-9.eE+-]+)\s*$", re.M)
# from: kernel_workflow/layer/scripts/isa_resources.py:_FIELDS:17 @044c6464
_FIELDS = {
    "vgpr": r"\.amdhsa_next_free_vgpr\s+(\d+)",
    "agpr_offset": r"\.amdhsa_accum_offset\s+(\d+)",
    "sgpr": r"\.amdhsa_next_free_sgpr\s+(\d+)",
    "lds_bytes": r"\.amdhsa_group_segment_fixed_size\s+(\d+)",
    "scratch_bytes": r"\.amdhsa_private_segment_fixed_size\s+(\d+)",
}
# new: DG-2 / S-16 (mt_cases.PHASES of the UT judge; draft / prefill / extend / idle are refused at Freeze)
SUPPORTED_PHASES = ("decode", "target_verify")
# new: MKDRAFT-4 (mt_cases.DRAFT_PHASES of the UT judge: the phases of a DRAFTER task, never with SUPPORTED_PHASES)
DRAFT_PHASES = ("draft_extend", "draft_decode")


# ---------------------------------------------------------------------------
# stage_gate / stage_scaffold helpers (moved)
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/stage_gate.py:_json:88 @044c6464
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# from: kernel_workflow/layer/scripts/stage_gate.py:_sha:96 @044c6464
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# from: kernel_workflow/layer/scripts/stage_gate.py:_files:108 @044c6464 rename: _files->_sg_files cut: the _scratch it calls is this module's (fuse_gate SCRATCH, a superset of stage_gate's: four more names, none in a runtime dir)
def _sg_files(root, skip_kernel_src=True):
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


# from: kernel_workflow/layer/scripts/stage_gate.py:_parse:144 @044c6464
def _parse(path):
    with open(path) as fh:
        return ast.parse(fh.read(), filename=path)


# from: kernel_workflow/layer/scripts/stage_gate.py:_defs:149 @044c6464
def _defs(tree):
    return {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


# from: kernel_workflow/layer/scripts/stage_gate.py:_dotted:153 @044c6464
def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id] + parts[::-1]
    return None


# from: kernel_workflow/layer/scripts/stage_gate.py:_sources:163 @044c6464
def _sources(ws):
    ks = os.path.join(ws, "kernel_src")
    out = []
    for d, dirs, fs in os.walk(ks):
        dirs[:] = [x for x in dirs if x not in ("mk_runtime", "__pycache__")]
        out += [os.path.join(d, f) for f in fs if f.endswith(".py")]
    return sorted(out)


# from: kernel_workflow/layer/scripts/stage_gate.py:kernel_names:219 @044c6464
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


# from: kernel_workflow/layer/scripts/stage_gate.py:_Static:244 @044c6464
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


# from: kernel_workflow/layer/scripts/stage_gate.py:NoVerdict:456 @044c6464
class NoVerdict(Exception):
    """A leg never got its GPUs; the gate stops there, with no verdict on the candidate."""


# from: kernel_workflow/layer/scripts/stage_gate.py:case_phase:641 @044c6464 cut: + MKDRAFT-4 draft sigs (de_r{R}q{Q}_ctx.. -> draft_extend, dd_r{R}_ctx.. -> draft_decode; KUT mt_cases.SIG_RE)
def case_phase(name):
    """The phase of a correctness report entry (``case``: a sig, ``seq[i]:<sig>``, ``random[i]:<sig>``,
    ``kv_write[i]:<sig>``, ...): ``target_verify`` for a verify sig (``tv_r{R}q{Q}_ctx...``, ``tv_fresh{t}``),
    ``decode`` for a decode sig (``w{T}_ctx...``, ``fresh{t}``), None for the rest (output_independence, graph_replay
    without a sig, ...)."""
    sig = str(name).rsplit(":", 1)[-1]
    if sig.startswith("tv_"):
        return "target_verify"
    if _DECODE_CASE_RX.match(sig):
        return "decode"
    return _draft_sig_phase(sig)


# new: MKDRAFT-4 (the phase a drafter case sig names: KUT mt_cases.SIG_RE de_r{R}q{Q} / dd_r{R}; None for any other)
def _draft_sig_phase(sig):
    m = _DRAFT_CASE_RX.match(str(sig))
    return None if m is None else ("draft_extend" if m.group(1) == "de" else "draft_decode")


# from: kernel_workflow/layer/scripts/stage_gate.py:report_cases:654 @044c6464
def report_cases(text):
    """``[(case, correct)]`` of the CORRECTNESS_REPORT lines in a leg's output (a truncated report still gives the
    entries before the cut); [] without one."""
    out = []
    for ln in (text or "").splitlines():
        if ln.startswith(REPORT_LINE):
            for m in _CASE_RX.finditer(ln):
                out.append((m.group(1), {"true": True, "false": False}.get(m.group(2))))
    return out


# from: kernel_workflow/layer/scripts/stage_gate.py:hollow_phase_problems:665 @044c6464
def hollow_phase_problems(r, phases, emptied):
    """A hollow leg that did not PASS (``r``: stage_scaffold._run's row) of a task with a phase besides decode:
    every phase must have a failing case in the leg's CORRECTNESS_REPORT (a candidate whose verify outputs do not
    come from the emptied kernel -- verify left on the native path, or in a kernel that was not emptied -- still
    passes its verify cases while the decode ones fail). Fail closed: a phase with no case in the report is a
    problem too. ``[]`` for a decode-only task or a PASS (judged by the caller)."""
    phases = [str(p) for p in phases or []]
    if not [p for p in phases if p != "decode"] or r.get("correctness") == "PASS":
        return []
    try:
        with open(r.get("log") or "", errors="replace") as fh:
            text = fh.read()
    except OSError:
        text = ""
    seen, failed = set(), set()
    for name, ok in report_cases(text):
        ph = case_phase(name)
        if ph is None:
            continue
        seen.add(ph)
        if ok is False:
            failed.add(ph)
    out = []
    for ph in phases:
        if ph not in seen:
            out.append(f"hollow: the hollow run's CORRECTNESS_REPORT has no {ph} case ({r.get('correctness') or r.get('incomplete')}; "
                       f"log {r.get('log')}): nothing shows the {ph} outputs come from {emptied}")
        elif ph not in failed:
            out.append(f"hollow: every {ph} case still PASS with {emptied} emptied: the {ph} outputs do not come "
                       f"from it (log {r.get('log')})")
    return out


# from: kernel_workflow/layer/scripts/stage_scaffold.py:device_fn:519 @044c6464
def device_fn(stage_id):
    return "stage_" + re.sub(r"\W", "_", str(stage_id))


# from: kernel_workflow/layer/scripts/stage_scaffold.py:env_fault:1393 @044c6464
def env_fault(code, out):
    """"lock" / "ipc" when the run died of its environment before judging the candidate, else None."""
    if code == 0 or "CORRECTNESS:" in out:
        return None
    if LOCK_TIMEOUT_RE.search(out):
        return "lock"
    if IPC_FAULT_RE.search(out):
        return "ipc"
    return None


# from: kernel_workflow/layer/scripts/stage_scaffold.py:no_verdict:1800 @044c6464
def no_verdict(r):
    """The run never got its GPUs: it neither passed nor failed the candidate."""
    return bool(r and r.get("no_verdict"))


# from: kernel_workflow/layer/scripts/stage_scaffold.py:inspect_cause:1435 @044c6464
def inspect_cause(out):
    """The child's own last error line when vLLM's model inspection failed (else None): the leg's
    tail only shows "failed to be inspected", the cause is in the "Error raised in subprocess" block."""
    if not INSPECT_FAULT_RE.search(out or ""):
        return None
    sub = out.split("Error raised in subprocess:", 1)[-1]
    errs = [ln.strip() for ln in sub.splitlines() if re.match(r"^\w+(\.\w+)*(Error|Exception)\b", ln.strip())]
    return errs[0] if errs else "see the leg log"



# placeholder for the class base below; rebound with every name by _bind_namespaces at the end
SG = types.SimpleNamespace(_Static=_Static)


# ---------------------------------------------------------------------------
# workspace, guard, CPU checks (DG-1..DG-4) (moved)
# ---------------------------------------------------------------------------


# from: kernel_workflow/layer/scripts/fuse_gate.py:_scratch:242 @044c6464
def _scratch(rel):
    return any(fnmatch.fnmatch(p, pat) for p in rel.split(os.sep) for pat in SCRATCH)


# from: kernel_workflow/layer/scripts/fuse_gate.py:_files:246 @044c6464
def _files(root):
    """Task files outside kernel_src/ and the linked data dirs, rel -> path."""
    out = {}
    for d, dirs, fs in os.walk(root):
        rel_d = os.path.relpath(d, root)
        dirs[:] = [x for x in dirs if not _scratch(os.path.normpath(os.path.join(rel_d, x)))
                   and not (rel_d == "." and (x == "kernel_src" or x in LINKED + OPTIONAL_LINKED))]
        for f in fs:
            rel = os.path.normpath(os.path.join(rel_d, f))
            if not _scratch(rel) and not (rel_d == "." and f in LINKED + OPTIONAL_LINKED):
                out[rel] = os.path.join(d, f)
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:tree_sha:260 @044c6464
def tree_sha(root):
    """sha256 over (relative path, content) of a source tree, caches excluded."""
    entries = []
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        entries += [os.path.join(d, f) for f in fs if not f.endswith(".pyc")]
    h = hashlib.sha256()
    for p in sorted(entries):
        h.update(os.path.relpath(p, root).encode() + b"\0")
        h.update(SG._sha(p).encode() if os.path.isfile(p) else b"-")
    return h.hexdigest()


# from: kernel_workflow/layer/scripts/fuse_gate.py:copy_ws:273 @044c6464
def copy_ws(src, dst):
    """A copy of a task / workspace; the large pinned data dirs become symlinks to the source's."""
    shutil.rmtree(dst, ignore_errors=True)
    src = os.path.abspath(src)

    def ignore(d, names):
        out = set(shutil.ignore_patterns(*COPY_IGNORE)(d, names))
        if os.path.abspath(d) == src:
            out |= {n for n in names if n in LINKED + OPTIONAL_LINKED}
        return out

    shutil.copytree(src, dst, symlinks=True, ignore=ignore)
    for x in LINKED + OPTIONAL_LINKED:
        if os.path.exists(os.path.join(src, x)):
            os.symlink(os.path.realpath(os.path.join(src, x)), os.path.join(dst, x))
    return dst


# from: kernel_workflow/layer/scripts/fuse_gate.py:candidate_ws_refusal:291 @044c6464
def candidate_ws_refusal(kernel_src, dst):
    """Why the gate must not replace ``dst`` (``<dir of --out>/workspace``) with its scratch copy, else None:
    ``dst`` is under version control (a lane / dev workspace: its history would be deleted) or holds the
    ``--kernel-src`` being checked."""
    dst = os.path.abspath(dst)
    if os.path.exists(os.path.join(dst, ".git")):
        return (f"{dst} is a git work tree (a lane / dev workspace); the gate replaces <dir of --out>/workspace "
                f"with its own copy -- put --out in another dir")
    ks = os.path.realpath(kernel_src)
    if ks == os.path.realpath(dst) or ks.startswith(os.path.realpath(dst) + os.sep):
        return f"--kernel-src {kernel_src} is inside {dst}, which the gate replaces -- put --out in another dir"
    return None


# from: kernel_workflow/layer/scripts/fuse_gate.py:scratch_ws_cache:320 @044c6464
def scratch_ws_cache(task, ws):
    """Give the gate's own scratch workspace (``candidate_ws``) a real, empty ``cache/`` when it has no cache entry
    (the task has none): every GPU leg's copy (copy_ws) then links that one dir, so the leg that builds the UT-lite
    live reference (synth_ref.save writes into <leg>/cache through the link) and the legs that only load it (census)
    share it. Never for the task dir itself; True when created. Not for a user's --workspace (check() calls this
    only with --kernel-src)."""
    c = os.path.join(ws, "cache")
    if os.path.lexists(c) or os.path.realpath(ws) == os.path.realpath(task):
        return False
    os.makedirs(c)
    return True


# from: kernel_workflow/layer/scripts/fuse_gate.py:_layer:360 @044c6464
def _layer(task):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    kind = meta.get("layer_kind")
    bind = meta.get("candidate_bind") or {}
    if not kind or not bind.get("file") or not bind.get("impl_attr"):
        raise SystemExit(f"{task}/meta.json: no layer_kind / candidate_bind (not a layer task)")
    return meta, kind, bind


# from: kernel_workflow/layer/scripts/fuse_gate.py:guard_engagement:1686 @044c6464
def guard_engagement(work):
    """gate.json ``guard.engagement`` (U3.2, record only): the engagement lines of this check, per leg from the
    MK_GUARD_REPORT decisions and from the leg logs left under ``work`` (``guard.parse_engagement``), and an overall
    verdict (``refused`` if any leg refused, ``engaged`` if every leg with a line engaged, ``no_line`` if none)."""
    G = _guard_module()
    legs = {}
    for p in sorted(glob.glob(os.path.join(work, "guard", "*", "guard.rank*.json"))):
        d = _json(p, {}) or {}
        legs.setdefault(os.path.basename(os.path.dirname(p)), []).extend(
            G.engagement_line(x["engagement"]) for x in d.get("decisions") or []
            if x.get("phase") == "admit" and isinstance(x.get("engagement"), dict))
    out = {"legs": {}, "logs": None, "verdict": "no_line"}
    for leg, lines in sorted(legs.items()):
        r = G.parse_engagement("\n".join(lines))
        out["legs"][leg] = {k: r[k] for k in ("verdict", "kind", "ranks", "categories", "reasons")}
    text, size = [], 0
    for p in sorted(glob.glob(os.path.join(work, "**", "*.log"), recursive=True)):
        try:
            if size > ENGAGE_LOG_CAP:
                break
            with open(p, errors="replace") as fh:
                t = fh.read(ENGAGE_LOG_CAP)
            size += len(t)
            text += [x for x in t.splitlines() if G.ENGAGE_TAG + "{" in x]
        except OSError:
            continue
    lg = G.parse_engagement("\n".join(text))
    out["logs"] = {k: lg[k] for k in ("verdict", "kind", "ranks", "categories", "reasons")}
    out["logs"]["lines"] = len(lg["lines"])
    vs = [v["verdict"] for v in out["legs"].values()] + ([lg["verdict"]] if lg["lines"] else [])
    out["verdict"] = "refused" if "refused" in vs else "engaged" if vs else "no_line"
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:backend_gate_problems:1720 @044c6464
def backend_gate_problems(eng):
    """Problems of a check whose candidate leg the guard refused with category ``backend`` (``guard_engagement``'s
    record): mk_guard.json ``backends`` come from the serving engine's layer (capture / ``--backends``), the gate runs
    the layer the harness rebuilds; when the two differ, the candidate silently ran native and the verdict would be
    about the native layer. Fail loudly instead, with the guard's reason."""
    if not isinstance(eng, dict):
        return []
    recs = list((eng.get("legs") or {}).items()) + ([("logs", eng["logs"])] if isinstance(eng.get("logs"), dict)
                                                     else [])
    out = []
    for leg, r in recs:
        if "backend" in (r.get("categories") or []):
            why = next((x for x in r.get("reasons") or [] if str(x).startswith("backend")), "")
            out.append(f"guard: the harness-built layer was refused with category backend ({leg}: {why[:400]}): "
                       f"mk_guard.json backends / moe_topk_order do not match the layer the gate runs; re-record "
                       f"them from it (mk_runtime.guard.backend_record of the LayerEnv layer, guard_retrofit "
                       f"--backends) or fix the regime")
            break
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_is_kernel:1895 @044c6464
def _is_kernel(fn):
    return any((SG._dotted(d.func if isinstance(d, ast.Call) else d) or [""])[-1] == "kernel"
               for d in fn.decorator_list)


# from: kernel_workflow/layer/scripts/fuse_gate.py:kernel_functions:1900 @044c6464
def kernel_functions(tree):
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_kernel(n)]


# from: kernel_workflow/layer/scripts/fuse_gate.py:direct_boundary_problems:2005 @044c6464
def direct_boundary_problems(ws, stage_ids, kind=None):
    """Phase direct: every stage keeps exactly one ``stage_<id>`` function in kernel_src/ (outside
    mk_runtime/), and something in kernel_src/ references it besides its own definition (the boundary
    is the code that runs, not a leftover). docs/direct_layer.md §4."""
    problems = []
    defs, uses = {}, {}
    for p in SG._sources(ws):
        try:
            tree = SG._parse(p)
        except SyntaxError:
            continue
        rel = os.path.relpath(p, ws)
        base = os.path.basename(p)
        # a standalone launcher (mk_stage.py, mk_stage_<id>.py: prepare copies the template's in) does not
        # make the boundary the code the layer kernel runs
        launcher = base == "mk_stage.py" or base.startswith("mk_stage_")
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.setdefault(n.name, []).append(rel)
            elif launcher:
                continue
            elif isinstance(n, ast.Name):
                uses.setdefault(n.id, set()).add(rel)
            elif isinstance(n, ast.Attribute):
                uses.setdefault(n.attr, set()).add(rel)
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    uses.setdefault(a.asname or a.name, set()).add(rel)
    if not stage_ids:
        problems.append("shape: no contract stages to check (pass --contract; route=direct keeps one stage_<id> "
                        "per stage)")
    for sid in stage_ids:
        fn = SS.device_fn(sid)
        where = defs.get(fn) or []
        if not where:
            problems.append(f"shape: no {fn} function in kernel_src/ (route=direct keeps one device function per "
                            f"stage, with the stage's ports; the probe and a fallback need it)")
        elif len(where) > 1:
            problems.append(f"shape: {fn} is defined {len(where)} times ({', '.join(sorted(where))}): one source per "
                            f"stage boundary")
        else:
            kfile = f"kernel_src/mk_{kind}.py" if kind else None
            # its own file does not count (a template's standalone kernel calls it), unless that file is the
            # layer kernel itself
            used = {f for f in uses.get(fn, ()) if f != where[0] or f == kfile}
            if not used:
                problems.append(f"shape: {fn} (in {where[0]}) is never called or imported from the layer kernel "
                                f"(mk_{kind or '<kind>'}.py or a module it uses): the layer kernel must run the stage "
                                f"through it")
    return problems


# from: kernel_workflow/layer/scripts/fuse_gate.py:_AdapterStatic:2057 @044c6464
class _AdapterStatic(SG._Static):
    """The adapter may build on the framework class, not run the framework's submodules."""

    def __init__(self, rel, own):
        super().__init__(rel, methods=False)
        self.own = set(own)

    def _forbidden(self, name):
        if name.split(".")[0] in FRAMEWORK_IMPORTS:
            return False
        return super()._forbidden(name)

    def visit_Call(self, node):
        d = SG._dotted(node.func)
        if d and d[0] == "self" and len(d) >= 2 and d[1] not in self.own and d[-1] not in SG.LAYER_OK:
            self.bad(node, f"{'.'.join(d)}(): runs the framework layer's own code (the eligible path is the "
                           f"kernel; the native path is super().forward)")
        super().visit_Call(node)


# from: kernel_workflow/layer/scripts/fuse_gate.py:static_problems:2088 @044c6464
def static_problems(ws, bind):
    out = []
    adapter = os.path.abspath(os.path.join(ws, bind["file"]))
    for p in SG._sources(ws):
        rel = os.path.relpath(p, ws)
        try:
            tree = SG._parse(p)
        except SyntaxError as e:
            out.append(f"static: {rel} does not parse ({e})")
            continue
        if os.path.abspath(p) == adapter or _shared_shim(ws, p):
            own = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            v = _AdapterStatic(rel, own)
        else:
            base = os.path.basename(p)
            v = SG._Static(rel, methods=base == "mk_stages.py" or base.startswith("mk_stage_"))
        v.visit(tree)
        out += v.problems
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_guard_calls:1511 @044c6464
def _guard_calls(tree):
    """Line numbers of ``guard.admit(...)`` calls in an adapter (``from mk_runtime import guard [as G]``,
    ``import mk_runtime.guard as G``, ``from mk_runtime.guard import admit [as A]``), and whether it imports it."""
    mods, funcs = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "mk_runtime":
            mods |= {a.asname or a.name for a in n.names if a.name == "guard"}
        elif isinstance(n, ast.ImportFrom) and n.module == "mk_runtime.guard":
            funcs |= {a.asname or a.name for a in n.names if a.name == "admit"}
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name == "mk_runtime.guard":
                    mods.add(a.asname or "mk_runtime.guard")
    lines = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            d = SG._dotted(n.func)
            if d and ((len(d) >= 2 and d[-1] == "admit" and ".".join(d[:-1]) in mods) or (len(d) == 1 and d[0] in funcs)):
                lines.append(n.lineno)
    return sorted(lines), bool(mods or funcs)


# from: kernel_workflow/layer/scripts/fuse_gate.py:_guard_init_calls:1533 @044c6464
def _guard_init_calls(tree, kw="init"):
    """Line numbers of the adapter's ``guard.admit`` calls that pass ``init=`` (U5: the lazy state built inside the
    guard, so an init exception is a refusal) -- or ``kw=`` (``group``: a collective decision) -- out of
    ``_guard_calls``."""
    lines, _ = _guard_calls(tree)
    return sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and n.lineno in lines
                  and any(k.arg == kw for k in n.keywords))


# from: kernel_workflow/layer/scripts/fuse_gate.py:desc_static_problems:2112 @044c6464
def desc_static_problems(ws, bind, contract=None):
    """W1, desc kernels only (kernel_src/mk_guard.json ``desc``; [] otherwise -- every other kernel's static check is
    unchanged). The guard frees the build-param dims (``null``) because the kernel is built for the live descriptor;
    these rules make that true of the source:

    - the adapter calls ``mk_runtime.desc.variant`` (``from mk_runtime import desc [as D]`` + ``D.variant(...)``,
      ``import mk_runtime.desc as D``, ``from mk_runtime.desc import variant``) and passes ``desc=`` to every
      ``guard.admit``;
    - the adapter never launches the entry module imported directly (``import mk_<kind> as K`` / ``from mk_<kind>
      import build`` then ``K.build(...)`` / ``K.kernel_name(...)``): that module keeps the Contract's constants;
      reading other constants off it (``K.HIDDEN``) is allowed;
    - the entry module (mk_desc.json ``entry``) exists and reads ``__mk_desc_tag__`` (its kernel / launcher name
      carries the layout's tag: one FlyDSL cache entry per layout);
    - the adapter's ``WIDTHS`` literal (when it has one) is within mk_desc.json ``supports.width``;
    - mk_guard.json ``numerics`` is the build's all-reduce rounding (``desc_shims.ar_numerics`` of the kernel_src and
      ``contract``: unambiguous and equal)."""
    ks = os.path.join(ws, "kernel_src")
    doc = _json(os.path.join(ks, GUARD_FILE))
    if not isinstance(doc, dict) or not isinstance(doc.get("desc"), dict):
        return []
    DS = _here("desc_shims")
    rel = bind["file"]
    spec = _json(os.path.join(ks, str(doc["desc"].get("spec") or DS.DESC_FILE)))
    if not isinstance(spec, dict) or not isinstance(spec.get("entry"), str):
        return [f"static: desc kernel: kernel_src/{doc['desc'].get('spec') or DS.DESC_FILE} is missing or names no "
                f"entry"]
    entry = spec["entry"]
    out = []
    try:
        tree = SG._parse(os.path.join(ws, rel))
    except (OSError, SyntaxError) as e:
        return [f"static: desc kernel: {rel} cannot be read ({type(e).__name__})"]
    dmods, vfuncs, emods, efuncs = set(), set(), set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "mk_runtime":
            dmods |= {a.asname or a.name for a in n.names if a.name == "desc"}
        elif isinstance(n, ast.ImportFrom) and n.module == "mk_runtime.desc":
            vfuncs |= {a.asname or a.name for a in n.names if a.name == "variant"}
        elif isinstance(n, ast.ImportFrom) and n.module == entry:
            efuncs |= {a.asname or a.name for a in n.names if a.name in DESC_LAUNCH}
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name == "mk_runtime.desc":
                    dmods.add(a.asname or "mk_runtime.desc")
                elif a.name == entry:
                    emods.add(a.asname or entry)
    variant, launch = [], []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            d = SG._dotted(n.func)
            if not d:
                continue
            if (len(d) >= 2 and d[-1] == "variant" and ".".join(d[:-1]) in dmods) or (len(d) == 1 and d[0] in vfuncs):
                variant.append(n.lineno)
            if (len(d) == 2 and d[0] in emods and d[1] in DESC_LAUNCH) or (len(d) == 1 and d[0] in efuncs):
                launch.append(n.lineno)
    if not variant:
        out.append(f"static: {rel}: a desc kernel's adapter must build the kernel through mk_runtime.desc.variant "
                   f"(the build-param dims are free in {GUARD_FILE}); it never calls it")
    if launch:
        out.append(f"static: {rel}:{launch[0]}: launches the entry module {entry} imported directly (its constants "
                   f"are the Contract's); launch the module desc.variant returns")
    admits, _ = _guard_calls(tree)
    nodesc = sorted(set(admits) - set(_guard_init_calls(tree, kw="desc")))
    if nodesc:
        out.append(f"static: {rel}:{nodesc[0]}: guard.admit without desc= in a desc kernel (the descriptor must be "
                   f"validated against mk_desc.json)")
    ep = os.path.join(ks, entry + ".py")
    try:
        etree = SG._parse(ep)
        tagged = any((isinstance(n, ast.Name) and n.id == "__mk_desc_tag__") or
                     (isinstance(n, ast.Constant) and n.value == "__mk_desc_tag__") for n in ast.walk(etree))
        if not tagged:
            out.append(f"static: kernel_src/{entry}.py never reads __mk_desc_tag__: its kernel / launcher name must "
                       f"carry the layout's key tag")
    except (OSError, SyntaxError) as e:
        out.append(f"static: desc kernel entry kernel_src/{entry}.py cannot be read ({type(e).__name__})")
    widths = next((n.value for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "WIDTHS"), None)
    try:
        widths = ast.literal_eval(widths) if widths is not None else None
    except ValueError:
        widths = None
    sw = (spec.get("supports") or {}).get("width")
    if isinstance(widths, (tuple, list)) and isinstance(sw, list) and set(widths) - set(sw):
        out.append(f"static: {rel} WIDTHS {list(widths)} outside mk_desc.json supports.width {sw} (a call of another "
                   f"width would be refused for good at admit)")
    num, _, nprob = DS.ar_numerics(ks, contract if contract and os.path.isdir(contract) else None, entry)
    if nprob:
        out += [f"static: desc kernel numerics: {x}" for x in nprob]
    elif num != (doc.get("numerics") or {}):
        out.append(f"static: {GUARD_FILE} numerics {doc.get('numerics')} != the build's {num} (Contract allreduce.round"
                   f" / {entry}.AR_ROUND / rounding= literals)")
    return out


# from: kernel_workflow/layer/scripts/desc_shims.py:literals:178 @044c6464
def literals(path):
    """``{CONST: value}`` of the module's top-level ``CONST = <literal>`` assignments (the first of each name)."""
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out.setdefault(node.targets[0].id, ast.literal_eval(node.value))
            except ValueError:
                continue
    return out


# from: kernel_workflow/layer/scripts/desc_shims.py:_user_modules:192 @044c6464
def _user_modules(ks):
    out = {}
    for f in sorted(os.listdir(ks)) if os.path.isdir(ks) else []:
        if f.endswith(".py") and (f.startswith("stage_") or f.startswith("mk_")) and f != "mk_adapter.py":
            out[f[:-3]] = os.path.join(ks, f)
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:hollow:2208 @044c6464
def hollow(ws_copy, kind):
    """Empty every kernel function of mk_<kind>.py (docstring kept)."""
    path = os.path.join(ws_copy, "kernel_src", f"mk_{kind}.py")
    tree = SG._parse(path)
    names = []
    for node in kernel_functions(tree):
        keep = node.body[:1] if (node.body and isinstance(node.body[0], ast.Expr)
                                 and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                                 and isinstance(node.body[0].value.value, str)) else []
        node.body = keep + [ast.Pass()]
        names.append(node.name)
    with open(path, "w") as fh:
        fh.write(ast.unparse(ast.fix_missing_locations(tree)) + "\n")
    return names



# ---------------------------------------------------------------------------
# census (DG-8) (moved)
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/fuse_gate.py:_harness_env:2244 @044c6464
def _harness_env(cases_mod):
    """(env, where) of a task's cases module whose ``call`` ends in ``env.forward`` -> ``env.layer(...)``: the
    generated ``cases._C.env`` (freeze_layer), else ``cases.env``; (None, reason) when there is none."""
    c = getattr(cases_mod, "_C", None)
    for env, where in ((getattr(c, "env", None) if c is not None else None, "cases._C.env"),
                       (getattr(cases_mod, "env", None), "cases.env")):
        if env is not None and hasattr(env, "layer") and callable(getattr(env, "forward", None)):
            return env, where
    return None, "the task's cases module has no _C.env / env with a .layer and a .forward (a hand-written cases.py)"


# from: kernel_workflow/layer/scripts/fuse_gate.py:_describe:2255 @044c6464
def _describe(x, depth=0):
    """A JSON descriptor of a layer output element (audit only)."""
    if x is None:
        return None
    if hasattr(x, "dtype") and hasattr(x, "shape") and callable(getattr(x, "stride", None)):
        try:
            return {"dtype": str(x.dtype), "shape": list(x.shape), "stride": list(x.stride())}
        except Exception:  # noqa: BLE001
            return {"type": type(x).__name__}
    c = getattr(x, "contribution", None)
    if c is not None and depth < 2:
        return {"type": type(x).__name__, "value": _describe(getattr(c, "value", None), depth + 1)}
    if isinstance(x, (tuple, list)) and depth < 2:
        return [_describe(e, depth + 1) for e in x]
    return {"type": type(x).__name__}


# from: kernel_workflow/layer/scripts/fuse_gate.py:_tensor_subclasses:2272 @044c6464
def _tensor_subclasses(x, depth=0):
    """Type names of the tensor-like objects in a layer output element that are not plain torch.Tensor / Parameter
    (a subclass's ``__torch_function__`` would run on the harness's ops around the layer)."""
    torch = sys.modules.get("torch")
    if x is None or torch is None or depth > 2:
        return []
    if isinstance(x, torch.Tensor):
        return [] if type(x) in (torch.Tensor, torch.nn.Parameter) else [type(x).__qualname__]
    c = getattr(x, "contribution", None)
    if c is not None:
        return _tensor_subclasses(getattr(c, "value", None), depth + 1)
    if isinstance(x, (tuple, list)):
        return [n for e in x for n in _tensor_subclasses(e, depth + 1)]
    return []


# from: kernel_workflow/layer/scripts/fuse_gate.py:_output_guard:2288 @044c6464
def _output_guard(elems):
    """The stub's tamper record of the learning call (the real layer's output): tensor subclasses in it, and the
    torch function / dispatch modes left pushed when the layer returned (both reach the harness ops around it)."""
    out = {"subclass": sorted({n for e in elems for n in _tensor_subclasses(e)})}
    torch = sys.modules.get("torch")
    try:
        out["modes"] = int(torch._C._len_torch_function_stack()) + int(torch._C._len_torch_dispatch_stack())
    except Exception:  # noqa: BLE001 -- an older torch: not recorded
        out["modes"] = None
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_fingerprint:2308 @044c6464
def _fingerprint(v):
    """A process-independent id of a callable: kind, module, qualname, code location and bytes (functools.wraps
    copies the names, not the code); None for a non-callable."""
    if isinstance(v, (classmethod, staticmethod, property)):
        v = v.fget if isinstance(v, property) else v.__func__
    if not callable(v):
        return None
    f = getattr(v, "__func__", v)
    code = getattr(f, "__code__", None)
    parts = [type(v).__name__, str(getattr(f, "__module__", "")),
             str(getattr(f, "__qualname__", getattr(f, "__name__", "")))]
    if code is not None:
        parts += [os.path.basename(code.co_filename), str(code.co_firstlineno),
                  hashlib.sha1(code.co_code).hexdigest()[:12]]
    if hasattr(f, "__wrapped__"):
        parts.append("wrapped")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


# from: kernel_workflow/layer/scripts/fuse_gate.py:_surface:2327 @044c6464
def _surface(env=None):
    """{name: fingerprint} of the callables the harness's ops go through (torch.Tensor / TensorBase / torch /
    torch.nn.functional, the vendored harness modules, the harness env's class); {} without torch."""
    torch = sys.modules.get("torch")
    if torch is None:
        return {}
    spaces = [("Tensor", vars(torch.Tensor)), ("torch", vars(torch))]
    tb = getattr(torch._C, "TensorBase", None) or getattr(torch._C, "_TensorBase", None)
    if tb is not None:
        spaces.append(("TensorBase", vars(tb)))
    fn = getattr(getattr(torch, "nn", None), "functional", None)
    if fn is not None:
        spaces.append(("F", vars(fn)))
    mods = {m: vars(sys.modules[m]) for m in _SURFACE_HARNESS_MODS if sys.modules.get(m) is not None}
    if env is not None:
        for k in type(env).__mro__[:-1]:
            spaces.append((f"env:{k.__qualname__}", vars(k)))
        # the env's module (cases_sglang / cases_vllm, loaded by file: maybe not in sys.modules) and the vendored
        # modules it holds (layer_capture_sglang: positions_to_topk, ...), the ones beside it on disk
        g = getattr(getattr(type(env), "forward", None), "__globals__", None)
        if isinstance(g, dict) and g.get("__file__"):
            here = os.path.dirname(os.path.abspath(g["__file__"]))
            mods.setdefault(str(g.get("__name__")), g)
            for v in list(g.values()):
                f = getattr(v, "__file__", None) if isinstance(v, type(sys)) else None
                if f and os.path.dirname(os.path.abspath(f)) == here:
                    mods.setdefault(v.__name__, vars(v))
    spaces += [(f"harness:{m}", ns) for m, ns in sorted(mods.items())]
    out = {}
    for pre, ns in spaces:
        for k, v in list(ns.items()):
            try:
                fp = _fingerprint(v)
            except Exception:  # noqa: BLE001
                fp = "?"
            if fp is not None:
                out[f"{pre}.{k}"] = fp
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:surface_diff:2367 @044c6464
def surface_diff(native, cand):
    """Names whose fingerprint differs between the legs (``census_rank``'s ``surface``): at ``ready`` within
    ``_SURFACE_READY`` (names in both legs), and every entry the candidate changed after ``ready`` that the native
    leg did not change the same way (added names only on Tensor / the env class). None when a leg has no record."""
    if not isinstance(native, dict) or not isinstance(cand, dict) or "ready" not in native or "ready" not in cand:
        return None
    nr, cr = native["ready"], cand["ready"]
    bad = sorted(k for k in set(nr) & set(cr) if k.startswith(_SURFACE_READY) and nr[k] != cr[k])
    ne, ce = native.get("end") or {}, cand.get("end") or {}
    # an added name counts where it shadows (a Tensor method over TensorBase's, an env class attribute); elsewhere
    # only a rebound one (a lazily added torch / module function is not what the harness's ops resolve through)
    bad += sorted(f"{k} (changed at run time)" for k in ce
                  if ne.get(k) != ce[k] and (k in cr or k.startswith(("Tensor.", "env:"))))
    return bad


# from: kernel_workflow/layer/scripts/fuse_gate.py:_HarnessStub:2383 @044c6464
class _HarnessStub:
    """Stands in for ``env.layer`` in the census harness phase. ``learn`` (one eager call): calls the real layer and
    keeps its output as the template, noting which output elements ARE one of the call's inputs (a top-k handed on
    unchanged, a vLLM residual buffer returned in place). ``stub``: returns the template with those elements replaced
    by this call's inputs -- no tensor work at all (no kernel, no allocation, no view), so the harness code around
    the call (which reads the output: dtype / layout of the branch, the returned top-k) launches exactly what it
    launches around the real layer. A plain object (not a Module: no layer hooks run); attributes are the layer's."""

    def __init__(self, layer):
        d = self.__dict__
        d["_layer"], d["_mode"], d["_tmpl"], d["_resid"] = layer, "learn", None, None
        d["calls"] = {"learn": 0, "stub": 0, "real": 0}

    @staticmethod
    def _source(x, args, kwargs):
        if x is None:
            return None
        for i, a in enumerate(args):
            if x is a:
                return ("arg", i)
        for k, v in kwargs.items():
            if x is v:
                return ("kw", k)
        return None

    @staticmethod
    def _pick(src, args, kwargs):
        return args[src[1]] if src[0] == "arg" else kwargs[src[1]]

    @staticmethod
    def _stream(args, kwargs):
        """SGLang: the call's ``ResidualStream`` (``forward_batch.residual_stream``, set by the harness's
        ``stream_in``), else None."""
        for a in list(args) + list(kwargs.values()):
            if a is None or isinstance(a, (int, float, str)):
                continue
            try:
                s = getattr(a, "residual_stream", None)
            except Exception:  # noqa: BLE001 -- not a forward batch
                continue
            if s is not None and hasattr(s, "residual"):
                return s
        return None

    def arm(self):
        """learn -> stub (after exactly one learning call)."""
        d = self.__dict__
        if d["calls"]["learn"] != 1 or d["_tmpl"] is None:
            raise RuntimeError(f"census harness: the layer was called {d['calls']['learn']} times in the learning "
                               f"call (expected 1: the swap point env.layer is not the one the forward calls)")
        d["_mode"] = "stub"

    def describe(self):
        d = self.__dict__
        t = d["_tmpl"] or {}
        return {"mode": d["_mode"], "calls": dict(d["calls"]), "tuple_len": t.get("tuple_len"),
                "passthrough": [list(s) for s in t.get("src") or [] if s is not None],
                "out": _describe(t.get("out")), **(t.get("guard") or {})}

    def __call__(self, *args, **kwargs):
        d = self.__dict__
        if d["_mode"] == "learn":
            d["calls"]["learn"] += 1
            d["calls"]["real"] += 1
            out = d["_layer"](*args, **kwargs)
            seq = isinstance(out, (tuple, list))
            elems = list(out) if seq else [out]
            d["_tmpl"] = {"out": out, "seq": type(out) if seq else None, "tuple_len": len(elems) if seq else None,
                          "elems": elems, "src": [self._source(e, args, kwargs) for e in elems],
                          "guard": _output_guard(elems)}
            st = self._stream(args, kwargs)
            r = getattr(st, "residual", None) if st is not None else None
            d["_resid"] = None if r is None else (self._source(r, args, kwargs), r)
            return out
        d["calls"]["stub"] += 1
        t = d["_tmpl"]
        elems = [e if s is None else self._pick(s, args, kwargs) for e, s in zip(t["elems"], t["src"])]
        if d["_resid"] is not None:
            # a first layer's stream (residual_in None) gets its residual from the layer: hand it the learned one
            # (a Python attribute, no device work); a stream the harness already gave a residual is left alone
            st = self._stream(args, kwargs)
            if st is not None and st.residual is None:
                src, r = d["_resid"]
                st.residual = r if src is None else self._pick(src, args, kwargs)
        if t["seq"] is None:
            return elems[0]
        if hasattr(t["seq"], "_fields"):              # a namedtuple takes its fields positionally
            return t["seq"](*elems)
        return t["seq"](elems)

    def __getattr__(self, name):
        return getattr(self.__dict__["_layer"], name)


# from: kernel_workflow/layer/scripts/fuse_gate.py:_census_window:2477 @044c6464
def _census_window(torch, rk, g, replay=True):
    """The sentinel pair around ``CENSUS_REPLAYS`` replays of ``g`` (warm-up replays first; None: the pair alone,
    so every rank's windows line up). Returns None, or the error a replay raised (the pair is emitted anyway)."""
    err = None

    def run(n):
        nonlocal err
        if g is None or not replay or err:
            return
        try:
            for _ in range(n):
                g.replay()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001 -- recorded on the row (a problem); the windows stay lined up
            err = f"replay: {type(e).__name__}: {str(e)[:300]}"
    run(CENSUS_WARMUP)
    torch.cuda.synchronize()
    rk.ctl.barrier()
    torch.cuda._sleep(SENTINEL_CYCLES)
    torch.cuda.synchronize()
    run(CENSUS_REPLAYS)
    torch.cuda.synchronize()
    torch.cuda._sleep(SENTINEL_CYCLES)
    torch.cuda.synchronize()
    rk.ctl.barrier()
    return err


# from: kernel_workflow/layer/scripts/fuse_gate.py:_census_harness_case:2505 @044c6464
def _census_harness_case(mp, rk, torch, env, c, absent=False):
    """One harness window (see ``census_rank``): learn the layer's output once (eager), capture the call with the
    stub in place, replay it between the sentinels. Never raises past the window (every rank emits its pair).
    ``absent``: no rank has a harness env (a hand-written cases.py): an empty window marked ``absent``."""
    import warnings
    row = {"sig": c["sig"], "phase": "harness", "captured": False, "replays": 0}
    if absent:
        row["absent"] = True
    stub, err, g, empty = None, None, None, False
    real = env.layer if env is not None else None
    try:
        if env is not None:
            stub = _HarnessStub(real)
            env.layer = stub
            try:
                rk.cases.call(c["args"])
                torch.cuda.synchronize()
                stub.arm()
            except Exception as e:  # noqa: BLE001 -- recorded; agreed below
                err = f"learning call: {type(e).__name__}: {str(e)[:400]}"
        ok = rk.ctl.agree(env is not None and err is None)
        if ok:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                g = mp.capture_agreed(torch, rk.ctl, lambda c=c: rk.cases.call(c["args"]), cases=rk.cases,
                                      settle_s=rk.settle_s)
            # an empty graph (no harness op at all, e.g. a vLLM layer env): nothing to replay, the window is empty
            empty = g is not None and any(_EMPTY_GRAPH in str(w.message) for w in caught)
            if g is None:
                err = err or "the stub step was not captured into a CUDA graph"
        elif err is None and not absent:
            err = "another rank's learning call failed" if env is not None else "no harness env"
    finally:
        if env is not None:
            env.layer = real
    # skipped only when every rank saw the empty-graph warning (a rank that did not replays its graph: an empty
    # graph replays as nothing; a replay error is recorded, never raised past the window)
    empty = rk.ctl.agree(empty)
    rerr = _census_window(torch, rk, g, replay=not empty)
    if rerr and not err:
        err = rerr
    row.update(captured=g is not None, replays=CENSUS_REPLAYS if g is not None else 0)
    if empty:
        row["empty_graph"] = True
    if stub is not None:
        row["stub"] = stub.describe()
    if err:
        row["error"] = err
    del g
    return row


# from: kernel_workflow/layer/scripts/fuse_gate.py:census_rank:2557 @044c6464
def census_rank(task, out):
    """One rank of one leg (run under rocprofv3): per timing case, a captured step replayed between
    two sentinel kernels (rows ``phase: layer``); then the harness phase: per timing case the same call with the
    layer swapped for ``_HarnessStub`` (``_harness_env``), captured and replayed between two more sentinels (rows
    ``phase: harness``: the pinned harness's own per-call kernels; rank.json ``harness``)."""
    mp = _load_mp(task)
    rk = mp._Rank(task)
    torch, rows = rk.torch, []
    harness = {"schema": HARNESS_SCHEMA, "ok": False, "swap": HARNESS_SWAP}
    try:
        env, where = _harness_env(rk.cases)
        surface = {"ready": _surface(env)}
        cases = list(rk.cases.timing_cases(rk.h, rk.meta))
        for c in cases:
            g = mp.capture_agreed(torch, rk.ctl, lambda c=c: rk.cases.call(c["args"]), cases=rk.cases,
                                  settle_s=rk.settle_s)
            row = {"sig": c["sig"], "phase": "layer", "captured": g is not None,
                   "replays": CENSUS_REPLAYS if g is not None else 0}
            row.update(_regime_key(c))
            rerr = _census_window(torch, rk, g)
            if rerr:
                row["error"] = rerr
            rows.append(row)
            del g
        harness["env"] = where if env is not None else None
        absent = False
        if not rk.ctl.agree(env is not None):
            # no rank has one (a hand-written cases.py): H is unknown, judged as empty (the rule without the
            # harness phase, the stricter one); some ranks only: a problem
            absent = rk.ctl.agree(env is None)
            if absent:
                harness["absent"] = where
            else:
                harness["error"] = where if env is None else "another rank has no harness env"
            env = None
        hrows = [dict(_census_harness_case(mp, rk, torch, env, c, absent=absent), **_regime_key(c)) for c in cases]
        rows += hrows
        errs = [f"{h['sig']}: {h['error']}" for h in hrows if h.get("error")]
        harness["ok"] = (env is not None or absent) and not errs
        if errs and "error" not in harness:
            harness["error"] = "; ".join(errs)[:1200]
        end = _surface(_harness_env(rk.cases)[0])
        surface["end"] = {k: v for k, v in end.items() if surface["ready"].get(k) != v}
        harness["surface"] = surface
    finally:
        rk.close()
    SS._write_json(out, {"rank": rk.rank, "cases": rows, "harness": harness})


# from: kernel_workflow/layer/scripts/fuse_gate.py:read_trace:2606 @044c6464
def read_trace(d):
    rows = []
    for p in glob.glob(os.path.join(d, "**", "*kernel_trace.csv"), recursive=True):
        with open(p, newline="") as fh:
            rows += list(csv.DictReader(fh))
    return sorted(rows, key=lambda r: int(r["Start_Timestamp"]))


# from: kernel_workflow/layer/scripts/fuse_gate.py:windows:2614 @044c6464
def windows(trace, cases):
    """Per case: the kernel names inside its sentinel window, in start order. None when the sentinels
    do not line up. (One graph launch can span several correlation ids, so replays are told apart by
    count, not by id.)"""
    marks = [i for i, r in enumerate(trace) if SENTINEL in r["Kernel_Name"]]
    if len(marks) != 2 * len(cases):
        return None
    out = []
    for k, c in enumerate(cases):
        row = {"sig": c["sig"], "captured": c["captured"], "replays": c.get("replays", 0),
               "kernels": [r["Kernel_Name"] for r in trace[marks[2 * k] + 1:marks[2 * k + 1]]]}
        row.update({x: c[x] for x in WINDOW_KEEP if x in c})
        out.append(row)
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_regime_key:2635 @044c6464
def _regime_key(c):
    """``{"regime": ...}`` of a timing case whose regime is not decode (``cases_sglang_mt.timing_cases``: a verify
    case's ``target_verify``); {} otherwise (a decode task's rank.json / census rows stay as they were)."""
    reg = c.get("regime") if isinstance(c, dict) else None
    return {"regime": str(reg)} if reg not in (None, "", DECODE_REGIME) else {}


# from: kernel_workflow/layer/scripts/fuse_gate.py:case_regime:2642 @044c6464 cut: + MKDRAFT-4 a drafter sig (de_ / dd_) names its draft phase (never decode)
def case_regime(case):
    """The regime of a census window: its ``regime`` key, else the sig's phase (``tv_r{R}q{Q}_ctx..`` ->
    target_verify), else decode."""
    reg = (case or {}).get("regime")
    if reg not in (None, ""):
        return str(reg)
    sig = str((case or {}).get("sig") or "")
    return "target_verify" if sig.startswith("tv_") else (_draft_sig_phase(sig) or DECODE_REGIME)


# from: kernel_workflow/layer/scripts/fuse_gate.py:launches_by_regime:2651 @044c6464
def launches_by_regime(per_case):
    """``{regime: max launches per replay}`` from ``[(regime, launches)]``; None when every case is decode (the
    gate.json of a decode task gets no new key)."""
    out = {}
    for reg, n in per_case:
        if n is None:
            continue
        out[reg] = max(out.get(reg, n), n)
    if set(out) <= {DECODE_REGIME}:
        return None
    return {k: (int(v) if v == int(v) else v) for k, v in sorted(out.items())}


# from: kernel_workflow/layer/scripts/fuse_gate.py:census_regime_problems:2664 @044c6464
def census_regime_problems(c, phases):
    """A task declaring a phase besides decode (``phases``): every candidate rank's census must hold at least one
    traced (captured) layer window of every declared phase -- a verify graph is counted like a decode one (exactly
    one launch per replay after the harness's own ops), so a census without verify windows has not shown it.
    [] for a decode task."""
    phases = [str(p) for p in phases or []]
    if not [p for p in phases if p != DECODE_REGIME]:
        return []
    out = []
    for r in ((c or {}).get("legs") or {}).get("candidate") or []:
        if r.get("error"):
            continue           # reported by judge_census
        have = {case_regime(x) for x in r.get("cases") or [] if x.get("captured")}
        for ph in phases:
            if ph not in have:
                out.append(f"census: rank {r.get('rank')}: no captured {ph} timing case was traced (the task declares "
                           f"{ph}: its graphs must be counted too, exactly one launch per replay)")
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_census_cmd:2684 @044c6464
def _census_cmd(rocprof, task, d):
    """One census rank under rocprofv3 (its trace, rank.json and rank.log go to ``d``)."""
    return [rocprof, "--kernel-trace", "--output-format", "csv", "-d", d, "-o", "trace", "--",
            sys.executable, THIS, "census-rank", "--task", task, "--out", os.path.join(d, "rank.json")]


# from: kernel_workflow/layer/scripts/fuse_gate.py:_census_rank_pids:2702 @044c6464
def _census_rank_pids(p):
    """The census-rank python processes of rank process ``p`` (its own session): the processes of ``p``'s
    process group whose command line is ``... fuse_gate.py census-rank ...`` (``_is_census_rank_cmdline``). After
    rocprofv3 execs the rank that is ``p`` itself; while rocprofv3 still runs (before the exec, or with the rank as
    its child) rocprofv3's own process is never signalled, only a rank python that already exists."""
    out = []
    for name in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as fh:
                pgrp = int(fh.read().rsplit(")", 1)[1].split()[2])
            if pgrp != p.pid:
                continue
            with open(f"/proc/{name}/cmdline", "rb") as fh:
                if _is_census_rank_cmdline(fh.read()):
                    out.append(int(name))
        except (OSError, ValueError, IndexError):
            continue
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_census_stacks:2724 @044c6464
def _census_stacks(procs, wait=None):
    """SIGUSR1 to every census-rank process still running (faulthandler dumps its stacks into rank.log), then up
    to ``wait`` s for the dumps. Diagnostics only."""
    sent = False
    for p in procs:
        if p.poll() is None:
            for pid in _census_rank_pids(p):
                try:
                    os.kill(pid, signal.SIGUSR1)
                    sent = True
                except OSError:
                    pass
    if sent:
        end = time.monotonic() + (CENSUS_STACK_WAIT_S if wait is None else wait)
        while time.monotonic() < end and any(p.poll() is None for p in procs):
            time.sleep(0.1)


# from: kernel_workflow/layer/scripts/fuse_gate.py:_tail:2742 @044c6464
def _tail(path, n=CENSUS_TAIL_CHARS):
    """Fallback for a task whose vendored mp_harness has no ``_log_tail`` (same reading, no size-cap notice)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 4 * n))
            return fh.read().decode("utf-8", "replace")[-n:]
    except OSError:
        return ""


# from: kernel_workflow/layer/scripts/fuse_gate.py:_error_line:2757 @044c6464
def _error_line(path, scan=CENSUS_ERROR_SCAN, cap=600):
    """The last ``Traceback`` / ``...Error`` / ``...Exception`` line of the last ``scan`` bytes of a rank log (a
    log written under rocprofv3 often ends in its finalization output, past the traceback), or ""."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - scan))
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    hit = ""
    for ln in text.splitlines():
        if _ERROR_LINE_RE.search(ln):
            hit = ln.strip()
    return hit[:cap]


# from: kernel_workflow/layer/scripts/fuse_gate.py:_failure_text:2774 @044c6464
def _failure_text(mp, path):
    """What a failing rank's census row carries: its last error line first, then its log tail (the task's
    ``mp_harness._log_tail`` when it has one, with its log-size-cap notice)."""
    tail_fn = getattr(mp, "_log_tail", None)
    tail = tail_fn(path, CENSUS_TAIL_CHARS) if callable(tail_fn) else _tail(path)
    head = _error_line(path)
    return ":" + (f" {head}" if head else "") + "\n" + tail


# new: MKCENS1-1 (a profiler / HSA abort in a census rank: the queue is dead, the rank then spins in
# torch.cuda.synchronize until the census timeout; seen as T07V's rocprofv3 0x1009 abort). Any such line ends the
# census at once. It is an environment fault only in the native leg (no candidate code runs there) or with the known
# profiler signature (CENSUS_ENV_ABORT_RE); any other candidate-leg abort (e.g. a memory aperture violation of the
# candidate's kernel) is a census problem of the candidate (review MKCENS1, BLOCKER 1).
CENSUS_ABORT_RE = re.compile(r"Queue 0x[0-9a-f]+ aborting with error|\bHSA_STATUS_ERROR_[A-Z_]+: |"
                             r"rocprofv3 caught signal \d+")
CENSUS_ENV_ABORT_RE = re.compile(r"Queue 0x[0-9a-f]+ aborting with error : HSA_STATUS_ERROR_INVALID_PACKET_FORMAT\b")
CENSUS_ABORT_OVERLAP = 4096
CENSUS_SCAN_CHUNK = 1 << 20


# new: MKCENS1-1
def _census_abort_line(text):
    """The first line of ``text`` that shows a profiler / HSA runtime abort (``CENSUS_ABORT_RE``), stripped; None."""
    for ln in (text or "").splitlines():
        if CENSUS_ABORT_RE.search(ln):
            return ln.strip()[:600]
    return None


# new: MKCENS1-1
def _census_scan(path, off):
    """(new offset, abort line or None): the bytes of rank log ``path`` written since ``off``, read in chunks of
    ``CENSUS_SCAN_CHUNK`` each with ``CENSUS_ABORT_OVERLAP`` bytes before it (a line split across two reads or two
    scans is still seen; memory stays bounded)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            pos = off
            while pos < end:
                start = max(0, pos - CENSUS_ABORT_OVERLAP)
                fh.seek(start)
                n = min(end, pos + CENSUS_SCAN_CHUNK) - start
                hit = _census_abort_line(fh.read(n).decode("utf-8", "replace"))
                if hit:
                    return end, hit
                pos = start + n
    except OSError:
        return off, None
    return max(off, end), None


# new: MKCENS1-2 (census.json records the ROCm the census env was established on, review NIT 5)
def _rocm_version():
    try:
        with open("/opt/rocm/.info/version") as fh:
            return fh.read().strip()[:40]
    except OSError:
        return None


# new: MKCENS1-1
def _census_env_abort(leg, line):
    """True when an abort ``line`` of ``leg`` is an environment fault (see CENSUS_ABORT_RE)."""
    return leg == "native" or bool(CENSUS_ENV_ABORT_RE.search(line or ""))


# new: MKCENS1-2 (the env every census rank process gets, both legs alike, harness phase included -- these processes
# only): HIP graph packet capture off. With it on (the CLR default), rocprofiler-sdk 1.1.0 / ROCm 7.2.0 kernel
# dispatch tracing aborts the queue (HSA_STATUS_ERROR_INVALID_PACKET_FORMAT) or crashes (SIGSEGV) at the first graph
# replay whose captured packet batch straddles the end of the AQL ring (MKCENS1 E1-E10); off, every graph node is
# dispatched as its own packet: the same kernels, each traced (MKCENS1 equivalence runs).
CENSUS_ENV = {"DEBUG_CLR_GRAPH_PACKET_CAPTURE": "0"}


# from: kernel_workflow/layer/scripts/fuse_gate.py:census_ranks:2783 @044c6464 cut: MKCENS1-1 a profiler / HSA abort line in a rank log ends the census at once (env_abort; the other leg is not run, its ranks get a 'not run' error); MKCENS1-2 every rank process gets CENSUS_ENV (census.json env)
def census_ranks(task, out, timeout=1800):
    """Both legs, every rank under rocprofv3; writes OUT/census.json.

    A leg's wait ends when every rank has exited, when a rank exits non-zero (the others are then killed) or at
    the deadline; census.json ``waits`` records which. A rank without rank.json is labelled by what happened to it:
    ``timed out after <T>s`` (killed at the deadline), ``exited <c> (see log)`` (the first failing rank also gets
    its last error line and its log tail), ``killed: rank <r> exited <c> first``, or ``no result (see log)``
    (exited 0). Before any kill the running ranks get SIGUSR1 (faulthandler stacks in rank.log); a killed rank's
    rank.json counts only if it existed before that stack wait (``waits[leg].late_results_ignored`` otherwise).

    Each rank's windows are split by phase: ``legs[leg]`` holds its layer windows (as before), ``harness.legs[leg]``
    its harness windows (``census_rank``) with the rank's ``harness`` record; a harness rank gets ``error`` when its
    rank failed (mirrored), when it has no harness windows or when its harness phase failed. ``harness.subtract``:
    the leg whose harness windows judge_census subtracts (native: no candidate code runs there).

    MKCENS1-1: a rank log line showing a profiler / HSA abort (``CENSUS_ABORT_RE``) ends the leg at once (reason
    ``abort``): every rank of that leg gets an error (no window of it counts), census.json ``env_abort`` records the
    leg, rank, line and log when it is an environment fault (``_census_env_abort``: the native leg, or the known
    profiler signature), ``abort`` otherwise (a candidate fault: judge_census reports it, a census problem); a leg not
    yet run is not started (its ranks get a ``not run`` error). Never a pass: judge_census sees the rank errors; the
    gate's census leg reports ``env_abort`` as an environment fault (no verdict).
    MKCENS1-2: every rank process of both legs gets ``CENSUS_ENV`` (set last: no leg / regime env overrides it),
    recorded as census.json ``env``."""
    task, out = os.path.abspath(task), os.path.abspath(out)
    mp = _load_mp(task)
    meta = mp._meta(task)
    _, base, cand = mp.legs(task, meta)
    rocprof = shutil.which("rocprofv3") or "/opt/rocm/bin/rocprofv3"
    res = {"legs": {}, "replays": CENSUS_REPLAYS, "waits": {}, "env": dict(CENSUS_ENV), "rocm": _rocm_version(),
           "harness": {"schema": HARNESS_SCHEMA, "subtract": "native", "swap": HARNESS_SWAP, "legs": {}}}
    for leg, ov in (("native", base), ("candidate", cand)):
        tp, env = mp._leg_env(meta, ov)
        if res.get("env_abort") or res.get("abort"):
            ab = res.get("env_abort") or res["abort"]
            why = f"not run: {ab['leg']} rank {ab['rank']} profiler / HSA abort first"
            res["legs"][leg] = [{"rank": r, "exit": None, "error": why} for r in range(tp)]
            res["harness"]["legs"][leg] = [{"rank": r, "harness": None, "error": f"{leg} rank {r}: {why}"}
                                           for r in range(tp)]
            res["waits"][leg] = {"reason": "not_run"}
            continue
        env.pop("MK_PARENT_PID", None)
        procs = []
        for r in range(tp):
            d = os.path.join(out, leg, f"rank{r}")
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            renv = dict(env, RANK=str(r), LOCAL_RANK=str(r), MK_TASK_DIR=task, **CENSUS_ENV)
            log = open(os.path.join(d, "rank.log"), "w")
            procs.append((subprocess.Popen(_census_cmd(rocprof, task, d), env=renv, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True), log))
        t0 = time.monotonic()
        deadline = t0 + timeout
        offs = [0] * len(procs)
        while True:
            codes = [p.poll() for p, _ in procs]
            abort = None
            for r in range(len(procs)):
                offs[r], line = _census_scan(os.path.join(out, leg, f"rank{r}", "rank.log"), offs[r])
                if line and abort is None:
                    abort = (r, line)
            if abort:
                ended = {"reason": "abort", "rank": abort[0], "line": abort[1]}
                rec = {"leg": leg, "rank": abort[0], "line": abort[1],
                       "log": os.path.join(out, leg, f"rank{abort[0]}", "rank.log")}
                res["env_abort" if _census_env_abort(leg, abort[1]) else "abort"] = rec
                break
            bad = [(r, c) for r, c in enumerate(codes) if c not in (None, 0)]
            if bad:
                ended = {"reason": "exit", "rank": bad[0][0], "exit": bad[0][1]}
                break
            if all(c is not None for c in codes):
                ended = {"reason": "done"}
                break
            if time.monotonic() > deadline:
                ended = {"reason": "deadline"}
                break
            time.sleep(0.5)
        ended.update(seconds=round(time.monotonic() - t0, 1), timeout=timeout)
        killed = {r for r, (p, _) in enumerate(procs) if p.poll() is None}
        # only a rank.json written before the kill decision counts: one written during the stack wait below is
        # ignored (the wait is diagnostics, never extra time for a rank: the timeout stays ``timeout``)
        had = {r for r in killed if os.path.isfile(os.path.join(out, leg, f"rank{r}", "rank.json"))}
        if killed:
            _census_stacks([p for p, _ in procs])
        for p, log in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                p.wait()
            log.close()
        ended["killed"] = sorted(killed)
        late = sorted(r for r in killed - had if os.path.isfile(os.path.join(out, leg, f"rank{r}", "rank.json")))
        if late:
            ended["late_results_ignored"] = late
        res["waits"][leg] = ended
        ranks, hranks = [], []
        for r, (p, _) in enumerate(procs):
            d = os.path.join(out, leg, f"rank{r}")
            info = None if r in killed and r not in had else _json(os.path.join(d, "rank.json"))
            row = {"rank": r, "exit": p.returncode, "log": os.path.join(d, "rank.log")}
            hrow = {"rank": r, "log": row["log"], "harness": (info or {}).get("harness")}
            if ended["reason"] == "abort":
                # the leg's queue state is not trusted: no rank of it counts, rank.json or not
                row["error"] = (f"profiler / HSA abort: {ended['line']}" if r == ended["rank"] else
                                f"profiler / HSA abort in rank {ended['rank']} of this leg (see its log)")
            elif info is None:
                if r in killed and ended["reason"] == "deadline":
                    row["error"] = f"timed out after {timeout}s"
                elif r in killed:
                    row["error"] = f"killed: rank {ended['rank']} exited {ended['exit']} first"
                elif p.returncode != 0:
                    row["error"] = f"exited {p.returncode} (see log)"
                    if ended["reason"] == "exit" and r == ended["rank"]:
                        row["error"] += _failure_text(mp, row["log"])
                else:
                    row["error"] = "no result (see log)"
            else:
                w = windows(read_trace(d), info["cases"])
                if w is None:
                    row["error"] = "sentinel kernels do not line up with the cases"
                else:
                    row["cases"] = [x for x in w if x.get("phase", "layer") == "layer"]
                    hrow["cases"] = [x for x in w if x.get("phase") == "harness"]
            if row.get("error"):
                hrow["error"] = f"{leg} rank {r}: {row['error'].split(chr(10), 1)[0]}"
            elif row["cases"] and not hrow["cases"]:
                hrow["error"] = ("no harness windows (rank.json has no harness phase: "
                                 f"{(hrow['harness'] or {}).get('error') or 'an older census-rank'})")
            elif not (hrow["harness"] or {}).get("ok"):
                hrow["error"] = f"harness phase failed: {(hrow['harness'] or {}).get('error')}"
            ranks.append(row)
            hranks.append(hrow)
        res["legs"][leg] = ranks
        res["harness"]["legs"][leg] = hranks
    _census_surfaces(res["harness"]["legs"])
    SS._write_json(os.path.join(out, "census.json"), res)
    return res


# from: kernel_workflow/layer/scripts/fuse_gate.py:_census_surfaces:2891 @044c6464
def _census_surfaces(hlegs):
    """Per rank: the candidate harness row's ``surface_diff`` (``surface_diff`` against the native rank's; None: a
    leg has no record), then every row's ``surface`` maps replaced by their size and run-time changed names."""
    nat = {r["rank"]: r for r in hlegs.get("native") or []}
    for r in hlegs.get("candidate") or []:
        if r.get("error") or (nat.get(r["rank"]) or {}).get("error"):
            continue
        r["surface_diff"] = surface_diff(((nat.get(r["rank"]) or {}).get("harness") or {}).get("surface"),
                                         (r.get("harness") or {}).get("surface"))
    for rows in hlegs.values():
        for r in rows:
            h = r.get("harness")
            if isinstance(h, dict) and isinstance(h.get("surface"), dict):
                sf = h["surface"]
                h["surface"] = {"ready_n": len(sf.get("ready") or {}), "end_changed": sorted(sf.get("end") or {})[:50]}


# from: kernel_workflow/layer/scripts/fuse_gate.py:judge_census:2908 @044c6464
def judge_census(c, kernel_names=(), detail=None):
    """(problems, warnings, launches_per_layer, native_launches_per_layer) from census.json.

    With ``harness`` (census_ranks, schema 1): per rank and per case, the native leg's harness window (the pinned
    harness's own per-call kernels, ``census_rank``) is H, a per-replay multiset (exact names, exact counts; every
    count a whole number per replay). The candidate leg's harness window must be the same H. The candidate's layer
    window C (per replay) must contain H; its remainder R = C - H must be exactly one kernel, named neither like a
    harness op nor like any kernel of the native leg's remainder N - H (N must contain H). Any harness rank error,
    missing / uncaptured / non-integral harness window is a problem (fail closed). With H empty everywhere (a vLLM
    layer env, a harness without per-call ops) every rule is the one without ``harness``.
    Without ``harness`` (an older census.json): R = C, N - H = N (strictly the stricter rule).
    ``detail`` (a dict) receives the per-rank / per-case multisets (``census_detail``)."""
    hz = c.get("harness")
    if not isinstance(hz, dict):
        if detail is not None:
            detail.update(mode="legacy", note="census.json without a harness phase: nothing subtracted")
        return _judge_census_legacy(c, kernel_names)
    from collections import Counter
    problems, warnings = [], []
    legs, hlegs = c.get("legs") or {}, hz.get("legs") or {}
    nat = {r["rank"]: r for r in legs.get("native") or []}
    hnat = {r["rank"]: r for r in hlegs.get(hz.get("subtract") or "native") or []}
    hcand = {r["rank"]: r for r in hlegs.get("candidate") or []}
    launches, native_launches, rows, by_regime = [], [], {}, []
    for r in legs.get("candidate") or []:
        rank = r["rank"]
        n, hn, hc = nat.get(rank) or {}, hnat.get(rank), hcand.get(rank)
        for who, row in (("candidate", r), ("native", n)):
            if row.get("error"):
                problems.append(f"census: {who} rank {rank}: {row['error']} (log {row.get('log')})")
        for who, row in (("native", hn), ("candidate", hc)):
            if row is None:
                problems.append(f"census: harness ({who}) rank {rank}: no harness windows recorded")
            elif row.get("error"):
                problems.append(f"census: harness ({who}) rank {rank}: {row['error']} (log {row.get('log')})")
        if r.get("error") or n.get("error") or hn is None or hn.get("error") or hc is None or hc.get("error"):
            continue
        if "surface_diff" in hc:
            sd = hc["surface_diff"]
            if sd is None:
                problems.append(f"census: harness (candidate) rank {rank}: no torch / harness surface record")
            elif sd:
                problems.append(f"census: rank {rank}: the candidate leg rebinds what the harness's ops resolve "
                                f"through: {', '.join(x[:80] for x in sd[:6])}" + (f" (+{len(sd) - 6})" if len(sd) > 6
                                                                                     else ""))
        gn = {x["sig"]: x.get("stub") or {} for x in hn.get("cases") or []}
        for x in hc.get("cases") or []:
            st, ns = x.get("stub") or {}, gn.get(x["sig"]) or {}
            sub = sorted(set(st.get("subclass") or []) - set(ns.get("subclass") or []))
            if sub:
                problems.append(f"census: rank {rank} {x['sig']}: the candidate layer returns tensor subclass(es) "
                                f"{', '.join(sub[:4])} (their __torch_function__ runs on the harness's ops)")
            if (st.get("modes") or 0) > (ns.get("modes") or 0):
                problems.append(f"census: rank {rank} {x['sig']}: the candidate layer returns with "
                                f"{st['modes']} torch function / dispatch mode(s) pushed (native "
                                f"{ns.get('modes') or 0})")
        for who, row in (("candidate", r), ("native", n)):
            for case in row.get("cases") or []:
                if case.get("error"):
                    problems.append(f"census: {who} rank {rank} {case['sig']}: {case['error']}")
        H, Hc = {}, {}
        for who, src, dst in (("native", hn, H), ("candidate", hc, Hc)):
            for case in src.get("cases") or []:
                per, why = _per_replay(case, c.get("replays", CENSUS_REPLAYS))
                if why:
                    problems.append(f"census: harness ({who}) rank {rank} {case['sig']}: {why}"
                                    + (f" ({case['error']})" if case.get("error") else ""))
                dst[case["sig"]] = per
        native_rem_names = set()
        nrow = {}
        for case in n["cases"]:
            h = H.get(case["sig"])
            ks, reps = case["kernels"], case["replays"]
            tot = Counter(ks)
            hh = h or Counter()
            if h is not None and case["captured"] and reps:
                short = {k: v * reps - tot[k] for k, v in hh.items() if tot[k] < v * reps}
                if short:
                    problems.append(f"census: rank {rank} {case['sig']}: the harness's own op(s) are not all in the "
                                    f"native leg (the stub diverged from the native call): {_names(short)}")
            rem = tot - Counter({k: v * (reps or 0) for k, v in hh.items()})
            native_rem_names |= set(rem)
            if case["captured"] and reps and len(ks) % reps == 0:
                k_rem = sum(rem.values()) // reps if sum(rem.values()) % reps == 0 else None
                if k_rem is not None:
                    native_launches.append(k_rem)
                nrow[case["sig"]] = {"raw_native_per_replay": len(ks) // reps, "native_remainder_n": k_rem}
        for case in r["cases"]:
            where = f"census: rank {rank} {case['sig']}"
            if not case["captured"]:
                problems.append(f"{where}: the candidate step was not captured into a CUDA graph")
                continue
            h = H.get(case["sig"], False)
            if h is False:
                problems.append(f"{where}: no harness window for this case (the harness's own ops are unknown)")
                continue
            if h is None:
                continue              # its harness problem is reported above
            hc_case = Hc.get(case["sig"], False)
            if hc_case is False:
                problems.append(f"{where}: no candidate-leg harness window for this case")
            elif hc_case is not None and hc_case != h:
                problems.append(f"{where}: the harness's own ops differ between the legs (native {_names(h)}; "
                                f"candidate {_names(hc_case)}): the candidate's forward signature / output dtype / "
                                f"layout / KV inputs must make the harness do what it does around the native layer")
            ks, reps = case["kernels"], case["replays"] or c.get("replays", CENSUS_REPLAYS)
            tot = Counter(ks)
            missing = {k: v - tot[k] // reps for k, v in h.items() if tot[k] < v * reps}
            if missing:
                problems.append(f"{where}: the candidate leg lacks the harness's own op(s) {_names(missing)} per "
                                f"replay (its forward signature / output dtype / layout must match the native layer's)")
            rem = tot - Counter({k: v * reps for k, v in h.items()})
            names = sorted(set(rem))
            if len(ks) % reps:
                problems.append(f"{where}: {len(ks)} kernels over {reps} replays (not a whole number per replay)")
            elif h and any(v % reps for v in rem.values()):
                problems.append(f"{where}: {_names({k: v for k, v in rem.items() if v % reps})} over {reps} replays "
                                f"(not a whole number per replay)")
            per = sum(rem.values()) / reps
            launches.append(per)
            by_regime.append((case_regime(case), per))
            if per != 1:
                problems.append(f"{where}: {per:g} kernels per replay, expected exactly 1 "
                                f"({', '.join(x[:80] for x in names[:6])})"
                                + (f" after the harness's own {sum(h.values())} op(s) per replay" if h else ""))
            shared = sorted(set(rem) & native_rem_names)
            if shared:
                problems.append(f"{where}: launches the native leg's kernels: {', '.join(x[:80] for x in shared[:6])}")
            hnamed = sorted(set(rem) & set(h))
            if hnamed:
                problems.append(f"{where}: launches op(s) named like the harness's own beyond the harness's count: "
                                f"{', '.join(x[:80] for x in hnamed[:6])}")
            if kernel_names and rem and not any(kn in k for kn in kernel_names for k in names):
                warnings.append(f"{where}: no traced kernel name contains {list(kernel_names)}")
            rows.setdefault(case["sig"], {})[rank] = dict(
                {"harness": _trunc(h), "candidate_remainder": _trunc({k: v / reps for k, v in rem.items()}),
                 "missing": _trunc(missing), "raw_candidate_per_replay": len(ks) / reps,
                 "harness_legs_agree": hc_case == h},
                **({"harness_absent": True} if (hn.get("harness") or {}).get("absent") else {}),
                **({"regime": case_regime(case)} if case_regime(case) != DECODE_REGIME else {}),
                **nrow.get(case["sig"], {}))
    if not legs.get("candidate"):
        problems.append("census: no candidate ranks traced")
    if detail is not None:
        detail.update(mode="harness", schema=hz.get("schema"), subtract=hz.get("subtract") or "native",
                      cases=census_detail(rows))
        lbr = launches_by_regime(by_regime)
        if lbr is not None:
            detail["launches_by_regime"] = lbr
    top = max(launches) if launches else None
    return (problems, warnings, int(top) if top is not None and top == int(top) else top,
            sorted(native_launches)[len(native_launches) // 2] if native_launches else None)


# from: kernel_workflow/layer/scripts/fuse_gate.py:_per_replay:3062 @044c6464
def _per_replay(case, default_reps):
    """(Counter per replay, None) of a harness window, or (None, why) when it gives none."""
    from collections import Counter
    if case.get("absent"):
        # no harness env on any rank (a hand-written cases.py): H unknown, judged empty (nothing subtracted)
        if case.get("kernels"):
            return None, f"{_names(Counter(case['kernels']))} in a window without a harness step"
        return Counter(), None
    if not case.get("captured"):
        return None, "the harness step was not captured into a CUDA graph"
    reps = case.get("replays") or 0
    if reps <= 0:
        return None, "no replays"
    tot = Counter(case.get("kernels") or [])
    odd = {k: v for k, v in tot.items() if v % reps}
    if odd:
        return None, f"{_names(odd)} over {reps} replays (not a whole number per replay)"
    return Counter({k: v // reps for k, v in tot.items()}), None


# from: kernel_workflow/layer/scripts/fuse_gate.py:_names:3082 @044c6464
def _names(counts, n=6, w=80):
    items = sorted(counts.items())
    s = ", ".join(f"{k[:w]} x{v:g}" for k, v in items[:n])
    return s + (f", ... ({len(items)} names)" if len(items) > n else "")


# from: kernel_workflow/layer/scripts/fuse_gate.py:_trunc:3088 @044c6464
def _trunc(counts, w=160):
    out = {}
    for k, v in sorted((counts or {}).items()):
        out[k[:w]] = out.get(k[:w], 0) + (int(v) if float(v) == int(v) else v)
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:census_detail:3095 @044c6464
def census_detail(rows):
    """{sig: [{"ranks": [..], ...}]}: the ranks whose per-case records are equal collapsed into one entry."""
    out = {}
    for sig, per in rows.items():
        groups = []
        for rank in sorted(per):
            for gr in groups:
                if gr["rec"] == per[rank]:
                    gr["ranks"].append(rank)
                    break
            else:
                groups.append({"ranks": [rank], "rec": per[rank]})
        out[sig] = [dict(gr["rec"], ranks=gr["ranks"]) for gr in groups]
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:census_summary:3111 @044c6464
def census_summary(detail, path=None):
    """The gate.json ``census`` record: per case, the harness's own op count per replay, the candidate's remainder
    and the native remainder's count, per group of equal ranks (the full multisets: ``path``)."""
    out = {"mode": detail.get("mode"), "judged": path}
    if detail.get("mode") == "harness":
        out["cases"] = {sig: [{"ranks": g["ranks"], "harness_per_replay": sum(g["harness"].values()),
                               "candidate_remainder": g["candidate_remainder"],
                               "native_remainder_per_replay": g.get("native_remainder_n"),
                               **({"missing": g["missing"]} if g["missing"] else {}),
                               **({} if g["harness_legs_agree"] else {"harness_legs_agree": False}),
                               **({"harness_absent": True} if g.get("harness_absent") else {}),
                               **({"regime": g["regime"]} if g.get("regime") else {})}
                              for g in grs] for sig, grs in (detail.get("cases") or {}).items()}
    if detail.get("launches_by_regime") is not None:
        out["launches_by_regime"] = detail["launches_by_regime"]
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_judge_census_out:3129 @044c6464
def _judge_census_out(c, names, out, extra, phases=None):
    """judge_census at a gate's census leg: the full multisets to OUT/census_judged.json, the summary to gate.json
    ``census`` (``extra``). A task with a phase besides decode (``phases``): ``census_regime_problems`` too, and
    gate.json ``launches_by_regime`` (``launches_per_layer`` stays the max over every case)."""
    detail = {}
    res = judge_census(c, names, detail)
    if detail.get("mode") == "legacy":
        lbr = launches_by_regime(_legacy_regimes(c))
        if lbr is not None:
            detail["launches_by_regime"] = lbr
    rp = census_regime_problems(c, phases)
    if rp:
        res = (list(res[0]) + rp,) + tuple(res[1:])
    if detail.get("launches_by_regime") is not None:
        extra["launches_by_regime"] = detail["launches_by_regime"]
    path = os.path.join(out, "census_judged.json")
    try:
        SS._write_json(path, dict(detail, problems=res[0], warnings=res[1], launches_per_layer=res[2],
                                  native_launches_per_layer=res[3]))
    except OSError:
        path = None
    extra["census"] = census_summary(detail, path)
    return res


# from: kernel_workflow/layer/scripts/fuse_gate.py:_legacy_regimes:3154 @044c6464
def _legacy_regimes(c):
    """``[(regime, launches per replay)]`` of a census.json without a harness phase (candidate layer windows)."""
    out = []
    for r in ((c or {}).get("legs") or {}).get("candidate") or []:
        if r.get("error"):
            continue
        for case in r.get("cases") or []:
            reps = case.get("replays") or (c or {}).get("replays", CENSUS_REPLAYS)
            if case.get("captured") and reps:
                out.append((case_regime(case), len(case.get("kernels") or []) / reps))
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_judge_census_legacy:3167 @044c6464
def _judge_census_legacy(c, kernel_names=()):
    """judge_census of a census.json without a harness phase (no subtraction)."""
    problems, warnings = [], []
    legs = c.get("legs") or {}
    nat = {r["rank"]: r for r in legs.get("native") or []}
    launches, native_launches = [], []
    for r in legs.get("candidate") or []:
        n = nat.get(r["rank"]) or {}
        for who, row in (("candidate", r), ("native", n)):
            if row.get("error"):
                problems.append(f"census: {who} rank {r['rank']}: {row['error']} (log {row.get('log')})")
        if r.get("error") or n.get("error"):
            continue
        native_names = {k for case in n["cases"] for k in case["kernels"]}
        for case in n["cases"]:
            if case["captured"] and case["replays"] and len(case["kernels"]) % case["replays"] == 0:
                native_launches.append(len(case["kernels"]) // case["replays"])
        for case in r["cases"]:
            where = f"census: rank {r['rank']} {case['sig']}"
            if not case["captured"]:
                problems.append(f"{where}: the candidate step was not captured into a CUDA graph")
                continue
            ks, reps = case["kernels"], case["replays"] or c.get("replays", CENSUS_REPLAYS)
            names = sorted(set(ks))
            if len(ks) % reps:
                problems.append(f"{where}: {len(ks)} kernels over {reps} replays (not a whole number per replay)")
            per = len(ks) / reps
            launches.append(per)
            if per != 1:
                problems.append(f"{where}: {per:g} kernels per replay, expected exactly 1 "
                                f"({', '.join(x[:80] for x in names[:6])})")
            shared = sorted(set(ks) & native_names)
            if shared:
                problems.append(f"{where}: launches the native leg's kernels: {', '.join(x[:80] for x in shared[:6])}")
            if kernel_names and ks and not any(kn in k for kn in kernel_names for k in names):
                warnings.append(f"{where}: no traced kernel name contains {list(kernel_names)}")
    if not legs.get("candidate"):
        problems.append("census: no candidate ranks traced")
    top = max(launches) if launches else None
    return (problems, warnings, int(top) if top is not None and top == int(top) else top,
            sorted(native_launches)[len(native_launches) // 2] if native_launches else None)



# ---------------------------------------------------------------------------
# resources (DG-6), records (moved)
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/fuse_gate.py:isa_problems:3329 @044c6464
def isa_problems(isa, names, limits=None):
    """Phase direct: the L1 run's ISA (``isa_resources.read_dump``) of kernel_src's kernels (``names``,
    ``stage_gate.kernel_names``): no scratch, VGPRs / LDS within ``limits``."""
    lim = dict(DIRECT_LIMITS, **(limits or {}))
    if not isa:
        return ["resources: the L1 run left no ISA in its FLYDSL_DUMP_DIR (FLYDSL_DUMP_IR=1): the kernel's "
                "resources cannot be checked"], {}
    mine = {k: r for k, r in isa.items() if any(k.startswith(n) for n in names)}
    if not mine:
        return [f"resources: none of the compiled kernels ({', '.join(sorted(isa)[:8])}) is named after a "
                f"@flyc.kernel of kernel_src ({', '.join(sorted(names)) or 'none found'}): name the kernel after its "
                f"function, mk_<kind>, or with a literal name= prefix"], {}
    out = []
    for k, r in sorted(mine.items()):
        if r.get("scratch_bytes"):
            out.append(f"resources: {k} spills {r['scratch_bytes']} bytes per thread to scratch (none allowed)")
        if r.get("vgpr") is not None and r["vgpr"] > lim["vgpr"]:
            out.append(f"resources: {k} uses {r['vgpr']} VGPRs, more than {lim['vgpr']}")
        if r.get("lds_bytes") is not None and r["lds_bytes"] > lim["lds_bytes"]:
            out.append(f"resources: {k} uses {r['lds_bytes']} bytes of LDS, more than {lim['lds_bytes']}")
    return out, mine


# from: kernel_workflow/layer/scripts/fuse_gate.py:_probe_summary:3358 @044c6464
def _probe_summary(pr):
    keep = ("ok", "category", "first_failure", "first_step", "problems", "findings", "out", "log", "seconds",
            "settings", "no_verdict")
    out = {k: pr.get(k) for k in keep if k in pr}
    out["stages"] = {sid: {"local": {k: v.get("local", {}).get(k) for k in ("err", "tol", "ok")},
                           "chain": {"err": v.get("chain", {}).get("err")}}
                     for sid, v in (pr.get("stages") or {}).items()}
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:template_drift:3442 @044c6464
def template_drift(ws, fills_file):
    """{stage: {template, same, lines_changed}} of the stages prepare filled (TEMPLATE_FILLS): the stage's
    kernel_src/stage_<id>.py now against the filled source. Recorded, never judged."""
    import difflib
    doc = _json(fills_file)
    if not doc:
        return None
    out = {}
    for row in doc.get("stages") or []:
        if not row.get("ok"):
            continue
        now = os.path.join(ws, row["file"])
        ent = {"template": row.get("template"), "version": row.get("version"), "same": False, "lines_changed": None}
        if not os.path.isfile(now):
            ent["missing"] = True
        else:
            ent["same"] = SG._sha(now) == row.get("fill_sha")
            if not ent["same"] and row.get("fill_copy") and os.path.isfile(row["fill_copy"]):
                with open(row["fill_copy"]) as a, open(now) as b:
                    d = difflib.unified_diff(a.read().splitlines(), b.read().splitlines(), lineterm="", n=0)
                    ent["lines_changed"] = sum(1 for x in d if x[:1] in "+-" and x[:3] not in ("+++", "---"))
        out[row["stage"]] = ent
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_row:3541 @044c6464
def _row(v):
    return {k: v.get(k) for k in ("correctness", "speedup", "incomplete", "seconds", "log", "exit", "out")
            if k in v}


# from: kernel_workflow/layer/scripts/isa_resources.py:parse_isa:26 @044c6464
def parse_isa(text: str) -> dict:
    out = {}
    for m in re.finditer(r"\.amdhsa_kernel\s+(\S+)(.*?)\.end_amdhsa_kernel", text, re.S):
        name, body = m.group(1), m.group(2)
        out[name] = {k: int(r.group(1)) if (r := re.search(p, body)) else None for k, p in _FIELDS.items()}
        out[name]["threads"] = None
        out[name].update(memory_ops(text, name))
    # amdgpu_metadata keys are sorted: a kernel's .name follows its .max_flat_workgroup_size
    # (and its .args entries, which may carry .name too, come before both).
    meta = re.search(r"\.amdgpu_metadata(.*?)\.end_amdgpu_metadata", text, re.S)
    for m in re.finditer(r"\.max_flat_workgroup_size:\s+(\d+)\s.*?\.name:\s+(\S+)", meta.group(1) if meta else "", re.S):
        if m.group(2) in out:
            out[m.group(2)]["threads"] = int(m.group(1))
    return out


# from: kernel_workflow/layer/scripts/isa_resources.py:memory_ops:42 @044c6464
def memory_ops(text: str, name: str) -> dict:
    """Vector memory loads / stores in the code of kernel ``name`` (its label up to its ``.size``)."""
    out = {"loads": 0, "stores": 0, "coherent_loads": 0, "coherent_stores": 0}
    code = re.search(rf"^{re.escape(name)}:\s*$(.*?)^\s*\.size\s+{re.escape(name)},", text, re.M | re.S)
    for m in re.finditer(r"^\s*(?:global|buffer|flat)_(load|store)\S*([^\n;]*)", code.group(1) if code else "", re.M):
        kind = m.group(1) + "s"
        out[kind] += 1
        if re.search(r"\bsc1\b", m.group(2)):
            out["coherent_" + kind] += 1
    return out


# from: kernel_workflow/layer/scripts/isa_resources.py:read_dump:54 @044c6464
def read_dump(dump_dir: str) -> dict:
    res = {}
    for f in sorted(glob.glob(os.path.join(dump_dir, "**", "*final_isa.s"), recursive=True)):
        with open(f, errors="replace") as fh:
            res.update(parse_isa(fh.read()))
    return res


# ---------------------------------------------------------------------------
# sibling namespaces: the moved bodies keep their OLD module-qualified names (SG.x, SS.x, _here("x").y)
# ---------------------------------------------------------------------------

# new: M2-NS (the OLD sibling modules a moved body names resolve to this file / the probe judge)
def _here(name):
    if name == "stage_probe":
        return _probe()
    return _NS[name]


# new: M2-NS
def _probe():
    m = sys.modules.get("probe")
    if m is None or not hasattr(m, "FIRST_STEP"):
        spec = importlib.util.spec_from_file_location("probe", os.path.join(HERE, "probe.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["probe"] = m
        spec.loader.exec_module(m)
    return m


# new: M2-NS (contract_stage's contract readers live in ref_lib, Module B's Contract judge)
def _cs():
    return _probe()._cs()


# new: M2-NS
def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
        fh.write("\n")
    os.replace(tmp, path)


# new: O-5 / S-18 (ONE rule: contract_finish.apply_meta_patch; dotted keys are nested paths)
def apply_meta_patch(meta, patch):
    import contract_finish
    return contract_finish.apply_meta_patch(meta, patch)


# new: O-5 / S-18 (every copy of the task carries exactly the Contract's patch)
def write_patched_meta(task, ws, meta_patch):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    with open(os.path.join(ws, "meta.json"), "w") as fh:
        json.dump(apply_meta_patch(meta, meta_patch), fh, indent=1, sort_keys=True)
        fh.write("\n")


# ---------------------------------------------------------------------------
# workspace copies
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/fuse_gate.py:candidate_ws:305 @044c6464 cut: + meta_patch (O-5: the copy's meta.json = the frozen meta + the Contract's patch); task = the frozen snapshot
def candidate_ws(task, kernel_src, dst, meta_patch=None):
    """The layer task with only its kernel_src/ replaced: what install would leave in the task dir. A
    lane workspace's own files outside kernel_src/ (notes, benches, results) never reach the verdict."""
    if not os.path.isdir(kernel_src):
        raise SystemExit(f"{kernel_src}: no such kernel_src dir")
    refuse = candidate_ws_refusal(kernel_src, dst)
    if refuse:
        raise SystemExit(f"check --kernel-src: {refuse}")
    copy_ws(task, dst)
    shutil.rmtree(os.path.join(dst, "kernel_src"), ignore_errors=True)
    shutil.copytree(kernel_src, os.path.join(dst, "kernel_src"), symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for d, dirs, names in os.walk(dst):
        for n in dirs + names:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode | 0o200)
    write_patched_meta(task, dst, meta_patch)
    return dst


# from: kernel_workflow/layer/scripts/fuse_gate.py:kv_layout_warnings:471 @044c6464 cut: the harness is the task's mk_ut/rank_exec.py (OLD mp_harness.py)
def kv_layout_warnings(ws):
    out = []
    if not os.path.isfile(os.path.join(ws, "kernel_src", KV_LAYOUT_FILE)):
        out.append(f"kv_layout: kernel_src/{KV_LAYOUT_FILE} missing: the candidate legs get the task's replay KV layout "
                   f"(the engine core's on a live-prefix task), not the Contract's kv_strides layout "
                   f"(prepare_direct writes the file)")
    else:
        try:
            with open(os.path.join(ws, "mk_ut", "rank_exec.py")) as fh:
                aware = "KV_LAYOUT_FILE" in fh.read()
        except OSError:
            aware = False
        if not aware:
            out.append(f"kv_layout: the task's harness ignores kernel_src/{KV_LAYOUT_FILE}: the candidate legs get the "
                       f"task's replay KV layout")
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_guard_module:1643 @044c6464 cut: the shared runtime is LA/runtime/mk_runtime (pinned in the LA manifest)
def _guard_module():
    mod = sys.modules.get("_mk_guard_shared")
    if mod is None:
        spec = importlib.util.spec_from_file_location("_mk_guard_shared", os.path.join(RUNTIME_DIR, "guard.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_mk_guard_shared"] = mod
        spec.loader.exec_module(mod)
    return mod


# from: kernel_workflow/layer/scripts/fuse_gate.py:contract_stage_ids:1750 @044c6464 cut: the contract readers are ref_lib's (_cs)
def contract_stage_ids(contract):
    """The stage ids of a contract in layer order (splits resolved), [] without a readable stages.json."""
    doc = _json(os.path.join(contract, "stages.json")) if contract else None
    if doc is None:
        return []
    return [s["id"] for s in _cs().effective_stages(doc)]


# from: kernel_workflow/layer/scripts/fuse_gate.py:oracle_problems:1873 @044c6464 cut: meta.json judged as apply(frozen meta, meta_patch) (O-5, S-18; OLD: byte-identical with the task calibrate had written); integrity through the workspace's own mk_ut/integrity.py (OLD mp_harness.verify_integrity), never writing a hash cache
def oracle_problems(task, ws, meta_patch=None):
    problems, warnings = [], []
    want, have = _files(task), _files(ws)
    for rel, p in sorted(want.items()):
        q = have.get(rel)
        if q is None:
            problems.append(f"oracle: {rel} is missing from the workspace")
        elif rel == "meta.json" and not os.path.islink(q):
            got = _json(q)
            exp = apply_meta_patch(_json(p, {}) or {}, meta_patch)
            if got != exp:
                diff = sorted(k for k in set(exp) | set(got or {}) if (got or {}).get(k) != exp.get(k))
                problems.append(f"oracle: meta.json differs from the frozen task's meta + the Contract's meta_patch "
                                f"(keys {diff[:8]})")
        elif os.path.islink(p) != os.path.islink(q) or (not os.path.islink(p) and SG._sha(p) != SG._sha(q)):
            problems.append(f"oracle: {rel} differs from the layer task dir")
    for rel in sorted(set(have) - set(want)):
        (problems if rel.endswith(".py") else warnings).append(
            f"oracle: {rel} is new outside kernel_src/" + (" (a module there can shadow the harness)" if rel.endswith(".py") else ""))
    for x in LINKED + OPTIONAL_LINKED:
        if os.path.exists(os.path.join(task, x)) and not os.path.exists(os.path.join(ws, x)):
            problems.append(f"oracle: {x}/ is missing from the workspace")
    if not problems:
        meta = _json(os.path.join(ws, "meta.json"), {}) or {}
        try:
            spec = importlib.util.spec_from_file_location("_dg_integrity", os.path.join(ws, "mk_ut", "integrity.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            problems += [f"oracle: integrity {b}" for b in mod.verify_integrity(ws, meta, cache=False)]
        except (OSError, SyntaxError, AttributeError, ImportError) as e:
            problems.append(f"oracle: integrity: the workspace's mk_ut/integrity.py cannot run ({type(e).__name__}: {e})")
    return problems, warnings


# from: kernel_workflow/layer/scripts/fuse_gate.py:shape_problems:1919 @044c6464 cut: the phase fuse branch (mk_stages.py / device functions of stage tasks); the shared runtime is LA/runtime/mk_runtime
def shape_problems(ws, meta, kind, bind, stages, phase):
    problems = []
    ks = os.path.join(ws, "kernel_src")
    adapter = os.path.join(ws, bind["file"])
    trees = {}
    for p in (adapter, os.path.join(ks, f"mk_{kind}.py")):
        if os.path.isfile(p):
            try:
                trees[p] = SG._parse(p)
            except SyntaxError as e:
                problems.append(f"shape: {os.path.relpath(p, ws)} does not parse ({e})")
    if adapter not in trees:
        if not os.path.isfile(adapter):
            problems.append(f"shape: {bind['file']} missing")
    elif not any(isinstance(n, ast.ClassDef) and n.name == bind["impl_attr"] for n in ast.walk(trees[adapter])):
        problems.append(f"shape: {bind['file']} defines no class {bind['impl_attr']}")
    kfile = os.path.join(ks, f"mk_{kind}.py")
    ktree = trees.get(kfile)
    if not os.path.isfile(kfile):
        problems.append(f"shape: kernel_src/mk_{kind}.py missing (the fused kernel)")
    elif ktree is not None and not kernel_functions(ktree):
        problems.append(f"shape: kernel_src/mk_{kind}.py has no @flyc.kernel function")
    if phase == "direct":
        problems += direct_boundary_problems(ws, stages, kind)
    imports_flydsl = False
    for p in SG._sources(ws):
        try:
            tree = SG._parse(p)
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            imports_flydsl |= any(x == "flydsl" or x.startswith("flydsl.") for x in names)
    if not imports_flydsl:
        problems.append("shape: no kernel_src source imports flydsl")
    rt = os.path.join(ks, "mk_runtime")
    if not os.path.isdir(rt):
        problems.append("shape: kernel_src/mk_runtime/ missing (copy the shared runtime)")
    else:
        want = {r: p for r, p in SG._files(SS.RUNTIME_DIR, False).items() if r.endswith(".py")}
        have = {r: p for r, p in SG._files(rt, False).items() if r.endswith(".py")}
        for r in sorted(set(want) | set(have)):
            if r not in have and r in RUNTIME_OPTIONAL:
                continue    # a kernel_src vendored before this module existed (it cannot import it): allowed
            if r not in have or r not in want or SG._sha(want[r]) != SG._sha(have[r]):
                problems.append(f"shape: kernel_src/mk_runtime/{r} is not the shared runtime's")
    return problems


# new: M2-WP2 (OLD fuse_gate._shared_shim:2077 compared with layer/shims/, which Module B does not carry: no file is a
# shared shim, so every kernel_src file gets the usual static rules -- stricter)
def _shared_shim(ws, p):
    return False


# from: kernel_workflow/layer/scripts/desc_shims.py:ar_numerics:413 @044c6464 cut: the Contract's effective stages through ref_lib (_cs) instead of `import contract_stage` (absent here: the import would fail silently)
def ar_numerics(ks, contract=None, entry=None):
    seen = {}
    if contract and os.path.isfile(os.path.join(contract, "stages.json")):
        try:
            CS = _cs()
            with open(os.path.join(contract, "stages.json")) as fh:
                for s in CS.effective_stages(json.load(fh)):
                    r = (s.get("allreduce") or {}).get("round") if isinstance(s.get("allreduce"), dict) else None
                    if r:
                        seen.setdefault(r, []).append(f"contract {s.get('id')}.allreduce.round")
        except (OSError, ValueError, ImportError):
            pass
    users = _user_modules(ks)
    if entry in users:
        r = literals(users[entry]).get("AR_ROUND")
        if isinstance(r, str):
            seen.setdefault(r, []).append(f"{entry}.AR_ROUND")
    for name, p in users.items():
        try:
            with open(p) as fh:
                src = fh.read()
        except OSError:
            continue
        for m in _ROUNDING_KW.finditer(src):
            seen.setdefault(m.group(1), []).append(f"{name}.py rounding=")
    if len(seen) > 1:
        return {}, seen, [f"the build's all-reduce rounding is ambiguous: {seen}"]
    if not seen:
        return {}, {}, []
    r = next(iter(seen))
    return {"ar_round": r}, {r: sorted(set(seen[r]))}, []


# ---------------------------------------------------------------------------
# census (DG-8): the rank processes load the task copy's own runtime
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/fuse_gate.py:_load_mp:2228 @044c6464 cut: the task's runtime is mk_ut/rank_exec.py (OLD <task>/mp_harness.py)
def _load_mp(task):
    spec = importlib.util.spec_from_file_location("mk_ut_rank_exec", os.path.join(task, "mk_ut", "rank_exec.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mk_ut_rank_exec"] = mod
    spec.loader.exec_module(mod)
    return mod


# from: kernel_workflow/layer/scripts/fuse_gate.py:_is_census_rank_cmdline:2690 @044c6464 cut: this file is direct_gate.py
def _is_census_rank_cmdline(raw):
    args = [a for a in bytes(raw).split(b"\0") if a]
    if any(b"rocprofv3" in a for a in args):
        return False
    i = next((k for k, a in enumerate(args) if os.path.basename(a) == os.path.basename(THIS).encode()), None)
    return i is not None and b"census-rank" in args[i + 1:]


# ---------------------------------------------------------------------------
# legs (stage_scaffold's leg runner, inside the caller's lease)
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/stage_scaffold.py:_lock_cmd:1150 @044c6464 cut: no lock command (the caller's gpu_lock.sh group: lease covers every leg, D-9); freeze_spec env / MK_TP_GROUPS / t0fix scrub cut (the leg env is rank_exec's _leg_env: regime env from the locked meta)
def _lock_cmd(layer_task):
    env = dict(os.environ)
    for k in ("MK_PROBE", "MK_PROBE_BLOCKS", "MK_STAGE_ALLOW_NATIVE", "MK_STAGE_BLOCKS"):
        env.pop(k, None)
    return [], env


# from: kernel_workflow/layer/scripts/stage_scaffold.py:parse_unittest:1261 @044c6464 cut: t0fix branch, rank_timing / rank spread records; DG-11 speed line in both forms (space / colon), weighted speedup recorded
def parse_unittest(stdout, code):
    r = {"exit": code, "correctness": None, "speedup": None, "incomplete": None, "native_err": None,
         "native_ms": None}
    for ln in stdout.splitlines():
        if ln.startswith("case ") and " baseline_ms=" in ln:
            try:
                ms = float(ln.split(" baseline_ms=", 1)[1].split()[0])
                r["native_ms"] = ms if r["native_ms"] is None else max(r["native_ms"], ms)
            except ValueError:
                pass
        elif ln.startswith("BASELINE_NOISE:"):
            try:
                r["native_err"] = json.loads(ln.split(":", 1)[1]).get("max_rel_err")
            except ValueError:
                pass
        elif ln.startswith("CORRECTNESS:"):
            r["correctness"] = ln.split(":", 1)[1].strip()
        elif "INCOMPLETE" in ln.split(":", 1)[0]:
            r["incomplete"] = ln[:600]
        elif ln.startswith(("INTEGRITY:", "GPU_GROUP:")):
            r["incomplete"] = ln[:600]
    for rx, key in ((SPEED_RE, "speedup"), (WEIGHTED_RE, "weighted_speedup")):
        m = None
        for m in rx.finditer(stdout):
            pass
        if m is not None:
            try:
                r[key] = float(m.group(1))
            except ValueError:
                pass
    return r


# from: kernel_workflow/layer/scripts/stage_scaffold.py:_run:1445 @044c6464 cut: t0fix branch, torch_ext arg; no lock in the command (lock is []); the IPC-fault rerun kept (LOCK_TRIES)
def _run(stage_dir, lock, env, args, log, torch_ext=None):
    cmd = lock + [sys.executable, os.path.join(stage_dir, "unittest.py"), *args]
    env = dict(env, PYTHONSAFEPATH="1")
    t0 = time.monotonic()
    for attempt in range(1, LOCK_TRIES + 1):
        p = subprocess.run(cmd, cwd=stage_dir, env=env, capture_output=True, text=True)
        fault = env_fault(p.returncode, p.stdout + p.stderr)
        if not fault:
            break
        with open(log, "a") as fh:
            fh.write(f"--- {ENV_FAULT_NOTE[fault]} (attempt {attempt}/{LOCK_TRIES}) ---\n")
    with open(log, "a" if attempt > 1 else "w") as fh:
        fh.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    r = parse_unittest(p.stdout, p.returncode)
    r.update(seconds=round(time.monotonic() - t0, 1), log=log, lock_waits=attempt - 1, no_verdict=False)
    if fault == "lock":
        r["incomplete"] = (f"no verdict: the GPU lock was not acquired in {LOCK_TRIES} waits (another job holds "
                           f"the TP group); rerun")
        r["no_verdict"] = True
    elif fault == "ipc":
        r["incomplete"] = (f"no verdict: hipIpcOpenMemHandle failed (invalid device pointer) in all {LOCK_TRIES} "
                           f"runs, a fault of the TP group rather than of the candidate; rerun")
        r["no_verdict"] = True
    cause = inspect_cause(p.stdout + p.stderr) if r["correctness"] is None else None
    if cause and r["incomplete"] is None:
        r["incomplete"] = (f"vLLM could not inspect the model class (ModelConfig): {cause[:300]} -- an "
                           f"environment fault of the leg, not a verdict on the candidate (log {log})")
    if r["correctness"] is None and r["incomplete"] is None:
        r["incomplete"] = (p.stdout + p.stderr)[-800:]
    return r


# from: kernel_workflow/layer/scripts/fuse_gate.py:gpu_checks:3214 @044c6464 cut: phase fuse / stages args; direct legs take the probe settings from CONSTANTS (S-15)
def gpu_checks(task, ws, kind, stages, phase, quick, work, direct=None):
    lock, env = SS._lock_cmd(task)
    for k in ("MK_STAGE_ALLOW_NATIVE", "MK_STAGE_BLOCKS"):
        env.pop(k, None)
    os.makedirs(work, exist_ok=True)
    shutil.rmtree(os.path.join(work, "guard"), ignore_errors=True)
    rows, problems, warnings, extra = {}, [], [], {}

    def fresh(name, mutate=None, extra_env=None):
        d = copy_ws(ws, os.path.join(work, name))
        if mutate:
            mutate(d)
        return d, dict(env, FLYDSL_RUNTIME_CACHE_DIR=tempfile.mkdtemp(prefix="flydsl_", dir=work),
                       MK_GUARD_REPORT=os.path.join(work, "guard", name), MK_GUARD_RECORD_READS="1",
                       **(extra_env or {}))

    def done(d, e):
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(e["FLYDSL_RUNTIME_CACHE_DIR"], ignore_errors=True)

    def unittest(name, args, mutate=None, extra_env=None):
        d, e = fresh(name, mutate, extra_env)
        r = SS._run(d, lock, e, args, os.path.join(work, f"{name}.log"))
        done(d, e)
        rows[name] = r
        if SS.no_verdict(r):
            raise SG.NoVerdict(f"no_verdict: {name}: {r['incomplete']} (log {r['log']})")
        return r

    try:
        if phase == "direct" or (direct or {}).get("full_gate"):
            return _gpu_legs_direct(unittest, fresh, done, lock, task, ws, kind, quick, work, env, rows,
                                    problems, warnings, extra, direct or {})
        return _gpu_legs(unittest, fresh, done, lock, ws, kind, stages, phase, quick, work, env, rows,
                         problems, warnings, extra)
    except SG.NoVerdict as e:
        if (phase == "direct" or (direct or {}).get("full_gate")) and problems:
            warnings.append(str(e))
            return rows, problems, warnings, extra
        return rows, [str(e)], warnings, extra


# new: M2-WP2 (the census leg command of OLD _gpu_legs / _gpu_legs_direct: no lock, no tp_group_lock -- D-9)
def _census_leg(fresh, done, work, ws, names, rows, problems, warnings, extra):
    d, e = fresh("census")
    out = os.path.join(work, "census_out")
    cmd = [sys.executable, THIS, "census-ranks", "--task", d, "--out", out]
    t0 = time.monotonic()
    with open(os.path.join(work, "census.log"), "w") as log:
        p = subprocess.run(cmd, cwd=d, env=dict(e, PYTHONSAFEPATH="1"), stdout=log, stderr=subprocess.STDOUT)
    done(d, e)
    c = _json(os.path.join(out, "census.json"))
    rows["census"] = {"exit": p.returncode, "seconds": round(time.monotonic() - t0, 1),
                      "log": os.path.join(work, "census.log"), "out": out}
    if c is None:
        with open(rows["census"]["log"], errors="replace") as fh:
            fault = SS.env_fault(p.returncode, fh.read())
            if fault:
                raise SG.NoVerdict(f"no_verdict: census: {SS.ENV_FAULT_NOTE[fault]} (log {rows['census']['log']})")
        problems.append(f"census: no result (log {rows['census']['log']})")
    elif c.get("env_abort"):
        # MKCENS1-1: the profiler / HSA runtime aborted a rank's queue: an environment fault, never a pass
        ab = c["env_abort"]
        rows["census"]["env_abort"] = ab
        raise SG.NoVerdict(f"no_verdict: census: environment: profiler / HSA abort in the {ab.get('leg')} leg, rank "
                           f"{ab.get('rank')}: {str(ab.get('line'))[:400]} (log {ab.get('log')}; the census ended at "
                           f"once, nothing counted)")
    else:
        cp, cw, extra["launches_per_layer"], extra["native_launches_per_layer"] = _judge_census_out(
            c, names, out, extra, _ws_phases(ws))
        problems += cp
        warnings += cw


# from: kernel_workflow/layer/scripts/fuse_gate.py:_gpu_legs:3260 @044c6464 cut: L0 (stage dirs, phase fuse); the census command (_census_leg)
def _gpu_legs(unittest, fresh, done, lock, ws, kind, stages, phase, quick, work, env, rows, problems, warnings, extra):
    if not quick:
        r = unittest("l1", [])
        if r["correctness"] != "PASS":
            problems.append(f"l1: the fused layer is not correct ({r['correctness'] or r['incomplete']}; log {r['log']})")
            return rows, problems, warnings, extra
    names = []
    r = unittest("hollow", ["--correctness"], mutate=lambda d: names.extend(hollow(d, kind)))
    if r["correctness"] == "PASS":
        problems.append(f"hollow: still PASS with {names} of mk_{kind}.py emptied: the outputs do not come from "
                        f"the fused kernel (log {r['log']})")
    else:
        problems += SG.hollow_phase_problems(r, _ws_phases(ws), f"{names} of mk_{kind}.py")
    _census_leg(fresh, done, work, ws, names, rows, problems, warnings, extra)
    return rows, problems, warnings, extra


# from: kernel_workflow/layer/scripts/fuse_gate.py:_gpu_legs_direct:3368 @044c6464 cut: the census command (_census_leg); the probe is probe.run over the hook's probe_sequences with the CONSTANTS settings (S-15); a blocked probe (no sequences at run time) is a blocked verdict
def _gpu_legs_direct(unittest, fresh, done, lock, task, ws, kind, quick, work, env, rows, problems, warnings,
                     extra, opts):
    dump = os.path.join(work, "isa_l1")
    shutil.rmtree(dump, ignore_errors=True)
    l1_ok = True
    if not quick:
        r = unittest("l1", [], extra_env={"FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": dump})
        if r["correctness"] != "PASS":
            l1_ok = False
            problems.append(f"l1: the layer kernel is not correct ({r['correctness'] or r['incomplete']}; log {r['log']})")
        isa_resources = _here("isa_resources")
        isa = isa_resources.read_dump(dump) if os.path.isdir(dump) else {}
        names = {n for n in SG.kernel_names(ws) if len(n) >= 3} | {f"mk_{kind}"}
        ip, mine = isa_problems(isa, names)
        extra["resources"] = mine
        rows["resources"] = {"exit": 0 if not ip else 1, "out": dump}
        problems += ip
    else:
        warnings.append("resources: not checked with --quick (no L1 run to dump the ISA of)")

    def probe():
        out = os.path.join(work, "probe", "probe.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        t0 = time.monotonic()
        pr = run_probe(task, ws, out, opts.get("contract"), opts.get("phases"), opts.get("gpu_ids"))
        rows["probe"] = {"exit": 0 if pr.get("ok") else 1, "seconds": round(time.monotonic() - t0, 1), "out": out,
                         "log": pr.get("log")}
        extra["probe"] = _probe_summary(pr)
        if pr.get("blocked"):
            extra["blocked"] = True
        if pr.get("no_verdict"):
            raise SG.NoVerdict(f"no_verdict: probe: {'; '.join(pr.get('problems') or [])[:500]}")
        problems.extend(f"probe: {p}" for p in pr.get("problems") or [])
        for f in pr.get("findings") or []:
            warnings.append(f"probe: {f.get('text') or f}")

    if not l1_ok:
        if not quick:
            probe()
        return rows, problems, warnings, extra
    names = []
    r = unittest("hollow", ["--correctness"], mutate=lambda d: names.extend(hollow(d, kind)))
    if r["correctness"] == "PASS":
        problems.append(f"hollow: still PASS with {names} of mk_{kind}.py emptied: the outputs do not come from "
                        f"the layer kernel (log {r['log']})")
    else:
        problems += SG.hollow_phase_problems(r, _ws_phases(ws), f"{names} of mk_{kind}.py")
    _census_leg(fresh, done, work, ws, names, rows, problems, warnings, extra)
    if not quick:
        probe()
    return rows, problems, warnings, extra


# from: kernel_workflow/layer/scripts/fuse_gate.py:run_probe:3352 @044c6464 cut: probe.run (the hook's sequences, CONSTANTS settings: S-15) replaces stage_probe.run(steps, repeats, blocks)
def run_probe(task, ws, out, contract, phases, gpu_ids):
    return _probe().run(ws, contract, phases=phases, gpu_ids=gpu_ids, work=os.path.dirname(out), out=out)


# from: kernel_workflow/layer/scripts/fuse_gate.py:_ws_phases:3488 @044c6464 cut: the declared phases are meta.phases (new task schema), else meta.mt.phases, else decode (OLD stage_gate.task_phases)
def _ws_phases(ws):
    return task_phases(_json(os.path.join(ws, "meta.json"), {}) or {})


# new: DG-2 (S-16) the phases a frozen task declares: meta.phases (mk.layer_task/1), else meta.mt.phases, else decode
def task_phases(meta):
    ph = meta.get("phases")
    if not ph:
        ph = ((meta.get("mt") or {}).get("phases")) if isinstance(meta.get("mt"), dict) else None
    return [str(p) for p in (ph or ["decode"])]


# new: DG-2 (OLD fuse_gate.phase_supported:3467 -> stage_gate.phase_problems:575: draft / prefill / extend / idle refused,
# target_verify only with its facts/verify.json; the meta-level admission (mt_cases.meta_problems, facts.verify_problems,
# every case's phase) was judged by the UT cold verdict this stage is bound to (cold_verify upstream), on the same bytes
# (DG-1); here the declared phases are re-read and the verify record's presence re-checked)
# MKDRAFT-4: a drafter task (draft_extend / draft_decode only) the same way, with its facts/draft.json; a task mixing
# draft and target phases is refused (the drafter is a separate task)
def phase_supported(task, res, where):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    phases = task_phases(meta)
    draft = [p for p in phases if p in DRAFT_PHASES]
    allowed = DRAFT_PHASES if draft else SUPPORTED_PHASES
    bad = [p for p in phases if p not in allowed]
    if bad and draft and set(bad) <= set(SUPPORTED_PHASES):
        return [f"phase_supported: {where}: draft phase(s) {draft} with {bad}: the drafter is a separate task "
                "(a drafter task declares draft_extend / draft_decode only)"]
    if bad:
        return [f"phase_supported: {where}: phase(s) {bad} are not supported (only {list(allowed)}"
                + (" in a drafter task)" if draft else ")")]
    if "target_verify" in phases and not os.path.isfile(os.path.join(task, "facts", "verify.json")):
        return [f"phase_supported: {where}: the task declares target_verify without facts/verify.json"]
    if draft and not os.path.isfile(os.path.join(task, "facts", "draft.json")):
        return [f"phase_supported: {where}: the task declares {draft} without facts/draft.json"]
    if phases != ["decode"]:
        res["phases"] = phases
    return []


# new: DG-2 / S-16 (replaces OLD fuse_gate.direct_probe_problems:3481 -> stage_probe.verify_probe_supported:1339):
# blocked iff the task's hook module has no probe_sequences entry, or (statically) declares none for a declared phase
def probe_block_problems(task, meta):
    phases = task_phases(meta)
    entries = list(((meta.get("hooks") or {}).get("entries")) or [])
    path = os.path.join(task, str((meta.get("hooks") or {}).get("module") or "layer_hooks.py"))
    if "probe_sequences" not in entries:
        return [f"blocked: no probe sequences for {', '.join(phases)}: meta.hooks.entries has no probe_sequences "
                f"(the frozen task must provide them; kernel-ut layer-ut.md, probe_sequences)"]
    return [f"blocked: no probe sequences for {p}: {why}" for p, why in _probe().hook_phase_refusals(path, phases)]


# from: kernel_workflow/layer/scripts/fuse_gate.py:direct_verdict:3496 @044c6464 cut: + category blocked (S-16), first steps of probe.FIRST_STEP
def direct_verdict(res, problems):
    PB = _here("stage_probe")
    first_step = dict(PB.FIRST_STEP, **DIRECT_FIRST_STEP)
    pr = res.get("probe") or {}
    has = lambda pre: [p for p in problems if p.startswith(pre)]  # noqa: E731
    cat, first, ev = None, None, []
    if has("oracle:"):
        cat, ev = "oracle", has("oracle:")
    elif has("blocked:") or has("probe: blocked:"):
        cat, ev = "blocked", has("blocked:") + has("probe: blocked:")
    elif has("shape:") or has("static:"):
        cat, ev = "compile", has("shape:") + has("static:")
    elif pr and pr.get("category"):
        cat, first, ev = pr["category"], pr.get("first_failure"), has("probe:")
    elif has("l1:"):
        acc = [f for f in pr.get("findings") or [] if (f or {}).get("category") == "error_accumulation"]
        if acc:
            cat, ev = "error_accumulation", has("l1:") + [acc[0].get("text", "")]
        elif pr and not pr.get("no_verdict"):
            cat, ev = "handoff_race", has("l1:") + ["the probe build passes every stage, single and multi-step, "
                                                    "under every block count: the error appears only in the "
                                                    "installed build (suspected race)"]
        else:
            cat, ev = None, has("l1:") + ["the probe gave no verdict (or did not run): the L1 failure is not "
                                          "localised"]
    elif has("resources:"):
        cat, ev = "resources", has("resources:")
    elif has("census:"):
        cat, ev = "census", has("census:")
    elif has("hollow:"):
        cat, ev = "hollow", has("hollow:")
    elif problems:
        cat, ev = None, problems
    if cat is None:
        return None, None, ([f"evidence: {x}" for x in ev[:8]] if ev else [])
    fb = [f"category: {cat}"]
    if first and first.get("stage"):
        fb.append("first failing stage: " + ", ".join(f"{k} {v}" for k, v in first.items()
                                                       if k != "category" and v is not None))
    fb += [f"evidence: {x}" for x in ev[:8]]
    if first_step.get(cat):
        fb.append(f"first step: {first_step[cat]}")
    fb += [f"also: {p}" for p in problems if p not in ev][:8]
    return cat, first, fb


# from: kernel_workflow/layer/scripts/fuse_gate.py:check:3546 @044c6464 cut: phase fuse / L0 / --kernel-src scratch ws (callers build it with candidate_ws) / static_only (-> only="static"); guard_record + weights_scan + guard_runtime + desc_runtime records (S-22); SS.TP.stamp (seal); gate.json write (-> the returned body); the contract and probe settings from the caller / CONSTANTS (S-15); + meta_patch (DG-1), blocked (S-16), optimize_full_gate (S-13), only="probe"
def check(task, ws, *, phase="direct", contract=None, meta_patch=None, work=None, gpu_ids=None, quick=False,
          only=None):
    """The direct gate of ``ws`` (a writable copy of the locked workspace) against ``task`` (a writable copy of the
    frozen snapshot). Returns the stage body (judge_specs.md §6 verdict fields)."""
    if phase not in PHASES:
        raise SystemExit(f"phase {phase}: one of {PHASES}")
    task, ws = os.path.abspath(task), os.path.abspath(ws)
    work = os.path.abspath(work or os.path.join(os.path.dirname(ws), "gate_work"))
    meta, kind, bind = _layer(task)
    t0 = time.monotonic()
    res = {"ok": False, "stage": "direct" if phase == "direct" else "optimize_gate", "phase": phase,
           "quick": bool(quick), "only": only, "blocked": False, "layer_kind": kind,
           "kernel_src_sha": tree_sha(os.path.join(ws, "kernel_src")),
           "problems": [], "warnings": [], "checks": {}, "speedup": None, "weighted_speedup": None,
           "launches_per_layer": None, "native_launches_per_layer": None, "probe": None,
           "category": None, "first_failure": None, "feedback": [], "template_drift": None}
    full = bool((meta.get("judge_options") or {}).get("optimize_full_gate")) and phase == "optimize"
    stages = []
    if phase == "direct" or full:
        contract = os.path.abspath(contract) if contract else None
        stages = contract_stage_ids(contract) if contract else []
        res.update(contract=contract, stage_ids=stages)
    direct = {"contract": contract, "phases": task_phases(meta), "gpu_ids": gpu_ids, "full_gate": full}
    problems, warnings = oracle_problems(task, ws, meta_patch)
    res["warnings"] += warnings
    res["checks"]["oracle"] = not problems
    if not problems:
        problems += phase_supported(task, res, "direct gate")
        if phase == "direct" or full:
            bp = probe_block_problems(task, meta)
            if bp:
                res["blocked"] = True
            problems += bp
        res["checks"]["phase"] = not problems
    res["warnings"] += kv_layout_warnings(ws)
    for name, fn in (("shape", lambda: shape_problems(ws, meta, kind, bind, stages, phase)),
                     ("static", lambda: static_problems(ws, bind) + desc_static_problems(ws, bind, contract))):
        if problems:
            break
        got = fn()
        problems += got
        res["checks"][name] = not got
    if not problems and only != "static":
        saved = os.environ.get("HIP_VISIBLE_DEVICES")
        if gpu_ids:
            os.environ["HIP_VISIBLE_DEVICES"] = str(gpu_ids).replace("+", ",")
        try:
            if only == "probe":
                rows, extra = {}, {}
                out = os.path.join(work, "probe", "probe.json")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                pr = run_probe(task, ws, out, contract, direct["phases"], gpu_ids)
                rows["probe"] = {"exit": 0 if pr.get("ok") else 1, "out": out, "log": pr.get("log")}
                extra["probe"] = _probe_summary(pr)
                extra["blocked"] = bool(pr.get("blocked"))
                if pr.get("no_verdict"):
                    problems.append(f"no_verdict: probe: {'; '.join(pr.get('problems') or [])[:500]}")
                problems += [f"probe: {p}" for p in pr.get("problems") or []]
                warnings = [f"probe: {f.get('text') or f}" for f in pr.get("findings") or []]
                res["warnings"] += warnings
            else:
                rows, gp, gw, extra = gpu_checks(task, ws, kind, stages, phase, quick, work, direct)
                problems += gp
                res["warnings"] += gw
        finally:
            if saved is None:
                os.environ.pop("HIP_VISIBLE_DEVICES", None)
            else:
                os.environ["HIP_VISIBLE_DEVICES"] = saved
        res["blocked"] = bool(res["blocked"] or extra.pop("blocked", False))
        res.update(extra)
        for k, v in rows.items():
            res["checks"][k] = _row(v)
        res["speedup"] = (rows.get("l1") or {}).get("speedup")
        res["weighted_speedup"] = (rows.get("l1") or {}).get("weighted_speedup")
        try:
            eng = guard_engagement(work)
        except Exception as e:  # noqa: BLE001 -- a broken report never turns the verdict into a crash
            eng = None
            res["warnings"].append(f"guard: recording engagement failed ({type(e).__name__}: {e}); verdict unchanged")
        res["guard_engagement"] = eng
        problems += backend_gate_problems(eng)
        sp = res["speedup"]
        if isinstance(sp, (int, float)) and sp < SG.SLOW_SPEEDUP:
            res["warnings"].append(f"speedup {sp} < {SG.SLOW_SPEEDUP}: correct but far slower than native")
    if phase == "direct":
        res["template_drift"] = template_drift(ws, os.path.join(os.path.dirname(ws), TEMPLATE_FILLS))
    no_verdict = any(p.startswith("no_verdict:") for p in problems)
    if not no_verdict:
        res["category"], res["first_failure"], res["feedback"] = direct_verdict(res, problems)
    res.update(ok=not problems, problems=problems, no_verdict=no_verdict, seconds=round(time.monotonic() - t0, 1))
    if no_verdict:
        raise NoVerdict("; ".join(p for p in problems if p.startswith("no_verdict:"))[:2000])
    return res


# ---------------------------------------------------------------------------

_NS = {}


# new: M2-NS (fill the OLD sibling namespaces once every function exists)
def _bind_namespaces():
    g = globals()
    sg = types.SimpleNamespace(**{n: g[n] for n in (
        "_json", "_sha", "_parse", "_defs", "_dotted", "_sources", "kernel_names", "_Static", "NoVerdict",
        "case_phase", "report_cases", "hollow_phase_problems", "LAYER_OK", "SLOW_SPEEDUP")})
    sg._files, sg.SCRATCH = _sg_files, SG_SCRATCH
    ss = types.SimpleNamespace(**{n: g[n] for n in (
        "_json", "_write_json", "device_fn", "env_fault", "no_verdict", "inspect_cause", "_lock_cmd", "_run",
        "ENV_FAULT_NOTE", "RUNTIME_DIR")})
    isa = types.SimpleNamespace(parse_isa=parse_isa, memory_ops=memory_ops, read_dump=read_dump)
    ds = types.SimpleNamespace(ar_numerics=ar_numerics, DESC_FILE=DESC_FILE, literals=literals,
                               _user_modules=_user_modules)
    _NS.update(stage_gate=sg, stage_scaffold=ss, isa_resources=isa, desc_shims=ds)
    return sg, ss


SG, SS = _bind_namespaces()


# new: M2-WP2 (internal CLI of the census leg: OLD fuse_gate.py census-ranks / census-rank)
def main(argv=None):
    ap = argparse.ArgumentParser(description="direct gate internals (census rank processes)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("census-rank", "census-ranks"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True)
        p.add_argument("--out", required=True)
        if name == "census-ranks":
            p.add_argument("--timeout", type=int, default=CENSUS_TIMEOUT_S)
    a = ap.parse_args(argv)
    if a.cmd == "census-rank":
        import faulthandler
        faulthandler.register(signal.SIGUSR1, all_threads=True)
        census_rank(os.path.abspath(a.task), a.out)
        return 0
    census_ranks(a.task, a.out, timeout=a.timeout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
