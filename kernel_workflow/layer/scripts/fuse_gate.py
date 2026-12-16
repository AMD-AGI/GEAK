#!/usr/bin/env python3
"""The Fuse / Optimize verdict on a fused layer: re-read and re-run what an agent left in its workspace.

  fuse_gate.py prepare --task LAYER --out FUSE_DIR [--stages STAGES.json] [--from-layer-task] [--force]
                       [--direct [--contract C] [--stage-root R]]
      FUSE_DIR/workspace = a copy of the layer task dir (layer_weights/ and reference_io/ as symlinks to
      the task's), a git repo. Without --from-layer-task / --direct every stage's authored kernel_src/ is
      imported flat into kernel_src/: its mk_stage.py as mk_stage_<id>.py, its other modules
      (stage_<id>.py, ...) under their own names, plus a generated mk_stages.py (RUN[stage id] = that
      stage's run). Every mode gives kernel_src/mk_runtime/ the shared runtime modules it lacks (a task
      vendored by an older checkout), as stage_templates.py fill does for a stage.
      --direct (route=direct, docs/direct_layer.md): the layer task alone, and every stage of the contract
      C (default <eval dir>/contracts/<kind>) whose stage task (R, default <eval dir>/stage_tasks/<kind>)
      derived an op template (op_spec.json template.ok) is filled in: stage_templates.py fill writes its
      kernel_src/stage_<id>.py (and its standalone launcher as mk_stage_<id>.py). The fills are listed in
      FUSE_DIR/template_fills.json (TEMPLATE_FILLS; the filled sources kept in FUSE_DIR/template_fills/).
      Except with --from-layer-task, writes kernel_src/mk_kv_layout.json (R5: the kernel is built against the Contract,
      so the task's harness hands its candidate legs the Contract's KV layout, the native legs keep the engine's) and
      kernel_src/mk_guard.json (V3: the framework stamp + the KV tensor specs mk_runtime.guard.admit checks at run time).
      W1 (mk.desc/1, docs/desc.md): when the Contract's attention stage is a decode_attention template and a desc shim
      exists for the task (layer/shims/<meta framework>/<family>: candidate_bind.target + layer kind) whose VERSIONS
      covers meta.framework.version (else prepare.json desc.skipped says why and nothing more is written), also
      kernel_src/mk_desc.json (the template's layout constants become build parameters), the shim vendored to
      kernel_src/mk_shims/ and mk_guard.json's desc / numerics keys (prepare.json ``desc``); otherwise nothing more.
      Writes FUSE_DIR/prepare.json.
  fuse_gate.py check --task LAYER (--workspace WS | --kernel-src DIR --out GATE.json) [--stages S]
                     [--phase fuse|optimize|direct] [--quick] [--static-only]
                     [--out GATE.json] [--contract C] [--probe-steps 4] [--probe-repeats 3]
                     [--probe-blocks 1,7,all] [--template-fills F]
      --kernel-src gates the layer task with only its kernel_src/ replaced by DIR (built next to GATE.json),
      so a lane workspace's other files never enter the verdict.
  fuse_gate.py extract --workspace WS --contract C --stage-root R --out D [--ids a,b]
      route=direct with direct_fallback=stages (hybrid, docs/direct_layer.md §12 part 2): every listed stage
      (default: every stage of C) of the whole-layer kernel in WS becomes a stage workspace D/<id>/workspace = a
      copy of its stage task R/<id> whose kernel_src/ holds the module defining ``stage_<id>`` (the boundary must
      be its own module, not mk_<kind>.py), the kernel_src modules it imports (transitively), its standalone
      launcher (WS's mk_stage_<id>.py, which prepare --direct filled from the template) as mk_stage.py, and the
      shared runtime. The workflow then runs stage_gate on each: a stage that passes is
      reused as authored, the others go to StageAuthor. Writes D/extract.json.
  fuse_gate.py install --task LAYER --workspace WS --gate GATE.json
      Replaces LAYER/kernel_src with WS/kernel_src when GATE.json passed (full check) on exactly that
      kernel_src; the previous kernel_src is kept next to GATE.json.
  fuse_gate.py keep --workspace WS [--sha SHA] [--restore COMMIT]
      route=direct speed refines (docs/direct_layer.md): commit WS/kernel_src as the tree a passing gate checked
      (its kernel_src_sha = SHA) and print the commit; with --restore, put WS/kernel_src back to such a commit
      first (files added since are removed) and check it against SHA, so install accepts that gate again.
  fuse_gate.py walkback --task LAYER --lane-workspace W [--stages S] [--max 4] --out DIR [--install]
      The lane's kernel_src/ (working tree, then its last commits, newest first) on the layer task: the first
      that passes ``check --phase optimize`` wins (and is installed with --install). Reaching the installed
      kernel_src (the lane's seed) stops the walk. Writes DIR/walkback.json.
  fuse_gate.py optimize-task --task LAYER --out DIR
      The Optimize lane's kernel_path (design §6.3, D6): DIR = LAYER's entries as absolute symlinks, except
      kernel_src/ (a writable copy of the installed seed), seed_src/ (a read-only copy of it: the timing baseline),
      meta.json (LAYER's + ``perf_baseline: {"kind": "kernel_src", "dir": "seed_src", "sha256": <seed>}``; meta.json is
      not pinned, so meta.integrity still verifies), the top-level .py files (copies: Python puts a script's resolved
      dir on sys.path), baseline_overlay/ baseline_ref/ baseline_src/ (copies: the lane's Setup chmods them) and
      cache/ (a dir of links: a lite reference generated here stays here). LAYER is never written. Rebuilt on every
      run (refuses a DIR that is not empty and not an earlier optimize-task). Prints one JSON line.
--stages is a JSON file or the JSON itself. Every command prints one JSON object (``ok`` false with
``problems`` when it refused).

check, CPU (a failing one stops the rest):
  oracle   every file of LAYER outside kernel_src/ is in WS byte for byte (layer_weights/, reference_io/
           through meta.integrity only); WS adds no .py outside kernel_src/; meta.integrity verifies in WS
  shape    the adapter file of meta.candidate_bind defines its class; kernel_src/mk_<kind>.py has a
           ``@...kernel`` function; kernel_src/mk_runtime/ is the shared runtime; some source imports
           flydsl. phase fuse also: mk_stages.py defines RUN, and for every stage with a device
           function mk_<kind>.py imports ``stage_<id>`` from kernel_src/stage_<id>.py (one source for
           the fused kernel and the per-stage launch) and uses it
  static   stage_gate's rules on kernel_src/ (tensor-method rules on the host entries mk_stages.py and
           mk_stage_*.py only); the adapter may import the framework, but calls on ``self`` reach only
           its own methods or tensor metadata (no ``self.mlp(...)``); a desc kernel (mk_guard.json
           ``desc``) also ``desc_static_problems``: the adapter builds through ``desc.variant``, passes
           ``desc=`` to admit and never launches the directly imported entry, the entry reads
           ``__mk_desc_tag__``, WIDTHS within supports.width, mk_guard.json numerics the build's
check, GPU (skipped with --static-only), each in a fresh copy under <out dir>/gate_work/ with its own
FLYDSL_RUNTIME_CACHE_DIR, under the layer task's GPU lock:
  l1       the full layer unittest must PASS (speedup recorded)                      [not with --quick]
  hollow   every kernel function of mk_<kind>.py emptied: --correctness must not PASS
  census   rocprofv3 kernel trace of both legs, every rank: each timing case captured into a graph and
           replayed between two sentinel kernels; then each case again with the layer swapped for a stub
           that launches nothing (the harness phase: exactly the pinned harness's own per-call ops H, e.g.
           cases_sglang's scratch fill and prev_topk mapping / unchanged check). Per rank and case, after
           subtracting H (exact names and counts, native leg's H; the candidate leg's must be the same) the
           candidate must launch exactly one kernel per replay, named neither like an op of H nor like
           any kernel of the native leg's remainder; a missing / failed harness phase is a problem (no harness
           env on any rank, a hand-written cases.py: H empty, the old rule); the candidate leg rebinding
           torch / harness callables (fingerprints vs native) or returning a tensor subclass is a problem.
           gate.json ``census``: the per-case summary; census_out/census_judged.json: the multisets
  l0       every stage task re-run (--correctness) with WS/kernel_src and mk_stage.py = mk_stages.RUN[id]:
           must PASS in phase fuse; recorded as warnings in phase optimize            [not with --quick]
Phase direct (route=direct, docs/direct_layer.md §6): one agent wrote the whole layer kernel. No L0 (no per-stage
entry); shape asks, instead of mk_stages.py and the imported device functions, that every stage of the contract C
has exactly one ``stage_<id>`` function in kernel_src/ that something calls (the boundary the probe and a fallback
need);
oracle, static, L1, hollow and census as in fuse, plus:
  resources the L1 run is compiled with FLYDSL_DUMP_IR=1: every kernel of kernel_src in that ISA must
           have no scratch, at most 512 VGPRs and 64 KiB LDS (gfx942)               [not with --quick]
  probe    stage_probe.py run (single step, multi-step from a seeded and from an empty cache, block
           counts --probe-blocks, --probe-repeats repeats): every failure is a problem; runs after a
           failing L1 too, to localise it; with L1 failing and the probe clean, the category is
           handoff_race ("only in the installed build")                             [not with --quick]
  template_drift each stage prepare filled from a template (--template-fills, default
           <workspace>/../template_fills.json): its stage_<id>.py now against the fill (recorded only)
Every phase also records ``guard`` (V3, never a problem): the adapter's mk_runtime.guard.admit calls (a warning without
one), kernel_src/mk_guard.json and its consistency with mk_kv_layout.json, and after the GPU legs ``guard.runtime``:
each leg's per-rank decisions (MK_GUARD_REPORT=<out dir>/gate_work/guard/<leg>). W5: ``guard.weights_scan`` {scan,
runtime, declared, missing, dynamic}: the weight paths the adapter / kernel_src read in code (static scan,
adapter_weight_reads) and, after the GPU legs, at run time (MK_GUARD_RECORD_READS=1: the decisions'
``weights_read``), filtered by the task's layer_weights index, against mk_guard.json ``weights``; a missing path is
a warning, never a problem. A desc kernel (mk_guard.json ``desc``)
also gets ``guard.desc`` (record only): the shim, its VERSIONS, whether the vendored copy is the shared one, the
mk_desc.json problems / build params / defaults, and after the GPU legs each leg's descriptor verdicts (``ok <key_tag>``
or the validate problems) and key tags.
gate.json then has ``category`` (docs/direct_layer.md §8; the first of: oracle, compile, the probe's
category / error_accumulation / handoff_race for an L1 failure, resources, census, hollow),
``first_failure``, ``probe`` and ``feedback`` (category first, then the evidence and the first step).
Writes GATE.json (default WS/../gate.json) and prints it; ``FUSE_GATE: PASS|FAIL`` on stderr.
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import stage_gate as SG  # noqa: E402
import stage_scaffold as SS  # noqa: E402

THIS = os.path.abspath(__file__)
PHASES = ("fuse", "optimize", "direct")
TEMPLATE_FILLS = "template_fills.json"
# phase direct: what one gfx942 workgroup of a persistent kernel may use
DIRECT_LIMITS = {"vgpr": 512, "lds_bytes": 65536}
DIRECT_FIRST_STEP = {
    "oracle": "restore the pinned files of the workspace (only kernel_src/ is yours)",
    "compile": "fix the shape / static / build problem first; if mk_runtime is not the shared runtime, prepare again",
}
LINKED = ("layer_weights", "reference_io")
# UT-lite: the layer task's live-reference cache (synth_ref; not pinned, keyed by the generator / manifest /
# facts / weights) is linked like reference_io/, when the task has one, so a workspace reads the reference instead
# of regenerating it; check --kernel-src gives its own scratch workspace a real, empty cache/ when the task has none
# (scratch_ws_cache), so every GPU leg links one dir
OPTIONAL_LINKED = ("cache",)
SCRATCH = SG.SCRATCH + ("_calibrate.lock", "_fuse_*", "kernel_src.installing", "kernel_src.old_*")
COPY_IGNORE = (".git", "__pycache__", "*.pyc", "_cand_overlay", "_baseline_random*", "gate_work",
               ".torch_ext", ".rocprofv3", "build", "*.so", "*.o")
FRAMEWORK_IMPORTS = ("vllm", "sglang")
SENTINEL = "spin_kernel"
SENTINEL_CYCLES = 100000
CENSUS_REPLAYS = 5
CENSUS_WARMUP = 3
# before a census rank still running is killed: SIGUSR1 (census-rank registers faulthandler on it, so a hung rank
# leaves its Python stacks in rank.log), then this many seconds for the dump. Diagnostics only.
CENSUS_STACK_WAIT_S = 5.0
CENSUS_TAIL_CHARS = 1500
# K2: the one kernel_src locator (stdlib only) every generated / template entry file starts with (after import os,
# sys). The marker mk_runtime/__init__.py is in every kernel_src (stage_templates.vendor_runtime) and never in a
# harness overlay (_cand_overlay/ holds the one copied file); abspath, not realpath, so inside <T>/kernel_src (also
# mp_harness.seed_task's symlinked one) _KS is the string the legacy MK_TASK_DIR-or-../kernel_src rule gave.
# handback.py pack rewrites the legacy forms of an old install to it (docs/handback.md).
KS_LOCATE = '''# kernel_src finds itself (K2): this dir when it holds mk_runtime/ (delivered / installed kernel_src, any name,
# no env needed); else -- this file was copied alone into an overlay -- MK_TASK_DIR/kernel_src, else ../kernel_src.
_HERE = os.path.dirname(os.path.abspath(__file__))
_KS = (_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py"))
       else os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))
if _KS not in sys.path:
    sys.path.insert(0, _KS)
'''
STAGES_SRC = '''"""Per-stage entry points of {kind} (generated by fuse_gate.py prepare).

RUN[stage id] is that stage's ``run(layer, **inputs)``: it launches the stage's device function on
its own. The fused kernel in mk_{kind}.py calls the same device functions (same modules), and the
gate's L0 regression runs every stage task through RUN, so keep RUN covering every stage.
"""

import os
import sys

''' + KS_LOCATE + '''
{imports}

RUN = {{
{entries}
}}
'''
L0_SHIM = '''"""L0 regression shim (fuse_gate.py): stage {sid} through the fused kernel_src's mk_stages.RUN."""

import os
import sys

''' + KS_LOCATE + '''
import mk_stages  # noqa: E402

run = mk_stages.RUN[{sid!r}]
'''


def _json(path, default=None):
    return SS._json(path, default)


def _here(name):
    """A sibling script module, imported with this directory on sys.path: importing mp_harness (the oracle
    check does) pops sys.path[0], which is this directory when fuse_gate.py runs as a script."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    return importlib.import_module(name)


def _ident(sid):
    return re.sub(r"\W", "_", str(sid))


def _scratch(rel):
    return any(fnmatch.fnmatch(p, pat) for p in rel.split(os.sep) for pat in SCRATCH)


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


def candidate_ws(task, kernel_src, dst):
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
    return dst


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


def load_stages(path):
    """--stages: a JSON file, or the JSON itself (the workflow cannot write files)."""
    if not path:
        return []
    if path.lstrip()[:1] in "[{":
        try:
            d = json.loads(path)
        except ValueError as e:
            raise SystemExit(f"--stages: not JSON ({e})")
    else:
        d = _json(path)
    if d is None:
        raise SystemExit(f"{path}: not JSON")
    rows = d.get("stages") if isinstance(d, dict) else d
    out = []
    for s in rows or []:
        if not isinstance(s, dict) or not s.get("id"):
            raise SystemExit(f"{path}: every stage needs an id ({s!r})")
        out.append(s)
    return out


def _git(ws, *args, check=True):
    return subprocess.run(["git", "-C", ws, "-c", "user.name=fuse_gate", "-c", "user.email=fuse_gate@localhost",
                           *args], capture_output=True, text=True, check=check)


def _layer(task):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    kind = meta.get("layer_kind")
    bind = meta.get("candidate_bind") or {}
    if not kind or not bind.get("file") or not bind.get("impl_attr"):
        raise SystemExit(f"{task}/meta.json: no layer_kind / candidate_bind (not a layer task)")
    return meta, kind, bind


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def import_stages(ws, stages, kind, adapter_file):
    """Copy each stage's authored kernel_src/ flat into WS/kernel_src; write mk_stages.py."""
    ks = os.path.join(ws, "kernel_src")
    reserved = {"mk_stages.py", f"mk_{kind}.py", os.path.relpath(adapter_file, "kernel_src")}
    owners, index, problems = {}, [], []
    for st in stages:
        sid = st["id"]
        src = os.path.join(st.get("workspace") or "", "kernel_src")
        if not os.path.isfile(os.path.join(src, "mk_stage.py")):
            problems.append(f"{sid}: no kernel_src/mk_stage.py in its workspace ({st.get('workspace')})")
            continue
        entry = f"mk_stage_{_ident(sid)}"
        fn = SS.device_fn(sid) if st.get("device_function") else ""
        if fn and not os.path.isfile(os.path.join(src, f"{fn}.py")):
            problems.append(f"{sid}: no kernel_src/{fn}.py in its workspace")
        for d, dirs, fs in os.walk(src):
            dirs[:] = [x for x in dirs if x not in ("mk_runtime", "__pycache__") and not _scratch(x)]
            for f in fs:
                rel = os.path.relpath(os.path.join(d, f), src)
                if _scratch(rel):
                    continue
                dst_rel = f"{entry}.py" if rel == "mk_stage.py" else rel
                if dst_rel in reserved:
                    problems.append(f"{sid}: kernel_src/{rel} would overwrite the fused layout's {dst_rel}")
                    continue
                sha = SG._sha(os.path.join(d, f))
                prev = owners.get(dst_rel)
                if prev and prev[1] != sha:
                    problems.append(f"kernel_src/{dst_rel} differs between stages {prev[0]} and {sid}: "
                                    f"rename the helper in one of them")
                    continue
                owners[dst_rel] = (sid, sha)
                os.makedirs(os.path.dirname(os.path.join(ks, dst_rel)), exist_ok=True)
                shutil.copy2(os.path.join(d, f), os.path.join(ks, dst_rel))
        index.append({"id": sid, "entry_module": entry, "device_function": fn,
                      "device_module": f"kernel_src/{fn}.py" if fn else "",
                      "workspace": st.get("workspace"), "task_dir": st.get("task_dir"),
                      "speedup": st.get("speedup")})
    if problems:
        return index, problems
    imports = "\n".join(f"from {r['entry_module']} import run as _{_ident(r['id'])}  # noqa: E402"
                        for r in index)
    entries = "\n".join(f"    {r['id']!r}: _{_ident(r['id'])}," for r in index)
    with open(os.path.join(ks, "mk_stages.py"), "w") as fh:
        fh.write(STAGES_SRC.format(kind=kind, imports=imports, entries=entries))
    return index, []


def refresh_runtime(ws):
    """Give WS/kernel_src/mk_runtime the shared runtime's modules it lacks (stage_templates.vendor_runtime:
    files it has are left alone, the shape check holds them to the shared ones). Returns what was added."""
    ST = _here("stage_templates")
    ks = os.path.join(ws, "kernel_src")
    if not os.path.isdir(ks):
        return []
    return [os.path.relpath(p, ws) for p in ST.vendor_runtime(ks)]


# R5 (docs/direct_layer.md, docs/layer_unittest_freeze.md): a Contract-built kernel addresses the KV cache through the
# Contract's kv_write.layout.kv_strides (constants), so its candidate leg must be handed a cache of that layout. The
# file below in kernel_src/ declares it; the task's harness (mp_harness.candidate_kv_layout, vendored since R5) then gives
# the candidate legs (L1, hollow, census, probe) the Contract's plain block-outermost cache while the native legs keep the
# task's replay layout (the engine core's on a live-prefix task: native reference and timing).
KV_LAYOUT_FILE = "mk_kv_layout.json"
KV_LAYOUT_DOC = {
    "cache": "contract",
    "why": ("this kernel_src was built against the Contract (fuse_gate prepare): it addresses the KV cache through the "
            "Contract's kv_write.layout.kv_strides, so the layer task's candidate leg hands it a cache of that layout "
            "(the plain block-outermost tensor) while the native legs keep the engine layout (R5). Do not delete."),
}


def write_kv_layout(ws, contract=None):
    """WS/kernel_src/mk_kv_layout.json (KV_LAYOUT_DOC, plus the Contract's kv_strides for the record when ``contract``
    has a kv_write stage). Returns its path."""
    doc = dict(KV_LAYOUT_DOC)
    try:
        CS = _here("contract_stage")
        stages = CS.effective_stages(_json(os.path.join(contract, "stages.json"))) if contract else []
        lay = next(((s.get("kv_write") or {}).get("layout") for s in stages
                    if isinstance((s.get("kv_write") or {}).get("layout"), dict)), None)
        if lay:
            doc.update(contract=os.path.abspath(contract), kv_strides=lay.get("kv_strides"),
                       block_size=lay.get("block_size"), kv_fmt=lay.get("kv_fmt"))
            if isinstance(lay.get("v_strides"), dict):
                # SGLang: K and V are two token-row pools (page size 1); both legs get the engine's pools, which
                # already are this layout (cases_sglang does not read MK_KV_LAYOUT)
                doc.update(v_strides=lay["v_strides"],
                           note=("V lives in its own buffer (SGLang's token pool, v_strides): the K / V pools of both "
                                 "legs already have the Contract's layout; this file changes nothing on SGLang"))
    except Exception:  # noqa: BLE001 -- the record is informative; the declaration is "cache"
        pass
    path = os.path.join(ws, "kernel_src", KV_LAYOUT_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    SS._write_json(path, doc)
    return path


def kv_layout_warnings(ws):
    """check: [warning] when the candidate leg will NOT get the Contract's KV layout (verdict unchanged): kernel_src has
    no mk_kv_layout.json (a workspace prepared before R5), or the task's vendored harness predates it (the file is
    then ignored). On a task that replays with the engine layout (live prefix) a kernel addressing the
    cache through the Contract's kv_strides then reads the wrong memory."""
    out = []
    if not os.path.isfile(os.path.join(ws, "kernel_src", KV_LAYOUT_FILE)):
        out.append(f"kv_layout: kernel_src/{KV_LAYOUT_FILE} missing: the candidate legs get the task's replay KV layout "
                   f"(the engine core's on a live-prefix task), not the Contract's kv_strides layout "
                   f"(fuse_gate prepare writes the file)")
    else:
        try:
            with open(os.path.join(ws, "mp_harness.py")) as fh:
                aware = "KV_LAYOUT_FILE" in fh.read()
        except OSError:
            aware = False
        if not aware:
            out.append(f"kv_layout: the task's harness (vendored before R5) ignores kernel_src/{KV_LAYOUT_FILE}: the "
                       f"candidate legs get the task's replay KV layout; re-vendor the task (task_scaffold vendor) to "
                       f"hand them the Contract's")
    return out


# V3 (runtime/mk_runtime/guard.py): the deliverable's version stamp + runtime KV layout spec. ``mk_kv_layout.json``
# keeps its keys (the harness reads ``cache``); the guard also derives the K / V expectations from it at run time.
GUARD_FILE = "mk_guard.json"
GUARD_SCHEMA = "mk.guard/1"
STAMP_KEYS = ("name", "version", "commit", "src_commit", "image_digest")
_KV_FMT_DTYPES = {"bf16": ["torch.bfloat16"], "fp16": ["torch.float16"],
                  "fp8_e4m3fnuz": ["torch.float8_e4m3fnuz", "torch.uint8"],
                  "fp8_e4m3": ["torch.float8_e4m3fn", "torch.uint8"]}
_KV_FMT_BYTES = {"bf16": 2, "fp16": 2, "fp8_e4m3fnuz": 1, "fp8_e4m3": 1}
_DTYPE_BYTES = {"uint8": 1, "int8": 1, "float8_e4m3fnuz": 1, "float8_e4m3fn": 1, "bfloat16": 2, "float16": 2,
                "int32": 4, "float32": 4, "int64": 8}
GUARD_ALIGN = 16


def framework_stamp(meta):
    """The deliverable's framework stamp: Freeze's ``meta.framework`` (name, version, commit, src_commit,
    image_digest, + packages when Freeze recorded them)."""
    fw = (meta or {}).get("framework") or {}
    out = {k: fw[k] for k in STAMP_KEYS if fw.get(k) is not None}
    if isinstance(fw.get("packages"), dict):
        out["packages"] = fw["packages"]
    return out


def _contig(shape):
    st, acc = [], 1
    for s in reversed(shape):
        st.append(acc)
        acc *= int(s)
    return st[::-1]


KV_RECORD_KEYS = ("kv_strides", "v_strides", "block_size", "kv_fmt")   # == guard.KV_RECORD_KEYS


def state_span(path, layout, page_bytes=None, source=""):
    """mk_guard.json ``span`` of a state cache (a Mamba-style page holding several states, e.g. KDA's conv + recurrent
    state) from its in-page ``layout`` ([{dtype, shape, offset, bytes}], facts/kv.json ``state_layout`` =
    mk_runtime.guard.state_layout of the frozen layer's per-state views): the bytes of one page the kernel reads
    (the last state's end) and the states' dtype / shape / offset. The runtime guard admits a page stride >= the span
    whose per-state views (``from`` = ``<path>.kv_cache``) have exactly this layout, so a server page padded past
    the span (vLLM's hybrid allocator pads the state page to the attention page) is admitted. Returns (span,
    problems)."""
    probs, states = [], []
    if not isinstance(layout, list) or not layout:
        return None, [f"{path}: state_layout is not a non-empty list"]
    for i, st in enumerate(layout):
        try:
            shape = [int(x) for x in st["shape"]]
            dt = str(st["dtype"])
            dt = dt if dt.startswith("torch.") else f"torch.{dt}"
            n = 1
            for x in shape:
                n *= x
            nb = int(st["bytes"]) if st.get("bytes") is not None else n * _DTYPE_BYTES[dt[6:]]
            states.append({"dtype": dt, "shape": shape, "offset": int(st["offset"]), "bytes": nb})
        except (KeyError, TypeError, ValueError) as e:
            probs.append(f"{path}: state_layout[{i}] unreadable ({type(e).__name__}: {e})")
    if probs:
        return None, probs
    if states[0]["offset"] != 0:
        probs.append(f"{path}: state_layout[0] does not start the page (offset {states[0]['offset']})")
    nbytes = max(st["offset"] + st["bytes"] for st in states)
    if page_bytes is not None and nbytes > int(page_bytes):
        probs.append(f"{path}: state_layout spans {nbytes} B, past the frozen page of {page_bytes} B")
    return {"bytes": nbytes, "states": states, "from": f"{path}.kv_cache",
            "source": source or "facts/kv.json state_layout"}, probs


def guard_backends(task_like, weights, override=None):
    """mk_guard.json ``backends``: for the module of every weight path the kernel reads (``guard.module_of``), the
    backend facts of the frozen layer (mk_runtime.guard.backend_facts: the fp8 MoE / linear quant method and the
    backend it picked, aiter's shuffle flags) -- ``override`` (guard_retrofit / guard-variants ``--backends``:
    ``mk_runtime.guard.backend_record`` of the frozen regime's layer, ``{probes, backends}``; a bare ``{module path:
    facts}`` = ``layer_backends`` with the current probe set), else the capture's ``layer_weights/rank*.json``
    ``backends`` (written with ``backends_complete``: a module it does not list had none; ``backends_probes``, absent
    = the first set). Returns (backends, source, probes); (None, None, None) when neither has them (pre-backend task:
    not checked, ``undeclared``)."""
    G = _guard_module()
    src = facts = probes = None
    if isinstance(override, dict):
        if isinstance(override.get("backends"), dict) and isinstance(override.get("probes"), dict):
            facts, probes = override["backends"], override["probes"]
        else:
            facts, probes = override, G.BACKEND_PROBES
        src = "--backends (mk_runtime.guard.backend_record of the frozen regime's layer)"
    else:
        for p in sorted(glob.glob(os.path.join(task_like, "layer_weights", "rank*.json"))):
            d = _json(p, {}) or {}
            if isinstance(d.get("backends"), dict) and d.get("backends_complete"):
                facts, src = d["backends"], f"layer_weights/{os.path.basename(p)} backends"
                probes = d.get("backends_probes") if isinstance(d.get("backends_probes"), dict) else \
                    G.BACKEND_PROBES_V1
                break
    if facts is None:
        return None, None, None
    mods = sorted({_module_of(w["path"]) for w in weights or [] if isinstance(w, dict) and w.get("path")})
    return {m: dict(facts.get(m) or {}) for m in mods}, src, {k: list(v) for k, v in probes.items()}


_BACKEND_NAMED = re.compile(r"moe|fp8", re.I)


def backends_unidentified(backends):
    """The modules of ``backends`` whose quant method is an fp8 / MoE one (class name) but whose facts hold nothing
    besides ``quant_method``: on such a framework build no probe names the backend, so AITER and Triton record the
    same facts and the guard cannot tell them apart (reported, never silent)."""
    return sorted(m for m, f in (backends or {}).items()
                  if isinstance(f, dict) and set(f) == {"quant_method"} and _BACKEND_NAMED.search(str(f["quant_method"])))


def _module_of(path):
    """== mk_runtime.guard.module_of: the module path of a weight path (``a.b.w`` -> ``a.b``, ``mod|x.y`` -> ``mod``,
    ``w`` -> ``""``)."""
    path = str(path)
    if "|" in path:
        return path.split("|", 1)[0]
    return path.rsplit(".", 1)[0] if "." in path else ""


# MK_SORTED_MOE_TOPK=1 in the freeze regime: the kernel was checked only against a native MoE top-k sorted by
# expert (cases_vllm.sorted_moe_topk); a server does not read this env and its router returns the same experts in
# another order. mk_guard.json ``moe_topk_order``: the runtime guard admits only when the live router sorts or the
# adapter declares MK_TOPK_ORDER_INDEPENDENT = True (mk_runtime.guard.moe_topk_order), else refuses (``backend``).
SORTED_TOPK_ENV = "MK_SORTED_MOE_TOPK"
SORTED_TOPK_WHY = ("validated only with the native MoE top-k sorted by expert (the harness's cases_vllm."
                   "sorted_moe_topk); a server's router returns the same experts in another order. Admitted when "
                   "the live router sorts or the adapter declares MK_TOPK_ORDER_INDEPENDENT = True (the author's "
                   "statement that the kernel's output does not depend on the native top-k order); else refused")


def guard_doc(task_like, contract=None, ks=None, extra_weights=None, backends=None, state_layouts=None):
    """The mk_guard.json of a kernel built for ``task_like`` (a layer task or its workspace copy: meta.json,
    facts/kv.json) against ``contract``. Tensor specs, in order of authority: the Contract's decode_attention
    ``template.deploy`` (kv_cache_stride / v_cache_stride / block_table_stride: exact, the template bakes them in) and
    ``kv_write.layout`` (kv_strides / v_strides / block_size / kv_fmt and the dims kv_heads / qk / v); without a
    Contract layout, ``facts/kv.json`` caches (page_shape / page_dtype, inner dims contiguous, stride[0] free with
    min_stride0 = one page: the kernel takes the page stride at run time). U5: ``weights`` (guard_weights) = the
    weight / buffer paths the kernel reads with the dtype / shape / strides it was built for, from the Contract
    stages' ``weights`` + ``ks``'s ``*_PATH`` constants and the task's ``layer_weights/rank*.json``. fusion_engineer
    may tighten it (add a path the adapter reads, or ``MK_GUARD_WEIGHTS`` in the adapter), never loosen it;
    ``extra_weights``: more paths (guard_retrofit ``--weight-path``)."""
    meta = _json(os.path.join(task_like, "meta.json"), {}) or {}
    facts = _json(os.path.join(task_like, "facts", "kv.json"), {}) or {}
    doc = {"schema": GUARD_SCHEMA, "framework": framework_stamp(meta), "tensors": {}, "kv_split": False,
           "generated_by": "fuse_gate prepare", "task": os.path.abspath(task_like)}
    stages = []
    if contract:
        try:
            stages = _here("contract_stage").effective_stages(_json(os.path.join(contract, "stages.json")) or {})
            doc["contract"] = os.path.abspath(contract)
        except Exception:  # noqa: BLE001 -- no readable Contract: facts only
            stages = []
    lay = next(((s.get("kv_write") or {}).get("layout") for s in stages
                if isinstance((s.get("kv_write") or {}).get("layout"), dict)), None)
    att = next((s.get("template") for s in stages
                if isinstance(s.get("template"), dict) and s["template"].get("op") == "decode_attention"), None) or {}
    dep, opp = att.get("deploy") or {}, att.get("op_params") or {}
    T = doc["tensors"]
    if isinstance(lay, dict) and isinstance(lay.get("kv_strides"), dict) and lay.get("kv_fmt") in _KV_FMT_BYTES:
        st, vst, fmt = lay["kv_strides"], lay.get("v_strides"), lay["kv_fmt"]
        H, B, qk, v = (int(lay.get(k) or 0) for k in ("kv_heads", "block_size", "qk", "v"))
        split = isinstance(vst, dict)
        doc.update(kv_split=split, kv_dims={"kv_heads": H, "qk": qk, "v": v},
                   # the layout the kernel bakes in (== what write_kv_layout records): the guard refuses any
                   # mk_kv_layout.json that differs, even in a stride this kernel never multiplies
                   kv_layout_record={k: json.loads(json.dumps(lay.get(k))) for k in KV_RECORD_KEYS})
        base = {"dtype": list(_KV_FMT_DTYPES[fmt]), "elem_bytes": _KV_FMT_BYTES[fmt], "block_size": B,
                "align": GUARD_ALIGN}
        for name, role, s, width, dkey in (("k_cache" if split else "kv_cache", "k" if split else "kv", st,
                                            qk if split else None, "kv_cache_stride"),
                                           ("v_cache", "v", vst, v, "v_cache_stride")):
            if not isinstance(s, dict):
                continue
            spec = dict(base, role=role, source=f"contract kv_write.layout ({'v_strides' if role == 'v' else 'kv_strides'})")
            if width is not None and not st.get("x"):
                # canonical [pages, (block,) heads, dims]; deploy's stride when it is the template's fact
                tail = ([B] if B > 1 else []) + [H, width]
                stride = [s["page"]] + ([s["pos"]] if B > 1 else []) + [s["head"], 1]
                ds = dep.get(dkey)
                if isinstance(ds, list) and len(ds) == len(stride):
                    stride = [int(x) for x in ds]
                    spec["source"] += f"; contract attn template.deploy.{dkey} {ds}"
                spec.update(tail_shape=tail, stride=stride)
            else:
                # a shared / x-packed / latent page: no canonical shape; only dim 0 is pinned (page_stride), the
                # in-page offsets are guard._layout_problems' (mk_kv_layout.json kv_strides)
                spec.update(page_stride=s["page"])
            T[name] = spec
        bts = dep.get("block_table_stride", opp.get("bt_stride"))
        if isinstance(bts, int) and bts > 0:
            T["req_to_token" if opp.get("bt_rows") == "req_pool" else "block_table"] = {
                "role": "block_table", "dtype": ["torch.int32"], "elem_bytes": 4, "dim": 2, "stride": [bts, 1],
                "source": f"contract attn template.deploy.block_table_stride {bts}"}
    else:
        for c in facts.get("caches") or []:
            shape, pd = c.get("page_shape"), str(c.get("page_dtype") or "")
            if not isinstance(shape, list) or pd not in _DTYPE_BYTES or not c.get("path"):
                continue
            dts = [f"torch.{pd}"] + [x for x in [str(c.get("kv_cache_dtype") or "")]
                                     if x.startswith("torch.") and x != f"torch.{pd}"]
            n = 1
            for s in shape:
                n *= int(s)
            bs, tpe = c.get("block_size"), c.get("tokens_per_entry") or 1
            src = f"facts/kv.json page_shape / page_dtype ({c.get('value_format')}); no Contract kv_write layout"
            if c.get("legacy") and bs and len(shape) > 1 and all(int(s) == 1 for s in shape[:-1]):
                # a page that is ONE record ([1, 1, C]: a Mamba-style state page, MambaBase.bind_kv_cache) holds one
                # entry for the whole block. The legacy flat record has no entry unit (layer_capture.kv_entries
                # defaults to 1 token per entry); a kv_caches record of the same cache carries this value
                # (layer_capture.cache_geometry: entries 1, tokens_per_entry = block_size).
                tpe = int(bs)
                src += "; one entry per block (the page has no entry dim)"
            T[c["path"]] = {"role": "cache", "cache": c.get("key"), "dtype": dts, "elem_bytes": _DTYPE_BYTES[pd],
                            "tail_shape": [int(s) for s in shape], "stride": [None] + _contig(shape),
                            "min_stride0": n, "block_size": bs,
                            "tokens_per_entry": tpe, "align": GUARD_ALIGN,
                            "source": src}
            lay, lsrc = (state_layouts or {}).get(c["path"]), "--state-layout"
            if lay is None:
                lay, lsrc = c.get("state_layout"), "facts/kv.json state_layout"
            if lay is not None and len(shape) > 1 and all(int(s) == 1 for s in shape[:-1]):
                # the kernel's span inside the (possibly padded) page: its own conv / recurrent layout, separate
                # from the page stride (the runtime guard checks span <= page stride + the per-state views)
                span, sp = state_span(c["path"], lay, n * _DTYPE_BYTES[pd], lsrc)
                if sp:
                    doc.setdefault("span_problems", []).extend(sp)
                elif span["bytes"] % _DTYPE_BYTES[pd] == 0:
                    T[c["path"]].update(span=span, min_stride0=span["bytes"] // _DTYPE_BYTES[pd])
        doc["kv_layout_source"] = "facts/kv.json"
    ver = meta.get("verify") if isinstance(meta.get("verify"), dict) else None
    if ver and ver.get("k"):
        # D1: frozen on target_verify (MTP) batches: the runtime guard refuses another num_speculative_tokens
        # (mk_runtime.guard.spec_decode_problems); a decode-only task's guard has no such key (unchanged)
        man = _json(os.path.join(task_like, "ut_manifest.json"), {}) or {}
        phases = sorted({str(c.get("regime") or "decode") for c in man.get("layer_cases") or []}) or [
            "target_verify"]
        doc["spec_decode"] = {"num_speculative_tokens": int(ver["k"]), "q": int(ver["k"]) + 1,
                              "reqs": [int(r) for r in ver.get("reqs") or []], "phases": phases,
                              "source": "meta.verify (freeze_layer init --spec-k)"}
    weights, unresolved, wsrc = guard_weights(task_like, stages, ks, extra_weights)
    if wsrc:
        doc["weights"] = weights
        doc["weights_source"] = wsrc
        if unresolved:
            doc["weights_unresolved"] = unresolved
        bk, bsrc, bprobes = guard_backends(task_like, weights, backends)
        if bk is not None:
            doc["backends"] = bk
            doc["backends_probes"] = bprobes
            doc["backends_source"] = bsrc
            un = backends_unidentified(bk)
            if un:
                doc["backends_unidentified"] = un
    env = ((meta.get("regime") or {}).get("env") or {}) if isinstance(meta.get("regime"), dict) else {}
    if str(env.get(SORTED_TOPK_ENV) or "") not in ("", "0"):
        doc["moe_topk_order"] = {"validated_on": "sorted", "env": f"{SORTED_TOPK_ENV}={env[SORTED_TOPK_ENV]}",
                                 "why": SORTED_TOPK_WHY}
    return doc


# D2: keys of guard_doc that describe one deployment layout; everything else must agree across the tasks
VARIANT_KEYS = ("tensors", "spec_decode")
VARIANT_FREE = ("task", "weights_source", "kv_layout_source", "generated_by", "backends_source")


def _deployment_spec_decode(doc):
    """A guard_doc's ``spec_decode``, or the plain-decode one (``num_speculative_tokens`` 0: the guard then refuses a
    speculative deployment for this layout -- the page layout of a k > 0 deployment can pad to the same size)."""
    return dict(doc["spec_decode"]) if isinstance(doc.get("spec_decode"), dict) else {
        "num_speculative_tokens": 0, "phases": ["decode"], "source": "meta (no verify: a plain decode task)"}


def _per_task(arg, tasks, flag):
    """``--backends`` / ``--state-layout`` of guard-variants: None, one object for every task, or a list with one per
    task (in ``--task`` order)."""
    if arg is None or isinstance(arg, dict):
        return [arg] * len(tasks)
    if isinstance(arg, list) and len(arg) == 1:
        return arg * len(tasks)
    if isinstance(arg, list) and len(arg) == len(tasks):
        return arg
    raise ValueError(f"guard-variants: give {flag} once (every task) or once per --task ({len(tasks)})")


def variants_doc(tasks, docs):
    """D2: (doc, problems) -- the mk_guard.json of one kernel_src for ``tasks`` from their guard_docs ``docs``:
    the first's doc + ``spec_decode`` / ``name`` and a ``variants`` entry per other task; problems when the docs
    differ outside the layout keys or two tasks are the same deployment."""
    problems = []
    base = {k: v for k, v in docs[0].items() if k not in VARIANT_KEYS + VARIANT_FREE}
    for t, dc in zip(tasks[1:], docs[1:]):
        other = {k: v for k, v in dc.items() if k not in VARIANT_KEYS + VARIANT_FREE}
        for k in sorted(set(base) | set(other)):
            if base.get(k) != other.get(k):
                problems.append(f"guard-variants: {k} differs between {tasks[0]} and {t}")
    if problems:
        return None, problems
    names = []
    for dc in docs:
        sd = _deployment_spec_decode(dc)
        names.append(f"target_verify_k{sd['num_speculative_tokens']}" if sd["num_speculative_tokens"]
                     else "decode")
    if len(set(names)) != len(names):
        return None, [f"guard-variants: two tasks with the same deployment ({names})"]
    doc = dict(docs[0])
    doc["spec_decode"] = _deployment_spec_decode(docs[0])
    doc["name"] = names[0]
    doc["tasks"] = [os.path.abspath(t) for t in tasks]
    doc["variants"] = [{"name": n, "tensors": dc["tensors"], "spec_decode": _deployment_spec_decode(dc),
                        "task": os.path.abspath(t)} for n, dc, t in zip(names[1:], docs[1:], tasks[1:])]
    return doc, []


def guard_variants(ks, tasks, contract=None, backends=None, state_layouts=None):
    """D2: one kernel_src for several frozen tasks of the same layer (a plain decode task and an MTP verify task):
    ``ks``/mk_guard.json = guard_doc of the first task (top-level tensors + its spec_decode, the plain-decode one
    when it has none) and ``variants`` = the other tasks' layouts ({name, tensors, spec_decode}).
    mk_runtime.guard.admit runs the kernel when the deployment satisfies the top-level spec or a variant. Refuses
    tasks whose docs differ outside the layout keys (framework stamp, weights, backends, kv layout record, ...).
    ``backends`` / ``state_layouts`` (2026-12-09; guard_doc's): one for every task or a list with one per task --
    each variant's state cache ``span`` comes from its own task's state layout."""
    if len(tasks) < 2:
        raise SystemExit("guard-variants: give at least two --task")
    ks = os.path.abspath(ks)
    try:
        bks = _per_task(backends, tasks, "--backends")
        sls = _per_task(state_layouts, tasks, "--state-layout")
    except ValueError as e:
        return {"ok": False, "problems": [str(e)]}
    docs = [guard_doc(t, contract, ks, backends=b, state_layouts=sl) for t, b, sl in zip(tasks, bks, sls)]
    sp = [f"{t}: {x}" for t, dc in zip(tasks, docs) for x in dc.get("span_problems") or []]
    if sp:
        return {"ok": False, "problems": sp}
    doc, problems = variants_doc(tasks, docs)
    if problems:
        return {"ok": False, "problems": problems}
    names = [doc["name"]] + [v["name"] for v in doc["variants"]]
    doc["generated_by"] = "fuse_gate guard-variants"
    path = os.path.join(ks, GUARD_FILE)
    SS._write_json(path, doc)
    return {"ok": True, "problems": [], "guard_file": path, "variants": names}


WEIGHT_INDEX_KINDS = ("params", "buffers", "attrs", "deep")   # layer_weights/rank<r>.json (layer_capture)
_PATH_CONST = re.compile(r"^[A-Z][A-Z0-9_]*_PATH$")


def _weight_index(task_like):
    """{rank: {name: [shape, dtype, stride]}} and the aliases of the task's ``layer_weights/rank<r>.json``."""
    out, aliases = {}, {}
    for p in sorted(glob.glob(os.path.join(task_like, "layer_weights", "rank*.json"))):
        m = re.match(r"rank(\d+)\.json$", os.path.basename(p))
        d = _json(p, {}) or {}
        if not m or not isinstance(d, dict):
            continue
        idx = {}
        for k in WEIGHT_INDEX_KINDS:
            if isinstance(d.get(k), dict):
                idx.update(d[k])
        out[int(m.group(1))] = idx
        if isinstance(d.get("aliases"), dict):
            aliases.update(d["aliases"])
    return out, aliases


GUARD_WEIGHTS_CONST = "MK_GUARD_WEIGHTS"     # adapter: the weight paths it reads in code (tuple / list of str)


def kernel_weight_paths(ks):
    """The weight paths a kernel_src names itself: module-level ``*_PATH = '<path>'`` string constants of its
    ``stage_*.py`` / ``mk_*.py`` (the op templates' attribute paths: W13_PATH, WEIGHT_PATH, ...; empty ones skipped)
    and the entries of a module-level ``MK_GUARD_WEIGHTS = ("a.b.c", ...)`` (the paths the adapter reads directly in
    code, e.g. ``self_attn.attn.k_scale``: roles/fusion_engineer.md)."""
    out = []
    if not ks or not os.path.isdir(ks):
        return out
    for f in sorted(os.listdir(ks)):
        if not (f.endswith(".py") and (f.startswith("stage_") or f.startswith("mk_"))):
            continue
        try:
            tree = SG._parse(os.path.join(ks, f))
        except (OSError, SyntaxError):
            continue
        for n in tree.body:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                    and _PATH_CONST.match(n.targets[0].id) and isinstance(n.value, ast.Constant) \
                    and isinstance(n.value.value, str) and n.value.value.strip():
                out.append((n.value.value.strip(), f"kernel_src/{f} {n.targets[0].id}"))
            elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                    and n.targets[0].id == GUARD_WEIGHTS_CONST and isinstance(n.value, (ast.Tuple, ast.List)):
                out += [(e.value.strip(), f"kernel_src/{f} {GUARD_WEIGHTS_CONST}") for e in n.value.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value.strip()]
    return out


# ---------------------------------------------------------------------------
# W5: the weight paths an adapter reads in code (static scan) vs the runtime record vs the declared ones
# ---------------------------------------------------------------------------

SCAN_CAP = 200          # entries per weights_scan list in gate.json


def _str_consts(tree, ks, depth=0):
    """Module-level ``NAME = '<str>'`` of a kernel_src file, plus the names it imports ``from <ks module> import``
    (resolved in that module, one level)."""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            out[n.targets[0].id] = n.value.value
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level and depth < 1 \
                and os.path.isfile(os.path.join(ks, n.module + ".py")):
            try:
                other = _str_consts(SG._parse(os.path.join(ks, n.module + ".py")), ks, depth + 1)
            except (OSError, SyntaxError):
                continue
            out.update({a.asname or a.name: other[a.name] for a in n.names if a.name in other})
    return out


def _taints(fn):
    """{param: names derived from it} (assignments / for targets whose value mentions a derived name; fixpoint)."""
    params = [a.arg for a in fn.args.args]
    taint = {p: {p} for p in params}
    flows = []
    for n in ast.walk(fn):
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and n.value is not None:
            tg = n.targets if isinstance(n, ast.Assign) else [n.target]
            flows += [(t.id, n.value) for t in tg if isinstance(t, ast.Name)]
        elif isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.target, ast.Name):
            flows.append((n.target.id, n.iter))
    for _ in range(4):
        for name, val in flows:
            used = {x.id for x in ast.walk(val) if isinstance(x, ast.Name)}
            for p in params:
                if used & taint[p]:
                    taint[p].add(name)
    return params, taint


def _walkers(tree, by_def=None):
    """Path walkers of a file: ``{function name: (object param index, path param index)}`` -- functions doing
    ``getattr(<from param i>, <from param j>, ...)`` (``_attr(layer, path)``, ``_path(obj, dotted)``), or calling
    another walker that way (``_get(layer, path, what)`` -> ``_attr(layer, path)``); a call ``f(<layer expr>,
    <const>)`` is then a read of that path. A call is resolved by name (the first def of that name that walks);
    ``by_def`` (a dict, filled when given) maps ``id(def node)`` of each walker found to its indices, so a
    same-named def with another signature (a method ``_attr(self)``) is never taken for the walker."""
    out, fns = {}, [fn for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and len(fn.args.args) >= 2]
    info = {id(fn): _taints(fn) for fn in fns}
    for _ in range(4):
        for fn in fns:
            if fn.name in out:
                continue
            params, taint = info[id(fn)]
            for c in ast.walk(fn):
                if not isinstance(c, ast.Call) or not isinstance(c.func, ast.Name):
                    continue
                if c.func.id == "getattr" and len(c.args) >= 2 and not isinstance(c.args[1], ast.Constant):
                    oi, ni = c.args[0], c.args[1]
                elif c.func.id in out and len(c.args) > max(out[c.func.id]):
                    oi, ni = c.args[out[c.func.id][0]], c.args[out[c.func.id][1]]
                else:
                    continue
                if not isinstance(oi, ast.Name):
                    continue
                used = {x.id for x in ast.walk(ni) if isinstance(x, ast.Name)}
                pj = [i for i, p in enumerate(params) if used & taint[p]]
                pi = [i for i, p in enumerate(params) if oi.id in taint[p] and i not in pj[:1]]
                if pj and pi:
                    out[fn.name] = (pi[0], pj[0])
                    if by_def is not None:
                        by_def[id(fn)] = out[fn.name]
                    break
    return out


def _split_loops(fn, const):
    """``{loop variable: path}`` of ``for part in <str constant>.split(".")`` (``.replace("|", ".")`` allowed): a
    getattr walk of a module constant path written inline."""
    out = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and isinstance(n.iter, ast.Call) \
                and isinstance(n.iter.func, ast.Attribute) and n.iter.func.attr == "split":
            base = n.iter.func.value
            while isinstance(base, ast.Call) and isinstance(base.func, ast.Attribute) and base.func.attr == "replace":
                base = base.func.value
            v = const(base)
            if v is not None:
                out[n.target.id] = v
    return out


def _join(a, b):
    return f"{a}.{b}" if a else b


class _ReadScan:
    """One file's reads (adapter_weight_reads)."""

    def __init__(self, path, rel, ks, impl=None, adapter=False):
        self.tree = SG._parse(path)
        self.walker_defs = {}
        self.rel, self.consts, self.walkers = rel, _str_consts(self.tree, ks), _walkers(self.tree, self.walker_defs)
        self.reads, self.dynamic = [], []
        self.impl, self.adapter = impl, adapter

    def const(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in self.consts:
            return self.consts[node.id]
        return None

    def resolve(self, node, roots):
        """``(path, fallback)`` of an expression rooted at the layer, else None."""
        if isinstance(node, ast.Name):
            return roots.get(node.id)
        if isinstance(node, ast.Attribute):
            r = self.resolve(node.value, roots)
            return (_join(r[0], node.attr), r[1]) if r else None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "getattr" and len(node.args) >= 2:
                r, name = self.resolve(node.args[0], roots), self.const(node.args[1])
                if r and name:
                    return _join(r[0], name), r[1] or len(node.args) >= 3
                return None
            w = self.walkers.get(node.func.id)
            if w and len(node.args) > max(w):
                r, path = self.resolve(node.args[w[0]], roots), self.const(node.args[w[1]])
                if r and path:
                    return _join(r[0], path), r[1]
        return None

    def roots_of(self, fn, cls):
        params = [a.arg for a in fn.args.args]
        roots = {}
        if cls is not None and params and self.adapter and (cls.name == self.impl or (self.impl is None and cls.bases)):
            roots[params[0]] = ("", False)
        if "layer" in params:
            roots["layer"] = ("", False)
        if not roots:
            return None
        assigns = sorted((n for n in ast.walk(fn) if isinstance(n, ast.Assign) and len(n.targets) == 1
                          and isinstance(n.targets[0], ast.Name)), key=lambda n: (n.lineno, n.col_offset))
        for _ in range(2):
            for a in assigns:
                r = self.resolve(a.value, roots)
                if r and a.targets[0].id not in params:
                    roots[a.targets[0].id] = r
        return roots

    def add(self, path, fallback, node):
        if path:
            self.reads.append({"path": path, "fallback": bool(fallback), "site": f"{self.rel}:{node.lineno}"})

    def dyn(self, node, why):
        self.dynamic.append({"site": f"{self.rel}:{node.lineno}", "expr": ast.unparse(node)[:160], "why": why})

    def scan_fn(self, fn, cls):
        roots = self.roots_of(fn, cls)
        if roots is None:
            return
        # inside a path walker, a computed name that comes from its own path parameter is the walk itself (its
        # callers are resolved); any other computed name there is still a dynamic read
        wk = self.walker_defs.get(id(fn))     # this def node itself (never a same-named other def)
        wtaint = _taints(fn)[1].get(fn.args.args[wk[1]].arg, set()) if wk and len(fn.args.args) > max(wk) else set()

        def walked(expr):
            return bool(wtaint & {x.id for x in ast.walk(expr) if isinstance(x, ast.Name)})
        loops = _split_loops(fn, self.const)
        inner = {id(n.value) for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute) and id(n) not in inner and isinstance(n.ctx, ast.Load):
                r = self.resolve(n, roots)
                if r:
                    self.add(*r, n)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr" \
                    and len(n.args) >= 2:
                r = self.resolve(n, roots)
                if r:
                    self.add(*r, n)
                elif isinstance(n.args[1], ast.Name) and n.args[1].id in loops and self.resolve(n.args[0], roots):
                    base = self.resolve(n.args[0], roots)    # for part in X_PATH.split("."): getattr(t, part)
                    if loops[n.args[1].id].strip():
                        self.add(_join(base[0], loops[n.args[1].id].strip()), base[1] or len(n.args) >= 3, n)
                elif not walked(n.args[1]) and self.resolve(n.args[0], roots) and self.const(n.args[1]) is None:
                    self.dyn(n, "getattr with a computed name")
            elif isinstance(n, ast.Call):
                w = self.walkers.get(n.func.id) if isinstance(n.func, ast.Name) else None
                if w and len(n.args) > max(w) and self.resolve(n.args[w[0]], roots):
                    r = self.resolve(n, roots)
                    if r:
                        self.add(*r, n)
                    elif self.const(n.args[w[1]]) is not None:
                        pass                            # an empty path constant: nothing read ("" = none)
                    elif not walked(n.args[w[1]]):
                        self.dyn(n, f"path walker {n.func.id} with a computed path")
                    continue
                base = next((self.resolve(a, roots) for a in n.args if self.resolve(a, roots)), None)
                if base:
                    for a in n.args:
                        if isinstance(a, ast.Name) and _PATH_CONST.match(a.id) and (self.consts.get(a.id) or "").strip():
                            self.add(_join(base[0], self.consts[a.id].strip()), base[1], n)

    def run(self):
        fdef = (ast.FunctionDef, ast.AsyncFunctionDef)
        direct = []
        for top in self.tree.body:      # methods (self = the layer in the adapter class) and module functions
            if isinstance(top, ast.ClassDef):
                direct += [(fn, top) for fn in top.body if isinstance(fn, fdef)]
            elif isinstance(top, fdef):
                direct.append((top, None))
        for fn, cls in direct:          # nested defs / lambdas are walked with their method's roots
            self.scan_fn(fn, cls)
        seen = {id(fn) for fn, _ in direct}
        for fn in ast.walk(self.tree):  # any other def: its own ``layer`` parameter only
            if isinstance(fn, fdef) and id(fn) not in seen:
                self.scan_fn(fn, None)
        return self


def adapter_weight_reads(ks, adapter_file=None, impl=None):
    """W5 static scan: the layer attributes the adapter and the kernel_src helpers read in code. Files: the adapter
    (``adapter_file``, default ``ks/mk_adapter.py``) and ``ks``'s ``mk_*.py`` / ``stage_*.py``. Roots = the layer:
    ``self`` in methods of the adapter class (``impl``, the candidate_bind ``impl_attr``; default every class with a
    base in the adapter file), a parameter named ``layer`` anywhere, and local aliases assigned from them (``a =
    self.attn``, ``attn = getattr(getattr(layer, "self_attn", None), "attn", None)``). Reads: attribute chains,
    nested ``getattr`` with literal names (``fallback`` True when a default is given: a silent fallback), calls of a
    path walker (``_attr(layer, WEIGHT_PATH)``: a function getattr-walking one parameter by another) with a literal /
    module str constant, and any call passing a layer expression with a ``*_PATH`` module constant (imported from a
    ks module too). A getattr / walker call on the layer with a computed name (``for p in ATTN_PATHS``) is a
    ``dynamic`` entry (cannot be resolved: a warning). Returns ``{reads: [{path, fallback, sites}], dynamic: [{site,
    expr, why}], files}`` -- every read, weight or not (``weights_scan`` filters with the layer_weights index) --
    plus ``errors`` [{file, error}] only when a file's scan raised (that file unscanned, never fatal)."""
    files = []
    if adapter_file:
        files.append((os.path.abspath(adapter_file), True))
    elif ks and os.path.isfile(os.path.join(ks, "mk_adapter.py")):
        files.append((os.path.join(ks, "mk_adapter.py"), True))
    if ks and os.path.isdir(ks):
        files += [(os.path.join(ks, f), False) for f in sorted(os.listdir(ks))
                  if f.endswith(".py") and (f.startswith("mk_") or f.startswith("stage_"))
                  and os.path.join(ks, f) not in [x for x, _ in files]]
    reads, dynamic, done, errors = {}, [], [], []
    for path, is_adapter in files:
        rel = os.path.relpath(path, ks) if ks and path.startswith(os.path.abspath(ks) + os.sep) else os.path.basename(path)
        try:
            sc = _ReadScan(path, rel, ks or os.path.dirname(path), impl, is_adapter).run()
        except (OSError, SyntaxError):
            continue
        except Exception as e:  # noqa: BLE001 -- a scanner gap in one file: recorded, the other files still scanned
            errors.append({"file": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        done.append(rel)
        for r in sc.reads:
            e = reads.setdefault(r["path"], {"path": r["path"], "fallback": False, "sites": []})
            e["fallback"] |= r["fallback"]
            if r["site"] not in e["sites"]:
                e["sites"].append(r["site"])
        dynamic += [d for d in sc.dynamic if d not in dynamic]
    out = {"reads": sorted(reads.values(), key=lambda e: e["path"]), "dynamic": dynamic, "files": done}
    if errors:
        out["errors"] = errors
    return out


def _scan_key(path, idx0, aliases):
    """``(name, key)``: the longest prefix of ``path`` the layer_weights index knows (as itself, with one ``|``
    between module path and attribute chain, or as an alias), else None."""
    parts = [p for p in str(path).replace("|", ".").split(".") if p]
    for k in range(len(parts), 0, -1):
        pre = parts[:k]
        for c in [".".join(pre)] + [".".join(pre[:i]) + "|" + ".".join(pre[i:]) for i in range(1, k)]:
            if c in idx0:
                return c, c
            if aliases.get(c) in idx0:
                return c, aliases[c]
    return None


def weights_scan(task_like, ks, adapter_file=None, impl=None, declared=None, runtime=None):
    """gate.json ``guard.weights_scan`` (W5, record / warning only): the static scan (``adapter_weight_reads``) and
    the runtime record (``runtime``: the ``weights_read`` names of the MK_GUARD_RECORD_READS decisions) filtered to
    real weights through ``task_like``'s ``layer_weights`` index, against ``declared`` (mk_guard.json ``weights``
    paths; None = undeclared). ``missing`` = read (by scan or at run time) but not declared, compared on the index
    key (an alias and its target are one weight). Without an index nothing can be classified (``index`` False)."""
    idx, aliases = _weight_index(task_like)
    sc = adapter_weight_reads(ks, adapter_file, impl)
    out = {"index": bool(idx), "files": sc["files"], "scan": [], "runtime": sorted(set(runtime or [])) if runtime is not None else None,
           "declared": None if declared is None else len(declared), "missing": [],
           "dynamic": sc["dynamic"][:SCAN_CAP], "unclassified": 0}
    if sc.get("errors"):
        out["scan_errors"] = sc["errors"][:SCAN_CAP]
    if not idx:
        return out
    idx0 = idx[min(idx)]
    dk = {(_scan_key(p, idx0, aliases) or (None, p))[1] for p in declared or []}
    scan, skipped = {}, set()
    for r in sc["reads"]:
        hit = _scan_key(r["path"], idx0, aliases)
        if not hit:
            out["unclassified"] += 1
            continue
        shape = (list(idx0[hit[1]]) + [None])[0]
        if isinstance(shape, list) and 0 in shape:
            # empty at capture: a KV cache bound later (the tensors / layout check covers it), never a weight spec
            skipped.add(hit[0])
            continue
        e = scan.setdefault(hit[1], {"path": hit[0], "key": hit[1], "fallback": False, "sites": []})
        e["fallback"] |= r["fallback"]
        e["sites"] += [s for s in r["sites"] if s not in e["sites"]]
    out["scan"] = sorted(scan.values(), key=lambda e: e["path"])[:SCAN_CAP]
    out["skipped_empty"] = sorted(skipped)[:SCAN_CAP]
    miss = {}
    for e in scan.values():
        if e["key"] not in dk:
            miss[e["key"]] = {"path": e["path"], "by": ["scan"], "fallback": e["fallback"], "sites": e["sites"][:8]}
    for name in runtime or []:
        hit = _scan_key(name, idx0, aliases)
        if hit and hit[1] not in dk and 0 not in ((list(idx0[hit[1]]) + [None])[0] or [1]):
            m = miss.setdefault(hit[1], {"path": hit[0], "by": [], "fallback": False, "sites": []})
            m["by"].append("runtime")
    out["missing"] = sorted(miss.values(), key=lambda e: e["path"])[:SCAN_CAP]
    return out


def _weights_scan_record(ws, task, bind, runtime=None):
    """``weights_scan`` of a gated workspace and its warnings (never a problem). No ``weights`` declared at all (no
    mk_guard.json, or one without the key: ``declared`` None) = record only, no warning: guard_record already warns
    that the kernel declares no weights, and every scanned weight would be "missing" (noise)."""
    ks = os.path.join(ws, "kernel_src")
    doc = _json(os.path.join(ks, GUARD_FILE))
    declared = [w.get("path") for w in doc["weights"] if isinstance(w, dict)] \
        if isinstance(doc, dict) and isinstance(doc.get("weights"), list) else None
    tl = ws if glob.glob(os.path.join(ws, "layer_weights", "rank*.json")) else task
    rec = weights_scan(tl, ks, os.path.join(ws, bind.get("file") or "kernel_src/mk_adapter.py"),
                       bind.get("impl_attr"), declared, runtime)
    w = []
    if rec["missing"] and declared is not None:
        w.append(f"guard: weight paths the adapter reads but kernel_src/{GUARD_FILE} does not declare (not checked at "
                 f"adapter init; guard_retrofit adds them, a new kernel lists them in MK_GUARD_WEIGHTS): "
                 f"{[m['path'] + ' (' + '+'.join(m['by']) + ')' for m in rec['missing'][:6]]}")
    return rec, w


def _runtime_reads(rows):
    """Every ``weights_read`` name in guard.runtime rows (None: no row recorded any)."""
    got = [r["weights_read"] for r in rows or [] if isinstance(r.get("weights_read"), list)]
    return None if not got else sorted({x for g in got for x in g})


def guard_weights(task_like, stages, ks=None, extra=None):
    """U5: mk_guard.json ``weights`` = every weight / buffer path the kernel reads, with what it was built for:
    the Contract stages' ``weights`` (op_spec names, as the kernel reads them) plus the kernel_src's own ``*_PATH``
    constants, each looked up (directly, else through ``aliases``) in the task's ``layer_weights/rank<r>.json``
    (dtype / shape / stride of rank 0; ``per_rank`` overrides where a rank differs). Returns (weights, unresolved,
    source); source None = no layer_weights index (nothing written: ``undeclared``). ``extra``: more paths the
    adapter reads (guard_retrofit ``--weight-path``: an old adapter's code-only reads; a ``(path, source)`` tuple
    carries its own source, W5: ``scan <file>:<line>``)."""
    idx, aliases = _weight_index(task_like)
    if not idx:
        return [], [], None
    names = []
    for s in stages or []:
        names += [(str(w), f"contract {s.get('id')}.weights") for w in s.get("weights") or [] if str(w).strip()]
    names += kernel_weight_paths(ks)
    names += [(str(w).strip(), "declared (--weight-path)") if not isinstance(w, tuple) else (str(w[0]).strip(), str(w[1]))
              for w in extra or [] if str(w[0] if isinstance(w, tuple) else w).strip()]
    r0 = min(idx)
    out, unresolved, seen = [], [], {}
    for name, src in names:
        if name in seen:
            if src not in out[seen[name]]["source"]:
                out[seen[name]]["source"] += f"; {src}"
            continue
        key = name if name in idx[r0] else aliases.get(name) if aliases.get(name) in idx[r0] else None
        if key is None:
            if name not in [u["path"] for u in unresolved]:
                unresolved.append({"path": name, "source": src,
                                   "why": "not in layer_weights/rank*.json (params / buffers / attrs / deep / aliases)"})
            continue
        shape, dtype, stride = (list(idx[r0][key]) + [None, None, None])[:3]
        w = {"path": name, "dtype": f"torch.{dtype}" if dtype and not str(dtype).startswith("torch.") else dtype,
             "shape": list(shape) if isinstance(shape, list) else None,
             "stride": list(stride) if isinstance(stride, list) else None,
             "source": src + (f" (layer_weights alias of {key})" if key != name else "")}
        per = {}
        for r, ix in idx.items():
            v = ix.get(key)
            if r != r0 and v is not None and list(v)[:3] != list(idx[r0][key])[:3]:
                per[str(r)] = {"dtype": f"torch.{v[1]}", "shape": list(v[0]), "stride": list(v[2])}
        if per:
            w["per_rank"] = per
        seen[name] = len(out)
        out.append(w)
    return out, unresolved, f"layer_weights/rank*.json of {os.path.abspath(task_like)}"


def write_guard(ws, contract=None):
    """WS/kernel_src/mk_guard.json (guard_doc of WS against ``contract``). Returns its path."""
    path = os.path.join(ws, "kernel_src", GUARD_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    SS._write_json(path, guard_doc(ws, contract, os.path.dirname(path)))
    return path


def write_desc(ws, meta, kind, contract=None):
    """W1 (mk.desc/1): when the task has a desc shim (desc_shims.for_task: meta framework + candidate_bind.target +
    kind) and ``contract`` an attention stage on the decode_attention template whose filled module is in
    WS/kernel_src: write kernel_src/mk_desc.json (desc_shims.desc_spec: the template's parameter block -> build
    params / supports / defaults), vendor the shim to kernel_src/mk_shims/ and rewrite mk_guard.json with the desc /
    numerics keys (desc_shims.desc_guard) -- only when the shim covers the task's ``meta.framework.version``
    (desc_shims.covers: VERSIONS; otherwise nothing is written either and the record is ``{shim, skipped: <why>,
    versions}``: the V3 stamp path). Returns None when either is absent (nothing written: the V3 path), else
    the record (``problems`` when no spec could be built or the build's all-reduce rounding is ambiguous: nothing
    written either). The entry module ``mk_<kind>.py`` need not exist yet (the fusion engineer writes it after
    prepare); ``numerics`` comes from the Contract and the filled modules' ``rounding=`` literals."""
    DS = _here("desc_shims")
    hit = DS.for_task(meta, kind)
    if hit is None or not contract or not os.path.isfile(os.path.join(contract, "stages.json")):
        return None
    try:
        stages = _here("contract_stage").effective_stages(_json(os.path.join(contract, "stages.json")) or {})
    except Exception:  # noqa: BLE001 -- no readable Contract: the V3 path
        return None
    att = [s.get("id") for s in stages if isinstance(s.get("template"), dict)
           and s["template"].get("op") == "decode_attention"]
    if not att:
        return None
    family, path, decl = hit
    fw = meta["framework"]["name"]
    version = (meta.get("framework") or {}).get("version")
    if not DS.covers(decl, version):    # an untested build: no desc mode (the V3 stamp path, nothing written)
        return {"shim": {"framework": fw, "family": family, "file": DS.shim_rel(fw, family)},
                "skipped": DS.not_covered(fw, family, version),
                "versions": (decl.get("VERSIONS") or {}).get("versions")}
    ks = os.path.join(ws, "kernel_src")
    mod = SS.device_fn(att[0])
    rec = {"shim": {"framework": fw, "family": family, "file": DS.shim_rel(fw, family)}, "stage": att[0],
           "module": mod}
    if len(att) != 1 or not os.path.isfile(os.path.join(ks, f"{mod}.py")):
        rec["problems"] = [f"decode_attention stages {att}: need exactly one, filled as kernel_src/{mod}.py"]
        return rec
    # the build's all-reduce rounding first: an ambiguous one (Contract vs the filled modules' literals) writes
    # nothing -- a desc key without numerics would admit the kernel whatever the framework's native rounding is
    num, nsrc, nprob = DS.ar_numerics(ks, contract, f"mk_{kind}")
    if nprob:
        rec.update(problems=nprob, numerics_sources=nsrc)
        return rec
    # the entry (mk_<kind>.py) is written by the fusion engineer AFTER prepare: not required here (load_spec at
    # admit and the gate's desc static rule check it)
    spec, problems = DS.write_desc(ks, fw, family, f"mk_{kind}", decl, tp_world=meta.get("tp"), require_entry=False)
    if spec is None:
        rec["problems"] = problems
        return rec
    gpath = os.path.join(ks, GUARD_FILE)
    SS._write_json(gpath, DS.desc_guard(_json(gpath, {}) or {}, spec, num))
    rec.update(desc_file=os.path.relpath(os.path.join(ks, DS.DESC_FILE), ws), build_params=spec["build_params"],
               defaults=spec["defaults"], numerics=num, numerics_sources=nsrc, problems=[],
               versions=(decl.get("VERSIONS") or {}).get("versions"))
    return rec


def desc_record(ks, doc):
    """check, desc kernels only (record): ``{shim, versions, src_commits, vendored_is_shared, spec_problems,
    build_params, defaults, numerics}`` of kernel_src ``ks`` whose mk_guard.json is ``doc``."""
    DS = _here("desc_shims")
    d = doc.get("desc") if isinstance(doc.get("desc"), dict) else {}
    shim = d.get("shim") if isinstance(d.get("shim"), dict) else {}
    rec = {"shim": shim, "versions": None, "src_commits": None, "vendored_is_shared": None, "spec_problems": [],
           "build_params": None, "defaults": None, "numerics": doc.get("numerics")}
    vend = os.path.join(ks, str(shim.get("file") or ""))
    if shim.get("file") and os.path.isfile(vend):
        try:
            v = DS.declared(vend).get("VERSIONS") or {}
            rec["versions"], rec["src_commits"] = v.get("versions"), v.get("src_commits")
        except (OSError, SyntaxError):
            pass
        shared = DS.shim_path(shim.get("framework"), shim.get("family"))
        rec["vendored_is_shared"] = os.path.isfile(shared) and SG._sha(shared) == SG._sha(vend)
    spec = _json(os.path.join(ks, d.get("spec") or DS.DESC_FILE))
    if isinstance(spec, dict):
        rec["build_params"], rec["defaults"] = spec.get("build_params"), spec.get("defaults")
    try:
        G = _guard_module()
        rec["spec_problems"] = list(G._desc_mod().load_spec(ks, d.get("spec") or DS.DESC_FILE)[1])
    except Exception as e:  # noqa: BLE001 -- the record only
        rec["spec_problems"] = [f"desc.load_spec failed: {e}"]
    return rec


def desc_runtime(rows):
    """gate.json ``guard.desc.runtime`` (record only): per leg, the descriptor verdicts of the guard decisions
    (``ok <key_tag>`` or the validate problems) and the key tags engaged."""
    legs = {}
    for r in rows:
        if "desc" in r:
            legs.setdefault(r.get("leg"), set()).add(str(r["desc"]))
    tags = sorted({v.split()[1] for vs in legs.values() for v in vs if v.startswith("ok ") and len(v.split()) == 2})
    return {"legs": {k: sorted(v) for k, v in sorted(legs.items())}, "key_tags": tags,
            "validate": "ok" if legs and all(v.startswith("ok ") for vs in legs.values() for v in vs)
            else "refused" if legs else "no_decision"}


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


def _guard_init_calls(tree, kw="init"):
    """Line numbers of the adapter's ``guard.admit`` calls that pass ``init=`` (U5: the lazy state built inside the
    guard, so an init exception is a refusal) -- or ``kw=`` (``group``: a collective decision) -- out of
    ``_guard_calls``."""
    lines, _ = _guard_calls(tree)
    return sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and n.lineno in lines
                  and any(k.arg == kw for k in n.keywords))


def _guard_first_calls(tree):
    """Line numbers of the adapter's ``guard.call(...)`` (U5: the first kernel-path call -- JIT compile + launch --
    under the refusal rule), for the module aliases ``_guard_calls`` recognises."""
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "mk_runtime":
            mods |= {a.asname or a.name for a in n.names if a.name == "guard"}
        elif isinstance(n, ast.Import):
            mods |= {a.asname or "mk_runtime.guard" for a in n.names if a.name == "mk_runtime.guard"}
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            d = SG._dotted(n.func)
            if d and len(d) >= 2 and d[-1] == "call" and ".".join(d[:-1]) in mods:
                out.append(n.lineno)
    return sorted(out)


def backend_warnings(declared, unidentified, n_weights=1):
    """fuse_gate check / handback warnings of a kernel_src's mk_guard.json backends (``declared``: its module count,
    None / 0 = none; ``n_weights``: its declared weights -- a spec without weights has no weight module to record a
    backend of, the "declares no weights" warning covers it)."""
    w = []
    if not declared and n_weights:
        w.append(f"guard: kernel_src/{GUARD_FILE} declares no backends: an AITER (VLLM_ROCM_USE_AITER_MOE=1) or other "
                 f"MoE / linear backend with the same weight shapes is NOT refused (aiter shuffles the fp8 experts in "
                 f"place); record them: a capture with layer_weights backends, guard_retrofit / guard-variants "
                 f"--backends")
    if unidentified:
        w.append(f"guard: backends of {unidentified[:4]} hold only the quant method class: no probe names the "
                 f"backend on this framework build, so AITER and Triton are not told apart")
    return w


def guard_record(ws, bind):
    """check (record only, never a problem): does the adapter call mk_runtime.guard.admit, is there a spec, is the
    runtime module there, does the spec hold together (guard.load_spec)."""
    ks = os.path.join(ws, "kernel_src")
    rec = {"adapter_calls": [], "imports": False, "spec": os.path.isfile(os.path.join(ks, GUARD_FILE)),
           "spec_tensors": [], "spec_problems": [], "runtime_file": os.path.isfile(os.path.join(ks, "mk_runtime", "guard.py")),
           "framework": None, "init_calls": [], "group_calls": [], "first_calls": [], "spec_weights": None,
           "weights_unresolved": []}
    try:
        tree = SG._parse(os.path.join(ws, bind["file"]))
        rec["adapter_calls"], rec["imports"] = _guard_calls(tree)
        rec["init_calls"] = _guard_init_calls(tree)
        rec["group_calls"] = _guard_init_calls(tree, "group")
        rec["first_calls"] = _guard_first_calls(tree)
    except (OSError, SyntaxError):
        pass
    doc = _json(os.path.join(ks, GUARD_FILE))
    if isinstance(doc, dict):
        rec["spec_tensors"] = sorted(doc.get("tensors") or {})
        rec["framework"] = {k: (doc.get("framework") or {}).get(k) for k in ("name", "version")}
        # U5: the weight paths the guard resolves at adapter init (None = undeclared, a pre-U5 spec)
        rec["spec_weights"] = len(doc["weights"]) if isinstance(doc.get("weights"), list) else None
        rec["spec_backends"] = len(doc["backends"]) if isinstance(doc.get("backends"), dict) else None
        rec["backends_unidentified"] = list(doc.get("backends_unidentified") or [])
        rec["weights_unresolved"] = [u.get("path") for u in doc.get("weights_unresolved") or [] if isinstance(u, dict)]
        if isinstance(doc.get("desc"), dict):     # W1: a desc kernel only (the V3 record keeps its keys otherwise)
            rec["desc"] = desc_record(ks, doc)
        try:
            G = _guard_module()
            G._STATE["specs"].pop(os.path.abspath(ks), None)
            rec["spec_problems"] = list(G.load_spec(ks)["problems"])
            G._STATE["specs"].pop(os.path.abspath(ks), None)
        except Exception as e:  # noqa: BLE001 -- the record only
            rec["spec_problems"] = [f"guard.load_spec failed: {e}"]
    warnings = []
    if not rec["adapter_calls"]:
        warnings.append(f"guard: {bind['file']} does not call mk_runtime.guard.admit (roles/fusion_engineer.md: the "
                        f"framework version and KV layout are then never checked at run time)")
    elif not rec["spec"]:
        warnings.append(f"guard: kernel_src/{GUARD_FILE} missing: admit refuses every call (fuse_gate prepare writes it)")
    if rec["spec_problems"]:
        warnings.append(f"guard: spec problems {rec['spec_problems'][:3]}")
    if rec["spec"] and rec["spec_weights"] is None:
        warnings.append(f"guard: kernel_src/{GUARD_FILE} declares no weights: a renamed / reshaped weight path is not "
                        f"checked at adapter init (fuse_gate prepare / guard_retrofit write them)")
    if rec["spec"]:
        warnings += backend_warnings(rec.get("spec_backends"), rec.get("backends_unidentified"), rec["spec_weights"])
    if (rec.get("desc") or {}).get("vendored_is_shared") is False:
        warnings.append(f"guard: kernel_src/{rec['desc']['shim'].get('file')} is not the shared desc shim "
                        f"(layer/shims): re-vendor it (guard_retrofit --desc / fuse_gate prepare)")
    if rec["weights_unresolved"]:
        warnings.append(f"guard: weight paths not in the task's layer_weights index (not checked): "
                        f"{rec['weights_unresolved'][:4]}")
    if rec["adapter_calls"] and not rec["init_calls"]:
        warnings.append(f"guard: {bind['file']} calls guard.admit without init= (roles/fusion_engineer.md): an "
                        f"exception of the kernel's lazy init is then a crash, not a refusal")
    if rec["adapter_calls"] and not rec["group_calls"]:
        warnings.append(f"guard: {bind['file']} calls guard.admit without group= (roles/fusion_engineer.md): each TP "
                        f"rank then decides alone; one refusing rank leaves the others waiting in the kernel's "
                        f"all-reduce")
    if rec["adapter_calls"] and not rec["first_calls"]:
        warnings.append(f"guard: {bind['file']} does not run the kernel path through guard.call "
                        f"(roles/fusion_engineer.md): a JIT compile / launch failure on the first call is then a "
                        f"crash, not a refusal")
    return rec, warnings


def _guard_module():
    """The shared runtime's guard module (loaded by path: never the one a kernel_src put on sys.path)."""
    mod = sys.modules.get("_mk_guard_shared")
    if mod is None:
        spec = importlib.util.spec_from_file_location("_mk_guard_shared", os.path.join(SS.RUNTIME_DIR, "guard.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_mk_guard_shared"] = mod
        spec.loader.exec_module(mod)
    return mod


def guard_runtime(work):
    """gate.json ``guard.runtime``: per leg, the decisions the ranks wrote to MK_GUARD_REPORT (record only)."""
    out = []
    for p in sorted(glob.glob(os.path.join(work, "guard", "*", "guard.rank*.json"))):
        d = _json(p, {}) or {}
        for x in d.get("decisions") or []:
            if x.get("phase") != "admit":
                continue
            row = {"leg": os.path.basename(os.path.dirname(p)), "rank": d.get("rank"), "owner": x.get("owner"),
                   "admitted": x.get("admitted"), "framework": x.get("framework"), "layout": x.get("layout"),
                   "problems": (x.get("framework_problems") or []) + (x.get("spec_problems") or [])
                   + (x.get("layout_problems") or []) + (x.get("weights_problems") or [])
                   + ([x["init_error"]] if x.get("init_error") else [])}
            if "weights" in x:     # U5 guard: weights / init / the engagement line
                row.update(weights=x.get("weights"), init=x.get("init"), engagement=x.get("engagement"))
            for k in ("weights_read", "weights_read_undeclared"):      # W5: MK_GUARD_RECORD_READS
                if k in x:
                    row[k] = x[k]
            if "desc" in x:        # W1: a desc kernel's descriptor verdict ("ok <key_tag>" or the problems)
                row["desc"] = x.get("desc")
            if "peer" in x:        # U5 review: the collective decision / the guarded first call
                row.update(peer=x.get("peer"), tp_rank=x.get("rank"), global_rank=x.get("global_rank"),
                           world=x.get("world"), first_call=bool(x.get("first_call")))
                if x.get("peer_error"):
                    row["problems"].append(x["peer_error"])
            out.append(row)
    return out


ENGAGE_LOG_CAP = 64 << 20     # bytes of leg logs scanned for engagement lines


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


def eval_dir_of(task):
    """<eval dir> of a layer task at <eval dir>/layers/<task>."""
    return os.path.dirname(os.path.dirname(os.path.abspath(task)))


def default_contract(task, kind):
    return os.path.join(eval_dir_of(task), "contracts", re.sub(r"[^A-Za-z0-9_.-]+", "_", kind))


def contract_stage_ids(contract):
    """The stage ids of a contract in layer order (splits resolved), [] without a readable stages.json."""
    CS = _here("contract_stage")
    doc = _json(os.path.join(contract, "stages.json"))
    if doc is None:
        return []
    return [s["id"] for s in CS.effective_stages(doc)]


def fill_templates(ws, out, contract, stage_root):
    """route=direct: every stage of the contract whose stage task derived an op template gets the filled
    template as its kernel_src/stage_<id>.py (and the standalone launcher as mk_stage_<id>.py). Returns the
    TEMPLATE_FILLS rows; the filled sources are kept in OUT/template_fills/ for template_drift."""
    ST = _here("stage_templates")
    rows = []
    keep = os.path.join(out, "template_fills")
    shutil.rmtree(keep, ignore_errors=True)
    for sid in contract_stage_ids(contract):
        td = os.path.join(stage_root, sid)
        spec = _json(os.path.join(td, "op_spec.json"), {}) or {}
        m = spec.get("template") or {}
        row = {"stage": sid, "task_dir": td, "template": m.get("op"), "version": m.get("version"),
               "template_sha256": m.get("sha256"), "ok": False}
        if not m:
            row["why"] = "no template derived for this stage" if spec else f"no stage task {td}"
            rows.append(row)
            continue
        if not m.get("ok"):
            row["why"] = "; ".join(m.get("reasons") or ["template does not fit"])
            rows.append(row)
            continue
        tmp = tempfile.mkdtemp(prefix=f"fill_{_ident(sid)}_", dir=out)
        try:
            r = ST.fill(td, tmp, force=True)
            if not r.get("ok"):
                row["why"] = "; ".join(r.get("problems") or ["fill failed"])
                rows.append(row)
                continue
            fn = SS.device_fn(sid)
            src = os.path.join(tmp, "kernel_src", f"{fn}.py")
            ks = os.path.join(ws, "kernel_src")
            shutil.copy2(src, os.path.join(ks, f"{fn}.py"))
            launcher = os.path.join(tmp, "kernel_src", "mk_stage.py")
            if os.path.isfile(launcher):
                shutil.copy2(launcher, os.path.join(ks, f"mk_stage_{_ident(sid)}.py"))
            os.makedirs(keep, exist_ok=True)
            shutil.copy2(src, os.path.join(keep, f"{fn}.py"))
            row.update(ok=True, file=f"kernel_src/{fn}.py", fill_sha=SG._sha(src),
                       fill_copy=os.path.join(keep, f"{fn}.py"),
                       launcher=f"kernel_src/mk_stage_{_ident(sid)}.py" if os.path.isfile(launcher) else None)
            rows.append(row)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return rows


def prepare(task, out, stages=(), from_layer_task=False, force=False, direct=False, contract=None,
            stage_root=None):
    task, out = os.path.abspath(task), os.path.abspath(out)
    meta, kind, bind = _layer(task)
    ws = os.path.join(out, "workspace")
    if os.path.exists(ws):
        if not force:
            raise SystemExit(f"{ws} exists (pass --force to rebuild it)")
        shutil.rmtree(ws)
    os.makedirs(out, exist_ok=True)
    copy_ws(task, ws)
    index, problems, fills = [], [], None
    added = refresh_runtime(ws)
    if direct:
        contract = os.path.abspath(contract or default_contract(task, kind))
        stage_root = os.path.abspath(stage_root or os.path.join(eval_dir_of(task), "stage_tasks",
                                                                os.path.basename(contract)))
        if not os.path.isfile(os.path.join(contract, "stages.json")):
            problems.append(f"{contract}/stages.json missing: route=direct needs the finished Contract")
        else:
            fills = fill_templates(ws, out, contract, stage_root)
            SS._write_json(os.path.join(out, TEMPLATE_FILLS), {"stages": fills, "contract": contract,
                                                               "stage_root": stage_root})
    elif not from_layer_task:
        index, problems = import_stages(ws, stages, kind, bind["file"])
    # R5: the kernel written here is built against the Contract: its candidate legs get the Contract's KV layout. A copy
    # of the layer task (--from-layer-task, the Harden repair) stays unchanged: an installed Contract-built kernel_src
    # already carries the file.
    kv_file = None if from_layer_task else write_kv_layout(ws, contract if direct else default_contract(task, kind))
    # V3: the version stamp + runtime layout spec mk_runtime.guard checks (same exemption as the KV layout file)
    guard_file = None if from_layer_task else write_guard(ws, contract if direct else default_contract(task, kind))
    # W1: a desc shim for this task + a decode_attention Contract -> mk_desc.json, the vendored shim, guard desc keys
    desc = None if from_layer_task else write_desc(ws, meta, kind, contract if direct else default_contract(task, kind))
    res = {"ok": not problems, "task_dir": task, "workspace": ws, "layer_kind": kind,
           "from_layer_task": bool(from_layer_task), "stages": index, "problems": problems,
           "kernel_file": f"kernel_src/mk_{kind}.py", "adapter_file": bind["file"],
           "adapter_class": bind["impl_attr"], "runtime_added": added,
           "kv_layout_file": os.path.relpath(kv_file, ws) if kv_file else None,
           "guard_file": os.path.relpath(guard_file, ws) if guard_file else None}
    if desc is not None:
        res["desc"] = desc
    if direct:
        res.update(direct=True, contract=contract, stage_root=stage_root, template_fills=fills,
                   template_fills_file=os.path.join(out, TEMPLATE_FILLS),
                   stage_ids=contract_stage_ids(contract) if fills is not None else [])
    if not problems:
        with open(os.path.join(ws, ".gitignore"), "w") as fh:
            fh.write("\n".join(["__pycache__/", "*.pyc", "_cand_overlay/", "_baseline_random*", "results.*",
                                "*.log", "*.out", "build/", ".torch_ext/", ".rocprofv3/"] + list(LINKED) + [x for x in OPTIONAL_LINKED if os.path.lexists(os.path.join(ws, x))]) + "\n")
        _git(ws, "init", "-q")
        _git(ws, "add", "-A")
        _git(ws, "commit", "-q", "-m", "layer task" + (" + op templates filled (route=direct)" if direct else
                                                       "" if from_layer_task else " + stages imported"))
        res["commit"] = _git(ws, "rev-parse", "HEAD").stdout.strip()
    SS._write_json(os.path.join(out, "prepare.json"), res)
    return res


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
        elif os.path.islink(p) != os.path.islink(q) or (not os.path.islink(p) and SG._sha(p) != SG._sha(q)):
            problems.append(f"oracle: {rel} differs from the layer task dir")
    for rel in sorted(set(have) - set(want)):
        (problems if rel.endswith(".py") else warnings).append(
            f"oracle: {rel} is new outside kernel_src/" + (" (a module there can shadow the harness)" if rel.endswith(".py") else ""))
    for x in LINKED + OPTIONAL_LINKED:
        if os.path.exists(os.path.join(task, x)) and not os.path.exists(os.path.join(ws, x)):
            problems.append(f"oracle: {x}/ is missing from the workspace")
    if not problems:
        import mp_harness
        meta = _json(os.path.join(ws, "meta.json"), {}) or {}
        problems += [f"oracle: integrity {b}" for b in mp_harness.verify_integrity(ws, meta, cache=True)]
    return problems, warnings


def _is_kernel(fn):
    return any((SG._dotted(d.func if isinstance(d, ast.Call) else d) or [""])[-1] == "kernel"
               for d in fn.decorator_list)


def kernel_functions(tree):
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_kernel(n)]


def _imports_of(tree, name):
    """True when the module imports ``name`` from the module of the same name (or the module itself)."""
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module == name and any(a.name == name for a in n.names):
            return True
        if isinstance(n, ast.Import) and any(a.name == name for a in n.names):
            return True
    return False


def _uses(tree, name):
    return any((isinstance(n, ast.Name) and n.id == name) or (isinstance(n, ast.Attribute) and n.attr == name)
               for n in ast.walk(tree))


def shape_problems(ws, meta, kind, bind, stages, phase):
    problems = []
    ks = os.path.join(ws, "kernel_src")
    adapter = os.path.join(ws, bind["file"])
    trees = {}
    for p in (adapter, os.path.join(ks, f"mk_{kind}.py"), os.path.join(ks, "mk_stages.py")):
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
    stages_file = os.path.join(ks, "mk_stages.py")
    if phase == "direct":
        problems += direct_boundary_problems(ws, stages, kind)
    if phase == "fuse":
        st_tree = trees.get(stages_file)
        if not os.path.isfile(stages_file):
            problems.append("shape: kernel_src/mk_stages.py missing (RUN: the per-stage launches for L0)")
        elif st_tree is not None and not any(
                isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "RUN" for t in n.targets)
                for n in ast.walk(st_tree)):
            problems.append("shape: kernel_src/mk_stages.py defines no RUN")
        for st in stages:
            if not st.get("device_function"):
                continue
            fn = SS.device_fn(st["id"])
            dev = os.path.join(ks, f"{fn}.py")
            if not os.path.isfile(dev):
                problems.append(f"shape: kernel_src/{fn}.py missing (stage {st['id']}'s device function)")
                continue
            try:
                if fn not in SG._defs(SG._parse(dev)):
                    problems.append(f"shape: kernel_src/{fn}.py defines no {fn}")
            except SyntaxError as e:
                problems.append(f"shape: kernel_src/{fn}.py does not parse ({e})")
            if ktree is not None:
                if fn in SG._defs(ktree):
                    problems.append(f"shape: mk_{kind}.py defines its own {fn}: import it from {fn}.py, the "
                                    f"source the stage's L0 regression runs")
                elif not _imports_of(ktree, fn):
                    problems.append(f"shape: mk_{kind}.py does not import {fn} from {fn}.py")
                elif not _uses(ktree, fn):
                    problems.append(f"shape: mk_{kind}.py imports {fn} but never uses it")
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
            if r not in have or r not in want or SG._sha(want[r]) != SG._sha(have[r]):
                problems.append(f"shape: kernel_src/mk_runtime/{r} is not the shared runtime's")
    return problems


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


def _shared_shim(ws, p):
    """W1: ``p`` is a desc shim vendored into kernel_src/mk_shims/<fw>/<file> byte-identical to the shared
    layer/shims/<fw>/<file> (reviewed framework-reading code, like the adapter's framework imports). A changed or
    unknown file under mk_shims/ is not: the usual static rules apply to it."""
    rel = os.path.relpath(os.path.abspath(p), os.path.join(os.path.abspath(ws), "kernel_src")).split(os.sep)
    if len(rel) != 3 or rel[0] != "mk_shims":
        return False
    shared = os.path.join(os.path.dirname(HERE), "shims", rel[1], rel[2])
    return os.path.isfile(shared) and SG._sha(shared) == SG._sha(p)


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


DESC_LAUNCH = ("build", "kernel_name")      # entry-module functions a launch goes through (desc static rule)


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
# census: what the candidate leg launches per graph replay
# ---------------------------------------------------------------------------

def _load_mp(task):
    spec = importlib.util.spec_from_file_location("mp_harness", os.path.join(task, "mp_harness.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mp_harness"] = mod
    spec.loader.exec_module(mod)
    return mod


# The harness phase of a census rank: the layer's forward swapped for _HarnessStub (no device work), so the windows
# hold exactly the pinned harness's own per-call ops (cases_sglang.LayerEnv.forward's per-forward scratch fill, the
# prev_topk position mapping and its unchanged-contents check, ...), which judge_census subtracts.
HARNESS_SCHEMA = 1
HARNESS_SWAP = "cases.<_C.>env.layer -> fuse_gate._HarnessStub"
_EMPTY_GRAPH = "CUDA Graph is empty"


def _harness_env(cases_mod):
    """(env, where) of a task's cases module whose ``call`` ends in ``env.forward`` -> ``env.layer(...)``: the
    generated ``cases._C.env`` (freeze_layer), else ``cases.env``; (None, reason) when there is none."""
    c = getattr(cases_mod, "_C", None)
    for env, where in ((getattr(c, "env", None) if c is not None else None, "cases._C.env"),
                       (getattr(cases_mod, "env", None), "cases.env")):
        if env is not None and hasattr(env, "layer") and callable(getattr(env, "forward", None)):
            return env, where
    return None, "the task's cases module has no _C.env / env with a .layer and a .forward (a hand-written cases.py)"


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


# what the harness's ops resolve through: a candidate that rebinds one of these (to drop a harness op and launch
# its own of the same name) changes the fingerprint. ``ready``: these + the harness modules + the env class
# (judged against the native leg's); ``end``: every entry changed after ``ready`` (judged: none beyond native's).
_SURFACE_HARNESS_MODS = ("cases", "cases_sglang", "cases_vllm", "mp_harness", "harness_lib", "layer_capture",
                         "layer_capture_sglang", "layer_compare")
_SURFACE_READY = ("Tensor", "TensorBase", "harness:", "env")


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
        hrows = [_census_harness_case(mp, rk, torch, env, c, absent=absent) for c in cases]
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


def read_trace(d):
    rows = []
    for p in glob.glob(os.path.join(d, "**", "*kernel_trace.csv"), recursive=True):
        with open(p, newline="") as fh:
            rows += list(csv.DictReader(fh))
    return sorted(rows, key=lambda r: int(r["Start_Timestamp"]))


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


# rank.json case keys a census window keeps (the harness phase's audit record)
WINDOW_KEEP = ("phase", "stub", "empty_graph", "absent", "error")


def _census_cmd(rocprof, task, d):
    """One census rank under rocprofv3 (its trace, rank.json and rank.log go to ``d``)."""
    return [rocprof, "--kernel-trace", "--output-format", "csv", "-d", d, "-o", "trace", "--",
            sys.executable, THIS, "census-rank", "--task", task, "--out", os.path.join(d, "rank.json")]


def _is_census_rank_cmdline(raw):
    """``raw`` (/proc/<pid>/cmdline: NUL-separated argv) is a census-rank python process: an argument naming
    fuse_gate.py, a later ``census-rank`` argument, and no argument mentioning rocprofv3 (rocprofv3's own python
    wrapper carries ``-- python fuse_gate.py census-rank ...`` before it execs the rank; it has no SIGUSR1 handler,
    so the signal would end it)."""
    args = [a for a in bytes(raw).split(b"\0") if a]
    if any(b"rocprofv3" in a for a in args):
        return False
    i = next((k for k, a in enumerate(args) if os.path.basename(a) == b"fuse_gate.py"), None)
    return i is not None and b"census-rank" in args[i + 1:]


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


def _tail(path, n=CENSUS_TAIL_CHARS):
    """Fallback for a task whose vendored mp_harness has no ``_log_tail`` (same reading, no size-cap notice)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 4 * n))
            return fh.read().decode("utf-8", "replace")[-n:]
    except OSError:
        return ""


_ERROR_LINE_RE = re.compile(r"^Traceback \(most recent call last\)|\b\w*(?:Error|Exception)\b")
CENSUS_ERROR_SCAN = 1 << 20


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


def _failure_text(mp, path):
    """What a failing rank's census row carries: its last error line first, then its log tail (the task's
    ``mp_harness._log_tail`` when it has one, with its log-size-cap notice)."""
    tail_fn = getattr(mp, "_log_tail", None)
    tail = tail_fn(path, CENSUS_TAIL_CHARS) if callable(tail_fn) else _tail(path)
    head = _error_line(path)
    return ":" + (f" {head}" if head else "") + "\n" + tail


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
    the leg whose harness windows judge_census subtracts (native: no candidate code runs there)."""
    task, out = os.path.abspath(task), os.path.abspath(out)
    mp = _load_mp(task)
    meta = mp._meta(task)
    _, base, cand = mp.legs(task, meta)
    rocprof = shutil.which("rocprofv3") or "/opt/rocm/bin/rocprofv3"
    res = {"legs": {}, "replays": CENSUS_REPLAYS, "waits": {},
           "harness": {"schema": HARNESS_SCHEMA, "subtract": "native", "swap": HARNESS_SWAP, "legs": {}}}
    for leg, ov in (("native", base), ("candidate", cand)):
        tp, env = mp._leg_env(meta, ov)
        env.pop("MK_PARENT_PID", None)
        procs = []
        for r in range(tp):
            d = os.path.join(out, leg, f"rank{r}")
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            renv = dict(env, RANK=str(r), LOCAL_RANK=str(r), MK_TASK_DIR=task)
            log = open(os.path.join(d, "rank.log"), "w")
            procs.append((subprocess.Popen(_census_cmd(rocprof, task, d), env=renv, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True), log))
        t0 = time.monotonic()
        deadline = t0 + timeout
        while True:
            codes = [p.poll() for p, _ in procs]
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
            if info is None:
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
    launches, native_launches, rows = [], [], {}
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
                **nrow.get(case["sig"], {}))
    if not legs.get("candidate"):
        problems.append("census: no candidate ranks traced")
    if detail is not None:
        detail.update(mode="harness", schema=hz.get("schema"), subtract=hz.get("subtract") or "native",
                      cases=census_detail(rows))
    top = max(launches) if launches else None
    return (problems, warnings, int(top) if top is not None and top == int(top) else top,
            sorted(native_launches)[len(native_launches) // 2] if native_launches else None)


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


def _names(counts, n=6, w=80):
    items = sorted(counts.items())
    s = ", ".join(f"{k[:w]} x{v:g}" for k, v in items[:n])
    return s + (f", ... ({len(items)} names)" if len(items) > n else "")


def _trunc(counts, w=160):
    out = {}
    for k, v in sorted((counts or {}).items()):
        out[k[:w]] = out.get(k[:w], 0) + (int(v) if float(v) == int(v) else v)
    return out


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
                               **({"harness_absent": True} if g.get("harness_absent") else {})}
                              for g in grs] for sig, grs in (detail.get("cases") or {}).items()}
    return out


def _judge_census_out(c, names, out, extra):
    """judge_census at a gate's census leg: the full multisets to OUT/census_judged.json, the summary to gate.json
    ``census`` (``extra``)."""
    detail = {}
    res = judge_census(c, names, detail)
    path = os.path.join(out, "census_judged.json")
    try:
        SS._write_json(path, dict(detail, problems=res[0], warnings=res[1], launches_per_layer=res[2],
                                  native_launches_per_layer=res[3]))
    except OSError:
        path = None
    extra["census"] = census_summary(detail, path)
    return res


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
# GPU checks
# ---------------------------------------------------------------------------

def gpu_checks(task, ws, kind, stages, phase, quick, work, direct=None):
    lock, env = SS._lock_cmd(task)
    for k in ("MK_STAGE_ALLOW_NATIVE", "MK_STAGE_BLOCKS"):
        env.pop(k, None)
    os.makedirs(work, exist_ok=True)
    # guard.runtime records this check's decisions only: the reports of an earlier check with the same --out go
    # (report files are named by pid, a re-run would add to them)
    shutil.rmtree(os.path.join(work, "guard"), ignore_errors=True)
    rows, problems, warnings, extra = {}, [], [], {}

    def fresh(name, mutate=None, extra_env=None):
        d = copy_ws(ws, os.path.join(work, name))
        if mutate:
            mutate(d)
        # V3: every rank's guard decisions of this leg (gate.json guard.runtime, record only)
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
        if phase == "direct":
            return _gpu_legs_direct(unittest, fresh, done, lock, task, ws, kind, quick, work, env, rows,
                                    problems, warnings, extra, direct or {})
        return _gpu_legs(unittest, fresh, done, lock, ws, kind, stages, phase, quick, work, env, rows,
                         problems, warnings, extra)
    except SG.NoVerdict as e:
        if phase == "direct" and problems:
            # a leg without its GPUs (the probe) after definite failures: the failures are the verdict
            warnings.append(str(e))
            return rows, problems, warnings, extra
        return rows, [str(e)], warnings, extra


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

    d, e = fresh("census")
    out = os.path.join(work, "census_out")
    cmd = lock + [sys.executable, os.path.join(d, "tp_group_lock.py"), "--task", d, "--",
                  sys.executable, THIS, "census-ranks", "--task", d, "--out", out]
    t0 = time.monotonic()
    with open(os.path.join(work, "census.log"), "w") as log:
        p = subprocess.run(cmd, cwd=d, env=e, stdout=log, stderr=subprocess.STDOUT)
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
    else:
        cp, cw, extra["launches_per_layer"], extra["native_launches_per_layer"] = _judge_census_out(c, names, out,
                                                                                                    extra)
        problems += cp
        warnings += cw

    has_stages = os.path.isfile(os.path.join(ws, "kernel_src", "mk_stages.py"))
    if not quick and stages and (phase == "fuse" or has_stages):
        l0 = {}
        for st in stages:
            sd = st.get("task_dir")
            name = f"l0_{_ident(st['id'])}"
            if not sd or not os.path.isfile(os.path.join(sd, "meta.json")):
                l0[st["id"]] = {"correctness": None, "incomplete": f"no stage task dir ({sd})"}
            else:
                dst, _ = SS._copy(sd, os.path.join(work, name))
                shutil.rmtree(os.path.join(dst, "kernel_src"), ignore_errors=True)
                shutil.copytree(os.path.join(ws, "kernel_src"), os.path.join(dst, "kernel_src"),
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                with open(os.path.join(dst, "kernel_src", "mk_stage.py"), "w") as fh:
                    fh.write(L0_SHIM.format(sid=st["id"]))
                e = dict(env, FLYDSL_RUNTIME_CACHE_DIR=tempfile.mkdtemp(prefix="flydsl_", dir=work))
                l0[st["id"]] = SS._run(dst, lock, e, ["--correctness"], os.path.join(work, f"{name}.log"))
                done(dst, e)
            r = l0[st["id"]]
            if SS.no_verdict(r):
                rows["l0"] = l0
                raise SG.NoVerdict(f"no_verdict: {name}: {r['incomplete']} (log {r.get('log')})")
            if r["correctness"] != "PASS":
                msg = (f"l0: stage {st['id']} is not correct through mk_stages.RUN "
                       f"({r['correctness'] or r['incomplete']}; log {r.get('log')})")
                (problems if phase == "fuse" else warnings).append(msg)
        rows["l0"] = l0
    elif not quick and phase == "fuse":
        warnings.append("l0: no stages given (--stages): the per-stage regression did not run")
    return rows, problems, warnings, extra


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


def run_probe(task, ws, out, contract, steps, repeats, blocks):
    """stage_probe.py run (its own TP-group lock); a hook so the CPU tests can stand in for the GPU."""
    PB = _here("stage_probe")
    return PB.run(task, ws, out, contract, steps=steps, repeats=repeats, blocks=blocks)


def _probe_summary(pr):
    keep = ("ok", "category", "first_failure", "first_step", "problems", "findings", "out", "log", "seconds",
            "settings", "no_verdict")
    out = {k: pr.get(k) for k in keep if k in pr}
    out["stages"] = {sid: {"local": {k: v.get("local", {}).get(k) for k in ("err", "tol", "ok")},
                           "chain": {"err": v.get("chain", {}).get("err")}}
                     for sid, v in (pr.get("stages") or {}).items()}
    return out


def _gpu_legs_direct(unittest, fresh, done, lock, task, ws, kind, quick, work, env, rows, problems, warnings,
                     extra, opts):
    """Phase direct: l1 (ISA dumped) -> resources -> [l1 failed: probe, stop] -> hollow -> census -> probe."""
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
        pr = run_probe(task, ws, out, opts.get("contract"), opts.get("steps", 4), opts.get("repeats", 3),
                       opts.get("blocks", "1,7,all"))
        rows["probe"] = {"exit": 0 if pr.get("ok") else 1, "seconds": round(time.monotonic() - t0, 1), "out": out,
                         "log": pr.get("log")}
        extra["probe"] = _probe_summary(pr)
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
    d, e = fresh("census")
    out = os.path.join(work, "census_out")
    cmd = lock + [sys.executable, os.path.join(d, "tp_group_lock.py"), "--task", d, "--",
                  sys.executable, THIS, "census-ranks", "--task", d, "--out", out]
    t0 = time.monotonic()
    with open(os.path.join(work, "census.log"), "w") as log:
        p = subprocess.run(cmd, cwd=d, env=e, stdout=log, stderr=subprocess.STDOUT)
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
    else:
        cp, cw, extra["launches_per_layer"], extra["native_launches_per_layer"] = _judge_census_out(c, names, out,
                                                                                                    extra)
        problems += cp
        warnings += cw
    if not quick:
        probe()
    return rows, problems, warnings, extra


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


def decode_only(task, res, where):
    """K3: the problems of a layer task with a non-decode case (ut_manifest.json layer_cases[].regime /
    freeze_spec.json kf.cases[].step_type; ``ut_manifest.require_decode_task``), so the gate refuses it before any
    harness leg instead of running it as decode; ``res`` gets the task's kf.excluded_step_types when non-empty
    (informational: ok / speedup are not affected)."""
    UM = _here("ut_manifest")
    xs = UM.excluded_step_types(task)
    if xs:
        res["excluded_step_types"] = xs
    try:
        UM.require_decode_task(task, where)
    except RuntimeError as exc:
        return [f"decode_only: {exc}"]
    return []


def direct_verdict(res, problems):
    """(category, first_failure, feedback) of a phase direct gate (docs/direct_layer.md §8)."""
    PB = _here("stage_probe")
    first_step = dict(PB.FIRST_STEP, **DIRECT_FIRST_STEP)
    pr = res.get("probe") or {}
    has = lambda pre: [p for p in problems if p.startswith(pre)]  # noqa: E731
    cat, first, ev = None, None, []
    if has("oracle:"):
        cat, ev = "oracle", has("oracle:")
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


def _row(v):
    return {k: v.get(k) for k in ("correctness", "speedup", "incomplete", "seconds", "log", "exit", "out")
            if k in v}


def check(task, ws=None, stages=(), phase="fuse", quick=False, static_only=False, out=None, kernel_src=None,
          contract=None, probe_steps=4, probe_repeats=3, probe_blocks="1,7,all", template_fills=None):
    """Gate WS, or with ``kernel_src`` the layer task with that kernel_src/ (built at <out dir>/workspace).
    Phase direct: ``contract`` (default <eval dir>/contracts/<kind>) gives the stages; the probe settings
    and ``template_fills`` (default <workspace>/../template_fills.json) as in the module doc."""
    if phase not in PHASES:
        raise SystemExit(f"--phase {phase}: one of {PHASES}")
    if bool(ws) == bool(kernel_src):
        raise SystemExit("check: give exactly one of --workspace / --kernel-src")
    if kernel_src and not out:
        raise SystemExit("check --kernel-src needs --out")
    task = os.path.abspath(task)
    out = os.path.abspath(out or os.path.join(os.path.dirname(os.path.abspath(ws)), "gate.json"))
    meta, kind, bind = _layer(task)
    if kernel_src:
        kernel_src = os.path.abspath(kernel_src)
        ws = candidate_ws(task, kernel_src, os.path.join(os.path.dirname(out), "workspace"))
        scratch_ws_cache(task, ws)
    ws = os.path.abspath(ws)
    t0 = time.monotonic()
    res = {"ok": False, "phase": phase, "quick": bool(quick), "static_only": bool(static_only),
           "layer_kind": kind, "task_dir": task, "workspace": ws, "candidate_kernel_src": kernel_src,
           "kernel_src_sha": tree_sha(os.path.join(ws, "kernel_src")),
           "problems": [], "warnings": [], "checks": {}, "speedup": None,
           "launches_per_layer": None, "native_launches_per_layer": None}
    direct = None
    if phase == "direct":
        contract = os.path.abspath(contract or default_contract(task, kind))
        stages = contract_stage_ids(contract)
        direct = {"contract": contract, "steps": int(probe_steps), "repeats": int(probe_repeats),
                  "blocks": str(probe_blocks)}
        res.update(contract=contract, stage_ids=stages)
    problems, warnings = oracle_problems(task, ws)
    res["warnings"] += warnings
    res["checks"]["oracle"] = not problems
    problems += decode_only(task, res, "fuse_gate check")
    res["warnings"] += kv_layout_warnings(ws)
    res["guard"], gw = guard_record(ws, bind)      # V3: recorded only, never a problem
    res["warnings"] += gw
    try:       # W5: the weight paths the adapter reads vs mk_guard.json weights (record / warning only)
        res["guard"]["weights_scan"], sw = _weights_scan_record(ws, task, bind)
        res["warnings"] += sw
    except Exception as e:  # noqa: BLE001 -- never a crash, never a verdict
        res["guard"]["weights_scan_error"] = f"{type(e).__name__}: {e}"
    for name, fn in (("shape", lambda: shape_problems(ws, meta, kind, bind, stages, phase)),
                     ("static", lambda: static_problems(ws, bind)
                      + desc_static_problems(ws, bind, contract or default_contract(task, kind)))):
        if problems:
            break
        got = fn()
        problems += got
        res["checks"][name] = not got
    if not problems and not static_only:
        rows, gp, gw, extra = gpu_checks(task, ws, kind, stages, phase, quick,
                                         os.path.join(os.path.dirname(out), "gate_work"), direct)
        problems += gp
        res["warnings"] += gw
        res.update(extra)
        for k, v in rows.items():
            res["checks"][k] = {sid: _row(x) for sid, x in v.items()} if k == "l0" else _row(v)
        res["speedup"] = (rows.get("l1") or {}).get("speedup")
        for key, fn in (("runtime", guard_runtime), ("engagement", guard_engagement)):
            try:       # record only: a broken report / log never turns the verdict into a crash
                res["guard"][key] = fn(os.path.join(os.path.dirname(out), "gate_work"))
            except Exception as e:  # noqa: BLE001
                res["guard"][f"{key}_error"] = f"{type(e).__name__}: {e}"
                res["warnings"].append(f"guard: recording {key} failed ({type(e).__name__}: {e}); verdict unchanged")
        problems += backend_gate_problems(res["guard"].get("engagement"))
        rt = _runtime_reads(res["guard"].get("runtime"))
        if rt is not None and "weights_scan" in res["guard"]:
            try:   # W5: the runtime record joins the comparison (warnings only for what the static scan missed)
                old_missing = {m["path"] for m in res["guard"]["weights_scan"]["missing"]}
                res["guard"]["weights_scan"], sw = _weights_scan_record(ws, task, bind, rt)
                if any(m["path"] not in old_missing for m in res["guard"]["weights_scan"]["missing"]):
                    res["warnings"] += [x.replace("does not declare", "does not declare (runtime record)") for x in sw]
            except Exception as e:  # noqa: BLE001
                res["guard"]["weights_scan_error"] = f"{type(e).__name__}: {e}"
        if isinstance(res["guard"].get("desc"), dict):   # W1: record only
            res["guard"]["desc"]["runtime"] = desc_runtime(res["guard"].get("runtime") or [])
        sp = res["speedup"]
        if isinstance(sp, (int, float)) and sp < SG.SLOW_SPEEDUP:
            res["warnings"].append(f"speedup {sp} < {SG.SLOW_SPEEDUP}: correct but far slower than native")
    if phase == "direct":
        res["template_drift"] = template_drift(ws, template_fills or os.path.join(os.path.dirname(ws), TEMPLATE_FILLS))
        if not any(p.startswith("no_verdict:") for p in problems):
            res["category"], res["first_failure"], res["feedback"] = direct_verdict(res, problems)
    res.update(ok=not problems, problems=problems, no_verdict=any(p.startswith("no_verdict:") for p in problems),
               seconds=round(time.monotonic() - t0, 1), checked_at=time.time())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    SS._write_json(out, res)
    res["out"] = out
    return res


# ---------------------------------------------------------------------------
# install / walkback
# ---------------------------------------------------------------------------

def _local_imports(path, ks):
    """kernel_src modules ``path`` imports (top-level names that are files in ``ks``)."""
    try:
        tree = SG._parse(path)
    except SyntaxError:
        return set()
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            names.add(n.module.split(".")[0])
    return {x for x in names if os.path.isfile(os.path.join(ks, f"{x}.py"))}


def extract(ws, contract, stage_root, out, ids=None):
    """Stage workspaces from a whole-layer kernel (route=direct -> StageAuthor fallback); see the module doc."""
    ws, contract, stage_root, out = (os.path.abspath(p) for p in (ws, contract, stage_root, out))
    ks = os.path.join(ws, "kernel_src")
    all_ids = contract_stage_ids(contract)
    if not all_ids:
        raise SystemExit(f"{contract}/stages.json: no stages")
    want = [i for i in all_ids if not ids or i in ids]
    unknown = sorted(set(ids or ()) - set(all_ids))
    defs = {}
    for p in SG._sources(ws):
        try:
            tree = SG._parse(p)
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.setdefault(n.name, []).append(p)
    os.makedirs(out, exist_ok=True)
    rows = []
    for sid in want:
        fn = SS.device_fn(sid)
        row = {"id": sid, "ok": False, "workspace": None, "problems": []}
        rows.append(row)
        where = defs.get(fn) or []
        td = os.path.join(stage_root, sid)
        launcher = os.path.join(ks, f"mk_stage_{_ident(sid)}.py")
        if len(where) != 1:
            row["problems"].append(f"{fn} is defined {len(where)} times in kernel_src/ (need exactly one)")
        elif os.path.basename(where[0]) != f"{fn}.py":
            row["problems"].append(f"{fn} lives in {os.path.relpath(where[0], ws)}, not in its own {fn}.py")
        if not os.path.isfile(os.path.join(td, "meta.json")):
            row["problems"].append(f"no stage task {td}")
        if not os.path.isfile(launcher):
            row["problems"].append(f"no standalone launcher kernel_src/mk_stage_{_ident(sid)}.py to serve as mk_stage.py")
        if row["problems"]:
            continue
        dst = os.path.join(out, _ident(sid), "workspace")
        SS._copy(td, dst)
        dks = os.path.join(dst, "kernel_src")
        shutil.rmtree(dks, ignore_errors=True)
        os.makedirs(dks)
        todo, seen = [where[0]], set()
        while todo:
            p = todo.pop()
            base = os.path.basename(p)[:-3]
            if base in seen:
                continue
            seen.add(base)
            shutil.copy2(p, os.path.join(dks, os.path.basename(p)))
            todo += [os.path.join(ks, f"{m}.py") for m in _local_imports(p, ks) if m not in seen]
        shutil.copy2(launcher, os.path.join(dks, "mk_stage.py"))
        for m in _local_imports(launcher, ks):
            if not os.path.exists(os.path.join(dks, f"{m}.py")):
                todo.append(os.path.join(ks, f"{m}.py"))
        while todo:
            p = todo.pop()
            base = os.path.basename(p)[:-3]
            if base in seen:
                continue
            seen.add(base)
            shutil.copy2(p, os.path.join(dks, os.path.basename(p)))
            todo += [os.path.join(ks, f"{m}.py") for m in _local_imports(p, ks) if m not in seen]
        shutil.copytree(SS.RUNTIME_DIR, os.path.join(dks, "mk_runtime"),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        row.update(ok=True, workspace=dst, task_dir=td, modules=sorted(seen))
    res = {"ok": not unknown and all(r["ok"] for r in rows), "workspace": ws, "contract": contract,
           "stages": rows, "problems": [f"unknown stage ids {unknown}"] if unknown else [],
           "extracted": [r["id"] for r in rows if r["ok"]], "not_extracted": [r["id"] for r in rows if not r["ok"]]}
    SS._write_json(os.path.join(out, "extract.json"), res)
    return res


def install(task, ws, gate):
    task, ws = os.path.abspath(task), os.path.abspath(ws)
    g = _json(gate)
    ks = os.path.join(ws, "kernel_src")
    why = None
    if not g:
        why = f"{gate}: not a gate result"
    elif not g.get("ok") or g.get("quick") or g.get("static_only"):
        why = f"{gate}: not a passing full check"
    elif os.path.abspath(g.get("workspace") or "") != ws or os.path.abspath(g.get("task_dir") or "") != task:
        why = f"{gate}: checked {g.get('workspace')} against {g.get('task_dir')}, not this workspace / task"
    elif g.get("kernel_src_sha") != tree_sha(ks):
        why = f"{ws}/kernel_src changed since {gate} was written"
    if why:
        raise SystemExit(f"install refused: {why}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    keep = os.path.join(os.path.dirname(os.path.abspath(gate)), f"prev_kernel_src_{stamp}")
    dst = os.path.join(task, "kernel_src")
    shutil.copytree(dst, keep, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    new, old = f"{dst}.installing", f"{dst}.old_{stamp}"
    shutil.rmtree(new, ignore_errors=True)
    shutil.copytree(ks, new, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    os.rename(dst, old)
    os.rename(new, dst)
    shutil.rmtree(old, ignore_errors=True)
    res = {"ok": True, "task_dir": task, "workspace": ws, "gate": os.path.abspath(gate), "phase": g.get("phase"),
           "kernel_src_sha": tree_sha(dst), "previous_kernel_src": keep, "speedup": g.get("speedup"),
           "installed_at": time.time()}
    SS._write_json(os.path.join(os.path.dirname(os.path.abspath(gate)), "install.json"), res)
    return res


def _git_out(ws, *args):
    r = _git(ws, "-c", "safe.directory=*", *args, check=False)
    if r.returncode:
        raise SystemExit(f"git {' '.join(args)} in {ws}: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout.strip()


def keep(ws, sha, restore=""):
    """route=direct speed refines: the workspace's ``kernel_src/`` as the commit a passing gate checked.

    Without ``restore``: commit ``kernel_src/`` when it has changes the last commit lacks, and return that
    commit; ``sha`` (the gate's ``kernel_src_sha``) must equal the tree, else the tree is not the gated one.
    With ``restore`` (such a commit): put ``kernel_src/`` back to it (files a later round added are removed)
    and commit the result, so the tree is again the one the gate with ``kernel_src_sha == sha`` checked."""
    ws = os.path.abspath(ws)
    ks = os.path.join(ws, "kernel_src")
    if restore:
        # files tracked since `restore` must go too: empty kernel_src/, then check the commit's tree out
        _git_out(ws, "rm", "-rqf", "--ignore-unmatch", "--", "kernel_src")
        _git_out(ws, "checkout", restore, "--", "kernel_src")
        _git_out(ws, "clean", "-fdqx", "--", "kernel_src")
    have = tree_sha(ks)
    if sha and have != sha:
        what = f"after restoring {restore}" if restore else "now"
        return {"ok": False, "commit": None, "kernel_src_sha": have,
                "problems": [f"{ks} {what} is not the gated tree (kernel_src_sha {have[:12]} != {sha[:12]})"]}
    # tree_sha counts ignored files too (all but caches): commit them, or a restore could not bring them back
    ignored = [p for p in _git_out(ws, "ls-files", "-o", "-i", "--exclude-standard", "--", "kernel_src").splitlines()
               if p and "__pycache__" not in p.split("/") and not p.endswith(".pyc")]
    if ignored:
        _git_out(ws, "add", "-f", "--", *ignored)
    if _git_out(ws, "status", "--porcelain", "--", "kernel_src"):
        _git_out(ws, "add", "-A", "kernel_src")
        _git_out(ws, "commit", "-qm",
                 f"speed refine: back to {restore[:12]}" if restore else "speed refine: the gated kernel_src")
    return {"ok": True, "commit": _git_out(ws, "rev-parse", "HEAD"), "kernel_src_sha": have, "problems": []}


def walkback(task, lane_ws, out, stages=(), max_n=4, install_winner=False):
    """The lane's kernel_src (working tree, then its commits newest first) on the layer task, each through
    ``check --phase optimize``: the first that passes wins. Reaching the installed kernel_src (the seed
    the lane started from) stops the walk: nothing older can be better than what is already there."""
    task, lane_ws, out = (os.path.abspath(p) for p in (task, lane_ws, out))
    os.makedirs(out, exist_ok=True)
    seed = tree_sha(os.path.join(task, "kernel_src"))
    cands = [("worktree", None)]
    r = _git(lane_ws, "rev-list", f"--max-count={max_n}", "HEAD", check=False)
    cands += [(c[:12], c) for c in r.stdout.split()] if r.returncode == 0 else []
    seen, tried, winner, reached_seed = set(), [], None, False
    for i, (label, commit) in enumerate(cands):
        if len(tried) >= max_n:
            break
        src = os.path.join(lane_ws, "kernel_src")
        if commit:
            src_root = os.path.join(out, f"wb{i}", "src")
            shutil.rmtree(src_root, ignore_errors=True)
            os.makedirs(src_root)
            arch = subprocess.run(["git", "-C", lane_ws, "archive", commit, "kernel_src"], capture_output=True)
            if arch.returncode != 0:
                tried.append({"label": label, "commit": commit, "ok": False,
                              "problems": [f"git archive failed: {arch.stderr.decode()[-300:]}"]})
                continue
            subprocess.run(["tar", "-x", "-C", src_root], input=arch.stdout, check=True)
            src = os.path.join(src_root, "kernel_src")
        if not os.path.isdir(src):
            tried.append({"label": label, "commit": commit, "ok": False, "problems": [f"no kernel_src in {label}"]})
            continue
        sha = tree_sha(src)
        if sha == seed:
            reached_seed = True
            break
        if sha in seen:
            continue
        seen.add(sha)
        g = check(task, stages=stages, phase="optimize", out=os.path.join(out, f"wb{i}", "gate.json"), kernel_src=src)
        tried.append({"label": label, "commit": commit, "workspace": g["workspace"], "ok": g["ok"],
                      "speedup": g["speedup"], "problems": g["problems"], "warnings": g["warnings"], "gate": g["out"]})
        if g["ok"]:
            winner = tried[-1]
            break
        if g.get("no_verdict"):
            # A newer state that was never measured must not lose to an older one: stop, install nothing.
            tried[-1]["no_verdict"] = True
            break
    res = {"ok": winner is not None, "task_dir": task, "lane_workspace": lane_ws, "winner": winner,
           "walked_back": (len(tried) - 1) if winner else None, "reached_seed": reached_seed,
           "tried": tried, "installed": None, "no_verdict": bool(tried and tried[-1].get("no_verdict"))}
    if winner and install_winner:
        try:
            res["installed"] = install(task, winner["workspace"], winner["gate"])
        except SystemExit as e:
            res.update(ok=False, problems=[str(e)])
    SS._write_json(os.path.join(out, "walkback.json"), res)
    return res


# ---------------------------------------------------------------------------
# optimize-task (design §6.3, D6): the Optimize lane's kernel_path, timed against the fused seed
# ---------------------------------------------------------------------------

SEED_DIR = "seed_src"
# The lane's Setup chmods these in its workspace (through a link that would reach the frozen task): copies.
OPTIMIZE_COPIED = ("baseline_overlay", "baseline_ref", "baseline_src")
KS_IGNORE = ("__pycache__", "*.pyc", "build", "*.so", "*.o")


def _within(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _rmtree(path):
    def retry(fn, p, _exc):
        os.chmod(os.path.dirname(p), 0o755)
        if os.path.lexists(p) and not os.path.islink(p):
            os.chmod(p, 0o755 if os.path.isdir(p) else 0o644)
        fn(p)
    shutil.rmtree(path, **({"onexc": retry} if sys.version_info >= (3, 12) else {"onerror": retry}))


def _link_cache(src, dst):
    """The lite reference cache as a dir of links (``.pt``) and copies (its small side files): a reference the
    unittest generates here (synth_ref.save replaces, never writes through) stays out of the frozen task."""
    os.makedirs(dst)
    for name in sorted(os.listdir(src)):
        p = os.path.join(src, name)
        if os.path.isfile(p):
            if name.endswith(".pt"):
                os.symlink(p, os.path.join(dst, name))
            else:
                shutil.copy2(p, os.path.join(dst, name))


def optimize_task(task, out):
    task, out = os.path.abspath(task), os.path.abspath(out)
    meta, kind, bind = _layer(task)
    mp = _here("mp_harness")
    bad = mp.ut_mode_error(meta)
    if bad:
        raise SystemExit(f"{task}: {bad}")
    if meta.get("perf_baseline") is not None:
        raise SystemExit(f"{task} is itself an Optimize task dir (meta.perf_baseline): pass the frozen layer task")
    real_task, real_out = os.path.realpath(task), os.path.realpath(out)
    if _within(real_out, real_task) or _within(real_task, real_out):
        raise SystemExit(f"--out {out} and --task {task} must not contain each other")
    ks = os.path.join(task, "kernel_src")
    if not os.path.isdir(ks):
        raise SystemExit(f"{ks}: no installed kernel_src (the fused seed)")
    with open(os.path.join(task, "mp_harness.py")) as fh:
        if "def perf_baseline(" not in fh.read():
            raise SystemExit(f"{task}/mp_harness.py predates meta.perf_baseline: its unittest would time the "
                             "candidate against native; freeze the task with this checkout")
    bad = mp.verify_integrity(task, meta)
    if bad:
        raise SystemExit(f"{task}: the frozen task fails its own pins: " + "; ".join(bad))
    if os.path.lexists(out) and (not os.path.isdir(out) or os.path.islink(out) or (
            os.listdir(out) and (_json(os.path.join(out, "meta.json"), {}) or {}).get("perf_baseline") is None)):
        raise SystemExit(f"{out} exists and is not an earlier optimize-task dir: refusing to replace it")
    tmp = out + ".building"
    if os.path.lexists(tmp):
        _rmtree(tmp)
    os.makedirs(tmp)
    copied, linked = [], []
    for name in sorted(os.listdir(task)):
        src, dst = os.path.join(real_task, name), os.path.join(tmp, name)
        if name in ("kernel_src", "meta.json", SEED_DIR) or _scratch(name):
            continue
        if name == "cache" and os.path.isdir(src) and not os.path.islink(src):
            _link_cache(src, dst)
        elif name in OPTIMIZE_COPIED and os.path.isdir(src):
            shutil.copytree(src, dst, symlinks=True)
        elif name.endswith(".py") and os.path.isfile(src):
            shutil.copy2(src, dst)
        else:
            os.symlink(src, dst)
            linked.append(name)
            continue
        copied.append(name)
    for d in ("kernel_src", SEED_DIR):
        shutil.copytree(ks, os.path.join(tmp, d), symlinks=True, ignore=shutil.ignore_patterns(*KS_IGNORE))
    for d, _dirs, fs in os.walk(os.path.join(tmp, SEED_DIR)):
        for f in fs:
            p = os.path.join(d, f)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode & ~0o222)
    seed_sha = mp.sha256_tree(os.path.join(tmp, SEED_DIR))
    pb = {"kind": "kernel_src", "dir": SEED_DIR, "sha256": seed_sha}
    with open(os.path.join(tmp, "meta.json"), "w") as fh:
        json.dump(dict(meta, perf_baseline=pb), fh, indent=2)
    bad = mp.verify_integrity(tmp, meta)
    if bad:
        raise SystemExit(f"{tmp}: the Optimize task dir fails the frozen pins: " + "; ".join(bad))
    if os.path.lexists(out):
        _rmtree(out)
    os.rename(tmp, out)
    return {"ok": True, "task": out, "frozen_task": task, "seed_sha256": seed_sha, "perf_baseline": pb,
            "kernel_src_sha": tree_sha(os.path.join(out, "kernel_src")), "copied": copied, "linked": linked}


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stages", default="")
    p.add_argument("--from-layer-task", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--direct", action="store_true", help="route=direct: the layer task + the op templates filled")
    p.add_argument("--contract", default="", help="--direct: the contract dir (default <eval dir>/contracts/<kind>)")
    p.add_argument("--stage-root", default="", help="--direct: the stage task root (default <eval dir>/stage_tasks/<kind>)")
    c = sub.add_parser("check")
    c.add_argument("--task", required=True)
    c.add_argument("--workspace", default="")
    c.add_argument("--kernel-src", default="", help="gate the layer task with this kernel_src/ instead (needs --out)")
    c.add_argument("--stages", default="")
    c.add_argument("--phase", default="fuse", choices=PHASES)
    c.add_argument("--quick", action="store_true")
    c.add_argument("--static-only", action="store_true")
    c.add_argument("--out", default="")
    c.add_argument("--contract", default="", help="phase direct: the contract dir (default <eval dir>/contracts/<kind>)")
    c.add_argument("--probe-steps", type=int, default=4)
    c.add_argument("--probe-repeats", type=int, default=3)
    c.add_argument("--probe-blocks", default="1,7,all")
    c.add_argument("--template-fills", default="", help="phase direct: TEMPLATE_FILLS (default <ws>/../template_fills.json)")
    x = sub.add_parser("extract", help="route=direct fallback: stage workspaces from a whole-layer kernel")
    x.add_argument("--workspace", required=True)
    x.add_argument("--contract", required=True)
    x.add_argument("--stage-root", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--ids", default="")
    gv = sub.add_parser("guard-variants", help="D2: one kernel_src for several tasks (decode + MTP verify): "
                        "kernel_src/mk_guard.json with a layout variant per task")
    gv.add_argument("--kernel-src", required=True)
    gv.add_argument("--task", action="append", required=True, help="the first is the top-level layout")
    gv.add_argument("--contract", default="")
    gv.add_argument("--backends", action="append", default=[], metavar="JSON",
                    help="mk_runtime.guard.backend_record of the layer under the freeze regime: once (every task) "
                         "or once per --task, in order")
    gv.add_argument("--state-layout", action="append", default=[], metavar="JSON",
                    help="{cache path: mk_runtime.guard.state_layout(views)}: once (every task) or once per --task, "
                         "in order (each variant's span: an MTP verify page differs from the decode one)")
    i = sub.add_parser("install")
    i.add_argument("--task", required=True)
    i.add_argument("--workspace", required=True)
    i.add_argument("--gate", required=True)
    kp = sub.add_parser("keep", help="route=direct speed refines: commit / restore the gated kernel_src")
    kp.add_argument("--workspace", required=True)
    kp.add_argument("--sha", default="", help="the gate's kernel_src_sha the tree must equal")
    kp.add_argument("--restore", default="", help="a commit an earlier keep returned")
    w = sub.add_parser("walkback")
    w.add_argument("--task", required=True)
    w.add_argument("--lane-workspace", required=True)
    w.add_argument("--stages", default="")
    w.add_argument("--max", type=int, default=4)
    w.add_argument("--out", required=True)
    w.add_argument("--install", action="store_true", help="install the winner into the layer task")
    o = sub.add_parser("optimize-task", help="the Optimize lane's kernel_path: the layer task, timed against its seed")
    o.add_argument("--task", required=True)
    o.add_argument("--out", required=True)
    cr = sub.add_parser("census-ranks", help="internal: run by check under the GPU lock")
    cr.add_argument("--task", required=True)
    cr.add_argument("--out", required=True)
    ck = sub.add_parser("census-rank", help="internal: one rank under rocprofv3")
    ck.add_argument("--task", required=True)
    ck.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "census-rank":
        import faulthandler
        # census_ranks sends SIGUSR1 before it kills a rank still running: a hung rank leaves its stacks in rank.log
        faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
        census_rank(os.path.abspath(a.task), a.out)
        return 0
    if a.cmd == "census-ranks":
        census_ranks(a.task, a.out)
        return 0
    tag = {"prepare": "FUSE_PREPARE", "check": "FUSE_GATE", "install": "FUSE_INSTALL",
           "extract": "FUSE_EXTRACT", "optimize-task": "FUSE_OPTIMIZE_TASK", "keep": "FUSE_KEEP",
           "guard-variants": "FUSE_GUARD_VARIANTS"}.get(a.cmd, "FUSE_WALKBACK")
    try:
        if a.cmd == "prepare":
            r = prepare(a.task, a.out, load_stages(a.stages), a.from_layer_task, a.force, a.direct,
                        a.contract or None, a.stage_root or None)
        elif a.cmd == "check":
            r = check(a.task, a.workspace or None, load_stages(a.stages), a.phase, a.quick, a.static_only,
                      a.out or None, a.kernel_src or None, a.contract or None,
                      a.probe_steps, a.probe_repeats, a.probe_blocks, a.template_fills or None)
        elif a.cmd == "install":
            r = install(a.task, a.workspace, a.gate)
        elif a.cmd == "guard-variants":
            r = guard_variants(a.kernel_src, a.task, a.contract or None,
                               [_json(p) for p in a.backends] or None, [_json(p) for p in a.state_layout] or None)
        elif a.cmd == "optimize-task":
            r = optimize_task(a.task, a.out)
        elif a.cmd == "keep":
            r = keep(a.workspace, a.sha, a.restore)
        elif a.cmd == "extract":
            r = extract(a.workspace, a.contract, a.stage_root, a.out,
                        [x.strip() for x in a.ids.split(",") if x.strip()] or None)
        else:
            r = walkback(a.task, a.lane_workspace, a.out, load_stages(a.stages), a.max, a.install)
    except SystemExit as e:
        if not isinstance(e.code, str):
            raise
        r = {"ok": False, "problems": [e.code]}
    print(json.dumps(r, indent=None if a.cmd == "optimize-task" else 2, default=str))
    sys.stderr.write(f"{tag}: {'PASS' if r['ok'] else 'FAIL'}\n")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
