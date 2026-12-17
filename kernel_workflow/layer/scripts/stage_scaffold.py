#!/usr/bin/env python3
"""Stage task dirs of a layer contract, generated from ``ref_stages.STAGE_IO`` (no agent writes them).

  stage_scaffold.py build --task T --contract C --root R [--stages a,b]
      CPU. (Re)builds every stage of stages.json (or the listed ones; each needs a STAGE_IO entry):
        R/_native/<v>/    ref_stages.py, ref_stage_lib.py, stages.json, contract_stage.py, layer_capture.py
                          (pinned copies) and mk_stage_native.py, the native stage functions
                          ``s_<id>(layer, **inputs)``; outside every stage dir, so the baseline leg
                          resolves outside the task dir as the harness requires. One dir per version
                          of the refs, so rebuilding some stages leaves the others' pins valid
        R/<id>/           the vendored multi-rank harness, stage_cases.py, a generated cases.py,
                          baseline_overlay/ (serves mk_stage_native from R/_native),
                          kernel_src/mk_stage.py (``run``: a stub that raises until StageAuthor
                          writes it) and kernel_src/mk_runtime/, meta.json (target_callable
                          mk_stage_native:s_<id>, candidate_bind rebinding it to
                          kernel_src/mk_stage.py:run), op_spec.json + AUTHORING.md (the task as
                          the author gets it, with the L4 efficiency requirement: op_spec.json
                          ``description`` and the AUTHORING.md section "Efficiency"), pinned
      The layer task must be a UT-lite one (meta ut_mode lite). Its weights and references are read from
      T and pinned by absolute path, never copied.
      A stage with a stages.json ``template`` request gets it derived (stage_templates.py) into
      op_spec.json ``template`` and an AUTHORING.md section.
      Writes R/build.json (stages of the same refs built earlier are kept) and prints it.
  stage_scaffold.py smoke --root R [--stages a,b]
      GPU, under the GPU lock (GPU_LOCK / GPU_POOL / MK_TP_GROUPS from the environment, else the
      layer task's freeze_spec.json). Per stage, in copies under R/_smoke/ run with
      MK_STAGE_ALLOW_NATIVE=1: the native stage as candidate must PASS with a speedup in [0.9, 1.1]
      (median of up to 3 timings; a stage whose native time is under 30 us is timed once and an
      out-of-band speedup is only a warning, as is one whose timings are not all outside the band on
      the same side), and a wrong candidate (float outputs x (1 + 4 tol),
      others + 1) must FAIL correctness. Writes R/smoke.json (ok when every built stage passed since its last
      build), prints it and ``STAGE_SMOKE: PASS|FAIL`` on stderr.
      Scheduling (the verdict rules above are the same in every mode; see "smoke scheduling" below):
        --parallel N|auto   (MK_SMOKE_PARALLEL, default auto = the group's GPUs, at most what fits in its free VRAM)
                            a TP>1 layer: the whole smoke under ONE lease of the TP group; the correctness legs of up
                            to N tp=1 stages at once, then their timings one by one with nothing else on the group,
                            then the tp>1 stages alone; a TP=1 layer: up to N stages at once, one pool GPU each.
                            1 = one stage after another.
        --share-weights / --no-share-weights   (MK_SMOKE_SHARE_WEIGHTS, default on) a live-prefix layer task: layer
                            L's weights built ONCE per smoke and handed to every pool rank from GPU memory
                            (weights_share.py, HIP IPC, never a file) instead of a checkpoint vehicle per rank.
        --serial            = --parallel 1 --no-share-weights: the smoke exactly as before (each leg its own
                            gpu_lock.sh, stage after stage).
      smoke.json then also carries ``schedule`` (and each stage row its ``schedule``); every other field as before.
  stage_scaffold.py refresh --root R [--force]
      A stage root built by an older checkout (start_from=stageauthor): when a pinned harness file
      (ref_stage_lib.py / contract_stage.py in R/_native/<v>/, stage_cases.py in R/<id>/) differs
      from this checkout's, rebuilds the stages of R/build.json from its task and contract and smokes
      them; otherwise changes nothing.
      Prints {ok, stale, rebuilt, problems, notes}.
  stage_scaffold.py native --root R [--stages a,b]
      CPU. Rewrites each stage's op_spec.json ``native_sources`` and the AUTHORING.md section on the
      native op's kernels from the contract's native_sources.json (build writes them too) and re-pins
      both; nothing is rebuilt, so the smoke stays valid. Prints {ok, problems, updated}.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = "_native"
NATIVE_MODULE = "mk_stage_native"
NATIVE_FILES = ("ref_stages.py", "stages.json")
# the modules a contract's ref_stages.py imports, copied next to it: the stage task process has the native dir on
# sys.path, not the scripts dir (layer_capture: kv_entries, the reader of a step's cache records; frameworks:
# contract_stage.Session.weights picks the framework's prefix generator for a UT-lite checkpoint-weights task)
# (+ the framework shims both load by path from their own dir, fw_port B)
NATIVE_LIBS = ("ref_stage_lib.py", "contract_stage.py", "layer_capture.py", "frameworks.py", "ut_contract.py", "fw_vllm.py",
               "fw_sglang.py")
# copied by later checkouts only: a build without them is not stale by them
OPTIONAL_NATIVE_LIBS = ("layer_capture.py", "ut_contract.py", "fw_vllm.py", "fw_sglang.py")
STAGE_HARNESS = ("stage_cases.py", "weights_share.py")   # vendored into each stage dir, pinned
# weights_share.py: copied by later checkouts only (smoke D); a build without it is not stale by it, its smoke just
# builds the weights per pool rank as before
OPTIONAL_HARNESS = ("weights_share.py",)
SPEEDUP_BAND = (0.9, 1.1)
TIMING_TRIES = 3
# Below this native time (ms, slowest case) a stage's max-over-ranks timing is bimodal (~14 vs ~24 us
# per rank on MI300X, sticky within a process pool), so the band is reported, not enforced.
SHORT_STAGE_MS = 0.03
# gpu_lock.sh waits a fixed 1200 s for a single GPU; kinds contracting in parallel on one TP group
# can hold it longer than that.
LOCK_TRIES = 4
# gpu_lock.sh on the leader, or tp_group_lock (mp_harness "GPU_GROUP: FAIL") on the other members.
LOCK_TIMEOUT_RE = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool"
                             r"|GPU \S+ still shows foreign work after)"
                             r"|GPU_GROUP: FAIL GPU \d+ of TP group .* (still locked after|shows foreign work)")
# Opening a peer's IPC handle fails now and then on a busy TP group: seen in aiter's own all-reduce
# (native code) and in mk_runtime's PeerGroup setup, on candidates that passed their other legs.
IPC_FAULT_RE = re.compile(r"hipIpcOpenMemHandle\b.*invalid device pointer")
ENV_FAULT_NOTE = {"lock": "GPU lock wait timed out", "ipc": "GPU IPC handle open failed"}
# vLLM inspects a model class in a `python -m vllm.model_executor.models.registry` child whenever its
# modelinfos cache (VLLM_CACHE_ROOT, container-local) is cold; any failure there surfaces only as this.
INSPECT_FAULT_RE = re.compile(r"Model architectures \[[^\]]*\] failed to be inspected")
WRONG_SCALE = 4.0
# The layer task this port builds stages from: UT-lite only (a dump task is the development tree's).
LITE_ONLY = ("{task}: meta.json ut_mode is {mode!r}; this workflow builds stages only from a UT-lite layer task "
             "(ut_mode lite, input_source prefix). For ut_mode dump use the development tree "
             "(monokernel_workflow_ut-lite).")

NATIVE_SRC = '''"""Native stage functions of {kind} (stage_scaffold.py): ref_stages.STAGE_IO[id]["native"]."""
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))
if _D not in sys.path:
    sys.path.insert(0, _D)
import contract_stage as _CS

_, _REF = _CS.load_contract(_D)
NATIVE = {{sid: io["native"] for sid, io in _REF.STAGE_IO.items()}}
{defs}
'''

NATIVE_DEF = '''

def {fn}(layer, **inputs):
    return NATIVE[{sid!r}](layer, **inputs)
'''

CANDIDATE_SRC = '''"""Stage {sid} of {kind}: the candidate, not written yet (see AUTHORING.md in the task dir).
``run(layer, **inputs)`` returns the stage outputs in stages.json order ({outputs})."""


def run(layer, **inputs):
    raise NotImplementedError("stage {sid}: no kernel yet; see AUTHORING.md in the task dir")
'''

NATIVE_CANDIDATE_SRC = '''import mk_stage_native


def run(layer, **inputs):
    return mk_stage_native.NATIVE[{sid!r}](layer, **inputs)
'''

AUTHORING_SRC = '''# Stage `{sid}` of `{kind}` — what to write and how it is judged

This task dir is one stage of a decode monokernel. A later step (Fuse) inlines your device function
into one persistent kernel with the other stages, so the shape of the code is part of the task.
The machine-readable version of this page is `op_spec.json` next to it.

## The stage

- Native op (the speed denominator): {native_op}
- Layer TP {layer_tp}; the stage's own tp is {tp} ({tp_note}). Every stage runs on all {layer_tp} ranks:
  rank r gets rank r's inputs and must return rank r's outputs.
- Decode widths (rows): {widths}. Each width is a compile-time constant of its own build.

Inputs (keyword arguments of `run`, deployed dtype, on the rank's GPU):

{inputs}

Outputs (return them as a tuple in this order):

{outputs}

Weights it reads (attributes of the `layer` argument, framework layout, as loaded): {weights}
{native}
## Write exactly these files (author mode starts from an empty `kernel_src/`)

1. `kernel_src/{dev_file}` — `def {dev_fn}(ctx, *, tid, bid, n_blocks, ...)`: a plain Python function
   that emits the stage's IR inside a `@flyc.kernel` and takes raw i64 addresses of its inputs,
   outputs and weights. It must be correct for any `n_blocks >= 1` and any `bid` in
   `[0, n_blocks)` (grid-stride loops), because Fuse gives it a share of the CUs. In the same file, a
   thin `@flyc.kernel` + `@flyc.jit` launcher that calls it; the launcher's `func.__name__` is unique
   per width (FlyDSL keys its compile cache on the launcher source and closure scalars only).
2. `kernel_src/mk_stage.py` — `def run(layer, **inputs)`: read the weight addresses from `layer`,
   allocate the outputs (`torch.empty`), launch, return the outputs. The number of workgroups is
   yours to pick, except that a non-empty `MK_STAGE_BLOCKS` environment variable sets it.
   No `.item()`, no host sync, no data-dependent allocation: the unittest replays `run` in a CUDA graph.
3. `kernel_src/mk_runtime/` — only if the stage talks across ranks or workgroups: copy
   `{runtime}` verbatim (do not edit it). Use `mk_runtime.host.PeerGroup` (create it at the first call,
   key it by the tensors' `data_ptr`) and `mk_runtime.device` (mailboxes, `wait_until`, `rank_barrier`);
   every wait has a deadline. A hand-rolled spin loop fails review.

## Run it

```
cd $WORKSPACE && bash $GPU_LOCK <TP-group leader GPU> python3 unittest.py
```

Run the `unittest.py` IN THE WORKSPACE, never `TASK_DIR/unittest.py`: the harness tests the
`kernel_src/` next to the `unittest.py` it runs, and the task dir's own `kernel_src/` is a stub.
Pass only the TP group's leader GPU; the unittest leases the rest of the group itself.

Reading the output: correctness is against a float64 reference of the stage, not against the native
op, so matching the native op's rounding is not the goal. Errors are err / tol per output (an exact
output reports its count of differing elements); `CORRECTNESS: PASS` needs every check <= 1.
`BASELINE_NOISE` is the native op's own err / tol on the same check. `GEAK_GEOMEAN_SPEEDUP` is
native time / your time; the kernel has to be correct first and then efficient (section "Efficiency" below).

## Not allowed (the candidate leg enforces some of it at run time; `stage_gate.py` checks the rest)

- Running the framework's code: calling `layer` or any of its modules raises on the candidate leg,
  and so do `mk_stage_native` and the contract's native stage functions.
- Importing `vllm`, `sglang`, `aiter`, `triton`, `mk_stage_native`, `ref_stages`, `ref_stage_lib`,
  `contract_stage`, `stage_cases`, `cases_vllm`, `torch.nn.functional`, or `importlib`.
- torch for compute: torch may allocate (`empty`, `empty_like`, `zeros`, ...), view, and query devices,
  streams and `torch.distributed` ranks; the arithmetic is in the kernel.
- Editing anything outside `kernel_src/` (`unittest.py`, `cases.py`, `meta.json`, this file, the
  overlays are pinned).

Before you report done, run the CPU part of the gate:

```
python3 {gate} check --task {task} --workspace $WORKSPACE --static-only
```

The full gate (run by the workflow afterwards) also re-runs the unittest, re-runs it with the body of
`{dev_fn}` emptied (it must then FAIL: the outputs must come from the device function), and re-runs
it with `MK_STAGE_BLOCKS=1` and `7` (it must PASS).
{efficiency}'''

# The L4 efficiency requirement (design §6.2). The stage is authored by the upstream kernel_lane (mode=author),
# whose author sees only OP_SPEC (this op_spec.json) and the task dir, so the requirement lives in both:
# op_spec.json ``description`` and the AUTHORING.md section below.
EFFICIENCY_HEADING = "\n## Efficiency (L4: correct and efficient)"
EFFICIENCY_DESCRIPTION = (
    "One stage of a whole-layer (L4) decode monokernel. Write a correct AND efficient FlyDSL kernel, not the "
    "simplest correct baseline: no stage performance pass follows, the kernel you hand in is what Fuse inlines "
    "into the persistent layer kernel and what the whole-layer Optimize starts from. The speed denominator is the "
    "stage's native framework op sequence (GEAK_GEOMEAN_SPEEDUP = native time / your time). Before writing, read "
    "the native kernels (native_sources; AUTHORING.md 'How the framework computes it'): their data layout, how they "
    "split the work over threads, waves and workgroups (a K split, a KV-sequence split and its softmax combine, the "
    "reduction across ranks), the vector widths of their loads, where they use matrix cores; port that method to "
    "FlyDSL (read only: importing or calling them fails the gate). One thread per output row or byte-at-a-time "
    "loads are far off the native time. Decode widths dominate: judge your time on the unittest's case lines "
    "(CUDA-graph replay of the launcher, cache flushed between samples), over the decode widths. Efficiency never "
    "relaxes correctness (float64 reference, err / tol <= 1 per output) or the shape rules of AUTHORING.md.")
EFFICIENCY_RULE = ("Correct and efficient (op_spec description, AUTHORING.md 'Efficiency'): no stage performance "
                   "pass follows.")
EFFICIENCY_SRC = EFFICIENCY_HEADING + '''

This stage is part of a whole-layer (L4) monokernel. The goal is a kernel that is correct and efficient, not
the simplest correct baseline: no separate stage performance pass follows. Fuse inlines the kernel you hand
in, and the whole-layer Optimize starts from the fused result.

- Speed is judged against the native op sequence of the stage (`GEAK_GEOMEAN_SPEEDUP` = native time / your
  time), timed under CUDA-graph replay of the launcher with a cache flush between samples (the unittest's
  `case ...` lines). Decode widths dominate; look at the geomean over the decode widths.
- Read the native kernels first (the section "How the framework computes it", if present): the data layout,
  the work split over threads, waves and workgroups (a K split, a KV-sequence split and its softmax combine,
  the reduction across ranks), the vector widths of the loads, the use of matrix cores. Port that method to
  FlyDSL. A first kernel with one thread per output row, or byte-at-a-time loads, is far off the native time.
  Read only: importing or calling them fails the gate.
- Efficiency never relaxes correctness (float64 reference, err / tol <= 1 per output) or the rules above:
  grid-agnostic work split, graph-capturable launcher, weights read in place, `mk_runtime` for data across
  ranks or workgroups.
'''

WRONG_SRC = '''import mk_stage_native
import torch

TOLS = {tols!r}


def run(layer, **inputs):
    out = mk_stage_native.NATIVE[{sid!r}](layer, **inputs)
    outs = list(out) if isinstance(out, (tuple, list)) else [out]
    bad = []
    for t, tol in zip(outs, TOLS):
        if t.is_floating_point():
            # through fp32: torch has no arithmetic on the fp8 dtypes
            bad.append((t.float() * (1.0 + {scale} * (tol or 0.0625))).to(t.dtype))
        else:
            bad.append(t + 1)
    return tuple(bad)
'''

CASES_SRC = '''"""Stage task cases for {sid} of {kind} (generated by stage_scaffold.py): stage_cases.StageCases."""

import importlib.util
import os

_D = os.path.dirname(os.path.abspath(__file__))
_S = importlib.util.spec_from_file_location("stage_cases", os.path.join(_D, "stage_cases.py"))
sc = importlib.util.module_from_spec(_S)
_S.loader.exec_module(sc)

SPEC = {spec}
_C = sc.StageCases(_D, **SPEC)


def setup(h, meta, rank, world):
    _C.setup(h, meta, rank, world)


def teardown():
    _C.teardown()


def call(args):
    return _C.call(args)


def compare_call(args):
    return _C.compare_call(args)


def capture_context():
    return _C.capture_context()


def eager_cases(h, meta):
    return _C.eager_cases(h, meta)


def timing_cases(h, meta):
    return _C.timing_cases(h, meta)


def random_shapes(h, meta):
    return _C.random_shapes(h, meta)


def independence_pair(h, meta):
    return _C.independence_pair(h, meta)


def replay(h, meta):
    return _C.replay(h, meta)
'''

LAYER_META_KEYS = ("model_path", "tp", "tp_groups", "widths", "context_buckets", "layer_kind", "regime",
                   "framework", "gfx", "leg_timeout_s", "capture_settle_s", "random_draws")


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def _frameworks():
    return _import("frameworks")


def _import(name):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    return __import__(name)


def slug(stage_id):
    return "s_" + re.sub(r"\W", "_", str(stage_id))


def device_fn(stage_id):
    return "stage_" + re.sub(r"\W", "_", str(stage_id))


RUNTIME_DIR = os.path.join(os.path.dirname(HERE), "runtime", "mk_runtime")
GATE = os.path.join(HERE, "stage_gate.py")


NATIVE_HEADING = "\n## How the framework computes it (read the source, never import it)"
NATIVE_RULE = "Before writing, read the framework kernels the authoring file lists under its native-source section."


def native_authoring(entries):
    """The AUTHORING.md section on the native op's own kernels (contract native_sources.json)."""
    rows = "\n".join(f"- `{e['file']}`: `{e['symbol']}`: {e['what']}" for e in entries) or \
        "- (none: the Contract lists no native kernel source for this stage)"
    return NATIVE_HEADING + f'''

The kernels the native op runs. Read them before you write: the data layout they assume, how they
split the work (tiles, the K or KV-sequence split, the reduction across waves, workgroups and ranks),
the vector widths of their loads, where they use matrix cores. Port the method to FlyDSL in your own
code; importing or calling them is refused (below). Numerics are judged against the float64 reference,
so their rounding need not be copied.

{rows}
'''


def _with_native(text, entries):
    """``text`` (an AUTHORING.md) with its native-source section replaced by the one of ``entries``."""
    section = native_authoring(entries)
    if NATIVE_HEADING in text:
        head, rest = text.split(NATIVE_HEADING, 1)
        nxt = rest.find("\n## ")
        return head + section + (rest[nxt:] if nxt >= 0 else "")
    at = text.find("\n## Write exactly these files")
    return text[:at] + section + text[at:] if at >= 0 else text + section


def op_spec(st, layer_meta, widths, stage_dir, native=None):
    """What the author gets as OP_SPEC: the stage as stages.json and the layer task state it."""
    per = dict(_import("stage_cases").output_numerics(st))
    fn = device_fn(st["id"])
    io = lambda xs: [{k: x.get(k) for k in ("name", "shape", "dtype", "layout", "rank") if k in x}  # noqa: E731
                     for x in xs or []]
    outs = io(st.get("outputs"))
    for o in outs:
        o["tol"] = (per.get(o["name"]) or {}).get("tol")
    regime = layer_meta.get("regime") or {}
    return {
        "op_kind": "mk_stage", "stage": st["id"], "layer_kind": layer_meta.get("layer_kind", ""),
        "tp": int(st.get("tp") or 1), "layer_tp": int(layer_meta.get("tp") or 1),
        "native_op": st.get("native_op", ""), "native_sources": list(native or []),
        "authoring": os.path.join(stage_dir, "AUTHORING.md"),
        "entry": "kernel_src/mk_stage.py:run", "device_function": f"kernel_src/{fn}.py:{fn}",
        "inputs": io(st.get("inputs")), "outputs": outs, "weights": list(st.get("weights") or []),
        # a tp > 1 stage's all-reduce (stages.json allreduce: its rounding) -- a template derives from it
        **({"allreduce": dict(st["allreduce"])} if isinstance(st.get("allreduce"), dict) else {}),
        "widths": list(widths or []), "dtype": "bf16", "regime": "decode",
        "cuda_graph_safe": bool(regime.get("cuda_graph", True)),
        "runtime_dir": RUNTIME_DIR, "target_language": "flydsl",
        "description": EFFICIENCY_DESCRIPTION,
        "rules": [
            "Read the authoring file first; it is the task statement.",
            f"Write kernel_src/{fn}.py (device function {fn} + launcher) and kernel_src/mk_stage.py (run).",
            "Run `python3 unittest.py` inside WORKSPACE, never TASK_DIR/unittest.py (its kernel_src is a stub).",
            "Pass only the TP group leader GPU to gpu_lock; the unittest leases the rest.",
            "No framework code: calling layer modules or the native stage raises on the candidate leg.",
            "torch only allocates and views; the arithmetic is in the FlyDSL kernel.",
            EFFICIENCY_RULE,
        ] + ([NATIVE_RULE] if native else []),
    }


def set_template(ospec, st, layer_meta, version_mismatch=None):
    """Derive the op template the stage asked for (``stages.json`` ``template``) into ``ospec``
    (``template`` and a rule) and return its AUTHORING.md section. ``version_mismatch``: the Contract
    draft's V1 list (``draft_report.json``), None when the draft found every table aligned."""
    ST = _import("stage_templates")
    m = ST.match(st, ospec, layer_meta) if not version_mismatch else \
        ST.match(st, ospec, layer_meta, version_mismatch=version_mismatch)
    ospec.pop("template", None)
    ospec["rules"] = [r for r in ospec.get("rules") or [] if r != ST.RULE]
    if m is not None:
        ospec["template"] = m
        if m["ok"]:
            ospec["rules"].append(ST.RULE)
    refs = [] if (m is not None and m["ok"]) else ST.reference_ops(st, m)
    if refs:
        ospec["reference_templates"] = refs
    else:
        ospec.pop("reference_templates", None)
    return ST.authoring(m, os.path.dirname(ospec["authoring"]), refs)


def authoring(st, spec, kind, task_dir):
    def rows(xs, extra=()):
        return "\n".join(
            "- `{}`: {} {}{}".format(x.get("name"), x.get("dtype", "?"), x.get("shape", "?"),
                                     "".join(f", {k} {x[k]}" for k in ("layout", "rank", *extra) if x.get(k) is not None))
            for x in xs) or "- (none)"
    tp = spec["tp"]
    return AUTHORING_SRC.format(
        sid=st["id"], kind=kind, native_op=spec["native_op"] or "(see stages.json)", layer_tp=spec["layer_tp"],
        tp=tp, tp_note="it reduces across ranks: the in-kernel all-reduce is part of the stage" if tp > 1
        else "each rank computes its own shard, nothing crosses ranks",
        widths=", ".join(str(w) for w in spec["widths"]), inputs=rows(spec["inputs"]),
        outputs=rows(spec["outputs"], ("tol",)), weights=", ".join(f"`{w}`" for w in spec["weights"]) or "(none)",
        native=native_authoring(spec.get("native_sources") or []),
        dev_file=spec["device_function"].split("/")[1].split(":")[0], dev_fn=device_fn(st["id"]),
        runtime=RUNTIME_DIR, gate=GATE, task=task_dir, efficiency=EFFICIENCY_SRC)


def set_native(root, only=""):
    """Rewrite each built stage's (or the listed ones') native-source section and op_spec
    ``native_sources`` from the contract's native_sources.json, and re-pin both; nothing else changes."""
    CS, mp_harness = _import("contract_stage"), _import("mp_harness")
    root = os.path.abspath(root)
    b = _json(os.path.join(root, "build.json"))
    if not b or not b.get("stages"):
        return {"ok": False, "problems": [f"{root}/build.json missing"], "updated": {}}
    problems, _ = CS.native_sources_problems(b["contract"])
    if problems:
        return {"ok": False, "problems": problems, "updated": {}}
    listed = [x for x in (only or "").split(",") if x.strip()]
    unknown = [x for x in listed if x not in {s["id"] for s in b["stages"]}]
    if unknown:
        return {"ok": False, "problems": [f"{unknown} not built in {root}/build.json"], "updated": {}}
    ns = CS.load_native_sources(b["contract"])
    stages = _json(os.path.join(b["contract"], "stages.json"), []) or []
    updated = {}
    for s in b["stages"]:
        if listed and s["id"] not in listed:
            continue
        d = s["task_dir"]
        entries = CS.native_sources_for(ns, stages, s["id"])
        ospec = _json(os.path.join(d, "op_spec.json"))
        ospec["native_sources"] = entries
        ospec["rules"] = [r for r in ospec.get("rules") or [] if r != NATIVE_RULE] + ([NATIVE_RULE] if entries else [])
        _write_json(os.path.join(d, "op_spec.json"), ospec)
        with open(os.path.join(d, "AUTHORING.md")) as fh:
            text = fh.read()
        with open(os.path.join(d, "AUTHORING.md"), "w") as fh:
            fh.write(_with_native(text, entries))
        meta_path = os.path.join(d, "meta.json")
        meta = _json(meta_path)
        for rel in ("op_spec.json", "AUTHORING.md"):
            meta.setdefault("integrity", {})[rel] = mp_harness.sha256_path(os.path.join(d, rel))
        _write_json(meta_path, meta)
        updated[s["id"]] = len(entries)
    return {"ok": True, "problems": [], "updated": updated}


def _layer_spec(task):
    """The layer task's ``cases.SPEC`` (layer class, prefix, contexts, widths, and verify when it has one)."""
    path = os.path.join(task, "cases.py")
    spec = importlib.util.spec_from_file_location("_layer_cases", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s = getattr(mod, "SPEC", None)
    if not isinstance(s, dict) or not {"target", "prefix", "contexts", "widths"} <= set(s):
        raise SystemExit(f"{path}: no SPEC with target / prefix / contexts / widths (a hand-written cases.py)")
    out = {k: s[k] for k in ("target", "prefix", "contexts", "widths")}
    if s.get("verify"):         # a task frozen with --spec-k: its target_verify sigs ({k, reqs}); a verify-only
        out["verify"] = s["verify"]     # task (widths []) has no other sigs
    return out


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def overlay_sitecustomize(stage_dir):
    path = os.path.join(stage_dir, "overlay_setup.py")
    spec = importlib.util.spec_from_file_location("_stage_overlay_setup", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SITECUSTOMIZE


def select(stage_io, stages_list, only):
    ids = [s["id"] for s in stages_list]
    want = [x for x in (only or "").split(",") if x.strip()] or ids
    unknown = [x for x in want if x not in ids]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; stages.json has {ids}")
    missing = [x for x in want if x not in stage_io]
    if missing:
        raise SystemExit(f"ref_stages.STAGE_IO has no entry for {missing}")
    return [s for s in stages_list if s["id"] in want]


def draft_version_mismatch(contract):
    """The V1 ``version_mismatch`` list of the Contract's ``draft_report.json`` (None when absent): the draft's
    one verdict per run, so AUTHORING.md does not depend on the environment the stages are built in."""
    rep = _json(os.path.join(contract, "draft_report.json"), {}) or {}
    vm = rep.get("version_mismatch") if isinstance(rep, dict) else None
    return vm if isinstance(vm, list) and vm else None


def build(task, contract, root, only=""):
    CS = _import("contract_stage")
    ts = _import("task_scaffold")
    task, contract, root = (os.path.abspath(p) for p in (task, contract, root))
    stages, ref = CS.load_contract(contract)
    stage_io = getattr(ref, "STAGE_IO", None)
    if not isinstance(stage_io, dict) or not stage_io:
        raise SystemExit(f"{contract}/ref_stages.py defines no STAGE_IO")
    chosen = select(stage_io, CS.stage_list(stages), only)
    ns = CS.load_native_sources(contract)
    layer_meta = _json(os.path.join(task, "meta.json"), {}) or {}
    if layer_meta.get("ut_mode") != "lite":
        raise SystemExit(LITE_ONLY.format(task=task, mode=layer_meta.get("ut_mode")))
    fw_name = _frameworks().name_of(layer_meta)
    _frameworks().get(fw_name)
    spec = _layer_spec(task)
    kind = layer_meta.get("layer_kind") or (stages.get("layer_kind") if isinstance(stages, dict) else "")

    os.makedirs(root, exist_ok=True)
    sha = CS.refs_sha(contract)
    vm = draft_version_mismatch(contract)
    # One native dir per refs version: rebuilding some stages (a split) leaves the pins of the others valid.
    native = os.path.join(root, NATIVE, hashlib.sha256(json.dumps(sha, sort_keys=True).encode()).hexdigest()[:12])
    shutil.rmtree(native, ignore_errors=True)
    os.makedirs(native)
    for f in NATIVE_FILES:
        shutil.copy2(os.path.join(contract, f), os.path.join(native, f))
    for f in NATIVE_LIBS:
        shutil.copy2(os.path.join(HERE, f), os.path.join(native, f))
    all_ids = [s["id"] for s in CS.stage_list(stages) if s["id"] in stage_io]
    with open(os.path.join(native, f"{NATIVE_MODULE}.py"), "w") as fh:
        fh.write(NATIVE_SRC.format(kind=kind, defs="".join(NATIVE_DEF.format(fn=slug(s), sid=s) for s in all_ids)))
    native_pins = {os.path.join(native, f): _sha(os.path.join(native, f))
                   for f in sorted(os.listdir(native)) if f.endswith((".py", ".json"))}

    built = []
    for st in chosen:
        sid = st["id"]
        d = os.path.join(root, sid)
        shutil.rmtree(d, ignore_errors=True)
        if fw_name == "vllm":
            ts.vendor(d, runtime=True)
        elif _topk_files(layer_meta, task):
            # U3: the layer task's returned-top-k harness goes with it (a build of any other layer: unchanged)
            ts.vendor(d, runtime=True, framework=fw_name, topk=True)
        else:
            ts.vendor(d, runtime=True, framework=fw_name)
        for f in STAGE_HARNESS:
            shutil.copy2(os.path.join(HERE, f), os.path.join(d, f))
        cspec = dict(spec, layer_task=task, native_dir=native, stage=sid)
        src = CASES_SRC.format(sid=sid, kind=kind, spec=json.dumps(cspec))
        if fw_name != "vllm":       # the StageCases over the framework's DecoderCases (stage_cases.stage_cases_class)
            src = src.replace("_C = sc.StageCases(_D, **SPEC)", f"_C = sc.stage_cases_class({fw_name!r})(_D, **SPEC)")
        with open(os.path.join(d, "cases.py"), "w") as fh:
            fh.write(src)
        ov = os.path.join(d, "baseline_overlay")
        with open(os.path.join(ov, "sitecustomize.py"), "w") as fh:
            fh.write(overlay_sitecustomize(d))
        _write_json(os.path.join(ov, "_overlay_manifest.json"), {
            "modules": [{"module": NATIVE_MODULE, "file": os.path.join(native, f"{NATIVE_MODULE}.py")}],
            "rebinds": [], "markers": [], "captures": []})
        outs = [o["name"] for o in st.get("outputs") or []]
        with open(os.path.join(d, "kernel_src", "mk_stage.py"), "w") as fh:
            fh.write(CANDIDATE_SRC.format(sid=sid, kind=kind, outputs=", ".join(outs)))
        target = f"{NATIVE_MODULE}:{slug(sid)}"
        meta = {k: layer_meta[k] for k in LAYER_META_KEYS if k in layer_meta}
        meta.update({
            "stage": sid, "layer_task": task, "contract": contract, "native_dir": native,
            "stage_spec": st, "target_callable": target, "baseline_callable": target,
            "candidate_bind": {"kind": "rebind", "target": target, "impl_module": "mk_stage",
                               "impl_attr": "run", "file": "kernel_src/mk_stage.py"},
            "tol": 1.0, "compare": {"form": "stage_ref64"},
            "numerics": {"per_output": dict(_import("stage_cases").output_numerics(st),
                                            **kv_write_numerics(st)),
                         "note": "errors are err / tol per output (exact outputs: differing elements); pass <= 1"},
            "require_independence": True,
        })
        _write_json(os.path.join(d, "meta.json"), meta)
        ospec = op_spec(st, layer_meta, spec["widths"], d, CS.native_sources_for(ns, stages, sid))
        tmpl = set_template(ospec, st, layer_meta, version_mismatch=vm)
        _write_json(os.path.join(d, "op_spec.json"), ospec)
        with open(os.path.join(d, "AUTHORING.md"), "w") as fh:
            fh.write(_import("stage_templates").with_section(authoring(st, ospec, kind, d), tmpl))
        extra = list(STAGE_HARNESS) + ["op_spec.json", "AUTHORING.md"] + list(native_pins) + [
            os.path.join(task, "reference_io"), os.path.join(task, "layer_weights")]
        # UT-lite: what the layer's reference is made from
        extra += [os.path.join(task, r) for r in ("ut_manifest.json", "facts", "synth_ref.py")
                  if os.path.exists(os.path.join(task, r))]
        ts.pin(d, extra=extra)
        built.append({"id": sid, "task_dir": d, "tp": int(st.get("tp") or 1), "target_callable": target,
                      "native_dir": native, "op_spec": os.path.join(d, "op_spec.json"), "built_at": time.time()})
    prev = _json(os.path.join(root, "build.json"), {}) or {}
    keep = [s for s in prev.get("stages") or []
            if prev.get("refs_sha") == sha and s["id"] not in {b["id"] for b in built}]
    result = {"ok": True, "root": root, "layer_task": task, "contract": contract, "refs_sha": sha,
              "stages": keep + built}
    _write_json(os.path.join(root, "build.json"), result)
    return result


# ---------------------------------------------------------------------------
# smoke
# ---------------------------------------------------------------------------

def _lock_cmd(layer_task):
    spec = _json(os.path.join(layer_task, "freeze_spec.json"), {}) or {}
    lock = os.environ.get("GPU_LOCK") or spec.get("gpu_lock")
    pool = os.environ.get("GPU_POOL") or spec.get("gpu_pool")
    if not lock or not pool:
        raise SystemExit("no GPU_LOCK / GPU_POOL (environment or the layer task's freeze_spec.json)")
    lock = os.path.abspath(lock)     # the unittest runs from its own workspace
    if not os.path.isfile(lock):
        raise SystemExit(f"GPU lock script not found: {lock}")
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (spec.get("env") or {}).items()})
    groups = os.environ.get("MK_TP_GROUPS") or spec.get("tp_groups")
    if groups:
        env["MK_TP_GROUPS"] = groups
    env.setdefault("GEAK_GPU_POOL_WAIT", "3600")
    return ["bash", lock, str(pool)], env


def _rank_stats(ln):
    """``(sig, {...})`` from one ``case <sig>: ... rank_ms={"baseline": [...], "current": [...]}`` line: per leg
    the median and spread (max - min, µs) over ranks; ``speedup_rank_median`` = median baseline / median current.
    The gate's speedup takes each leg's slowest rank; with a few-µs stage, one slow rank's launch jitter moves
    that by 10-30 % (P1, docs/perf_tools.md), the rank median far less. None when
    the line has no per-rank times."""
    m = re.match(r"^case (\S+): .*rank_ms=(\{.*\})\s*$", ln)
    if not m:
        return None
    try:
        rk = json.loads(m.group(2))
    except ValueError:
        return None
    out = {}
    for leg in ("baseline", "current"):
        xs = sorted(float(x) for x in (rk.get(leg) or []) if isinstance(x, (int, float)))
        if not xs:
            return None
        mid = len(xs) // 2
        med = xs[mid] if len(xs) % 2 else 0.5 * (xs[mid - 1] + xs[mid])
        out[f"{leg}_rank_median_us"] = round(med * 1e3, 3)
        out[f"{leg}_rank_spread_us"] = round((xs[-1] - xs[0]) * 1e3, 3)
    cur = out["current_rank_median_us"]
    out["speedup_rank_median"] = round(out["baseline_rank_median_us"] / cur, 4) if cur > 0 else None
    return m.group(1), out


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
            st = _rank_stats(ln)
            if st:
                r.setdefault("rank_timing", {})[st[0]] = st[1]
        elif ln.startswith("BASELINE_NOISE:"):
            try:
                r["native_err"] = json.loads(ln.split(":", 1)[1]).get("max_rel_err")
            except ValueError:
                pass
        elif ln.startswith("CORRECTNESS:"):
            r["correctness"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("GEAK_GEOMEAN_SPEEDUP:"):
            try:
                r["speedup"] = float(ln.split(":", 1)[1])
            except ValueError:
                pass
        elif "INCOMPLETE" in ln.split(":", 1)[0]:
            r["incomplete"] = ln[:600]
        elif ln.startswith(("INTEGRITY:", "GPU_GROUP:")):
            r["incomplete"] = ln[:600]
    rt = r.get("rank_timing")
    if rt:
        # reference figures next to the gate's speedup (whose semantics are unchanged): the geometric mean
        # over cases of the rank-median speedup, and the largest rank spread of either leg
        sps = [v["speedup_rank_median"] for v in rt.values() if v.get("speedup_rank_median")]
        r["speedup_rank_median"] = round(math.exp(sum(math.log(x) for x in sps) / len(sps)), 4) if sps else None
        r["rank_spread_us"] = max(max(v["baseline_rank_spread_us"], v["current_rank_spread_us"]) for v in rt.values())
    return r


def lock_timed_out(code, out):
    """gpu_lock.sh gave up waiting for the GPU (another kind held it): no verdict on the candidate."""
    return code != 0 and "CORRECTNESS:" not in out and bool(LOCK_TIMEOUT_RE.search(out))


def env_fault(code, out):
    """"lock" / "ipc" when the run died of its environment before judging the candidate, else None."""
    if code == 0 or "CORRECTNESS:" in out:
        return None
    if LOCK_TIMEOUT_RE.search(out):
        return "lock"
    if IPC_FAULT_RE.search(out):
        return "ipc"
    return None


def inspect_cause(out):
    """The child's own last error line when vLLM's model inspection failed (else None): the leg's
    tail only shows "failed to be inspected", the cause is in the "Error raised in subprocess" block."""
    if not INSPECT_FAULT_RE.search(out or ""):
        return None
    sub = out.split("Error raised in subprocess:", 1)[-1]
    errs = [ln.strip() for ln in sub.splitlines() if re.match(r"^\w+(\.\w+)*(Error|Exception)\b", ln.strip())]
    return errs[0] if errs else "see the leg log"


def _run(stage_dir, lock, env, args, log, torch_ext=None):
    """``torch_ext`` (a held smoke, no gpu_lock.sh per leg): "" = the leg's own ``<stage_dir>/.torch_ext`` as
    gpu_lock.sh would default it, a path = the one the caller had set; None = whatever ``env`` / the lock sets."""
    cmd = lock + [sys.executable, os.path.join(stage_dir, "unittest.py"), *args]
    if torch_ext is not None:
        env = dict(env, TORCH_EXTENSIONS_DIR=torch_ext or os.path.join(stage_dir, ".torch_ext"))
    # The leg runs with cwd = stage_dir (gpu_lock.sh keys its workspace on $PWD), next to a file named
    # unittest.py. On a cold vLLM modelinfos cache, vLLM inspects the model class in
    # `python -m vllm.model_executor.models.registry`, and `-m` puts the cwd first on sys.path: torch's
    # `import unittest.mock` then finds the task's unittest.py and every ModelConfig fails with "Model
    # architectures [...] failed to be inspected" (P6, docs/perf_tools.md). Safe
    # path keeps the cwd / script dir off sys.path in every python of the leg; the leg's own files are
    # loaded by path (unittest.py, mp_harness.py).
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
                           f"the TP group); rerun this smoke")
        r["no_verdict"] = True
    elif fault == "ipc":
        r["incomplete"] = (f"no verdict: hipIpcOpenMemHandle failed (invalid device pointer) in all {LOCK_TRIES} "
                           f"runs, a fault of the TP group rather than of the candidate; rerun this smoke")
        r["no_verdict"] = True
    cause = inspect_cause(p.stdout + p.stderr) if r["correctness"] is None else None
    if cause and r["incomplete"] is None:
        r["incomplete"] = (f"vLLM could not inspect the model class (ModelConfig): {cause[:300]} -- an "
                           f"environment fault of the leg, not a verdict on the candidate (log {log})")
    if r["correctness"] is None and r["incomplete"] is None:
        r["incomplete"] = (p.stdout + p.stderr)[-800:]
    return r


def no_verdict(r):
    """The run never got its GPUs: it neither passed nor failed the candidate."""
    return bool(r and r.get("no_verdict"))


def _copy(stage_dir, dst):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(stage_dir, dst, ignore=shutil.ignore_patterns("_cand_overlay", "__pycache__", "_baseline_random*"))
    return dst, _json(os.path.join(dst, "meta.json"))


def kv_write_numerics(st):
    """The extra outputs a ``kv_write`` stage is judged on (stage_cases): the slot and the rest."""
    kw = (st.get("kv_write") or st.get("state_write")) if st.get("kv") else None
    if not isinstance(kw, dict) or not isinstance(kw.get("numerics"), dict):
        return {}
    SC = _import("stage_cases")
    return {SC.KV_SLOT: kw["numerics"], SC.KV_UNTOUCHED: {"max_abs": 0.0}}


def native_copy(stage_dir, dst):
    """A copy of the stage dir whose candidate is the native stage (run with MK_STAGE_ALLOW_NATIVE=1)."""
    dst, meta = _copy(stage_dir, dst)
    with open(os.path.join(dst, "kernel_src", "mk_stage.py"), "w") as fh:
        fh.write(NATIVE_CANDIDATE_SRC.format(sid=meta["stage_spec"]["id"]))
    return dst


def wrong_copy(stage_dir, dst):
    """A copy of the stage dir whose candidate is the native stage with every output perturbed."""
    dst, meta = _copy(stage_dir, dst)
    st = meta["stage_spec"]
    per = (meta.get("numerics") or {}).get("per_output") or {}
    tols = [(per.get(o["name"]) or {}).get("tol") for o in st.get("outputs") or []]
    with open(os.path.join(dst, "kernel_src", "mk_stage.py"), "w") as fh:
        fh.write(WRONG_SRC.format(sid=st["id"], tols=tols, scale=WRONG_SCALE))
    return dst


def _median_sp(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _in_band(sp):
    return sp is not None and SPEEDUP_BAND[0] <= sp <= SPEEDUP_BAND[1]


def _biased(speedups):
    """Every timing outside the band on the same side: the legs time differently. Timings that
    disagree (one in the band, or some on each side) are the noise of a max-over-ranks time."""
    xs = [x for x in speedups if isinstance(x, (int, float))]
    return bool(xs) and (all(x > SPEEDUP_BAND[1] for x in xs) or all(x < SPEEDUP_BAND[0] for x in xs))


def _has_timing_mode(d):
    """The vendored mp_harness.py in ``d`` takes ``--timing-mode`` (S1)."""
    try:
        with open(os.path.join(d, "mp_harness.py")) as fh:
            return '"--timing-mode"' in fh.read()
    except OSError:
        return False


def smoke_stage(stage_dir, lock, env, work, torch_ext=None):
    """One stage's smoke legs (native, re-times, wrong, skip-KV), each a unittest run through ``lock`` (the per-leg
    gpu_lock.sh command; ``[]`` inside a held lease, then ``torch_ext`` as for ``_run``) -> its smoke row."""
    sid = os.path.basename(stage_dir.rstrip("/"))
    env = dict(env, MK_STAGE_ALLOW_NATIVE="1")

    def _run_leg(*args):          # the serial smoke calls _run exactly as before
        return _run(*args) if torch_ext is None else _run(*args, torch_ext=torch_ext)

    # Per-call copies: two smokes of one kind at once must not delete each other's running copy.
    ndir = native_copy(stage_dir, tempfile.mkdtemp(prefix=f"{sid}_native_", dir=work))
    # S1: native-vs-native is a stub: timed with the harness's stub mode (more interleaved pairs, interference
    # detection) when the stage's vendored harness has it; the band and the re-time / bias rules below are unchanged.
    tm = ["--timing-mode", "stub"] if _has_timing_mode(ndir) else []
    native = _run_leg(ndir, lock, env, tm, os.path.join(work, f"{sid}.native.log"))
    speedups = [native["speedup"]]
    short = native.get("native_ms") is not None and native["native_ms"] < SHORT_STAGE_MS
    # A stage's max-over-ranks time is noisy: re-time before calling the legs biased.
    while (native["correctness"] == "PASS" and not short and len(speedups) < TIMING_TRIES
           and not _in_band(_median_sp(speedups))):
        again = _run_leg(ndir, lock, env, ["--benchmark"] + tm,
                         os.path.join(work, f"{sid}.native.t{len(speedups)}.log"))
        speedups.append(again["speedup"])
    shutil.rmtree(ndir, ignore_errors=True)
    native.update(speedups=speedups, speedup=_median_sp(speedups))
    wrong = {"correctness": None, "incomplete": "skipped: the native candidate did not pass"}
    skip_kv = None
    if native["correctness"] == "PASS":
        wdir = wrong_copy(stage_dir, tempfile.mkdtemp(prefix=f"{sid}_wrong_", dir=work))
        wrong = _run_leg(wdir, lock, env, ["--correctness"], os.path.join(work, f"{sid}.wrong.log"))
        shutil.rmtree(wdir, ignore_errors=True)
        if kv_write_numerics((_json(os.path.join(stage_dir, "meta.json"), {}) or {}).get("stage_spec") or {}):
            # The native with its cache write undone: the kv_write check must reject it.
            kdir = native_copy(stage_dir, tempfile.mkdtemp(prefix=f"{sid}_skipkv_", dir=work))
            skip_kv = _run_leg(kdir, lock, dict(env, MK_STAGE_SKIP_KV_WRITE="1"), ["--correctness"],
                               os.path.join(work, f"{sid}.skip_kv_write.log"))
            shutil.rmtree(kdir, ignore_errors=True)
    return judge_stage(sid, stage_dir, native, wrong, skip_kv, speedups, short)


def judge_stage(sid, stage_dir, native, wrong, skip_kv, speedups, short):
    """The smoke row of one stage from its legs' results (the rules of ``smoke_stage``)."""
    problems, warnings = [], []
    ne = native.get("native_err")
    if native["correctness"] != "PASS" and isinstance(ne, (int, float)) and ne > 1.0:
        problems.append(f"{sid}: the native stage fails its own float64 check (worst err / tol {ne}): the stage's "
                        f"numerics are below what the native op does, or STAGE_IO computes something else "
                        f"(log {native['log']})")
    elif native["correctness"] != "PASS":
        problems.append(f"{sid}: the native candidate is not correct ({native['correctness'] or native['incomplete']})")
    sp = native["speedup"]
    if native["correctness"] == "PASS" and not _in_band(sp):
        msg = f"{sid}: native-vs-native speedup {sp} outside {list(SPEEDUP_BAND)}"
        if short and sp is not None:
            warnings.append(f"{msg} (native {native['native_ms'] * 1e3:.1f} us < {SHORT_STAGE_MS * 1e3:.0f} us: "
                            f"timing noise, not enforced)")
        elif sp is not None and not _biased(speedups):
            warnings.append(f"{msg} (timings {[round(x, 3) for x in speedups if x is not None]} disagree: "
                            f"timing noise, not enforced)")
        else:
            problems.append(msg)
    if native["correctness"] == "PASS" and wrong["correctness"] != "FAIL":
        problems.append(f"{sid}: the wrong candidate was not rejected ({wrong['correctness'] or wrong['incomplete']})")
    if skip_kv is not None and skip_kv["correctness"] != "FAIL":
        problems.append(f"{sid}: the native with its KV write skipped was not rejected "
                        f"({skip_kv['correctness'] or skip_kv['incomplete']}; log {skip_kv.get('log')}): the "
                        f"kv_write check does not see the cache")
    out = {"id": sid, "task_dir": stage_dir, "ok": not problems, "native": native, "wrong": wrong,
           "problems": problems, "warnings": warnings}
    if skip_kv is not None:
        out["skip_kv_write"] = skip_kv
    return out


def smoke(root, only="", parallel=None, share=None):
    """``parallel`` (N | "auto" | 1) and ``share`` (bool): see ``smoke_options``; both None = the environment's
    MK_SMOKE_PARALLEL / MK_SMOKE_SHARE_WEIGHTS, default "auto" / on. ``parallel`` 1 with ``share`` off is the serial
    smoke exactly as before (each leg its own gpu_lock.sh, stage after stage)."""
    root = os.path.abspath(root)
    b = _json(os.path.join(root, "build.json"))
    if not b or not b.get("stages"):
        raise SystemExit(f"{root}/build.json missing: run build first")
    want = [x for x in (only or "").split(",") if x.strip()]
    stages = [s for s in b["stages"] if not want or s["id"] in want]
    lock, env = _lock_cmd(b["layer_task"])
    work = os.path.join(root, "_smoke")
    os.makedirs(work, exist_ok=True)
    par, shr = smoke_options(parallel, share)
    mode = smoke_mode(b["layer_task"], par, shr, lock)
    sched = None
    if mode == "serial":
        rows = [dict(smoke_stage(s["task_dir"], lock, env, work), tp=s["tp"], built_at=s["built_at"]) for s in stages]
    elif mode == "gpus":
        rows, sched = smoke_gpus(stages, lock, env, work, par)
    else:
        rows, sched = smoke_held(root, b, stages, lock, env, work, par, shr)
    with open(os.path.join(work, ".smoke_json.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        b = _json(os.path.join(root, "build.json")) or b
        prev = _json(os.path.join(root, "smoke.json"), {}) or {}
        merged = {r["id"]: r for r in (prev.get("stages") or [])} if prev.get("refs_sha") == b.get("refs_sha") else {}
        merged.update({r["id"]: r for r in rows})
        result = smoke_verdict(b, merged)
        result.update(root=root, smoked_at=time.time())
        if sched is not None:
            result["schedule"] = sched
        _write_json(os.path.join(root, "smoke.json"), result)
    return result


# ---------------------------------------------------------------------------
# smoke scheduling: C (stages in parallel) and D (layer weights shared from memory)
# ---------------------------------------------------------------------------
# Every stage of a TP layer runs on ALL ranks of the layer's TP group (a tp=1 stage too: rank r replays rank r's
# inputs on its own TP shard), so a TP>1 layer's stages cannot be spread over the group's GPUs one per card. Instead
# ("held"): ONE lease of the group for the whole smoke (gpu_lock.sh <leader> tp_group_lock.py -- stage_scaffold.py
# smoke-legs, as stage_gate.py takes it for its legs, retried LOCK_TRIES times, then every stage no_verdict), and
# inside it
#   C  phase A: the correctness legs (native --correctness, wrong, skipped KV write) of up to N tp=1 stages at once
#      on the group (their own pools, ports from disjoint slices, OMP threads capped); phase B: their native timings
#      (the first and the re-times, each a --benchmark leg as smoke_stage's re-times) one after another with NOTHING
#      else alive on the group -- a co-resident leg's idle pools alone slow a ~20 us kernel by ~10 us (measured), so
#      timing never shares the GPUs; phase C: stages with tp > 1 (a cross-rank reduction), and a phase-A stage that
#      failed with a GPU out-of-memory, whole and alone (smoke_stage). The verdict rules (judge_stage) are the same.
#   D  (a live-prefix layer task) one weights holder per smoke (weights_share.py): layer L built from the checkpoint
#      once per rank and kept in GPU memory; every pool rank of every leg copies it through HIP IPC instead of
#      building its own vehicle (never a file; any miss is the vehicle, as before).
# A TP=1 layer ("gpus"): its stages do run one per GPU -- up to N stages at once, every leg through gpu_lock.sh on
# the pool as before (each takes a free GPU of its own, exclusively); no holder there.
PARALLEL_ENV = "MK_SMOKE_PARALLEL"          # N | auto | 1 (default auto)
SHARE_ENV = "MK_SMOKE_SHARE_WEIGHTS"        # 1 | 0 (default 1)
THREADS_ENV = "MK_SMOKE_RANK_THREADS"       # OMP_NUM_THREADS of the legs of a parallel smoke (default 4; unless set)
DEFAULT_RANK_THREADS = 4
HELD_ENV = "MK_STAGE_SMOKE_HELD"
CALLER_TORCH_EXT_ENV = "MK_SMOKE_CALLER_TORCH_EXT"
PORT_RANGE_ENV = "MK_PORT_RANGE"            # mp_harness.PORT_RANGE_ENV
WEIGHTS_SHARE_ENV = "MK_WEIGHTS_SHARE"      # weights_share.ENV
WEIGHTS_SHARE_REPORT_ENV = "MK_WEIGHTS_SHARE_REPORT"
HOLDER_READY_S = 1800
_OFF = ("0", "off", "false", "no", "none")


def smoke_options(parallel=None, share=None, environ=None):
    """("auto" | int >= 1, bool) from the arguments, else MK_SMOKE_PARALLEL / MK_SMOKE_SHARE_WEIGHTS, else
    ("auto", True)."""
    env = os.environ if environ is None else environ
    raw = parallel if parallel not in (None, "") else (env.get(PARALLEL_ENV) or "auto")
    raw = str(raw).strip().lower()
    if raw == "auto":
        par = "auto"
    else:
        try:
            par = int(raw)
        except ValueError:
            raise SystemExit(f"smoke --parallel / {PARALLEL_ENV}: {raw!r} is not a number or 'auto'")
        if par < 1:
            raise SystemExit(f"smoke --parallel / {PARALLEL_ENV}: {par} < 1")
    if share is None:
        share = str(env.get(SHARE_ENV, "1")).strip().lower() not in _OFF
    return par, bool(share)


def _pool_ids(lock):
    """The GPU pool of the smoke's lock command (``bash gpu_lock.sh <pool>``: GPU_POOL / freeze_spec gpu_pool)."""
    return [x for x in str(lock[-1] if lock else "").split(",") if x.strip()]


def smoke_mode(layer_task, par, share, lock):
    """"serial" (the smoke as before), "gpus" (a TP=1 layer: stages one per pool GPU) or "held" (a TP>1 layer: one
    lease of the group, C and / or D inside)."""
    tp = int((_json(os.path.join(layer_task, "meta.json"), {}) or {}).get("tp") or 1)
    if tp <= 1:
        return "gpus" if par != 1 and len(_pool_ids(lock)) > 1 else "serial"
    return "serial" if par == 1 and not share else "held"


def resolve_parallel(par, slots, n_stages, mem_cap=None):
    """The number of stages to run at once: ``par`` ("auto" = ``slots``: the GPUs of the group / pool, and at most
    ``mem_cap``), at most ``n_stages``, at least 1. An explicit N is taken as given."""
    n = slots if par == "auto" else int(par)
    if par == "auto" and mem_cap is not None:
        n = min(n, mem_cap)
    return max(1, min(int(n), max(1, n_stages)))


# One stage smoke leg holds three pools of the layer at once: MiMo full_moe TP4 peaked at ~49 GB per GPU (a leg
# alone; runs/m0_serial of <dev>/contract_speedup). "auto" runs at most as many legs at once as fit in 85 % of
# the group's free VRAM at that estimate (MK_SMOKE_LEG_VRAM_GB overrides it).
LEG_VRAM_ENV = "MK_SMOKE_LEG_VRAM_GB"
DEFAULT_LEG_VRAM_GB = 50.0
OOM_RE = re.compile(r"out of memory|OutOfMemoryError|hipErrorOutOfMemory", re.I)


def _vram_free_gb(gpus):
    """Free VRAM (GB) of the smallest of ``gpus`` (sysfs, as gpu_lock.sh reads it), None when unknown."""
    free = []
    for g in gpus:
        try:
            dev = os.path.realpath(f"/sys/class/drm/renderD{128 + 8 * int(g)}/device")
            with open(os.path.join(dev, "mem_info_vram_total")) as fh:
                tot = int(fh.read())
            with open(os.path.join(dev, "mem_info_vram_used")) as fh:
                used = int(fh.read())
            free.append((tot - used) / 1e9)
        except (OSError, ValueError):
            return None
    return min(free) if free else None


def mem_cap(gpus, environ=None):
    """How many legs fit at once in the group's free VRAM (None: unknown, no cap)."""
    env = os.environ if environ is None else environ
    try:
        per = float(env.get(LEG_VRAM_ENV) or DEFAULT_LEG_VRAM_GB)
    except ValueError:
        per = DEFAULT_LEG_VRAM_GB
    free = _vram_free_gb(gpus)
    if free is None or per <= 0:
        return None
    return max(1, int(0.85 * free // per))


def _oom_logs(work, sid):
    """The leg logs of ``sid`` in ``work`` that report a GPU out-of-memory."""
    out = []
    for f in sorted(os.listdir(work)):
        if f.startswith(f"{sid}.") and f.endswith(".log"):
            try:
                with open(os.path.join(work, f), errors="replace") as fh:
                    if OOM_RE.search(fh.read()):
                        out.append(f)
            except OSError:
                pass
    return out


def port_slices(n, environ=None):
    """``n`` disjoint "lo-hi" rendezvous port ranges inside mp_harness's default range (below the ephemeral ones)."""
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as fh:
            hi = int(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        hi = 32768
    lo = max(1024, hi - 12000)
    span = (hi - lo) // max(1, n)
    return [f"{lo + i * span}-{lo + (i + 1) * span}" for i in range(n)]


def live_prefix(layer_task):
    """A vLLM UT-lite layer task with input_source prefix: its layer-L weights are built from the checkpoint per rank
    (prefix_live.weights_for; an SGLang task's generator is prefix_live_sglang, which the holder does not serve)."""
    meta = _json(os.path.join(layer_task, "meta.json"), {}) or {}
    man = _json(os.path.join(layer_task, "ut_manifest.json"), {}) or {}
    try:
        fw = _frameworks().name_of(meta)
    except Exception:  # noqa: BLE001
        fw = None
    return (fw == "vllm" and str(meta.get("ut_mode") or "dump") == "lite" and man.get("input_source") == "prefix"
            and os.path.isfile(os.path.join(layer_task, "prefix_live.py")))


def no_verdict_row(s, why, log=None):
    """The row of a stage whose legs never got the GPUs (the lease of a held smoke failed)."""
    sid = s["id"]
    native = {"exit": None, "correctness": None, "speedup": None, "incomplete": why, "native_err": None,
              "native_ms": None, "seconds": 0.0, "log": log, "lock_waits": LOCK_TRIES, "no_verdict": True,
              "speedups": [None]}
    wrong = {"correctness": None, "incomplete": "skipped: the native candidate did not pass"}
    return dict(judge_stage(sid, s["task_dir"], native, wrong, None, [None], False), tp=s["tp"],
                built_at=s["built_at"])


def _ordered(stages, rows):
    by = {r["id"]: r for r in rows}
    return [by[s["id"]] for s in stages if s["id"] in by]


def smoke_gpus(stages, lock, env, work, par):
    """A TP=1 layer: up to N stages at once, each leg through gpu_lock.sh on the pool (its own free GPU)."""
    from concurrent.futures import ThreadPoolExecutor
    pool = _pool_ids(lock)
    n = resolve_parallel(par, len(pool), len(stages))
    slices = port_slices(n)
    slots = list(range(n))
    import threading
    mu = threading.Lock()
    t0 = time.monotonic()
    base = dict(env)
    base.setdefault("OMP_NUM_THREADS", str(os.environ.get(THREADS_ENV) or DEFAULT_RANK_THREADS))

    def one(s):
        with mu:
            slot = slots.pop(0)
        try:
            ts = time.monotonic() - t0
            row = smoke_stage(s["task_dir"], lock, dict(base, **{PORT_RANGE_ENV: slices[slot]}), work)
            return dict(row, tp=s["tp"], built_at=s["built_at"],
                        schedule={"mode": "gpus", "slot": slot, "start_s": round(ts, 1),
                                  "end_s": round(time.monotonic() - t0, 1)})
        finally:
            with mu:
                slots.append(slot)

    with ThreadPoolExecutor(n) as ex:
        rows = list(ex.map(one, stages))
    return _ordered(stages, rows), {"mode": "gpus", "parallel": n, "pool": pool,
                                    "wall_s": round(time.monotonic() - t0, 1)}


def smoke_held(root, b, stages, lock, env, work, par, share):
    """A TP>1 layer: every stage's legs under ONE lease of the group (``smoke-legs`` inside
    ``gpu_lock.sh <leader> tp_group_lock.py --``), retried LOCK_TRIES times on a lock / IPC fault."""
    layer = b["layer_task"]
    res = os.path.join(work, f".held.{os.getpid()}.json")
    log = os.path.join(work, "held.log")
    cwd = tempfile.mkdtemp(prefix="_held_", dir=work)     # gpu_lock.sh's workspace guard walks $PWD: an empty dir
    cmd = lock + [sys.executable, os.path.join(HERE, "tp_group_lock.py"), "--task", layer, "--",
                  sys.executable, os.path.abspath(__file__), "smoke-legs", "--root", root,
                  "--stages", ",".join(s["id"] for s in stages), "--parallel", str(par),
                  "--share-weights" if share else "--no-share-weights", "--out", res]
    env = dict(env, **{HELD_ENV: "1", CALLER_TORCH_EXT_ENV: os.environ.get("TORCH_EXTENSIONS_DIR", "")})
    with open(log, "w"):
        pass
    t0 = time.monotonic()
    fault = None
    try:
        for attempt in range(1, LOCK_TRIES + 1):
            if os.path.exists(res):
                os.remove(res)
            p = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)
            out = p.stdout + p.stderr
            with open(log, "a") as fh:
                fh.write(f"--- attempt {attempt}/{LOCK_TRIES}: exit {p.returncode} ---\n{out}\n")
            fault = None if os.path.exists(res) else env_fault(p.returncode or 1, out)
            if not fault:
                break
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
    sched = {"mode": "held", "lease_attempts": attempt, "wall_s": round(time.monotonic() - t0, 1), "log": log}
    if fault:
        why = (f"no verdict: the TP group lease of the smoke failed ({ENV_FAULT_NOTE[fault]}) in all {LOCK_TRIES} "
               f"tries (another job holds the TP group); rerun this smoke")
        return [no_verdict_row(s, why, log) for s in stages], dict(sched, fault=fault)
    r = _json(res) or {}
    if os.path.exists(res):
        os.remove(res)
    rows = r.get("rows") or []
    got = {x["id"] for x in rows}
    lost = [s for s in stages if s["id"] not in got]
    if lost:   # the held process died part way: those stages have no verdict (no lock fault: a real error, see log)
        rows += [no_verdict_row(s, f"no verdict: the held smoke wrote no result for this stage (exit "
                                   f"{p.returncode}; log {log})", log) for s in lost]
    return _ordered(stages, rows), dict(sched, **(r.get("schedule") or {}))


class WeightsHolder:
    """D: ``weights_share.py serve`` on every rank of the leased group (the stage dir's vendored copy, the pool ranks'
    env), stopped with ``stop`` (its exit report: payload sha256 at publish and at exit, requests served)."""

    def __init__(self, stage_dir, layer_task, work, port_slice, extra_env=None):
        self.stage_dir, self.layer_task = stage_dir, layer_task
        mh = _load_module(os.path.join(stage_dir, "mp_harness.py"), "_smoke_holder_mp_harness")
        meta = _json(os.path.join(stage_dir, "meta.json"), {}) or {}
        saved = os.environ.get(PORT_RANGE_ENV)
        os.environ[PORT_RANGE_ENV] = port_slice
        try:
            self.tp, env = mh._leg_env(meta, os.path.join(stage_dir, "baseline_overlay"))
        finally:
            if saved is None:
                os.environ.pop(PORT_RANGE_ENV, None)
            else:
                os.environ[PORT_RANGE_ENV] = saved
        self.name = f"mk_weights_{os.getpid()}_{hashlib.sha256(os.urandom(16)).hexdigest()[:8]}"
        self.ctl = tempfile.mkdtemp(prefix="weights_share_", dir=work)
        self.t0 = time.monotonic()
        self.procs = []
        for r in range(self.tp):
            renv = dict(env, RANK=str(r), LOCAL_RANK=str(r), PYTHONSAFEPATH="1", **(extra_env or {}))
            with open(os.path.join(self.ctl, f"rank{r}.log"), "w") as fh:
                self.procs.append(subprocess.Popen(
                    [sys.executable, os.path.join(stage_dir, "weights_share.py"), "serve", "--task", layer_task,
                     "--name", self.name, "--ctl", self.ctl], env=renv, cwd=self.ctl, stdin=subprocess.PIPE,
                    stdout=fh, stderr=subprocess.STDOUT, start_new_session=True, text=True))

    def wait(self, timeout=HOLDER_READY_S):
        """None when every rank is ready, else why not (the holder is then stopped)."""
        deadline = time.monotonic() + timeout
        ready = [os.path.join(self.ctl, f"rank{r}.ready.json") for r in range(self.tp)]
        while not all(os.path.exists(x) for x in ready):
            dead = [r for r, p in enumerate(self.procs) if p.poll() is not None]
            if dead or time.monotonic() > deadline:
                r = dead[0] if dead else 0
                why = (_json(os.path.join(self.ctl, f"rank{r}.failed.json"), {}) or {}).get("error") or \
                    (f"rank {r} exited {self.procs[r].returncode}" if dead else f"not ready in {timeout}s")
                tail = ""
                try:
                    with open(os.path.join(self.ctl, f"rank{r}.log")) as fh:
                        tail = fh.read()[-1500:]
                except OSError:
                    pass
                self.stop()
                return f"{why} | {tail}"
            time.sleep(0.2)
        self.ready = [_json(x, {}) for x in ready]
        self.ready_s = round(time.monotonic() - self.t0, 1)
        return None

    def stop(self, grace=120.0):
        for p in self.procs:
            if p.poll() is None:
                try:
                    p.stdin.write("exit\n")
                    p.stdin.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass
        deadline = time.monotonic() + grace
        while any(p.poll() is None for p in self.procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                p.wait()
        exits = [_json(os.path.join(self.ctl, f"rank{r}.exit.json")) for r in range(self.tp)]
        shutil.rmtree(self.ctl, ignore_errors=True)
        return exits


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _share_reports(d):
    """Per-state counts of the weights_share client reports in ``d`` (and the audit verdicts, when audited)."""
    out = {"hit": 0, "miss": 0, "why": [], "audited": 0, "audit_identical": 0, "audit_problems": []}
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return out
    for n in names:
        r = _json(os.path.join(d, n)) if n.endswith(".json") else None
        if not r:
            continue
        st = r.get("state")
        out[st] = out.get(st, 0) + 1
        if st == "miss" and r.get("why") not in out["why"]:
            out["why"].append(r.get("why"))
        a = r.get("audit")
        if a:
            out["audited"] += 1
            out["audit_identical"] += bool(a.get("identical"))
            out["audit_problems"] += [p for p in a.get("problems") or [] if p not in out["audit_problems"]][:10]
    return out


def stage_correctness(stage_dir, env, work, torch_ext=""):
    """C, phase A (stages in parallel): the legs of ``smoke_stage`` that only check correctness -- the native
    candidate with ``--correctness``, then (when it passed) the wrong candidate and the skipped KV write. No timing:
    -> {"native", "wrong", "skip_kv"} as ``smoke_stage`` has them before judging."""
    sid = os.path.basename(stage_dir.rstrip("/"))
    env = dict(env, MK_STAGE_ALLOW_NATIVE="1")
    ndir = native_copy(stage_dir, tempfile.mkdtemp(prefix=f"{sid}_native_", dir=work))
    native = _run(ndir, [], env, ["--correctness"], os.path.join(work, f"{sid}.native.log"), torch_ext=torch_ext)
    shutil.rmtree(ndir, ignore_errors=True)
    wrong = {"correctness": None, "incomplete": "skipped: the native candidate did not pass"}
    skip_kv = None
    if native["correctness"] == "PASS":
        wdir = wrong_copy(stage_dir, tempfile.mkdtemp(prefix=f"{sid}_wrong_", dir=work))
        wrong = _run(wdir, [], env, ["--correctness"], os.path.join(work, f"{sid}.wrong.log"), torch_ext=torch_ext)
        shutil.rmtree(wdir, ignore_errors=True)
        if kv_write_numerics((_json(os.path.join(stage_dir, "meta.json"), {}) or {}).get("stage_spec") or {}):
            kdir = native_copy(stage_dir, tempfile.mkdtemp(prefix=f"{sid}_skipkv_", dir=work))
            skip_kv = _run(kdir, [], dict(env, MK_STAGE_SKIP_KV_WRITE="1"), ["--correctness"],
                           os.path.join(work, f"{sid}.skip_kv_write.log"), torch_ext=torch_ext)
            shutil.rmtree(kdir, ignore_errors=True)
    return {"native": native, "wrong": wrong, "skip_kv": skip_kv}


TIMING_KEYS = ("speedup", "native_ms", "rank_timing", "speedup_rank_median", "rank_spread_us")


def stage_timing(stage_dir, env, work, part, torch_ext=""):
    """C, phase B (alone on the group, nothing else alive): the native-vs-native timings of ``smoke_stage`` -- the
    first one and the re-times while the median is out of band (same rules, up to TIMING_TRIES), each a
    ``--benchmark`` leg like smoke_stage's re-times. ``part`` is the stage's phase A result; -> its smoke row."""
    sid = os.path.basename(stage_dir.rstrip("/"))
    env = dict(env, MK_STAGE_ALLOW_NATIVE="1")
    native = dict(part["native"])
    speedups, short = [native.get("speedup")], False
    if native["correctness"] == "PASS":
        ndir = native_copy(stage_dir, tempfile.mkdtemp(prefix=f"{sid}_native_", dir=work))
        tm = ["--timing-mode", "stub"] if _has_timing_mode(ndir) else []
        speedups, legs = [], []
        while True:
            r = _run(ndir, [], env, ["--benchmark"] + tm, os.path.join(work, f"{sid}.native.t{len(speedups)}.log"),
                     torch_ext=torch_ext)
            legs.append(r)
            speedups.append(r["speedup"])
            short = legs[0].get("native_ms") is not None and legs[0]["native_ms"] < SHORT_STAGE_MS
            if short or len(speedups) >= TIMING_TRIES or _in_band(_median_sp(speedups)):
                break
        shutil.rmtree(ndir, ignore_errors=True)
        first = legs[0]
        native.update({k: first.get(k) for k in TIMING_KEYS if k in first})
        if first.get("incomplete") and native.get("incomplete") is None:
            native["incomplete"] = first["incomplete"]
        native["seconds"] = round((native.get("seconds") or 0) + sum(x.get("seconds") or 0 for x in legs), 1)
        native["timing_logs"] = [x.get("log") for x in legs]
    native.update(speedups=speedups, speedup=_median_sp(speedups))
    return judge_stage(sid, stage_dir, native, part["wrong"], part["skip_kv"], speedups, short)


def phase_a_order(stages):
    """The order phase A starts its stages in: the ones with a KV-write check (three correctness legs instead of
    two) first, else stage order -- the longest start first, so the last slot to free is not the one that took
    them last. Only when the legs run; their verdicts do not depend on it."""
    def kv(s):
        return bool(kv_write_numerics((_json(os.path.join(s["task_dir"], "meta.json"), {}) or {}).get("stage_spec")
                                      or {}))
    return sorted(stages, key=lambda s: not kv(s))


def _part_failed(part):
    """Phase A did not give the verdict a passing smoke needs (then timing is moot)."""
    sk = part.get("skip_kv")
    return (part["native"].get("correctness") != "PASS" or part["wrong"].get("correctness") != "FAIL"
            or (sk is not None and sk.get("correctness") != "FAIL"))


def _native_died(part):
    """Phase A's native leg ended WITHOUT a correctness verdict (the leg process died or a pool timed out: no
    CORRECTNESS line). Such a stage was not judged; like an out-of-memory it is smoked again whole and alone, where
    the serial rules decide (a native leg that ran and FAILED correctness is a verdict and is never re-run)."""
    nat = part.get("native") or {}
    return nat.get("correctness") is None and (nat.get("exit") not in (0, None) or bool(nat.get("incomplete")))


def _reject_leg_died(part):
    """Phase A's native leg PASSED, but a leg that has to be rejected (the wrong candidate, the skipped KV write)
    ended WITHOUT a correctness verdict and a non-zero exit (the leg process died next to its neighbours' legs: no
    CORRECTNESS line): -> (the leg's name, the leg), else None. Such a stage was not judged either; it is smoked
    again whole and alone, where the serial rules decide (alone and still no verdict: the stage fails as before).
    Not the wrong leg that was skipped because the native one did not pass (no exit code), and never a leg with a
    verdict: a wrong candidate that PASSED is a real failure and is not re-run."""
    if (part.get("native") or {}).get("correctness") != "PASS":
        return None
    for name, leg in (("wrong", part.get("wrong")), ("skip_kv_write", part.get("skip_kv"))):
        if leg and leg.get("correctness") is None and leg.get("exit") not in (0, None):
            return name, leg
    return None


def smoke_legs(root, only, par, share, out):
    """Inside the held lease (HIP_VISIBLE_DEVICES = the group): the legs of every stage, C / D as configured.
    C, N > 1: phase A runs the correctness legs (stage_correctness) of up to N tp=1 stages at once; phase B then
    times them one after another with nothing else on the group (stage_timing); phase C smokes every other stage
    (tp > 1, and a phase-A stage that failed with a GPU out-of-memory or one of whose legs ended without a verdict)
    whole and alone (smoke_stage). N = 1: every
    stage whole, one after another (smoke_stage). Writes {rows, schedule} to ``out``."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    root = os.path.abspath(root)
    b = _json(os.path.join(root, "build.json"))
    want = [x for x in (only or "").split(",") if x.strip()]
    stages = [s for s in b["stages"] if not want or s["id"] in want]
    _, env = _lock_cmd(b["layer_task"])
    for k in (HELD_ENV, PORT_RANGE_ENV, WEIGHTS_SHARE_ENV, WEIGHTS_SHARE_REPORT_ENV):
        env.pop(k, None)
    torch_ext = env.pop(CALLER_TORCH_EXT_ENV, "") or ""
    group = [x for x in env.get("HIP_VISIBLE_DEVICES", "").split(",") if x.strip()]
    work = os.path.join(root, "_smoke")
    os.makedirs(work, exist_ok=True)
    _import("stage_cases")     # before any thread (kv_write_numerics)
    t0 = time.monotonic()
    capable = [s for s in stages if int(s["tp"]) <= 1]
    cap = mem_cap(group)
    n = resolve_parallel(par, len(group), len(capable), cap)
    if n <= 1:
        capable = []
    alone = [s for s in stages if s not in capable]
    slices = port_slices(n + 2)            # n parallel slots, one for the legs run alone, one for the holder
    sched = {"parallel": n, "mem_cap": cap, "group": group, "parallel_stages": [s["id"] for s in capable],
             "alone_stages": [s["id"] for s in alone], "share": {"requested": bool(share)}}
    holder, report_dir = None, None
    if share:
        sd = stages[0]["task_dir"] if stages else ""
        if not live_prefix(b["layer_task"]):
            sched["share"]["state"] = "off: not a live-prefix (input_source prefix) vLLM layer task"
        elif not all(os.path.isfile(os.path.join(s["task_dir"], "weights_share.py")) for s in stages):
            sched["share"]["state"] = "off: stage dirs built without weights_share.py (rebuild to share)"
        else:
            try:
                holder = WeightsHolder(sd, b["layer_task"], work, slices[-1])
                why = holder.wait()
            except Exception as exc:  # noqa: BLE001  (no holder: every rank builds its own weights, as before)
                why = f"{type(exc).__name__}: {exc}"
            if why:
                sched["share"].update(state="failed", error=why[:3000])
                holder = None
            else:
                report_dir = tempfile.mkdtemp(prefix="weights_share_report_", dir=work)
                sched["share"].update(state="on", ready_s=holder.ready_s,
                                      holder=[{k: r.get(k) for k in ("nbytes", "tensors", "sha256", "seconds",
                                                                     "vehicle_seconds", "torch_reserved_gb")}
                                              for r in holder.ready])
    base = dict(env)
    if holder is not None:
        base[WEIGHTS_SHARE_ENV] = holder.name
        base[WEIGHTS_SHARE_REPORT_ENV] = report_dir
    alone_env = dict(base, **{PORT_RANGE_ENV: slices[n]})
    par_env = dict(base)
    par_env.setdefault("OMP_NUM_THREADS", str(os.environ.get(THREADS_ENV) or DEFAULT_RANK_THREADS))
    mu = threading.Lock()
    slots = list(range(n))
    parts, when = {}, {}

    def error_row(s, exc):
        return {"id": s["id"], "task_dir": s["task_dir"], "ok": False, "native": {}, "wrong": {},
                "problems": [f"{s['id']}: the smoke legs raised {type(exc).__name__}: {str(exc)[:500]}"],
                "warnings": []}

    def phase_a(s):
        with mu:
            slot = slots.pop(0)
        ta = time.monotonic() - t0
        try:
            parts[s["id"]] = stage_correctness(s["task_dir"], dict(par_env, **{PORT_RANGE_ENV: slices[slot]}), work,
                                               torch_ext)
        except Exception as exc:  # noqa: BLE001  (one stage's error never takes the other stages' verdicts)
            parts[s["id"]] = exc
        finally:
            when[s["id"]] = {"slot": slot, "correctness_s": [round(ta, 1), round(time.monotonic() - t0, 1)]}
            with mu:
                slots.append(slot)

    def whole(s, reason=None):
        ts = time.monotonic() - t0
        try:
            row = smoke_stage(s["task_dir"], [], alone_env, work, torch_ext)
        except Exception as exc:  # noqa: BLE001
            row = error_row(s, exc)
        sc = {"mode": "held", "parallel": False, "slot": n, "start_s": round(ts, 1),
              "end_s": round(time.monotonic() - t0, 1), "weights_share": holder is not None}
        if reason:
            sc["rerun_alone"] = reason[:2000]
        return dict(row, tp=s["tp"], built_at=s["built_at"], schedule=sc)

    rows, again = [], []
    try:
        if capable:
            with ThreadPoolExecutor(n) as ex:
                list(ex.map(phase_a, phase_a_order(capable)))
            sched["phase_a_s"] = round(time.monotonic() - t0, 1)
            for s in capable:                  # phase B: timings, alone, in stage order
                part = parts[s["id"]]
                if isinstance(part, Exception):
                    rows.append(dict(error_row(s, part), tp=s["tp"], built_at=s["built_at"],
                                     schedule=dict(when[s["id"]], mode="held", parallel=True)))
                    continue
                oom = _oom_logs(work, s["id"]) if _part_failed(part) else []
                if oom:
                    # judged on the memory its neighbours took, not on itself: smoked again whole and alone
                    again.append((s, f"out of memory in parallel ({', '.join(oom)}): native "
                                     f"{part['native'].get('correctness') or part['native'].get('incomplete')}"))
                    continue
                if _part_failed(part) and _native_died(part):
                    # no verdict in parallel (e.g. a stage reference whose Session.weights rebuilds the layer through
                    # prefix_live.fetch_weights next to its neighbours' legs): smoked again whole and alone
                    again.append((s, f"native leg ended without a verdict in parallel (exit "
                                     f"{part['native'].get('exit')}): {str(part['native'].get('incomplete'))[-600:]}"))
                    continue
                died = _reject_leg_died(part) if _part_failed(part) else None
                if died:
                    # the native leg passed, the leg that must be rejected died without a verdict in parallel:
                    # "not rejected" would be a verdict nobody gave -- smoked again whole and alone
                    again.append((s, f"{died[0]} leg ended without a verdict in parallel (exit "
                                     f"{died[1].get('exit')}): {str(died[1].get('incomplete'))[-600:]}"))
                    continue
                tb = time.monotonic() - t0
                try:
                    row = stage_timing(s["task_dir"], alone_env, work, part, torch_ext)
                except Exception as exc:  # noqa: BLE001
                    row = error_row(s, exc)
                rows.append(dict(row, tp=s["tp"], built_at=s["built_at"],
                                 schedule=dict(when[s["id"]], mode="held", parallel=True,
                                               timing_s=[round(tb, 1), round(time.monotonic() - t0, 1)],
                                               weights_share=holder is not None)))
            sched["phase_b_s"] = round(time.monotonic() - t0, 1)
        for s, why in again:
            rows.append(whole(s, why))
        sched["rerun_alone"] = [s["id"] for s, _ in again]
        for s in alone:
            rows.append(whole(s))
    finally:
        if holder is not None:
            exits = holder.stop()
            sched["share"].update(exit=exits, unchanged=all((x or {}).get("unchanged") for x in exits),
                                  served=sum((x or {}).get("served") or 0 for x in exits),
                                  clients=_share_reports(report_dir))
            shutil.rmtree(report_dir, ignore_errors=True)
        sched["wall_s"] = round(time.monotonic() - t0, 1)
        _write_json(out, {"rows": _ordered(stages, rows), "schedule": sched})
    return 0


def smoke_verdict(build_json, rows):
    """ok iff every built stage has a passing smoke of its current build."""
    ordered, problems, warnings = [], [], []
    for s in build_json["stages"]:
        r = rows.get(s["id"])
        if r is None or r.get("built_at") != s["built_at"]:
            problems.append(f"{s['id']}: not smoked since it was built")
            continue
        ordered.append(r)
        problems += r["problems"]
        warnings += r.get("warnings") or []
    return {"ok": not problems, "refs_sha": build_json.get("refs_sha"), "stages": ordered, "problems": problems,
            "warnings": warnings}


def _topk_files(meta, task=None):
    """``topk_out.files_for`` (U3): the returned-top-k harness files of a layer task, () for every other task."""
    spec = importlib.util.spec_from_file_location("_ss_topk_out", os.path.join(HERE, "topk_out.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.files_for(meta, task)


def stale_pins(build_json):
    """Pinned harness files of a build that differ from this checkout's ("<stage>: <file>"), the
    ones task_scaffold.vendor copies into every stage dir included."""
    ts = _import("task_scaffold")
    out = []
    for s in build_json.get("stages") or []:
        nd = s.get("native_dir") or ""
        # layer_capture.py and the shims: copied by later checkouts only; a build without them is not stale by them
        pairs = [(os.path.join(nd, f), os.path.join(HERE, f)) for f in NATIVE_LIBS
                 if f not in OPTIONAL_NATIVE_LIBS or os.path.isfile(os.path.join(nd, f))]
        own = _frameworks().of_task(s["task_dir"]).own_files
        pairs += [(os.path.join(s["task_dir"], f), os.path.join(HERE, f)) for f in STAGE_HARNESS + tuple(own)
                  if f not in OPTIONAL_HARNESS or os.path.isfile(os.path.join(s["task_dir"], f))]
        pairs += [(os.path.join(s["task_dir"], f), os.path.join(ts._E2E, f)) for f in ts.E2E_FILES]
        # U3: the returned-top-k harness, only in a stage dir that has it (OPTIONAL: other builds are not stale by it)
        pairs += [(os.path.join(s["task_dir"], f), os.path.join(HERE, f)) for f in ts.TOPK_FILES
                  if os.path.isfile(os.path.join(s["task_dir"], f))]
        for path, src in pairs:
            if not os.path.isfile(path) or _sha(path) != _sha(src):
                out.append(f"{s['id']}: {os.path.basename(path)}")
    return out


def refresh(root, force=False):
    root = os.path.abspath(root)
    b = _json(os.path.join(root, "build.json"))
    if not b or not b.get("stages"):
        return {"ok": False, "stale": [], "rebuilt": [], "problems": [f"{root}/build.json missing"], "notes": ""}
    stale = stale_pins(b)
    if not stale and not force:
        return {"ok": True, "stale": [], "rebuilt": [], "problems": [],
                "notes": "pinned harness files are current"}
    ids = [s["id"] for s in b["stages"]]
    build(b["layer_task"], b["contract"], root, ",".join(ids))
    r = smoke(root)
    return {"ok": r["ok"], "stale": stale, "rebuilt": ids, "problems": r["problems"],
            "notes": f"rebuilt and smoked {len(ids)} stage(s)" + ("" if stale else " (--force)")}


def _smoke_sched_args(p):
    p.add_argument("--parallel", default=None,
                   help=f"N | auto: stages smoked at once (default ${PARALLEL_ENV} or auto = the TP group's GPUs); "
                        "1 = one stage after another")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--share-weights", dest="share_weights", action="store_true", default=None,
                   help=f"a live-prefix layer's weights built once per smoke and shared from memory (default "
                        f"${SHARE_ENV} or on)")
    g.add_argument("--no-share-weights", dest="share_weights", action="store_false",
                   help="every pool rank builds its own layer weights from the checkpoint, as before")
    p.add_argument("--serial", action="store_true",
                   help="the smoke exactly as before C / D: = --parallel 1 --no-share-weights")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--task", required=True)
    b.add_argument("--contract", required=True)
    b.add_argument("--root", required=True)
    b.add_argument("--stages", default="")
    s = sub.add_parser("smoke")
    s.add_argument("--root", required=True)
    s.add_argument("--stages", default="")
    _smoke_sched_args(s)
    l_ = sub.add_parser("smoke-legs", help="(internal) the legs of a held smoke, inside its TP-group lease")
    l_.add_argument("--root", required=True)
    l_.add_argument("--stages", default="")
    l_.add_argument("--out", required=True)
    _smoke_sched_args(l_)
    f = sub.add_parser("refresh")
    f.add_argument("--root", required=True)
    f.add_argument("--force", action="store_true")
    n = sub.add_parser("native")
    n.add_argument("--root", required=True)
    n.add_argument("--stages", default="")
    a = ap.parse_args(argv)
    if a.cmd == "native":
        r = set_native(a.root, a.stages)
        print(json.dumps(r, indent=2, default=str))
        return 0 if r["ok"] else 1
    if a.cmd == "build":
        print(json.dumps(build(a.task, a.contract, a.root, a.stages), indent=2))
        return 0
    if a.cmd == "refresh":
        r = refresh(a.root, a.force)
        print(json.dumps(r, indent=2, default=str))
        return 0 if r["ok"] else 1
    par, shr = (1, False) if a.serial else (a.parallel, a.share_weights)
    if a.cmd == "smoke-legs":
        par, shr = smoke_options(par, shr)
        return smoke_legs(a.root, a.stages, par, shr, a.out)
    r = smoke(a.root, a.stages, par, shr)
    print(json.dumps(r, indent=2, default=str))
    sys.stderr.write(f"STAGE_SMOKE: {'PASS' if r['ok'] else 'FAIL'}\n")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
