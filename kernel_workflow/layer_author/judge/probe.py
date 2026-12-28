#!/usr/bin/env python3
"""The direct probe of Module B (DG-9, J-P3, J-P6): stage-level localisation of a whole-layer kernel.  # new: judge_specs.md §7

Moved from OLD ``kernel_workflow/layer/scripts/stage_probe.py`` (route=direct): every rank runs the candidate leg
with ``MK_PROBE=1`` once per block count (``MK_PROBE_BLOCKS`` in CONSTANTS ``PROBE_BLOCKS``), over the sequences the
**frozen task's hook** builds (``layer_hooks.probe_sequences(env, kind, phase, steps)``; OLD built them itself in
``build_sequences``:1381 / ``_build_sglang``:1505 / ``_build_sglang_verify``:1590 / ``_build_multi``:1669, now method
code ported into the task, see KUT ``layer/examples/probe_sequences/``). The judge keeps OLD's semantics: it poisons
the current slots (with the Contract's ``kv_write`` layout), records the probed ports (``mk_runtime/probe.py``) and the
pools before / after each call, and judges each stage on its own against the Contract's float64 references
(``Judge``, bodies unchanged). New: J-P3 (ports exported with their declared dtype / shape; family ``probe_hints``
carried state readable) and J-P6 (every declared phase yields single / cached / fresh -- ``tv_*`` for target_verify --
of the judge's lengths, and the fresh sequence reads its own earlier writes: the NATIVE layer is run on ``fresh``
twice, the second time with step 0's state writes poisoned; step 1's output must change).

ProbeStep contract (one element of a returned list; OLD stage_probe case format, see
``$T/scratch/mkdev2/probe_contract.md``): ``{"args": <what layer_hooks.call takes; for a KV layer a tuple whose third
element is the KV object>, "src": <captured step index or None>, "window": [{seq_len, first_block, base, n}] |
None, "mwin": {cache: [...]} (per-cache layers), "sig": str (optional)}``. KV objects (duck-typed as OLD): single
cache ``.cache/.slots/.seq_lens[/.block_size]``; per-cache ``.bufs/.tables/.slots/.seq_lens``; SGLang
``.kv_buffers/.rows/.slots/.seq_lens/.token_ids``. Settings come from CONSTANTS.json only (S-15).

Drafter phases (MKDRAFT3-G2; ``draft_extend`` / ``draft_decode`` of a mk.mt/2 drafter task, DRAFTER_DESIGN 1.5 / 6 /
11.4-11.6). What the probe calls on the task's hook module (``layer_hooks``) and what each step must carry -- the
contract a drafter capture harness provides (KUT ``examples/probe_sequences/probe_seq_draft.py`` builds the steps):

- ``probe_sequences(env, kind, phase, steps)``, kind single / cached / fresh -> the drafter sequence of that kind
  (``de_single`` / ``dd_after_de``, ``cycle_cached``, ``cycle_fresh``), recorded as ``DRAFT_PHASE_SEQS[phase]``. Each
  step is a dict with ``args`` = ``(args, kwargs, kv)`` (what ``call`` / ``call_native`` take; ``kv`` the ONE draft
  KV object of the sequence, the same object in every step, of a kind ``probe_call`` records: single cache, per
  cache, or SGLang pools), ``phase``, ``T``, ``positions``, ``prefix``, ``seq_lens``, ``select`` (extend: the rows
  r * Q + a_r - 1; decode: 0..R-1), ``src`` (None), ``sig``, ``window`` / ``mwin`` (as a target step; REQUIRED on a
  candidate step when the contract declares a kv_write layout) and ``draft`` = {seq, cycle, sub, phase, runs
  (``candidate`` iff the step's phase is a declared phase, except the extend of ``dd_after_de``: ``native``),
  accept, accept_counts [a_r], seed_from (a decode step: the index of its own cycle's extend), kv}. The judge
  re-checks all of it (``draft_seq_problems``); a sequence it cannot run as the framework would blocks the phase.
- ``call(args)``: the layer of the leg (the candidate on the probe's candidate overlay), for ``candidate`` steps,
  inside the probe sink exactly as a target step (``probe_call``: ports, KV poisoning / window, blocks).
- ``call_native(args)``: the framework's own layer (the forward the adapter rebinds, never the candidate, on every
  overlay) on the same args and KV object; returns its outputs. Every ``native`` step, and every step of the J-P6
  native leg, runs through it; it must export no probe port (else ``census``).
- ``draft_seed(step, out)``: an extend's seed as the framework's capture holds it before the row map: a [T, W]
  tensor of the facts' dtype, W = ``facts.draft.seed.width`` (== ``meta.mt.draft.seed.width``), negative entries
  only the facts' pad. Read from ``out`` (that extend's outputs, native or candidate) -- the probe applies the row
  map itself: request r of every decode step of the cycle gets row r * Q + a_r - 1 (``facts.draft.seed.row_map``
  ``last_accepted_row``, ``chain_reuse`` ``every_decode_step``; anything else blocks the phase).
- ``draft_carry(step, out)``: {``hidden_prev``, ``input_embeds``}, [T, ...] each: what the framework hands the NEXT
  draft decode step from this step's outputs, per row (native tail: complete_output + shared_head.norm; native LM
  head top-1 + embedding); the probe takes the extend's ``select`` rows, a decode step's R rows.
- ``draft_bind(step, carry)``: puts ``carry`` {``seed_topk`` [R, W] (seed reuse), ``hidden_prev`` [R, H],
  ``input_embeds`` [R, H]} into the decode step's ``args`` (in place -> None, or returns the new ``(args, kwargs,
  kv)`` on the same KV object). Called before every draft decode step, native or candidate.
A hook without one of these calls, a task without ``facts/draft.json`` seed facts, or a sequence that fails
``draft_seq_problems`` is ``blocked`` (never a pass). Judged (``draft_problems``, on top of every check a target call
gets): the candidate's seed input port (``seed_topk``) == the handed-over rows exactly (state_write, named: row 0 for
every request / the previous cycle's seed); a candidate extend's ``seed_out`` port == the index set the framework
hands over from its outputs; a native sub-step that raised / exported ports. The drafter cached / fresh sequences
enter the error-accumulation chain (``chain_seq``) as the target ones do (their candidate steps).

Stage / port phases (MKDRAFT3-G2; MKDRAFT3-LFIX B1: drafter tasks only, ``ref_lib.phase_scope_problems``): a
``phases`` key on a task that is not a drafter task is refused (blocked); on a drafter task a declaration is accepted
only when, on every phase, the applying stages still produce every layer / family output of that phase and write
every KV pool the phase writes (only the family's phase-specific ports seed_out / seed_topk may be absent). A
``stages.json`` stage (or its ``STAGE_IO`` entry) may carry
``"phases": [...]`` and an input / output port may carry its own ``"phases"`` (within its stage's): the probe then
requires and judges that stage / port only on calls of those phases (a drafter's indexer / index_scores / topk /
seed_out on draft_extend only, its seed_topk input on draft_decode only). No declaration = every phase (unchanged).
A declaration naming a phase the task does not declare, a malformed one, stages.json vs STAGE_IO disagreeing, or a
declared phase no stage applies to: blocked before any GPU leg (``contract_phase_problems``). A port exported on a
call whose phase it does not apply to: ``probe_ports`` (``phase_port_problems``; never ignored -- the kernel computes
there what the Contract says does not happen, and the probe would not judge it). A stage reference returns every
output it declares (an output that does not apply to the call's phase is not compared; its value may be None).

CLI (internal: rank processes): ``probe.py rank|run-ranks ...``; ``probe.py judge`` (CPU verdict on records).
"""
from __future__ import annotations

import argparse
import ast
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
import traceback
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
THIS = os.path.abspath(__file__)
LA = os.path.dirname(HERE)
RUNTIME_DIR = os.path.join(LA, "runtime")
C = json.load(open(os.path.join(HERE, "CONSTANTS.json")))

# from: kernel_workflow/layer/scripts/stage_probe.py:DEFAULT_STEPS:103 @044c6464 cut: values from CONSTANTS.json (S-15: no argument lowers them)
DEFAULT_STEPS, DEFAULT_REPEATS, DEFAULT_BLOCKS = C["PROBE_STEPS"], C["PROBE_REPEATS"], C["PROBE_BLOCKS"]
DEFAULT_CASES = C.get("PROBE_CASES", 2)
DEFAULT_TIMEOUT = C["PROBE_TIMEOUT_S"]
CATEGORIES = ("compile", "resources", "hang", "probe_ports", "contract", "handoff_race", "state_write",
              "stage_numerics", "error_accumulation", "census", "hollow")
FIRST_STEP = {
    "compile": "fix the build / import error first; if mk_runtime is not the shared runtime, prepare again",
    "resources": "take the stage with the largest VGPR / LDS / scratch use, read its template.md resource notes "
                 "or use smaller tiles",
    "hang": "check that the publisher of this port publishes under every block count (and every tile)",
    "probe_ports": "export every input and output port of stages.json in the MK_PROBE build "
                   "(mk_runtime/probe.py put)",
    "contract": "the stage boundary does not match the contract (a reference needs data no port carries): "
                "report it; the Contract has to change",
    "handoff_race": "check this stage's input waits and the upstream publish order (read early, published early, "
                    "two workgroups writing one tile)",
    "state_write": "check where and when the state (KV cache) is written: slot, format, scale, every step",
    "stage_numerics": "look only at this stage: its AUTHORING.md numerics rules and the backend table",
    "error_accumulation": "the numerics path differs from the deployed one (backend table); not closable by the "
                          "kernel's author alone: report to the user",
    "census": "remove the extra launches (one kernel per layer per step)",
    "hollow": "the tests do not cover this part: report to the user, do not change the tests",
}
SEQS = tuple(C["PROBE_SEQUENCES"])
VERIFY_SEQS = tuple(C["PROBE_SEQUENCES_TV"])
ALL_SEQS = SEQS + VERIFY_SEQS
FRESH_STRIDE = C["FRESH_STRIDE"]       # passed to the hook (MT fresh row offsets); the judge does not build rows
ACCUM_GROWTH = C["ACCUM_GROWTH"]       # error_accumulation: the chain error at the last stage grows by this factor
# from: kernel_workflow/layer/scripts/stage_cases.py:KV_FMT_BYTES:213 @044c6464
KV_FMT_BYTES = {"bf16": 2, "fp16": 2, "fp8_e4m3fnuz": 1, "fp8_e4m3": 1}
POISON = {"bf16": 0xFF, "fp16": 0xFF, "fp8_e4m3fnuz": 0x80, "fp8_e4m3": 0x7F}
# from: kernel_workflow/layer/scripts/stage_probe.py:FP_DTYPES:301 @044c6464
FP_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp8_e4m3fnuz": "float8_e4m3fnuz", "fp8_e4m3": "float8_e4m3fn",
             "fp8_e4m3fn": "float8_e4m3fn"}
# from: kernel_workflow/layer/scripts/stage_scaffold.py:LOCK_TIMEOUT_RE:187 @044c6464
LOCK_TIMEOUT_RE = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool"
                             r"|GPU \S+ still shows foreign work after)"
                             r"|GPU_GROUP: FAIL GPU \d+ of TP group .* (still locked after|shows foreign work)")
IPC_FAULT_RE = re.compile(r"hipIpcOpenMemHandle\b.*invalid device pointer")
ENV_FAULT_NOTE = {"lock": "GPU lock wait timed out", "ipc": "GPU IPC handle open failed"}
# new: S-16 / J-P6 -- the hook entry and the phase -> sequence names
HOOK_ENTRY = "probe_sequences"
PHASE_SEQS = {"decode": SEQS, "target_verify": VERIFY_SEQS}
# new: MKDRAFT3-G2 -- the drafter's sequences (examples/probe_sequences/probe_seq_draft.py) interleave NATIVE sub-steps
# and hand the extend's seed (and every step's recycled hidden) to the next draft decode step (``draft.runs`` /
# ``draft.seed_from``): run by draft_run_seq (see "Drafter phases" in the module docstring). Record names: one per
# (phase, kind) so a task with both phases keeps both; seq_kind maps them to single / cached / fresh.
DRAFT_EXTEND, DRAFT_DECODE = "draft_extend", "draft_decode"
DRAFT_PHASES = (DRAFT_EXTEND, DRAFT_DECODE)
DRAFT_PHASE_SEQS = {DRAFT_EXTEND: ("de_single", "de_cycle_cached", "de_cycle_fresh"),
                    DRAFT_DECODE: ("dd_after_de", "dd_cycle_cached", "dd_cycle_fresh")}
DRAFT_SEQ_KIND = {"de_single": "single", "dd_after_de": "single", "de_cycle_cached": "cached",
                  "dd_cycle_cached": "cached", "de_cycle_fresh": "fresh", "dd_cycle_fresh": "fresh"}
DRAFT_SEQS = tuple(n for p in DRAFT_PHASES for n in DRAFT_PHASE_SEQS[p])
DRAFT_HOOK_CALLS = ("call_native", "draft_seed", "draft_carry", "draft_bind")
DRAFT_CARRY_KEYS = ("hidden_prev", "input_embeds")
DRAFT_SEED_INPUT = "seed_topk"             # the family's deferred input (sglang_dsa_draft state.deferred_state)
DRAFT_SEED_OUTPUT = "seed_out"             # the extend's output port of the seed (family outputs)
DRAFT_MIN_CYCLES = 2                       # == probe_seq_draft.MIN_CYCLES: the seed refresh is exercised
DRAFT_ROW_MAPS = ("last_accepted_row",)    # == KUT ut_gates.DRAFT_ROW_MAPS: request r's seed row is r * Q + a_r - 1
DRAFT_CHAIN_REUSE = ("every_decode_step",)  # == KUT ut_gates.DRAFT_CHAIN_REUSE
NO_CALL_PROBLEM = "compile: no probe call was recorded (see the rank logs)"     # Judge.run's text (same bytes)
# new: M2-WP2 -- ref_lib (Module B's Contract judge) carries OLD contract_stage's contract readers under their OLD names
CS_NAMES = ("Session", "compare", "stage_numerics", "load_contract", "effective_stages", "name_edges",
            "kv_write_layout", "kv_elem_offsets", "phase_scope_problems")


# new: M2-WP2 (OLD `import contract_stage as CS`; the names are ref_lib's)
def _cs():
    m = sys.modules.get("ref_lib")
    if m is None:
        path = os.path.join(HERE, "ref_lib.py")
        spec = importlib.util.spec_from_file_location("ref_lib", path)
        m = importlib.util.module_from_spec(spec)
        sys.modules["ref_lib"] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop("ref_lib", None)
            raise
    missing = [n for n in CS_NAMES if not hasattr(m, n)]
    if missing:
        raise ImportError(f"probe: ref_lib lacks {missing} (OLD contract_stage names the probe judge reads)")
    return m


# new: M2-WP2 (`CS.<name>` in the moved bodies resolves through ref_lib on first use)
class _CSProxy:
    def __getattr__(self, name):
        return getattr(_cs(), name)


CS = _CSProxy()
try:                                   # ProbeSession's base (OLD contract_stage.Session); absent: judge() refuses
    _SessionBase = _cs().Session
except Exception:  # noqa: BLE001 -- a rank process never needs it; judge() raises the import error
    _SessionBase = object


# ---------------------------------------------------------------------------
# contract, ports, KV bytes, the judge of recorded calls (moved)
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/stage_probe.py:seq_kind:132 @044c6464 cut: + MKDRAFT3-G2 drafter sequence names
def seq_kind(name):
    """``single`` / ``cached`` / ``fresh`` of a sequence name (a verify sequence ``tv_<kind>``, a drafter sequence
    ``DRAFT_SEQ_KIND``); anything else as is."""
    n = str(name)
    if n in DRAFT_SEQ_KIND:                 # MKDRAFT3-G2 (no target name is a drafter name)
        return DRAFT_SEQ_KIND[n]
    return n[3:] if n in VERIFY_SEQS else n


# from: kernel_workflow/layer/scripts/stage_probe.py:_json:151 @044c6464 cut: contract_stage._json inlined (same body)
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# from: kernel_workflow/layer/scripts/stage_probe.py:_torch:160 @044c6464
def _torch():
    import torch
    return torch


# from: kernel_workflow/layer/scripts/stage_probe.py:Contract:176 @044c6464
class Contract:
    """stages.json + ref_stages.py, loaded as check-refs loads them."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.doc, self.mod = CS.load_contract(self.path)
        self.order = CS.effective_stages(self.doc)
        self.by_id = {s["id"]: s for s in self.order}
        self.io = getattr(self.mod, "STAGE_IO", None) or {}
        self.edges = CS.name_edges(self.order)          # {(consumer, input): (producer, output)}

    def ports(self, sid):
        st = self.by_id[sid]
        return ([i.get("name") for i in st.get("inputs") or []], [o.get("name") for o in st.get("outputs") or []])

    def port_spec(self, sid, name):
        st = self.by_id[sid]
        for p in (st.get("inputs") or []) + (st.get("outputs") or []):
            if p.get("name") == name:
                return p
        return {}

    def kv_stage(self):
        """The stage that writes the KV cache: the one with a kv_write declaration, else the one whose
        STAGE_IO / stages.json says kv (None when no stage sees the cache)."""
        decl = [s["id"] for s in self.order if isinstance(s.get("kv_write"), dict)]
        if decl:
            return decl[0]
        kv = [s["id"] for s in self.order if s.get("kv") or (self.io.get(s["id"]) or {}).get("kv")]
        return kv[0] if kv else None

    def kv_layout(self, sid):
        kw = (self.by_id.get(sid) or {}).get("kv_write")
        if not isinstance(kw, dict):
            return None, None
        try:
            return CS.kv_write_layout(kw), kw.get("numerics") or {}
        except ValueError:
            return None, None

    def tp_stage(self, sid):
        return int(self.by_id[sid].get("tp") or 1) > 1

    def numerics(self, sid, name):
        return CS.stage_numerics(self.by_id[sid], name)


# from: kernel_workflow/layer/scripts/stage_probe.py:port_shape:223 @044c6464
def port_shape(spec, width):
    """The declared shape of a port (``"[w,16,192]"``) at ``width``, or None."""
    s = (spec or {}).get("shape")
    if not isinstance(s, str):
        return None
    out = []
    for x in s.strip().strip("[]").split(","):
        x = x.strip()
        if not x:
            continue
        if x in ("w", "W", "width", "T", "tokens"):
            out.append(int(width))
        elif re.fullmatch(r"\d+", x):
            out.append(int(x))
        else:
            return None
    return tuple(out)


# from: kernel_workflow/layer/scripts/stage_probe.py:as_port:242 @044c6464
def as_port(t, spec, width):
    """``t`` reshaped to the declared port shape when the element counts agree (a probe build may export a
    flat buffer)."""
    shp = port_shape(spec, width)
    if shp is not None and tuple(t.shape) != shp and t.numel() == math.prod(shp):
        return t.reshape(shp)
    return t


# from: kernel_workflow/layer/scripts/stage_probe.py:port_dtype:251 @044c6464
def port_dtype(spec):
    d = str((spec or {}).get("dtype") or "").lower()
    return {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp16": "float16", "f16": "float16",
            "fp32": "float32", "f32": "float32", "int64": "int64", "int32": "int32"}.get(d)


# from: kernel_workflow/layer/scripts/stage_probe.py:ProbeSession:261 @044c6464 cut: base = ref_lib.Session (OLD contract_stage.Session), bound at import when ref_lib loads (_SessionBase)
class ProbeSession(_SessionBase):
    """``contract_stage.Session`` with extra, synthetic steps: a probe call's key maps to
    ``{rank: {"extra": ..., "args": ..., "kwargs": ..., "out": ...}}``. Weights, ranks and captured steps
    are the layer task's. A reference that reads a captured boundary of a probe call fails: on probed data
    a stage's reference may only use its inputs, its weights and the call's extra (KV window, scales)."""

    # A probe call's step index: past every captured step (a reference may take its step argument as the
    # captured step's index, e.g. ``int(i)`` in a memo tag; an index that missed this session's override would
    # raise instead of reading a captured step).
    KEY_BASE = 1 << 30

    def __init__(self, task):
        super().__init__(task)
        self.calls = {}
        self.keys = {}

    def add(self, key, per_rank):
        """Register a probe call (``key``: the judge's hashable ident) as a new synthetic step; returns its int index
        (``keys`` maps the ident to its latest index)."""
        i = self.KEY_BASE + len(self.calls)
        self.keys[key] = i
        self.calls[i] = per_rank
        return i

    def step(self, rank, i):
        if i in self.calls:
            return self.calls[i][rank]
        return super().step(rank, i)

    def boundary(self, rank, i, name, call=0):
        if i in self.calls:
            raise KeyError(f"probe call: the reference reads captured boundary {name!r}; on probed data a stage "
                           f"reference may only use its inputs, weights and the call's extra")
        return super().boundary(rank, i, name, call)


# from: kernel_workflow/layer/scripts/stage_probe.py:_elem:305 @044c6464
def _elem(fmt):
    return 1 if str(fmt).startswith("fp8") else 2


# from: kernel_workflow/layer/scripts/stage_probe.py:kv_row_offsets:309 @044c6464
def kv_row_offsets(lay, pos, head, which):
    """Element offsets inside one cache page of token ``pos`` (in the block), ``head``: K (``which="k"``,
    ``qk`` elements) or V (``v`` elements), plain or x-packed (``contract_stage.kv_elem_offsets``)."""
    return CS.kv_elem_offsets(lay, head, pos, which)


# from: kernel_workflow/layer/scripts/stage_probe.py:_int_view:315 @044c6464
def _int_view(dt):
    """The integer dtype of ``dt``'s width: elements are gathered / scattered through it (bit for bit), since some
    torch builds have no CPU index kernels for fp8 (e.g. the SGLang ROCm image's: ``index_cpu`` for
    Float8_e4m3fnuz)."""
    torch = _torch()
    return {1: torch.uint8, 2: torch.int16, 4: torch.int32}[torch.empty(0, dtype=dt).element_size()]


# from: kernel_workflow/layer/scripts/stage_probe.py:kv_read_row:323 @044c6464
def kv_read_row(page, lay, pos):
    """(K [kv_heads, qk], V [kv_heads, v]) float64 decoded from one raw uint8 page."""
    torch = _torch()
    dt = getattr(torch, FP_DTYPES[lay["kv_fmt"]])
    flat = page.contiguous().reshape(-1).view(dt).view(_int_view(dt))
    ks, vs = [], []
    for h in range(lay["kv_heads"]):
        ks.append(flat[kv_row_offsets(lay, pos, h, "k")].view(dt).double())
        if lay["v"]:
            vs.append(flat[kv_row_offsets(lay, pos, h, "v")].view(dt).double())
    K = torch.stack(ks)
    V = torch.stack(vs) if vs else torch.zeros(lay["kv_heads"], 0, dtype=torch.float64)
    return K, V


# new: MKDRAFT3-LFIX m2 (a KV row's raw bits: did a later step rewrite what the kernel wrote there?)
def kv_row_raw(page, lay, pos):
    """Token ``pos``'s K and V elements of one raw uint8 page, as their integer view (bit for bit; NaN-safe)."""
    torch = _torch()
    dt = getattr(torch, FP_DTYPES[lay["kv_fmt"]])
    flat = page.contiguous().reshape(-1).view(dt).view(_int_view(dt))
    idx = [o for h in range(lay["kv_heads"]) for w in (("k", "v") if lay["v"] else ("k",))
           for o in kv_row_offsets(lay, pos, h, w)]
    return flat[torch.tensor(idx, dtype=torch.long)].clone()


# from: kernel_workflow/layer/scripts/stage_probe.py:kv_write_row:338 @044c6464
def kv_write_row(page, lay, pos, K, V):
    """``page`` (raw uint8, modified in place) with token ``pos``'s K / V rows encoded in the cache format."""
    torch = _torch()
    dt = getattr(torch, FP_DTYPES[lay["kv_fmt"]])
    iv = _int_view(dt)
    flat = page.reshape(-1).view(dt).view(iv)
    for h in range(lay["kv_heads"]):
        flat[kv_row_offsets(lay, pos, h, "k")] = K[h].to(dt).view(iv)
        if lay["v"] and V is not None:
            flat[kv_row_offsets(lay, pos, h, "v")] = V[h].to(dt).view(iv)
    return page


# from: kernel_workflow/layer/scripts/stage_probe.py:_hash:355 @044c6464
def _hash(*ts):
    torch = _torch()
    h = hashlib.sha1()
    for t in ts:
        if torch.is_tensor(t):
            c = t.detach().contiguous().cpu()
            h.update(str((tuple(c.shape), str(c.dtype))).encode())
            h.update(c.reshape(-1).view(torch.uint8).numpy().tobytes() if c.numel() else b"")
        else:
            h.update(repr(t).encode())
    return h.hexdigest()


# from: kernel_workflow/layer/scripts/stage_probe.py:_same:368 @044c6464
def _same(a, b):
    torch = _torch()
    if not (torch.is_tensor(a) and torch.is_tensor(b)):
        return a == b
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool((a.contiguous().reshape(-1).view(torch.uint8) == b.contiguous().reshape(-1).view(torch.uint8)).all())


# from: kernel_workflow/layer/scripts/stage_probe.py:_err:377 @044c6464
def _err(got, ref, num):
    """(ok, err) as check-refs compares (``contract_stage.compare``); the kernel value takes the reference's
    shape when the element counts agree."""
    if tuple(got.shape) != tuple(ref.shape) and got.numel() == ref.numel():
        got = got.reshape(ref.shape)
    return CS.compare(got, ref, num)


# from: kernel_workflow/layer/scripts/stage_probe.py:_outs:385 @044c6464
def _outs(x, n):
    out = list(x) if isinstance(x, (tuple, list)) else [x]
    if len(out) != n:
        raise ValueError(f"ref returned {len(out)} outputs, stages.json lists {n}")
    return out


# from: kernel_workflow/layer/scripts/stage_probe.py:_extra:392 @044c6464 cut: + MKDRAFT2 J1 (_call_verify_extra)
def _extra(task_S, call, rank, kv_pages=None):
    """The probe call's ``extra`` on ``rank``: the captured extra of its source step (scales, block size,
    ...) with the KV window the kernel actually saw (or ``kv_pages``: the chain's)."""
    src = call.get("src")
    base = {}
    if src is not None:
        try:
            base = dict(task_S.extra(rank, int(src)) or {})
        except Exception:
            base = {}
    kv = call.get("kv")
    if kv and kv.get("multi"):
        # MKCORR2-1: ``kv_pages`` of a per-cache call is {cache: pages per window} (the chain's state)
        return _call_verify_extra(_extra_multi(base, kv, kv_pages if isinstance(kv_pages, dict) else None), kv)
    if kv:
        return _call_verify_extra(_window_extra(base, kv, kv_pages if kv_pages is not None else kv["pre"]), kv)
    return base


# new: MKDRAFT2 (MKTV-4 J1)
def _call_verify_extra(base, kv):
    """A vLLM verify call's batch (``kv["verify_call"]``, ``probe_call``) in the captured ``extra.verify`` record
    (``mk.vllm_tv.verify/1``), replacing the SOURCE step's: a fresh step is another batch (MKTV-4 J1). The call's
    ``prefix_lens`` / ``positions`` / ``out_cache_loc_rows`` always; ``query_start_loc`` / ``max_query_len`` /
    ``num_actual_tokens`` / a top-level ``positions`` only where the capture recorded them. The captured
    ``seq_lens_semantics`` and every other key stay; ``seq_lens`` were set by the window (P + Q). A record without
    ``verify_call`` (decode, SGLang verify: ``_verify_extra``) is returned unchanged."""
    vc = kv.get("verify_call")
    if not isinstance(vc, dict) or not isinstance(base.get("verify"), dict):
        return base
    q, pre = int(vc["q"]), [int(p) for p in vc["prefix_lens"]]
    pos = [int(x) for x in vc["positions"]]
    v = dict(base["verify"], prefix_lens=pre, positions=pos, out_cache_loc_rows=len(pos))
    for k, val in (("query_start_loc", [i * q for i in range(len(pre) + 1)]), ("max_query_len", q),
                   ("num_actual_tokens", len(pos))):
        if k in v:
            v[k] = val
    base["verify"] = v
    if "positions" in base:
        torch = _torch()
        old = base["positions"]
        base["positions"] = torch.tensor(pos, dtype=old.dtype if torch.is_tensor(old) else torch.int64)
    return base


# new: MKDRAFT2 (MKTV-4 J1 / J2)
def _q_verify_call(kv, seq_lens):
    """``(q, verify_call)`` of a vLLM verify batch (``kv.q`` > 1: the tv1 shim's VerifyKV / per-cache kv), else
    ``(None, None)``. ``seq_lens`` are the call's P + Q (vLLM, prefix_plus_q); row t of request r is at P_r + t."""
    q = int(getattr(kv, "q", 1) or 1) if kv is not None else 1
    if q <= 1 or getattr(kv, "q_per_req", None) is not None:
        return None, None
    pre = [int(L) - q for L in seq_lens]
    if min(pre, default=0) < 0:
        raise ValueError(f"verify call: seq_lens {seq_lens} shorter than Q {q}")
    return q, {"q": q, "prefix_lens": pre, "positions": [p + t for p in pre for t in range(q)]}


# from: kernel_workflow/layer/scripts/stage_probe.py:_window_extra:410 @044c6464
def _window_extra(base, kv, pages, keep=False):
    """``base`` (a captured extra, or one cache record of it) with the call's KV window: ``kv`` = {windows
    [{seq_len, first_block, n}], slots, block_size} and ``pages`` per sequence. ``keep``: the other fields of
    each captured window dict stay (per-cache records). ``kv["window_fields"]`` (per sequence, recorded by the
    probe from the live layer before the call, e.g. ``index_k_pages``: ``_sgl_window_fields``) go into each
    window dict as the capture puts them there; without ``keep`` the captured step's own per-window fields are
    dropped (they describe another sequence)."""
    torch = _torch()
    old = list(base.get("kv_window") or []) if keep else []
    wf = list(kv.get("window_fields") or [])
    base["kv_window"] = [dict(old[j] if j < len(old) and isinstance(old[j], dict) else {},
                              **(wf[j] if j < len(wf) and isinstance(wf[j], dict) else {}),
                              seq_len=int(w["seq_len"]), first_block=int(w["first_block"]), pages=p)
                         for j, (w, p) in enumerate(zip(kv["windows"], pages))]
    base["slot_mapping"] = torch.tensor(kv["slots"], dtype=torch.int64)
    base["block_size"] = int(kv["block_size"])
    # the batch the call ran, not the captured step's (a fresh step has its own seq_lens): keys a reference
    # may cross-check against the window
    old_sl = base.get("seq_lens")
    sl_dtype = old_sl.dtype if torch.is_tensor(old_sl) else torch.int32
    lens = [int(w["seq_len"]) for w in kv["windows"]]
    base["seq_lens"] = torch.tensor(lens, dtype=sl_dtype)
    base["max_seq_len"] = max(lens) if lens else 0
    # logical block -> page index inside this call's window pages (-1 before the window)
    n_logical = max(((L - 1) // int(kv["block_size"]) + 1 for L in lens), default=0)
    # a verify state window holds q state columns of one block-size-long sequence: its own logical span
    n_logical = max([n_logical] + [int(w["first_block"]) + int(w["n"]) for w in kv["windows"]])
    bt = torch.full((len(lens), n_logical), -1, dtype=torch.int32)
    for j, w in enumerate(kv["windows"]):
        f = int(w["first_block"])
        bt[j, f:f + int(w["n"])] = torch.arange(int(w["n"]), dtype=torch.int32)
    base["block_table"] = bt
    if kv.get("num_kv_splits") is not None:
        # SGLang: the batch's own split count (its triton backend sets it per batch from the seq_lens); the
        # attention reference's segment grid, not the captured step's
        base["num_kv_splits"] = kv["num_kv_splits"]
    if kv.get("q_per_req") is not None:
        _verify_extra(base, kv, lens, sl_dtype)
    return base


# from: kernel_workflow/layer/scripts/stage_probe.py:_verify_extra:451 @044c6464
def _verify_extra(base, kv, lens, sl_dtype):
    """A verify call's batch fields in the capture's verify record format (notes/PLAN_B.md §2), replacing the
    source step's (a fresh / cached step is another batch): ``kv_window[r].seq_len`` stays P_r + Q (post-write),
    the frozen fields keep the framework's values -- ``seq_lens`` = the prefixes P (SGLang ``prefix_excl_q``),
    ``positions`` [T] the tokens' positions -- and ``extra.verify`` gets this call's ``q_per_req`` /
    ``prefix_lens`` / ``positions`` / ``seq_lens_cpu`` (the captured record's semantics: including Q or not),
    ``out_cache_loc_rows`` T; its other keys (spec input class, algorithm, topk) are the capture's."""
    torch = _torch()
    q = int(kv["q_per_req"])
    pre = [int(L) - q for L in lens]
    pos = [int(x) for x in kv.get("slot_pos") or []]
    old = dict(base.get("verify") or {})
    cpu_adds_q = False
    try:
        cpu_adds_q = [int(x) for x in old.get("seq_lens_cpu") or []] == [int(p) + int(old["q_per_req"])
                                                                         for p in old.get("prefix_lens") or []] \
            and bool(old.get("prefix_lens"))
    except (KeyError, TypeError, ValueError):
        cpu_adds_q = False
    v = dict(old, q_per_req=q, draft_token_num=q, prefix_lens=pre, positions=pos, out_cache_loc_rows=len(pos),
             seq_lens_semantics=old.get("seq_lens_semantics") or "prefix_excl_q",
             seq_lens_cpu=[p + q for p in pre] if cpu_adds_q else list(pre))
    base["verify"] = v
    base["seq_lens"] = torch.tensor(pre, dtype=sl_dtype)
    old_pos = base.get("positions")
    base["positions"] = torch.tensor(pos, dtype=old_pos.dtype if torch.is_tensor(old_pos) else torch.int64)


# from: kernel_workflow/layer/scripts/stage_probe.py:_entry_slots:479 @044c6464
def _entry_slots(slots, block_size, rec):
    """The probe's token-unit compact slots (``cases_vllm.token_slots``) in the unit of the captured record: a
    compressed cache's record (``slot_unit`` entry, ``tokens_per_entry`` > 1) addresses entries."""
    tpe = int(rec.get("tokens_per_entry") or 1)
    if tpe <= 1 or rec.get("slot_unit") != "entry":
        return list(slots)
    epb = int(rec.get("entries_per_block") or (int(block_size) // tpe))
    bs = int(block_size)
    # the token at s closes its entry when (s % bs + 1) % tpe == 0 (bs is a multiple of tpe); the capture's
    # slot_mapping is PAD (-1) at every other position
    return [s if s < 0 else ((s // bs) * epb + (s % bs) // tpe if (s % bs + 1) % tpe == 0 else -1) for s in slots]


# from: kernel_workflow/layer/scripts/stage_probe.py:_extra_multi:492 @044c6464 cut: + MKCORR2-1 optional pages: the chain's carried windows replace the recorded ones
def _extra_multi(base, kv, pages=None):
    """``_extra`` of a per-cache layer's call (``kv["multi"]``): every recorded cache's window (``probe_call``:
    the pages the kernel saw), slots, block table and seq_lens set as the single-cache ``_extra`` sets them, on
    the source step's records in their own format (``layer_capture.kv_entries``): the ``kv_caches`` list (the
    other fields of each record kept), or the flat record of one cache a layer registered by its prefix (the
    replay still goes per cache). Then the step's seq_lens."""
    torch = _torch()
    caches = kv.get("caches") or {}

    def view(c, rec):
        return {"windows": c["windows"], "block_size": c["block_size"],
                "slots": _entry_slots(c["slots"], c["block_size"], rec)}

    def usable(c):
        return bool(c) and bool(c.get("windows")) and int(c.get("block_size") or 0) > 0

    ents = base.get("kv_caches")
    if isinstance(ents, list):
        new = []
        for e in ents:
            c = caches.get(e.get("key")) if isinstance(e, dict) else None
            if not usable(c):
                new.append(e)
                continue
            e2 = _window_extra(dict(e), view(c, e), (pages or {}).get(e.get("key"), c["pre"]), keep=True)
            for w in e2["kv_window"]:
                w.pop("block_ids", None)        # the server's physical ids of the captured window: not these pages
            new.append(e2)
        base["kv_caches"] = new
    elif "kv_window" in base or "block_size" in base:
        name = base.get("key", base.get("layer_name"))
        key = name if name in caches else (next(iter(caches)) if len(caches) == 1 else None)
        c = caches.get(key) if key is not None else None
        if usable(c):
            base = _window_extra(base, view(c, base), (pages or {}).get(key, c["pre"]))
    sp = kv.get("spec_decode")
    if isinstance(sp, dict):
        # a verify call: ITS num_accepted (a fresh / cached step's, not the source step's), on every record that
        # carries one (layer_capture's state-cache record)
        acc = torch.tensor(sp.get("num_accepted_tokens") or [], dtype=torch.int32)
        spec = {"q": int(sp["q"]), "num_accepted_tokens": acc}
        if isinstance(base.get("kv_caches"), list):
            base["kv_caches"] = [dict(e, spec_decode=dict(e["spec_decode"], **spec))
                                 if isinstance(e, dict) and isinstance(e.get("spec_decode"), dict) else e
                                 for e in base["kv_caches"]]
        if isinstance(base.get("spec_decode"), dict):
            base["spec_decode"] = dict(base["spec_decode"], **spec)
    lens = [int(x) for x in kv.get("seq_lens") or []]
    if lens:
        old_sl = base.get("seq_lens")
        base["seq_lens"] = torch.tensor(lens, dtype=old_sl.dtype if torch.is_tensor(old_sl) else torch.int32)
        base["max_seq_len"] = max(lens)
    return base


# from: kernel_workflow/layer/scripts/stage_probe.py:_kv_tensors:546 @044c6464
def _kv_tensors(ex):
    """The KV pages and slots a reference may read from ``ex`` (both capture formats): the memo key's part."""
    ents = ex.get("kv_caches") if isinstance(ex.get("kv_caches"), list) else [ex]
    out = []
    for e in ents:
        if isinstance(e, dict):
            # every tensor of a window (its pages and per-window caches such as index_k_pages)
            out += [v for w in e.get("kv_window") or [] if isinstance(w, dict)
                    for _, v in sorted(w.items()) if _torch().is_tensor(v)] + [e.get("slot_mapping")]
            if e.get("num_kv_splits") is not None:
                out.append(e["num_kv_splits"])
    return out


# new: MKCORR1-1 (the contract's _chain / _select rule for an index-set output, on the chain's reference)
def chain_index_selection(ref, got, stats=None):
    """The selection the chain hands on for an index-set output: per judged row (a row, or a (row, head) of a per-head
    selection) the kernel's own selection ``got`` when it passes the set judgment against the chain's reference ``ref``
    (every swap against the reference's ranking inside the candidates' bands: a near tie, the contract's _select
    adoption), else the canonical top-k of ``ref`` (``index_set_select``, k = the port's last dim). int64, shaped like
    ``got``. ValueError when ``got`` and ``ref`` are not [..., k] / [..., 3, N] of the same leading shape. ``stats`` (a dict):
    ``adopted`` += the rows where the kernel's selection differs from the canonical one and was adopted (the contract's
    REPORT['index_adopted'])."""
    torch = _torch()
    g = got.detach().cpu().to(torch.int64)
    r = ref.detach().cpu().double()
    if g.dim() < 2 or r.dim() != g.dim() + 1 or tuple(r.shape[:-2]) != tuple(g.shape[:-1]) or r.shape[-2] != 3:
        raise ValueError(f"index set {tuple(g.shape)} vs reference {tuple(r.shape)}: expected [..., k] and [..., 3, N]")
    k = int(g.shape[-1])
    g2 = g.reshape(-1, k)
    r2 = r.reshape(-1, r.shape[-2], r.shape[-1])
    sel = CS.index_set_select(r2, k)
    for t in range(sel.shape[0]):
        if torch.equal(g2[t], sel[t]):
            continue
        if CS.index_set_violations(g2[t:t + 1], r2[t:t + 1]) == 0:
            sel[t] = g2[t]
            if stats is not None:
                stats["adopted"] = stats.get("adopted", 0) + 1
    return sel.reshape(g.shape)


# from: kernel_workflow/layer/scripts/stage_probe.py:_slot_seq:560 @044c6464
def _slot_seq(kv):
    """Written row -> its sequence (request) of a call record: ``slot_seq`` (a verify call: Q rows per request,
    request-major), else the identity (a decode call: one row per sequence; records made before verify)."""
    ss = kv.get("slot_seq")
    return [int(x) for x in ss] if ss is not None else list(range(len(kv.get("slots") or [])))


# from: kernel_workflow/layer/scripts/stage_probe.py:_slot_name:567 @044c6464
def _slot_name(kv, j):
    """How a judge message names written row ``j``: ``sequence j`` (decode, as always), ``token j (sequence r,
    position p)`` (a verify call)."""
    if kv.get("slot_seq") is None:
        return f"sequence {j}"
    pos = (kv.get("slot_pos") or [None] * (j + 1))[j]
    return f"token {j} (sequence {int(kv['slot_seq'][j])}, position {pos})"


# new: MKDRAFT3-G2 (stage / port phase declarations of the Contract)
def _phase_list(v):
    """A declaration's phases as a tuple, or None when it is not a non-empty list of non-empty strings."""
    if not isinstance(v, (list, tuple)) or not v or not all(isinstance(x, str) and x for x in v):
        return None
    return tuple(v)


# new: MKDRAFT3-G2
def contract_phase_decl(contract):
    """``{sid: {"stage": phases | None, "ports": {name: phases}}}`` of the Contract's phase declarations:
    ``stages.json`` stage key ``phases`` (or ``STAGE_IO[sid]["phases"]``; both given -> they must agree, see
    ``contract_phase_problems``) and the ``phases`` key of an input / output port. ``{}`` when nothing declares one:
    every stage and port applies to every phase (the probe exactly as before). A malformed declaration is kept as
    given (``contract_phase_problems`` refuses it before anything is judged)."""
    out = {}
    for st in contract.order:
        sid = st["id"]
        io = contract.io.get(sid) if isinstance(contract.io.get(sid), dict) else {}
        sp = st.get("phases", io.get("phases"))
        ports = {p.get("name"): p.get("phases") for p in (st.get("inputs") or []) + (st.get("outputs") or [])
                 if isinstance(p, dict) and "phases" in p}
        if "phases" in st or "phases" in io or ports:
            out[sid] = {"stage": sp, "ports": ports}
    return out


# new: MKDRAFT3-G2
def stage_applies(decl, sid, phase):
    """True when stage ``sid`` applies to ``phase`` (no declaration, or no phase known: every phase)."""
    d = (decl or {}).get(sid)
    if phase is None or not d or d.get("stage") is None:
        return True
    return phase in (_phase_list(d["stage"]) or ())


# new: MKDRAFT3-G2
def ports_at(contract, decl, sid, phase):
    """``(inputs, outputs)`` of stage ``sid`` that apply to ``phase`` (contract.ports when nothing is declared)."""
    ins, outs = contract.ports(sid)
    d = (decl or {}).get(sid)
    if phase is None or not d or not d.get("ports"):
        return ins, outs

    def keep(n):
        ph = d["ports"].get(n)
        return ph is None or phase in (_phase_list(ph) or ())
    return [n for n in ins if keep(n)], [n for n in outs if keep(n)]


# new: MKDRAFT3-G2 (the phase a recorded call ran in: its drafter plan, else its sequence's name)
def call_phase(call):
    d = call.get("draft") if isinstance(call, dict) else None
    if isinstance(d, dict) and d.get("phase") in DRAFT_PHASES:
        return d["phase"]
    seq = (call or {}).get("seq")
    if seq in SEQS:
        return "decode"
    if seq in VERIFY_SEQS:
        return "target_verify"
    for ph, names in DRAFT_PHASE_SEQS.items():
        if seq in names:
            return ph
    return None


# new: MKDRAFT3-G2 (refused before anything is judged: the probe would not know which ports a call owes) + MKDRAFT3-LFIX
# B1 (ref_lib.phase_scope_problems: a declaration on a non-drafter task, or one that would hide work on a drafter task)
def contract_phase_problems(contract, phases, task_dir=None):
    """Why the Contract's phase declarations cannot be used for the task ``task`` declaring ``phases`` ([] = they
    can): a stage / port ``phases`` that is not a non-empty list of strings, names a phase the task does not declare,
    a port phase outside its stage's, stages.json and STAGE_IO disagreeing, a declared phase no stage applies to;
    then ``ref_lib.phase_scope_problems`` (the same texts as check-refs): any declaration on a task that is not a
    drafter task, and on a drafter task a declaration under which the applying stages would not produce every family
    output / write every KV pool of a phase (no ``task_dir``: refused)."""
    out = []
    decl = contract_phase_decl(contract)
    if not decl:
        return out
    task = set(phases or ())
    for st in contract.order:
        sid = st["id"]
        d = decl.get(sid)
        if not d:
            continue
        io = contract.io.get(sid) if isinstance(contract.io.get(sid), dict) else {}
        if "phases" in st and "phases" in io and _phase_list(st["phases"]) != _phase_list(io["phases"]):
            out.append(f"stage {sid}: stages.json phases {st['phases']!r} != STAGE_IO phases {io['phases']!r}")
        sp = None
        if d.get("stage") is not None:
            sp = _phase_list(d["stage"])
            if sp is None:
                out.append(f"stage {sid}: phases {d['stage']!r} is not a non-empty list of phase names")
            elif set(sp) - task:
                out.append(f"stage {sid}: phases {list(sp)} name {sorted(set(sp) - task)}, not a phase of the task "
                           f"{sorted(task)}")
        for n, pp in sorted((d.get("ports") or {}).items(), key=lambda x: str(x[0])):
            pl = _phase_list(pp)
            if pl is None:
                out.append(f"stage {sid} port {n}: phases {pp!r} is not a non-empty list of phase names")
            elif set(pl) - task:
                out.append(f"stage {sid} port {n}: phases {list(pl)} name {sorted(set(pl) - task)}, not a phase of "
                           f"the task {sorted(task)}")
            elif sp is not None and set(pl) - set(sp):
                out.append(f"stage {sid} port {n}: phases {list(pl)} outside its stage's {list(sp)}")
    if not out:
        for ph in sorted(task):
            if not any(stage_applies(decl, st["id"], ph) for st in contract.order):
                out.append(f"no stage applies to the declared phase {ph} (nothing would be judged there)")
    if not out:
        out = list(CS.phase_scope_problems(contract.order, contract.io, list(phases or ()), task_dir))
    return out


# new: MKDRAFT3-G2 (a port the probe build exported on a phase where the Contract says it does not apply)
def phase_port_problems(contract, records):
    """``probe_ports`` problems: a call exporting a port of a stage (or a port) the Contract declares for other
    phases only. The kernel then computes something on that phase the Contract says does not happen there, and the
    probe would not judge it (a phase declaration must never hide work): fail, naming the declaration."""
    decl = contract_phase_decl(contract)
    if not decl:
        return []
    out, seen = [], set()
    for cfg in (records or {}).get("configs") or []:
        for r, rec in sorted((cfg.get("ranks") or {}).items()):
            for c in rec.get("calls") or []:
                ph = call_phase(c)
                if ph is None:
                    continue
                for sid, ports in sorted((c.get("ports") or {}).items()):
                    if sid not in contract.by_id:
                        continue
                    if not stage_applies(decl, sid, ph):
                        bad = sorted(ports or {})
                        why = f"stage {sid} applies to {list(_phase_list(decl[sid]['stage']) or [])} only"
                    else:
                        ins, outs = ports_at(contract, decl, sid, ph)
                        bad = sorted(n for n in (ports or {}) if n not in ins and n not in outs
                                     and n in decl[sid].get("ports", {}))
                        why = f"those ports apply to other phases only ({ {n: decl[sid]['ports'][n] for n in bad} })"
                    if bad and (sid, ph) not in seen:
                        seen.add((sid, ph))
                        out.append(f"probe_ports: the probe build exports {[f'{sid}.{n}' for n in bad][:6]} on phase "
                                   f"{ph} (rank {r}, {c.get('seq')} step {c.get('step')}), where stages.json says "
                                   f"{why}: work the probe would not judge. Either the stage / port applies to {ph} "
                                   f"(declare it) or the build must not compute and export it there")
    return out


# new: MKCORR2-1
def _apply_carry(page_list, phys, entries):
    """``page_list`` (pages per window; page b of window j = block ``phys[j][b]``) with every entry's native bytes put
    where its mask says (later entries over earlier ones); new tensors, the recorded ones are not touched."""
    torch = _torch()
    out = []
    for j, pg in enumerate(page_list):
        pg = pg.clone()
        ids = phys[j] if j < len(phys) else []
        for e in entries:
            b = ids.index(int(e["blk"])) if int(e["blk"]) in ids else -1
            if b < 0:
                continue
            u = pg[b].contiguous().view(torch.uint8).reshape(-1).clone()
            m = e["mask"].reshape(-1).to(torch.bool)
            if m.numel() != u.numel():
                raise ValueError(f"carry of block {e['blk']}: {m.numel()} bytes vs the page's {u.numel()}")
            u[m] = e["nat"].reshape(-1)[m].to(u.device)
            pg[b] = u.view(pg.dtype).reshape(pg[b].shape)
        out.append(pg)
    return out


# new: MKCORR2-1
def carry_pages(kv, entries):
    """The pages a chain step reads (MKCORR2-1): the recorded windows with the earlier steps' native writes carried in;
    a per-cache call: {cache: pages}, else pages per window. A record without its block map (``phys``) cannot be
    carried: ValueError (the chain step is then unjudged, never silently judged on the kernel's state)."""
    if kv.get("multi"):
        res = {}
        for n, c in (kv.get("caches") or {}).items():
            mine = [e for e in entries if e["buf"] == n]
            if mine and c.get("phys") is None:
                raise ValueError(f"cache {n}: no block map (phys) in the record: the chain cannot carry its state")
            res[n] = _apply_carry(c["pre"], c.get("phys") or [], mine) if mine else c["pre"]
        return res
    mine = [e for e in entries if e["buf"] == "kv"]
    if mine and kv.get("phys") is None:
        raise ValueError("no block map (phys) in the record: the chain cannot carry the cache state")
    return _apply_carry(kv["pre"], kv.get("phys") or [], mine) if mine else kv["pre"]


# new: MKCORR2-1
def carry_window_fields(kv, entries):
    """``kv["window_fields"]`` with the earlier steps' native index-K writes carried into each ``index_k_pages``
    (review R3), or None when nothing applies. A window without its page map: ValueError (the step is unjudged)."""
    mine = [e for e in entries if e["buf"] == "index_k"]
    wf = kv.get("window_fields")
    if not mine or not wf:
        return None
    out = []
    for w in wf:
        w = dict(w)
        if "index_k_pages" in w:
            if w.get("index_k_phys") is None:
                raise ValueError("an index-K window without its page map (index_k_phys): the chain cannot carry it")
            w["index_k_pages"] = _apply_carry([w["index_k_pages"]], [w["index_k_phys"]], mine)[0]
        out.append(w)
    return out


# new: MKCORR2-1
def native_write_problems(r, kv):
    """Problems of rank ``r``'s native written-value record (``NativeWrites.check``) of one call that wrote caches:
    missing, not run, no cache compared, or a cache whose written values break the UT kv_write rule against the native
    layer's write from the same inputs and cache state."""
    nat = kv.get("native")
    if not isinstance(nat, dict):
        return [f"rank {r}: no native written-value record for this call (MKCORR2-1: every cache's written values are "
                f"judged against the native layer's)"]
    if nat.get("error"):
        return [f"rank {r}: the native written-value check did not run: {nat['error']}"]
    caches = nat.get("caches") or {}
    if not caches:
        return [f"rank {r}: the native written-value check compared no cache"]
    return [f"rank {r}: cache {n}: written values differ from the native layer's write on the same inputs and cache "
            f"state ({c.get('fmt')}: {c.get('note')})" for n, c in sorted(caches.items()) if not c.get("ok")]


# from: kernel_workflow/layer/scripts/stage_probe.py:Judge:576 @044c6464 cut: + MKDRAFT3-G2 stage / port phase declarations (a stage / port that does not apply to the call's phase is not required nor judged; none declared = every phase, as before) and the drafter sequences in the error-accumulation chain; + MKCORR2-1 the native written-value check of every cache (native_write_problems) and the chain carries every cache's state (carry_pages / carry_window_fields)
class Judge:
    """The verdict over recorded probe calls (``records``: see :func:`load_records`)."""

    def __init__(self, contract, S, meta, records):
        self.C, self.S, self.meta, self.R = contract, S, meta or {}, records
        self.cache = {}
        self.problems, self.findings, self.warnings = [], [], []
        self.first = None
        self.chain_adopted = {}      # MKCORR1-1: "blocks/seq/step/stage" -> index-set rows adopted from the kernel
        self.stage_sum = {s["id"]: {"local": {"err": 0.0, "tol": None, "ok": True, "cases": 0},
                                    "chain": {"err": 0.0, "cases": 0}} for s in self.C.order}
        self.kv_sid = self.C.kv_stage()
        self.kv_lay, self.kv_num = self.C.kv_layout(self.kv_sid) if self.kv_sid else (None, None)
        self.layer_tol = float(self.meta.get("tol") or (self.meta.get("numerics") or {}).get("layer_tol") or 0) or None
        self.ph = contract_phase_decl(contract)      # MKDRAFT3-G2: {} when no stage / port declares phases

    # -- one call -------------------------------------------------------------------------
    def _inputs(self, sid, calls, ranks, phase=None):
        """{rank: {input: tensor}} of stage ``sid`` from the probed ports; (X, missing). ``phase`` (MKDRAFT3-G2): only
        the ports that apply to it are required."""
        ins, outs = ports_at(self.C, self.ph, sid, phase)
        X, missing = {}, []
        for r in ranks:
            ports = (calls[r].get("ports") or {}).get(sid) or {}
            x = {}
            for n in ins:
                if n not in ports:
                    missing.append(f"rank {r} {sid}.{n}")
                else:
                    x[n] = as_port(ports[n], self.C.port_spec(sid, n), calls[r].get("width", 1))
            for n in outs:
                if n not in ports:
                    missing.append(f"rank {r} {sid}.{n}")
            X[r] = x
        return X, missing

    def _ref(self, sid, key, X, r, calls, chain=None):
        """The stage's reference outputs on rank ``r`` (memoised on the inputs and the KV window)."""
        torch = _torch()
        io = self.C.io.get(sid) or {}
        tp = self.C.tp_stage(sid)
        Xr = X if tp else {r: X[r]}
        kvs = []
        if sid == self.kv_sid or io.get("kv"):
            ex = self.S.step(r, key)["extra"]
            kvs = _kv_tensors(ex)
        h = _hash(sid, r, chain is not None, *[t for q in sorted(Xr) for _, t in sorted(Xr[q].items())], *kvs)
        if h not in self.cache:
            with torch.no_grad():
                self.cache[h] = _outs(io["ref"](self.S, key, Xr, r), len(self.C.ports(sid)[1]))
        return self.cache[h]

    def _kv_ref(self, sid, key, X, r):
        io = self.C.io.get(sid) or {}
        if not callable(io.get("kv_ref")):
            return None
        Xr = X if self.C.tp_stage(sid) else {r: X[r]}
        with _torch().no_grad():
            kvr = io["kv_ref"](self.S, key, Xr, r)
        if isinstance(kvr, dict):
            return kvr.get("k"), kvr.get("v")
        return kvr[0], kvr[1]

    def judge_call(self, ident, calls):
        """``calls``: {rank: call record} of one (config, sequence, step, repeat). Returns
        {stage: {"local": {...}, "missing": [...], "error": str}} plus "kv" for the KV stage."""
        ranks = sorted(calls)
        key = self.S.add(("probe",) + tuple(ident),
                         {r: {"extra": _extra(self.S, calls[r], r), "args": [], "kwargs": {}, "out": None}
                          for r in ranks})
        res = {}
        phase = call_phase(calls[ranks[0]]) if self.ph else None
        for st in self.C.order:
            sid = st["id"]
            if not stage_applies(self.ph, sid, phase):
                res[sid] = None                     # MKDRAFT3-G2: the stage does not apply to this call's phase
                continue
            X, missing = self._inputs(sid, calls, ranks, phase)
            row = {"missing": missing, "local": None, "error": None}
            res[sid] = row
            if missing:
                continue
            if not callable((self.C.io.get(sid) or {}).get("ref")):
                row["error"] = f"STAGE_IO[{sid!r}] has no callable ref"
                continue
            worst = {"err": 0.0, "ok": True, "tol": None, "rank": None, "port": None}
            try:
                outs_at = ports_at(self.C, self.ph, sid, phase)[1]
                for r in ranks:
                    ref = self._ref(sid, key, X, r, calls)
                    for name, rv in zip(self.C.ports(sid)[1], ref):
                        if name not in outs_at:
                            continue                # MKDRAFT3-G2: an output port that does not apply to the phase
                        got = as_port(calls[r]["ports"][sid][name], self.C.port_spec(sid, name), calls[r].get("width", 1))
                        num = self.C.numerics(sid, name)
                        ok, err = _err(got, rv, num)
                        tol = num.get("tol", num.get("max_abs"))
                        if (not ok and worst["ok"]) or (ok == worst["ok"] and err >= worst["err"]):
                            worst = {"err": err, "ok": ok, "tol": tol, "rank": r, "port": name}
            except Exception as exc:  # the contract's code on probed data
                row["error"] = f"{type(exc).__name__}: {exc}"
                continue
            row["local"] = worst
            if sid == self.kv_sid:
                row["kv"] = self.judge_kv(sid, key, X, calls)
        # MKCORR2-1: a call that wrote caches is judged on them even when no stage of the contract says kv
        if self.kv_sid is None and self.C.order and any(calls[r].get("kv") for r in ranks):
            # review R4: on the last stage that applies to the call's phase and was judged
            last = next((res[st["id"]] for st in reversed(self.C.order)
                         if res.get(st["id"]) is not None and res[st["id"]].get("local") is not None), None)
            if last is not None:
                last["kv"] = self.judge_kv(None, key, {}, calls)
        return res

    def judge_kv(self, sid, key, X, calls):
        """The state write of one call: only the slot blocks changed, every slot written, and (with a
        kv_write layout and kv_ref) the written rows against kv_ref."""
        torch = _torch()
        out = {"ok": True, "problems": [], "err": None, "tol": None}
        for r in sorted(calls):
            kv = calls[r].get("kv")
            if not kv:
                continue
            if not isinstance(calls[r].get("draft"), dict):
                out["problems"] += native_write_problems(r, kv)        # MKCORR2-1
            if kv.get("multi"):
                # several caches (no kv_write form, so no kv_ref rows): each cache's blocks other than the
                # ones holding the current tokens' slots must not change
                for n, c in sorted((kv.get("caches") or {}).items()):
                    if c.get("outside_changed"):
                        out["problems"].append(f"rank {r}: cache {n}: {c['outside_changed']} blocks changed outside "
                                               f"the current tokens' blocks")
                    # a fresh step of a cache with one entry per token must write its slot (a compressed cache
                    # writes only where a token closes an entry: not checked here)
                    # a verify step writes every state column of its requests (one per token)
                    if seq_kind(calls[r].get("seq")) == "fresh" and c.get("columns_changed") is not None:
                        for b, ch in zip(c.get("state_columns") or [], c["columns_changed"]):
                            if not ch:
                                out["problems"].append(f"rank {r}: cache {n}: verify state column block {b} was not "
                                                       f"written (a fresh step, unchanged by the call)")
                    if seq_kind(calls[r].get("seq")) == "fresh" and int(c.get("tokens_per_entry") or 1) == 1:
                        for j, ch in enumerate(c.get("slot_changed") or []):
                            if not ch:
                                out["problems"].append(f"rank {r}: cache {n}: sequence {j}'s slot {c['slots'][j]} block "
                                                       f"was not written (a fresh step, unchanged by the call)")
                    elif not c.get("checked"):
                        out.setdefault("unchecked", [])
                        if n not in out["unchecked"]:
                            out["unchecked"].append(n)   # no slot mapping / a PAD slot: not covered here
                continue
            if kv.get("outside_changed"):
                out["problems"].append(f"rank {r}: {kv['outside_changed']} cache bytes changed outside the "
                                       f"current tokens' blocks")
            for j, ch in enumerate(kv.get("slot_changed") or []):
                if ch:
                    continue
                if kv.get("poisoned"):
                    out["problems"].append(f"rank {r}: {_slot_name(kv, j)}'s slot {kv['slots'][j]} was not written (its "
                                           f"K / V rows still hold the NaN the probe put there)")
                elif seq_kind(calls[r].get("seq")) == "fresh":
                    out["problems"].append(f"rank {r}: {_slot_name(kv, j)}'s slot {kv['slots'][j]} block was not "
                                           f"written (an empty cache, unchanged by the call)")
            if self.kv_lay is None:
                continue
            try:
                ref = self._kv_ref(sid, key, X, r)
            except Exception as exc:
                out["problems"].append(f"rank {r}: kv_ref failed on probed inputs ({type(exc).__name__}: {exc})")
                continue
            if ref is None:
                continue
            bs = int(kv["block_size"])
            plo = kv.get("page_layout") or self.kv_lay     # SGLang: the probe's vLLM-shaped pages (sgl_page_layout)
            for j, page in enumerate(kv.get("post_slot") or []):
                K, V = kv_read_row(page, plo, int(kv["slots"][j]) % bs)
                tol = float((self.kv_num or {}).get("tol") or 0)
                for name, got, want in (("K", K, ref[0][j]), ("V", V, ref[1][j] if ref[1] is not None else None)):
                    if want is None or not torch.is_tensor(want) or want.numel() == 0:
                        continue
                    ok, err = CS.compare(got.reshape(want.shape).float(), want, {"tol": tol})
                    out["err"] = max(out["err"] or 0.0, err)
                    out["tol"] = tol
                    if not ok:
                        out["problems"].append(f"rank {r}: written {name} of {_slot_name(kv, j)} (slot "
                                               f"{kv['slots'][j]}) differs from kv_ref: max_rel_err {err:.4g} > tol {tol}")
        out["ok"] = not out["problems"]
        return out

    # -- chain ----------------------------------------------------------------------------
    def chain_seq(self, cfg, seq, steps):
        """Chain errors of one sequence (repeat 0): {step: {stage: err}}; the chain's KV writes of earlier
        steps replace the kernel's in the window the chain's attention reads. MKDRAFT3-LFIX m2: on a drafter call a
        chain write replaces a row only while that row still holds what the kernel wrote there (a later step -- a
        native draft_extend of the next cycle, rewriting the rows after the accepted ones -- may have rewritten it:
        the replay then uses the KV state the step actually reads, and the write is dropped)."""
        torch = _torch()
        out = {}
        writes = {}            # rank -> [(sequence, logical block, pos, K, V[, the kernel's raw row (drafter)])]
        carried = {}           # MKCORR2-1: rank -> [native carry entries of the earlier steps, in step order]
        kv_ref_carry = self.kv_lay is not None and callable((self.C.io.get(self.kv_sid) or {}).get("kv_ref"))
        for k in sorted(steps):
            calls = steps[k]
            ranks = sorted(calls)
            vals = {r: {} for r in ranks}           # (sid, output) -> chain value (port dtype)
            pages = {}
            xcall = {r: calls[r] for r in ranks}    # the call record _extra reads (SGLang: index-K windows carried)
            for r in ranks:
                kv = calls[r].get("kv")
                if kv and not isinstance(calls[r].get("draft"), dict) and not kv.get("multi"):
                    try:                            # MKCORR2-1 (review R3): the SGLang index-K pages, whatever carries K / V
                        wf = carry_window_fields(kv, carried.get(r, []))
                        if wf is not None:
                            xcall[r] = dict(calls[r], kv=dict(kv, window_fields=wf))
                    except Exception as exc:
                        pages[r] = exc
                        continue
                if kv and not isinstance(calls[r].get("draft"), dict) and (kv.get("multi") or not kv_ref_carry):
                    # MKCORR2-1: every cache the kv_ref rows below do not carry: the native layer's written bytes of
                    # the earlier steps replace the kernel's in this step's windows (the reference state)
                    try:
                        pages[r] = carry_pages(kv, carried.get(r, []))
                    except Exception as exc:
                        pages[r] = exc
                    continue
                if kv and not kv.get("multi") and self.kv_lay is not None:
                    pg = [p.clone() for p in kv["pre"]]
                    plo = kv.get("page_layout") or self.kv_lay
                    wins = kv.get("windows") or []
                    keep = []
                    for w_ in writes.get(r, []):
                        j, blk, pos, K, V = w_[:5]
                        if j >= len(pg) or j >= len(wins):
                            keep.append(w_)
                            continue
                        # the window of THIS step (a sliding window at block size 1 starts one row later every step)
                        b = blk - int(wins[j]["first_block"])
                        if 0 <= b < pg[j].shape[0]:
                            if len(w_) > 5 and w_[5] is not None and \
                                    not torch.equal(kv_row_raw(pg[j][b], plo, pos), w_[5]):
                                continue            # MKDRAFT3-LFIX m2: rewritten since: the step reads that
                            kv_write_row(pg[j][b], plo, pos, K, V)
                        keep.append(w_)
                    writes[r] = keep
                    pages[r] = pg
            bad = next((p_ for p_ in pages.values() if isinstance(p_, Exception)), None)
            if bad is not None:                 # MKCORR2-1: the state cannot be carried: the step is unjudged (a finding)
                self.warnings.append(f"chain {cfg}/{seq} step {k}: {type(bad).__name__}: {bad}")
                out[k] = {self.C.order[0]["id"]: None} if self.C.order else {}
                for r in ranks:                 # review R2: its native writes still reach the later steps
                    nat = (calls[r].get("kv") or {}).get("native")
                    if isinstance(nat, dict):
                        carried.setdefault(r, []).extend(nat.get("carry") or [])
                continue
            key = self.S.add(("chain", cfg, seq, k),
                             {r: {"extra": _extra(self.S, xcall[r], r, pages.get(r)), "args": [], "kwargs": {},
                                  "out": None} for r in ranks})
            errs = {}
            phase = call_phase(calls[ranks[0]]) if self.ph else None
            for st in self.C.order:
                sid = st["id"]
                if not stage_applies(self.ph, sid, phase):
                    continue                        # MKDRAFT3-G2: not this step's phase
                ins, outs = ports_at(self.C, self.ph, sid, phase)
                X = {}
                try:
                    for r in ranks:
                        X[r] = {}
                        for n in ins:
                            e = self.C.edges.get((sid, n))
                            if e is not None and e in vals[r]:
                                X[r][n] = vals[r][e]
                            else:
                                X[r][n] = as_port(calls[r]["ports"][sid][n], self.C.port_spec(sid, n),
                                                  calls[r].get("width", 1))
                    worst = 0.0
                    for r in ranks:
                        ref = self._ref(sid, key, X, r, calls, chain=True)
                        for name, rv in zip(self.C.ports(sid)[1], ref):
                            if name not in outs:
                                continue            # MKDRAFT3-G2: an output port that does not apply to the phase
                            spec = self.C.port_spec(sid, name)
                            dt = port_dtype(spec)
                            got = as_port(calls[r]["ports"][sid][name], spec, calls[r].get("width", 1))
                            num = self.C.numerics(sid, name)
                            if num.get("index_set"):
                                # MKCORR1-1: the stages after an index set read a selection, never its [rows, 3, N]
                                # judgment reference cast to the port dtype (scores read as indices)
                                st_ = self.chain_adopted.setdefault(f"{cfg}/{seq}/{k}/{sid}", {})
                                sel = chain_index_selection(rv, got, st_)
                                vals[r][(sid, name)] = sel.to(getattr(torch, dt)) if dt else sel
                            else:
                                vals[r][(sid, name)] = rv.to(getattr(torch, dt)) if dt else rv
                            _, err = _err(got, rv, num)
                            worst = max(worst, err) if math.isfinite(err) else float("inf")
                    errs[sid] = worst
                    if sid == self.kv_sid and self.kv_lay is not None:
                        for r in ranks:
                            kv = calls[r].get("kv")
                            ref = self._kv_ref(sid, key, X, r) if kv and not kv.get("multi") else None
                            if ref is None:
                                continue
                            bs = int(kv["block_size"])
                            seqof = _slot_seq(kv)
                            drafter = isinstance(calls[r].get("draft"), dict)       # MKDRAFT3-LFIX m2
                            plo = kv.get("page_layout") or self.kv_lay
                            post = kv.get("post_slot") or []
                            for j, slot in enumerate(kv["slots"]):
                                sq = seqof[j]                  # the sequence (request) of written row j
                                w = kv["windows"][sq]
                                blk = int(slot) // bs - int(w["base"]) + int(w["first_block"])     # logical block
                                wr = (sq, blk, int(slot) % bs, ref[0][j], ref[1][j] if ref[1] is not None else None)
                                if drafter:
                                    wr += (kv_row_raw(post[j], plo, int(slot) % bs) if j < len(post) else None,)
                                writes.setdefault(r, []).append(wr)
                except Exception as exc:
                    errs[sid] = None
                    self.warnings.append(f"chain {cfg}/{seq} step {k} stage {sid}: {type(exc).__name__}: {exc}")
                    break
            for r in ranks:                          # MKCORR2-1: this step's native writes, for the later steps
                nat = (calls[r].get("kv") or {}).get("native")
                if isinstance(nat, dict):
                    carried.setdefault(r, []).extend(nat.get("carry") or [])
            out[k] = errs
        return out

    # -- everything -------------------------------------------------------------------------
    def run(self):
        R = self.R
        configs = R.get("configs") or []
        detail = {"configs": []}
        setup_fail, hang, missing, contract_err = [], [], [], []
        local_fail = []          # (blocks, seq, step, repeat, sid, info)
        kv_fail = []
        race = []
        blocks_ignored = []      # (requested, ran, rank)
        for cfg in configs:
            b = str(cfg["blocks"])
            cd = {"blocks": b, "calls": 0, "ranks": {}}
            detail["configs"].append(cd)
            for r, rec in sorted((cfg.get("ranks") or {}).items()):
                cd["ranks"][r] = {"exit": rec.get("exit"), "log": rec.get("log"), "calls": len(rec.get("calls") or []),
                                  "error": rec.get("error")}
                if rec.get("timed_out"):
                    hang.append({"blocks": b, "rank": r, "text": f"wall clock ran out (rank {r}, blocks {b})"})
                elif rec.get("error") or rec.get("exit") not in (None, 0):
                    # a rank that died after some calls (a memory fault at a later step, a failed save) leaves
                    # the rest unjudged: a failure, never a pass on partial coverage
                    n = len(rec.get("calls") or [])
                    setup_fail.append((b, r, rec.get("error") or f"rank {r} exited {rec.get('exit')} after {n} recorded "
                                                                 f"call(s) (log {rec.get('log')})"))
            calls = group_calls(cfg)
            for ident, per_rank in sorted(calls.items()):
                seq, step, rep = ident
                for r, c in per_rank.items():
                    if c.get("exception") and not c.get("error_word"):
                        setup_fail.append((b, r, f"{seq} step {step}: {c['exception']}"))
                    if c.get("error_word"):
                        tr = translate(c["error_word"], c.get("sites"))
                        if tr:
                            hang.append(dict(tr, blocks=b, seq=seq, step=step, repeat=rep,
                                             root=self.hang_root(c, r)))
                for r, c in per_rank.items():
                    ran = (c.get("info") or {}).get("blocks")
                    if b != "all" and (ran is None or str(ran) != b):
                        blocks_ignored.append((b, ran, r))
                if any(c.get("error_word") or c.get("exception") for c in per_rank.values()):
                    continue
                if len(per_rank) < int(R.get("tp") or len(per_rank)):
                    missing_ranks = sorted(set(range(int(R.get("tp")))) - set(per_rank))
                    setup_fail.append((b, missing_ranks[0] if missing_ranks else None,
                                       f"{seq} step {step} repeat {rep}: no record from rank(s) {missing_ranks}"))
                    continue
                cd["calls"] += 1
                res = self.judge_call((b, seq, step, rep), per_rank)
                for st in self.C.order:
                    sid = st["id"]
                    row = res[sid]
                    if row is None:                 # MKDRAFT3-G2: not this call's phase
                        continue
                    if row["missing"]:
                        missing.append((sid, row["missing"]))
                        continue
                    if row["error"]:
                        contract_err.append((sid, row["error"]))
                        continue
                    loc = row["local"]
                    s = self.stage_sum[sid]["local"]
                    s["cases"] += 1
                    s["tol"] = loc["tol"] if s["tol"] is None else s["tol"]
                    if not loc["ok"]:
                        s["ok"] = False
                        local_fail.append((b, seq, step, rep, sid, loc))
                    if math.isfinite(loc["err"]) and loc["err"] > s["err"] or not math.isfinite(loc["err"]):
                        s["err"] = loc["err"]
                    if row.get("kv") and not row["kv"]["ok"]:
                        kv_fail.append((b, seq, step, rep, sid, row["kv"]))
            race += self.determinism(b, calls)
            # chain, repeat 0 of the multi-step sequences
            for seq in [x for x in ALL_SEQS + DRAFT_SEQS if seq_kind(x) in ("cached", "fresh")]:
                steps = {ident[1]: pr for ident, pr in calls.items() if ident[0] == seq and ident[2] == 0
                         and not any(c.get("error_word") or c.get("exception") for c in pr.values())}
                if not steps or missing or contract_err:
                    continue
                ch = self.chain_seq(b, seq, steps)
                cd.setdefault("chain", {})[seq] = ch
                if seq in DRAFT_SEQS:                   # MKDRAFT3-LFIX m2: the growth series per phase
                    cd.setdefault("chain_phase", {})[seq] = {
                        k: call_phase(next(iter(pr.values()))) for k, pr in steps.items()}
                for errs in ch.values():
                    for sid, e in errs.items():
                        if e is not None:
                            c = self.stage_sum[sid]["chain"]
                            c["cases"] += 1
                            c["err"] = max(c["err"], e) if math.isfinite(e) else float("inf")
        cat, first = self.classify(configs, setup_fail, hang, missing, contract_err, local_fail, kv_fail, race,
                                   blocks_ignored)
        self.accumulation(detail)
        ok = cat is None
        if not configs or not any(cd["calls"] for cd in detail["configs"]) and ok:
            ok, cat = False, cat or "compile"
            if not self.problems:
                self.problems.append("compile: no probe call was recorded (see the rank logs)")
        return {"ok": ok, "category": cat, "first_failure": first, "first_step": FIRST_STEP.get(cat) if cat else None,
                "stages": self.stage_sum, "problems": self.problems, "findings": self.findings,
                "warnings": self.warnings[:20], "detail": detail,
                "chain_adopted": {k: v.get("adopted", 0) for k, v in self.chain_adopted.items()}}

    def determinism(self, b, calls):
        """Repeats of one (sequence, step) should agree bit for bit: the first stage (layer order) whose
        output differs between repeats (its inputs are then identical: every earlier output agreed)."""
        out = []
        by = {}
        for (seq, step, rep), pr in calls.items():
            by.setdefault((seq, step), {})[rep] = pr
        for (seq, step), reps in sorted(by.items()):
            if len(reps) < 2:
                continue
            r0 = reps[min(reps)]
            for rep, pr in sorted(reps.items()):
                if rep == min(reps):
                    continue
                hit = None
                for st in self.C.order:
                    sid = st["id"]
                    for name in self.C.ports(sid)[1]:
                        for r in pr:
                            a = ((r0.get(r) or {}).get("ports") or {}).get(sid, {}).get(name)
                            c = ((pr.get(r) or {}).get("ports") or {}).get(sid, {}).get(name)
                            if a is not None and c is not None and not _same(a, c):
                                hit = (sid, name, r)
                                break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    out.append({"blocks": b, "seq": seq, "step": step, "repeat": rep, "stage": hit[0],
                                "port": hit[1], "rank": hit[2]})
                    break
        return out

    def hang_root(self, call, rank):
        """The most upstream port (layer order of its producer) with tiles never published in a call that
        timed out (``probe.note(unpublished={"stage.port": [tiles]})``), with its consumers; None without."""
        un = (call.get("info") or {}).get("unpublished") or {}
        if not un:
            return None
        pos = {s["id"]: k for k, s in enumerate(self.C.order)}
        key = min(un, key=lambda k: (pos.get(str(k).split(".", 1)[0], len(pos)), str(k)))
        cons = []
        for ent in (call.get("sites") or {}).values():
            if ent.get("producer") == key:
                cons += list(ent.get("consumers") or []) or ([f"{ent['stage']}.{ent['port']}"] if ent.get("stage") else [])
        sid, _, port = str(key).partition(".")
        return {"producer": key, "stage": sid, "port": port, "tiles": list(un[key])[:16], "rank": rank,
                "consumers": sorted(set(cons))}

    def _first_stage(self, rows):
        pos = {s["id"]: k for k, s in enumerate(self.C.order)}
        return min(rows, key=lambda x: (pos[x[4]], x[2]))

    def classify(self, configs, setup_fail, hang, missing, contract_err, local_fail, kv_fail, race, blocks_ignored=()):
        P = self.problems

        def fail(cat, first, text):
            P.append(f"{cat}: {text}")
            return cat, dict(first, category=cat)

        if setup_fail:
            # a rank's own error before peers killed for waiting on it ("no records")
            b, r, e = sorted(setup_fail, key=lambda x: str(x[2]).startswith("no records"))[0]
            return fail("compile", {"stage": None, "blocks": b, "rank": r},
                        f"rank {r} (blocks {b}) failed: {str(e)[-600:]}")
        if hang:
            h = next((x for x in hang if x.get("cause") == "timeout"), hang[0])
            root = next((x["root"] for x in hang if x.get("root")), None)
            where = f"blocks {h.get('blocks')}, {h.get('seq', '')} step {h.get('step', '')}"
            if root:
                return fail("hang", {"stage": root["stage"], "port": root["port"], "rank": root["rank"],
                                     "blocks": h.get("blocks"), "seq": h.get("seq"), "step": h.get("step"),
                                     "waiting": root["consumers"], "error_word": h.get("text")},
                            f"stage {root['stage']} never published port {root['port']} (tiles {root['tiles']}, rank "
                            f"{root['rank']}); {', '.join(root['consumers']) or 'its consumers'} waited until the "
                            f"deadline ({where}); the error word: {h.get('text')}")
            return fail("hang", {"stage": h.get("stage"), "port": h.get("port"), "rank": h.get("rank"),
                                 "blocks": h.get("blocks"), "seq": h.get("seq"), "step": h.get("step"),
                                 "producer": h.get("producer")},
                        f"{h.get('text')} ({where})")
        if missing:
            sid, m = missing[0]
            names = sorted({x for _, ms in missing for x in ms})
            return fail("probe_ports", {"stage": sid}, f"the probe build did not export {', '.join(names[:12])}"
                                                      f"{' ...' if len(names) > 12 else ''}")
        if blocks_ignored:
            b, ran, r = blocks_ignored[0]
            what = (f"ran {ran} workgroups" if ran is not None else
                    "did not report its workgroup count (probe.note(blocks=n))")
            return fail("probe_ports", {"stage": None, "blocks": b, "rank": r},
                        f"the probe build {what} when MK_PROBE_BLOCKS asked for {b} (rank {r}): the block-count leg "
                        f"needs probe.requested_blocks() honoured and noted")
        if contract_err:
            sid, e = contract_err[0]
            return fail("contract", {"stage": sid}, f"stage {sid}'s reference does not run on probed data: {e}")
        # repeats that differ: a race when that stage is also wrong on its own inputs there; differences that stay
        # inside the stage's tol on identical inputs are a nondeterministic design (atomic accumulation, e.g. the
        # moe_experts template's second GEMM): a finding, not a failure
        bad_at = {(x[0], x[1], x[2], x[4]) for x in local_fail}
        hard = [x for x in race if (x["blocks"], x["seq"], x["step"], x["stage"]) in bad_at]
        for x in race:
            if x in hard:
                continue
            self.findings.append({
                "category": "nondeterministic", "stage": x["stage"], "port": x["port"], "blocks": x["blocks"],
                "seq": x["seq"], "step": x["step"], "rank": x["rank"],
                "text": (f"nondeterministic: stage {x['stage']} output {x['port']} differs between repeats on identical "
                         f"inputs (blocks {x['blocks']}, {x['seq']} step {x['step']}), every repeat within its tol: "
                         f"atomic accumulation by design, or a race too small to see here")})
        if hard:
            x = hard[0]
            return fail("handoff_race", {"stage": x["stage"], "port": x["port"], "blocks": x["blocks"],
                                         "seq": x["seq"], "step": x["step"], "rank": x["rank"]},
                        f"stage {x['stage']} output {x['port']} differs between repeats and is wrong on its own inputs "
                        f"(blocks {x['blocks']}, {x['seq']} step {x['step']}, rank {x['rank']}): a race")
        if kv_fail:
            b, seq, step, rep, sid, kv = sorted(kv_fail, key=lambda x: (x[2], ALL_SEQS.index(x[1]) if x[1] in ALL_SEQS else 9))[0]
            return fail("state_write", {"stage": sid, "blocks": b, "seq": seq, "step": step},
                        f"stage {sid} state write ({seq} step {step}, blocks {b}): {'; '.join(kv['problems'][:3])}")
        if not local_fail:
            return None, None
        blocks = [str(c["blocks"]) for c in configs]
        by_b = {}
        for x in local_fail:
            by_b.setdefault(x[0], []).append(x)
        firsts = {b: self._first_stage(rows) for b, rows in by_b.items()}
        f = self._first_stage(local_fail)
        b, seq, step, rep, sid, loc = f
        info = {"stage": sid, "port": loc.get("port"), "rank": loc.get("rank"), "err": loc.get("err"),
                "tol": loc.get("tol"), "blocks": b, "seq": seq, "step": step}
        txt = (f"stage {sid} output {loc.get('port')}: local max_rel_err {loc.get('err'):.4g} > tol {loc.get('tol')} "
               f"(rank {loc.get('rank')}, blocks {b}, {seq} step {step})")
        one = next((x for x in blocks if x == "1"), None)
        if one is not None and one not in by_b and len(by_b) < len(blocks):
            return fail("handoff_race", info, txt + f"; right with 1 block, wrong with blocks {sorted(by_b)}")
        # state: a stage right on every single call and at the first step of every sequence, wrong at a later
        # step (a stage that is also wrong on captured caches is a numerics error of that stage)
        mine = {(x[1], x[2]) for x in local_fail if x[4] == sid}
        if (not any(st == 0 or seq_kind(q) == "single" for q, st in mine)
                and any(st > 0 and seq_kind(q) in ("cached", "fresh") for q, st in mine)):
            k = min(st for q, st in mine if st > 0)
            return fail("state_write", info, txt + f"; right at step 0 of every sequence, wrong from step {k}")
        if len(by_b) == len(blocks) and len({firsts[x][4] for x in by_b}) == 1:
            return fail("stage_numerics", info, txt + " under every block count")
        return fail("stage_numerics", info, txt + f" (failing block counts {sorted(by_b)})")

    def accumulation(self, detail):
        """A finding when every local check passed, the chain error at the last stage exceeds the layer tol
        and grows over a sequence's steps."""
        if self.problems or not self.C.order or not self.layer_tol:
            return
        last = self.C.order[-1]["id"]
        for cd in detail["configs"]:
            for seq, ch in (cd.get("chain") or {}).items():
                # MKCORR1-1: a step whose chain raised (a stage's error None: the chain stopped there) is not judged by
                # the rule below; say so instead of passing silently (a stage that does not apply to a phase is absent)
                broke = [(k, sid) for k in sorted(ch) for sid, e in (ch[k] or {}).items() if e is None]
                if broke:
                    ks = sorted({k for k, _ in broke})
                    self.findings.append({
                        "category": "chain_unjudged", "blocks": cd["blocks"], "seq": seq, "steps": ks,
                        "stage": broke[0][1],
                        "text": (f"chain_unjudged: the chain of the {seq} steps {ks} (blocks {cd['blocks']}) stopped at "
                                 f"stage {broke[0][1]} (its reference raised on the chain's values, see the warnings): "
                                 f"error accumulation was not judged there; report to the user")})
                errs = [(k, (ch[k] or {}).get(last)) for k in sorted(ch)]
                errs = [(k, e) for k, e in errs if e is not None]
                # MKDRAFT3-LFIX m2: a drafter sequence's draft_extend and draft_decode steps are separate series (an
                # extend's error is no earlier point of a decode's growth); the first series that grows is reported
                php = (cd.get("chain_phase") or {}).get(seq)
                if php:
                    series = [[(k, e) for k, e in errs if php.get(k) == ph] for ph in sorted(set(php.values()), key=str)]
                    errs = next((x for x in series if len(x) >= 2 and x[-1][1] >= ACCUM_GROWTH * max(x[0][1], 1e-12)
                                 and x[-1][1] > self.layer_tol), [])
                if (len(errs) >= 2 and errs[-1][1] >= ACCUM_GROWTH * max(errs[0][1], 1e-12)
                        and errs[-1][1] > self.layer_tol):
                    self.findings.append({
                        "category": "error_accumulation", "blocks": cd["blocks"], "seq": seq,
                        "chain_err_by_step": {k: e for k, e in errs}, "layer_tol": self.layer_tol,
                        "text": (f"error_accumulation: every stage is within its tol on its own inputs, but the "
                                 f"chain error of {last} grows over the {seq} steps "
                                 f"({errs[0][1]:.3g} -> {errs[-1][1]:.3g}) past the layer tol {self.layer_tol}; "
                                 f"{FIRST_STEP['error_accumulation']}")})
                    return


# from: kernel_workflow/layer/scripts/stage_probe.py:translate:1087 @044c6464 cut: RUNTIME_DIR is LA/runtime (the pinned shared runtime)
def translate(word, sites):
    """mk_runtime.sites.translate without importing the kernel's runtime copy."""
    rt = RUNTIME_DIR
    if rt not in sys.path:
        sys.path.insert(0, rt)
    from mk_runtime import sites as SI
    return SI.translate(word, sites)


# from: kernel_workflow/layer/scripts/stage_probe.py:group_calls:1096 @044c6464
def group_calls(cfg):
    """{(seq, step, repeat): {rank: call}} of one configuration."""
    out = {}
    for r, rec in (cfg.get("ranks") or {}).items():
        for c in rec.get("calls") or []:
            out.setdefault((c["seq"], int(c["step"]), int(c.get("repeat", 0))), {})[int(r)] = c
    return out


# from: kernel_workflow/layer/scripts/stage_probe.py:load_records:1105 @044c6464
def load_records(d):
    """``{"configs": [{"blocks", "ranks": {rank: {...}}}], "tp"}`` from a records dir (``index.json`` +
    ``blocks_<b>/rank<r>.pt``)."""
    torch = _torch()
    idx = _json(os.path.join(d, "index.json"), {}) or {}
    out = {"configs": [], "tp": idx.get("tp")}
    for c in idx.get("configs") or []:
        ranks = {}
        for r, info in (c.get("ranks") or {}).items():
            p = info.get("records")
            try:
                rec = torch.load(p, map_location="cpu", weights_only=False) if p and os.path.isfile(p) else {}
            except Exception as exc:
                rec = {"error": f"unreadable records {p}: {type(exc).__name__}: {exc}"}
            rec = dict(rec or {})
            for k in ("exit", "log", "timed_out"):
                rec.setdefault(k, info.get(k))
            if not rec.get("calls") and not rec.get("error"):
                rec["error"] = info.get("error") or f"no records (exit {info.get('exit')}; log {info.get('log')})"
            ranks[int(r)] = rec
        out["configs"].append({"blocks": c["blocks"], "ranks": ranks, "tp": idx.get("tp")})
    return out



# ---------------------------------------------------------------------------
# GPU side: one probe call (moved)
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/stage_probe.py:_probe_mod:1205 @044c6464
def _probe_mod(task):
    """The ``mk_runtime.probe`` the adapter uses (kernel_src's copy), imported if nothing did yet."""
    m = sys.modules.get("mk_runtime.probe")
    if m is not None:
        return m
    ks = os.path.join(task, "kernel_src")
    if ks not in sys.path:
        sys.path.insert(0, ks)
    import mk_runtime.probe as m  # noqa: E402
    return m


# from: kernel_workflow/layer/scripts/stage_probe.py:_decoder:1217 @044c6464
def _decoder(cases):
    """The DecoderCases behind a generated cases.py (``_C``), when it has what the probe needs."""
    C = getattr(cases, "_C", None)
    if C is not None and hasattr(C, "env") and hasattr(C.env, "fresh_kv") and hasattr(C, "sigs"):
        return C
    return None


# new: MKCORR2-1 (the written values of EVERY cache, against the native layer's, and the state the chain carries)
def _as_cache_dict(v):
    """``kv_written`` / ``kv_format`` of the hook as {cache: value}: a per-cache layer's dict, else {"kv": value}."""
    return dict(v) if isinstance(v, dict) else {"kv": v}


# new: MKCORR2-1
def _cache_bufs(cases, kv):
    """{buffer: the live tensor} of every cache the probe call's ``kv`` binds (what the layer writes): a per-cache
    layer's bound buffers, an SGLang batch's K / V pools (+ the harness's index-K pool), a paged cache."""
    if _is_multi(kv):
        return {n: b[1] for n, b in kv.bufs.items()}
    if _is_sgl_kv(kv):
        kb, vb = kv.kv_buffers
        out = {"k": kb, "v": vb}
        C = _decoder(cases)
        ik = getattr(getattr(C, "env", None), "index_k", None) if C is not None else None
        if isinstance(ik, tuple) and ik and _torch().is_tensor(ik[0]):
            out["index_k"] = ik[0]
        return out
    return {"kv": kv.cache}


# new: MKCORR2-1 (fix 9)
def _perturb_low_bit(t):
    """``t`` (in place) with the lowest bit of the first byte of every element flipped: every value changes, by at most
    one unit of its last place (no new inf / NaN from a finite bf16 / fp8 / fp32 value; bytes change by one)."""
    torch = _torch()
    p = t.contiguous().clone()
    es = p.element_size()
    u = p.view(torch.uint8).reshape(-1, es)
    u[:, 0] ^= 1
    t.copy_(p)


# new: MKCORR2-1 (fix 9)
def _vsame(x, y):
    torch = _torch()
    return (x == y) | (torch.isnan(x) & torch.isnan(y))


# new: MKCORR2-1
class NativeWrites:
    """The rank side of MKCORR2-1. After the kernel's call (recorded as before), the SAME call on the native layer from
    the SAME cache state and inputs (the hook's layer instance switched to the native class, ``candidate_bind.target``,
    for that one call); per cache of the hook's ``kv_format()`` the UT kv_write rule (the task's mk_ut/rank_exec
    ``kv_compare(correct_kv_cache)``: codes of the cache's format) between the kernel's and the native layer's written
    values (``kv_written``), and per block either leg changed the native bytes (``carry``: the state the chain reads at
    the next steps). The kernel's state is put back afterwards: the sequence goes on from what the kernel wrote.
    Every failure is recorded (``error``), never skipped: the judge fails a call without a clean record."""

    def __init__(self, cases, mp, h, target, agree=None, probe=None):
        self.cases, self.mp, self.h, self.target = cases, mp, h, target
        self.agree = agree if agree is not None else (lambda ok: bool(ok))     # rk.ctl.agree: every rank decides alike
        self.probe = probe

    def _layer(self):
        if not self.target:
            raise LookupError("candidate_bind has no target class (not a rebind): the native layer of this task cannot "
                              "be called, so its cache writes cannot be judged")
        C = getattr(self.cases, "_C", None)
        env = getattr(C if C is not None else self.cases, "env", None)
        obj = getattr(env, "layer", None)
        if obj is None:
            raise LookupError("the hook's layer instance (cases._C.env.layer) is not there")
        if "forward" in vars(obj):
            # review R1: an instance-level forward (a harness wrapper, or the candidate's own) survives the class switch:
            # the "native" call would run the candidate's code and compare it with itself
            raise LookupError("the layer instance carries its own forward (an instance attribute): switching its class "
                              "would not reach the native code")
        ncls = next((c for c in type(obj).__mro__ if f"{c.__module__}:{c.__qualname__}" == self.target), None)
        if ncls is None:
            raise LookupError(f"the native class {self.target!r} (candidate_bind.target) is not a base of "
                              f"{type(obj).__module__}:{type(obj).__qualname__}")
        return obj, ncls

    def _carry(self, kv, pre, ker, nat):
        """[{buf, blk, mask, nat}] per block (an SGLang pool row: its vLLM-shaped page) either leg changed."""
        torch = _torch()
        out = []
        if _is_sgl_kv(kv):
            rows = sorted({int(x) for x in ((_block_bytes(ker["k"]) != _block_bytes(pre["k"])).any(-1)
                                            | (_block_bytes(ker["v"]) != _block_bytes(pre["v"])).any(-1)
                                            | (_block_bytes(nat["k"]) != _block_bytes(pre["k"])).any(-1)
                                            | (_block_bytes(nat["v"]) != _block_bytes(pre["v"])).any(-1))
                           .nonzero().reshape(-1).tolist()})
            if rows:
                idx = torch.tensor(rows, dtype=torch.int64, device=ker["k"].device)
                pp, kp, np_ = (_sgl_pages(d["k"], d["v"], idx) for d in (pre, ker, nat))
                for i, row in enumerate(rows):
                    b = [x[i].contiguous().view(torch.uint8).reshape(-1).cpu() for x in (pp, kp, np_)]
                    out.append({"buf": "kv", "blk": row, "mask": ((b[1] != b[0]) | (b[2] != b[0])).to(torch.uint8),
                                "nat": b[2].clone()})
            names = ["index_k"] if "index_k" in pre else []      # review R3: its pages (window_fields index_k_pages)
        else:
            names = sorted(pre)
        for n in names:
            p, k, a = _block_bytes(pre[n]), _block_bytes(ker[n]), _block_bytes(nat[n])
            m = (k != p) | (a != p)
            for blk in m.any(-1).nonzero().reshape(-1).tolist():
                out.append({"buf": n, "blk": int(blk), "mask": m[blk].to(torch.uint8).cpu().clone(),
                            "nat": a[blk].cpu().clone()})
        return out

    @staticmethod
    def _uncovered(kv, bufs, fmt):
        """The bound buffers no compared cache of ``kv_format()`` covers (review R3: every cache the layer writes is
        judged): a per-cache layer's buffers are its caches; an SGLang batch's K / V pools are the "kv" cache, its
        index-K pool needs its own entry; a paged cache is "kv"."""
        if _is_multi(kv):
            return sorted(set(bufs) - set(fmt))
        if _is_sgl_kv(kv):
            need = {"kv"} | ({"index_k"} if "index_k" in bufs else set())
            return sorted(need - set(fmt))
        return sorted({"kv"} - set(fmt))

    def check(self, case, kv, pre, ok=True):
        """``pre``: {buffer: tensor} the caches as the kernel's call found them; ``ok``: this rank's kernel call did not
        raise. -> the record (``rec["kv"]["native"]``). The ranks agree before the native call (its collectives): one
        rank's failure skips it on every rank (review R6)."""
        torch = _torch()
        res = {"error": None, "caches": {}, "carry": []}
        if not self.agree(bool(ok)):
            res["error"] = "not run: the kernel's call failed on a rank (every rank skips the native call)"
            return res
        bufs = _cache_bufs(self.cases, kv)
        ker = {n: t.clone() for n, t in bufs.items()}
        try:
            prep = None
            try:
                if set(pre) != set(bufs):
                    raise ValueError(f"caches before the call {sorted(pre)} vs bound {sorted(bufs)}")
                args = case["args"]
                fmt = _as_cache_dict(self.cases.kv_format())
                unc = self._uncovered(kv, bufs, fmt)
                if unc:
                    raise ValueError(f"the hook's kv_format() {sorted(fmt)} does not cover the bound cache(s) {unc}: "
                                     f"their writes would never be compared")
                ker_v = _as_cache_dict(self.cases.kv_written(args))
                for n, t in bufs.items():
                    t.copy_(pre[n])
                pre_v = _as_cache_dict(self.cases.kv_written(args))
                obj, ncls = self._layer()
            except Exception as exc:
                prep = exc
            if not self.agree(prep is None):
                raise prep if prep is not None else RuntimeError("not run: the native check could not be prepared on "
                                                                 "another rank")
            cand = type(obj)
            saved = dict(vars(obj))
            rng = torch.get_rng_state()
            crng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            if self.probe is not None:
                self.probe.begin()
            obj.__class__ = ncls
            try:
                self.cases.call(args)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            finally:
                obj.__class__ = cand
                witness = self.probe.take() if self.probe is not None else {}
                # review R5: what the native call set on the instance / the RNG does not leak into the kernel's steps
                for k_ in [k_ for k_ in vars(obj) if k_ not in saved]:
                    delattr(obj, k_)
                for k_, v_ in saved.items():
                    if vars(obj).get(k_, None) is not v_:
                        setattr(obj, k_, v_)
                torch.set_rng_state(rng)
                if crng is not None:
                    torch.cuda.set_rng_state_all(crng)
            if (witness or {}).get("ports") or (witness or {}).get("info"):
                # review R1: the native layer publishes no probe port and notes nothing (blocks / kernel); a call that
                # does ran the candidate's code. Not "sites": the runtime keeps its site table across begin()
                raise RuntimeError("the native call published probe ports: it ran the candidate's code, not the "
                                   "native layer's")
            nat_v = _as_cache_dict(self.cases.kv_written(args))
            nat = {n: t.clone() for n, t in bufs.items()}
            if not fmt or set(fmt) != set(ker_v) or set(fmt) != set(nat_v):
                raise ValueError(f"kv_format() caches {sorted(fmt)} vs kv_written() {sorted(ker_v)}")
            # MKCORR2-1 (T19 GPU run): a captured step's cache may already hold, at the current slot, the very value the
            # native layer writes again (a sequence seeded from that step): an entry the call writes is then invisible
            # as a change. The written set comes from a second native call from a perturbed state (the low bit of
            # every element flipped): an entry both native calls leave equal although they started different was
            # written; with the entries either leg changed it is the UT rule's written set (marked NaN in the "before"
            # values, so the rule counts every written entry, never only the differing ones).
            prep2 = None
            try:
                for n, t in bufs.items():
                    t.copy_(pre[n])
                    _perturb_low_bit(t)
                pert_v = _as_cache_dict(self.cases.kv_written(args))
            except Exception as exc:
                prep2 = exc
            if not self.agree(prep2 is None):
                raise prep2 if prep2 is not None else RuntimeError("not run: the second native call could not be "
                                                                   "prepared on another rank")
            obj.__class__ = ncls
            try:
                self.cases.call(args)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            finally:
                obj.__class__ = cand
                for k_ in [k_ for k_ in vars(obj) if k_ not in saved]:
                    delattr(obj, k_)
                for k_, v_ in saved.items():
                    if vars(obj).get(k_, None) is not v_:
                        setattr(obj, k_, v_)
                torch.set_rng_state(rng)
                if crng is not None:
                    torch.cuda.set_rng_state_all(crng)
            nat2_v = _as_cache_dict(self.cases.kv_written(args))
            cmp = self.mp.kv_compare(self.mp.correct_kv_cache, self.h)
            for n in sorted(fmt):
                written = (_vsame(nat2_v[n], nat_v[n]) & ~_vsame(pert_v[n], pre_v[n])) \
                    | ~_vsame(nat_v[n], pre_v[n]) | ~_vsame(ker_v[n], pre_v[n])
                before = torch.where(written, torch.full_like(pre_v[n], float("nan")), pre_v[n])
                res["caches"].setdefault(n, {})["written"] = int(written.sum())
                r = cmp((ker_v[n], before), (nat_v[n],), fmt[n])
                res["caches"][n].update(ok=bool(r[0]), frac=float(r[1]), fmt=str(fmt[n]),
                                        note=str(r[2]) if len(r) > 2 else "")
            del ker_v, pre_v, nat_v, pert_v, nat2_v
            res["carry"] = self._carry(kv, pre, ker, nat)
        except Exception as exc:  # recorded: the judge fails the call (never a silent skip)
            res["error"] = f"{type(exc).__name__}: {exc}"[-1500:]
            res["traceback"] = traceback.format_exc()[-3000:]
        finally:
            for n, t in bufs.items():
                t.copy_(ker[n])
        return res


# from: kernel_workflow/layer/scripts/stage_probe.py:_is_multi:1741 @044c6464
def _is_multi(kv):
    """A per-cache layer's KV (``cases_vllm.MultiKV``): {name: (view, bound)} buffers, per-cache tables / slots."""
    return kv is not None and all(isinstance(getattr(kv, a, None), dict) for a in ("bufs", "tables", "slots"))


# from: kernel_workflow/layer/scripts/stage_probe.py:_kv_of:1746 @044c6464
def _kv_of(args):
    kv = args[2] if isinstance(args, (tuple, list)) and len(args) >= 3 else None
    if _is_multi(kv):
        return kv
    return kv if kv is not None and hasattr(kv, "cache") and hasattr(kv, "slots") else None


# from: kernel_workflow/layer/scripts/stage_probe.py:_block_bytes:1753 @044c6464
def _block_bytes(t):
    """[blocks, bytes] of a cache buffer (any dtype, fp8 included: compared as raw bytes)."""
    import torch
    t = t.contiguous()
    return t.view(torch.uint8).reshape(t.shape[0], -1)


# from: kernel_workflow/layer/scripts/stage_probe.py:_probe_call_multi:1760 @044c6464 cut: + MKDRAFT2 J1 verify_call
def _probe_call_multi(cases, probe, case, kv, rec, nat=None):
    """``probe_call`` of a per-cache layer: every cache's pages before the call (its ``mwin`` window per
    sequence, through the block table: what the reference reads), and per cache the number of blocks the call
    changed outside the blocks of the current tokens' slots (checked only for a cache whose spec has a slot
    mapping and every slot is set)."""
    import torch
    C = _decoder(cases)
    geo = {c.name: (int(c.block_size), bool(getattr(c, "uses_slot_mapping", True))) for c in (C.env.caches if C else [])}
    state = {c.name: bool((getattr(c, "geom", None) or {}).get("state")) for c in (C.env.caches if C else [])}
    q = int(getattr(kv, "q", 1) or 1)
    tpe = {c.name: int(getattr(c, "tokens_per_entry", 1) or 1) for c in (C.env.caches if C else [])}
    pre = {n: b[1].clone() for n, b in kv.bufs.items()}
    probe.begin()
    try:
        cases.call(case["args"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as exc:
        rec["exception"] = f"{type(exc).__name__}: {exc}"[-2000:]
        rec["traceback"] = traceback.format_exc()[-4000:]
    got = probe.take()
    rec.update(ports=got["ports"], info=got["info"], error_word=got["error"], sites=got["sites"])
    mw = case.get("mwin") or {}
    caches = {}
    for n, (_, bound) in kv.bufs.items():
        bs, usm = geo.get(n, (0, True))
        tab = kv.tables[n]
        sl = [int(x) for x in kv.slots[n].reshape(-1).tolist()]
        wins = list(mw.get(n) or [])
        pages, phys = [], []
        for j, wd in enumerate(wins):
            idx = tab[j, int(wd["first_block"]):int(wd["first_block"]) + int(wd["n"])].long().to(pre[n].device)
            pages.append(pre[n][idx].cpu())
            phys.append([int(x) for x in idx.tolist()])      # MKCORR2-1: page b of window j is block phys[j][b]
        changed = (_block_bytes(pre[n]) != _block_bytes(bound)).any(-1)
        checked = bool(bs) and usm and bool(sl) and all(x >= 0 for x in sl)
        outside = None
        cols = None
        if q > 1 and state.get(n):
            # a verify step writes every state column of its requests (the recurrent state after token t into
            # column t): the window's blocks of each request, through the table
            cols = sorted({int(b) for j, wd in enumerate(wins)
                           for b in tab[j, int(wd["first_block"]):int(wd["first_block"]) + int(wd["n"])].tolist()})
        if checked:
            mask = torch.ones_like(changed)
            mask[sorted({x // bs for x in sl} | set(cols or ()))] = False
            outside = int(changed[mask].sum())
        caches[n] = {"slots": sl, "block_size": bs, "windows": wins, "pre": pages, "phys": phys, "outside_changed": outside,
                     "checked": checked, "changed_blocks": int(changed.sum()), "tokens_per_entry": tpe.get(n, 1),
                     "slot_changed": [bool(changed[x // bs]) for x in sl] if checked else None}
        if cols is not None:
            caches[n]["state_columns"] = cols
            caches[n]["columns_changed"] = [bool(changed[b]) for b in cols]
    rec["kv"] = {"multi": True, "caches": caches, "seq_lens": [int(x) for x in kv.seq_lens.reshape(-1).tolist()]}
    if nat is not None:
        rec["kv"]["native"] = nat.check(case, kv, pre, ok=not rec.get("exception"))       # MKCORR2-1
    if q > 1:
        acc = getattr(kv, "accepted", None)
        rec["kv"]["spec_decode"] = {"q": q, "num_accepted_tokens": [int(x) for x in acc.reshape(-1).tolist()]
                                    if acc is not None else None}
        _, vc = _q_verify_call(kv, rec["kv"]["seq_lens"])
        if vc is not None:
            rec["kv"]["verify_call"] = vc          # MKTV-4 J1: the reference extra.verify of THIS batch
    return rec


# from: kernel_workflow/layer/scripts/stage_probe.py:_width:1820 @044c6464
def _width(args):
    import torch
    a = args[0] if isinstance(args, (tuple, list)) and args else ()
    for x in list(a) + list((args[1] if len(args) > 1 and isinstance(args[1], dict) else {}).values()):
        if torch.is_tensor(x) and x.is_floating_point() and x.dim() >= 2:
            return int(x.shape[0])
    return 1


# from: kernel_workflow/layer/scripts/stage_probe.py:probe_call:1829 @044c6464 cut: + MKDRAFT2 J2 slot_seq / slot_pos / verify_call
def probe_call(cases, probe, case, bs_default=None, lay=None, nat=None):
    """One eager call with the probe sink around it; the KV cache before / after. With the contract's
    kv_write ``lay``out, the current slots' K / V rows are set to NaN first: a captured cache already holds
    the token the native layer wrote, so only a poisoned row shows whether the kernel wrote it."""
    import torch
    args = case["args"]
    kv = _kv_of(args)
    rec = {"src": case.get("src"), "width": _width(args), "exception": None, "kv": None}
    if _is_multi(kv):
        return _probe_call_multi(cases, probe, case, kv, rec, nat)
    if _is_sgl_kv(kv):
        return _probe_call_sgl(cases, probe, case, kv, rec, lay, nat)
    poisoned = False
    if kv is not None and lay is not None and case.get("window"):
        bs = bs_default or 1
        for sl in [int(x) for x in kv.slots.reshape(-1).tolist()]:
            if sl < 0:
                continue
            page = kv.cache[sl // bs]
            nan_k = torch.full((lay["kv_heads"], lay["qk"]), float("nan"), dtype=torch.float64)
            nan_v = torch.full((lay["kv_heads"], lay["v"]), float("nan"), dtype=torch.float64) if lay["v"] else None
            host = page.cpu()
            kv_write_row(host, lay, sl % bs, nan_k, nan_v)
            page.copy_(host.to(page.device))
        poisoned = True
    pre_full = kv.cache.clone() if kv is not None else None
    probe.begin()
    try:
        cases.call(args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as exc:
        rec["exception"] = f"{type(exc).__name__}: {exc}"[-2000:]
        rec["traceback"] = traceback.format_exc()[-4000:]
    got = probe.take()
    rec.update(ports=got["ports"], info=got["info"], error_word=got["error"], sites=got["sites"])
    if kv is not None and case.get("window"):
        post = kv.cache
        win = case["window"]
        slots = [int(x) for x in kv.slots.reshape(-1).tolist()]
        ex_bs = bs_default
        if ex_bs is None:
            # block size = slots / block row: the window rows give it (base + rel) * bs + off
            ex_bs = int(getattr(kv, "block_size", 0) or 0) or None
        bs = ex_bs or 1
        changed = (pre_full != post)
        flat = changed.reshape(changed.shape[0], -1).any(-1)
        slot_blocks = sorted({s // bs for s in slots})
        mask = torch.ones_like(flat)
        mask[slot_blocks] = False
        post_slot = [post[s // bs].cpu() for s in slots]
        if poisoned:
            written = []
            for s_, pg in zip(slots, post_slot):
                K, V = kv_read_row(pg, lay, s_ % bs)
                written.append(not (bool(torch.isnan(K).any()) or bool(torch.isnan(V).any())))
        else:
            written = [bool(flat[s // bs]) for s in slots]
        rec["kv"] = {
            "slots": slots, "seq_lens": [int(x) for x in kv.seq_lens.reshape(-1).tolist()], "block_size": bs,
            "windows": win,
            "pre": [pre_full[w["base"]:w["base"] + w["n"]].cpu() for w in win],
            "phys": [list(range(int(w["base"]), int(w["base"]) + int(w["n"]))) for w in win],     # MKCORR2-1
            "post_slot": post_slot,
            "slot_changed": written, "poisoned": poisoned,
            "outside_changed": int(changed.reshape(changed.shape[0], -1)[mask].sum()),
        }
        q, vc = _q_verify_call(kv, rec["kv"]["seq_lens"])
        if vc is not None:
            # MKTV-4 J2: a verify call writes Q rows per request, request-major; without slot_seq chain_seq would
            # map written row j to request j. NOT q_per_req: that selects the SGLang record (prefix_excl_q).
            if len(slots) != q * len(vc["prefix_lens"]):
                # the call fails (recorded on it, as any call error), never silently mis-attributed rows
                why = f"verify call: {len(slots)} slots for {len(vc['prefix_lens'])} requests x Q {q}"
                rec["exception"] = f"{rec['exception']}; {why}" if rec.get("exception") else why
            else:
                rec["kv"].update(slot_seq=[r for r in range(len(vc["prefix_lens"])) for _ in range(q)],
                                 slot_pos=list(vc["positions"]), verify_call=vc)
        if nat is not None:
            rec["kv"]["native"] = nat.check(case, kv, {"kv": pre_full}, ok=not rec.get("exception"))    # MKCORR2-1
    return rec


# from: kernel_workflow/layer/scripts/stage_probe.py:_is_sgl_kv:1898 @044c6464
def _is_sgl_kv(kv):
    """An SGLang decode batch (``cases_sglang.DecodeKV``): no packed cache, this layer's K and V token-row pools
    (``kv_buffers``), the rows of every sequence's positions and the current tokens' rows (``slots``)."""
    return (kv is not None and getattr(kv, "cache", None) is None and getattr(kv, "kv_buffers", None) is not None
            and getattr(kv, "rows", None) is not None and getattr(kv, "slots", None) is not None)


# new: MKE2E-4
def _v_aliases_k(kb, vb):
    """True when the V pool is a view into the K pool's storage (a latent / MLA cache), not a separate buffer."""
    try:
        if kb.untyped_storage().data_ptr() != vb.untyped_storage().data_ptr():
            return False
        lo, hi = kb.data_ptr(), kb.data_ptr() + kb.numel() * kb.element_size()
        return lo <= vb.data_ptr() < hi
    except (AttributeError, RuntimeError):
        return False


# from: kernel_workflow/layer/scripts/stage_probe.py:sgl_page_layout:1905 @044c6464 cut: + MKE2E-4 latent (MLA) pool: V a view inside the K row -> v 0
def sgl_page_layout(kb, vb, fmt):
    """The layout of the probe's SGLang KV pages: one token per page (block size 1), ``[H, 1, qk + v]`` cache
    elements, K then V per head -- the vLLM-shaped page ``layer_capture_sglang.kv_window_extra`` records (and
    ``ref_stage_lib.gather_paged_kv`` reads), built from this layer's K ``[rows, H, qk]`` and V ``[rows, H, v]``
    pools (bytes). ``kv_read_row`` / ``kv_write_row`` address these pages with it."""
    es = _elem(fmt)
    H = int(kb.shape[1])
    qk = int(kb[0].numel()) // H // es
    # MKE2E-4: an MLA pool's V is a view inside the K row (SGLang MLATokenToKVPool.get_value_buffer =
    # kv_buffer[..., :kv_lora_rank]): one latent row per token, no separate V (ref_lib kv_write_layout v 0)
    v = 0 if _v_aliases_k(kb, vb) else int(vb[0].numel()) // H // es
    return {"kv_strides": {"page": H * (qk + v), "head": qk + v, "pos": qk + v, "v_offset": qk},
            "kv_fmt": fmt, "kv_heads": H, "qk": qk, "v": v, "block_size": 1}


# from: kernel_workflow/layer/scripts/stage_probe.py:_sgl_pages:1918 @044c6464 cut: + MKE2E-4 latent (MLA) pool: K-only pages
def _sgl_pages(kb, vb, rows):
    """``[n, H, 1, qk + v]`` uint8 pages of pool ``rows`` (K bytes then V bytes per head)."""
    import torch
    k = kb.index_select(0, rows)
    if _v_aliases_k(kb, vb):                  # MKE2E-4: a latent (MLA) pool: the K row already holds V
        return k.reshape(k.shape[0], k.shape[1], -1).unsqueeze(2)
    v = vb.index_select(0, rows)
    return torch.cat([k.reshape(k.shape[0], k.shape[1], -1), v.reshape(v.shape[0], v.shape[1], -1)], -1).unsqueeze(2)


# from: kernel_workflow/layer/scripts/stage_probe.py:_lcs_sglang:1926 @044c6464 cut: the fallback copy is the task's hooks/layer_capture_sglang.py (MK_TASK_DIR; OLD: this scripts dir)
def _lcs_sglang():
    """``layer_capture_sglang`` as the SGLang harness loaded it (``cases_sglang._load``: ``_csg_`` module), else
    this directory's copy (by path: mp_harness may have popped this directory off sys.path)."""
    m = sys.modules.get("_csg_layer_capture_sglang") or sys.modules.get("layer_capture_sglang")
    if m is not None:
        return m
    spec = importlib.util.spec_from_file_location("_sp_layer_capture_sglang", os.path.join(
        os.environ.get("MK_TASK_DIR", ""), "hooks", "layer_capture_sglang.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.modules["_sp_layer_capture_sglang"] = m
    return m


# from: kernel_workflow/layer/scripts/stage_probe.py:_sgl_window_fields:1939 @044c6464 cut: + MKCORR2-1 the carried index-K writes of earlier chain steps (review R3)
def _sgl_window_fields(C, kv, win):
    """Per sequence of ``win`` the per-window fields ``layer_capture_sglang.kv_window_extra`` records besides the
    KV pages, read from the live layer the call runs on (before the call: what the kernel reads), so a reference
    that reads them (``kv_window[i][field]``) sees this call's sequence, not the captured step's. Today: a layer
    with its own index-K cache (a DSA indexer; the harness's ``LayerEnv.index_k`` = (buffer, page size, layer id))
    gets ``index_k_pages``, the index pages of positions 0..seq_len-1 (``index_k_pages_of`` on the sequence's
    token ids, as the capture takes them). None when the layer has no such cache. Fails closed (the capture's
    own refusals): an index-K window not starting at position 0, ids not page-aligned, a refused index-K cache."""
    env = getattr(C, "env", None) if C is not None else None
    ik = getattr(env, "index_k", None)
    if ik is None or not win:
        return None
    if isinstance(ik, str):
        raise RuntimeError(f"the layer's index-K cache was refused by the harness: {ik}")
    lcs = _lcs_sglang()
    buf, ips, _ = ik
    out = []
    for j, w in enumerate(win):
        L, f = int(w["seq_len"]), int(w["first_block"])
        if f != 0:
            raise ValueError(f"sequence {j}: an index-K cache with a windowed KV (first position {f}) is not "
                             f"recorded (layer_capture_sglang refuses it too)")
        idx = lcs.index_k_pages_of(kv.token_ids[j][:L], int(ips))
        ent = {"index_k_pages": buf.index_select(0, idx.to(buf.device)).detach().cpu().clone(),
               "index_k_phys": [int(x) for x in idx.reshape(-1).tolist()]}       # MKCORR2-1 (review R3): the chain's carry
        q = _kv_q(kv)
        if q is not None:
            # a verify call: token t of the request sees index keys of positions < P + t + 1 (causal inside the
            # block); the pages cover 0..P+Q-1 (the own rows: as before the call, the kernel writes them)
            ent["index_k_limit"] = [L - q + t + 1 for t in range(q)]
        out.append(ent)
    return out


# from: kernel_workflow/layer/scripts/stage_probe.py:_probe_call_sgl:1972 @044c6464 cut: stage_cases' POISON / KV_FMT_BYTES / kv_slot_offsets_split moved here (SC namespace)
def _probe_call_sgl(cases, probe, case, kv, rec, lay=None, nat=None):
    """``probe_call`` of an SGLang decode batch (``_is_sgl_kv``), recorded in the single-cache format the judge
    reads: the window's pages before the call as vLLM-shaped pages (``sgl_page_layout``), one compact row per
    position, the slots in that compact numbering (``window base + seq_len - 1 - first_block``), the current
    rows' pages after the call. With the contract's ``kv_write`` layout the current tokens' K / V are set to
    NaN first (``stage_cases.kv_slot_offsets_split``: the stage harness's own addressing of the split pool;
    without ``v_strides`` the whole row). Changes outside the current rows are counted on the pool rows (K and
    V bytes). ``num_kv_splits``: the batch's own split count (the attention reference's segment grid)."""
    import torch
    SC = _SC
    kb, vb = kv.kv_buffers
    C = _decoder(cases)
    fmt = (lay or {}).get("kv_fmt") or (C.kv_format() if C is not None and hasattr(C, "kv_format") else "bf16")
    if isinstance(fmt, dict):
        # sgl_fix r1 index-K layers (GLM-I7 / dev_gv F-9): {"kv": <main KV>, "index_k": <index-K>}; the probe's pools
        # here are the main KV's (kv_buffers), so it is sized by the main format (cross_sgl I2)
        if not isinstance(fmt.get("kv"), str):
            raise ValueError(f"kv_format() {fmt!r}: a per-cache format without the main KV's ('kv')")
        fmt = fmt["kv"]
    plo = sgl_page_layout(kb, vb, fmt)
    if lay and (int(lay.get("kv_heads") or 0), int(lay.get("qk") or 0), int(lay.get("v") or 0)) != \
            (plo["kv_heads"], plo["qk"], plo["v"]):
        raise ValueError(f"the contract's kv_write layout (kv_heads {lay.get('kv_heads')}, qk {lay.get('qk')}, v "
                         f"{lay.get('v')}) does not describe this layer's SGLang pool (K {tuple(kb.shape)}, V "
                         f"{tuple(vb.shape)} bytes, {fmt})")
    raw = [int(x) for x in kv.slots.reshape(-1).tolist()]
    win = case.get("window")
    if win and len(raw) != len(win) * (_kv_q(kv) or 1):
        raise ValueError(f"the batch writes {len(raw)} rows, its {len(win)} windows x Q {_kv_q(kv) or 1} say "
                         f"{len(win) * (_kv_q(kv) or 1)}")
    poisoned = False
    if lay is not None and win:
        valid = [s for s in raw if s >= 0]
        if valid:
            pb = SC.POISON[{"fp8_e4m3fn": "fp8_e4m3"}.get(fmt, fmt)]
            if isinstance(lay.get("v_strides"), dict) and int(lay.get("block_size") or 1) == 1:
                koffs, voffs, _ = SC.kv_slot_offsets_split(valid, lay)
                es = SC.KV_FMT_BYTES.get(fmt, _elem(fmt))
                for buf, offs in ((kb, koffs), (vb, voffs)):
                    idx = torch.tensor(offs, dtype=torch.int64, device=buf.device).reshape(-1, 1)
                    idx = (idx + torch.arange(es, device=buf.device)).reshape(-1)
                    buf.reshape(-1)[idx] = pb
            else:
                r = torch.tensor(valid, dtype=torch.int64, device=kb.device)
                kb[r] = pb
                vb[r] = pb
            poisoned = True
    pre_k, pre_v = kb.clone(), vb.clone()
    pre_bufs = {n: (pre_k if n == "k" else pre_v if n == "v" else t.clone())
                for n, t in _cache_bufs(cases, kv).items()} if nat is not None else None       # MKCORR2-1
    wfields = _sgl_window_fields(C, kv, win)
    probe.begin()
    try:
        cases.call(case["args"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as exc:
        rec["exception"] = f"{type(exc).__name__}: {exc}"[-2000:]
        rec["traceback"] = traceback.format_exc()[-4000:]
    got = probe.take()
    rec.update(ports=got["ports"], info=got["info"], error_word=got["error"], sites=got["sites"])
    if not win:
        return rec
    ck = (pre_k != kb).reshape(kb.shape[0], -1)
    cv_ = (pre_v != vb).reshape(vb.shape[0], -1)
    row_changed = ck.any(-1) | cv_.any(-1)
    nbytes = ck.sum(-1) + cv_.sum(-1)
    mask = torch.ones_like(row_changed)
    cur = sorted({s for s in raw if s >= 0})
    if cur:
        mask[torch.tensor(cur, dtype=torch.int64, device=mask.device)] = False
    seq_lens = [int(x) for x in kv.seq_lens.reshape(-1).tolist()]
    pre, slots, post_slot, written = [], [], [], []
    # a verify batch (``cases_sglang_mt.VerifyKV``: ``q_per_req``): Q written rows per request, request-major, at
    # positions seq_len - Q .. seq_len - 1 of its window; a decode batch: one, at seq_len - 1
    q = _kv_q(kv)
    qv = q or 1
    slot_seq, slot_pos = [], []
    phys = []
    for j, w in enumerate(win):
        rows = kv.rows[j]
        f, L = int(w["first_block"]), int(w["seq_len"])
        pre.append(_sgl_pages(pre_k, pre_v, rows[f:L].to(torch.int64).to(kb.device)).cpu())
        phys.append([int(x) for x in rows[f:L].tolist()])       # MKCORR2-1: page b of window j is pool row phys[j][b]
        for t in range(qv):
            pos = L - qv + t
            slots.append(int(w["base"]) + pos - f)
            if q is not None:
                slot_seq.append(j)
                slot_pos.append(pos)
            s = raw[j * qv + t]
            if s < 0:           # a padding row writes nothing (its page: zeros, never compared as written)
                post_slot.append(torch.zeros_like(pre[-1][:1])[0] if pre[-1].shape[0] else
                                 torch.zeros(plo["kv_heads"], 1, (plo["qk"] + plo["v"]) * _elem(fmt), dtype=torch.uint8))
                written.append(True)
                continue
            pg = _sgl_pages(kb, vb, torch.tensor([s], dtype=torch.int64, device=kb.device))[0].cpu()
            post_slot.append(pg)
            if poisoned:
                K, V = kv_read_row(pg, plo, 0)
                written.append(not (bool(torch.isnan(K).any()) or bool(torch.isnan(V).any())))
            else:
                written.append(bool(row_changed[s]))
    md = getattr(kv, "md", None)
    nks = getattr(md, "num_kv_splits", None)
    rec["kv"] = {
        "slots": slots, "seq_lens": seq_lens, "block_size": 1, "windows": win, "pre": pre, "post_slot": post_slot,
        "slot_changed": written, "poisoned": poisoned, "outside_changed": int(nbytes[mask].sum()),
        "page_layout": plo, "sglang": True, "pool_slots": raw, "phys": phys,
    }
    if nat is not None:
        rec["kv"]["native"] = nat.check(case, kv, pre_bufs, ok=not rec.get("exception"))     # MKCORR2-1
    if q is not None:
        # token rows -> request / absolute position (chain_seq, judge_kv, _verify_extra); the prefixes P_r
        rec["kv"].update(q_per_req=q, slot_seq=slot_seq, slot_pos=slot_pos,
                         prefix_lens=[int(w["seq_len"]) - q for w in win])
    if wfields is not None:
        rec["kv"]["window_fields"] = wfields
    if torch.is_tensor(nks):
        # decode: one split count per sequence; verify: the batch's tensor as the backend set it (its own layout)
        flat = nks.detach().reshape(-1)
        rec["kv"]["num_kv_splits"] = (flat[:len(win)] if q is None else flat).cpu().clone()
    return rec


# from: kernel_workflow/layer/scripts/stage_probe.py:_kv_q:2091 @044c6464
def _kv_q(kv):
    """Q of a verify batch (``q_per_req``, ``cases_sglang_mt.VerifyKV``), None for a decode batch."""
    q = getattr(kv, "q_per_req", None)
    return None if q is None else int(q)


# from: kernel_workflow/layer/scripts/stage_probe.py:_save:2097 @044c6464
def _save(res, out):
    """torch.save through a temp file: a rank killed mid-save keeps its last complete record."""
    import torch
    tmp = f"{out}.tmp"
    torch.save(res, tmp)
    os.replace(tmp, out)


# from: kernel_workflow/layer/scripts/stage_cases.py:kv_slot_offsets_split:291 @044c6464
def kv_slot_offsets_split(slots, lay):
    """``kv_slot_offsets`` for a cache whose V lives in a second buffer (``layout.v_strides``): byte
    offsets ``[rows][heads][qk]`` into the K buffer and ``[rows][heads][v]`` into the V buffer."""
    es = KV_FMT_BYTES[lay["kv_fmt"]]
    st, vs, B = lay["kv_strides"], lay["v_strides"], int(lay["block_size"])
    koffs, voffs, valid = [], [], []
    for s in slots:
        s = int(s)
        valid.append(s >= 0)
        page, pos = (s // B, s % B) if s >= 0 else (0, 0)
        kh, vh = [], []
        for g in range(int(lay["kv_heads"])):
            kb = page * st["page"] + g * st["head"] + pos * st["pos"]
            vb = page * vs["page"] + g * vs["head"] + pos * vs["pos"]
            kh.append([(kb + j) * es for j in range(int(lay["qk"]))])
            vh.append([(vb + j) * es for j in range(int(lay["v"]))])
        koffs.append(kh)
        voffs.append(vh)
    return koffs, voffs, valid


# from: kernel_workflow/layer/scripts/stage_probe.py:parse_blocks:2240 @044c6464
def parse_blocks(s):
    out = []
    for x in str(s or DEFAULT_BLOCKS).split(","):
        x = x.strip().lower()
        if x:
            out.append("all" if x in ("all", "0", "default") else str(int(x)))
    return out or ["all"]



_SC = types.SimpleNamespace(POISON=POISON, KV_FMT_BYTES=KV_FMT_BYTES, kv_slot_offsets_split=kv_slot_offsets_split)


# ---------------------------------------------------------------------------
# J-P3 / J-P6 and the hook's sequences (new)
# ---------------------------------------------------------------------------

# new: S-16 / J-P6 (static half: what the frozen hook module says without running it); + MKDRAFT3-G2 drafter phases
def hook_phase_refusals(path, phases):
    """``[(phase, why)]`` of the declared ``phases`` the hook module at ``path`` cannot give probe sequences for,
    read from its source alone (CPU): no ``probe_sequences`` function; a body that only raises
    ``NotImplementedError`` (an unported stub); a module-level literal ``PROBE_KINDS`` (dict phase -> kinds) or
    ``PROBE_PHASES`` (sequence) that leaves the phase out; for a drafter phase (MKDRAFT3-G2) also a module that
    defines none of a ``DRAFT_HOOK_CALLS`` name at top level (and has no ``import *`` / module ``__getattr__``).
    Anything the source does not settle is left to the run."""
    try:
        with open(path) as fh:
            tree = ast.parse(fh.read(), filename=path)
    except (OSError, SyntaxError) as e:
        return [(p, f"the hook module {os.path.basename(path)} cannot be read ({type(e).__name__})") for p in phases]
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == HOOK_ENTRY), None)
    if fn is None:
        return [(p, f"{os.path.basename(path)} defines no {HOOK_ENTRY}") for p in phases]
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(getattr(s, "value", None), ast.Constant))]
    if len(body) == 1 and isinstance(body[0], ast.Raise):
        exc = body[0].exc
        name = (exc.func if isinstance(exc, ast.Call) else exc)
        if isinstance(name, ast.Name) and name.id == "NotImplementedError":
            return [(p, f"{HOOK_ENTRY} only raises NotImplementedError (not ported)") for p in phases]
    declared = None
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and n.targets[0].id in ("PROBE_KINDS", "PROBE_PHASES"):
            try:
                v = ast.literal_eval(n.value)
            except ValueError:
                continue
            declared = set(v) if isinstance(v, (dict, list, tuple, set)) else declared
    out = [] if declared is None else [(p, f"the hook's PROBE_KINDS / PROBE_PHASES leave {p} out") for p in phases
                                       if p not in declared]
    left = {p for p, _ in out}
    draft = [p for p in phases if p in DRAFT_PHASES and p not in left]
    if draft:
        missing = _draft_calls_missing(tree)
        if missing:
            out += [(p, f"the hook module defines no {missing}: {DRAFT_CALLS_WHY}") for p in draft]
    return out


# new: MKDRAFT3-G2
DRAFT_CALLS_WHY = ("the drafter probe runs native sub-steps through call_native and hands the seed / recycled hidden "
                   "to the next draft decode step through draft_seed / draft_carry / draft_bind (probe.py docstring, "
                   "'Drafter phases')")


# new: MKDRAFT3-G2 (static: the top-level names of a hook module; None = not settled by the source)
def _draft_calls_missing(tree):
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if a.name == "*":
                    return []                       # not settled by the source: left to the run
                names.add((a.asname or a.name).split(".")[0])
    if "__getattr__" in names:
        return []
    return [c for c in DRAFT_HOOK_CALLS if c not in names]


# new: S-16 (the env object the hook gets: whatever this rank's setup built is reachable through ``hooks``)
def hook_env(rk, phase, n_single):
    return types.SimpleNamespace(h=rk.h, meta=rk.meta, rank=rk.rank, world=rk.world, task=rk.task, hooks=rk.cases,
                                 phase=phase, n_single=int(n_single), steps=DEFAULT_STEPS, fresh_stride=FRESH_STRIDE)


# new: S-16 (replaces OLD build_sequences:1381 -- the frozen task's hook builds them); + MKDRAFT3-G2 drafter phases
def hook_sequences(rk, phases, steps, n_single, lay=None):
    """``(seqs {name: [case]}, blocked {phase: why})``: per declared phase, the hook's single / cached / fresh (decode)
    or tv_single / tv_cached / tv_fresh (target_verify). A hook without the entry, or one raising NotImplementedError
    for a declared phase, blocks that phase (never a pass on fewer sequences). A drafter phase (MKDRAFT3-G2):
    ``draft_hook_sequences`` (its own names, the hook calls, the facts, every sequence checked; ``lay``: the
    contract's kv_write layout -- candidate steps must then carry their KV window)."""
    fn = getattr(rk.cases, HOOK_ENTRY, None)
    seqs, blocked = {}, {}
    for phase in phases:
        if not callable(fn):
            blocked[phase] = f"the hook module has no {HOOK_ENTRY}"
            continue
        if phase in DRAFT_PHASES:
            got, why = draft_hook_sequences(rk, fn, phase, phases, steps, n_single, lay)
            if why:
                blocked[phase] = why
            else:
                seqs.update(got)
            continue
        names = PHASE_SEQS.get(phase)
        if names is None:
            blocked[phase] = f"phase {phase!r} has no probe sequences (only {sorted(PHASE_SEQS)})"
            continue
        for name in names:
            kind = seq_kind(name)
            n = int(n_single) if kind == "single" else int(steps)
            try:
                got = fn(hook_env(rk, phase, n_single), kind, phase, n)
            except NotImplementedError as exc:
                blocked[phase] = f"{HOOK_ENTRY}({kind!r}, {phase!r}) raised NotImplementedError: {exc}"[:600]
                break
            seqs[name] = list(got or [])
    return seqs, blocked


# ---------------------------------------------------------------------------
# Drafter phases (MKDRAFT3-G2): native sub-steps and the seed / hidden hand-over
# ---------------------------------------------------------------------------

# new: MKDRAFT3-G2
class DraftHandover(RuntimeError):
    """A drafter hand-over the probe cannot make as the framework would (fail closed: never a pass)."""


# new: MKDRAFT3-G2
class _DraftBlocked(NotImplementedError):
    """J-P6 native leg: a drafter phase draft_hook_sequences blocks (the reason is the message)."""


# new: MKDRAFT3-G2 (the seed rule of the task: facts/draft.json read from the live framework, meta.mt.draft declared)
def draft_seed_cfg(task, meta):
    """``(cfg, why)``: cfg = {reuse, width, pad, dtype, chain, q} from ``<task>/facts/draft.json`` ``seed`` and
    ``meta.mt.draft``; ``why`` (a blocked reason) when they are missing, disagree, or describe a hand-over this probe
    does not make (row map other than the last accepted row, a chain that does not reuse the extend seed on every
    draft decode step)."""
    d = ((meta or {}).get("mt") or {}).get("draft")
    if not isinstance(d, dict):
        return None, "meta.mt.draft missing (not a drafter task, mk.mt/2)"
    facts = _json(os.path.join(task, "facts", "draft.json"))
    if not isinstance(facts, dict) or not isinstance(facts.get("seed"), dict):
        return None, "facts/draft.json (seed) missing or unreadable: the seed hand-over is read from the framework"
    fs, decl = facts["seed"], d.get("seed") or {}
    reuse = fs.get("reuse")
    try:
        chain, q = int(d["chain"]), int(d["q_per_req"])
    except (KeyError, TypeError, ValueError):
        return None, f"meta.mt.draft chain / q_per_req unreadable ({d.get('chain')!r}, {d.get('q_per_req')!r})"
    if not isinstance(reuse, bool) or reuse != decl.get("reuse"):
        return None, f"facts.draft.seed.reuse {reuse!r} != meta.mt.draft.seed.reuse {decl.get('reuse')!r}"
    cfg = {"reuse": reuse, "width": None, "pad": None, "dtype": None, "chain": chain, "q": q}
    if not reuse:
        return cfg, None
    w, pad, dt = fs.get("width"), fs.get("pad"), fs.get("dtype")
    if fs.get("row_map") not in DRAFT_ROW_MAPS:
        return None, (f"facts.draft.seed.row_map {fs.get('row_map')!r}: the probe hands request r the extend row "
                      f"r * Q + a_r - 1 ({list(DRAFT_ROW_MAPS)}) only")
    if fs.get("chain_reuse") not in DRAFT_CHAIN_REUSE:
        return None, f"facts.draft.seed.chain_reuse {fs.get('chain_reuse')!r}: only {list(DRAFT_CHAIN_REUSE)}"
    if not (isinstance(w, int) and not isinstance(w, bool) and w >= 1 and w == decl.get("width")):
        return None, f"facts.draft.seed.width {w!r} != meta.mt.draft.seed.width {decl.get('width')!r}"
    if not (isinstance(pad, int) and not isinstance(pad, bool)):
        return None, f"facts.draft.seed.pad {pad!r} is not an integer"
    if dt not in ("int32", "int64"):
        return None, f"facts.draft.seed.dtype {dt!r}: int32 / int64"
    cfg.update(width=w, pad=pad, dtype=dt)
    return cfg, None


# new: MKDRAFT3-G2
def _step_kv(st):
    a = st.get("args") if isinstance(st, dict) else None
    return a[2] if isinstance(a, (tuple, list)) and len(a) >= 3 else None


# new: MKDRAFT3-G2 (the judge does not trust the hook's sequence: the plan's rules re-checked on what it returned)
def draft_seq_problems(seq, name, phase, phases, cfg, need_window=False):
    """Why the hook's drafter sequence ``name`` (for the frozen ``phase``; ``phases`` the declared ones) is not one the
    probe can run as the framework would ([] = it is): every step a draft sub-step with ``draft`` {phase, runs, cycle,
    sub, seed_from, accept_counts}; ``runs`` candidate exactly for the declared phases (the extend of ``dd_after_de``
    native); one KV object; cycles consecutive, each = its extend (sub 0) then ``chain`` decode steps in order (one
    extend for ``de_single``, one cycle for the single kinds, >= DRAFT_MIN_CYCLES for cached / fresh); the extend's
    T = R x Q with ``select`` = [r * Q + a_r - 1]; a decode step's seed from its own cycle's extend, its hidden from
    the step before it; a candidate step of a layer with a kv_write layout carries its KV window."""
    out = []
    if not isinstance(seq, list) or not seq:
        return [f"{name}: the hook returned no steps"]
    kv0 = _step_kv(seq[0])
    kind = seq_kind(name)
    ext, ext_i, cyc, sub_want = None, None, -1, 0
    for i, st in enumerate(seq):
        d = st.get("draft") if isinstance(st, dict) else None
        sp = st.get("phase") if isinstance(st, dict) else None
        if not isinstance(d, dict) or sp not in DRAFT_PHASES or d.get("phase") != sp:
            out.append(f"{name} step {i}: not a drafter sub-step (draft {{phase, runs, ...}} with the step's phase)")
            continue
        want = "native" if (sp not in phases or (name == "dd_after_de" and sp == DRAFT_EXTEND)) else "candidate"
        if d.get("runs") != want:
            out.append(f"{name} step {i} ({sp}): runs {d.get('runs')!r}, the probe runs it {want} (the declared "
                       f"phases {list(phases)})")
        if kv0 is None or _step_kv(st) is not kv0:
            out.append(f"{name} step {i}: not on the sequence's one KV object (args[2])")
        if want == "candidate" and need_window and not (st.get("window") or st.get("mwin")):
            out.append(f"{name} step {i}: a candidate step without its KV window: the draft KV write cannot be judged")
        c, sub = d.get("cycle"), d.get("sub")
        if sp == DRAFT_EXTEND:
            if c != cyc + 1 or sub != 0:
                out.append(f"{name} step {i}: extend of cycle {c} sub {sub} (want cycle {cyc + 1}, sub 0)")
            cyc, ext, ext_i, sub_want = (c if isinstance(c, int) else cyc + 1), st, i, 1
            acc = d.get("accept_counts")
            try:
                acc = [int(a) for a in acc]
                T, R = int(st.get("T")), len(acc)
                Q = T // R if R else 0
                ok = R >= 1 and Q >= 2 and T == R * Q and Q == cfg["q"] and all(1 <= a <= Q for a in acc)
            except (TypeError, ValueError, ZeroDivisionError):
                ok, acc, Q = False, [], 0
            if not ok:
                out.append(f"{name} step {i}: extend T {st.get('T')!r} / accept counts {d.get('accept_counts')!r} are "
                           f"not R x Q (Q {cfg['q']}) with 1 <= a_r <= Q")
            elif [int(x) for x in st.get("select") or []] != [r * Q + a - 1 for r, a in enumerate(acc)]:
                out.append(f"{name} step {i}: select {st.get('select')!r} != r * Q + a_r - 1 (the last accepted row)")
            continue
        if ext is None or c != cyc or sub != sub_want:
            out.append(f"{name} step {i}: decode of cycle {c} sub {sub} (want cycle {cyc} sub {sub_want} after its "
                       f"extend)")
        sub_want += 1
        if ext is not None:
            R = len(ext["draft"].get("accept_counts") or [])
            if int(st.get("T") or -1) != R:
                out.append(f"{name} step {i}: decode T {st.get('T')!r} != the extend's R {R}")
            if cfg["reuse"] and d.get("seed_from") != ext_i:
                out.append(f"{name} step {i}: seed from step {d.get('seed_from')!r}, not its own cycle's extend "
                           f"{ext_i} (the seed is refreshed every cycle)")
    cycles = sorted({s["draft"].get("cycle") for s in seq if isinstance(s.get("draft"), dict)}, key=str)
    per = {}
    for s in seq:
        if isinstance(s.get("draft"), dict):
            per[s["draft"].get("cycle")] = per.get(s["draft"].get("cycle"), 0) + 1
    if name == "de_single":
        if len(seq) != 1 or seq[0].get("phase") != DRAFT_EXTEND:
            out.append(f"{name}: {len(seq)} step(s), want exactly one draft_extend")
    else:
        bad = {c: n for c, n in per.items() if n != 1 + cfg["chain"]}
        if bad:
            out.append(f"{name}: cycle sub-step counts {bad} != 1 + chain {cfg['chain']}")
        if kind == "single" and len(cycles) != 1:
            out.append(f"{name}: {len(cycles)} cycles, want 1")
        if kind in ("cached", "fresh") and len(cycles) < DRAFT_MIN_CYCLES:
            out.append(f"{name}: {len(cycles)} cycle(s) < {DRAFT_MIN_CYCLES} (the seed refresh is not exercised)")
    if not any(isinstance(s.get("draft"), dict) and s["draft"].get("runs") == "candidate" and s.get("phase") == phase
               for s in seq):
        out.append(f"{name}: no candidate step of the asked phase {phase}")
    return out


# new: MKDRAFT3-G2 (hook_sequences of one drafter phase)
def draft_hook_sequences(rk, fn, phase, phases, steps, n_single, lay=None, names=None):
    """``({name: [step]}, None)`` or ``({}, why)`` (the phase blocked) for drafter ``phase``: the hook calls
    (DRAFT_HOOK_CALLS), the seed rule (draft_seed_cfg), then per DRAFT_PHASE_SEQS name the hook's sequence of its
    kind, checked by draft_seq_problems (``names``: only these). Each step gets ``draft.seed_reuse`` / seed_width /
    seed_pad / seed_dtype (the probe hands a seed iff seed_reuse, in the facts' form)."""
    miss = [c for c in DRAFT_HOOK_CALLS if not callable(getattr(rk.cases, c, None))]
    if miss:
        return {}, f"the hook module has no {miss}: {DRAFT_CALLS_WHY}"
    cfg, why = draft_seed_cfg(rk.task, rk.meta)
    if why:
        return {}, f"drafter probe: {why}"
    seqs = {}
    for name in DRAFT_PHASE_SEQS[phase]:
        if names is not None and name not in names:
            continue
        kind = seq_kind(name)
        n = int(n_single) if kind == "single" else int(steps)
        try:
            got = fn(hook_env(rk, phase, n_single), kind, phase, n)
        except NotImplementedError as exc:
            return {}, f"{HOOK_ENTRY}({kind!r}, {phase!r}) raised NotImplementedError: {exc}"[:600]
        got = list(got or [])
        probs = draft_seq_problems(got, name, phase, phases, cfg, need_window=lay is not None)
        if probs:
            return {}, (f"drafter probe: the hook's {kind} sequence for {phase} is not one the probe can run as the "
                        f"framework would: {'; '.join(probs[:3])}")[:900]
        for st in got:
            st["draft"] = dict(st["draft"], seed_reuse=bool(cfg["reuse"]), seed_width=cfg["width"],
                               seed_pad=cfg["pad"], seed_dtype=cfg["dtype"])
        seqs[name] = got
    return seqs, None


# new: MKDRAFT3-G2 (the framework's hand-over of the seed: request r reads extend row r * Q + a_r - 1)
def draft_seed_rows(full, ext):
    """The seed rows a draft decode step gets: ``full`` (``draft_seed`` of the extend ``ext``: [T, W] as the
    framework's capture holds it) at ``select`` = r * Q + a_r - 1; width / dtype / pad of the task's facts
    (``ext["draft"]`` seed_width / seed_dtype / seed_pad) checked, the tensor otherwise untouched (a copy)."""
    torch = _torch()
    d = ext["draft"]
    acc = [int(a) for a in d["accept_counts"]]
    R = len(acc)
    Q = int(ext["T"]) // R
    sel = [r * Q + a - 1 for r, a in enumerate(acc)]
    if [int(x) for x in ext.get("select") or []] != sel:
        raise DraftHandover(f"extend select {ext.get('select')} != r * Q + a_r - 1 {sel}")
    if not torch.is_tensor(full) or full.dim() != 2 or tuple(full.shape) != (R * Q, int(d["seed_width"])):
        raise DraftHandover(f"draft_seed returned {type(full).__name__} "
                            f"{tuple(full.shape) if torch.is_tensor(full) else ''}, want [T {R * Q}, W "
                            f"{d['seed_width']}] (facts.draft.seed.width)")
    if str(full.dtype).replace("torch.", "") != d["seed_dtype"]:
        raise DraftHandover(f"draft_seed dtype {full.dtype} != facts.draft.seed.dtype {d['seed_dtype']}")
    neg = full < 0
    if bool(neg.any()) and bool((full[neg] != int(d["seed_pad"])).any()):
        raise DraftHandover(f"draft_seed holds negative entries other than the pad {d['seed_pad']}")
    return full.index_select(0, torch.tensor(sel, dtype=torch.long, device=full.device)).clone()


# new: MKDRAFT3-G2 (``cases`` for probe_call that keeps the layer's return value; everything else delegated)
class _OutTap:
    def __init__(self, cases):
        self._cases = cases
        self.out = None

    def call(self, args):
        self.out = None
        self.out = self._cases.call(args)
        return self.out

    def __getattr__(self, name):
        return getattr(self._cases, name)


# new: MKDRAFT3-G2 (the carry into draft decode step i: the seed of its extend, the hidden of the step before it)
def draft_carry_into(cases, seq, i, outs, seeds):
    """``carry`` for draft decode step ``i``: ``seed_topk`` = draft_seed_rows(seed of ``seed_from``) when the task
    reuses the seed; ``hidden_prev`` / ``input_embeds`` = ``draft_carry`` of step i-1's outputs at its rows (the
    extend: ``select``; a decode step: all R)."""
    torch = _torch()
    st, p = seq[i], seq[i - 1]
    carry = {}
    if st["draft"].get("seed_reuse"):
        src = int(st["draft"]["seed_from"])
        if src not in seeds:
            raise DraftHandover(f"step {i}: the seed of step {src} was not produced")
        carry[DRAFT_SEED_INPUT] = draft_seed_rows(seeds[src], seq[src])
    nxt = cases.draft_carry(p, outs.get(i - 1))
    R = int(st["T"])
    for k in DRAFT_CARRY_KEYS:
        v = nxt.get(k) if isinstance(nxt, dict) else None
        if not torch.is_tensor(v) or v.dim() < 1 or int(v.shape[0]) != int(p["T"]):
            raise DraftHandover(f"step {i}: draft_carry of step {i - 1} gave {k} "
                                f"{tuple(v.shape) if torch.is_tensor(v) else type(v).__name__}, want [T {p['T']}, ...]")
        rows = list(p["select"]) if p["phase"] == DRAFT_EXTEND else list(range(R))
        carry[k] = v.index_select(0, torch.tensor(rows, dtype=torch.long, device=v.device))
    return carry


# new: MKDRAFT3-G2 (rank side: one drafter sequence, in order, native sub-steps natively, the hand-over in between)
def draft_run_seq(cases, probe, name, seq, rep, agree, bs=None, lay=None):
    """``(calls, natives, stop)``. Per step i: a draft decode step first gets its carry (``draft_carry_into``) through
    ``cases.draft_bind(step, carry)``; then a ``native`` step runs ``cases.call_native(args)`` inside the probe sink
    (it must export nothing: ``ported``), a ``candidate`` step runs ``probe_call`` (ports, KV, as any probe call;
    ``seed_in``: the seed rows handed over, ``draft``: the step's plan); an extend's ``draft_seed(step, out)`` is kept
    for the decode steps of its cycle (``seed_given`` on a candidate extend's record). Any failure of the hand-over is
    recorded (``natives[-1]["exception"]``) and stops the sequence; ``agree(ok)`` after every step (all ranks)."""
    torch = _torch()
    calls, natives, outs, seeds = [], [], {}, {}
    tap = _OutTap(cases)
    for i, st in enumerate(seq):
        d = st["draft"]
        meta = {"seq": name, "step": i, "repeat": rep, "phase": st["phase"], "cycle": d.get("cycle"),
                "sub": d.get("sub"), "runs": d.get("runs"), "seed_from": d.get("seed_from")}
        seed_in = None
        try:
            if st["phase"] == DRAFT_DECODE:
                carry = draft_carry_into(cases, seq, i, outs, seeds)
                seed_in = carry.get(DRAFT_SEED_INPUT)
                new = cases.draft_bind(st, carry)
                if new is not None:
                    if _step_kv({"args": new}) is not _step_kv(st):
                        raise DraftHandover(f"step {i}: draft_bind returned args on another KV object")
                    st = dict(st, args=new)
        except Exception as exc:  # noqa: BLE001 -- recorded: the sequence cannot go on as the framework's
            natives.append(dict(meta, exception=f"hand-over: {type(exc).__name__}: {exc}"[-1500:], ports=[],
                                handover=True, traceback=traceback.format_exc()[-3000:]))
            agree(False)
            return calls, natives, True
        out, ok, c = None, True, None
        if d.get("runs") == "native":
            n = dict(meta, exception=None, ports=[])
            probe.begin()
            try:
                out = cases.call_native(st["args"])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception as exc:  # noqa: BLE001
                n["exception"] = f"{type(exc).__name__}: {exc}"[-1500:]
                n["traceback"] = traceback.format_exc()[-3000:]
            got = probe.take() or {}
            n["ports"] = sorted(f"{sid}.{p}" for sid, ps in (got.get("ports") or {}).items() for p in (ps or {}))
            n["error_word"] = got.get("error")
            natives.append(n)
            ok = not (n["exception"] or n["ports"] or n["error_word"])
        else:
            try:
                c = probe_call(tap, probe, st, bs, lay)
            except Exception as exc:  # the probe sink / the KV snapshot, outside the layer call (as rank_main)
                c = {"src": st.get("src"), "width": 1, "ports": {}, "info": {}, "error_word": 0, "sites": {},
                     "kv": None, "exception": f"{type(exc).__name__}: {exc}"[-2000:],
                     "traceback": traceback.format_exc()[-4000:]}
            out = tap.out
            c.update(seq=name, step=i, repeat=rep)
            c["draft"] = dict(meta, accept_counts=list(d.get("accept_counts") or []),
                              select=list(st.get("select") or []), seed_reuse=bool(d.get("seed_reuse")))
            if seed_in is not None:
                c["seed_in"] = seed_in.detach().cpu().clone()
            calls.append(c)
            ok = not (c["error_word"] or c["exception"])
        outs[i] = out
        if ok and st["phase"] == DRAFT_EXTEND and d.get("seed_reuse"):
            try:
                full = cases.draft_seed(st, out)
                draft_seed_rows(full, st)               # its form checked where it is produced
                seeds[i] = full
                if c is not None:
                    c["seed_given"] = full.detach().cpu().clone()
            except Exception as exc:  # noqa: BLE001
                natives.append(dict(meta, exception=f"hand-over: draft_seed: {type(exc).__name__}: {exc}"[-1500:],
                                    ports=[], handover=True))
                ok = False
        if not agree(ok):
            return calls, natives, True
    return calls, natives, False


# new: MKDRAFT3-G2 (J-P6 on the NATIVE leg for a drafter phase: the fresh sequence's extend, poisoned or not, then
# its first decode step with the hand-over; every step through call_native)
def draft_jp6_out(cases, seq, poison):
    """(step 1's outputs, poisoned bytes) of the drafter fresh sequence ``seq`` on the native layer."""
    torch = _torch()
    if len(seq) < 2 or seq[0].get("phase") != DRAFT_EXTEND or seq[1].get("phase") != DRAFT_DECODE:
        raise ValueError("the drafter fresh sequence does not start with an extend and a decode step (J-P6 needs 2)")
    pools = _state_tensors(_kv_of(seq[0]["args"]))
    before = [_bytes(t).clone() for t in pools]
    out0 = cases.call_native(seq[0]["args"])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seeds = {}
    if seq[0]["draft"].get("seed_reuse"):
        seeds[0] = cases.draft_seed(seq[0], out0)
    written = sum(_poison_written(t, b) for t, b in zip(pools, before)) if poison else None
    carry = draft_carry_into(cases, seq, 1, {0: out0}, seeds)
    new = cases.draft_bind(seq[1], carry)
    out1 = cases.call_native(new if new is not None else seq[1]["args"])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out1, written


# new: MKDRAFT3-G2 (judge side: the hand-over the candidate's ports show)
def _leaf_ports(contract, kind, word):
    """[(stage, port)] of the contract's ``kind`` ("inputs" / "outputs") ports whose name's leaf contains ``word``."""
    return [(s["id"], p.get("name")) for s in contract.order for p in s.get(kind) or []
            if word in str(p.get("name") or "").rsplit(".", 1)[-1].lower()]


# new: MKDRAFT3-G2
def _as_int(t, shape):
    torch = _torch()
    if not torch.is_tensor(t) or t.numel() != math.prod(shape):
        return None
    return t.detach().cpu().reshape(shape).to(torch.int64)


# new: MKDRAFT3-G2
def draft_problems(contract, records, family=None):
    """The drafter hand-over checks over the recorded calls (``[]`` for records without drafter steps):
    - a native sub-step that raised, whose hand-over failed (contract), or that exported probe ports (census: the
      call the probe made through ``call_native`` ran the candidate kernel);
    - a candidate draft decode step: every stage input port carrying the seed (leaf ``seed_topk``, the family's
      deferred input) equals, exactly, the rows the probe handed over (``seed_in`` = the extend's ``draft_seed`` at
      r * Q + a_r - 1); no such port -> probe_ports; a different one -> state_write, named (row 0 for every request,
      the previous cycle's seed, the kernel's own);
    - a candidate draft extend whose seed a later step reads: its ``seed_out`` port has the index set, per row, of
      what the framework hands over from its outputs (``seed_given``); no such port -> probe_ports."""
    torch = _torch()
    names = [str(k).lower() for k in ((((family or {}).get("state") or {}).get("deferred_state") or {})
                                      .get("inputs") or {})] or [DRAFT_SEED_INPUT]
    seed_in_ports = sorted({sp for w in names for sp in _leaf_ports(contract, "inputs", w)})
    seed_out_ports = _leaf_ports(contract, "outputs", DRAFT_SEED_OUTPUT)
    out = []
    for cfg in (records or {}).get("configs") or []:
        b = cfg.get("blocks")
        for r, rec in sorted((cfg.get("ranks") or {}).items()):
            for n in rec.get("draft_native") or []:
                where = f"rank {r} blocks {b} {n.get('seq')} step {n.get('step')} ({n.get('phase')}, repeat {n.get('repeat')})"
                if n.get("exception"):
                    out.append(f"contract: drafter {'hand-over' if n.get('handover') else 'native sub-step'} failed at "
                               f"{where}: {n['exception']}"[:900])
                elif n.get("ports") or n.get("error_word"):
                    out.append(f"census: drafter native sub-step {where} exported probe ports "
                               f"{list(n.get('ports') or [])[:6]} (error word {n.get('error_word')}): the call the probe "
                               f"made through call_native ran the candidate kernel; a native sub-step must run the "
                               f"framework's own layer")
            calls = [c for c in rec.get("calls") or [] if isinstance(c.get("draft"), dict)]
            by = {}
            for c in calls:
                by.setdefault((c.get("seq"), c.get("repeat")), []).append(c)
            for (sq, rep), cs in sorted(by.items(), key=lambda x: (str(x[0][0]), x[0][1] or 0)):
                cs = sorted(cs, key=lambda c: int(c["step"]))
                # the extend steps whose seed a later step (candidate or native) of this sequence reads
                consumed = {int(x["seed_from"]) for x in [c["draft"] for c in cs] + [
                    n for n in rec.get("draft_native") or [] if (n.get("seq"), n.get("repeat")) == (sq, rep)]
                    if x.get("phase") == DRAFT_DECODE and x.get("seed_from") is not None}
                prev_seed = {}
                for c in cs:
                    dd = c["draft"]
                    where = f"rank {r} blocks {b} {sq} step {c['step']} (cycle {dd.get('cycle')}, {dd.get('phase')}, " \
                            f"repeat {rep})"
                    if c.get("exception") or c.get("error_word"):
                        continue                                    # judged as any failed call
                    ports = c.get("ports") or {}
                    if dd.get("phase") == DRAFT_DECODE and dd.get("seed_reuse"):
                        si = c.get("seed_in")
                        if not torch.is_tensor(si):
                            out.append(f"contract: drafter {where}: no seed was handed over (seed reuse)")
                            continue
                        got = [(sid, p, (ports.get(sid) or {}).get(p)) for sid, p in seed_in_ports]
                        got = [g for g in got if g[2] is not None]
                        if not got:
                            out.append(f"probe_ports: drafter {where}: no stage input port carries the seed "
                                       f"({names}) -- the seed the kernel read must be a readable port "
                                       f"(declared: {[f'{s}.{p}' for s, p in seed_in_ports] or 'none'})")
                            continue
                        want = si.to(torch.int64)
                        for sid, p, t in got:
                            v = _as_int(t, tuple(want.shape))
                            if v is not None and torch.equal(v, want):
                                continue
                            out.append(f"state_write: drafter seed hand-over {where}: port {sid}.{p} is not the seed "
                                       f"the framework hands over (extend step {dd.get('seed_from')} at rows "
                                       f"r * Q + a_r - 1): "
                                       f"{_seed_diag(v, want, prev_seed.get(dd.get('cycle', 0) - 1))}")
                            break
                        prev_seed[dd.get("cycle")] = want
                    elif dd.get("phase") == DRAFT_EXTEND and dd.get("seed_reuse") and int(c["step"]) in consumed:
                        sg = c.get("seed_given")
                        got = [(sid, p, (ports.get(sid) or {}).get(p)) for sid, p in seed_out_ports]
                        got = [g for g in got if g[2] is not None]
                        if not torch.is_tensor(sg):
                            out.append(f"contract: drafter {where}: the extend's seed (draft_seed) was not recorded")
                            continue
                        if not got:
                            out.append(f"probe_ports: drafter {where}: the extend's seed is read by later steps but no "
                                       f"output port carries it ({DRAFT_SEED_OUTPUT})")
                            continue
                        want = torch.sort(sg.to(torch.int64), dim=-1).values
                        for sid, p, t in got:
                            v = _as_int(t, tuple(sg.shape))
                            if v is not None and torch.equal(torch.sort(v, dim=-1).values, want):
                                continue
                            out.append(f"state_write: drafter seed hand-over {where}: what the framework hands over "
                                       f"from the extend's outputs (draft_seed) is not the index set of its port "
                                       f"{sid}.{p}")
                            break
    return out


# new: MKDRAFT3-G2 (what a wrong seed port is, in words)
def _seed_diag(v, want, prev):
    torch = _torch()
    if v is None:
        return f"shape / size differs from the handed-over [{', '.join(str(x) for x in want.shape)}]"
    rows = [i for i in range(want.shape[0]) if not torch.equal(v[i], want[i])]
    words = []
    if want.shape[0] >= 2 and torch.equal(v, want[:1].expand_as(want)):
        words.append("row 0 for every request (the row map is r * Q + a_r - 1)")
    if prev is not None and tuple(prev.shape) == tuple(want.shape) and torch.equal(v, prev):
        words.append("the previous cycle's seed (stale: the seed is refreshed every cycle)")
    return (f"{len(rows)} of {want.shape[0]} request row(s) differ (first: request {rows[0] if rows else None})"
            + (f"; it is {' and '.join(words)}" if words else ""))


# new: J-P6 (lengths: every declared phase yields its three sequences, single >= 1 case, cached / fresh >= steps)
def j_p6_problems(seqs, steps, phases=("decode",), fresh_dep=None):
    out = []
    for phase in phases:
        for name in PHASE_SEQS.get(phase) or DRAFT_PHASE_SEQS.get(phase, ()):     # + MKDRAFT3-G2
            n = seqs.get(name)
            need = 1 if seq_kind(name) == "single" else int(steps)
            if n is None:
                out.append(f"contract: J-P6: phase {phase}: the hook gave no {name} sequence")
            elif int(n) < need:
                out.append(f"contract: J-P6: phase {phase}: {name} has {n} step(s), the probe needs {need}")
    for phase, d in sorted((fresh_dep or {}).items()):
        if d.get("error"):
            out.append(f"contract: J-P6: phase {phase}: the fresh-dependence run failed: {d['error']}"[:800])
        elif not d.get("written"):
            out.append(f"contract: J-P6: phase {phase}: step 0 of the fresh sequence wrote no state the probe can see "
                       f"(no pool byte changed): the fresh sequence is not a fresh state")
        elif not d.get("changed"):
            out.append(f"contract: J-P6: phase {phase}: the fresh sequence does not read its own earlier writes (step 0's "
                       f"state writes replaced by poison left step 1's NATIVE output unchanged, max_rel_err "
                       f"{d.get('err')}): the hook re-seeds the state per step, or step 1 does not attend to step 0 "
                       f"(a layer that legitimately ignores its last write, e.g. window 0, is refused here: OPEN-B7, "
                       f"report it)")
    return out


# new: J-P3 (ports: declared dtype / shape; family probe_hints carried state among the stage inputs)
def j_p3_problems(contract, records, family=None, iface=None):
    out = []
    seen = set()
    for cfg in (records or {}).get("configs") or []:
        for r, rec in sorted((cfg.get("ranks") or {}).items()):
            for c in rec.get("calls") or []:
                for sid, ports in (c.get("ports") or {}).items():
                    if sid not in contract.by_id:
                        continue
                    for name, t in (ports or {}).items():
                        spec = contract.port_spec(sid, name)
                        if not spec or not hasattr(t, "dtype") or (sid, name) in seen:
                            continue
                        dt = port_dtype(spec)
                        shp = port_shape(spec, c.get("width", 1))
                        bad = []
                        if dt and str(t.dtype).replace("torch.", "") != dt:
                            bad.append(f"dtype {str(t.dtype).replace('torch.', '')} != declared {spec.get('dtype')}")
                        if shp is not None and math.prod(shp) != t.numel():
                            bad.append(f"{t.numel()} elements != declared shape {spec.get('shape')}")
                        if bad:
                            seen.add((sid, name))
                            out.append(f"probe_ports: J-P3: {sid}.{name} (rank {r}, {c.get('seq')} step "
                                       f"{c.get('step')}): {'; '.join(bad)}")
    inputs = [i.get("name") or "" for s in contract.order for i in s.get("inputs") or []]
    # MKE2E-3: a bare 'deferred_state' carry names the whole group (kernel-ut family.py F-L9): every member of
    # state.deferred_state.inputs must be a readable port (an empty group keeps the literal word: fails as before)
    fdef = (((family or {}).get("state") or {}).get("deferred_state") or {})
    group = list(fdef.get("inputs") or {})
    # MKE2E-4: the family declares the group optional and the task's frozen iface (run/layer_iface.json) has no
    # such deferred input -> no port can carry it; without an iface nothing is skipped (unchanged)
    have = {str(k).lower() for k in ((((iface or {}).get("state") or {}).get("deferred") or {}).get("inputs") or {})}

    def opt_absent(leaf):
        return bool(fdef.get("optional")) and iface is not None and leaf not in have
    for hint in (family or {}).get("probe_hints") or []:
        carries = []
        for carried in hint.get("carries") or []:
            carries += [f"deferred_state.{m}" for m in group] if str(carried) == "deferred_state" and group \
                else [carried]
        for carried in carries:
            leaf = str(carried).rsplit(".", 1)[-1].lower()
            if str(carried).startswith("deferred_state.") and opt_absent(leaf):
                continue                # MKE2E-4: an optional deferred input this layer's frozen iface does not have
            if leaf and not any(leaf in str(n).lower() for n in inputs):
                out.append(f"probe_ports: J-P3: the family's probe hint {hint.get('name')!r} carries {carried!r} but no "
                           f"stage input port of stages.json names it (the carried state must be a readable port)")
    return out


# new: J-P6 fresh dependence (native leg): the pool tensors of a case's KV object
def _state_tensors(kv):
    if kv is None:
        return []
    if _is_multi(kv):
        return [b[1] for _, b in sorted(kv.bufs.items())]
    if getattr(kv, "cache", None) is not None:
        return [kv.cache]
    if getattr(kv, "kv_buffers", None) is not None:
        return list(kv.kv_buffers)
    return []


# new: J-P6
def _bytes(t):
    import torch
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


# new: J-P6 (poison exactly the bytes step 0 wrote: NaN in a float pool, 0x7F in a byte pool)
def _poison_written(t, before):
    import torch
    changed = _bytes(t) != before
    if not bool(changed.any()):
        return 0
    if t.is_floating_point():
        es = t.element_size()
        el = changed.reshape(-1, es).any(-1).reshape(t.shape)
        t[el] = float("nan")
    else:   # MKE2E-1: a strided byte view (row-major byte order = _bytes) poisons a non-contiguous pool in place
        try:    # (vLLM hybrid GDN state: int8 page view [n,1,1,B] with a padded block stride, T16)
            tb = t.view(torch.uint8)
        except RuntimeError as e:   # element size > 1 and last dim not unit-stride: no byte view exists
            raise ValueError(f"J-P6: byte pool {tuple(t.shape)} stride {t.stride()} cannot be poisoned: {e}")
        tb[changed.reshape(tb.shape)] = 0x7F
    return int(changed.sum())


# new: J-P6
def _flat_outs(x):
    import torch
    if torch.is_tensor(x):
        return [x.detach().float().cpu()]
    if isinstance(x, (tuple, list)):
        return [t for e in x for t in _flat_outs(e)]
    return []


# new: J-P6 (max |a-b| / (|a| + RMS(a)) over the outputs; non-finite where a was finite = changed)
def _out_change(a, b):
    import torch
    worst = 0.0
    for x, y in zip(_flat_outs(a), _flat_outs(b)):
        if x.shape != y.shape:
            return float("inf")
        fin = torch.isfinite(x)
        if bool((fin & ~torch.isfinite(y)).any()):
            return float("inf")
        if not bool(fin.any()):
            continue
        d = (x - y).abs()[fin]
        rms = float(x[fin].pow(2).mean().sqrt())
        e = float((d / (x[fin].abs() + rms + 1e-30)).max()) if d.numel() else 0.0
        worst = max(worst, e)
    return worst


# new: J-P6 (one rank, native leg: fresh twice, the second time with step 0's writes poisoned before step 1)
def jp6_rank_main(task, out, phases, steps):
    import torch
    res = {"rank": int(os.environ.get("RANK", 0)), "fresh_dep": {}, "error": None}
    rk = None
    try:
        mp = _load_mp(task)
        mp._die_with_parent()
        rk = mp._Rank(task)
        tol = float(rk.meta.get("tol") or 0) or None
        fn = getattr(rk.cases, HOOK_ENTRY, None)
        for phase in phases:
            d = {"phase": phase}
            res["fresh_dep"][phase] = d
            try:
                outs = []
                for poison in (False, True):
                    if phase in DRAFT_PHASES:           # MKDRAFT3-G2: extend then decode 1 with the hand-over
                        fresh = DRAFT_PHASE_SEQS[phase][2]
                        got, why = draft_hook_sequences(rk, fn, phase, phases, max(2, int(steps)), DEFAULT_CASES,
                                                        names=(fresh,))
                        if why:
                            raise _DraftBlocked(why)
                        out1, w = draft_jp6_out(rk.cases, got[fresh], poison)
                        if poison:
                            d["written"] = w
                        outs.append([t.clone() for t in _flat_outs(out1)])
                        continue
                    seq = list(fn(hook_env(rk, phase, DEFAULT_CASES), "fresh", phase, max(2, int(steps))) or [])
                    if len(seq) < 2:
                        raise ValueError(f"the fresh sequence has {len(seq)} step(s) (J-P6 needs 2)")
                    pools = _state_tensors(_kv_of(seq[0]["args"]))
                    before = [_bytes(t).clone() for t in pools]
                    rk.cases.call(seq[0]["args"])
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    if poison:
                        d["written"] = sum(_poison_written(t, b) for t, b in zip(pools, before))
                    out1 = rk.cases.call(seq[1]["args"])
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    outs.append([t.clone() for t in _flat_outs(out1)])
                err = _out_change(outs[0], outs[1])
                d.update(err=err, tol=tol, changed=bool(not math.isfinite(err) or (tol is not None and err > tol)))
            except _DraftBlocked as exc:        # MKDRAFT3-G2: the drafter phase blocked (draft_hook_sequences)
                d["blocked"] = str(exc)[:900]
            except NotImplementedError as exc:
                d["blocked"] = f"{HOOK_ENTRY}('fresh', {phase!r}) raised NotImplementedError: {exc}"[:600]
            except Exception as exc:  # noqa: BLE001 -- recorded; judged as a J-P6 problem
                d["error"] = f"{type(exc).__name__}: {exc}"[-1500:]
                d["traceback"] = traceback.format_exc()[-3000:]
            if not rk.ctl.agree(not d.get("error")):
                break
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-4000:]}"
    finally:
        with open(out, "w") as fh:
            json.dump(res, fh, default=str)
        if rk is not None and not res["error"]:
            try:
                rk.close()
            except Exception:  # noqa: BLE001
                pass
    return 1 if res["error"] else 0


# ---------------------------------------------------------------------------
# GPU side (moved, the sequences from the hook)
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/stage_probe.py:_load_mp:1197 @044c6464 cut: the task's runtime is mk_ut/rank_exec.py
def _load_mp(task):
    spec = importlib.util.spec_from_file_location("mk_ut_rank_exec", os.path.join(task, "mk_ut", "rank_exec.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mk_ut_rank_exec"] = mod
    spec.loader.exec_module(mod)
    return mod


# from: kernel_workflow/layer/scripts/stage_probe.py:rank_main:2105 @044c6464 cut: build_sequences -> hook_sequences (the task's probe_sequences, S-16); a phase the hook blocks is recorded (blocked) and nothing else runs; the sequence lengths recorded (J-P6); + MKDRAFT3-G2 the drafter sequences (draft_run_seq, draft_native)
def rank_main(task, out, steps, repeats, n_single, kv_layout=None, phases=("decode",)):
    import torch
    res = {"rank": int(os.environ.get("RANK", 0)), "blocks": os.environ.get("MK_PROBE_BLOCKS", "all"),
           "calls": [], "error": None, "blocked": {}, "sequences": {}}
    if any(p in DRAFT_PHASES for p in phases):
        res["draft_native"] = []           # MKDRAFT3-G2: the native sub-steps / hand-over failures (draft_problems)
    rk = None
    try:
        mp = _load_mp(task)
        mp._die_with_parent()
        mp._cap_file_size()
        rk = mp._Rank(task)
        cases, h, meta = rk.cases, rk.h, rk.meta
        probe = _probe_mod(task)
        lay = _json(kv_layout) if kv_layout else None
        # MKCORR2-1: every target call's caches are judged against the native layer's write (not on a drafter's phases)
        nat = NativeWrites(cases, mp, h, (meta.get("candidate_bind") or {}).get("target"), agree=rk.ctl.agree,
                           probe=probe)     # draft_run_seq's calls never get it (review R10)
        bs = None
        try:
            S0 = cases._C.steps[0] if _decoder(cases) is not None else None
            bs = int(((S0 or {}).get("extra") or {}).get("block_size") or 0) or None
        except Exception:
            bs = None
        stop = False
        for rep in range(repeats):
            seqs, blocked = (hook_sequences(rk, phases, steps, n_single, lay) if "draft_native" in res
                             else hook_sequences(rk, phases, steps, n_single))
            if blocked:
                res["blocked"] = blocked
                break
            if rep == 0:
                res["sequences"] = {k: len(v) for k, v in seqs.items()}
            for name in [x for x in ALL_SEQS if x in seqs]:
                for k, case in enumerate(seqs[name]):
                    try:
                        c = probe_call(cases, probe, case, bs, lay, nat=nat)
                    except Exception as exc:  # the probe sink / the KV snapshot, outside the layer call
                        c = {"src": case.get("src"), "width": 1, "ports": {}, "info": {}, "error_word": 0,
                             "sites": {}, "kv": None, "exception": f"{type(exc).__name__}: {exc}"[-2000:],
                             "traceback": traceback.format_exc()[-4000:]}
                    c.update(seq=name, step=k, repeat=rep)
                    res["calls"].append(c)
                    _save(res, out)
                    if not rk.ctl.agree(not (c["error_word"] or c["exception"])):
                        stop = True
                        break
                if stop:
                    break
            # MKDRAFT3-G2: the drafter sequences, each in order with its native sub-steps and hand-over
            for name in [x for x in DRAFT_SEQS if x in seqs]:
                if stop:
                    break
                dc, dn, stop = draft_run_seq(cases, probe, name, seqs[name], rep, rk.ctl.agree, bs, lay)
                res["calls"] += dc
                res["draft_native"] += dn
                _save(res, out)
            if stop:
                break
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-4000:]}"
    finally:
        try:
            _save(res, out)
        finally:
            if rk is not None and not res["error"]:
                try:
                    rk.close()
                except Exception:
                    pass
    return 1 if res["error"] else 0


# new: M2-WP2 (OLD ranks_main's spawn / wait / kill of one configuration, shared by the block configs and J-P6)
def _spawn_ranks(task, overlay, mp, meta, d, cmd_of, extra_env, timeout):
    tp, env = mp._leg_env(meta, overlay)
    env["MK_PARENT_PID"] = str(os.getpid())        # the ranks die with run-ranks (PR_SET_PDEATHSIG)
    env.update(PYTHONSAFEPATH="1", MK_TASK_DIR=task, **extra_env)
    procs, rows = [], {}
    os.makedirs(d, exist_ok=True)
    for r in range(tp):
        p_out = os.path.join(d, f"rank{r}.out")
        for x in (p_out, f"{p_out}.tmp"):
            if os.path.exists(x):
                os.remove(x)
        renv = dict(env, RANK=str(r), LOCAL_RANK=str(r))
        log = open(os.path.join(d, f"rank{r}.log"), "w")
        procs.append((subprocess.Popen(cmd_of(p_out), env=renv, cwd=task, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True), log, p_out))
    deadline = time.monotonic() + timeout
    while any(p.poll() is None for p, _, _ in procs):
        if time.monotonic() > deadline or any(p.poll() not in (None, 0) for p, _, _ in procs):
            # a rank that died leaves the others waiting in a collective: give them a moment, then stop
            if time.monotonic() <= deadline:
                end = time.monotonic() + 60
                while time.monotonic() < end and any(p.poll() is None for p, _, _ in procs):
                    time.sleep(0.5)
            break
        time.sleep(0.5)
    timed_out = any(p.poll() is None for p, _, _ in procs) and time.monotonic() > deadline
    for r, (p, log, p_out) in enumerate(procs):
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            p.wait()
        log.close()
        rows[str(r)] = {"exit": p.returncode, "log": log.name, "records": p_out if os.path.isfile(p_out) else None,
                        "timed_out": bool(timed_out)}
    return rows


# from: kernel_workflow/layer/scripts/stage_probe.py:ranks_main:2164 @044c6464 cut: spawn through _spawn_ranks (records rank<r>.out); the declared phases passed to the ranks; + the J-P6 fresh-dependence run on the NATIVE overlay first
def ranks_main(task, out, blocks, steps, repeats, n_single, timeout, kv_layout=None, phases=("decode",)):
    task, out = os.path.abspath(task), os.path.abspath(out)
    mp = _load_mp(task)
    meta = mp._meta(task)
    _, base, cand = mp.legs(task, meta)
    idx = {"tp": int(meta.get("tp") or 1), "configs": [], "phases": list(phases)}
    ph = ",".join(phases)
    jd = os.path.join(out, "jp6")
    idx["jp6"] = _spawn_ranks(task, base, mp, meta, jd,
                              lambda p_out: [sys.executable, THIS, "jp6-rank", "--task", task, "--out", p_out,
                                             "--steps", str(steps), "--phases", ph], {}, timeout)
    _write_json(os.path.join(out, "index.json"), idx)
    for b in blocks:
        d = os.path.join(out, f"blocks_{b}")
        rows = _spawn_ranks(task, cand, mp, meta, d,
                            lambda p_out: [sys.executable, THIS, "rank", "--task", task, "--out", p_out, "--steps",
                                           str(steps), "--repeats", str(repeats), "--cases", str(n_single),
                                           "--phases", ph] + (["--kv-layout", kv_layout] if kv_layout else []),
                            {"MK_PROBE": "1", "MK_PROBE_BLOCKS": str(b)}, timeout)
        idx["configs"].append({"blocks": str(b), "ranks": rows})
        _write_json(os.path.join(out, "index.json"), idx)
    _write_json(os.path.join(out, "index.json"), idx)
    return idx


# new: J-P6 (the native fresh-dependence records of every rank: {phase: {written, changed, err, error, blocked}})
def load_jp6(d):
    idx = _json(os.path.join(d, "index.json"), {}) or {}
    out, blocked = {}, {}
    for r, info in sorted((idx.get("jp6") or {}).items()):
        rec = _json(info.get("records") or "", None) if info.get("records") else None
        if not isinstance(rec, dict):
            out.setdefault("decode", {})["error"] = (f"rank {r}: no J-P6 record (exit {info.get('exit')}; log "
                                                     f"{info.get('log')})")
            continue
        if rec.get("error"):
            for p in idx.get("phases") or ["decode"]:
                out.setdefault(p, {})["error"] = f"rank {r}: {rec['error']}"[:1500]
            continue
        for p, d1 in (rec.get("fresh_dep") or {}).items():
            if d1.get("blocked"):
                blocked[p] = d1["blocked"]
                continue
            agg = out.setdefault(p, {"written": 0, "changed": False, "err": 0.0})
            if d1.get("error"):
                agg["error"] = f"rank {r}: {d1['error']}"
            agg["written"] = int(agg.get("written") or 0) + int(d1.get("written") or 0)
            agg["changed"] = bool(agg.get("changed")) or bool(d1.get("changed"))
            e = d1.get("err")
            if isinstance(e, (int, float)):
                agg["err"] = max(agg.get("err") or 0.0, e) if math.isfinite(e) else float("inf")
    return out, blocked


# from: kernel_workflow/layer/scripts/stage_probe.py:judge:1176 @044c6464 cut: _refuse_stk / _route_sgl_dsv4 / _route_sgl_lin (variant routing: method / family now); default_contract (the caller names it); + J-P3 / J-P6 problems (category probe_ports / contract) and the blocked phases (S-16); + MKDRAFT3-G2 draft_problems (j_draft), contract phase declarations (refused -> blocked; foreign ports -> probe_ports)
def judge(task, records, contract=None, out=None, family=None, steps=DEFAULT_STEPS, phases=("decode",),
          jp6=None, blocked=None):
    task = os.path.abspath(task)
    if _SessionBase is object:
        _cs()                       # raises: ref_lib is missing or lacks the OLD contract_stage names
    contract = os.path.abspath(contract)
    Cn = Contract(contract)
    S = ProbeSession(task)
    recs = load_records(records) if isinstance(records, str) else records
    cpp = contract_phase_problems(Cn, phases, task)      # MKDRAFT3-G2, MKDRAFT3-LFIX B1
    if cpp:
        blocked = dict(blocked or {}, **{"contract phases": "; ".join(cpp)[:900]})
    if blocked:
        res = {"ok": False, "blocked": True, "category": None, "first_failure": None,
               "problems": [f"blocked: no probe sequences for {p}: {w}" for p, w in sorted(blocked.items())],
               "findings": [], "stages": {}, "detail": {}}
    else:
        res = Judge(Cn, S, S.meta, recs).run()
        seqs = {}
        for cfg in recs.get("configs") or []:
            for rec in (cfg.get("ranks") or {}).values():
                for k, n in (rec.get("sequences") or {}).items():
                    seqs[k] = min(seqs.get(k, n), n)
        ifp = os.path.join(task, "run", "layer_iface.json")       # MKE2E-4: the frozen iface (optional deferred state)
        iface = json.load(open(ifp)) if os.path.isfile(ifp) else None
        extra = j_p3_problems(Cn, recs, family, iface) + j_p6_problems(seqs, steps, phases, jp6)
        pp = phase_port_problems(Cn, recs)                # MKDRAFT3-G2 (none without phase declarations)
        if pp:
            res["phase_ports"] = pp
            extra = pp + extra
        res["j_p3"] = [p for p in extra if "J-P3" in p]
        res["j_p6"] = [p for p in extra if "J-P6" in p]
        if extra:
            res["problems"] = list(res.get("problems") or []) + extra
            if res.get("ok"):
                res["ok"] = False
                res["category"] = "probe_ports" if res["j_p3"] or pp else "contract"
                res["first_step"] = FIRST_STEP.get(res["category"])
        if any(p in DRAFT_PHASES for p in phases):
            # MKDRAFT3-G2: the hand-over (seed rows, native sub-steps); before a stage's numerics (they follow from it)
            dp = draft_problems(Cn, recs, family)
            res["j_draft"] = dp
            if dp:
                res["problems"] = list(res.get("problems") or []) + dp
                # a candidate stage wrong on a wrong seed, or no candidate call left after a failed native sub-step,
                # follows from the hand-over: the hand-over is the first failure
                if res.get("ok") or res.get("category") == "stage_numerics" or \
                        list(res.get("problems") or [])[:-len(dp)] == [NO_CALL_PROBLEM]:
                    res["ok"] = False
                    res["category"] = dp[0].split(":", 1)[0]
                    res["first_step"] = FIRST_STEP.get(res["category"])
        res["sequences"] = seqs
    res.update(task_dir=task, contract=contract, records=records if isinstance(records, str) else None,
               fresh_dependence=jp6)
    if out:
        _write_json(out, res)
        res["out"] = out
    return res


# new: M2-WP2 (stage_scaffold.env_fault: no verdict when the run died of its environment)
def env_fault(code, out):
    if code == 0 or "CORRECTNESS:" in out:
        return None
    if LOCK_TIMEOUT_RE.search(out):
        return "lock"
    if IPC_FAULT_RE.search(out):
        return "ipc"
    return None


# from: kernel_workflow/layer/scripts/stage_probe.py:_write_json:155 @044c6464 cut: contract_stage._write_json inlined
def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    os.replace(tmp, path)


# new: M2-WP2 (the probe's family record: run/family.json of the task)
def _family(task):
    return _json(os.path.join(task, "run", "family.json"), {}) or {}


# from: kernel_workflow/layer/scripts/stage_probe.py:run:2249 @044c6464 cut: settings from CONSTANTS only (S-15: no steps / repeats / blocks / cases / timeout argument); inside the caller's lease (no lock, no tp_group_lock: D-9); the workspace copy via direct_gate.copy_ws; judge in this process (the caller holds the GPU group); the declared phases, J-P6 records, blocked phases; + MKDRAFT3-G2 unusable contract phase declarations blocked before any GPU leg
def run(task_ws, contract, *, phases=("decode",), gpu_ids=None, work=None, out=None):
    """The probe of the workspace ``task_ws`` (a copy of the frozen task with the candidate kernel_src): its own
    copy (its own FlyDSL cache), the J-P6 native run and the block configurations, then ``judge``."""
    steps, repeats, blocks, n_single, timeout = DEFAULT_STEPS, DEFAULT_REPEATS, DEFAULT_BLOCKS, DEFAULT_CASES, \
        DEFAULT_TIMEOUT
    phases = tuple(phases or ("decode",))
    ws = os.path.abspath(task_ws)
    work = os.path.abspath(work or os.path.join(os.path.dirname(ws), "probe"))
    out = os.path.abspath(out or os.path.join(work, "probe.json"))
    pwork = os.path.join(work, "probe_work")
    recs = os.path.join(work, "probe_records")
    shutil.rmtree(recs, ignore_errors=True)
    os.makedirs(pwork, exist_ok=True)
    t0 = time.monotonic()
    meta = _json(os.path.join(ws, "meta.json"), {}) or {}
    stat = hook_phase_refusals(os.path.join(ws, str((meta.get("hooks") or {}).get("module") or "layer_hooks.py")),
                               phases)
    try:                                                 # MKDRAFT3-G2: unusable phase declarations, before any GPU
        cpp = contract_phase_problems(Contract(os.path.abspath(contract)), phases, ws)
    except (SystemExit, Exception):
        cpp = []                # judge() reports the contract problem
    if cpp:
        stat = list(stat) + [("contract phases", "; ".join(cpp)[:900])]
    if stat:
        res = {"ok": False, "blocked": True, "no_verdict": False, "category": None,
               "problems": [f"blocked: no probe sequences for {p}: {w}" for p, w in stat]}
        _write_json(out, res)
        res["out"] = out
        return res
    dg = sys.modules.get("direct_gate")
    if dg is None or not hasattr(dg, "copy_ws"):
        spec = importlib.util.spec_from_file_location("direct_gate", os.path.join(HERE, "direct_gate.py"))
        dg = importlib.util.module_from_spec(spec)
        sys.modules["direct_gate"] = dg
        spec.loader.exec_module(dg)
    d = dg.copy_ws(ws, os.path.join(pwork, "ws"))
    env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=tempfile.mkdtemp(prefix="flydsl_", dir=pwork), PYTHONSAFEPATH="1")
    if gpu_ids:
        env["HIP_VISIBLE_DEVICES"] = str(gpu_ids).replace("+", ",")
    for k in ("MK_STAGE_ALLOW_NATIVE", "MK_STAGE_BLOCKS", "MK_PROBE", "MK_PROBE_BLOCKS"):
        env.pop(k, None)
    bl = parse_blocks(blocks)
    lay_args = []
    try:
        Cn = Contract(os.path.abspath(contract))
        lay = Cn.kv_layout(Cn.kv_stage())[0] if Cn.kv_stage() else None
    except (SystemExit, Exception):
        lay = None              # judge() reports the contract problem
    if lay:
        lay_path = os.path.join(pwork, "kv_layout.json")
        _write_json(lay_path, lay)
        lay_args = ["--kv-layout", lay_path]
    cmd = [sys.executable, THIS, "run-ranks", "--task", d, "--out", recs, "--phases", ",".join(phases)] + lay_args
    log_path = os.path.join(pwork, "run.log")
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            p.wait(timeout=timeout * (len(bl) + 2) + 600)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    rec_idx = _json(os.path.join(recs, "index.json"))
    if rec_idx is None:
        with open(log_path, errors="replace") as fh:
            text = fh.read()
        fault = env_fault(p.returncode, text)
        res = {"ok": False, "no_verdict": bool(fault), "category": None if fault else "compile",
               "problems": [f"no_verdict: probe: {ENV_FAULT_NOTE[fault]} (log {log_path})" if fault
                            else f"compile: the probe produced no records (exit {p.returncode}; log {log_path})"],
               "log": log_path}
        _write_json(out, res)
        res["out"] = out
        return res
    done_cfgs = [str(c.get("blocks")) for c in (rec_idx.get("configs") or [])]
    if done_cfgs != [str(b) for b in bl]:
        with open(log_path, errors="replace") as fh:
            fault = env_fault(p.returncode, fh.read())
        res = {"ok": False, "no_verdict": bool(fault), "category": None if fault else "hang",
               "problems": [f"no_verdict: probe: {ENV_FAULT_NOTE[fault]} (log {log_path})" if fault else
                            f"hang: the probe finished the block counts {done_cfgs} of {bl} (exit {p.returncode}; "
                            f"log {log_path})"], "log": log_path, "records": recs}
        _write_json(out, res)
        res["out"] = out
        return res
    rank_text = ""
    for c in rec_idx.get("configs") or []:
        for rr in (c.get("ranks") or {}).values():
            if rr.get("exit") not in (0, None) and rr.get("log") and os.path.isfile(rr["log"]):
                with open(rr["log"], errors="replace") as fh:
                    rank_text += fh.read()[-200000:]
    fault = env_fault(1, rank_text) if rank_text else None
    if fault:
        res = {"ok": False, "no_verdict": True, "category": None,
               "problems": [f"no_verdict: probe: {ENV_FAULT_NOTE[fault]} (rank logs under {recs})"],
               "log": log_path, "records": recs}
        _write_json(out, res)
        res["out"] = out
        return res
    jp6, jblocked = load_jp6(recs)
    recs_loaded = load_records(recs)
    blocked = dict(jblocked)
    for cfg in recs_loaded.get("configs") or []:
        for rec in (cfg.get("ranks") or {}).values():
            blocked.update(rec.get("blocked") or {})
    res = judge(d, recs_loaded, contract, None, family=_family(d), steps=steps, phases=phases, jp6=jp6,
                blocked=blocked)
    res.update(workspace=ws, log=log_path, seconds=round(time.monotonic() - t0, 1),
               settings={"steps": steps, "repeats": repeats, "blocks": bl, "cases": n_single, "phases": list(phases)},
               no_verdict=False, records=recs)
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(env["FLYDSL_RUNTIME_CACHE_DIR"], ignore_errors=True)
    _write_json(out, res)
    res["out"] = out
    return res


# new: M2-WP2 (internal CLI: rank / run-ranks / jp6-rank processes, and the CPU judge)
def main(argv=None):
    ap = argparse.ArgumentParser(description="Module B direct probe (internal entry points)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rr = sub.add_parser("run-ranks")
    rr.add_argument("--task", required=True)
    rr.add_argument("--out", required=True)
    rr.add_argument("--phases", default="decode")
    rr.add_argument("--kv-layout", default="")
    rk = sub.add_parser("rank")
    rk.add_argument("--task", required=True)
    rk.add_argument("--out", required=True)
    rk.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    rk.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    rk.add_argument("--cases", type=int, default=DEFAULT_CASES)
    rk.add_argument("--phases", default="decode")
    rk.add_argument("--kv-layout", default="")
    jp = sub.add_parser("jp6-rank")
    jp.add_argument("--task", required=True)
    jp.add_argument("--out", required=True)
    jp.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    jp.add_argument("--phases", default="decode")
    a = ap.parse_args(argv)
    phases = tuple(x for x in a.phases.split(",") if x)
    if a.cmd == "rank":
        if (a.steps, a.repeats, a.cases) != (DEFAULT_STEPS, DEFAULT_REPEATS, DEFAULT_CASES):
            raise SystemExit("probe rank: the settings are judge constants (S-15)")
        return rank_main(os.path.abspath(a.task), a.out, a.steps, a.repeats, a.cases, a.kv_layout or None, phases)
    if a.cmd == "jp6-rank":
        return jp6_rank_main(os.path.abspath(a.task), a.out, phases, a.steps)
    ranks_main(a.task, a.out, parse_blocks(DEFAULT_BLOCKS), DEFAULT_STEPS, DEFAULT_REPEATS, DEFAULT_CASES,
               DEFAULT_TIMEOUT, a.kv_layout or None, phases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
