#!/usr/bin/env python3
"""Stage-level localisation of a whole-layer kernel (route=direct, docs/direct_layer.md §5, §8).

route=stages tests every stage on its own; a layer kernel written in one piece (route=direct) is only
judged as a whole by L1. The probe reads every stage's ports out of the kernel's **probe build**
(``MK_PROBE=1``, ``mk_runtime/probe.py``) and judges each stage on its own against the contract's float64
references, with the same loading and comparison code as ``contract_stage.py check-refs``.

  stage_probe.py run --task LAYER --workspace WS --out PROBE.json [--contract C] [--steps 4]
                     [--repeats 3] [--blocks 1,7,all] [--cases 2] [--timeout 3600]
      In a copy of WS, under the layer task's TP-group lock (GPU_LOCK / GPU_POOL / MK_TP_GROUPS), every
      rank runs the candidate leg with MK_PROBE=1, once per --blocks value (MK_PROBE_BLOCKS), over:
        single   --cases captured steps (one per width x context bucket), each on its own cache;
        cached   --steps consecutive captured steps, the cache seeded once from the captured pages
                 ("existing cache": every later step reads what the kernel wrote);
        fresh    --steps decode steps from an empty cache (positions 0, 1, ...; the harness's fresh
                 steps, one cache carried through), so every entry attention reads was written by the
                 kernel;
      each sequence --repeats times. Records go to <out dir>/probe_records/, then ``judge``.
      SGLang (``cases_sglang``: K and V in two token-row pools per layer, page size 1, no packed cache): the
      sequences are the harness's ``decode_kv(spare=)`` + ``advance`` on one set of rows (cached: seeded from
      the first captured step; fresh: unseeded, from position 0), and every call is recorded in the same
      single-cache format as vLLM's -- the window's rows as vLLM-shaped pages ``[n, H, 1, qk + v]`` (what the
      SGLang capture records), compact slots, the page layout (``sgl_page_layout``) and the batch's own
      ``num_kv_splits``, plus the per-window caches the capture records next to the pages (a DSA indexer's
      ``index_k_pages``, read from the live layer before the call) -- so the judge and its verdict rules are
      the same for both frameworks.
  stage_probe.py judge --task LAYER --records DIR --out PROBE.json [--contract C]
      The CPU verdict on recorded calls (also what ``run`` ends with).

C defaults to <eval dir>/contracts/<layer kind> (the layer task is <eval dir>/layers/<task>).

Two references per stage (§5.2):
  local   the stage's STAGE_IO ``ref`` on the inputs the kernel actually gave it (its probed input
          ports; a stage that reads the KV cache sees the cache as it was before the call). This is
          the verdict: the first stage (layer order) above its stages.json tol is the failing stage.
          A routing stage routes on the kernel's own values, so a tol-level difference upstream that
          flips a top-k choice is not blamed on it.
  chain   the references composed from the layer inputs along the stages.json data edges (the
          consumer's input is its producer's output in the port dtype), with a KV cache that holds the
          chain's own writes of the earlier steps of the sequence. Reported only: how the error grows
          along the stages and over the steps.
State writes (§5.3): after every call the KV cache may differ from the cache before it only in the
blocks of the current tokens' slots, and the slot must be written. With a ``kv_write`` declaration
(stages.json) the written K / V rows are decoded and compared with STAGE_IO ``kv_ref`` on the probed
inputs (``kv_write.numerics.tol``).

Categories (§8), first one found in this order:
  compile        a rank failed before or in its first call (build / import)
  hang           the error word reports a timeout (translated by the kernel's site table,
                 mk_runtime/sites.py) or the wall clock ran out
  probe_ports    a stage port of stages.json was not exported by the probe build, or the build did not run
                 (or report, probe.note(blocks=)) the MK_PROBE_BLOCKS it was asked for
  contract       a reference could not run on probed data (e.g. it reads a captured boundary); every stage
                 whose reference raised gets its own ``problems`` line (first_failure stays the first one), and
                 a failure of an earlier category lists them too, as ``also contract: ...`` lines
  handoff_race   repeats of one configuration differ and the first differing stage is also wrong (local) there,
                 or a stage is right with 1 block and wrong with more (repeats that differ but stay within the
                 stage's tol are a 'nondeterministic' finding, e.g. atomic accumulation by design)
  state_write    the KV write is missing, misplaced or wrong, or a stage is right at the first step of a
                 sequence and wrong at a later one
  stage_numerics a stage is wrong under every block count
  error_accumulation (finding, not a probe failure) every local check passes but the chain error at
                 the last stage's outputs ends above the layer tol and grew by ACCUM_GROWTH (1.25x) over a
                 sequence's steps (max_rel_err of the stage outputs, not the harness's layer metric): a numerics-path
                 question for the user, not a fix for the kernel's author
Writes PROBE.json: ``ok``, ``category``, ``first_failure``, ``stages`` {id: {local: {err, tol, ok},
chain: {err}}}, ``problems`` (category first), ``findings``, per-configuration detail; prints it, and
``STAGE_PROBE: PASS|FAIL`` on stderr.
"""

from __future__ import annotations

import argparse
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import contract_stage as CS  # noqa: E402  (before anything imports mp_harness: it pops sys.path[0])

THIS = os.path.abspath(__file__)
RUNTIME_DIR = os.path.join(os.path.dirname(HERE), "runtime")
DEFAULT_STEPS, DEFAULT_REPEATS, DEFAULT_BLOCKS, DEFAULT_CASES = 4, 3, "1,7,all", 2
DEFAULT_TIMEOUT = 3600
CONTRACT_ALSO_MAX, CONTRACT_ERR_CHARS = 6, 600   # further contract lines of one report; characters of each error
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
SEQS = ("single", "cached", "fresh")
ACCUM_GROWTH = 1.25     # error_accumulation: the chain error at the last stage grows by this factor over the steps


def _json(path, default=None):
    return CS._json(path, default)


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    CS._write_json(path, obj)


def _torch():
    import torch
    return torch


# ---------------------------------------------------------------------------
# contract
# ---------------------------------------------------------------------------

def default_contract(task):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    kind = meta.get("layer_kind") or ""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", kind)
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(task))), "contracts", slug)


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


def as_port(t, spec, width):
    """``t`` reshaped to the declared port shape when the element counts agree (a probe build may export a
    flat buffer)."""
    shp = port_shape(spec, width)
    if shp is not None and tuple(t.shape) != shp and t.numel() == math.prod(shp):
        return t.reshape(shp)
    return t


def port_dtype(spec):
    d = str((spec or {}).get("dtype") or "").lower()
    return {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp16": "float16", "f16": "float16",
            "fp32": "float32", "f32": "float32", "int64": "int64", "int32": "int32"}.get(d)


# ---------------------------------------------------------------------------
# a Session whose steps are probe calls
# ---------------------------------------------------------------------------

class ProbeSession(CS.Session):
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


# ---------------------------------------------------------------------------
# KV cache bytes
# ---------------------------------------------------------------------------

FP_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp8_e4m3fnuz": "float8_e4m3fnuz", "fp8_e4m3": "float8_e4m3fn",
             "fp8_e4m3fn": "float8_e4m3fn"}


def _elem(fmt):
    return 1 if str(fmt).startswith("fp8") else 2


def kv_row_offsets(lay, pos, head, which):
    """Element offsets inside one cache page of token ``pos`` (in the block), ``head``: K (``which="k"``,
    ``qk`` elements) or V (``v`` elements), plain or x-packed (``contract_stage.kv_elem_offsets``)."""
    return CS.kv_elem_offsets(lay, head, pos, which)


def _int_view(dt):
    """The integer dtype of ``dt``'s width: elements are gathered / scattered through it (bit for bit), since some
    torch builds have no CPU index kernels for fp8 (e.g. the SGLang ROCm image's: ``index_cpu`` for
    Float8_e4m3fnuz)."""
    torch = _torch()
    return {1: torch.uint8, 2: torch.int16, 4: torch.int32}[torch.empty(0, dtype=dt).element_size()]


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


# ---------------------------------------------------------------------------
# judging recorded calls
# ---------------------------------------------------------------------------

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


def _same(a, b):
    torch = _torch()
    if not (torch.is_tensor(a) and torch.is_tensor(b)):
        return a == b
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool((a.contiguous().reshape(-1).view(torch.uint8) == b.contiguous().reshape(-1).view(torch.uint8)).all())


def call_q(call):
    """Tokens per request of a probe call: a target_verify call's q (``kv.spec_decode``), else 1."""
    sp = (call.get("kv") or {}).get("spec_decode") if isinstance(call, dict) else None
    return int(sp.get("q") or 1) if isinstance(sp, dict) else 1


def composes_tokens(num, q):
    """True when a port's numerics compose per verify token on a call of ``q`` tokens per request: the contract
    numerics declare ``"verify_compose": "tokens"`` (a recurrent state written after each of the request's q
    tokens), the call is a target_verify call (q > 1) and the output is not exact."""
    return (q > 1 and isinstance(num, dict) and num.get("verify_compose") == "tokens"
            and not CS.is_count_numerics(num))


def port_err(got, ref, num, q):
    """``(ok, err, tol)`` of one port of a probe call of ``q`` tokens per request.

    A port whose numerics compose per verify token (:func:`composes_tokens`) holds the state after each token in
    its column axis: the reference is ``[R, q, ...]`` and column ``t`` is ``t + 1`` sequential single-token updates
    from the read state (the reference starts from the kernel's input state), so column ``t`` is judged at
    ``(t + 1)`` x the single-token tol -- first order: each update's own rounding plus the earlier columns' error
    carried through a decay (``exp(g) <= 1``) and a ``(I - beta k k^T)`` step (``0 < beta < 1``), neither of which
    grows it. ``err`` is the worst column's error in single-token units (``max_t err_t / (t + 1)``) and ``tol``
    the single-token tol, so ``ok == err <= tol``. A reference without that column axis gets NO composition (the
    single-token tol on the whole port). Every other port, and every decode call: ``contract_stage.compare``."""
    if tuple(got.shape) != tuple(ref.shape) and got.numel() == ref.numel():
        got = got.reshape(ref.shape)
    tol = num.get("tol", num.get("max_abs"))
    if not composes_tokens(num, q) or ref.dim() < 2 or int(ref.shape[1]) != int(q):
        ok, err = CS.compare(got, ref, num)
        return ok, err, tol
    single = float(num["tol"])
    worst, ok = 0.0, True
    for t in range(int(q)):
        ok_t, err_t = CS.compare(got[:, t], ref[:, t], dict(num, tol=single * (t + 1)))
        ok = ok and ok_t
        e = err_t / (t + 1) if math.isfinite(err_t) else float("inf")
        worst = max(worst, e)
    return ok, worst, single


def _err(got, ref, num):
    """(ok, err) as check-refs compares (``contract_stage.compare``); the kernel value takes the reference's
    shape when the element counts agree."""
    if tuple(got.shape) != tuple(ref.shape) and got.numel() == ref.numel():
        got = got.reshape(ref.shape)
    return CS.compare(got, ref, num)


def _outs(x, n):
    out = list(x) if isinstance(x, (tuple, list)) else [x]
    if len(out) != n:
        raise ValueError(f"ref returned {len(out)} outputs, stages.json lists {n}")
    return out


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
        return _extra_multi(base, kv)
    if kv:
        return _window_extra(base, kv, kv_pages if kv_pages is not None else kv["pre"])
    return base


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
    return base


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


def _extra_multi(base, kv):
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
            e2 = _window_extra(dict(e), view(c, e), c["pre"], keep=True)
            for w in e2["kv_window"]:
                w.pop("block_ids", None)        # the server's physical ids of the captured window: not these pages
            new.append(e2)
        base["kv_caches"] = new
    elif "kv_window" in base or "block_size" in base:
        name = base.get("key", base.get("layer_name"))
        c = caches.get(name) or (next(iter(caches.values())) if len(caches) == 1 else None)
        if usable(c):
            base = _window_extra(base, view(c, base), c["pre"])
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


class Judge:
    """The verdict over recorded probe calls (``records``: see :func:`load_records`)."""

    def __init__(self, contract, S, meta, records):
        self.C, self.S, self.meta, self.R = contract, S, meta or {}, records
        self.cache = {}
        self.problems, self.findings, self.warnings = [], [], []
        self.first = None
        self.stage_sum = {s["id"]: {"local": {"err": 0.0, "tol": None, "ok": True, "cases": 0},
                                    "chain": {"err": 0.0, "cases": 0}} for s in self.C.order}
        self.kv_sid = self.C.kv_stage()
        self.kv_lay, self.kv_num = self.C.kv_layout(self.kv_sid) if self.kv_sid else (None, None)
        self.layer_tol = float(self.meta.get("tol") or (self.meta.get("numerics") or {}).get("layer_tol") or 0) or None

    # -- one call -------------------------------------------------------------------------
    def _inputs(self, sid, calls, ranks):
        """{rank: {input: tensor}} of stage ``sid`` from the probed ports; (X, missing)."""
        ins, outs = self.C.ports(sid)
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
        for st in self.C.order:
            sid = st["id"]
            X, missing = self._inputs(sid, calls, ranks)
            row = {"missing": missing, "local": None, "error": None}
            res[sid] = row
            if missing:
                continue
            if not callable((self.C.io.get(sid) or {}).get("ref")):
                row["error"] = f"STAGE_IO[{sid!r}] has no callable ref"
                continue
            worst = {"err": 0.0, "ok": True, "tol": None, "rank": None, "port": None}
            try:
                for r in ranks:
                    ref = self._ref(sid, key, X, r, calls)
                    for name, rv in zip(self.C.ports(sid)[1], ref):
                        got = as_port(calls[r]["ports"][sid][name], self.C.port_spec(sid, name), calls[r].get("width", 1))
                        ok, err, tol = port_err(got, rv, self.C.numerics(sid, name), call_q(calls[r]))
                        if (not ok and worst["ok"]) or (ok == worst["ok"] and err >= worst["err"]):
                            worst = {"err": err, "ok": ok, "tol": tol, "rank": r, "port": name}
            except Exception as exc:  # the contract's code on probed data
                row["error"] = f"{type(exc).__name__}: {exc}"
                continue
            row["local"] = worst
            if sid == self.kv_sid:
                row["kv"] = self.judge_kv(sid, key, X, calls)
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
                    if calls[r].get("seq") == "fresh" and c.get("columns_changed") is not None:
                        for b, ch in zip(c.get("state_columns") or [], c["columns_changed"]):
                            if not ch:
                                out["problems"].append(f"rank {r}: cache {n}: verify state column block {b} was not "
                                                       f"written (a fresh step, unchanged by the call)")
                    if calls[r].get("seq") == "fresh" and int(c.get("tokens_per_entry") or 1) == 1:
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
                    out["problems"].append(f"rank {r}: sequence {j}'s slot {kv['slots'][j]} was not written (its K / V "
                                           f"rows still hold the NaN the probe put there)")
                elif calls[r].get("seq") == "fresh":
                    out["problems"].append(f"rank {r}: sequence {j}'s slot {kv['slots'][j]} block was not written "
                                           f"(an empty cache, unchanged by the call)")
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
                        out["problems"].append(f"rank {r}: written {name} of sequence {j} (slot {kv['slots'][j]}) "
                                               f"differs from kv_ref: max_rel_err {err:.4g} > tol {tol}")
        out["ok"] = not out["problems"]
        return out

    # -- chain ----------------------------------------------------------------------------
    def chain_seq(self, cfg, seq, steps):
        """Chain errors of one sequence (repeat 0): {step: {stage: err}}; the chain's KV writes of earlier
        steps replace the kernel's in the window the chain's attention reads."""
        torch = _torch()
        out = {}
        writes = {}            # rank -> [(sequence, logical block, pos, K, V)]
        for k in sorted(steps):
            calls = steps[k]
            ranks = sorted(calls)
            vals = {r: {} for r in ranks}           # (sid, output) -> chain value (port dtype)
            pages = {}
            for r in ranks:
                kv = calls[r].get("kv")
                if kv and not kv.get("multi") and self.kv_lay is not None:
                    pg = [p.clone() for p in kv["pre"]]
                    plo = kv.get("page_layout") or self.kv_lay
                    wins = kv.get("windows") or []
                    for (j, blk, pos, K, V) in writes.get(r, []):
                        if j >= len(pg) or j >= len(wins):
                            continue
                        # the window of THIS step (a sliding window at block size 1 starts one row later every step)
                        b = blk - int(wins[j]["first_block"])
                        if 0 <= b < pg[j].shape[0]:
                            kv_write_row(pg[j][b], plo, pos, K, V)
                    pages[r] = pg
            key = self.S.add(("chain", cfg, seq, k),
                             {r: {"extra": _extra(self.S, calls[r], r, pages.get(r)), "args": [], "kwargs": {},
                                  "out": None} for r in ranks})
            errs = {}
            for st in self.C.order:
                sid = st["id"]
                ins, outs = self.C.ports(sid)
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
                        for name, rv in zip(outs, ref):
                            spec = self.C.port_spec(sid, name)
                            dt = port_dtype(spec)
                            vals[r][(sid, name)] = rv.to(getattr(torch, dt)) if dt else rv
                            got = as_port(calls[r]["ports"][sid][name], spec, calls[r].get("width", 1))
                            _, err, _ = port_err(got, rv, self.C.numerics(sid, name), call_q(calls[r]))
                            worst = max(worst, err) if math.isfinite(err) else float("inf")
                    errs[sid] = worst
                    if sid == self.kv_sid and self.kv_lay is not None:
                        for r in ranks:
                            kv = calls[r].get("kv")
                            ref = self._kv_ref(sid, key, X, r) if kv and not kv.get("multi") else None
                            if ref is None:
                                continue
                            bs = int(kv["block_size"])
                            for j, slot in enumerate(kv["slots"]):
                                w = kv["windows"][j]
                                blk = int(slot) // bs - int(w["base"]) + int(w["first_block"])     # logical block
                                writes.setdefault(r, []).append((j, blk, int(slot) % bs, ref[0][j],
                                                                 ref[1][j] if ref[1] is not None else None))
                except Exception as exc:
                    errs[sid] = None
                    self.warnings.append(f"chain {cfg}/{seq} step {k} stage {sid}: {type(exc).__name__}: {exc}")
                    break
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
            for seq in ("cached", "fresh"):
                steps = {ident[1]: pr for ident, pr in calls.items() if ident[0] == seq and ident[2] == 0
                         and not any(c.get("error_word") or c.get("exception") for c in pr.values())}
                if not steps or missing or contract_err:
                    continue
                ch = self.chain_seq(b, seq, steps)
                cd.setdefault("chain", {})[seq] = ch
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
                "warnings": self.warnings[:20], "detail": detail}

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

    @staticmethod
    def contract_lines(contract_err, pre, skip=0):
        """One ``problems`` line per stage whose reference raised (``contract_err``: (stage, error) of every judged
        call; the first error of a stage, in the order found), without the first ``skip`` stages: at most
        CONTRACT_ALSO_MAX stages, each error cut to CONTRACT_ERR_CHARS, then one line naming the stages left out."""
        by = {}
        for sid, e in contract_err:
            by.setdefault(sid, str(e))
        rows = list(by.items())[skip:]
        out = []
        for sid, e in rows[:CONTRACT_ALSO_MAX]:
            if len(e) > CONTRACT_ERR_CHARS:
                e = e[:CONTRACT_ERR_CHARS] + f" ... ({len(e) - CONTRACT_ERR_CHARS} more characters)"
            out.append(f"{pre}: stage {sid}'s reference does not run on probed data: {e}")
        rest = [sid for sid, _ in rows[CONTRACT_ALSO_MAX:]]
        if rest:
            out.append(f"{pre}: {len(rest)} more stage(s) whose reference does not run on probed data, not listed: "
                       f"{', '.join(rest[:24])}{' ...' if len(rest) > 24 else ''}")
        return out

    def classify(self, configs, setup_fail, hang, missing, contract_err, local_fail, kv_fail, race, blocks_ignored=()):
        P = self.problems

        def fail(cat, first, text):
            P.append(f"{cat}: {text}")
            # the categories before contract (compile, hang, probe_ports) return first: the references that raised
            # on the calls that were judged are reported with them (another problem, found in the same run; the
            # category and first_failure stay this failure's), not one gate later
            if cat != "contract":
                P.extend(self.contract_lines(contract_err, "also contract (another problem, found in this run)"))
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
            # first_failure and the first line: the first one, as before; then one line per further stage
            sid, e = contract_err[0]
            res = fail("contract", {"stage": sid}, f"stage {sid}'s reference does not run on probed data: {e}")
            P.extend(self.contract_lines(contract_err, "contract", skip=1))
            return res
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
            b, seq, step, rep, sid, kv = sorted(kv_fail, key=lambda x: (x[2], SEQS.index(x[1]) if x[1] in SEQS else 9))[0]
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
        if (not any(st == 0 or q == "single" for q, st in mine)
                and any(st > 0 and q in ("cached", "fresh") for q, st in mine)):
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
                errs = [(k, (ch[k] or {}).get(last)) for k in sorted(ch)]
                errs = [(k, e) for k, e in errs if e is not None]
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


def translate(word, sites):
    """mk_runtime.sites.translate without importing the kernel's runtime copy."""
    rt = RUNTIME_DIR
    if rt not in sys.path:
        sys.path.insert(0, rt)
    from mk_runtime import sites as SI
    return SI.translate(word, sites)


def group_calls(cfg):
    """{(seq, step, repeat): {rank: call}} of one configuration."""
    out = {}
    for r, rec in (cfg.get("ranks") or {}).items():
        for c in rec.get("calls") or []:
            out.setdefault((c["seq"], int(c["step"]), int(c.get("repeat", 0))), {})[int(r)] = c
    return out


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


def judge(task, records, contract=None, out=None):
    task = os.path.abspath(task)
    contract = os.path.abspath(contract or default_contract(task))
    C = Contract(contract)
    S = ProbeSession(task)
    recs = load_records(records) if isinstance(records, str) else records
    res = Judge(C, S, S.meta, recs).run()
    res.update(task_dir=task, contract=contract, records=records if isinstance(records, str) else None)
    if out:
        _write_json(out, res)
        res["out"] = out
    return res


# ---------------------------------------------------------------------------
# GPU side: one rank of one configuration
# ---------------------------------------------------------------------------

def _load_mp(task):
    spec = importlib.util.spec_from_file_location("mp_harness", os.path.join(task, "mp_harness.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mp_harness"] = mod
    spec.loader.exec_module(mod)
    return mod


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


def _decoder(cases):
    """The DecoderCases behind a generated cases.py (``_C``), when it has what the probe needs."""
    C = getattr(cases, "_C", None)
    if C is not None and hasattr(C, "env") and hasattr(C.env, "fresh_kv") and hasattr(C, "sigs"):
        return C
    return None


def _cases_vllm_of(C):
    """The cases_vllm module of a DecoderCases. A generated cases.py loads it by path without
    registering it in sys.modules, so take its module-level helpers from the class's globals."""
    import types
    m = sys.modules.get(type(C).__module__)
    if m is not None and hasattr(m, "compact_blocks") and hasattr(m, "consecutive_run"):
        return m
    return types.SimpleNamespace(**type(C).__init__.__globals__)


def build_sequences(cases, h, meta, steps, n_single):
    """{"single": [...], "cached": [...], "fresh": [...]}; each case {"args", "src", "window"}: ``src`` the
    captured step index its extra (scales, ...) comes from, ``window`` the KV window per sequence
    ({seq_len, first_block, base, n}). Built fresh on every call (new caches)."""
    import torch
    C = _decoder(cases)
    out = {"single": [], "cached": [], "fresh": []}
    if C is None:
        out["single"] = [{"args": c["args"], "src": None, "window": None}
                         for c in (cases.eager_cases(h, meta) if hasattr(cases, "eager_cases") else [])[:n_single]]
        out["cached"] = [{"args": c["args"], "src": None, "window": None}
                         for c in (cases.sequence_cases(h, meta) if hasattr(cases, "sequence_cases") else [])
                         if c.get("ref") is not None][:steps]
        return out
    cv = _cases_vllm_of(C)
    S = C.steps
    if getattr(C, "_per_cache", False):
        return _build_multi(C, cv, S, steps, n_single, out)

    def window_of(step):
        ex = step.get("extra") or {}
        kws = ex.get("kv_window") or []
        if not kws:
            return None
        bs = int(ex["block_size"])
        _, _, rows = cv.compact_blocks(kws, bs)
        return [{"seq_len": int(kw["seq_len"]), "first_block": int(kw["first_block"]), "base": int(base),
                 "n": int(last - first + 1)} for kw, (first, last, base) in zip(kws, rows)]

    if _sgl_env(C):
        return _build_sglang(C, cv, S, steps, n_single, out, window_of)
    sigs = C.sigs()
    for sig, _, _, idxs in sigs[:max(0, n_single)]:
        i = idxs[0]
        out["single"].append({"args": C.args(S[i]), "src": i, "window": window_of(S[i]), "sig": sig})
    best = []
    for sig, _, _, idxs in sigs:
        bs = int(S[idxs[0]]["extra"]["block_size"])
        run = cv.consecutive_run(S, idxs, bs, steps)
        if len(run) >= steps:
            best = run
            break
        best = max(best, run, key=len)
    cache = None
    for i in best[:steps]:
        kv = C.kv(S[i], cache=cache, pages=cache is None)
        cache = kv.cache
        out["cached"].append({"args": C.args(S[i], kv), "src": i, "window": window_of(S[i])})
    i0 = sigs[0][3][0]
    s = S[i0]
    ex = s.get("extra") or {}
    kws = ex.get("kv_window")
    if kws:
        bs, w = int(ex["block_size"]), len(kws)
        bps = (steps - 1) // bs + 1
        page_shape = list(kws[0]["pages"].shape[1:])
        g = torch.Generator(device=C.env.device).manual_seed(310)
        # the empty cache in the captured pages' dtype (fresh_kv without a seed defaults to uint8, right only
        # for an fp8 cache); built exactly as LayerEnv.fresh_kv builds it
        dt = kws[0]["pages"].dtype
        n_blocks = w * bps + 1
        cache = (C.env.planned_cache(n_blocks, page_shape, dt) if getattr(C.env, "planned_kv", False)
                 else torch.zeros([n_blocks] + list(page_shape), dtype=dt, device=C.env.device))

        def at(x, pos):
            if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == w:
                return torch.full_like(x, pos)
            return x

        for t in range(1, steps + 1):
            kv = C.env.fresh_kv([t] * w, bs, page_shape, bps, cache=cache)
            cache = kv.cache
            a, kw, _ = C.random_args(s, g, kv=kv)
            win = [{"seq_len": t, "first_block": 0, "base": j * bps, "n": (t - 1) // bs + 1} for j in range(w)]
            out["fresh"].append({"args": (tuple(at(x, t - 1) for x in a), {k: at(v, t - 1) for k, v in kw.items()}, kv),
                                 "src": i0, "window": win})
    return out


def _sgl_env(C):
    """The DecoderCases runs on SGLang's runtime (``cases_sglang.LayerEnv``): a token-row KV pool per layer (K and
    V in two buffers, page size 1, addressed through ``req_to_token``), decode batches made by ``decode_kv`` /
    ``advance``."""
    env = getattr(C, "env", None)
    return all(callable(getattr(env, a, None)) for a in ("decode_kv", "advance")) and \
        all(getattr(env, a, None) is not None for a in ("k_bytes", "v_bytes"))


def _sgl_free(C):
    """Give back the pool tokens and request rows of the previous ``_build_sglang`` (each repeat builds its
    sequences anew); a runtime without the calls keeps them (the pool is sized for a few repeats)."""
    env = C.env
    for kv in getattr(C, "_probe_kvs", None) or []:
        try:
            for t in kv.token_ids:
                env.alloc.free(t)
            env.release_req_rows(kv.req_rows)
        except Exception:
            pass
    C._probe_kvs = []


def _build_sglang(C, cv, S, steps, n_single, out, window_of):
    """``build_sequences`` on SGLang (``_sgl_env``): the same three sequences, made as ``cases_sglang`` makes
    its own sequence run. single = a captured step on its memoized batch (``C.args``); cached = consecutive
    captured steps (the harness's ``_follows``: every sequence one token longer; page size 1 has no block
    boundary) on ONE ``decode_kv`` seeded from the first step's window with ``spare`` tokens, the later steps
    ``advance`` on the same rows, so each reads what the kernel wrote before; fresh = positions 0..steps-1 on
    one unseeded ``decode_kv(spare=)`` (every row attention reads was written by the kernel in this sequence).
    Windows: ``compact_blocks`` at block size 1 (one compact row per position of the window)."""
    import torch
    env = C.env
    _sgl_free(C)
    sigs = C.sigs()
    for sig, _, _, idxs in sigs[:max(0, n_single)]:
        i = idxs[0]
        out["single"].append({"args": C.args(S[i]), "src": i, "window": window_of(S[i]), "sig": sig})
    fol = getattr(type(C), "_follows", None)
    best = []
    for sig, _, _, idxs in sigs:
        run = cv.consecutive_run(S, idxs, 1, steps, follow=fol)
        if len(run) >= steps:
            best = run
            break
        best = max(best, run, key=len)
    best = best[:steps]
    if best and (S[best[0]].get("extra") or {}).get("kv_window"):
        kv0 = env.decode_kv(S[best[0]]["extra"]["kv_window"], spare=len(best) - 1)
        C._probe_kvs.append(kv0)
        for j, i in enumerate(best):
            kv = kv0 if j == 0 else env.advance(kv0, j)
            out["cached"].append({"args": C.args(S[i], kv), "src": i, "window": window_of(S[i])})
    i0 = sigs[0][3][0]
    s = S[i0]
    kws = (s.get("extra") or {}).get("kv_window")
    if kws and steps >= 1:
        w = len(kws)
        g = torch.Generator(device=env.device).manual_seed(310)
        kvf = env.decode_kv([{"seq_len": 1, "first_block": 0, "pages": None} for _ in range(w)], spare=steps - 1)
        C._probe_kvs.append(kvf)

        def at(x, pos):
            if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == w:
                return torch.full_like(x, pos)
            return x

        for t in range(1, steps + 1):
            kv = kvf if t == 1 else env.advance(kvf, t - 1)
            a, kw, _ = C.random_args(s, g, kv=kv)
            win = [{"seq_len": t, "first_block": 0, "base": j * steps, "n": t} for j in range(w)]
            out["fresh"].append({"args": (tuple(at(x, t - 1) for x in a), {k: at(v, t - 1) for k, v in kw.items()}, kv),
                                 "src": i0, "window": win})
    return out


def _build_multi(C, cv, S, steps, n_single, out):
    """``build_sequences`` of a per-cache layer (``cases_vllm.MultiKV``, one buffer per KV cache in its own block
    size), on the decoder's own builders: single = a captured step on its own pages (``run_kv``); cached =
    consecutive captured steps (``follows_caches``) on one plan seeded from the first (``run_kv``); fresh =
    positions 0..steps-1 on ONE ``fresh_multi_kv`` layout, the tables / slots rebuilt per step, so every step
    reads what the kernel wrote before (unwritten positions keep the seeded pages, never read). Each case's
    ``mwin`` = {cache: [{seq_len, first_block, n}] per sequence}: the logical window the reference reads."""
    import torch
    env = C.env

    def mwin(step):
        recs = env.cache_records(step.get("extra") or {})
        return {n: [{"seq_len": int(kw["seq_len"]), "first_block": int(kw["first_block"]),
                     "n": int(kw["pages"].shape[0])} for kw in (r.get("kv_window") or [])] for n, r in recs.items()}

    sigs = C.sigs()
    for sig, _, _, idxs in sigs[:max(0, n_single)]:
        i = idxs[0]
        out["single"].append({"args": C.args(S[i]), "src": i, "window": None, "mwin": mwin(S[i]), "sig": sig})
    recs = {}

    def rec(s):
        k = id(s)
        if k not in recs:
            recs[k] = env.cache_records(s.get("extra") or {})
        return recs[k]

    best = []
    for sig, _, _, idxs in sigs:
        run = cv.consecutive_run(S, idxs, None, steps, follow=lambda a, b: cv.follows_caches(rec(a), rec(b)))
        if len(run) >= steps:
            best = run
            break
        best = max(best, run, key=len)
    if best:
        kvs = env.run_kv([S[i].get("extra") or {} for i in best[:steps]])
        for i, kv in zip(best[:steps], kvs):
            out["cached"].append({"args": C.args(S[i], kv), "src": i, "window": None, "mwin": mwin(S[i])})
    i0 = sigs[0][3][0]
    s = S[i0]
    r0 = env.cache_records(s.get("extra") or {})
    if not r0 or steps < 1:
        return out
    w = len(next(iter(r0.values()))["kv_window"])
    g = torch.Generator(device=env.device).manual_seed(310)
    q0, _ = cv.spec_of_records(r0) if hasattr(cv, "spec_of_records") else (1, None)
    if q0 > 1:
        return _build_multi_verify(C, cv, env, s, i0, r0, w, q0, steps, g, out)
    kv0 = env.fresh_multi_kv([1] * w, steps, r0)

    def at(x, pos):
        if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == w:
            return torch.full_like(x, pos)
        return x

    for t in range(1, steps + 1):
        tables, slots, mw = {}, {}, {}
        for c in env.caches:
            ring = bool(getattr(c, "circular", False))
            bps = 1 if ring else (int(steps) - 1) // c.block_size + 1
            # the layout fresh_multi_kv seeded (block 0 = vLLM's null block, unused; scratch after)
            rows = [(0, bps - 1, 1 + j * bps) for j in range(w)]
            tables[c.name], slots[c.name] = env._tables(c, rows, w * bps + 1, bps, [t] * w)
            mw[c.name] = [{"seq_len": t, "first_block": 0, "n": 1 if ring else (t - 1) // c.block_size + 1} for _ in range(w)]
        kv = env._multi(kv0.bufs, tables, slots, [t] * w)
        a, kw, _ = C.random_args(s, g, kv=kv)
        if getattr(C, "io", None):   # only the positions arg (token ids keep their captured values: hash routing)
            a, kw = C._positions_at(a, kw, t - 1)
        else:
            a, kw = tuple(at(x, t - 1) for x in a), {k: at(v, t - 1) for k, v in kw.items()}
        out["fresh"].append({"args": (a, kw, kv), "src": i0, "window": None, "mwin": mw})
    return out


def _build_multi_verify(C, cv, env, s, i0, r0, w, q, steps, g, out):
    """The empty-cache sequence of a target_verify (MTP) layer: ONE ``fresh_multi_kv`` layout (a state cache's row:
    the q = 1 + k state columns of each request, seeded from the source step's pre-write columns) and per step
    t = 1..steps a verify batch of q tokens per request at positions t - 1 .. t + q - 2 with request i's
    ``num_accepted`` ``cases_vllm.fresh_accepted(t, w, q)`` (every state column read across the steps, the
    requests of one batch reading different columns), the tables / slots rebuilt per step on that one layout, so
    every step reads the state the kernel wrote before (the conv window at offset a - 1, the recurrent state of
    column a - 1)."""
    import torch
    ring = [c.name for c in env.caches if getattr(c, "circular", False)]
    if ring:
        raise ValueError(f"ring caches {ring} in a target_verify layer are not supported")
    acc1 = cv.fresh_accepted(1, w, q)
    kv0 = env.fresh_multi_kv([q] * w, steps + q, r0, q=q, accepted=acc1)
    rows = {}
    for c in env.caches:
        bps = (int(steps + q) - 1) // c.block_size + 1
        stride = bps
        if c.geom.get("state"):
            bps = max(bps, int(q))
            stride = bps + 1
        rows[c.name] = ([(0, bps - 1, 1 + j * stride) for j in range(w)], w * stride + 1, bps)

    def at(x, start):
        if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == w * q:
            return torch.arange(start, start + q, dtype=x.dtype, device=x.device).repeat(w).view_as(x)
        return x

    for t in range(1, steps + 1):
        acc = cv.fresh_accepted(t, w, q)
        sl = [t - 1 + q] * w
        tables, slots, mw = {}, {}, {}
        for c in env.caches:
            rw, scratch, bps = rows[c.name]
            tables[c.name], slots[c.name] = env._tables(c, rw, scratch, bps, sl, q=q)
            n = bps if c.geom.get("state") else (sl[0] - 1) // c.block_size + 1
            mw[c.name] = [{"seq_len": sl[0], "first_block": 0, "n": n} for _ in range(w)]
        kv = env._multi(kv0.bufs, tables, slots, sl, q=q, accepted=acc)
        a, kw, _ = C.random_args(s, g, kv=kv)
        a, kw = tuple(at(x, t - 1) for x in a), {k: at(v, t - 1) for k, v in kw.items()}
        out["fresh"].append({"args": (a, kw, kv), "src": i0, "window": None, "mwin": mw})
    return out


def _is_multi(kv):
    """A per-cache layer's KV (``cases_vllm.MultiKV``): {name: (view, bound)} buffers, per-cache tables / slots."""
    return kv is not None and all(isinstance(getattr(kv, a, None), dict) for a in ("bufs", "tables", "slots"))


def _kv_of(args):
    kv = args[2] if isinstance(args, (tuple, list)) and len(args) >= 3 else None
    if _is_multi(kv):
        return kv
    return kv if kv is not None and hasattr(kv, "cache") and hasattr(kv, "slots") else None


def _block_bytes(t):
    """[blocks, bytes] of a cache buffer (any dtype, fp8 included: compared as raw bytes)."""
    import torch
    t = t.contiguous()
    return t.view(torch.uint8).reshape(t.shape[0], -1)


def _probe_call_multi(cases, probe, case, kv, rec):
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
        pages = []
        for j, wd in enumerate(wins):
            idx = tab[j, int(wd["first_block"]):int(wd["first_block"]) + int(wd["n"])].long().to(pre[n].device)
            pages.append(pre[n][idx].cpu())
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
        c = next((c for c in C.env.caches if c.name == n), None) if C else None
        lc = getattr(getattr(C, "env", None), "lc", None)
        if checked and c is not None and lc is not None and lc.bound_cache_layout(getattr(c, "module", None), bound) is not None:
            ratio = tpe[n]
            entry = _entry_slots(sl, bs, dict(tokens_per_entry=ratio, entries_per_block=bs // ratio,
                                              slot_unit="entry"))
            row_changes = (_block_bytes(pre[n]) != _block_bytes(bound)).reshape(
                bound.shape[0], bound.shape[1], -1).any(-1)
            mask = torch.ones_like(row_changes)
            for x in entry:
                if x >= 0:
                    block, row = divmod(x, bs // ratio)
                    if block != 0:
                        mask[block, row] = False
            outside = int(row_changes[mask].sum())
        caches[n] = {"slots": sl, "block_size": bs, "windows": wins, "pre": pages, "outside_changed": outside,
                     "checked": checked, "changed_blocks": int(changed.sum()), "tokens_per_entry": tpe.get(n, 1),
                     "slot_changed": [bool(changed[x // bs]) for x in sl] if checked else None}
        if cols is not None:
            caches[n]["state_columns"] = cols
            caches[n]["columns_changed"] = [bool(changed[b]) for b in cols]
    rec["kv"] = {"multi": True, "caches": caches, "seq_lens": [int(x) for x in kv.seq_lens.reshape(-1).tolist()]}
    if q > 1:
        acc = getattr(kv, "accepted", None)
        rec["kv"]["spec_decode"] = {"q": q, "num_accepted_tokens": [int(x) for x in acc.reshape(-1).tolist()]
                                    if acc is not None else None}
    return rec


def _width(args):
    import torch
    a = args[0] if isinstance(args, (tuple, list)) and args else ()
    for x in list(a) + list((args[1] if len(args) > 1 and isinstance(args[1], dict) else {}).values()):
        if torch.is_tensor(x) and x.is_floating_point() and x.dim() >= 2:
            return int(x.shape[0])
    return 1


def probe_call(cases, probe, case, bs_default=None, lay=None):
    """One eager call with the probe sink around it; the KV cache before / after. With the contract's
    kv_write ``lay``out, the current slots' K / V rows are set to NaN first: a captured cache already holds
    the token the native layer wrote, so only a poisoned row shows whether the kernel wrote it."""
    import torch
    args = case["args"]
    kv = _kv_of(args)
    rec = {"src": case.get("src"), "width": _width(args), "exception": None, "kv": None}
    if _is_multi(kv):
        return _probe_call_multi(cases, probe, case, kv, rec)
    if _is_sgl_kv(kv):
        return _probe_call_sgl(cases, probe, case, kv, rec, lay)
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
            "post_slot": post_slot,
            "slot_changed": written, "poisoned": poisoned,
            "outside_changed": int(changed.reshape(changed.shape[0], -1)[mask].sum()),
        }
    return rec


def _is_sgl_kv(kv):
    """An SGLang decode batch (``cases_sglang.DecodeKV``): no packed cache, this layer's K and V token-row pools
    (``kv_buffers``), the rows of every sequence's positions and the current tokens' rows (``slots``)."""
    return (kv is not None and getattr(kv, "cache", None) is None and getattr(kv, "kv_buffers", None) is not None
            and getattr(kv, "rows", None) is not None and getattr(kv, "slots", None) is not None)


def sgl_page_layout(kb, vb, fmt):
    """The layout of the probe's SGLang KV pages: one token per page (block size 1), ``[H, 1, qk + v]`` cache
    elements, K then V per head -- the vLLM-shaped page ``layer_capture_sglang.kv_window_extra`` records (and
    ``ref_stage_lib.gather_paged_kv`` reads), built from this layer's K ``[rows, H, qk]`` and V ``[rows, H, v]``
    pools (bytes). ``kv_read_row`` / ``kv_write_row`` address these pages with it."""
    es = _elem(fmt)
    H = int(kb.shape[1])
    qk = int(kb[0].numel()) // H // es
    v = int(vb[0].numel()) // H // es
    return {"kv_strides": {"page": H * (qk + v), "head": qk + v, "pos": qk + v, "v_offset": qk},
            "kv_fmt": fmt, "kv_heads": H, "qk": qk, "v": v, "block_size": 1}


def _sgl_pages(kb, vb, rows):
    """``[n, H, 1, qk + v]`` uint8 pages of pool ``rows`` (K bytes then V bytes per head)."""
    import torch
    k = kb.index_select(0, rows)
    v = vb.index_select(0, rows)
    return torch.cat([k.reshape(k.shape[0], k.shape[1], -1), v.reshape(v.shape[0], v.shape[1], -1)], -1).unsqueeze(2)


def _lcs_sglang():
    """``layer_capture_sglang`` as the SGLang harness loaded it (``cases_sglang._load``: ``_csg_`` module), else
    this directory's copy (by path: mp_harness may have popped this directory off sys.path)."""
    m = sys.modules.get("_csg_layer_capture_sglang") or sys.modules.get("layer_capture_sglang")
    if m is not None:
        return m
    spec = importlib.util.spec_from_file_location("_sp_layer_capture_sglang", os.path.join(HERE, "layer_capture_sglang.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.modules["_sp_layer_capture_sglang"] = m
    return m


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
        out.append({"index_k_pages": buf.index_select(0, idx.to(buf.device)).detach().cpu().clone()})
    return out


def _probe_call_sgl(cases, probe, case, kv, rec, lay=None):
    """``probe_call`` of an SGLang decode batch (``_is_sgl_kv``), recorded in the single-cache format the judge
    reads: the window's pages before the call as vLLM-shaped pages (``sgl_page_layout``), one compact row per
    position, the slots in that compact numbering (``window base + seq_len - 1 - first_block``), the current
    rows' pages after the call. With the contract's ``kv_write`` layout the current tokens' K / V are set to
    NaN first (``stage_cases.kv_slot_offsets_split``: the stage harness's own addressing of the split pool;
    without ``v_strides`` the whole row). Changes outside the current rows are counted on the pool rows (K and
    V bytes). ``num_kv_splits``: the batch's own split count (the attention reference's segment grid)."""
    import torch
    import stage_cases as SC
    kb, vb = kv.kv_buffers
    C = _decoder(cases)
    fmt = (lay or {}).get("kv_fmt") or (C.kv_format() if C is not None and hasattr(C, "kv_format") else "bf16")
    plo = sgl_page_layout(kb, vb, fmt)
    if lay and (int(lay.get("kv_heads") or 0), int(lay.get("qk") or 0), int(lay.get("v") or 0)) != \
            (plo["kv_heads"], plo["qk"], plo["v"]):
        raise ValueError(f"the contract's kv_write layout (kv_heads {lay.get('kv_heads')}, qk {lay.get('qk')}, v "
                         f"{lay.get('v')}) does not describe this layer's SGLang pool (K {tuple(kb.shape)}, V "
                         f"{tuple(vb.shape)} bytes, {fmt})")
    raw = [int(x) for x in kv.slots.reshape(-1).tolist()]
    win = case.get("window")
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
    for j, w in enumerate(win):
        rows = kv.rows[j]
        f, L = int(w["first_block"]), int(w["seq_len"])
        pre.append(_sgl_pages(pre_k, pre_v, rows[f:L].to(torch.int64).to(kb.device)).cpu())
        slots.append(int(w["base"]) + L - 1 - f)
        s = raw[j]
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
        "page_layout": plo, "sglang": True, "pool_slots": raw,
    }
    if wfields is not None:
        rec["kv"]["window_fields"] = wfields
    if torch.is_tensor(nks):
        rec["kv"]["num_kv_splits"] = nks.detach().reshape(-1)[:len(win)].cpu().clone()
    return rec


def _save(res, out):
    """torch.save through a temp file: a rank killed mid-save keeps its last complete record."""
    import torch
    tmp = f"{out}.tmp"
    torch.save(res, tmp)
    os.replace(tmp, out)


def rank_main(task, out, steps, repeats, n_single, kv_layout=None):
    """One rank of one block configuration (MK_PROBE=1, MK_PROBE_BLOCKS from the parent). Returns the
    exit code: 1 when the rank failed before or outside a call (the parent then stops its peers).
    After every call the ranks agree whether all of them are healthy (``ctl.agree``), so they stop at the
    same call and never wait in different collectives; the records are saved after every call, so a
    rank killed later keeps what it recorded."""
    import torch
    res = {"rank": int(os.environ.get("RANK", 0)), "blocks": os.environ.get("MK_PROBE_BLOCKS", "all"),
           "calls": [], "error": None}
    rk = None
    try:
        mp = _load_mp(task)
        mp._die_with_parent()
        mp._cap_file_size()
        rk = mp._Rank(task)
        cases, h, meta = rk.cases, rk.h, rk.meta
        probe = _probe_mod(task)
        lay = _json(kv_layout) if kv_layout else None
        bs = None
        try:
            S0 = cases._C.steps[0] if _decoder(cases) is not None else None
            bs = int(((S0 or {}).get("extra") or {}).get("block_size") or 0) or None
        except Exception:
            bs = None
        stop = False
        for rep in range(repeats):
            seqs = build_sequences(cases, h, meta, steps, n_single)
            for name in SEQS:
                for k, case in enumerate(seqs[name]):
                    try:
                        c = probe_call(cases, probe, case, bs, lay)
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


def ranks_main(task, out, blocks, steps, repeats, n_single, timeout, kv_layout=None):
    """Every block configuration, every rank (run under the TP-group lock); writes OUT/index.json."""
    task, out = os.path.abspath(task), os.path.abspath(out)
    mp = _load_mp(task)
    meta = mp._meta(task)
    _, _, cand = mp.legs(task, meta)
    idx = {"tp": int(meta.get("tp") or 1), "configs": []}
    for b in blocks:
        tp, env = mp._leg_env(meta, cand)
        env["MK_PARENT_PID"] = str(os.getpid())        # the ranks die with run-ranks (PR_SET_PDEATHSIG)
        env.update(MK_PROBE="1", MK_PROBE_BLOCKS=str(b), PYTHONSAFEPATH="1", MK_TASK_DIR=task)
        procs, rows = [], {}
        for r in range(tp):
            d = os.path.join(out, f"blocks_{b}")
            os.makedirs(d, exist_ok=True)
            p_out = os.path.join(d, f"rank{r}.pt")
            for x in (p_out, f"{p_out}.tmp"):
                if os.path.exists(x):
                    os.remove(x)
            renv = dict(env, RANK=str(r), LOCAL_RANK=str(r))
            log = open(os.path.join(d, f"rank{r}.log"), "w")
            cmd = [sys.executable, THIS, "rank", "--task", task, "--out", p_out, "--steps", str(steps),
                   "--repeats", str(repeats), "--cases", str(n_single)] + (["--kv-layout", kv_layout] if kv_layout else [])
            procs.append((subprocess.Popen(cmd, env=renv, cwd=task, stdout=log, stderr=subprocess.STDOUT,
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
        idx["configs"].append({"blocks": str(b), "ranks": rows})
        _write_json(os.path.join(out, "index.json"), idx)
    _write_json(os.path.join(out, "index.json"), idx)
    return idx


def _locked_judge(task, recs, contract, lock, env, d, work, timeout):
    """``judge`` in a subprocess under the layer task's TP-group lock, as the ranks ran: on a prefix-lite task the
    references' weights are built live on the group's GPUs (``prefix_live.weights_for``; SGLang's worker sizes its
    KV pool from the free memory), which must not race other work on those GPUs. The same judge, so the same
    result; when the locked run leaves no result (no lock, a crash), the judge runs here as before."""
    jout = os.path.join(work, "judge.json")
    if os.path.exists(jout):
        os.remove(jout)
    cmd = lock + [sys.executable, os.path.join(d, "tp_group_lock.py"), "--task", d, "--",
                  sys.executable, THIS, "judge", "--task", task, "--records", recs, "--out", jout] + \
        (["--contract", os.path.abspath(contract)] if contract else [])
    with open(os.path.join(work, "judge.log"), "w") as log:
        p = subprocess.Popen(cmd, cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            p.wait(timeout=timeout + 600)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    res = _json(jout)
    if isinstance(res, dict) and "ok" in res:
        return res
    return judge(task, recs, contract, None)


def parse_blocks(s):
    out = []
    for x in str(s or DEFAULT_BLOCKS).split(","):
        x = x.strip().lower()
        if x:
            out.append("all" if x in ("all", "0", "default") else str(int(x)))
    return out or ["all"]


def run(task, workspace, out, contract=None, steps=DEFAULT_STEPS, repeats=DEFAULT_REPEATS, blocks=DEFAULT_BLOCKS,
        n_single=DEFAULT_CASES, timeout=DEFAULT_TIMEOUT):
    """The probe of WS: a copy (its own FlyDSL cache) under the layer task's GPU lock, then ``judge``."""
    sys.path.insert(0, HERE)
    import fuse_gate as FG
    import stage_scaffold as SS
    task, workspace, out = os.path.abspath(task), os.path.abspath(workspace), os.path.abspath(out)
    work = os.path.join(os.path.dirname(out), "probe_work")
    recs = os.path.join(os.path.dirname(out), "probe_records")
    shutil.rmtree(recs, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    t0 = time.monotonic()
    d = FG.copy_ws(workspace, os.path.join(work, "ws"))
    lock, env = SS._lock_cmd(task)
    env = dict(env, FLYDSL_RUNTIME_CACHE_DIR=tempfile.mkdtemp(prefix="flydsl_", dir=work), PYTHONSAFEPATH="1")
    for k in ("MK_STAGE_ALLOW_NATIVE", "MK_STAGE_BLOCKS", "MK_PROBE", "MK_PROBE_BLOCKS"):
        env.pop(k, None)
    bl = parse_blocks(blocks)
    lay_args = []
    try:
        C = Contract(os.path.abspath(contract or default_contract(task)))
        lay = C.kv_layout(C.kv_stage())[0] if C.kv_stage() else None
    except (SystemExit, Exception):
        lay = None              # judge() reports the contract problem
    if lay:
        lay_path = os.path.join(work, "kv_layout.json")
        _write_json(lay_path, lay)
        lay_args = ["--kv-layout", lay_path]
    cmd = lock + [sys.executable, os.path.join(d, "tp_group_lock.py"), "--task", d, "--",
                  sys.executable, THIS, "run-ranks", "--task", d, "--out", recs, "--blocks", ",".join(bl),
                  "--steps", str(steps), "--repeats", str(repeats), "--cases", str(n_single),
                  "--timeout", str(timeout)] + lay_args
    log_path = os.path.join(work, "run.log")
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            p.wait(timeout=timeout * (len(bl) + 1) + 600)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    rec_idx = _json(os.path.join(recs, "index.json"))
    if rec_idx is None:
        with open(log_path, errors="replace") as fh:
            text = fh.read()
        fault = SS.env_fault(p.returncode, text)
        res = {"ok": False, "no_verdict": bool(fault), "category": None if fault else "compile",
               "problems": [f"no_verdict: probe: {SS.ENV_FAULT_NOTE[fault]} (log {log_path})" if fault
                            else f"compile: the probe produced no records (exit {p.returncode}; log {log_path})"],
               "log": log_path}
        _write_json(out, res)
        res["out"] = out
        return res
    done_cfgs = [str(c.get("blocks")) for c in (rec_idx.get("configs") or [])]
    if done_cfgs != [str(b) for b in bl]:
        with open(log_path, errors="replace") as fh:
            fault = SS.env_fault(p.returncode, fh.read())
        res = {"ok": False, "no_verdict": bool(fault), "category": None if fault else "hang",
               "problems": [f"no_verdict: probe: {SS.ENV_FAULT_NOTE[fault]} (log {log_path})" if fault else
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
    fault = SS.env_fault(1, rank_text) if rank_text else None
    if fault:
        res = {"ok": False, "no_verdict": True, "category": None,
               "problems": [f"no_verdict: probe: {SS.ENV_FAULT_NOTE[fault]} (rank logs under {recs})"],
               "log": log_path, "records": recs}
        _write_json(out, res)
        res["out"] = out
        return res
    res = _locked_judge(task, recs, contract, lock, env, d, work, timeout)
    res.update(workspace=workspace, log=log_path, seconds=round(time.monotonic() - t0, 1),
               settings={"steps": steps, "repeats": repeats, "blocks": bl, "cases": n_single}, no_verdict=False)
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(env["FLYDSL_RUNTIME_CACHE_DIR"], ignore_errors=True)
    _write_json(out, res)
    res["out"] = out
    return res


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--task", required=True)
    r.add_argument("--workspace", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--contract", default="")
    r.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    r.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    r.add_argument("--blocks", default=DEFAULT_BLOCKS)
    r.add_argument("--cases", type=int, default=DEFAULT_CASES)
    r.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    j = sub.add_parser("judge")
    j.add_argument("--task", required=True)
    j.add_argument("--records", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--contract", default="")
    rr = sub.add_parser("run-ranks", help="internal: under the TP-group lock")
    rr.add_argument("--task", required=True)
    rr.add_argument("--out", required=True)
    rr.add_argument("--blocks", default=DEFAULT_BLOCKS)
    rr.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    rr.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    rr.add_argument("--cases", type=int, default=DEFAULT_CASES)
    rr.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    rr.add_argument("--kv-layout", default="")
    rk = sub.add_parser("rank", help="internal: one rank")
    rk.add_argument("--task", required=True)
    rk.add_argument("--out", required=True)
    rk.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    rk.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    rk.add_argument("--cases", type=int, default=DEFAULT_CASES)
    rk.add_argument("--kv-layout", default="")
    a = ap.parse_args(argv)
    if a.cmd == "rank":
        return rank_main(os.path.abspath(a.task), a.out, a.steps, a.repeats, a.cases, a.kv_layout or None)
    if a.cmd == "run-ranks":
        ranks_main(a.task, a.out, parse_blocks(a.blocks), a.steps, a.repeats, a.cases, a.timeout, a.kv_layout or None)
        return 0
    try:
        if a.cmd == "run":
            res = run(a.task, a.workspace, a.out, a.contract or None, a.steps, a.repeats, a.blocks, a.cases, a.timeout)
        else:
            res = judge(a.task, os.path.abspath(a.records), a.contract or None, os.path.abspath(a.out))
    except SystemExit as e:
        if not isinstance(e.code, str):
            raise
        res = {"ok": False, "problems": [f"compile: {e.code}"], "category": "compile"}
    print(json.dumps(res, indent=2, default=str))
    sys.stderr.write(f"STAGE_PROBE: {'PASS' if res.get('ok') else 'FAIL'}\n")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
