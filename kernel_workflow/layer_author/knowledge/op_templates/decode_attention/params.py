"""Template parameters of ``decode_attention``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes and port names come from ``op_spec`` (the query input, with ``kv_write = "fold"`` the
  current token's key / value inputs, and the output), so they cannot drift from ``stages.json``;
- the numerics switches (``tile``, ``segments``, ``q_fmt``, ``p_fmt``, ``window``, ``sinks``,
  ``kv_fmt``, ``block_size``, ``scale``, ``bt_stride``, ``kv_strides``, ``kv_write`` and -- with
  ``kv_write = "fold"`` -- ``kv_scale``) come from ``op_params``, which is a statement about the
  **backend**, read off the kernels ``op_spec.native_sources`` names. They are invisible in the op
  signature, so there is no defensible default: a missing one is a rejection, not a guess.

``kv_write``: ``"none"`` -- the cache already holds the current token (another stage wrote it);
``"fold"`` -- this stage writes the current token's K / V into the cache itself (one owner task per
kv head) and attends the last position from the registers, rounded the way the cache stores it.

``o_gate``: ``""`` -- the stage ends at the attention output; ``"sigmoid"`` -- the stage also holds
the model's output gate after the attention call, ``out = A * sigmoid(gate)`` with ``A`` the
attention output **materialised in bf16** (the attention op's output dtype) and, with ``o_norm =
"rms"``, first normalised per head (``A * rsqrt(mean(A^2) + o_norm_eps)``, no weight). Whether the
sigmoid is rounded to bf16 before the product (``o_gate_fmt = "bf16"``: eager torch) or kept in fp32
(``""``: an Inductor-fused or Triton-fused gate) is a fact about how the model code runs, not about
the op. The gate is a stage input: a separate ``[rows, heads, v_dim]`` / ``[rows, heads * v_dim]``
port (named ``gate`` / ``o_gate`` / ``og`` / ``attn_gate``) or the second part of each head of a
``q_gate [rows, heads, qk_dim + v_dim]`` port (the projection's per-head ``[q | gate]`` packing).
Whether the gate is in the stage at all is the Contract's cut, so the tables read it from a deploy
input (``o_gate_in_stage``), never from the model's name.

``sinks`` adds ``sink_fmt`` (``"fp32"`` | ``"bf16"``): the element format of the per-head sink tensor
the backend reads (the model's parameter, as it was loaded); the kernel widens it to fp32 on load.
Its path on the layer is the stage's sink weight (``op_spec.weights``, the one entry whose last
component names a sink); a stage listing none keeps mk_stage's attribute lookup.

SGLang's token-addressed KV (version 7; every new key defaults to the vLLM behaviour, under which the
generated kernel is unchanged):

- ``kv_strides`` with ``v_page`` / ``v_head`` / ``v_pos`` (and ``v_offset`` 0): V lives in its **own**
  allocation (``v_cache``, another base pointer) with its own strides, as SGLang's ``MHATokenToKVPool`` keeps
  ``k_buffer[i]`` / ``v_buffer[i]``; ``pos`` / ``v_pos`` may be 0 with ``block_size`` 1 (never multiplied).
- ``bt_rows``: ``""`` -- block-table row = decode row (vLLM); ``"req_pool"`` -- the table is SGLang's
  ``req_to_token`` (int32, ``bt_stride`` = its row stride, one **token** row per entry, so ``block_size`` must
  be 1) and decode row ``r`` reads table row ``req_pool_indices[r]`` (int64); the entry's byte offset is formed
  in 64 bits (``4097 x 140004`` int32 is past 2^31 bytes).
- ``split_merge``: ``""`` -- the backend merges its splits unnormalised (vLLM ``reduce_segments``: ``(m, l,
  acc)``); ``"lse"`` -- each split stores ``acc / l`` and ``lse = m + log(l)``, merged by log-sum-exp (SGLang
  ``_fwd_kernel_stage2``). With the **same partition** (SGLang at width 1: ``num_kv_splits`` splits of
  ``cdiv(cdiv(L, S), 32) * 32`` tokens = ``segments`` 16 of ``tile`` 32) both are ``sum_i exp(m_i) acc_i /
  sum_i exp(m_i) l_i``: the probabilities and their ``P_FMT`` grid are identical, the two differ only in fp32
  rounding (one division, log and exp per split), which the tolerance's fp32 accumulate term covers. The kernel
  merges in the ``(m, l, acc)`` form for both; the bench's native runs the backend's own merge.
- ``sink_at`` (optional, ``""``): SGLang adds the sink to the merged denominator only (``"combine"``), which the
  template does not model (its sink seeds segment 0); ``"combine"`` is refused.

Block-sparse selection (version 8; every new key defaults to the contiguous behaviour, under which the generated
kernel is unchanged):

- ``kv_select`` (optional, ``"contiguous"``): ``"block_list"`` -- the stage attends only the positions of the
  logical blocks a selection port lists (an indexer's output): an int32 input ``[rows, NB]`` (one list for every
  kv head) or ``[rows, kv_heads, NB]`` (a list per kv head), logical block ids of ``select_block`` positions in
  canonical order (ascending, ``-1`` padding last). The backend attends entries ``0 .. min(NB, cdiv(L,
  select_block)) - 1``; an entry that is ``-1`` or past the row's last block is a neutral update; the last
  (current) block is partial (positions ``>= L`` masked); position ``p`` of entry ``e`` is ``e * select_block +
  p`` through the block table (vLLM's block-sparse GQA Triton decode, ``page = block_table[r, blk]``). The selected entries play
  the role of the backend's tiles (``tile == select_block``) and its split-K segments are ``cdiv(NB, segments)``
  entries each.
- ``select_block`` (required with ``block_list``): the selection's block size in positions (a power of two >= 64
  and a multiple of ``block_size``; equal to ``tile``).
- ``partial_fmt`` (optional, ``""``): ``"bf16"`` -- each split-K segment's partial output is normalised and
  stored in bf16 before the merge, which weights the partials by their log-sum-exp (vLLM's block-sparse GQA Triton decode:
  ``_gqa_sparse_decode_kernel`` stores ``acc * exp2(m - lse)`` in the query dtype, ``_merge_topk_attn_out_kernel``
  merges with ``exp2(lse - max) / sum``). Each segment then has to be one task (``SPLIT == segments``).

How the stage runs (version 6) is not a backend fact and is not in ``op_params``: ``SPLIT`` (how many
tasks one kv head's ``segments`` are dealt to; the last task of a kv head merges the others' parts the way
the backend's ``reduce_segments`` does) and ``QGROUP`` (query heads per task) come from ``op_spec["perf"]``
(``{"split": n, "heads_per_task": n}``) when given, else from ``default_split`` (see there): a full-context
layer with few kv heads splits its segments over tasks, a windowed one keeps one task per kv head (v5).
A skeleton slot that does not allocate the split's stage scratch gets ``SPLIT = 1``.

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes
the stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import os
import re

WAVE = 64
# cvt_pk_fp8_f32 / cvt_f32_fp8 are the arch's fp8: FNUZ on gfx942, OCP e4m3 on gfx950. A format
# the arch does not have would silently round through the other one.
ARCH_FP8 = {"gfx942": "fp8_e4m3fnuz", "gfx950": "fp8_e4m3"}
FMTS = ("", "bf16") + tuple(sorted(set(ARCH_FP8.values())))
# Query heads one task holds (version 5: one task = one kv head's query heads, so its K / V are read
# once for all of them; a larger group is cut into tasks of the largest divisor <= HMAX). Mirrors
# stage_decode_attention.HMAX (tests/test_params.py checks the two agree).
HMAX = 16
# The smallest backend tile the lane layout holds (one 16-position MFMA block per tile at least).
MIN_TILE = 16
# VGPR estimate (see estimate_vgpr): a base for addresses, loop state, the row / round bookkeeping and
# the compiler's scheduling slack, plus the per-lane state that grows with the shape. Calibrated on the
# bench shapes' ISA (.amdhsa_next_free_vgpr, gfx942, FlyDSL 0.4.0; tests/test_params.py MEASURED): the
# residual (measured - state) is 56 .. 146 at <= 256 threads and 33 .. 117 above, where the wave is
# capped at 256 VGPRs and the kernel takes 32 positions per wave per round with the V loads late.
VGPR_BASE = 150
VGPR_BASE_CAPPED = 120
# Threads per block above which a wave has at most 256 VGPRs (gfx942: 512 per SIMD lane, 2 waves of a
# 512-thread block per SIMD); the kernel switches to its lower-register round (stage_decode_attention.POSW).
FULL_VGPR_THREADS = 256
# The old envelope of head dims (qk + v dims per 64 lanes), kept so that version 5 accepts nothing
# version 4 refused: wider heads would need more per-lane state than the estimate is calibrated on.
MAX_DIMS_PER_LANE = 12
# The hand-off tile of a flattened [rows, heads * v_dim] output port: 16 columns, all rows.
TILE_COLS = 16
# Version 6: SPLIT a kv head's segments over tasks when the stage would otherwise run on fewer than
# SPLIT_BELOW_TASKS tasks (a CU each), keeping SPLIT * tasks <= MAX_SPLIT_TASKS; only for a full-context
# layer (WINDOW 0): a window's tiles sit in the last segment or two, so splitting it only adds a merge.
SPLIT_BELOW_TASKS = 64
MAX_SPLIT_TASKS = 256
# ... and, still below SPLIT_BELOW_TASKS tasks after the split, narrow the query-head groups (QGROUP: the largest
# divisor of the group, at least MIN_QGROUP, that reaches it): a split segment's work is a short latency chain, so
# more, narrower tasks finish sooner (the development model's full attention, 1 kv head x 16 heads x 16 segments:
# 16 -> 64 tasks, 24.9 / 42.2 / 182.0 -> 18.4 / 33.0 / 143.6 us at ctx 1024 / 20480 / 131072, bench/sweep*.json);
# each group re-reads its kv head's K / V, which L2 absorbs.
MIN_QGROUP = 2
# One scratch record per (row, query head, non-owner split): the accumulator, the frame max, the denominator.
REC_PAD = 4

KV_WRITES = ("none", "fold")
# The cache write's quantisation, the same switch as rope_kv's: "div" stores x / scale (fp32
# divide, then the cache format), "" stores x.
KV_SCALES = ("", "div")

REQUIRED = ("kv_fmt", "block_size", "scale", "tile", "segments", "window", "q_fmt", "p_fmt",
            "sinks", "bt_stride", "kv_strides", "kv_write", "o_gate")
# Keys a switch makes required: {switch: {value: [keys required when op_params[switch] == value]}}
# (backend_table.validate checks a table covers them for every value its rule can produce).
CONDITIONAL_REQUIRED = {"kv_write": {"fold": ["kv_scale"]},
                        "o_gate": {"sigmoid": ["o_gate_fmt", "o_norm"]},
                        "o_norm": {"rms": ["o_norm_eps"]},
                        "sinks": {True: ["sink_fmt"]},
                        "kv_select": {"block_list": ["select_block"]}}

# Version 8: which positions the stage attends (``kv_select``): "contiguous" -- 0 .. L - 1 (the pre-variant
# behaviour, also when the key is absent); "block_list" -- the logical blocks an int32 selection port lists.
KV_SELECTS = ("contiguous", "block_list")
# op_spec input names of the selection port (an indexer's top-k output).
SEL_NAMES = ("topk_indices", "block_ids", "topk_blocks", "sel_blocks", "kv_blocks")
# The smallest selection block: one selected entry is exactly one backend tile and one wave's positions of a
# round (POSW == TILE from 64 on), so a wave reads one entry per round.
MIN_SELECT_BLOCK = 64
# The format a segment's normalised partial output is stored in before the merge (``partial_fmt``):
# "" = no partial is materialised (the unnormalised (m, l, acc) merge); "bf16" = the block-sparse Triton decode's o_partial.
PARTIAL_FMTS = ("", "bf16")

# The sink tensor's element format (``sink_fmt``): the backend hands its kernel the model's sink
# parameter as it is (a bf16 one when the model builds it in the default dtype) and the kernel widens
# each logit to fp32 on load; so does the template, and the host converts nothing. The tensor's path
# on the layer is the one ``op_spec.weights`` entry whose last component names a sink
# (SINK_NAME_PART); a stage that lists none reads role sinks as the KV handle's mk_fields declares it.
SINK_FMTS = ("fp32", "bf16")
SINK_NAME_PART = "sink"

# The model's output gate after the attention call (``o_gate``), the rounding of its sigmoid
# (``o_gate_fmt``: "bf16" = eager torch rounds sigmoid(gate) to the tensor's bf16 before the
# product; "" = one fp32 expression, rounded once at the store) and the optional weightless per-head
# RMS norm in front of it (``o_norm``, the fused rms_norm_gated form).
O_GATES = ("", "sigmoid")
O_GATE_FMTS = ("", "bf16")
O_NORMS = ("", "rms")
# op_spec input names of the gate: a separate port, or q_gate (per head [q | gate]).
GATE_NAMES = ("gate", "o_gate", "og", "attn_gate")
QGATE_NAMES = ("q_gate",)
# The cache layout as element strides of the physical buffer, K at 0 and V at ``v_offset`` within
# one (page, head, position). Backends name their layouts differently and some pick one at run
# time, so the template takes the strides the backend actually allocated, not a name.
STRIDES = ("page", "head", "pos", "v_offset")
# The extension for an x-packed K / dim-strided V (vLLM's paged-attention layout): K dim d sits at
# (d // x) * x_stride + d % x past K[page, head, pos], V dim d at d * v_dim, and V positions step
# by v_pos. A dict with exactly STRIDES + X_STRIDES; any other key set is a layout this template
# does not understand and is rejected.
X_STRIDES = ("x", "x_stride", "v_pos", "v_dim")
# The extension for V in its own allocation (version 7; SGLang's separate K / V pool buffers): V[page, head,
# pos, j] at element v_page * page + v_head * head + v_pos * pos + j of the V base pointer (``v_offset`` 0).
V_STRIDES = ("v_page", "v_head", "v_pos")
# Where the block table's row of a decode row comes from (version 7): "" = the row itself (vLLM's
# block_table[r]); "req_pool" = req_pool_indices[r] (int64) into SGLang's req_to_token, token-addressed.
BT_ROWS = ("", "req_pool")
# How the backend merges its splits (version 7): "" = unnormalised (m, l, acc) (vLLM reduce_segments);
# "lse" = normalised parts + log-sum-exp (SGLang stage 2). Same partition -> the same sum up to fp32 rounding.
SPLIT_MERGES = ("", "lse")
# Where the backend adds the sink (version 7, optional op_param): "" = it seeds segment 0 (the template).
SINK_ATS = ("",)
# Values a key takes when it is "off" (the pre-variant behaviour), beyond False / "" / 0 / None:
# the regression check (task book 7.2) accepts these for keys older shapes did not have.
OFF_VALUES = {"KV_WRITE": ("none",), "Q_PORT": ("q",), "OUT_PORT": ("out",),
              # the sink tensor read before sink_fmt existed: fp32
              "SINK_FMT": ("fp32",),
              # version 6: one task per kv head's query-head chunk (v5), the v5 chunking
              "SPLIT": (1,), "QGROUP": (0,),
              # version 8: every position of the row
              "KV_SELECT": ("contiguous",)}
# The device function's port arguments and the parameter that renames each (fill).
PORT_ARGS = {"port_q": "Q_PORT", "port_k": "K_PORT", "port_v": "V_PORT", "port_g": "G_PORT",
             "port_out": "OUT_PORT", "port_s": "SEL_PORT"}

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)
# The key / value hand-off waits: a stage without kv_write = "fold" has no such ports and must not
# name them at all (the stage gate checks every io.wait against the stage's inputs), so fill drops
# the block instead of leaving it behind ``if FOLD``.
KV_WAIT_RE = re.compile(r"^[ \t]*# --- kv hand-off waits .*?^[ \t]*# --- end of kv hand-off waits ---\n",
                        re.S | re.M)
# The same for the gate's hand-off waits (only with o_gate = "sigmoid").
GATE_WAIT_RE = re.compile(r"^[ \t]*# --- gate hand-off waits .*?^[ \t]*# --- end of gate hand-off waits ---\n",
                          re.S | re.M)
# Version 8: the selection port's hand-off wait. The template carries it commented out (the template's own io
# calls name only the ports every stage may have); fill un-comments it with kv_select "block_list" and drops the
# block otherwise.
SEL_WAIT_RE = re.compile(r"^[ \t]*# --- selection hand-off wait .*?^[ \t]*# --- end of selection hand-off wait ---\n",
                         re.S | re.M)
SEL_WAIT_LINE_RE = re.compile(r"^([ \t]*)# (io\.wait\(.*)$", re.M)


def required_for(op_params):
    """The op_params keys ``derive`` needs for these op_params (REQUIRED plus the conditional ones)."""
    keys = list(REQUIRED)
    for switch, by_value in CONDITIONAL_REQUIRED.items():
        for k in by_value.get((op_params or {}).get(switch), []):
            if k not in keys:
                keys.append(k)
    return keys


def heads_per_task(group, qgroup=0):
    """Query heads one task holds: ``qgroup`` when set, else the kv head's whole group up to HMAX, else its
    largest divisor <= HMAX."""
    group = max(1, int(group))
    if qgroup:
        return int(qgroup)
    return max(c for c in range(1, min(group, HMAX) + 1) if group % c == 0)


def n_tasks(params):
    """Tasks of the stage: one per (kv head, ``heads_per_task`` of its query heads, ``SPLIT``-th of its
    segments), over all rows."""
    nq, nkv = int(params["N_Q_HEADS"]), int(params.get("N_KV_HEADS") or 1)
    group = max(1, nq // nkv)
    return nkv * (group // heads_per_task(group, params.get("QGROUP") or 0)) * int(params.get("SPLIT") or 1)


def default_split(p):
    """(SPLIT, why) when ``op_spec["perf"]`` does not say: deal a kv head's ``SEGMENTS`` to that many tasks when
    the stage attends the whole context (``WINDOW`` 0), the backend splits it (``SEGMENTS`` > 1) and one task
    per (kv head, chunk) would leave most CUs idle (< SPLIT_BELOW_TASKS tasks), as long as the split stays
    within MAX_SPLIT_TASKS tasks. Each task then holds exactly the backend's segments, so no result changes
    (only fp32 summation order); otherwise 1, the v5 kernel."""
    nkv = int(p.get("N_KV_HEADS") or 1)
    group = max(1, int(p["N_Q_HEADS"]) // nkv)
    base = nkv * (group // heads_per_task(group, p.get("QGROUP") or 0))
    segs = int(p.get("SEGMENTS") or 1)
    if segs <= 1:
        return 1, "the backend does not split the context (segments 1)"
    if p.get("WINDOW"):
        return 1, f"window {p['WINDOW']}: the cost follows the window, which sits in the last segment(s)"
    if base >= SPLIT_BELOW_TASKS:
        return 1, f"{base} tasks without a split already cover >= {SPLIT_BELOW_TASKS} CUs"
    split = segs
    while split > 1 and base * split > MAX_SPLIT_TASKS:
        split -= 1
        while segs % split:
            split -= 1
    return split, f"full context, {base} task(s) per row set without a split: segments over {split} tasks"


def default_qgroup(p):
    """QGROUP (0 = the largest divisor of the group up to HMAX) when ``op_spec["perf"]`` does not say: with
    ``SPLIT > 1`` and fewer than SPLIT_BELOW_TASKS tasks, the largest divisor of the group >= MIN_QGROUP whose
    task count reaches SPLIT_BELOW_TASKS (else the smallest such divisor), never above MAX_SPLIT_TASKS tasks."""
    split = int(p.get("SPLIT") or 1)
    if split <= 1:
        return 0
    nkv = int(p.get("N_KV_HEADS") or 1)
    group = max(1, int(p["N_Q_HEADS"]) // nkv)
    hg = heads_per_task(group)
    if nkv * (group // hg) * split >= SPLIT_BELOW_TASKS:
        return 0
    divs = [d for d in range(hg, 0, -1) if group % d == 0 and d >= MIN_QGROUP
            and nkv * (group // d) * split <= MAX_SPLIT_TASKS]
    for d in divs:
        if nkv * (group // d) * split >= SPLIT_BELOW_TASKS:
            return 0 if d == hg else d
    return (0 if divs[-1] == hg else divs[-1]) if divs else 0


def split_tiles(seq_len, p, sp):
    """``(tile_lo, tile_hi, holds_last)`` of task ``sp`` (0 .. SPLIT - 1) for a row of ``seq_len`` positions:
    the tiles ``[tile_lo, tile_hi)`` it walks (empty when ``tile_hi <= tile_lo``) and whether it holds the
    current token's position ``seq_len - 1``. Mirrors ``stage_decode_attention._row``: the backend's segments
    ``sp * SPT .. (sp + 1) * SPT - 1`` of ``tiles_per_segment = cdiv(seq_len, SEGMENTS * TILE)`` tiles each,
    on absolute positions, clipped to the window's first tile. A padding row (``seq_len`` 0) runs as 1."""
    L = max(int(seq_len), 1)
    tile, segs, window = int(p["TILE"]), int(p["SEGMENTS"]), int(p.get("WINDOW") or 0)
    split = int(p.get("SPLIT") or 1)
    n_tiles = -(-L // tile)
    tile_start = (max(L - window, 0) // tile) if window else 0
    if split <= 1:
        return tile_start, n_tiles, True
    span = -(-L // (segs * tile)) * (segs // split)
    t_lo, t_hi = int(sp) * span, min((int(sp) + 1) * span, n_tiles)
    return max(tile_start, t_lo), t_hi, ((L - 1) // tile) // span == int(sp)


def scratch_elems(p):
    """u32 elements of the stage scratch of SPLIT > 1 (stage_decode_attention.SCRATCH_ELEMS): a record of
    V_DIM + REC_PAD fp32 per (row, query head, non-owner split), then an 8-byte flag per task."""
    split = int(p.get("SPLIT") or 1)
    if split <= 1:
        return 0
    return int(p["WIDTH"]) * int(p["N_Q_HEADS"]) * (split - 1) * (int(p["V_DIM"]) + REC_PAD) + 2 * n_tasks(p)


def _dims(shape):
    """``"[w, 16, 192]"`` -> ``["w", 16, 192]``; unparseable entries stay strings."""
    out = []
    for p in str(shape).strip("[] ").split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"\d+", p) else p)
    return out


def _named(xs, *names):
    for n in names:
        for x in xs or []:
            if x.get("name") == n:
                return x
    return None


def _query(op_spec):
    """The query input: named q / q_rot / query, else the only 3-D bf16 input."""
    ins = op_spec.get("inputs") or []
    x = _named(ins, "q", "q_rot", "query")
    if x is not None:
        return x
    three = [i for i in ins if len(_dims(i.get("shape", ""))) == 3]
    return three[0] if len(three) == 1 else None


def _reserved():
    """Identifiers of the template's code a port name must not shadow (the device function takes
    its ports as keyword arguments, and fill renames them)."""
    tree = ast.parse(template_source())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.keyword) and n.arg:
            out.add(n.arg)
        elif isinstance(n, ast.alias):
            out.add((n.asname or n.name).split(".")[0])
    return out - set(PORT_ARGS)


def _strides(st, reasons):
    """``(page, head, pos, v_offset, x, x_stride, v_pos, v_dim, split, v_page, v_head)`` of ``kv_strides``;
    ``x .. v_dim`` are 0 for the plain four-stride layout, ``split`` False and ``v_page`` / ``v_head`` 0 unless
    V is in its own allocation (then ``v_pos`` is V's position stride)."""
    keys = sorted(st) if isinstance(st, dict) else None
    ok_ints = isinstance(st, dict) and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                                           for v in st.values())
    if keys == sorted(STRIDES) and ok_ints:
        return tuple(st[k] for k in STRIDES) + (0, 0, 0, 0, False, 0, 0)
    if keys == sorted(STRIDES + X_STRIDES) and ok_ints:
        return tuple(st[k] for k in STRIDES + X_STRIDES) + (False, 0, 0)
    if keys == sorted(STRIDES + V_STRIDES) and ok_ints:
        return (tuple(st[k] for k in STRIDES) + (0, 0, st["v_pos"], 0, True, st["v_page"], st["v_head"]))
    reasons.append(f"kv_strides {st!r} is not {{{', '.join(STRIDES)}}} (optionally with "
                   f"{{{', '.join(X_STRIDES)}}} for an x-packed K, or {{{', '.join(V_STRIDES)}}} for V in its "
                   f"own allocation) of non-negative ints: a layout this template cannot address (a shuffled "
                   f"page) has no such strides and needs another template")
    return (0,) * 8 + (False, 0, 0)


def _gate(op_spec, op_params, p, reasons):
    """The output gate's parameters into ``p`` (``O_GATE`` .. ``G_FLAT``; all off without a gate).

    Gate element ``(row, head, j)`` sits at element ``row * G_ROW + head * G_HEAD + G_OFF + j`` of the
    gate port: a separate ``[rows, heads, v_dim]`` / ``[rows, heads * v_dim]`` port has ``(H * Dv, Dv,
    0)``, a ``q_gate [rows, heads, qk + v]`` port ``(H * (qk + v), qk + v, qk)``."""
    ins = op_spec.get("inputs") or []
    p.update(O_GATE="", O_GATE_FMT="", O_NORM="", O_NORM_EPS=0.0, G_PORT="", G_ROW=0, G_HEAD=0, G_OFF=0,
             G_FLAT=False)
    sep, packed = _named(ins, *GATE_NAMES), _named(ins, *QGATE_NAMES)
    og = op_params.get("o_gate") or ""
    if og not in O_GATES:
        reasons.append(f"o_gate {og!r} is not one of {O_GATES}")
        return
    if not og:
        if sep is not None or packed is not None:
            reasons.append(f"input {(sep or packed)['name']} looks like the attention output gate, but o_gate "
                           f"is '': the stage would take the gate and not apply it (a stage that holds the "
                           f"model's gate multiply needs o_gate = 'sigmoid')")
        if op_params.get("o_norm"):
            reasons.append(f"o_norm {op_params['o_norm']!r} without o_gate: this template has the per-head "
                           f"norm only in front of the sigmoid gate (the fused rms_norm_gated form)")
        return
    p["O_GATE"] = og
    miss = [k for k in CONDITIONAL_REQUIRED["o_gate"][og] if k not in op_params]
    if miss:
        reasons.append(f"op_params is missing {miss}, which o_gate = {og!r} requires: whether the sigmoid is "
                       f"rounded before the product, and whether a per-head norm precedes the gate, are facts "
                       f"about how the model code runs (eager / compiled / a fused kernel)")
        return
    fmt, norm = op_params["o_gate_fmt"] or "", op_params["o_norm"] or ""
    if fmt not in O_GATE_FMTS:
        reasons.append(f"o_gate_fmt {fmt!r} is not one of {O_GATE_FMTS}")
    if norm not in O_NORMS:
        reasons.append(f"o_norm {norm!r} is not one of {O_NORMS}")
    p["O_GATE_FMT"], p["O_NORM"] = fmt if fmt in O_GATE_FMTS else "", norm if norm in O_NORMS else ""
    if p["O_NORM"]:
        eps = op_params.get("o_norm_eps")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0.0 < float(eps) < 1.0:
            reasons.append(f"o_norm_eps {eps!r} is not a number in (0, 1): the norm's epsilon is the model "
                           f"config's (it decides the output wherever a head's mean square is small)")
        else:
            p["O_NORM_EPS"] = float(eps)
    if sep is not None and packed is not None:
        reasons.append(f"both a separate gate input {sep['name']} and a packed q_gate input {packed['name']}")
        return
    g = sep if sep is not None else packed
    if g is None:
        reasons.append(f"o_gate = 'sigmoid' needs the gate as an input: a separate port named "
                       f"{' / '.join(GATE_NAMES)} ([rows, heads, v_dim] or [rows, heads * v_dim]) or a "
                       f"{' / '.join(QGATE_NAMES)} port [rows, heads, qk_dim + v_dim] (per head [q | gate]); "
                       f"a gate inside a packed qkv row is not a form this template reads")
        return
    if str(g.get("dtype", "bf16")) not in ("bf16", "torch.bfloat16", "bfloat16"):
        reasons.append(f"gate input {g['name']} is {g.get('dtype')}; the template loads a bf16 gate")
    gd = _dims(g.get("shape", ""))
    H, Dv, Dq = p["N_Q_HEADS"], p["V_DIM"], p["QK_DIM"]
    p["G_PORT"] = g["name"]
    if sep is not None:
        if gd[1:] == [H, Dv]:
            p["G_ROW"], p["G_HEAD"], p["G_OFF"] = H * Dv, Dv, 0
        elif gd[1:] == [H * Dv]:
            p["G_ROW"], p["G_HEAD"], p["G_OFF"], p["G_FLAT"] = H * Dv, Dv, 0, True
            if Dv % TILE_COLS:
                reasons.append(f"v head dim {Dv} of the flattened gate {g['shape']} is not a multiple of "
                               f"{TILE_COLS}: a head's gate must be whole hand-off tiles")
        else:
            reasons.append(f"gate input {g['name']} {g.get('shape')} is not [rows, {H}, {Dv}] or "
                           f"[rows, {H * Dv}]: one gate value per output element")
    else:
        if gd[1:] == [H, Dq + Dv]:
            p["G_ROW"], p["G_HEAD"], p["G_OFF"] = H * (Dq + Dv), Dq + Dv, Dq
        else:
            reasons.append(f"q_gate input {g['name']} {g.get('shape')} is not [rows, {H}, {Dq} + {Dv}] "
                           f"(per head the {Dq} query dims, then the {Dv} gate dims)")


def _sinks(op_spec, op_params, p, reasons):
    """The sink tensor's format and path (``SINK_FMT`` / ``SINK_PATH``; both "" without sinks).

    The path comes from ``op_spec.weights``: the one weight whose last component names a sink. None
    listed keeps the attribute lookup of mk_stage (``SINK_PATH`` ""); two are ambiguous and refused,
    and a listed sink with ``sinks`` off would be a sink silently dropped, also refused."""
    weights = [str(w) for w in op_spec.get("weights") or []]
    sw = [w for w in weights if SINK_NAME_PART in w.split(".")[-1].lower()]
    p["SINK_FMT"], p["SINK_PATH"] = "", ""
    if not p["SINKS"]:
        if sw:
            reasons.append(f"op_spec lists the sink weights {sw} but sinks is off: the stage's cut holds a sink "
                           f"the backend facts do not describe (sinks True, with its sink_fmt)")
        return
    if "sink_fmt" not in op_params:
        reasons.append("op_params is missing ['sink_fmt'], which sinks requires: the sink tensor's element "
                       "format is a fact about the model's weight (its dtype), and the kernel reads its bytes")
    else:
        fmt = op_params["sink_fmt"] or ""
        if fmt not in SINK_FMTS:
            reasons.append(f"sink_fmt {fmt!r} is not one of {SINK_FMTS} (the kernel widens an fp32 or bf16 "
                           f"logit; another format would be a host conversion)")
        else:
            p["SINK_FMT"] = fmt
    if len(sw) > 1:
        reasons.append(f"op_spec lists {len(sw)} sink weights {sw}: the attention reads one sink logit per "
                       f"query head, so which one is the backend's is ambiguous")
    elif sw:
        p["SINK_PATH"] = sw[0]


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _select(op_spec, op_params, p, reasons):
    """Version 8: the block-sparse selection (``KV_SELECT`` .. ``SEL_PER_HEAD``) and the partial format
    (``PARTIAL_FMT``); all off ("contiguous", "", 0, False) unless ``kv_select`` is ``"block_list"``.

    The selection is an int32 input named one of SEL_NAMES, ``[rows, NB]`` (one list for every kv head) or
    ``[rows, kv_heads, NB]`` (a list per kv head), logical block ids of ``select_block`` positions, canonical
    order, -1 padding. One selected entry is one backend tile (``tile == select_block``), so a wave reads one
    entry per round; the backend's ``segments`` cut the NB entries into ``cdiv(NB, segments)``-entry segments."""
    ins = op_spec.get("inputs") or []
    p.update(KV_SELECT="contiguous", SEL_PORT="", SEL_BLOCK=0, SEL_N=0, SEL_PER_HEAD=False, PARTIAL_FMT="")
    ks = op_params.get("kv_select") or "contiguous"
    sel = _named(ins, *SEL_NAMES)
    pf = op_params.get("partial_fmt") or ""
    if pf not in PARTIAL_FMTS:
        reasons.append(f"partial_fmt {pf!r} is not one of {PARTIAL_FMTS}")
        pf = ""
    if ks not in KV_SELECTS:
        reasons.append(f"kv_select {ks!r} is not one of {KV_SELECTS}")
        return
    if ks == "contiguous":
        if sel is not None:
            reasons.append(f"input {sel['name']} looks like a block selection, but kv_select is 'contiguous': the "
                           f"stage would take the selection and attend every position (a sparse attention needs "
                           f"kv_select = 'block_list')")
        if op_params.get("select_block"):
            reasons.append("select_block is set but kv_select is 'contiguous'")
        if pf:
            reasons.append(f"partial_fmt {pf!r}: the bf16 partials are modelled (and verified) with kv_select "
                           f"'block_list' only (vLLM's block-sparse GQA Triton decode); a contiguous backend that rounds its partials "
                           f"is not read here")
        return
    p["KV_SELECT"], p["PARTIAL_FMT"] = ks, pf
    sb = op_params.get("select_block")
    if not _int(sb) or sb < MIN_SELECT_BLOCK or sb & (sb - 1):
        reasons.append(f"select_block {sb!r} is not a power of two >= {MIN_SELECT_BLOCK}: one selected block is "
                       f"one tile of a wave's round (POSW), so a wave reads one selection entry per round")
    else:
        p["SEL_BLOCK"] = sb
        if sb != p["TILE"]:
            reasons.append(f"select_block {sb} != tile {p['TILE']}: the block-sparse backend runs one tile per "
                           f"selected block (the block-sparse Triton decode: BLOCK_SIZE_K == the sparse block), so its running max is the "
                           f"block's -- another tile length puts the numerator on another grid")
        if p["BLOCK_SIZE"] <= 0 or sb % p["BLOCK_SIZE"]:
            reasons.append(f"select_block {sb} is not a multiple of block_size {p['BLOCK_SIZE']}: a selected block "
                           f"must cover whole cache pages")
    if p["WINDOW"]:
        reasons.append("kv_select 'block_list' with a sliding window: the block-sparse backends read have none")
    if p["SINKS"]:
        reasons.append("kv_select 'block_list' with sinks: the block-sparse backends read have none (the block-sparse Triton decode: "
                       "'no attention sink')")
    if p["BT_ROWS"]:
        reasons.append(f"kv_select 'block_list' with bt_rows {p['BT_ROWS']!r}: a token-addressed table is not read "
                       f"with a block selection here")
    if p["SPLIT_MERGE"]:
        reasons.append(f"kv_select 'block_list' with split_merge {p['SPLIT_MERGE']!r}: not a block-sparse backend's "
                       f"merge read here (the block-sparse Triton decode's is partial_fmt 'bf16')")
    if sel is None:
        reasons.append(f"kv_select 'block_list' needs the selection as an input named "
                       f"{' / '.join(SEL_NAMES)} (int32 [rows, NB] or [rows, kv_heads, NB])")
        return
    sd = _dims(sel.get("shape", ""))
    if str(sel.get("dtype", "")) not in ("int32", "torch.int32", "i32"):
        reasons.append(f"selection input {sel['name']} is {sel.get('dtype')}; the template reads int32 block ids")
    if len(sd) == 2 and _int(sd[1]) and sd[1] > 0:
        p["SEL_N"], p["SEL_PER_HEAD"] = sd[1], False
    elif len(sd) == 3 and _int(sd[1]) and _int(sd[2]) and sd[2] > 0:
        p["SEL_N"], p["SEL_PER_HEAD"] = sd[2], True
        if sd[1] != p["N_KV_HEADS"]:
            reasons.append(f"selection input {sel['name']} {sel.get('shape')} has {sd[1]} lists per row, the stage "
                           f"{p['N_KV_HEADS']} kv heads")
    else:
        reasons.append(f"selection input {sel['name']} {sel.get('shape')} is not [rows, NB] or "
                       f"[rows, {p['N_KV_HEADS']}, NB] with a constant NB")
        return
    p["SEL_PORT"] = sel["name"]


def _layout(p):
    """The kernel's derived constants (stage_decode_attention.py mirrors these)."""
    group = max(1, int(p["N_Q_HEADS"]) // max(1, int(p.get("N_KV_HEADS") or 1)))
    hg = heads_per_task(group, p.get("QGROUP") or 0)
    nw = max(1, int(p["THREADS"]) // WAVE)
    tile = max(1, int(p["TILE"]))
    capped = int(p["THREADS"]) > FULL_VGPR_THREADS
    posw = max(tile, WAVE // 2 if capped else WAVE)
    return {"HG": hg, "HGP": -(-hg // 4) * 4, "NW": nw, "POSW": posw, "TPW": posw // tile, "RT": nw * (posw // tile),
            "RS": min(nw, 4), "capped": capped}


def lds_bytes(p):
    """LDS of the kernel (stage_decode_attention.LDS_BYTES): the task's queries (fp32, while the row's
    MFMA query operands are built), the current token's scores, the round's tile maxima (double
    buffered); at the end of a row the waves' accumulators and denominators, in min(waves, 4) slots,
    reuse it."""
    k = _layout(p)
    loop = k["HG"] * int(p["QK_DIM"]) * 4 + k["HGP"] * 4 + 2 * k["RT"] * k["HGP"] * 4
    red = k["RS"] * k["HG"] * int(p["V_DIM"]) * 4 + k["RS"] * k["HGP"] * 4
    if int(p.get("SPLIT") or 1) > 1:
        red += k["HGP"] * 4          # the task's frame maximum per head (MX_OFF)
    return max(loop, red)


def estimate_vgpr(p, threads=None):
    """Per-lane VGPRs: the base (addresses, the row / round bookkeeping, the compiler's scheduling slack)
    plus what the round keeps in flight -- the K-row MFMA operands of the wave's 16-position blocks (a
    quarter row per lane per block), the V words of the lane's four positions per block, the query
    operands of the row, the P V accumulators (four rows of every 16 v dims) and the scores. ``threads``:
    estimate for that block size instead of ``p["THREADS"]``."""
    if threads is not None:
        p = dict(p, THREADS=int(threads))
    k = _layout(p)
    esize = 1 if str(p.get("KV_FMT", "")).startswith("fp8") else 2
    nbw = k["POSW"] // 16
    cd = 16 // esize
    nkc = int(p["QK_DIM"]) // (4 * cd)
    eps = 8 if (esize == 1 and p.get("Q_FMT") == p.get("KV_FMT")) else 4
    nmb = int(p["V_DIM"]) // 16
    vwords = nmb if p.get("KV_X") else -(-nmb * esize // 4)
    base = VGPR_BASE_CAPPED if k["capped"] else VGPR_BASE
    return base + nbw * nkc * 4 + nbw * 4 * vwords + nmb * 4 + 2 * nkc * (cd // eps) + nbw * 4


def verify_reasons(p, q_per_req):
    """Why a chain verify step of ``q_per_req`` (Q) token rows per request cannot run on the derived ``p`` ([] =
    it can). The launcher expands the step host-side into T = R x Q independent rows (row i: request i // Q --
    its block-table row / ``req_pool_indices`` entry --, length P_r + i % Q + 1), which is exact only when the step's
    K / V of every token are in the cache before the stage reads them (``kv_write`` "none": the backend or a
    rope_kv stage wrote them; in a layer kernel the rope task publishes q_rot after its cache writes of every row)."""
    if q_per_req is None or q_per_req == 1 and not isinstance(q_per_req, bool):
        return []
    if isinstance(q_per_req, bool) or not isinstance(q_per_req, int) or q_per_req < 1:
        return [f"q_per_req {q_per_req!r}: query tokens per request must be an int >= 1"]
    out = []
    if int(p.get("WIDTH", 1)) % q_per_req:
        out.append(f"q_per_req {q_per_req}: width {p.get('WIDTH')} is not R requests x {q_per_req} tokens "
                   f"(width % q_per_req != 0)")
    if p.get("KV_WRITE") == "fold":
        out.append(f"q_per_req {q_per_req} with kv_write 'fold': verify row (r, j) reads positions P_r .. P_r + j - 1 "
                   f"of its own request from the cache, and in a fold stage those slots are written by other rows' "
                   f"owner tasks of this launch with no ordering (the fold only covers a row's own last position, "
                   f"from the registers); a verify step needs kv_write 'none' (the step's K / V written before the "
                   f"attention: the backend's cache store or a rope_kv stage)")
    return out


def derive(op_spec, op_params, *, gfx="gfx942", width=None, q_per_req=None):
    """``{"ok", "params", "reasons", "estimate"}`` (see the module doc). ``q_per_req`` (Q, a chain verify step of
    ``width`` = R x Q token rows): accepted where the launcher's per-token expansion is exact
    (:func:`verify_reasons`); Q is not a parameter (the decode and verify launches share one filled copy)."""
    d = _derive(op_spec, op_params, gfx=gfx, width=width)
    vr = verify_reasons(d["params"], q_per_req) if d["params"] else []
    if vr:
        d = dict(d, ok=False, reasons=list(d["reasons"]) + vr)
    return d


def _derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    ins = op_spec.get("inputs") or []
    q = _query(op_spec)
    o = (op_spec.get("outputs") or [None])[0]
    if q is None:
        reasons.append("no query input: expected one named q / q_rot / query, or a single 3-D input")
    if o is None:
        reasons.append("the stage has no output")
    if reasons:
        return {"ok": False, "params": {}, "reasons": reasons, "estimate": {}}

    qd, od = _dims(q["shape"]), _dims(o["shape"])
    if len(qd) != 3 or len(od) not in (2, 3):
        return {"ok": False, "params": {}, "estimate": {},
                "reasons": [f"query {q['shape']} / output {o['shape']} are not [rows, heads, dim] -> "
                            "[rows, heads, v_dim] or [rows, heads * v_dim]: this template computes one "
                            "query token per row"]}
    if not all(isinstance(x, int) for x in qd[1:] + od[1:]):
        return {"ok": False, "params": {}, "estimate": {},
                "reasons": [f"head count / head dim of {q['shape']} -> {o['shape']} are not constants"]}

    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])
    p["N_Q_HEADS"], p["QK_DIM"] = qd[1], qd[2]
    p["OUT_FLAT"] = len(od) == 2
    if p["OUT_FLAT"]:
        # [rows, heads * v_dim]: the same bytes as [rows, heads, v_dim], handed off in 16 columns.
        if od[1] % p["N_Q_HEADS"]:
            reasons.append(f"output {o['shape']} has {od[1]} columns, not a multiple of the query's "
                           f"{p['N_Q_HEADS']} heads")
        p["V_DIM"] = od[1] // p["N_Q_HEADS"]
        if p["V_DIM"] % TILE_COLS:
            reasons.append(f"v head dim {p['V_DIM']} of the flattened output {o['shape']} is not a "
                           f"multiple of {TILE_COLS}: a head's columns must be whole hand-off tiles, "
                           f"so that one task publishes them")
    else:
        p["V_DIM"] = od[2]
        if od[1] != p["N_Q_HEADS"]:
            reasons.append(f"output has {od[1]} heads, the query {p['N_Q_HEADS']}")

    missing = [k for k in REQUIRED if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend "
                       f"(read them off the kernels op_spec.native_sources names), and a wrong "
                       f"guess is worth percents of the output, so the template refuses to default them")
        return {"ok": False, "params": p, "reasons": reasons, "estimate": {}}

    p["N_KV_HEADS"] = int(op_params.get("n_kv_heads") or 1)
    if p["N_Q_HEADS"] % p["N_KV_HEADS"]:
        reasons.append(f"{p['N_Q_HEADS']} query heads do not divide into {p['N_KV_HEADS']} kv heads")
    for key, name in (("kv_fmt", "KV_FMT"), ("q_fmt", "Q_FMT"), ("p_fmt", "P_FMT")):
        v = op_params[key] or ""
        if v not in FMTS:
            reasons.append(f"{key} {v!r} is not one of {FMTS}")
        elif v.startswith("fp8") and v != ARCH_FP8.get(gfx):
            reasons.append(f"{key} {v!r} is not {gfx}'s fp8 ({ARCH_FP8.get(gfx)}): the hardware convert "
                           f"this template emits would round through the other format")
        p[name] = v
    if not p.get("KV_FMT"):
        reasons.append("kv_fmt is empty: the cache has to have a format (bf16 or the arch's fp8)")
    p["BLOCK_SIZE"] = int(op_params["block_size"])
    p["BT_STRIDE"] = int(op_params["bt_stride"])
    btr = op_params.get("bt_rows") or ""
    if btr not in BT_ROWS:
        reasons.append(f"bt_rows {btr!r} is not one of {BT_ROWS}")
    p["BT_ROWS"] = btr if btr in BT_ROWS else ""
    (p["KV_PAGE_STRIDE"], p["KV_HEAD_STRIDE"], p["KV_POS_STRIDE"], p["KV_V_OFFSET"],
     p["KV_X"], p["KV_X_STRIDE"], p["KV_V_POS_STRIDE"], p["KV_V_DIM_STRIDE"],
     p["KV_SPLIT"], p["KV_V_PAGE_STRIDE"], p["KV_V_HEAD_STRIDE"]) = _strides(op_params["kv_strides"], reasons)
    p["SCALE"] = float(op_params["scale"])
    p["TILE"] = int(op_params["tile"])
    p["SEGMENTS"] = int(op_params["segments"])
    sm = op_params.get("split_merge") or ""
    if sm not in SPLIT_MERGES:
        reasons.append(f"split_merge {sm!r} is not one of {SPLIT_MERGES}")
    p["SPLIT_MERGE"] = sm if sm in SPLIT_MERGES else ""
    sat = op_params.get("sink_at") or ""
    if sat not in SINK_ATS:
        reasons.append(f"sink_at {sat!r}: the backend adds the sink only to the merged denominator; the template's "
                       f"sink seeds segment 0's running max (another fp8 numerator grid), so this is not modelled")
    p["WINDOW"] = int(op_params["window"] or 0)
    p["SINKS"] = bool(op_params["sinks"])
    _sinks(op_spec, op_params, p, reasons)
    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)

    # --- the current token's KV write ---------------------------------------------------------
    p["KV_WRITE"] = op_params["kv_write"] if op_params["kv_write"] in KV_WRITES else "none"
    if op_params["kv_write"] not in KV_WRITES:
        reasons.append(f"kv_write {op_params['kv_write']!r} is not one of {KV_WRITES}")
    if p["KV_WRITE"] == "fold" and int(op_spec.get("tp") or 1) > 1:
        # U1: the multi-rank bench sums row-parallel partials; a cache write per rank is not modelled there
        reasons.append(f"kv_write 'fold' on a tp {op_spec.get('tp')} stage: a cache write across ranks is not in the "
                       f"template (the attention cut keeps it in a tp 1 stage per rank)")
    p["Q_PORT"], p["OUT_PORT"], p["K_PORT"], p["V_PORT"], p["KV_SCALE"] = q["name"], o["name"], "", "", ""
    k = _named(ins, "k_rot", "k", "key")
    v = _named(ins, "v", "value")
    if p["KV_WRITE"] == "fold":
        if "kv_scale" not in op_params:
            reasons.append("op_params is missing ['kv_scale'], which kv_write = 'fold' requires: whether the "
                           "backend's cache write divides by the KV scale is a backend fact")
        else:
            ks = op_params["kv_scale"] or ""
            if ks not in KV_SCALES:
                reasons.append(f"kv_scale {ks!r} is not one of {KV_SCALES}")
            elif ks and p["KV_FMT"] == "bf16":
                reasons.append("kv_scale is set on a bf16 cache: the backends read here scale only an fp8 cache")
            p["KV_SCALE"] = ks if ks in KV_SCALES else ""
        for x, what, dim in ((k, "key", "QK_DIM"), (v, "value", "V_DIM")):
            if x is None:
                reasons.append(f"kv_write = 'fold' needs the current token's {what} as an input "
                               f"(named {'k_rot / k / key' if what == 'key' else 'v / value'})")
                continue
            xd = _dims(x.get("shape", ""))
            if len(xd) != 3 or not all(isinstance(z, int) for z in xd[1:]):
                reasons.append(f"{what} input {x['name']} {x.get('shape')} is not [rows, kv_heads, dim] "
                               f"with constant heads and dim")
                continue
            if xd[1] != p["N_KV_HEADS"]:
                reasons.append(f"{what} input {x['name']} has {xd[1]} heads, op_params n_kv_heads "
                               f"{p['N_KV_HEADS']}")
            if xd[2] != p[dim]:
                reasons.append(f"{what} input {x['name']} has head dim {xd[2]}, the "
                               f"{'query' if what == 'key' else 'output'} {p[dim]}")
            if str(x.get("dtype", "bf16")) not in ("bf16", "torch.bfloat16", "bfloat16"):
                reasons.append(f"{what} input {x['name']} is {x.get('dtype')}; the template loads bf16 "
                               f"hand-offs")
        p["K_PORT"] = k["name"] if k is not None else ""
        p["V_PORT"] = v["name"] if v is not None else ""
    elif k is not None or v is not None:
        reasons.append(f"inputs {[x['name'] for x in (k, v) if x is not None]} look like the current "
                       f"token's key / value, but kv_write is 'none': this stage would neither write "
                       f"them nor attend them (a stage that writes the cache needs kv_write = 'fold')")
    _gate(op_spec, op_params, p, reasons)
    _select(op_spec, op_params, p, reasons)
    names = [n for n in (p["Q_PORT"], p["K_PORT"], p["V_PORT"], p["G_PORT"], p["SEL_PORT"], p["OUT_PORT"]) if n]
    reserved = _reserved()
    for n in names:
        if not str(n).isidentifier() or n in reserved:
            reasons.append(f"port name {n!r} is not an identifier or collides with a name in the template's "
                           f"code; the device function takes its ports as keyword arguments")
    if len(set(names)) != len(names):
        reasons.append(f"port names {names} are not distinct")
    # An input the template does not read is a computation it would silently drop (a gate under an
    # unknown name, a second query ...): refuse instead.
    used = set(names)
    # (without fold a key / value input is already reported above)
    reported = {id(x) for x in (k, v) if x is not None} if p["KV_WRITE"] != "fold" else set()
    extra = [x.get("name") for x in ins if x.get("name") not in used and id(x) not in reported]
    if extra:
        reasons.append(f"inputs {extra} are not ones this template reads (query q / q_rot / query; with fold "
                       f"k_rot / k / key and v / value; with o_gate the gate {' / '.join(GATE_NAMES + QGATE_NAMES)}; "
                       f"with kv_select 'block_list' the selection {' / '.join(SEL_NAMES)})")

    for name in ("QK_DIM", "V_DIM"):
        if p[name] % WAVE:
            reasons.append(f"{name} {p[name]} is not a multiple of {WAVE}: the wave-cooperative "
                           f"striping gives every lane the same number of dims")
    if p["THREADS"] % WAVE or p["THREADS"] < WAVE:
        reasons.append(f"THREADS {p['THREADS']} is not a positive multiple of {WAVE}")
    if p["BLOCK_SIZE"] <= 0 or p["TILE"] <= 0 or p["SEGMENTS"] <= 0:
        reasons.append(f"block_size {p['BLOCK_SIZE']}, tile {p['TILE']} and segments {p['SEGMENTS']} "
                       f"must all be positive")
    elif p["TILE"] & (p["TILE"] - 1) or p["TILE"] < MIN_TILE:
        reasons.append(f"tile {p['TILE']} is not a power of two >= {MIN_TILE}: the lanes hold a tile's positions "
                       f"(a whole tile per 16-lane MFMA block, tiles aligned to the 64-lane wave), so a tile's max "
                       f"is one aligned cross-lane reduction (a Triton TILE_SIZE is a power of two)")
    if p["WINDOW"] and p["WINDOW"] < p["TILE"]:
        reasons.append(f"window {p['WINDOW']} is shorter than one tile ({p['TILE']}): the tile-origin "
                       f"pruning would keep tiles the window excludes entirely")
    if p["BT_STRIDE"] * p["BLOCK_SIZE"] <= 0:
        reasons.append("bt_stride must be positive")
    if p["KV_SPLIT"]:
        # V in its own allocation: K and V each need a page stride; positions within a page only matter (and
        # need a positive stride) when a page holds more than one (block_size 1: SGLang's token rows)
        if not (p["KV_PAGE_STRIDE"] and p["KV_V_PAGE_STRIDE"]):
            reasons.append("kv_strides page and v_page must be positive (V in its own allocation)")
        elif p["BLOCK_SIZE"] > 1 and not (p["KV_POS_STRIDE"] and p["KV_V_POS_STRIDE"]):
            reasons.append(f"kv_strides pos and v_pos must be positive with block_size {p['BLOCK_SIZE']}")
        elif (p["KV_PAGE_STRIDE"] < p["BLOCK_SIZE"] * p["KV_POS_STRIDE"]
              or p["KV_V_PAGE_STRIDE"] < p["BLOCK_SIZE"] * p["KV_V_POS_STRIDE"]):
            reasons.append(f"kv_strides page {p['KV_PAGE_STRIDE']} / v_page {p['KV_V_PAGE_STRIDE']} are shorter than "
                           f"block_size {p['BLOCK_SIZE']} positions of stride {p['KV_POS_STRIDE']} / "
                           f"{p['KV_V_POS_STRIDE']}")
        if p["KV_V_OFFSET"]:
            reasons.append(f"kv_strides v_offset {p['KV_V_OFFSET']} with V in its own allocation: V is addressed "
                           f"from its own base pointer (v_offset 0)")
        if p["N_KV_HEADS"] > 1 and (p["KV_HEAD_STRIDE"] < p["QK_DIM"] or p["KV_V_HEAD_STRIDE"] < p["V_DIM"]):
            reasons.append(f"kv_strides head {p['KV_HEAD_STRIDE']} / v_head {p['KV_V_HEAD_STRIDE']} overlap the "
                           f"{p['QK_DIM']} / {p['V_DIM']} dims of the previous kv head")
    elif p["KV_PAGE_STRIDE"] and p["KV_POS_STRIDE"]:
        if not p["KV_X"] and p["KV_V_OFFSET"] < p["QK_DIM"]:
            reasons.append(f"kv_strides put V at element {p['KV_V_OFFSET']}, inside K's "
                           f"{p['QK_DIM']} dims of the same position")
        if p["KV_PAGE_STRIDE"] < p["BLOCK_SIZE"] * p["KV_POS_STRIDE"]:
            reasons.append(f"kv_strides page {p['KV_PAGE_STRIDE']} is shorter than block_size "
                           f"{p['BLOCK_SIZE']} positions of stride {p['KV_POS_STRIDE']}")
    else:
        reasons.append("kv_strides page and pos must be positive")
    if p["BT_ROWS"] == "req_pool" and p["BLOCK_SIZE"] != 1:
        reasons.append(f"bt_rows 'req_pool' with block_size {p['BLOCK_SIZE']}: req_to_token holds one cache row per "
                       f"token (SGLang page_size 1); a paged req_to_token is not read here")
    if p["KV_X"]:
        xx = p["KV_X"]
        if xx & (xx - 1) or WAVE % xx or p["QK_DIM"] % xx:
            reasons.append(f"kv_strides x {xx} is not a power of two dividing {WAVE} and the head dim "
                           f"{p['QK_DIM']}: a lane's striped K dims would straddle x-groups unevenly")
        if not (p["KV_X_STRIDE"] and p["KV_V_POS_STRIDE"] and p["KV_V_DIM_STRIDE"] and p["KV_V_OFFSET"]):
            reasons.append("an x-packed kv_strides needs positive x_stride, v_pos, v_dim and v_offset")

    split_why = _split(op_spec, p, sk, reasons)
    qpl, vpl = p.get("QK_DIM", 0) // WAVE, p.get("V_DIM", 0) // WAVE
    fold = p["KV_WRITE"] == "fold"
    scr = scratch_elems(p) if p.get("N_Q_HEADS") else 0
    est = {"vgpr": estimate_vgpr(p), "lds_bytes": lds_bytes(p),
           "scratch_bytes": 4 * scr, "dims_per_lane": qpl + vpl, "threads": p["THREADS"],
           # One task per (kv head, HG of its query heads, SPLIT-th of its segments), over all rows: it waits
           # for its heads' tiles of the [rows, heads, dim] ports; the owner of a (kv head, chunk) -- its last
           # split -- publishes its heads' output tiles (a flattened output's head is V_DIM / 16 whole tiles of
           # the same task), so every tile still has exactly one owner.
           "tasks": n_tasks(p) if p.get("N_Q_HEADS") else 0,
           "heads_per_task": heads_per_task(p.get("N_Q_HEADS", 1) // max(1, p.get("N_KV_HEADS", 1)),
                                            p.get("QGROUP") or 0),
           "split": p["SPLIT"], "split_why": split_why}
    if scr:
        est["scratch"] = [{"name": "split", "dtype": "u32", "elems": scr}]
    if not reasons:
        # the kernel's round depends on the block size (above 256 threads it holds half the positions per
        # wave): the estimate at the skeleton block sizes a layer draft may pick, for a draft that derives
        # at the default and places the stage at another
        est["vgpr_by_threads"] = {str(t): estimate_vgpr(p, threads=t) for t in (256, 512)}
    if fold:
        # The cache write of kv head g is done by one owner task (the first of its GROUP query heads).
        est["kv_writers"] = p["N_KV_HEADS"]
    if qpl + vpl > MAX_DIMS_PER_LANE:
        reasons.append(f"{qpl} + {vpl} dims per lane is over {MAX_DIMS_PER_LANE}: head dims this large "
                       f"need an LDS-staged variant, which this template does not have")
    budget = (sk.get("budget") or {}).get("vgpr")
    if budget and est["vgpr"] > int(budget):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def _split(op_spec, p, sk, reasons):
    """Set ``QGROUP`` and ``SPLIT`` (how the stage runs, version 6) from ``op_spec["perf"]`` or the defaults;
    returns why SPLIT is what it is."""
    perf = op_spec.get("perf") or {}
    nkv = max(1, int(p.get("N_KV_HEADS") or 1))
    group = max(1, int(p.get("N_Q_HEADS") or 1) // nkv)
    p["QGROUP"], p["SPLIT"] = 0, 1
    qg = perf.get("heads_per_task")
    if qg is not None:
        if not isinstance(qg, int) or isinstance(qg, bool) or not 1 <= qg <= HMAX or group % qg:
            reasons.append(f"perf heads_per_task {qg!r} is not a divisor of the group {group} in 1 .. {HMAX}")
        else:
            p["QGROUP"] = qg
    sp = perf.get("split")
    segs = max(1, int(p.get("SEGMENTS") or 1))
    if sp is None:
        split, why = default_split(p)
    elif not isinstance(sp, int) or isinstance(sp, bool) or sp < 1 or segs % sp:
        reasons.append(f"perf split {sp!r} does not divide the backend's {segs} segments: a task must hold whole "
                       f"segments, or its running maxima (and so the numerator's grid) would not be the backend's")
        return "refused"
    else:
        split, why = sp, "perf split"
    if split > 1 and sk:
        # a stage in a skeleton: its slot must allocate the split's scratch (docs/skeleton.md §3.1a)
        p["SPLIT"] = split
        need = scratch_elems(p)
        have = (((sk.get("scratch") or {}).get("split") or {}).get("elems") or {}).get(str(p["WIDTH"]))
        if not isinstance(have, int) or have < need or ((sk.get("scratch") or {}).get("split") or {}).get("dtype") != "u32":
            if sp is not None:
                reasons.append(f"perf split {sp} needs {need} u32 of stage scratch `split`, the skeleton slot "
                               f"allocates {have}: redraft the skeleton from the stage task")
                return "refused"
            split, why = 1, f"the skeleton slot allocates no stage scratch for a split ({need} u32): v5, one task"
    p["SPLIT"] = split
    if qg is None:
        p["QGROUP"] = default_qgroup(p)
        if split > 1 and sk:
            # the narrower groups change the scratch size: the slot must still hold it
            need = scratch_elems(p)
            have = (((sk.get("scratch") or {}).get("split") or {}).get("elems") or {}).get(str(p["WIDTH"]))
            if not isinstance(have, int) or have < need:
                p["QGROUP"] = 0
        if p["QGROUP"]:
            why += f"; {p['QGROUP']} query heads per task -> {n_tasks(p)} tasks"
    if p.get("PARTIAL_FMT") and segs > 1 and p["SPLIT"] != segs:
        # version 8: a segment's partial is normalised and rounded on its own, which only a task holding exactly
        # one segment can do (its record is that partial); several segments in one task share one frame
        reasons.append(f"partial_fmt {p['PARTIAL_FMT']!r} needs one task per backend segment (SPLIT = segments "
                       f"{segs}), got SPLIT {p['SPLIT']} ({why}): give the skeleton slot the split's stage scratch "
                       f"(perf split {segs})")
        return "refused"
    return why


def skeleton_ports(params):
    """The hand-off ports as a layer skeleton tiles them: a ``[rows, heads, dim]`` port moves one
    head (all rows) at a time, and one task owns the query heads of one kv head (``heads_per_task``
    of them), so it publishes each of their tiles once. A flattened ``[rows, heads * v_dim]`` output
    moves 16 columns at a time; the task of head ``h`` owns (and publishes once) tiles
    ``h * V_DIM / 16 .. (h + 1) * V_DIM / 16 - 1``. With ``kv_write = "fold"``
    the current token's key and value are ``[rows, kv_heads, dim]`` inputs, waited per kv head. With
    ``o_gate = "sigmoid"`` the gate port is waited like the output is published: one head tile of a
    ``[rows, heads, v_dim]`` (or ``q_gate``) port, or the head's ``V_DIM / 16`` columns tiles of a
    flattened one."""
    unit, n = {"dim": 1, "size": 1}, int(params["N_Q_HEADS"])
    ins = {params.get("Q_PORT") or "q": {"unit": unit, "tiles": n, "kind": "handoff"}}
    if params.get("KV_WRITE") == "fold":
        nk = int(params["N_KV_HEADS"])
        ins[params["K_PORT"]] = {"unit": unit, "tiles": nk, "kind": "handoff"}
        ins[params["V_PORT"]] = {"unit": unit, "tiles": nk, "kind": "handoff"}
    if params.get("O_GATE"):
        # a flattened gate moves 16 columns at a time, task h waits for its V_DIM / 16; a 3-D gate
        # (or q_gate) port moves one head
        if params.get("G_FLAT"):
            ins[params["G_PORT"]] = {"unit": {"dim": 1, "size": TILE_COLS},
                                     "tiles": n * int(params["V_DIM"]) // TILE_COLS, "kind": "handoff"}
        else:
            ins[params["G_PORT"]] = {"unit": unit, "tiles": n, "kind": "handoff"}
    if params.get("KV_SELECT") == "block_list":
        # version 8: a per-kv-head selection [rows, kv_heads, NB] moves one kv head's lists (all rows), waited by
        # that kv head's tasks; a shared [rows, NB] one moves whole, waited by every task
        if params.get("SEL_PER_HEAD"):
            ins[params["SEL_PORT"]] = {"unit": unit, "tiles": int(params["N_KV_HEADS"]), "kind": "handoff"}
        else:
            ins[params["SEL_PORT"]] = {"unit": {"dim": 1, "size": int(params["SEL_N"])}, "tiles": 1,
                                       "kind": "handoff"}
    if params.get("OUT_FLAT"):
        out = {"unit": {"dim": 1, "size": TILE_COLS}, "tiles": n * int(params["V_DIM"]) // TILE_COLS,
               "kind": "handoff"}
    else:
        out = {"unit": unit, "tiles": n, "kind": "handoff"}
    # version 6: one task per (kv head, heads_per_task query heads, SPLIT-th of the segments); every task
    # waits for its heads' q / gate tiles, the owner (the last split) publishes the heads' output tiles --
    # the tile units above are unchanged
    return {"inputs": ins, "outputs": {params.get("OUT_PORT") or "out": out}, "tasks": n_tasks(params)}


ORDER = ("WIDTH", "N_Q_HEADS", "N_KV_HEADS", "QK_DIM", "V_DIM", "KV_FMT", "BLOCK_SIZE", "BT_STRIDE", "BT_ROWS",
         "KV_PAGE_STRIDE", "KV_HEAD_STRIDE", "KV_POS_STRIDE", "KV_V_OFFSET",
         "KV_X", "KV_X_STRIDE", "KV_V_POS_STRIDE", "KV_V_DIM_STRIDE",
         "KV_SPLIT", "KV_V_PAGE_STRIDE", "KV_V_HEAD_STRIDE",
         "SCALE", "TILE", "SEGMENTS", "SPLIT_MERGE", "PARTIAL_FMT", "WINDOW", "Q_FMT", "P_FMT", "SINKS", "SINK_FMT",
         "SINK_PATH", "KV_WRITE", "KV_SCALE",
         "KV_SELECT", "SEL_PORT", "SEL_BLOCK", "SEL_N", "SEL_PER_HEAD",
         "Q_PORT", "K_PORT", "V_PORT", "OUT_PORT", "OUT_FLAT",
         "O_GATE", "O_GATE_FMT", "O_NORM", "O_NORM_EPS", "G_PORT", "G_ROW", "G_HEAD", "G_OFF", "G_FLAT",
         "SPLIT", "QGROUP", "THREADS")
NOTES = {
    "WIDTH": "decode rows per call; one build per width",
    "N_Q_HEADS": "query heads on this rank",
    "N_KV_HEADS": "kv heads on this rank; GROUP = N_Q_HEADS // N_KV_HEADS",
    "QK_DIM": "q / k head dim, a multiple of 64",
    "V_DIM": "v head dim, a multiple of 64",
    "KV_FMT": "KV cache element format",
    "BLOCK_SIZE": "KV positions per page",
    "BT_STRIDE": "block_table row stride in int32 elements",
    "BT_ROWS": '"req_pool": table row = req_pool_indices[r] (int64, i64 offsets), one cache row per entry; "" = row r',
    "KV_PAGE_STRIDE": "cache elements between consecutive pages",
    "KV_HEAD_STRIDE": "cache elements between kv heads of one position",
    "KV_POS_STRIDE": "cache elements between positions of one page (K)",
    "KV_V_OFFSET": "cache elements from K[page, head, pos, 0] to V[page, head, pos, 0]",
    "KV_X": "K dims packed in groups of KV_X (x-packed K); 0 = contiguous K and V head dims",
    "KV_X_STRIDE": "with KV_X: cache elements between consecutive x-groups of K dims",
    "KV_V_POS_STRIDE": "with KV_X or KV_SPLIT: cache elements between V positions",
    "KV_V_DIM_STRIDE": "with KV_X: cache elements between V dims",
    "KV_SPLIT": "V in its own allocation (v_cache base pointer); KV_V_OFFSET 0",
    "KV_V_PAGE_STRIDE": "with KV_SPLIT: v_cache elements between consecutive pages",
    "KV_V_HEAD_STRIDE": "with KV_SPLIT: v_cache elements between kv heads of one position",
    "SCALE": "softmax scale, q_descale (and k_descale) folded in",
    "TILE": "the backend's KV tile length (its TILE_SIZE)",
    "SEGMENTS": "the backend's split-K segment count (1 = no split)",
    "SPLIT_MERGE": '"lse": the backend merges normalised splits by log-sum-exp ("" = (m, l, acc)); same sum up to fp32',
    "WINDOW": "sliding window; 0 = full context",
    "Q_FMT": 'round the query to this format on load; "" = keep fp32',
    "P_FMT": 'round the softmax numerator to this format; "" = keep fp32',
    "SINKS": "per-head sink logit seeds segment 0's running max",
    "SINK_FMT": 'with SINKS: element format of the sink tensor ("fp32" | "bf16"), widened to fp32 on load',
    "SINK_PATH": "with SINKS: the sink tensor's attribute path on the layer (op_spec.weights); \"\" = mk_stage's attribute lookup",
    "KV_WRITE": '"fold": write the current token into the cache, attend it from registers',
    "KV_SCALE": '"div": the fold write stores x / scale (fp8 cache); "" = x',
    "PARTIAL_FMT": 'a segment\'s normalised partial output is stored in this format, merged by its lse; "" = (m, l, acc)',
    "KV_SELECT": '"block_list": attend the logical blocks the selection port lists; "contiguous" = 0 .. L - 1',
    "SEL_PORT": "with block_list: the selection input port name (int32 block ids, canonical order, -1 padding)",
    "SEL_BLOCK": "with block_list: positions per selected block (== TILE, a multiple of BLOCK_SIZE)",
    "SEL_N": "with block_list: selection entries per list (NB)",
    "SEL_PER_HEAD": "with block_list: one list per kv head ([rows, kv_heads, NB]); False = one per row ([rows, NB])",
    "Q_PORT": "query input port name",
    "K_PORT": "with fold: the current token's key input port name",
    "V_PORT": "with fold: the current token's value input port name",
    "OUT_PORT": "output port name",
    "OUT_FLAT": "the output is [rows, heads * v_dim], handed off in 16-column tiles",
    "O_GATE": '"sigmoid": out = bf16(attn) [* rms] * sigmoid(gate); "" = no gate',
    "O_GATE_FMT": 'round sigmoid(gate) to this format before the product; "" = fp32',
    "O_NORM": '"rms": weightless per-head RMS norm of the attention output before the gate',
    "O_NORM_EPS": "with O_NORM: the norm's epsilon",
    "G_PORT": "with O_GATE: the gate input port name",
    "G_ROW": "with O_GATE: gate port elements per row",
    "G_HEAD": "with O_GATE: gate port elements between heads",
    "G_OFF": "with O_GATE: first gate element of a head (q_gate: after the q dims)",
    "G_FLAT": "with O_GATE: the gate port is [rows, heads * v_dim], waited in 16-column tiles",
    "SPLIT": "tasks one kv head's SEGMENTS are dealt to (divides SEGMENTS); 1 = all in one task",
    "QGROUP": "query heads per task (a divisor of GROUP, <= 16); 0 = the largest such divisor",
    "THREADS": "threads per block, from the skeleton",
}


def render(params):
    """The parameter block of ``stage_decode_attention.py`` for ``params``."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER:
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_decode_attention.py``'s source with the parameter block replaced, the ``port_*``
    arguments and io port literals renamed to the stage's port names (the fused kernel passes ports
    by name, and the gate wants every io call to name a real port), and -- with ``device_fn`` --
    the device function renamed to the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if params.get("KV_WRITE") != "fold":
        out = KV_WAIT_RE.sub("", out)
    if not params.get("O_GATE"):
        out = GATE_WAIT_RE.sub("", out)
    if params.get("KV_SELECT") == "block_list":
        out = SEL_WAIT_RE.sub(lambda m_: SEL_WAIT_LINE_RE.sub(r"\1\2", m_.group(0)), out)
    else:
        out = SEL_WAIT_RE.sub("", out)
    block = render(params)
    head, _, tail = out.partition(block)
    for arg, key in PORT_ARGS.items():
        if params.get(key):
            head = re.sub(rf"\b{arg}\b", params[key], head)
            tail = re.sub(rf"\b{arg}\b", params[key], tail)
    out = head + block + tail
    if device_fn and device_fn != "stage_decode_attention":
        out = re.sub(r"\bstage_decode_attention\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "stage_decode_attention.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "tile": (16, 32, 64, 128),                 # powers of two >= MIN_TILE (derive refuses any other)
    "segments": (1, 2, 4, 8, 16, 32, 64),
    "q_fmt": FMTS,
    "p_fmt": FMTS,
    "kv_scale": KV_SCALES,
    "split_merge": SPLIT_MERGES,
    "partial_fmt": PARTIAL_FMTS,
    "sink_fmt": SINK_FMTS,
    "o_gate_fmt": O_GATE_FMTS,
}
