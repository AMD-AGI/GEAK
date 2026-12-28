"""op template ``decode_attention`` -- paged-KV single-token attention as a fused-stage device function.

Copy this file into ``kernel_src/stage_<id>.py``, rename the device function to ``stage_<id>``, and
fill the parameter block below (``params.py`` renders it from the stage's ``op_spec.json`` and
renames the ``port_*`` arguments to the stage's port names). Nothing outside that block is meant to
be edited for a new shape.

What it computes, per decode row ``r`` and query head ``h`` (kv head ``g = h // GROUP``)::

    logits[p] = SCALE * (Q_FMT(q[r, h]) . K[r, p, g])        p = 0 .. seq_len[r] - 1
                masked to -inf for p < seq_len[r] - WINDOW    (WINDOW > 0)
    out[r, h]  = sum_p P[p] * V[r, p, g] / sum_p P[p]

The softmax is the **online (flash) softmax a split-K decode kernel runs**, not the exact one,
because the deployed backend's rounding is visible in the output and the exact version -- although
more accurate -- misses the stage tolerance:

- the query is rounded to ``Q_FMT`` on load (an fp8 attention backend hands the kernel an fp8 query
  with ``q_descale`` folded into the scale);
- the window is walked in tiles of ``TILE`` positions, the running max is taken over the whole tile,
  and the numerator rounds each probability to ``P_FMT`` while the denominator keeps the unrounded
  fp32 one (``acc += dot(P.to(V.dtype), V)`` against an fp8 V);
- the window is split into at most ``SEGMENTS`` segments of ``ceil(seq_len / (SEGMENTS * TILE))``
  tiles and **each segment normalises by its own running max**, which puts its probabilities on a
  different ``P_FMT`` grid than one window-wide max would. Below one segment the two agree; above it
  they disagree on most of the output by ~1 ulp of ``P_FMT``.

Set ``Q_FMT`` / ``P_FMT`` to ``""`` for a backend that keeps the query and the probabilities in
fp32; then ``TILE`` and ``SEGMENTS`` only affect speed, not the result. Read them off the backend's
own kernel (``op_spec.native_sources``), never guess: they are invisible in the op signature.

``KV_WRITE = "fold"``: the stage also receives the current token's key and value (``port_k`` /
``port_v``, ``[rows, kv_heads, dim]``) and the int64 ``slot_mapping``. Position ``seq_len - 1`` is
the current token. Its K / V are written into the cache at ``slot_mapping[r]`` (page
``slot // BLOCK_SIZE``, position ``slot % BLOCK_SIZE``; a negative slot is a padding row and
writes nothing) by **the task of its kv head** (the first one when a kv head's query heads span more
than one task), as ``KV_FMT(x [/ scale])`` -- ``KV_SCALE = "div"`` divides by the fp32 ``k_scale`` /
``v_scale`` first, like ``rope_kv``. The attention reads positions ``0 .. seq_len - 2`` from the cache
and takes the last one **from the registers**, rounded exactly the way the cache stores it
(quantise, then dequantise: the very bits the write stores), so the attended K / V are bit-identical
to write-then-read while no task waits for the write (no cross-CTA ordering on the cache inside the
stage). A row with ``seq_len == 0`` (CUDA-graph padding) outputs zeros.

``O_GATE = "sigmoid"``: the stage also holds the model's output gate after the attention call. The
attention output is rounded to bf16 first (the attention op's output dtype, which the model code
reads), optionally normalised per head (``O_NORM = "rms"``: ``A * 1 / sqrt(sum(A^2) / V_DIM +
O_NORM_EPS)`` in fp32, the wave-reduced sum of squares, no weight), then multiplied by
``sigmoid(gate)`` in fp32 -- rounded to ``O_GATE_FMT`` first when the model code runs eagerly
(torch rounds ``sigmoid(gate)`` to the gate's bf16) -- and the product is rounded once at the store.
The gate is the ``port_g`` input, element ``(r, h, j)`` at ``r * G_ROW + h * G_HEAD + G_OFF + j``
(a separate gate port, or the gate half of each head of a ``q_gate`` port).

``SINKS``: segment 0 of each head starts at the head's sink logit (running max = sink, sum = 1, the
sink's own term). The sink tensor is the model's parameter as the backend passes it to its kernel, one
element per query head in ``SINK_FMT`` (``"fp32"``, or ``"bf16"`` -- a sink parameter created in the
model's default dtype), widened to fp32 on load exactly as the backend's ``tl.load(...).to(fp32)``
does; the host converts nothing.

Cache addressing is by strides, not a backend name: ``K[page, g, pos, j]`` is at element
``page * KV_PAGE_STRIDE + g * KV_HEAD_STRIDE + pos * KV_POS_STRIDE + j`` and V at ``KV_V_OFFSET``
past it with the same position stride; with ``KV_X`` (an x-packed K, vLLM's paged-attention layout)
K dim ``j`` sits at ``(j // KV_X) * KV_X_STRIDE + j % KV_X``, and V at
``KV_V_OFFSET + pos * KV_V_POS_STRIDE + j * KV_V_DIM_STRIDE`` past the page / head base. Loads are as
wide as the strides allow (up to 16 bytes; mk_stage checks the cache base is 16-byte aligned).

SGLang's token-addressed KV (version 7). ``KV_SPLIT``: V is in its own allocation (``v_cache``), ``V[page, g,
pos, j]`` at element ``page * KV_V_PAGE_STRIDE + g * KV_V_HEAD_STRIDE + pos * KV_V_POS_STRIDE + j`` of it
(``KV_V_OFFSET`` 0) -- the attention's loads and the fold write go through that base. ``BT_ROWS = "req_pool"``:
the block table is SGLang's ``req_to_token`` (one cache row per token, ``BLOCK_SIZE`` 1), and decode row ``r``
reads its row ``req_pool_indices[r]`` (the int64 ``bt_rows`` argument, loaded once per row next to
``seq_lens``); the entry's byte offset ``(req_pool_indices[r] * BT_STRIDE + position) * 4`` is formed in 64
bits (SGLang's ``4097 x 140004`` table is past 2^31 bytes). ``SPLIT_MERGE = "lse"`` (SGLang merges its
normalised splits by log-sum-exp) changes nothing here: with the same partition it is the same sum as the
``(m, l, acc)`` merge below up to fp32 rounding. With every one of them off the kernel is the version-6 one.

Block-sparse selection (version 8). ``KV_SELECT = "block_list"``: the stage attends only the logical blocks of
``SEL_BLOCK`` positions that the int32 selection port ``port_s`` lists for the row -- ``[rows, SEL_N]`` shared by
the kv heads, or ``[rows, kv_heads, SEL_N]`` per kv head (``SEL_PER_HEAD``), canonical order, -1 padding. Selected
entry ``j`` plays tile ``j`` (``TILE == SEL_BLOCK >= 64``, so a wave's round is exactly one entry): its position
``o`` is the row's position ``e * SEL_BLOCK + o`` through the block table, attended when ``j < min(SEL_N,
cdiv(L, SEL_BLOCK))``, ``0 <= e < cdiv(L, SEL_BLOCK)`` and the position is ``< L`` (the current block is partial);
every other entry is a neutral update and addresses block 0. The backend's segments are ``cdiv(SEL_N, SEGMENTS)``
consecutive entries (vLLM's block-sparse GQA Triton decode: one program per chunk of the top-k list). The fold's current token is
attended from the registers by whichever task holds the row's local block; the first split's task writes it.
``PARTIAL_FMT = "bf16"``: each segment (one task, ``SPLIT == SEGMENTS``) normalises its part, rounds it to bf16 and
the owner merges the parts by their log-sum-exp (``exp(lse_i - max) / sum``), as vLLM's
``_merge_topk_attn_out_kernel`` does with the bf16 ``o_partial``. With ``KV_SELECT = "contiguous"`` the kernel is
the version-7 one.

Parallelism and lane layout (version 5). One task is **one kv head's ``HG`` query heads** over all
``WIDTH`` rows (``HG = GROUP`` up to 16; a larger group is cut into ``GROUP / HG`` tasks), so the kv
head's K / V are read once for all of them. All ``NW = THREADS / 64`` waves work on the task:

- the window's tiles are dealt out in **rounds** of ``RT = NW * TPW`` tiles: wave ``w`` takes the
  ``POSW = max(TILE, 64)`` consecutive positions of tiles ``w * TPW ..`` of the round (``TPW = POSW /
  TILE``), as ``POSW / 16`` blocks of 16 positions. Above 256 threads per block a wave has at most 256
  VGPRs, so it takes ``max(TILE, 32)`` positions and loads V only once the K operands are consumed
  (``V_EARLY``); at 256 threads or fewer the round's K and V loads go out together;
- the scores of a block are one chain of MFMAs ``S^T = K . Q^T`` (16 positions x the 16 query-head
  columns, padded): lane ``l`` loads, for position ``l % 16`` of the block, the ``l / 16``-th quarter of
  its K row in 16-byte loads (K is read once per tile), and holds the query operand of head ``l % 16``
  for the whole row. The fp8 MFMA (16x16x32) runs when the query is rounded to the cache's fp8
  (``Q_FMT = KV_FMT``), else the bf16 one (16x16x16) on the exactly widened elements (every query is a
  bf16 or fp8 value, every cache element an fp8 or bf16 one): the products are exact, only the fp32
  summation order of the dot changes. The result leaves lane ``l`` with head ``l % 16``'s scores of
  positions ``4 (l / 16) .. + 3`` of every block -- kept in registers for the second pass;
- the block-table entry of a page is read once per wave chunk (by the chunk's first position on the
  page, ``ds_bpermute`` to the others), one round ahead: the first round's entries right after
  ``seq_lens`` (before the row's query / fold work and its barrier), the next round's while this one
  computes;
- a tile's per-head max is one in-lane max and two cross-lane steps; the round's tile maxima go through
  LDS (one CTA barrier per round), and every tile is normalised by **the running max of its own segment
  through that tile** -- the segment's previous rounds (carried), the sink for segment 0, this round's
  earlier tiles of the same segment -- exactly the sequential kernel's ``m``, so every probability is on
  the backend's ``P_FMT`` grid. The waves accumulate in the frame of the running max over everything
  seen so far (the same in every wave), which only reorders the fp32 rescaling of the segment combine;
- ``P V`` is a second MFMA chain ``O^T = V^T . P^T`` per tile: the probabilities are already in the
  operand layout (the scores' lanes), lane ``l`` loads the ``V_DIM / 16`` contiguous v dims
  ``(l % 16) * V_DIM / 16 ..`` of its four positions per block; fp8 MFMA when ``P_FMT = KV_FMT`` is fp8
  and a tile spans two blocks, else bf16 -- with ``P_FMT = ""`` the fp32 probability is split exactly
  into three bf16 parts (three MFMAs). The tile's result times ``exp(m_tile - M)`` joins the lane's
  accumulators; the denominator adds the unrounded fp32 ``p * exp(m_tile - M)``;
- at the end of a row the waves' accumulators and denominators are summed through LDS in a fixed order
  (``RS = min(NW, 4)`` slots: wave ``w`` adds into slot ``w % RS`` in phase ``w / RS``, then the slots
  in order), and wave ``w`` finishes heads ``w, w + NW, ..`` (normalise, gate, store; lane ``L`` owns v
  dims ``L * V_DIM / 64 ..``).

Only the fp32 summation order of the dot products, the denominators and the accumulators (and the
rescaling between segment frames) differs from the backend's sequential tile walk; the probabilities,
their ``P_FMT`` grid and every rounding the backend makes are the same. The task publishes its heads'
output tiles (one head of a ``[rows, heads, V_DIM]`` port, or the ``V_DIM / 16`` 16-column tiles of a
head of a flattened ``[rows, heads * V_DIM]`` one) once each, after all rows. Task ``t`` is owned by
``bid == t mod n_blocks`` through a grid-stride loop, so the stage is correct for any ``n_blocks >= 1``.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, math, scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int64, Stream

from mk_runtime import device as d
from mk_runtime import scratch as S
from mk_runtime.stage_io import StandaloneIO

# --- parameters (params.py renders this block from op_spec.json) -------------
# Placeholder values: the build always renders this block, so nothing below is a default.
WIDTH = 1                       # decode rows per call; one build per width
N_Q_HEADS = 8                   # query heads on this rank
N_KV_HEADS = 2                  # kv heads on this rank; GROUP = N_Q_HEADS // N_KV_HEADS
QK_DIM = 128                    # q / k head dim, a multiple of 64
V_DIM = 128                     # v head dim, a multiple of 64
KV_FMT = "bf16"                 # KV cache element format
BLOCK_SIZE = 16                 # KV positions per page
BT_STRIDE = 1                   # block_table row stride in int32 elements
BT_ROWS = ""                    # "req_pool": table row = req_pool_indices[r] (int64, i64 offsets), one cache row per entry; "" = row r
KV_PAGE_STRIDE = 8192           # cache elements between consecutive pages
KV_HEAD_STRIDE = 128            # cache elements between kv heads of one position
KV_POS_STRIDE = 256             # cache elements between positions of one page (K)
KV_V_OFFSET = 4096              # cache elements from K[page, head, pos, 0] to V[page, head, pos, 0]
KV_X = 0                        # K dims packed in groups of KV_X (x-packed K); 0 = contiguous K and V head dims
KV_X_STRIDE = 0                 # with KV_X: cache elements between consecutive x-groups of K dims
KV_V_POS_STRIDE = 0             # with KV_X or KV_SPLIT: cache elements between V positions
KV_V_DIM_STRIDE = 0             # with KV_X: cache elements between V dims
KV_SPLIT = False                # V in its own allocation (v_cache base pointer); KV_V_OFFSET 0
KV_V_PAGE_STRIDE = 0            # with KV_SPLIT: v_cache elements between consecutive pages
KV_V_HEAD_STRIDE = 0            # with KV_SPLIT: v_cache elements between kv heads of one position
SCALE = 0.08838834764831845     # softmax scale, q_descale (and k_descale) folded in
TILE = 16                       # the backend's KV tile length (its TILE_SIZE)
SEGMENTS = 1                    # the backend's split-K segment count (1 = no split)
SPLIT_MERGE = ""                # "lse": the backend merges normalised splits by log-sum-exp ("" = (m, l, acc)); same sum up to fp32
PARTIAL_FMT = ""                # a segment's normalised partial output is stored in this format, merged by its lse; "" = (m, l, acc)
WINDOW = 0                      # sliding window; 0 = full context
Q_FMT = ""                      # round the query to this format on load; "" = keep fp32
P_FMT = ""                      # round the softmax numerator to this format; "" = keep fp32
SINKS = False                   # per-head sink logit seeds segment 0's running max
SINK_FMT = ""                   # with SINKS: element format of the sink tensor ("fp32" | "bf16"), widened to fp32 on load
SINK_PATH = ""                  # with SINKS: the sink tensor's attribute path on the layer (op_spec.weights); "" = mk_stage's attribute lookup
KV_WRITE = "none"               # "fold": write the current token into the cache, attend it from registers
KV_SCALE = ""                   # "div": the fold write stores x / scale (fp8 cache); "" = x
KV_SELECT = "contiguous"        # "block_list": attend the logical blocks the selection port lists; "contiguous" = 0 .. L - 1
SEL_PORT = ""                   # with block_list: the selection input port name (int32 block ids, canonical order, -1 padding)
SEL_BLOCK = 0                   # with block_list: positions per selected block (== TILE, a multiple of BLOCK_SIZE)
SEL_N = 0                       # with block_list: selection entries per list (NB)
SEL_PER_HEAD = False            # with block_list: one list per kv head ([rows, kv_heads, NB]); False = one per row ([rows, NB])
Q_PORT = "port_q"               # query input port name
K_PORT = ""                     # with fold: the current token's key input port name
V_PORT = ""                     # with fold: the current token's value input port name
OUT_PORT = "port_out"           # output port name
OUT_FLAT = False                # the output is [rows, heads * v_dim], handed off in 16-column tiles
O_GATE = ""                     # "sigmoid": out = bf16(attn) [* rms] * sigmoid(gate); "" = no gate
O_GATE_FMT = ""                 # round sigmoid(gate) to this format before the product; "" = fp32
O_NORM = ""                     # "rms": weightless per-head RMS norm of the attention output before the gate
O_NORM_EPS = 0.0                # with O_NORM: the norm's epsilon
G_PORT = ""                     # with O_GATE: the gate input port name
G_ROW = 0                       # with O_GATE: gate port elements per row
G_HEAD = 0                      # with O_GATE: gate port elements between heads
G_OFF = 0                       # with O_GATE: first gate element of a head (q_gate: after the q dims)
G_FLAT = False                  # with O_GATE: the gate port is [rows, heads * v_dim], waited in 16-column tiles
SPLIT = 1                       # tasks one kv head's SEGMENTS are dealt to (divides SEGMENTS); 1 = all in one task
QGROUP = 0                      # query heads per task (a divisor of GROUP, <= 16); 0 = the largest such divisor
THREADS = 256                   # threads per block, from the skeleton
# --- end of parameters -------------------------------------------------------

WAVE = 64
MB = 16                         # MFMA block: 16 positions x 16 query-head columns (16 v dims for P V)
GROUP = N_Q_HEADS // N_KV_HEADS
HMAX = 16                       # query heads one task holds (the MFMA's 16 columns); params.HMAX mirrors it
HG = QGROUP or max(c for c in range(1, min(GROUP, HMAX) + 1) if GROUP % c == 0)   # query heads per task
CHUNKS = GROUP // HG            # query-head chunks per kv head (1 up to HMAX query heads per kv head)
SPT = SEGMENTS // SPLIT         # the backend's segments per task
SPLITTING = SPLIT > 1           # a kv head's segments over SPLIT tasks, merged by the last one (the owner)
TASKS = N_KV_HEADS * CHUNKS * SPLIT   # one task per (kv head, chunk of HG query heads, SPT segments), over all rows
# Stage scratch (SPLITTING): one record of REC fp32 per (row, query head, non-owner split) -- the split's
# unnormalised accumulator (V_DIM), its frame maximum and its denominator -- then one 8-byte flag per task.
REC = V_DIM + 4
FLAG_OFF = WIDTH * N_Q_HEADS * (SPLIT - 1) * REC * 4
SCRATCH_ELEMS = FLAG_OFF // 4 + 2 * TASKS   # u32 elements
NW = THREADS // WAVE            # waves of the block, all of which work on the task
QPL = QK_DIM // WAVE            # qk dims per lane where a wave stripes them (the current token's key)
VPL = V_DIM // WAVE             # v dims per lane in the row's epilogue: lane L owns L * VPL ..
NMB = V_DIM // MB               # P V M-blocks: lane l owns v dims (l % 16) * NMB .. + NMB - 1 of its positions
ESIZE = 1 if KV_FMT.startswith("fp8") else 2
FOLD = KV_WRITE == "fold"
OUT_TILES = V_DIM // 16         # 16-column tiles of one head in a flattened output
PAGE_BYTES = KV_PAGE_STRIDE * ESIZE
HEAD_BYTES = KV_HEAD_STRIDE * ESIZE
POS_BYTES = KV_POS_STRIDE * ESIZE
V_POS_BYTES = (KV_V_POS_STRIDE if (KV_X or KV_SPLIT) else KV_POS_STRIDE) * ESIZE
# V's page / head strides: its own allocation's (KV_SPLIT), else K's (V sits KV_V_OFFSET past K)
V_PAGE_BYTES = (KV_V_PAGE_STRIDE if KV_SPLIT else KV_PAGE_STRIDE) * ESIZE
V_HEAD_BYTES = (KV_V_HEAD_STRIDE if KV_SPLIT else KV_HEAD_STRIDE) * ESIZE
BT_I64 = BT_ROWS == "req_pool"  # the table row comes from req_pool_indices (int64) and offsets are 64-bit
# A wave covers POSW consecutive positions per round: TPW whole tiles of TILE <= POSW, or one tile of a
# longer TILE (lane = position for the addresses: PPL positions per lane), in NBW blocks of 16. Above
# 256 threads a wave has at most 256 VGPRs, so it takes 32 positions per round instead of 64 (half the
# K / V loads and scores in flight).
POSW = max(TILE, WAVE if THREADS <= 256 else WAVE // 2)
PPL = max(1, POSW // WAVE)
# The V loads of a round go out with its K loads (one memory round trip per round) unless the wave is
# capped at 256 VGPRs, where they wait until the K operands are consumed.
V_EARLY = THREADS <= 256
TPW = POSW // TILE
NBW = POSW // MB
BPT = TILE // MB                # blocks per tile
RT = NW * TPW                   # tiles per round
HGP = -(-HG // 4) * 4           # HG padded to whole 16-byte LDS vectors
NINF = float("-inf")
# MFMA kinds: Q K^T in fp8 when the query is rounded to the cache's fp8 (both operands are that fp8),
# else in bf16 on the exactly widened values; P V in fp8 when the numerator is rounded to the cache's
# fp8 and a tile holds two blocks (K = 32 positions), else bf16 -- with P_FMT "" the fp32 probability
# is split exactly into P_PARTS = 3 bf16 parts.
QK_FP8 = ESIZE == 1 and Q_FMT == KV_FMT
EPS = 8 if QK_FP8 else 4        # K elements per lane per Q K^T MFMA step
CD = 16 // ESIZE                # K dims of one 16-byte chunk (a lane loads one quarter of 4 chunks' dims)
NKC = QK_DIM // (4 * CD)        # 16-byte chunks per lane per K row
QSTEPS = NKC * (CD // EPS)      # Q K^T MFMA steps per block
PV_FP8 = ESIZE == 1 and P_FMT == KV_FMT and BPT >= 2
P_PARTS = 1 if P_FMT else 3
# Version 8: the block-sparse selection. A selected entry is one tile (TILE == SEL_BLOCK >= 64, so TPW == 1: a
# wave's round is one entry); the backend's segments are SEL_CHUNK consecutive entries of a list.
BLOCK_LIST = KV_SELECT == "block_list"
SEL_CHUNK = -(-SEL_N // SEGMENTS) if BLOCK_LIST else 0
SEL_LISTS = N_KV_HEADS if SEL_PER_HEAD else 1   # selection lists per row
if BLOCK_LIST and (TPW != 1 or SEL_BLOCK != TILE or SEL_N < 1):
    raise ValueError(f"block_list needs TILE == SEL_BLOCK >= 64 (one entry per wave round) and SEL_N >= 1: "
                     f"TILE {TILE}, SEL_BLOCK {SEL_BLOCK}, TPW {TPW}, SEL_N {SEL_N} (params.derive refuses this)")


def _pow2_div(*xs, cap=16):
    """The largest power of two <= ``cap`` dividing every ``x`` (the widest aligned load)."""
    pw = cap
    while pw > 1 and any(int(x) % pw for x in xs):
        pw //= 2
    return pw


# K: the bytes a lane loads per 16-byte chunk, in aligned pieces (an x-packed K keeps a chunk contiguous
# only when its x-group holds it).
K_CONTIG = not KV_X or KV_X % CD == 0
KVEC = (_pow2_div(PAGE_BYTES, HEAD_BYTES, POS_BYTES, *((KV_X_STRIDE * ESIZE, KV_X * ESIZE) if KV_X else ()))
        if K_CONTIG else ESIZE)
# V: a lane's NMB v dims at one position, contiguous without KV_X (aligned pieces of VVEC bytes), else
# one element at a time.
V_CONTIG = not KV_X
VVEC = (_pow2_div(V_PAGE_BYTES, V_HEAD_BYTES, V_POS_BYTES, KV_V_OFFSET * ESIZE, NMB * ESIZE)
        if V_CONTIG else ESIZE)
VUNIT = VVEC if VVEC < 4 else 4  # bytes per i32 word of a position's V elements
# The four positions of a lane in a block share their page when pages hold whole groups of four.
V_GROUPED = BLOCK_SIZE % 4 == 0

# LDS (bytes): the task's queries (fp32; only while the row's query operands are built), the current
# token's scores, the round's tile maxima (double buffered by round parity); at the end of a row the
# waves' accumulators and denominators reuse the space from 0.
QL_OFF = 0
SL_OFF = QL_OFF + HG * QK_DIM * 4
TM_OFF = SL_OFF + HGP * 4
LOOP_END = TM_OFF + 2 * RT * HGP * 4
RS = min(NW, 4)                 # end-of-row LDS slots: wave w adds into slot w % RS (in phase w // RS)
RED_OFF = 0
DEN_OFF = RED_OFF + RS * HG * V_DIM * 4
MX_OFF = DEN_OFF + RS * HGP * 4  # SPLITTING: the task's frame maximum per head, for its record / the merge
LDS_BYTES = max(LOOP_END, MX_OFF + (HGP * 4 if SPLITTING else 0))


# --- IR type / const helpers ------------------------------------------------

def _i8():  return ir.IntegerType.get_signless(8)
def _i16(): return ir.IntegerType.get_signless(16)
def _i32(): return ir.IntegerType.get_signless(32)
def _i64(): return ir.IntegerType.get_signless(64)
def _f32(): return ir.F32Type.get()
def _bf16(): return ir.BF16Type.get()
def _idxt(): return ir.IndexType.get()
def _v4f32(): return ir.VectorType.get([4], _f32())
def _v4i16(): return ir.VectorType.get([4], _i16())


def _cf32(val): return arith.ConstantOp(_f32(), ir.FloatAttr.get(_f32(), float(val))).result
def _ci32(val): return arith.ConstantOp(_i32(), ir.IntegerAttr.get(_i32(), int(val))).result
def _c_idx(val): return arith.ConstantOp(_idxt(), ir.IntegerAttr.get(_idxt(), int(val))).result


def _to_idx(x_i32):
    return arith.IndexCastOp(_idxt(), arith.ExtSIOp(_i64(), x_i32).result).result


def _i64_of(x_i32):
    return arith.ExtSIOp(_i64(), x_i32).result


def _iv(loop):
    return arith.IndexCastOp(_i32(), loop.induction_variable).result


def _cdiv(a_i32, b_i32):
    return arith.DivUIOp(arith.SubIOp(arith.AddIOp(a_i32, b_i32).result, _ci32(1)).result, b_i32).result


def _add(*xs):
    acc64 = xs[0]
    for x in xs[1:]:
        acc64 = arith.AddIOp(acc64, x).result
    return acc64


def _mul(lhs, rhs):
    return arith.MulIOp(lhs, rhs).result


def _sel(cond, lhs, rhs):
    return arith.SelectOp(cond, lhs, rhs).result


def _fmax(lhs, rhs):
    return arith.MaximumFOp(lhs, rhs).result


def _fadd(lhs, rhs):
    return arith.AddFOp(lhs, rhs).result


def _fmul(lhs, rhs):
    return arith.MulFOp(lhs, rhs).result


def _fexp(x):
    return math.ExpOp(x).result


def _shr(x_i32, n):
    return arith.ShRUIOp(x_i32, _ci32(n)).result if n else x_i32


def _shl(x_i32, n):
    return arith.ShLIOp(x_i32, _ci32(n)).result if n else x_i32


def _or(lhs, rhs):
    return arith.OrIOp(lhs, rhs).result


def _and(lhs, rhs):
    return arith.AndIOp(lhs, rhs).result


def _cmp(pred, lhs, rhs):
    return d._cmp(pred, lhs, rhs)


# --- element decode / rounding ----------------------------------------------

def _round(x_f32, fmt):
    """One round-trip of ``x_f32`` through ``fmt``; ``fmt`` empty leaves it alone.

    ``cvt_pk_fp8_f32`` / ``cvt_f32_fp8`` are the arch's fp8: FNUZ on gfx942, OCP e4m3 on gfx950.
    ``params.py`` refuses a format that is not the arch's, so this emits the hardware convert.
    """
    if not fmt:
        return x_f32
    if fmt == "bf16":
        return arith.ExtFOp(_f32(), arith.TruncFOp(_bf16(), x_f32).result).result
    packed = rocdl.cvt_pk_fp8_f32(_i32(), x_f32, x_f32, _ci32(0), False)
    return rocdl.cvt_f32_fp8(_f32(), packed, 0)


def _bits_f32(bits):
    """f32 value of one cache element's bits (i8 fp8 or i16 bf16)."""
    if ESIZE == 1:
        return rocdl.cvt_f32_fp8(_f32(), arith.ExtUIOp(_i32(), bits).result, 0)
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits).result).result


def _cache_bits(val_f32, scale_f32):
    """The cache element of ``val_f32``: divided by the KV scale (``KV_SCALE``), then converted to
    ``KV_FMT`` (round to nearest even) -- the write rope_kv does."""
    if scale_f32 is not None:
        val_f32 = arith.DivFOp(val_f32, scale_f32).result
    if ESIZE == 2:
        return llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), val_f32).result).result
    packed = rocdl.cvt_pk_fp8_f32(_i32(), val_f32, val_f32, _ci32(0), False)
    return arith.TruncIOp(_i8(), d._raw(packed)).result


def _load_bf16_f32(io, base_i64, byte_off):
    """Hand-off bf16 load (sc1 through ``io.load``)."""
    bits = io.load(base_i64, byte_off, 2)
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), d._raw(bits)).result).result


def _bf16x4(word_i64):
    """The four bf16 of an 8-byte word as f32, lowest address first."""
    res = []
    for k_ in range(4):
        w32 = arith.TruncIOp(_i32(), arith.ShRUIOp(word_i64, d.c_i64(16 * k_)).result).result
        res.append(llvm.BitcastOp(_f32(), _shl(w32, 16)).result)
    return res


def _store_f32_bf16(io, base_i64, byte_off, val_f32):
    bf = arith.TruncFOp(_bf16(), val_f32).result
    io.store(base_i64, byte_off, llvm.BitcastOp(_i16(), bf).result)


# --- wide cache loads and MFMA operands (device helpers) ---------------------

def _load_words(base_i64, off_i64, nbytes, unit):
    """A plain load of ``nbytes`` (1, 2, 4, 8 or 16; ``off`` aligned to it) as i32 words of ``unit`` bytes
    each (``unit`` = min(nbytes, 4)), lowest address first."""
    ptr = d._ptr(d.addr(base_i64, off_i64))
    if nbytes < 4:
        ty = _i8() if nbytes == 1 else _i16()
        return [arith.ExtUIOp(_i32(), llvm.LoadOp(ty, ptr, alignment=nbytes).result).result]
    if nbytes == 4:
        return [llvm.LoadOp(_i32(), ptr, alignment=4).result]
    vec = llvm.LoadOp(ir.VectorType.get([nbytes // 4], _i32()), ptr, alignment=nbytes).result
    return [llvm.ExtractElementOp(vec, _ci32(i)).result for i in range(nbytes // 4)]


def _join(words, unit):
    """i32 words of ``unit`` (1, 2 or 4) bytes -> i32 words of 4 bytes."""
    if unit == 4:
        return list(words)
    per = 4 // unit
    res = []
    for i in range(0, len(words), per):
        x = words[i]
        for j in range(1, per):
            x = _or(x, _shl(words[i + j], 8 * unit * j))
        res.append(x)
    return res


def _i64_pair(lo_i32, hi_i32):
    return _or64(arith.ExtUIOp(_i64(), lo_i32).result,
                 arith.ShLIOp(arith.ExtUIOp(_i64(), hi_i32).result, d.c_i64(32)).result)


def _or64(lhs, rhs):
    return arith.OrIOp(lhs, rhs).result


def _elem(words, e, unit):
    """(word, element index within the word) of element ``e`` of a position's V words."""
    b = e * ESIZE
    return words[b // unit], (b % unit) // ESIZE


def _elem_bf16_bits(word, sel):
    """The bf16 bits (low 16 of an i32) of element ``sel`` of a cache word: an fp8 element widened exactly,
    or the bf16 element itself."""
    if ESIZE == 1:
        return _shr(llvm.BitcastOp(_i32(), rocdl.cvt_f32_fp8(_f32(), word, sel)).result, 16)
    return _and(_shr(word, 16 * sel), _ci32(0xFFFF))


def _elem_byte(word, sel):
    return _and(_shr(word, 8 * sel), _ci32(0xFF))


def _f32_bf16_bits(x_f32):
    """The bf16 bits of an f32 that is a bf16 value (exact)."""
    return _shr(llvm.BitcastOp(_i32(), x_f32).result, 16)


def _pack16(bits4):
    """Four bf16 bit patterns (low 16 of i32s) -> a 4 x bf16 MFMA operand."""
    lo = _or(bits4[0], _shl(bits4[1], 16))
    hi = _or(bits4[2], _shl(bits4[3], 16))
    return llvm.BitcastOp(_v4i16(), _i64_pair(lo, hi)).result


def _pack8(bytes8):
    """Eight fp8 bytes (low 8 of i32s) -> an 8 x fp8 MFMA operand (i64)."""
    ws = []
    for i in range(0, 8, 4):
        x = bytes8[i]
        for j in range(1, 4):
            x = _or(x, _shl(bytes8[i + j], 8 * j))
        ws.append(x)
    return _i64_pair(ws[0], ws[1])


def _fp8_bytes4(vals_f32):
    """Four f32 that are values of the arch's fp8 -> their bytes, one i32 (exact)."""
    w = rocdl.cvt_pk_fp8_f32(_i32(), vals_f32[0], vals_f32[1], _ci32(0), False)
    return rocdl.cvt_pk_fp8_f32(_i32(), vals_f32[2], vals_f32[3], w, True)


def _mfma(a_op, b_op, c_v4):
    """One 16x16 MFMA step: fp8 (16x16x32, i64 operands) or bf16 (16x16x16, 4 x i16 operands)."""
    if isinstance(a_op.type, ir.VectorType):
        return rocdl.mfma_f32_16x16x16bf16_1k(_v4f32(), [a_op, b_op, c_v4, 0, 0, 0])
    return rocdl.mfma_f32_16x16x32_fp8_fp8(_v4f32(), [a_op, b_op, c_v4, 0, 0, 0])


def _zero4():
    z = _cf32(0.0)
    vec = llvm.UndefOp(_v4f32()).result
    for i in range(4):
        vec = llvm.InsertElementOp(vec, z, _ci32(i)).result
    return vec


def _ext4(vec):
    return [llvm.ExtractElementOp(vec, _ci32(i)).result for i in range(4)]


# --- LDS --------------------------------------------------------------------

def _lds_base(nbytes):
    """i32 LDS byte address of a fresh ``nbytes`` static allocation (16-byte aligned)."""
    st = fx.SharedAllocator().allocate(int(nbytes), alignment=16)
    return llvm.PtrToIntOp(_i32(), fx.to_llvm_ptr(st._ptr)).result


def _lds_ptr(base_i32, off_i32):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=3), arith.AddIOp(base_i32, off_i32).result).result


def _lds_st(lds, off_i32, vals):
    """Store 1, 2 or 4 f32 at LDS byte offset ``off`` (aligned to the width)."""
    p = _lds_ptr(lds, off_i32)
    if len(vals) == 1:
        llvm.StoreOp(vals[0], p, alignment=4)
        return
    vt = ir.VectorType.get([len(vals)], _f32())
    vec = llvm.UndefOp(vt).result
    for i, x in enumerate(vals):
        vec = llvm.InsertElementOp(vec, x, _ci32(i)).result
    llvm.StoreOp(vec, p, alignment=4 * len(vals))


def _lds_ld(lds, off_i32, n):
    """``n`` (1, 2 or 4) f32 from LDS byte offset ``off`` (aligned to the width)."""
    p = _lds_ptr(lds, off_i32)
    if n == 1:
        return [llvm.LoadOp(_f32(), p, alignment=4).result]
    vec = llvm.LoadOp(ir.VectorType.get([n], _f32()), p, alignment=4 * n).result
    return [llvm.ExtractElementOp(vec, _ci32(i)).result for i in range(n)]


def _lds_row(lds, off_i32, n):
    """``n`` consecutive f32 from LDS byte offset ``off`` (16-byte aligned), in 16-byte reads."""
    res = []
    for c in range(0, n, 4):
        res += _lds_ld(lds, arith.AddIOp(off_i32, _ci32(4 * c)).result if c else off_i32, min(4, n - c))
    return res[:n]


# --- cross-lane exchange -----------------------------------------------------

def _shuffle(x_f32, idx_i32):
    got = rocdl.ds_bpermute(_i32(), idx_i32, llvm.BitcastOp(_i32(), x_f32).result)
    return llvm.BitcastOp(_f32(), d._raw(got)).result


def _bperm_i32(x_i32, src_lane_i32):
    return d._raw(rocdl.ds_bpermute(_i32(), _shl(src_lane_i32, 2), x_i32))


def _bperm_i64(x_i64, src_lane_i32):
    lo = arith.TruncIOp(_i32(), x_i64).result
    hi = arith.TruncIOp(_i32(), arith.ShRUIOp(x_i64, d.c_i64(32)).result).result
    return _i64_pair(_bperm_i32(lo, src_lane_i32), _bperm_i32(hi, src_lane_i32))


def _xor_idx(lane, off):
    return _shl(arith.XOrIOp(lane, _ci32(off)).result, 2)


def _wave_reduce_sum(acc_f32, lane_i32):
    """The sum of ``acc_f32`` over all 64 lanes, in every lane (a ds_bpermute XOR butterfly)."""
    for off in (1, 2, 4, 8, 16, 32):
        acc_f32 = _fadd(acc_f32, _shuffle(acc_f32, _xor_idx(lane_i32, off)))
    return acc_f32


def _group_reduce(vals, lane, group, op, ident):
    """Reduce each of ``vals`` over aligned groups of ``group`` lanes (a power of two <= 64) with ``op``.

    Transposed (as mla_decode's ``_reduce_many``): with ``n`` = len(vals) padded to a power of two
    <= group, at XOR offsets group / 2, group / 4, ... each lane keeps half of its values and sends the
    other half, so after log2(n) steps it holds one value -- value ``i`` sits in the lanes whose index
    within the group is ``i * (group / n) ..`` -- and a plain butterfly over the remaining offsets
    finishes it. Returns ``(x, n)`` with ``x`` the lane's value. More values than lanes: one butterfly
    per value, ``(list, None)``."""
    n = 1
    while n < len(vals):
        n *= 2
    if n > group:
        res = []
        for x in vals:
            off = 1
            while off < group:
                x = op(x, _shuffle(x, _xor_idx(lane, off)))
                off *= 2
            res.append(x)
        return res, None
    xs = list(vals) + [ident()] * (n - len(vals))
    off = group // 2
    while len(xs) > 1:
        half = len(xs) // 2
        upper = _cmp(arith.CmpIPredicate.ne, _and(lane, _ci32(off)), _ci32(0))
        idx = _xor_idx(lane, off)
        nxt = []
        for i in range(half):
            lo, hi = xs[i], xs[i + half]
            nxt.append(op(_sel(upper, hi, lo), _shuffle(_sel(upper, lo, hi), idx)))
        xs, off = nxt, off // 2
    x = xs[0]
    while off >= 1:
        x = op(x, _shuffle(x, _xor_idx(lane, off)))
        off //= 2
    return x, n


def _quad_reduce(x, lane, op):
    """``op`` over the four lanes ``l % 16`` shares (XOR 16, 32): the lanes holding one MFMA column."""
    x = op(x, _shuffle(x, _xor_idx(lane, 16)))
    return op(x, _shuffle(x, _xor_idx(lane, 32)))


# --- the stage device function ----------------------------------------------

def stage_decode_attention(ctx, io, *, tid, bid, n_blocks, port_q, port_out, kv_cache, block_table,
                           seq_lens, sinks=None, port_k=None, port_v=None, slot_mapping=None,
                           k_scale=None, v_scale=None, port_g=None, split=None, v_cache=None, bt_rows=None,
                           port_s=None, width=WIDTH):
    """Emit the decode-attention IR at the current insertion point of a ``@flyc.kernel`` body.

    ``port_q`` / ``port_out`` (and, with ``KV_WRITE = "fold"``, ``port_k`` / ``port_v``; with
    ``O_GATE``, ``port_g``) are this rank's hand-off port base addresses; ``kv_cache``,
    ``block_table``, ``seq_lens``, (with ``SINKS``) ``sinks`` (one ``SINK_FMT`` logit per query head),
    (with fold) the int64 ``slot_mapping`` and (with ``KV_SCALE``) the fp32 scalars ``k_scale`` /
    ``v_scale`` are stage arguments. ``tid`` / ``bid`` / ``n_blocks`` are IR values, ``width`` a Python
    int. With ``KV_SPLIT``, ``v_cache`` is the V allocation; with ``BT_ROWS = "req_pool"``, ``block_table`` is
    ``req_to_token`` and ``bt_rows`` the int64 ``req_pool_indices``. With ``SPLIT > 1``, ``split`` is the stage scratch (``SCRATCH_ELEMS`` u32, the skeleton's
    ``scratch:<sid>.split``) and ``ctx`` has the launch epoch ``seq`` (the layer kernel's ``Ctx``, or
    ``mk_runtime.scratch.StandaloneCtx`` in the standalone launcher). With ``KV_SELECT = "block_list"``, ``port_s``
    is the selection hand-off port (int32 logical block ids).
    """
    if SPLITTING and (split is None or ctx is None or not hasattr(ctx, "seq")):
        raise ValueError(f"SPLIT {SPLIT}: the stage needs its scratch `split` ({SCRATCH_ELEMS} u32, declared by "
                         f"params.derive; a skeleton drafted from the stage task allocates it) and a ctx with the "
                         f"launch epoch")
    args_ = {"qp": d.as_i64(port_q), "op": d.as_i64(port_out), "cache": d.as_i64(kv_cache),
             "bt": d.as_i64(block_table), "sl": d.as_i64(seq_lens), "sinks": d.as_i64(sinks) if SINKS else None,
             "kp": None, "vp": None, "slots": None, "ks": None, "vs": None, "gp": None,
             "split": d.as_i64(split) if SPLITTING else None, "ctx": ctx,
             "vcache": d.as_i64(v_cache) if KV_SPLIT else None, "rows": d.as_i64(bt_rows) if BT_I64 else None,
             "sel": d.as_i64(port_s) if BLOCK_LIST else None, "io": io}
    if O_GATE:
        args_["gp"] = d.as_i64(port_g)
    if FOLD:
        args_["kp"], args_["vp"], args_["slots"] = d.as_i64(port_k), d.as_i64(port_v), d.as_i64(slot_mapping)
        if KV_SCALE == "div":
            args_["ks"] = llvm.LoadOp(_f32(), d._ptr(d.addr(d.as_i64(k_scale), d.c_i64(0))), alignment=4).result
            args_["vs"] = llvm.LoadOp(_f32(), d._ptr(d.addr(d.as_i64(v_scale), d.c_i64(0))), alignment=4).result
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    zero_idx, one_idx = _c_idx(0), _c_idx(1)

    # Tasks owned by this block: ceil((TASKS - bid) / n_blocks), clamped at 0.
    rem = arith.MaxSIOp(arith.SubIOp(_ci32(TASKS), bid_i).result, _ci32(0)).result
    cnt = _cdiv(rem, nb_i)

    lane = _and(tid_i, _ci32(WAVE - 1))
    wave = _shr(tid_i, 6)
    lds = _lds_base(LDS_BYTES)

    task_loop = scf.ForOp(zero_idx, _to_idx(cnt), one_idx)
    with ir.InsertionPoint(task_loop.body):
        t = _iv(task_loop)
        task = arith.AddIOp(bid_i, _mul(t, nb_i)).result
        # task = (kv head g, chunk c of HG query heads, split sp): sp varies fastest, so a (g, c)'s owner
        # (sp = SPLIT - 1, the one that merges) has the highest task index of its set and only waits for
        # lower ones -- which makes the stage correct for any n_blocks (mk_runtime.scratch).
        if SPLITTING:
            sp = arith.RemUIOp(task, _ci32(SPLIT)).result
            kc = arith.DivUIOp(task, _ci32(SPLIT)).result
            is_owner = _cmp(arith.CmpIPredicate.eq, sp, _ci32(SPLIT - 1))
        else:
            sp, kc, is_owner = None, task, None
        g = arith.DivUIOp(kc, _ci32(CHUNKS)).result if CHUNKS > 1 else kc            # kv head
        h0 = _mul(kc, _ci32(HG))                                                     # first query head
        # The kv head's first chunk owns its cache write (fold); with SPLITTING only the task whose
        # segments hold the current token writes it (decided per row in _row).
        owner = (_cmp(arith.CmpIPredicate.eq, arith.RemUIOp(kc, _ci32(CHUNKS)).result, _ci32(0))
                 if CHUNKS > 1 else None)

        for hh in range(HG):
            io.wait("port_q", arith.AddIOp(h0, _ci32(hh)).result)
        # --- kv hand-off waits (params.fill drops this block unless KV_WRITE is "fold") ---
        if FOLD:
            io.wait("port_k", g)
            io.wait("port_v", g)
        # --- end of kv hand-off waits ---
        # --- gate hand-off waits (params.fill drops this block unless O_GATE is set) ---
        if O_GATE:
            for hh in range(HG):
                hq = arith.AddIOp(h0, _ci32(hh)).result
                if G_FLAT:
                    for j in range(OUT_TILES):
                        io.wait("port_g", arith.AddIOp(_mul(hq, _ci32(OUT_TILES)), _ci32(j)).result)
                else:
                    io.wait("port_g", hq)
        # --- end of gate hand-off waits ---
        # --- selection hand-off wait (params.fill un-comments it for kv_select "block_list", else drops it) ---
        # io.wait("port_s", g if SEL_PER_HEAD else _ci32(0))
        # --- end of selection hand-off wait ---

        gbase = arith.MulIOp(_i64_of(g), d.c_i64(HEAD_BYTES)).result     # byte offset of kv head g in a page
        # ... and in a V page of its own allocation (KV_SPLIT)
        gbase_v = arith.MulIOp(_i64_of(g), d.c_i64(V_HEAD_BYTES)).result if KV_SPLIT else None
        rows = scf.ForOp(zero_idx, _c_idx(int(width)), one_idx)
        with ir.InsertionPoint(rows.body):
            _row(io, args_, lane=lane, wave=wave, tid=tid_i, lds=lds, row=_iv(rows), g=g, h0=h0, owner=owner,
                 gbase=gbase, zero_idx=zero_idx, one_idx=one_idx, sp=sp, is_owner=is_owner, task=task,
                 gbase_v=gbase_v)
            scf.YieldOp([])

        if SPLITTING:
            # a non-owner's records of every row are in the scratch: its flag says so (the epoch)
            S.post(ctx, args_["split"], _flag_off(task), tid=tid_i, enabled=d.not_(is_owner))
        for hh in range(HG):
            hq = arith.AddIOp(h0, _ci32(hh)).result
            if OUT_FLAT:
                # [rows, heads * V_DIM]: head h is tiles h * OUT_TILES .. (h + 1) * OUT_TILES - 1.
                for j in range(OUT_TILES):
                    io.publish("port_out", arith.AddIOp(_mul(hq, _ci32(OUT_TILES)), _ci32(j)).result,
                               enabled=is_owner)
            else:
                io.publish("port_out", hq, enabled=is_owner)
        scf.YieldOp([])


def _flag_off(task_i32):
    """Byte offset of task ``task``'s flag word in the stage scratch."""
    return arith.AddIOp(d.c_i64(FLAG_OFF), arith.MulIOp(_i64_of(task_i32), d.c_i64(8)).result).result


def _rec_off(row, hq, i):
    """Byte offset of the record of (row, query head hq, non-owner split i) in the stage scratch."""
    r = _add(_mul(_add(_mul(row, _ci32(N_Q_HEADS)), hq), _ci32(SPLIT - 1)), i)
    return arith.MulIOp(_i64_of(r), d.c_i64(REC * 4)).result


def _fold_token(io, args_, *, lane, wave, lds, row, g, h0, owner, gbase, gbase_v=None):
    """The current token of row ``row``, kv head ``g``: its K / V as the cache stores them, written to
    ``slot_mapping[row]`` by wave 0 of the owner task; wave 0 also forms its score for every query head
    of the task (into LDS). Returns the V words of this lane's ``NMB`` P V dims of it (every wave), the
    very bits the write stores."""
    kvb = _i64_of(arith.AddIOp(_mul(row, _ci32(N_KV_HEADS)), g).result)
    kbase = arith.MulIOp(kvb, d.c_i64(QK_DIM * 2)).result
    vbase = arith.MulIOp(kvb, d.c_i64(V_DIM * 2)).result

    def vbits_of(dim_i32):
        return _cache_bits(_load_bf16_f32(io, args_["vp"], arith.AddIOp(vbase, _i64_of(_mul(dim_i32, _ci32(2)))).result),
                           args_["vs"])

    # this lane's P V dims (l % 16) * NMB + e, as words of the cache layout the round loads
    pv0 = _mul(_and(lane, _ci32(MB - 1)), _ci32(NMB))
    elems = [arith.ExtUIOp(_i32(), vbits_of(arith.AddIOp(pv0, _ci32(e)).result)).result for e in range(NMB)]
    unit = VUNIT if V_CONTIG else ESIZE
    per = unit // ESIZE
    v_words = []
    for e in range(0, NMB, per):
        x = elems[e]
        for j in range(1, per):
            x = _or(x, _shl(elems[e + j], 8 * ESIZE * j))
        v_words.append(x)

    wave0 = _cmp(arith.CmpIPredicate.eq, wave, _ci32(0))
    with d.when(wave0):
        qdims = [arith.AddIOp(lane, _ci32(s * WAVE)).result if s else lane for s in range(QPL)]
        vdims = [arith.AddIOp(_mul(lane, _ci32(VPL)), _ci32(e)).result for e in range(VPL)]
        kbits = [_cache_bits(_load_bf16_f32(io, args_["kp"], arith.AddIOp(kbase, _i64_of(_mul(x, _ci32(2)))).result),
                             args_["ks"]) for x in qdims]
        vbits = [vbits_of(x) for x in vdims]
        slot = llvm.LoadOp(_i64(), d._ptr(d.addr(args_["slots"], _i64_of(_mul(row, _ci32(8))))), alignment=8).result
        write = _cmp(arith.CmpIPredicate.sge, slot, d.c_i64(0))
        if owner is not None:
            write = _and(write, owner)
        with d.when(write):
            page = arith.DivUIOp(slot, d.c_i64(BLOCK_SIZE)).result
            off = arith.RemUIOp(slot, d.c_i64(BLOCK_SIZE)).result
            pbase = _add(arith.MulIOp(page, d.c_i64(PAGE_BYTES)).result, gbase)
            kslot = _add(pbase, arith.MulIOp(off, d.c_i64(POS_BYTES)).result)
            if KV_SPLIT:
                # V in its own allocation: its page / head / position strides, its base pointer
                vslot = _add(arith.MulIOp(page, d.c_i64(V_PAGE_BYTES)).result, gbase_v,
                             arith.MulIOp(off, d.c_i64(V_POS_BYTES)).result)
                vdst = args_["vcache"]
            else:
                vslot = _add(pbase, arith.MulIOp(off, d.c_i64(V_POS_BYTES)).result)
                vdst = args_["cache"]
            for x, b in zip(qdims, kbits):
                if KV_X:
                    ce = _add(_mul(arith.DivUIOp(x, _ci32(KV_X)).result, _ci32(KV_X_STRIDE)),
                              arith.RemUIOp(x, _ci32(KV_X)).result)
                else:
                    ce = x
                io.store(args_["cache"], _add(kslot, _i64_of(_mul(ce, _ci32(ESIZE)))), b)
            for x, b in zip(vdims, vbits):
                ce = arith.AddIOp(_mul(x, _ci32(KV_V_DIM_STRIDE if KV_X else 1)), _ci32(KV_V_OFFSET)).result
                io.store(vdst, _add(vslot, _i64_of(_mul(ce, _ci32(ESIZE)))), b)
        # the score of every query head of the task against the stored key (wave-reduced)
        k_last = [_bits_f32(b) for b in kbits]
        parts = []
        for hh in range(HG):
            qb = arith.MulIOp(_i64_of(arith.AddIOp(_mul(row, _ci32(N_Q_HEADS)), arith.AddIOp(h0, _ci32(hh)).result).result),
                              d.c_i64(QK_DIM * 2)).result
            part = _cf32(0.0)
            for i, x in enumerate(qdims):
                qv = _round(_load_bf16_f32(io, args_["qp"], arith.AddIOp(qb, _i64_of(_mul(x, _ci32(2)))).result), Q_FMT)
                part = math.FmaOp(qv, k_last[i], part).result
            parts.append(part)
        red, n = _group_reduce(parts, lane, WAVE, _fadd, lambda: _cf32(0.0))
        if n is None:
            with d.when(_cmp(arith.CmpIPredicate.eq, lane, _ci32(0))):
                for hh in range(HG):
                    _lds_st(lds, _ci32(SL_OFF + 4 * hh), [_fmul(red[hh], _cf32(SCALE))])
        else:
            per = WAVE // n
            mine = arith.DivUIOp(lane, _ci32(per)).result
            lead = _and(_cmp(arith.CmpIPredicate.eq, arith.RemUIOp(lane, _ci32(per)).result, _ci32(0)),
                        _cmp(arith.CmpIPredicate.ult, mine, _ci32(HG)))
            with d.when(lead):
                _lds_st(lds, arith.AddIOp(_ci32(SL_OFF), _mul(mine, _ci32(4))).result,
                        [_fmul(red, _cf32(SCALE))])
    return v_words


def _q_operands(lds, lane):
    """The Q^T MFMA operands of this lane for the row (head ``l % 16``, K-quarter ``l / 16``), one per
    MFMA step; zero for a column past the task's heads. Built from the fp32 queries in LDS (already
    rounded to Q_FMT, so the narrowing below is exact)."""
    col = _and(lane, _ci32(MB - 1))
    gq = _shr(lane, 4)
    live = _cmp(arith.CmpIPredicate.ult, col, _ci32(HG))
    hrow = arith.MinUIOp(col, _ci32(HG - 1)).result
    ops = []
    for c in range(NKC):
        d0 = arith.AddIOp(_mul(gq, _ci32(CD)), _ci32(c * 4 * CD)).result          # first dim of the chunk
        base = _mul(arith.AddIOp(_mul(hrow, _ci32(QK_DIM)), d0).result, _ci32(4))
        vals = _lds_row(lds, arith.AddIOp(_ci32(QL_OFF), base).result, CD)
        vals = [_sel(live, x, _cf32(0.0)) for x in vals]
        for s in range(CD // EPS):
            part = vals[s * EPS:(s + 1) * EPS]
            if QK_FP8:
                lo = _fp8_bytes4(part[0:4])
                hi = _fp8_bytes4(part[4:8])
                ops.append(_i64_pair(lo, hi))
            else:
                ops.append(_pack16([_f32_bf16_bits(x) for x in part]))
    return ops


def _k_operands(words):
    """The K MFMA operands of a 16-byte chunk (four i32 words, lowest address first), one per step."""
    if QK_FP8:
        return [_i64_pair(words[0], words[1]), _i64_pair(words[2], words[3])]
    if ESIZE == 2:
        return [llvm.BitcastOp(_v4i16(), _i64_pair(words[0], words[1])).result,
                llvm.BitcastOp(_v4i16(), _i64_pair(words[2], words[3])).result]
    return [_pack16([_elem_bf16_bits(w, j) for j in range(4)]) for w in words]


def _row(io, args_, *, lane, wave, tid, lds, row, g, h0, owner, gbase, zero_idx, one_idx, sp=None, is_owner=None,
         task=None, gbase_v=None):
    """One decode row of the task: the segmented tiled online softmax of its ``HG`` query heads -- over all
    of the row's segments, or (``SPLITTING``) over segments ``sp * SPT .. (sp + 1) * SPT - 1`` of them, whose
    unnormalised result a non-owner leaves in the scratch and the owner merges with its own."""
    L = llvm.LoadOp(_i32(), d._ptr(d.addr(args_["sl"], _i64_of(_mul(row, _ci32(4))))), alignment=4).result
    btrow = None
    if BT_I64:
        # SGLang: the row's req_to_token row (int64 req_pool_indices[r]), its first entry's element offset in 64 bits
        rpi = llvm.LoadOp(_i64(), d._ptr(d.addr(args_["rows"], _i64_of(_mul(row, _ci32(8))))), alignment=8).result
        btrow = arith.MulIOp(rpi, d.c_i64(BT_STRIDE)).result
    # A padding row has seq_len 0: run it as one position and store zeros, so nothing divides by an
    # empty sum.
    nonempty = _cmp(arith.CmpIPredicate.sgt, L, _ci32(0))
    L = arith.MaxSIOp(L, _ci32(1)).result
    last = arith.SubIOp(L, _ci32(1)).result
    col = _and(lane, _ci32(MB - 1))                      # this lane's MFMA column: query head h0 + col
    gq = _shr(lane, 4)                                   # and its quarter of the MFMA K / M rows
    hcol = arith.MinUIOp(col, _ci32(HG - 1)).result      # (a column past the task's heads reads head HG - 1)
    live = _cmp(arith.CmpIPredicate.ult, col, _ci32(HG))
    # First position the window allows, and the first tile that can hold one.
    if WINDOW:
        first = arith.MaxSIOp(arith.SubIOp(L, _ci32(WINDOW)).result, _ci32(0)).result
        tile_start = arith.DivUIOp(first, _ci32(TILE)).result
    else:
        first, tile_start = _ci32(0), _ci32(0)
    bl = None
    if BLOCK_LIST:
        # version 8: the row's selection entries are its tiles -- entry j (a logical block id, -1 padding) is tile j
        # of SEL_BLOCK positions; the backend attends entries 0 .. min(SEL_N, cdiv(L, SEL_BLOCK)) - 1 and cuts the
        # list into segments of SEL_CHUNK entries (the Triton decode's real_topk, chunk_size_topk)
        nblk = _cdiv(L, _ci32(SEL_BLOCK))
        n_tiles = arith.MinSIOp(nblk, _ci32(SEL_N)).result
        tps = _ci32(SEL_CHUNK) if SEGMENTS > 1 else None
        lrow = _add(_mul(row, _ci32(SEL_LISTS)), g) if SEL_PER_HEAD else row
        bl = {"nblk": nblk, "L": L, "base": arith.MulIOp(_i64_of(lrow), d.c_i64(SEL_N * 4)).result}
    else:
        # Segments as the backend lays them out: over the WHOLE sequence, not over the window.
        n_tiles = _cdiv(L, _ci32(TILE))
        tps = _cdiv(L, _ci32(SEGMENTS * TILE)) if SEGMENTS > 1 else None
    if SPLITTING:
        # this task's tiles: segments sp * SPT .. (sp + 1) * SPT - 1, i.e. tiles [t_lo, t_hi) of the row's
        # n_tiles; positions from pend on are not its own (they are masked and never addressed), so the
        # addressed positions are clamped into [first, lastp] -- every one a written cache slot, and slot
        # L - 1 (the current token, written by the fold) only by the task that holds it
        span = _mul(tps, _ci32(SPT))
        t_lo = _mul(sp, span)
        t_hi = arith.MinSIOp(_mul(arith.AddIOp(sp, _ci32(1)).result, span), n_tiles).result
        tile_lo = arith.MaxSIOp(tile_start, t_lo).result
        pend = arith.MinSIOp(L, _mul(t_hi, _ci32(TILE))).result
        lastp = arith.MinSIOp(last, arith.SubIOp(pend, _ci32(1)).result).result
        n_rounds = _cdiv(arith.MaxSIOp(arith.SubIOp(t_hi, tile_lo).result, _ci32(0)).result, _ci32(RT))
        holds_last = _cmp(arith.CmpIPredicate.eq, arith.DivUIOp(arith.DivUIOp(last, _ci32(TILE)).result, span).result, sp)
    else:
        tile_lo, pend, lastp, holds_last = tile_start, L, last, None
        n_rounds = _cdiv(arith.SubIOp(n_tiles, tile_start).result, _ci32(RT))
    if BLOCK_LIST:
        # positions are addressed through the entries and clamped to the row's last position (an entry not
        # attended addresses block 0), so the task's range only bounds the entries it reads; the fold write goes
        # to the first split's task (the attended current token comes from the registers in whichever task holds
        # the local block, so any one task of the set may write it)
        bl["t_hi"] = t_hi if SPLITTING else n_tiles
        lastp = last
        holds_last = _cmp(arith.CmpIPredicate.eq, sp, _ci32(0)) if SPLITTING else None
    # the first round's block-table entries, loaded before anything else waits (the seq_len -> table ->
    # K / V chain is the stage's latency floor)
    pages0 = _page_entries(args_, lane=lane, wave=wave, row=row, rnd=_ci32(0), last=lastp, first=first,
                           tile_start=tile_lo, btrow=btrow, bl=bl)

    # --- the task's queries into LDS (fp32, Q_FMT-rounded): 4 dims per 8-byte hand-off load ---
    nq4 = HG * QK_DIM // 4
    qrow = _mul(arith.AddIOp(_mul(row, _ci32(N_Q_HEADS)), h0).result, _ci32(QK_DIM * 2))   # bytes
    for it in range(-(-nq4 // THREADS)):
        idx = arith.AddIOp(tid, _ci32(it * THREADS)).result if it else tid

        def _fill(idx=idx):
            word = d._raw(io.load(args_["qp"], _i64_of(arith.AddIOp(qrow, _mul(idx, _ci32(8))).result), 8))
            vals = [_round(x, Q_FMT) for x in _bf16x4(word)]
            _lds_st(lds, arith.AddIOp(_ci32(QL_OFF), _mul(idx, _ci32(16))).result, vals)
        if (it + 1) * THREADS <= nq4:
            _fill()
        else:
            with d.when(_cmp(arith.CmpIPredicate.ult, idx, _ci32(nq4))):
                _fill()
    v_last = None
    if FOLD:
        # one writer per (row, kv head): its first chunk's task -- with SPLITTING the one holding L - 1
        writer = owner
        if holds_last is not None:
            writer = holds_last if writer is None else _and(writer, holds_last)
        v_last = _fold_token(io, args_, lane=lane, wave=wave, lds=lds, row=row, g=g, h0=h0, owner=writer, gbase=gbase,
                             gbase_v=gbase_v)
    gpu.barrier()
    q_ops = _q_operands(lds, lane)
    s_last = _lds_ld(lds, arith.AddIOp(_ci32(SL_OFF), _mul(hcol, _ci32(4))).result, 1)[0] if FOLD else None

    def seg_of(t_i32):
        return arith.DivUIOp(t_i32, tps).result if tps is not None else _ci32(0)

    sink0 = _cf32(NINF)
    hq_col = arith.AddIOp(h0, hcol).result               # this lane's query head
    if SINKS and SINK_FMT == "bf16":
        # the model's bf16 sink parameter as the backend hands it over, widened to fp32 (exact), the
        # way the backend's kernel loads it (tl.load(...).to(tl.float32))
        sb = llvm.LoadOp(_i16(), d._ptr(d.addr(args_["sinks"], _i64_of(_mul(hq_col, _ci32(2))))), alignment=2).result
        sink0 = arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), sb).result).result
    elif SINKS:
        sink0 = llvm.LoadOp(_f32(), d._ptr(d.addr(args_["sinks"], _i64_of(_mul(hq_col, _ci32(4))))), alignment=4).result
    seg0 = seg_of(tile_lo)
    # the running max the first tile's segment starts from (the sink only in segment 0)
    mc0 = _sel(_cmp(arith.CmpIPredicate.eq, seg0, _ci32(0)), sink0, _cf32(NINF)) if SINKS else _cf32(NINF)
    # the sink's own term of the denominator, counted once per head (quarter 0 of wave 0), in the frame M = sink
    # -- with SPLITTING only in the task of segment 0 (sp 0), whose frame starts at the sink even when the
    # window leaves it no tile, as the backend's segment 0 does
    M0 = sink0
    den0 = _cf32(0.0)
    if SINKS:
        once = _and(_cmp(arith.CmpIPredicate.eq, gq, _ci32(0)), _cmp(arith.CmpIPredicate.eq, wave, _ci32(0)))
        if SPLITTING:
            first_split = _cmp(arith.CmpIPredicate.eq, sp, _ci32(0))
            once = _and(once, first_split)
            M0 = _sel(first_split, sink0, _cf32(NINF))
        den0 = _sel(once, _cf32(1.0), _cf32(0.0))

    init = [M0, mc0, seg0, den0] + [_cf32(0.0)] * (NMB * 4) + pages0
    rl = scf.ForOp(zero_idx, _to_idx(n_rounds), one_idx, iter_args=init)
    with ir.InsertionPoint(rl.body):
        st = list(rl.inner_iter_args)
        res = _round_body(args_, lane=lane, wave=wave, lds=lds, row=row, rnd=_iv(rl), L=pend, last=last, lastp=lastp,
                          first=first, tile_start=tile_lo, seg_of=seg_of, gbase=gbase, col=col, gq=gq,
                          hcol=hcol, q_ops=q_ops, s_last=s_last, v_last=v_last,
                          M=st[0], mc=st[1], segc=st[2], den=st[3], acc=st[4:4 + NMB * 4], pages=st[4 + NMB * 4:],
                          btrow=btrow, gbase_v=gbase_v, bl=bl)
        scf.YieldOp(res)
    fin = list(rl.results)
    den, acc = fin[3], fin[4:4 + NMB * 4]
    m_fin = fin[0]                                          # the frame of den / acc (this lane's head)

    # --- the waves' denominators and accumulators, summed in a fixed order through RS LDS slots (wave w
    # adds into slot w % RS in phase w // RS); then wave w finishes heads w, w + NW, ..
    gpu.barrier()                                           # every wave is done with the loop's LDS
    den = _quad_reduce(den, lane, _fadd)
    slot = arith.RemUIOp(wave, _ci32(RS)).result if NW > RS else wave
    dptr = _add(_ci32(DEN_OFF), _mul(slot, _ci32(HGP * 4)), _mul(col, _ci32(4)))
    hrow = _add(_ci32(RED_OFF), _mul(slot, _ci32(HG * V_DIM * 4)), _mul(col, _ci32(V_DIM * 4)))
    for ph in range(-(-NW // RS)):
        mine = _cmp(arith.CmpIPredicate.eq, _shr(wave, RS.bit_length() - 1) if NW > RS else _ci32(0), _ci32(ph))
        with d.when(_and(_and(live, _cmp(arith.CmpIPredicate.eq, gq, _ci32(0))), mine)):
            prev = _lds_ld(lds, dptr, 1)[0] if ph else None
            _lds_st(lds, dptr, [_fadd(prev, den) if ph else den])
        if SPLITTING and ph == 0:
            # the frame maximum is the same in every wave (all of them saw every tile's max)
            with d.when(_and(_and(live, _cmp(arith.CmpIPredicate.eq, gq, _ci32(0))),
                             _cmp(arith.CmpIPredicate.eq, wave, _ci32(0)))):
                _lds_st(lds, arith.AddIOp(_ci32(MX_OFF), _mul(col, _ci32(4))).result, [m_fin])
        with d.when(_and(live, mine)):
            for i in range(4):
                # rows 4 * gq + i of every M-block: v dims (4 * gq + i) * NMB + mb, mb = 0 .. NMB - 1
                vb = _add(hrow, _mul(arith.AddIOp(_mul(gq, _ci32(4)), _ci32(i)).result, _ci32(NMB * 4)))
                vals = [acc[mb * 4 + i] for mb in range(NMB)]
                for c in range(0, NMB, 4):
                    ptr = arith.AddIOp(vb, _ci32(4 * c)).result
                    if ph:
                        vals_c = [_fadd(x, y) for x, y in zip(_lds_ld(lds, ptr, 4), vals[c:c + 4])]
                    else:
                        vals_c = vals[c:c + 4]
                    _lds_st(lds, ptr, vals_c)
        gpu.barrier()
    vcol = _mul(lane, _ci32(VPL * 4))                       # this lane's epilogue v dims, bytes into a head row
    wdt = 4 if VPL % 4 == 0 else (2 if VPL % 2 == 0 else 1)
    if SPLITTING:
        # the owner merges after every other split of its (kv head, chunk) has posted (lower task indices)
        with d.when(is_owner):
            if BLOCK_LIST:
                # version 8: lane l polls the flag of split (l mod (SPLIT - 1)), so the owner's waits overlap
                # instead of one round trip each; every wave covers every flag (the loop ends when all its lanes
                # have seen theirs), and the records are read with agent-coherent loads after it
                for c in range(-(-(SPLIT - 1) // WAVE)):
                    fk = arith.RemUIOp(arith.AddIOp(lane, _ci32(c * WAVE)).result if c else lane,
                                       _ci32(SPLIT - 1)).result
                    fsrc = arith.SubIOp(task, arith.SubIOp(_ci32(SPLIT - 1), fk).result).result
                    S.wait(args_["ctx"], args_["split"], _flag_off(fsrc))
            else:
                for i in range(SPLIT - 1):
                    S.wait(args_["ctx"], args_["split"], _flag_off(arith.SubIOp(task, _ci32(SPLIT - 1 - i)).result))
    for j in range(-(-HG // NW)):
        hh = arith.AddIOp(wave, _ci32(j * NW)).result if j else wave

        def _finish(hh=hh):
            dsum = None
            osum = [None] * VPL
            for w in range(min(NW, RS)):
                dv = _lds_ld(lds, _add(_ci32(DEN_OFF + w * HGP * 4), _mul(hh, _ci32(4))), 1)[0]
                dsum = dv if dsum is None else _fadd(dsum, dv)
                rb = _add(_ci32(RED_OFF + w * HG * V_DIM * 4), _mul(hh, _ci32(V_DIM * 4)), vcol)
                got = []
                for e0 in range(0, VPL, wdt):
                    got += _lds_ld(lds, _add(rb, _ci32(4 * e0)), wdt)
                osum = [x if prev is None else _fadd(prev, x) for prev, x in zip(osum, got)]
            hq = arith.AddIOp(h0, hh).result

            def _out(vals):
                if O_GATE:
                    vals = _gate(io, args_, lane, vals, row=row, hq=hq)
                obase = _mul(arith.AddIOp(_mul(row, _ci32(N_Q_HEADS)), hq).result, _ci32(V_DIM * 2))
                for e in range(VPL):
                    val = _sel(nonempty, vals[e], _cf32(0.0))
                    _store_f32_bf16(io, args_["op"], _i64_of(_add(obase, _mul(lane, _ci32(VPL * 2)), _ci32(2 * e))),
                                    val)
            if not SPLITTING:
                linv = arith.DivFOp(_cf32(1.0), dsum).result
                _out([_fmul(x, linv) for x in osum])
                return
            m_h = _lds_ld(lds, _add(_ci32(MX_OFF), _mul(hh, _ci32(4))), 1)[0]
            if PARTIAL_FMT:
                # version 8 (the block-sparse Triton decode): every task is one segment; its part is normalised and rounded to PARTIAL_FMT
                # (the record holds that and the part's lse), the owner weights the parts by exp(lse_i - max) / sum
                lse_h, o_h = _partial(m_h, dsum, osum)
                with d.when(d.not_(is_owner)):
                    _put_record(args_["split"], _rec_off(row, hq, sp), lane, o_h, lse_h, _cf32(0.0))
                with d.when(is_owner):
                    parts = [_get_record(args_["split"], _rec_off(row, hq, _ci32(i)), lane) for i in range(SPLIT - 1)]
                    parts.append((lse_h, None, o_h))
                    lmax = parts[0][0]
                    for l_i, _, _ in parts[1:]:
                        lmax = _fmax(lmax, l_i)
                    alive = arith.CmpFOp(arith.CmpFPredicate.OGT, lmax, _cf32(NINF)).result
                    ws = [_fexp(arith.SubFOp(l_i, lmax).result) for l_i, _, _ in parts]
                    wsum = ws[0]
                    for w_i in ws[1:]:
                        wsum = _fadd(wsum, w_i)
                    otot = None
                    for w_i, (_, _, o_i) in zip(ws, parts):
                        wn = arith.DivFOp(w_i, wsum).result
                        otot = ([_fmul(x, wn) for x in o_i] if otot is None
                                else [math.FmaOp(x, wn, y).result for x, y in zip(o_i, otot)])
                    _out([_sel(alive, x, _cf32(0.0)) for x in otot])
                return
            with d.when(d.not_(is_owner)):
                _put_record(args_["split"], _rec_off(row, hq, sp), lane, osum, m_h, dsum)
            with d.when(is_owner):
                # the backend's reduce_segments: om = max of the frames, every part rescaled by exp(m_i - om),
                # summed in split order (this task's own part, the last segments, last), one true division
                parts = [_get_record(args_["split"], _rec_off(row, hq, _ci32(i)), lane) for i in range(SPLIT - 1)]
                parts.append((m_h, dsum, osum))
                om = parts[0][0]
                for m_i, _, _ in parts[1:]:
                    om = _fmax(om, m_i)
                dtot, otot = None, None
                for m_i, d_i, o_i in parts:
                    w_i = _fexp(arith.SubFOp(m_i, om).result)
                    dtot = _fmul(d_i, w_i) if dtot is None else math.FmaOp(d_i, w_i, dtot).result
                    otot = ([_fmul(x, w_i) for x in o_i] if otot is None
                            else [math.FmaOp(x, w_i, y).result for x, y in zip(o_i, otot)])
                _out([arith.DivFOp(x, dtot).result for x in otot])
        if (j + 1) * NW <= HG:
            _finish()
        else:
            with d.when(_cmp(arith.CmpIPredicate.ult, hh, _ci32(HG))):
                _finish()
    gpu.barrier()                                           # the next row rewrites this LDS


def _partial(m_h, dsum, osum):
    """``(lse, part)`` of one segment from its frame maximum, denominator and accumulator: ``lse = m + log(l)`` and
    the normalised part rounded to PARTIAL_FMT -- the block-sparse Triton decode stores ``bf16(acc * exp2(m - lse))``, which is ``acc / l``
    up to fp32 rounding. A segment that attends nothing has lse -inf and a zero part (the merge weights it 0)."""
    nz = arith.CmpFOp(arith.CmpFPredicate.OGT, dsum, _cf32(0.0)).result
    lse = _sel(nz, _fadd(m_h, math.LogOp(dsum).result), _cf32(NINF))
    linv = arith.DivFOp(_cf32(1.0), dsum).result
    return lse, [_sel(nz, _round(_fmul(x, linv), PARTIAL_FMT), _cf32(0.0)) for x in osum]


def _f32_word(xs):
    """1, 2 or 4 f32 as one i32 / i64 / vector of 4 i32 (a scratch store)."""
    bits = [llvm.BitcastOp(_i32(), x).result for x in xs]
    if len(bits) == 1:
        return bits[0]
    if len(bits) == 2:
        return _i64_pair(bits[0], bits[1])
    vec = llvm.UndefOp(ir.VectorType.get([4], _i32())).result
    for i, b in enumerate(bits):
        vec = llvm.InsertElementOp(vec, b, _ci32(i)).result
    return vec


def _word_f32(word, n):
    """The inverse of ``_f32_word`` for ``n`` f32."""
    word = d._raw(word)
    if n == 1:
        return [llvm.BitcastOp(_f32(), word).result]
    if n == 2:
        lo = arith.TruncIOp(_i32(), word).result
        hi = arith.TruncIOp(_i32(), arith.ShRUIOp(word, d.c_i64(32)).result).result
        return [llvm.BitcastOp(_f32(), lo).result, llvm.BitcastOp(_f32(), hi).result]
    return [llvm.BitcastOp(_f32(), llvm.ExtractElementOp(word, _ci32(i)).result).result for i in range(4)]


def _put_record(base, off, lane, osum, m_h, dsum):
    """This lane's ``VPL`` accumulator dims of a record (``REC`` fp32: the accumulator, then the frame maximum
    and the denominator), lane 0 also the two scalars; agent-coherent stores (read by the owner after the flag)."""
    wdt = 4 if VPL % 4 == 0 else (2 if VPL % 2 == 0 else 1)
    lb = arith.AddIOp(off, _i64_of(_mul(lane, _ci32(VPL * 4)))).result
    for e0 in range(0, VPL, wdt):
        S.store(base, arith.AddIOp(lb, d.c_i64(4 * e0)).result if e0 else lb, _f32_word(osum[e0:e0 + wdt]))
    with d.when(_cmp(arith.CmpIPredicate.eq, lane, _ci32(0))):
        S.store(base, arith.AddIOp(off, d.c_i64(V_DIM * 4)).result, _f32_word([m_h, dsum]))


def _get_record(base, off, lane):
    """(frame maximum, denominator, this lane's ``VPL`` accumulator dims) of a record another task stored."""
    wdt = 4 if VPL % 4 == 0 else (2 if VPL % 2 == 0 else 1)
    lb = arith.AddIOp(off, _i64_of(_mul(lane, _ci32(VPL * 4)))).result
    acc = []
    for e0 in range(0, VPL, wdt):
        acc += _word_f32(S.load(base, arith.AddIOp(lb, d.c_i64(4 * e0)).result if e0 else lb, 4 * wdt), wdt)
    m_i, d_i = _word_f32(S.load(base, arith.AddIOp(off, d.c_i64(V_DIM * 4)).result, 8), 2)
    return m_i, d_i, acc


def _clamp(pos, lastp, first):
    """The position addressed: clamped into [first, L - 1] (its value is masked when not valid) -- a
    compact block table ends at the row's last block, and a backend's padding entries are not pages."""
    apos = arith.MinSIOp(pos, lastp).result
    if WINDOW:
        apos = arith.MaxSIOp(apos, first).result
    return apos


def _sel_entry(args_, bl, kt):
    """Selection entry ``kt`` of the row's list as the backend attends it (version 8): the logical block id, or -1
    when ``kt`` is past the task's attended entries, the entry is padding, or it names a block past the row's last
    (vLLM's block-sparse Triton decode: ``valid_blk = (blk >= 0) & (blk < num_blocks)`` -- a neutral update). A hand-off load (io.load),
    kept inside the list (the next round's prefetch may run past it)."""
    j = arith.MinSIOp(kt, _ci32(SEL_N - 1)).result
    e = d._raw(args_["io"].load(args_["sel"], _add(bl["base"], _i64_of(_mul(j, _ci32(4)))), 4))
    ok = _and(_and(_cmp(arith.CmpIPredicate.slt, kt, bl["t_hi"]), _cmp(arith.CmpIPredicate.sge, e, _ci32(0))),
              _cmp(arith.CmpIPredicate.slt, e, bl["nblk"]))
    return _sel(ok, e, _ci32(-1))


def _page_entries(args_, *, lane, wave, row, rnd, last, first, tile_start, btrow=None, bl=None):
    """The block-table entries (page numbers) of round ``rnd``'s positions, lane = position (one i32 per
    PPL slot): the wave chunk's first lane on a page reads its entry, the others take it from there with
    ds_bpermute (the clamped page of every lane of an unclamped page is the same one). ``btrow`` (BT_I64):
    the i64 element offset of the row's req_to_token row; the entry offset is then formed in 64 bits."""
    tb = arith.AddIOp(tile_start, _mul(rnd, _ci32(RT))).result
    pos0 = _mul(arith.AddIOp(tb, _mul(wave, _ci32(TPW))).result, _ci32(TILE))
    bt_row = _mul(row, _ci32(BT_STRIDE)) if btrow is None else None
    pages = []
    if bl is not None:
        # version 8: the wave's tile is selection entry tb + wave (TPW == 1); its position o is the row's
        # position ent * SEL_BLOCK + o (block 0 for an entry not attended), clamped to the row's last
        sent = _sel_entry(args_, bl, arith.AddIOp(tb, wave).result)
        lbase = _mul(arith.MaxSIOp(sent, _ci32(0)).result, _ci32(SEL_BLOCK))
    for s in range(PPL):
        jpos = arith.AddIOp(lane, _ci32(s * WAVE)).result if s else lane
        pos = arith.AddIOp(pos0, jpos).result
        if bl is not None:
            apos = arith.MinSIOp(arith.AddIOp(lbase, jpos).result, last).result
        else:
            apos = _clamp(pos, last, first)
        inpage = arith.MinUIOp(lane, arith.RemUIOp(pos, _ci32(BLOCK_SIZE)).result).result
        leader = arith.SubIOp(lane, inpage).result
        is_lead = _cmp(arith.CmpIPredicate.eq, inpage, _ci32(0))
        pidx = arith.DivUIOp(apos, _ci32(BLOCK_SIZE)).result
        ifop = scf.IfOp(is_lead, [_i32()], has_else=True)
        with ir.InsertionPoint(ifop.then_block):
            if btrow is None:
                eoff = _i64_of(_mul(arith.AddIOp(bt_row, pidx).result, _ci32(4)))
            else:
                # req_to_token[req_pool_indices[r], pidx]: 64-bit, the table is past 2^31 bytes
                eoff = arith.MulIOp(arith.AddIOp(btrow, _i64_of(pidx)).result, d.c_i64(4)).result
            ent = llvm.LoadOp(_i32(), d._ptr(d.addr(args_["bt"], eoff)), alignment=4).result
            scf.YieldOp([ent])
        with ir.InsertionPoint(ifop.else_block):
            scf.YieldOp([_ci32(0)])
        pages.append(_bperm_i32(ifop.results[0], leader))
    if bl is not None:
        pages.append(sent)                                 # carried with the pages (one round ahead)
    return pages


def _round_body(args_, *, lane, wave, lds, row, rnd, L, last, lastp, first, tile_start, seg_of, gbase, col, gq,
                hcol, q_ops, s_last, v_last, M, mc, segc, den, acc, pages, btrow=None, gbase_v=None, bl=None):
    """One round: wave ``w`` takes tiles ``tb + w * TPW ..``; scores by MFMA (K read once), the round's tile
    maxima through LDS, then P V by MFMA per tile. ``L``: the first position past the task's own (the row's
    length, or the end of its split); ``last``: the current token's position; ``lastp``: the last position
    the task addresses."""
    tb = arith.AddIOp(tile_start, _mul(rnd, _ci32(RT))).result
    pos0 = _mul(arith.AddIOp(tb, _mul(wave, _ci32(TPW))).result, _ci32(TILE))   # the wave's first position
    if bl is not None:
        # version 8: the wave's tile is selection entry tb + wave, loaded one round ahead with its pages; tile
        # position pos is the row's position lbase + pos, attended when the entry is and it is < L
        pages, sent = pages[:-1], pages[-1]
        sent_ok = _cmp(arith.CmpIPredicate.sge, sent, _ci32(0))
        lbase = arith.SubIOp(_mul(arith.MaxSIOp(sent, _ci32(0)).result, _ci32(SEL_BLOCK)), pos0).result

    def clamp(pos):
        if bl is not None:
            return arith.MinSIOp(arith.AddIOp(lbase, pos).result, last).result
        return _clamp(pos, lastp, first)

    def valid_of(pos):
        if bl is not None:
            return _and(sent_ok, _cmp(arith.CmpIPredicate.slt, arith.AddIOp(lbase, pos).result, bl["L"]))
        ok = _cmp(arith.CmpIPredicate.slt, pos, L)
        return _and(ok, _cmp(arith.CmpIPredicate.sge, pos, first)) if WINDOW else ok

    # --- page bases (the entries were loaded one round ahead); the next round's entries, loaded now so
    # their latency hides under this round ---------------------------------------------------------------
    pbases = [_add(arith.MulIOp(_i64_of(page), d.c_i64(PAGE_BYTES)).result, gbase) for page in pages]
    pages_next = _page_entries(args_, lane=lane, wave=wave, row=row, rnd=arith.AddIOp(rnd, _ci32(1)).result,
                               last=lastp, first=first, tile_start=tile_start, btrow=btrow, bl=bl)

    def pbase_of(jpos_static_block, lane_in_slot):
        """Page base of wave position ``16 * b + lane_in_slot`` (from its position lane)."""
        return _bperm_i64(pbases[jpos_static_block // 4], arith.AddIOp(_ci32(MB * (jpos_static_block % 4)),
                                                                        lane_in_slot).result)

    def vpbase_of(jpos_static_block, lane_in_slot):
        """KV_SPLIT: V page base of wave position ``16 * b + lane_in_slot`` in V's own allocation (its page
        entry from the position lane, times V's page stride, plus kv head g's offset in a V page)."""
        page = _bperm_i32(pages[jpos_static_block // 4], arith.AddIOp(_ci32(MB * (jpos_static_block % 4)),
                                                                       lane_in_slot).result)
        return _add(arith.MulIOp(_i64_of(page), d.c_i64(V_PAGE_BYTES)).result, gbase_v)

    vbase_of = vpbase_of if KV_SPLIT else pbase_of

    def slot_bytes(apos, stride):
        return arith.MulIOp(_i64_of(arith.RemUIOp(apos, _ci32(BLOCK_SIZE)).result), d.c_i64(stride)).result

    # --- the K rows (MFMA A operands) of every block of the wave, then the V addresses (P V A operands) --
    kchunk_off = []
    for c in range(NKC):
        d0 = arith.AddIOp(_mul(gq, _ci32(CD)), _ci32(c * 4 * CD)).result
        pieces = []
        for p in range(16 // KVEC):
            dp = arith.AddIOp(d0, _ci32(p * KVEC // ESIZE)).result if p else d0
            if KV_X:
                eo = _add(_mul(arith.DivUIOp(dp, _ci32(KV_X)).result, _ci32(KV_X_STRIDE)),
                          arith.RemUIOp(dp, _ci32(KV_X)).result)
            else:
                eo = dp
            pieces.append(_i64_of(_mul(eo, _ci32(ESIZE))))
        kchunk_off.append(pieces)
    kwords = []
    for b in range(NBW):
        kpos = arith.AddIOp(pos0, arith.AddIOp(_ci32(MB * b), col).result).result      # A row: position 16 b + l % 16
        kbase = _add(pbase_of(b, col), slot_bytes(clamp(kpos), POS_BYTES))
        blk = []
        for c in range(NKC):
            ws = []
            for off in kchunk_off[c]:
                ws += _load_words(args_["cache"], _add(kbase, off), KVEC, min(KVEC, 4))
            blk.append(_join(ws, min(KVEC, 4)))
        kwords.append(blk)

    pv0 = _mul(col, _ci32(NMB))                                      # this lane's P V dims
    if V_CONTIG:
        v_lane = _i64_of(_mul(arith.AddIOp(pv0, _ci32(KV_V_OFFSET)).result, _ci32(ESIZE)))
        v_offs = [d.c_i64(p * VVEC) for p in range(NMB * ESIZE // VVEC)]
    else:
        v_lane = d.c_i64(0)
        v_offs = [_i64_of(_mul(arith.AddIOp(_mul(arith.AddIOp(pv0, _ci32(e)).result, _ci32(KV_V_DIM_STRIDE)),
                                            _ci32(KV_V_OFFSET)).result, _ci32(ESIZE))) for e in range(NMB)]
    vunit = VUNIT if V_CONTIG else ESIZE
    dpos, dvalid, dlast, vwords = [], [], [], []
    for b in range(NBW):
        grp = arith.AddIOp(_ci32(MB * b), _mul(gq, _ci32(4))).result                    # D rows: 16 b + 4 gq + i
        gbase_b = vbase_of(b, _mul(gq, _ci32(4))) if V_GROUPED else None
        for i in range(4):
            pos = arith.AddIOp(pos0, arith.AddIOp(grp, _ci32(i)).result).result
            apos = clamp(pos)
            dpos.append(pos)
            dvalid.append(valid_of(pos))
            is_last = _cmp(arith.CmpIPredicate.eq, apos, last) if FOLD else None
            dlast.append(is_last)
            pb = gbase_b if V_GROUPED else vbase_of(b, arith.AddIOp(_mul(gq, _ci32(4)), _ci32(i)).result)
            vwords.append(_add(pb, slot_bytes(apos, V_POS_BYTES), v_lane))   # the address; load_v() loads it

    def load_v():
        """The V words of the lane's positions (issued once the K operands are consumed, so the two sets of
        loads are not live at once; their latency hides under the tile-max exchange and the exps)."""
        res_ = []
        for vbase, is_last in zip(vwords, dlast):
            ws = []
            for off in v_offs:
                ws += _load_words(args_["vcache"] if KV_SPLIT else args_["cache"], _add(vbase, off),
                                  VVEC if V_CONTIG else ESIZE, vunit)
            if FOLD:
                ws = [_sel(is_last, vl, x) for vl, x in zip(v_last, ws)]
            res_.append(ws)
        return res_

    if V_EARLY:
        vwords = load_v()

    # --- scores: S^T = K . Q^T per block (D: lane holds column l % 16, rows 4 * gq + i) ----------------
    scores = []
    scale = _cf32(SCALE)
    for b in range(NBW):
        acc_d = _zero4()
        step = 0
        for c in range(NKC):
            for a_op in _k_operands(kwords[b][c]):
                acc_d = _mfma(a_op, q_ops[step], acc_d)
                step += 1
        for i, x in enumerate(_ext4(acc_d)):
            sc = _fmul(x, scale)
            if FOLD:
                sc = _sel(dlast[b * 4 + i], s_last, sc)
            scores.append(sc)

    # --- the tiles' maxima (masked positions never enter): in-lane, then over the column's four lanes --
    par = _and(rnd, _ci32(1))
    tm_base = arith.AddIOp(_ci32(TM_OFF), _mul(par, _ci32(RT * HGP * 4))).result
    ktile = [arith.AddIOp(_mul(wave, _ci32(TPW)), _ci32(t)).result for t in range(TPW)]    # tiles in round
    tq = _and(_cmp(arith.CmpIPredicate.ult, col, _ci32(HG)), _cmp(arith.CmpIPredicate.eq, gq, _ci32(0)))
    for t in range(TPW):
        x = None
        for b in range(t * BPT, (t + 1) * BPT):
            for i in range(4):
                y = _sel(dvalid[b * 4 + i], scores[b * 4 + i], _cf32(NINF))
                x = y if x is None else _fmax(x, y)
        x = _quad_reduce(x, lane, _fmax)
        with d.when(tq):
            _lds_st(lds, _add(tm_base, _mul(ktile[t], _ci32(HGP * 4)), _mul(col, _ci32(4))), [x])
    gpu.barrier()
    if not V_EARLY:
        vwords = load_v()
    tms = [_lds_ld(lds, _add(tm_base, _ci32(kk * HGP * 4), _mul(hcol, _ci32(4))), 1)[0] for kk in range(RT)]

    # --- the running maxima: each of this wave's tiles' (its segment's, through it), the carry, the round's
    segs = [seg_of(arith.AddIOp(tb, _ci32(kk)).result) for kk in range(RT)]

    def seg_max(k_i32, upto):
        """max(carry if the same segment, the round's tiles of k's segment [up to k])."""
        seg_k = seg_of(arith.AddIOp(tb, k_i32).result)
        x = _sel(_cmp(arith.CmpIPredicate.eq, seg_k, segc), mc, _cf32(NINF))
        for kk in range(RT):
            inc = _cmp(arith.CmpIPredicate.eq, segs[kk], seg_k)
            if upto:
                inc = _and(inc, _cmp(arith.CmpIPredicate.ule, _ci32(kk), k_i32))
            x = _fmax(x, _sel(inc, tms[kk], _cf32(NINF)))
        return x

    nm = [seg_max(ktile[t], True) for t in range(TPW)]
    mc_new = seg_max(_ci32(RT - 1), False)
    M_new = M
    for kk in range(RT):
        M_new = _fmax(M_new, tms[kk])
    # exp(M - M_new): the rescale of what the lane holds; exp(nm - M_new): a tile's frame shift (M_new is
    # finite: the round's first tile holds a valid position)
    alpha = _fexp(arith.SubFOp(M, M_new).result)
    shift = [_fexp(arith.SubFOp(x, M_new).result) for x in nm]
    if bl is not None:
        # version 8: a round whose entries attend nothing so far leaves M_new at -inf (a neutral update)
        alive = arith.CmpFOp(arith.CmpFPredicate.OGT, M_new, _cf32(NINF)).result
        alpha = _sel(alive, alpha, _cf32(1.0))
        shift = [_sel(alive, x, _cf32(0.0)) for x in shift]

    # --- pass 2: P_FMT numerator (the MFMA operand), fp32 denominator; P V per tile ---------------------
    den = _fmul(den, alpha)
    acc = [_fmul(x, alpha) for x in acc]
    probs = []
    for b in range(NBW):
        t = b // BPT
        for i in range(4):
            pr = _sel(dvalid[b * 4 + i], _fexp(arith.SubFOp(scores[b * 4 + i], nm[t]).result), _cf32(0.0))
            den = _fadd(den, _fmul(pr, shift[t]))
            probs.append(pr)
    for t in range(TPW):
        tacc = [_zero4() for _ in range(NMB)]
        if PV_FP8:
            for b in range(t * BPT, (t + 1) * BPT, 2):
                pq = [_round(x, P_FMT) for x in probs[b * 4:b * 4 + 8]]
                p_op = _i64_pair(_fp8_bytes4(pq[0:4]), _fp8_bytes4(pq[4:8]))
                for mb in range(NMB):
                    byts = [_elem_byte(*_elem(vwords[bb * 4 + i], mb, vunit)) for bb in (b, b + 1) for i in range(4)]
                    tacc[mb] = _mfma(_pack8(byts), p_op, tacc[mb])
        else:
            for b in range(t * BPT, (t + 1) * BPT):
                parts = []
                rest = [_round(x, P_FMT) for x in probs[b * 4:b * 4 + 4]]
                for _ in range(P_PARTS):
                    # P_FMT "": an fp32 probability is hi + mid + lo exactly, each a bf16 (8 + 8 + 8 bits)
                    hi = [_round(x, "bf16") for x in rest] if P_PARTS > 1 else rest
                    parts.append(_pack16([_f32_bf16_bits(x) for x in hi]))
                    rest = [arith.SubFOp(x, y).result for x, y in zip(rest, hi)]
                for mb in range(NMB):
                    v_op = _pack16([_elem_bf16_bits(*_elem(vwords[b * 4 + i], mb, vunit)) for i in range(4)])
                    for p_op in parts:
                        tacc[mb] = _mfma(v_op, p_op, tacc[mb])
        for mb in range(NMB):
            for i, x in enumerate(_ext4(tacc[mb])):
                acc[mb * 4 + i] = math.FmaOp(x, shift[t], acc[mb * 4 + i]).result
    return [M_new, mc_new, segs[RT - 1], den] + acc + pages_next


def _gate(io, args_, lane, vals, *, row, hq):
    """The model's output gate on this lane's ``VPL`` attention outputs (fp32): the attention output
    as the model reads it (bf16), the optional per-head RMS norm, times ``sigmoid(gate)``."""
    vals = [_round(x, "bf16") for x in vals]
    if O_NORM:
        part = _cf32(0.0)
        for x in vals:
            part = _fadd(part, _fmul(x, x))
        ms = arith.DivFOp(_wave_reduce_sum(part, lane), _cf32(float(V_DIM))).result
        rstd = arith.DivFOp(_cf32(1.0), math.SqrtOp(_fadd(ms, _cf32(O_NORM_EPS))).result).result
        vals = [_fmul(x, rstd) for x in vals]
    # Byte base of (row, head hq)'s gate in the gate port.
    gb = _mul(_add(_mul(hq, _ci32(G_HEAD)), _mul(row, _ci32(G_ROW)), _ci32(G_OFF)), _ci32(2))
    gated = []
    for e, x in enumerate(vals):
        dim = arith.AddIOp(_mul(lane, _ci32(VPL)), _ci32(e)).result
        gv = _load_bf16_f32(io, args_["gp"], _i64_of(arith.AddIOp(gb, _mul(dim, _ci32(2))).result))
        sg = arith.DivFOp(_cf32(1.0), _fadd(_cf32(1.0), _fexp(arith.NegFOp(gv).result))).result
        gated.append(_fmul(x, _round(sg, O_GATE_FMT)))
    return gated


# --- per-(width, n_blocks) launcher, JIT-compiled on first use --------------

_CACHE: dict = {}


def decode_attention_launcher(width: int, n_blocks: int):
    """The standalone launcher: one build per (width, n_blocks). Every pointer is always passed
    (0 for one the parameters do not use). With ``SPLIT > 1``: ``split`` is the stage scratch
    (``SCRATCH_ELEMS`` u32) and ``ctl`` a ``mk_runtime.scratch.CTL_BYTES`` control block for the launch
    epoch, both zeroed once and then reused by every launch (``mk_stage.py`` allocates them). ``v_cache`` (KV_SPLIT)
    and ``bt_rows`` (BT_ROWS "req_pool") come last, then (version 8) the selection port ``a_s`` (KV_SELECT
    "block_list")."""
    bkey = (int(width), int(n_blocks))
    if bkey in _CACHE:
        return _CACHE[bkey]
    w, nb = bkey

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_attn(a_q: Int64, a_k: Int64, a_v: Int64, a_out: Int64, kv_cache: Int64, block_table: Int64,
                seq_lens: Int64, sinks: Int64, slot_mapping: Int64, k_scale: Int64, v_scale: Int64,
                a_g: Int64, a_split: Int64, a_ctl: Int64, a_vc: Int64, a_rows: Int64, a_s: Int64):
        tid = fx.thread_idx.x
        sctx = S.StandaloneCtx(a_ctl, n_blocks=nb, tid=tid) if SPLITTING else None
        stage_decode_attention(sctx, StandaloneIO(), tid=tid, bid=fx.block_idx.x,
                               n_blocks=nb, port_q=a_q, port_out=a_out, kv_cache=kv_cache,
                               block_table=block_table, seq_lens=seq_lens,
                               sinks=sinks if SINKS else None,
                               port_k=a_k if FOLD else None, port_v=a_v if FOLD else None,
                               slot_mapping=slot_mapping if FOLD else None,
                               k_scale=k_scale if KV_SCALE else None, v_scale=v_scale if KV_SCALE else None,
                               port_g=a_g if O_GATE else None, split=a_split if SPLITTING else None,
                               v_cache=a_vc if KV_SPLIT else None, bt_rows=a_rows if BT_I64 else None,
                               port_s=a_s if BLOCK_LIST else None, width=w)
        if SPLITTING:
            sctx.end()

    @flyc.jit
    def run_attn(a_q: Int64, a_k: Int64, a_v: Int64, a_out: Int64, kv_cache: Int64, block_table: Int64,
                 seq_lens: Int64, sinks: Int64, slot_mapping: Int64, k_scale: Int64, v_scale: Int64,
                 a_g: Int64, a_split: Int64, a_ctl: Int64, a_vc: Int64, a_rows: Int64, a_s: Int64,
                 stream: Stream = Stream(None)):
        mk_attn(a_q, a_k, a_v, a_out, kv_cache, block_table, seq_lens, sinks, slot_mapping, k_scale,
                v_scale, a_g, a_split, a_ctl, a_vc, a_rows, a_s).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_attn.func.__name__ = f"mk_attn_w{w}_b{nb}"
    _CACHE[bkey] = run_attn
    return run_attn
