"""op template ``mla_decode`` -- absorbed multi-head latent attention decode (one query token per row)
with the current token's latent cache write folded in, as a fused-stage device function.

Copy this file into ``kernel_src/stage_<id>.py`` and fill it with ``params.py`` (``fill`` renders the
parameter block, renames the device function to ``stage_<id>`` and the ``port_*`` arguments and io
port literals to the stage's port names: the gate requires every ``io`` call to name a real port as
a string literal). Nothing outside that block is meant to be edited for a new shape.

What it computes, per decode row ``r`` (``L = seq_lens[r]``, cache slot ``s = slot_mapping[r]``) and
head ``h``::

    q_lat[l]  = Q_LAT_FMT( sum_p q_nope[r, h, p] * W_UK[h, p, l] )             absorb through W_UK
    c[pos]    = KV_READ_FMT( cache latent of pos [* k_scale] ),  kpe[pos] likewise for the rope part
    s[pos]    = SCALE * ( q_lat . c[pos] + q_pe[r, h] . kpe[pos] )             pos = 0 .. L - 1
    o_lat     = sum P[pos] c[pos] / sum P[pos]          (the backend's tiled, split online softmax)
    out       = ABSORB_OUT "separate":  o_lat                         -> [rows, heads, LATENT]
                ABSORB_OUT "in_kernel": O_LAT_FMT(o_lat) . W_UV[h]    -> [rows, heads * V_DIM]

``W_UK[h, p, l]`` sits at element ``h * WUK_HEAD_STRIDE + p * WUK_NOPE_STRIDE + l * WUK_LAT_STRIDE``
and ``W_UV[h, l, v]`` at ``h * WUV_HEAD_STRIDE + l * WUV_LAT_STRIDE + v * WUV_V_STRIDE`` (both bf16):
the strides of the tensors the backend holds, never a backend's name for them.

The cache holds one latent "head" per position: the ``LATENT`` dims at element ``page *
KV_PAGE_STRIDE + slot * KV_POS_STRIDE`` and the ``ROPE`` dims ``KV_ROPE_OFFSET`` past it, positions
mapped through ``block_table[r, pos // BLOCK_SIZE]``.

KV write, folded (``KV_WRITE = "fold"``): the current token's ``kv_c[r]`` / ``k_pe[r]`` are written at
slot ``s`` (``KV_FMT( x [/ k_scale] )``, nothing when ``s < 0``: a padding row) by ONE task (the absorb
task of head 0); every attention task attends position ``L - 1`` of a row that writes from the
registers -- the very cache bits the write stores, read back the way the cache is read -- so no task
waits for the cache store.

Which positions are attended (``KV_SELECT``):

- ``"contiguous"``: positions ``0 .. L - 1`` in order (the walk below runs over positions);
- ``"index_list"`` (sparse MLA): the ``port_idx`` input, int32 ``[rows, N_SEL]``, names logical positions
  (a hand-off from an indexer stage, canonical order: ascending, ``-1`` padding last). The walk runs over
  the row's first ``n = min(L, N_SEL)`` entries (the backend's per-row count ``min(seq_len, topk)``) in
  entry order; entry ``j`` attends position ``idx[r, j]`` (page ``block_table[r, idx // BLOCK_SIZE]``),
  an entry outside ``[0, L)`` (``-1`` padding) is skipped (no score, no weight), the entry naming ``L - 1``
  takes the current token from the registers (the fold), and splits / tiles / the split count are
  those of the contiguous walk with ``n`` entries in place of ``L`` positions.

The softmax is the **backend's**, switch by switch (read off ``op_spec.native_sources``):

- the positions are cut into ``n`` splits of ``ceil(L / n)`` positions each (position granularity:
  a split boundary need not be a tile boundary), ``n = SPLITS_MAX`` when ``SPLIT_WORK`` is 0, else
  ``min(next_pow2(max(1, max_r seq_lens[r] // SPLIT_WORK)), SPLITS_MAX)`` -- computed in the kernel
  from the rows' lengths, the way the backend computes it on the host per step;
- each split walks its positions in tiles of ``TILE`` from the split's own start, the running max
  is taken over the whole tile, the numerator rounds every probability to ``P_FMT`` while the
  denominator keeps the fp32 one; each split keeps its own max / denominator / accumulator and the
  splits are combined at the end (``exp(m_split - M)`` weights).

Parallelism (version 2). Three kinds of task in one grid-stride loop, ``TASKS = N_HEADS + WIDTH * NG * NC
+ N_HEADS``; a task only ever waits for tasks of lower index, so the stage is correct for any
``n_blocks >= 1`` (one block runs them in order; with more, the lowest unfinished task always runs):

1. **absorb** (task ``h < N_HEADS``): ``q_lat[r, h]`` of every row, stored fp32 (already
   ``Q_LAT_FMT``-rounded) into the workspace ``ws``, then the head's flag. A thread owns 8 contiguous
   latent dims and a subset of the nope rows; its ``W_UK`` rows are loaded 16 at a time (16-byte loads,
   all in flight) and the subsets' partial sums are added through LDS in a fixed order. Task 0 also
   writes the current tokens into the cache.
2. **attention** (``WIDTH * NG * NC`` tasks): one task is one row, ``HG`` heads (the MFMA's 16 columns;
   ``HG`` = the largest divisor of ``N_HEADS`` up to 16, ``NG = N_HEADS / HG`` groups) and one **chunk**
   of the backend's splits (``NC = min(SPLITS_MAX, CHUNK_CAP)`` chunks; chunk ``c`` holds splits ``c *
   SPC .. (c + 1) * SPC - 1`` with ``SPC = ceil(n / NC)``, so a split is never cut). The latent cache is
   read **once for the group's heads**. The block's ``NW`` waves split the dims: wave ``w`` owns latent
   dims ``w * LW ..`` (``LW = LATENT / NW``) and its share of the 16-dim rope steps. The chunk's splits are
   walked as one flat sequence of rounds of ``RP = max(32, TILE)`` positions (whole tiles of one split),
   software-pipelined: the block-table entries two rounds ahead, the cache words one round ahead (the
   first ones go out before the wait for the absorbed query). Per round, as blocks of 16 positions:

   - score lane ``l`` holds position ``l % 16`` of a block: its quarter ``l / 16`` of the wave's latent
     span (wide loads) and its rope step, converted once to the bf16 operands and staged in the wave's
     LDS rows for ``P V``; the scores are bf16 MFMAs ``S^T = K . Q^T`` (16 positions x 16 heads, two
     accumulation chains); the waves' partial scores are summed through LDS in wave order (one CTA
     barrier per round, double-buffered), so every wave holds the same scores: lane ``l`` has head ``l %
     16``'s scores of positions ``4 (l / 16) .. + 3`` of each block;
   - per tile, in order: the running max per head (two cross-lane steps), ``P = exp(s - m)``,
     ``P_FMT(P)`` as the operand of ``O^T = V^T . P^T`` (the wave's ``LW`` latent dims read back from its
     staged rows: lane ``l`` takes dims ``(l % 16) * NMB ..`` of its four positions), the fp32
     denominator per lane; the accumulator rescale is skipped when no column's max moved (alpha 1);
   - the current token (position ``L - 1`` of a writing row): its cache bits, formed from the ports
     before the wait and kept in LDS, replace the loaded words in the round that holds it;
   - every operand is exact in bf16 (a bf16 query, a bf16 / fp8 read-back, a bf16 / fp8 numerator) or is
     split exactly into three bf16 parts (an fp32 query, the fp32 read-back of a scaled fp8 element, an
     fp32 numerator), so every product is exact and only the fp32 summation order differs from the
     backend's sequential tile walk;
   - a finished split joins the chunk's state onto the larger max (in split order); the chunk's
     ``(m, den, acc)`` per head goes to ``ws`` and the task counts itself in for its group.
3. **finish** (task per head): loads its ``W_UV`` slice (width 1: before the wait), waits until all
   ``WIDTH * NC`` attention tasks of its group are in, combines each row's chunk partials onto the
   larger max (each wave a strided subset, then the waves in order: the backend's stage-2 merge, fp32
   association differs), normalises, stores ``o_lat`` (``separate``) or applies ``W_UV`` (``in_kernel``,
   the waves share the 16-column groups), publishes the head's tiles and resets the flags / counters, so
   ``ws`` is back to its zero state after every call.

``ws`` (``ws_bytes(width)``, zero before the first call; ``mk_stage.py`` allocates it) is the only
state between tasks: flags and counters are agent-scope atomics, data goes through ``sc1`` (coherent)
stores and loads, drained before the flag / counter that announces it. A wait is bounded (a trap after
two seconds: a flag that never comes is a bug, not a slow peer).
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, math, scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int64, Stream

from mk_runtime import device as d
from mk_runtime.stage_io import StandaloneIO

# --- parameters (params.py renders this block from op_spec.json) -------------
# Placeholder values: the build always renders this block, so nothing below is a default.
WIDTH = 1                       # decode rows per call; one build per width
N_HEADS = 4                     # query heads on this rank
NOPE = 64                       # q_nope head dim (absorbed through W_UK)
ROPE = 64                       # rope dims of q_pe / k_pe, a multiple of 64
LATENT = 256                    # latent (kv_lora) dims, a multiple of 64
V_DIM = 64                      # v head dim of W_UV (0 with ABSORB_OUT "separate")
ABSORB_OUT = "separate"         # "in_kernel": out = o_lat . W_UV; "separate": out = o_lat
KV_WRITE = "fold"               # "fold": this stage writes the current token's latent + rope key
KV_SELECT = "contiguous"        # "contiguous": attend positions 0 .. L - 1; "index_list": the IDX_PORT entries
N_SEL = 0                       # entries per row of the index list (0 without KV_SELECT "index_list")
KV_FMT = "bf16"                 # cache element format
KV_SCALE = ""                   # "div": cache = x / k_scale, read back * k_scale; "" = no scale
KV_READ_FMT = ""                # round a read-back cache element to this; "" = keep fp32
BLOCK_SIZE = 16                 # cache positions per page
BT_STRIDE = 1                   # block_table row stride in int32 elements
KV_PAGE_STRIDE = 5120           # cache elements between consecutive pages
KV_POS_STRIDE = 320             # cache elements between positions of one page
KV_ROPE_OFFSET = 256            # cache elements from the latent to the rope part of a position
SCALE = 0.1                     # softmax scale (descales folded in)
TILE = 16                       # the backend's KV tile length
SPLITS_MAX = 1                  # split count (SPLIT_WORK 0) or its cap
SPLIT_WORK = 0                  # positions per split before the count doubles; 0 = fixed SPLITS_MAX
Q_LAT_FMT = ""                  # round the absorbed query to this; "" = keep fp32
P_FMT = ""                      # round the softmax numerator to this; "" = keep fp32
O_LAT_FMT = ""                  # round o_lat to this before W_UV; "" = keep fp32
W_FMT = "bf16"                  # W_UK / W_UV element format
WUK_HEAD_STRIDE = 16384         # W_UK elements between heads
WUK_NOPE_STRIDE = 256           # W_UK elements between nope dims
WUK_LAT_STRIDE = 1              # W_UK elements between latent dims
WUV_HEAD_STRIDE = 0             # W_UV elements between heads
WUV_LAT_STRIDE = 0              # W_UV elements between latent dims
WUV_V_STRIDE = 0                # W_UV elements between v dims
Q_NOPE_PORT = "q_nope"          # q_nope input port name
Q_PE_PORT = "q_pe"              # q_pe input port name
KV_C_PORT = "kv_c"              # current-token latent input port name
K_PE_PORT = "k_pe"              # current-token rope key input port name
OUT_PORT = "out"                # output port name
IDX_PORT = ""                   # with KV_SELECT "index_list": the int32 index-list input port name
WUK_PATH = "attn.W_UK_T"        # W_UK's attribute path on the framework layer
WUV_PATH = ""                   # W_UV's attribute path ("" without ABSORB_OUT in_kernel)
KSCALE_PATH = ""                # the fp32 cache scale's attribute path ("" without KV_SCALE)
THREADS = 256                   # threads per block, from the skeleton
# --- end of parameters -------------------------------------------------------

WAVE = 64
MB = 16                         # MFMA block: 16 positions x 16 head columns (16 latent dims for P V)
TILE_COLS = 16
HMAX = 16                       # heads one attention task holds (the MFMA's columns); params.HMAX mirrors it
CHUNK_CAP = 128                 # chunks per head group and row at most; params.CHUNK_CAP mirrors it
FIN_UNROLL = 4                  # finish: chunk partials loaded per merge-loop iteration (over all rows)
LPL = LATENT // WAVE            # latent dims per lane in the finish task (lane L owns L * LPL ..)
IN_KERNEL = ABSORB_OUT == "in_kernel"
IDX = KV_SELECT == "index_list"  # attend the positions an index list names (sparse MLA), not 0 .. L - 1
ESIZE = 1 if KV_FMT.startswith("fp8") else 2
PAGE_BYTES = KV_PAGE_STRIDE * ESIZE
POS_BYTES = KV_POS_STRIDE * ESIZE
ROPE_BYTES = KV_ROPE_OFFSET * ESIZE
NW = THREADS // WAVE            # waves of the block
HG = max(c for c in range(1, min(N_HEADS, HMAX) + 1) if N_HEADS % c == 0)   # heads per attention task
NG = N_HEADS // HG              # head groups
NC = max(1, min(SPLITS_MAX, CHUNK_CAP))   # attention tasks (chunks of whole splits) per group
TA = N_HEADS                    # absorb tasks 0 .. TA - 1
TB = TA + WIDTH * NG * NC       # attention tasks TA .. TB - 1 (row x group x chunk), finish tasks TB ..
TASKS = TB + N_HEADS
OUT_TILES = V_DIM // TILE_COLS if IN_KERNEL else 1   # output tiles of one head
VCOLS = 16                      # W_UV output columns per loop iteration (bounds the live registers)
# attention tasks: wave w's latent span (LW dims; NKS 16-dim MFMA steps; a score lane loads KQ dims,
# a P V lane NMB dims of each of its 4 positions) and its rope steps (RKPW of the ROPE / 16)
LW = LATENT // NW
KQ = LW // 4
NKS = LW // MB
NMB = LW // MB
RKS = ROPE // MB
RKPW = -(-RKS // NW)
RP = max(32, TILE)              # positions per round: whole tiles of one split
NBR = RP // MB                  # 16-position blocks per round
BPT = TILE // MB                # blocks per tile
TPR = RP // TILE                # tiles per round
# Exact bf16 MFMA operands: a value is one bf16 when it is one, else three bf16 parts (an fp32 value
# splits exactly into three).
RAW_BF16 = ESIZE == 2 and not KV_SCALE          # cache elements are the operands as stored
C_PARTS = 1 if (KV_READ_FMT == "bf16" or not KV_SCALE) else 3
Q_PARTS = 1 if Q_LAT_FMT == "bf16" else 3
P_PARTS = 1 if P_FMT else 3
NINF = float("-inf")
SPIN_TICKS = 200_000_000        # 2 s of s_memrealtime: a flag that never comes is a bug -> trap


def _pow2_div(*xs, cap=16):
    """The largest power of two <= ``cap`` dividing every ``x`` (the widest aligned load)."""
    pw = cap
    while pw > 1 and any(int(x) % pw for x in xs):
        pw //= 2
    return pw


# load widths (bytes) of the attention task's cache reads, as wide as the layout keeps them aligned
QALIGN = _pow2_div(PAGE_BYTES, POS_BYTES, KQ * ESIZE)
RALIGN = _pow2_div(PAGE_BYTES, POS_BYTES, ROPE_BYTES, 4 * ESIZE)
KV_ALIGN = max(QALIGN, RALIGN)                  # mk_stage.py checks the cache base is aligned to it
VEC_WUV = IN_KERNEL and WUV_LAT_STRIDE == 1 and (LPL * 2) % 8 == 0 and (WUV_HEAD_STRIDE * 2) % 8 == 0 \
    and (WUV_V_STRIDE * 2) % 8 == 0

# workspace (bytes): flags of the absorb tasks, the groups' arrival and finish counters, the absorbed
# queries (fp32 [width, heads, LATENT]) and the chunk partials (fp32 [width, heads, NC, 4 + LATENT]:
# m, den, -, -, acc)
PSTRIDE = 4 + LATENT


def ws_layout(width):
    flag = 0
    cnt = flag + 4 * N_HEADS
    done = cnt + 4 * NG
    ql = -(-(done + 4 * NG) // 256) * 256
    part = ql + 4 * int(width) * N_HEADS * LATENT
    return flag, cnt, done, ql, part, part + 4 * int(width) * N_HEADS * NC * PSTRIDE


def ws_bytes(width):
    return ws_layout(width)[5]


# LDS (bytes). Attention: every wave's partial scores of a round (SC_BUF; two buffers by round parity
# when they fit, else one and a second barrier), then each wave's staged rows of the round -- its LW
# latent dims of RP positions as the bf16 operands (C_PARTS 1) or the raw cache bytes (C_PARTS 3), rows
# padded by 16 bytes against bank conflicts. Absorb: the q_nope rows (fp32). Finish: per wave (den, acc).
LDS_CAP = 65536
SEB = 2 if C_PARTS == 1 else ESIZE              # bytes per staged element
ROWB = LW * SEB + 16
SC_BUF = NW * NBR * WAVE * 16
KS_BYTES = NW * RP * ROWB
CUR_BYTES = NW * 4 * (KQ * ESIZE + RKPW * 4 * ESIZE)  # the current token's words per (wave, quarter)
NSB = 2 if 2 * SC_BUF + KS_BYTES + CUR_BYTES <= LDS_CAP else 1
KS_OFF = NSB * SC_BUF
CUR_OFF = KS_OFF + KS_BYTES


# absorb: DG groups of 8 latent dims, NSUB subsets of the nope rows (AB_ROWS each) per group, AB_GPT
# groups per thread when the dims outnumber the threads
AB_DG = LATENT // 8
AB_NSUB = max(1, THREADS // AB_DG)
AB_GPT = -(-AB_DG // THREADS)
AB_ROWS = -(-NOPE // AB_NSUB)
AB_BATCH = 16
AB_VEC = WUK_LAT_STRIDE == 1 and (WUK_HEAD_STRIDE * 2) % 16 == 0 and (WUK_NOPE_STRIDE * 2) % 16 == 0


def lds_bytes(width):
    return max(CUR_OFF + CUR_BYTES, 4 * int(width) * NOPE * (1 + AB_NSUB * LATENT // NOPE), 4 * NW * PSTRIDE * int(width))


LDS_BYTES = lds_bytes(WIDTH)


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
def _v4i32(): return ir.VectorType.get([4], _i32())


def _cf32(v): return arith.ConstantOp(_f32(), ir.FloatAttr.get(_f32(), float(v))).result
def _ci32(v): return arith.ConstantOp(_i32(), ir.IntegerAttr.get(_i32(), int(v))).result
def _c_idx(v): return arith.ConstantOp(_idxt(), ir.IntegerAttr.get(_idxt(), int(v))).result


def _to_idx(x_i32):
    return arith.IndexCastOp(_idxt(), arith.ExtSIOp(_i64(), x_i32).result).result


def _i64_of(x_i32):
    return arith.ExtSIOp(_i64(), x_i32).result


def _cdiv(a_i32, b_i32):
    return arith.DivUIOp(arith.SubIOp(arith.AddIOp(a_i32, b_i32).result, _ci32(1)).result, b_i32).result


def _add(*xs):
    tot = xs[0]
    for x in xs[1:]:
        tot = arith.AddIOp(tot, x).result
    return tot


def _mul(a, b):
    return arith.MulIOp(a, b).result


def _mul64(x_i64, k):
    return arith.MulIOp(x_i64, d.c_i64(k)).result


def _rmul(r_i32, k):
    return arith.MulIOp(r_i32, _ci32(k)).result


def _iv(loop):
    return arith.IndexCastOp(_i32(), loop.induction_variable).result


def _sel(c, a, b):
    return arith.SelectOp(c, a, b).result


def _cmp(pred, a, b):
    return d._cmp(pred, a, b)


def _and(a, b):
    return arith.AndIOp(a, b).result


def _or(a, b):
    return arith.OrIOp(a, b).result


def _shl(x, n):
    return arith.ShLIOp(x, _ci32(n)).result


def _shr(x, n):
    return arith.ShRUIOp(x, _ci32(n)).result


def _fadd(a, b):
    return arith.AddFOp(a, b).result


def _fmul(a, b):
    return arith.MulFOp(a, b).result


def _fmax(a, b):
    return arith.MaximumFOp(a, b).result


def _fexp(x):
    return math.ExpOp(x).result


def _bits(x_f32):
    return llvm.BitcastOp(_i32(), x_f32).result


def _f32_of(x_i32):
    return llvm.BitcastOp(_f32(), x_i32).result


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


def _bf16_bits(val_f32):
    return llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), val_f32).result).result


def _bf16_to_f32(bits_i16):
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits_i16).result).result


def _load_port(io, base_i64, off_i64):
    """A bf16 hand-off element as f32 (sc1 through ``io.load``)."""
    return _bf16_to_f32(d._raw(io.load(base_i64, off_i64, 2)))


def _cache_bits(val_f32, ks):
    """The cache element of ``val_f32``: divided by the scale (``KV_SCALE``), then ``KV_FMT`` (i8 / i16)."""
    if ks is not None:
        val_f32 = arith.DivFOp(val_f32, ks).result
    if ESIZE == 2:
        return _bf16_bits(val_f32)
    packed = rocdl.cvt_pk_fp8_f32(_i32(), val_f32, val_f32, _ci32(0), False)
    return arith.TruncIOp(_i8(), d._raw(packed)).result


def _load_words(base_i64, off_i64, nbytes, align):
    """``nbytes`` (a multiple of 4) of a plain load at ``base + off`` (aligned to ``align``), as i32 words,
    lowest address first."""
    piece = min(int(align), 16, int(nbytes))
    words = []
    for o in range(0, nbytes, piece):
        ptr = d._ptr(d.addr(base_i64, _add(off_i64, d.c_i64(o)) if o else off_i64))
        if piece >= 4:
            if piece == 4:
                words.append(llvm.LoadOp(_i32(), ptr, alignment=4).result)
            else:
                vec = llvm.LoadOp(ir.VectorType.get([piece // 4], _i32()), ptr, alignment=piece).result
                words += [llvm.ExtractElementOp(vec, _ci32(i)).result for i in range(piece // 4)]
        else:
            ty = _i8() if piece == 1 else _i16()
            words.append(arith.ExtUIOp(_i32(), llvm.LoadOp(ty, ptr, alignment=piece).result).result)
    if piece >= 4:
        return words
    per = 4 // piece
    res = []
    for i in range(0, len(words), per):
        x = words[i]
        for j in range(1, per):
            x = _or(x, _shl(words[i + j], 8 * piece * j))
        res.append(x)
    return res


def _pack_elems(bits, esize):
    """Cache element bit patterns (i8 / i16 values) -> i32 words in memory order."""
    per = 4 // esize
    res = []
    for i in range(0, len(bits), per):
        x = arith.ExtUIOp(_i32(), bits[i]).result
        for j in range(1, per):
            x = _or(x, _shl(arith.ExtUIOp(_i32(), bits[i + j]).result, 8 * esize * j))
        res.append(x)
    return res


def _elem(words, e, ks):
    """The read-back f32 of cache element ``e`` of ``words``: decoded, times the scale, ``KV_READ_FMT``."""
    w, sel = words[(e * ESIZE) // 4], ((e * ESIZE) % 4) // ESIZE
    if ESIZE == 1:
        v = rocdl.cvt_f32_fp8(_f32(), w, sel)
    else:
        v = _f32_of(_shl(w, 16) if sel == 0 else _and(w, _ci32(-65536)))
    if ks is not None:
        v = _fmul(v, ks)
    return _round(v, KV_READ_FMT)


def _parts(vals, n):
    """``n`` exact bf16 parts of each f32 of ``vals`` (n = 1: each already a bf16 value) -> [part][i] bf16
    bit patterns (low 16 of i32): hi = RNE bf16, then the exact fp32 remainder, twice."""
    res, rest = [], list(vals)
    for k in range(n):
        hi = [_round(x, "bf16") for x in rest] if n > 1 else rest
        res.append([_shr(_bits(x), 16) for x in hi])
        if k + 1 < n:
            rest = [arith.SubFOp(x, h).result for x, h in zip(rest, hi)]
    return res


def _i64_pair(lo_i32, hi_i32):
    return arith.OrIOp(arith.ExtUIOp(_i64(), lo_i32).result,
                       arith.ShLIOp(arith.ExtUIOp(_i64(), hi_i32).result, d.c_i64(32)).result).result


def _pack16(bits4):
    """Four bf16 bit patterns (low 16 of i32s) -> a 4 x bf16 MFMA operand."""
    return llvm.BitcastOp(_v4i16(), _i64_pair(_or(bits4[0], _shl(bits4[1], 16)),
                                              _or(bits4[2], _shl(bits4[3], 16)))).result


def _pack_words(w0, w1):
    """Two i32 words holding four bf16 in memory order -> a 4 x bf16 MFMA operand."""
    return llvm.BitcastOp(_v4i16(), _i64_pair(w0, w1)).result


def _mfma(a_op, b_op, c_v4):
    return rocdl.mfma_f32_16x16x16bf16_1k(_v4f32(), [a_op, b_op, c_v4, 0, 0, 0])


def _vec4(vals):
    vec = llvm.UndefOp(_v4f32()).result
    for i, x in enumerate(vals):
        vec = llvm.InsertElementOp(vec, x, _ci32(i)).result
    return vec


def _zero4():
    return _vec4([_cf32(0.0)] * 4)


def _ext4(vec):
    return [llvm.ExtractElementOp(vec, _ci32(i)).result for i in range(4)]


def _vscale(vec, s):
    return arith.MulFOp(vec, _vec4([s] * 4)).result


# --- LDS / cross-lane ---------------------------------------------------------

def _lds_base(nbytes):
    """i32 LDS byte address of a fresh ``nbytes`` static allocation (16-byte aligned)."""
    st = fx.SharedAllocator().allocate(int(nbytes), alignment=16)
    return llvm.PtrToIntOp(_i32(), fx.to_llvm_ptr(st._ptr)).result


def _lds_ptr(base_i32, off_i32):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=3), arith.AddIOp(base_i32, off_i32).result).result


def _lds_st(lds, off_i32, vals):
    p = _lds_ptr(lds, off_i32)
    if len(vals) == 1:
        llvm.StoreOp(vals[0], p, alignment=4)
    else:
        llvm.StoreOp(_vec4(vals) if len(vals) == 4 else vals, p, alignment=16)


def _lds_ld4(lds, off_i32):
    return _ext4(llvm.LoadOp(_v4f32(), _lds_ptr(lds, off_i32), alignment=16).result)


def _lds_ld1(lds, off_i32):
    return llvm.LoadOp(_f32(), _lds_ptr(lds, off_i32), alignment=4).result


def _shuffle(v_f32, idx_i32):
    got = rocdl.ds_bpermute(_i32(), idx_i32, _bits(v_f32))
    return _f32_of(d._raw(got))


def _xor_idx(lane, off):
    return _shl(arith.XOrIOp(lane, _ci32(off)).result, 2)


def _quad(x, lane, op):
    """``op`` over the four lanes ``l % 16`` shares (XOR 16, 32): the lanes holding one MFMA column."""
    x = op(x, _shuffle(x, _xor_idx(lane, 16)))
    return op(x, _shuffle(x, _xor_idx(lane, 32)))


def _cmp_f(x):
    """x > -inf (a state that has seen a position)."""
    return arith.CmpFOp(arith.CmpFPredicate.OGT, x, _cf32(NINF)).result


def _reduce_many(parts, lane_i32):
    """Transposed whole-wave sums of a power-of-two count of per-lane partials: lane ``L`` ends up with
    sum ``L // (64 / n)`` (n - 1 exchanges for n values). Only the summation order differs from a
    per-value butterfly."""
    vals, off = list(parts), WAVE // 2
    while len(vals) > 1:
        half = len(vals) // 2
        upper = _cmp(arith.CmpIPredicate.ne, _and(lane_i32, _ci32(off)), _ci32(0))
        idx = _xor_idx(lane_i32, off)
        nxt = []
        for k in range(half):
            lo, hi = vals[k], vals[k + half]
            nxt.append(_fadd(_sel(upper, hi, lo), _shuffle(_sel(upper, lo, hi), idx)))
        vals, off = nxt, off // 2
    v = vals[0]
    while off >= 1:
        v = _fadd(v, _shuffle(v, _xor_idx(lane_i32, off)))
        off //= 2
    return v


# --- workspace (agent-coherent) ------------------------------------------------

def _ws_ld4(wsb, off_i32):
    """Four fp32 of ``ws`` at byte ``off`` (16-byte aligned) as other blocks' coherent stores left them."""
    vec = d.load_handoff(wsb, _i64_of(off_i32), 16, d.AGENT)
    return [_f32_of(llvm.ExtractElementOp(vec, _ci32(i)).result) for i in range(4)]


def _ws_ld1(wsb, off_i32):
    return _f32_of(d.load_coherent(d.addr(wsb, _i64_of(off_i32)), 4, d.AGENT))


def _ws_st4(wsb, off_i32, vals):
    vec = llvm.UndefOp(_v4i32()).result
    for i, x in enumerate(vals):
        vec = llvm.InsertElementOp(vec, _bits(x), _ci32(i)).result
    d.store_handoff(wsb, _i64_of(off_i32), vec, d.AGENT)


def _ws_st1(wsb, off_i32, v_f32):
    d.store_coherent(d.addr(wsb, _i64_of(off_i32)), _bits(v_f32), d.AGENT)


def _ws_set(wsb, off, v_i32):
    d.store_coherent(d.addr(wsb, d.c_i64(0) if off is None else _i64_of(off)), v_i32, d.AGENT)


def _arrive(wsb, off_i32):
    """Add 1 to the i32 counter at ``ws + off`` (agent scope); the count before."""
    return llvm.AtomicRMWOp(llvm.AtomicBinOp.add, d._ptr(d.addr(wsb, _i64_of(off_i32))), _ci32(1),
                            llvm.AtomicOrdering.monotonic, syncscope=d.AGENT, alignment=4).result


def _spin_until(wsb, off_i32, want_i32):
    """Poll the i32 at ``ws + off`` until it equals ``want`` (a bounded wait: trap after SPIN_TICKS)."""
    a = d.addr(wsb, _i64_of(off_i32))
    deadline = d.deadline_after(SPIN_TICKS)
    init = d.load_coherent(a, 4, d.AGENT)
    loop = scf.WhileOp([_i32()], [init])
    before = ir.Block.create_at_start(loop.before, [_i32()])
    after = ir.Block.create_at_start(loop.after, [_i32()])
    with ir.InsertionPoint(before):
        v = before.arguments[0]
        done = _cmp(arith.CmpIPredicate.eq, v, want_i32)
        late = _cmp(arith.CmpIPredicate.uge, d.realtime(), deadline)
        scf.ConditionOp(d.not_(_or(done, late)), [v])
    with ir.InsertionPoint(after):
        d.sleep(1)
        scf.YieldOp([d.load_coherent(a, 4, d.AGENT)])
    with d.when(_cmp(arith.CmpIPredicate.ne, loop.results[0], want_i32)):
        d.abort_launch()
    d.fence_acquire(d.WORKGROUP)


# --- the stage device function ----------------------------------------------

def stage_mla_decode(ctx, io, *, tid, bid, n_blocks, port_q_nope, port_q_pe, port_kv_c, port_k_pe, port_out,
                     w_uk, kv_cache, block_table, seq_lens, slot_mapping, ws, w_uv=None, k_scale=None,
                     port_idx=None, width=WIDTH):
    """Emit the MLA decode IR at the current insertion point of a ``@flyc.kernel`` body.

    ``port_*`` are this rank's hand-off port base addresses (bf16; ``port_idx``, only with
    ``KV_SELECT`` "index_list", the int32 index list); ``w_uk`` / ``w_uv`` (bf16
    weights), ``kv_cache``, ``block_table`` (int32), ``seq_lens`` (int32), ``slot_mapping`` (int64),
    ``ws`` (``ws_bytes(width)`` bytes, zero before the first call; every call leaves it zero) and
    (with ``KV_SCALE``) ``k_scale`` (fp32 scalar) are stage arguments. ``tid`` / ``bid`` / ``n_blocks``
    are IR values, ``width`` a Python int.
    """
    a = {"qn": d.as_i64(port_q_nope), "qp": d.as_i64(port_q_pe), "kc": d.as_i64(port_kv_c),
         "kp": d.as_i64(port_k_pe), "ob": d.as_i64(port_out), "wk": d.as_i64(w_uk),
         "wv": d.as_i64(w_uv) if IN_KERNEL else None, "cache": d.as_i64(kv_cache), "bt": d.as_i64(block_table),
         "sl": d.as_i64(seq_lens), "sm": d.as_i64(slot_mapping), "ws": d.as_i64(ws), "ks": None}
    if KV_SCALE == "div":
        a["ks"] = llvm.LoadOp(_f32(), d._ptr(d.addr(d.as_i64(k_scale), d.c_i64(0))), alignment=4).result
    if IDX:
        a["ix"] = d.as_i64(port_idx)
    width = int(width)
    assert width == WIDTH, f"stage rendered for WIDTH {WIDTH}, called with {width} rows"
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    lane = _and(tid_i, _ci32(WAVE - 1))
    wave = _shr(tid_i, 6)
    lds = _lds_base(lds_bytes(width))
    lay = ws_layout(width)

    # The split count, from the rows' lengths, as the backend computes it per step; SPC splits per chunk.
    lens = [llvm.LoadOp(_i32(), d._ptr(d.addr(a["sl"], d.c_i64(r * 4))), alignment=4).result for r in range(width)]
    if IDX:
        lens = [_walk_len(x) for x in lens]                         # index_list: the rule on min(L, N_SEL)
    if SPLIT_WORK:
        mx = lens[0]
        for x in lens[1:]:
            mx = arith.MaxSIOp(mx, x).result
        want = arith.MaxSIOp(arith.DivSIOp(mx, _ci32(SPLIT_WORK)).result, _ci32(1)).result
        n_split = _ci32(1)
        for _ in range(max(1, int(SPLITS_MAX).bit_length())):         # next power of two >= want
            lt = _cmp(arith.CmpIPredicate.slt, n_split, want)
            n_split = _sel(lt, _shl(n_split, 1), n_split)
        n_split = arith.MinSIOp(n_split, _ci32(SPLITS_MAX)).result
    else:
        n_split = _ci32(SPLITS_MAX)
    spc = _cdiv(n_split, _ci32(NC))
    env = dict(a, lane=lane, wave=wave, tid=tid_i, lds=lds, lay=lay, width=width, n_split=n_split, spc=spc,
               zero_idx=zero_idx, one_idx=one_idx)

    # Tasks owned by this block: ceil((TASKS - bid) / n_blocks), clamped at 0; in increasing order.
    rem = arith.MaxSIOp(arith.SubIOp(_ci32(TASKS), bid_i).result, _ci32(0)).result
    cnt = _cdiv(rem, nb_i)
    task_loop = scf.ForOp(zero_idx, _to_idx(cnt), one_idx)
    with ir.InsertionPoint(task_loop.body):
        task = arith.AddIOp(bid_i, _mul(_iv(task_loop), nb_i)).result
        is_a = _cmp(arith.CmpIPredicate.slt, task, _ci32(TA))
        is_b = _and(d.not_(is_a), _cmp(arith.CmpIPredicate.slt, task, _ci32(TB)))
        is_c = _cmp(arith.CmpIPredicate.sge, task, _ci32(TB))
        with d.when(is_a):
            _absorb_task(io, env, task)
        with d.when(is_b):
            _attn_task(io, env, arith.SubIOp(task, _ci32(TA)).result)
        with d.when(is_c):
            _finish_task(io, env, arith.SubIOp(task, _ci32(TB)).result)
        scf.YieldOp([])


def _row_len(env, r_i32):
    return llvm.LoadOp(_i32(), d._ptr(d.addr(env["sl"], _i64_of(_rmul(r_i32, 4)))), alignment=4).result


def _walk_len(L):
    """The length of a row's walk: ``L`` positions, or with an index list its first ``min(L, N_SEL)``
    entries (the backend's per-row count of attended entries)."""
    return arith.MinSIOp(L, _ci32(N_SEL)).result if IDX else L


def _row_splits(env, L):
    """(split length, splits in use) of a row of ``L`` positions: ceil(L / n) positions per split."""
    split_len = arith.MaxSIOp(_cdiv(L, env["n_split"]), _ci32(1)).result
    return split_len, _cdiv(L, split_len)


# --- 1. absorb ------------------------------------------------------------------

def _absorb_task(io, env, h):
    """q_lat[r, h] for every row into ws (fp32, Q_LAT_FMT-rounded), then the head's flag; head 0 also
    writes the current tokens into the cache.

    Thread t owns the 8 contiguous latent dims of group t % DG (DG = LATENT / 8) and the nope rows
    p = t // DG + NSUB * i: its W_UK[h, p, dims] loads (16 bytes when the latent stride is 1) are all
    issued at once, its partial sums over those rows go through LDS and the NSUB partials of a dim are
    added in a fixed order. Only the fp32 summation order of the absorb differs from a sequential one."""
    tid, lds, width, wsb = env["tid"], env["lds"], env["width"], env["ws"]
    ks = env["ks"]
    io.wait("port_q_nope", h)

    # the fold write: task 0, every row with a slot (padding rows have slot < 0)
    with d.when(_cmp(arith.CmpIPredicate.eq, h, _ci32(0))):
        io.wait_all("port_kv_c", THREADS)
        io.wait_all("port_k_pe", THREADS)
        for r in range(width):
            slot = llvm.LoadOp(_i64(), d._ptr(d.addr(env["sm"], d.c_i64(8 * r))), alignment=8).result
            with d.when(_cmp(arith.CmpIPredicate.sge, slot, d.c_i64(0))):
                wbase = _add(_mul64(arith.DivUIOp(slot, d.c_i64(BLOCK_SIZE)).result, PAGE_BYTES),
                             _mul64(arith.RemUIOp(slot, d.c_i64(BLOCK_SIZE)).result, POS_BYTES))
                for n, src, off in ((LATENT, env["kc"], 0), (ROPE, env["kp"], ROPE_BYTES)):
                    for i in range(-(-n // THREADS)):
                        x = arith.AddIOp(tid, _ci32(i * THREADS)).result if i else tid
                        with d.when(_cmp(arith.CmpIPredicate.slt, x, _ci32(n))):
                            b = _cache_bits(_load_port(io, src, _i64_of(_rmul(_add(_ci32(r * n), x), 2))), ks)
                            io.store(env["cache"], _add(wbase, _mul64(_i64_of(x), ESIZE), d.c_i64(off)), b)

    # q_nope rows of head h -> LDS (fp32), after the previous task's last LDS reads
    for r in range(width):
        for i in range(-(-NOPE // THREADS)):
            p = arith.AddIOp(tid, _ci32(i * THREADS)).result if i else tid
            with d.when(_cmp(arith.CmpIPredicate.slt, p, _ci32(NOPE))):
                qv = _load_port(io, env["qn"], _i64_of(_rmul(_add(_rmul(_add(_ci32(r * N_HEADS), h), NOPE), p), 2)))
                _lds_st(lds, _rmul(_add(_ci32(r * NOPE), p), 4), [qv])
    gpu.barrier()

    _, _, _, ql_off, _, _ = env["lay"]
    wk_head = _mul64(_i64_of(h), WUK_HEAD_STRIDE * 2)
    red = 4 * width * NOPE                               # LDS: the partial sums after the q_nope rows
    for gi in range(AB_GPT):
        grp = arith.AddIOp(tid, _ci32(gi * THREADS)).result if gi else tid
        dg = arith.RemUIOp(grp, _ci32(AB_DG)).result if AB_NSUB > 1 else grp
        sub = arith.DivUIOp(grp, _ci32(AB_DG)).result if AB_NSUB > 1 else _ci32(0)
        g_ok = _cmp(arith.CmpIPredicate.slt, grp, _ci32(AB_DG * AB_NSUB))
        dgc = _sel(g_ok, dg, _ci32(0))
        subc = _sel(g_ok, sub, _ci32(0))
        dbase = _add(wk_head, _mul64(_i64_of(_rmul(dgc, 8)), WUK_LAT_STRIDE * 2))
        # this thread's W_UK rows, AB_BATCH per loop iteration (the batch's loads all in flight, kept as
        # raw words until their FMAs; a loop, so the next batch is not hoisted next to this one)
        nb = -(-AB_ROWS // AB_BATCH)
        bl = scf.ForOp(env["zero_idx"], _c_idx(nb), env["one_idx"], iter_args=[_cf32(0.0)] * (8 * width))
        with ir.InsertionPoint(bl.body):
            accs = [list(bl.inner_iter_args[8 * r:8 * r + 8]) for r in range(width)]
            i0 = _rmul(_iv(bl), AB_BATCH)
            wrows = []
            for i in range(AB_BATCH):
                p = _add(subc, _rmul(_add(i0, _ci32(i)), AB_NSUB))
                p_ok = _cmp(arith.CmpIPredicate.slt, p, _ci32(NOPE))
                pc = _sel(p_ok, p, _ci32(0))
                off = _add(dbase, _mul64(_i64_of(pc), WUK_NOPE_STRIDE * 2))
                if AB_VEC:
                    raw = _load_words(env["wk"], off, 16, 16)
                else:
                    raw = [arith.ExtUIOp(_i32(), llvm.LoadOp(_i16(), d._ptr(d.addr(env["wk"], _add(
                        off, d.c_i64(e * WUK_LAT_STRIDE * 2)))), alignment=2).result).result for e in range(8)]
                wrows.append((p_ok, pc, raw))
            for p_ok, pc, raw in wrows:
                if AB_VEC:
                    vals = []
                    for w in raw:
                        vals += [_f32_of(_shl(w, 16)), _f32_of(_and(w, _ci32(-65536)))]
                else:
                    vals = [_f32_of(_shl(w, 16)) for w in raw]
                for r in range(width):
                    qv = _sel(p_ok, _lds_ld1(lds, _rmul(_add(_ci32(r * NOPE), pc), 4)), _cf32(0.0))
                    accs[r] = [math.FmaOp(qv, vals[e], accs[r][e]).result for e in range(8)]
            scf.YieldOp([x for row in accs for x in row])
        accs = [list(bl.results[8 * r:8 * r + 8]) for r in range(width)]
        with d.when(g_ok):
            for r in range(width):
                at = _add(_ci32(red), _rmul(_add(_rmul(_add(_rmul(subc, width), _ci32(r)), LATENT), _rmul(dgc, 8)), 4))
                _lds_st(lds, at, accs[r][:4])
                _lds_st(lds, _add(at, _ci32(16)), accs[r][4:])
    gpu.barrier()
    # the NSUB partials of every (row, dim), in order -> Q_LAT_FMT -> ws
    for i in range(-(-(width * LATENT) // THREADS)):
        x = arith.AddIOp(tid, _ci32(i * THREADS)).result if i else tid
        with d.when(_cmp(arith.CmpIPredicate.slt, x, _ci32(width * LATENT))):
            tot = None
            for s in range(AB_NSUB):
                v = _lds_ld1(lds, _add(_ci32(red + 4 * s * width * LATENT), _rmul(x, 4)))
                tot = v if tot is None else _fadd(tot, v)
            r_ = arith.DivUIOp(x, _ci32(LATENT)).result
            l_ = arith.RemUIOp(x, _ci32(LATENT)).result
            _ws_st1(wsb, _add(_ci32(ql_off), _rmul(_add(_rmul(_add(_rmul(r_, N_HEADS), h), LATENT), l_), 4)),
                    _round(tot, Q_LAT_FMT))
    d.drain()
    gpu.barrier()                       # also: the next task may rewrite the LDS rows
    with d.when(_cmp(arith.CmpIPredicate.eq, tid, _ci32(0))):
        _ws_set(wsb, _rmul(h, 4), _ci32(1))


# --- 2. attention over one chunk of splits, one head group ------------------------

def _attn_task(io, env, tb):
    """Row ``r`` x head group ``g`` x chunk ``c`` (``tb = (c * WIDTH + r) * NG + g``): the chunk's splits
    of the row, their combined (m, den, acc) per head into ws, then the group's counter (every task
    counts in, with work or without)."""
    wsb = env["ws"]
    _, cnt_off, _, _, _, _ = env["lay"]
    width = env["width"]
    g = arith.RemUIOp(tb, _ci32(NG)).result if NG > 1 else _ci32(0)
    rc = arith.DivUIOp(tb, _ci32(NG)).result if NG > 1 else tb
    r = arith.RemUIOp(rc, _ci32(width)).result if width > 1 else _ci32(0)
    c = arith.DivUIOp(rc, _ci32(width)).result if width > 1 else rc
    h0 = _rmul(g, HG)
    s_first = _mul(c, env["spc"])
    L = _row_len(env, r)
    NE = _walk_len(L)                                   # the walk: positions, or index-list entries
    split_len, n_used = _row_splits(env, NE)
    used = _cmp(arith.CmpIPredicate.slt, s_first, n_used)

    for hh in range(HG):
        io.wait("port_q_pe", arith.AddIOp(h0, _ci32(hh)).result)
    io.wait_all("port_kv_c", THREADS)
    io.wait_all("port_k_pe", THREADS)
    # --- index hand-off waits (params.fill drops this block unless KV_SELECT is "index_list") ---
    if IDX:
        io.wait_all("port_idx", THREADS)
    # --- end of index hand-off waits ---
    with d.when(used):
        _attn_row(io, env, r=r, L=NE, split_len=split_len, n_used=n_used, s_first=s_first, g=g, c=c, h0=h0,
                  Lpos=L if IDX else None)
    d.drain()
    gpu.barrier()
    with d.when(_cmp(arith.CmpIPredicate.eq, env["tid"], _ci32(0))):
        _arrive(wsb, _add(_ci32(cnt_off), _rmul(g, 4)))


def _cvt_words(words, ks):
    """Cache words (memory order) of 2 n elements -> the staged form: C_PARTS == 1: n i32 words of two
    bf16 operand values each (the exact read-back as bf16); C_PARTS == 3: the words themselves."""
    if RAW_BF16 or C_PARTS != 1:
        return list(words)
    res = []
    for w in words:                                     # fp8: four elements per word
        vals = []
        for hi in (False, True):
            pr = rocdl.cvt_pk_f32_fp8(ir.VectorType.get([2], _f32()), w, hi)
            vals += [llvm.ExtractElementOp(pr, _ci32(i)).result for i in range(2)]
        if ks is not None:
            vals = [_fmul(v, ks) for v in vals]
        if KV_READ_FMT == "bf16" and ks is not None:
            # round to nearest even on the f32 bits (the values are finite): bits + 0x7FFF + lsb
            bits = []
            for v in vals:
                b = _bits(v)
                bits.append(_add(b, _ci32(0x7FFF), _and(_shr(b, 16), _ci32(1))))
        else:
            bits = [_bits(v) for v in vals]             # an fp8 value is a bf16 value: exact
        res.append(rocdl.perm_b32(bits[1], bits[0], _ci32(0x07060302)))
        res.append(rocdl.perm_b32(bits[3], bits[2], _ci32(0x07060302)))
    return res


def _raw_vals(words, e0, n, ks):
    """Read-back f32 of ``n`` raw cache elements from element ``e0`` of ``words`` (C_PARTS 3 path)."""
    return [_elem(words, e0 + e, ks) for e in range(n)]


def _attn_row(io, env, *, r, L, split_len, n_used, s_first, g, c, h0, Lpos=None):
    """Row ``r``, head group ``g`` (heads ``h0 ..``), the splits ``s_first ..`` of chunk ``c``: their
    rounds as one flat, software-pipelined sequence (the block-table entries two rounds ahead, the cache
    words one round ahead; the first ones go out before the wait for the absorbed query), each split's
    (m, den, acc) combined into the chunk's in order, the chunk partial into ws.

    ``L`` is the walk's length: positions, or (``IDX``, then ``Lpos`` is the row's length) index-list
    entries; with an index list a round's entries carry their raw list values alongside the pages (two
    rounds ahead, the list entry then its block-table entry) and the cache words (one round ahead)."""
    lane, wave, wsb, lds = env["lane"], env["wave"], env["ws"], env["lds"]
    ks = env["ks"]
    _, _, _, ql_off, part_off, _ = env["lay"]
    zero_idx, one_idx = env["zero_idx"], env["one_idx"]
    col = _and(lane, _ci32(MB - 1))                     # MFMA column (head) / row (position, dim) index
    qd = _shr(lane, 4)                                  # lane group: K quarter / P V position quad
    colh = arith.MinUIOp(col, _ci32(HG - 1)).result     # the column's head (padding columns reuse one)
    col_ok = _cmp(arith.CmpIPredicate.ult, col, _ci32(HG))
    head = arith.AddIOp(h0, colh).result
    slot = llvm.LoadOp(_i64(), d._ptr(d.addr(env["sm"], _i64_of(_rmul(r, 8)))), alignment=8).result
    fold = _cmp(arith.CmpIPredicate.sge, slot, d.c_i64(0))
    last = arith.SubIOp(L if Lpos is None else Lpos, _ci32(1)).result

    # this lane's spans: score lane -- latent dims lat_q .. + KQ and its rope steps; P V lane -- the staged
    # dims (col) * NMB .. of the wave's span
    lat_q = _add(_rmul(wave, LW), _rmul(qd, KQ))
    rks = [_add(_rmul(wave, RKPW), _ci32(i)) for i in range(RKPW)]
    rk_ok = [_cmp(arith.CmpIPredicate.slt, k, _ci32(RKS)) for k in rks]
    rope_q = [_add(_rmul(_sel(o, k, _ci32(0)), MB), _rmul(qd, 4)) for k, o in zip(rks, rk_ok)]
    ks_base = _add(_ci32(KS_OFF), _rmul(wave, RP * ROWB))           # this wave's staged rows
    NQW, NRW = KQ * ESIZE // 4, ESIZE                   # words per block: latent span, one rope step
    BW = NQW + RKPW * NRW

    # the flat round sequence: R rounds per full split, the row's last split possibly fewer
    s_last = arith.MinSIOp(arith.AddIOp(s_first, env["spc"]).result, n_used).result
    R = _cdiv(split_len, _ci32(RP))
    last_len = arith.SubIOp(L, _mul(arith.SubIOp(n_used, _ci32(1)).result, split_len)).result
    has_last = _cmp(arith.CmpIPredicate.eq, s_last, n_used)
    total = _add(_mul(arith.SubIOp(s_last, s_first).result, R),
                 _sel(has_last, arith.SubIOp(_cdiv(last_len, _ci32(RP)), R).result, _ci32(0)))

    def where(f):
        """(split start, split end, round in split) of flat round ``f`` (clamped to the last round)."""
        f = arith.MinSIOp(f, arith.SubIOp(total, _ci32(1)).result).result
        s = _add(s_first, arith.DivUIOp(f, R).result)
        start = _mul(s, split_len)
        return start, arith.MinSIOp(_add(start, split_len), L).result, arith.RemUIOp(f, R).result

    def positions(start, end, k):
        """Round ``k``'s score-lane positions, clamped into the split: [(pos, posc)] per block."""
        res = []
        for b in range(NBR):
            pos = _add(start, _rmul(k, RP), _ci32(b * MB), col)
            res.append((pos, _sel(_cmp(arith.CmpIPredicate.slt, pos, end), pos, start)))
        return res

    def pages(f):
        start, end, k = where(f)
        return [llvm.LoadOp(_i32(), d._ptr(d.addr(env["bt"], _i64_of(_rmul(
            _add(_rmul(r, BT_STRIDE), arith.DivUIOp(pc, _ci32(BLOCK_SIZE)).result), 4)))), alignment=4).result
            for _, pc in positions(start, end, k)]

    def phys(ph):
        """An index-list entry's raw value -> (attended: inside [0, Lpos), the position clamped to 0 if not)."""
        ok = _and(_cmp(arith.CmpIPredicate.sge, ph, _ci32(0)), _cmp(arith.CmpIPredicate.slt, ph, Lpos))
        return ok, _sel(ok, ph, _ci32(0))

    if IDX:
        def pages(f):
            """Round ``f``'s block-table entries of the score lanes' list entries, then the raw entries."""
            start, end, k = where(f)
            phs = [d._raw(io.load(env["ix"], _i64_of(_rmul(_add(_rmul(r, N_SEL), pc), 4)), 4))
                   for _, pc in positions(start, end, k)]
            pgs = [llvm.LoadOp(_i32(), d._ptr(d.addr(env["bt"], _i64_of(_rmul(
                _add(_rmul(r, BT_STRIDE), arith.DivUIOp(phys(ph)[1], _ci32(BLOCK_SIZE)).result), 4)))),
                alignment=4).result for ph in phs]
            return pgs + phs

    def fetch(f, pgs, phs=None):
        """Flat round ``f``'s cache words of the score lanes (latent span + rope steps per block); with an
        index list ``phs`` holds the round's raw list entries (the in-page offset is the entry's)."""
        start, end, k = where(f)
        res = []
        for b, ((_, pc), page) in enumerate(zip(positions(start, end, k), pgs)):
            if phs is not None:
                pc = phys(phs[b])[1]
            base = _add(_mul64(_i64_of(page), PAGE_BYTES),
                        _mul64(_i64_of(arith.RemUIOp(pc, _ci32(BLOCK_SIZE)).result), POS_BYTES))
            res += _load_words(env["cache"], _add(base, _mul64(_i64_of(lat_q), ESIZE)), KQ * ESIZE, QALIGN)
            for rq in rope_q:
                res += _load_words(env["cache"], _add(base, d.c_i64(ROPE_BYTES), _mul64(_i64_of(rq), ESIZE)),
                                   4 * ESIZE, RALIGN)
        return res

    def cur_words(dim0, n, src, rowlen):
        """The current token's cache words of ``n`` dims from ``dim0``: the bits the write stores."""
        bits = [_cache_bits(_load_port(io, src, _i64_of(_rmul(_add(_rmul(r, rowlen), dim0, _ci32(e)), 2))), ks)
                for e in range(n)]
        return _pack_elems(bits, ESIZE)

    # the cache side does not depend on the absorb: its first loads go out before the wait
    pg1 = pages(_ci32(1))
    if IDX:
        p0 = pages(_ci32(0))
        ph0 = p0[NBR:]
        w0 = fetch(_ci32(0), p0[:NBR], ph0) + ph0       # the round's words, then its raw list entries
    else:
        w0 = fetch(_ci32(0), pages(_ci32(0)))
    # the current token's cache words of this (wave, quarter)'s spans -> LDS (lane col 0 forms them; the
    # wave reads its own entries back in the round that holds position L - 1)
    cur_at = _add(_ci32(CUR_OFF), _rmul(_add(_rmul(wave, 4), qd), BW * 4))
    with d.when(_and(fold, _cmp(arith.CmpIPredicate.eq, col, _ci32(0)))):
        cw = cur_words(lat_q, KQ, env["kc"], LATENT)
        for rq in rope_q:
            cw += cur_words(rq, 4, env["kp"], ROPE)
        for i, x in enumerate(cw):
            llvm.StoreOp(x, _lds_ptr(lds, _add(cur_at, _ci32(4 * i))), alignment=4)

    # the query operands of the row: q_lat from ws (fp32 -> Q_PARTS bf16 parts, once the group's absorb
    # tasks have flagged it), q_pe from the port
    _spin_flags(wsb, h0, lane)
    qbase = _add(_ci32(ql_off), _rmul(_add(_rmul(r, N_HEADS), head), LATENT * 4), _rmul(lat_q, 4))
    qv = []
    for k4 in range(KQ // 4):
        qv += _ws_ld4(wsb, _add(qbase, _ci32(16 * k4)))
    qv = [_sel(col_ok, x, _cf32(0.0)) for x in qv]
    # one bf16 query: the packed operands for the whole row; fp32 (three parts): split per use instead
    # (the 3 x NKS operands would not fit next to the round's registers)
    qops = [[_pack16(p) for p in _parts(qv[4 * j:4 * j + 4], Q_PARTS)] for j in range(NKS)] if Q_PARTS == 1 else None

    def q_ops(j):
        return qops[j] if qops is not None else [_pack16(p) for p in _parts(qv[4 * j:4 * j + 4], Q_PARTS)]
    rops = []
    for rq, ok in zip(rope_q, rk_ok):
        w = io.load(env["qp"], _i64_of(_rmul(_add(_rmul(_add(_rmul(r, N_HEADS), head), ROPE), rq), 2)), 8)
        w = arith.SelectOp(_and(ok, col_ok), d._raw(w), d.c_i64(0)).result
        rops.append(llvm.BitcastOp(_v4i16(), w).result)

    def with_cur(words, start, end, k):
        """``words`` with the current token's bits at position L - 1 (only the round that holds it, a
        uniform branch: the bits are formed there, not kept across rounds)."""
        rs = _add(start, _rmul(k, RP))
        has = _and(_and(fold, _cmp(arith.CmpIPredicate.sle, rs, last)),
                   _cmp(arith.CmpIPredicate.slt, last, arith.MinSIOp(_add(rs, _ci32(RP)), end).result))
        op = scf.IfOp(has, [x.type for x in words], has_else=True)
        with ir.InsertionPoint(op.then_block):
            cw = [llvm.LoadOp(_i32(), _lds_ptr(lds, _add(cur_at, _ci32(4 * i))), alignment=4).result
                  for i in range(BW)]
            cq = cw[:NQW]
            cr = [cw[NQW + i * NRW:NQW + (i + 1) * NRW] for i in range(RKPW)]
            res = []
            for b, (_, pc) in enumerate(positions(start, end, k)):
                cur = _cmp(arith.CmpIPredicate.eq, pc, last)
                bw = words[b * BW:(b + 1) * BW]
                res += [_sel(cur, x, y) for x, y in zip(cq, bw[:NQW])]
                for i, cw in enumerate(cr):
                    res += [_sel(cur, x, y) for x, y in zip(cw, bw[NQW + i * NRW:NQW + (i + 1) * NRW])]
            scf.YieldOp(res)
        with ir.InsertionPoint(op.else_block):
            scf.YieldOp(list(words))
        return list(op.results)

    def with_cur_idx(words, start, end, k, phs):
        """``with_cur`` for an index list: the current token's bits replace the words of the score lanes
        whose entry names position L - 1 (only in a round that has such an entry, a uniform branch)."""
        curs = [_cmp(arith.CmpIPredicate.eq, ph, last) for ph in phs]
        anyc = curs[0]
        for x in curs[1:]:
            anyc = _or(anyc, x)
        has = _and(fold, _cmp(arith.CmpIPredicate.ne, rocdl.ballot(_i64(), anyc), d.c_i64(0)))
        op = scf.IfOp(has, [x.type for x in words], has_else=True)
        with ir.InsertionPoint(op.then_block):
            cw = [llvm.LoadOp(_i32(), _lds_ptr(lds, _add(cur_at, _ci32(4 * i))), alignment=4).result
                  for i in range(BW)]
            cq = cw[:NQW]
            cr = [cw[NQW + i * NRW:NQW + (i + 1) * NRW] for i in range(RKPW)]
            res = []
            for b, cur in enumerate(curs):
                bw = words[b * BW:(b + 1) * BW]
                res += [_sel(cur, x, y) for x, y in zip(cq, bw[:NQW])]
                for i, cwi in enumerate(cr):
                    res += [_sel(cur, x, y) for x, y in zip(cwi, bw[NQW + i * NRW:NQW + (i + 1) * NRW])]
            scf.YieldOp(res)
        with ir.InsertionPoint(op.else_block):
            scf.YieldOp(list(words))
        return list(op.results)

    def combine(gm, gden, gacc, sm, sden, sacc):
        """A finished split's state joins the chunk's: onto the larger max, in split order. With an index
        list a split may have attended nothing (all its entries -1): two empty states stay empty (no NaN)."""
        gnm = _fmax(gm, sm)
        gw = _fexp(arith.SubFOp(gm, gnm).result)
        sw = _fexp(arith.SubFOp(sm, gnm).result)
        if IDX:
            seen = _cmp_f(gnm)
            gw, sw = _sel(seen, gw, _cf32(0.0)), _sel(seen, sw, _cf32(0.0))
        return ([gnm, _fadd(_fmul(gden, gw), _fmul(sden, sw))]
                + [arith.AddFOp(_vscale(x, gw), _vscale(y, sw)).result for x, y in zip(gacc, sacc)])

    ninf = _cf32(NINF)
    NST = 2 + NMB
    rl = scf.ForOp(zero_idx, _to_idx(total), one_idx,
                   iter_args=([ninf, _cf32(0.0)] + [_zero4()] * NMB) * 2 + pg1 + w0)
    with ir.InsertionPoint(rl.body):
        st = list(rl.inner_iter_args)
        gst, sst = st[:NST], st[NST:2 * NST]
        if IDX:
            # next round: pages, raw entries; this round: words, raw entries
            pgn, phn = st[2 * NST:2 * NST + NBR], st[2 * NST + NBR:2 * NST + 2 * NBR]
            words, phc = st[2 * NST + 2 * NBR:-NBR], st[-NBR:]
        else:
            pgn, words = st[2 * NST:2 * NST + NBR], st[2 * NST + NBR:]
        f = _iv(rl)
        start, end, k = where(f)
        # a new split: the previous one's state joins the chunk's, the split restarts at -inf / 0
        newsplit = _and(_cmp(arith.CmpIPredicate.eq, k, _ci32(0)), _cmp(arith.CmpIPredicate.sgt, f, _ci32(0)))
        op = scf.IfOp(newsplit, [x.type for x in gst + sst], has_else=True)
        with ir.InsertionPoint(op.then_block):
            scf.YieldOp(combine(gst[0], gst[1], gst[2:], sst[0], sst[1], sst[2:])
                        + [ninf, _cf32(0.0)] + [_zero4()] * NMB)
        with ir.InsertionPoint(op.else_block):
            scf.YieldOp(gst + sst)
        gst, sst = list(op.results[:NST]), list(op.results[NST:])
        m, den, acc = sst[0], sst[1], sst[2:]
        pg2 = pages(_add(f, _ci32(2)))
        rstart = _add(start, _rmul(k, RP))
        words = with_cur_idx(words, start, end, k, phc) if IDX else with_cur(words, start, end, k)

        # convert once; stage this wave's latent span of the round for P V (wave-private rows)
        sparts = []
        for b in range(NBR):
            bw = words[b * BW:(b + 1) * BW]
            kst = _cvt_words(bw[:NQW], ks)
            row = _add(ks_base, _rmul(_add(_ci32(b * MB), col), ROWB), _rmul(qd, KQ * SEB))
            for o in range(0, len(kst), 4):
                n = min(4, len(kst) - o)
                if n == 1:
                    vec = kst[o]
                else:
                    vec = llvm.UndefOp(ir.VectorType.get([n], _i32())).result
                    for i in range(n):
                        vec = llvm.InsertElementOp(vec, kst[o + i], _ci32(i)).result
                llvm.StoreOp(vec, _lds_ptr(lds, _add(row, _ci32(4 * o))), alignment=4 * n)
            # two accumulation chains per block (even / odd steps): half the dependent MFMA latency
            chains = [_zero4(), _zero4()]
            steps = []
            for j in range(NKS):
                if C_PARTS == 1:
                    aops = [_pack_words(kst[2 * j], kst[2 * j + 1])]
                else:
                    aops = [_pack16(p) for p in _parts(_raw_vals(bw[:NQW], 4 * j, 4, ks), C_PARTS)]
                steps.append((aops, q_ops(j)))
            for i in range(RKPW):
                rw = bw[NQW + i * NRW:NQW + (i + 1) * NRW]
                if C_PARTS == 1:
                    rst = _cvt_words(rw, ks)
                    aops = [_pack_words(rst[0], rst[1])]
                else:
                    aops = [_pack16(p) for p in _parts(_raw_vals(rw, 0, 4, ks), C_PARTS)]
                steps.append((aops, [rops[i]]))
            for si, (aops, bops) in enumerate(steps):
                for ao in aops:
                    for bo in bops:
                        chains[si % 2] = _mfma(ao, bo, chains[si % 2])
                if C_PARTS * Q_PARTS > 1:
                    rocdl.sched_barrier(0)              # keep the parts of one step from piling up
            sparts.append(arith.AddFOp(chains[0], chains[1]).result)
        # the next round's cache words go out now: this round's are consumed, the P V part hides them
        wn = fetch(_add(f, _ci32(1)), pgn, phn) + phn if IDX else fetch(_add(f, _ci32(1)), pgn)
        # sum the waves' partial scores through LDS (fixed wave order -> the same scores in every wave);
        # double-buffered by round parity when it fits: one CTA barrier per round
        buf = _rmul(_and(f, _ci32(1)), SC_BUF) if NSB == 2 else _ci32(0)
        for b in range(NBR):
            _lds_st(lds, _add(buf, _rmul(_add(_rmul(_add(_rmul(wave, NBR), _ci32(b)), WAVE), lane), 16)),
                    _ext4(sparts[b]))
        gpu.barrier()
        S = []
        for b in range(NBR):
            tot = None
            for w in range(NW):
                v = _lds_ld4(lds, _add(buf, _rmul(_add(_ci32((w * NBR + b) * WAVE), lane), 16)))
                tot = v if tot is None else [_fadd(x, y) for x, y in zip(tot, v)]
            S.append([_fmul(x, _cf32(SCALE)) for x in tot])
        if NSB == 1:
            gpu.barrier()
        okp = [[_cmp(arith.CmpIPredicate.slt, _add(rstart, _ci32(b * MB + i), _rmul(qd, 4)), end)
                for i in range(4)] for b in range(NBR)]
        if IDX:
            # an entry outside [0, Lpos) attends nothing: the score lane of entry b * 16 + 4 qd + i (lane
            # 4 qd + i) holds its list value
            for b in range(NBR):
                okv = arith.ExtUIOp(_i32(), phys(phc[b])[0]).result
                for i in range(4):
                    got = d._raw(rocdl.ds_bpermute(_i32(), _shl(_add(_rmul(qd, 4), _ci32(i)), 2), okv))
                    okp[b][i] = _and(okp[b][i], _cmp(arith.CmpIPredicate.ne, got, _ci32(0)))

        # tiles in order: running max, P, denominator, P V (V from the staged rows)
        for t in range(TPR):
            blks = range(t * BPT, (t + 1) * BPT)
            tmax = ninf
            for b in blks:
                for i in range(4):
                    tmax = _sel(okp[b][i], _fmax(tmax, S[b][i]), tmax)
            tmax = _quad(tmax, lane, _fmax)
            m_new = _fmax(m, tmax)
            alpha = _fexp(arith.SubFOp(m, m_new).result)
            if IDX:
                # nothing attended yet in this split (all entries so far -1): keep the empty state
                alpha = _sel(_cmp_f(m_new), alpha, _cf32(1.0))
            den = _fmul(den, alpha)
            acc = _scale_if(acc, alpha)
            for b in blks:
                ps = [_sel(okp[b][i], _fexp(arith.SubFOp(S[b][i], m_new).result), _cf32(0.0)) for i in range(4)]
                for x in ps:
                    den = _fadd(den, x)
                pops = [_pack16(p) for p in _parts([_round(x, P_FMT) for x in ps], P_PARTS)]
                rows = []
                for i in range(4):
                    roff = _add(ks_base, _rmul(_add(_ci32(b * MB + i), _rmul(qd, 4)), ROWB), _rmul(col, NMB * SEB))
                    rows.append(_lds_words(lds, roff, NMB * SEB))
                for j in range(NMB):
                    if C_PARTS == 1:
                        sel = _ci32(0x05040100 if j % 2 == 0 else 0x07060302)
                        vops = [llvm.BitcastOp(_v4i16(), _i64_pair(
                            rocdl.perm_b32(rows[1][j // 2], rows[0][j // 2], sel),
                            rocdl.perm_b32(rows[3][j // 2], rows[2][j // 2], sel))).result]
                    else:
                        vops = [_pack16(p) for p in _parts([_elem(rows[i], j, ks) for i in range(4)], C_PARTS)]
                    for vo in vops:
                        for po in pops:
                            acc[j] = _mfma(vo, po, acc[j])
                    if C_PARTS * P_PARTS > 1:
                        rocdl.sched_barrier(0)
            m = m_new
        scf.YieldOp(gst + [m, den] + acc + pg2 + wn)    # IDX: pg2 = pages + entries, wn = words + entries

    res = list(rl.results)
    gpu.barrier()                       # the next task's first round rewrites the score buffers
    fin = combine(res[0], res[1], res[2:NST], res[NST], res[NST + 1], res[NST + 2:2 * NST])
    gm, gden, gacc = fin[0], fin[1], fin[2:]
    gden = _quad(gden, lane, _fadd)
    # the chunk partial of head h0 + col: (m, den) by wave 0's first lane group, acc by every wave
    prow = _add(_ci32(part_off), _rmul(_add(_rmul(_add(_rmul(r, N_HEADS), head), NC), c), PSTRIDE * 4))
    with d.when(col_ok):
        with d.when(_and(_cmp(arith.CmpIPredicate.eq, wave, _ci32(0)), _cmp(arith.CmpIPredicate.eq, qd, _ci32(0)))):
            _ws_st4(wsb, prow, [gm, gden, _cf32(0.0), _cf32(0.0)])
        for i in range(4):
            dim0 = _add(_rmul(wave, LW), _rmul(_add(_rmul(qd, 4), _ci32(i)), NMB))
            vals = [_ext4(gacc[j])[i] for j in range(NMB)]
            for k4 in range(NMB // 4):
                _ws_st4(wsb, _add(prow, _ci32(16 + 16 * k4), _rmul(dim0, 4)), vals[4 * k4:4 * k4 + 4])


def _spin_flags(wsb, h0, lane):
    """Wait until the absorb flags of heads h0 .. h0 + HG - 1 are all set: lane i polls head i, one
    coherent load per lane per poll (a bounded wait: trap after SPIN_TICKS)."""
    li = arith.MinUIOp(lane, _ci32(HG - 1)).result
    a = d.addr(wsb, _i64_of(_rmul(_add(h0, li), 4)))

    def pending(v):
        return _cmp(arith.CmpIPredicate.ne, rocdl.ballot(_i64(), _cmp(arith.CmpIPredicate.ne, v, _ci32(1))),
                    d.c_i64(0))
    deadline = d.deadline_after(SPIN_TICKS)
    loop = scf.WhileOp([_i32()], [d.load_coherent(a, 4, d.AGENT)])
    before = ir.Block.create_at_start(loop.before, [_i32()])
    after = ir.Block.create_at_start(loop.after, [_i32()])
    with ir.InsertionPoint(before):
        v = before.arguments[0]
        late = _cmp(arith.CmpIPredicate.uge, d.realtime(), deadline)
        scf.ConditionOp(_and(pending(v), d.not_(late)), [v])
    with ir.InsertionPoint(after):
        d.sleep(1)
        scf.YieldOp([d.load_coherent(a, 4, d.AGENT)])
    with d.when(pending(loop.results[0])):
        d.abort_launch()
    d.fence_acquire(d.WORKGROUP)


def _lds_words(lds, off_i32, nbytes):
    """``nbytes`` (4, 8 or 16; aligned) of LDS as i32 words."""
    n = nbytes // 4
    if n == 1:
        return [llvm.LoadOp(_i32(), _lds_ptr(lds, off_i32), alignment=4).result]
    vec = llvm.LoadOp(ir.VectorType.get([n], _i32()), _lds_ptr(lds, off_i32), alignment=nbytes).result
    return [llvm.ExtractElementOp(vec, _ci32(i)).result for i in range(n)]


def _scale_if(acc, alpha):
    """``acc * alpha``, skipped (bit-identical: alpha == 1 exactly) when no column's max moved."""
    moved = rocdl.ballot(_i64(), arith.CmpFOp(arith.CmpFPredicate.UNE, alpha, _cf32(1.0)).result)
    need = _cmp(arith.CmpIPredicate.ne, moved, d.c_i64(0))
    op = scf.IfOp(need, [x.type for x in acc], has_else=True)
    with ir.InsertionPoint(op.then_block):
        scf.YieldOp([_vscale(x, alpha) for x in acc])
    with ir.InsertionPoint(op.else_block):
        scf.YieldOp(list(acc))
    return list(op.results)



# --- 3. finish: combine the chunks, normalise, output ------------------------------

def _finish_task(io, env, h):
    """Head ``h``: once every attention task of its group has counted in, combine each row's chunk
    partials with ``exp(m_c - M)`` weights, normalise, and store ``o_lat`` or apply ``W_UV``; publish the
    head's tiles; reset the flags / counters. The head's ``W_UV`` slice is loaded before the wait."""
    lane, wave, tid, width, wsb, lds = env["lane"], env["wave"], env["tid"], env["width"], env["ws"], env["lds"]
    _, cnt_off, done_off, _, part_off, _ = env["lay"]
    g = arith.DivUIOp(h, _ci32(HG)).result if HG > 1 else h
    lat0 = _rmul(lane, LPL)
    # W_UV does not depend on the attention: its loads go out before the wait (unless the rows' merge
    # state would not fit next to them)
    early = IN_KERNEL and WUV_PREFETCH
    wv_words = _wuv_prefetch(env, h, lat0) if early else None
    _spin_until(wsb, _add(_ci32(cnt_off), _rmul(g, 4)), _ci32(NC * WIDTH))

    # per row: the active chunks; wave w combines chunks w, w + NW, ... onto the larger max (in order,
    # FU chunks' loads in flight per loop iteration), then the waves' states are combined in wave order
    # through LDS -- the backend's stage-2 merge, only the fp32 association differs
    n_act, prow0 = [], []
    for r in range(width):
        _, n_used = _row_splits(env, _walk_len(_row_len(env, _ci32(r))))
        n_act.append(_cdiv(n_used, env["spc"]))
        prow0.append(_add(_ci32(part_off), _rmul(_add(_ci32(r * N_HEADS), h), NC * PSTRIDE * 4)))
    nper = -(-NC // NW)
    fu = max(1, min(FIN_UNROLL // width, nper))
    SW = 2 + LPL                                        # (m, den, acc) per row
    cl = scf.ForOp(env["zero_idx"], _c_idx(-(-nper // fu)), env["one_idx"],
                   iter_args=([_cf32(NINF), _cf32(0.0)] + [_cf32(0.0)] * LPL) * width)
    with ir.InsertionPoint(cl.body):
        st = list(cl.inner_iter_args)
        got = []
        for u in range(fu):
            cc = _add(_rmul(_add(_rmul(_iv(cl), fu), _ci32(u)), NW), wave)
            for r in range(width):
                ok = _cmp(arith.CmpIPredicate.slt, cc, n_act[r])
                pr = _add(prow0[r], _rmul(_sel(ok, cc, _ci32(0)), PSTRIDE * 4))
                md = _ws_ld4(wsb, pr)
                if LPL % 4 == 0:
                    av = []
                    for k4 in range(LPL // 4):
                        av += _ws_ld4(wsb, _add(pr, _ci32(16 + 16 * k4), _rmul(lat0, 4)))
                else:
                    av = [_ws_ld1(wsb, _add(pr, _ci32(16 + 4 * i), _rmul(lat0, 4))) for i in range(LPL)]
                got.append((r, ok, md, av))
        for r, ok, md, av in got:
            s0 = st[r * SW:(r + 1) * SW]
            mc = _sel(ok, md[0], _cf32(NINF))
            nm = _fmax(s0[0], mc)
            gw = _sel(_cmp_f(s0[0]), _fexp(arith.SubFOp(s0[0], nm).result), _cf32(0.0))
            # an index-list chunk may have attended nothing (m -inf): weight 0, also before any other chunk
            cw = _sel(_and(ok, _cmp_f(mc)) if IDX else ok, _fexp(arith.SubFOp(mc, nm).result), _cf32(0.0))
            st[r * SW:(r + 1) * SW] = ([nm, _fadd(_fmul(s0[1], gw), _fmul(md[1], cw))]
                                       + [_fadd(_fmul(s0[2 + i], gw), _fmul(av[i], cw)) for i in range(LPL)])
        scf.YieldOp(st)
    for r in range(width):
        res = cl.results[r * SW:(r + 1) * SW]
        base = _rmul(_add(_rmul(wave, width), _ci32(r)), PSTRIDE * 4)
        step = 4 if LPL % 4 == 0 else 1
        for i in range(0, LPL, step):
            _lds_st(lds, _add(base, _ci32(16), _rmul(_add(lat0, _ci32(i)), 4)), list(res[2 + i:2 + i + step]))
        with d.when(_cmp(arith.CmpIPredicate.eq, lane, _ci32(0))):
            _lds_st(lds, base, [res[0]])
            _lds_st(lds, _add(base, _ci32(4)), [res[1]])
    gpu.barrier()
    o_lats = []
    for r in range(width):
        gm = gden = None
        o_sum = [None] * LPL
        for w in range(NW):
            rb = (w * width + r) * PSTRIDE * 4
            mw, dw = _lds_ld1(lds, _ci32(rb)), _lds_ld1(lds, _ci32(rb + 4))
            aw = [_lds_ld1(lds, _add(_ci32(rb + 16), _rmul(_add(lat0, _ci32(i)), 4))) for i in range(LPL)]
            if gm is None:
                gm, gden, o_sum = mw, dw, aw
                continue
            nm = _fmax(gm, mw)
            gw = _fexp(arith.SubFOp(gm, nm).result)
            ww = _fexp(arith.SubFOp(mw, nm).result)
            # a wave without chunks has m = -inf: weight 0 (and no NaN while gm is finite)
            ww = _sel(_cmp_f(mw), ww, _cf32(0.0))
            gw = _sel(_cmp_f(gm), gw, _cf32(0.0))
            gm, gden = nm, _fadd(_fmul(gden, gw), _fmul(dw, ww))
            o_sum = [_fadd(_fmul(o_sum[i], gw), _fmul(aw[i], ww)) for i in range(LPL)]
        linv = arith.DivFOp(_cf32(1.0), gden).result
        o_lats.append([_fmul(o_sum[i], linv) for i in range(LPL)])
    gpu.barrier()
    if IN_KERNEL and not early:
        wv_words = _wuv_prefetch(env, h, lat0)
    _output(io, env, h, o_lats, lat0, wv_words)

    if IN_KERNEL:
        for t in range(OUT_TILES):
            io.publish("port_out", arith.AddIOp(_rmul(h, OUT_TILES), _ci32(t)).result)
    else:
        io.publish("port_out", h)

    # reset: the head's absorb flag (every reader of q_lat[h] has counted in), then the group's
    # counters once its last head is through
    with d.when(_cmp(arith.CmpIPredicate.eq, tid, _ci32(0))):
        _ws_set(wsb, _rmul(h, 4), _ci32(0))
        old = _arrive(wsb, _add(_ci32(done_off), _rmul(g, 4)))
        with d.when(_cmp(arith.CmpIPredicate.eq, old, _ci32(HG - 1))):
            _ws_set(wsb, _add(_ci32(cnt_off), _rmul(g, 4)), _ci32(0))
            _ws_set(wsb, _add(_ci32(done_off), _rmul(g, 4)), _ci32(0))


# W_UV: wave w applies column groups w, w + NW, ... (VCOLS columns each); lane L holds its LPL latent dims
# of a group's columns. Loaded as 16-byte rows along whichever of (latent, v) has stride 1.
WUV_GPW = -(-(V_DIM // VCOLS) // NW) if IN_KERNEL else 0
WUV_PREFETCH = WIDTH == 1
WUV_VROW = IN_KERNEL and WUV_V_STRIDE == 1 and (WUV_HEAD_STRIDE * 2) % 16 == 0 and (WUV_LAT_STRIDE * 2) % 16 == 0


def _wuv_prefetch(env, h, lat0):
    """This lane's W_UV elements of the wave's column groups, as raw words, loaded up front:
    [group][latent dim i][column j] bits (bf16 in the low or high half of an i32)."""
    wv_base = _add(_mul64(_i64_of(h), WUV_HEAD_STRIDE * 2), _mul64(_i64_of(lat0), WUV_LAT_STRIDE * 2))
    res = []
    for k in range(WUV_GPW):
        grp = _add(_ci32(k * NW), env["wave"])
        gc = arith.MinUIOp(grp, _ci32(V_DIM // VCOLS - 1)).result
        v0 = _rmul(gc, VCOLS)
        cols = []
        if WUV_VROW:
            for i in range(LPL):
                off = _add(wv_base, d.c_i64(i * WUV_LAT_STRIDE * 2), _mul64(_i64_of(v0), 2))
                words = _load_words(env["wv"], off, VCOLS * 2, 16)
                cols.append([(words[j // 2], j % 2) for j in range(VCOLS)])
        elif VEC_WUV:
            per_col = []
            for j in range(VCOLS):
                off = _add(wv_base, _mul64(_i64_of(_add(v0, _ci32(j))), WUV_V_STRIDE * 2))
                words = _load_words(env["wv"], off, LPL * 2, 8)
                per_col.append([(words[i // 2], i % 2) for i in range(LPL)])
            cols = [[per_col[j][i] for j in range(VCOLS)] for i in range(LPL)]
        else:
            for i in range(LPL):
                row = []
                for j in range(VCOLS):
                    off = _add(wv_base, d.c_i64(i * WUV_LAT_STRIDE * 2), _mul64(_i64_of(_add(v0, _ci32(j))), WUV_V_STRIDE * 2))
                    row.append((arith.ExtUIOp(_i32(), llvm.LoadOp(_i16(), d._ptr(d.addr(env["wv"], off)), alignment=2).result).result, 0))
                cols.append(row)
        res.append((grp, v0, cols))
    return res


def _wuv_val(wh):
    w, half = wh
    return _f32_of(_shl(w, 16) if half == 0 else _and(w, _ci32(-65536)))


def _output(io, env, h, o_lats, lat0, wv_words):
    lane, wave = env["lane"], env["wave"]
    if not IN_KERNEL:
        # out[r, h, l] = o_lat[l], stored by wave 0
        with d.when(_cmp(arith.CmpIPredicate.eq, wave, _ci32(0))):
            for r, o_lat in enumerate(o_lats):
                obase = _add(_mul64(_i64_of(_add(_ci32(r * N_HEADS), h)), LATENT * 2), _mul64(_i64_of(lat0), 2))
                for i in range(LPL):
                    io.store(env["ob"], _add(obase, d.c_i64(2 * i)), _bf16_bits(o_lat[i]))
        return
    # out[r, h * V_DIM + v] = sum_l O_LAT_FMT(o_lat[l]) * W_UV[h, l, v]: every lane forms its latent share of
    # a group's VCOLS column dots, one transposed reduction leaves column v0 + L // (64 / VCOLS) in lane L,
    # and the first lane of each lane group stores it.
    o_rs = [[_round(x, O_LAT_FMT) for x in o_lat] for o_lat in o_lats]
    group = WAVE // VCOLS
    mine = arith.DivUIOp(lane, _ci32(group)).result
    leader = _cmp(arith.CmpIPredicate.eq, arith.RemUIOp(lane, _ci32(group)).result, _ci32(0))
    for grp, v0, cols in wv_words:
        with d.when(_cmp(arith.CmpIPredicate.slt, grp, _ci32(V_DIM // VCOLS))):
            wvals = [[_wuv_val(cols[i][j]) for j in range(VCOLS)] for i in range(LPL)]
            for r, o_r in enumerate(o_rs):
                parts = []
                for j in range(VCOLS):
                    part = _cf32(0.0)
                    for i in range(LPL):
                        part = math.FmaOp(o_r[i], wvals[i][j], part).result
                    parts.append(part)
                colv = _reduce_many(parts, lane)
                obase = _mul64(_i64_of(_add(_ci32(r * N_HEADS * V_DIM), _rmul(h, V_DIM))), 2)
                with d.when(leader):
                    io.store(env["ob"], _add(obase, _mul64(_i64_of(arith.AddIOp(v0, mine).result), 2)), _bf16_bits(colv))


# --- per-(width, n_blocks) launcher, JIT-compiled on first use --------------

_CACHE: dict = {}


def mla_decode_launcher(width: int, n_blocks: int):
    """The standalone launcher: one build per (width, n_blocks). Arguments are device addresses
    ``(q_nope, q_pe, kv_c, k_pe, out, w_uk, w_uv, kv_cache, block_table, seq_lens, slot_mapping,
    k_scale, ws, idx)``; pass 0 for ``w_uv`` without ``in_kernel``, for ``k_scale`` without ``KV_SCALE`` and
    for ``idx`` (the int32 index list) without ``KV_SELECT`` "index_list"."""
    key = (int(width), int(n_blocks))
    if key in _CACHE:
        return _CACHE[key]
    w, nb = key

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_mla_decode(a_qn: Int64, a_qp: Int64, a_kc: Int64, a_kp: Int64, a_out: Int64, a_wk: Int64,
                      a_wv: Int64, a_cache: Int64, a_bt: Int64, a_sl: Int64, a_sm: Int64, a_ks: Int64,
                      a_ws: Int64, a_ix: Int64):
        stage_mla_decode(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                         port_q_nope=a_qn, port_q_pe=a_qp, port_kv_c=a_kc, port_k_pe=a_kp, port_out=a_out,
                         w_uk=a_wk, kv_cache=a_cache, block_table=a_bt, seq_lens=a_sl, slot_mapping=a_sm,
                         ws=a_ws, w_uv=a_wv if IN_KERNEL else None, k_scale=a_ks if KV_SCALE else None,
                         port_idx=a_ix if IDX else None, width=w)

    @flyc.jit
    def run_mla_decode(a_qn: Int64, a_qp: Int64, a_kc: Int64, a_kp: Int64, a_out: Int64, a_wk: Int64,
                       a_wv: Int64, a_cache: Int64, a_bt: Int64, a_sl: Int64, a_sm: Int64, a_ks: Int64,
                       a_ws: Int64, a_ix: Int64, stream: Stream = Stream(None)):
        mk_mla_decode(a_qn, a_qp, a_kc, a_kp, a_out, a_wk, a_wv, a_cache, a_bt, a_sl, a_sm, a_ks, a_ws, a_ix).launch(
            grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_mla_decode.func.__name__ = f"mk_mla_decode_w{w}_b{nb}"
    _CACHE[key] = run_mla_decode
    return run_mla_decode
