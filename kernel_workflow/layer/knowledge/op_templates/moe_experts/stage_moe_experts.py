"""op template ``moe_experts`` -- routed MoE experts (gate/up GEMM -> activation -> down GEMM -> weighted
top-k combine) as a fused-stage device function; weights mxfp4 (w4a16), block-scaled fp8 (optionally
with fp8 activations) or bf16.

Copy this file into ``kernel_src/stage_<id>.py`` and fill it with ``params.py`` (``fill`` renders the
parameter block, renames the device function to ``stage_<id>`` and the ``port_*`` arguments and io
port literals to the stage's port names). Nothing outside that block is meant to be edited for a new
shape.

What it computes, per row ``t`` of ``WIDTH`` (``K = TOPK``, ``I = INTER``), for each pick ``j`` in order
with expert ``e = ids[t, j]`` and routing weight ``w = wts[t, j]``::

    W13[e][n, k]  mxfp4: e2m1(nibble) * 2^(scale - 127)    fp8: fp8 * scale[n / BN, k / BK]    bf16: as is
    xq      = x[t], or with ACT_Q: fp8(x / s_g) per ACT_GROUP group g of k, kept with its scale s_g
    gu[n]   = sum_k xq[k] * W13[e][n, k]  (+ b13[e, n])                    fp32
    g, u    = GU_FMT(gu[gate row of m]), GU_FMT(gu[up row of m])  (GATE_UP: 2m / 2m+1, or m / I+m)
    h[j, m] = INTER_FMT(act(g, u))                     silu: GATE_ACT_FMT(s) * u;  swigluoai: s * (u + 1),
              s = g / (1 + exp(-ACT_ALPHA * g)), after the optional clamp to ACT_LIMIT;
              situ: GATE_ACT_FMT(ACT_BETA tanh(g / ACT_BETA) / (1 + exp(-g))) * (ACT_LBETA tanh(u / ACT_LBETA),
              or u when ACT_LBETA is 0), tanh(z) = 1 - 2 / (1 + exp(2 z))
    hq      = h, or with ACT_Q: fp8(h / s) per ACT_GROUP group of the slice
    y[n]    = EXPERT_OUT_FMT(w * (sum_i hq[j, i] * W2[e][n, i] (+ b2[e, n])))  fp32
    out[t]  = OUT_FMT(sum_j y_j)                        in pick order: fp32, or COMBINE_FMT bf16 = the
                                                        running sum rounded after every add

These are the rounding points of the backends in ``knowledge/backends/vllm/`` (``aiter_w4a16_moe``,
``aiter_fp8_block_moe``, ``unquantized_moe``): which of them a backend has is a parameter.

OT-B1 (W4A4, ``ACT_Q`` "mxfp4"): xq and hq are e2m1 values per 32 with an e8m0 (power-of-two) scale from the
group amax (``ACT_SCALE_ROUND`` "rceil": 2^ceil(log2(amax / 6)), "floor": 2^floor(log2(amax / 4))), v / scale
saturated at 6 and rounded to the nearest even e2m1 value in software (gfx942 has no fp4 convert); each 32-group
product is exact, times both scales (exact), added in fp32. mxfp4 weights may be tile-shuffled (``W_TILE_N`` rows
x 32 bytes, the two 16-byte groups piece-major) and their scales swizzled (``SCALE_SWIZZLE`` (32, 8): the [E N, Kp]
byte matrix in 32 x 8 tiles). OT-B4 (``SHARED``): picks ``TOPK .. NPICK - 1`` of every row are the appended
shared experts ``SHARED_ID0 + i`` with routing weight ``SHARED_SCORE``, run and summed like routed picks.

Parallelism: one task is one (row ``t``, pick ``j``, slice ``s`` of ``SLICE`` intermediate columns: 32,
or ``ACT_GROUP`` when the second GEMM's input is quantised per group), ``WIDTH * TOPK * INTER / SLICE``
tasks over a grid-stride loop, so the stage is correct for any ``n_blocks >= 1`` and a decode row
spreads over many CUs. A task

1. stages the bf16 row of x in LDS (with ``ACT_Q``: quantises it in place, one wave per group, the
   group scales next to it);
2. runs GEMM1 over the slice's ``2 SLICE`` w13 rows (its gate rows and their up rows): the ``LK`` lanes
   of a group split k, each reading one 32-value group per step (mxfp4: 16 bytes + 1 scale byte;
   fp8: 32 bytes + its block's fp32 scale; bf16: 64 bytes) and decoding it in registers; a
   reduce-scatter leaves each row's sum in one lane, a gate row and its up row are adjacent slots, so
   the activation is one lane exchange away; the ``SLICE`` ``h`` go to LDS (with ``ACT_Q``: wave 0
   quantises them there);
3. multiplies them into the slice's groups of every w2 row and adds the partial sums into the fp32
   accumulator row ``ws[t, j]`` with ``buffer_atomic_add_f32``.

The last of a (row, pick)'s ``INTER / SLICE`` tasks to arrive (an agent-scope counter, the data path
coherent the way ``mk_runtime.device`` describes) adds ``b2``, applies the routing weight and stores
the rounded expert row back in place; the last of a row's ``TOPK`` expert rows to finish sums them in
pick order, stores the output row, publishes its tile, and zeroes its accumulators and counters for
the next call. ``ws`` (``ws_bytes(width)``, zero before the first call) is the only state across tasks;
nobody waits for another block, so any number of resident blocks makes progress.

Weight layout: mxfp4 tensors are addressed through their byte strides (``W13_STRIDES`` ...). fp8 and
bf16 tensors are ``[E, N, K]`` with k contiguous, through their element strides, or -- ``W_TILE_N`` --
shuffled in (``W_TILE_N`` x 32)-element tiles: tile (n1, k1) of an expert holds, for each 16-byte piece
k2 of the 32 k values, the ``W_TILE_N`` rows' pieces one after the other (aiter's ``shuffle_weight``
order (e, n1, k1, k2, n2, k3)).

The mxfp4 decode is software: gfx942 has no fp4 conversion. A nibble's 3 magnitude bits shifted to
bit 22 and added to 0x3F000000 are the f32 of 0.5, 0.75, 1, 1.5, 2, 3, 4, 6 -- right from code 2 up;
codes 0 and 1 (0 and 0.5) are 2 f - 1 of the first two. fp8 uses the arch's convert (FNUZ on gfx942).
"""

from __future__ import annotations

import contextlib
import math as _pymath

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
WIDTH = 1                       # rows per call; one build per width
HIDDEN = 1024                   # row length of x and of the output (GEMM1 k, GEMM2 n)
INTER = 128                     # per-rank intermediate size I (GEMM1 n = 2I, GEMM2 k)
N_EXPERTS = 16                  # experts held by this rank
TOPK = 2                        # experts per row
WT_FMT = 'fp32'                 # routing-weight input type: "fp32" or "bf16"
W_FMT = 'mxfp4'                 # "mxfp4" (e2m1 pairs, low nibble first), the arch fp8, or "bf16"
SCALE_FMT = 'e8m0'              # "e8m0": 2^(s - 127) per 32 k; "fp32" per block; "" none
SCALE_SWIZZLE = ''              # "" = scales as plain strided bytes
W_BLOCK_N = 0                   # fp8 scale block rows (0 = not fp8)
W_BLOCK_K = 0                   # fp8 scale block k (0 = not fp8)
W_TILE_N = 0                    # 0 = plain strides; n = (n x 32)-tile shuffled [E, N, K]
W13_STRIDES = (131072, 1, 512)  # w13 strides (expert, k, n): mxfp4 bytes of [E, H/2, 2I]; else elements of [E, 2I, H]
W13_SCALE_STRIDES = (8192, 256, 1)  # w13 scale strides (expert, k group / block, n row / block)
W2_STRIDES = (65536, 1, 64)     # w2 strides (expert, k, n): mxfp4 bytes of [E, I/2, H]; else elements of [E, H, I]
W2_SCALE_STRIDES = (4096, 1024, 1)  # w2 scale strides (expert, k group / block, n row / block)
GATE_UP = 'interleaved'         # "interleaved" (g0, u0, g1, ...) or "concat" ([gate | up]) w13 rows
ACT = 'silu'                    # "silu": s * u; "swigluoai": with ACT_RESIDUAL s * (u + 1)
ACT_ALPHA = 1.0                 # s = g / (1 + exp(-ACT_ALPHA * g))
ACT_LIMIT = None                # None, or g = min(g, L) and u = clamp(u, -L, L)
ACT_RESIDUAL = False            # multiply by (u + 1) instead of u
GU_FMT = ''                     # GEMM1 outputs g, u rounded to this before the activation ("" = fp32)
GATE_ACT_FMT = ''               # s = silu(g) rounded to this before the multiply ("" = fp32)
ACC = 'fp32'                    # GEMM accumulator type
BIAS_FMT = ''                   # expert biases on the accumulators ("" = none)
INTER_FMT = 'bf16'              # activated intermediate stored as ("" = fp32)
ACT_Q = ''                      # GEMM inputs quantised per token group to this fp8 ("" = not)
ACT_GROUP = 0                   # values per activation-quant group (0 = off)
ACT_SCALE_OP = ''               # scale = amax / max ("div") or amax * (1 / max)
ACT_Q_OP = ''                   # q = x / scale ("div") or x * (1 / scale)
ACT_EPS = 0.0                   # amax floor of the activation quant
GAMMA_AT = 'gemm2_out'          # where the routing weight multiplies
EXPERT_OUT_FMT = 'bf16'         # each weighted expert row stored as ("" = fp32) before the sum
COMBINE_FMT = 'fp32'            # "fp32": k-row sum in fp32; "bf16": running sum rounded per add
OUT_FMT = 'bf16'                # output type
X_PORT = 'x'                    # hidden-rows input port name
ID_PORT = 'topk_ids'            # expert-id input port name (int32 [rows, TOPK])
WT_PORT = 'topk_weights'        # routing-weight input port name ([rows, TOPK] of WT_FMT)
OUT_PORT = 'out'                # output port name ([rows, HIDDEN] of OUT_FMT)
X_HANDOFF = True                # X_PORT is a hand-off port (wait + sc1 loads)
ID_HANDOFF = True               # ID_PORT is a hand-off port (wait + sc1 loads)
WT_HANDOFF = True               # WT_PORT is a hand-off port (wait + sc1 loads)
OUT_HANDOFF = False             # OUT_PORT is a hand-off port (sc1 stores + publish)
W13_PATH = 'experts.w13'        # w13 data's attribute path on the framework layer
W13S_PATH = 'experts.w13_scale'  # w13 scale's attribute path ("" for bf16 weights)
W2_PATH = 'experts.w2'          # w2 data's attribute path
W2S_PATH = 'experts.w2_scale'   # w2 scale's attribute path ("" for bf16 weights)
B13_PATH = ''                   # w13 bias attribute path ("" without BIAS_FMT), fp32 [E, 2I] in w13 row order
B2_PATH = ''                    # w2 bias attribute path ("" without BIAS_FMT), fp32 [E, H]
THREADS = 256                   # threads per block, from the skeleton
PRE_NORM = ''                   # "rms": the experts read bf16(RMSNorm(x)) ("" = x as is)
PRE_NORM_EPS = 0.0              # pre-norm: rsqrt(sum(v^2) * (1 / HIDDEN) + eps)
PRE_NORM_GAIN = 0.0             # pre-norm: weight + this in fp32 (zero-centred gamma)
PRE_NORM_W_FIRST = False        # pre-norm: norm(x * w) instead of norm(x) * w
PRE_NORM_W_FMT = ''             # pre-norm weight type ("bf16" / "fp32"; "" = off)
PRE_NORM_PATH = ''              # pre-norm weight attribute path ("" = off), [HIDDEN]
POST_NORM = ''                  # "rms": each expert row RMS-normalised, routing weight after ("" = off)
POST_NORM_EPS = 0.0             # post-norm: rsqrt(sum(v^2) / HIDDEN + eps)
POST_NORM_GAIN = 0.0            # post-norm: weight + this in fp32 (zero-centred gamma)
POST_NORM_W_FIRST = False       # post-norm: norm(y * w) per row, else w times the k-row sum
POST_NORM_W_FMT = ''            # post-norm weight type ("bf16" / "fp32"; "" = off)
POST_NORM_PATH = ''             # post-norm weight attribute path ("" = off), [HIDDEN]
OUT_SCALE = 1.0                 # bf16 output times this, rounded to bf16 again (1.0 = none)
ADDEND = ''                     # "bf16": the ADD_PORT row added to the output in bf16 last ("" = none)
ADD_PORT = ''                   # addend input port name ([rows, HIDDEN] bf16; "" = none)
ADD_HANDOFF = False             # ADD_PORT is a hand-off port (wait + sc1 loads)
ACT_BETA = 0.0                  # situ: s = beta * tanh(g / beta) * sigmoid(g) (0.0 = not situ)
ACT_LBETA = 0.0                 # situ: u = LBETA * tanh(u / LBETA); 0.0 = u as is
AR = False                      # tp > 1: the standalone launcher all-reduces the ranks' bf16 partials
AR_ROUND = ''                   # "rne" | "trunc": how that all-reduce rounds its fp32 sum ("" without one)
ACT_SCALE_ROUND = ''            # ACT_Q "mxfp4": "rceil" 2^ceil(log2(amax / 6)) or "floor" 2^floor(log2(amax / 4))
SHARED = 0                      # appended shared experts: picks per row after the TOPK routed ones
SHARED_ID0 = 0                  # expert id of the first appended shared expert
SHARED_SCORE = 1.0              # routing weight of every shared pick
# --- end of parameters -------------------------------------------------------

WAVE = 64
NW = THREADS // WAVE
GROUP = 32                      # k values per lane step (= one mxfp4 scale group = one 16-byte load)
G1 = HIDDEN // GROUP            # 32-value groups of a w13 row
MX = W_FMT == "mxfp4"
FP8 = W_FMT.startswith("fp8")
BF16W = W_FMT == "bf16"
ESZ = 2 if BF16W else 1         # bytes per fp8 / bf16 weight element
CHUNKS = 1 if MX else 32 * ESZ // 16   # 16-byte loads per 32-value group
SLICE = ACT_GROUP if ACT_Q else GROUP  # intermediate columns per task
SLICES = INTER // SLICE         # tasks per (row, pick)
SG = SLICE // GROUP             # 32-value groups of a slice (GEMM2 k groups per task)
FP8_MAX = {"fp8_e4m3fnuz": 240.0, "fp8_e4m3": 448.0}.get(ACT_Q, 0.0)
MXQ = ACT_Q == "mxfp4"          # OT-B1: W4A4, both GEMM inputs quantised to e2m1 with e8m0 group scales
FP4_MAX = 6.0
NGA = HIDDEN // ACT_GROUP if ACT_Q else 0       # x's activation-quant groups
VPL = max(1, ACT_GROUP // WAVE) if ACT_Q else 0  # values per lane when lanes quantise one group
LPG = ACT_GROUP // VPL if ACT_Q else WAVE       # lanes per group (a wave, or half a wave for 32-value groups)
GPW = WAVE // LPG                               # groups a wave quantises at once
NPICK = TOPK                    # shared-off
NPICK = TOPK + SHARED           # shared-only
MXT = MX and W_TILE_N > 0       # OT-B1: mxfp4 bytes in (W_TILE_N x 32-byte) tiles
MXS = MX and bool(SCALE_SWIZZLE)  # OT-B1: e8m0 scales in (32 x 8) tiles over all experts' rows


def _lanes(groups):
    lk = 1
    while lk < min(groups, WAVE):
        lk *= 2
    return lk


# GEMM1: rows a lane accumulates at once (independent accumulators; a power of 2 for the reduce-scatter,
# and even so a gate row and its up row share a lane group).
EXPERTS_PER_PASS = 8
LK1 = _lanes(G1)
EPP1 = min(EXPERTS_PER_PASS, LK1)
ROWS1 = 2 * SLICE
NPASS1 = -(-ROWS1 // (NW * (WAVE // LK1) * EPP1))
NCH1 = -(-G1 // LK1)
# GEMM2: output elements per thread per loop step (independent loads in flight).
UNROLL2 = 4 if MX else max(1, 4 // (SG * CHUNKS // 2 or 1))
NQ2 = -(-HIDDEN // THREADS)
NSTEP2 = -(-NQ2 // UNROLL2)
X_PIECES = HIDDEN * 2 // 16
LDS_H = HIDDEN * 2              # the slice's SLICE fp32 h
LDS_FLAG = LDS_H + 4 * SLICE    # two i32 "last arrival" flags
LDS_XS = LDS_FLAG + 16          # ACT_Q: x's NGA fp32 group scales, then the slice's scale
LDS_HS = LDS_XS + 4 * NGA
LDS_RED = LDS_FLAG + 16 + ((4 * NGA + 16) if ACT_Q else 0)   # a norm's per-wave partial sums
LDS_BYTES = LDS_RED + (64 if PRE_NORM or POST_NORM else 0)
LOG2E = 1.0 / _pymath.log(2.0)


def ws_layout(width):
    """Byte offsets in ``ws``: fp32 accumulators [width, NPICK, HIDDEN], then the (row, pick) and the row
    arrival counters (i32)."""
    acc = 0
    cnt_rj = 4 * width * NPICK * HIDDEN
    cnt_row = cnt_rj + 4 * width * NPICK
    return acc, cnt_rj, cnt_row, cnt_row + 4 * width


def ws_bytes(width):
    return ws_layout(width)[3]


def _wlay(strides, k_len):
    """Byte addressing of an fp8 / bf16 weight ``[E, N, k_len]``: (expert stride, row offset ->
    (n // tile, n % tile) strides or the n stride, 32-group stride, 16-byte piece stride)."""
    se, _, sn = strides
    if W_TILE_N:
        return {"e": se * ESZ, "tile": W_TILE_N, "nt": W_TILE_N * k_len * ESZ, "nr": 16,
                "g": W_TILE_N * GROUP * ESZ, "c": W_TILE_N * 16}
    return {"e": se * ESZ, "tile": 0, "n": sn * ESZ, "g": GROUP * ESZ, "c": 16}


L13 = None if MX else _wlay(W13_STRIDES, HIDDEN)
L2 = None if MX else _wlay(W2_STRIDES, INTER)


# --- IR type / const helpers ------------------------------------------------

def _i16(): return ir.IntegerType.get_signless(16)
def _i32(): return ir.IntegerType.get_signless(32)
def _i64(): return ir.IntegerType.get_signless(64)
def _f32(): return ir.F32Type.get()
def _bf16(): return ir.BF16Type.get()
def _idxt(): return ir.IndexType.get()
def _v4i32(): return ir.VectorType.get([4], _i32())


def _cf32(v): return arith.ConstantOp(_f32(), ir.FloatAttr.get(_f32(), float(v))).result
def _ci32(v): return arith.ConstantOp(_i32(), ir.IntegerAttr.get(_i32(), int(v))).result
def _ci64(v): return arith.ConstantOp(_i64(), ir.IntegerAttr.get(_i64(), int(v))).result
def _c_idx(v): return arith.ConstantOp(_idxt(), ir.IntegerAttr.get(_idxt(), int(v))).result


def _to_idx(x_i32):
    return arith.IndexCastOp(_idxt(), arith.ExtSIOp(_i64(), x_i32).result).result


def _i64_of(x_i32):
    return arith.ExtSIOp(_i64(), x_i32).result


def _cdiv(a_i32, b_i32):
    return arith.DivUIOp(arith.SubIOp(arith.AddIOp(a_i32, b_i32).result, _ci32(1)).result, b_i32).result


def _sel(c, a, b):
    return arith.SelectOp(c, a, b).result


def _add(a, b): return arith.AddIOp(a, b).result
def _mul(a, b): return arith.MulIOp(a, b).result
def _lt(a, b): return d._cmp(arith.CmpIPredicate.ult, a, b)
def _eq(a, b): return d._cmp(arith.CmpIPredicate.eq, a, b)


def _iv(loop):
    return arith.IndexCastOp(_i32(), loop.induction_variable).result


def _as_f32(bits_i32): return llvm.BitcastOp(_f32(), bits_i32).result
def _as_i32(v_f32): return llvm.BitcastOp(_i32(), v_f32).result


# --- LDS (static, this stage's own allocation) --------------------------------

def _lds_base(nbytes):
    """i32 LDS byte address of a fresh ``nbytes`` static allocation (16-byte aligned)."""
    st = fx.SharedAllocator().allocate(int(nbytes), alignment=16)
    return llvm.PtrToIntOp(_i32(), fx.to_llvm_ptr(st._ptr)).result


def _lds_ptr(base_i32, off_i32):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=3), _add(base_i32, off_i32)).result


def _lds_load(ty, base, off, align):
    return llvm.LoadOp(ty, _lds_ptr(base, off), alignment=align).result


def _lds_store(v, base, off, align):
    llvm.StoreOp(v, _lds_ptr(base, off), alignment=align)


# --- global memory ------------------------------------------------------------

def _gload(ty, base_i64, off_i64, align):
    return llvm.LoadOp(ty, d._ptr(d.addr(base_i64, off_i64)), alignment=align).result


def _u8(base_i64, off_i64):
    return arith.ExtUIOp(_i32(), _gload(ir.IntegerType.get_signless(8), base_i64, off_i64, 1)).result


def _ws_get(wsb, off_i32):
    """An fp32 of ``ws`` as the other blocks' atomics / coherent stores left it."""
    return _as_f32(d.load_coherent(d.addr(wsb, _i64_of(off_i32)), 4, d.AGENT))


def _ws_put(wsb, off_i32, v_f32):
    d.store_coherent(d.addr(wsb, _i64_of(off_i32)), _as_i32(v_f32), d.AGENT)


def _arrive(wsb, off):
    """Thread-level: add 1 to the i32 counter at ``ws + off`` (agent scope); the count before."""
    return llvm.AtomicRMWOp(llvm.AtomicBinOp.add, d._ptr(d.addr(wsb, _i64_of(off))), _ci32(1),
                            llvm.AtomicOrdering.monotonic, syncscope=d.AGENT, alignment=4).result


# --- element conversion / rounding -------------------------------------------

def _round(x_f32, fmt):
    """One round-trip of ``x_f32`` through ``fmt``; ``fmt`` empty leaves it alone."""
    if not fmt:
        return x_f32
    return arith.ExtFOp(_f32(), arith.TruncFOp(_bf16(), x_f32).result).result


def _bf16_bits(x_f32):
    return llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), x_f32).result).result


def _bf16_pair(word_i32):
    """The two bf16 packed in an i32 (low half first) as f32: a bf16 is the top half of an f32."""
    lo = arith.ShLIOp(word_i32, _ci32(16)).result
    hi = arith.AndIOp(word_i32, _ci32(-65536)).result
    return [_as_f32(lo), _as_f32(hi)]


def _pack_bf16_pair(lo_f32, hi_f32):
    """Two f32 that are exact bf16 values packed into an i32 (``lo`` in the low half)."""
    lo = arith.ShRUIOp(_as_i32(lo_f32), _ci32(16)).result
    hi = arith.AndIOp(_as_i32(hi_f32), _ci32(-65536)).result
    return arith.OrIOp(lo, hi).result


def _words(vec_val, n):
    return [llvm.ExtractElementOp(vec_val, _ci32(k)).result for k in range(n)]


def _shift(w, s):
    """``w << s`` for s >= 0, logical ``w >> -s`` otherwise."""
    if s > 0:
        return arith.ShLIOp(w, _ci32(s)).result
    if s < 0:
        return arith.ShRUIOp(w, _ci32(-s)).result
    return w


def _fp4x8(w):
    """The 8 e2m1 values packed in an i32 (nibble i = value i) as f32."""
    vals = []
    two, m_one = _cf32(2.0), _cf32(-1.0)
    for i in range(8):
        mag = arith.AndIOp(_shift(w, 22 - 4 * i), _ci32(7 << 22)).result
        f = _as_f32(_add(mag, _ci32(0x3F000000)))
        f = _sel(_lt(mag, _ci32(2 << 22)), math.FmaOp(f, two, m_one).result, f)
        sign = arith.AndIOp(_shift(w, 28 - 4 * i), _ci32(-0x80000000)).result
        vals.append(_as_f32(arith.OrIOp(_as_i32(f), sign).result))
    return vals


def _fp8x4(w):
    """The 4 fp8 (the arch's format) of an i32, lowest byte first, as f32."""
    return [rocdl.cvt_f32_fp8(_f32(), w, b) for b in range(4)]


def _fp8_round(x_f32):
    """``x_f32`` through the arch's fp8 (``cvt_pk_fp8_f32``: FNUZ on gfx942, OCP e4m3 on gfx950)."""
    packed = rocdl.cvt_pk_fp8_f32(_i32(), x_f32, x_f32, _ci32(0), False)
    return rocdl.cvt_f32_fp8(_f32(), packed, 0)


def _e8m0(s_i32):
    """2^(s - 127) as f32 (s = 0, 2^-127, is taken as 0)."""
    return _as_f32(arith.ShLIOp(s_i32, _ci32(23)).result)


def _group_dot(words, xs):
    """sum_i e2m1(words)[i] * xs[i] over one 32-value group (4 i32 of packed nibbles)."""
    vals = [v for w in words for v in _fp4x8(w)]
    acc = arith.MulFOp(vals[0], xs[0]).result
    for v, xv in zip(vals[1:], xs[1:]):
        acc = math.FmaOp(v, xv, acc).result
    return acc


def _dot(vals, xs):
    acc = arith.MulFOp(vals[0], xs[0]).result
    for v, xv in zip(vals[1:], xs[1:]):
        acc = math.FmaOp(v, xv, acc).result
    return acc


def _decode(words):
    """The 32 weights of one group's fp8 / bf16 words as f32, in k order."""
    if FP8:
        return [v for w in words for v in _fp8x4(w)]
    return [v for w in words for v in _bf16_pair(w)]


def _wrow(lay, base_i64, e_i64, n_i32):
    """Byte address of row ``n``'s first piece of expert ``e`` in an fp8 / bf16 weight."""
    if lay["tile"]:
        n1 = arith.DivUIOp(n_i32, _ci32(lay["tile"])).result
        n2 = arith.RemUIOp(n_i32, _ci32(lay["tile"])).result
        off = _add(_mul(_i64_of(n1), _ci64(lay["nt"])), _mul(_i64_of(n2), _ci64(lay["nr"])))
    else:
        off = _mul(_i64_of(n_i32), _ci64(lay["n"]))
    return d.addr(base_i64, _add(_mul(e_i64, _ci64(lay["e"])), off))


def _mx_row(e_i64, n_i32, strides, k_len):
    """Byte offset of row ``n``'s first 16-byte piece of expert ``e`` in an mxfp4 weight: through the strides,
    or (OT-B1, ``W_TILE_N``) in the (W_TILE_N x 32-byte) tile order of a dense [E, N, k_len / 2] storage."""
    se, _, sn = strides
    eo = _mul(e_i64, _ci64(se))
    if not MXT:
        return _add(eo, _mul(_i64_of(n_i32), _ci64(sn)))
    n1 = arith.DivUIOp(n_i32, _ci32(W_TILE_N)).result
    n2 = arith.RemUIOp(n_i32, _ci32(W_TILE_N)).result
    return _add(eo, _add(_mul(_i64_of(n1), _ci64(W_TILE_N * k_len // 2)), _mul(_i64_of(n2), _ci64(16))))


def _mx_group(g_i32):
    """Byte offset of 32-value group ``g`` (16 bytes) inside an mxfp4 row: ``16 g``, or in a tile, the tile
    along k (two groups) times the tile's bytes plus the piece times the tile's rows."""
    if not MXT:
        return _i64_of(_mul(g_i32, _ci32(16)))
    g1 = arith.ShRUIOp(g_i32, _ci32(1)).result
    g2 = arith.AndIOp(g_i32, _ci32(1)).result
    return _i64_of(_add(_mul(g1, _ci32(W_TILE_N * 32)), _mul(g2, _ci32(W_TILE_N * 16))))


def _mx_srow(e_i64, n_i32, strides, n_rows):
    """Byte offset of row ``n``'s e8m0 scales of expert ``e``: through the strides, or (OT-B1, swizzled) the
    (32 x 8)-tile order of the [E * N, Kp] matrix: row m = e N + n -> (m / 32) 32 Kp + (m % 16) 4 + (m % 32) / 16."""
    sse, _, ssn = strides
    if not MXS:
        return _add(_mul(e_i64, _ci64(sse)), _mul(_i64_of(n_i32), _ci64(ssn)))
    m = _add(_mul(e_i64, _ci64(n_rows)), _i64_of(n_i32))
    m1 = arith.DivUIOp(m, _ci64(32)).result
    m3 = arith.RemUIOp(m, _ci64(16)).result
    m2 = arith.DivUIOp(arith.RemUIOp(m, _ci64(32)).result, _ci64(16)).result
    return _add(_add(_mul(m1, _ci64(32 * ssn)), _mul(m3, _ci64(4))), m2)


def _mx_sgroup(g_i32, strides):
    """Byte offset of group ``g``'s scale inside a row: ``g`` times the k stride, or (swizzled) the 8-group
    tile times 256 plus (g % 4) 64 + ((g % 8) / 4) 2."""
    if not MXS:
        return _i64_of(_mul(g_i32, _ci32(strides[1])))
    g1 = arith.ShRUIOp(g_i32, _ci32(3)).result
    g3 = arith.AndIOp(g_i32, _ci32(3)).result
    g2 = arith.ShRUIOp(arith.AndIOp(g_i32, _ci32(7)).result, _ci32(2)).result
    return _i64_of(_add(_add(_mul(g1, _ci32(256)), _mul(g3, _ci32(64))), _mul(g2, _ci32(2))))


def _wgroup_words(lay, row_i64, g_i64):
    """The ``CHUNKS`` 16-byte pieces of 32-value group ``g`` of a row (address ``row``) as i32 words."""
    words = []
    for c in range(CHUNKS):
        off = _add(_mul(g_i64, _ci64(lay["g"])), _ci64(c * lay["c"]))
        words += _words(_gload(_v4i32(), row_i64, off, 16), 4)
    return words


# --- wave collectives (XOR butterflies over ds_bpermute) ---------------------

def _xchg_f32(v_f32, lane, off):
    idx = arith.ShLIOp(arith.XOrIOp(lane, _ci32(off)).result, _ci32(2)).result
    return _as_f32(d._raw(rocdl.ds_bpermute(_i32(), idx, _as_i32(v_f32))))


def _wave_max(v_f32, lane):
    off = 1
    while off < WAVE:
        v_f32 = arith.MaximumFOp(v_f32, _xchg_f32(v_f32, lane, off)).result
        off *= 2
    return v_f32


def _wave_sum(v_f32, lane):
    off = 1
    while off < WAVE:
        v_f32 = arith.AddFOp(v_f32, _xchg_f32(v_f32, lane, off)).result
        off *= 2
    return v_f32


def _block_sum(v_f32, lds, wave, lane):
    """Every thread's ``v`` summed over the block, in every thread (the same value everywhere: a wave
    butterfly, then the waves' partials added in wave order). Two barriers: call it uniformly."""
    s = _wave_sum(v_f32, lane)
    with d.when(_eq(lane, _ci32(0))):
        _lds_store(s, lds, _add(_ci32(LDS_RED), _mul(wave, _ci32(4))), 4)
    gpu.barrier()
    tot = _lds_load(_f32(), lds, _ci32(LDS_RED), 4)
    for w in range(1, NW):
        tot = arith.AddFOp(tot, _lds_load(_f32(), lds, _ci32(LDS_RED + 4 * w), 4)).result
    gpu.barrier()
    return tot


def _norm_w(base_i64, n_i32, fmt, gain):
    """``w[n] + gain`` of a norm weight (bf16 or fp32) as f32."""
    if fmt == "fp32":
        w = _gload(_f32(), base_i64, _i64_of(_mul(n_i32, _ci32(4))), 4)
    else:
        bits = _gload(_i16(), base_i64, _i64_of(_mul(n_i32, _ci32(2))), 2)
        w = _as_f32(arith.ShLIOp(arith.ExtUIOp(_i32(), bits).result, _ci32(16)).result)
    return arith.AddFOp(w, _cf32(gain)).result if gain else w


def _norm_w8(base_i64, piece_i32, fmt, gain):
    """The 8 ``w + gain`` (f32) of the norm weight under 16-byte piece ``piece`` of a bf16 row."""
    if fmt == "fp32":
        off = _i64_of(_mul(piece_i32, _ci32(32)))
        ws = [_as_f32(w) for q in range(2) for w in _words(_gload(_v4i32(), base_i64, _add(off, _ci64(16 * q)), 16), 4)]
    else:
        ws = [v for w in _words(_gload(_v4i32(), base_i64, _i64_of(_mul(piece_i32, _ci32(16))), 16), 4)
              for v in _bf16_pair(w)]
    return [arith.AddFOp(w, _cf32(gain)).result for w in ws] if gain else ws


def _pre_norm(lds, pnw, tid_i, wave, lane):
    """The bf16 x row in LDS replaced by bf16(RMSNorm(x)) in place: sum of squares (of x * w with
    PRE_NORM_W_FIRST) over the block, r = rsqrt(sum * (1 / HIDDEN) + eps), y = (x r) w or (x w) r."""
    pieces = []
    for base in range(0, X_PIECES, THREADS):
        pc = _add(tid_i, _ci32(base))
        ok = None if base + THREADS <= X_PIECES else _lt(pc, _ci32(X_PIECES))
        pieces.append((pc if ok is None else _sel(ok, pc, _ci32(0)), ok))

    def vals_of(pc):
        return [v for w in _words(_lds_load(_v4i32(), lds, _mul(pc, _ci32(16)), 16), 4) for v in _bf16_pair(w)]

    ss = _cf32(0.0)
    for pc, ok in pieces:
        vals = vals_of(pc)
        if PRE_NORM_W_FIRST:
            vals = [arith.MulFOp(v, w).result for v, w in zip(vals, _norm_w8(pnw, pc, PRE_NORM_W_FMT, PRE_NORM_GAIN))]
        part = arith.MulFOp(vals[0], vals[0]).result
        for v in vals[1:]:
            part = math.FmaOp(v, v, part).result
        if ok is not None:
            part = _sel(ok, part, _cf32(0.0))
        ss = arith.AddFOp(ss, part).result
    tot = _block_sum(ss, lds, wave, lane)
    r = math.RsqrtOp(arith.AddFOp(arith.MulFOp(tot, _cf32(1.0 / HIDDEN)).result, _cf32(PRE_NORM_EPS)).result).result
    for pc, ok in pieces:
        with _maybe(ok):
            vals = vals_of(pc)
            ws = _norm_w8(pnw, pc, PRE_NORM_W_FMT, PRE_NORM_GAIN)
            if PRE_NORM_W_FIRST:
                ys = [arith.MulFOp(arith.MulFOp(v, w).result, r).result for v, w in zip(vals, ws)]
            else:
                ys = [arith.MulFOp(arith.MulFOp(v, r).result, w).result for v, w in zip(vals, ws)]
            ys = [_round(y, "bf16") for y in ys]
            vec = llvm.UndefOp(_v4i32()).result
            for i in range(4):
                vec = llvm.InsertElementOp(vec, _pack_bf16_pair(ys[2 * i], ys[2 * i + 1]), _ci32(i)).result
            _lds_store(vec, lds, _mul(pc, _ci32(16)), 16)
    gpu.barrier()


def _reduce_scatter(vals, lane, lk):
    """Sums of ``len(vals)`` (n, a power of 2, <= lk) per-lane partials over each group of ``lk`` lanes:
    log2(n) halving steps, then a butterfly. Returns (sum, u): this lane holds the sum of ``vals[u]``,
    ``u = (lane mod lk) // (lk / n)``."""
    n = len(vals)
    off = lk // 2
    while len(vals) > 1:
        hi = _eq(arith.AndIOp(lane, _ci32(off)).result, _ci32(off))
        h = len(vals) // 2
        vals = [arith.AddFOp(_sel(hi, vals[h + j], vals[j]),
                             _xchg_f32(_sel(hi, vals[j], vals[h + j]), lane, off)).result for j in range(h)]
        off //= 2
    v = vals[0]
    while off >= 1:
        v = arith.AddFOp(v, _xchg_f32(v, lane, off)).result
        off //= 2
    kl = arith.AndIOp(lane, _ci32(lk - 1)).result
    return v, arith.DivUIOp(kl, _ci32(lk // n)).result


def _lds_f32x32(lds, off_i32, fmt):
    """32 values of an LDS vector at byte ``off`` (bf16 or fp32) as f32."""
    vals = []
    if fmt == "bf16":
        for q in range(4):
            for w in _words(_lds_load(_v4i32(), lds, _add(off_i32, _ci32(16 * q)), 16), 4):
                vals += _bf16_pair(w)
    else:
        for q in range(8):
            vals += [_as_f32(w) for w in _words(_lds_load(_v4i32(), lds, _add(off_i32, _ci32(16 * q)), 16), 4)]
    return vals


# --- activation quant (ACT_Q) -------------------------------------------------

def _act_scale(amax_f32):
    """The group scale from the group amax, as the backend forms it. mxfp4 (OT-B1): a power of two, from the
    exponent field of amax / 6 (rounded up when its mantissa is not zero: "rceil") or of amax / 4 ("floor")."""
    floor = arith.MaximumFOp(amax_f32, _cf32(ACT_EPS)).result
    if MXQ:
        if ACT_SCALE_ROUND == "floor":
            t = arith.MulFOp(floor, _cf32(0.25)).result
        elif ACT_SCALE_OP == "div":
            t = arith.DivFOp(floor, _cf32(FP4_MAX)).result
        else:
            t = arith.MulFOp(floor, _cf32(1.0 / FP4_MAX)).result
        bits = _as_i32(t)
        ex = arith.AndIOp(arith.ShRUIOp(bits, _ci32(23)).result, _ci32(0xFF)).result
        if ACT_SCALE_ROUND == "rceil":
            up = arith.AndIOp(arith.CmpIOp(arith.CmpIPredicate.ne, arith.AndIOp(bits, _ci32(0x7FFFFF)).result,
                                           _ci32(0)).result,
                              _lt(ex, _ci32(0xFF))).result
            ex = _add(ex, arith.ExtUIOp(_i32(), up).result)
        return _as_f32(arith.ShLIOp(ex, _ci32(23)).result)
    if ACT_SCALE_OP == "div":
        return arith.DivFOp(floor, _cf32(FP8_MAX)).result
    return arith.MulFOp(floor, _cf32(1.0 / FP8_MAX)).result


def _fp4_round(q_f32):
    """``q`` on the e2m1 grid (0, 0.5, 1, 1.5, 2, 3, 4, 6, signed): saturated at 6, rounded to nearest even
    (the grid step is 0.5 below 2, 1 below 4, 2 above: q / step rounded to the nearest even integer, times
    the step -- the codes are consecutive multiples of the step inside each range, so their parity is the
    code's)."""
    a = arith.MinimumFOp(math.AbsFOp(q_f32).result, _cf32(FP4_MAX)).result
    step = _sel(arith.CmpFOp(arith.CmpFPredicate.OLT, a, _cf32(2.0)).result, _cf32(0.5),
                _sel(arith.CmpFOp(arith.CmpFPredicate.OLT, a, _cf32(4.0)).result, _cf32(1.0), _cf32(2.0)))
    r = arith.MulFOp(math.RoundEvenOp(arith.DivFOp(a, step).result).result, step).result
    return math.CopySignOp(r, q_f32).result


def _quantise(vals, sa):
    """``vals`` on the ACT_Q grid (f32, unscaled) for the group scale ``sa``."""
    if ACT_Q_OP == "mul_recip":
        inv = arith.DivFOp(_cf32(1.0), sa).result
        qs = [arith.MulFOp(v, inv).result for v in vals]
    else:
        qs = [arith.DivFOp(v, sa).result for v in vals]
    if MXQ:
        return [_fp4_round(q) for q in qs]
    hi, lo = _cf32(FP8_MAX), _cf32(-FP8_MAX)
    return [_fp8_round(arith.MinimumFOp(arith.MaximumFOp(q, lo).result, hi).result) for q in qs]


def _seg_max(v_f32, lane):
    """The max over each group of ``LPG`` lanes (a whole wave for LPG 64: the wave max)."""
    off = 1
    while off < LPG:
        v_f32 = arith.MaximumFOp(v_f32, _xchg_f32(v_f32, lane, off)).result
        off *= 2
    return v_f32


def _quant_x(lds, wave, lane):
    """Quantise the bf16 x row in LDS in place (each value replaced by its fp8 code's value, exact in
    bf16) and store each group's fp32 scale at ``LDS_XS``; wave ``w`` takes groups w, w + NW, ... (mxfp4,
    OT-B1: 32-value groups, so each half wave takes one: groups 2 w + h, 2 w + h + 2 NW, ...)"""
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    lp = scf.ForOp(zero_idx, _c_idx(-(-NGA // (NW * GPW))), one_idx)
    with ir.InsertionPoint(lp.body):
        if GPW == 1:
            ll = lane
            ga = _add(wave, _mul(_iv(lp), _ci32(NW)))
        else:
            ll = arith.AndIOp(lane, _ci32(LPG - 1)).result
            sub = arith.DivUIOp(lane, _ci32(LPG)).result
            ga = _add(_add(_mul(wave, _ci32(GPW)), sub), _mul(_iv(lp), _ci32(NW * GPW)))
        valid = _lt(ga, _ci32(NGA))
        gs = _sel(valid, ga, _ci32(0))
        off = _add(_mul(gs, _ci32(ACT_GROUP * 2)), _mul(ll, _ci32(VPL * 2)))
        if VPL == 1:
            bits = arith.ExtUIOp(_i32(), _lds_load(_i16(), lds, off, 2)).result
            vals = [_as_f32(arith.ShLIOp(bits, _ci32(16)).result)]
        else:
            nwords = VPL // 2
            ty = _i32() if nwords == 1 else ir.VectorType.get([nwords], _i32())
            raw = _lds_load(ty, lds, off, 2 * VPL)
            ws = [raw] if nwords == 1 else _words(raw, nwords)
            vals = [v for w in ws for v in _bf16_pair(w)]
        amax = math.AbsFOp(vals[0]).result
        for v in vals[1:]:
            amax = arith.MaximumFOp(amax, math.AbsFOp(v).result).result
        sa = _act_scale(_seg_max(amax, lane) if GPW > 1 else _wave_max(amax, lane))
        qs = _quantise(vals, sa)
        with d.when(valid):
            if VPL == 1:
                _lds_store(_bf16_bits(qs[0]), lds, off, 2)
            else:
                packed = [_pack_bf16_pair(qs[2 * i], qs[2 * i + 1]) for i in range(VPL // 2)]
                if len(packed) == 1:
                    _lds_store(packed[0], lds, off, 4)
                else:
                    vec = llvm.UndefOp(ir.VectorType.get([len(packed)], _i32())).result
                    for i, w in enumerate(packed):
                        vec = llvm.InsertElementOp(vec, w, _ci32(i)).result
                    _lds_store(vec, lds, off, 2 * VPL)
            with d.when(_eq(ll, _ci32(0))):
                _lds_store(sa, lds, _add(_ci32(LDS_XS), _mul(gs, _ci32(4))), 4)
        scf.YieldOp([])


def _quant_h(lds, wave, lane):
    """Wave 0 quantises the slice's ``SLICE`` fp32 h in LDS in place (one group) and stores the scale
    at ``LDS_HS`` (mxfp4, OT-B1: a 32-value slice, lanes 0 .. 31; the upper half wave mirrors them and
    stores nothing)."""
    vph = VPL
    with d.when(_eq(wave, _ci32(0))):
        ll = lane if GPW == 1 else arith.AndIOp(lane, _ci32(LPG - 1)).result
        off = _add(_ci32(LDS_H), _mul(ll, _ci32(4 * vph)))
        if vph == 1:
            vals = [_as_f32(_lds_load(_i32(), lds, off, 4))]
        else:
            ty = ir.VectorType.get([vph], _i32())
            vals = [_as_f32(w) for w in _words(_lds_load(ty, lds, off, 4 * vph), vph)]
        amax = math.AbsFOp(vals[0]).result
        for v in vals[1:]:
            amax = arith.MaximumFOp(amax, math.AbsFOp(v).result).result
        sa = _act_scale(_seg_max(amax, lane) if GPW > 1 else _wave_max(amax, lane))
        qs = _quantise(vals, sa)
        with _maybe(None if GPW == 1 else _lt(lane, _ci32(LPG))):
            for i, q in enumerate(qs):
                _lds_store(q, lds, _add(off, _ci32(4 * i)), 4)
        with d.when(_eq(lane, _ci32(0))):
            _lds_store(sa, lds, _ci32(LDS_HS), 4)


# --- GEMM1: the slice's 2 SLICE w13 rows over k --------------------------------

def _gemm1(wave, lane, *, row_bases, group_val, epilogue):
    """For every pass: ``EPP1`` rows per lane group, ``LK1`` lanes splitting each row's ``G1`` groups;
    then ``epilogue(r_i32, total, u_i32)`` with this lane's row sum.

    ``row_bases(r_i32)`` -> the per-row addressing of row ``r`` (any valid row for ``r`` out of range);
    ``group_val(bases, g_i32, ok, acc)`` -> ``acc`` plus the row's group-``g`` contribution (``ok``:
    None, or an i1 that is false for a padding group whose contribution must be 0).
    """
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    lk, epp = LK1, EPP1
    kl = arith.AndIOp(lane, _ci32(lk - 1)).result
    rg = arith.DivUIOp(lane, _ci32(lk)).result
    first = _mul(_add(_mul(wave, _ci32(WAVE // lk)), rg), _ci32(epp))
    stride = NW * (WAVE // lk) * epp

    def row_of(p_i32, u):
        return _add(_add(_mul(p_i32, _ci32(stride)), first), u)

    plp = scf.ForOp(zero_idx, _c_idx(NPASS1), one_idx)
    with ir.InsertionPoint(plp.body):
        p = _iv(plp)
        bases = []
        for u in range(epp):
            r = row_of(p, _ci32(u))
            bases.append(row_bases(_sel(_lt(r, _ci32(ROWS1)), r, _ci32(0))))
        clp = scf.ForOp(zero_idx, _c_idx(NCH1), one_idx, iter_args=[_cf32(0.0)] * epp)
        with ir.InsertionPoint(clp.body):
            g = _add(_mul(_iv(clp), _ci32(lk)), kl)
            if NCH1 * lk == G1:
                ok, gs = None, g
            else:
                ok = _lt(g, _ci32(G1))
                gs = _sel(ok, g, _ci32(0))
            scf.YieldOp(group_val(bases, gs, ok, [clp.inner_iter_args[u] for u in range(epp)]))
        tot, u = _reduce_scatter([clp.results[u] for u in range(epp)], lane, lk)
        epilogue(row_of(p, u), tot, u)
        scf.YieldOp([])


def _tanh(z):
    """``tanh(z) = 1 - 2 / (1 + exp(2 z))`` in fp32 (exp through exp2; saturates to +-1)."""
    e = math.Exp2Op(arith.MulFOp(z, _cf32(2.0 * LOG2E)).result).result
    return arith.SubFOp(_cf32(1.0), arith.DivFOp(_cf32(2.0), arith.AddFOp(_cf32(1.0), e).result).result).result


def _act(g, u):
    if ACT == "situ":
        # beta tanh(g / beta) sigmoid(g) * (LBETA tanh(u / LBETA) or u), all fp32, one rounding after
        e = math.Exp2Op(arith.MulFOp(g, _cf32(-LOG2E)).result).result
        t = arith.MulFOp(_cf32(ACT_BETA), _tanh(arith.DivFOp(g, _cf32(ACT_BETA)).result)).result
        s = _round(arith.DivFOp(t, arith.AddFOp(_cf32(1.0), e).result).result, GATE_ACT_FMT)
        if ACT_LBETA:
            u = arith.MulFOp(_cf32(ACT_LBETA), _tanh(arith.DivFOp(u, _cf32(ACT_LBETA)).result)).result
        return arith.MulFOp(s, u).result
    if ACT_LIMIT is not None:
        g = arith.MinimumFOp(g, _cf32(ACT_LIMIT)).result
        u = arith.MaximumFOp(arith.MinimumFOp(u, _cf32(ACT_LIMIT)).result, _cf32(-ACT_LIMIT)).result
    e = math.Exp2Op(arith.MulFOp(g, _cf32(-LOG2E * ACT_ALPHA)).result).result
    s = _round(arith.DivFOp(g, arith.AddFOp(_cf32(1.0), e).result).result, GATE_ACT_FMT)
    if ACT_RESIDUAL:
        u = arith.AddFOp(u, _cf32(1.0)).result
    return arith.MulFOp(s, u).result


def _for_rows(tid_i, body, unroll=1):
    """``body([n_i32], [ok_i1 or None])`` over this thread's output elements n = tid + q THREADS < HIDDEN,
    ``unroll`` at a time."""
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    steps = -(-NQ2 // unroll)
    loop = scf.ForOp(zero_idx, _c_idx(steps), one_idx)
    with ir.InsertionPoint(loop.body):
        q0 = _mul(_iv(loop), _ci32(unroll))
        ns, oks = [], []
        for v in range(unroll):
            n = _add(tid_i, _mul(_add(q0, _ci32(v)), _ci32(THREADS)))
            if steps * unroll * THREADS == HIDDEN:
                ns.append(n)
                oks.append(None)
            else:
                ok = _lt(n, _ci32(HIDDEN))
                ns.append(_sel(ok, n, _ci32(0)))
                oks.append(ok)
        body(ns, oks)
        scf.YieldOp([])


def _maybe(ok):
    """A context running its body under ``ok`` (always when ``ok`` is None)."""
    if ok is None:
        return contextlib.nullcontext()
    return d.when(ok)


def _bscale(base_i64, strides, e_i64, n_i32, kblk_i32):
    """The fp32 block scale of (expert, row n, k block) of an fp8 weight's scale tensor."""
    sse, ssk, ssn = strides
    nb = arith.DivUIOp(n_i32, _ci32(W_BLOCK_N)).result
    off = _add(_add(_mul(e_i64, _ci64(sse)), _mul(_i64_of(nb), _ci64(ssn))), _mul(_i64_of(kblk_i32), _ci64(ssk)))
    return _gload(_f32(), base_i64, _mul(off, _ci64(4)), 4)


# --- device function --------------------------------------------------------

def stage_moe_experts(ctx, io, *, tid, bid, n_blocks, port_x, port_ids, port_wts, w13, w2, ws, port_out,
                      w13_scale=None, w2_scale=None, w13_bias=None, w2_bias=None, pre_norm_w=None,
                      post_norm_w=None,
                      port_add=None,  # addend-only
                      width=WIDTH, partial_only=False):
    """Emit the routed-experts IR at the current insertion point of a ``@flyc.kernel`` body.

    ``port_x`` / ``port_ids`` / ``port_wts`` / ``port_out`` are this rank's port base addresses; the
    weight tensors (and their scales unless ``W_FMT`` is bf16, and the two fp32 biases with
    ``BIAS_FMT``) are stage arguments, addressed through the ``W13_*`` / ``W2_*`` strides; ``ws`` is
    ``ws_bytes(width)`` of zeroed scratch the stage leaves zeroed. ``tid`` / ``bid`` / ``n_blocks`` are
    IR values, ``width`` a Python int. ``partial_only`` (a Python bool, True in the slot of an all-reduce
    stage): this rank's bf16 partial goes to ``port_out`` (the skeleton's partial slot) through ``io.store``
    (system-coherent there) and is not published -- the skeleton sums the ranks and publishes.
    """
    xb, ib, wb, ob = d.as_i64(port_x), d.as_i64(port_ids), d.as_i64(port_wts), d.as_i64(port_out)
    g13, g2 = d.as_i64(w13), d.as_i64(w2)
    s13 = d.as_i64(w13_scale) if not BF16W else None
    s2 = d.as_i64(w2_scale) if not BF16W else None
    wsb = d.as_i64(ws)
    b13 = d.as_i64(w13_bias) if BIAS_FMT else None
    b2 = d.as_i64(w2_bias) if BIAS_FMT else None
    pnw = d.as_i64(pre_norm_w) if PRE_NORM else None
    qnw = d.as_i64(post_norm_w) if POST_NORM else None
    ab = None
    if ADDEND:  # addend-only
        ab = d.as_i64(port_add)  # addend-only
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    lane = arith.AndIOp(tid_i, _ci32(WAVE - 1)).result
    wave = arith.ShRUIOp(tid_i, _ci32(6)).result
    lead = _eq(tid_i, _ci32(0))
    lds = _lds_base(LDS_BYTES)
    rsrc = d.buffer_rsrc(wsb)
    aux = ir.IntegerAttr.get(_i32(), d.CPOL[d.AGENT])
    ws_acc, ws_cnt_rj, ws_cnt_row, _ = ws_layout(width)
    se, _, sn = W13_STRIDES
    sse, ssk, ssn = W13_SCALE_STRIDES
    se2, _, sn2 = W2_STRIDES
    sse2, ssk2, ssn2 = W2_SCALE_STRIDES

    if X_HANDOFF:
        io.wait_all("port_x", THREADS)
    if ID_HANDOFF:
        io.wait_all("port_ids", THREADS)
    if WT_HANDOFF:
        io.wait_all("port_wts", THREADS)
    if ADDEND and ADD_HANDOFF:  # addend-only
        io.wait_all("port_add", THREADS)  # addend-only

    n_tasks = width * NPICK * SLICES
    rem = arith.MaxSIOp(arith.SubIOp(_ci32(n_tasks), bid_i).result, _ci32(0)).result
    task_loop = scf.ForOp(zero_idx, _to_idx(_cdiv(rem, nb_i)), one_idx)
    with ir.InsertionPoint(task_loop.body):
        task = _add(bid_i, _mul(_iv(task_loop), nb_i))
        rj = arith.DivUIOp(task, _ci32(SLICES)).result          # row * NPICK + pick
        s = arith.RemUIOp(task, _ci32(SLICES)).result
        row = arith.DivUIOp(rj, _ci32(NPICK)).result
        j = arith.RemUIOp(rj, _ci32(NPICK)).result

        # The pick's expert and routing weight (every thread reads the same word). OT-B4: picks TOPK .. NPICK - 1
        # are the appended shared experts (ids SHARED_ID0 + i, weight SHARED_SCORE); they read routed pick 0's
        # words (a valid element) and replace them.
        routed = None
        ridx = rj
        if NPICK > TOPK:
            routed = _lt(j, _ci32(TOPK))
            ridx = _add(_mul(row, _ci32(TOPK)), _sel(routed, j, _ci32(0)))
        ioff = _i64_of(_mul(ridx, _ci32(4)))
        e = _i64_of(d._raw(io.load(ib, ioff, 4)) if ID_HANDOFF else _gload(_i32(), ib, ioff, 4))
        if WT_FMT == "bf16":
            woff = _i64_of(_mul(ridx, _ci32(2)))
            bits = d._raw(io.load(wb, woff, 2)) if WT_HANDOFF else _gload(_i16(), wb, woff, 2)
            gamma = _as_f32(arith.ShLIOp(arith.ExtUIOp(_i32(), bits).result, _ci32(16)).result)
        else:
            gamma = _as_f32(d._raw(io.load(wb, ioff, 4)) if WT_HANDOFF else _gload(_i32(), wb, ioff, 4))
        if routed is not None:
            e = _sel(routed, e, _i64_of(_add(_ci32(SHARED_ID0 - TOPK), j)))
            gamma = _sel(routed, gamma, _cf32(SHARED_SCORE))

        # 1. x row into LDS; the row's second-level flag cleared.
        with d.when(lead):
            _lds_store(_ci32(0), lds, _ci32(LDS_FLAG + 4), 4)
        xrow = _i64_of(_mul(row, _ci32(HIDDEN * 2)))
        for base in range(0, X_PIECES, THREADS):
            piece = _add(tid_i, _ci32(base))
            with _maybe(None if base + THREADS <= X_PIECES else _lt(piece, _ci32(X_PIECES))):
                off = _mul(piece, _ci32(16))
                src = _add(xrow, _i64_of(off))
                v = d._raw(io.load(xb, src, 16)) if X_HANDOFF else _gload(_v4i32(), xb, src, 16)
                _lds_store(v, lds, off, 16)
        gpu.barrier()
        if PRE_NORM:
            _pre_norm(lds, pnw, tid_i, wave, lane)
        if ACT_Q:
            _quant_x(lds, wave, lane)
            gpu.barrier()

        # 2. GEMM1 + activation over the slice: local row r = 2 mm + (0 gate | 1 up), m = SLICE s + mm.
        m0 = _mul(s, _ci32(SLICE))

        def w13_n(mm, gu):
            m = _add(m0, mm)
            return _add(_mul(m, _ci32(2)), gu) if GATE_UP == "interleaved" else _add(_mul(gu, _ci32(INTER)), m)

        def w13_nrow(r):
            return w13_n(arith.DivUIOp(r, _ci32(2)).result, arith.AndIOp(r, _ci32(1)).result)

        if MX:
            def w13_row(r):
                n = w13_nrow(r)
                return (d.addr(g13, _mx_row(e, n, W13_STRIDES, HIDDEN)),
                        d.addr(s13, _mx_srow(e, n, W13_SCALE_STRIDES, 2 * INTER)))
        else:
            def w13_row(r):
                n = w13_nrow(r)
                return (_wrow(L13, g13, e, n), n)

        def x_of(g):
            return _lds_f32x32(lds, _mul(g, _ci32(64)), "bf16")

        def group_val(bases, gs, ok, accs):
            xs = x_of(gs)
            res = []
            if MX:
                g16, gsc = _mx_group(gs), _mx_sgroup(gs, W13_SCALE_STRIDES)
                # OT-B1 (W4A4): x's group scale (a power of two) times the weight's, exact
                sx = _lds_load(_f32(), lds, _add(_ci32(LDS_XS), _mul(gs, _ci32(4))), 4) if MXQ else None
                for (db, sb), acc in zip(bases, accs):
                    wv = _words(_gload(_v4i32(), db, g16, 16), 4)
                    sc = _e8m0(_u8(sb, gsc))
                    if sx is not None:
                        sc = arith.MulFOp(sc, sx).result
                    if ok is not None:
                        sc = _sel(ok, sc, _cf32(0.0))
                    res.append(math.FmaOp(_group_dot(wv, xs), sc, acc).result)
                return res
            g64 = _i64_of(gs)
            sx = None
            if ACT_Q:
                ga = arith.DivUIOp(gs, _ci32(ACT_GROUP // GROUP)).result
                sx = _lds_load(_f32(), lds, _add(_ci32(LDS_XS), _mul(ga, _ci32(4))), 4)
            kblk = arith.DivUIOp(gs, _ci32(W_BLOCK_K // GROUP)).result if FP8 else None
            for (rb, n), acc in zip(bases, accs):
                part = _dot(_decode(_wgroup_words(L13, rb, g64)), xs)
                fac = _bscale(s13, W13_SCALE_STRIDES, e, n, kblk) if FP8 else None
                if sx is not None:
                    fac = arith.MulFOp(sx, fac).result if fac is not None else sx
                if fac is None:
                    nxt = arith.AddFOp(acc, part).result
                    res.append(nxt if ok is None else _sel(ok, nxt, acc))
                else:
                    if ok is not None:
                        fac = _sel(ok, fac, _cf32(0.0))
                    res.append(math.FmaOp(part, fac, acc).result)
            return res

        def gemm1_out(r, tot, u):
            partner = _xchg_f32(tot, lane, LK1 // EPP1)
            kl = arith.AndIOp(lane, _ci32(LK1 - 1)).result
            writer = arith.AndIOp(_eq(arith.RemUIOp(kl, _ci32(LK1 // EPP1)).result, _ci32(0)),
                                  _eq(arith.AndIOp(u, _ci32(1)).result, _ci32(0))).result
            with d.when(arith.AndIOp(writer, _lt(r, _ci32(ROWS1))).result):
                mm = arith.DivUIOp(r, _ci32(2)).result
                gv, uv = tot, partner
                if BIAS_FMT:
                    eb = _mul(e, _ci64(2 * INTER * 4))
                    for which, gu in ((0, 0), (1, 1)):
                        bv = _gload(_f32(), b13, _add(eb, _i64_of(_mul(w13_n(mm, _ci32(gu)), _ci32(4)))), 4)
                        if which == 0:
                            gv = arith.AddFOp(gv, bv).result
                        else:
                            uv = arith.AddFOp(uv, bv).result
                h = _round(_act(_round(gv, GU_FMT), _round(uv, GU_FMT)), INTER_FMT)
                _lds_store(h, lds, _add(_ci32(LDS_H), _mul(mm, _ci32(4))), 4)

        _gemm1(wave, lane, row_bases=w13_row, group_val=group_val, epilogue=gemm1_out)
        gpu.barrier()
        if ACT_Q:
            _quant_h(lds, wave, lane)
            gpu.barrier()

        # 3. The slice's groups of every w2 row, added into the (row, pick) accumulators.
        acc_row = _add(_ci32(ws_acc), _mul(rj, _ci32(HIDDEN * 4)))
        if MX:
            hv = _lds_f32x32(lds, _ci32(LDS_H), "fp32")
            dbase = d.addr(g2, _mx_group(s))
            sbase = d.addr(s2, _mx_sgroup(s, W2_SCALE_STRIDES))
            # OT-B1 (W4A4): the slice's intermediate group scale
            sh = _lds_load(_f32(), lds, _ci32(LDS_HS), 4) if MXQ else None

            def gemm2(ns, oks):
                loads = [(_words(_gload(_v4i32(), dbase, _mx_row(e, n, W2_STRIDES, INTER), 16), 4),
                          _u8(sbase, _mx_srow(e, n, W2_SCALE_STRIDES, HIDDEN))) for n in ns]
                for n, ok, (words, sc) in zip(ns, oks, loads):
                    scf_ = _e8m0(sc) if sh is None else arith.MulFOp(_e8m0(sc), sh).result
                    part = arith.MulFOp(_group_dot(words, hv), scf_).result
                    with _maybe(ok):
                        d._rocdl().raw_ptr_buffer_atomic_fadd(_f32(), part, rsrc, _add(acc_row, _mul(n, _ci32(4))),
                                                         _ci32(0), aux=aux)
        else:
            hvs = [_lds_f32x32(lds, _ci32(LDS_H + 4 * GROUP * q), "fp32") for q in range(SG)]
            sh = _lds_load(_f32(), lds, _ci32(LDS_HS), 4) if ACT_Q else None
            gk0 = _mul(s, _ci32(SG))

            def gemm2(ns, oks):
                loads = []
                for n in ns:
                    rb = _wrow(L2, g2, e, n)
                    per = []
                    for q in range(SG):
                        gk = _add(gk0, _ci32(q))
                        sc = None
                        if FP8:
                            sc = _bscale(s2, W2_SCALE_STRIDES, e, n,
                                         arith.DivUIOp(gk, _ci32(W_BLOCK_K // GROUP)).result)
                        per.append((_wgroup_words(L2, rb, _i64_of(gk)), sc))
                    loads.append(per)
                for n, ok, per in zip(ns, oks, loads):
                    part = None
                    for q, (words, sc) in enumerate(per):
                        pq = _dot(_decode(words), hvs[q])
                        if sc is not None:
                            pq = arith.MulFOp(pq, sc).result
                        part = pq if part is None else arith.AddFOp(part, pq).result
                    if sh is not None:
                        part = arith.MulFOp(part, sh).result
                    with _maybe(ok):
                        d._rocdl().raw_ptr_buffer_atomic_fadd(_f32(), part, rsrc, _add(acc_row, _mul(n, _ci32(4))),
                                                         _ci32(0), aux=aux)

        _for_rows(tid_i, gemm2, UNROLL2)

        # 4. Last slice of the (row, pick): finish the expert row; last expert row of the row: combine.
        d.drain()
        gpu.barrier()
        with d.when(lead):
            old = _arrive(wsb, _add(_ci32(ws_cnt_rj), _mul(rj, _ci32(4))))
            _lds_store(arith.ExtUIOp(_i32(), _eq(old, _ci32(SLICES - 1))).result, lds, _ci32(LDS_FLAG), 4)
        gpu.barrier()
        last = _eq(_lds_load(_i32(), lds, _ci32(LDS_FLAG), 4), _ci32(1))
        with d.when(last):
            with d.when(lead):
                d.store_coherent(d.addr(wsb, _i64_of(_add(_ci32(ws_cnt_rj), _mul(rj, _ci32(4))))), _ci32(0), d.AGENT)

            def route_row(n):
                """(address, value) of element n of this pick's expert row: + b2, rounded to
                EXPERT_OUT_FMT (with POST_NORM: the unweighted row, times the norm weight with
                POST_NORM_W_FIRST)."""
                at = _add(acc_row, _mul(n, _ci32(4)))
                y = _ws_get(wsb, at)
                if BIAS_FMT:
                    y = arith.AddFOp(y, _gload(_f32(), b2, _add(_mul(e, _ci64(HIDDEN * 4)),
                                                                _i64_of(_mul(n, _ci32(4)))), 4)).result
                if POST_NORM:
                    y = _round(y, EXPERT_OUT_FMT)
                    if POST_NORM_W_FIRST:
                        y = arith.MulFOp(y, _norm_w(qnw, n, POST_NORM_W_FMT, POST_NORM_GAIN)).result
                return at, y

            if POST_NORM:
                # The row's sum of squares over the block, then y * (rsqrt(sum / HIDDEN + eps) * gamma).
                sl = scf.ForOp(zero_idx, _c_idx(NQ2), one_idx, iter_args=[_cf32(0.0)])
                with ir.InsertionPoint(sl.body):
                    n = _add(tid_i, _mul(_iv(sl), _ci32(THREADS)))
                    ok = _lt(n, _ci32(HIDDEN))
                    _, y = route_row(_sel(ok, n, _ci32(0)))
                    sq = _sel(ok, arith.MulFOp(y, y).result, _cf32(0.0))
                    scf.YieldOp([arith.AddFOp(sl.inner_iter_args[0], sq).result])
                tot = _block_sum(sl.results[0], lds, wave, lane)
                ms = arith.AddFOp(arith.DivFOp(tot, _cf32(float(HIDDEN))).result, _cf32(POST_NORM_EPS)).result
                rscale = arith.MulFOp(math.RsqrtOp(ms).result, gamma).result

            def finish(ns, oks):
                for n, ok in zip(ns, oks):
                    with _maybe(ok):
                        at, y = route_row(n)
                        if POST_NORM:
                            _ws_put(wsb, at, arith.MulFOp(y, rscale).result)
                        else:
                            _ws_put(wsb, at, _round(arith.MulFOp(y, gamma).result, EXPERT_OUT_FMT))

            _for_rows(tid_i, finish)
            d.drain()
            gpu.barrier()
            with d.when(lead):
                old = _arrive(wsb, _add(_ci32(ws_cnt_row), _mul(row, _ci32(4))))
                _lds_store(arith.ExtUIOp(_i32(), _eq(old, _ci32(NPICK - 1))).result, lds, _ci32(LDS_FLAG + 4), 4)
        gpu.barrier()
        last_row = _eq(_lds_load(_i32(), lds, _ci32(LDS_FLAG + 4), 4), _ci32(1))
        orow = _i64_of(_mul(row, _ci32(HIDDEN * 2)))
        with d.when(last_row):
            with d.when(lead):
                d.store_coherent(d.addr(wsb, _i64_of(_add(_ci32(ws_cnt_row), _mul(row, _ci32(4))))), _ci32(0),
                                 d.AGENT)

            def combine(ns, oks):
                for n, ok in zip(ns, oks):
                    with _maybe(ok):
                        jl = scf.ForOp(zero_idx, _c_idx(NPICK), one_idx, iter_args=[_cf32(0.0)])
                        with ir.InsertionPoint(jl.body):
                            at = _add(_ci32(ws_acc), _mul(_add(_mul(_add(_mul(row, _ci32(NPICK)), _iv(jl)),
                                                                     _ci32(HIDDEN)), n), _ci32(4)))
                            y = _ws_get(wsb, at)
                            _ws_put(wsb, at, _cf32(0.0))
                            acc = arith.AddFOp(jl.inner_iter_args[0], y).result
                            if COMBINE_FMT == "bf16":
                                acc = _round(acc, "bf16")
                            scf.YieldOp([acc])
                        off = _add(orow, _i64_of(_mul(n, _ci32(2))))
                        v = jl.results[0]
                        if POST_NORM and not POST_NORM_W_FIRST:
                            v = arith.MulFOp(v, _norm_w(qnw, n, POST_NORM_W_FMT, POST_NORM_GAIN)).result
                        if OUT_SCALE != 1.0:
                            # The runner scales the bf16 MoE output in place: two bf16 roundings.
                            v = arith.MulFOp(_round(v, "bf16"), _cf32(OUT_SCALE)).result
                        if ADDEND:
                            # shared_output + routed output, both bf16 tensors: one bf16 add.
                            abits = d._raw(io.load(ab, off, 2)) if ADD_HANDOFF else _gload(_i16(), ab, off, 2)
                            av = _as_f32(arith.ShLIOp(arith.ExtUIOp(_i32(), abits).result, _ci32(16)).result)
                            v = arith.AddFOp(_round(v, "bf16"), av).result
                        bits = _bf16_bits(v)
                        if OUT_HANDOFF or partial_only:
                            io.store(ob, off, bits)
                        else:
                            llvm.StoreOp(bits, d._ptr(d.addr(ob, off)), alignment=2)

            _for_rows(tid_i, combine)
        if OUT_HANDOFF and not partial_only:
            io.publish("port_out", row, enabled=last_row)
        # The next task overwrites the LDS this one read.
        gpu.barrier()
        scf.YieldOp([])


# --- standalone launcher (mk_stage.py) --------------------------------------

_CACHE = {}


def moe_experts_launcher(width: int, n_blocks: int):
    """``@flyc.jit`` launcher of a kernel that runs only this device function under ``StandaloneIO``.
    Arguments are device addresses: ``(x, ids, wts, w13, w13_scale, w2, w2_scale, [w13_bias, w2_bias,]
    ws, out)`` (bf16 weights: any address in the two scale slots, they are not read); with a pre / post
    norm or an addend: ``(x, ids, wts, w13, w13_scale, w2, w2_scale, w13_bias, w2_bias, pre_norm_w,
    post_norm_w, addend, ws, out)``, any address in the slots the stage does not read."""
    key = (int(width), int(n_blocks))
    if key in _CACHE:
        return _CACHE[key]
    w, nb = key

    if PRE_NORM or POST_NORM or ADDEND:
        @flyc.kernel(known_block_size=[THREADS, 1, 1])
        def mk_moe_experts(a_x: Int64, a_i: Int64, a_w: Int64, a_13: Int64, a_13s: Int64, a_2: Int64,
                           a_2s: Int64, a_b13: Int64, a_b2: Int64, a_pn: Int64, a_qn: Int64, a_ad: Int64,
                           a_ws: Int64, a_o: Int64):
            extra = {}
            if ADDEND:  # addend-only
                extra["port_add"] = a_ad  # addend-only
            stage_moe_experts(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                              port_x=a_x, port_ids=a_i, port_wts=a_w, w13=a_13, w13_scale=a_13s, w2=a_2,
                              w2_scale=a_2s, ws=a_ws, port_out=a_o, w13_bias=a_b13, w2_bias=a_b2,
                              pre_norm_w=a_pn, post_norm_w=a_qn, width=w, **extra)

        @flyc.jit
        def run_moe_experts(a_x: Int64, a_i: Int64, a_w: Int64, a_13: Int64, a_13s: Int64, a_2: Int64,
                            a_2s: Int64, a_b13: Int64, a_b2: Int64, a_pn: Int64, a_qn: Int64, a_ad: Int64,
                            a_ws: Int64, a_o: Int64, stream: Stream = Stream(None)):
            mk_moe_experts(a_x, a_i, a_w, a_13, a_13s, a_2, a_2s, a_b13, a_b2, a_pn, a_qn, a_ad, a_ws, a_o).launch(
                grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)
    elif BIAS_FMT:
        @flyc.kernel(known_block_size=[THREADS, 1, 1])
        def mk_moe_experts(a_x: Int64, a_i: Int64, a_w: Int64, a_13: Int64, a_13s: Int64, a_2: Int64,
                           a_2s: Int64, a_b13: Int64, a_b2: Int64, a_ws: Int64, a_o: Int64):
            stage_moe_experts(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                              port_x=a_x, port_ids=a_i, port_wts=a_w, w13=a_13, w13_scale=a_13s, w2=a_2,
                              w2_scale=a_2s, ws=a_ws, port_out=a_o, w13_bias=a_b13, w2_bias=a_b2, width=w)

        @flyc.jit
        def run_moe_experts(a_x: Int64, a_i: Int64, a_w: Int64, a_13: Int64, a_13s: Int64, a_2: Int64,
                            a_2s: Int64, a_b13: Int64, a_b2: Int64, a_ws: Int64, a_o: Int64,
                            stream: Stream = Stream(None)):
            mk_moe_experts(a_x, a_i, a_w, a_13, a_13s, a_2, a_2s, a_b13, a_b2, a_ws, a_o).launch(
                grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)
    else:
        @flyc.kernel(known_block_size=[THREADS, 1, 1])
        def mk_moe_experts(a_x: Int64, a_i: Int64, a_w: Int64, a_13: Int64, a_13s: Int64, a_2: Int64,
                           a_2s: Int64, a_ws: Int64, a_o: Int64):
            stage_moe_experts(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                              port_x=a_x, port_ids=a_i, port_wts=a_w, w13=a_13, w13_scale=a_13s, w2=a_2,
                              w2_scale=a_2s, ws=a_ws, port_out=a_o, width=w)

        @flyc.jit
        def run_moe_experts(a_x: Int64, a_i: Int64, a_w: Int64, a_13: Int64, a_13s: Int64, a_2: Int64,
                            a_2s: Int64, a_ws: Int64, a_o: Int64, stream: Stream = Stream(None)):
            mk_moe_experts(a_x, a_i, a_w, a_13, a_13s, a_2, a_2s, a_ws, a_o).launch(
                grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_moe_experts.func.__name__ = f"mk_moe_experts_w{w}_b{nb}"
    _CACHE[key] = run_moe_experts
    return run_moe_experts
