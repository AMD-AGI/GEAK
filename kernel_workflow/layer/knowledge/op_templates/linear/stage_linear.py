"""op template ``linear`` -- decode GEMV (bf16 or fp8 block-scaled weight) as a fused-stage device function.

Copy this file into ``kernel_src/stage_<id>.py`` and fill it with ``params.py`` (``fill`` renders the
parameter block and the output-port block, renames the device function to ``stage_<id>`` and the
``port_*`` arguments and io port literals to the stage's port names: the gate requires every ``io``
call to name a real port as a string literal). Nothing outside those blocks is meant to be edited for
a new shape.

What it computes, per row ``r`` of ``WIDTH`` and weight row ``n`` of ``W_ROWS``::

    bf16 weight:   y[r, n] = sum_k x[r, k] * W[n, k]
    fp8 weight:    y[r, n] = sum_kb ( sum_{k in kb} a[r, k] * Wq[n, k] ) * sa[r, kb] * ws[n // BLOCK_N, kb]
                   a = ACT_FMT(x / sa) with sa = max(amax_kb |x[r, k]|, ACT_EPS) / ACT_MAX   (ACT_FMT set)
                   a = x, sa = 1                                                           (ACT_FMT "")
    z[r, n]        = y + bias[n]                          (BIAS_FMT "": bias added in fp32)
                   = bf16(y) + bias[n]                    (BIAS_FMT "bf16": the GEMM output is rounded first)

Without an epilogue the output is ``bf16(z)``: one ``[rows, N]`` port, or several output ports that
split the ``N`` columns contiguously (``OUTPUTS``: ``[rows, n]`` ports or ``[rows, heads, dim]`` ones).
With ``OUT_ROWS`` (a packed projection split by offsets, or by per-head runs) the ports' columns are not the
weight rows in order: column ``j`` of a port segment ``{cols, off, run, stride}`` is weight row
``off + (j // run) * stride + j % run`` (its block scale row and bias element follow the weight row); the
segments of all ports are one permutation of the ``N`` weight rows.

With an epilogue (``EPILOGUE``) the weight has ``W_ROWS = 2 N`` rows, gate and up (``GATE_UP``
"concat": gate rows ``[0, N)`` then up rows ``[N, 2N)``; "interleaved": gate ``2c``, up ``2c + 1``), and
the one ``[rows, N]`` output is::

    g, u = EPI_IN_FMT(z[gate row]), EPI_IN_FMT(z[up row])       ("bf16": the backend stores gate_up in bf16)
    silu_mul:       out = bf16( EPI_ACT_FMT(g / (1 + exp(-g))) * u )
    gelu_tanh_mul:  out = bf16( EPI_ACT_FMT(0.5 g (1 + tanh(sqrt(2/pi) (g + 0.044715 g^3)))) * u )
    swigluoai:      g' = min(g, EPI_LIMIT), u' = clamp(u, -EPI_LIMIT, EPI_LIMIT)
                    out = bf16( (u' + 1) * EPI_ACT_FMT(g' / (1 + exp(-EPI_ALPHA g'))) )
    situ_mul:       u' = EPI_LBETA tanh(u / EPI_LBETA) (EPI_LBETA 0: u' = u)
                    out = bf16( EPI_ACT_FMT(EPI_BETA tanh(g / EPI_BETA) / (1 + exp(-g))) * u' )
                    (tanh(z) = 1 - 2 / (1 + exp(2 z)), exp through exp2)
    silu_mul_clamp: g' = min(g, EPI_LIMIT), u' = clamp(u, -EPI_LIMIT, EPI_LIMIT)
                    out = bf16( EPI_ACT_FMT(g' / (1 + exp(-g'))) * u' )

All arithmetic is fp32; fp8 x fp8 products are exact in fp32. The switches that a GEMV signature does
not show, and that the backend decides, are parameters (read them off ``op_spec.native_sources``):

- ``ACT_FMT``: the backend quantises its bf16 activation **dynamically per group of ``ACT_GROUP``** to
  fp8 before an fp8 block-scaled GEMM (vLLM ``activation_scheme: dynamic``); a kernel that skips it
  is more accurate than the backend and about twice as far from it. ``ACT_SCALE`` is how the group
  scale is formed: ``"fp32"`` (``amax * (1 / ACT_MAX)``) or ``"ue8m0"`` (rounded up to a power of two).
  ``ACT_MAX`` is the fp8 value the group amax maps to (and the clamp): vLLM's C / Triton group quant use
  224 on FNUZ, aiter's HIP quant the format's finite max (240 FNUZ, 448 OCP).
  ``ACT_SCALE_OP`` / ``ACT_Q_OP`` say whether the scale and the quotient are an fp32 division or a
  multiply by the fp32 reciprocal: one ulp apart, which flips individual elements at fp8 ties.
- ``W_FMT`` is the format the weight is **loaded** in -- on gfx942 that is ``fp8_e4m3fnuz``, not the
  checkpoint's ``e4m3fn``.
- ``BIAS_FMT``: whether the bias is added in the GEMM's fp32 epilogue or to the already-rounded output.
- ``EPI_IN_FMT`` / ``EPI_ACT_FMT``: whether the gate / up values are rounded to bf16 before the
  activation (a separate act kernel reads the GEMM's stored bf16 output) and whether the activated
  gate is rounded to bf16 before the multiply (vLLM's C++ silu / gelu kernels; not its Inductor
  path, not swigluoai).

The weight is ``W[n, k]`` at element ``n * W_ROW_STRIDE + k`` (row-major, possibly padded rows); the
block scale ``ws[i, j]`` (fp32) at element ``i * S_ROW_STRIDE + j * S_COL_STRIDE``. A B-preshuffled
weight (``W_TILE`` set: tiles of ``n`` rows by a contiguous K run of ``k`` elements) has ``W[n, k]`` at
element ``(n // W_TILE.n) * n_tile + (n % W_TILE.n) * n_in + (k // W_TILE.k) * k_tile + k % W_TILE.k``
and is read one 8-byte word (8 fp8 / 4 bf16 elements of one run) at a time; nothing else changes.

Parallelism: a task is one **tile** of an output port, over all rows -- 16 columns of a ``[rows, n]``
port or one head of a ``[rows, heads, dim]`` port, the hand-off tile units of those ports -- numbered
port by port, and owned by ``bid == t mod n_blocks`` through a grid-stride loop, so the stage is
correct for any ``n_blocks >= 1`` and no task straddles two ports. A tile is computed 16 columns at a
time (a head whose ``dim`` is not a multiple of 16 masks the last chunk). Inside a chunk each wave owns
``16 / (THREADS / 64)`` output columns (with an epilogue, their gate and up rows); its 64 lanes stride
over K, lane ``L`` taking 8 consecutive elements at ``512 c + 8 L``, so the weight of a row is read
once with 8-byte loads and each activation chunk is loaded (and quantised) once per wave for all of
the wave's rows. A quantisation group of ``ACT_GROUP`` elements is held by ``ACT_GROUP / 8`` adjacent
lanes, which find its amax with a ``ds_bpermute`` XOR butterfly; the per-lane partial dots meet in one
more butterfly at the end. No LDS, no CTA barrier.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, math, scf
from flydsl.expr import rocdl
from flydsl.expr.typing import Int64, Stream

from mk_runtime import device as d
from mk_runtime.stage_io import StandaloneIO

# --- parameters (params.py renders this block from op_spec.json) -------------
# Placeholder values: the build always renders this block, so nothing below is a default.
WIDTH = 1                       # rows per call; one build per width
K = 1024                        # input features (reduction length), a multiple of 16
N = 256                         # output features, a multiple of 16
W_FMT = "bf16"                  # weight format as loaded: "bf16" or the arch's fp8
W_ROW_STRIDE = 1024             # weight elements between consecutive output rows (>= K)
BLOCK_N = 0                     # fp8 block-scale tile rows (0 without block scales)
BLOCK_K = 0                     # fp8 block-scale tile columns (0 without block scales)
S_ROW_STRIDE = 0                # scale elements between block rows
S_COL_STRIDE = 0                # scale elements between block columns
ACT_FMT = ""                    # dynamic per-group activation quant format; "" = keep bf16
ACT_GROUP = 0                   # activation quant group length (= BLOCK_K)
ACT_SCALE = ""                  # group scale: "fp32" = amax / max, "ue8m0" = power of two above it
ACT_EPS = 0.0                   # amax floor of the activation quant
ACT_SCALE_OP = ""               # scale = amax * (1 / max) ("mul_recip") or amax / max ("div")
ACT_Q_OP = ""                   # q = x / scale ("div") or x * (1 / scale) ("mul_recip")
BIAS = False                    # a bias vector is added
BIAS_FMT = ""                   # "" = bias added in fp32; "bf16" = added to the bf16-rounded output
X_PORT = "x"                    # input port name
OUT_PORT = "out"                # output port name
X_HANDOFF = True                # X_PORT is a hand-off port (wait + sc1 loads)
OUT_HANDOFF = True              # OUT_PORT is a hand-off port (sc1 stores + publish)
WEIGHT_PATH = "proj.weight"     # the weight's attribute path on the framework layer
SCALE_PATH = ""                 # the block scale's attribute path ("" without one)
BIAS_PATH = ""                  # the bias's attribute path ("" without one)
THREADS = 256                   # threads per block, from the skeleton
OUTPUTS = []                    # several output ports along N: [{port, n0, n1, head, handoff}]; [] = OUT_PORT
EPILOGUE = ""                   # gated activation of a gate|up weight; "" = none
GATE_UP = ""                    # "concat" (gate rows then up rows) or "interleaved" (g0, u0, g1, ...)
EPI_IN_FMT = ""                 # "bf16" = gate / up rounded to bf16 before the activation
EPI_ACT_FMT = ""                # "bf16" = the activated gate rounded to bf16 before the multiply
EPI_ALPHA = 0.0                 # swigluoai: g * sigmoid(EPI_ALPHA * g)
EPI_LIMIT = 0.0                 # swigluoai: g = min(g, L), u = clamp(u, -L, L)
AR = False                      # tp > 1: the standalone launcher all-reduces the ranks' bf16 partials
AR_ROUND = ""                   # "rne" | "trunc": how that all-reduce rounds its fp32 sum ("" without one)
ACT_MAX = 0.0                   # activation quant: a group's amax maps to this fp8 value (0.0 without the quant)
EPI_BETA = 0.0                  # situ_mul: beta * tanh(g / beta) * sigmoid(g) (0.0 = not situ)
EPI_LBETA = 0.0                 # situ_mul: up = LBETA * tanh(u / LBETA); 0.0 = up as is
VEC16 = False                   # perf: 16 K elements per lane per step instead of 8 (half the K steps)
SPLIT_K = 0                     # perf: K segments per output tile (0 = no split; >1: the last arrival sums them in order)
KSEG = 0                        # perf: K elements per segment (a multiple of the quant group / scale block)
# --- end of parameters -------------------------------------------------------
# Optional parameters: params.render writes them only when their switch is on, so the block of a shape
# without one is unchanged; their off values are set here.
W_TILE = globals().get("W_TILE") or {}  # B-preshuffled weight tile {n, k, n_tile, k_tile, n_in}; {} = row-major
OUT_ROWS = globals().get("OUT_ROWS") or []  # per output port its weight-row segments; [] = contiguous in port order

WAVE = 64
TILE_COLS = 16
VEC = 16 if VEC16 else 8        # weight / activation elements per lane per step
STEP = VEC * WAVE               # K covered by one wave step
SEG_K = KSEG if SPLIT_K > 1 else K
K_STEPS = -(-SEG_K // STEP)
NWAVES = THREADS // WAVE
CPW = TILE_COLS // NWAVES       # output columns per wave
FP8 = W_FMT != "bf16"
WSIZE = 1 if FP8 else 2
FP8_MAX = ACT_MAX               # the activation quant's group max (224 or the format's 240 / 448)
GROUP_LANES = ACT_GROUP // VEC if ACT_FMT else 1
EPI = bool(EPILOGUE)
W_ROWS = 2 * N if EPI else N    # weight rows: the gate and up rows of every output column with an epilogue
RPC = 2 if EPI else 1           # weight rows per output column
# The output ports in N order; without OUTPUTS the one [rows, N] port of OUT_PORT.
PORTS = [dict(prt) for prt in OUTPUTS] or [{"port": OUT_PORT, "n0": 0, "n1": N, "head": 0, "handoff": OUT_HANDOFF}]
TCOLS = [prt["head"] or TILE_COLS for prt in PORTS]             # columns of one tile of each port
NTILES = [(prt["n1"] - prt["n0"]) // tc for prt, tc in zip(PORTS, TCOLS)]
TASKS = sum(NTILES)             # one task per output tile, over all rows
MAX_OUTPUTS = 4                 # address arguments of the standalone launcher
LOG2E = 1.4426950408889634
GELU_2C = 2.0 * 0.7978845608028654     # 1 + tanh(z) = 2 / (1 + exp(-2 z)), z = sqrt(2/pi) (g + 0.044715 g^3)


# --- IR type / const helpers ------------------------------------------------

def _i16(): return ir.IntegerType.get_signless(16)
def _i32(): return ir.IntegerType.get_signless(32)
def _i64(): return ir.IntegerType.get_signless(64)
def _f32(): return ir.F32Type.get()
def _bf16(): return ir.BF16Type.get()
def _idxt(): return ir.IndexType.get()


def _cf32(val): return arith.ConstantOp(_f32(), ir.FloatAttr.get(_f32(), float(val))).result
def _ci32(val): return arith.ConstantOp(_i32(), ir.IntegerAttr.get(_i32(), int(val))).result
def _ci64(val): return arith.ConstantOp(_i64(), ir.IntegerAttr.get(_i64(), int(val))).result
def _c_idx(val): return arith.ConstantOp(_idxt(), ir.IntegerAttr.get(_idxt(), int(val))).result


def _to_idx(x_i32):
    return arith.IndexCastOp(_idxt(), arith.ExtSIOp(_i64(), x_i32).result).result


def _i64_of(x_i32):
    return arith.ExtSIOp(_i64(), x_i32).result


def _cdiv(a_i32, b_i32):
    return arith.DivUIOp(arith.SubIOp(arith.AddIOp(a_i32, b_i32).result, _ci32(1)).result, b_i32).result


def _add(a_i32, b_i32):
    return arith.AddIOp(a_i32, b_i32).result


def _mul(a_i32, b_i32):
    return arith.MulIOp(a_i32, b_i32).result


# --- element access / rounding ----------------------------------------------

def _bf16_bits_to_f32(bits_i16):
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits_i16).result).result


def _bf16_round(v_f32):
    return arith.ExtFOp(_f32(), arith.TruncFOp(_bf16(), v_f32).result).result


def _bf16x4(word_i64):
    """The four bf16 of an 8-byte word as f32, lowest address first."""
    return [_bf16_bits_to_f32(arith.TruncIOp(_i16(), arith.ShRUIOp(word_i64, _ci64(16 * sh)).result).result)
            for sh in range(4)]


def _fp8x8(word_i64):
    """The eight fp8 (the arch's format) of an 8-byte word as f32, lowest address first."""
    vals = []
    for half in range(2):
        w32 = arith.TruncIOp(_i32(), arith.ShRUIOp(word_i64, _ci64(32 * half)).result).result
        vals += [rocdl.cvt_f32_fp8(_f32(), w32, byte_i) for byte_i in range(4)]
    return vals


def _fp8_round(v_f32):
    """``v_f32`` through the arch's fp8 (``cvt_pk_fp8_f32``: FNUZ on gfx942, OCP e4m3 on gfx950)."""
    packed = rocdl.cvt_pk_fp8_f32(_i32(), v_f32, v_f32, _ci32(0), False)
    return rocdl.cvt_f32_fp8(_f32(), packed, 0)


def _load_x8(io, base_i64, off_i64):
    """The ``VEC`` bf16 activations at byte offset ``off`` (16-byte aligned) as f32."""
    words = []
    for half in range(VEC // 4):
        half_off = arith.AddIOp(off_i64, _ci64(8 * half)).result
        if X_HANDOFF:
            words.append(d._raw(io.load(base_i64, half_off, 8)))
        else:
            words.append(llvm.LoadOp(_i64(), d._ptr(d.addr(base_i64, half_off)), alignment=8).result)
    return [val for word in words for val in _bf16x4(word)]


def _load_w8(base_i64, off_i64):
    """The ``VEC`` weights at byte offset ``off`` (a stage argument: plain loads)."""
    if FP8:
        vals = []
        for wq in range(VEC // 8):
            vals += _fp8x8(llvm.LoadOp(_i64(), d._ptr(d.addr(base_i64, arith.AddIOp(off_i64, _ci64(8 * wq)).result)),
                                       alignment=8).result)
        return vals
    vals = []
    for half in range(VEC // 4):
        half_off = arith.AddIOp(off_i64, _ci64(8 * half)).result
        vals += _bf16x4(llvm.LoadOp(_i64(), d._ptr(d.addr(base_i64, half_off)), alignment=8).result)
    return vals


def _tile_row_off(wrow_i32):
    """Byte offset of weight row ``wrow`` in a B-preshuffled weight (``W_TILE``): its tile row and its row
    inside the tile."""
    tn = _ci32(W_TILE["n"])
    elems = arith.AddIOp(
        arith.MulIOp(_i64_of(arith.DivUIOp(wrow_i32, tn).result), _ci64(W_TILE["n_tile"])).result,
        arith.MulIOp(_i64_of(arith.RemUIOp(wrow_i32, tn).result), _ci64(W_TILE["n_in"])).result).result
    return arith.MulIOp(elems, _ci64(WSIZE)).result


def _tile_k_offs(ks_i32):
    """Byte offsets (from the row's) of the ``VEC`` weights at K ``ks`` of a B-preshuffled weight, one per
    8-byte word: word ``q`` holds K ``ks + q * (8 / WSIZE)`` on, inside one contiguous K run of the tile
    (params.derive checks the run holds whole words)."""
    per_word = 8 // WSIZE
    tk = _ci32(W_TILE["k"])
    offs = []
    for wi in range(VEC // per_word):
        kq = _add(ks_i32, _ci32(wi * per_word))
        elems = arith.AddIOp(
            arith.MulIOp(_i64_of(arith.DivUIOp(kq, tk).result), _ci64(W_TILE["k_tile"])).result,
            _i64_of(arith.RemUIOp(kq, tk).result)).result
        offs.append(arith.MulIOp(elems, _ci64(WSIZE)).result)
    return offs


def _load_w_words(base_i64, offs):
    """The ``VEC`` weights from 8-byte words at the byte offsets ``offs`` (a stage argument: plain loads)."""
    vals = []
    for off_i64 in offs:
        word = llvm.LoadOp(_i64(), d._ptr(d.addr(base_i64, off_i64)), alignment=8).result
        vals += _fp8x8(word) if FP8 else _bf16x4(word)
    return vals


def _shuffle(v_f32, lane_i32, off):
    partner = arith.XOrIOp(lane_i32, _ci32(off)).result
    idx = arith.ShLIOp(partner, _ci32(2)).result
    got = rocdl.ds_bpermute(_i32(), idx, llvm.BitcastOp(_i32(), v_f32).result)
    return llvm.BitcastOp(_f32(), d._raw(got)).result


def _wave_reduce_sum(acc_f32, lane_i32):
    """Sum over the 64 lanes of a wave (XOR butterfly over ``ds_bpermute``); every lane gets it."""
    for off in (1, 2, 4, 8, 16, 32):
        acc_f32 = arith.AddFOp(acc_f32, _shuffle(acc_f32, lane_i32, off)).result
    return acc_f32


def _group_max(v_f32, lane_i32):
    """Max over the ``GROUP_LANES`` aligned lanes holding one quantisation group."""
    off = 1
    while off < GROUP_LANES:
        v_f32 = arith.MaximumFOp(v_f32, _shuffle(v_f32, lane_i32, off)).result
        off *= 2
    return v_f32


def _act_scale(amax_f32):
    """The group scale from the group amax, as the backend forms it."""
    floor = arith.MaximumFOp(amax_f32, _cf32(ACT_EPS)).result
    if ACT_SCALE_OP == "div":
        scl = arith.DivFOp(floor, _cf32(FP8_MAX)).result
    else:
        scl = arith.MulFOp(floor, _cf32(1.0 / FP8_MAX)).result
    if ACT_SCALE != "ue8m0":
        return scl
    # exp2(ceil(log2(scl))) exactly, on the bits: a positive normal scale with a non-zero mantissa
    # moves up one binade, then the mantissa is cleared.
    bits = llvm.BitcastOp(_i32(), scl).result
    mant = arith.AndIOp(bits, _ci32(0x7FFFFF)).result
    expo = arith.AndIOp(bits, _ci32(0x7F800000)).result
    nxt = arith.AddIOp(expo, _ci32(0x800000)).result
    exact = d._cmp(arith.CmpIPredicate.eq, mant, _ci32(0))
    return llvm.BitcastOp(_f32(), arith.SelectOp(exact, expo, nxt).result).result


def _quantise(xs, lane_i32):
    """``(qa, sa)``: the group's activations on the ``ACT_FMT`` grid (as f32) and its scale."""
    amax = math.AbsFOp(xs[0]).result
    for val in xs[1:]:
        amax = arith.MaximumFOp(amax, math.AbsFOp(val).result).result
    sa = _act_scale(_group_max(amax, lane_i32))
    hi, lo = _cf32(FP8_MAX), _cf32(-FP8_MAX)
    if ACT_Q_OP == "mul_recip":
        inv = arith.DivFOp(_cf32(1.0), sa).result
        quots = [arith.MulFOp(val, inv).result for val in xs]
    else:
        quots = [arith.DivFOp(val, sa).result for val in xs]
    qa = [_fp8_round(arith.MinimumFOp(arith.MaximumFOp(qv, lo).result, hi).result) for qv in quots]
    return qa, sa


# --- the epilogue -------------------------------------------------------------

def _sigmoid_mul(num_f32, arg_f32):
    """``num / (1 + exp(-arg))`` (exp through exp2, as the act kernels' expf)."""
    ex = math.Exp2Op(arith.MulFOp(arg_f32, _cf32(-LOG2E)).result).result
    return arith.DivFOp(num_f32, arith.AddFOp(_cf32(1.0), ex).result).result


def _activated(gate_v):
    """The activated gate of ``EPILOGUE`` (before ``EPI_ACT_FMT`` and the multiply)."""
    if EPILOGUE == "silu_mul":
        return _sigmoid_mul(gate_v, gate_v)
    if EPILOGUE == "gelu_tanh_mul":
        # 0.5 g (1 + tanh(z)) = g / (1 + exp(-2 z)), z = sqrt(2/pi) (g + 0.044715 g^3)
        cube = arith.MulFOp(arith.MulFOp(gate_v, gate_v).result, gate_v).result
        inner = arith.AddFOp(gate_v, arith.MulFOp(_cf32(0.044715), cube).result).result
        return _sigmoid_mul(gate_v, arith.MulFOp(_cf32(GELU_2C), inner).result)
    if EPILOGUE == "swigluoai":
        gc = arith.MinimumFOp(gate_v, _cf32(EPI_LIMIT)).result
        return _sigmoid_mul(gc, arith.MulFOp(gc, _cf32(EPI_ALPHA)).result)
    if EPILOGUE == "silu_mul_clamp":
        gc = arith.MinimumFOp(gate_v, _cf32(EPI_LIMIT)).result
        return _sigmoid_mul(gc, gc)
    if EPILOGUE == "situ_mul":
        # beta tanh(g / beta) sigmoid(g)
        return _sigmoid_mul(arith.MulFOp(_cf32(EPI_BETA), _tanh(arith.DivFOp(gate_v, _cf32(EPI_BETA)).result)).result,
                            gate_v)
    raise ValueError(f"EPILOGUE {EPILOGUE!r}: params.derive accepts silu_mul, gelu_tanh_mul, swigluoai, situ_mul or "
                     "silu_mul_clamp")


def _tanh(z_f32):
    """``tanh(z) = 1 - 2 / (1 + exp(2 z))`` in fp32 (exp through exp2; saturates to +-1 for large |z|)."""
    ex = math.Exp2Op(arith.MulFOp(z_f32, _cf32(2.0 * LOG2E)).result).result
    return arith.SubFOp(_cf32(1.0), arith.DivFOp(_cf32(2.0), arith.AddFOp(_cf32(1.0), ex).result).result).result


def _epilogue(gate_v, up_v):
    """One output value from the fp32 gate and up values of its column."""
    if EPI_IN_FMT == "bf16":
        gate_v, up_v = _bf16_round(gate_v), _bf16_round(up_v)
    act_v = _activated(gate_v)
    if EPI_ACT_FMT == "bf16":
        act_v = _bf16_round(act_v)
    if EPILOGUE == "swigluoai":
        uc = arith.MaximumFOp(arith.MinimumFOp(up_v, _cf32(EPI_LIMIT)).result, _cf32(-EPI_LIMIT)).result
        return arith.MulFOp(arith.AddFOp(uc, _cf32(1.0)).result, act_v).result
    if EPILOGUE == "silu_mul_clamp":
        up_v = arith.MaximumFOp(arith.MinimumFOp(up_v, _cf32(EPI_LIMIT)).result, _cf32(-EPI_LIMIT)).result
    if EPILOGUE == "situ_mul" and EPI_LBETA:
        up_v = arith.MulFOp(_cf32(EPI_LBETA), _tanh(arith.DivFOp(up_v, _cf32(EPI_LBETA)).result)).result
    return arith.MulFOp(act_v, up_v).result


def _mapped_row(out_j, col_i32):
    """The weight row (i32) of column ``col`` (``[n0, n1)`` of output ``out_j``) through ``OUT_ROWS[out_j]``: the
    port's segments one after the other, column ``j`` of a segment at row ``off + (j // run) * stride + j % run``
    (a select over the segments, the later one wherever its first column is reached)."""
    c = arith.SubIOp(col_i32, _ci32(PORTS[out_j]["n0"])).result
    row, start = None, 0
    for seg in OUT_ROWS[out_j]:
        j = arith.SubIOp(c, _ci32(start)).result
        if seg["run"] == seg["cols"]:
            r = _add(j, _ci32(seg["off"]))
        else:
            run = _ci32(seg["run"])
            r = _add(_add(_mul(arith.DivUIOp(j, run).result, _ci32(seg["stride"])), arith.RemUIOp(j, run).result),
                     _ci32(seg["off"]))
        if row is None:
            row = r
        else:
            row = arith.SelectOp(d._cmp(arith.CmpIPredicate.sge, c, _ci32(start)), r, row).result
        start += seg["cols"]
    return row


def _weight_rows(col_i32, out_j=None):
    """The weight rows (i32) of output column ``col``: itself (through ``OUT_ROWS`` when the ports carry a row
    map), or its gate and up rows."""
    if not EPI:
        return [_mapped_row(out_j, col_i32)] if OUT_ROWS else [col_i32]
    if GATE_UP == "interleaved":
        two = _mul(col_i32, _ci32(2))
        return [two, _add(two, _ci32(1))]
    return [col_i32, _add(col_i32, _ci32(N))]


# --- output ports (params.py renders this block from op_spec.json) -----------
def _publish(io, out_j, tile):
    """``io.publish`` of ``tile`` of output ``out_j`` (a Python int): one literal port name per output
    (with SPLIT_K > 1 the rendered block takes ``enabled``: posted only by the tile's last arrival)."""
    io.publish("port_out", tile)
# --- end of output ports ------------------------------------------------------


# --- split-K (perf variant) ---------------------------------------------------
# ws layout (fp32 words): partial[(gtile * SPLIT_K + seg) * PSTRIDE + (row * RPC + ri) * 16 + c] for the 16
# columns c of a tile, then one i32 arrival counter per tile at word CNT_BASE + gtile (PSTRIDE / CNT_BASE at the
# fill's WIDTH; a call at another width uses the same layout at its own width: ws_words(width)). Every call leaves the
# counters zero again (the last arrival resets its tile's).
PSTRIDE = WIDTH * RPC * TILE_COLS
CNT_BASE = TASKS * SPLIT_K * PSTRIDE


def ws_words(width):
    """fp32 / i32 words of split-K scratch for ``width`` rows (0 without a split)."""
    if SPLIT_K <= 1:
        return 0
    return TASKS * SPLIT_K * width * RPC * TILE_COLS + TASKS


def _arrive(wsb, word_i32):
    return llvm.AtomicRMWOp(llvm.AtomicBinOp.add, d._ptr(d.addr(wsb, _i64_of(_mul(word_i32, _ci32(4))))), _ci32(1),
                            llvm.AtomicOrdering.monotonic, syncscope=d.AGENT, alignment=4).result


def _ws_addr(wsb, word_i32):
    return d.addr(wsb, _i64_of(_mul(word_i32, _ci32(4))))


def _store_value(io, ob, prt, pcols, col_i32, row, res_f32, partial_only):
    bits = llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), res_f32).result).result
    off = arith.AddIOp(_i64_of(_mul(arith.SubIOp(col_i32, _ci32(prt["n0"])).result, _ci32(2))),
                       _ci64(row * pcols * 2)).result
    if prt["handoff"] or partial_only:
        io.store(ob, off, bits)
    else:
        llvm.StoreOp(bits, d._ptr(d.addr(ob, off)), alignment=2)


def _split_finish(io, out_j, ob, base_col, sums, cols, rows, ctx_, seg, gtile):
    """Store this segment's partials, arrive on the tile's counter; the last arrival (wave 0, lanes 0..15:
    one column each) sums the SPLIT_K partials in segment order 0, 1, ... (the result does not depend on which
    block arrived last: no atomic float add), adds the bias, applies the epilogue and stores."""
    xb, wb, sb, bb, wave, lane, lane0, width, partial_only, rank, wsb, tid = ctx_
    pstride = width * RPC * TILE_COLS            # the layout at this call's width (ws_words(width)), not WIDTH's
    cnt_base = TASKS * SPLIT_K * pstride
    prt = PORTS[out_j]
    pcols = prt["n1"] - prt["n0"]
    nrows = len(rows)
    base_w = _mul(_add(_mul(gtile, _ci32(SPLIT_K)), seg), _ci32(pstride))
    with d.when(lane0):
        for cc in range(CPW):
            cin = _add(_mul(wave, _ci32(CPW)), _ci32(cc))          # column within the tile
            for row in range(width):
                for ri in range(RPC):
                    w_ = _add(base_w, _add(_ci32((row * RPC + ri) * TILE_COLS), cin))
                    pval = sums[row * nrows + cc * RPC + ri]
                    d.store_coherent(_ws_addr(wsb, w_), llvm.BitcastOp(_i32(), pval).result, d.AGENT)
    d.drain()
    from flydsl.expr import gpu
    gpu.barrier()
    lead = d._cmp(arith.CmpIPredicate.eq, d.as_i32(tid), _ci32(0))
    lead_wave = d._cmp(arith.CmpIPredicate.eq, wave, _ci32(0))
    cnt = _add(_ci32(cnt_base), gtile)
    route = scf.IfOp(lead_wave, [_i32()], has_else=True)
    with ir.InsertionPoint(route.then_block):
        arrive = scf.IfOp(lead, [_i32()], has_else=True)
        with ir.InsertionPoint(arrive.then_block):
            scf.YieldOp([_arrive(wsb, cnt)])
        with ir.InsertionPoint(arrive.else_block):
            scf.YieldOp([_ci32(-1)])
        seen = d._raw(rocdl.readlane(_i32(), arrive.results[0], _ci32(0)))
        last = d._cmp(arith.CmpIPredicate.eq, seen, _ci32(SPLIT_K - 1))
        with d.when(last):
            with d.when(lead):
                d.store_coherent(_ws_addr(wsb, cnt), _ci32(0), d.AGENT)
            mine = d._cmp(arith.CmpIPredicate.ult, lane, _ci32(TILE_COLS))
            with d.when(mine):
                col = _add(base_col, lane)
                tile_w = _mul(gtile, _ci32(SPLIT_K * pstride))
                if BIAS:
                    brow = _weight_rows(col, out_j)
                for row in range(width):
                    vals = []
                    for ri in range(RPC):
                        acc = None
                        for sg in range(SPLIT_K):
                            w_ = _add(tile_w, _add(_ci32(sg * pstride + (row * RPC + ri) * TILE_COLS), lane))
                            pv = llvm.BitcastOp(_f32(), d.load_coherent(_ws_addr(wsb, w_), 4, d.AGENT)).result
                            acc = pv if acc is None else arith.AddFOp(acc, pv).result
                        vals.append(acc)
                    if BIAS:
                        bvs = []
                        for ri in range(RPC):
                            bv = _bf16_bits_to_f32(llvm.LoadOp(_i16(), d._ptr(d.addr(bb, _i64_of(
                                _mul(brow[ri], _ci32(2))))), alignment=2).result)
                            if partial_only:
                                rank0 = d._cmp(arith.CmpIPredicate.eq, d.as_i32(rank), _ci32(0))
                                bv = arith.SelectOp(rank0, bv, _cf32(0.0)).result
                            bvs.append(bv)
                        vals = [arith.AddFOp(_bf16_round(val) if BIAS_FMT == "bf16" else val, bvs[ri]).result
                                for ri, val in enumerate(vals)]
                    res = _epilogue(vals[0], vals[1]) if EPI else vals[0]
                    _store_value(io, ob, prt, pcols, col, row, res, partial_only)
        scf.YieldOp([seen])
    with ir.InsertionPoint(route.else_block):
        scf.YieldOp([_ci32(-1)])
    return route.results[0]


# --- device function --------------------------------------------------------

def _chunk(io, out_j, ob, base_col, end_col, ctx_, seg=None, gtile=None):
    """The <= 16 output columns ``[base_col, base_col + 16)`` of output ``out_j`` (``end_col``: the
    tile's end, given when its tile is not a multiple of 16 columns, so the chunk is masked to it).
    With ``SPLIT_K > 1``: only K segment ``seg`` (i32) of global tile ``gtile`` (i32); returns the verdict
    (i32, uniform in wave 0: SPLIT_K - 1 when this task was the tile's last arrival) -- else None."""
    xb, wb, sb, bb, wave, lane, lane0, width, partial_only, rank = ctx_[:10]
    prt = PORTS[out_j]
    pcols = prt["n1"] - prt["n0"]
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    col0 = _add(base_col, _mul(wave, _ci32(CPW)))
    cols = [_add(col0, _ci32(cc)) for cc in range(CPW)]
    oks = None
    if end_col is not None:
        oks = [d._cmp(arith.CmpIPredicate.ult, col, end_col) for col in cols]
        cols = [arith.SelectOp(ok, col, base_col).result for ok, col in zip(oks, cols)]
    rows = [wrow for col in cols for wrow in _weight_rows(col, out_j)]       # CPW * RPC weight rows
    if W_TILE:
        w_rows = [_tile_row_off(wrow) for wrow in rows]
    else:
        w_rows = [arith.MulIOp(_i64_of(wrow), _ci64(W_ROW_STRIDE * WSIZE)).result for wrow in rows]
    if FP8:
        s_rows = [_mul(arith.DivUIOp(wrow, _ci32(BLOCK_N)).result, _ci32(S_ROW_STRIDE)) for wrow in rows]
    nrows = len(rows)

    def kload(step):
        """Phase 1 of a K step: every load (weights, block scales, activations) -- no arithmetic on them."""
        kpos = _add(_mul(step, _ci32(STEP)), _mul(lane, _ci32(VEC)))
        if SPLIT_K > 1:
            k0 = _mul(seg, _ci32(KSEG))
            kpos = _add(kpos, k0)
            valid = arith.AndIOp(d._cmp(arith.CmpIPredicate.ult, kpos, _ci32(K)),
                                 d._cmp(arith.CmpIPredicate.ult, kpos, _add(k0, _ci32(KSEG)))).result
        else:
            valid = d._cmp(arith.CmpIPredicate.ult, kpos, _ci32(K))
        ks = arith.SelectOp(valid, kpos, _ci32(0)).result
        if W_TILE:
            k_offs = _tile_k_offs(ks)
            wv = [_load_w_words(wb, [arith.AddIOp(w_rows[ri], ko).result for ko in k_offs]) for ri in range(nrows)]
        else:
            w_off = arith.MulIOp(_i64_of(ks), _ci64(WSIZE)).result
            wv = [_load_w8(wb, arith.AddIOp(w_rows[ri], w_off).result) for ri in range(nrows)]
        ws = None
        if FP8:
            kb = _mul(arith.DivUIOp(ks, _ci32(BLOCK_K)).result, _ci32(S_COL_STRIDE))
            ws = [llvm.LoadOp(_f32(), d._ptr(d.addr(sb, arith.MulIOp(
                _i64_of(_add(s_rows[ri], kb)), _ci64(4)).result)), alignment=4).result
                for ri in range(nrows)]
        x_off = arith.MulIOp(_i64_of(ks), _ci64(2)).result
        xss = [_load_x8(io, xb, arith.AddIOp(x_off, _ci64(row * K * 2)).result) for row in range(width)]
        return valid, wv, ws, xss

    def kcompute(loaded, accs):
        """Phase 2: quantise, multiply, accumulate -- per lane in step order, so unrolling keeps the bits."""
        valid, wv, ws, xss = loaded
        accs = list(accs)
        for row in range(width):
            xs = xss[row]
            if ACT_FMT:
                xs, sa = _quantise(xs, lane)
            for ri in range(nrows):
                prod = arith.MulFOp(xs[0], wv[ri][0]).result
                for el in range(1, VEC):
                    prod = math.FmaOp(xs[el], wv[ri][el], prod).result
                if FP8:
                    prod = arith.MulFOp(prod, arith.MulFOp(sa, ws[ri]).result if ACT_FMT else ws[ri]).result
                prev = accs[row * nrows + ri]
                accs[row * nrows + ri] = arith.SelectOp(valid, arith.AddFOp(prev, prod).result, prev).result
        return accs

    kloop = scf.ForOp(zero_idx, _c_idx(K_STEPS), one_idx, iter_args=[_cf32(0.0)] * (width * nrows))
    with ir.InsertionPoint(kloop.body):
        step = arith.IndexCastOp(_i32(), kloop.induction_variable).result
        scf.YieldOp(kcompute(kload(step), list(kloop.inner_iter_args)))

    sums = [_wave_reduce_sum(kloop.results[ri], lane) for ri in range(width * nrows)]
    if SPLIT_K > 1:
        return _split_finish(io, out_j, ob, base_col, sums, cols, rows, ctx_, seg, gtile)
    with d.when(lane0):
        for cc in range(CPW):
            bvs = []
            if BIAS:
                for ri in range(RPC):
                    bv = _bf16_bits_to_f32(llvm.LoadOp(_i16(), d._ptr(d.addr(bb, _i64_of(
                        _mul(rows[cc * RPC + ri], _ci32(2))))), alignment=2).result)
                    if partial_only:
                        rank0 = d._cmp(arith.CmpIPredicate.eq, d.as_i32(rank), _ci32(0))
                        bv = arith.SelectOp(rank0, bv, _cf32(0.0)).result
                    bvs.append(bv)
            o_col = _i64_of(_mul(arith.SubIOp(cols[cc], _ci32(prt["n0"])).result, _ci32(2)))

            def store():
                for row in range(width):
                    vals = [sums[row * nrows + cc * RPC + ri] for ri in range(RPC)]
                    if BIAS:
                        vals = [arith.AddFOp(_bf16_round(val) if BIAS_FMT == "bf16" else val, bvs[ri]).result
                                for ri, val in enumerate(vals)]
                    res = _epilogue(vals[0], vals[1]) if EPI else vals[0]
                    bits = llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), res).result).result
                    off = arith.AddIOp(o_col, _ci64(row * pcols * 2)).result
                    if prt["handoff"] or partial_only:
                        io.store(ob, off, bits)
                    else:
                        llvm.StoreOp(bits, d._ptr(d.addr(ob, off)), alignment=2)
            if oks is None:
                store()
            else:
                with d.when(oks[cc]):
                    store()


def _split_tasks(io, obs, ctx_, bid_i, nb_i, partial_only):
    """SPLIT_K > 1: task t = (global tile t // SPLIT_K, K segment t % SPLIT_K), owned by block t mod n_blocks;
    every port tile is 16 columns (params.derive refuses head tiles with a split)."""
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    first_task = 0
    for out_j, prt in enumerate(PORTS):
        ntask = NTILES[out_j] * SPLIT_K
        first = first_task * SPLIT_K
        shift = arith.RemUIOp(_ci32(first), nb_i).result
        i0 = arith.RemUIOp(arith.SubIOp(_add(bid_i, nb_i), shift).result, nb_i).result
        rem = arith.MaxSIOp(arith.SubIOp(_ci32(ntask), i0).result, _ci32(0)).result
        task_loop = scf.ForOp(zero_idx, _to_idx(_cdiv(rem, nb_i)), one_idx)
        with ir.InsertionPoint(task_loop.body):
            kt = arith.IndexCastOp(_i32(), task_loop.induction_variable).result
            t_local = _add(i0, _mul(kt, nb_i))
            tile = arith.DivUIOp(t_local, _ci32(SPLIT_K)).result
            seg = arith.RemUIOp(t_local, _ci32(SPLIT_K)).result
            gtile = _add(_ci32(first_task), tile)
            start = _add(_ci32(prt["n0"]), _mul(tile, _ci32(TILE_COLS)))
            seen = _chunk(io, out_j, obs[out_j], start, None, ctx_, seg=seg, gtile=gtile)
            last = d._cmp(arith.CmpIPredicate.eq, seen, _ci32(SPLIT_K - 1))
            if prt["handoff"] and not partial_only:
                _publish(io, out_j, tile, enabled=last)
            from flydsl.expr import gpu
            gpu.barrier()
            scf.YieldOp([])
        first_task += NTILES[out_j]


def stage_linear(ctx, io, *, tid, bid, n_blocks, port_x, weight, port_out, weight_scale=None, bias=None,
                 ws=None, width=WIDTH, rank=None, partial_only=False):
    """Emit the GEMV IR at the current insertion point of a ``@flyc.kernel`` body.

    ``port_x`` / ``port_out`` are this rank's port base addresses (with several output ports, one
    argument per port, in ``OUTPUTS`` order); ``weight`` (and, with fp8, ``weight_scale``; with
    ``BIAS``, ``bias``) are stage arguments. ``tid`` / ``bid`` / ``n_blocks`` are IR values, ``width``
    a Python int.

    ``partial_only`` (a Python bool, True in the slot of an all-reduce stage): this rank's ``x`` is
    its K shard and the outputs receive this rank's partial (``io.store``, no publish); the skeleton
    sums the ranks. The bias is then added by rank 0 only (``rank``, an IR value), as vLLM's
    row-parallel linear does.
    """
    outs = [port_out]
    xb, wb = d.as_i64(port_x), d.as_i64(weight)
    obs = [d.as_i64(base) for base in outs]
    sb = d.as_i64(weight_scale) if FP8 else None
    bb = d.as_i64(bias) if BIAS else None
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    lane = arith.AndIOp(tid_i, _ci32(WAVE - 1)).result
    wave = arith.ShRUIOp(tid_i, _ci32(6)).result
    lane0 = d._cmp(arith.CmpIPredicate.eq, lane, _ci32(0))
    wsb = d.as_i64(ws) if SPLIT_K > 1 else None
    ctx_ = (xb, wb, sb, bb, wave, lane, lane0, width, partial_only, rank, wsb, tid_i)

    if X_HANDOFF:
        io.wait_all("port_x", THREADS)

    first_task = 0
    if SPLIT_K > 1:
        _split_tasks(io, obs, ctx_, bid_i, nb_i, partial_only)
        return
    for out_j, prt in enumerate(PORTS):
        tc, ntiles = TCOLS[out_j], NTILES[out_j]
        chunks = -(-tc // TILE_COLS)
        # This block's tiles of output out_j: the global task first_task + i is owned by block
        # (first_task + i) mod n_blocks, so i0 = (bid - first_task) mod n_blocks, then every n_blocks.
        shift = arith.RemUIOp(_ci32(first_task), nb_i).result
        i0 = arith.RemUIOp(arith.SubIOp(_add(bid_i, nb_i), shift).result, nb_i).result
        rem = arith.MaxSIOp(arith.SubIOp(_ci32(ntiles), i0).result, _ci32(0)).result
        task_loop = scf.ForOp(zero_idx, _to_idx(_cdiv(rem, nb_i)), one_idx)
        with ir.InsertionPoint(task_loop.body):
            kt = arith.IndexCastOp(_i32(), task_loop.induction_variable).result
            tile = _add(i0, _mul(kt, nb_i))
            start = _add(_ci32(prt["n0"]), _mul(tile, _ci32(tc)))
            end_col = _add(start, _ci32(tc)) if tc % TILE_COLS else None
            if chunks == 1:
                _chunk(io, out_j, obs[out_j], start, end_col, ctx_)
            else:
                chunk_loop = scf.ForOp(zero_idx, _c_idx(chunks), one_idx)
                with ir.InsertionPoint(chunk_loop.body):
                    ch = arith.IndexCastOp(_i32(), chunk_loop.induction_variable).result
                    _chunk(io, out_j, obs[out_j], _add(start, _mul(ch, _ci32(TILE_COLS))), end_col, ctx_)
                    scf.YieldOp([])
            if prt["handoff"] and not partial_only:
                _publish(io, out_j, tile)
            scf.YieldOp([])
        first_task += ntiles


# --- standalone launcher (mk_stage.py) --------------------------------------

_CACHE = {}


def linear_launcher(width: int, n_blocks: int):
    """``@flyc.jit`` launcher of a kernel that runs only this device function under ``StandaloneIO``.
    Arguments are device addresses ``(x, weight, weight_scale, bias, out0, out1, out2, out3)``; pass 0
    for the scale without fp8, for the bias without ``BIAS`` and for the outputs past ``len(PORTS)``."""
    key = (int(width), int(n_blocks))
    if key in _CACHE:
        return _CACHE[key]
    rows_w, nb = key

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_linear(a_x: Int64, a_w: Int64, a_s: Int64, a_b: Int64, a_o0: Int64, a_o1: Int64, a_o2: Int64,
                  a_o3: Int64, a_ws: Int64):
        a_outs = (a_o0, a_o1, a_o2, a_o3)
        stage_linear(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                     port_x=a_x, weight=a_w, port_out=a_outs[0], weight_scale=a_s, bias=a_b, ws=a_ws, width=rows_w)

    @flyc.jit
    def run_linear(a_x: Int64, a_w: Int64, a_s: Int64, a_b: Int64, a_o0: Int64, a_o1: Int64, a_o2: Int64,
                   a_o3: Int64, a_ws: Int64, stream: Stream = Stream(None)):
        mk_linear(a_x, a_w, a_s, a_b, a_o0, a_o1, a_o2, a_o3, a_ws).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1),
                                                                           stream=stream)

    run_linear.func.__name__ = f"mk_linear_w{rows_w}_b{nb}"
    _CACHE[key] = run_linear
    return run_linear
