"""op template ``rmsnorm`` -- (fused-add / gated-residual) RMSNorm over rows as a fused-stage device function.

Copy this file into ``kernel_src/stage_<id>.py`` and fill it with ``params.py`` (``fill`` renders the
parameter block, renames the device function to ``stage_<id>`` and the ``port_*`` arguments and io
port literals to the stage's port names, and drops the ``# residual-only`` lines without a
residual, the ``# quant-only`` lines without an fp8 output and the ``# normed-only`` lines without a
normed output: the gate requires every ``io`` call to name a real port as a string literal). Nothing
outside that block is meant to be edited for a new shape.

What it computes, per row ``r`` of ``WIDTH`` (``H = HIDDEN``; ``w' = w + 1`` with ``UNIT_OFFSET``,
``w + GAIN_CENTER``, ``w`` otherwise, all fp32; no weight with ``WEIGHT_FMT ""``)::

    h[r]            = SUM_FMT(x[r] + residual[r])      (RESIDUAL, not GATED; else h[r] = x[r])
    a[r]            = h[r] * w'                        (INPUT_SCALE; else a[r] = h[r])
    inv[r]          = 1 / sqrt(sum_j a[r, j]^2 * (1 / H) + EPS)
    y[r, j]         = NORM_FMT(a[r, j] * inv[r]) * w'[j]     (y = a * inv with INPUT_SCALE / no weight)
    normed[r, j]    = OUT(y[r, j])                     bf16, or fp32 with OUT_F32 (OUT_FMT "")
    new_residual[r] = bf16(h[r])                        (RESIDUAL, not GATED)

``GATED`` (the gated residual: ``x`` is the branch, ``residual`` the stream)::

    z[r, j]         = alpha[j] * residual[r, j] + beta[j] * GATE_Y_FMT(y[r, j])   (fp32; alpha / beta one
                      element unless GATE_CHANNEL; alpha = ALPHA_CONST unless ALPHA_BUF)
    new_residual[r] = RES(z[r])                        the stream's type: fp32 (RES_F32) or bf16
    normed[r]       = next_norm(RES(z[r]))             (NEXT_NORM: the same norm with the NEXT_* switches
                                                       and the next weight, over the stored stream)

``PER_HEAD``: ``x`` is ``[rows, HEADS, HEAD_DIM]`` and every ``(r, head)`` is normalised on its own
over its ``HEAD_DIM`` values (``inv[r, head]``), with a weight of ``HEAD_DIM`` -- a q / k norm on
the per-head view.

``OUT_FMT`` (the arch's fp8): the normed output is quantised per row and group of ``OUT_GROUP``
columns, as a fused RMSNorm + dynamic per-token-group fp8 quant does::

    v[r, j]         = OUT_IN_FMT(y[r, j])
    sc[r, g]        = max(max_{j in g} |v[r, j]|, OUT_EPS) / OUT_MAX      (fp32 division)
                      rounded up to a power of two with OUT_SCALE "ue8m0"
    normed[r, j]    = fp8(clamp(v[r, j] * (1 / sc[r, g]), -OUT_MAX, OUT_MAX))
    scale[r, g]     = sc[r, g]                                            (fp32)

All arithmetic is fp32. The rounding switches are where backends differ; read them off the
backend's own kernel (``op_spec.native_sources``):

- ``SUM_FMT = "bf16"``: the sum ``x + residual`` is rounded to bf16 **before** the variance and the
  normalisation use it (a CUDA/HIP fused-add kernel that adds in the element type); ``""`` keeps the
  fp32 sum for both and rounds only the ``new_residual`` copy (the torch-native fused add).
- ``NORM_FMT = "bf16"``: ``h * inv`` is rounded to bf16 before the weight multiply (torch-native
  ``x.to(weight.dtype) * weight``); ``""`` multiplies by the fp32 weight and rounds once.
- ``WEIGHT_FMT`` is the weight tensor's element type (bf16 or fp32, ``""`` = no weight);
  ``UNIT_OFFSET`` / ``GAIN_CENTER`` add a constant to it in fp32 (Gemma-style norms store ``w - 1``,
  gain-centred norms ``w - gain_center``). ``INPUT_SCALE`` puts the weight before the statistic.
- ``GATE_Y_FMT = "bf16"``: the normed branch is rounded to bf16 before the blend (a backend that
  stores the norm and blends in a second op); ``""`` blends the fp32 value (one fused kernel).
- ``OUT_IN_FMT = "bf16"``: the value quantised is ``y`` rounded to bf16 first (a kernel that forms the
  normed value in the element type, vLLM's C ``rms_norm_per_block_quant``); ``""`` quantises the fp32
  ``y`` (aiter's Triton ``fused_rms_fp8_group_quant``). ``OUT_MAX`` is what the backend divides by
  and clamps to (240 / 448 for torch's finfo, 224 for vLLM's C kernels on FNUZ).

Parallelism: one task is one tile unit of the ports, owned by ``bid == t mod n_blocks`` through a
grid-stride loop, so the stage is correct for any ``n_blocks >= 1``:

- rows: one **16-column tile** of every row (the hand-off tile of a ``[rows, hidden]`` port). The
  row statistic needs the whole row, so before the tile loop **every wave of every block** reduces
  each row on its own: lane ``L`` reads 4 elements at columns ``4 * (L + 64 k)`` (one 8-byte load of
  bf16, two of fp32) and the 64 partials meet in a ``ds_bpermute`` XOR butterfly (no LDS, no CTA
  barrier). ``NEXT_NORM`` adds a second pass of the same shape over the new stream.
- per head: one **head** of every row (the tile of a ``[rows, heads, dim]`` port); the statistic of
  ``(r, head)`` is reduced the same way inside the task, over the head's ``HEAD_DIM`` columns.
- fp8 output: one **quant group** (``OUT_GROUP`` columns = ``OUT_GROUP / 16`` store tiles) of every
  row and its scale column. After the row statistic, every wave reduces the group's amax per row
  with the same vector loads and a max butterfly, so every thread holds the scale; thread 0 stores it.

Inside a 16-column tile, thread ``T`` owns column ``T % 16`` of rows ``T // 16``,
``T // 16 + THREADS / 16``, ... and recomputes ``h`` (and ``y``, ``z``) from its own loads with the same
operations the reductions used, so no value crosses threads and the value stored is the one the
statistics saw.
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
HIDDEN = 512                    # row length (heads * head_dim per head), a multiple of 16
EPS = 1e-05                     # variance epsilon
RESIDUAL = True                 # residual input and new_residual output (a fused add, or the gated stream)
SUM_FMT = ""                    # round x + residual to this format before the variance; "" = fp32
NORM_FMT = ""                   # round h * inv to this format before the weight; "" = fp32
WEIGHT_FMT = "bf16"             # weight element type: "bf16" or "fp32"; "" = no weight
UNIT_OFFSET = False             # multiply by (1 + w) instead of w
PER_HEAD = False                # normalise each head of [rows, heads, head_dim] over head_dim
HEADS = 0                       # heads per row (PER_HEAD; else 0)
HEAD_DIM = 0                    # normalised length per head and weight length (PER_HEAD; else 0)
OUT_FMT = ""                    # normed output format: "" = bf16, else the arch's fp8 with a scale output
OUT_GROUP = 0                   # columns per quant scale (OUT_FMT)
OUT_SCALE = ""                  # quant scale: "fp32" = max(amax, OUT_EPS) / OUT_MAX, "ue8m0" = power of two above it
OUT_MAX = 0.0                   # the fp8 value the scale maps amax to, and the clamp
OUT_EPS = 0.0                   # amax floor of the quant
OUT_IN_FMT = ""                 # round the normalised value to this before the quant; "" = fp32
X_F32 = False                   # X_PORT holds fp32 (else bf16)
RES_F32 = False                 # RES_PORT / RESOUT_PORT hold fp32 (else bf16)
OUT_F32 = False                 # OUT_PORT holds fp32 (else bf16, or OUT_FMT)
GAIN_CENTER = 0.0               # fp32 constant added to the weight: w + GAIN_CENTER
INPUT_SCALE = False             # the weight multiplies x before the statistic: norm(x * w)
GATED = False                   # RESOUT = alpha * residual + beta * norm(x) instead of the fused add
ALPHA_BUF = False               # alpha is the layer's tensor at ALPHA_PATH (GATED)
ALPHA_CONST = 0.0               # alpha when not ALPHA_BUF (GATED)
GATE_CHANNEL = False            # alpha / beta have HIDDEN elements (else one)
GATE_Y_FMT = ""                 # round norm(x) to this before the blend; "" = fp32
NEXT_NORM = False               # OUT_PORT = the next norm of the stored new stream (GATED)
NEXT_EPS = 0.0                  # the next norm's variance epsilon
NEXT_WEIGHT_FMT = ""            # the next norm weight's element type; "" = no weight
NEXT_GAIN_CENTER = 0.0          # fp32 constant added to the next norm's weight
NEXT_INPUT_SCALE = False        # the next norm applies its weight before the statistic
X_PORT = "x"                    # input port name
RES_PORT = "residual"           # residual input port name ("" without RESIDUAL)
OUT_PORT = "normed"             # normed output port name ("" for a gated stage returning only the stream)
RESOUT_PORT = "new_residual"    # new residual output port name ("" without RESIDUAL)
SCALE_PORT = ""                 # quant scale output port name ("" without OUT_FMT)
X_HANDOFF = True                # X_PORT is a hand-off port (wait + sc1 loads)
RES_HANDOFF = True              # RES_PORT is a hand-off port
OUT_HANDOFF = True              # OUT_PORT is a hand-off port (sc1 stores + publish)
RESOUT_HANDOFF = False          # RESOUT_PORT is a hand-off port
SCALE_HANDOFF = False           # SCALE_PORT is a hand-off port
WEIGHT_PATH = "norm.weight"     # the norm weight's attribute path on the framework layer ("" = none)
NEXT_WEIGHT_PATH = ""           # the next norm weight's attribute path
ALPHA_PATH = ""                 # the gate's alpha tensor path (ALPHA_BUF)
BETA_PATH = ""                  # the gate's beta tensor path (GATED)
THREADS = 256                   # threads per block, from the skeleton
# --- end of parameters -------------------------------------------------------

WAVE = 64
TILE_COLS = 16
SEG = HEAD_DIM if PER_HEAD else HIDDEN          # the normalised length (and the weight's)
# Columns one task owns: a 16-column tile, a head, or a quant group.
TASK_COLS = HEAD_DIM if PER_HEAD else (OUT_GROUP if OUT_FMT else TILE_COLS)
TASKS = HIDDEN // TASK_COLS
SUBTILES = TASK_COLS // TILE_COLS
XSZ = 4 if X_F32 else 2         # bytes per element of each port
RSZ = 4 if RES_F32 else 2
OSZ = 1 if OUT_FMT else (4 if OUT_F32 else 2)
VEC = 4                         # elements per lane per reduction load
RED_STEPS = -(-SEG // (VEC * WAVE))
Q_STEPS = -(-OUT_GROUP // (VEC * WAVE)) if OUT_FMT else 0
SCALE_COLS = HIDDEN // OUT_GROUP if OUT_FMT else 0
ROWS_PER_PASS = THREADS // TILE_COLS
WSIZE = 4 if WEIGHT_FMT == "fp32" else 2
NEXT_WSIZE = 4 if NEXT_WEIGHT_FMT == "fp32" else 2
HAS_NORMED = bool(OUT_PORT)


# --- IR type / const helpers ------------------------------------------------

def _i8(): return ir.IntegerType.get_signless(8)
def _i16(): return ir.IntegerType.get_signless(16)
def _i32(): return ir.IntegerType.get_signless(32)
def _i64(): return ir.IntegerType.get_signless(64)
def _f32(): return ir.F32Type.get()
def _bf16(): return ir.BF16Type.get()
def _idxt(): return ir.IndexType.get()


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


def _mul(a, b): return arith.MulFOp(a, b).result
def _add(a, b): return arith.AddFOp(a, b).result


# --- element access / rounding ----------------------------------------------

def _round(x_f32, fmt):
    """One round-trip of ``x_f32`` through ``fmt``; ``fmt`` empty leaves it alone."""
    if not fmt:
        return x_f32
    return arith.ExtFOp(_f32(), arith.TruncFOp(_bf16(), x_f32).result).result


def _bf16_bits_to_f32(bits_i16):
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits_i16).result).result


def _f32_to_bf16_bits(x_f32):
    return llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), x_f32).result).result


def _word_f32(word_i64, k):
    """The fp32 in 32-bit half ``k`` of an i64 word."""
    sh = arith.ShRUIOp(word_i64, _ci64(32 * k)).result
    return llvm.BitcastOp(_f32(), arith.TruncIOp(_i32(), sh).result).result


def _load_word(io, base_i64, off_i64, handoff):
    if handoff:
        return d._raw(io.load(base_i64, off_i64, 8))
    return llvm.LoadOp(_i64(), d._ptr(d.addr(base_i64, off_i64)), alignment=8).result


def _load_x4(io, base_i64, off_i64, handoff, f32):
    """The four elements at byte offset ``off`` (bf16: 8-byte aligned, fp32: 16-byte aligned) as f32,
    lowest address first."""
    if f32:
        out = []
        for h in range(2):
            word = _load_word(io, base_i64, arith.AddIOp(off_i64, _ci64(8 * h)).result, handoff)
            out += [_word_f32(word, 0), _word_f32(word, 1)]
        return out
    word = _load_word(io, base_i64, off_i64, handoff)
    out = []
    for k in range(VEC):
        sh = arith.ShRUIOp(word, _ci64(16 * k)).result
        out.append(_bf16_bits_to_f32(arith.TruncIOp(_i16(), sh).result))
    return out


def _load_one(io, base_i64, off_i64, handoff, f32):
    """f32 of the element at byte offset ``off``: sc1 through ``io.load`` for a hand-off port, a plain
    load for a layer input."""
    if f32:
        if handoff:
            return llvm.BitcastOp(_f32(), d._raw(io.load(base_i64, off_i64, 4))).result
        return llvm.LoadOp(_f32(), d._ptr(d.addr(base_i64, off_i64)), alignment=4).result
    if handoff:
        return _bf16_bits_to_f32(d._raw(io.load(base_i64, off_i64, 2)))
    bits = llvm.LoadOp(_i16(), d._ptr(d.addr(base_i64, off_i64)), alignment=2).result
    return _bf16_bits_to_f32(bits)


def _store_bf16(io, base_i64, off_i64, x_f32, handoff):
    bits = _f32_to_bf16_bits(x_f32)
    if handoff:
        io.store(base_i64, off_i64, bits)
    else:
        llvm.StoreOp(bits, d._ptr(d.addr(base_i64, off_i64)), alignment=2)


def _store_f32(io, base_i64, off_i64, x_f32, handoff):
    if handoff:
        io.store(base_i64, off_i64, llvm.BitcastOp(_i32(), x_f32).result)
    else:
        llvm.StoreOp(x_f32, d._ptr(d.addr(base_i64, off_i64)), alignment=4)


def _store_one(io, base_i64, off_i64, x_f32, handoff, f32):
    (_store_f32 if f32 else _store_bf16)(io, base_i64, off_i64, x_f32, handoff)


def _store_fp8(io, base_i64, off_i64, q_f32, handoff):
    """``q_f32`` (already clamped) through the arch's fp8 (``cvt_pk_fp8_f32``, round to nearest even:
    FNUZ on gfx942, OCP e4m3 on gfx950), stored as one byte."""
    packed = rocdl.cvt_pk_fp8_f32(_i32(), q_f32, q_f32, _ci32(0), False)
    byte = arith.TruncIOp(_i8(), packed).result
    if handoff:
        io.store(base_i64, off_i64, byte)
    else:
        llvm.StoreOp(byte, d._ptr(d.addr(base_i64, off_i64)), alignment=1)


def _load_w(base_i64, col_i32, fmt, unit_offset, gain):
    """f32 of a norm weight ``w'[col]`` (a stage argument: plain load), with its fp32 offset; None for
    a weight-less norm (``fmt`` "")."""
    if not fmt:
        return None
    if fmt == "fp32":
        off = _i64_of(arith.MulIOp(col_i32, _ci32(4)).result)
        w = llvm.LoadOp(_f32(), d._ptr(d.addr(base_i64, off)), alignment=4).result
    else:
        off = _i64_of(arith.MulIOp(col_i32, _ci32(2)).result)
        w = _bf16_bits_to_f32(llvm.LoadOp(_i16(), d._ptr(d.addr(base_i64, off)), alignment=2).result)
    if unit_offset:
        w = _add(w, _cf32(1.0))
    if gain:
        w = _add(w, _cf32(gain))
    return w


def _load_weight(base_i64, col_i32):
    return _load_w(base_i64, col_i32, WEIGHT_FMT, UNIT_OFFSET, GAIN_CENTER)


def _load_next_weight(base_i64, col_i32):
    return _load_w(base_i64, col_i32, NEXT_WEIGHT_FMT, False, NEXT_GAIN_CENTER)


def _load_gate(base_i64, col_i32):
    """f32 of a gate tensor (alpha / beta, fp32) at ``col`` (GATE_CHANNEL) or its only element."""
    idx = col_i32 if GATE_CHANNEL else _ci32(0)
    off = _i64_of(arith.MulIOp(idx, _ci32(4)).result)
    return llvm.LoadOp(_f32(), d._ptr(d.addr(base_i64, off)), alignment=4).result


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


def _wave_reduce_max(acc_f32, lane_i32):
    """Max over the 64 lanes of a wave; every lane gets it."""
    for off in (1, 2, 4, 8, 16, 32):
        acc_f32 = arith.MaximumFOp(acc_f32, _shuffle(acc_f32, lane_i32, off)).result
    return acc_f32


def _out_scale(amax_f32):
    """The group scale from the group amax, as the backend forms it: max(amax, OUT_EPS) / OUT_MAX
    by fp32 division, with ``"ue8m0"`` rounded up to a power of two (on the bits: a positive normal
    with a non-zero mantissa moves up one binade, then the mantissa is cleared)."""
    s = arith.DivFOp(arith.MaximumFOp(amax_f32, _cf32(OUT_EPS)).result, _cf32(OUT_MAX)).result
    if OUT_SCALE != "ue8m0":
        return s
    bits = llvm.BitcastOp(_i32(), s).result
    mant = arith.AndIOp(bits, _ci32(0x7FFFFF)).result
    expo = arith.AndIOp(bits, _ci32(0x7F800000)).result
    up = arith.AddIOp(expo, _ci32(0x800000)).result
    exact = d._cmp(arith.CmpIPredicate.eq, mant, _ci32(0))
    return llvm.BitcastOp(_f32(), arith.SelectOp(exact, expo, up).result).result


# --- the value pipeline (fp32 IR values; the reductions and the tiles use the same steps) -------

def _pre(xv, rv, w):
    """The value whose square enters the statistic: ``h`` (the fused add), times ``w'`` with
    INPUT_SCALE."""
    h = xv
    if RESIDUAL and not GATED:
        h = _round(_add(xv, rv), SUM_FMT)
    return _mul(h, w) if INPUT_SCALE else h


def _post(a, inv_r, w):
    """The normalised value ``y`` in fp32 (weighted unless the weight came first or there is none)."""
    v = _mul(a, inv_r)
    if w is None or INPUT_SCALE:
        return v
    return _mul(_round(v, NORM_FMT), w)


def _blend(sv, y, alpha, beta):
    """``alpha * stream + beta * y`` in fp32 (GATED)."""
    return _add(_mul(alpha, sv), _mul(beta, _round(y, GATE_Y_FMT)))


def _stream(z):
    """The new stream as stored, which is what the next norm reads."""
    return z if RES_F32 else _round(z, "bf16")


def _pre2(zz, w2):
    return _mul(zz, w2) if NEXT_INPUT_SCALE else zz


def _post2(a2, inv2_r, w2):
    v = _mul(a2, inv2_r)
    return v if (w2 is None or NEXT_INPUT_SCALE) else _mul(v, w2)


# --- device function --------------------------------------------------------

def stage_rmsnorm(ctx, io, *, tid, bid, n_blocks, port_x, weight=None, port_normed=None, port_residual=None,
                  port_new_residual=None, quant_scales=None, next_weight=None, gate_alpha=None, gate_beta=None,
                  width=WIDTH):
    """Emit the RMSNorm IR at the current insertion point of a ``@flyc.kernel`` body.

    ``port_x`` / ``port_residual`` / ``port_normed`` / ``port_new_residual`` / ``quant_scales`` are this
    rank's port base addresses (``port_residual`` / ``port_new_residual`` only with ``RESIDUAL``,
    ``port_normed`` only with a normed output, ``quant_scales`` only with ``OUT_FMT``); ``weight`` /
    ``next_weight`` / ``gate_alpha`` / ``gate_beta`` are stage arguments (each only when its path is
    set). ``tid`` / ``bid`` / ``n_blocks`` are IR values, ``width`` a Python int.
    """
    xb = d.as_i64(port_x)
    wb = d.as_i64(weight) if WEIGHT_FMT else None
    ob = d.as_i64(port_normed) if HAS_NORMED else None
    if RESIDUAL:
        rb, nrb = d.as_i64(port_residual), d.as_i64(port_new_residual)
    if OUT_FMT:
        sb = d.as_i64(quant_scales)
    w2b = d.as_i64(next_weight) if (NEXT_NORM and NEXT_WEIGHT_FMT) else None
    ab = d.as_i64(gate_alpha) if (GATED and ALPHA_BUF) else None
    bb = d.as_i64(gate_beta) if GATED else None
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    lane = arith.AndIOp(tid_i, _ci32(WAVE - 1)).result

    # Every block needs whole rows for the statistic (a per-head task waits for its head below).
    if X_HANDOFF and not PER_HEAD:
        io.wait_all("port_x", THREADS)
    if RESIDUAL and RES_HANDOFF: io.wait_all("port_residual", THREADS)  # residual-only

    def eoff(col_i32, r, esize):
        """Byte offset of ``[r, col]`` in a row-major port of ``esize``-byte elements."""
        return arith.AddIOp(_i64_of(arith.MulIOp(col_i32, _ci32(esize)).result), _ci64(r * HIDDEN * esize)).result

    def wcol(col_i32, c0_i32):
        """The weight index of column ``col``: within the head (PER_HEAD) or the row."""
        return arith.SubIOp(col_i32, c0_i32).result if PER_HEAD else col_i32

    def alpha_of(col_i32):
        return _load_gate(ab, col_i32) if ALPHA_BUF else _cf32(ALPHA_CONST)

    def y_of(a, inv_r, w):
        """The normalised value, as stored (bf16 / fp32 output) or as quantised (fp8 output)."""
        y = _post(a, inv_r, w)
        return _round(y, OUT_IN_FMT) if OUT_FMT else y

    def lane_cols(c0_i32, k, ncols):
        """``(valid, column)`` of lane ``lane``'s first of 4 columns at step ``k`` of a reduction over
        ``ncols`` columns from column ``c0``."""
        rel = arith.MulIOp(arith.AddIOp(lane, arith.MulIOp(k, _ci32(WAVE)).result).result, _ci32(VEC)).result
        valid = d._cmp(arith.CmpIPredicate.ult, rel, _ci32(ncols))
        return valid, arith.AddIOp(c0_i32, arith.SelectOp(valid, rel, _ci32(0)).result).result

    def row_vals(r, col, c0_i32, need_w):
        """The 4 ``(a, w')`` of row ``r`` from column ``col`` (the statistic's input and the weight)."""
        xv = _load_x4(io, xb, eoff(col, r, XSZ), X_HANDOFF, X_F32)
        rv = (_load_x4(io, rb, eoff(col, r, RSZ), RES_HANDOFF, RES_F32) if (RESIDUAL and not GATED)
              else [None] * VEC)
        out = []
        for j in range(VEC):
            cj = arith.AddIOp(col, _ci32(j)).result
            w = _load_weight(wb, wcol(cj, c0_i32)) if (need_w or INPUT_SCALE) else None
            out.append((_pre(xv[j], rv[j], w), w))
        return out

    def reduce(steps, body):
        red = scf.ForOp(zero_idx, _c_idx(steps), one_idx, iter_args=[_cf32(0.0)])
        with ir.InsertionPoint(red.body):
            k = arith.IndexCastOp(_i32(), red.induction_variable).result
            valid, part = body(k)
            acc = red.inner_iter_args[0]
            scf.YieldOp([arith.SelectOp(valid, part(acc), acc).result])
        return red.results[0]

    def seg_inv(r, c0_i32):
        """1 / rms of row ``r`` over columns ``[c0, c0 + SEG)``, reduced redundantly by every wave."""
        def body(k):
            valid, col = lane_cols(c0_i32, k, SEG)
            vals = [a for a, _ in row_vals(r, col, c0_i32, False)]
            part = arith.MulFOp(vals[0], vals[0]).result
            for v in vals[1:]:
                part = math.FmaOp(v, v, part).result
            return valid, lambda acc: arith.AddFOp(acc, part).result
        ss = _wave_reduce_sum(reduce(RED_STEPS, body), lane)
        mean = arith.MulFOp(ss, _cf32(1.0 / SEG)).result
        return math.RsqrtOp(arith.AddFOp(mean, _cf32(EPS)).result).result

    def seg_inv2(r, inv_r):
        """1 / rms of the stored new stream of row ``r`` (NEXT_NORM), every wave on its own."""
        def body(k):
            valid, col = lane_cols(_ci32(0), k, HIDDEN)
            av = row_vals(r, col, _ci32(0), True)
            sv = _load_x4(io, rb, eoff(col, r, RSZ), RES_HANDOFF, RES_F32)
            part = None
            for j in range(VEC):
                cj = arith.AddIOp(col, _ci32(j)).result
                a, w = av[j]
                zz = _stream(_blend(sv[j], _post(a, inv_r, w), alpha_of(cj), _load_gate(bb, cj)))
                a2 = _pre2(zz, _load_next_weight(w2b, cj) if NEXT_INPUT_SCALE else None)
                part = arith.MulFOp(a2, a2).result if part is None else math.FmaOp(a2, a2, part).result
            return valid, lambda acc: arith.AddFOp(acc, part).result
        ss = _wave_reduce_sum(reduce(RED_STEPS, body), lane)
        mean = arith.MulFOp(ss, _cf32(1.0 / HIDDEN)).result
        return math.RsqrtOp(arith.AddFOp(mean, _cf32(NEXT_EPS)).result).result

    def group_amax(r, c0_i32, inv_r):
        """max |y| of row ``r`` over the quant group ``[c0, c0 + OUT_GROUP)``, every wave on its own."""
        def body(k):
            valid, col = lane_cols(c0_i32, k, OUT_GROUP)
            m = None
            for a, w in row_vals(r, col, c0_i32, True):
                v = math.AbsFOp(y_of(a, inv_r, w)).result
                m = v if m is None else arith.MaximumFOp(m, v).result
            return valid, lambda acc: arith.MaximumFOp(acc, m).result
        return _wave_reduce_max(reduce(Q_STEPS, body), lane)

    zero_i32 = _ci32(0)
    inv = [] if PER_HEAD else [seg_inv(r, zero_i32) for r in range(width)]
    inv2 = [seg_inv2(r, inv[r]) for r in range(width)] if NEXT_NORM else []

    # Tasks owned by this block: ceil((TASKS - bid) / n_blocks), clamped at 0.
    rem = arith.MaxSIOp(arith.SubIOp(_ci32(TASKS), bid_i).result, _ci32(0)).result
    cnt = _cdiv(rem, nb_i)
    tcol = arith.AndIOp(tid_i, _ci32(TILE_COLS - 1)).result
    trow = arith.ShRUIOp(tid_i, _ci32(4)).result

    task_loop = scf.ForOp(zero_idx, _to_idx(cnt), one_idx)
    with ir.InsertionPoint(task_loop.body):
        k = arith.IndexCastOp(_i32(), task_loop.induction_variable).result
        t = arith.AddIOp(bid_i, arith.MulIOp(k, nb_i).result).result
        c0 = arith.MulIOp(t, _ci32(TASK_COLS)).result
        inv_t = inv
        if PER_HEAD:
            if X_HANDOFF:
                io.wait("port_x", t)
            inv_t = [seg_inv(r, c0) for r in range(width)]
        rcp = []
        if OUT_FMT:
            lead = d._cmp(arith.CmpIPredicate.eq, tid_i, _ci32(0))
            for r in range(width):
                sc = _out_scale(group_amax(r, c0, inv_t[r]))
                with d.when(lead):
                    soff = _i64_of(arith.MulIOp(arith.AddIOp(_ci32(r * SCALE_COLS), t).result, _ci32(4)).result)
                    _store_f32(io, sb, soff, sc, SCALE_HANDOFF)
                rcp.append(arith.DivFOp(_cf32(1.0), sc).result)
        hi, lo = (_cf32(OUT_MAX), _cf32(-OUT_MAX)) if OUT_FMT else (None, None)
        for j in range(SUBTILES):
            col = arith.AddIOp(arith.AddIOp(c0, _ci32(j * TILE_COLS)).result, tcol).result
            w = _load_weight(wb, wcol(col, c0)) if WEIGHT_FMT else None
            if GATED:
                alpha, beta = alpha_of(col), _load_gate(bb, col)
                w2 = _load_next_weight(w2b, col) if (NEXT_NORM and NEXT_WEIGHT_FMT) else None
            for base in range(0, width, ROWS_PER_PASS):
                for r in range(base, min(base + ROWS_PER_PASS, width)):
                    # Row r of this pass belongs to the 16 threads with tid // 16 == r - base.
                    mine = d._cmp(arith.CmpIPredicate.eq, trow, _ci32(r - base))
                    with d.when(mine):
                        xv = _load_one(io, xb, eoff(col, r, XSZ), X_HANDOFF, X_F32)
                        rv = _load_one(io, rb, eoff(col, r, RSZ), RES_HANDOFF, RES_F32) if RESIDUAL else None
                        if GATED:
                            z = _blend(rv, _post(_pre(xv, None, w), inv_t[r], w), alpha, beta)
                            _store_one(io, nrb, eoff(col, r, RSZ), z, RESOUT_HANDOFF, RES_F32)
                            if NEXT_NORM:
                                o = _post2(_pre2(_stream(z), w2), inv2[r], w2)
                                _store_one(io, ob, eoff(col, r, OSZ), o, OUT_HANDOFF, OUT_F32)
                        else:
                            y = y_of(_pre(xv, rv, w), inv_t[r], w)
                            if OUT_FMT:
                                q = arith.MinimumFOp(arith.MaximumFOp(arith.MulFOp(y, rcp[r]).result, lo).result,
                                                     hi).result
                                _store_fp8(io, ob, eoff(col, r, 1), q, OUT_HANDOFF)
                            else:
                                _store_one(io, ob, eoff(col, r, OSZ), y, OUT_HANDOFF, OUT_F32)
                            if RESIDUAL:
                                h = _round(_add(xv, rv), SUM_FMT)
                                _store_one(io, nrb, eoff(col, r, RSZ), h, RESOUT_HANDOFF, RES_F32)
            if not PER_HEAD:
                tile = arith.AddIOp(arith.MulIOp(t, _ci32(SUBTILES)).result, _ci32(j)).result
                if OUT_HANDOFF: io.publish("port_normed", tile)  # normed-only
                if RESIDUAL and RESOUT_HANDOFF: io.publish("port_new_residual", tile)  # residual-only
        if PER_HEAD and OUT_HANDOFF: io.publish("port_normed", t)  # normed-only
        if OUT_FMT and SCALE_HANDOFF: io.publish("quant_scales", t)  # quant-only
        scf.YieldOp([])


# --- standalone launcher (mk_stage.py) --------------------------------------

_CACHE = {}


def rmsnorm_launcher(width: int, n_blocks: int):
    """``@flyc.jit`` launcher of a kernel that runs only this device function under ``StandaloneIO``.
    Arguments are device addresses, 0 for the ones this stage does not have:
    ``(x, residual, weight, normed, new_residual, scale, next_weight, alpha, beta)``."""
    key = (int(width), int(n_blocks))
    if key in _CACHE:
        return _CACHE[key]
    w, nb = key

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_rmsnorm(a_x: Int64, a_res: Int64, a_w: Int64, a_out: Int64, a_resout: Int64, a_scale: Int64,
                   a_w2: Int64, a_alpha: Int64, a_beta: Int64):
        stage_rmsnorm(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                      port_x=a_x, weight=a_w if WEIGHT_FMT else None,
                      port_normed=a_out if HAS_NORMED else None,
                      port_residual=a_res if RESIDUAL else None,
                      port_new_residual=a_resout if RESIDUAL else None,
                      quant_scales=a_scale if OUT_FMT else None,
                      next_weight=a_w2 if (NEXT_NORM and NEXT_WEIGHT_FMT) else None,
                      gate_alpha=a_alpha if (GATED and ALPHA_BUF) else None,
                      gate_beta=a_beta if GATED else None, width=w)

    @flyc.jit
    def run_rmsnorm(a_x: Int64, a_res: Int64, a_w: Int64, a_out: Int64, a_resout: Int64, a_scale: Int64,
                    a_w2: Int64, a_alpha: Int64, a_beta: Int64, stream: Stream = Stream(None)):
        mk_rmsnorm(a_x, a_res, a_w, a_out, a_resout, a_scale, a_w2, a_alpha, a_beta).launch(
            grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_rmsnorm.func.__name__ = f"mk_rmsnorm_w{w}_b{nb}"
    _CACHE[key] = run_rmsnorm
    return run_rmsnorm
