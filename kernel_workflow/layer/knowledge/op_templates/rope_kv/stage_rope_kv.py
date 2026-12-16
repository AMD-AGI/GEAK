"""op template ``rope_kv`` -- rotary embedding of q / k, optionally with the paged KV-cache write of
the current token, as a fused-stage device function.

Copy this file into ``kernel_src/stage_<id>.py``, rename the device function to ``stage_<id>``, and
fill the parameter block below (``params.py`` renders it from the stage's ``op_spec.json`` and renames
the ``port_*`` placeholders to the stage's port names). Nothing outside that block is meant to be
edited for a new shape.

Inputs: separate ``q [rows, Hq, D]``, ``k [rows, Hk, D]`` (and ``v [rows, Hk, Dv]``) ports, or one
packed ``qkv [rows, QKV_N]`` port (``PACKED``) whose row holds q, k and v as the column ranges
``[Q_OFF, K_OFF)``, ``[K_OFF, V_OFF)``, ``[V_OFF, QKV_N)``, each head contiguous.

What it computes, per decode row ``r`` (position ``p = positions[r]``), for the leading ``ROT_DIM``
dims of every q and k head::

    cos = cos_sin_cache[p, i],  sin = cos_sin_cache[p, ROT_DIM / 2 + i]       i < ROT_DIM / 2
    (x, y) = (h[i], h[i + ROT_DIM / 2])  NEOX       (h[2i], h[2i + 1])  GPT-J
    x' = x cos - y sin,   y' = y cos + x sin

The dims past ``ROT_DIM`` pass through (all of them for a NoPE stage, ``ROT_DIM == 0``, which reads no
positions and no table). With ``PRE_NORM == "rms_per_head"`` every q / k head of every row is first
normalised over ``HEAD_DIM`` and the rotation reads, per element ``j``::

    inv = rsqrt(sum(h^2) / HEAD_DIM + PRE_NORM_EPS)                   fp32
    h[j] = PRE_NORM_ROUND( PRE_NORM_FMT(h[j] * inv) * w[j] )          w: the q / k norm weight, if any

``q_rot`` (and, with ``K_OUT``, ``k_rot``) is stored bf16.
``v`` is ``bf16(fp32(v) * fp32(V_MUL))`` when ``V_MUL != 1`` (a model's constant v multiply, a bf16
tensor times a Python float), else ``v`` bit for bit; with ``V_OUT`` it is handed off.

With ``KV_WRITE == "paged"`` and a slot ``s = slot_mapping[r] >= 0``, the rotated k and the v of kv
head ``g`` are written to the cache at page ``s // BLOCK_SIZE``, position ``s % BLOCK_SIZE``::

    K[page, g, pos, :] = KV_FMT( K_ROUND(k_rot) [/ k_scale] )
    V[page, g, pos, :] = KV_FMT( v [/ v_scale] )

(``KV_SCALE == "mul_recip"``: ``x * fp32(1 / scale)`` instead of ``x / scale``, the reciprocal computed
once per call, and finite values clamped to the fp8 range before the convert.)

A negative slot is a padding row: its q / k are still rotated, nothing is written to the cache.
With ``KV_WRITE == "none"`` the stage takes no cache, slot mapping or scales at all.

Numerics switches, read off the backend, never guessed: ``COS_SIN_FMT`` (the format of the cos/sin
table the kernel reads -- vLLM casts it to the query dtype; ``COS_SIN_SRC`` "fp32" when the layer
holds an fp32 table and the backend reads a bf16 cast of it, as SGLang does: rounded on load),
``ROPE_MATH`` (``"fp32"``: the products and sums in fp32 with one rounding at the store, like vLLM's
C kernel; ``"bf16_ops"``: every multiply and add rounded to bf16, like a torch-native
rope on bf16 tensors or sgl_kernel's rotary_embedding_kernel<bf16, ...>), ``K_ROUND`` (the key goes through
bf16 before the cache quantisation, as it does when rope and cache write are two kernels),
``KV_SCALE`` (``"div"``: the fp8 cache stores ``x / scale``, vLLM's Triton cache write; ``"mul_recip"``:
``sat(x * fp32(1 / scale))``, a fused qk-norm + rope + cache-insert kernel) and ``V_MUL``.

Parallelism: task ``h < N_Q_HEADS`` is **query head** ``h`` over all rows -- the tile unit of a
``[rows, heads, dim]`` port.

- ``KV_WRITE == "paged"``: the task for query head ``h`` rotates head ``h`` of q **and** kv head
  ``g = h // GROUP`` of k, and writes kv head ``g``'s K and V into the cache before it publishes
  ``q_rot[h]``. So every query head's attention, which waits on ``q_rot[h]``, finds the current
  token in the cache without a port of its own; the ``GROUP`` tasks of one kv head write the same
  bytes. Only the first of them (``h % GROUP == 0``) stores and publishes ``k_rot[g]`` / ``v[g]``,
  so those tiles are published exactly once.
- ``KV_WRITE == "none"``: a query-head task rotates q only; ``k_rot`` / ``v`` of kv head ``g`` are
  task ``N_Q_HEADS + g``'s (one task per kv head, nothing repeated).

A task waits only for what it reads: its q head, and the k / v head it rotates or copies (on a packed
input, the 16-column tiles those columns touch; never the whole port). All threads of the block take
a share of the dims (thread ``t`` owns rotation pair ``t``, ``t + THREADS``, ...), there are no
cross-lane operations and no LDS. Task ``i`` is owned by ``bid == i mod n_blocks``, so the stage is
correct for any ``n_blocks >= 1``.

The cache stores go through ``io.store`` like hand-off data, so ``io.publish`` releases them
together with ``q_rot`` under either hand-off discipline.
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
WIDTH = 1                       # decode rows per call; one build per width
N_Q_HEADS = 8                   # query heads on this rank
N_KV_HEADS = 2                  # kv heads on this rank; GROUP = N_Q_HEADS // N_KV_HEADS
HEAD_DIM = 128                  # q / k head dim
V_DIM = 128                     # v head dim (0: the stage has no v)
ROT_DIM = 128                   # leading dims rotated; the rest pass through
NEOX = True                     # True: halves (x[i], x[i + ROT_DIM/2]); False: GPT-J pairs (x[2i], x[2i+1])
COS_SIN_FMT = "bf16"            # element format of the [max_pos, ROT_DIM] cos | sin table
COS_SIN_SRC = ""                # "fp32": the layer's table is fp32, each element rounded to COS_SIN_FMT on load; "" = stored as read
ROPE_MATH = "fp32"              # "fp32": one rounding at the store; "bf16_ops": every op rounded to bf16
K_ROUND = "bf16"                # round k_rot to this before the cache quantisation; "" = keep fp32
K_OUT = False                   # also hand off k_rot
KV_FMT = "bf16"                 # KV cache element format
KV_SCALE = ""                   # "div": cache = x / scale (fp8 cache); "" = no scale
BLOCK_SIZE = 16                 # KV positions per page
KV_PAGE_STRIDE = 8192           # cache elements between consecutive pages
KV_HEAD_STRIDE = 128            # cache elements between kv heads of one position
KV_POS_STRIDE = 256             # cache elements between positions of one page
KV_V_OFFSET = 4096              # cache elements from K[page, head, pos, 0] to V[page, head, pos, 0]
KV_WRITE = "paged"              # "paged": write the current K / V into the cache; "none": no cache access
V_MUL = 1.0                     # v = bf16(fp32(v) * fp32(V_MUL)) before its hand-off / cache write; 1.0 = untouched
V_OUT = False                   # also hand off v
PACKED = False                  # q / k / v are column ranges of one [rows, QKV_N] input
QKV_N = 0                       # columns of the packed input (0: separate inputs)
Q_OFF = 0                       # first column of q in the packed row
K_OFF = 0                       # first column of k in the packed row
V_OFF = 0                       # first column of v in the packed row
Q_PORT = "port_q"               # query input port
K_PORT = "port_k"               # key input port
V_PORT = "port_v"               # value input port ("": none)
QKV_PORT = ""                   # packed input port ("": separate inputs)
POS_PORT = "port_positions"     # positions input port (layer input)
QROT_PORT = "port_q_rot"        # rotated query output port
KROT_PORT = ""                  # rotated key output port ("": none)
VOUT_PORT = ""                  # value output port ("": none)
PRE_NORM = ""                   # "rms_per_head": RMSNorm each q / k head over HEAD_DIM before the rotation; "" = none
PRE_NORM_EPS = 0.0              # the norm's epsilon: inv = rsqrt(sum(x^2) / HEAD_DIM + eps)
PRE_NORM_W = ""                 # format of the q / k norm weights ("": a weightless norm)
PRE_NORM_FMT = ""               # round x * inv to this before the weight multiply; "" = keep fp32
PRE_NORM_ROUND = ""             # round the norm output to this before the rotation; "" = fp32 into the rotation
Q_NORM_PATH = ""                # the q norm weight's attribute path on the layer ("": none)
K_NORM_PATH = ""                # the k norm weight's attribute path on the layer ("": none)
THREADS = 256                   # threads per block, from the skeleton
# --- end of parameters -------------------------------------------------------

GROUP = N_Q_HEADS // N_KV_HEADS
HALF = ROT_DIM // 2
PASS = HEAD_DIM - ROT_DIM
WRITE = KV_WRITE == "paged"
ESIZE = 1 if KV_FMT.startswith("fp8") else 2
# The fp8 format's largest finite value: the clamp of a saturating ("mul_recip") cache write.
KV_FP8_MAX = {"fp8_e4m3fnuz": 240.0, "fp8_e4m3": 448.0}.get(KV_FMT, 0.0)
# The table in memory is COS_SIN_SRC when set (an fp32 table the backend reads as a bf16 cast,
# rounded per element on load by _cs_at), else COS_SIN_FMT.
CS_ESIZE = 4 if (COS_SIN_SRC or COS_SIN_FMT) == "fp32" else 2
CS_ROUND = COS_SIN_SRC == "fp32" and COS_SIN_FMT == "bf16"
# The cache layout is four strides, not a backend name (the same addressing as decode_attention):
# K[page, g, pos, j] sits at element page * KV_PAGE_STRIDE + g * KV_HEAD_STRIDE + pos * KV_POS_STRIDE
# + j, and V at KV_V_OFFSET past it.
PAGE_BYTES = KV_PAGE_STRIDE * ESIZE
HEAD_BYTES = KV_HEAD_STRIDE * ESIZE
POS_BYTES = KV_POS_STRIDE * ESIZE
# Where q / k / v of (row r, head h) start, in elements of their input port: r * *_ROW + *_COL + h * dim.
if PACKED:
    Q_ROW = K_ROW = V_ROW = QKV_N
    Q_COL, K_COL, V_COL = Q_OFF, K_OFF, V_OFF
else:
    Q_ROW, K_ROW, V_ROW = N_Q_HEADS * HEAD_DIM, N_KV_HEADS * HEAD_DIM, N_KV_HEADS * V_DIM
    Q_COL = K_COL = V_COL = 0
QKV_TILE = 16                   # columns per tile of the packed input (the skeleton's unit)
# What the stage reads besides q: k when it is rotated for a hand-off or the cache, v likewise.
READ_K = WRITE or K_OUT
READ_V = V_DIM > 0 and (WRITE or V_OUT)
# One task per query head; without the cache write, one per kv head for k_rot / v.
KV_TASKS = 0 if WRITE or not (K_OUT or V_OUT) else N_KV_HEADS
TASKS = N_Q_HEADS + KV_TASKS
# The fused q / k norm: every wave sums one head's squares by itself (lane j, j + WAVE, ...), so the
# statistic needs no LDS and no barrier.
NORM = PRE_NORM == "rms_per_head"
WAVE = 64
NORM_STEPS = -(-HEAD_DIM // WAVE)
W_ESIZE = 4 if PRE_NORM_W == "fp32" else 2


# --- IR type / const helpers ------------------------------------------------

def _i8():  return ir.IntegerType.get_signless(8)
def _i16(): return ir.IntegerType.get_signless(16)
def _i32(): return ir.IntegerType.get_signless(32)
def _i64(): return ir.IntegerType.get_signless(64)
def _f32(): return ir.F32Type.get()
def _bf16(): return ir.BF16Type.get()
def _idxt(): return ir.IndexType.get()


def _ci32(v): return arith.ConstantOp(_i32(), ir.IntegerAttr.get(_i32(), int(v))).result
def _c_idx(v): return arith.ConstantOp(_idxt(), ir.IntegerAttr.get(_idxt(), int(v))).result
def _cf32(v): return arith.ConstantOp(_f32(), ir.FloatAttr.get(_f32(), float(v))).result


def _to_idx(x_i32):
    return arith.IndexCastOp(_idxt(), arith.ExtSIOp(_i64(), x_i32).result).result


def _i64_of(x_i32):
    return arith.ExtSIOp(_i64(), x_i32).result


def _cdiv(a_i32, b_i32):
    return arith.DivUIOp(arith.SubIOp(arith.AddIOp(a_i32, b_i32).result, _ci32(1)).result, b_i32).result


def _add64(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = arith.AddIOp(out, x).result
    return out


def _mul64(x, k):
    return arith.MulIOp(x, d.c_i64(k)).result


# --- element load / store / rounding -----------------------------------------

def _bf16r(x_f32):
    """One round-trip of ``x_f32`` through bf16 (round to nearest even)."""
    return arith.ExtFOp(_f32(), arith.TruncFOp(_bf16(), x_f32).result).result


def _load_bf16_f32(io, base_i64, byte_off):
    """Hand-off bf16 load (sc1 through ``io.load``)."""
    bits = io.load(base_i64, byte_off, 2)
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), d._raw(bits)).result).result


def _bf16_bits(val_f32):
    return llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), val_f32).result).result


def _store_bf16(io, base_i64, byte_off, val_f32):
    io.store(base_i64, byte_off, _bf16_bits(val_f32))


def _cs_at(cs_i64, off_i64):
    """f32 value of the cos/sin table element at byte offset ``off`` (a plain load: the table is a
    stage argument, not hand-off data). With ``CS_ROUND`` the fp32 element is rounded to bf16 (RNE),
    which is what the backend's ``.to(bf16)`` copy of the table holds."""
    if CS_ESIZE == 4:
        val = llvm.LoadOp(_f32(), d._ptr(d.addr(cs_i64, off_i64)), alignment=4).result
        return _bf16r(val) if CS_ROUND else val
    bits = llvm.LoadOp(_i16(), d._ptr(d.addr(cs_i64, off_i64)), alignment=2).result
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits).result).result


def _cache_bits(val_f32, scale_f32):
    """The cache element of ``val_f32``: scaled (``KV_SCALE``), then converted to ``KV_FMT``.

    ``"div"``: ``val / scale`` (``scale_f32`` is the scale). ``"mul_recip"``: ``val * rcp`` where
    ``scale_f32`` already holds ``rcp = fp32(1 / scale)``, then finite values clamped to the fp8 range
    (``KV_FP8_MAX``; NaN / Inf pass through), the saturating convert of the backend.
    ``cvt_pk_fp8_f32`` is the arch's fp8 (FNUZ on gfx942, OCP e4m3 on gfx950), round to nearest
    even; ``params.py`` refuses a format that is not the arch's."""
    if scale_f32 is not None and KV_SCALE == "mul_recip":
        val_f32 = _satfinite(arith.MulFOp(val_f32, scale_f32).result)
    elif scale_f32 is not None:
        val_f32 = arith.DivFOp(val_f32, scale_f32).result
    if ESIZE == 2:
        return _bf16_bits(val_f32)
    packed = rocdl.cvt_pk_fp8_f32(_i32(), val_f32, val_f32, _ci32(0), False)
    return arith.TruncIOp(_i8(), d._raw(packed)).result


def _satfinite(val_f32):
    """``val`` clamped to ``[-KV_FP8_MAX, KV_FP8_MAX]`` when finite, else itself (NaN / Inf pass
    through to the convert): ``cvt(med3(v, max, -max))`` of a SATFINITE fp8 convert."""
    mx = _cf32(KV_FP8_MAX)
    clamped = arith.MaximumFOp(arith.MinimumFOp(val_f32, mx).result, _cf32(-KV_FP8_MAX)).result
    finite = arith.CmpFOp(arith.CmpFPredicate.OLT, math.AbsFOp(val_f32).result, _cf32(float("inf"))).result
    return arith.SelectOp(finite, clamped, val_f32).result


def _rotate(x, y, c, s):
    """``(x c - y s, y c + x s)`` in ``ROPE_MATH``. ``bf16_ops`` is a torch rope on bf16 tensors: the
    cos / sin rows are cast to the input's dtype first (a no-op for a bf16 table, a rounding for an
    fp32 one; with ``COS_SIN_SRC`` the load has already rounded them), then every product and sum is
    rounded to bf16 -- also what sgl_kernel's ``rotary_embedding_kernel<bf16, ...>`` does (c10::BFloat16
    operators: each ``*`` and ``-`` / ``+`` rounds to bf16)."""
    if ROPE_MATH == "bf16_ops":
        R = _bf16r
        if COS_SIN_FMT == "fp32":
            c, s = R(c), R(s)
        xc, ys = R(arith.MulFOp(x, c).result), R(arith.MulFOp(y, s).result)
        yc, xs = R(arith.MulFOp(y, c).result), R(arith.MulFOp(x, s).result)
        return R(arith.SubFOp(xc, ys).result), R(arith.AddFOp(yc, xs).result)
    return (arith.SubFOp(arith.MulFOp(x, c).result, arith.MulFOp(y, s).result).result,
            arith.AddFOp(arith.MulFOp(y, c).result, arith.MulFOp(x, s).result).result)


def _v_value(val_f32):
    """``v`` as the backend hands it on: ``bf16(v * fp32(V_MUL))`` (one fp32 multiply, one rounding),
    untouched when ``V_MUL == 1``."""
    if V_MUL == 1.0:
        return val_f32
    return _bf16r(arith.MulFOp(val_f32, _cf32(V_MUL)).result)


def _shuffle(v_f32, lane_i32, off):
    partner = arith.XOrIOp(lane_i32, _ci32(off)).result
    idx = arith.ShLIOp(partner, _ci32(2)).result
    got = rocdl.ds_bpermute(_i32(), idx, llvm.BitcastOp(_i32(), v_f32).result)
    return llvm.BitcastOp(_f32(), d._raw(got)).result


def _inv_rms(io, base_i64, hb_i64, lane_i32):
    """``rsqrt(sum(x^2) / HEAD_DIM + PRE_NORM_EPS)`` of the head whose first element is at byte
    ``hb`` of ``base``, in fp32 (the squares of bf16 values are exact). Every wave reduces the whole
    head itself: lane ``l`` sums dims ``l, l + WAVE, ...``, then an XOR butterfly over
    ``ds_bpermute`` gives every lane the total."""
    acc = _cf32(0.0)
    for c in range(NORM_STEPS):
        j = arith.AddIOp(lane_i32, _ci32(c * WAVE)).result if c else lane_i32
        if (c + 1) * WAVE <= HEAD_DIM:
            x = _load_bf16_f32(io, base_i64, _add64(hb_i64, _mul64(_i64_of(j), 2)))
            acc = arith.AddFOp(acc, arith.MulFOp(x, x).result).result
        else:
            valid = d._cmp(arith.CmpIPredicate.ult, j, _ci32(HEAD_DIM))
            jj = arith.SelectOp(valid, j, _ci32(0)).result
            x = _load_bf16_f32(io, base_i64, _add64(hb_i64, _mul64(_i64_of(jj), 2)))
            acc = arith.AddFOp(acc, arith.SelectOp(valid, arith.MulFOp(x, x).result, _cf32(0.0)).result).result
    for off in (1, 2, 4, 8, 16, 32):
        acc = arith.AddFOp(acc, _shuffle(acc, lane_i32, off)).result
    mean = arith.DivFOp(acc, _cf32(float(HEAD_DIM))).result
    return math.RsqrtOp(arith.AddFOp(mean, _cf32(PRE_NORM_EPS)).result).result


def _load_w(w_i64, j64):
    """f32 of norm weight element ``j`` (a plain load: the weight is a stage argument)."""
    if W_ESIZE == 4:
        return llvm.LoadOp(_f32(), d._ptr(d.addr(w_i64, _mul64(j64, 4))), alignment=4).result
    bits = llvm.LoadOp(_i16(), d._ptr(d.addr(w_i64, _mul64(j64, 2))), alignment=2).result
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits).result).result


def _normed(x_f32, inv_f32, w_i64, j64):
    """The norm's output for element ``j`` as the rotation reads it: ``x * inv`` in fp32, rounded to
    ``PRE_NORM_FMT`` before the weight multiply, times the weight, rounded to ``PRE_NORM_ROUND``."""
    if not NORM:
        return x_f32
    n = arith.MulFOp(x_f32, inv_f32).result
    if PRE_NORM_FMT == "bf16":
        n = _bf16r(n)
    if PRE_NORM_W:
        n = arith.MulFOp(n, _load_w(w_i64, j64)).result
    if PRE_NORM_ROUND == "bf16":
        n = _bf16r(n)
    return n


def _pair_dims(i_i32):
    """(x dim, y dim) of rotation pair ``i``."""
    if NEOX:
        return i_i32, arith.AddIOp(i_i32, _ci32(HALF)).result
    two_i = arith.ShLIOp(i_i32, _ci32(1)).result
    return two_i, arith.AddIOp(two_i, _ci32(1)).result


def _strided(tid_i, n, body):
    """``body(j)`` for this thread's share ``j = tid, tid + THREADS, ...`` of ``0 .. n - 1``
    (unrolled at build time; the last stripe is guarded when ``n`` is not a multiple)."""
    for c in range(-(-n // THREADS)):
        j = arith.AddIOp(tid_i, _ci32(c * THREADS)).result if c else tid_i
        if (c + 1) * THREADS <= n:
            body(j)
        else:
            with d.when(d._cmp(arith.CmpIPredicate.ult, j, _ci32(n))):
                body(j)


# --- hand-off waits: only the tiles a task reads -----------------------------

def _wait_packed(io, col0_i32, ncols):
    """``io.wait`` each 16-column tile of the packed input that columns ``[col0, col0 + ncols)``
    touch (a head need not start on a tile boundary)."""
    lo = arith.ShRUIOp(col0_i32, _ci32(4)).result
    hi = arith.ShRUIOp(arith.AddIOp(col0_i32, _ci32(ncols - 1 + QKV_TILE)).result, _ci32(4)).result
    loop = scf.ForOp(_to_idx(lo), _to_idx(hi), _c_idx(1))
    with ir.InsertionPoint(loop.body):
        tile = arith.IndexCastOp(_i32(), loop.induction_variable).result  # noqa: F841
        # --- port port_qkv ---
        io.wait("port_qkv", tile)
        # --- end port port_qkv ---
        scf.YieldOp([])


def _col(base_col, head_i32, dim):
    return arith.AddIOp(_ci32(base_col), arith.MulIOp(head_i32, _ci32(dim)).result).result


def _wait_q(io, h):
    if PACKED:
        _wait_packed(io, _col(Q_COL, h, HEAD_DIM), HEAD_DIM)
        return
    # --- port port_q ---
    io.wait("port_q", h)
    # --- end port port_q ---


def _wait_k(io, g):
    if PACKED:
        _wait_packed(io, _col(K_COL, g, HEAD_DIM), HEAD_DIM)
        return
    # --- port port_k ---
    io.wait("port_k", g)
    # --- end port port_k ---


def _wait_v(io, g):
    if PACKED:
        _wait_packed(io, _col(V_COL, g, V_DIM), V_DIM)
        return
    # --- port port_v ---
    io.wait("port_v", g)
    # --- end port port_v ---


# --- the stage device function ----------------------------------------------

def stage_rope_kv(ctx, io, *, tid, bid, n_blocks, port_q=None, port_k=None, port_v=None, port_qkv=None,
                  port_q_rot=None, port_k_rot=None, port_v_out=None, port_positions=None, kv_cache=None,
                  slot_mapping=None, cos_sin_cache=None, k_scale=None, v_scale=None, q_norm_weight=None,
                  k_norm_weight=None, width=WIDTH):
    """Emit the rope (+ KV-write) IR at the current insertion point of a ``@flyc.kernel`` body.

    The ``port_*`` arguments (renamed to the stage's port names by ``params.fill``) are this rank's
    hand-off port base addresses -- ``port_q`` / ``port_k`` / ``port_v`` or ``port_qkv`` in,
    ``port_q_rot`` / ``port_k_rot`` / ``port_v_out`` out -- and ``port_positions`` (int64 ``[rows]``)
    a layer input; ``cos_sin_cache`` and, with ``KV_WRITE == "paged"``, ``kv_cache``,
    ``slot_mapping`` (int64 ``[rows]``) and (with ``KV_SCALE``) the fp32 scalars ``k_scale`` /
    ``v_scale`` are stage arguments, and with ``PRE_NORM`` and ``PRE_NORM_W`` the norm weights
    ``q_norm_weight`` / ``k_norm_weight`` (``HEAD_DIM`` elements each). A NoPE stage (``ROT_DIM`` 0)
    reads neither ``port_positions`` nor ``cos_sin_cache``. ``tid`` / ``bid`` / ``n_blocks`` are IR
    values, ``width`` a Python int.
    """
    a = {"qo": d.as_i64(port_q_rot), "positions": d.as_i64(port_positions) if ROT_DIM else None,
         "cos_sin_cache": d.as_i64(cos_sin_cache) if ROT_DIM else None, "ks": None, "vs": None,
         "qw": d.as_i64(q_norm_weight) if NORM and PRE_NORM_W else None,
         "kw": d.as_i64(k_norm_weight) if NORM and PRE_NORM_W and READ_K else None}
    if PACKED:
        a["q"] = a["k"] = a["v"] = d.as_i64(port_qkv)
    else:
        a["q"] = d.as_i64(port_q)
        a["k"] = d.as_i64(port_k) if READ_K else None
        a["v"] = d.as_i64(port_v) if READ_V else None
    a["ko"] = d.as_i64(port_k_rot) if K_OUT else None
    a["vo"] = d.as_i64(port_v_out) if V_OUT else None
    if WRITE:
        a["kv_cache"], a["slot_mapping"] = d.as_i64(kv_cache), d.as_i64(slot_mapping)
        if KV_SCALE in ("div", "mul_recip"):
            a["ks"] = llvm.LoadOp(_f32(), d._ptr(d.addr(d.as_i64(k_scale), d.c_i64(0))), alignment=4).result
            a["vs"] = llvm.LoadOp(_f32(), d._ptr(d.addr(d.as_i64(v_scale), d.c_i64(0))), alignment=4).result
        if KV_SCALE == "mul_recip":
            # the backend's k_inv = 1.0f / *k_scale: one correctly rounded fp32 division per call
            a["ks"] = arith.DivFOp(_cf32(1.0), a["ks"]).result
            a["vs"] = arith.DivFOp(_cf32(1.0), a["vs"]).result
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)

    # Tasks owned by this block: ceil((TASKS - bid) / n_blocks), clamped at 0.
    rem = arith.MaxSIOp(arith.SubIOp(_ci32(TASKS), bid_i).result, _ci32(0)).result
    cnt = _cdiv(rem, nb_i)

    task_loop = scf.ForOp(_c_idx(0), _to_idx(cnt), _c_idx(1))
    with ir.InsertionPoint(task_loop.body):
        t = arith.IndexCastOp(_i32(), task_loop.induction_variable).result
        task = arith.AddIOp(bid_i, arith.MulIOp(t, nb_i).result).result
        if WRITE:
            _paged_task(io, tid_i, task, a, width)
        elif KV_TASKS:
            is_q = d._cmp(arith.CmpIPredicate.ult, task, _ci32(N_Q_HEADS))
            with d.when(is_q):
                _q_task(io, tid_i, task, a, width)
            with d.when(d.not_(is_q)):
                _kv_task(io, tid_i, arith.SubIOp(task, _ci32(N_Q_HEADS)).result, a, width)
        else:
            _q_task(io, tid_i, task, a, width)
        scf.YieldOp([])


def _paged_task(io, tid_i, h, a, width):
    """Query head ``h``, its kv head ``g``'s k rotation and the cache write of ``g``'s K / V."""
    g = arith.DivUIOp(h, _ci32(GROUP)).result if GROUP > 1 else h              # its kv head
    lead = (d._cmp(arith.CmpIPredicate.eq, arith.RemUIOp(h, _ci32(GROUP)).result, _ci32(0))
            if GROUP > 1 else None)

    _wait_q(io, h)
    _wait_k(io, g)
    _wait_v(io, g)

    gbase = arith.MulIOp(_i64_of(g), d.c_i64(HEAD_BYTES)).result
    for r in range(width):
        _row(io, tid_i, a, r=r, h=h, g=g, gbase=gbase, lead=lead, do_q=True, do_k=True, do_v=True)

    io.publish("port_q_rot", h)
    # --- k_rot hand-off (params.fill drops this block when K_OUT is False) ---
    if K_OUT:
        io.publish("port_k_rot", g, enabled=lead)
    # --- end of k_rot hand-off ---
    if V_OUT:
        # --- port port_v_out ---
        io.publish("port_v_out", g, enabled=lead)
        # --- end port port_v_out ---
        pass


def _q_task(io, tid_i, h, a, width):
    """Query head ``h`` alone (no cache write)."""
    _wait_q(io, h)
    for r in range(width):
        _row(io, tid_i, a, r=r, h=h, g=None, gbase=None, lead=None, do_q=True, do_k=False, do_v=False)
    io.publish("port_q_rot", h)


def _kv_task(io, tid_i, g, a, width):
    """kv head ``g``: its k rotation (``K_OUT``) and v (``V_OUT``) hand-offs, no cache write."""
    if K_OUT:
        _wait_k(io, g)
    if V_OUT:
        _wait_v(io, g)
    for r in range(width):
        _row(io, tid_i, a, r=r, h=None, g=g, gbase=None, lead=None, do_q=False, do_k=K_OUT, do_v=V_OUT)
    if K_OUT:
        # --- port port_k_rot ---
        io.publish("port_k_rot", g)
        # --- end port port_k_rot ---
        pass
    if V_OUT:
        # --- port port_v_out ---
        io.publish("port_v_out", g)
        # --- end port port_v_out ---
        pass


def _when_lead(lead, fn):
    if lead is None:
        fn()
    else:
        with d.when(lead):
            fn()


def _row(io, tid_i, a, *, r, h, g, gbase, lead, do_q, do_k, do_v):
    """Decode row ``r`` of query head ``h`` (``do_q``) and kv head ``g`` (``do_k`` / ``do_v``), by all
    threads of the block; ``lead`` gates the k_rot / v hand-off stores (the cache write is not)."""
    write = cbase = None
    if WRITE:
        slot = llvm.LoadOp(_i64(), d._ptr(d.addr(a["slot_mapping"], d.c_i64(r * 8))), alignment=8).result
        write = d._cmp(arith.CmpIPredicate.sge, slot, d.c_i64(0))
        # Byte offset of (page, kv head g, position) in the cache; only used under ``write``.
        page = arith.DivUIOp(slot, d.c_i64(BLOCK_SIZE)).result
        off = arith.RemUIOp(slot, d.c_i64(BLOCK_SIZE)).result
        cbase = _add64(_mul64(page, PAGE_BYTES), gbase, _mul64(off, POS_BYTES))
    # Byte bases of (row, head): in the input port(s) and in the outputs.
    if do_q:
        qb = _mul64(_i64_of(arith.AddIOp(_ci32(r * Q_ROW + Q_COL), arith.MulIOp(h, _ci32(HEAD_DIM)).result
                                         ).result), 2)
        qob = _mul64(_i64_of(arith.AddIOp(_ci32(r * N_Q_HEADS), h).result), HEAD_DIM * 2)
    if do_k:
        kb = _mul64(_i64_of(arith.AddIOp(_ci32(r * K_ROW + K_COL), arith.MulIOp(g, _ci32(HEAD_DIM)).result
                                         ).result), 2)
        kob = _mul64(_i64_of(arith.AddIOp(_ci32(r * N_KV_HEADS), g).result), HEAD_DIM * 2)
    if do_v:
        vb = _mul64(_i64_of(arith.AddIOp(_ci32(r * V_ROW + V_COL), arith.MulIOp(g, _ci32(V_DIM)).result
                                         ).result), 2)
        vob = _mul64(_i64_of(arith.AddIOp(_ci32(r * N_KV_HEADS), g).result), V_DIM * 2)
    cs_row = None
    if (do_q or do_k) and ROT_DIM:
        prow = llvm.LoadOp(_i64(), d._ptr(d.addr(a["positions"], d.c_i64(r * 8))), alignment=8).result
        cs_row = _mul64(prow, ROT_DIM * CS_ESIZE)
    # The fused norm's 1 / rms of this row's q head and k head (every wave computes it by itself).
    inv_q = inv_k = None
    if NORM:
        lane = arith.AndIOp(tid_i, _ci32(WAVE - 1)).result
        if do_q:
            inv_q = _inv_rms(io, a["q"], qb, lane)
        if do_k:
            inv_k = _inv_rms(io, a["k"], kb, lane)

    def ld_q(jo, j64):
        return _normed(_load_bf16_f32(io, a["q"], _add64(qb, jo)), inv_q, a["qw"], j64)

    def ld_k(jo, j64):
        return _normed(_load_bf16_f32(io, a["k"], _add64(kb, jo)), inv_k, a["kw"], j64)

    def k_store(j64, val):
        """k_rot store (the lead task only) and the K cache write of k dim ``j``."""
        if K_OUT:
            _when_lead(lead, lambda: _store_bf16(io, a["ko"], _add64(kob, _mul64(j64, 2)), val))
        if WRITE:
            kval = _bf16r(val) if K_ROUND == "bf16" else val
            with d.when(write):
                io.store(a["kv_cache"], _add64(cbase, _mul64(j64, ESIZE)), _cache_bits(kval, a["ks"]))

    def pair(i):
        xd, yd = _pair_dims(i)
        xo, yo = _mul64(_i64_of(xd), 2), _mul64(_i64_of(yd), 2)
        ci = _mul64(_i64_of(i), CS_ESIZE)
        c = _cs_at(a["cos_sin_cache"], _add64(cs_row, ci))
        s = _cs_at(a["cos_sin_cache"], _add64(cs_row, ci, d.c_i64(HALF * CS_ESIZE)))
        xj, yj = _i64_of(xd), _i64_of(yd)
        if do_q:
            qx, qy = _rotate(ld_q(xo, xj), ld_q(yo, yj), c, s)
            _store_bf16(io, a["qo"], _add64(qob, xo), qx)
            _store_bf16(io, a["qo"], _add64(qob, yo), qy)
        if do_k:
            kx, ky = _rotate(ld_k(xo, xj), ld_k(yo, yj), c, s)
            k_store(xj, kx)
            k_store(yj, ky)

    def passthrough(jp):
        j = arith.AddIOp(jp, _ci32(ROT_DIM)).result if ROT_DIM else jp
        j64 = _i64_of(j)
        jo = _mul64(j64, 2)
        if do_q:
            _store_bf16(io, a["qo"], _add64(qob, jo), ld_q(jo, j64))
        if do_k:
            k_store(j64, ld_k(jo, j64))

    def v_elem(j):
        j64 = _i64_of(j)
        val = _v_value(_load_bf16_f32(io, a["v"], _add64(vb, _mul64(j64, 2))))
        if V_OUT:
            _when_lead(lead, lambda: _store_bf16(io, a["vo"], _add64(vob, _mul64(j64, 2)), val))
        if WRITE:
            with d.when(write):
                io.store(a["kv_cache"], _add64(cbase, _mul64(j64, ESIZE), d.c_i64(KV_V_OFFSET * ESIZE)),
                         _cache_bits(val, a["vs"]))

    if do_q or do_k:
        _strided(tid_i, HALF, pair)
        if PASS:
            _strided(tid_i, PASS, passthrough)
    if do_v and READ_V:
        _strided(tid_i, V_DIM, v_elem)


# --- per-(width, n_blocks) launcher, JIT-compiled on first use --------------

_CACHE: dict = {}


def rope_kv_launcher(width: int, n_blocks: int):
    """The standalone launcher: one build per (width, n_blocks). Every address is always passed (0
    when the parameters do not use it)."""
    ck = (int(width), int(n_blocks))
    if ck in _CACHE:
        return _CACHE[ck]
    w, nb = ck

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_rope_kv(q: Int64, k: Int64, v: Int64, qkv: Int64, q_rot: Int64, k_rot: Int64, v_out: Int64,
                   positions: Int64, kv_cache: Int64, slot_mapping: Int64, cos_sin_cache: Int64,
                   k_scale: Int64, v_scale: Int64, q_norm_w: Int64, k_norm_w: Int64):
        stage_rope_kv(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                      port_q=None if PACKED else q, port_k=None if PACKED or not READ_K else k,
                      port_v=None if PACKED or not READ_V else v, port_qkv=qkv if PACKED else None,
                      port_q_rot=q_rot, port_k_rot=k_rot if K_OUT else None,
                      port_v_out=v_out if V_OUT else None, port_positions=positions if ROT_DIM else None,
                      kv_cache=kv_cache if WRITE else None, slot_mapping=slot_mapping if WRITE else None,
                      cos_sin_cache=cos_sin_cache if ROT_DIM else None,
                      k_scale=k_scale if WRITE and KV_SCALE else None,
                      v_scale=v_scale if WRITE and KV_SCALE else None,
                      q_norm_weight=q_norm_w if NORM and PRE_NORM_W else None,
                      k_norm_weight=k_norm_w if NORM and PRE_NORM_W and READ_K else None, width=w)

    @flyc.jit
    def run_rope_kv(q: Int64, k: Int64, v: Int64, qkv: Int64, q_rot: Int64, k_rot: Int64, v_out: Int64,
                    positions: Int64, kv_cache: Int64, slot_mapping: Int64, cos_sin_cache: Int64,
                    k_scale: Int64, v_scale: Int64, q_norm_w: Int64, k_norm_w: Int64,
                    stream: Stream = Stream(None)):
        mk_rope_kv(q, k, v, qkv, q_rot, k_rot, v_out, positions, kv_cache, slot_mapping, cos_sin_cache,
                   k_scale, v_scale, q_norm_w, k_norm_w).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1),
                                                                stream=stream)

    run_rope_kv.func.__name__ = f"mk_rope_kv_w{w}_b{nb}"
    _CACHE[ck] = run_rope_kv
    return run_rope_kv
