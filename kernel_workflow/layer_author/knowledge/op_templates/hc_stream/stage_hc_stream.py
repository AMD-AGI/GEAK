"""op template ``hc_stream`` -- a hyper-connection stream mix (the previous sub-block's "post" + this sub-block's
"pre" + an optional folded RMSNorm) as a fused-stage device function.

Copy this file into ``kernel_src/stage_<id>.py`` and fill it with ``params.py`` (``fill`` renders the
parameter block, renames the device function to ``stage_<id>`` and the ``port_*`` arguments and io port
literals to the stage's port names). Nothing outside that block is meant to be edited for a new shape.

The layer carries ``HC`` residual streams. Per row ``r`` of ``WIDTH`` (``H = HIDDEN``, ``n = HC``,
``M = 2 n + n * n`` mixes; every value fp32)::

    new[j, c]   = x[c] * post[j] + sum_i comb[i, j] * res[i, c]       (x * post first, then one FMA per i)
    s[j, c]     = ST(new[j, c])                                       the stored stream: new_residual[j, c]
    v           = new (MIX_FROM "unrounded") or s (MIX_FROM "stored")    the values the mixes read
    m[k]        = (sum_{j, c} fn[k, j * H + c] * v[j, c]) * rsqrt(sum v^2 / (n * H) + RMS_EPS)
    pre[j]      = sigmoid(m[j] * scale[0] + base[j]) + PRE_EPS
    post'[j]    = sigmoid(m[n + j] * scale[1] + base[n + j]) * POST_MULT          -> new_post_mix [n, 1]
    comb'       = Sinkhorn(m[2n:] * scale[2] + base[2n:], SINK_EPS, ITERS)         -> new_res_mix [n, n]
                  (softmax over the last axis + eps, a column normalisation, then ITERS - 1 (row, column)
                  normalisations, each dividing by (sum + eps))
    coll[c]     = sum_j pre[j] * s[j, c];   lay[c] = ST(coll[c])
    out[c]      = lay[c] (no FUSED_NORM), else ST(lay[c] * w[c] * inv) with
                  inv = rsqrt(sum_c u[c]^2 / H + NORM_EPS), u = coll (NORM_VAR "exact") or lay ("rounded");
                  NORM_FMT "bf16": ST(RNE_bf16(lay[c] * inv) * w[c]) (a separate norm that casts to the weight
                  type first)

``ST`` is the backend's bf16 store: round to nearest even (``STORE_ROUND "rne"``) or truncation toward zero
(``"trunc"``: the low 16 bits dropped). Read the switches off the backend's own kernel
(``op_spec.native_sources``); ``params.py`` refuses a stage whose ``op_params`` do not state them.

The fp32 orders (W8; rendered only when on, see params.POST_ORDERS / COLLAPSE_ORDERS for the aiter citations):
``POST_ORDER "x_first"`` (above) or ``"s0_first"``: ``new[j] = fma(x, post[j], rnd(res[0] * comb[0, j]))``, then one
FMA per ``i >= 1``; ``COLLAPSE_ORDER "fma_seq"`` (``rnd(pre[0] * s[0])``, then one FMA per ``j``) or ``"aiter_dpp4"``:
``coll = fma(s[0], pre[0], rnd(s[1] * pre[1])) + fma(s[2], pre[2], rnd(s[3] * pre[3]))`` (n = 4 only).

Parallelism (a task waits only for tasks of lower index, so the stage is correct for any ``n_blocks >= 1``;
``bid == t mod n_blocks`` owns task ``t`` through a grid-stride loop):

- tasks ``0 .. NT - 1`` (``NT = H / 16``), the **column tasks**: task ``t`` owns columns ``16 t .. 16 t + 15``
  of every stream of every row. Wave ``r mod NW`` does row ``r``: lane ``L`` holds stream element
  ``e = L + 64 i`` (stream ``e / 16``, column ``e mod 16``), forms ``new`` and stores ``s``, and accumulates
  its ``M`` partial dot products and its share of ``sum v^2``; an XOR butterfly reduces them over the wave
  and the ``M + 1`` partials go to the stage scratch ``mix_part``; then the task posts its flag.
- task ``NT``, the **owner**: waits for the ``NT`` flags (thread ``j`` polls flags ``j, j + THREADS, ...``),
  reduces the partials of each row in a fixed order (thread sums over tasks, wave butterfly, waves in index
  order through LDS: the result does not depend on ``n_blocks``), forms the mixes, runs Sinkhorn one comb
  element per lane (row / column sums gathered with ``ds_bpermute`` in index order), stores ``post'`` and
  ``comb'``, and with ``FUSED_NORM`` reduces the norm statistic over the whole row's collapse (8 columns per
  16-byte load). Rows are ``scf.for`` loops, so the registers do not grow with the width. It hands
  ``pre`` and ``inv`` to the scratch, posts its flag, and publishes the stream, post and comb tiles (one
  per stream: their stores, by the column tasks, are drained before those tasks' flags).
- tasks ``NT + 1 .. 2 NT``, the **norm tasks**: task ``NT + 1 + t`` waits for the owner's flag and writes
  (and publishes) the 16-column tile ``t`` of the normed output.

The owner and the norm tasks recompute ``s`` from the stage inputs with the column tasks' exact steps (the
same helper, so the same bits) instead of reading the stream output: that output may be a layer output
written with plain stores by another CTA.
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

# W8 reduction-order switches: rendered into the block below only when on (params.SWITCH_ORDER); these are the off
# values (the template v1 orders), so a stage filled before W8 builds exactly what it built before.
POST_ORDER = "x_first"          # "s0_first": fma(x, post, rnd(res0 * comb0)), then one FMA per stream i >= 1
COLLAPSE_ORDER = "fma_seq"      # "aiter_dpp4": fma(s0, pre0, rnd(s1 pre1)) + fma(s2, pre2, rnd(s3 pre3)) (n = 4)

# --- parameters (params.py renders this block from op_spec.json) -------------
# Placeholder values: the build always renders this block, so nothing below is a default.
WIDTH = 1                       # rows per call; one build per width
HIDDEN = 512                    # row length H of x, of every stream and of the normed row (a multiple of 16)
HC = 2                          # streams n; mixes M = 2 n + n * n
ITERS = 3                       # Sinkhorn iterations (>= 1)
RMS_EPS = 1e-06                 # eps of the mixes' RMS over the n * H stream values
PRE_EPS = 0.0                   # added to sigmoid() of the pre mixes
SINK_EPS = 0.0                  # Sinkhorn eps (after the softmax and in every normalisation)
POST_MULT = 1.0                 # multiplier of sigmoid() of the post mixes
STORE_ROUND = "rne"             # bf16 stores: "rne" (to nearest even) or "trunc" (toward zero)
MIX_FROM = "unrounded"          # the mixes read the fp32 new stream ("unrounded") or the stored bf16 one ("stored")
FUSED_NORM = True               # an RMSNorm of the collapsed row is folded into the stage
NORM_EPS = 1e-06                # its variance epsilon (FUSED_NORM)
NORM_VAR = "exact"              # its variance over the fp32 collapse ("exact") or the stored one ("rounded")
NORM_FMT = ""                   # "bf16": round lay * inv to bf16 (to nearest) before the weight; "" = fp32
NORM_WEIGHT_FMT = "bf16"        # the norm weight's element type ("" without FUSED_NORM)
FN_ROW_STRIDE = 1024            # elements between rows of the mixing projection fn [M, n * H] (columns contiguous)
X_PORT = "x"                    # branch output port name [rows, H] bf16
RES_PORT = "residual"           # streams input port name [rows, n, H] bf16
POST_PORT = "post_mix"          # post mix input port name [rows, n, 1] fp32
COMB_PORT = "res_mix"           # comb input port name [rows, n, n] fp32
RESOUT_PORT = "new_residual"    # new streams output port name [rows, n, H] bf16
POSTOUT_PORT = "new_post_mix"   # new post mix output port name [rows, n, 1] fp32
COMBOUT_PORT = "new_res_mix"    # new comb output port name [rows, n, n] fp32
OUT_PORT = "layer_input"        # normed (or collapsed) row output port name [rows, H] bf16
X_HANDOFF = True                # X_PORT is a hand-off port (wait + sc1 loads)
RES_HANDOFF = True              # RES_PORT is a hand-off port
POST_HANDOFF = True             # POST_PORT is a hand-off port
COMB_HANDOFF = True             # COMB_PORT is a hand-off port
RESOUT_HANDOFF = True           # RESOUT_PORT is a hand-off port (sc1 stores + publish)
POSTOUT_HANDOFF = True          # POSTOUT_PORT is a hand-off port
COMBOUT_HANDOFF = True          # COMBOUT_PORT is a hand-off port
OUT_HANDOFF = True              # OUT_PORT is a hand-off port
FN_PATH = "hc.fn"               # attribute path of fn [M, n * H] fp32 on the framework layer
BASE_PATH = "hc.base"           # attribute path of base [M] fp32
SCALE_PATH = "hc.scale"         # attribute path of scale [3] fp32
NORM_PATH = "norm.weight"       # attribute path of the norm weight [H] ("" without FUSED_NORM)
THREADS = 256                   # threads per block, from the skeleton
# --- end of parameters -------------------------------------------------------

WAVE = 64
NW = THREADS // WAVE
TILE_COLS = 16
NT = HIDDEN // TILE_COLS        # column tasks, and the normed output's 16-column tiles
MIXES = 2 * HC + HC * HC
REC = MIXES + 1                 # per (row, column task): M partial dot products and the partial sum of squares
OREC = HC + 1                   # per row, from the owner: pre[n] and the norm's 1 / rms
OWNER = NT
TASKS = 2 * NT + 1
ROW_ELEMS = TILE_COLS * HC      # stream values of one row in a column task
EPL = -(-ROW_ELEMS // WAVE)     # of them per lane
VEC_STEPS = -(-(HIDDEN // 8) // THREADS)   # owner's norm pass: 8 columns per thread and step
PART_STEPS = -(-NT // THREADS)
ROWS_PER_PASS = THREADS // TILE_COLS
TRUNC = STORE_ROUND == "trunc"
MIX_STORED = MIX_FROM == "stored"
VAR_EXACT = NORM_VAR == "exact"
NWSIZE = 4 if NORM_WEIGHT_FMT == "fp32" else 2
SCRATCH = "mix_part"            # the stage scratch's name (params.derive declares it)
# A value this code does not build is refused here, never replaced by another order (params.derive refuses it first).
if POST_ORDER not in ("x_first", "s0_first"):
    raise ValueError(f"hc_stream: POST_ORDER {POST_ORDER!r} is not an order this template builds")
if COLLAPSE_ORDER not in ("fma_seq", "aiter_dpp4") or (COLLAPSE_ORDER == "aiter_dpp4" and HC != 4):
    raise ValueError(f"hc_stream: COLLAPSE_ORDER {COLLAPSE_ORDER!r} with HC {HC} is not an order this template builds")


def own_off(width):
    """Byte offset of the owner's records (``pre`` and ``inv`` per row) in the stage scratch."""
    return 4 * int(width) * REC * NT


def flag_off(width):
    """Byte offset of the first flag word (one 8-byte flag per column task and one for the owner)."""
    return -(-(own_off(width) + 4 * int(width) * OREC) // 8) * 8


def scratch_elems(width):
    """u32 elements of the stage scratch at ``width``."""
    return flag_off(width) // 4 + 2 * (NT + 1)


def lds_bytes(width):
    """LDS of the owner's block reductions: per row the waves' M + 1 partials and the norm statistic."""
    return 4 * NW * (REC + 1) * int(width)


# --- IR type / const helpers ------------------------------------------------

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


def _i64_of(x_i32):
    return arith.ExtSIOp(_i64(), x_i32).result


def _to_idx(x_i32):
    return arith.IndexCastOp(_idxt(), _i64_of(x_i32)).result


def _iadd(a, b): return arith.AddIOp(a, b).result
def _imul(a, b): return arith.MulIOp(a, b).result
def _mul(a, b): return arith.MulFOp(a, b).result
def _add(a, b): return arith.AddFOp(a, b).result
def _div(a, b): return arith.DivFOp(a, b).result
def _fma(a, b, c): return math.FmaOp(a, b, c).result
def _sel(c, a, b): return arith.SelectOp(c, a, b).result
def _lt(a, b): return d._cmp(arith.CmpIPredicate.ult, a, b)
def _eq(a, b): return d._cmp(arith.CmpIPredicate.eq, a, b)


def _boff(idx_i32, esize):
    """Byte offset (i64) of element ``idx`` of ``esize``-byte elements."""
    return _i64_of(_imul(idx_i32, _ci32(esize)))


# --- rounding / element access ---------------------------------------------

def _stored(x_f32):
    """``x`` as the backend stores it in bf16 (``STORE_ROUND``), as the f32 of that bf16."""
    if TRUNC:
        bits = llvm.BitcastOp(_i32(), x_f32).result
        return llvm.BitcastOp(_f32(), arith.AndIOp(bits, _ci32(-65536)).result).result
    return _rne(x_f32)


def _rne(x_f32):
    return arith.ExtFOp(_f32(), arith.TruncFOp(_bf16(), x_f32).result).result


def _bits16(v_f32):
    """The bf16 bits of ``v`` (an f32 that is exactly a bf16 value)."""
    bits = llvm.BitcastOp(_i32(), v_f32).result
    return arith.TruncIOp(_i16(), arith.ShRUIOp(bits, _ci32(16)).result).result


def _ld_bf16(io, base, off_i64, handoff):
    """f32 of the bf16 at byte offset ``off``: sc1 through ``io.load`` for a hand-off port, a plain load
    for a layer input."""
    if handoff:
        bits = d._raw(io.load(base, off_i64, 2))
    else:
        bits = llvm.LoadOp(_i16(), d._ptr(d.addr(base, off_i64)), alignment=2).result
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits).result).result


def _ld_f32(io, base, off_i64, handoff):
    if handoff:
        return llvm.BitcastOp(_f32(), d._raw(io.load(base, off_i64, 4))).result
    return llvm.LoadOp(_f32(), d._ptr(d.addr(base, off_i64)), alignment=4).result


def _st_bf16(io, base, off_i64, v_f32, handoff):
    bits = _bits16(v_f32)
    if handoff:
        io.store(base, off_i64, bits)
    else:
        llvm.StoreOp(bits, d._ptr(d.addr(base, off_i64)), alignment=2)


def _st_f32(io, base, off_i64, v_f32, handoff):
    if handoff:
        io.store(base, off_i64, llvm.BitcastOp(_i32(), v_f32).result)
    else:
        llvm.StoreOp(v_f32, d._ptr(d.addr(base, off_i64)), alignment=4)


def _ldw(base, idx_i32):
    """An fp32 layer tensor element (a stage argument: plain load)."""
    return llvm.LoadOp(_f32(), d._ptr(d.addr(base, _boff(idx_i32, 4))), alignment=4).result


def _ld_norm_w(base, col_i32):
    if NORM_WEIGHT_FMT == "fp32":
        return _ldw(base, col_i32)
    bits = llvm.LoadOp(_i16(), d._ptr(d.addr(base, _boff(col_i32, 2))), alignment=2).result
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits).result).result


def _sc_store(base, off_i64, v_f32):
    S.store(base, off_i64, llvm.BitcastOp(_i32(), v_f32).result)


def _sc_load(base, off_i64):
    return llvm.BitcastOp(_f32(), d._raw(S.load(base, off_i64, 4))).result


# --- reductions --------------------------------------------------------------

def _shuffle(v_f32, lane_i32, off):
    partner = arith.XOrIOp(lane_i32, _ci32(off)).result
    idx = arith.ShLIOp(partner, _ci32(2)).result
    got = rocdl.ds_bpermute(_i32(), idx, llvm.BitcastOp(_i32(), v_f32).result)
    return llvm.BitcastOp(_f32(), d._raw(got)).result


def _wave_sum(v_f32, lane_i32):
    """Sum over the 64 lanes of a wave (XOR butterfly over ``ds_bpermute``); every lane gets it."""
    for off in (1, 2, 4, 8, 16, 32):
        v_f32 = _add(v_f32, _shuffle(v_f32, lane_i32, off))
    return v_f32


def _lds_base(nbytes):
    """i32 LDS byte address of a fresh ``nbytes`` static allocation (16-byte aligned)."""
    st = fx.SharedAllocator().allocate(int(max(nbytes, 16)), alignment=16)
    return llvm.PtrToIntOp(_i32(), fx.to_llvm_ptr(st._ptr)).result


def _lds_ptr(base_i32, off_i32):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=3), _iadd(base_i32, off_i32)).result


def _block_sums(vals, lane, wave, lds, slot_i32):
    """Every thread gets the block-wide sum of each of ``vals``: the wave butterfly, then lane 0 of each wave
    leaves its sums in LDS at byte ``slot`` (an i32; a region no other call of this launch uses) and every thread
    adds the waves in index order (a fixed order)."""
    n = len(vals)
    sums = [_wave_sum(v, lane) for v in vals]
    with d.when(_eq(lane, _ci32(0))):
        for k, s in enumerate(sums):
            at = _iadd(_iadd(slot_i32, _ci32(4 * k)), _imul(wave, _ci32(4 * n)))
            llvm.StoreOp(s, _lds_ptr(lds, at), alignment=4)
    gpu.barrier()
    totals = []
    for k in range(n):
        tot = None
        for w in range(NW):
            v = llvm.LoadOp(_f32(), _lds_ptr(lds, _iadd(slot_i32, _ci32(4 * (w * n + k)))), alignment=4).result
            tot = v if tot is None else _add(tot, v)
        totals.append(tot)
    return totals


# --- the value pipeline (shared by every task so the same inputs give the same bits) -------------

def _new_stream(xv, post_j, comb_col, res_vals):
    """``new[j] = x * post[j] + sum_i comb[i, j] * res[i]`` in fp32, in the backend's order (``POST_ORDER``)."""
    if POST_ORDER == "s0_first":
        acc = _fma(xv, post_j, _mul(res_vals[0], comb_col[0]))
        for i in range(1, HC):
            acc = _fma(res_vals[i], comb_col[i], acc)
        return acc
    acc = _mul(xv, post_j)
    for i in range(HC):
        acc = _fma(res_vals[i], comb_col[i], acc)
    return acc


def _row_off(r_i32, elems, esize):
    """Byte offset (i64) of row ``r`` (a runtime i32) of a row-major tensor of ``elems`` elements per row."""
    return _boff(_imul(r_i32, _ci32(elems)), esize)


def _x_off(r_i32, col_i32):
    return _iadd_i64(_row_off(r_i32, HIDDEN, 2), _boff(col_i32, 2))


def _res_off(r_i32, i, col_i32):
    """Byte offset of stream ``i`` (a Python int or an i32), column ``col`` of row ``r`` of a [rows, n, H] port."""
    ri = _iadd(_imul(r_i32, _ci32(HC)), i if not isinstance(i, int) else _ci32(i))
    return _iadd_i64(_row_off(ri, HIDDEN, 2), _boff(col_i32, 2))


def _mixes_in(io, a, r):
    """The row's input post mix [n] and comb [n][n] (fp32); ``r`` a runtime i32."""
    pb, cb = _imul(r, _ci32(HC)), _imul(r, _ci32(HC * HC))
    pin = [_ld_f32(io, a["post"], _boff(_iadd(pb, _ci32(j)), 4), POST_HANDOFF) for j in range(HC)]
    cin = [[_ld_f32(io, a["comb"], _boff(_iadd(cb, _ci32(i * HC + j)), 4), COMB_HANDOFF) for j in range(HC)]
           for i in range(HC)]
    return pin, cin


def _collapse_vals(xv, rv, post_in, comb_in, pre):
    """``(coll, lay)`` of one column from its x and stream values: the stored streams recomputed, summed with the
    pre weights in fp32, and that sum as stored."""
    if COLLAPSE_ORDER == "aiter_dpp4":
        s = [_stored(_new_stream(xv, post_in[j], [comb_in[i][j] for i in range(HC)], rv)) for j in range(HC)]
        coll = _add(_fma(s[0], pre[0], _mul(s[1], pre[1])), _fma(s[2], pre[2], _mul(s[3], pre[3])))
        return coll, _stored(coll)
    coll = None
    for j in range(HC):
        s = _stored(_new_stream(xv, post_in[j], [comb_in[i][j] for i in range(HC)], rv))
        coll = _mul(pre[j], s) if coll is None else _fma(pre[j], s, coll)
    return coll, _stored(coll)


def _collapse(io, a, r, col_i32, post_in, comb_in, pre):
    """``(coll, lay)`` at column ``col`` of row ``r``."""
    xv = _ld_bf16(io, a["x"], _x_off(r, col_i32), X_HANDOFF)
    rv = [_ld_bf16(io, a["res"], _res_off(r, i, col_i32), RES_HANDOFF) for i in range(HC)]
    return _collapse_vals(xv, rv, post_in, comb_in, pre)


def _ld_bf16x8(io, base, off_i64, handoff):
    """The 8 bf16 at the 16-byte aligned byte offset ``off`` as f32, lowest address first (``base`` uniform: an sc1
    buffer load through ``io.load`` for a hand-off port, a plain vector load for a layer input)."""
    if handoff:
        v = d._raw(io.load(base, off_i64, 16))
    else:
        v = llvm.LoadOp(ir.VectorType.get([4], _i32()), d._ptr(d.addr(base, off_i64)), alignment=16).result
    vals = []
    for k in range(4):
        wd = llvm.ExtractElementOp(v, _ci32(k)).result
        lo = arith.ShLIOp(wd, _ci32(16)).result
        hi = arith.AndIOp(wd, _ci32(-65536)).result
        vals += [llvm.BitcastOp(_f32(), lo).result, llvm.BitcastOp(_f32(), hi).result]
    return vals


def _iadd_i64(a, b):
    return arith.AddIOp(a, b).result


def _sigmoid(z):
    return _div(_cf32(1.0), _add(_cf32(1.0), math.ExpOp(arith.NegFOp(z).result).result))


def _gather(v_f32, src_lane_i32):
    """``v`` of lane ``src`` of this wave (``ds_bpermute``)."""
    idx = arith.ShLIOp(src_lane_i32, _ci32(2)).result
    got = rocdl.ds_bpermute(_i32(), idx, llvm.BitcastOp(_i32(), v_f32).result)
    return llvm.BitcastOp(_f32(), d._raw(got)).result


def _sinkhorn(logits, lane):
    """The Sinkhorn comb, one element per lane: lane ``L < n * n`` holds element ``(L / n, L mod n)`` (the other
    lanes a copy of element 0) and gets its row / column sums from the lanes of its row / column (``ds_bpermute``,
    in index order, so every lane of a row sums the same values in the same order). Softmax over the last axis
    + eps, a column normalisation, then ITERS - 1 (row, column) rounds, each dividing by (sum + eps). ``logits``:
    the n * n uniform logit values. Returns this lane's element."""
    eps = _cf32(SINK_EPS)
    el = _sel(_lt(lane, _ci32(HC * HC)), lane, _ci32(0))
    i, j = arith.DivUIOp(el, _ci32(HC)).result, arith.RemUIOp(el, _ci32(HC)).result
    row0 = _imul(i, _ci32(HC))
    row_lanes = [_iadd(row0, _ci32(k)) for k in range(HC)]
    col_lanes = [_iadd(_ci32(k * HC), j) for k in range(HC)]

    def total(v, lanes):
        s = None
        for src in lanes:
            g = _gather(v, src)
            s = g if s is None else _add(s, g)
        return s

    lg = logits[0]
    for k in range(1, HC * HC):
        lg = _sel(_eq(el, _ci32(k)), logits[k], lg)
    mx = None
    for src in row_lanes:
        g = _gather(lg, src)
        mx = g if mx is None else arith.MaximumFOp(mx, g).result
    e = math.ExpOp(arith.SubFOp(lg, mx).result).result
    c = _add(_div(e, total(e, row_lanes)), eps)
    c = _div(c, _add(total(c, col_lanes), eps))
    if ITERS > 1:
        loop = scf.ForOp(_c_idx(0), _c_idx(ITERS - 1), _c_idx(1), iter_args=[c])
        with ir.InsertionPoint(loop.body):
            cc = loop.inner_iter_args[0]
            cc = _div(cc, _add(total(cc, row_lanes), eps))
            cc = _div(cc, _add(total(cc, col_lanes), eps))
            scf.YieldOp([cc])
        c = loop.results[0]
    return c


# --- the three kinds of task -------------------------------------------------

def _for(n, body):
    """``for i in range(n): body(i_i32)`` as an ``scf.for`` (a runtime loop: the rows are not unrolled, so the
    compiler cannot hoist one row's loads over another's and the register count does not grow with the width)."""
    loop = scf.ForOp(_c_idx(0), _c_idx(n), _c_idx(1))
    with ir.InsertionPoint(loop.body):
        body(arith.IndexCastOp(_i32(), loop.induction_variable).result)
        scf.YieldOp([])


def _column_row(io, a, t, c0, r, lane):
    """Row ``r`` (runtime) of column task ``t``, by one wave: the new streams of the task's 16 columns, their
    stores and the M + 1 partials, left in the stage scratch by lane k (partial k)."""
    accs = [_cf32(0.0)] * REC
    pb, cb = _imul(r, _ci32(HC)), _imul(r, _ci32(HC * HC))
    for i in range(EPL):
        e = _iadd(lane, _ci32(WAVE * i))
        always = WAVE * (i + 1) <= ROW_ELEMS
        valid = None if always else _lt(e, _ci32(ROW_ELEMS))
        e = e if always else _sel(valid, e, _ci32(0))
        j = arith.ShRUIOp(e, _ci32(4)).result
        col = _iadd(c0, arith.AndIOp(e, _ci32(TILE_COLS - 1)).result)
        xv = _ld_bf16(io, a["x"], _x_off(r, col), X_HANDOFF)
        rv = [_ld_bf16(io, a["res"], _res_off(r, h, col), RES_HANDOFF) for h in range(HC)]
        post_j = _ld_f32(io, a["post"], _boff(_iadd(pb, j), 4), POST_HANDOFF)
        comb_j = [_ld_f32(io, a["comb"], _boff(_iadd(cb, _iadd(_ci32(h * HC), j)), 4), COMB_HANDOFF)
                  for h in range(HC)]
        new = _new_stream(xv, post_j, comb_j, rv)
        s = _stored(new)
        if always:
            _st_bf16(io, a["nres"], _res_off(r, j, col), s, RESOUT_HANDOFF)
        else:
            with d.when(valid):
                _st_bf16(io, a["nres"], _res_off(r, j, col), s, RESOUT_HANDOFF)
        v = s if MIX_STORED else new
        if not always:
            v = _sel(valid, v, _cf32(0.0))
        fcol = _iadd(_imul(j, _ci32(HIDDEN)), col)
        accs = [_fma(_ldw(a["fn"], _iadd(_ci32(k * FN_ROW_STRIDE), fcol)), v, accs[k])
                for k in range(MIXES)] + [_fma(v, v, accs[MIXES])]
    sums = [_wave_sum(acc, lane) for acc in accs]
    # lane k (of each 64-wide round) stores partial k of this row
    for b0 in range(0, REC, WAVE):
        val = sums[b0]
        for k in range(b0 + 1, min(REC, b0 + WAVE)):
            val = _sel(_eq(lane, _ci32(k - b0)), sums[k], val)
        k_i = _iadd(lane, _ci32(b0))
        with d.when(_lt(k_i, _ci32(REC))):
            rec = _iadd(_imul(_iadd(_imul(r, _ci32(REC)), k_i), _ci32(NT)), t)
            _sc_store(a["part"], _boff(rec, 4), val)


def _column_task(ctx, io, a, t, lane, wave, tid, width):
    """Task ``t < NT``: the stream values of columns 16 t .. 16 t + 15, their stores and the partial mixes; wave
    ``w`` takes rows ``w, w + NW, ...``."""
    c0 = _imul(t, _ci32(TILE_COLS))

    def one(ri):
        r = _iadd(wave, _imul(ri, _ci32(NW)))
        with d.when(_lt(r, _ci32(width))):
            _column_row(io, a, t, c0, r, lane)
    _for(-(-width // NW), one)
    S.post(ctx, a["part"], _iadd_i64(_ci64(flag_off(width)), _boff(t, 8)), tid=tid)


def _owner_row(io, a, r, lane, wave, tid, width, lds, sc, base, lead):
    """Row ``r`` (runtime) of the owner: the mixes from the partials, post' / comb', the norm statistic; pre and
    1 / rms to the stage scratch."""
    sb = a["part"]
    accs = [_cf32(0.0)] * REC
    for q in range(PART_STEPS):
        t = _iadd(tid, _ci32(q * THREADS))
        always = THREADS * (q + 1) <= NT
        ok = None if always else _lt(t, _ci32(NT))
        tt = t if always else _sel(ok, t, _ci32(0))
        for k in range(REC):
            rec = _iadd(_imul(_iadd(_imul(r, _ci32(REC)), _ci32(k)), _ci32(NT)), tt)
            v = _sc_load(sb, _boff(rec, 4))
            accs[k] = _add(accs[k], v if always else _sel(ok, v, _cf32(0.0)))
    tot = _block_sums(accs, lane, wave, lds, _imul(r, _ci32(4 * NW * REC)))
    rms = math.RsqrtOp(_add(_mul(tot[MIXES], _cf32(1.0 / (HC * HIDDEN))), _cf32(RMS_EPS))).result
    m = [_mul(tot[k], rms) for k in range(MIXES)]
    pre = [_add(_sigmoid(_fma(m[j], sc[0], base[j])), _cf32(PRE_EPS)) for j in range(HC)]
    pmix = [_mul(_sigmoid(_fma(m[HC + j], sc[1], base[HC + j])), _cf32(POST_MULT)) for j in range(HC)]
    cmix = _sinkhorn([_fma(m[2 * HC + k], sc[2], base[2 * HC + k]) for k in range(HC * HC)], lane)
    pb, cb = _imul(r, _ci32(HC)), _imul(r, _ci32(HC * HC))
    with d.when(lead):
        for j in range(HC):
            _st_f32(io, a["npost"], _boff(_iadd(pb, _ci32(j)), 4), pmix[j], POSTOUT_HANDOFF)
    # wave 0's lanes L < n * n store comb element L
    with d.when(_lt(tid, _ci32(HC * HC))):
        _st_f32(io, a["ncomb"], _boff(_iadd(cb, tid), 4), cmix, COMBOUT_HANDOFF)
    inv = _cf32(0.0)
    if FUSED_NORM:
        # the row's collapse, 8 columns (one 16-byte load per stream) per thread and step
        post_in, comb_in = _mixes_in(io, a, r)
        loop = scf.ForOp(_c_idx(0), _c_idx(VEC_STEPS), _c_idx(1), iter_args=[_cf32(0.0)])
        with ir.InsertionPoint(loop.body):
            q = arith.IndexCastOp(_i32(), loop.induction_variable).result
            slot = _iadd(tid, _imul(q, _ci32(THREADS)))
            always = (HIDDEN // 8) % THREADS == 0
            ok = None if always else _lt(slot, _ci32(HIDDEN // 8))
            slot = slot if always else _sel(ok, slot, _ci32(0))
            col0 = _imul(slot, _ci32(8))
            xs = _ld_bf16x8(io, a["x"], _x_off(r, col0), X_HANDOFF)
            rs = [_ld_bf16x8(io, a["res"], _res_off(r, i, col0), RES_HANDOFF) for i in range(HC)]
            acc0 = loop.inner_iter_args[0]
            acc = acc0
            for e in range(8):
                coll, lay = _collapse_vals(xs[e], [rs[i][e] for i in range(HC)], post_in, comb_in, pre)
                u = coll if VAR_EXACT else lay
                acc = _fma(u, u, acc)
            scf.YieldOp([acc if always else _sel(ok, acc, acc0)])
        nslot = _iadd(_ci32(4 * NW * REC * width), _imul(r, _ci32(4 * NW)))
        ss = _block_sums([loop.results[0]], lane, wave, lds, nslot)[0]
        inv = math.RsqrtOp(_add(_mul(ss, _cf32(1.0 / HIDDEN)), _cf32(NORM_EPS))).result
    ob = _iadd_i64(_ci64(own_off(width)), _row_off(r, OREC, 4))
    with d.when(lead):
        for k, v in enumerate(pre + [inv]):
            _sc_store(sb, _iadd_i64(ob, _ci64(4 * k)), v)


def _owner_task(ctx, io, a, lane, wave, tid, width, lds):
    """Task ``NT``: the mixes of every row from the column tasks' partials, post' / comb', the norm statistic;
    hands pre / inv to the norm tasks and publishes the stream and mix tiles."""
    sb = a["part"]
    if X_HANDOFF: io.wait_all("port_x", THREADS)
    fl = flag_off(width)
    d.grid_stride(tid, NT, d.c_i64(THREADS),
                  lambda t64: S.wait(ctx, sb, arith.AddIOp(_ci64(fl), arith.MulIOp(t64, _ci64(8)).result).result))
    gpu.barrier()
    sc = [_ldw(a["scale"], _ci32(i)) for i in range(3)]
    base = [_ldw(a["base"], _ci32(k)) for k in range(MIXES)]
    lead = _eq(tid, _ci32(0))
    _for(width, lambda r: _owner_row(io, a, r, lane, wave, tid, width, lds, sc, base, lead))
    S.post(ctx, sb, _ci64(fl + 8 * OWNER), tid=tid)
    for j in range(HC):
        if RESOUT_HANDOFF: io.publish("port_new_residual", _ci32(j))
        if POSTOUT_HANDOFF: io.publish("port_new_post", _ci32(j))
        if COMBOUT_HANDOFF: io.publish("port_new_comb", _ci32(j))


def _norm_task(ctx, io, a, tn, tid, width):
    """Task ``NT + 1 + tn``: the normed (or collapsed) 16-column tile ``tn`` of every row (thread ``T`` takes
    column ``T mod 16`` of row ``T / 16`` (+ 16 k for ``THREADS / 16 < width``))."""
    sb = a["part"]
    S.wait(ctx, sb, _ci64(flag_off(width) + 8 * OWNER))
    if X_HANDOFF: io.wait("port_x", tn)
    tcol = arith.AndIOp(tid, _ci32(TILE_COLS - 1)).result
    trow = arith.ShRUIOp(tid, _ci32(4)).result
    col = _iadd(_imul(tn, _ci32(TILE_COLS)), tcol)
    w = _ld_norm_w(a["nw"], col) if FUSED_NORM else None
    for b0 in range(0, width, ROWS_PER_PASS):
        r = _iadd(trow, _ci32(b0))
        with d.when(_lt(r, _ci32(width))):
            ob = _iadd_i64(_ci64(own_off(width)), _row_off(r, OREC, 4))
            pre = [_sc_load(sb, _iadd_i64(ob, _ci64(4 * j))) for j in range(HC)]
            post_in, comb_in = _mixes_in(io, a, r)
            _, lay = _collapse(io, a, r, col, post_in, comb_in, pre)
            if FUSED_NORM:
                inv = _sc_load(sb, _iadd_i64(ob, _ci64(4 * HC)))
                if NORM_FMT:
                    y = _mul(_rne(_mul(lay, inv)), w)
                else:
                    y = _mul(_mul(lay, w), inv)
                o = _stored(y)
            else:
                o = lay
            _st_bf16(io, a["out"], _x_off(r, col), o, OUT_HANDOFF)
    if OUT_HANDOFF: io.publish("port_out", tn)


# --- device function --------------------------------------------------------

def stage_hc_stream(ctx, io, *, tid, bid, n_blocks, port_x, port_residual, port_post, port_comb,
                    port_new_residual, port_new_post, port_new_comb, port_out, mix_fn, mix_base, mix_scale,
                    norm_weight=None, mix_part=None, width=WIDTH):
    """Emit the stream mix IR at the current insertion point of a ``@flyc.kernel`` body.

    ``port_*`` are this rank's port base addresses; ``mix_fn`` / ``mix_base`` / ``mix_scale`` (and ``norm_weight``
    with ``FUSED_NORM``) are stage arguments; ``mix_part`` is the stage scratch (``scratch_elems(width)`` u32,
    the skeleton's ``scratch:<sid>.mix_part``) and ``ctx`` has the launch epoch ``seq`` (the layer kernel's
    ``Ctx`` or ``mk_runtime.scratch.StandaloneCtx``). ``tid`` / ``bid`` / ``n_blocks`` are IR values, ``width``
    a Python int.
    """
    if mix_part is None:
        raise ValueError(f"hc_stream needs its stage scratch `{SCRATCH}` ({scratch_elems(width)} u32, declared by "
                         "params.derive's estimate): the skeleton slot (or mk_stage.py) must allocate it")
    a = {"x": d.as_i64(port_x), "res": d.as_i64(port_residual), "post": d.as_i64(port_post),
         "comb": d.as_i64(port_comb), "nres": d.as_i64(port_new_residual), "npost": d.as_i64(port_new_post),
         "ncomb": d.as_i64(port_new_comb), "out": d.as_i64(port_out), "fn": d.as_i64(mix_fn),
         "base": d.as_i64(mix_base), "scale": d.as_i64(mix_scale), "part": d.as_i64(mix_part),
         "nw": d.as_i64(norm_weight) if FUSED_NORM else None}
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    lane = arith.AndIOp(tid_i, _ci32(WAVE - 1)).result
    wave = arith.ShRUIOp(tid_i, _ci32(6)).result
    lds = _lds_base(lds_bytes(width))

    # Every column task reads every stream and both input mixes of its rows.
    if RES_HANDOFF: io.wait_all("port_residual", THREADS)
    if POST_HANDOFF: io.wait_all("port_post", THREADS)
    if COMB_HANDOFF: io.wait_all("port_comb", THREADS)

    # Tasks owned by this block: ceil((TASKS - bid) / n_blocks), clamped at 0, in increasing index.
    rem = arith.MaxSIOp(arith.SubIOp(_ci32(TASKS), bid_i).result, _ci32(0)).result
    cnt = arith.DivUIOp(arith.SubIOp(_iadd(rem, nb_i), _ci32(1)).result, nb_i).result
    loop = scf.ForOp(_c_idx(0), _to_idx(cnt), _c_idx(1))
    with ir.InsertionPoint(loop.body):
        k = arith.IndexCastOp(_i32(), loop.induction_variable).result
        t = _iadd(bid_i, _imul(k, nb_i))
        with d.when(_lt(t, _ci32(NT))):
            if X_HANDOFF: io.wait("port_x", t)
            _column_task(ctx, io, a, t, lane, wave, tid_i, width)
        with d.when(_eq(t, _ci32(OWNER))):
            _owner_task(ctx, io, a, lane, wave, tid_i, width, lds)
        with d.when(_lt(_ci32(OWNER), t)):
            _norm_task(ctx, io, a, arith.SubIOp(t, _ci32(OWNER + 1)).result, tid_i, width)
        scf.YieldOp([])


# --- standalone launcher (mk_stage.py) --------------------------------------

_CACHE = {}


def hc_stream_launcher(width: int, n_blocks: int):
    """``@flyc.jit`` launcher of a kernel that runs only this device function under ``StandaloneIO``.
    Arguments are device addresses (0 for the norm weight without ``FUSED_NORM``): ``(x, residual, post_mix,
    res_mix, new_residual, new_post_mix, new_res_mix, out, fn, base, scale, norm_weight, scratch, ctl)``;
    ``scratch`` (``scratch_elems(width)`` u32) and ``ctl`` (``mk_runtime.scratch.CTL_BYTES``) are zeroed once
    and reused by every launch."""
    key = (int(width), int(n_blocks))
    if key in _CACHE:
        return _CACHE[key]
    w, nb = key

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_hc(a_x: Int64, a_res: Int64, a_post: Int64, a_comb: Int64, a_nres: Int64, a_npost: Int64,
              a_ncomb: Int64, a_out: Int64, a_fn: Int64, a_base: Int64, a_scale: Int64, a_nw: Int64,
              a_part: Int64, a_ctl: Int64):
        tid = fx.thread_idx.x
        sctx = S.StandaloneCtx(a_ctl, n_blocks=nb, tid=tid)
        stage_hc_stream(sctx, StandaloneIO(), tid=tid, bid=fx.block_idx.x, n_blocks=nb,
                        port_x=a_x, port_residual=a_res, port_post=a_post, port_comb=a_comb,
                        port_new_residual=a_nres, port_new_post=a_npost, port_new_comb=a_ncomb, port_out=a_out,
                        mix_fn=a_fn, mix_base=a_base, mix_scale=a_scale,
                        norm_weight=a_nw if FUSED_NORM else None, mix_part=a_part, width=w)
        sctx.end()

    @flyc.jit
    def run_hc(a_x: Int64, a_res: Int64, a_post: Int64, a_comb: Int64, a_nres: Int64, a_npost: Int64,
               a_ncomb: Int64, a_out: Int64, a_fn: Int64, a_base: Int64, a_scale: Int64, a_nw: Int64,
               a_part: Int64, a_ctl: Int64, stream: Stream = Stream(None)):
        mk_hc(a_x, a_res, a_post, a_comb, a_nres, a_npost, a_ncomb, a_out, a_fn, a_base, a_scale, a_nw,
              a_part, a_ctl).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_hc.func.__name__ = f"mk_hc_stream_w{w}_b{nb}"
    _CACHE[key] = run_hc
    return run_hc
