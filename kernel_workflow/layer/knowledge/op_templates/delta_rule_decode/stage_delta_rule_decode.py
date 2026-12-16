"""op template ``delta_rule_decode`` -- one decode token of a gated delta rule (GatedDeltaNet / KDA)
plus its gated RMSNorm, as a fused-stage device function.

Copy this file into ``kernel_src/stage_<id>.py``, rename the device function to ``stage_<id>``, and
fill the parameter block below (``params.py`` renders it from the stage's ``op_spec.json``). Nothing
outside that block is meant to be edited for a new shape.

What it computes, per decode row ``r`` and value head ``h`` (k head ``kh = h // GROUP``), on the
row's recurrent state ``S = state[slot_r, h]`` of shape ``[V_DIM, K_DIM]`` (row ``i`` is a v index,
column ``j`` a k index -- the layout the FLA / aiter decode kernels keep)::

    q, k   = q[r, kh], k[r, kh]                     (bf16 -> fp32)
    q, k   = q * rsqrt(sum(q^2) + L2NORM_EPS), k * rsqrt(...)     (QK_NORM "l2")
    q      = q * SCALE
    x      = a[r, h] + dt_bias[h]                   (per head; per k channel: a[r, h, j] + dt_bias[h, j])
    g      = -exp(A_log[h]) * softplus(x)           (GATE_FN "softplus", softplus linear above
                                                     SOFTPLUS_THRESHOLD)
           | LB * sigmoid(exp(A_log[h]) * x)        (GATE_FN "lower_bound_sigmoid")
    beta   = sigmoid(b[r, h])                       (BETA_FN "sigmoid"; "none": b itself)
    S      = exp(g) * S                             (a scalar, or exp(g_j) on column j)
    u      = beta * (v[r, h] - S k)
    S      = S + u k^T                              -> written back, rounded to STATE_FMT
    o      = S q                                    -> rounded to O_FMT
    out    = o * rsqrt(mean(o^2) + NORM_EPS) * w * act(z[r, h])     (act: silu or sigmoid) -> bf16

A row whose state index is ``<= PAD_INDEX_MAX`` is padding: its state is neither read nor written
(the address is clamped to slot 0 and every store is masked) and its output is 0.

Parallelism (v2, U5): one task is one **(value head h, v split j)** over all ``WIDTH`` rows, ``TASKS
= N_V_HEADS x VSPLIT``. The delta rule is independent per state row ``i`` (a v index: ``u_i``, the
new row ``S_i`` and ``o_i`` only read row ``i``, ``k``, ``q``, the decay and beta), so split ``j``
owns the ``RPS = V_DIM / VSPLIT`` rows ``[j RPS, (j+1) RPS)`` of ``S[slot_r, h]`` of every row ``r``:
each state element has exactly one owner and the state needs no synchronisation. Every split
re-derives q / k / the decay / beta of its head (a few hundred bytes).

Lane layout (v2): the split's rows go over the waves (``RPW`` each), a wave updates ``ROW_BLOCK``
rows at a time, and **a state row belongs to ``LPR = 64 / ROW_BLOCK`` adjacent lanes**: lane ``L``
holds row ``L // LPR`` of the block and the ``CPL = K_DIM / LPR`` contiguous columns
``[(L % LPR) CPL, (L % LPR + 1) CPL)`` (loaded / stored ``STATE_VEC`` elements at a time when the
columns are contiguous in memory). A row dot (``S k``, ``S q``) is a per-lane partial over its
``CPL`` columns plus a ``log2(LPR)``-step ``ds_bpermute`` XOR butterfly inside the lane group (v1
striped a row over all 64 lanes: 6 steps for each of the ``2 x ROW_BLOCK`` dots); ``k . q`` and the
l2 sums are reduced the same way. ``o = S' q + u (k . q)`` reuses the decayed row, so one reduction
pass per row suffices. Only the fp32 summation order of those dots differs from v1.

Loads first: the loads of up to ``ROW_AHEAD`` decode rows (slot, state rows, q / k / gate / b / v)
are issued before any of their arithmetic (a scheduling barrier keeps them there), so the rows'
memory latencies overlap. Rows must have distinct state slots (the backends run rows in parallel too).

The gated norm needs ``sum(o^2)`` over all ``V_DIM`` rows, i.e. over the ``VSPLIT`` blocks of a head.
With ``VSPLIT > 1`` it merges once, through the workspace ``ws`` (``ws_bytes(width)``, zero before the
first call, left zero by every call): each wave stores its rows' ``o`` (already rounded to O_FMT, as
fp32) and its partial ``sum(o^2)`` with coherent (``sc1``) stores, the block drains them and adds 1 to
the head's arrival counter (agent scope); the **last** of the head's ``VSPLIT`` tasks to arrive sums
the ``VSPLIT x waves`` partials in a fixed order (split-major, so the result does not depend on the
arrival order), writes all ``width x V_DIM`` outputs of the head, resets the counter and publishes the
head's output tiles -- exactly once. Nobody waits for another block, so any ``n_blocks >= 1`` makes
progress (a grid-stride loop over the tasks). With ``VSPLIT == 1`` the sum crosses the waves through
``4 x waves x width`` bytes of LDS and one CTA barrier per row, and ``ws`` is unused.

The rows are a Python loop, unrolled at build time with the ``width`` argument (``WIDTH`` is only
its default).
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
N_K_HEADS = 2                   # q / k heads on this rank
N_V_HEADS = 4                   # v heads on this rank (one state per head)
K_DIM = 128                     # q / k head dim (state columns), a multiple of 64
V_DIM = 128                     # v head dim (state rows)
GATE_PER_CHANNEL = False        # decay per k channel (True) or one per head (False)
A_COLS = 1                      # gate input columns per head (1 or K_DIM)
GATE_FN = "softplus"            # "softplus" | "lower_bound_sigmoid"
SOFTPLUS_THRESHOLD = 20.0       # softplus(x) = x above this
GATE_LOWER_BOUND = 0.0          # LB of the lower-bounded gate (negative)
BETA_FN = "sigmoid"             # "sigmoid": beta = sigmoid(b); "none": beta = b
QK_NORM = "l2"                  # "l2" | "none"
L2NORM_EPS = 1e-06              # epsilon inside the l2 norm's rsqrt
SCALE = 0.08838834764831845     # q multiplier after the norm
STATE_FMT = "fp32"              # recurrent state element format
STATE_SLOT_STRIDE = 65536       # state elements between consecutive slots
STATE_HEAD_STRIDE = 16384       # state elements between value heads of one slot
STATE_ROW_STRIDE = 128          # state elements between v rows of one head
STATE_COL_STRIDE = 1            # state elements between k columns of one row
PAD_INDEX_MAX = 0               # a row whose state index is <= this is padding
O_FMT = "bf16"                  # round the recurrent output to this before the norm
NORM_EPS = 1e-06                # gated RMSNorm epsilon
NORM_ACT = "silu"               # output gate activation
NORM_WEIGHT_FMT = "bf16"        # element format of the norm weight
DT_BIAS_FMT = "bf16"            # element format of dt_bias
OUT_RANK = 2                    # 3: [rows, heads, V_DIM]; 2: [rows, heads * V_DIM]
Q_UNIT = 1                      # hand-off units: 1 = one head per tile, else columns per tile
K_UNIT = 1
V_UNIT = 1
A_UNIT = 4
B_UNIT = 4
Z_UNIT = 1
OUT_UNIT = 16
Q_PORT = "q"                    # port names (fill renames the port_* placeholders below)
K_PORT = "k"
V_PORT = "v"
A_PORT = "a"
B_PORT = "b"
Z_PORT = "z"
OUT_PORT = "out"
VSPLIT = 4                      # blocks per value head (the state rows split by v index)
ROW_BLOCK = 8                   # v rows a wave updates per unrolled step
STATE_VEC = 4                   # state elements per load / store (1: scalar)
THREADS = 256                   # threads per block, from the skeleton
# --- end of parameters -------------------------------------------------------

WAVE = 64
NWAVES = THREADS // WAVE
GROUP = N_V_HEADS // N_K_HEADS
LPR = WAVE // ROW_BLOCK         # lanes per state row
CPL = K_DIM // LPR              # contiguous k columns per lane
RPS = V_DIM // VSPLIT           # v rows per split (task)
RPW = RPS // NWAVES             # v rows per wave
NBLK = RPW // ROW_BLOCK         # row blocks per wave
# decode rows whose loads are issued together (NBLK 1: CPL state values live per lane and row)
ROW_AHEAD = max(1, 32 // CPL) if NBLK == 1 else 1
S_ES = 4 if STATE_FMT == "fp32" else 2
TASKS = N_V_HEADS * VSPLIT      # one task per (value head, v split), over all rows
PARTS = VSPLIT * NWAVES         # partial sums of squares per (row, head)
# q / k / per-channel gate hand-off elements per load (8 bytes when the lane's run allows it)
QK_VEC = 4 if CPL % 4 == 0 else (2 if CPL % 2 == 0 else 1)


def ws_words(width):
    """Workspace word offsets (4-byte words) for ``width`` rows: ``o`` [width, N_V_HEADS, V_DIM] fp32,
    the partial sums of squares [width, N_V_HEADS, PARTS] fp32, one arrival counter per value head (i32),
    and the total. ``VSPLIT == 1`` uses none of it."""
    o_off = 0
    part_off = o_off + int(width) * N_V_HEADS * V_DIM
    cnt_off = part_off + int(width) * N_V_HEADS * PARTS
    return {"o": o_off, "part": part_off, "cnt": cnt_off, "end": cnt_off + N_V_HEADS}


def lds_bytes(width):
    """The stage's LDS: the norm's per-wave partial sums (and the arrival flag), 16-byte aligned, plus
    with a per-channel gate each wave's ROW_AHEAD x K_DIM shared decays."""
    norm = (max(16, 4 * NWAVES * int(width)) + 15) // 16 * 16
    return norm + (NWAVES * ROW_AHEAD * K_DIM * 4 if GATE_PER_CHANNEL else 0)


def ws_bytes(width):
    """Bytes of the workspace ``ws`` (zeroed once by the host; every call leaves it zeroed)."""
    if VSPLIT == 1:
        return 16
    return (4 * ws_words(width)["end"] + 15) // 16 * 16


# --- IR type / const helpers ------------------------------------------------

def _i16(): return ir.IntegerType.get_signless(16)
def _i32(): return ir.IntegerType.get_signless(32)
def _i64(): return ir.IntegerType.get_signless(64)
def _f32(): return ir.F32Type.get()
def _bf16(): return ir.BF16Type.get()
def _idxt(): return ir.IndexType.get()


def _cf32(x): return arith.ConstantOp(_f32(), ir.FloatAttr.get(_f32(), float(x))).result
def _ci32(x): return arith.ConstantOp(_i32(), ir.IntegerAttr.get(_i32(), int(x))).result
def _c_idx(x): return arith.ConstantOp(_idxt(), ir.IntegerAttr.get(_idxt(), int(x))).result


def _to_idx(x_i32):
    return arith.IndexCastOp(_idxt(), arith.ExtSIOp(_i64(), x_i32).result).result


def _i64_of(x_i32):
    return arith.ExtSIOp(_i64(), x_i32).result


def _add(x, y): return arith.AddIOp(x, y).result
def _mul(x, y): return arith.MulIOp(x, y).result
def _fadd(x, y): return arith.AddFOp(x, y).result
def _fsub(x, y): return arith.SubFOp(x, y).result
def _fmul(x, y): return arith.MulFOp(x, y).result
def _fdiv(x, y): return arith.DivFOp(x, y).result
def _exp(x): return math.ExpOp(x).result


def _cdiv(x_i32, y_i32):
    return arith.DivUIOp(arith.SubIOp(_add(x_i32, y_i32), _ci32(1)).result, y_i32).result


def _sigmoid(x):
    return _fdiv(_cf32(1.0), _fadd(_cf32(1.0), _exp(arith.NegFOp(x).result)))


def _round(x_f32, fmt):
    """One round-trip of ``x_f32`` through ``fmt`` (RNE); ``fmt`` empty or fp32 leaves it alone."""
    if fmt == "bf16":
        return arith.ExtFOp(_f32(), arith.TruncFOp(_bf16(), x_f32).result).result
    return x_f32


def _bf16_to_f32(bits_i16):
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits_i16).result).result


# --- loads / stores -----------------------------------------------------------

def _ld_port(io, base, elem_i32):
    """bf16 hand-off element ``elem`` of a port as f32 (sc1 through ``io.load``)."""
    bits = io.load(base, _i64_of(_mul(elem_i32, _ci32(2))), 2)
    return _bf16_to_f32(d._raw(bits))


def _ld_port_run(io, base, elem_i32, n):
    """``n`` consecutive bf16 hand-off elements from ``elem`` (``elem`` a multiple of QK_VEC) as f32,
    ``QK_VEC`` per load."""
    out = []
    for c0 in range(0, n, QK_VEC):
        off = _i64_of(_mul(_add(elem_i32, _ci32(c0)), _ci32(2)))
        if QK_VEC == 1:
            out.append(_bf16_to_f32(d._raw(io.load(base, off, 2))))
            continue
        word = d._raw(io.load(base, off, 2 * QK_VEC))
        wt = word.type
        for j in range(QK_VEC):
            sh = arith.ShRUIOp(word, arith.ConstantOp(wt, ir.IntegerAttr.get(wt, 16 * j)).result).result
            out.append(_bf16_to_f32(arith.TruncIOp(_i16(), sh).result))
    return out


def _ld_plain(base, byte_off_i64, fmt):
    """A stage-argument element (weights, the state) as f32: a plain load, not hand-off data."""
    if fmt == "fp32":
        return llvm.LoadOp(_f32(), d._ptr(d.addr(base, byte_off_i64)), alignment=4).result
    bits = llvm.LoadOp(_i16(), d._ptr(d.addr(base, byte_off_i64)), alignment=2).result
    return _bf16_to_f32(bits)


def _state_offs(row_off_i64, g_i32):
    """Byte offsets of this lane's CPL columns of a state row (``row_off``: the row's byte offset), one per
    STATE_VEC-element access."""
    out = []
    for c0 in range(0, CPL, STATE_VEC):
        col = _add(_mul(g_i32, _ci32(CPL)), _ci32(c0))
        out.append(arith.AddIOp(row_off_i64, _i64_of(_mul(col, _ci32(STATE_COL_STRIDE * S_ES)))).result)
    return out


def _ld_state(sbase, offs):
    """This lane's CPL state values of a row, as f32."""
    vals = []
    for off in offs:
        p = d._ptr(d.addr(sbase, off))
        if STATE_VEC == 1:
            vals.append(_ld_plain(sbase, off, STATE_FMT))
            continue
        et = _f32() if STATE_FMT == "fp32" else _i16()
        vec = llvm.LoadOp(ir.VectorType.get([STATE_VEC], et), p, alignment=STATE_VEC * S_ES).result
        for j in range(STATE_VEC):
            x = llvm.ExtractElementOp(vec, _ci32(j)).result
            vals.append(x if STATE_FMT == "fp32" else _bf16_to_f32(x))
    return vals


def _st_state(sbase, offs, vals):
    """Store this lane's CPL state values of a row, rounded to STATE_FMT (RNE, as the backend's
    ``.to(dtype)``)."""
    for a, off in enumerate(offs):
        p = d._ptr(d.addr(sbase, off))
        chunk = vals[a * STATE_VEC:(a + 1) * STATE_VEC]
        if STATE_FMT == "fp32":
            elems = chunk
            et = _f32()
        else:
            elems = [llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), x).result).result for x in chunk]
            et = _i16()
        if STATE_VEC == 1:
            llvm.StoreOp(elems[0], p, alignment=S_ES)
            continue
        vt = ir.VectorType.get([STATE_VEC], et)
        vec = llvm.UndefOp(vt).result
        for j, x in enumerate(elems):
            vec = llvm.InsertElementOp(vec, x, _ci32(j)).result
        llvm.StoreOp(vec, p, alignment=STATE_VEC * S_ES)


def _elem_bytes(fmt):
    return 4 if fmt == "fp32" else 2


# --- LDS (static, this stage's own allocation) --------------------------------

def _lds_base(nbytes):
    """i32 LDS byte address of a fresh ``nbytes`` static allocation (16-byte aligned)."""
    st = fx.SharedAllocator().allocate(int(nbytes), alignment=16)
    return llvm.PtrToIntOp(_i32(), fx.to_llvm_ptr(st._ptr)).result


def _lds_ptr(base_i32, off_i32):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=3), _add(base_i32, off_i32)).result


# --- cross-lane sums: ds_bpermute XOR butterfly ---------------------------------

def _xor_sums(vals, lane_i32, offs):
    """Each of ``vals`` summed over the lanes that differ from this one in the bits of ``offs`` (XOR
    butterfly, all values interleaved step by step so their bpermute latencies overlap)."""
    vals = list(vals)
    for off in offs:
        idx = arith.ShLIOp(arith.XOrIOp(lane_i32, _ci32(off)).result, _ci32(2)).result
        got = [rocdl.ds_bpermute(_i32(), idx, llvm.BitcastOp(_i32(), x).result) for x in vals]
        vals = [_fadd(x, llvm.BitcastOp(_f32(), d._raw(y)).result) for x, y in zip(vals, got)]
    return vals


IN_ROW = [1 << b for b in range(LPR.bit_length() - 1)]                 # lanes of one state row
ACROSS_ROWS = [LPR << b for b in range((WAVE // LPR).bit_length() - 1)]  # the rows of a block


# --- hand-off tiles of one head -------------------------------------------------

def _head_tiles(unit, per_head, head_i32):
    """(first tile, count) of the tiles holding a head's ``per_head`` columns of a port."""
    tc = per_head if unit == 1 else unit
    if per_head % tc == 0:
        n = per_head // tc
        return (_mul(head_i32, _ci32(n)) if n > 1 else head_i32), n
    return arith.DivUIOp(head_i32, _ci32(tc // per_head)).result, 1


def _tile_list(unit, per_head, head_i32):
    first, n = _head_tiles(unit, per_head, head_i32)
    return [first] + [_add(first, _ci32(c)) for c in range(1, n)]


# --- the gate ---------------------------------------------------------------------

def _decay(x_f32, a_exp):
    """``exp(g)`` of the pre-activation ``x = a + dt_bias``, ``a_exp = exp(A_log)``."""
    if GATE_FN == "softplus":
        sp = math.LogOp(_fadd(_cf32(1.0), _exp(x_f32))).result
        lin = arith.CmpFOp(arith.CmpFPredicate.OGT, x_f32, _cf32(SOFTPLUS_THRESHOLD)).result
        sp = arith.SelectOp(lin, x_f32, sp).result
        gv = arith.NegFOp(_fmul(a_exp, sp)).result
    else:
        gv = _fmul(_cf32(GATE_LOWER_BOUND), _sigmoid(_fmul(a_exp, x_f32)))
    return _exp(gv)


# --- the stage device function ----------------------------------------------

def stage_delta_rule_decode(ctx, io, *, tid, bid, n_blocks, port_q, port_k, port_v, port_a, port_b,
                            port_z, port_out, state, state_indices, a_log, dt_bias, norm_weight, ws,
                            width=WIDTH):
    """Emit the delta-rule decode IR at the current insertion point of a ``@flyc.kernel`` body.

    The ``port_*`` arguments are this rank's hand-off port base addresses; ``state`` (the recurrent
    state buffer), ``state_indices`` (int32, one slot per row), ``a_log`` (fp32), ``dt_bias``,
    ``norm_weight`` and ``ws`` (the workspace, ``ws_bytes(width)`` bytes, zero before the first call)
    are stage arguments. ``tid`` / ``bid`` / ``n_blocks`` are IR values, ``width`` a Python int.
    """
    ptr = {"q": d.as_i64(port_q), "k": d.as_i64(port_k), "v": d.as_i64(port_v), "a": d.as_i64(port_a),
           "b": d.as_i64(port_b), "z": d.as_i64(port_z), "o": d.as_i64(port_out),
           "st": d.as_i64(state), "idx": d.as_i64(state_indices), "alog": d.as_i64(a_log),
           "dtb": d.as_i64(dt_bias), "nw": d.as_i64(norm_weight), "ws": d.as_i64(ws)}
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    lane = arith.AndIOp(tid_i, _ci32(WAVE - 1)).result
    wave = arith.ShRUIOp(tid_i, _ci32(6)).result
    lu = arith.DivUIOp(lane, _ci32(LPR)).result if LPR < WAVE else _ci32(0)   # row of the block
    lg = arith.AndIOp(lane, _ci32(LPR - 1)).result                         # column group of the row
    norm_lds = (max(16, 4 * NWAVES * int(width)) + 15) // 16 * 16
    lds = _lds_base(lds_bytes(width))
    wsw = ws_words(width)

    # Tasks owned by this block: ceil((TASKS - bid) / n_blocks), clamped at 0.
    rem = arith.MaxSIOp(arith.SubIOp(_ci32(TASKS), bid_i).result, _ci32(0)).result
    cnt = _cdiv(rem, nb_i)
    lane_t = {"lane": lane, "u": lu, "g": lg, "col0": _mul(lg, _ci32(CPL))}
    if GATE_PER_CHANNEL:
        # per-channel decays: lane L computes columns L, L+64, ... once and the wave shares them through
        # its own K_DIM x ROW_AHEAD floats of LDS (v1 cost: KPL decays per lane; the v2 lane layout would
        # otherwise recompute each column in all ROW_BLOCK row groups)
        lane_t["dec_lds"] = _add(_add(lds, _ci32(norm_lds)), _mul(wave, _ci32(ROW_AHEAD * K_DIM * 4)))

    task_loop = scf.ForOp(zero_idx, _to_idx(cnt), one_idx)
    with ir.InsertionPoint(task_loop.body):
        it = arith.IndexCastOp(_i32(), task_loop.induction_variable).result
        task = _add(bid_i, _mul(it, nb_i))
        if VSPLIT > 1:
            vh = arith.DivUIOp(task, _ci32(VSPLIT)).result         # value head
            sp = arith.SubIOp(task, _mul(vh, _ci32(VSPLIT))).result  # v split of the head
            row0 = _add(_mul(sp, _ci32(RPS)), _mul(wave, _ci32(RPW)))   # this wave's first state row
            part = _add(_mul(sp, _ci32(NWAVES)), wave)               # this wave's partial-sum slot
        else:
            vh, part = task, None
            row0 = _mul(wave, _ci32(RPW))
        kh = arith.DivUIOp(vh, _ci32(GROUP)).result if GROUP > 1 else vh

        # The tiles holding k head kh of q / k and value head vh of v / a / b / z.
        for t in _tile_list(Q_UNIT, K_DIM, kh):
            io.wait("port_q", t)
        for t in _tile_list(K_UNIT, K_DIM, kh):
            io.wait("port_k", t)
        for t in _tile_list(V_UNIT, V_DIM, vh):
            io.wait("port_v", t)
        for t in _tile_list(A_UNIT, A_COLS, vh):
            io.wait("port_a", t)
        for t in _tile_list(B_UNIT, 1, vh):
            io.wait("port_b", t)
        for t in _tile_list(Z_UNIT, V_DIM, vh):
            io.wait("port_z", t)

        a_exp = _exp(_ld_plain(ptr["alog"], _i64_of(_mul(vh, _ci32(4))), "fp32"))
        dtb_es = _elem_bytes(DT_BIAS_FMT)
        if GATE_PER_CHANNEL:
            # dt_bias of columns lane + 64 s (the columns this lane computes decays for)
            dtb = [_ld_plain(ptr["dtb"], _i64_of(_mul(_add(_mul(vh, _ci32(K_DIM)), _add(lane, _ci32(s * WAVE))),
                                                      _ci32(dtb_es))), DT_BIAS_FMT) for s in range(K_DIM // WAVE)]
        else:
            dtb = [_ld_plain(ptr["dtb"], _i64_of(_mul(vh, _ci32(dtb_es))), DT_BIAS_FMT)]
        cols = _finish_prefetch(io, ptr, vh=vh, tid=tid_i, width=int(width)) if VSPLIT > 1 else None
        # Rows in groups of ROW_AHEAD: every load of a group (slot, state rows, q / k / gate / b / v) is
        # issued before any of its arithmetic, so their latencies overlap (rows have distinct slots).
        for g0 in range(0, int(width), ROW_AHEAD):
            rows = range(g0, min(int(width), g0 + ROW_AHEAD))
            recs = [_row_load(io, ptr, r=r, vh=vh, kh=kh, row0=row0, lt=lane_t) for r in rows]
            rocdl.sched_barrier(0)          # keep the group's loads ahead of its arithmetic
            if GATE_PER_CHANNEL:
                if g0:
                    gpu.barrier()           # the previous group has read its decays
                for ri, rec in enumerate(recs):
                    _share_decays(rec, ri, lt=lane_t, a_exp=a_exp, dtb=dtb)
                gpu.barrier()
            for ri, rec in enumerate(recs):
                _row_scalars(rec, ri, lt=lane_t, a_exp=a_exp, dtb=dtb)
            _rows(io, ptr, recs, rows, vh=vh, lt=lane_t, wave=wave, row0=row0, part=part, wsw=wsw,
                  lds=lds, zero_idx=zero_idx, one_idx=one_idx)
        last = (_finish(io, ptr, vh=vh, tid=tid_i, lds=lds, wsw=wsw, width=int(width), cols=cols)
                if VSPLIT > 1 else None)
        gpu.barrier()                       # the next task reuses the LDS slots of these rows

        for t in _tile_list(OUT_UNIT, V_DIM, vh):
            io.publish("port_out", t, enabled=last)
        scf.YieldOp([])


def _ws_addr(ptr, word_i32):
    return d.addr(ptr["ws"], _i64_of(_mul(word_i32, _ci32(4))))


def _ws_put(ptr, word_i32, v_f32):
    d.store_coherent(_ws_addr(ptr, word_i32), llvm.BitcastOp(_i32(), v_f32).result, d.AGENT)


def _ws_get(ptr, word_i32):
    return llvm.BitcastOp(_f32(), d._raw(d.load_coherent(_ws_addr(ptr, word_i32), 4, d.AGENT))).result


def _finish_prefetch(io, ptr, *, vh, tid, width):
    """``VSPLIT > 1``, at the start of a task: the output elements this thread would write if its block
    finishes the head (``i = tid + c THREADS``), their norm weight and, per row, ``z`` -- loaded by every
    split so that the finisher's tail only reads ws."""
    cols = []
    for c in range(-(-V_DIM // THREADS)):
        i_row = _add(tid, _ci32(c * THREADS))
        ok = d._cmp(arith.CmpIPredicate.ult, i_row, _ci32(V_DIM)) if (c + 1) * THREADS > V_DIM else None
        i_ld = arith.SelectOp(ok, i_row, _ci32(0)).result if ok is not None else i_row
        wv = _ld_plain(ptr["nw"], _i64_of(_mul(i_ld, _ci32(_elem_bytes(NORM_WEIGHT_FMT)))), NORM_WEIGHT_FMT)
        zs = [_ld_port(io, ptr["z"], _add(_mul(_add(_ci32(r * N_V_HEADS), vh), _ci32(V_DIM)), i_ld))
              for r in range(width)]
        cols.append({"i": i_row, "i_ld": i_ld, "ok": ok, "w": wv, "z": zs})
    return cols


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _finish(io, ptr, *, vh, tid, lds, wsw, width, cols):
    """``VSPLIT > 1``: count this split in; the last of the head's splits merges the partial sums of
    squares (fixed split-major order), writes the head's gated-norm outputs of every row and resets the
    counter. Returns the i1 "this block is the last" (CTA-uniform) that enables the publish."""
    for col in cols:
        col["act"] = [_fmul(zv, _sigmoid(zv)) if NORM_ACT == "silu" else _sigmoid(zv) for zv in col["z"]]
    d.drain()                                   # this block's ws stores are acknowledged ...
    gpu.barrier()                               # ... by every thread, before the arrival
    lead = d._cmp(arith.CmpIPredicate.eq, tid, _ci32(0))
    cnt_addr = _ws_addr(ptr, _add(_ci32(wsw["cnt"]), vh))
    flag = _lds_ptr(lds, _ci32(0))
    with d.when(lead):
        old = llvm.AtomicRMWOp(llvm.AtomicBinOp.add, d._ptr(cnt_addr), _ci32(1), llvm.AtomicOrdering.monotonic,
                               syncscope=d.AGENT, alignment=4).result
        is_last = d._cmp(arith.CmpIPredicate.eq, old, _ci32(VSPLIT - 1))
        llvm.StoreOp(arith.ExtUIOp(_i32(), is_last).result, flag, alignment=4)
    gpu.barrier()
    last = d._cmp(arith.CmpIPredicate.eq, llvm.LoadOp(_i32(), flag, alignment=4).result, _ci32(1))
    with d.when(last):
        with d.when(lead):
            d.store_coherent(cnt_addr, _ci32(0), d.AGENT)       # zero again for the next call
        # every ws read of every row first (one round trip), then the arithmetic and the stores
        parts, ovals = [], []
        for r in range(width):
            hr = _add(_ci32(r * N_V_HEADS), vh)                    # (row, head) index
            pbase = _add(_ci32(wsw["part"]), _mul(hr, _ci32(PARTS)))
            parts.append([_ws_get(ptr, _add(pbase, _ci32(p_))) for p_ in range(PARTS)])
            obase = _add(_ci32(wsw["o"]), _mul(hr, _ci32(V_DIM)))
            ovals.append([_ws_get(ptr, _add(obase, col["i_ld"])) for col in cols])
        for r in range(width):
            tot = _sum([_cf32(0.0)] + parts[r])
            rstd = math.RsqrtOp(_fadd(_fdiv(tot, _cf32(float(V_DIM))), _cf32(NORM_EPS))).result
            vrow = _mul(_add(_ci32(r * N_V_HEADS), vh), _ci32(V_DIM))
            for col, o_val in zip(cols, ovals[r]):
                y = _fmul(_fmul(_fmul(o_val, rstd), col["w"]), col["act"][r])
                bits = llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), y).result).result
                with (d.when(col["ok"]) if col["ok"] is not None else _nullctx()):
                    io.store(ptr["o"], _i64_of(_mul(_add(vrow, col["i"]), _ci32(2))), bits)
    return last


def _norm_out(io, ptr, *, i_row, vrow, o_val, rstd):
    """Output element ``i_row`` of a (row, head): ``o * rstd * w * act(z)`` as bf16."""
    wv = _ld_plain(ptr["nw"], _i64_of(_mul(i_row, _ci32(_elem_bytes(NORM_WEIGHT_FMT)))), NORM_WEIGHT_FMT)
    zv = _ld_port(io, ptr["z"], _add(vrow, i_row))
    act = _fmul(zv, _sigmoid(zv)) if NORM_ACT == "silu" else _sigmoid(zv)
    y = _fmul(_fmul(_fmul(o_val, rstd), wv), act)
    bf = arith.TruncFOp(_bf16(), y).result
    io.store(ptr["o"], _i64_of(_mul(_add(vrow, i_row), _ci32(2))), llvm.BitcastOp(_i16(), bf).result)


def _block_loads(io, ptr, rec, i0, lt):
    """This lane's row of the ROW_BLOCK state rows starting at state row ``i0`` (row ``i0 + u``, its CPL
    columns as loaded: not yet decayed), their byte offsets, and the row's v element."""
    i_row = _add(i0, lt["u"])
    roff = arith.MulIOp(_i64_of(i_row), d.c_i64(STATE_ROW_STRIDE * S_ES)).result
    offs = _state_offs(roff, lt["g"])
    return _ld_state(rec["sbase"], offs), offs, _ld_port(io, ptr["v"], _add(rec["vrow"], i_row))


def _row_load(io, ptr, *, r, vh, kh, row0, lt):
    """Phase 1 of one (decode row, value head): every load the row needs (with NBLK 1 this lane's state
    row and v element too); no arithmetic beyond addresses."""
    rec = {}
    sidx = llvm.LoadOp(_i32(), d._ptr(d.addr(ptr["idx"], d.c_i64(r * 4))), alignment=4).result
    rec["valid"] = valid = d._cmp(arith.CmpIPredicate.sgt, sidx, _ci32(PAD_INDEX_MAX))
    # Padding rows read slot 0 (in bounds) and store nothing.
    slot = arith.SelectOp(valid, sidx, _ci32(0)).result
    rec["sbase"] = d.addr(ptr["st"], arith.AddIOp(
        arith.MulIOp(_i64_of(slot), d.c_i64(STATE_SLOT_STRIDE * S_ES)).result,
        arith.MulIOp(_i64_of(vh), d.c_i64(STATE_HEAD_STRIDE * S_ES)).result).result)

    qk0 = _add(_mul(_add(_ci32(r * N_K_HEADS), kh), _ci32(K_DIM)), lt["col0"])
    hv_row = _add(_ci32(r * N_V_HEADS), vh)                         # (row, head) index of [w, Hv]
    rec["vrow"] = _mul(hv_row, _ci32(V_DIM))                        # first element of (row, head)
    if NBLK == 1:
        rec["block"] = _block_loads(io, ptr, rec, row0, lt)
    rec["q"] = _ld_port_run(io, ptr["q"], qk0, CPL)
    rec["k"] = _ld_port_run(io, ptr["k"], qk0, CPL)
    if GATE_PER_CHANNEL:
        arow = _mul(hv_row, _ci32(K_DIM))
        rec["a"] = [_ld_port(io, ptr["a"], _add(arow, _add(lt["lane"], _ci32(s * WAVE))))
                    for s in range(K_DIM // WAVE)]
    else:
        rec["a"] = [_ld_port(io, ptr["a"], hv_row)]
    rec["b"] = _ld_port(io, ptr["b"], hv_row)
    return rec


def _share_decays(rec, ri, *, lt, a_exp, dtb):
    """Per-channel gate: this lane's decays of columns lane + 64 s into the wave's LDS slot ``ri``."""
    base = _add(lt["dec_lds"], _ci32(ri * K_DIM * 4))
    for s, x in enumerate(rec["a"]):
        col = _add(lt["lane"], _ci32(s * WAVE))
        llvm.StoreOp(_decay(_fadd(x, dtb[s]), a_exp), _lds_ptr(base, _mul(col, _ci32(4))), alignment=4)


def _row_scalars(rec, ri, *, lt, a_exp, dtb):
    """The decay (per lane column) and beta of a row, from its loaded gate and write strength (per
    channel: this lane's CPL columns, read from the wave's LDS slot ``ri``)."""
    if GATE_PER_CHANNEL:
        base = _add(lt["dec_lds"], _ci32(ri * K_DIM * 4))
        n = 4 if CPL % 4 == 0 else (2 if CPL % 2 == 0 else 1)
        dec = []
        for c0 in range(0, CPL, n):
            p = _lds_ptr(base, _mul(_add(lt["col0"], _ci32(c0)), _ci32(4)))
            if n == 1:
                dec.append(llvm.LoadOp(_f32(), p, alignment=4).result)
                continue
            vec = llvm.LoadOp(ir.VectorType.get([n], _f32()), p, alignment=4 * n).result
            dec += [llvm.ExtractElementOp(vec, _ci32(j)).result for j in range(n)]
        rec["dec"] = dec
    else:
        rec["dec"] = [_decay(_fadd(rec["a"][0], dtb[0]), a_exp)] * CPL
    rec["bet"] = _sigmoid(rec["b"]) if BETA_FN == "sigmoid" else rec["b"]


def _block_partials(rec, block, qv, kv_):
    """This lane's decayed state row piece and its partial row dots ``S'k``, ``S'q``."""
    raw = block[0]
    hrow = [_fmul(x, rec["dec"][c]) for c, x in enumerate(raw)]
    pk = _sum([_fmul(x, y) for x, y in zip(hrow, kv_)])
    pq = _sum([_fmul(x, y) for x, y in zip(hrow, qv)])
    return hrow, pk, pq


def _block_apply(rec, block, hrow, sk, sq, kq, kv_, *, blk, lt, o_hold, sumsq):
    """Update and store of this lane's row piece from the reduced row dots; lane group column ``blk``
    keeps the row's o. Returns the new (o_hold, sumsq)."""
    offs, vi = block[1], block[2]
    valid = rec["valid"]
    upd = _fmul(rec["bet"], _fsub(vi, sk))
    ov = _fadd(sq, _fmul(upd, kq))                                 # S'q + u (k . q) == (S' + u k^T) q
    new = [_fadd(x, _fmul(upd, y)) for x, y in zip(hrow, kv_)]
    ov = arith.SelectOp(valid, _round(ov, O_FMT), _cf32(0.0)).result
    # every lane of the row group has ov; group column 0 counts it once into the wave's sum of squares
    first = d._cmp(arith.CmpIPredicate.eq, lt["g"], _ci32(0))
    sumsq = _fadd(sumsq, arith.SelectOp(first, _fmul(ov, ov), _cf32(0.0)).result)
    mine = d._cmp(arith.CmpIPredicate.eq, lt["g"], blk)
    o_hold = arith.SelectOp(mine, ov, o_hold).result
    with d.when(valid):
        _st_state(rec["sbase"], offs, new)
    return o_hold, sumsq


def _rows(io, ptr, recs, rows, *, vh, lt, wave, row0, part, wsw, lds, zero_idx, one_idx):
    """Phase 2 of a group of decode rows (value head ``vh``): the state update of this task's rows by
    the waves -- each butterfly carrying the values of every row of the group -- then per row (VSPLIT 1)
    the gated norm, or (VSPLIT > 1) this wave's o values and partial sum of squares into ws. Lane
    (u, g) ends up holding the o of row ``row0 + g ROW_BLOCK + u`` for ``g < NBLK``."""
    lane = lt["lane"]
    qs, ks = [rec["q"] for rec in recs], [rec["k"] for rec in recs]
    if QK_NORM == "l2":
        ssq = _xor_sums([_sum([_fmul(x, x) for x in v]) for qv, kv_ in zip(qs, ks) for v in (qv, kv_)],
                        lane, IN_ROW)
        for i in range(len(recs)):
            rq = math.RsqrtOp(_fadd(ssq[2 * i], _cf32(L2NORM_EPS))).result
            rk = math.RsqrtOp(_fadd(ssq[2 * i + 1], _cf32(L2NORM_EPS))).result
            qs[i] = [_fmul(x, rq) for x in qs[i]]
            ks[i] = [_fmul(x, rk) for x in ks[i]]
    qs = [[_fmul(x, _cf32(SCALE)) for x in qv] for qv in qs]
    kq_parts = [_sum([_fmul(x, y) for x, y in zip(kv_, qv)]) for qv, kv_ in zip(qs, ks)]

    res = []
    if NBLK == 1:
        # One block per wave: the k . q sums ride in the row dots' butterfly.
        parts = [_block_partials(rec, rec["block"], qv, kv_) for rec, qv, kv_ in zip(recs, qs, ks)]
        red = _xor_sums([x for (_, pk, pq), kqp in zip(parts, kq_parts) for x in (pk, pq, kqp)], lane, IN_ROW)
        for i, rec in enumerate(recs):
            res.append(_block_apply(rec, rec["block"], parts[i][0], red[3 * i], red[3 * i + 1], red[3 * i + 2],
                                    ks[i], blk=_ci32(0), lt=lt, o_hold=_cf32(0.0), sumsq=_cf32(0.0)))
    else:
        kqs = _xor_sums(kq_parts, lane, IN_ROW)
        for i, rec in enumerate(recs):
            blk_loop = scf.ForOp(zero_idx, _c_idx(NBLK), one_idx, iter_args=[_cf32(0.0), _cf32(0.0)])
            with ir.InsertionPoint(blk_loop.body):
                o_hold, sumsq = blk_loop.inner_iter_args
                blk = arith.IndexCastOp(_i32(), blk_loop.induction_variable).result
                block = _block_loads(io, ptr, rec, _add(row0, _mul(blk, _ci32(ROW_BLOCK))), lt)
                hrow, pk, pq = _block_partials(rec, block, qs[i], ks[i])
                sk, sq = _xor_sums([pk, pq], lane, IN_ROW)
                o_hold, sumsq = _block_apply(rec, block, hrow, sk, sq, kqs[i], ks[i], blk=blk, lt=lt,
                                             o_hold=o_hold, sumsq=sumsq)
                scf.YieldOp([o_hold, sumsq])
            res.append(tuple(blk_loop.results))
    sums = [s for _, s in res]
    if ACROSS_ROWS:
        sums = _xor_sums(sums, lane, ACROSS_ROWS)                  # the wave's rows (lane 0 has them)
    for r, rec, (o_hold, _), sumsq in zip(rows, recs, res, sums):
        _row_tail(io, ptr, rec, r=r, vh=vh, lt=lt, wave=wave, row0=row0, part=part, wsw=wsw, lds=lds,
                  o_hold=o_hold, sumsq=sumsq)


def _row_tail(io, ptr, rec, *, r, vh, lt, wave, row0, part, wsw, lds, o_hold, sumsq):
    """A row's o values and its wave's sum of squares: into ws (VSPLIT > 1), or the gated norm."""
    lane, vrow = lt["lane"], rec["vrow"]
    mine = d._cmp(arith.CmpIPredicate.ult, lt["g"], _ci32(NBLK))
    i_mine = _add(row0, _add(_mul(lt["g"], _ci32(ROW_BLOCK)), lt["u"]))

    if VSPLIT > 1:
        # This wave's o values and its partial sum of squares go to ws; the head's last split merges them.
        hr = _add(_ci32(r * N_V_HEADS), vh)
        with d.when(d._cmp(arith.CmpIPredicate.eq, lane, _ci32(0))):
            _ws_put(ptr, _add(_add(_ci32(wsw["part"]), _mul(hr, _ci32(PARTS))), part), sumsq)
        with d.when(mine):
            _ws_put(ptr, _add(_add(_ci32(wsw["o"]), _mul(hr, _ci32(V_DIM))), i_mine), o_hold)
        return

    # The norm's sum of squares over all V_DIM rows: each wave's (wave-uniform) partial through LDS.
    slot_off = _mul(_add(_ci32(r * NWAVES), wave), _ci32(4))
    with d.when(d._cmp(arith.CmpIPredicate.eq, lane, _ci32(0))):
        llvm.StoreOp(sumsq, _lds_ptr(lds, slot_off), alignment=4)
    gpu.barrier()
    tot = _cf32(0.0)
    for w_ in range(NWAVES):
        tot = _fadd(tot, llvm.LoadOp(_f32(), _lds_ptr(lds, _ci32((r * NWAVES + w_) * 4)), alignment=4).result)
    rstd = math.RsqrtOp(_fadd(_fdiv(tot, _cf32(float(V_DIM))), _cf32(NORM_EPS))).result

    with d.when(mine):
        _norm_out(io, ptr, i_row=i_mine, vrow=vrow, o_val=o_hold, rstd=rstd)


def _sum(xs):
    acc = xs[0]
    for x in xs[1:]:
        acc = _fadd(acc, x)
    return acc


# --- per-(width, n_blocks) launcher, JIT-compiled on first use --------------

_CACHE: dict = {}


def delta_rule_decode_launcher(width: int, n_blocks: int):
    """The standalone launcher: one build per (width, n_blocks)."""
    key = (int(width), int(n_blocks))
    if key in _CACHE:
        return _CACHE[key]
    w, nb = key

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_delta(q: Int64, k: Int64, v: Int64, a: Int64, b: Int64, z: Int64, out: Int64, state: Int64,
                 state_indices: Int64, a_log: Int64, dt_bias: Int64, norm_weight: Int64, ws: Int64):
        stage_delta_rule_decode(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                                port_q=q, port_k=k, port_v=v, port_a=a, port_b=b, port_z=z, port_out=out,
                                state=state, state_indices=state_indices, a_log=a_log, dt_bias=dt_bias,
                                norm_weight=norm_weight, ws=ws, width=w)

    @flyc.jit
    def run_delta(q: Int64, k: Int64, v: Int64, a: Int64, b: Int64, z: Int64, out: Int64, state: Int64,
                  state_indices: Int64, a_log: Int64, dt_bias: Int64, norm_weight: Int64, ws: Int64,
                  stream: Stream = Stream(None)):
        mk_delta(q, k, v, a, b, z, out, state, state_indices, a_log, dt_bias, norm_weight, ws).launch(
            grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_delta.func.__name__ = f"mk_delta_w{w}_b{nb}"
    _CACHE[key] = run_delta
    return run_delta
