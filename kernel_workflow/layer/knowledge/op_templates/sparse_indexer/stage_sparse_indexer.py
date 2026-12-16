"""op template ``sparse_indexer`` -- the decode indexer of a sparse-attention layer (score every cached
candidate, select the top-k as an index set) as a fused-stage device function.

Copy this file into ``kernel_src/stage_<id>.py`` and fill it with ``params.py`` (``fill`` renders the
parameter block, drops the io blocks of ports the stage does not have, renames the device function to
``stage_<id>`` and the ``port_*`` arguments and io port literals to the stage's port names). Nothing outside
that block is meant to be edited for a new shape.

What it computes, per decode row ``r`` (``L = seq_lens[r]``, the current token included)::

    candidates   GRANULARITY "token": positions p < L; "block": blocks b < ceil(L / BLOCK_SIZE)
    s_p          relu_weighted_sum: sum_h w[r, h] * relu(kscale_p * (q[r, h] . k_p))      (one selection per row)
                 block_max:         q[r, h] . k_p  [* kscale_p]                            (one selection per head)
    s_b          max_{p in b, p < L} s_p                                                  (block candidates)
    forced       candidates 0 .. FORCE_FIRST - 1 and the last FORCE_LOCAL ones are always selected
    idx          the top-TOPK candidates (forced first, then the highest scores; an exact tie at the k-th
                 score goes to the lower index), written **ascending, then -1** (the canonical order of an
                 index set); fewer candidates than TOPK: all of them, then -1
    scores       (optional output) the fp32 score of each selected place, -inf after the last one

``q`` is ``[rows, N_HEADS, HEAD_DIM]`` of ``Q_FMT`` (bf16 or the arch's fp8, = K_FMT), ``w`` fp32 ``[rows,
N_HEADS]`` (any query scale folded in by the backend). Products are exact in fp32 (fp8 x fp8, bf16 x bf16),
accumulated in fp32 by MFMA; the scale and weight multiplies and the head sum are fp32. The key of position
``p`` is read through ``block_table[r, p // CACHE_BLOCK]`` from the cache (``K_LAYOUT``):

- ``shuffle16``: a page is ``[CACHE_BLOCK/16][HEAD_DIM/16][16 tok][16 B]`` fp8 values, then ``CACHE_BLOCK``
  fp32 scales, pages ``K_PAGE_BYTES`` apart;
- ``flat``: ``[CACHE_BLOCK][HEAD_DIM]`` fp8 values, then the fp32 scales;
- ``rows``: ``[CACHE_BLOCK]`` positions ``K_POS_BYTES`` apart of ``HEAD_DIM`` bf16, no scale.

KV write, folded (``KV_WRITE = "fold"``): the current token's key ``k_new[r]`` is quantised (``K_QUANT``
"ue8m0": ``s = 2^ceil(log2(max(amax, 1e-4) / FP8_MAX))`` (fp32 divide), ``fp8 = RNE(x / s)``; "cast": bf16 RNE)
and written at ``slot_mapping[r]`` (nothing when it is < 0: a padding row) by the one score task that holds
position ``L - 1``; every score task quantises it into LDS and scores position ``L - 1`` from those bits (the
very cache bits the write stores), so no task reads the cache slot being written.

Parallelism (docs/skeleton.md 3.1a: stage scratch + completion flags, no grid barrier). One grid-stride loop
over ``WIDTH * NCH`` score tasks then the select tasks; a task only waits for lower task indices, so the stage
is correct for any ``n_blocks >= 1``:

1. **score** task ``(r, c)``: the ``CT`` positions of chunk ``c`` of row ``r`` (nothing past ``L``). The waves
   split the chunk into segments of ``SEG = max(16, BLOCK)`` positions; a 16-position group is MFMAs ``S^T =
   K . Q^T`` (16 positions x 16 heads, ``fp8 16x16x32`` / ``bf16 16x16x16``; lane ``l`` loads whole 16-byte pieces
   ``l / 16 + 4 j`` of its position's key row, the query operands use the same dim order), so lane ``l`` holds
   head ``l % 16`` of positions ``4 (l / 16) .. + 3``; relu-weighted sums add the heads across a 16-lane row
   (DPP), block maxima fold positions across lane quarters and groups. The candidate scores go to the stage
   scratch ``idx_keys`` (agent-coherent stores), then the task posts its flag in ``idx_flags``.
2. **select** task (per row, or per head over every row with ``H_SEL > 1``): waits for its rows' active score
   tasks (all flags polled in parallel by the CTA), then a radix select over the order-preserving u32 keys of
   the candidate scores (forced: key 0xFFFFFFFF): three histogram passes (11, 11, 10 bits, 2048 LDS bins)
   find the k-th key ``T`` and how many keys equal to it are taken (the lowest indices); one compaction pass in
   index order writes every key ``> T`` and the first ``need`` keys ``== T`` to place ``#gt_before +
   min(#eq_before, need)`` (block-wide scans), so the output is ascending by construction; then -1 padding.
   It publishes its tile of the outputs once.

The scratch (``params.scratch_decl``) is allocated by the skeleton (``scratch:<sid>.idx_keys`` /
``.idx_flags``) or ``mk_stage.py``; nothing in it needs clearing (the flags carry the launch epoch).
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int64, Stream

from mk_runtime import device as d
from mk_runtime import scratch as S
from mk_runtime.stage_io import StandaloneIO

# --- parameters (params.py renders this block from op_spec.json) -------------
# Placeholder values: the build always renders this block, so nothing below is a default.
WIDTH = 1                       # decode rows per call; one build per width
N_HEADS = 16                    # index heads on this rank
HEAD_DIM = 64                   # index head dim
TOPK = 16                       # places per selection (the index output's last dim)
H_SEL = 1                       # selections per row: 1, or N_HEADS (block_max selects per head)
IDX_3D = False                  # the index output is [rows, heads, k] (else [rows, k])
GRANULARITY = 'token'           # "token": a candidate is a position; "block": BLOCK_SIZE positions
BLOCK_SIZE = 1                  # positions per candidate block (1 for token)
SCORE = 'relu_weighted_sum'     # "relu_weighted_sum" or "block_max"
FORCE_FIRST = 0                 # candidates 0 .. FORCE_FIRST - 1 are always selected
FORCE_LOCAL = 0                 # the last FORCE_LOCAL candidates are always selected
Q_FMT = 'bf16'                  # index query element format
K_FMT = 'bf16'                  # index key cache element format
K_SCALE = ''                    # "fp32_per_token" or ""
K_LAYOUT = 'rows'               # "shuffle16" / "flat" / "rows"
CACHE_BLOCK = 16                # tokens per cache page
BT_STRIDE = 1                   # block_table row stride in int32 elements
K_PAGE_BYTES = 2048             # bytes between cache pages
K_POS_BYTES = 128               # bytes between positions of a page ("rows" only)
MAX_LEN = 1024                  # positions per row at most (sizes the score workspace)
KV_WRITE = 'none'               # "fold" or "none"
K_QUANT = ''                    # "ue8m0" / "cast" / ""
FP8_MAX = 0.0                   # the ue8m0 quantiser's fp8 maximum
KN_FMT = ''                     # element format of the k_new port ("" without fold)
SCORE_FMT = ''                  # "" fp32 logits
Q_PORT = 'q'                    # index query input port name
W_PORT = 'weights'              # head weights input port name ("" for block_max)
KN_PORT = ''                    # current-token key input port name ("" without fold)
IDX_PORT = 'topk_indices'       # index output port name (int32)
SC_PORT = ''                    # scores output port name ("" = none)
SCORES_FIRST = False            # the stage lists SC_PORT before IDX_PORT
Q_HANDOFF = True                # Q_PORT is a hand-off port
W_HANDOFF = True                # W_PORT is a hand-off port
KN_HANDOFF = False              # KN_PORT is a hand-off port
IDX_HANDOFF = True              # IDX_PORT is a hand-off port
SC_HANDOFF = False              # SC_PORT is a hand-off port
CACHE_KEY = ''                  # the indexer cache's name on a several-cache KV handle
THREADS = 256                   # threads per block, from the skeleton
# --- end of parameters -------------------------------------------------------

WAVE = 64
NW = THREADS // WAVE
ESIZE = 2 if K_FMT == "bf16" else 1
RELU = SCORE == "relu_weighted_sum"
FOLD = KV_WRITE == "fold"
SCALED = K_SCALE == "fp32_per_token"
WITH_W = bool(W_PORT)
WITH_SCORES = bool(SC_PORT)
B_EFF = BLOCK_SIZE if GRANULARITY == "block" else 1
SEG = max(16, B_EFF)                                   # positions of one wave work segment
CT_TARGET = 256                                        # positions per score task aimed at (more tasks, shorter chains)
CT = SEG * NW * max(1, CT_TARGET // (SEG * NW))        # positions of one score task (params.geometry)
NCH = -(-MAX_LEN // CT)                                # score tasks per row
MAXC = NCH * CT // B_EFF                               # candidates per score row of the scratch
GPS = SEG // 16                                        # 16-position groups per segment
GPW = CT // 16 // NW                                   # groups per wave per task
NHB = -(-N_HEADS // 16)                                # 16-head MFMA column blocks
ROW_BYTES = HEAD_DIM * ESIZE
NP = ROW_BYTES // 16                                   # 16-byte pieces of a key row
PPQ = NP // 4                                          # pieces per lane quarter
STEPS = 2 * PPQ                                        # MFMA steps (8 bytes of a lane per step)
UG = min(GPW, 1 << ((16 // PPQ).bit_length() - 1))   # groups per batch: a power of two (16 key pieces per lane)
NBATCH = GPW // UG
SPAN = GPS > UG                                        # a segment spans several batches
DPL = HEAD_DIM // WAVE if FOLD else 0                  # fold: key dims per lane of wave 0
NBIN = 2048
BPT = NBIN // THREADS                                  # histogram bins per thread
EPT = 32                                               # compaction: elements per thread per tile
# Two-level selection of a long row (one selection per row): filter tasks keep the top-TOPK of each FSPAN
# candidates (in index order) in idx_lkeys / idx_lidx; the select task selects among those lists.
FSPAN = 8192                                           # candidates per filter group
NFG = -(-MAXC // FSPAN)                                # filter groups per score row
FILTER = H_SEL == 1 and NFG > 1 and 2 * TOPK <= FSPAN
CPG = FSPAN * B_EFF // CT                              # score tasks per filter group
RADIX_UNROLL = 16                                      # 16-byte key loads in flight per thread per histogram step
TILE_E = THREADS * EPT
RADIX = ((21, 11), (10, 11), (0, 10))                  # (shift, bits) of the three histogram passes
# LDS (bytes): histogram, the scans' wave totals (two buffers), the bin result, the folded key
HIST_OFF = 0
SCAN_OFF = 4 * NBIN
RES_OFF = SCAN_OFF + 4 * 2 * NW
CUR_OFF = RES_OFF + 16
KEYS_OFF = CUR_OFF + ((ROW_BYTES + 16) if FOLD else 0)
LDS_KEYS = FSPAN                                       # a selection of at most this many score-row keys runs in LDS
LDS_BYTES = KEYS_OFF + 4 * LDS_KEYS
NINF = float("-inf")
KEY_FORCED = -1                                        # 0xFFFFFFFF: above every score's key
_DPP_BFLY = {1: 0xB1, 2: 0x4E, 4: 0x141, 8: 0x128}     # xor 1 / 2 / 4 / 8 inside a 16-lane row (router_topk)


def scratch_elems(width):
    """``(idx_keys u32, idx_flags u64, idx_lkeys u32 / idx_lidx i32 elements)`` of ``width`` (params.scratch_decl;
    the lists 0 without FILTER)."""
    nf = int(width) * NFG if FILTER else 0
    return int(width) * H_SEL * MAXC, int(width) * NCH + nf, nf * TOPK


def n_tasks(width):
    return int(width) * NCH + (int(width) * NFG if FILTER else 0) + (int(width) if H_SEL == 1 else H_SEL)


# --- IR type / const helpers ------------------------------------------------

def _i8(): return ir.IntegerType.get_signless(8)
def _i16(): return ir.IntegerType.get_signless(16)
def _i32(): return ir.IntegerType.get_signless(32)
def _i64(): return ir.IntegerType.get_signless(64)
def _f32(): return ir.F32Type.get()
def _bf16(): return ir.BF16Type.get()
def _idxt(): return ir.IndexType.get()
def _v4i32(): return ir.VectorType.get([4], _i32())
def _v4f32(): return ir.VectorType.get([4], _f32())
def _v4i16(): return ir.VectorType.get([4], _i16())


def _cf32(v): return arith.ConstantOp(_f32(), ir.FloatAttr.get(_f32(), float(v))).result
def _ci32(v): return arith.ConstantOp(_i32(), ir.IntegerAttr.get(_i32(), int(v))).result
def _ci64(v): return arith.ConstantOp(_i64(), ir.IntegerAttr.get(_i64(), int(v))).result
def _c_idx(v): return arith.ConstantOp(_idxt(), ir.IntegerAttr.get(_idxt(), int(v))).result


def _to_idx(x_i32):
    return arith.IndexCastOp(_idxt(), arith.ExtSIOp(_i64(), x_i32).result).result


def _i64_of(x_i32):
    return arith.ExtSIOp(_i64(), x_i32).result


def _iv(loop):
    return arith.IndexCastOp(_i32(), loop.induction_variable).result


def _add(*xs):
    v = xs[0]
    for x in xs[1:]:
        v = arith.AddIOp(v, x).result
    return v


def _sub(a, b): return arith.SubIOp(a, b).result
def _mul(a, b): return arith.MulIOp(a, b).result
def _and(a, b): return arith.AndIOp(a, b).result
def _or(a, b): return arith.OrIOp(a, b).result
def _xor(a, b): return arith.XOrIOp(a, b).result
def _shr(a, n): return arith.ShRUIOp(a, _ci32(n) if isinstance(n, int) else n).result
def _shl(a, n): return arith.ShLIOp(a, _ci32(n) if isinstance(n, int) else n).result
def _divu(a, b): return arith.DivUIOp(a, b).result
def _remu(a, b): return arith.RemUIOp(a, b).result
def _sel(c, a, b): return arith.SelectOp(c, a, b).result
def _fadd(a, b): return arith.AddFOp(a, b).result
def _fmul(a, b): return arith.MulFOp(a, b).result
def _fmax(a, b): return arith.MaximumFOp(a, b).result
def _bc_f32(x): return llvm.BitcastOp(_f32(), x).result
def _bc_i32(x): return llvm.BitcastOp(_i32(), x).result


def _u32(v):
    """An i32 constant of the unsigned 32-bit value ``v``."""
    v &= 0xFFFFFFFF
    return _ci32(v - (1 << 32) if v >= (1 << 31) else v)


def _cdiv(a, b):
    return _divu(_sub(_add(a, b), _ci32(1)), b)


def _ult(a, b): return d._cmp(arith.CmpIPredicate.ult, a, b)
def _ule(a, b): return d._cmp(arith.CmpIPredicate.ule, a, b)
def _ugt(a, b): return d._cmp(arith.CmpIPredicate.ugt, a, b)
def _eq(a, b): return d._cmp(arith.CmpIPredicate.eq, a, b)
def _slt(a, b): return d._cmp(arith.CmpIPredicate.slt, a, b)
def _sge(a, b): return d._cmp(arith.CmpIPredicate.sge, a, b)
def _smin(a, b): return arith.MinSIOp(a, b).result
def _smax(a, b): return arith.MaxSIOp(a, b).result
def _umin(a, b): return arith.MinUIOp(a, b).result
def _band(a, b): return arith.AndIOp(a, b).result
def _bor(a, b): return arith.OrIOp(a, b).result


def _words(vec, n=4):
    return [llvm.ExtractElementOp(vec, _ci32(k_)).result for k_ in range(n)]


def _vec4(vals, ty):
    v = llvm.UndefOp(ir.VectorType.get([4], ty)).result
    for i, x in enumerate(vals):
        v = llvm.InsertElementOp(v, x, _ci32(i)).result
    return v


def _i64_pair(lo, hi):
    return _or(arith.ExtUIOp(_i64(), lo).result, arith.ShLIOp(arith.ExtUIOp(_i64(), hi).result, _ci64(32)).result)


def _gload16(base_i64, off_i64):
    """16 bytes of a stage argument (plain load) as a vector of 4 i32."""
    return llvm.LoadOp(_v4i32(), d._ptr(d.addr(base_i64, off_i64)), alignment=16).result


def _gload(ty, base_i64, off_i64, align):
    return llvm.LoadOp(ty, d._ptr(d.addr(base_i64, off_i64)), alignment=align).result


# --- LDS ----------------------------------------------------------------------

def _lds_base(nbytes):
    st = fx.SharedAllocator().allocate(int(nbytes), alignment=16)
    return llvm.PtrToIntOp(_i32(), fx.to_llvm_ptr(st._ptr)).result


def _lds_ptr(base_i32, off_i32):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=3), _add(base_i32, off_i32)).result


def _lds_load(ty, lds, off, align):
    return llvm.LoadOp(ty, _lds_ptr(lds, off), alignment=align).result


def _lds_store(v, lds, off, align):
    llvm.StoreOp(v, _lds_ptr(lds, off), alignment=align)


def _lds_inc(lds, off):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.add, _lds_ptr(lds, off), _ci32(1), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


# --- wave collectives ---------------------------------------------------------

def _bperm(v_i32, idx_lane):
    return d._raw(rocdl.ds_bpermute(_i32(), _shl(idx_lane, 2), v_i32))


def _xor_f32(v, lane, off):
    return _bc_f32(_bperm(_bc_i32(v), _xor(lane, _ci32(off))))


def _row_sum(v):
    """Sum over the 16 lanes of a DPP row (xor butterfly; every lane of the row ends with the sum)."""
    for off in (1, 2, 4, 8):
        moved = _bc_f32(d._raw(rocdl.update_dpp(_i32(), _bc_i32(v), _bc_i32(v), _DPP_BFLY[off], 0xF, 0xF, False)))
        v = _fadd(v, moved)
    return v


def _wave_max(v):
    """Max over the wave, in every lane (DPP inside rows, then readlane of the four rows)."""
    for off in (1, 2, 4, 8):
        moved = _bc_f32(d._raw(rocdl.update_dpp(_i32(), _bc_i32(v), _bc_i32(v), _DPP_BFLY[off], 0xF, 0xF, False)))
        v = _fmax(v, moved)
    rows = [_bc_f32(d._raw(rocdl.readlane(_i32(), _bc_i32(v), _ci32(16 * r)))) for r in range(4)]
    return _fmax(_fmax(rows[0], rows[1]), _fmax(rows[2], rows[3]))


def _scan_excl(lds, x, lane, wave, par):
    """Block-wide exclusive prefix sum of the i32 ``x`` (one per thread, in thread order) and the block total;
    ``par`` (an i32, 0 / 1) picks the wave-totals buffer, alternate it between consecutive calls."""
    v = x
    for off in (1, 2, 4, 8, 16, 32):
        o = _bperm(v, _and(_sub(lane, _ci32(off)), _ci32(WAVE - 1)))
        v = _add(v, _sel(_sge(lane, _ci32(off)), o, _ci32(0)))
    tot_w = d._raw(rocdl.readlane(_i32(), v, _ci32(WAVE - 1)))
    buf = _add(_ci32(SCAN_OFF), _mul(par, _ci32(4 * NW)))
    with d.when(_eq(lane, _ci32(0))):
        _lds_store(tot_w, lds, _add(buf, _mul(wave, _ci32(4))), 4)
    gpu.barrier()
    before, total = _ci32(0), _ci32(0)
    for wv_ in range(NW):
        tw = _lds_load(_i32(), lds, _add(buf, _ci32(4 * wv_)), 4)
        before = _add(before, _sel(_ult(_ci32(wv_), wave), tw, _ci32(0)))
        total = _add(total, tw)
    return _add(_sub(v, x), before), total


# --- MFMA ---------------------------------------------------------------------

def _mfma(a_op, b_op, c_v4):
    if ESIZE == 2:
        return rocdl.mfma_f32_16x16x16bf16_1k(_v4f32(), [a_op, b_op, c_v4, 0, 0, 0])
    return rocdl.mfma_f32_16x16x32_fp8_fp8(_v4f32(), [a_op, b_op, c_v4, 0, 0, 0])


def _operands(pieces):
    """The MFMA operands (one per step) of a lane's 16-byte pieces: step ``2 j + h`` is half ``h`` of piece ``j``."""
    out = []
    for pc in pieces:
        wd = _words(pc)
        for h in range(2):
            op = _i64_pair(wd[2 * h], wd[2 * h + 1])
            out.append(llvm.BitcastOp(_v4i16(), op).result if ESIZE == 2 else op)
    return out


def _zero4():
    return _vec4([_cf32(0.0)] * 4, _f32())


def _ext4(v):
    return [llvm.ExtractElementOp(v, _ci32(i)).result for i in range(4)]


# --- the folded current token ---------------------------------------------------

def _fold_quant(io, a, lds, lane, wave, row, L, task_chunk):
    """Wave 0: quantise ``k_new[row]`` into LDS (``CUR_OFF``: the cache bytes in dim order, then the fp32 scale)
    and, in the task whose chunk holds position ``L - 1`` of a row with a slot, store them at the slot."""
    kb = a["kn"]
    ksz = 4 if KN_FMT == "fp32" else 2
    d0 = _mul(lane, _ci32(DPL))
    off = _i64_of(_mul(_add(_mul(row, _ci32(HEAD_DIM)), d0), _ci32(ksz)))
    nb_ = DPL * ksz
    if KN_HANDOFF:
        raw = d._raw(io.load(kb, off, nb_))
    else:
        raw = _gload(ir.IntegerType.get_signless(8 * nb_), kb, off, nb_)
    xs = []
    for j in range(DPL):
        part = raw if DPL == 1 else arith.TruncIOp(ir.IntegerType.get_signless(8 * ksz), arith.ShRUIOp(
            raw, ir_int(8 * nb_, 8 * ksz * j)).result).result
        if ksz == 4:
            xs.append(_bc_f32(part))
        else:
            xs.append(arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), part).result).result)
    slot = _gload(_i64(), a["slots"], _i64_of(_mul(row, _ci32(8))), 8)
    has_slot = d._cmp(arith.CmpIPredicate.sge, slot, _ci64(0))
    holds = _eq(task_chunk, _divu(_sub(L, _ci32(1)), _ci32(CT)))
    write = _band(has_slot, holds)
    slot_s = _sel(has_slot, slot, _ci64(0))
    pg = arith.DivUIOp(slot_s, _ci64(CACHE_BLOCK)).result
    t = arith.TruncIOp(_i32(), arith.RemUIOp(slot_s, _ci64(CACHE_BLOCK)).result).result
    page_off = arith.MulIOp(pg, _ci64(K_PAGE_BYTES)).result
    if K_QUANT == "ue8m0":
        amax = None
        for x in xs:
            ax = _bc_f32(_and(_bc_i32(x), _ci32(0x7FFFFFFF)))
            amax = ax if amax is None else _fmax(amax, ax)
        amax = _fmax(_wave_max(amax), _cf32(1e-4))
        sdiv = arith.DivFOp(amax, _cf32(FP8_MAX)).result
        sb = _bc_i32(sdiv)
        up = _add(_and(sb, _ci32(0x7F800000)), _ci32(0x800000))
        scale = _bc_f32(_sel(_eq(_and(sb, _ci32(0x7FFFFF)), _ci32(0)), sb, up))
        qs = [arith.DivFOp(x, scale).result for x in xs]
        packed = d._raw(rocdl.cvt_pk_fp8_f32(_i32(), qs[0], qs[DPL - 1], _ci32(0), False))
        if DPL == 1:
            vbits, vb = arith.TruncIOp(_i8(), packed).result, 1
        else:
            vbits, vb = arith.TruncIOp(_i16(), packed).result, 2
        _lds_store(vbits, lds, _add(_ci32(CUR_OFF), d0), vb)
        with d.when(_eq(lane, _ci32(0))):
            _lds_store(scale, lds, _ci32(CUR_OFF + ROW_BYTES), 4)
        with d.when(write):
            if K_LAYOUT == "shuffle16":
                vo = _add(_mul(_shr(t, 4), _ci32(16 * HEAD_DIM)), _mul(_shr(d0, 4), _ci32(256)),
                          _mul(_and(t, _ci32(15)), _ci32(16)), _and(d0, _ci32(15)))
            else:
                vo = _add(_mul(t, _ci32(HEAD_DIM)), d0)
            llvm.StoreOp(vbits, d._ptr(d.addr(d.addr(a["cache"], page_off), _i64_of(vo))), alignment=vb)
            with d.when(_eq(lane, _ci32(0))):
                so = _add(_ci32(CACHE_BLOCK * HEAD_DIM), _mul(t, _ci32(4)))
                llvm.StoreOp(scale, d._ptr(d.addr(d.addr(a["cache"], page_off), _i64_of(so))), alignment=4)
    else:   # "cast": bf16 RNE of the key
        hs = [llvm.BitcastOp(_i16(), arith.TruncFOp(_bf16(), x).result).result for x in xs]
        if DPL == 1:
            vbits, vb = hs[0], 2
        else:
            vbits, vb = _or(arith.ExtUIOp(_i32(), hs[0]).result, _shl(arith.ExtUIOp(_i32(), hs[1]).result, 16)), 4
        _lds_store(vbits, lds, _add(_ci32(CUR_OFF), _mul(d0, _ci32(2))), vb)
        with d.when(write):
            vo = _add(_mul(t, _ci32(K_POS_BYTES)), _mul(d0, _ci32(2)))
            llvm.StoreOp(vbits, d._ptr(d.addr(d.addr(a["cache"], page_off), _i64_of(vo))), alignment=vb)
    return has_slot


def ir_int(width, v):
    t = ir.IntegerType.get_signless(width)
    return arith.ConstantOp(t, ir.IntegerAttr.get(t, int(v))).result


# --- score tasks ----------------------------------------------------------------

def _q_operands(io, a, row, lane):
    """Per 16-head block: (the lane's query operands, one per MFMA step, zero for a head past N_HEADS; its head
    index; whether that head exists; its weight (relu_weighted_sum, 0 past N_HEADS))."""
    q4 = _shr(lane, 4)
    out = []
    for nb in range(NHB):
        hh = _add(_ci32(16 * nb), _and(lane, _ci32(15)))
        ok = _ult(hh, _ci32(N_HEADS))
        hs = _sel(ok, hh, _ci32(0))
        base = _mul(_add(_mul(row, _ci32(N_HEADS)), hs), _ci32(ROW_BYTES))
        pcs = []
        for j in range(PPQ):
            off = _i64_of(_add(base, _mul(_add(q4, _ci32(4 * j)), _ci32(16))))
            if Q_HANDOFF:
                pc = d._raw(io.load(a["q"], off, 16))
            else:
                pc = _gload16(a["q"], off)
            pc = _vec4([_sel(ok, x_, _ci32(0)) for x_ in _words(pc)], _i32())
            pcs.append(pc)
        wv = None
        if RELU:
            woff = _i64_of(_mul(_add(_mul(row, _ci32(N_HEADS)), hs), _ci32(4)))
            if W_HANDOFF:
                wbits = d._raw(io.load(a["w"], woff, 4))
            else:
                wbits = _gload(_i32(), a["w"], woff, 4)
            wv = _sel(ok, _bc_f32(wbits), _cf32(0.0))
        out.append((_operands(pcs), hh, ok, wv))
    return out


def _group(a, lds, lane, row, L, tok0, qops, cur):
    """One 16-position group from ``tok0``: per head block, the lane's 4 values (positions ``tok0 + 4 (l / 16) + i``):
    relu_weighted_sum: the head-summed score (the same in the 16 lanes of a row); block_max: head ``l % 16``'s dot.
    Positions >= L are -inf when blocks are maximised."""
    q4 = _shr(lane, 4)
    last = _sub(L, _ci32(1))
    tokc = _smin(tok0, last)
    pidx = _divu(tokc, _ci32(CACHE_BLOCK))
    page = _gload(_i32(), a["bt"], _i64_of(_mul(_add(_mul(row, _ci32(BT_STRIDE)), pidx), _ci32(4))), 4)
    page_off = arith.MulIOp(_i64_of(page), _ci64(K_PAGE_BYTES)).result
    tin = _remu(tok0, _ci32(CACHE_BLOCK))                 # the group's first position in its page (16-aligned)
    tl = _add(tin, _and(lane, _ci32(15)))                 # this lane's A position in the page
    pieces = []
    for j in range(PPQ):
        m = _add(q4, _ci32(4 * j))
        if K_LAYOUT == "shuffle16":
            o = _add(_mul(_shr(tin, 4), _ci32(16 * HEAD_DIM)), _mul(m, _ci32(256)),
                     _mul(_and(lane, _ci32(15)), _ci32(16)))
        elif K_LAYOUT == "flat":
            o = _add(_mul(tl, _ci32(ROW_BYTES)), _mul(m, _ci32(16)))
        else:
            o = _add(_mul(tl, _ci32(K_POS_BYTES)), _mul(m, _ci32(16)))
        pieces.append(_gload16(a["cache"], arith.AddIOp(page_off, _i64_of(o)).result))
    ks = None
    if SCALED:
        so = _add(_ci32(CACHE_BLOCK * HEAD_DIM), _mul(_add(tin, _mul(q4, _ci32(4))), _ci32(4)))
        ks = [_bc_f32(x_) for x_ in _words(_gload16(a["cache"], arith.AddIOp(page_off, _i64_of(so)).result))]
    if cur is not None:
        # the current token from the folded bits (LDS), not from the cache slot being written
        is_cur = _band(cur, _eq(_add(tok0, _and(lane, _ci32(15))), last))
        for j in range(PPQ):
            m = _add(q4, _ci32(4 * j))
            lv = _lds_load(_v4i32(), lds, _add(_ci32(CUR_OFF), _mul(m, _ci32(16))), 16)
            pieces[j] = _vec4([_sel(is_cur, x, y) for x, y in zip(_words(lv), _words(pieces[j]))], _i32())
        if SCALED:
            lsc = _lds_load(_f32(), lds, _ci32(CUR_OFF + ROW_BYTES), 4)
            for i in range(4):
                ci = _band(cur, _eq(_add(tok0, _mul(q4, _ci32(4)), _ci32(i)), last))
                ks[i] = _sel(ci, lsc, ks[i])
    aops = _operands(pieces)
    tok_i = [_add(tok0, _mul(q4, _ci32(4)), _ci32(i)) for i in range(4)]
    beyond = [_sge(t, L) for t in tok_i]
    res = []
    if RELU:
        tot = [_cf32(0.0)] * 4
        for nb, (qo, _, _, wv) in enumerate(qops):
            acc = _zero4()
            for s in range(STEPS):
                acc = _mfma(aops[s], qo[s], acc)
            vals = _ext4(acc)
            for i in range(4):
                v = vals[i]
                if SCALED:
                    v = _fmul(v, ks[i])
                v = _fmax(v, _cf32(0.0))
                tot[i] = _fadd(tot[i], _fmul(v, wv))
        tot = [_row_sum(x) for x in tot]
        if B_EFF > 1:
            tot = [_sel(beyond[i], _cf32(NINF), tot[i]) for i in range(4)]
        res.append(tot)
    else:
        for nb, (qo, _, _, _) in enumerate(qops):
            acc = _zero4()
            for s in range(STEPS):
                acc = _mfma(aops[s], qo[s], acc)
            vals = _ext4(acc)
            out = []
            for i in range(4):
                v = vals[i]
                if SCALED:
                    v = _fmul(v, ks[i])
                out.append(_sel(beyond[i], _cf32(NINF), v))
            res.append(out)
    return res


def _quarter_max(v, lane, n_quarters):
    """Max of ``v`` over ``n_quarters`` (2 or 4) adjacent lane quarters (xor 16 [, xor 32])."""
    v = _fmax(v, _xor_f32(v, lane, 16))
    if n_quarters == 4:
        v = _fmax(v, _xor_f32(v, lane, 32))
    return v


def _store_key(sb, row_sel, cand, val_f32, N):
    """Candidate ``cand``'s select key (``_key``; 0 past the row's candidates) into the scratch row ``row_sel``."""
    off = _i64_of(_mul(_add(_mul(row_sel, _ci32(MAXC)), cand), _ci32(4)))
    S.store(sb, off, _cand_key(val_f32, cand, N))


def _cand_key(val_f32, cand, N):
    return _sel(_slt(cand, N), _key(val_f32, _forced(cand, N)), _ci32(0))


def _score_task(ctx, io, a, lds, *, tid, lane, wave, row, chunk, task):
    L = _smin(_smax(_gload(_i32(), a["sl"], _i64_of(_mul(row, _ci32(4))), 4), _ci32(0)), _ci32(MAX_LEN))
    t_lo = _mul(chunk, _ci32(CT))
    active = _slt(t_lo, L)
    with d.when(active):
        for h in range(N_HEADS):
            io.wait("port_q", _ci32(h))
        # --- weights io ---
        if RELU and W_HANDOFF:
            wt = 16 if N_HEADS % 16 == 0 else N_HEADS
            for t in range(N_HEADS // wt):
                io.wait("port_w", _ci32(t))
        # --- end of weights io ---
        cur = None
        if FOLD:
            # --- k_new io ---
            for t in range(HEAD_DIM // 16 if KN_HANDOFF else 0):
                io.wait("port_k_new", _ci32(t))
            # --- end of k_new io ---
            hs = scf.IfOp(_eq(wave, _ci32(0)), [ir.IntegerType.get_signless(1)], has_else=True)
            with ir.InsertionPoint(hs.then_block):
                scf.YieldOp([_fold_quant(io, a, lds, lane, wave, row, L, chunk)])
            with ir.InsertionPoint(hs.else_block):
                slot = _gload(_i64(), a["slots"], _i64_of(_mul(row, _ci32(8))), 8)
                scf.YieldOp([d._cmp(arith.CmpIPredicate.sge, slot, _ci64(0))])
            cur = hs.results[0]
            gpu.barrier()
        qops = _q_operands(io, a, row, lane)
        _score_waves(a, lds, lane, wave, row, L, t_lo, qops, cur, _cdiv(L, _ci32(B_EFF)) if B_EFF > 1 else L)
        S.post(ctx, a["flags"], arith.MulIOp(_i64_of(task), _ci64(8)).result, tid=tid)


def _seg_tok0(t_lo, wave, gi):
    """First position of the wave's ``gi``-th group (an i32 or a Python int)."""
    gi_c = gi if not isinstance(gi, int) else _ci32(gi)
    seg = _add(wave, _mul(_divu(gi_c, _ci32(GPS)), _ci32(NW)))
    return _add(t_lo, _mul(seg, _ci32(SEG)), _mul(_remu(gi_c, _ci32(GPS)), _ci32(16)))


def _score_waves(a, lds, lane, wave, row, L, t_lo, qops, cur, N):
    """The wave's groups of the chunk in batches of ``UG`` (all their loads issued before their MFMAs)."""
    q4 = _shr(lane, 4)
    nstate = 1 if RELU else NHB
    zero, one = _c_idx(0), _c_idx(1)
    loop = scf.ForOp(zero, _c_idx(NBATCH), one, iter_args=[_cf32(NINF)] * nstate)
    with ir.InsertionPoint(loop.body):
        b = _iv(loop)
        state_in = [loop.inner_iter_args[i] for i in range(nstate)]
        state = list(state_in)
        gi0 = _mul(b, _ci32(UG))
        # a batch inside a segment runs when its segment starts before L (the segment's max is written by its
        # last batch); a batch of whole segments when its first one does
        first = _seg_tok0(t_lo, wave, _sub(gi0, _remu(gi0, _ci32(GPS))) if SPAN else gi0)
        br = scf.IfOp(_slt(first, L), [_f32()] * nstate, has_else=True)
        with ir.InsertionPoint(br.then_block):
            res = [_group(a, lds, lane, row, L, _seg_tok0(t_lo, wave, _add(gi0, _ci32(u))), qops, cur)
                   for u in range(UG)]
            for u in range(UG):
                tok0 = _seg_tok0(t_lo, wave, _add(gi0, _ci32(u)))
                vals = res[u]
                if B_EFF == 1:
                    with d.when(_eq(_and(lane, _ci32(15)), _ci32(0))):
                        cand = _add(tok0, _mul(q4, _ci32(4)))
                        off = _i64_of(_mul(_add(_mul(row, _ci32(MAXC)), cand), _ci32(4)))
                        S.store(a["scores"], off, _vec4([_cand_key(x, _add(cand, _ci32(i)), N)
                                                         for i, x in enumerate(vals[0])], _i32()))
                    continue
                if B_EFF < 16:
                    m = _fmax(_fmax(vals[0][0], vals[0][1]), _fmax(vals[0][2], vals[0][3]))
                    if B_EFF == 8:
                        m = _quarter_max(m, lane, 2)
                        lead = _band(_eq(_and(lane, _ci32(15)), _ci32(0)), _eq(_and(q4, _ci32(1)), _ci32(0)))
                    else:
                        lead = _eq(_and(lane, _ci32(15)), _ci32(0))
                    with d.when(lead):
                        _store_key(a["scores"], row, _divu(_add(tok0, _mul(q4, _ci32(4))), _ci32(B_EFF)), m, N)
                    continue
                # B_EFF >= 16: fold the group into the running segment max
                gm = [_quarter_max(_fmax(_fmax(v[0], v[1]), _fmax(v[2], v[3])), lane, 4) for v in vals]
                seg_start = (u % GPS == 0) if not SPAN else None
                if SPAN:
                    rst = _eq(_remu(_add(gi0, _ci32(u)), _ci32(GPS)), _ci32(0))
                    state = [_sel(rst, x, _fmax(s_, x)) for s_, x in zip(state, gm)]
                else:
                    state = list(gm) if seg_start else [_fmax(s_, x) for s_, x in zip(state, gm)]
                seg_end_c = _eq(_remu(_add(gi0, _ci32(u)), _ci32(GPS)), _ci32(GPS - 1))
                with d.when(seg_end_c):
                    cand = _divu(tok0, _ci32(B_EFF))
                    if RELU:
                        with d.when(_eq(lane, _ci32(0))):
                            _store_key(a["scores"], row, cand, state[0], N)
                    else:
                        for nb, (_, hh, ok, _) in enumerate(qops):
                            with d.when(_band(ok, _ult(lane, _ci32(16)))):
                                _store_key(a["scores"], _add(_mul(row, _ci32(H_SEL)), hh), cand, state[nb], N)
            scf.YieldOp(state)
        with ir.InsertionPoint(br.else_block):
            scf.YieldOp(state_in)
        scf.YieldOp([br.results[i] for i in range(nstate)])


# --- select tasks -------------------------------------------------------------

def _key(f, forced):
    """Order-preserving u32 key of an fp32 score (-0 as +0); forced candidates 0xFFFFFFFF."""
    bits = _bc_i32(_fadd(f, _cf32(0.0)))
    kv_ = _xor(bits, _sel(_slt(bits, _ci32(0)), _ci32(-1), _ci32(-2147483648)))
    return _sel(forced, _ci32(KEY_FORCED), kv_)


def _forced(i, N):
    f = None
    if FORCE_FIRST:
        f = _ult(i, _ci32(FORCE_FIRST))
    if FORCE_LOCAL:
        g = _sge(i, _sub(N, _ci32(FORCE_LOCAL)))
        f = g if f is None else _bor(f, g)
    if f is None:
        f = d._cmp(arith.CmpIPredicate.ne, _ci32(0), _ci32(0))
    return f


def _load_keys4(a, src, v, n=None):
    """``[(candidate, key)]`` of element vector ``v`` (elements 4 v .. 4 v + 3) of a selection's source ``src``:
    ``("lds", index offset, lds)`` -- a score row staged in LDS at KEYS_OFF;
    ``("keys", byte base, index offset)`` -- a score row (the score tasks' ``_cand_key``), candidate = offset +
    element; or ``("list", byte base)`` -- a filter list, the candidate read from idx_lidx. An element at or past
    ``n`` (the selection's size) reads key 0, which every comparison below treats as no candidate: the score tasks
    do not write the keys of segments past a row's end, so those scratch words are stale."""
    if src[0] == "lds":
        wd = _words(_lds_load(_v4i32(), src[2], _add(_ci32(KEYS_OFF), _mul(v, _ci32(16))), 16))
        out = [(_add(src[1], _mul(v, _ci32(4)), _ci32(e)), wd[e]) for e in range(4)]
    else:
        off = arith.AddIOp(src[1], _i64_of(_mul(v, _ci32(16)))).result
        if src[0] == "list":
            wk = _words(d._raw(S.load(a["lkeys"], off, 16)))
            wi = _words(d._raw(S.load(a["lidx"], off, 16)))
            out = list(zip(wi, wk))
        else:
            wd = _words(d._raw(S.load(a["scores"], off, 16)))
            out = [(_add(src[2], _mul(v, _ci32(4)), _ci32(e)), wd[e]) for e in range(4)]
    if n is None:
        return out
    return [(i, _sel(_slt(_add(_mul(v, _ci32(4)), _ci32(e)), n), k, _ci32(0))) for e, (i, k) in enumerate(out)]

def _port_sink(io, a, obase):
    """Write place ``pos`` of the output row at byte ``obase``: the candidate (and its score)."""
    class _Sink:
        def __call__(self, pos, i, key):
            _out_store(io, a["idx"], IDX_HANDOFF, _add(obase, _mul(pos, _ci32(4))), i)
            if WITH_SCORES:
                _out_store(io, a["sc"], SC_HANDOFF, _add(obase, _mul(pos, _ci32(4))), _key_score(key))

        def pad(self, pos):
            _out_store(io, a["idx"], IDX_HANDOFF, _add(obase, _mul(pos, _ci32(4))), _ci32(-1))
            if WITH_SCORES:
                _out_store(io, a["sc"], SC_HANDOFF, _add(obase, _mul(pos, _ci32(4))), _bc_i32(_cf32(NINF)))
    return _Sink()


def _list_sink(a, lbase):
    """Write entry ``pos`` of a filter list at byte ``lbase``: the key and the candidate."""
    def sink(pos, i, key):
        off = arith.AddIOp(lbase, _i64_of(_mul(pos, _ci32(4)))).result
        S.store(a["lkeys"], off, key)
        S.store(a["lidx"], off, i)
    return sink


def _key_score(key):
    """The fp32 score of a key (inverse of ``_key``); a forced candidate's key reads as +inf... as NaN bits, so
    it is written as +inf (the score of a forced place is not the selection's to report)."""
    bits = _xor(key, _sel(_slt(key, _ci32(0)), _ci32(-2147483648), _ci32(-1)))
    return _sel(_eq(key, _ci32(KEY_FORCED)), _bc_i32(_cf32(float("inf"))), bits)


def _wait_flags(ctx, a, first, n, tid):
    """Every thread: wait (in parallel, thread j the flags j, j + THREADS, ...) until the ``n`` score tasks from
    ``first`` posted this launch's epoch; then the CTA reads what they stored."""
    it = _cdiv(_smax(_sub(n, tid), _ci32(0)), _ci32(THREADS))
    loop = scf.ForOp(_c_idx(0), _to_idx(it), _c_idx(1))
    with ir.InsertionPoint(loop.body):
        j = _add(tid, _mul(_iv(loop), _ci32(THREADS)))
        at = d.addr(a["flags"], arith.MulIOp(_i64_of(_add(first, j)), _ci64(8)).result)
        want = d.as_i64(ctx.seq)
        _, ok = d.wait_until(at, lambda w_: d._cmp(arith.CmpIPredicate.eq, w_, want), deadline=ctx.deadline,
                             region=ctx.region, scope=d.AGENT, direct=True)
        if getattr(ctx, "standalone", False):
            with d.when(d.not_(ok)):
                d.abort_launch()
        else:
            d.report_unless(ok, region=ctx.region, peer_regions=ctx.peers, rank=ctx.rank, site=S.SITE_SCRATCH)
        scf.YieldOp([])
    gpu.barrier()
    d.fence_acquire(d.WORKGROUP)


def _out_store(io, base, handoff, off_i32, bits):
    off = _i64_of(off_i32)
    if handoff:
        io.store(base, off, bits)
    else:
        llvm.StoreOp(bits, d._ptr(d.addr(base, off)), alignment=4)


def _select(io, a, lds, *, tid, lane, wave, src, N, sink, pad=True):
    """Select the top-TOPK of the ``N`` candidates of ``src`` (``_load_keys4``) and hand them to ``sink`` in index order
    (``pad``: -1 places after fewer than TOPK)."""
    short = _ule(N, _ci32(TOPK))
    br = scf.IfOp(short, [], has_else=True)
    with ir.InsertionPoint(br.then_block):
        # every candidate, in order; then -1 (keys are read 4 at a time)
        for base in range(0, TOPK, THREADS * 4):
            v = _add(_shr(_ci32(base), 2), tid)
            with d.when(_ult(_mul(v, _ci32(4)), _ci32(TOPK))):
                for e, (i, key) in enumerate(_load_keys4(a, src, v)):
                    pos = _add(_mul(v, _ci32(4)), _ci32(e))
                    with d.when(_slt(pos, N)):
                        sink(pos, i, key)
                    if pad:
                        with d.when(_band(_sge(pos, N), _ult(pos, _ci32(TOPK)))):
                            _pad_place(io, a, sink, pos)
        scf.YieldOp([])
    with ir.InsertionPoint(br.else_block):
        _select_long(io, a, lds, tid=tid, lane=lane, wave=wave, src=src, N=N, sink=sink)
        scf.YieldOp([])


def _pad_place(io, a, sink, pos):
    sink.pad(pos)


def _select_long(io, a, lds, *, tid, lane, wave, src, N, sink):
    """The radix select + ordered compaction; a score-row source of at most LDS_KEYS candidates is staged in LDS
    first (one coalesced read instead of one per pass: the passes of a short selection are latency bound)."""
    if src[0] != "keys":
        _select_passes(io, a, lds, tid=tid, lane=lane, wave=wave, src=src, N=N, sink=sink)
        return
    br = scf.IfOp(_ule(N, _ci32(LDS_KEYS)), [], has_else=True)
    with ir.InsertionPoint(br.then_block):
        nv = _cdiv(N, _ci32(4))
        it = _cdiv(_smax(_sub(nv, tid), _ci32(0)), _ci32(THREADS * RADIX_UNROLL))
        loop = scf.ForOp(_c_idx(0), _to_idx(it), _c_idx(1))
        with ir.InsertionPoint(loop.body):
            v0 = _add(tid, _mul(_iv(loop), _ci32(THREADS * RADIX_UNROLL)))
            got = []
            for u in range(RADIX_UNROLL):
                v = _add(v0, _ci32(THREADS * u))
                vok = _slt(v, nv)
                off = arith.AddIOp(src[1], _i64_of(_mul(_sel(vok, v, _ci32(0)), _ci32(16)))).result
                got.append((vok, v, d._raw(S.load(a["scores"], off, 16))))
            for vok, v, x in got:
                with d.when(vok):
                    _lds_store(x, lds, _add(_ci32(KEYS_OFF), _mul(v, _ci32(16))), 16)
            scf.YieldOp([])
        gpu.barrier()
        _select_passes(io, a, lds, tid=tid, lane=lane, wave=wave, src=("lds", src[2], lds), N=N, sink=sink)
        scf.YieldOp([])
    with ir.InsertionPoint(br.else_block):
        _select_passes(io, a, lds, tid=tid, lane=lane, wave=wave, src=src, N=N, sink=sink)
        scf.YieldOp([])


def _select_passes(io, a, lds, *, tid, lane, wave, src, N, sink):
    nvec = _cdiv(N, _ci32(4))
    prefix, pmask, r = _ci32(0), _ci32(0), _ci32(TOPK)
    par = 0
    pmask_c = 0
    for shift, bits in RADIX:
        # histogram of this digit over the keys that match the prefix found so far (pass 1: every candidate)
        for j in range(BPT):
            _lds_store(_ci32(0), lds, _add(_ci32(HIST_OFF), _mul(_add(_mul(tid, _ci32(BPT)), _ci32(j)), _ci32(4))), 4)
        gpu.barrier()
        UNR = RADIX_UNROLL
        it = _cdiv(_smax(_sub(nvec, tid), _ci32(0)), _ci32(THREADS * UNR))
        loop = scf.ForOp(_c_idx(0), _to_idx(it), _c_idx(1))
        with ir.InsertionPoint(loop.body):
            v0 = _add(tid, _mul(_iv(loop), _ci32(THREADS * UNR)))
            groups = []
            for u in range(UNR):
                v = _add(v0, _ci32(THREADS * u))
                vok = _slt(v, nvec)
                groups.append((vok, _load_keys4(a, src, _sel(vok, v, _ci32(0)), N)))
            for vok, ks in groups:
                for _, key in ks:
                    dig = _and(_shr(key, shift), _ci32((1 << bits) - 1))
                    if pmask_c:
                        ok = _band(vok, _eq(_and(_xor(key, prefix), pmask), _ci32(0)))
                    else:
                        ok = _band(vok, _ugt(key, _ci32(0)))
                    with d.when(ok):
                        _lds_inc(lds, _add(_ci32(HIST_OFF), _mul(dig, _ci32(4))))
            scf.YieldOp([])
        gpu.barrier()
        # the bin holding the r-th largest key (bins scanned from the top)
        hs = [_lds_load(_i32(), lds, _add(_ci32(HIST_OFF), _mul(_add(_mul(tid, _ci32(BPT)), _ci32(j)), _ci32(4))), 4)
              for j in range(BPT)]
        tsum = hs[0]
        for h in hs[1:]:
            tsum = _add(tsum, h)
        excl, total = _scan_excl(lds, tsum, lane, wave, _ci32(par))
        par ^= 1
        cum = _sub(_sub(total, excl), tsum)
        for j in reversed(range(BPT)):
            hit = _band(_ult(cum, r), _ule(r, _add(cum, hs[j])))
            with d.when(hit):
                _lds_store(_add(_mul(tid, _ci32(BPT)), _ci32(j)), lds, _ci32(RES_OFF), 4)
                _lds_store(_sub(r, cum), lds, _ci32(RES_OFF + 4), 4)
            cum = _add(cum, hs[j])
        gpu.barrier()
        binv = _lds_load(_i32(), lds, _ci32(RES_OFF), 4)
        r = _lds_load(_i32(), lds, _ci32(RES_OFF + 4), 4)
        prefix = _or(prefix, _shl(binv, shift))
        pmask = _or(pmask, _u32(((1 << bits) - 1) << shift))
        pmask_c |= ((1 << bits) - 1) << shift
    thr, need = prefix, r
    # compaction in index order: every key > T, and the first `need` keys == T
    ntile = _cdiv(N, _ci32(TILE_E))
    loop = scf.ForOp(_c_idx(0), _to_idx(ntile), _c_idx(1), iter_args=[_ci32(0), _ci32(0)])
    with ir.InsertionPoint(loop.body):
        tix = _iv(loop)
        rg, rq = loop.inner_iter_args[0], loop.inner_iter_args[1]
        v0 = _add(_mul(tix, _ci32(TILE_E // 4)), _mul(tid, _ci32(EPT // 4)))
        elems = []
        for u in range(EPT // 4):
            v = _add(v0, _ci32(u))
            vok = _slt(v, nvec)
            for i, key in _load_keys4(a, src, _sel(vok, v, _ci32(0)), N):
                elems.append((i, _band(vok, _ugt(key, thr)), _band(vok, _eq(key, thr)), key))
        ng_ = nq_ = _ci32(0)
        for _, gt, eq, _ in elems:
            ng_ = _add(ng_, arith.ExtUIOp(_i32(), gt).result)
            nq_ = _add(nq_, arith.ExtUIOp(_i32(), eq).result)
        excl, total = _scan_excl(lds, _or(ng_, _shl(nq_, 16)), lane, wave, _and(_add(tix, _ci32(1)), _ci32(1)))
        eg, eqx = _and(excl, _ci32(0xFFFF)), _shr(excl, 16)
        lg, lq = _add(rg, eg), _add(rq, eqx)
        for i, gt, eq, raw in elems:
            take = _bor(gt, _band(eq, _slt(lq, need)))
            pos = _add(lg, _smin(lq, need))
            with d.when(take):
                sink(pos, i, raw)
            lg = _add(lg, arith.ExtUIOp(_i32(), gt).result)
            lq = _add(lq, arith.ExtUIOp(_i32(), eq).result)
        scf.YieldOp([_add(rg, _and(total, _ci32(0xFFFF))), _add(rq, _shr(total, 16))])
    # nothing to pad: N > TOPK fills every place


def _row_len(a, row):
    """``(L, N)``: the row's positions (clamped to MAX_LEN) and candidates."""
    L = _smin(_smax(_gload(_i32(), a["sl"], _i64_of(_mul(row, _ci32(4))), 4), _ci32(0)), _ci32(MAX_LEN))
    return L, (_cdiv(L, _ci32(B_EFF)) if B_EFF > 1 else L)


def _filter_task(ctx, io, a, lds, *, tid, lane, wave, row, g, task):
    """Filter task ``(row, g)``: the top-TOPK of candidates ``g FSPAN ..`` of a row longer than FSPAN, in index order,
    into the row's list slot ``g`` (idx_lkeys / idx_lidx), then its flag."""
    L, N = _row_len(a, row)
    lo = _mul(g, _ci32(FSPAN))
    with d.when(_band(_ugt(N, _ci32(FSPAN)), _slt(lo, N))):
        first = _add(_mul(row, _ci32(NCH)), _mul(g, _ci32(CPG)))
        n_chunks = _smin(_ci32(CPG), _sub(_cdiv(L, _ci32(CT)), _mul(g, _ci32(CPG))))
        _wait_flags(ctx, a, first, n_chunks, tid)
        n_g = _smin(_ci32(FSPAN), _sub(N, lo))
        src = ("keys", arith.MulIOp(_i64_of(_add(_mul(row, _ci32(MAXC)), lo)), _ci64(4)).result, lo)
        lbase = arith.MulIOp(_i64_of(_mul(_add(_mul(row, _ci32(NFG)), g), _ci32(TOPK))), _ci64(4)).result
        _select(io, a, lds, tid=tid, lane=lane, wave=wave, src=src, N=n_g, sink=_list_sink(a, lbase), pad=False)
        S.post(ctx, a["flags"], arith.MulIOp(_i64_of(task), _ci64(8)).result, tid=tid)


def _select_task(ctx, io, a, lds, *, tid, lane, wave, j, width):
    """Select task ``j``: row ``j`` (H_SEL 1) or head ``j`` of every row."""
    rows = [None] if H_SEL == 1 else list(range(int(width)))
    for rr in rows:
        row = j if rr is None else _ci32(rr)
        L, N = _row_len(a, row)
        row_sel = row if H_SEL == 1 else _add(_mul(row, _ci32(H_SEL)), j)
        sink = _port_sink(io, a, _mul(row_sel, _ci32(4 * TOPK)))
        raw = ("keys", arith.MulIOp(_i64_of(row_sel), _ci64(4 * MAXC)).result, _ci32(0))
        if FILTER:
            two = _ugt(N, _ci32(FSPAN))
            br = scf.IfOp(two, [], has_else=True)
            with ir.InsertionPoint(br.then_block):
                nfg = _cdiv(N, _ci32(FSPAN))
                _wait_flags(ctx, a, _add(_ci32(int(width) * NCH), _mul(row, _ci32(NFG))), nfg, tid)
                last = _sub(N, _mul(_sub(nfg, _ci32(1)), _ci32(FSPAN)))
                M = _add(_mul(_sub(nfg, _ci32(1)), _ci32(TOPK)), _smin(last, _ci32(TOPK)))
                src = ("list", arith.MulIOp(_i64_of(_mul(row, _ci32(NFG * TOPK))), _ci64(4)).result)
                _select_long(io, a, lds, tid=tid, lane=lane, wave=wave, src=src, N=M, sink=sink)
                scf.YieldOp([])
            with ir.InsertionPoint(br.else_block):
                _wait_flags(ctx, a, _mul(row, _ci32(NCH)), _cdiv(L, _ci32(CT)), tid)
                _select(io, a, lds, tid=tid, lane=lane, wave=wave, src=raw, N=N, sink=sink)
                scf.YieldOp([])
        else:
            _wait_flags(ctx, a, _mul(row, _ci32(NCH)), _cdiv(L, _ci32(CT)), tid)
            _select(io, a, lds, tid=tid, lane=lane, wave=wave, src=raw, N=N, sink=sink)
        gpu.barrier()
    io.publish("port_idx", j)
    # --- scores io ---
    io.publish("port_scores", j)
    # --- end of scores io ---


# --- device function --------------------------------------------------------

def stage_sparse_indexer(ctx, io, *, tid, bid, n_blocks, port_q, port_idx, k_cache, block_table, seq_lens,
                         idx_keys, idx_flags, idx_lkeys=None, idx_lidx=None, port_w=None, port_k_new=None,
                         port_scores=None, slot_mapping=None, width=WIDTH):
    """Emit the indexer IR at the current insertion point of a ``@flyc.kernel`` body.

    ``port_q`` (and ``port_w`` with relu_weighted_sum, ``port_k_new`` with a fold) / ``port_idx`` (and
    ``port_scores``) are this rank's port base addresses; ``k_cache`` (the index-key cache bytes),
    ``block_table`` (int32, row stride BT_STRIDE), ``seq_lens`` (int32) and, with a fold, ``slot_mapping``
    (int64, -1 for a padding row) are stage arguments; ``idx_keys`` / ``idx_flags`` are the stage scratch
    (``scratch_elems(width)``, the skeleton's ``scratch:<sid>.idx_keys`` / ``.idx_flags``) and ``ctx`` has the
    launch epoch ``seq`` (the layer kernel's ``Ctx`` or ``mk_runtime.scratch.StandaloneCtx``). ``tid`` / ``bid``
    / ``n_blocks`` are IR values, ``width`` a Python int."""
    if ctx is None or not hasattr(ctx, "seq"):
        raise ValueError("sparse_indexer needs a ctx with the launch epoch (its score tasks post completion flags)")
    a = {"q": d.as_i64(port_q), "idx": d.as_i64(port_idx), "cache": d.as_i64(k_cache), "bt": d.as_i64(block_table),
         "sl": d.as_i64(seq_lens), "scores": d.as_i64(idx_keys), "flags": d.as_i64(idx_flags),
         "w": d.as_i64(port_w) if WITH_W else None, "kn": d.as_i64(port_k_new) if FOLD else None,
         "sc": d.as_i64(port_scores) if WITH_SCORES else None,
         "slots": d.as_i64(slot_mapping) if FOLD else None,
         "lkeys": d.as_i64(idx_lkeys) if FILTER else None, "lidx": d.as_i64(idx_lidx) if FILTER else None}
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    lane = _and(tid_i, _ci32(WAVE - 1))
    wave = _shr(tid_i, 6)
    lds = _lds_base(LDS_BYTES)
    nst = int(width) * NCH
    total = n_tasks(width)
    rem = _smax(_sub(_ci32(total), bid_i), _ci32(0))
    loop = scf.ForOp(_c_idx(0), _to_idx(_cdiv(rem, nb_i)), _c_idx(1))
    with ir.InsertionPoint(loop.body):
        task = _add(bid_i, _mul(_iv(loop), nb_i))
        nft = int(width) * NFG if FILTER else 0
        br = scf.IfOp(_slt(task, _ci32(nst)), [], has_else=True)
        with ir.InsertionPoint(br.then_block):
            _score_task(ctx, io, a, lds, tid=tid_i, lane=lane, wave=wave, row=_divu(task, _ci32(NCH)),
                        chunk=_remu(task, _ci32(NCH)), task=task)
            scf.YieldOp([])
        with ir.InsertionPoint(br.else_block):
            if FILTER:
                fb = scf.IfOp(_slt(task, _ci32(nst + nft)), [], has_else=True)
                with ir.InsertionPoint(fb.then_block):
                    ft = _sub(task, _ci32(nst))
                    _filter_task(ctx, io, a, lds, tid=tid_i, lane=lane, wave=wave, row=_divu(ft, _ci32(NFG)),
                                 g=_remu(ft, _ci32(NFG)), task=task)
                    scf.YieldOp([])
                with ir.InsertionPoint(fb.else_block):
                    _select_task(ctx, io, a, lds, tid=tid_i, lane=lane, wave=wave, j=_sub(task, _ci32(nst + nft)),
                                 width=width)
                    scf.YieldOp([])
            else:
                _select_task(ctx, io, a, lds, tid=tid_i, lane=lane, wave=wave, j=_sub(task, _ci32(nst)), width=width)
            scf.YieldOp([])
        # the next task reuses the LDS
        gpu.barrier()
        scf.YieldOp([])


# --- standalone launcher (mk_stage.py) --------------------------------------

_CACHE = {}


def sparse_indexer_launcher(width: int, n_blocks: int):
    """``@flyc.jit`` launcher of a kernel that runs only this device function under ``StandaloneIO``. Arguments
    are device addresses (0 for one the parameters do not use): ``(q, w, k_new, idx, scores, k_cache,
    block_table, seq_lens, slot_mapping, idx_keys, idx_flags, idx_lkeys, idx_lidx, ctl)``; ``ctl`` is a
    ``mk_runtime.scratch.CTL_BYTES`` control block (the launch epoch), zeroed once like the scratch."""
    key = (int(width), int(n_blocks))
    if key in _CACHE:
        return _CACHE[key]
    wd_, nb = key

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_sparse_indexer(a_q: Int64, a_w: Int64, a_kn: Int64, a_idx: Int64, a_sc: Int64, a_cache: Int64,
                          a_bt: Int64, a_sl: Int64, a_slot: Int64, a_ss: Int64, a_sf: Int64, a_lk: Int64, a_li: Int64,
                          a_ctl: Int64):
        tid = fx.thread_idx.x
        sctx = S.StandaloneCtx(a_ctl, n_blocks=nb, tid=tid)
        stage_sparse_indexer(sctx, StandaloneIO(), tid=tid, bid=fx.block_idx.x, n_blocks=nb, port_q=a_q,
                             port_idx=a_idx, k_cache=a_cache, block_table=a_bt, seq_lens=a_sl, idx_keys=a_ss,
                             idx_flags=a_sf, idx_lkeys=a_lk if FILTER else None, idx_lidx=a_li if FILTER else None,
                             port_w=a_w if WITH_W else None, port_k_new=a_kn if FOLD else None,
                             port_scores=a_sc if WITH_SCORES else None, slot_mapping=a_slot if FOLD else None,
                             width=wd_)
        sctx.end()

    @flyc.jit
    def run_sparse_indexer(a_q: Int64, a_w: Int64, a_kn: Int64, a_idx: Int64, a_sc: Int64, a_cache: Int64,
                           a_bt: Int64, a_sl: Int64, a_slot: Int64, a_ss: Int64, a_sf: Int64, a_lk: Int64, a_li: Int64,
                           a_ctl: Int64, stream: Stream = Stream(None)):
        mk_sparse_indexer(a_q, a_w, a_kn, a_idx, a_sc, a_cache, a_bt, a_sl, a_slot, a_ss, a_sf, a_lk, a_li,
                          a_ctl).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_sparse_indexer.func.__name__ = f"mk_sparse_indexer_w{wd_}_b{nb}"
    _CACHE[key] = run_sparse_indexer
    return run_sparse_indexer
