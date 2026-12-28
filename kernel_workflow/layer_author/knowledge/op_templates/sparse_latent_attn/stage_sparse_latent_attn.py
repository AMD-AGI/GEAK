"""op template ``sparse_latent_attn`` -- one decode step of low-rank (latent) sparse attention as ONE fused-stage
device function: the fused q-lora | kv projection, the norms and RoPE, the sliding-window latent cache write,
optionally a KV compressor (and an indexer that selects the top-k compressed entries), the split-K decode
attention with a per-head sink, the inverse RoPE, the grouped low-rank output projection o_a / o_b.

Copy this file into ``kernel_src/stage_<id>.py`` and fill it with ``params.py`` (``fill`` renders the parameter
block and renames the device function to ``stage_<id>``). Nothing outside that block is meant to be edited for a
new shape.

What it computes for each decode row ``r`` of the ``width`` rows (one request per row; position
``p = positions[r]``; ``x = ln1_out[r]`` bf16; every cache through row ``r`` of its block table)::

    qkv     = fp8_block_gemm(act_quant(x), W_qkv)            -> bf16, split q_lat [Q_LORA] | kv_lat [HEAD_DIM]
    q8      = act_quant(rmsnorm(q_lat, q_norm))             (fp8 group 128, kept dequantised in fp32)
    heads   = bf16(rope_tail(rmsnorm_noweight(bf16(q8 @ W_qb^T))))          [N_HEADS, HEAD_DIM]
    kv      = bf16(rope_tail(bf16(rmsnorm(kv_lat, kv_norm))))                [HEAD_DIM]  -> window record at p
    SELECT "all" / "indexer" (a compressor, ratio RATIO):
      state rows of p (fp32 kv | score + ape[p % RATIO]) -> the compressor state caches
      at a group end ((p + 1) % RATIO == 0): softmax pooling over the group's state rows (OVERLAP: the previous
      group's rows read the first half), rmsnorm, rope at the group's first position -> the compressed record
      (and the indexer's own pooled key -> fp8 + fp32 scale in the index-key cache)
    SELECT "indexer": index q = ue8m0 fp8(bf16(rope_tail(bf16(q8 @ W_iqb^T)))), head weights (x @ W_w^T, bf16,
      times the q scale and both softmax scales); score_n = sum_h w_h relu(kscale_n q_h . k_n); the top
      INDEX_TOPK entries are attended when there are more than INDEX_TOPK, else every entry
    att     = split-K decode over [window rows | compressed entries] (SPLITS splits, TILE-key tiles, P rounded to
              P_FMT for P.V, sink only in the combine), V = K = the latent row; inverse RoPE; bf16
    z       = bf16(grouped(att, bf16(dequant(W_oa))))       (O_GROUPS groups)
    out     = bf16(fp8_block_gemm(act_quant(z), W_ob))      (this rank's partial; the all-reduce is the launcher's)

Packed records (``fp8_ds_mla``): a page of ``EPB`` entries holds ``EPB x (NOPE + 2 ROPE_DIM)`` data bytes (NOPE fp8
values, then ROPE_DIM bf16), then ``EPB x 8`` UE8M0 scale bytes (one per QUANT_BLOCK nope values, then a 0 pad).
Index-key pages hold ``EPB x INDEX_DIM`` fp8 bytes then ``EPB`` fp32 scales. Every cache is addressed through
its int32 block table (row ``r`` for decode row ``r``; row 0 at width 1) and its page stride in bytes (runtime
arguments); at width > 1 each table's row stride (int32 elements) is a stage argument too (``bt_row_strides``).

Width > 1 (R decode requests, each with its own position and block-table rows): the rows run
one after the other inside the launch -- the whole phase sequence for row 0, then for row 1, ... (an ``scf.for``
over the rows: the code size does not grow with the width). The rows share the stage scratch ``ws``: a block
starts row r + 1 only after row r's last barrier, which every block has passed, and the reads after that barrier
(z, the output) touch nothing row r + 1 writes before its own first barrier. Each row has its own flag /
arrival-counter region (``flags_bytes(width)``), so no barrier flag or counter is reused within a launch; a launch
must not share its flags with a launch of another width (each region counts one add per launch). The weights are
re-read per row (no batching of the GEMVs over rows). Width 1 emits the same code as before (no row loop, row-0
addresses).

Speculative verify (``q_per_req`` Q > 1, a chain target_verify step: R requests x Q tokens, ``width`` T = R * Q token
rows, request-major): token row ``i`` is token ``i % Q`` of request ``i // Q`` -- it reads row ``i // Q`` of every
block table and its own ``positions[i]`` (P_r + i % Q), its own x / out row and its own flags region. The rows run in
order, so token j's writes (its window record, compressor state rows, a compressed entry / index key closing at its
position) are complete and visible (agent-scope phase barriers) before token j + 1 of the same request starts: each
verify row computes exactly what one decode step at its position computes after the steps before it, which is the
causal attention of the verify block. Q = 1 emits the decode code unchanged.

Parallelism: every phase splits its work over all workgroups (grid-stride loops over waves, rows, heads, splits,
entry chunks), so the stage is correct for any ``n_blocks >= 1`` (at most ``MAX_BLOCKS``). Phases are separated
by a flag barrier in the stage scratch ``flags`` (agent release, one u64 flag per (phase, block) holding the
launch epoch ``ctx.seq``, every thread polls; agent acquire): nothing needs clearing between launches (a flag
of an earlier launch holds an older epoch). The blocks of a launch must be co-resident (a persistent layer
kernel, or a standalone launch of at most one block per CU).
"""

from __future__ import annotations

from contextlib import contextmanager

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, math, scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int64, Stream

from mk_runtime import device as d
from mk_runtime import scratch as S

# --- parameters (params.py renders this block from op_spec.json) -------------
WIDTH = 1
HIDDEN = 1024
TP = 1
AR = False
AR_ROUND = "rne"
N_HEADS = 16
HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA = 512
O_GROUPS = 1
O_LORA = 512
EPS = 1e-06
SCALE = 0.04419417382415922
SELECT = "window"
WINDOW = 64
RATIO = 0
OVERLAP = False
INDEX_HEADS = 0
INDEX_DIM = 0
INDEX_TOPK = 0
INDEX_SM_SCALE = 0.0
INDEX_HEAD_SCALE = 0.0
SPLITS = 1
TILE = 32
QUANT_BLOCK = 64
SWA_FMT = "fp8_e4m3fnuz"
SWA_FP8_MAX = 224.0
SWA_FLOOR = 0.0001
SWA_EPB = 64
CMP_FMT = "fp8_e4m3"
CMP_FP8_MAX = 448.0
CMP_FLOOR = 0.0001
CMP_EPB = 64
KEY_FMT = "fp8_e4m3"
KEY_FP8_MAX = 448.0
KEY_READ_FMT = "fp8_e4m3fnuz"
IK_EPB = 64
STATE_EPB = 4
IQ_FMT = "fp8_e4m3fnuz"
IQ_FP8_MAX = 224.0
IQ_FLOOR = 0.0001
ACT_FP8_MAX = 240.0
ACT_EPS = 1e-10
QQ_EPS = 1e-12
P_FMT = "bf16"
NAN_KEYS_ZERO = True
QKV_PRESHUFFLE = True
OB_PRESHUFFLE = True
W_QKV_RS = 1024
W_QB_RS = 512
W_OA_RS = 8192
W_OB_RS = 512
W_IQB_RS = 0
W_QKV = "self_attn.qkv_a.weight"
W_QKV_S = "self_attn.qkv_a.weight_scale"
W_Q_NORM = "self_attn.q_norm.weight"
W_KV_NORM = "self_attn.kv_norm.weight"
W_QB = "self_attn.q_b.weight"
W_QB_S = "self_attn.q_b.weight_scale"
W_OA = "self_attn.o_a.weight"
W_OA_S = "self_attn.o_a.weight_scale"
W_OB = "self_attn.o_b.weight"
W_OB_S = "self_attn.o_b.weight_scale"
W_SINK = "self_attn.sinks"
W_ROTARY = "self_attn.rotary.cos_sin_cache"
W_CMP = ""
W_CMP_APE = ""
W_CMP_NORM = ""
W_IDX_CMP = ""
W_IDX_CMP_APE = ""
W_IDX_CMP_NORM = ""
W_IDX_QB = ""
W_IDX_QB_S = ""
W_IDX_W = ""
C_SWA = "self_attn.window_cache"
C_CMP = ""
C_IDX_KEY = ""
C_CMP_STATE = ""
C_IDX_STATE = ""
X_PORT = "x"
POS_PORT = "positions"
OUT_PORT = "out"
MAX_BLOCKS = 1024
THREADS = 256
# --- end of parameters -------------------------------------------------------

WAVE = 64
NW = THREADS // WAVE
LOG2E = 1.4426950408889634
NOPE = HEAD_DIM - ROPE_DIM
HAS_CMP = SELECT in ("all", "indexer")
HAS_IDX = SELECT == "indexer"
COFF = 2 if OVERLAP else 1
CMAIN = 2 * COFF * HEAD_DIM if HAS_CMP else 0          # main compressor projection rows (kv | score)
CIDX = 2 * COFF * INDEX_DIM if HAS_IDX else 0          # indexer compressor projection rows
QKV_ROWS = Q_LORA + HEAD_DIM
REC_DATA = NOPE + 2 * ROPE_DIM                          # data bytes of one packed record
REC_SC = 8                                              # scale bytes of one record (NOPE / QUANT_BLOCK + pad)
OA_K = N_HEADS * HEAD_DIM // max(1, O_GROUPS)           # o_a input dims per group
OA_ROWS = O_GROUPS * O_LORA
OB_K = OA_ROWS
NHG = N_HEADS // 16                                     # head groups of 16 (the attention task's heads)
CK = TILE
NEG_LARGE = -3.4028234663852886e38
MAX_SEL = INDEX_TOPK if HAS_IDX else 1
MAX_SPLITS = SPLITS


# --- scratch layout (bytes) ---------------------------------------------------------------------------------
def _layout():
    o = [0]

    def take(n):
        at = o[0]
        o[0] = -(-(at + 4 * int(n)) // 16) * 16
        return at
    lay = {
        "QKV": take(QKV_ROWS), "CPROJ": take(max(1, CMAIN + CIDX)), "HWRAW": take(max(1, INDEX_HEADS)),
        "HEADS": take(N_HEADS * HEAD_DIM), "IQ": take(max(1, INDEX_HEADS * INDEX_DIM)),
        "SEL": take(max(1, MAX_SEL)), "PM": take(MAX_SPLITS * N_HEADS), "PL": take(MAX_SPLITS * N_HEADS),
        "PACC": take(MAX_SPLITS * N_HEADS * HEAD_DIM), "ATT": take(N_HEADS * HEAD_DIM), "Z": take(OA_ROWS),
        "HIST": take(3 * 2048 if HAS_IDX else 1), "BCNT": take(2 * MAX_BLOCKS if HAS_IDX else 1),
    }
    lay["KEYS"] = o[0]           # the indexer's u32 keys, one per compressed entry, to the end of the scratch
    return lay


LAY = _layout()
N_PHASES = 10


def ws_bytes(max_entries):
    """Scratch bytes for a cache of at most ``max_entries`` compressed entries."""
    return LAY["KEYS"] + 4 * max(1, int(max_entries) if HAS_IDX else 1) + 64


FLAGS_ROW_BYTES = N_PHASES * MAX_BLOCKS * 8              # one decode row's flags / counters region


def flags_bytes(width=1):
    """Flag bytes of a launch of ``width`` decode rows (a region per row)."""
    return int(width) * FLAGS_ROW_BYTES


# width > 1: the block-table arguments whose row stride (int32 elements) the stage needs (``bt_row_strides``)
BT_ARGS = ("c_swa_bt",) + (("c_cmp_bt", "c_cst_bt") if HAS_CMP else ()) + (("c_ik_bt", "c_ist_bt") if HAS_IDX else ())


# --- LDS layout ---------------------------------------------------------------------------------------------
L_RED = 0
QROW = 2 * HEAD_DIM + 16
L_Q = 64
L_K = L_Q + 16 * QROW
L_P = L_K + CK * QROW
L_SP = L_P                                              # the QK score partials [wave][lane][4] (MFMA path)
L_IQV = 64
L_HWL = L_IQV + max(1, INDEX_HEADS * INDEX_DIM) * 2
L_ATT = 64                                              # o_a: the attention output (bf16) staged per block
OA_ATT_LDS = L_ATT + 2 * N_HEADS * HEAD_DIM <= 60 * 1024  # else o_a reads it from the scratch
L_REL = L_HWL + 4 * max(1, INDEX_HEADS)                 # the scores' block histogram of the keys' top 11 bits
L_HIST = 64
L_TSC = L_HIST + 4 * 2048                               # the top-k's block-scan slots (one per wave)
L_CTL = L_TSC + 64
LDS_BYTES = max(L_SP + NW * WAVE * 16, L_REL + 4 * 2048, L_CTL + 64,
                (L_ATT + 2 * N_HEADS * HEAD_DIM) if OA_ATT_LDS else 0)
COUNTER_AT = (N_PHASES - 1) * MAX_BLOCKS + 64          # flags word index of the head groups' arrival counters
GO_AT = (N_PHASES - 1) * MAX_BLOCKS + 256              # flags word index of phase k's go flag (+ 16 k: own line)


# ============================================================================== IR helpers

def i8t(): return ir.IntegerType.get_signless(8)
def i16t(): return ir.IntegerType.get_signless(16)
def i32t(): return ir.IntegerType.get_signless(32)
def i64t(): return ir.IntegerType.get_signless(64)
def f32t(): return ir.F32Type.get()
def bf16t(): return ir.BF16Type.get()
def idxt(): return ir.IndexType.get()


def raw(v):
    return d._raw(v)


def ci32(v): return arith.ConstantOp(i32t(), ir.IntegerAttr.get(i32t(), int(v))).result
def ci64(v): return arith.ConstantOp(i64t(), ir.IntegerAttr.get(i64t(), int(v))).result
def cf32(v): return arith.ConstantOp(f32t(), ir.FloatAttr.get(f32t(), float(v))).result
def cidx(v): return arith.ConstantOp(idxt(), ir.IntegerAttr.get(idxt(), int(v))).result


def _i(v):
    if isinstance(v, int):
        return ci32(v)
    return d.as_i32(v)


def _l(v):
    if isinstance(v, int):
        return ci64(v)
    return d.as_i64(v)


def _f(v):
    if isinstance(v, (int, float)):
        return cf32(v)
    return raw(v)


def iadd(a, b): return arith.AddIOp(_i(a), _i(b)).result
def isub(a, b): return arith.SubIOp(_i(a), _i(b)).result
def imul(a, b): return arith.MulIOp(_i(a), _i(b)).result
def idiv(a, b): return arith.DivUIOp(_i(a), _i(b)).result
def irem(a, b): return arith.RemUIOp(_i(a), _i(b)).result
def iand(a, b): return arith.AndIOp(_i(a), _i(b)).result
def ior(a, b): return arith.OrIOp(_i(a), _i(b)).result
def ixor(a, b): return arith.XOrIOp(_i(a), _i(b)).result
def ishl(a, b): return arith.ShLIOp(_i(a), _i(b)).result
def ishr(a, b): return arith.ShRUIOp(_i(a), _i(b)).result
def imin(a, b): return arith.MinSIOp(_i(a), _i(b)).result
def imax(a, b): return arith.MaxSIOp(_i(a), _i(b)).result
def ladd(a, b): return arith.AddIOp(_l(a), _l(b)).result
def lmul(a, b): return arith.MulIOp(_l(a), _l(b)).result
def l64(a): return arith.ExtSIOp(i64t(), _i(a)).result if not isinstance(a, int) else ci64(a)


def icmp(pred, a, b):
    return arith.CmpIOp(pred, _i(a), _i(b)).result


def ilt(a, b): return icmp(arith.CmpIPredicate.slt, a, b)
def igt(a, b): return icmp(arith.CmpIPredicate.sgt, a, b)
def ile(a, b): return icmp(arith.CmpIPredicate.sle, a, b)
def ige(a, b): return icmp(arith.CmpIPredicate.sge, a, b)
def ieq(a, b): return icmp(arith.CmpIPredicate.eq, a, b)
def ine(a, b): return icmp(arith.CmpIPredicate.ne, a, b)
def band(a, b): return arith.AndIOp(raw(a), raw(b)).result
def bor(a, b): return arith.OrIOp(raw(a), raw(b)).result
def bnot(a): return d.not_(a)
def sel(c, a, b): return arith.SelectOp(raw(c), raw(a), raw(b)).result


def fadd(a, b): return arith.AddFOp(_f(a), _f(b)).result
def fsub(a, b): return arith.SubFOp(_f(a), _f(b)).result
def fmul(a, b): return arith.MulFOp(_f(a), _f(b)).result
def fdiv(a, b): return arith.DivFOp(_f(a), _f(b)).result
def fma(a, b, c): return math.FmaOp(_f(a), _f(b), _f(c)).result
def fmax(a, b): return arith.MaximumFOp(_f(a), _f(b)).result
def fmaxnum(a, b): return arith.MaxNumFOp(_f(a), _f(b)).result
def fmin(a, b): return arith.MinimumFOp(_f(a), _f(b)).result
def fabs(a): return math.AbsFOp(_f(a)).result
def exp2(a): return math.Exp2Op(_f(a)).result
def fexp(a): return exp2(fmul(a, LOG2E))
def rsqrt(a): return math.RsqrtOp(_f(a)).result
def bits(f): return llvm.BitcastOp(i32t(), _f(f)).result
def fbits(i): return llvm.BitcastOp(f32t(), _i(i)).result
def fclamp(v, lo, hi): return fmin(fmax(v, lo), hi)


def bf16_rne(v):
    return arith.ExtFOp(f32t(), arith.TruncFOp(bf16t(), _f(v)).result).result


def bf16_bits(v):
    return llvm.BitcastOp(i16t(), arith.TruncFOp(bf16t(), _f(v)).result).result


def bf16_from_bits16(b16):
    return arith.ExtFOp(f32t(), llvm.BitcastOp(bf16t(), raw(b16)).result).result


def bf16lo(w32): return fbits(ishl(w32, 16))
def bf16hi(w32): return fbits(iand(w32, 0xFFFF0000))


def pack_bf16x2(v0, v1):
    """Two bf16-exact f32 values as one i32 word (v0 in the low half)."""
    return ior(ishr(bits(v0), 16), iand(bits(v1), 0xFFFF0000))


def fp8_byte_fnuz(v):
    packed = rocdl.cvt_pk_fp8_f32(i32t(), _f(v), _f(v), ci32(0), False)
    return iand(raw(packed), 0xFF)


def fp8_fnuz_val(byte_i32):
    return raw(rocdl.cvt_f32_fp8(f32t(), _i(byte_i32), 0))


def fp8_byte_ocp(v):
    """OCP e4m3fn byte of v (clamped to +-448): the fnuz code of v / 2; a negative value rounding to 0 keeps
    its sign (0x80)."""
    b = fp8_byte_fnuz(fmul(v, 0.5))
    neg = ine(iand(bits(v), 0x80000000), 0)
    return sel(band(ieq(b, 0), neg), ci32(0x80), b)


def fp8_ocp_val(byte_i32):
    """f32 value of an OCP e4m3fn byte (0x80 -> 0; NaN codes read as 0)."""
    b = iand(byte_i32, 0xFF)
    v = fmul(fp8_fnuz_val(b), 2.0)
    low = iand(b, 0x7F)
    bad = bor(ieq(low, 0), ieq(low, 0x7F))
    return sel(bad, cf32(0.0), v)


def fp8_byte(v, fmt):
    return fp8_byte_ocp(v) if fmt == "fp8_e4m3" else fp8_byte_fnuz(v)


def fp8_read(byte_i32, fmt):
    """Decoded value of a record byte written in ``fmt`` (NaN codes read as 0)."""
    if fmt == "fp8_e4m3":
        return fp8_ocp_val(byte_i32)
    return sel(ieq(iand(byte_i32, 0xFF), 0x80), cf32(0.0), fp8_fnuz_val(byte_i32))


def fp8r_fnuz(v):
    packed = rocdl.cvt_pk_fp8_f32(i32t(), _f(v), _f(v), ci32(0), False)
    return raw(rocdl.cvt_f32_fp8(f32t(), raw(packed), 0))


def pow2_ceil_exp(s):
    b = bits(s)
    ex = isub(ishr(b, 23), 127)
    mant = iand(b, 0x7FFFFF)
    return sel(ieq(mant, 0), ex, iadd(ex, 1))


def exp2i(e_i32):
    return fbits(ishl(iadd(e_i32, 127), 23))


def gaddr(base, off):
    return d.addr(base, _l(off))


def ld_f32(base, off=0): return llvm.LoadOp(f32t(), d._ptr(gaddr(base, off)), alignment=4).result
def ld_i32(base, off=0): return llvm.LoadOp(i32t(), d._ptr(gaddr(base, off)), alignment=4).result
def ld_i64(base, off=0): return llvm.LoadOp(i64t(), d._ptr(gaddr(base, off)), alignment=8).result


def ld_u8(base, off=0):
    return arith.ExtUIOp(i32t(), llvm.LoadOp(i8t(), d._ptr(gaddr(base, off)), alignment=1).result).result


def ld_bf16(base, off=0):
    return bf16_from_bits16(llvm.LoadOp(i16t(), d._ptr(gaddr(base, off)), alignment=2).result)


def st_f32(base, off, v): llvm.StoreOp(_f(v), d._ptr(gaddr(base, off)), alignment=4)
def st_i32(base, off, v): llvm.StoreOp(_i(v), d._ptr(gaddr(base, off)), alignment=4)
def st_i16(base, off, v16): llvm.StoreOp(raw(v16), d._ptr(gaddr(base, off)), alignment=2)


def st_u8(base, off, v_i32):
    llvm.StoreOp(arith.TruncIOp(i8t(), _i(v_i32)).result, d._ptr(gaddr(base, off)), alignment=1)


def st_pair_u8(base, off, b0, b1):
    """Two bytes (i32 each) as one 16-bit store."""
    st_i16(base, off, arith.TruncIOp(i16t(), ior(b0, ishl(b1, 8))).result)


def bytes8(word_i64):
    return [arith.TruncIOp(i32t(), arith.AndIOp(arith.ShRUIOp(raw(word_i64), ci64(8 * k)).result,
                                                ci64(0xFF)).result).result for k in range(8)]


def fnuz8(word_i64):
    vals = []
    for half in range(2):
        w32 = arith.TruncIOp(i32t(), arith.ShRUIOp(raw(word_i64), ci64(32 * half)).result).result
        vals += [raw(rocdl.cvt_f32_fp8(f32t(), w32, k)) for k in range(4)]
    return vals


def bf16x4(word_i64):
    out = []
    for k in range(4):
        b16 = arith.TruncIOp(i16t(), arith.ShRUIOp(raw(word_i64), ci64(16 * k)).result).result
        out.append(bf16_from_bits16(b16))
    return out


def lds_alloc(nbytes):
    st = fx.SharedAllocator().allocate(int(max(nbytes, 16)), alignment=16)
    return llvm.PtrToIntOp(i32t(), fx.to_llvm_ptr(st._ptr)).result


def _lptr(base, off):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=3), iadd(base, off)).result


def lds_ld_f32(base, off): return llvm.LoadOp(f32t(), _lptr(base, off), alignment=4).result
def lds_ld_i32(base, off): return llvm.LoadOp(i32t(), _lptr(base, off), alignment=4).result
def lds_st_f32(base, off, v): llvm.StoreOp(_f(v), _lptr(base, off), alignment=4)
def lds_st_i32(base, off, v): llvm.StoreOp(_i(v), _lptr(base, off), alignment=4)


def lds_atomic_add(base, off, v):
    return llvm.AtomicRMWOp(llvm.AtomicBinOp.add, _lptr(base, off), _i(v), llvm.AtomicOrdering.monotonic,
                            syncscope=d.WORKGROUP, alignment=4).result


def g_atomic_add(base, off, v):
    """i32 atomic add at agent scope (performed past the per-XCD L2)."""
    return llvm.AtomicRMWOp(llvm.AtomicBinOp.add, d._ptr(gaddr(base, off)), _i(v), llvm.AtomicOrdering.monotonic,
                            syncscope=d.AGENT, alignment=4).result


def barrier():
    gpu.barrier()


@contextmanager
def when(cond):
    op = scf.IfOp(raw(cond))
    with ir.InsertionPoint(op.then_block):
        yield
        scf.YieldOp([])


def _idx(v):
    return cidx(v) if isinstance(v, int) else arith.IndexCastOp(idxt(), _i(v)).result


@contextmanager
def forr(lo, hi, step=1):
    loop = scf.ForOp(_idx(lo), _idx(hi), _idx(step))
    with ir.InsertionPoint(loop.body):
        yield arith.IndexCastOp(i32t(), loop.induction_variable).result
        scf.YieldOp([])


def floop(lo, hi, init, body, step=1):
    init = [raw(v) for v in init]
    loop = scf.ForOp(_idx(lo), _idx(hi), _idx(step), iter_args=init)
    with ir.InsertionPoint(loop.body):
        i = arith.IndexCastOp(i32t(), loop.induction_variable).result
        out = body(i, [raw(v) for v in loop.inner_iter_args])
        scf.YieldOp([raw(v) for v in out])
    return [loop.results[k] for k in range(len(init))]


def shfl_xor(v_f32, lane, off):
    got = rocdl.ds_bpermute(i32t(), ishl(ixor(lane, off), 2), bits(v_f32))
    return fbits(raw(got))


def wave_sum(v, lane, width=WAVE):
    off = 1
    while off < width:
        v = fadd(v, shfl_xor(v, lane, off))
        off *= 2
    return v


def wave_max(v, lane, width=WAVE):
    off = 1
    while off < width:
        v = fmax(v, shfl_xor(v, lane, off))
        off *= 2
    return v


def block_sum(v, lane, wave, lds, slot=L_RED):
    s = wave_sum(v, lane)
    with when(ieq(lane, 0)):
        lds_st_f32(lds, iadd(slot, imul(wave, 4)), s)
    barrier()
    tot = lds_ld_f32(lds, slot)
    for w_ in range(1, NW):
        tot = fadd(tot, lds_ld_f32(lds, slot + 4 * w_))
    barrier()
    return tot


def raw_readlane(v_i32, lane_i32):
    return d._raw(rocdl.readlane(i32t(), v_i32, lane_i32))


# ============================================================================== stage helpers

class _A:
    """Per-thread indices + the stage's addresses."""

    def __init__(self, tid, bid, n_blocks, args):
        self.tid, self.bid, self.nb = d.as_i32(tid), d.as_i32(bid), d.as_i32(n_blocks)
        self.lane = iand(self.tid, WAVE - 1)
        self.wave = ishr(self.tid, 6)
        self.gw = iadd(imul(self.bid, NW), self.wave)
        self.tw = imul(self.nb, NW)
        self.a = {k: (d.as_i64(v) if v is not None else None) for k, v in args.items()}

    def __getitem__(self, k):
        return self.a[k]

    def at_row(self, r, bt_rs, q=1):
        """The same thread's view of decode row ``r`` (an i32 IR value): x / positions / out at row r, every
        block table at its row r (``bt_rs``: block-table argument -> row stride in int32 elements, a Python int or
        an IR value), the row's own flags region; the scratch ``ws`` is shared. ``q`` > 1 (verify: token row r is
        token r % q of request r // q): the block tables at row r // q, everything else at row r."""
        v = object.__new__(_A)
        r64 = l64(r)
        b64 = r64 if q == 1 else l64(idiv(r, q))
        # The thread / block indices re-derived inside the row loop through an opaque zero (the high word of the
        # row's int64 position, 0 or -1 for any position the stage's i32 arithmetic can hold, mapped to 0): with
        # loop-invariant indices LLVM hoists every lane address computation out of the row loop and the build
        # spills (512 VGPRs + 1.5 KB scratch per thread on the indexer shape; ~330 VGPRs and no spill with this).
        hi = ld_i32(self.a["positions"], iadd(imul(r, 8), 4))
        z = ishr(iadd(hi, 1), 1)
        v.tid, v.bid, v.nb = iadd(self.tid, z), iadd(self.bid, z), iadd(self.nb, z)
        v.lane = iand(v.tid, WAVE - 1)
        v.wave = ishr(v.tid, 6)
        v.gw = iadd(imul(v.bid, NW), v.wave)
        v.tw = imul(v.nb, NW)
        a = dict(self.a)
        a["x"] = ladd(a["x"], lmul(r64, HIDDEN * 2))
        a["out"] = ladd(a["out"], lmul(r64, HIDDEN * 2))
        a["positions"] = ladd(a["positions"], lmul(r64, 8))
        a["flags"] = ladd(a["flags"], lmul(r64, FLAGS_ROW_BYTES))
        for k in BT_ARGS:
            rs = bt_rs[k]
            a[k] = ladd(a[k], lmul(b64, rs * 4) if isinstance(rs, int) else lmul(lmul(b64, rs), 4))
        v.a = a
        return v


def _sync(ctx, A, k):
    """Phase barrier ``k``: every block's writes so far are visible to every block afterwards."""
    _flag_barrier(ctx, A.tid, A.bid, A.nb, A["flags"], k, d.AGENT, None)


def _flag_barrier(ctx, tid, bid, nb, flags, k, scope, waiters):
    """Each block drains its stores, then ONE thread writes the XCD's L2 back (a release at ``scope``) and posts
    the block's epoch flag; block 0 gathers the flags (one thread per block) and posts the phase's go flag, which
    one thread per block (of the blocks where ``waiters`` holds; None = all) polls; that thread's acquire
    invalidates the L2 / the CU's L1 before the block resumes. Everything is tagged with the launch epoch
    ``ctx.seq``: nothing to clear between launches."""
    d.drain()
    barrier()
    want = d.as_i64(ctx.seq)

    def check(ok):
        if getattr(ctx, "standalone", False):
            with d.when(d.not_(ok)):
                d.abort_launch()
        else:
            d.report_unless(ok, region=ctx.region, peer_regions=ctx.peers, rank=ctx.rank, site=S.SITE_SCRATCH)

    def eq(w_):
        return d._cmp(arith.CmpIPredicate.eq, w_, want)
    go = d.addr(flags, (GO_AT + 16 * k) * 8)
    with when(ieq(tid, 0)):
        d.fence_acquire(d.WORKGROUP)              # the block's stores (drained, CTA barrier) before the release
        d.fence_release(scope)
        d.store_coherent(d.addr(flags, lmul(l64(iadd(k * MAX_BLOCKS, bid)), 8)), want, d.AGENT)
    with when(ieq(bid, 0)):
        with forr(tid, nb, THREADS) as j:
            _, ok = d.wait_until(d.addr(flags, lmul(l64(iadd(k * MAX_BLOCKS, j)), 8)), eq, deadline=ctx.deadline,
                                 region=ctx.region, scope=d.AGENT, direct=True)
            check(ok)
        barrier()
        with when(ieq(tid, 0)):
            d.store_coherent(go, want, d.AGENT)
    cond = ieq(tid, 0) if waiters is None else band(ieq(tid, 0), waiters)
    with when(cond):
        _, ok = d.wait_until(go, eq, deadline=ctx.deadline, region=ctx.region, scope=d.AGENT, direct=True)
        check(ok)
        d.fence_acquire(scope)
        d.fence_release(d.WORKGROUP)              # the acquire before the other waves' loads (CTA barrier)
    barrier()
    d.fence_acquire(d.WORKGROUP)


def _dot8(a, b):
    acc = fmul(a[0], b[0])
    for i in range(1, 8):
        acc = fma(a[i], b[i], acc)
    return acc


def _group_max(v, lane, width):
    off = 1
    while off < width:
        v = fmax(v, shfl_xor(v, lane, off))
        off *= 2
    return v


def _act_quant8(xs, lane, eps):
    """(fp8 values as f32, scale) of the 8 values of this lane, quantised per 128 values (16 lanes x 8):
    scale = max(amax, eps) * (1 / ACT_FP8_MAX), q = x * (1 / scale) clamped (e4m3fnuz)."""
    amax = fabs(xs[0])
    for v in xs[1:]:
        amax = fmax(amax, fabs(v))
    amax = _group_max(amax, lane, 16)
    sa = fmul(fmax(amax, eps), 1.0 / ACT_FP8_MAX)
    inv = fdiv(1.0, sa)
    return [fp8r_fnuz(fclamp(fmul(v, inv), -ACT_FP8_MAX, ACT_FP8_MAX)) for v in xs], sa


def _rope_pair(a, b, cs, pos, i, inverse=False):
    """GPT-J rotation of the pair (a, b) at position ``pos``, angle ``i`` (cos_sin_cache [P, ROPE_DIM]: cos | sin)."""
    i = imax(i, 0)
    base = lmul(l64(pos), ROPE_DIM * 4)
    c = ld_f32(cs, ladd(base, l64(imul(i, 4))))
    s = ld_f32(cs, ladd(base, l64(imul(iadd(i, ROPE_DIM // 2), 4))))
    if inverse:
        return fadd(fmul(a, c), fmul(b, s)), fsub(fmul(b, c), fmul(a, s))
    return fsub(fmul(a, c), fmul(b, s)), fadd(fmul(b, c), fmul(a, s))


def _blk(bt, idx):
    return ld_i32(bt, imul(idx, 4))


def _cache_at(base, stride, blk, off):
    return ladd(ladd(base, lmul(l64(blk), stride)), l64(off))


def _ue8m0_exp(amax, floor, fmax_):
    return pow2_ceil_exp(fmul(fmax(amax, floor), 1.0 / fmax_))


def _x_rows(A):
    """This lane's 8-value slices of x (bf16 -> f32), k = lane * 8 + s * 512."""
    xs = []
    for s in range(HIDDEN // 512):
        k0 = iadd(imul(A.lane, 8), s * 512)
        w0 = ld_i64(A["x"], imul(k0, 2))
        w1 = ld_i64(A["x"], iadd(imul(k0, 2), 8))
        xs.append(bf16x4(w0) + bf16x4(w1))
    return xs


def _gemv_fp8_load(A, wb, sb, n, k_dim, pre, rs):
    """This lane's weight words and block scales of row n of an fp8 block-scaled GEMM (``pre``: B-preshuffled
    16 x 16)."""
    kb = k_dim // 128
    out = []
    for s in range(k_dim // 512):
        k0 = iadd(imul(A.lane, 8), s * 512)
        if pre:
            off = iadd(iadd(imul(idiv(n, 16), 16 * k_dim), imul(irem(n, 16), 16)),
                       iadd(imul(idiv(k0, 16), 256), irem(k0, 16)))
        else:
            off = iadd(imul(n, rs), k0)
        out.append((ld_i64(wb, off), ld_f32(sb, imul(iadd(imul(idiv(n, 128), kb), idiv(k0, 128)), 4))))
    return out


def _gemv_fp8_finish(A, loaded, qs, sas):
    """Row sum over this lane's quantised slices (one wave per row): the aiter order (the 128-wide K block's exact
    fp8 x fp8 sum in fp32, then acc = fma(block sum, a_scale * w_scale, acc) over the K blocks in order)."""
    bsums, scs = [], []
    for s, (word, wsc) in enumerate(loaded):
        part = _dot8(qs[s], fnuz8(word))
        for o in (1, 2, 4, 8):
            part = fadd(part, shfl_xor(part, A.lane, o))
        bsums.append(part)
        scs.append(fmul(sas[s], wsc))
    acc = cf32(0.0)
    for s in range(len(loaded)):
        for g in range(4):
            src = ci32(16 * g)
            acc = fma(fbits(raw_readlane(bits(bsums[s]), src)), fbits(raw_readlane(bits(scs[s]), src)), acc)
    return acc


def _gemv_bf16_load(A, wb, n):
    rb = imul(n, HIDDEN * 2)
    out = []
    for s in range(HIDDEN // 512):
        o = iadd(rb, imul(iadd(imul(A.lane, 8), s * 512), 2))
        out.append((ld_i64(wb, o), ld_i64(wb, iadd(o, 8))))
    return out


def _gemv_bf16_finish(A, loaded, xs):
    """Row n of x @ W^T for a bf16 weight [rows, HIDDEN] (fp32 accumulate, one wave per row)."""
    acc = cf32(0.0)
    for s, (w0, w1) in enumerate(loaded):
        acc = fadd(acc, _dot8(xs[s], bf16x4(w0) + bf16x4(w1)))
    return wave_sum(acc, A.lane)


GEMV_ROWS = 1                    # GEMV rows whose weight loads one wave issues together
QB_ROWS = 2                      # the same for wq_b (the most rows per wave)


def _rows(A, n_rows, load, finish, unroll=GEMV_ROWS, gw=None, tw=None):
    """Rows 0 .. n_rows-1 over the grid's waves (or the waves ``gw`` of ``tw``), ``unroll`` rows per wave per step:
    every row's ``load(n)`` is issued before the first ``finish(n, loaded, ok)`` (``ok``: n is a real row; loads
    use a clamped row)."""
    gw = A.gw if gw is None else gw
    tw = A.tw if tw is None else tw
    with forr(gw, n_rows, imul(tw, unroll)) as n0:
        items = []
        for r in range(unroll):
            n = iadd(n0, imul(tw, r))
            ok = ilt(n, n_rows)
            nc = sel(ok, n, n0)
            items.append((nc, ok, load(nc)))
        for nc, ok, ld_ in items:
            finish(nc, ld_, ok)


# ============================================================================== phases

def _phase_proj(A):
    """qkv (fp8, act quant) -> bf16; compressor projections (bf16 weights) -> fp32; indexer head weights -> bf16."""
    ws = A["ws"]
    xs = _x_rows(A)
    qs, sas = [], []
    for s in range(HIDDEN // 512):
        q, sa = _act_quant8(xs[s], A.lane, ACT_EPS)
        qs.append(q)
        sas.append(sa)
    # one row space (qkv | compressor projections | index head weights) over the grid's waves: no wave takes
    # more than ceil(rows / waves) rows whatever the mix
    n_bf = (CMAIN + CIDX if HAS_CMP else 0) + (INDEX_HEADS if HAS_IDX else 0)
    # the bf16 rows (twice the bytes) come first and odd rounds walk the waves backwards: no wave ends up with an
    # fp8 row in an early round and a bf16 row in the last one
    with forr(0, QKV_ROWS + n_bf, A.tw) as base:
        rnd_odd = ine(iand(idiv(base, A.tw), 1), 0)
        q_ = iadd(base, sel(rnd_odd, isub(isub(A.tw, 1), A.gw), A.gw))
        n = sel(ilt(q_, n_bf), iadd(q_, QKV_ROWS), isub(q_, n_bf))   # row order: bf16 rows, then qkv
        n = sel(ilt(q_, QKV_ROWS + n_bf), n, ci32(QKV_ROWS + n_bf))
        with when(ilt(n, QKV_ROWS)):
            acc = _gemv_fp8_finish(A, _gemv_fp8_load(A, A["w_qkv"], A["w_qkv_s"], n, HIDDEN, QKV_PRESHUFFLE,
                                                     W_QKV_RS), qs, sas)
            with when(ieq(A.lane, 0)):
                st_f32(ws, iadd(LAY["QKV"], imul(n, 4)), bf16_rne(acc))
        if n_bf:
            with when(band(ige(n, QKV_ROWS), ilt(n, QKV_ROWS + n_bf))):
                r = isub(n, QKV_ROWS)
                if HAS_IDX:
                    is_hw = ige(r, CMAIN + CIDX)
                    is_ic = band(ige(r, CMAIN), bnot(is_hw))
                    wb = sel(is_hw, A["w_iw"], sel(is_ic, A["w_icmp"], A["w_cmp"]))
                    rr = sel(is_hw, isub(r, CMAIN + CIDX), sel(is_ic, isub(r, CMAIN), r))
                else:
                    is_hw = None
                    wb, rr = A["w_cmp"], r
                acc = _gemv_bf16_finish(A, _gemv_bf16_load(A, wb, rr), xs)
                with when(ieq(A.lane, 0)):
                    if HAS_IDX:
                        with when(is_hw):
                            st_f32(ws, iadd(LAY["HWRAW"], imul(rr, 4)), bf16_rne(acc))
                        with when(bnot(is_hw)):
                            st_f32(ws, iadd(LAY["CPROJ"], imul(r, 4)), acc)
                    else:
                        st_f32(ws, iadd(LAY["CPROJ"], imul(r, 4)), acc)


def _write_record(A, base, bt, stride, epb, ent, v0, v1, is_rope, fmt, fp8_max, floor, d0, group_lanes):
    """The packed record of entry ``ent`` from this thread's dims (d0, d0 + 1): nope fp8 per QUANT_BLOCK with a
    UE8M0 scale byte, rope bf16 (the values are already rounded as the writer stores them)."""
    blk = _blk(bt, idiv(ent, epb))
    tt = irem(ent, epb)
    row = _cache_at(base, stride, blk, imul(tt, REC_DATA))
    scb = _cache_at(base, stride, blk, iadd(epb * REC_DATA, imul(tt, REC_SC)))
    amax = _group_max(fmax(fabs(v0), fabs(v1)), A.lane, group_lanes)
    e = _ue8m0_exp(amax, floor, fp8_max)
    sc = exp2i(isub(0, e))
    b0 = fp8_byte(fclamp(fmul(v0, sc), -fp8_max, fp8_max), fmt)
    b1 = fp8_byte(fclamp(fmul(v1, sc), -fp8_max, fp8_max), fmt)
    with when(bnot(is_rope)):
        st_pair_u8(row, d0, b0, b1)
        with when(ieq(irem(d0, QUANT_BLOCK), 0)):
            st_u8(scb, idiv(d0, QUANT_BLOCK), iadd(e, 127))
    with when(is_rope):
        st_i32(row, iadd(NOPE, imul(isub(d0, NOPE), 2)), pack_bf16x2(v0, v1))
    with when(ieq(d0, 0)):
        for padb in range(NOPE // QUANT_BLOCK, REC_SC):
            st_u8(scb, padb, 0)


def _task_kv(A, lds, pos):
    """kv RMSNorm -> bf16 -> RoPE -> bf16 -> the window record of position ``pos``."""
    ws = A["ws"]
    d0 = imul(A.tid, 2)
    x0 = ld_f32(ws, iadd(LAY["QKV"] + Q_LORA * 4, imul(d0, 4)))
    x1 = ld_f32(ws, iadd(LAY["QKV"] + Q_LORA * 4, imul(iadd(d0, 1), 4)))
    ss = block_sum(fma(x1, x1, fmul(x0, x0)), A.lane, A.wave, lds)
    rs = rsqrt(fadd(fmul(ss, 1.0 / HEAD_DIM), EPS))
    v0 = bf16_rne(fmul(fmul(x0, rs), ld_bf16(A["w_kvnorm"], imul(d0, 2))))
    v1 = bf16_rne(fmul(fmul(x1, rs), ld_bf16(A["w_kvnorm"], imul(iadd(d0, 1), 2))))
    is_rope = ige(d0, NOPE)
    r0, r1 = _rope_pair(v0, v1, A["w_cs"], pos, isub(A.tid, NOPE // 2))
    v0 = sel(is_rope, bf16_rne(r0), v0)
    v1 = sel(is_rope, bf16_rne(r1), v1)
    _write_record(A, A["c_swa"], A["c_swa_bt"], A["c_swa_st"], SWA_EPB, pos, v0, v1, is_rope, SWA_FMT,
                  SWA_FP8_MAX, SWA_FLOOR, d0, QUANT_BLOCK // 2)


def _task_state(A, pos, which):
    """The compressor state row of ``pos``: kv half, then score half + ape[pos % RATIO] (fp32)."""
    if which == "main":
        n, off, ape, base, bt, st = CMAIN, LAY["CPROJ"], A["w_cape"], A["c_cst"], A["c_cst_bt"], A["c_cst_st"]
    else:
        n, off, ape, base, bt, st = (CIDX, LAY["CPROJ"] + CMAIN * 4, A["w_iape"], A["c_ist"], A["c_ist_bt"],
                                     A["c_ist_st"])
    half = n // 2
    blk = _blk(bt, idiv(pos, STATE_EPB))
    row = _cache_at(base, st, blk, imul(irem(pos, STATE_EPB), n * 4))
    arow = imul(irem(pos, RATIO), half * 4)
    with forr(A.tid, n, THREADS) as i:
        v = ld_f32(A["ws"], iadd(off, imul(i, 4)))
        isc = ige(i, half)
        av = ld_f32(ape, iadd(arow, imul(isub(imax(i, half), half), 4)))
        st_f32(row, imul(i, 4), sel(isc, fadd(v, av), v))


def _pool(A, base, bt, st, width, d_i32, pos, cur, ape):
    """Softmax pooling over the state rows of the group ending at ``pos`` for output dim ``d``; with OVERLAP the
    previous group's rows read the first half of the kv / score columns, the current group's the second. The
    rows of earlier positions come from the state cache, the current position's from the projection (``cur``:
    its ws offset; score + ape[pos % RATIO], the very fp32 values its state row stores)."""
    half = width // 2
    dd = half // COFF
    span = COFF * RATIO
    scs, kvs, oks = [], [], []
    for t in range(span):
        col = iadd(d_i32, dd if (OVERLAP and t >= RATIO) else 0)
        if t == span - 1:
            kvs.append(ld_f32(A["ws"], iadd(cur, imul(col, 4))))
            sc_ = ld_f32(A["ws"], iadd(cur + half * 4, imul(col, 4)))
            scs.append(fadd(sc_, ld_f32(ape, imul(iadd(imul(irem(pos, RATIO), half), col), 4))))
            oks.append(ige(pos, 0))
            continue
        pt = isub(pos, span - 1 - t)
        ok = ige(pt, 0)
        pc = imax(pt, 0)
        blk = _blk(bt, idiv(pc, STATE_EPB))
        row = _cache_at(base, st, blk, imul(irem(pc, STATE_EPB), width * 4))
        kvs.append(ld_f32(row, imul(col, 4)))
        scs.append(sel(ok, ld_f32(row, imul(iadd(col, half), 4)), cf32(float("-inf"))))
        oks.append(ok)
    m = scs[0]
    for s_ in scs[1:]:
        m = fmax(m, s_)
    num = cf32(0.0)
    den = cf32(0.0)
    for t in range(span):
        e = sel(oks[t], fexp(fsub(scs[t], m)), cf32(0.0))
        num = fma(e, sel(oks[t], kvs[t], cf32(0.0)), num)
        den = fadd(den, e)
    return fdiv(num, den)


def _task_main_entry(A, lds, pos, n_ent):
    """The compressed entry n_ent - 1 (group end ``pos``): pooled, RMSNorm, RoPE at the group start, record."""
    d0 = imul(A.tid, 2)
    p0 = _pool(A, A["c_cst"], A["c_cst_bt"], A["c_cst_st"], CMAIN, d0, pos, LAY["CPROJ"], A["w_cape"])
    p1 = _pool(A, A["c_cst"], A["c_cst_bt"], A["c_cst_st"], CMAIN, iadd(d0, 1), pos, LAY["CPROJ"], A["w_cape"])
    ss = block_sum(fma(p1, p1, fmul(p0, p0)), A.lane, A.wave, lds)
    rs = rsqrt(fadd(fmul(ss, 1.0 / HEAD_DIM), EPS))
    v0 = fmul(fmul(p0, rs), ld_bf16(A["w_cnorm"], imul(d0, 2)))
    v1 = fmul(fmul(p1, rs), ld_bf16(A["w_cnorm"], imul(iadd(d0, 1), 2)))
    is_rope = ige(d0, NOPE)
    r0, r1 = _rope_pair(v0, v1, A["w_cs"], isub(pos, RATIO - 1), isub(A.tid, NOPE // 2))
    v0 = bf16_rne(sel(is_rope, r0, v0))
    v1 = bf16_rne(sel(is_rope, r1, v1))
    _write_record(A, A["c_cmp"], A["c_cmp_bt"], A["c_cmp_st"], CMP_EPB, isub(n_ent, 1), v0, v1, is_rope, CMP_FMT,
                  CMP_FP8_MAX, CMP_FLOOR, d0, QUANT_BLOCK // 2)


def _task_index_entry(A, pos, n_ent):
    """The index key of entry n_ent - 1: pooled (INDEX_DIM), RMSNorm, RoPE, bf16, UE8M0 fp8 + fp32 scale
    (wave 0, two dims per lane)."""
    with when(ieq(A.wave, 0)):
        d0 = imul(A.lane, 2)
        cur = LAY["CPROJ"] + CMAIN * 4
        p0 = _pool(A, A["c_ist"], A["c_ist_bt"], A["c_ist_st"], CIDX, d0, pos, cur, A["w_iape"])
        p1 = _pool(A, A["c_ist"], A["c_ist_bt"], A["c_ist_st"], CIDX, iadd(d0, 1), pos, cur, A["w_iape"])
        ss = wave_sum(fma(p1, p1, fmul(p0, p0)), A.lane)
        rs = rsqrt(fadd(fmul(ss, 1.0 / INDEX_DIM), EPS))
        v0 = fmul(fmul(p0, rs), ld_bf16(A["w_inorm"], imul(d0, 2)))
        v1 = fmul(fmul(p1, rs), ld_bf16(A["w_inorm"], imul(iadd(d0, 1), 2)))
        is_rope = ige(d0, INDEX_DIM - ROPE_DIM)
        r0, r1 = _rope_pair(v0, v1, A["w_cs"], isub(pos, RATIO - 1), isub(A.lane, (INDEX_DIM - ROPE_DIM) // 2))
        v0 = bf16_rne(sel(is_rope, r0, v0))
        v1 = bf16_rne(sel(is_rope, r1, v1))
        amax = wave_max(fmax(fabs(v0), fabs(v1)), A.lane)
        e = _ue8m0_exp(amax, CMP_FLOOR, KEY_FP8_MAX)
        sc = exp2i(isub(0, e))
        b0 = fp8_byte(fclamp(fmul(v0, sc), -KEY_FP8_MAX, KEY_FP8_MAX), KEY_FMT)
        b1 = fp8_byte(fclamp(fmul(v1, sc), -KEY_FP8_MAX, KEY_FP8_MAX), KEY_FMT)
        e_ = isub(n_ent, 1)
        blk = _blk(A["c_ik_bt"], idiv(e_, IK_EPB))
        tt = irem(e_, IK_EPB)
        row = _cache_at(A["c_ik"], A["c_ik_st"], blk, imul(tt, INDEX_DIM))
        st_pair_u8(row, d0, b0, b1)
        with when(ieq(A.lane, 0)):
            scb = _cache_at(A["c_ik"], A["c_ik_st"], blk, iadd(IK_EPB * INDEX_DIM, imul(tt, 4)))
            st_f32(scb, 0, exp2i(e))


def _q_latent(A):
    """This lane's slices of the fp8 q latent (k = lane * 8 + s * 512) and their group scales: RMSNorm of the
    stored q_lat (q_norm weight) then the fp8 requant per 128 values (16 lanes x 8), every wave on its own."""
    ws = A["ws"]
    xs, ss = [], cf32(0.0)
    for s in range(Q_LORA // 512):
        k0 = iadd(imul(A.lane, 8), s * 512)
        x = [ld_f32(ws, iadd(LAY["QKV"], imul(iadd(k0, i), 4))) for i in range(8)]
        for v in x:
            ss = fma(v, v, ss)
        xs.append((k0, x))
    rs = rsqrt(fadd(fmul(wave_sum(ss, A.lane), 1.0 / Q_LORA), EPS))
    qs, sas = [], []
    for k0, x in xs:
        wv = bf16x4(ld_i64(A["w_qnorm"], imul(k0, 2))) + bf16x4(ld_i64(A["w_qnorm"], iadd(imul(k0, 2), 8)))
        q, sa = _act_quant8([fmul(fmul(x[i], rs), wv[i]) for i in range(8)], A.lane, QQ_EPS)
        qs.append(q)
        sas.append(sa)
    return qs, sas


def _phase_qb(A, skipb):
    """wq_b (and the indexer's wq_b) over the quantised q latent -> bf16, on the waves of blocks >= ``skipb`` (the
    blocks below run the P1 tasks)."""
    ws = A["ws"]
    qs, sas = _q_latent(A)
    nq = N_HEADS * HEAD_DIM
    ni = INDEX_HEADS * INDEX_DIM if HAS_IDX else 0
    def ld_qb(n):
        if HAS_IDX:
            second = ige(n, nq)
            return _gemv_fp8_load(A, sel(second, A["w_iqb"], A["w_qb"]), sel(second, A["w_iqb_s"], A["w_qb_s"]),
                                  sel(second, isub(n, nq), n), Q_LORA, False,
                                  sel(second, ci32(W_IQB_RS), ci32(W_QB_RS)))
        return _gemv_fp8_load(A, A["w_qb"], A["w_qb_s"], n, Q_LORA, False, W_QB_RS)

    def fin_qb(n, ld_, ok):
        acc = _gemv_fp8_finish(A, ld_, qs, sas)
        if HAS_IDX:
            second = ige(n, nq)
            off = sel(second, iadd(LAY["IQ"], imul(isub(n, nq), 4)), iadd(LAY["HEADS"], imul(n, 4)))
        else:
            off = iadd(LAY["HEADS"], imul(n, 4))
        with when(band(ok, ieq(A.lane, 0))):
            st_f32(ws, off, bf16_rne(acc))
    _rows(A, nq + ni, ld_qb, fin_qb, unroll=QB_ROWS, gw=isub(A.gw, imul(skipb, NW)), tw=isub(A.tw, imul(skipb, NW)))


IQ_BATCH = 8                     # index q heads whose loads one wave issues together


def _iq_heads(A, lds, pos):
    """Every index q head (wave w: heads w, w + NW, ...): RoPE, bf16, UE8M0 fp8 (e4m3fnuz) quant -> LDS as the fp8
    bytes [head][INDEX_DIM]; the head weight with its q scale and both softmax scales folded in (fp32, in that
    order) -> LDS."""
    ws = A["ws"]
    d0 = imul(A.lane, 2)
    is_rope = ige(d0, INDEX_DIM - ROPE_DIM)
    ri = imax(isub(A.lane, (INDEX_DIM - ROPE_DIM) // 2), 0)
    cbase = lmul(l64(pos), ROPE_DIM * 4)
    cos_ = ld_f32(A["w_cs"], ladd(cbase, l64(imul(ri, 4))))
    sin_ = ld_f32(A["w_cs"], ladd(cbase, l64(imul(iadd(ri, ROPE_DIM // 2), 4))))
    hpw = -(-INDEX_HEADS // NW)
    for c0 in range(0, hpw, IQ_BATCH):
        batch = []
        for i in range(c0, min(c0 + IQ_BATCH, hpw)):
            hh = iadd(A.wave, NW * i)
            hc = imin(hh, INDEX_HEADS - 1)
            base = iadd(LAY["IQ"], imul(iadd(imul(hc, INDEX_DIM), d0), 4))
            batch.append((hh, ld_f32(ws, base), ld_f32(ws, iadd(base, 4)),
                          ld_f32(ws, iadd(LAY["HWRAW"], imul(hc, 4)))))
        for hh, v0, v1, hw in batch:
            with when(ilt(hh, INDEX_HEADS)):
                r0 = fsub(fmul(v0, cos_), fmul(v1, sin_))
                r1 = fadd(fmul(v1, cos_), fmul(v0, sin_))
                w0 = bf16_rne(sel(is_rope, r0, v0))
                w1 = bf16_rne(sel(is_rope, r1, v1))
                amax = wave_max(fmax(fabs(w0), fabs(w1)), A.lane)
                e = _ue8m0_exp(amax, IQ_FLOOR, IQ_FP8_MAX)
                sc = exp2i(isub(0, e))
                pk = rocdl.cvt_pk_fp8_f32(i32t(), _f(fclamp(fmul(w0, sc), -IQ_FP8_MAX, IQ_FP8_MAX)),
                                          _f(fclamp(fmul(w1, sc), -IQ_FP8_MAX, IQ_FP8_MAX)), ci32(0), False)
                llvm.StoreOp(arith.TruncIOp(i16t(), raw(pk)).result,
                             _lptr(lds, iadd(L_IQV, iadd(imul(hh, INDEX_DIM), d0))), alignment=2)
                with when(ieq(A.lane, 0)):
                    h2 = fmul(hw, exp2i(e))
                    h2 = fmul(h2, INDEX_SM_SCALE)
                    h2 = fmul(h2, INDEX_HEAD_SCALE)
                    lds_st_f32(lds, iadd(L_HWL, imul(hh, 4)), h2)


def _has_byte80(w32):
    """i1: some byte of the word is 0x80 (the e4m3fnuz NaN code)."""
    x = ixor(w32, ci32(-0x7F7F7F80))                     # 0x80808080: a 0x80 byte becomes 0x00
    return ine(iand(iand(isub(x, ci32(0x01010101)), ixor(x, ci32(-1))), ci32(-0x7F7F7F80)), 0)


def _mfma_fp8(a_op, b_op, c_v4):
    return rocdl.mfma_f32_16x16x32_fp8_fp8(_v4f32t(), [a_op, b_op, c_v4, 0, 0, 0])


def _i64_of_words(w0, w1):
    return arith.OrIOp(arith.ExtUIOp(i64t(), raw(w0)).result,
                       arith.ShLIOp(arith.ExtUIOp(i64t(), raw(w1)).result, ci64(32)).result).result


def _phase_scores(A, lds, n_ent, pos):
    """Indexer logits of every compressed entry -> order-preserving u32 keys (scratch). A wave task is 16 entries:
    S^T = K . Q^T on the fp8 MFMA (16 entries x 16 heads per head block; lane l loads the 16-byte pieces
    l / 16 + 4 j of its entry's key row, the q operands use the same dim order; key bytes are read as
    e4m3fnuz, which is KEY_READ_FMT), so lane l holds head l % 16 (+ 16 nb) of entries 4 (l / 16) .. + 3;
    relu(kscale * dot) (IEEE maxNum) times the head weight, summed over the lane's head blocks then across the
    16 lanes of a row; a key with a NaN byte scores 0."""
    ws = A["ws"]
    for j in range(2048 // THREADS):
        lds_st_i32(lds, iadd(L_REL, imul(iadd(A.tid, j * THREADS), 4)), 0)
    _iq_heads(A, lds, pos)
    barrier()
    col = iand(A.lane, 15)
    qd = ishr(A.lane, 4)
    steps = INDEX_DIM // 32
    nhb = INDEX_HEADS // 16
    qops, hws = [], []
    for nb in range(nhb):
        qrow = iadd(L_IQV, imul(iadd(nb * 16, col), INDEX_DIM))
        ops = []
        for st in range(steps):
            o = iadd(qrow, iadd(imul(iadd(qd, 4 * (st // 2)), 16), (st % 2) * 8))
            vec = llvm.LoadOp(ir.VectorType.get([2], i32t()), _lptr(lds, o), alignment=8).result
            ops.append(_i64_of_words(llvm.ExtractElementOp(vec, ci32(0)).result,
                                     llvm.ExtractElementOp(vec, ci32(1)).result))
        qops.append(ops)
        hws.append(lds_ld_f32(lds, iadd(L_HWL, imul(iadd(nb * 16, col), 4))))
    n_wt = idiv(iadd(n_ent, 15), 16)
    with forr(A.gw, n_wt, A.tw) as wt:
        e0 = imul(wt, 16)
        blk = _blk(A["c_ik_bt"], idiv(e0, IK_EPB))
        tt0 = irem(e0, IK_EPB)                           # 16-aligned: the group's 16 entries share the page
        page = _cache_at(A["c_ik"], A["c_ik_st"], blk, 0)
        row = ladd(page, l64(imul(iadd(tt0, col), INDEX_DIM)))
        pieces = [ld_u32x4(ladd(row, l64(imul(iadd(qd, 4 * j), 16))), 0) for j in range(steps // 2)]
        ksc = [fbits(w_) for w_ in ld_u32x4(ladd(page, l64(iadd(IK_EPB * INDEX_DIM, imul(iadd(tt0, imul(qd, 4)), 4)))), 0)]
        nan = None
        for pc in pieces:
            for w_ in pc:
                b80 = _has_byte80(w_)
                nan = b80 if nan is None else bor(nan, b80)
        nanw = arith.ExtUIOp(i32t(), nan).result
        nanw = ior(nanw, _shfl_i32(nanw, A.lane, ixor(A.lane, 16)))
        nanw = ior(nanw, _shfl_i32(nanw, A.lane, ixor(A.lane, 32)))       # entry e0 + col
        aops = [_i64_of_words(pieces[st // 2][2 * (st % 2)], pieces[st // 2][2 * (st % 2) + 1]) for st in range(steps)]
        tot = [cf32(0.0)] * 4
        for nb in range(nhb):
            acc = _zero4()
            for st in range(steps):
                acc = _mfma_fp8(aops[st], qops[nb][st], acc)
            vals = _ext4(acc)
            for i in range(4):
                tot[i] = fma(fmaxnum(fmul(vals[i], ksc[i]), 0.0), hws[nb], tot[i])
        for i in range(4):
            for o in (1, 2, 4, 8):
                tot[i] = fadd(tot[i], shfl_xor(tot[i], A.lane, o))
        for i in range(4):
            ent = iadd(e0, iadd(imul(qd, 4), i))
            bad = ine(_shfl_i32(nanw, A.lane, iadd(imul(qd, 4), i)), 0)
            score = sel(bad, cf32(0.0), tot[i])
            b = bits(score)
            key = ixor(b, ior(arith.ShRSIOp(b, ci32(31)).result, ci32(-0x80000000)))
            with when(band(ieq(col, i), ilt(ent, n_ent))):
                st_i32(ws, iadd(LAY["KEYS"], imul(ent, 4)), key)
                lds_atomic_add(lds, iadd(L_REL, imul(ishr(key, RADIX[0][0]), 4)), 1)
    # the block's histogram of the first radix digit -> the grid's (agent atomics; zeroed in P1)
    barrier()
    for j in range(2048 // THREADS):
        bn = iadd(A.tid, j * THREADS)
        c = lds_ld_i32(lds, iadd(L_REL, imul(bn, 4)))
        with when(igt(c, 0)):
            g_atomic_add(ws, iadd(LAY["HIST"], imul(bn, 4)), c)


def lds_ld_i32x4(base, off):
    vec = llvm.LoadOp(ir.VectorType.get([4], i32t()), _lptr(base, off), alignment=16).result
    return [llvm.ExtractElementOp(vec, ci32(i)).result for i in range(4)]


def ld_u32x4(base, off):
    """4 consecutive u32 at a 16-byte aligned byte offset (one vector load)."""
    vec = llvm.LoadOp(ir.VectorType.get([4], i32t()), d._ptr(gaddr(base, off)), alignment=16).result
    return [llvm.ExtractElementOp(vec, ci32(i)).result for i in range(4)]


def _shfl_i32(v, lane, src):
    return raw(rocdl.ds_bpermute(i32t(), ishl(src, 2), _i(v)))


def _block_scan(v, A, lds, slot):
    """Exclusive prefix sum of the i32 ``v`` over the block's threads in tid order, and the block total."""
    x = v
    for off in (1, 2, 4, 8, 16, 32):
        y = _shfl_i32(x, A.lane, imax(isub(A.lane, off), 0))
        x = iadd(x, sel(ige(A.lane, off), y, ci32(0)))
    with when(ieq(A.lane, WAVE - 1)):
        lds_st_i32(lds, iadd(slot, imul(A.wave, 4)), x)
    barrier()
    woff, tot = ci32(0), ci32(0)
    for w_ in range(NW):
        t = lds_ld_i32(lds, slot + 4 * w_)
        woff = iadd(woff, sel(ilt(ci32(w_), A.wave), t, ci32(0)))
        tot = iadd(tot, t)
    barrier()
    return iadd(isub(x, v), woff), tot


TOPK_UNROLL = 16                 # 16-byte key vectors in flight per thread per iteration
RADIX = ((21, 11), (10, 11), (0, 10))  # (shift, bits) of the three select passes, most significant first
HBINS = 1 << max(b_ for _, b_ in RADIX)


def _keys_at(ws, v, n_vec):
    """Key vector ``v`` (4 entries; clamped into the buffer so out-of-range vectors read valid memory)."""
    vc = imin(v, imax(isub(n_vec, 1), 0))
    return ld_u32x4(ws, iadd(LAY["KEYS"], imul(vc, 16)))


def _cut(A, lds, ws, hoff, nbits, shift, prefix, remaining):
    """The radix digit holding the remaining-th largest key: thread t owns bins nb-1-t*bpt-j of the grid histogram
    at ``hoff`` (descending digit order), a block scan finds the bin; -> (prefix | digit << shift, remaining -
    count above it), the same in every block."""
    nb_ = 1 << nbits
    bpt = max(1, nb_ // THREADS)
    hs = []
    loc = ci32(0)
    for j in range(bpt):
        bn = isub(nb_ - 1, iadd(imul(A.tid, bpt), j))
        h = ld_i32(ws, iadd(hoff, imul(imax(bn, 0), 4)))
        hs.append((bn, h))
        loc = iadd(loc, h)
    before, _ = _block_scan(loc, A, lds, L_TSC)
    with when(band(ilt(before, remaining), ige(iadd(before, loc), remaining))):
        cum, fb, fcum, found = before, ci32(0), ci32(0), ci32(0)
        for bn, h in hs:
            hit = band(ieq(found, 0), ige(iadd(cum, h), remaining))
            fb, fcum, found = sel(hit, bn, fb), sel(hit, cum, fcum), sel(hit, ci32(1), found)
            cum = iadd(cum, h)
        lds_st_i32(lds, L_CTL, ior(prefix, ishl(fb, shift)))
        lds_st_i32(lds, L_CTL + 4, isub(remaining, fcum))
    barrier()
    out = (lds_ld_i32(lds, L_CTL), lds_ld_i32(lds, L_CTL + 4))
    barrier()
    return out


L_KEYS = 8448                                            # the small top-k's keys staged in LDS
LDS_KEYS = max(0, (LDS_BYTES - L_KEYS) // 4 // 1024 * 1024)  # at most this many entries: the one-block LDS top-k


def _lds_topk(A, lds, n_ent):
    """One block, n_ent <= LDS_KEYS: the keys staged in LDS once, then the radix select (RADIX digits, LDS
    histogram with run-length aggregated atomics, the cut bin by a block scan) and the index-order compaction
    (per-thread contiguous sub-chunks, block scans) -- the same selection as _grid_topk."""
    ws = A["ws"]
    tid = A.tid
    n_vec = idiv(iadd(n_ent, 3), 4)
    with forr(tid, n_vec, THREADS) as v:
        kv = ld_u32x4(ws, iadd(LAY["KEYS"], imul(v, 16)))
        for e in range(4):
            lds_st_i32(lds, iadd(L_KEYS, imul(iadd(imul(v, 4), e), 4)), kv[e])
    barrier()
    prefix, remaining, mask = ci32(0), ci32(INDEX_TOPK), ci32(0)
    for shift, nbits in RADIX:
        nb_ = 1 << nbits
        for j in range(2048 // THREADS):
            lds_st_i32(lds, iadd(L_HIST, imul(iadd(tid, j * THREADS), 4)), 0)
        barrier()

        def hist(i, vals):
            cb, cnt = vals
            key = lds_ld_i32(lds, iadd(L_KEYS, imul(i, 4)))
            ok = ieq(iand(key, mask), prefix)
            dg = iand(ishr(key, shift), nb_ - 1)
            same = band(ok, ieq(dg, cb))
            new_ = band(ok, bnot(same))
            with when(band(new_, igt(cnt, 0))):
                lds_atomic_add(lds, iadd(L_HIST, imul(cb, 4)), cnt)
            return [sel(new_, dg, cb), sel(same, iadd(cnt, 1), sel(ok, ci32(1), cnt))]
        cb, cnt = floop(tid, n_ent, [ci32(0), ci32(0)], hist, step=THREADS)
        with when(igt(cnt, 0)):
            lds_atomic_add(lds, iadd(L_HIST, imul(cb, 4)), cnt)
        barrier()
        bpt = max(1, nb_ // THREADS)
        hs, loc = [], ci32(0)
        for j in range(bpt):
            bn = isub(nb_ - 1, iadd(imul(tid, bpt), j))
            h = lds_ld_i32(lds, iadd(L_HIST, imul(bn, 4)))
            hs.append((bn, h))
            loc = iadd(loc, h)
        before, _ = _block_scan(loc, A, lds, L_TSC)
        with when(band(ilt(before, remaining), ige(iadd(before, loc), remaining))):
            cum, fb, fcum, found = before, ci32(0), ci32(0), ci32(0)
            for bn, h in hs:
                hit = band(ieq(found, 0), ige(iadd(cum, h), remaining))
                fb, fcum, found = sel(hit, bn, fb), sel(hit, cum, fcum), sel(hit, ci32(1), found)
                cum = iadd(cum, h)
            lds_st_i32(lds, L_CTL, ior(prefix, ishl(fb, shift)))
            lds_st_i32(lds, L_CTL + 4, isub(remaining, fcum))
        barrier()
        prefix = lds_ld_i32(lds, L_CTL)
        remaining = lds_ld_i32(lds, L_CTL + 4)
        mfield = ((1 << nbits) - 1) << shift
        mask = ior(mask, ci32(mfield - (1 << 32) if mfield >= (1 << 31) else mfield))
        barrier()
    thr, need = prefix, remaining
    sub = idiv(iadd(n_ent, THREADS - 1), THREADS)
    t_lo = imin(imul(tid, sub), n_ent)
    t_hi = imin(iadd(t_lo, sub), n_ent)

    def count(i, vals):
        key = lds_ld_i32(lds, iadd(L_KEYS, imul(i, 4)))
        gt = arith.CmpIOp(arith.CmpIPredicate.ugt, key, thr).result
        return [iadd(vals[0], arith.ExtUIOp(i32t(), gt).result),
                iadd(vals[1], arith.ExtUIOp(i32t(), ieq(key, thr)).result)]
    cgt, ceq = floop(t_lo, t_hi, [ci32(0), ci32(0)], count)
    be, _ = _block_scan(ceq, A, lds, L_TSC)
    take_eq = imin(imax(isub(need, be), 0), ceq)
    bs, _ = _block_scan(iadd(cgt, take_eq), A, lds, L_TSC)

    def emit(i, vals):
        ps, pe = vals
        key = lds_ld_i32(lds, iadd(L_KEYS, imul(i, 4)))
        gt = arith.CmpIOp(arith.CmpIPredicate.ugt, key, thr).result
        eq = ieq(key, thr)
        take = bor(gt, band(eq, ilt(pe, need)))
        with when(take):
            st_i32(ws, iadd(LAY["SEL"], imul(ps, 4)), i)
        return [iadd(ps, arith.ExtUIOp(i32t(), take).result), iadd(pe, arith.ExtUIOp(i32t(), eq).result)]
    floop(t_lo, t_hi, [bs, be], emit)


def if_val(cond, then_fn, else_fn):
    """i32 value of ``then_fn()`` if cond else ``else_fn()`` (an scf.if: only one side runs)."""
    op = scf.IfOp(raw(cond), [i32t()], has_else=True)
    with ir.InsertionPoint(op.then_block):
        scf.YieldOp([raw(then_fn())])
    with ir.InsertionPoint(op.else_block):
        scf.YieldOp([raw(else_fn())])
    return op.results[0]


def _grid_topk(ctx, A, lds, n_ent):
    """The INDEX_TOPK largest keys of the n_ent entries (equal keys: lower index) -> SEL in ascending entry order,
    over the whole grid: a radix select (digits RADIX; the first digit's histogram came from the scores phase),
    each block counting its contiguous entry chunk (each thread a contiguous sub-chunk) into an LDS histogram
    that is added to the grid's (agent atomics), a phase barrier per digit; then per-block counts of the keys
    above / equal to the threshold, a barrier, and every block writes its selected entries at its offset."""
    ws = A["ws"]
    tid = A.tid
    cpb = idiv(iadd(n_ent, isub(A.nb, 1)), A.nb)
    b_lo = imin(imul(A.bid, cpb), n_ent)
    b_hi = imin(iadd(b_lo, cpb), n_ent)
    sub = idiv(iadd(isub(b_hi, b_lo), THREADS - 1), THREADS)
    t_lo = imin(iadd(b_lo, imul(tid, sub)), b_hi)
    t_hi = imin(iadd(t_lo, sub), b_hi)
    cached = ile(cpb, LDS_KEYS)                        # the block's chunk staged in LDS (uniform: n_ent, nb)
    with when(cached):
        with forr(iadd(b_lo, tid), b_hi, THREADS) as i:
            lds_st_i32(lds, iadd(L_KEYS, imul(isub(i, b_lo), 4)), ld_i32(ws, iadd(LAY["KEYS"], imul(i, 4))))
    barrier()

    def key_at(i):
        return if_val(cached, lambda: lds_ld_i32(lds, iadd(L_KEYS, imul(isub(i, b_lo), 4))),
                      lambda: ld_i32(ws, iadd(LAY["KEYS"], imul(i, 4))))
    prefix, remaining, mask = ci32(0), ci32(INDEX_TOPK), ci32(0)
    for pi, (shift, nbits) in enumerate(RADIX):
        if pi > 0:
            for j in range(2048 // THREADS):
                lds_st_i32(lds, iadd(L_HIST, imul(iadd(tid, j * THREADS), 4)), 0)
            barrier()
            with forr(t_lo, t_hi) as i:
                key = key_at(i)
                with when(ieq(iand(key, mask), prefix)):
                    lds_atomic_add(lds, iadd(L_HIST, imul(iand(ishr(key, shift), (1 << nbits) - 1), 4)), 1)
            barrier()
            for j in range(2048 // THREADS):
                bn = iadd(tid, j * THREADS)
                c = lds_ld_i32(lds, iadd(L_HIST, imul(bn, 4)))
                with when(igt(c, 0)):
                    g_atomic_add(ws, iadd(LAY["HIST"] + pi * 2048 * 4, imul(bn, 4)), c)
            _sync(ctx, A, 2 + pi)
        prefix, remaining = _cut(A, lds, ws, LAY["HIST"] + pi * 2048 * 4, nbits, shift, prefix, remaining)
        mfield = ((1 << nbits) - 1) << shift
        mask = ior(mask, ci32(mfield - (1 << 32) if mfield >= (1 << 31) else mfield))
    thr, need = prefix, remaining

    def count(i, vals):
        key = key_at(i)
        gt = arith.CmpIOp(arith.CmpIPredicate.ugt, key, thr).result
        return [iadd(vals[0], arith.ExtUIOp(i32t(), gt).result),
                iadd(vals[1], arith.ExtUIOp(i32t(), ieq(key, thr)).result)]
    cgt, ceq = floop(t_lo, t_hi, [ci32(0), ci32(0)], count)
    eg, tg = _block_scan(cgt, A, lds, L_TSC)
    ee, te = _block_scan(ceq, A, lds, L_TSC)
    with when(ieq(tid, 0)):
        st_i32(ws, iadd(LAY["BCNT"], imul(A.bid, 8)), tg)
        st_i32(ws, iadd(LAY["BCNT"], iadd(imul(A.bid, 8), 4)), te)
    _sync(ctx, A, 2 + len(RADIX))
    # the blocks before this one: keys above / equal to the threshold

    def before(j, vals):
        return [iadd(vals[0], ld_i32(ws, iadd(LAY["BCNT"], imul(j, 8)))),
                iadd(vals[1], ld_i32(ws, iadd(LAY["BCNT"], iadd(imul(j, 8), 4))))]
    pg, pe_ = floop(tid, A.bid, [ci32(0), ci32(0)], before, step=THREADS)
    _, gb = _block_scan(pg, A, lds, L_TSC)
    _, eb = _block_scan(pe_, A, lds, L_TSC)
    be = iadd(eb, ee)                                   # equal keys before this thread's sub-chunk
    take_eq = imin(imax(isub(need, be), 0), ceq)
    bs, _ = _block_scan(iadd(cgt, take_eq), A, lds, L_TSC)
    ps0 = iadd(iadd(gb, imin(need, eb)), bs)

    def emit(i, vals):
        ps, pe = vals
        key = key_at(i)
        gt = arith.CmpIOp(arith.CmpIPredicate.ugt, key, thr).result
        eq = ieq(key, thr)
        take = bor(gt, band(eq, ilt(pe, need)))
        with when(take):
            st_i32(ws, iadd(LAY["SEL"], imul(ps, 4)), i)
        return [iadd(ps, arith.ExtUIOp(i32t(), take).result), iadd(pe, arith.ExtUIOp(i32t(), eq).result)]
    floop(t_lo, t_hi, [ps0, be], emit)


def _v4f32t(): return ir.VectorType.get([4], f32t())
def _v4i16t(): return ir.VectorType.get([4], i16t())


def _vec4(vals):
    vec = llvm.UndefOp(_v4f32t()).result
    for i, x in enumerate(vals):
        vec = llvm.InsertElementOp(vec, raw(x), ci32(i)).result
    return vec


def _zero4():
    return _vec4([cf32(0.0)] * 4)


def _ext4(vec):
    return [llvm.ExtractElementOp(vec, ci32(i)).result for i in range(4)]


def _v4bf16_of(w0, w1):
    """Two i32 words (four bf16, memory order) -> an MFMA bf16 x 4 operand."""
    lo = arith.ExtUIOp(i64t(), raw(w0)).result
    hi = arith.ShLIOp(arith.ExtUIOp(i64t(), raw(w1)).result, ci64(32)).result
    return llvm.BitcastOp(_v4i16t(), arith.OrIOp(lo, hi).result).result


def _lds_v4bf16(lds, off):
    vec = llvm.LoadOp(ir.VectorType.get([2], i32t()), _lptr(lds, off), alignment=8).result
    return _v4bf16_of(llvm.ExtractElementOp(vec, ci32(0)).result, llvm.ExtractElementOp(vec, ci32(1)).result)


def _pack_v4bf16(vals):
    return _v4bf16_of(pack_bf16x2(vals[0], vals[1]), pack_bf16x2(vals[2], vals[3]))


def _p_parts(ps):
    """P as bf16 MFMA operands: one part rounded (P_FMT bf16), or an exact hi / mid / lo split (fp32)."""
    if P_FMT == "bf16":
        return [[bf16_rne(x) for x in ps]]
    hi = [bf16_rne(x) for x in ps]
    r1 = [fsub(x, h) for x, h in zip(ps, hi)]
    mid = [bf16_rne(x) for x in r1]
    lo = [bf16_rne(fsub(x, m)) for x, m in zip(r1, mid)]
    return [hi, mid, lo]


def _mfma(a_op, b_op, c_v4):
    return rocdl.mfma_f32_16x16x16bf16_1k(_v4f32t(), [a_op, b_op, c_v4, 0, 0, 0])


def _phase_attend(A, lds, pos, n_win, n_cmp, use_sel, n_ent, ctx_seq, ctx):
    """Split decode attention: task (split s, head group g) takes the slice [s*c, min((s+1)*c, L)) of each
    segment (window rows, then the compressed entries; c = ceil(L / SPLITS)) in tiles of CK keys; per tile
    m = max(m, tile max), p = exp(s - m), l = l*alpha + sum p, acc = acc*alpha + round(p) . V. Per split and
    head: (m, l, acc) in the scratch."""
    ws = A["ws"]
    tid = A.tid
    rh = idiv(tid, 16)
    part = irem(tid, 16)
    col = irem(A.lane, 16)
    qd = idiv(A.lane, 16)
    krow_d = idiv(tid, 8)
    grp = irem(tid, 8)
    n_all = iadd(n_win, n_cmp)                           # the key list: window rows, then compressed entries
    cper = idiv(iadd(n_all, SPLITS - 1), SPLITS)          # keys per split
    with forr(A.bid, SPLITS * NHG, A.nb) as task:
        sp = idiv(task, NHG)
        hg = irem(task, NHG)
        qhead = iadd(imul(hg, 16), rh)
        # the split's keys: the slice [lo, lo + n_key) of the key list, walked in CK-key tiles
        lo = imin(imul(sp, cper), n_all)
        n_key = isub(imin(iadd(lo, cper), n_all), lo)
        n_tiles = idiv(iadd(n_key, CK - 1), CK)

        def tile_fetch(k):
            """Tile k's raw record words for this thread (row krow_d, group grp) -- loaded before they are needed."""
            t0 = imul(k, CK)
            jj = iadd(t0, krow_d)
            valid = ilt(jj, n_key)
            jg = iadd(lo, imin(jj, imax(isub(n_key, 1), 0)))     # this row's key in the list (clamped)
            in_m = ilt(jg, n_win)
            wpos = sel(in_m, iadd(isub(pos, isub(n_win, 1)), jg), ci32(0))
            sblk = _blk(A["c_swa_bt"], idiv(wpos, SWA_EPB))
            swa_row = _cache_at(A["c_swa"], A["c_swa_st"], sblk, imul(irem(wpos, SWA_EPB), REC_DATA))
            swa_sc = _cache_at(A["c_swa"], A["c_swa_st"], sblk,
                               iadd(SWA_EPB * REC_DATA, imul(irem(wpos, SWA_EPB), REC_SC)))
            if HAS_CMP:
                cj = sel(in_m, ci32(0), isub(jg, n_win))
                if HAS_IDX:
                    ent = sel(use_sel, ld_i32(ws, iadd(LAY["SEL"], imul(imin(cj, INDEX_TOPK - 1), 4))), cj)
                else:
                    ent = cj
                ent = imin(imax(ent, 0), imax(isub(n_ent, 1), 0))
                cblk = _blk(A["c_cmp_bt"], idiv(ent, CMP_EPB))
                cmp_row = _cache_at(A["c_cmp"], A["c_cmp_st"], cblk, imul(irem(ent, CMP_EPB), REC_DATA))
                cmp_sc = _cache_at(A["c_cmp"], A["c_cmp_st"], cblk,
                                   iadd(CMP_EPB * REC_DATA, imul(irem(ent, CMP_EPB), REC_SC)))
                rowp = sel(in_m, swa_row, cmp_row)
                scp = sel(in_m, swa_sc, cmp_sc)
            else:
                rowp, scp = swa_row, swa_sc
            is_nope = ilt(grp, NOPE // 64)
            wa = [ld_i64(rowp, iadd(imul(grp, 64), q * 8)) for q in range(8)]          # nope bytes / rope half 1
            wb = [ld_i64(rowp, sel(is_nope, iadd(imul(grp, 64), q * 8), ci32(NOPE + 64 + q * 8))) for q in range(8)]
            sb = ld_u8(scp, idiv(imul(imin(grp, NOPE // 64 - 1), 64), QUANT_BLOCK))
            return (valid, in_m, sb, wa, wb)

        pre = tile_fetch(ci32(0))                       # tile 0's records load while the q head is prepared

        # q head: weightless RMSNorm (16 lanes x 32 dims), RoPE on the rope dims, bf16 -> LDS
        qb = iadd(LAY["HEADS"], imul(iadd(imul(qhead, HEAD_DIM), imul(part, 32)), 4))
        xq = []
        for v in range(8):
            xq += ld_f32x4(ws, iadd(qb, 16 * v))
        ssq = cf32(0.0)
        for k in range(16):
            ssq = fma(xq[2 * k + 1], xq[2 * k + 1], fma(xq[2 * k], xq[2 * k], ssq))
        for o in (1, 2, 4, 8):
            ssq = fadd(ssq, shfl_xor(ssq, A.lane, o))
        rsq = rsqrt(fadd(fmul(ssq, 1.0 / HEAD_DIM), EPS))
        is_rope = ige(imul(part, 32), NOPE)                 # a lane's 32 dims are all nope or all rope
        ri = imax(isub(imul(part, 16), NOPE // 2), 0)
        cbase = ladd(lmul(l64(pos), ROPE_DIM * 4), l64(imul(ri, 4)))
        cs_, sn_ = [], []
        for v in range(4):
            cs_ += ld_f32x4(A["w_cs"], ladd(cbase, l64(16 * v)))
            sn_ += ld_f32x4(A["w_cs"], ladd(cbase, l64(ROPE_DIM * 2 + 16 * v)))
        for k in range(16):
            v0, v1 = fmul(xq[2 * k], rsq), fmul(xq[2 * k + 1], rsq)
            r0 = fsub(fmul(v0, cs_[k]), fmul(v1, sn_[k]))
            r1 = fadd(fmul(v1, cs_[k]), fmul(v0, sn_[k]))
            dd = iadd(imul(part, 32), 2 * k)
            lds_st_i32(lds, iadd(iadd(L_Q, imul(rh, QROW)), imul(dd, 2)),
                       pack_bf16x2(bf16_rne(sel(is_rope, r0, v0)), bf16_rne(sel(is_rope, r1, v1))))
        barrier()

        def tile(k, vals, fetched):
            m_i, l_i = vals[0], vals[1]
            accs = list(vals[2:])
            t0 = imul(k, CK)
            valid, in_m, sb, wa, wb = fetched
            krow = iadd(L_K, imul(krow_d, QROW))
            is_nope = ilt(grp, NOPE // 64)
            with when(is_nope):
                scale = exp2i(isub(sb, 127))
                for q in range(8):
                    kb8 = bytes8(wa[q])
                    vals8 = []
                    for byte in kb8:
                        vw = fp8_read(byte, SWA_FMT)
                        v = sel(in_m, vw, fp8_read(byte, CMP_FMT)) if HAS_CMP else vw
                        vals8.append(sel(valid, fmul(v, scale), cf32(0.0)))
                    for kb in range(4):
                        lds_st_i32(lds, iadd(krow, iadd(imul(grp, 128), q * 16 + kb * 4)),
                                   pack_bf16x2(vals8[2 * kb], vals8[2 * kb + 1]))
            with when(bnot(is_nope)):
                for q in range(16):
                    word = sel(valid, wa[q] if q < 8 else wb[q - 8], ci64(0))
                    lo32 = arith.TruncIOp(i32t(), word).result
                    hi32 = arith.TruncIOp(i32t(), arith.ShRUIOp(word, ci64(32)).result).result

                    def fix(w32):
                        if not NAN_KEYS_ZERO:
                            return w32
                        lo = iand(w32, 0xFFFF)
                        hi = ishr(w32, 16)
                        nan_lo = band(ieq(iand(lo, 0x7F80), 0x7F80), ine(iand(lo, 0x7F), 0))
                        nan_hi = band(ieq(iand(hi, 0x7F80), 0x7F80), ine(iand(hi, 0x7F), 0))
                        return ior(sel(nan_lo, ci32(0), lo), ishl(sel(nan_hi, ci32(0), hi), 16))
                    ko = iadd(krow, NOPE * 2 + q * 8)
                    lds_st_i32(lds, ko, fix(lo32))
                    lds_st_i32(lds, iadd(ko, 4), fix(hi32))
            barrier()
            # S^T = K . Q^T on the MFMA (A = 16 keys x 16 dims, B = 16 dims x 16 heads): wave w takes the keys
            # [16 (w & 1), +16) over the dims [256 (w >> 1), +256); the two dim halves are added through LDS
            # (fixed order, so every wave holds the same scores: lane = head col, keys 4 qd + v of each block)
            kb_ = iand(A.wave, 1)
            kh_ = ishr(A.wave, 1)
            arow = iadd(L_K, imul(iadd(imul(kb_, 16), col), QROW))
            brow = iadd(L_Q, imul(col, QROW))
            chains = [_zero4(), _zero4()]
            for st in range(HEAD_DIM // 32):
                o = iadd(imul(iadd(imul(kh_, HEAD_DIM // 2), st * 16 + 0), 2), imul(qd, 8))
                av = _lds_v4bf16(lds, iadd(arow, o))
                bv = _lds_v4bf16(lds, iadd(brow, o))
                chains[st % 2] = _mfma(av, bv, chains[st % 2])
            part4 = _ext4(arith.AddFOp(chains[0], chains[1]).result)
            spo = iadd(L_SP, imul(iadd(imul(A.wave, WAVE), A.lane), 16))
            for i in range(4):
                lds_st_f32(lds, iadd(spo, 4 * i), part4[i])
            barrier()
            S, okp = [], []
            for kb in range(2):
                lo4 = [lds_ld_f32(lds, iadd(L_SP + kb * WAVE * 16 + 4 * i, imul(A.lane, 16))) for i in range(4)]
                hi4 = [lds_ld_f32(lds, iadd(L_SP + (2 + kb) * WAVE * 16 + 4 * i, imul(A.lane, 16))) for i in range(4)]
                for i in range(4):
                    kk = iadd(t0, iadd(kb * 16 + i, imul(qd, 4)))
                    ok = ilt(kk, n_key)
                    okp.append(ok)
                    S.append(sel(ok, fmul(fadd(lo4[i], hi4[i]), SCALE), cf32(NEG_LARGE)))
            mt = S[0]
            for x in S[1:]:
                mt = fmax(mt, x)
            for o in (16, 32):
                mt = fmax(mt, shfl_xor(mt, A.lane, o))
            m_new = fmax(m_i, mt)
            alpha = fexp(fsub(m_i, m_new))
            P = [sel(okp[i], fexp(fsub(S[i], m_new)), cf32(0.0)) for i in range(8)]
            ps = P[0]
            for x in P[1:]:
                ps = fadd(ps, x)
            for o in (16, 32):
                ps = fadd(ps, shfl_xor(ps, A.lane, o))
            l_new = fma(l_i, alpha, ps)
            # O^T += V^T . P on the MFMA (A = 16 dims x 16 keys, B = 16 keys x 16 heads): wave w owns the dims
            # [128 w, +128); dim block j of lane col is dim 128 w + 8 col + j (contiguous 16-byte row reads)
            av4 = _vec4([alpha] * 4)
            accs = [arith.MulFOp(x, av4).result for x in accs]
            for kb in range(2):
                pops = [_pack_v4bf16(prt) for prt in _p_parts(P[4 * kb: 4 * kb + 4])]
                rows = []
                for i in range(4):
                    ro = iadd(iadd(L_K, imul(iadd(kb * 16 + i, imul(qd, 4)), QROW)),
                              iadd(imul(A.wave, 256), imul(col, 16)))
                    rows.append(lds_ld_i32x4(lds, ro))
                for j in range(8):
                    sel_ = ci32(0x05040100 if j % 2 == 0 else 0x07060302)
                    w0 = raw(rocdl.perm_b32(rows[1][j // 2], rows[0][j // 2], sel_))
                    w1 = raw(rocdl.perm_b32(rows[3][j // 2], rows[2][j // 2], sel_))
                    vop = _v4bf16_of(w0, w1)
                    for po in pops:
                        accs[j] = _mfma(vop, po, accs[j])
            barrier()
            return [m_new, l_new] + accs

        res = tile(ci32(0), [cf32(NEG_LARGE), cf32(0.0)] + [_zero4()] * 8, pre)   # empty tile 0: a no-op
        res = floop(1, n_tiles, res, lambda k, v: tile(k, v, tile_fetch(k)))
        m_i, l_i, accs = res[0], res[1], res[2:]
        # this lane: head hg*16 + col, dims 128 w + 32 qd + (8 v + j) = accs[j][v]
        head = iadd(imul(hg, 16), col)
        with when(band(ieq(A.wave, 0), ieq(qd, 0))):
            st_f32(ws, iadd(LAY["PM"], imul(iadd(imul(sp, N_HEADS), head), 4)), m_i)
            st_f32(ws, iadd(LAY["PL"], imul(iadd(imul(sp, N_HEADS), head), 4)), l_i)
        ob = iadd(LAY["PACC"], imul(iadd(imul(iadd(imul(sp, N_HEADS), head), HEAD_DIM),
                                         iadd(imul(A.wave, 128), imul(qd, 32))), 4))
        ex = [_ext4(x) for x in accs]
        for v in range(4):
            for j in range(8):
                st_f32(ws, iadd(ob, (8 * v + j) * 4), ex[j][v])
        # arrival: the last of the SPLITS tasks of head group hg (counter = seq * SPLITS after this launch)
        d.drain()
        barrier()
        with when(ieq(tid, 0)):
            d.fence_release(d.AGENT)
            old = d.atomic_add_u64(d.addr(A["flags"], lmul(l64(iadd(COUNTER_AT, hg)), 8)), d.c_i64(1), scope=d.AGENT)
            last = d._cmp(arith.CmpIPredicate.eq, arith.AddIOp(old, d.c_i64(1)).result,
                          arith.MulIOp(d.as_i64(ctx_seq), d.c_i64(SPLITS)).result)
            lds_st_i32(lds, L_RED + 32, arith.ExtUIOp(i32t(), last).result)
        barrier()
        # enough blocks for one task each: every split task of the group waits for the group's arrivals and merges
        # its own slice; else the last arrival merges the whole group (a block may hold several tasks)
        par = ige(A.nb, SPLITS * NHG)
        with when(par):
            with when(ieq(tid, 0)):
                want = arith.MulIOp(d.as_i64(ctx_seq), d.c_i64(SPLITS)).result
                _, ok = d.wait_until(d.addr(A["flags"], lmul(l64(iadd(COUNTER_AT, hg)), 8)),
                                     lambda w_: d._cmp(arith.CmpIPredicate.uge, w_, want), deadline=ctx.deadline,
                                     region=ctx.region, scope=d.AGENT, direct=True)
                if getattr(ctx, "standalone", False):
                    with d.when(d.not_(ok)):
                        d.abort_launch()
                else:
                    d.report_unless(ok, region=ctx.region, peer_regions=ctx.peers, rank=ctx.rank, site=S.SITE_SCRATCH)
                d.fence_acquire(d.AGENT)
                d.fence_release(d.WORKGROUP)
            barrier()
            d.fence_acquire(d.WORKGROUP)
            _combine_slice(A, hg, sp, pos)
        with when(band(bnot(par), ine(lds_ld_i32(lds, L_RED + 32), 0))):
            d.fence_acquire(d.AGENT)
            _combine_group(A, hg, pos)
        barrier()


def ld_f32x4(base, off):
    vec = llvm.LoadOp(ir.VectorType.get([4], f32t()), d._ptr(gaddr(base, off)), alignment=16).result
    return [llvm.ExtractElementOp(vec, ci32(i)).result for i in range(4)]


COMBINE_CHUNK = 8                # splits whose partial rows are loaded together in the combine


def _merge_unit(A, h, d0, pos):
    """Head h, dims d0 .. d0+7: the splits merged with the sink (every split's loads issued together, merged in
    split order), inverse RoPE of the rope dims, bf16 -> ATT."""
    ws = A["ws"]
    sink = ld_f32(A["w_sink"], imul(h, 4))
    ms = [ld_f32(ws, iadd(LAY["PM"] + 4 * c * N_HEADS, imul(h, 4))) for c in range(SPLITS)]
    ls = [ld_f32(ws, iadd(LAY["PL"] + 4 * c * N_HEADS, imul(h, 4))) for c in range(SPLITS)]
    big = cf32(NEG_LARGE)
    for m in ms:
        big = fmax(big, m)
    big = fmax(big, sink)
    num = [cf32(0.0)] * 8
    den = cf32(0.0)
    for c0 in range(0, SPLITS, COMBINE_CHUNK):
        rows = []
        for c in range(c0, min(c0 + COMBINE_CHUNK, SPLITS)):
            ob = iadd(LAY["PACC"] + 4 * c * N_HEADS * HEAD_DIM, imul(iadd(imul(h, HEAD_DIM), d0), 4))
            rows.append((c, ld_f32x4(ws, ob) + ld_f32x4(ws, iadd(ob, 16))))
        for c, v in rows:
            e = fexp(fsub(ms[c], big))
            num = [fma(e, v[i], num[i]) for i in range(8)]
            den = fma(e, ls[c], den)
    den = fmax(fadd(den, fexp(fsub(sink, big))), 1e-30)
    o = [fdiv(x, den) for x in num]
    is_rope = ige(d0, NOPE)
    ob = iadd(LAY["ATT"], imul(iadd(imul(h, HEAD_DIM), d0), 4))
    for j in range(4):
        r0, r1 = _rope_pair(o[2 * j], o[2 * j + 1], A["w_cs"], pos,
                            ishr(imax(isub(iadd(d0, 2 * j), NOPE), 0), 1), inverse=True)
        st_f32(ws, iadd(ob, 8 * j), bf16_rne(sel(is_rope, r0, o[2 * j])))
        st_f32(ws, iadd(ob, 8 * j + 4), bf16_rne(sel(is_rope, r1, o[2 * j + 1])))


def _combine_slice(A, hg, sp, pos):
    """Split task sp of head group hg merges units [sp * cu, (sp + 1) * cu) of the group's 16 heads x HEAD_DIM / 8
    eight-dim units (one per thread)."""
    units = 16 * (HEAD_DIM // 8)
    cu = -(-units // SPLITS)
    with forr(A.tid, cu, THREADS) as t:
        u = iadd(imul(sp, cu), t)
        with when(ilt(u, units)):
            _merge_unit(A, iadd(imul(hg, 16), idiv(u, HEAD_DIM // 8)), imul(irem(u, HEAD_DIM // 8), 8), pos)


def _combine_group(A, hg, pos):
    """Head group hg (run by its last split task): wave w merges heads hg*16 + w, + NW, ... (lane: 8 dims) --
    the splits merged with the sink (every split's loads issued together, merged in split order), inverse RoPE
    of the rope dims, bf16."""
    ws = A["ws"]
    d0 = imul(A.lane, 8)
    with forr(A.wave, 16, NW) as hh:
        h = iadd(imul(hg, 16), hh)
        sink = ld_f32(A["w_sink"], imul(h, 4))
        ms = [ld_f32(ws, iadd(LAY["PM"] + 4 * c * N_HEADS, imul(h, 4))) for c in range(SPLITS)]
        ls = [ld_f32(ws, iadd(LAY["PL"] + 4 * c * N_HEADS, imul(h, 4))) for c in range(SPLITS)]
        big = cf32(NEG_LARGE)
        for m in ms:
            big = fmax(big, m)
        big = fmax(big, sink)
        num = [cf32(0.0)] * 8
        den = cf32(0.0)
        for c0 in range(0, SPLITS, COMBINE_CHUNK):
            rows = []
            for c in range(c0, min(c0 + COMBINE_CHUNK, SPLITS)):
                ob = iadd(LAY["PACC"] + 4 * c * N_HEADS * HEAD_DIM, imul(iadd(imul(h, HEAD_DIM), d0), 4))
                rows.append((c, ld_f32x4(ws, ob) + ld_f32x4(ws, iadd(ob, 16))))
            for c, v in rows:
                e = fexp(fsub(ms[c], big))
                num = [fma(e, v[i], num[i]) for i in range(8)]
                den = fma(e, ls[c], den)
        den = fmax(fadd(den, fexp(fsub(sink, big))), 1e-30)
        o = [fdiv(x, den) for x in num]
        is_rope = ige(d0, NOPE)
        ob = iadd(LAY["ATT"], imul(iadd(imul(h, HEAD_DIM), d0), 4))
        for j in range(4):
            r0, r1 = _rope_pair(o[2 * j], o[2 * j + 1], A["w_cs"], pos,
                                ishr(imax(isub(iadd(d0, 2 * j), NOPE), 0), 1), inverse=True)
            st_f32(ws, iadd(ob, 8 * j), bf16_rne(sel(is_rope, r0, o[2 * j])))
            st_f32(ws, iadd(ob, 8 * j + 4), bf16_rne(sel(is_rope, r1, o[2 * j + 1])))


OA_PREF = 2                      # o_a rows per wave whose weights are loaded before the attention barrier
OB_PREF = 4                      # o_b rows per wave whose weights are loaded before the o_a barrier


def _oa_load(A, n):
    kb = OA_K // 128
    out = []
    for s in range(OA_K // 512):
        k0 = iadd(imul(A.lane, 8), s * 512)
        out.append((ld_i64(A["w_oa"], iadd(imul(n, W_OA_RS), k0)),
                    ld_f32(A["w_oa_s"], imul(iadd(imul(idiv(n, 128), kb), idiv(k0, 128)), 4))))
    return out


def _ob_load(A, n):
    return _gemv_fp8_load(A, A["w_ob"], A["w_ob_s"], n, OB_K, OB_PRESHUFFLE, W_OB_RS)


def _prefetch(A, n_rows, count, load):
    """The weights of this wave's first ``count`` rows (n = gw + r * tw; a clamped row past the end)."""
    out = []
    for r in range(count):
        n = iadd(A.gw, imul(A.tw, r))
        ok = ilt(n, n_rows)
        nc = sel(ok, n, ci32(0))
        out.append((nc, ok, load(nc)))
    return out


def _phase_oa(A, lds, pre):
    """Grouped o_a: z[n] = sum_k att[g*OA_K + k] * bf16(wo_a[n, k] * scale), g = n // O_LORA -> bf16 (att staged
    in LDS once per block; the first OA_PREF rows' weights were loaded before the barrier)."""
    ws = A["ws"]
    natt = N_HEADS * HEAD_DIM
    if OA_ATT_LDS:
        with forr(imul(A.tid, 4), natt, THREADS * 4) as i:
            v = ld_f32x4(ws, iadd(LAY["ATT"], imul(i, 4)))
            o = iadd(L_ATT, imul(i, 2))
            lds_st_i32(lds, o, pack_bf16x2(v[0], v[1]))
            lds_st_i32(lds, iadd(o, 4), pack_bf16x2(v[2], v[3]))
        barrier()

    def fin_oa(n, ld_, ok):
        g = idiv(n, O_LORA)
        acc = cf32(0.0)
        for s, (word, wsc) in enumerate(ld_):
            k0 = iadd(imul(A.lane, 8), s * 512)
            ai = iadd(imul(g, OA_K), k0)
            if OA_ATT_LDS:
                xs = []
                for w32 in lds_ld_i32x4(lds, iadd(L_ATT, imul(ai, 2))):
                    xs += [bf16lo(w32), bf16hi(w32)]
            else:
                ab = iadd(LAY["ATT"], imul(ai, 4))
                xs = ld_f32x4(ws, ab) + ld_f32x4(ws, iadd(ab, 16))
            acc = fadd(acc, _dot8(xs, [bf16_rne(fmul(v, wsc)) for v in fnuz8(word)]))
        acc = wave_sum(acc, A.lane)
        with when(band(ok, ieq(A.lane, 0))):
            st_f32(ws, iadd(LAY["Z"], imul(n, 4)), bf16_rne(acc))
    for nc, ok, ld_ in pre:
        fin_oa(nc, ld_, ok)
    _rows(A, OA_ROWS, lambda n: _oa_load(A, n), fin_oa, gw=iadd(A.gw, imul(A.tw, len(pre))))


def lds_ld_f32x4(base, off):
    vec = llvm.LoadOp(ir.VectorType.get([4], f32t()), _lptr(base, off), alignment=16).result
    return [llvm.ExtractElementOp(vec, ci32(i)).result for i in range(4)]


def _phase_ob(A, pre):
    """o_b (fp8 block-scaled, act quant of z) -> this rank's bf16 partial."""
    ws = A["ws"]
    qs, sas = [], []
    for s in range(OB_K // 512):
        k0 = iadd(imul(A.lane, 8), s * 512)
        xs = [ld_f32(ws, iadd(LAY["Z"], imul(iadd(k0, i), 4))) for i in range(8)]
        q, sa = _act_quant8(xs, A.lane, ACT_EPS)
        qs.append(q)
        sas.append(sa)
    def fin_ob(n, ld_, ok):
        acc = _gemv_fp8_finish(A, ld_, qs, sas)
        with when(band(ok, ieq(A.lane, 0))):
            st_i16(A["out"], imul(n, 2), bf16_bits(acc))
    for nc, ok, ld_ in pre:
        fin_ob(nc, ld_, ok)
    _rows(A, HIDDEN, lambda n: _ob_load(A, n), fin_ob, gw=iadd(A.gw, imul(A.tw, len(pre))))


# ============================================================================== the stage

ARG_NAMES = ("x", "positions", "out", "w_qkv", "w_qkv_s", "w_qnorm", "w_kvnorm", "w_qb", "w_qb_s", "w_oa",
             "w_oa_s", "w_ob", "w_ob_s", "w_sink", "w_cs", "w_cmp", "w_cape", "w_cnorm", "w_icmp", "w_iape",
             "w_inorm", "w_iqb", "w_iqb_s", "w_iw", "c_swa", "c_swa_bt", "c_swa_st", "c_cmp", "c_cmp_bt",
             "c_cmp_st", "c_ik", "c_ik_bt", "c_ik_st", "c_cst", "c_cst_bt", "c_cst_st", "c_ist", "c_ist_bt",
             "c_ist_st", "ws", "flags")


def stage_sparse_latent_attn(ctx, io, *, tid, bid, n_blocks, port_x, port_positions, port_out, w_qkv, w_qkv_s,
                             w_qnorm, w_kvnorm, w_qb, w_qb_s, w_oa, w_oa_s, w_ob, w_ob_s, w_sink, w_cs, c_swa,
                             c_swa_bt, c_swa_st, ws, flags, w_cmp=None, w_cape=None, w_cnorm=None, w_icmp=None,
                             w_iape=None, w_inorm=None, w_iqb=None, w_iqb_s=None, w_iw=None, c_cmp=None,
                             c_cmp_bt=None, c_cmp_st=None, c_ik=None, c_ik_bt=None, c_ik_st=None, c_cst=None,
                             c_cst_bt=None, c_cst_st=None, c_ist=None, c_ist_bt=None, c_ist_st=None, width=WIDTH,
                             bt_row_strides=None, q_per_req=1):
    """Emit the stage for one rank. ``port_x`` (bf16 [width, HIDDEN]) / ``port_positions`` (int64 [width]):
    input addresses; ``port_out``: this rank's bf16 [width, HIDDEN] output (the partial before the all-reduce
    when TP > 1); ``w_*``: weight addresses; ``c_*``: cache base, int32 block table (``*_bt``; decode row r reads
    its row r) and page stride in bytes (``*_st``); ``ws`` / ``flags``: the stage scratch (``ws_bytes`` /
    ``flags_bytes(width)``); ``ctx`` has the launch epoch ``seq`` and the wait deadline (the layer kernel's ``Ctx``
    or ``mk_runtime.scratch.StandaloneCtx``). ``width`` (a Python int, one build per width): the rows
    (decode: one request each; verify: R * ``q_per_req`` token rows). ``bt_row_strides`` (width > 1 only):
    {``c_swa_bt`` / ``c_cmp_bt`` / ``c_cst_bt`` / ``c_ik_bt`` / ``c_ist_bt`` (those the variant reads, ``BT_ARGS``):
    the table's row stride in int32 elements, a Python int or an IR value}. ``q_per_req`` (a Python int, default 1): Q > 1 runs a chain verify step, ``width``
    = R * Q token rows, row i reading block-table row i // Q (see the module docstring)."""
    if ctx is None or not hasattr(ctx, "seq"):
        raise ValueError("sparse_latent_attn needs a ctx with the launch epoch (its phases post completion flags)")
    if not isinstance(width, int) or isinstance(width, bool) or width < 1:
        raise ValueError(f"sparse_latent_attn: width {width!r} must be a Python int >= 1 (one build per width)")
    if not isinstance(q_per_req, int) or isinstance(q_per_req, bool) or q_per_req < 1 or width % q_per_req:
        raise ValueError(f"sparse_latent_attn: q_per_req {q_per_req!r} must be a Python int >= 1 dividing the width "
                         f"{width} (R requests x Q token rows)")
    if width > 1:
        missing = [k for k in BT_ARGS if (bt_row_strides or {}).get(k) is None]
        if missing:
            raise ValueError(f"sparse_latent_attn: width {width} reads row r of every block table: bt_row_strides "
                             f"has no row stride for {missing}")
        bad = [k for k in BT_ARGS if isinstance(bt_row_strides[k], int) and
               (isinstance(bt_row_strides[k], bool) or bt_row_strides[k] < 1)]
        if bad:
            raise ValueError(f"sparse_latent_attn: bt_row_strides {[(k, bt_row_strides[k]) for k in bad]} must be >= 1")
    args = {"x": port_x, "positions": port_positions, "out": port_out, "w_qkv": w_qkv, "w_qkv_s": w_qkv_s,
            "w_qnorm": w_qnorm, "w_kvnorm": w_kvnorm, "w_qb": w_qb, "w_qb_s": w_qb_s, "w_oa": w_oa,
            "w_oa_s": w_oa_s, "w_ob": w_ob, "w_ob_s": w_ob_s, "w_sink": w_sink, "w_cs": w_cs, "w_cmp": w_cmp,
            "w_cape": w_cape, "w_cnorm": w_cnorm, "w_icmp": w_icmp, "w_iape": w_iape, "w_inorm": w_inorm,
            "w_iqb": w_iqb, "w_iqb_s": w_iqb_s, "w_iw": w_iw, "c_swa": c_swa, "c_swa_bt": c_swa_bt,
            "c_swa_st": c_swa_st, "c_cmp": c_cmp, "c_cmp_bt": c_cmp_bt, "c_cmp_st": c_cmp_st, "c_ik": c_ik,
            "c_ik_bt": c_ik_bt, "c_ik_st": c_ik_st, "c_cst": c_cst, "c_cst_bt": c_cst_bt, "c_cst_st": c_cst_st,
            "c_ist": c_ist, "c_ist_bt": c_ist_bt, "c_ist_st": c_ist_st, "ws": ws, "flags": flags}
    A = _A(tid, bid, n_blocks, args)
    lds = lds_alloc(LDS_BYTES)
    if width == 1:
        _stage_row(ctx, A, lds)                  # the width-1 build: row-0 addresses, no row loop
        return
    with forr(0, width) as r:                    # one row after the other (see the module docstring)
        _stage_row(ctx, A.at_row(r, bt_row_strides, q_per_req), lds)


def _stage_row(ctx, A, lds):
    """The phase sequence of one decode row (``A``: that row's addresses)."""
    pos = d.as_i32(ld_i64(A["positions"], 0))
    n_win = imin(iadd(pos, 1), WINDOW)
    if HAS_CMP:
        n_ent = idiv(iadd(pos, 1), RATIO)
        gend = ieq(irem(iadd(pos, 1), RATIO), 0)
    else:
        n_ent = gend = None
    if HAS_IDX:
        use_sel = igt(n_ent, INDEX_TOPK)
        n_cmp = imin(n_ent, INDEX_TOPK)
    else:
        use_sel = None
        n_cmp = n_ent if HAS_CMP else ci32(0)

    # P0: projections
    _phase_proj(A)
    _sync(ctx, A, 0)
    # P1: the window record, the compressor state rows, (group end) the compressed entry and index key -- one
    # block each; wq_b (+ the indexer's) over the fp8 q latent each wave quantises itself
    ntask = 1 + (1 if HAS_CMP else 0) + (1 if HAS_IDX else 0)
    with forr(A.bid, ntask, A.nb) as t:
        with when(ieq(t, 0)):
            _task_kv(A, lds, pos)
        if HAS_CMP:
            with when(ieq(t, 1)):
                _task_state(A, pos, "main")
                with when(gend):
                    _task_main_entry(A, lds, pos, n_ent)
        if HAS_IDX:
            with when(ieq(t, 2)):
                _task_state(A, pos, "index")
                with when(gend):
                    _task_index_entry(A, pos, n_ent)
    if HAS_IDX:                  # the grid top-k's histograms (added to from the scores phase on)
        with forr(iadd(imul(A.bid, THREADS), A.tid), 3 * 2048, imul(A.nb, THREADS)) as i:
            st_i32(A["ws"], iadd(LAY["HIST"], imul(i, 4)), 0)
    skipb = sel(igt(A.nb, ntask), ci32(ntask), ci32(0))     # the task blocks take no wq_b rows (enough blocks)
    with when(ige(A.bid, skipb)):
        _phase_qb(A, skipb)
    _sync(ctx, A, 1)
    # P2 / P3: indexer scores and top-k (only with more entries than INDEX_TOPK)
    if HAS_IDX:
        with when(use_sel):          # use_sel depends on the position only: the same branch in every block
            _phase_scores(A, lds, n_ent, pos)
            _sync(ctx, A, 2)
            small = ile(n_ent, LDS_KEYS)                  # uniform over the grid (n_ent: the position's)
            with when(small):
                with when(ieq(A.bid, isub(A.nb, 1))):
                    _lds_topk(A, lds, n_ent)
            with when(bnot(small)):
                _grid_topk(ctx, A, lds, n_ent)
            _sync(ctx, A, 3 + len(RADIX))
    # P4: split attention (q heads normed in the task); the last split of a head group combines it
    _phase_attend(A, lds, pos, n_win, n_cmp, use_sel, n_ent, ctx.seq, ctx)
    pre_oa = _prefetch(A, OA_ROWS, OA_PREF, lambda n: _oa_load(A, n))     # weights: no dependence on attention
    _sync(ctx, A, 7)
    # P5: o_a
    _phase_oa(A, lds, pre_oa)
    pre_ob = _prefetch(A, HIDDEN, OB_PREF, lambda n: _ob_load(A, n))
    _sync(ctx, A, 8)
    # P6: o_b -> this rank's output (partial)
    _phase_ob(A, pre_ob)


# --- standalone launcher (mk_stage.py) --------------------------------------

_CACHE = {}


def sparse_latent_attn_launcher(width: int, n_blocks: int, bt_row_strides=None, q_per_req=1):
    """``@flyc.jit`` launcher of a kernel that runs only this device function (``StandaloneCtx``). Arguments are
    device addresses / byte strides in ``ARG_NAMES`` order (0 for one the variant does not use), then ``ctl``
    (a ``mk_runtime.scratch.CTL_BYTES`` control block, zeroed once). ``bt_row_strides`` (width > 1 only:
    ``BT_ARGS`` -> the block table's row stride in int32 elements) is built into the kernel (one build per
    (width, blocks, strides); the strides of a step's tables are fixed by their allocation). ``q_per_req`` > 1:
    a verify step of width / Q requests x Q token rows (one build per Q too)."""
    wd_, nb, q_ = int(width), int(n_blocks), int(q_per_req)
    if q_ < 1 or wd_ % q_:
        raise ValueError(f"sparse_latent_attn: q_per_req {q_per_req!r} must be >= 1 and divide the width {wd_}")
    rs = None
    if wd_ > 1:
        rs = {k: int((bt_row_strides or {}).get(k) or 0) for k in BT_ARGS}
        if any(v < 1 for v in rs.values()):
            raise ValueError(f"sparse_latent_attn: width {wd_} needs every block table's row stride "
                             f"({list(BT_ARGS)}), got {bt_row_strides!r}")
    key = (wd_, nb) if rs is None else (wd_, nb, tuple(rs[k] for k in BT_ARGS))
    if q_ > 1:
        key = key + (("q", q_),)
    if key in _CACHE:
        return _CACHE[key]
    if nb > MAX_BLOCKS:
        raise ValueError(f"sparse_latent_attn: {nb} blocks > MAX_BLOCKS {MAX_BLOCKS}")
    extra = {"width": wd_} if rs is None else {"width": wd_, "bt_row_strides": rs}
    if q_ > 1:
        extra["q_per_req"] = q_

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_sparse_latent_attn(a0: Int64, a1: Int64, a2: Int64, a3: Int64, a4: Int64, a5: Int64, a6: Int64,
                              a7: Int64, a8: Int64, a9: Int64, a10: Int64, a11: Int64, a12: Int64, a13: Int64,
                              a14: Int64, a15: Int64, a16: Int64, a17: Int64, a18: Int64, a19: Int64, a20: Int64,
                              a21: Int64, a22: Int64, a23: Int64, a24: Int64, a25: Int64, a26: Int64, a27: Int64,
                              a28: Int64, a29: Int64, a30: Int64, a31: Int64, a32: Int64, a33: Int64, a34: Int64,
                              a35: Int64, a36: Int64, a37: Int64, a38: Int64, a39: Int64, a40: Int64,
                              a_ctl: Int64):
        tid = fx.thread_idx.x
        v = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21,
             a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40]
        g = dict(zip(ARG_NAMES, v))
        sctx = S.StandaloneCtx(a_ctl, n_blocks=nb, tid=tid)
        kw = {k: g[k] for k in ARG_NAMES[3:]}
        kw.update(extra)
        stage_sparse_latent_attn(sctx, None, tid=tid, bid=fx.block_idx.x, n_blocks=nb, port_x=g["x"],
                                 port_positions=g["positions"], port_out=g["out"], **kw)
        sctx.end()

    @flyc.jit
    def run_sparse_latent_attn(a0: Int64, a1: Int64, a2: Int64, a3: Int64, a4: Int64, a5: Int64, a6: Int64,
                               a7: Int64, a8: Int64, a9: Int64, a10: Int64, a11: Int64, a12: Int64, a13: Int64,
                               a14: Int64, a15: Int64, a16: Int64, a17: Int64, a18: Int64, a19: Int64, a20: Int64,
                               a21: Int64, a22: Int64, a23: Int64, a24: Int64, a25: Int64, a26: Int64, a27: Int64,
                               a28: Int64, a29: Int64, a30: Int64, a31: Int64, a32: Int64, a33: Int64, a34: Int64,
                               a35: Int64, a36: Int64, a37: Int64, a38: Int64, a39: Int64, a40: Int64,
                               a_ctl: Int64, stream: Stream = Stream(None)):
        mk_sparse_latent_attn(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18,
                              a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35,
                              a36, a37, a38, a39, a40, a_ctl).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1),
                                                                     stream=stream)

    run_sparse_latent_attn.func.__name__ = f"mk_sparse_latent_attn_{SELECT}_w{wd_}_b{nb}" + (
        "" if rs is None else "_rs" + "x".join(str(rs[k]) for k in BT_ARGS)) + (f"_q{q_}" if q_ > 1 else "")
    _CACHE[key] = run_sparse_latent_attn
    return run_sparse_latent_attn
