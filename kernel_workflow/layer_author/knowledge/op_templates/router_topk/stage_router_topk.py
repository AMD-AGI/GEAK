"""op template ``router_topk`` -- MoE router (gate GEMV + scoring + (grouped) top-k) as a fused-stage
device function.

Copy this file into ``kernel_src/stage_<id>.py`` and fill it with ``params.py`` (``fill`` renders the
parameter block, renames the device function to ``stage_<id>`` and the ``port_*`` arguments and io
port literals to the stage's port names: the gate requires every ``io`` call to name a real port as a
string literal). Nothing outside that block is meant to be edited for a new shape.

What it computes, per row ``r`` of ``WIDTH`` (``E = N_EXPERTS``, ``K = TOPK``)::

    l[e]      = LOGITS_FMT(LOGIT_MUL * sum_j x[r, j] * gate[e, j])   fp32 accumulation; LOGITS_FMT
                "bf16" rounds, "" and "bf16x3" (an fp32-exact split GEMM in the backend) keep fp32
    s[e]      = softmax(l)[e]  or  sigmoid(l[e])                 (SCORING)
    c[e]      = s[e] + bias[e]                                   (BIAS_FMT; else c = s)
    GROUPED:  group g = experts [g*E/N_GROUP, (g+1)*E/N_GROUP); its score is the sum of its two
              largest c (GROUP_SCORE "top2_sum") or its largest c ("max"); the TOPK_GROUP best groups
              are kept and every other expert's c is -inf
    ids[r]    = the K experts of largest c, equal c -> the lower id (TIE_BREAK "lower_id") or the
                higher one ("higher_id"), or (TIE_ORDER "aiter_lane_rank", plain top-k) the lower aiter
                lane rank (_lane_rank); written in pick order (ID_ORDER "score_desc") or sorted by
                expert id ("expert_asc")
    w[r, k]   = s[ids[r, k]]  (the bias picks, it does not weigh; UNBIAS "fp32_sub": c - bias in fp32)
                / (sum_k w[r, k] + RENORM_EPS)   (RENORMALIZE; RENORM_GUARD: a sum that is not
                                                  > 0 is replaced by 1 first)
                * ROUTED_SCALE, stored as W_OUT_FMT

SCORING "sqrtsoftplus" (V-A2): ``s = sqrt(l)`` for ``l > 20``, else ``sqrt(log(1 + exp(l)))`` in fp32 (the
``1 + exp(l)`` add rounded in fp32, as the backend computes it), a NaN score is 0.

SELECTION "table" (V-A2; rendered only then): there is no top-k. Row ``r``'s ids are the ``TOPK``
entries of the integer table ``[vocab, TOPK]`` (TABLE_FMT) at the row's token id (the TID_PORT input,
TID_FMT), in the table's column order (ID_ORDER "table"), and ``w[r, j] = s[ids[r, j]]`` (SCORING
elementwise, no bias), renormalised and scaled as above. Only those ``TOPK`` logits are computed: the
GEMV's slices are the table columns, not the experts.

All arithmetic is fp32; ``topk_weights`` is W_OUT_FMT and ``topk_ids`` int32. The switches that differ
between backends (read them off the backend kernel ``op_spec.native_sources`` names): scoring, whether
the logits are rounded to bf16 before scoring (a bf16 gate GEMM vs an fp32-output one), the gate
weight's type, the bias, the group score (vLLM uses top-2 sum with a bias and max without), whether
the weights are renormalised and scaled, and how a packed-key top-k (aiter) differs from a stable
sort: ties to the higher id, ids sorted ascending, the weight recovered as (s + b) - b.

Parallelism (v4, U4): a row's gate GEMV is split over experts. Task ``t`` of ``WIDTH * SLICES`` is row
``t // SLICES`` and expert slice ``t % SLICES`` (``SLICE_EXPERTS`` consecutive experts), owned by
``bid == t mod n_blocks`` through a grid-stride loop, so the stage is correct for any ``n_blocks >= 1``
and one decode row spreads over ``SLICES`` CUs. A task

1. stages the bf16 row of x in LDS (16-byte pieces, hand-off loads after ``wait_all``);
2. GEMV of its slice: every wave takes a share of the hidden dim (chunks of ``CHUNK`` elements, wave
   ``v`` the chunks ``(s * NW + v) * UNROLL + q``) for all ``SLICE_EXPERTS`` experts; lane ``L`` reads
   ``VEC`` contiguous gate elements per expert per chunk with one 16-byte load (coalesced along the row)
   and the matching x from LDS (software-pipelined: the next step's gate words are in flight during this
   step's FMAs); a reduce-scatter butterfly leaves each expert's wave partial in one lane, the partials
   go to LDS, and thread ``u`` adds expert ``u``'s ``NW`` partials in wave order -- the fp32 dot of the
   template before v4 in another summation order, nothing else -- applies ``LOGIT_MUL``, rounds to
   ``LOGITS_FMT`` and stores the logit to the stage's workspace ``ws`` (agent-coherent);
3. arrives on the row's counter in ``ws`` (wave 0, which stored the slice, drains its stores; lane 0
   does one agent-scope atomic). The last of the row's ``SLICES`` tasks to arrive -- nobody waits for
   another block, so any number of resident blocks makes progress -- resets the counter and does the
   selection in wave 0 alone (no CTA barrier inside): lane ``L`` loads the logits (and bias) of experts
   ``L + 64 i`` (``EPL`` slots) straight from ``ws``. Softmax max / sum are wave all-reduces (DPP over
   16-lane rows, then readlane); the group scores are scanned out of LDS by lane ``g`` and the kept
   groups are those of rank < ``TOPK_GROUP`` (ballot); the top-k is ``K`` rounds of a per-lane best
   followed by a wave max over packed 64-bit (score, id) keys whose order sends an equal score to the
   TIE_BREAK id. Pick ``k`` stays in lane ``k``; with ``expert_asc`` its column is the number of picks
   with a lower id.
4. wave 0's lanes ``k < K`` store pick ``k``; that task publishes row ``r`` of both outputs, once.

``ws`` (``ws_bytes(width)``: fp32 logits ``[width, N_EXPERTS]`` then an i32 counter per row) must be zero
before the first call; every call leaves the counters zero again.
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

# The table selection's parameters (V-A2) are rendered into the block below only when it is on; a top-k
# stage reads these off values (params.TABLE_ORDER).
SELECTION = "topk"              # "table": ids from the token-id table, no top-k
TABLE_FMT = ""                  # the table's element type ("int32" / "int64")
TID_FMT = ""                    # the token-id input's element type ("int32" / "int64")
TID_PORT = ""                   # token-id input port name
TID_HANDOFF = False             # TID_PORT is a hand-off port
TABLE_PATH = ""                 # the table's attribute path on the framework layer
# Rendered into the block only when on (params.SWITCH_ORDER): a picked-weight sum that is not > 0 divides by 1.
RENORM_GUARD = False

# --- parameters (params.py renders this block from op_spec.json) -------------
# Placeholder values: the build always renders this block, so nothing below is a default.
WIDTH = 1                       # rows per call; one build per width
HIDDEN = 1024                   # row length of x and of a gate-weight row
N_EXPERTS = 32                  # experts (gate-weight rows)
TOPK = 2                        # experts picked per row
SCORING = 'softmax'             # "softmax" over experts or elementwise "sigmoid"
LOGITS_FMT = ''                 # round the fp32 logits to this format before scoring; "" = fp32
WEIGHT_FMT = 'bf16'             # gate weight element type: "bf16" or "fp32"
BIAS_FMT = ''                   # score-correction bias type ("" = none): picks experts, not weights
GROUPED = False                 # grouped top-k: keep TOPK_GROUP of N_GROUP groups first
N_GROUP = 1                     # expert groups (1 without GROUPED)
TOPK_GROUP = 1                  # groups kept (1 without GROUPED)
GROUP_SCORE = ''                # "top2_sum" or "max" of a group's biased scores
RENORMALIZE = True              # divide the picked weights by their sum
RENORM_EPS = 0.0                # added to that sum before dividing
ROUTED_SCALE = 1.0              # multiply the weights by this (after RENORMALIZE)
TIE_BREAK = 'lower_id'          # equal scores: "lower_id" or "higher_id" wins
ID_ORDER = 'score_desc'         # "score_desc" (pick order) or "expert_asc" (ids sorted)
UNBIAS = ''                     # "" weight = score; "fp32_sub": fp32(score + bias) - bias
W_OUT_FMT = 'fp32'              # weights output type: "fp32" or "bf16"
X_PORT = 'x'                    # input port name
W_PORT = 'topk_weights'         # weights output port name ([rows, TOPK] of W_OUT_FMT)
ID_PORT = 'topk_ids'            # ids output port name (int32 [rows, TOPK])
X_HANDOFF = True                # X_PORT is a hand-off port (wait + sc1 loads)
W_HANDOFF = True                # W_PORT is a hand-off port (sc1 stores + publish)
ID_HANDOFF = True               # ID_PORT is a hand-off port (sc1 stores + publish)
GATE_PATH = 'gate.weight'       # the gate weight's attribute path on the framework layer
BIAS_PATH = ''                  # the bias's attribute path ("" without BIAS_FMT)
THREADS = 256                   # threads per block, from the skeleton
LOGIT_MUL = 1.0                 # fp32 logits times this before scoring (1.0 = none)
IDS_FIRST = False               # the stage lists ID_PORT before W_PORT: run() returns (ids, weights) instead of (weights, ids)
TIE_ORDER = ''                  # equal scores: "" = TIE_BREAK; "aiter_lane_rank" = aiter topk_reg_kernel rank
# --- end of parameters -------------------------------------------------------

WAVE = 64
NW = THREADS // WAVE
WSIZE = 4 if WEIGHT_FMT == "fp32" else 2
VEC = 16 // WSIZE               # gate elements per lane per 16-byte load
CHUNK = WAVE * VEC              # gate / x elements per wave per GEMV step
NCH = HIDDEN // CHUNK
# Experts of one GEMV task (independent accumulators per lane; a power of 2 for the reduce-scatter)
# and chunks per loop step: SLICE_EXPERTS * UNROLL independent 16-byte gate loads in flight per lane.
# A template constant, not a backend fact (params.py reads it from this source for the task count).
# Measured on gfx942 (template.md): 4 experts x 2 chunks per step beat 8 and 2 experts per task.
SLICE_EXPERTS = 4
TABLE = SELECTION == "table"
# Logits a row needs: every expert's for the top-k; the TOPK table experts' (slot j = table column j).
NSLOT = TOPK if TABLE else N_EXPERTS
SLICES = -(-NSLOT // SLICE_EXPERTS)
TSIZE = 8 if TABLE_FMT == "int64" else 4      # bytes of a table entry
IDSIZE = 8 if TID_FMT == "int64" else 4       # bytes of a token id
UNROLL_MAX = 2
UNROLL = max(1, min(UNROLL_MAX, NCH // NW))
NSTEPS = -(-NCH // (NW * UNROLL))   # loop steps per wave (the last may run past the row: masked)
EPL = -(-N_EXPERTS // WAVE)     # experts per lane in the selection
GS = N_EXPERTS // N_GROUP
BSIZE = 4 if BIAS_FMT == "fp32" else 2
X_PIECES = HIDDEN * 2 // 16     # 16-byte pieces of one bf16 row
LDS_RED = HIDDEN * 2            # the NW x SLICE_EXPERTS wave partials (fp32)
LDS_CHOOSE = LDS_RED + 4 * NW * SLICE_EXPERTS   # the biased scores for the group scan (GROUPED only)
LDS_BYTES = LDS_CHOOSE + (4 * WAVE * EPL if GROUPED else 0)
# The group scan: 16-byte LDS loads when a group starts 16-byte aligned, GS_UNROLL loads per step.
GS_VEC = 4 if GS % 4 == 0 and LDS_CHOOSE % 16 == 0 else 1
GS_UNROLL = next(u for u in (8, 4, 2, 1) if (GS // GS_VEC) % u == 0)
NEG_INF = float("-inf")


def ws_layout(width):
    """Byte offsets in ``ws``: fp32 logits [width, NSLOT], then one i32 arrival counter per row."""
    cnt = 4 * int(width) * NSLOT
    return 0, cnt, cnt + 4 * int(width)


def ws_bytes(width):
    return ws_layout(width)[2]


# --- IR type / const helpers ------------------------------------------------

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


def _lt(a, b): return d._cmp(arith.CmpIPredicate.ult, a, b)
def _eq(a, b): return d._cmp(arith.CmpIPredicate.eq, a, b)

# --- LDS (static, this stage's own allocation) --------------------------------

def _lds_base(nbytes):
    """i32 LDS byte address of a fresh ``nbytes`` static allocation (16-byte aligned)."""
    st = fx.SharedAllocator().allocate(int(nbytes), alignment=16)
    return llvm.PtrToIntOp(_i32(), fx.to_llvm_ptr(st._ptr)).result


def _lds_ptr(base_i32, off_i32):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=3), arith.AddIOp(base_i32, off_i32).result).result


def _lds_load(ty, base, off, align):
    return llvm.LoadOp(ty, _lds_ptr(base, off), alignment=align).result


def _lds_store(v, base, off, align):
    llvm.StoreOp(v, _lds_ptr(base, off), alignment=align)


# --- element unpacking / rounding -------------------------------------------

def _round(x_f32, fmt):
    """One round-trip of ``x_f32`` through ``fmt``; ``fmt`` empty leaves it alone."""
    if fmt != "bf16":
        return x_f32
    return arith.ExtFOp(_f32(), arith.TruncFOp(_bf16(), x_f32).result).result


def _bf16_pair(word_i32):
    """The two bf16 packed in an i32 (low half first) as f32: a bf16 is the top half of an f32."""
    lo = arith.ShLIOp(word_i32, _ci32(16)).result
    hi = arith.AndIOp(word_i32, _ci32(-65536)).result
    return [llvm.BitcastOp(_f32(), lo).result, llvm.BitcastOp(_f32(), hi).result]


def _words(vec_val, n):
    return [llvm.ExtractElementOp(vec_val, _ci32(k)).result for k in range(n)]


def _x_vals(lds, elem_i32):
    """VEC bf16 of the staged x row from element ``elem`` as f32."""
    off = arith.MulIOp(elem_i32, _ci32(2)).result
    if VEC == 8:
        ws = _words(_lds_load(_v4i32(), lds, off, 16), 4)
    else:
        ws = _words(_lds_load(ir.VectorType.get([2], _i32()), lds, off, 8), 2)
    out = []
    for w in ws:
        out += _bf16_pair(w)
    return out


def _gate_words(row_base_i64, elem_i32):
    """One 16-byte gate load of a row from element ``elem`` as 4 i32 words (a stage argument: plain
    load)."""
    off = _i64_of(arith.MulIOp(elem_i32, _ci32(WSIZE)).result)
    return _words(llvm.LoadOp(_v4i32(), d._ptr(d.addr(row_base_i64, off)), alignment=16).result, 4)


def _mac(acc, xs, gw):
    """``acc`` + the products of one 16-byte gate load (``xs``: the VEC matching x as f32), fused
    multiply-adds in fp32. gfx942 has no bf16 dot2 with an fp32 accumulator, and a 16x16x16 bf16 MFMA
    over 16-expert tiles measured 2x slower than this (16 rows per load instruction; template.md)."""
    gs = [llvm.BitcastOp(_f32(), w).result for w in gw] if WEIGHT_FMT == "fp32" else \
        [v for w in gw for v in _bf16_pair(w)]
    for xv, gv in zip(xs, gs):
        acc = math.FmaOp(xv, gv, acc).result
    return acc


def _load_bias(base_i64, e_i32):
    off = _i64_of(arith.MulIOp(e_i32, _ci32(BSIZE)).result)
    if BIAS_FMT == "fp32":
        return llvm.LoadOp(_f32(), d._ptr(d.addr(base_i64, off)), alignment=4).result
    bits = llvm.LoadOp(ir.IntegerType.get_signless(16), d._ptr(d.addr(base_i64, off)), alignment=2).result
    return arith.ExtFOp(_f32(), llvm.BitcastOp(_bf16(), bits).result).result


# --- wave collectives ----------------------------------------------------------
# (ds_bpermute XOR exchanges for the GEMV's reduce-scatter, which needs exact XOR partners)

def _xchg_i32(v_i32, lane, off):
    idx = arith.ShLIOp(arith.XOrIOp(lane, _ci32(off)).result, _ci32(2)).result
    return d._raw(rocdl.ds_bpermute(_i32(), idx, v_i32))


def _xchg_f32(v_f32, lane, off):
    return llvm.BitcastOp(_f32(), _xchg_i32(llvm.BitcastOp(_i32(), v_f32).result, lane, off)).result


# All-reduces (v4): an ascending butterfly over each 16-lane row in DPP moves (VALU latency instead of
# an LDS-unit round trip per step), then the four row results read out with ``readlane`` and combined
# as uniform values. quad_perm [1,0,3,2] / [2,3,0,1] and row_ror:8 are XOR 1 / 2 / 8 exactly;
# row_half_mirror (lane i of 8 reads 7 - i) stands for XOR 4, which is right in an ascending butterfly
# only: by then each quad holds one value, so any lane of the other quad is the partner. Every step
# pairs lanes symmetrically and the last one is uniform, so all 64 lanes end with the same bits. The
# fp32 sums (softmax denominator, renormalisation) are therefore in another order than before v4:
# fp32 summation order only.
_DPP_BFLY = {1: 0xB1, 2: 0x4E, 4: 0x141, 8: 0x128}


def _as_i32(v):
    return v if v.type == _i32() else llvm.BitcastOp(_i32(), v).result


def _like(bits, proto):
    return bits if proto.type == _i32() else llvm.BitcastOp(proto.type, bits).result


def _allreduce(vals, combine):
    """``combine`` (commutative and associative on tuples of 32-bit values) folded over the wave; every
    lane gets the result."""
    acc = list(vals)
    for off in (1, 2, 4, 8):
        moved = [_like(d._raw(rocdl.update_dpp(_i32(), _as_i32(v), _as_i32(v), _DPP_BFLY[off], 0xF, 0xF, False)), v)
                 for v in acc]
        acc = list(combine(acc, moved))
    rows = [[_like(d._raw(rocdl.readlane(_i32(), _as_i32(v), _ci32(16 * r))), v) for v in acc] for r in range(4)]
    return list(combine(combine(rows[0], rows[1]), combine(rows[2], rows[3])))


def _wave_sum(v, lane):
    return _allreduce([v], lambda lhs, rhs: [arith.AddFOp(lhs[0], rhs[0]).result])[0]


def _wave_max(v, lane):
    return _allreduce([v], lambda lhs, rhs: [arith.MaximumFOp(lhs[0], rhs[0]).result])[0]


def _wave_reduce_scatter(vals, lane):
    """Sums over the wave of ``len(vals)`` (a power of 2, n) per-lane partials with log2(n) halving steps
    (each lane keeps half the list and adds its partner's copy of that half) and then a plain butterfly:
    n - 1 + log2(64 / n) exchanges instead of 6 n. Returns (sum, u): this lane holds the sum of
    ``vals[u]``, ``u = lane // (64 / n)``."""
    n = len(vals)
    off = WAVE // 2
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
    return v, arith.DivUIOp(lane, _ci32(WAVE // n)).result


def _slice_experts(e0):
    """The slice's ``SLICE_EXPERTS`` expert ids for the top-k: ``e0 + u`` (past the experts: 0, a valid
    row whose logit is not stored)."""
    out = []
    for u in range(SLICE_EXPERTS):
        e = arith.AddIOp(e0, _ci32(u)).result
        out.append(_sel(_lt(e, _ci32(N_EXPERTS)), e, _ci32(0)))
    return out


def _table_expert(tbb, tok_i64, slot_i32):
    """Table entry ``[tok, slot]`` (TABLE_FMT) as i32: a stage argument, plain load. An int64 entry is
    truncated to i32 before any range check, as the backend does (``static_cast<int>`` of the loaded
    int64, topk_softplus_sqrt_kernels.cu:440-441, :475-476)."""
    at = arith.AddIOp(arith.MulIOp(tok_i64, _ci64(TOPK)).result, _i64_of(slot_i32)).result
    off = arith.MulIOp(at, _ci64(TSIZE)).result
    if TSIZE == 8:
        return arith.TruncIOp(_i32(), llvm.LoadOp(_i64(), d._ptr(d.addr(tbb, off)), alignment=8).result).result
    return llvm.LoadOp(_i32(), d._ptr(d.addr(tbb, off)), alignment=4).result


def _table_slice_experts(tbb, tok_i64, e0):
    """The slice's expert ids for the table selection: table columns ``e0 + u`` at the row's token id
    (past column TOPK, or an entry outside the experts: row 0, read but not stored)."""
    out = []
    for u in range(SLICE_EXPERTS):
        slot = arith.AddIOp(e0, _ci32(u)).result
        ok = _lt(slot, _ci32(TOPK))
        e = _table_expert(tbb, tok_i64, _sel(ok, slot, _ci32(0)))
        out.append(_sel(arith.AndIOp(ok, _lt(e, _ci32(N_EXPERTS))).result, e, _ci32(0)))
    return out


def _token(io, tb, row):
    """The row's token id (TID_FMT) as i64: a hand-off port (sc1 load after its wait) or a layer input."""
    off = _i64_of(arith.MulIOp(row, _ci32(IDSIZE)).result)
    if TID_HANDOFF:
        v = d._raw(io.load(tb, off, IDSIZE))
    else:
        v = llvm.LoadOp(_i64() if IDSIZE == 8 else _i32(), d._ptr(d.addr(tb, off)), alignment=IDSIZE).result
    return v if IDSIZE == 8 else _i64_of(v)


def _slice_loader(gb, eids, wave, lane):
    """(load_step, chunks_of) of the slice of experts ``eids`` (``SLICE_EXPERTS`` valid i32 ids):
    ``load_step(s)`` issues step ``s``'s 16-byte gate loads of this lane (``SLICE_EXPERTS * UNROLL * 4``
    words), ``chunks_of(s)`` gives its ``UNROLL`` (element of this lane, chunk inside the row) pairs."""
    lane_elem = arith.MulIOp(lane, _ci32(VEC)).result

    def row_of(e):
        return arith.AddIOp(gb, arith.MulIOp(_i64_of(e), _ci64(HIDDEN * WSIZE)).result).result

    rows = [row_of(e) for e in eids]

    def chunks_of(s_i32):
        """[(element of this lane, chunk inside the row)] of step ``s``'s UNROLL chunks of this wave."""
        first = arith.MulIOp(arith.AddIOp(arith.MulIOp(s_i32, _ci32(NW)).result, wave).result,
                             _ci32(UNROLL)).result
        out = []
        for q in range(UNROLL):
            c = arith.AddIOp(first, _ci32(q)).result
            ok = _lt(c, _ci32(NCH))
            cs = _sel(ok, c, _ci32(0))
            out.append((arith.AddIOp(arith.MulIOp(cs, _ci32(CHUNK)).result, lane_elem).result, ok))
        return out

    def load_step(s_i32):
        return [w for r in rows for el, _ in chunks_of(s_i32) for w in _gate_words(r, el)]

    return load_step, chunks_of


def _gemv_slice(lds, loader, first, wave, lane):
    """The wave partials of the logits of the slice ``loader`` reads into LDS at ``LDS_RED``
    (``[NW][SLICE_EXPERTS]`` fp32, before LOGIT_MUL and rounding); ``first``: step 0's gate words, issued
    by the caller before it staged x.

    Wave ``wave`` takes chunks ``(s * NW + wave) * UNROLL + q`` of the hidden dim (``CHUNK`` elements each)
    for every expert of the slice; lane ``L`` reads VEC contiguous gate elements per expert per chunk with
    one 16-byte load (a wave reads 1 KiB of a row per load instruction). The loop is software-pipelined:
    it carries the gate words of the step it is about to compute and issues the next step's loads first,
    so they are in flight during this step's FMAs. A chunk past the row (the last step of some waves) is
    loaded from a valid address and not added. A reduce-scatter then leaves expert ``u``'s wave partial
    in lanes ``u * 64 / SLICE_EXPERTS ...``; the first of them writes it.
    """
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    load_step, chunks_of = loader
    n_words = SLICE_EXPERTS * UNROLL * 4
    loop = scf.ForOp(zero_idx, _c_idx(NSTEPS), one_idx, iter_args=[_cf32(0.0)] * SLICE_EXPERTS + first)
    with ir.InsertionPoint(loop.body):
        s = arith.IndexCastOp(_i32(), loop.induction_variable).result
        cur = [loop.inner_iter_args[SLICE_EXPERTS + j] for j in range(n_words)]
        nxt = load_step(arith.MinUIOp(arith.AddIOp(s, _ci32(1)).result, _ci32(NSTEPS - 1)).result)
        ch = chunks_of(s)
        xs = [_x_vals(lds, el) for el, _ in ch]
        accs = []
        for u in range(SLICE_EXPERTS):
            acc = loop.inner_iter_args[u]
            for q in range(UNROLL):
                at = (u * UNROLL + q) * 4
                acc = _sel(ch[q][1], _mac(acc, xs[q], cur[at:at + 4]), acc)
            accs.append(acc)
        scf.YieldOp(accs + nxt)
    tot, u = _wave_reduce_scatter([loop.results[j] for j in range(SLICE_EXPERTS)], lane)
    writer = _eq(arith.AndIOp(lane, _ci32(WAVE // SLICE_EXPERTS - 1)).result, _ci32(0))
    with d.when(writer):
        at = arith.AddIOp(arith.MulIOp(wave, _ci32(SLICE_EXPERTS)).result, u).result
        _lds_store(tot, lds, arith.AddIOp(_ci32(LDS_RED), arith.MulIOp(at, _ci32(4)).result).result, 4)


def _arrive(wsb, off_i32):
    """Thread-level: add 1 to the i32 counter at ``ws + off`` (agent scope); the count before."""
    return llvm.AtomicRMWOp(llvm.AtomicBinOp.add, d._ptr(d.addr(wsb, _i64_of(off_i32))), _ci32(1),
                            llvm.AtomicOrdering.monotonic, syncscope=d.AGENT, alignment=4).result


def _bcast_i32(v_i32, src):
    """``v`` of lane ``src`` (a Python int) in every lane (``readlane``: a uniform value)."""
    return d._raw(rocdl.readlane(_i32(), v_i32, _ci32(src)))


# Packed selection keys (v4): one unsigned 64-bit key per (value, id) whose order is the selection
# order -- the high word is the fp32 value mapped monotonically to an unsigned word (-0 is first made
# +0, so the two zeros stay equal as in the float compare), the low word the id (``higher_id``) or its
# complement (``lower_id``), so an equal value goes to the TIE_BREAK id. Key 0 is below every real key
# (-inf maps to 0x007FFFFF in the high word): it marks a slot that is out of the race.

# D4 (TIE_ORDER "aiter_lane_rank", plain top-k only): the low word is (0xFFFF - rank) << 16 | id, so an
# equal value goes to the lower aiter rank (rank < 2^11 and id < 2^16 for <= 512 experts; the id half keeps
# the keys unique and is what _key_id returns).

def _lane_rank(e_i32):
    """aiter's legacy_topk_tie_rank(id) (topk_softmax_kernels_group.cu): lane = (id >> 2) & 63,
    lane_rank = (~lane & 0x38) | (((lane >> 2) ^ (lane >> 3)) & 1) << 2 | (lane & 3) ^ (lane & 4 ? 3 : 0),
    rank = lane_rank << 5 | (id >> 8) << 2 | (id & 3); a lower rank wins a tie."""
    ln = arith.AndIOp(arith.ShRUIOp(e_i32, _ci32(2)).result, _ci32(63)).result
    b2 = arith.AndIOp(arith.ShRUIOp(ln, _ci32(2)).result, _ci32(1)).result
    low2 = arith.XOrIOp(arith.AndIOp(ln, _ci32(3)).result, arith.MulIOp(b2, _ci32(3)).result).result
    bit2 = arith.ShLIOp(arith.AndIOp(arith.XOrIOp(b2, arith.ShRUIOp(ln, _ci32(3)).result).result, _ci32(1)).result,
                        _ci32(2)).result
    lr = arith.OrIOp(arith.OrIOp(arith.AndIOp(arith.XOrIOp(ln, _ci32(-1)).result, _ci32(0x38)).result, bit2).result,
                     low2).result
    loc = arith.OrIOp(arith.ShLIOp(arith.ShRUIOp(e_i32, _ci32(8)).result, _ci32(2)).result,
                      arith.AndIOp(e_i32, _ci32(3)).result).result
    return arith.OrIOp(arith.ShLIOp(lr, _ci32(5)).result, loc).result


def _key(v_f32, e_i32):
    bits = llvm.BitcastOp(_i32(), arith.AddFOp(v_f32, _cf32(0.0)).result).result
    neg = d._cmp(arith.CmpIPredicate.slt, bits, _ci32(0))
    hi = arith.XOrIOp(bits, _sel(neg, _ci32(-1), _ci32(-2147483648))).result
    if TIE_ORDER == "aiter_lane_rank":
        lo = arith.OrIOp(arith.ShLIOp(arith.SubIOp(_ci32(0xFFFF), _lane_rank(e_i32)).result, _ci32(16)).result,
                         e_i32).result
    else:
        lo = e_i32 if TIE_BREAK == "higher_id" else arith.XOrIOp(e_i32, _ci32(-1)).result
    return arith.OrIOp(arith.ShLIOp(arith.ExtUIOp(_i64(), hi).result, _ci64(32)).result,
                       arith.ExtUIOp(_i64(), lo).result).result


def _key_id(k_i64):
    lo = arith.TruncIOp(_i32(), k_i64).result
    if TIE_ORDER == "aiter_lane_rank":
        return arith.AndIOp(lo, _ci32(0xFFFF)).result
    return lo if TIE_BREAK == "higher_id" else arith.XOrIOp(lo, _ci32(-1)).result


def _kmax(a, b):
    return _sel(d._cmp(arith.CmpIPredicate.ugt, b, a), b, a)


def _wave_kmax(k_i64):
    """The largest key over the wave, in every lane (DPP over 16-lane rows on both halves, then readlane)."""
    def halves(k):
        return [arith.TruncIOp(_i32(), k).result, arith.TruncIOp(_i32(), arith.ShRUIOp(k, _ci64(32)).result).result]

    def join(h):
        return arith.OrIOp(arith.ShLIOp(arith.ExtUIOp(_i64(), h[1]).result, _ci64(32)).result,
                           arith.ExtUIOp(_i64(), h[0]).result).result

    acc = k_i64
    for off in (1, 2, 4, 8):
        moved = join([d._raw(rocdl.update_dpp(_i32(), h, h, _DPP_BFLY[off], 0xF, 0xF, False)) for h in halves(acc)])
        acc = _kmax(acc, moved)
    rows = [join([d._raw(rocdl.readlane(_i32(), h, _ci32(16 * r))) for h in halves(acc)]) for r in range(4)]
    return _kmax(_kmax(rows[0], rows[1]), _kmax(rows[2], rows[3]))


def _escore(v_f32):
    """An elementwise score of the fp32 logit ``v``: ``sigmoid`` = 1 / (1 + exp(-v)); ``sqrtsoftplus`` =
    sqrt(v) above v = 20, else sqrt(log(1 + exp(v))) with the ``1 +`` add rounded in fp32 (the backend's
    form, not log1p), and a NaN score 0."""
    if SCORING == "sqrtsoftplus":
        sp = math.LogOp(arith.AddFOp(_cf32(1.0), math.ExpOp(v_f32).result).result).result
        big = arith.CmpFOp(arith.CmpFPredicate.OGT, v_f32, _cf32(20.0)).result
        s = math.SqrtOp(_sel(big, v_f32, sp)).result
        nan = arith.CmpFOp(arith.CmpFPredicate.UNO, s, s).result
        return _sel(nan, _cf32(0.0), s)
    return arith.DivFOp(_cf32(1.0), arith.AddFOp(_cf32(1.0), math.ExpOp(
        arith.NegFOp(v_f32).result).result).result).result


def _finish_store(io, lane, row, res_id, res_w, wob, iob):
    """Lanes ``k < TOPK`` hold pick ``k``'s id and weight: renormalise over them, scale, and store the row
    (column ``k``, or with ``expert_asc`` the number of picks with a lower id)."""
    live = _lt(lane, _ci32(TOPK))
    if RENORMALIZE:
        tot = _wave_sum(_sel(live, res_w, _cf32(0.0)), lane)
        if RENORM_GUARD:
            # the backend's denominator: sum > 0 ? sum : 1 (every picked score 0 -> weights 0, not NaN)
            pos = arith.CmpFOp(arith.CmpFPredicate.OGT, tot, _cf32(0.0)).result
            tot = _sel(pos, tot, _cf32(1.0))
        if RENORM_EPS:
            tot = arith.AddFOp(tot, _cf32(RENORM_EPS)).result
        res_w = arith.DivFOp(res_w, tot).result
    if ROUTED_SCALE != 1.0:
        res_w = arith.MulFOp(res_w, _cf32(ROUTED_SCALE)).result
    col = lane
    if ID_ORDER == "expert_asc":
        # Pick k's column is the number of picks with a lower id (the K ids are distinct).
        col = _ci32(0)
        for j in range(TOPK):
            col = arith.AddIOp(col, arith.ExtUIOp(_i32(), d._cmp(arith.CmpIPredicate.slt,
                                                                 _bcast_i32(res_id, j), res_id)).result).result

    # 4. wave 0 stores the row; then both outputs' tile `row` is complete.
    with d.when(live):
        at = arith.AddIOp(arith.MulIOp(row, _ci32(TOPK)).result, col).result
        off = _i64_of(arith.MulIOp(at, _ci32(4)).result)
        if W_OUT_FMT == "bf16":
            woff = _i64_of(arith.MulIOp(at, _ci32(2)).result)
            wbits = llvm.BitcastOp(ir.IntegerType.get_signless(16), arith.TruncFOp(_bf16(), res_w).result).result
            walign = 2
        else:
            woff, wbits, walign = off, llvm.BitcastOp(_i32(), res_w).result, 4
        if W_HANDOFF:
            io.store(wob, woff, wbits)
        else:
            llvm.StoreOp(wbits, d._ptr(d.addr(wob, woff)), alignment=walign)
        if ID_HANDOFF:
            io.store(iob, off, res_id)
        else:
            llvm.StoreOp(res_id, d._ptr(d.addr(iob, off)), alignment=4)


def _table_store(io, lane, row, tok_i64, wsb, tbb, wob, iob):
    """The table selection of row ``row`` in one wave (wave 0): lane ``j < TOPK`` takes table column ``j``
    -- its expert id from the table, its logit from ``ws`` (slot ``j``, stored by the row's tasks) -- and
    its weight is the expert's elementwise score; then renormalise, scale and store in column order."""
    live = _lt(lane, _ci32(TOPK))
    slot = _sel(live, lane, _ci32(0))
    at = arith.MulIOp(arith.AddIOp(arith.MulIOp(row, _ci32(NSLOT)).result, slot).result, _ci32(4)).result
    lg = llvm.BitcastOp(_f32(), d.load_coherent(d.addr(wsb, _i64_of(at)), 4, d.AGENT)).result
    res_id = _table_expert(tbb, tok_i64, slot)
    _finish_store(io, lane, row, res_id, _escore(lg), wob, iob)


def _select_store(io, lds, lane, row, wsb, bb, wob, iob):
    """Selection of row ``row`` by one wave (wave 0; no CTA barrier inside) from the logits the row's tasks
    left in ``ws``, and the stores of the row's k picks. Lane L holds experts L + 64 i: its logits (and
    bias) are loaded straight into that layout, all before the first use, so the bias load overlaps the
    logits' round trip."""
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    eids, valid, score, choose, bias_v = [], [], [], [], []
    for i in range(EPL):
        e = arith.AddIOp(lane, _ci32(WAVE * i)).result
        ok = _lt(e, _ci32(N_EXPERTS))
        safe = _sel(ok, e, _ci32(0))
        if BIAS_FMT:
            bias_v.append(_load_bias(bb, safe))
        at = arith.MulIOp(arith.AddIOp(arith.MulIOp(row, _ci32(N_EXPERTS)).result, safe).result, _ci32(4)).result
        lg = llvm.BitcastOp(_f32(), d.load_coherent(d.addr(wsb, _i64_of(at)), 4, d.AGENT)).result
        eids.append(e)
        valid.append(ok)
        score.append(_sel(ok, lg, _cf32(NEG_INF)))
    if SCORING == "softmax":
        mx = score[0]
        for v in score[1:]:
            mx = arith.MaximumFOp(mx, v).result
        mx = _wave_max(mx, lane)
        ex = [_sel(valid[i], math.ExpOp(arith.SubFOp(score[i], mx).result).result, _cf32(0.0))
              for i in range(EPL)]
        tot = ex[0]
        for v in ex[1:]:
            tot = arith.AddFOp(tot, v).result
        tot = _wave_sum(tot, lane)
        score = [arith.DivFOp(v, tot).result for v in ex]
    else:
        score = [_escore(_sel(valid[i], score[i], _cf32(0.0))) for i in range(EPL)]
    weight = list(score)
    for i in range(EPL):
        cv = score[i]
        if BIAS_FMT:
            bv = bias_v[i]
            cv = arith.AddFOp(cv, bv).result
            if UNBIAS == "fp32_sub":
                weight[i] = arith.SubFOp(cv, bv).result
        choose.append(_sel(valid[i], cv, _cf32(NEG_INF)))

    if GROUPED:
        # One wave writes and reads these: its LDS operations complete in order, no barrier. The stores
        # are unconditional (the region holds 64 * EPL scores, an invalid slot writes -inf past the
        # experts): no divergent branch around a store another lane of the wave reads back.
        for i in range(EPL):
            _lds_store(choose[i], lds, arith.AddIOp(_ci32(LDS_CHOOSE), arith.MulIOp(eids[i], _ci32(4)).result).result, 4)
        # Lane g scans group g: its best two (top2_sum) or its best (max).
        gok = _lt(lane, _ci32(N_GROUP))
        g0 = arith.MulIOp(_sel(gok, lane, _ci32(0)), _ci32(GS)).result
        # GS_UNROLL loads of GS_VEC values per scan step, all issued before the fold (v4: the loads of a
        # step overlap; the best two of a group do not depend on the order they are folded in).
        scan = scf.ForOp(zero_idx, _c_idx(GS // (GS_VEC * GS_UNROLL)), one_idx,
                         iter_args=[_cf32(NEG_INF), _cf32(NEG_INF)])
        with ir.InsertionPoint(scan.body):
            jj = arith.MulIOp(arith.IndexCastOp(_i32(), scan.induction_variable).result,
                              _ci32(GS_VEC * GS_UNROLL)).result
            vs = []
            for q in range(GS_UNROLL):
                at = arith.AddIOp(_ci32(LDS_CHOOSE + 4 * GS_VEC * q),
                                  arith.MulIOp(arith.AddIOp(g0, jj).result, _ci32(4)).result).result
                if GS_VEC == 4:
                    vs += [llvm.BitcastOp(_f32(), w).result for w in _words(_lds_load(_v4i32(), lds, at, 16), 4)]
                else:
                    vs.append(_lds_load(_f32(), lds, at, 4))
            b1, b2 = scan.inner_iter_args[0], scan.inner_iter_args[1]
            for v in vs:
                b1, b2 = arith.MaximumFOp(b1, v).result, arith.MaximumFOp(b2, arith.MinimumFOp(b1, v).result).result
            scf.YieldOp([b1, b2])
        b1, b2 = scan.results[0], scan.results[1]
        gsc = b1 if GROUP_SCORE == "max" else arith.AddFOp(b1, b2).result
        gsc = _sel(gok, gsc, _cf32(NEG_INF))
        # Lane g's rank = the groups with a larger key (keys are unique, the group id is in them: an equal
        # score goes to the TIE_BREAK group); kept = rank < TOPK_GROUP, gathered with a ballot. The same
        # groups as TOPK_GROUP argmax rounds, without the serial rounds (v4).
        gkey = _sel(gok, _key(gsc, lane), _ci64(0))
        glo = arith.TruncIOp(_i32(), gkey).result
        ghi = arith.TruncIOp(_i32(), arith.ShRUIOp(gkey, _ci64(32)).result).result
        rank = _ci32(0)
        for h in range(N_GROUP):
            kh = arith.OrIOp(
                arith.ShLIOp(arith.ExtUIOp(_i64(), d._raw(rocdl.readlane(_i32(), ghi, _ci32(h)))).result,
                             _ci64(32)).result,
                arith.ExtUIOp(_i64(), d._raw(rocdl.readlane(_i32(), glo, _ci32(h)))).result).result
            rank = arith.AddIOp(rank, arith.ExtUIOp(_i32(), d._cmp(arith.CmpIPredicate.ugt, kh, gkey)).result).result
        kept = d._raw(rocdl.ballot(_i64(), arith.AndIOp(gok, _lt(rank, _ci32(TOPK_GROUP))).result))
        for i in range(EPL):
            grp = arith.DivUIOp(eids[i], _ci32(GS)).result
            bit = arith.AndIOp(arith.ShRUIOp(kept, _i64_of(grp)).result, _ci64(1)).result
            keep = arith.AndIOp(valid[i], _eq(bit, _ci64(1))).result
            choose[i] = _sel(keep, choose[i], _cf32(NEG_INF))

    # Top-k: K rounds of (per-lane best key, wave max key); a pick leaves the race (key 0) and pick k
    # stays in lane k. Keys are unique (the id is in them), so the winner is the same in every lane.
    keys = [_sel(valid[i], _key(choose[i], eids[i]), _ci64(0)) for i in range(EPL)]
    picks = scf.ForOp(zero_idx, _c_idx(TOPK), one_idx, iter_args=keys + [_ci32(0)])
    with ir.InsertionPoint(picks.body):
        kk = arith.IndexCastOp(_i32(), picks.induction_variable).result
        ks = [picks.inner_iter_args[i] for i in range(EPL)]
        res_id = picks.inner_iter_args[EPL]
        best = ks[0]
        for i in range(1, EPL):
            best = _kmax(best, ks[i])
        win = _wave_kmax(best)
        nxt = [_sel(d._cmp(arith.CmpIPredicate.eq, ks[i], win), _ci64(0), ks[i]) for i in range(EPL)]
        scf.YieldOp(nxt + [_sel(_eq(lane, kk), _key_id(win), res_id)])
    res_id = picks.results[EPL]
    # Pick k's weight: slot id // 64 of lane id % 64 (one bpermute per slot, after the race).
    src = arith.ShLIOp(arith.AndIOp(res_id, _ci32(WAVE - 1)).result, _ci32(2)).result
    slot = arith.ShRUIOp(res_id, _ci32(6)).result
    res_w = _cf32(0.0)
    for i in range(EPL):
        wv = llvm.BitcastOp(_f32(), d._raw(rocdl.ds_bpermute(_i32(), src, llvm.BitcastOp(_i32(), weight[i]).result))).result
        res_w = _sel(_eq(slot, _ci32(i)), wv, res_w)
    _finish_store(io, lane, row, res_id, res_w, wob, iob)


# --- device function --------------------------------------------------------

def stage_router_topk(ctx, io, *, tid, bid, n_blocks, port_x, gate_weight, port_topk_weights, port_topk_ids,
                      ws, bias=None, port_tid=None, table=None, width=WIDTH):
    """Emit the router IR at the current insertion point of a ``@flyc.kernel`` body.

    ``port_x`` / ``port_topk_weights`` / ``port_topk_ids`` (and ``port_tid`` with the table selection) are
    this rank's port base addresses, ``gate_weight`` (``[N_EXPERTS, HIDDEN]`` of ``WEIGHT_FMT``), ``ws``
    (``ws_bytes(width)`` of scratch, zero before the first call, left zero), ``bias`` (``[N_EXPERTS]`` of
    ``BIAS_FMT``, only with ``BIAS_FMT``) and ``table`` (``[vocab, TOPK]`` of ``TABLE_FMT``, only with the
    table selection) stage arguments. ``tid`` / ``bid`` / ``n_blocks`` are IR values, ``width`` a Python
    int.
    """
    xb, gb = d.as_i64(port_x), d.as_i64(gate_weight)
    wob, iob = d.as_i64(port_topk_weights), d.as_i64(port_topk_ids)
    wsb = d.as_i64(ws)
    bb = d.as_i64(bias) if BIAS_FMT else None
    tb = d.as_i64(port_tid) if TABLE else None
    tbb = d.as_i64(table) if TABLE else None
    bid_i, nb_i, tid_i = d.as_i32(bid), d.as_i32(n_blocks), d.as_i32(tid)
    zero_idx, one_idx = _c_idx(0), _c_idx(1)
    lane = arith.AndIOp(tid_i, _ci32(WAVE - 1)).result
    wave = arith.ShRUIOp(tid_i, _ci32(6)).result
    lead_wave = _eq(wave, _ci32(0))
    lead = _eq(tid_i, _ci32(0))
    lds = _lds_base(LDS_BYTES)
    ws_cnt = ws_layout(width)[1]

    if X_HANDOFF:
        io.wait_all("port_x", THREADS)
    # --- token-id port wait (params.fill drops these lines for a top-k stage) ---
    if TABLE and TID_HANDOFF:
        io.wait_all("port_tid", THREADS)
    # --- end of token-id port wait ---

    # Tasks owned by this block: ceil((width * SLICES - bid) / n_blocks), clamped at 0.
    rem = arith.MaxSIOp(arith.SubIOp(_ci32(width * SLICES), bid_i).result, _ci32(0)).result
    task_loop = scf.ForOp(zero_idx, _to_idx(_cdiv(rem, nb_i)), one_idx)
    with ir.InsertionPoint(task_loop.body):
        k = arith.IndexCastOp(_i32(), task_loop.induction_variable).result
        task = arith.AddIOp(bid_i, arith.MulIOp(k, nb_i).result).result
        row = arith.DivUIOp(task, _ci32(SLICES)).result
        e0 = arith.MulIOp(arith.RemUIOp(task, _ci32(SLICES)).result, _ci32(SLICE_EXPERTS)).result

        # 1. the first GEMV step's gate loads go out first; then the bf16 row of x into LDS. The slice's
        # gate rows: experts e0.. (top-k) or the table's columns e0.. at the row's token id (table).
        tok = _token(io, tb, row) if TABLE else None
        eids = _table_slice_experts(tbb, tok, e0) if TABLE else _slice_experts(e0)
        loader = _slice_loader(gb, eids, wave, lane)
        first = loader[0](_ci32(0))
        xrow = _i64_of(arith.MulIOp(row, _ci32(HIDDEN * 2)).result)
        for base in range(0, X_PIECES, THREADS):
            piece = arith.AddIOp(tid_i, _ci32(base)).result
            with d.when(_lt(piece, _ci32(X_PIECES))):
                off = arith.MulIOp(piece, _ci32(16)).result
                src = arith.AddIOp(xrow, _i64_of(off)).result
                if X_HANDOFF:
                    v = d._raw(io.load(xb, src, 16))
                else:
                    v = llvm.LoadOp(_v4i32(), d._ptr(d.addr(xb, src)), alignment=16).result
                _lds_store(v, lds, off, 16)
        gpu.barrier()

        # 2. this task's slice of the logits: wave partials, then thread u adds expert u's in wave order.
        _gemv_slice(lds, loader, first, wave, lane)
        gpu.barrier()
        with d.when(_lt(tid_i, _ci32(SLICE_EXPERTS))):
            e = arith.AddIOp(e0, tid_i).result
            lg = _lds_load(_f32(), lds, arith.AddIOp(_ci32(LDS_RED), arith.MulIOp(tid_i, _ci32(4)).result).result, 4)
            for v_ in range(1, NW):
                at = arith.AddIOp(_ci32(LDS_RED + 4 * SLICE_EXPERTS * v_), arith.MulIOp(tid_i, _ci32(4)).result).result
                lg = arith.AddFOp(lg, _lds_load(_f32(), lds, at, 4)).result
            if LOGIT_MUL != 1.0:
                lg = arith.MulFOp(lg, _cf32(LOGIT_MUL)).result
            lg = _round(lg, LOGITS_FMT)
            # slot e of the row (an expert for the top-k, a table column for the table selection)
            with d.when(_lt(e, _ci32(NSLOT))):
                at = arith.AddIOp(arith.MulIOp(row, _ci32(NSLOT)).result, e).result
                d.store_coherent(d.addr(wsb, _i64_of(arith.MulIOp(at, _ci32(4)).result)),
                                 llvm.BitcastOp(_i32(), lg).result, d.AGENT)

        # 3. wave 0 (which stored the slice: the stores are its own, so its drain orders them) arrives on
        # the row's counter; the last arrival routes the row, in wave 0 alone. The other waves go on to
        # the publish's barrier; only thread 0's view of the flag decides the publish.
        d.drain()
        cnt = arith.AddIOp(_ci32(ws_cnt), arith.MulIOp(row, _ci32(4)).result).result
        # (The verdict travels as SSA values -- an scf.if result, then readlane -- not through LDS: a
        # wave-0-only LDS flag written by lane 0 and read back by the wave was miscompiled.)
        route = scf.IfOp(lead_wave, [_i32()], has_else=True)
        with ir.InsertionPoint(route.then_block):
            arrive = scf.IfOp(lead, [_i32()], has_else=True)
            with ir.InsertionPoint(arrive.then_block):
                scf.YieldOp([_arrive(wsb, cnt)])
            with ir.InsertionPoint(arrive.else_block):
                scf.YieldOp([_ci32(-1)])
            # lane 0's count, uniform over the wave
            seen = d._raw(rocdl.readlane(_i32(), arrive.results[0], _ci32(0)))
            with d.when(_eq(seen, _ci32(SLICES - 1))):
                with d.when(lead):
                    d.store_coherent(d.addr(wsb, _i64_of(cnt)), _ci32(0), d.AGENT)
                if TABLE:
                    _table_store(io, lane, row, tok, wsb, tbb, wob, iob)
                else:
                    _select_store(io, lds, lane, row, wsb, bb, wob, iob)
            scf.YieldOp([seen])
        with ir.InsertionPoint(route.else_block):
            scf.YieldOp([_ci32(-1)])
        # thread 0 (wave 0) holds the verdict; only its value decides a publish
        last = _eq(route.results[0], _ci32(SLICES - 1))
        if W_HANDOFF:
            io.publish("port_topk_weights", row, enabled=last)
        if ID_HANDOFF:
            io.publish("port_topk_ids", row, enabled=last)
        # The next row overwrites the LDS this one read.
        gpu.barrier()
        scf.YieldOp([])


# --- standalone launcher (mk_stage.py) --------------------------------------

_CACHE = {}


def router_topk_launcher(width: int, n_blocks: int):
    """``@flyc.jit`` launcher of a kernel that runs only this device function under ``StandaloneIO``.
    Arguments are device addresses: ``(x, gate_weight, bias, ws, topk_weights, topk_ids)`` with
    ``BIAS_FMT``, ``(x, token_ids, gate_weight, table, ws, topk_weights, topk_ids)`` with the table
    selection, else ``(x, gate_weight, ws, topk_weights, topk_ids)``."""
    key = (int(width), int(n_blocks))
    if key in _CACHE:
        return _CACHE[key]
    w, nb = key

    if TABLE:
        @flyc.kernel(known_block_size=[THREADS, 1, 1])
        def mk_router_topk(a_x: Int64, a_t: Int64, a_g: Int64, a_tb: Int64, a_s: Int64, a_w: Int64, a_i: Int64):
            stage_router_topk(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                              port_x=a_x, port_tid=a_t, gate_weight=a_g, table=a_tb, ws=a_s,
                              port_topk_weights=a_w, port_topk_ids=a_i, width=w)

        @flyc.jit
        def run_router_topk(a_x: Int64, a_t: Int64, a_g: Int64, a_tb: Int64, a_s: Int64, a_w: Int64, a_i: Int64,
                            stream: Stream = Stream(None)):
            mk_router_topk(a_x, a_t, a_g, a_tb, a_s, a_w, a_i).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1),
                                                                    stream=stream)
    elif BIAS_FMT:
        @flyc.kernel(known_block_size=[THREADS, 1, 1])
        def mk_router_topk(a_x: Int64, a_g: Int64, a_b: Int64, a_s: Int64, a_w: Int64, a_i: Int64):
            stage_router_topk(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                              port_x=a_x, gate_weight=a_g, bias=a_b, ws=a_s, port_topk_weights=a_w,
                              port_topk_ids=a_i, width=w)

        @flyc.jit
        def run_router_topk(a_x: Int64, a_g: Int64, a_b: Int64, a_s: Int64, a_w: Int64, a_i: Int64,
                            stream: Stream = Stream(None)):
            mk_router_topk(a_x, a_g, a_b, a_s, a_w, a_i).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1),
                                                                stream=stream)
    else:
        @flyc.kernel(known_block_size=[THREADS, 1, 1])
        def mk_router_topk(a_x: Int64, a_g: Int64, a_s: Int64, a_w: Int64, a_i: Int64):
            stage_router_topk(None, StandaloneIO(), tid=fx.thread_idx.x, bid=fx.block_idx.x, n_blocks=nb,
                              port_x=a_x, gate_weight=a_g, ws=a_s, port_topk_weights=a_w, port_topk_ids=a_i,
                              width=w)

        @flyc.jit
        def run_router_topk(a_x: Int64, a_g: Int64, a_s: Int64, a_w: Int64, a_i: Int64,
                            stream: Stream = Stream(None)):
            mk_router_topk(a_x, a_g, a_s, a_w, a_i).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_router_topk.func.__name__ = f"mk_router_topk_w{w}_b{nb}"
    _CACHE[key] = run_router_topk
    return run_router_topk
