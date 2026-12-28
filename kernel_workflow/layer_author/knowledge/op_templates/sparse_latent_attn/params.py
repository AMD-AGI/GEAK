"""op template ``sparse_latent_attn`` -- parameters from ``op_spec`` + backend facts (``op_params``).

``derive(op_spec, op_params, gfx=, width=, q_per_req=)`` -> ``{"ok", "params", "reasons", "estimate"}``;
``render(params)`` the parameter block of ``stage_sparse_latent_attn.py``; ``fill(src, params, device_fn=)`` the
filled source.

Width: ``1 .. MAX_WIDTH`` decode rows, one request each (its own position and block-table rows; the rows run in
turn inside the launch, see the device file). A chain speculative verify step (``q_per_req`` Q > 1, or an op_spec
``phase`` / ``regime`` ``target_verify`` with ``op_spec.q_per_req``) is ``width`` = R * Q token rows (``width % Q ==
0``): token row i is request i // Q at its own position, the rows in order (each token after the writes of the
tokens before it: exactly Q decode steps per request). Q is a launch argument (``q_per_req`` of the device function
/ launcher, read off the step's KV handle by ``mk_stage``), not a filled parameter: the decode and verify launches
share one filled copy. Draft / prefill / extend steps are refused.

Shapes read from op_spec: the width (``widths`` / the ports' ``w``), ``HIDDEN`` (the x port's last dim, = the
output's), the port names (by role: int64 ``[w]`` positions, bf16 ``[w, H]`` x, the one bf16 ``[w, H]`` output),
``TP`` / ``AR`` (``op_spec.tp`` > 1: the output is the sum over ranks; ``op_spec.allreduce.round``). The layer's
attention geometry (heads per rank, head / rope dims, q-lora and o-lora ranks, local o groups, window,
compression ratio, indexer heads / dim / top-k) is not visible on the stage's ports: it comes from ``op_params``
(deployment facts the backend tables compute from the model config and the TP size), as do every format,
rounding point, cache layout and the split count. Nothing has a default: a missing fact is a refusal.
Weight and cache paths come from ``op_params`` (``weights`` / ``caches``: role -> attribute path); every weight
path must be one of ``op_spec.weights``.
"""

from __future__ import annotations

import math
import os
import re

WAVE = 64
THREADS = 256
NW = THREADS // WAVE
LDS_LIMIT = 65536
MAX_BLOCKS = 1024
MAX_WIDTH = 64                   # decode rows per launch (a flags region of 80 KB per row; the rows run in turn)
DECODE_PHASES = (None, "", "decode")
VERIFY_PHASE = "target_verify"
TILES = (32,)
SELECTS = ("window", "all", "indexer")
FNUZ = "fp8_e4m3fnuz"
OCP = "fp8_e4m3"
FP8_FMTS = (FNUZ, OCP)
FP8_MAX = {FNUZ: 240.0, OCP: 448.0}
SCALE_OPS = ("mul_recip",)
P_FMTS = ("bf16", "fp32")
LAYOUTS = ("bpreshuffle_16x16", "row")
AR_ROUNDS = ("rne", "trunc")
# the all-reduce sums the ranks in the launcher's order (no AR_ORDER): only an absent / "exact" allreduce.order
AR_ORDER_KEY = "@allreduce.order"
AR_ORDERS = ("exact",)

REQUIRED = ("select", "n_heads", "head_dim", "rope_dim", "q_lora_rank", "o_groups", "o_lora_rank", "rms_eps",
            "window", "record", "swa_fmt", "swa_fp8_max", "record_amax_floor", "swa_entries_per_page",
            "w_fmt", "w_block", "qkv_layout", "o_b_layout", "act_quant", "q_quant", "o_a_weight_fmt", "p_fmt",
            "tile", "heads_per_block", "max_splits", "split_wave_cost", "cu_count", "nan_keys_zero", "weights",
            "caches", "w_row_strides")
CONDITIONAL_REQUIRED = {
    "select": {
        "all": ["compress_ratio", "overlap", "cmp_fmt", "cmp_fp8_max", "cmp_entries_per_page",
                "state_entries_per_page", "proj_fmt", "max_model_len"],
        "indexer": ["compress_ratio", "overlap", "cmp_fmt", "cmp_fp8_max", "cmp_entries_per_page",
                    "state_entries_per_page", "proj_fmt", "index_heads", "index_dim", "index_topk", "key_fmt",
                    "key_fp8_max", "key_read_fmt", "key_scale", "key_entries_per_page", "iq_fmt", "iq_fp8_max",
                    "iq_amax_floor", "index_softmax_scale", "index_head_scale", "relu_nan", "weights_fold_fmt"],
    },
}
OPTIONAL = ()
OFF_VALUES = {}

# weight / cache roles per variant (op_params "weights" / "caches": role -> attribute path)
W_ROLES = {"qkv": "W_QKV", "qkv_scale": "W_QKV_S", "q_norm": "W_Q_NORM", "kv_norm": "W_KV_NORM", "q_b": "W_QB",
           "q_b_scale": "W_QB_S", "o_a": "W_OA", "o_a_scale": "W_OA_S", "o_b": "W_OB", "o_b_scale": "W_OB_S",
           "sink": "W_SINK", "rotary": "W_ROTARY"}
W_ROLES_CMP = {"compressor": "W_CMP", "compressor_ape": "W_CMP_APE", "compressor_norm": "W_CMP_NORM"}
W_ROLES_IDX = {"index_compressor": "W_IDX_CMP", "index_compressor_ape": "W_IDX_CMP_APE",
               "index_compressor_norm": "W_IDX_CMP_NORM", "index_q_b": "W_IDX_QB",
               "index_q_b_scale": "W_IDX_QB_S", "index_weights": "W_IDX_W"}
C_ROLES = {"window": "C_SWA"}
C_ROLES_CMP = {"compressed": "C_CMP", "compressor_state": "C_CMP_STATE"}
C_ROLES_IDX = {"index_key": "C_IDX_KEY", "index_state": "C_IDX_STATE"}

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)


def _dims(shape):
    if isinstance(shape, (list, tuple)):
        return list(shape)
    s = str(shape).strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    out = []
    for p in s[1:-1].split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"-?\d+", p) else p)
    return out


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def required_for(op_params):
    """Every op_params key this request needs (REQUIRED + the conditional ones of its select)."""
    keys = list(REQUIRED)
    for k, by in CONDITIONAL_REQUIRED.items():
        keys += [x for x in by.get(op_params.get(k), []) if x not in keys]
    return keys


def decode_num_splits(queries, heads_blocks, main_len, extra_len, block_k, cu, mu, max_splits):
    """The backend's split heuristic (waves * (1 / s + mu), minimised over 1..max_splits, ties to the smaller
    count, then snapped down to the smallest count with the same waves and per-split tile iterations)."""
    base = max(1, int(queries) * int(heads_blocks))
    cu = max(1, int(cu))

    def iters(s):
        a = math.ceil(math.ceil(main_len / s) / block_k) if main_len > 0 else 0
        b = math.ceil(math.ceil(extra_len / s) / block_k) if extra_len > 0 else 0
        return a + b
    best, best_cost = 1, None
    for s in range(1, int(max_splits) + 1):
        waves = (base * s + cu - 1) // cu
        cost = waves * (1.0 / s + mu)
        if best_cost is None or cost < best_cost - 1e-9:
            best, best_cost = s, cost
    if best > 1 and (main_len > 0 or extra_len > 0):
        tw, ti = (base * best + cu - 1) // cu, iters(best)
        for s in range(1, best):
            if (base * s + cu - 1) // cu == tw and iters(s) == ti:
                best = s
                break
    return best


def _ports(op_spec, reasons):
    """(positions port, x port, out port, hidden)."""
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    pos = [p for p in ins if p.get("dtype") == "int64" and len(_dims(p.get("shape")) or []) == 1]
    xs = [p for p in ins if p.get("dtype") == "bf16" and len(_dims(p.get("shape")) or []) == 2]
    if len(pos) != 1 or len(xs) != 1 or len(ins) != 2:
        reasons.append(f"inputs must be one int64 [w] positions port and one bf16 [w, hidden] port, got "
                       f"{[(p.get('name'), p.get('dtype'), p.get('shape')) for p in ins]}")
        return None
    if len(outs) != 1 or outs[0].get("dtype") != "bf16" or len(_dims(outs[0].get("shape")) or []) != 2:
        reasons.append(f"outputs must be one bf16 [w, hidden] port, got "
                       f"{[(p.get('name'), p.get('dtype'), p.get('shape')) for p in outs]}")
        return None
    h, ho = _dims(xs[0]["shape"])[-1], _dims(outs[0]["shape"])[-1]
    if not _is_int(h) or h != ho:
        reasons.append(f"the input hidden size {h!r} and the output's {ho!r} must be the same integer")
        return None
    return pos[0]["name"], xs[0]["name"], outs[0]["name"], h


def _fail(reasons, p=None):
    return {"ok": False, "params": p or {}, "reasons": reasons, "estimate": {}}


# Cache layouts (op_params "kv_layout") this template does not read. The template reads the packed fp8 latent records
# of the vLLM rocm sparse MLA backend ("packed_fp8_ds_mla", or no kv_layout: every vLLM table / request so far). The
# SGLang 5d9c956f8e gfx942 path differs in the ways below; each is a kernel change, not a parameter (read 2026-12-04,
# CPU only; the full source paths are in template.md "Does it fit" and provenance.json). Abbreviations: M = the
# model's attention module file, B = its HIP radix attention backend, POOL = its KV pool, CMP = its compressor,
# C4K / C128K / FNR = the compressor pooling / norm-rope-store JIT kernels, QIDX = the index-q quant kernel.
PACKED_LAYOUT = "packed_fp8_ds_mla"
SGLANG_LAYOUTS = ("sglang_unified_bf16",)
SGLANG_REASONS = (
    "(1) K = V rows are bf16 [rows, 512] in one unified pool, no 584-byte fp8 record encode / decode "
    "(unified_kv_kernels/env_gate.py:19-37, POOL:910-917)",
    "(2) one tensor addresses both kinds of rows: the window ring req_pool_indices[r] * ring + pos % ring "
    "(ring = window + Q - 1) and the compressed rows swa_pages + page_table[slot][k // (256 / ratio)] * "
    "(256 / ratio) + k % (256 / ratio) (B:619-620, 2717-2721; metadata_kernel.py:99-147); the template walks "
    "per-cache block tables (row r)",
    "(3) the compressor state rings hold the RAW projection rows; the ape is added when pooling (C4K:173-178, "
    "C128K:171-176); the template writes score + ape into the state rows, so an SGLang prefill followed by a "
    "monokernel decode would pool wrong",
    "(4) the compressor projection is stored bf16 before the fp32 state row (CMP:161-166); the template's proj_fmt "
    "is fp32",
    "(5) the index key is Hadamard-rotated, fp8 e4m3fnuz with a non-power-of-two fp32 scale max(1e-4, amax) / 224, "
    "stored in a 16 x 16 preshuffled page (FNR:136-233; dsa/utils.py:34-68, 150); the template writes OCP "
    "UE8M0-scaled keys row-major",
    "(6) the index q is Hadamard-rotated, OCP e4m3 with its per-head scale folded into the head weights in fp32 "
    "(QIDX:185-278); the template quantises it UE8M0 e4m3fnuz",
    "(7) the q latent is RMS-normed and stored bf16, then the head GEMMs quantise it per 1 x 128 themselves "
    "(quantization/fp8_utils.py:1652-1656); the template fuses one q_quant",
    "(8) q / k rope reads the layer's bf16 cos / sin tables, the compressor, indexer and inverse rope its fp32 complex "
    "table (M:1244-1252, 2169-2181, 2756-2762); the template has one W_ROTARY",
    "(9) wo_a is dequantised to bf16 at load and applied as a bf16 einsum without a scale (M:458-554, 5421-5496); the "
    "template reads an fp8 block-scaled o_a",
    "(10) the sink is the rank's slice of the full head vector, attn_sink[rank * nh:(rank + 1) * nh] (M:1116-1139); "
    "the template reads sink[:nh]",
)


def _is_sglang_layout(layout):
    """An SGLang unified bf16 layout name (``SGLANG_LAYOUTS`` or a model-qualified ``sglang_<model>_unified_bf16``)."""
    return isinstance(layout, str) and (layout in SGLANG_LAYOUTS or (layout.startswith("sglang_")
                                                                       and layout.endswith("_unified_bf16")))


def _sglang_reasons(layout):
    """Why the template refuses the cache layout ``layout`` (op_params kv_layout other than the packed fp8 record)."""
    if _is_sglang_layout(layout):
        return [f"kv_layout {layout!r}: the SGLang gfx942 layout is not this template's (kernel changes needed):"] + [
            f"  {r}" for r in SGLANG_REASONS] + [
            "  (not a refusal on its own: the split rule / BLOCK_K 16 of the SGLang paged decode is a numerics choice "
            "inside tol; row-major weights are already supported)"]
    return [f"kv_layout {layout!r}: the template reads the {PACKED_LAYOUT!r} records only"]


def _q_reasons(where, q, width):
    """Why ``q`` token rows per request over ``width`` rows is not a step this template runs ([] = it is)."""
    if not _is_int(q) or q < 1:
        return [f"{where} {q!r}: query tokens per request must be an int >= 1"]
    if width % q:
        return [f"{where} {q}: width {width} is not R requests x {q} tokens (width % q_per_req != 0)"]
    return []


def _verify_reasons(op_spec, q_per_req, width=1):
    """Reasons a step is refused: a phase other than decode / target_verify (draft, prefill, extend), a Q that does
    not divide the width, a decode case with Q != 1, a target_verify step without its Q. ``q_per_req`` (the derive
    kwarg) is this derive's step; ``op_spec.q_per_req`` / ``phase`` / ``regime`` the op_spec's; ``op_spec.cases``
    every step the stage runs."""
    out = []
    phase = op_spec.get("phase", op_spec.get("regime"))
    if isinstance(phase, str) or phase is None:
        if phase not in DECODE_PHASES + (VERIFY_PHASE,):
            out.append(f"phase {phase!r}: the template runs decode and chain target_verify steps only (not a draft "
                       f"/ prefill / extend step)")
    oq = op_spec.get("q_per_req")
    if q_per_req is not None:
        out += _q_reasons("q_per_req", q_per_req, width)
    elif phase == VERIFY_PHASE:
        if oq is None:
            out.append("phase target_verify without op_spec.q_per_req: the verify step's query tokens per request "
                       "are not stated")
        else:
            out += _q_reasons("op_spec.q_per_req", oq, width)
    elif oq is not None and not (_is_int(oq) and oq >= 1):
        out.append(f"op_spec.q_per_req {oq!r}: query tokens per request must be an int >= 1")
    for c in op_spec.get("cases") or []:
        if not isinstance(c, dict):
            continue
        cph = c.get("phase", c.get("regime"))
        cq = c.get("q_per_req", 1)
        name = c.get("sig") or c
        if cph in DECODE_PHASES:
            if not _is_int(cq) or cq != 1:
                out.append(f"op_spec case {name}: a decode step has q_per_req 1, not {cq!r}")
        elif cph == VERIFY_PHASE:
            cw = c.get("width")
            if not _is_int(cw) or cw < 1 or cw > MAX_WIDTH:
                out.append(f"op_spec case {name}: width {cw!r} is not 1 .. {MAX_WIDTH} token rows")
            else:
                out += [f"op_spec case {name}: {r}" for r in _q_reasons("q_per_req", cq, cw)]
        else:
            out.append(f"op_spec case {name}: phase {cph!r} -- the template runs decode and chain target_verify "
                       f"steps only")
    return out


def derive(op_spec, op_params, *, gfx="gfx942", width=None, q_per_req=None):
    reasons = []
    op_params = dict(op_params or {})
    if op_params.get("kv_layout") is not None and op_params["kv_layout"] != PACKED_LAYOUT:
        return _fail(_sglang_reasons(op_params["kv_layout"]))
    missing = [k for k in required_for(op_params) if k not in op_params]
    if missing:
        return _fail([f"op_params is missing the backend facts {missing} (no defaults)"])
    if not str(gfx).startswith("gfx942"):
        reasons.append(f"gfx {gfx}: the fp8 conversions are written for gfx942 (e4m3fnuz hardware converts)")
    widths = [int(w) for w in (op_spec.get("widths") or [1])]
    w = int(width) if width is not None else widths[0]
    if w < 1 or w > MAX_WIDTH:
        reasons.append(f"decode width {w}: the template runs 1 .. {MAX_WIDTH} decode rows (one request each)")
    reasons += _verify_reasons(op_spec, q_per_req, w)
    ports = _ports(op_spec, reasons)
    if ports is None:
        return _fail(reasons)
    pos_port, x_port, out_port, hidden = ports
    tp = int(op_spec.get("tp") or 1)
    ar = (op_spec.get("allreduce") or {})
    ar_round = ar.get("round") if tp > 1 else "rne"
    if tp > 1 and ar_round not in AR_ROUNDS:
        reasons.append(f"tp {tp}: op_spec.allreduce.round {ar_round!r} is not one of {AR_ROUNDS}")
    if tp > 1 and ar.get("order", "exact") not in AR_ORDERS:
        reasons.append(f"tp {tp}: op_spec.allreduce.order {ar.get('order')!r} is not one of {AR_ORDERS} (the template "
                       f"sums the ranks in the launcher's order)")
    g = op_params
    sel = g["select"]
    if sel not in SELECTS:
        return _fail([f"select {sel!r} is not one of {SELECTS}"])
    has_cmp, has_idx = sel in ("all", "indexer"), sel == "indexer"
    ints = ["n_heads", "head_dim", "rope_dim", "q_lora_rank", "o_groups", "o_lora_rank", "window", "tile",
            "heads_per_block", "max_splits", "cu_count", "swa_entries_per_page"]
    if has_cmp:
        ints += ["compress_ratio", "cmp_entries_per_page", "state_entries_per_page"] + \
                (["max_model_len"] if sel == "all" else [])
    if has_idx:
        ints += ["index_heads", "index_dim", "index_topk", "key_entries_per_page"]
    bad = [k for k in ints if not _is_int(g[k]) or g[k] < 1]
    if bad:
        return _fail([f"op_params {bad} must be positive integers"])
    nh, hd, rope, ql = g["n_heads"], g["head_dim"], g["rope_dim"], g["q_lora_rank"]
    og, ol = g["o_groups"], g["o_lora_rank"]
    rec = g["record"] if isinstance(g["record"], dict) else {}
    nope = hd - rope
    if hidden % 512:
        reasons.append(f"hidden {hidden} is not a multiple of 512 (8 values x 64 lanes per GEMV pass)")
    if hd != 2 * THREADS:
        reasons.append(f"head_dim {hd}: the per-thread layout covers exactly {2 * THREADS} (2 dims per thread)")
    if rope != 64:
        reasons.append(f"rope_dim {rope}: the key decode puts the rope part in one 64-dim group")
    if (rec.get("nope"), rec.get("rope"), rec.get("quant_block")) != (nope, rope, 64):
        reasons.append(f"record {rec}: the template reads nope {nope} fp8 + rope {rope} bf16 records with one "
                       f"UE8M0 scale per 64 nope values")
    elif rec.get("row_bytes") not in (None, nope + 2 * rope + 8):
        reasons.append(f"record row_bytes {rec.get('row_bytes')} != {nope + 2 * rope + 8} (data + 8 scale bytes)")
    if ql % 512:
        reasons.append(f"q_lora_rank {ql} is not a multiple of 512 (2 values per thread, a 128-group per wave)")
    if nh % 16:
        reasons.append(f"n_heads {nh} is not a multiple of 16 (the attention task's head group)")
    if og < 1 or (nh * hd) % og or ((nh * hd) // og) % 512:
        reasons.append(f"o_groups {og}: the per-group o_a input {nh * hd}/{og} must be a multiple of 512")
    if (og * ol) % 512 or (og * ol) % 128:
        reasons.append(f"o_groups x o_lora_rank {og * ol} is not a multiple of 512 (the o_b K)")
    if g["tile"] not in TILES:
        reasons.append(f"tile {g['tile']}: the attention task walks {TILES} keys per tile (8 threads per key row)")
    if g["w_fmt"] != FNUZ:
        reasons.append(f"w_fmt {g['w_fmt']!r}: the fp8 GEMVs decode e4m3fnuz weights (gfx942)")
    if list(g["w_block"]) != [128, 128]:
        reasons.append(f"w_block {g['w_block']}: the GEMVs read 128 x 128 block scales")
    for k in ("qkv_layout", "o_b_layout"):
        if g[k] not in LAYOUTS:
            reasons.append(f"{k} {g[k]!r} is not one of {LAYOUTS}")
    aq, qq = g["act_quant"], g["q_quant"]
    for name, q in (("act_quant", aq), ("q_quant", qq)):
        if not isinstance(q, dict) or q.get("group") != 128 or q.get("fmt") != FNUZ or \
                q.get("scale_op") not in SCALE_OPS or q.get("q_op") not in SCALE_OPS:
            reasons.append(f"{name} {q}: the template quantises per 128 values to e4m3fnuz with scale = amax * "
                           f"(1 / max), q = x * (1 / scale)")
    if isinstance(aq, dict) and not _num(aq.get("eps", None)):
        reasons.append(f"act_quant {aq}: the amax floor 'eps' is a backend fact (no default)")
    if g["o_a_weight_fmt"] != "bf16":
        reasons.append(f"o_a_weight_fmt {g['o_a_weight_fmt']!r}: o_a reads its dequantised weight rounded to bf16")
    if g["p_fmt"] not in P_FMTS:
        reasons.append(f"p_fmt {g['p_fmt']!r} is not one of {P_FMTS}")
    if g["swa_fmt"] not in FP8_FMTS or not _num(g["swa_fp8_max"]) or g["swa_fp8_max"] > FP8_MAX.get(g["swa_fmt"], 0):
        reasons.append(f"swa_fmt {g['swa_fmt']!r} / swa_fp8_max {g['swa_fp8_max']!r}: an fp8 record format and a "
                       f"max within it")
    if not _num(g["record_amax_floor"]) or g["record_amax_floor"] <= 0:
        reasons.append(f"record_amax_floor {g['record_amax_floor']!r} must be > 0")
    if not _num(g["rms_eps"]) or g["rms_eps"] <= 0:
        reasons.append(f"rms_eps {g['rms_eps']!r} must be > 0")
    if not isinstance(g["nan_keys_zero"], bool):
        reasons.append(f"nan_keys_zero {g['nan_keys_zero']!r} must be a bool")
    if g["max_splits"] > 64:
        reasons.append(f"max_splits {g['max_splits']} > 64")
    p = {}
    if has_cmp:
        r = g["compress_ratio"]
        if not isinstance(g["overlap"], bool):
            reasons.append(f"overlap {g['overlap']!r} must be a bool")
        if g["cmp_fmt"] not in FP8_FMTS or not _num(g["cmp_fp8_max"]) or \
                g["cmp_fp8_max"] > FP8_MAX.get(g["cmp_fmt"], 0):
            reasons.append(f"cmp_fmt {g['cmp_fmt']!r} / cmp_fp8_max {g['cmp_fp8_max']!r}: an fp8 record format "
                           f"and a max within it")
        if g["proj_fmt"] != "fp32":
            reasons.append(f"proj_fmt {g['proj_fmt']!r}: the compressor state rows are fp32")
        if r < 2 or r * (2 if g["overlap"] else 1) > 256:
            reasons.append(f"compress_ratio {r}: pooling spans 2 .. 256 state rows")
        if g["state_entries_per_page"] < 1:
            reasons.append("state_entries_per_page must be >= 1")
    if has_idx:
        ih, idim, k = g["index_heads"], g["index_dim"], g["index_topk"]
        if idim != 2 * WAVE:
            reasons.append(f"index_dim {idim}: one wave holds an index head (2 dims per lane = {2 * WAVE})")
        if ih % NW or (ih * idim // 2) % THREADS:
            reasons.append(f"index_heads {ih} must be a multiple of {NW} with heads x dim / 2 a multiple of {THREADS}")
        if ih > 64 or ih % 16:
            reasons.append(f"index_heads {ih}: a multiple of 16 (fp8 MFMA head blocks), at most 64")
        if g["key_entries_per_page"] % 16:
            reasons.append(f"key_entries_per_page {g['key_entries_per_page']}: a multiple of 16 (16-entry score groups "
                           "share a page)")
        if idim - rope < 0 or (idim - rope) % 2:
            reasons.append(f"index_dim {idim} - rope_dim {rope} must be even and >= 0")
        for kf, km in (("key_fmt", "key_fp8_max"), ("iq_fmt", "iq_fp8_max")):
            if g[kf] not in FP8_FMTS or not _num(g[km]) or g[km] > FP8_MAX.get(g[kf], 0):
                reasons.append(f"{kf} {g[kf]!r} / {km} {g[km]!r}: an fp8 format and a max within it")
        if g["iq_fmt"] != FNUZ:
            reasons.append(f"iq_fmt {g['iq_fmt']!r}: the index q is rounded through e4m3fnuz")
        if g["key_read_fmt"] != FNUZ:
            reasons.append(f"key_read_fmt {g['key_read_fmt']!r}: the scores' fp8 MFMA reads the key bytes as e4m3fnuz")
        if g["key_scale"] != "fp32":
            reasons.append(f"key_scale {g['key_scale']!r}: the index-key pages hold one fp32 scale per entry")
        if g["relu_nan"] != "maxnum":
            reasons.append(f"relu_nan {g['relu_nan']!r}: the template's relu is IEEE maxNum (a NaN key scores 0)")
        if g["weights_fold_fmt"] != "fp32":
            reasons.append(f"weights_fold_fmt {g['weights_fold_fmt']!r}: the head weights fold in fp32")
        if k > 64 * THREADS:
            reasons.append(f"index_topk {k} too large")
        for kk in ("index_softmax_scale", "index_head_scale", "iq_amax_floor"):
            if not _num(g[kk]) or g[kk] <= 0:
                reasons.append(f"{kk} {g[kk]!r} must be a positive number")
    # weights / caches
    wmap, cmap = g["weights"], g["caches"]
    if not isinstance(wmap, dict) or not isinstance(cmap, dict):
        return _fail(reasons + ["op_params weights / caches must be {role: attribute path}"])
    roles = dict(W_ROLES, **(W_ROLES_CMP if has_cmp else {}), **(W_ROLES_IDX if has_idx else {}))
    croles = dict(C_ROLES, **(C_ROLES_CMP if has_cmp else {}), **(C_ROLES_IDX if has_idx else {}))
    spec_w = set(op_spec.get("weights") or [])
    for role in roles:
        path = wmap.get(role)
        if not isinstance(path, str) or not path:
            reasons.append(f"weights has no path for role {role!r}")
        elif path not in spec_w:
            reasons.append(f"weights[{role!r}] = {path!r} is not one of op_spec.weights")
    for role in croles:
        if not isinstance(cmap.get(role), str) or not cmap.get(role):
            reasons.append(f"caches has no module path for role {role!r}")
    rsm = g["w_row_strides"] if isinstance(g["w_row_strides"], dict) else {}
    kdims = {"qkv": hidden, "q_b": ql, "o_a": (nh * hd) // max(1, og), "o_b": og * ol}
    if has_idx:
        kdims["index_q_b"] = ql
    pre = {"qkv": g["qkv_layout"] == "bpreshuffle_16x16", "o_b": g["o_b_layout"] == "bpreshuffle_16x16"}
    for role, kd in kdims.items():
        v = rsm.get(role)
        if not _is_int(v) or v < kd or v % 8:
            reasons.append(f"w_row_strides[{role!r}] = {v!r}: a row stride (elements, multiple of 8) >= K {kd}")
        elif pre.get(role) and v != kd:
            reasons.append(f"w_row_strides[{role!r}] = {v}: a B-preshuffled weight is packed (row stride = K {kd})")
    if reasons:
        return _fail(reasons)
    if has_idx:
        extra = g["index_topk"]
    elif has_cmp:
        n = g["max_model_len"] // g["compress_ratio"]
        extra = -(-n // 128) * 128
    else:
        extra = 0
    # attention splits (a tuning rule, not the backend's: the split structure is below the tolerance, see
    # template.md): every split one tile at the longest key list (window + selection), at most 64
    splits = max(1, min(64, -(-(g["window"] + extra) // g["tile"])))
    p = {
        "WIDTH": w, "HIDDEN": hidden, "TP": tp, "AR": tp > 1, "AR_ROUND": ar_round, "N_HEADS": nh, "HEAD_DIM": hd,
        "ROPE_DIM": rope, "Q_LORA": ql, "O_GROUPS": og, "O_LORA": ol, "EPS": float(g["rms_eps"]),
        "SCALE": float(hd) ** -0.5, "SELECT": sel, "WINDOW": g["window"],
        "RATIO": g["compress_ratio"] if has_cmp else 0, "OVERLAP": bool(g["overlap"]) if has_cmp else False,
        "INDEX_HEADS": g["index_heads"] if has_idx else 0, "INDEX_DIM": g["index_dim"] if has_idx else 0,
        "INDEX_TOPK": g["index_topk"] if has_idx else 0,
        "INDEX_SM_SCALE": float(g["index_softmax_scale"]) if has_idx else 0.0,
        "INDEX_HEAD_SCALE": float(g["index_head_scale"]) if has_idx else 0.0,
        "SPLITS": splits, "TILE": g["tile"], "QUANT_BLOCK": 64, "SWA_FMT": g["swa_fmt"],
        "SWA_FP8_MAX": float(g["swa_fp8_max"]), "SWA_FLOOR": float(g["record_amax_floor"]),
        "SWA_EPB": g["swa_entries_per_page"],
        "CMP_FMT": g["cmp_fmt"] if has_cmp else OCP, "CMP_FP8_MAX": float(g["cmp_fp8_max"]) if has_cmp else 448.0,
        "CMP_FLOOR": float(g["record_amax_floor"]), "CMP_EPB": g["cmp_entries_per_page"] if has_cmp else 1,
        "KEY_FMT": g["key_fmt"] if has_idx else OCP, "KEY_FP8_MAX": float(g["key_fp8_max"]) if has_idx else 448.0,
        "KEY_READ_FMT": g["key_read_fmt"] if has_idx else FNUZ,
        "IK_EPB": g["key_entries_per_page"] if has_idx else 1,
        "STATE_EPB": g["state_entries_per_page"] if has_cmp else 1,
        "IQ_FMT": g["iq_fmt"] if has_idx else FNUZ, "IQ_FP8_MAX": float(g["iq_fp8_max"]) if has_idx else 224.0,
        "IQ_FLOOR": float(g["iq_amax_floor"]) if has_idx else 1e-4,
        "ACT_FP8_MAX": float(aq.get("fp8_max", FP8_MAX[FNUZ])), "ACT_EPS": float(aq["eps"]),
        "QQ_EPS": float(qq.get("eps", 1e-12)), "P_FMT": g["p_fmt"], "NAN_KEYS_ZERO": bool(g["nan_keys_zero"]),
        "QKV_PRESHUFFLE": g["qkv_layout"] == "bpreshuffle_16x16",
        "OB_PRESHUFFLE": g["o_b_layout"] == "bpreshuffle_16x16",
        "W_QKV_RS": rsm["qkv"], "W_QB_RS": rsm["q_b"], "W_OA_RS": rsm["o_a"], "W_OB_RS": rsm["o_b"],
        "W_IQB_RS": rsm["index_q_b"] if has_idx else 0,
    }
    for role, key in dict(W_ROLES, **W_ROLES_CMP, **W_ROLES_IDX).items():
        p[key] = wmap.get(role, "") if role in roles else ""
    for role, key in dict(C_ROLES, **C_ROLES_CMP, **C_ROLES_IDX).items():
        p[key] = cmap.get(role, "") if role in croles else ""
    p.update(X_PORT=x_port, POS_PORT=pos_port, OUT_PORT=out_port, MAX_BLOCKS=MAX_BLOCKS, THREADS=THREADS)
    est = estimate(p)
    if est["lds_bytes"] > LDS_LIMIT:
        return _fail([f"LDS {est['lds_bytes']} B > {LDS_LIMIT}"], p)
    return {"ok": True, "params": p, "reasons": [], "estimate": est}


def estimate(p):
    """Resources from the parameters (formulas, no measurement): LDS of the largest phase, the scratch (ws without
    the indexer keys + the flags), a VGPR bound from the widest live set (the attention task's 32 accumulators +
    the decode of a key group, or the scores' INDEX_HEADS accumulators)."""
    hd, ck = p["HEAD_DIM"], p["TILE"]
    qrow = 2 * hd + 16
    lds = max(64 + 16 * qrow + ck * qrow + 16 * ck * 4, 64 + max(1, p["INDEX_HEADS"] * p["INDEX_DIM"]) * 2,
              64 + 1024 + 8 * THREADS + 64)
    words = (p["Q_LORA"] + hd + 2 * (2 if p["OVERLAP"] else 1) * (hd + p["INDEX_DIM"]) + p["Q_LORA"]
             + 3 * p["N_HEADS"] * hd + 2 * p["INDEX_HEADS"] * p["INDEX_DIM"] + p["SPLITS"] * p["N_HEADS"] * (hd + 2)
             + p["O_GROUPS"] * p["O_LORA"] + max(1, p["INDEX_TOPK"]))
    w = int(p.get("WIDTH", 1))
    flags = 8 * MAX_BLOCKS * 8 * w
    vgpr = min(512, max(32 + 2 + 64 + 40, p["INDEX_HEADS"] + 48, 8 * (p["HIDDEN"] // 512) * 2 + 40))
    note = "plus 4 B per compressed entry of the index-key cache (indexer keys) in ws"
    if w > 1:
        note += (f"; {w} decode rows run in turn: ws is shared by the rows, the flags have a region per row; the "
                 f"weights are read once per row")
    return {"vgpr": vgpr, "lds_bytes": lds, "scratch_bytes": 4 * words + flags,
            "scratch": [{"name": "ws", "dtype": "u32", "elems": words},
                        {"name": "flags", "dtype": "u64", "elems": 8 * MAX_BLOCKS * w}],
            "note": note}


ORDER = ("WIDTH", "HIDDEN", "TP", "AR", "AR_ROUND", "N_HEADS", "HEAD_DIM", "ROPE_DIM", "Q_LORA", "O_GROUPS",
         "O_LORA", "EPS", "SCALE", "SELECT", "WINDOW", "RATIO", "OVERLAP", "INDEX_HEADS", "INDEX_DIM", "INDEX_TOPK",
         "INDEX_SM_SCALE", "INDEX_HEAD_SCALE", "SPLITS", "TILE", "QUANT_BLOCK", "SWA_FMT", "SWA_FP8_MAX",
         "SWA_FLOOR", "SWA_EPB", "CMP_FMT", "CMP_FP8_MAX", "CMP_FLOOR", "CMP_EPB", "KEY_FMT", "KEY_FP8_MAX",
         "KEY_READ_FMT", "IK_EPB", "STATE_EPB", "IQ_FMT", "IQ_FP8_MAX", "IQ_FLOOR", "ACT_FP8_MAX", "ACT_EPS",
         "QQ_EPS", "P_FMT", "NAN_KEYS_ZERO", "QKV_PRESHUFFLE", "OB_PRESHUFFLE", "W_QKV_RS", "W_QB_RS",
         "W_OA_RS", "W_OB_RS", "W_IQB_RS", "W_QKV", "W_QKV_S", "W_Q_NORM",
         "W_KV_NORM", "W_QB", "W_QB_S", "W_OA", "W_OA_S", "W_OB", "W_OB_S", "W_SINK", "W_ROTARY", "W_CMP",
         "W_CMP_APE", "W_CMP_NORM", "W_IDX_CMP", "W_IDX_CMP_APE", "W_IDX_CMP_NORM", "W_IDX_QB", "W_IDX_QB_S",
         "W_IDX_W", "C_SWA", "C_CMP", "C_IDX_KEY", "C_CMP_STATE", "C_IDX_STATE", "X_PORT", "POS_PORT", "OUT_PORT",
         "MAX_BLOCKS", "THREADS")


def render(params):
    """The parameter block of ``stage_sparse_latent_attn.py`` for ``params``."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    lines += [f"{k} = {params[k]!r}" for k in ORDER]
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def parse_block(src):
    """{name: value} of a source's parameter block (the inverse of ``render``)."""
    import ast
    m = BLOCK_RE.search(src)
    if not m:
        raise ValueError("no parameter block")
    out = {}
    for node in ast.parse(m.group(0)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def fill(src, params, *, device_fn=None):
    """``stage_sparse_latent_attn.py``'s source with the parameter block replaced and -- with ``device_fn`` --
    the device function renamed to the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if device_fn and device_fn != "stage_sparse_latent_attn":
        out = re.sub(r"\bstage_sparse_latent_attn\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_sparse_latent_attn.py")) as fh:
        return fh.read()


# fit-params (V2): the values each numerics switch may take (a declaration only; nothing here reads it).
CANDIDATES = {
    "p_fmt": P_FMTS,
    "nan_keys_zero": (True, False),
    "@allreduce.round": AR_ROUNDS,
    "@allreduce.order": AR_ORDERS,
}
