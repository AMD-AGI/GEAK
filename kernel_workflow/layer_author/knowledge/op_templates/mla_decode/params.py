"""Template parameters of ``mla_decode``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes, port names and the weight paths come from ``op_spec`` (the ``q_nope [rows, heads, nope]``,
  ``q_pe [rows, heads, rope]``, ``kv_c [rows, latent]`` and ``k_pe [rows, rope]`` inputs, the output and
  ``weights``), so they cannot drift from ``stages.json``. The output's shape is the stage cut:
  ``[rows, heads * v]`` -> ``ABSORB_OUT = "in_kernel"`` (the stage applies ``W_UV``), ``[rows, heads,
  latent]`` -> ``"separate"`` (a following linear stage applies it);
- ``op_params["kv_select"]`` (optional; absent = ``"contiguous"``, the template before it existed):
  ``"index_list"`` attends the positions an int32 ``[rows, N_SEL]`` input names (sparse MLA: the indexer
  stage's top-k hand-off, canonical order, ``-1`` padding) instead of ``0 .. L - 1``; ``N_SEL`` and the port
  come from ``op_spec``;
- the backend facts come from ``op_params``: the cache format, scale and layout (as strides), the
  rounding points (absorbed query, read-back cache element, softmax numerator, latent output), the
  KV tile and the split rule, the softmax scale and the ``W_UK`` / ``W_UV`` layouts (as strides).
  They are invisible in the op signature, so there is no defensible default: a missing one is a
  rejection, not a guess.

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes
the stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import os
import re

WAVE = 64
TILE_COLS = 16
# cvt_pk_fp8_f32 / cvt_f32_fp8 are the arch's fp8: FNUZ on gfx942, OCP e4m3 on gfx950. A format the
# arch does not have would silently round through the other one.
ARCH_FP8 = {"gfx942": "fp8_e4m3fnuz", "gfx950": "fp8_e4m3"}
FMTS = ("", "bf16") + tuple(sorted(set(ARCH_FP8.values())))
KV_FMTS = ("bf16",) + tuple(sorted(set(ARCH_FP8.values())))
BF16_OR_NONE = ("", "bf16")
KV_SCALES = ("", "div")
KV_WRITES = ("fold",)
ABSORBS = ("in_kernel", "separate")
# Which positions a row attends (optional op_param, version 3): "contiguous" = 0 .. L - 1 (every template
# before it); "index_list" = the entries of an int32 [rows, N_SEL] input port (the first min(L, N_SEL)
# entries, -1 / out-of-row entries skipped).
KV_SELECTS = ("contiguous", "index_list")
INT_DTYPES = ("int32", "i32", "torch.int32")
IDX_NAMES = ("topk_indices", "topk_idx", "indices", "index_list", "idx")
# Version 2 geometry mirrored from stage_mla_decode (the stage computes the same from its parameter
# block): heads per attention task, chunk cap, LDS cap; see geometry().
HMAX = 16
CHUNK_CAP = 128
LDS_CAP = 65536
MB = 16
# VGPRs (.amdhsa_next_free_vgpr: the VGPRs plus the AGPRs after accum_offset) at 256 threads, upper
# bounds of the gfx942 builds of the bench shapes ($SCR/U3/isa_final): a bf16 cache read as stored
# (the operands are the cache bits) 262, a converted cache (fp8, scaled, three-part) 363-376. Rows,
# rounds, chunks and W_UV column groups are loops, so the width and the context do not enter.
VGPR_RAW = 288
VGPR_CVT = 400
# Above 256 threads a wave has at most 256: only the converted single-part path (an fp8 / scaled cache
# read back to bf16, a bf16 query and numerator) was measured to fit (254 at 512 threads, no scratch);
# the bf16-as-stored and three-part paths spill there and are refused.
VGPR_CVT_LOW = 256
# A wave holds its latent span's score operands (LATENT / (4 * waves) dims per lane); past this the
# span would not fit next to the round's registers.
MAX_SPAN = 64
# An index list carries each round's raw entries next to its pages and words (two rounds in flight) and the
# validity masks: a few more registers than the contiguous walk.
VGPR_IDX = 16
# The finish task of a one-row (WIDTH 1) in_kernel stage loads its W_UV column groups before its wait
# (stage_mla_decode.WUV_PREFETCH): per lane ceil(V_DIM / 16 / waves) groups x 16 columns x LATENT / 64 dims,
# as bf16 pairs. Up to 128 such words (v 128 at 4 waves) the measured builds stay at 262-376; more (v 256:
# 256 words) pushes the kernel past 256 arch VGPRs into AGPR spill, measured 496 (contiguous) / 506
# (index_list) at 16 heads, latent 512, v 256 ($SCR/I3, gate/i3_gate_new1): estimate the whole file then.
WUV_PREFETCH_WORDS = 128
VGPR_MAX = 512

REQUIRED = ("kv_write", "kv_fmt", "kv_scale", "kv_read_fmt", "block_size", "bt_stride", "kv_strides",
            "scale", "tile", "splits_max", "split_work", "q_lat_fmt", "q_fmt", "p_fmt", "o_lat_fmt",
            "w_fmt", "w_uk_strides")
# Keys a switch makes required: {switch: {value: [keys required when op_params[switch] == value]}}
# (backend_table.validate checks a table covers them for every value its rule can produce). The
# only kv_write this template has is "fold", whose keys are all in REQUIRED already.
CONDITIONAL_REQUIRED = {"kv_write": {"fold": []}}
# Optional switches: absent means what every backend table written before them states by omission.
# ``kv_select`` absent = "contiguous"; "index_list" needs no further op_params (N_SEL and the index port are
# the op_spec's), so it is not in CONDITIONAL_REQUIRED.
OPTIONAL = ("kv_select",)
# Render values that mean "off" for the regression check (task book 7.2): KV_SELECT "contiguous" is the
# pre-variant walk (IDX_PORT "" and N_SEL 0 are generic off values).
OFF_VALUES = {"KV_SELECT": ("contiguous",)}
# Required by the stage cut (op_spec), not by a switch: the W_UV layout when the stage applies it.
REQUIRED_IN_KERNEL = ("w_uv_strides",)
# The cache as element strides of the physical buffer: one latent "head" per position, the rope
# part ``rope_offset`` elements past the latent part of the same position.
KV_STRIDES = ("page", "pos", "rope_offset")
WUK_STRIDES = ("head", "nope", "lat")
WUV_STRIDES = ("head", "lat", "v")
# The device function's port arguments and the parameter that renames each (fill).
PORT_ARGS = {"port_q_nope": "Q_NOPE_PORT", "port_q_pe": "Q_PE_PORT", "port_kv_c": "KV_C_PORT",
             "port_k_pe": "K_PE_PORT", "port_out": "OUT_PORT", "port_idx": "IDX_PORT"}
# Accepted port names, in preference order (else the positional rule in _ports).
NAMES = {"q_nope": ("q_nope", "ql_nope_in", "q_nope_in"), "q_pe": ("q_pe", "q_rope", "q_pe_rot"),
         "kv_c": ("kv_c", "kv_c_normed", "k_c_normed", "kv_latent", "latent"), "k_pe": ("k_pe", "k_rope", "k_pe_rot")}
# Leaf names of the weights in op_spec.weights.
WUK_LEAVES = ("W_UK_T", "W_UK")
WUV_LEAVES = ("W_UV",)
KSCALE_LEAVES = ("_k_scale", "k_scale")

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)
# The index list's hand-off wait: a contiguous stage has no such port and must not name it (the stage gate
# checks every io call against the stage's ports), so fill drops the block.
IDX_WAIT_RE = re.compile(r"^[ \t]*# --- index hand-off waits .*?^[ \t]*# --- end of index hand-off waits ---\n",
                         re.S | re.M)


def geometry(params, width=None):
    """The stage's derived layout for ``params`` (stage_mla_decode computes the same constants):
    heads per attention task ``hg``, groups ``ng``, chunks per group and row ``nc``, the task count, the
    waves' latent span ``lw``, the round length ``rp`` and the LDS / workspace bytes."""
    w = int(width if width is not None else params["WIDTH"])
    nh, lat, rope, tile = int(params["N_HEADS"]), int(params["LATENT"]), int(params["ROPE"]), int(params["TILE"])
    nw = max(1, int(params["THREADS"]) // WAVE)
    esize = 1 if str(params["KV_FMT"]).startswith("fp8") else 2
    hg = max(c for c in range(1, min(nh, HMAX) + 1) if nh % c == 0) if nh > 0 else 1
    ng = nh // hg if hg else 0
    nc = max(1, min(int(params["SPLITS_MAX"]), CHUNK_CAP))
    lw = lat // nw
    kq = lw // 4
    rp = max(32, tile)
    nbr = rp // MB
    c_parts = 1 if (params["KV_READ_FMT"] == "bf16" or not params["KV_SCALE"]) else 3
    seb = 2 if c_parts == 1 else esize
    rowb = lw * seb + 16
    sc_buf = nw * nbr * WAVE * 16
    ks_bytes = nw * rp * rowb
    rkpw = -(-(rope // MB) // nw)
    cur_bytes = nw * 4 * (kq * esize + rkpw * 4 * esize)
    nsb = 2 if 2 * sc_buf + ks_bytes + cur_bytes <= LDS_CAP else 1
    pstride = 4 + lat
    ab_nsub = max(1, int(params["THREADS"]) // (lat // 8)) if lat >= 8 else 1
    lds = max(nsb * sc_buf + ks_bytes + cur_bytes, 4 * w * int(params["NOPE"]) * (1 + ab_nsub * lat // max(1, int(params["NOPE"]))),
              4 * nw * pstride * w)
    ws_head = -(-(4 * nh + 8 * ng) // 256) * 256
    ws = ws_head + 4 * w * nh * lat + 4 * w * nh * nc * pstride
    return {"hg": hg, "ng": ng, "nc": nc, "tasks": nh + w * ng * nc + nh, "waves": nw, "lw": lw, "rp": rp,
            "c_parts": c_parts, "raw_bf16": esize == 2 and not params["KV_SCALE"], "lds_bytes": lds, "ws_bytes": ws}


def lds_bytes(params, width=None):
    """The stage's static LDS (stage_mla_decode.lds_bytes): the attention round's partial scores (one or
    two buffers), each wave's staged rows and current-token words; the absorb's rows and partials; the
    finish's per-wave states -- the largest."""
    return geometry(params, width)["lds_bytes"]


def required_for(op_params, op_spec=None):
    """The op_params keys ``derive`` requires for this ``op_params`` (its ``kv_write``) and, with
    ``op_spec``, its stage cut (an ``in_kernel`` output needs the ``W_UV`` layout)."""
    keys = list(REQUIRED)
    for switch, by_value in CONDITIONAL_REQUIRED.items():
        keys += [k for k in by_value.get((op_params or {}).get(switch), []) if k not in keys]
    if op_spec is not None:
        outs = op_spec.get("outputs") or []
        if len(outs) == 1 and len(_dims(outs[0].get("shape", ""))) == 2:
            keys += [k for k in REQUIRED_IN_KERNEL if k not in keys]
    return keys


def _dims(shape):
    """``"[w, 16, 192]"`` -> ``["w", 16, 192]``; unparseable entries stay strings."""
    out = []
    for p in str(shape).strip("[] ").split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"\d+", p) else p)
    return out


def _named(xs, names):
    for n in names:
        for x in xs or []:
            if x.get("name") == n:
                return x
    return None


def _kind(op_spec, part, port):
    """``handoff`` / ``layer_input`` / ``layer_output`` of ``port``: the skeleton's word, else the
    op_spec port's own ``kind``, else hand-off."""
    sk = ((op_spec.get("skeleton") or {}).get(part) or {}).get(port["name"]) or {}
    return sk.get("kind") or port.get("kind") or "handoff"


def _int_dict(v, keys, positive=False):
    return isinstance(v, dict) and sorted(v) == sorted(keys) and all(
        isinstance(v[k], int) and not isinstance(v[k], bool) and (v[k] > 0 if positive else v[k] >= 0)
        for k in keys)


def _reserved():
    """Identifiers of the template's code a port name must not shadow (the device function takes its
    ports as keyword arguments, and fill renames them)."""
    tree = ast.parse(template_source())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.keyword) and n.arg:
            out.add(n.arg)
        elif isinstance(n, ast.alias):
            out.add((n.asname or n.name).split(".")[0])
    return out - set(PORT_ARGS) - set(PORT_ARGS.values())


def _ports(op_spec, reasons):
    """``{role: port}`` for q_nope / q_pe / kv_c / k_pe and the output, or None with reasons.

    By name first (:data:`NAMES`); a stage with exactly four inputs whose names are not recognised
    is read positionally: the two ``[rows, heads, dim]`` inputs are q_nope then q_pe, the two
    ``[rows, dim]`` inputs kv_c then k_pe, in op_spec order."""
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    got = {role: _named(ins, names) for role, names in NAMES.items()}
    if any(v is None for v in got.values()):
        if len(ins) == 4:
            three = [x for x in ins if len(_dims(x.get("shape", ""))) == 3
                     and not (_dims(x.get("shape", ""))[1] == 1 and x is ins[-1])]
            two = [x for x in ins if x not in three]
            if len(three) == 2 and len(two) == 2:
                got = {"q_nope": three[0], "q_pe": three[1], "kv_c": two[0], "k_pe": two[1]}
    missing = [r for r, v in got.items() if v is None]
    if missing:
        reasons.append(f"inputs {[x.get('name') for x in ins]}: no {missing} (expected q_nope [rows, heads, nope], "
                       f"q_pe [rows, heads, rope], kv_c [rows, latent], k_pe [rows, rope], by the names "
                       f"{ {r: n[0] for r, n in NAMES.items()} } or in that order)")
        return None
    if len(outs) != 1:
        reasons.append(f"outputs {[o.get('name') for o in outs]} are not exactly one: the template writes "
                       "o_lat [rows, heads, latent] or the v-projected [rows, heads * v]")
        return None
    got["out"] = outs[0]
    return got


def _index_port(op_spec, op_params, reasons):
    """``(op_spec without its int32 inputs, the index-list port or None, kv_select)``. A contiguous stage has
    no int32 input (one is a reason); an index-list stage has exactly one, ``[rows, N_SEL]``."""
    sel = op_params.get("kv_select", "contiguous")
    if sel not in KV_SELECTS:
        reasons.append(f"kv_select {sel!r} is not one of {KV_SELECTS}")
    ins = op_spec.get("inputs") or []
    ints = [x for x in ins if str(x.get("dtype") or "bf16") in INT_DTYPES]
    if not ints:
        if sel == "index_list":
            reasons.append(f"kv_select 'index_list' but no int32 input among {[x.get('name') for x in ins]}: the "
                           "index list ([rows, N_SEL] int32, the indexer's top-k hand-off) is a port of the stage")
        return op_spec, None, sel
    rest = dict(op_spec, inputs=[x for x in ins if x not in ints])
    if sel != "index_list":
        reasons.append(f"int32 input(s) {[x.get('name') for x in ints]}: an index-list input needs kv_select = "
                       "'index_list' (a contiguous stage attends 0 .. L - 1 and reads no index)")
        return rest, None, sel
    if len(ints) > 1:
        named = _named(ints, IDX_NAMES)
        if named is None:
            reasons.append(f"int32 inputs {[x.get('name') for x in ints]}: more than one, none named "
                           f"{IDX_NAMES}: which one is the index list?")
            return rest, None, sel
        ints = [named]
    return rest, ints[0], sel


def verify_reasons(p, q_per_req):
    """Why a chain verify step of ``q_per_req`` (Q) query tokens per request cannot run on this template: always
    for Q > 1 (refused, see the reason). A per-token row expansion (row i: request i // Q, length P_r + i % Q + 1) is
    NOT exact here: the template only has ``kv_write`` "fold", whose one writer task (the absorb task of head 0)
    stores every row's latent while the attention tasks of the other heads wait only for their own head's absorb
    flag -- so row (r, j) would read positions P_r .. P_r + j - 1 of its request while another task of the same launch
    may still be writing them; and the split count is computed in the kernel from the rows' lengths (the decode
    rule), while the backend runs its MTP / verify kernels (qlen > 1) with their own split / tiling."""
    if q_per_req is None or q_per_req == 1 and not isinstance(q_per_req, bool):
        return []
    if isinstance(q_per_req, bool) or not isinstance(q_per_req, int) or q_per_req < 1:
        return [f"q_per_req {q_per_req!r}: query tokens per request must be an int >= 1"]
    return [f"q_per_req {q_per_req}: mla_decode runs one query token per request -- a verify row (r, j) would "
            f"read positions P_r .. P_r + j - 1 that the fold's writer task (absorb head 0) stores in this launch "
            f"unordered with the other heads' attention tasks (the template has no kv_write 'none'), and the "
            f"backend's verify kernels (qlen > 1) split / tile differently from the decode rule the kernel computes"]


def derive(op_spec, op_params, *, gfx="gfx942", width=None, q_per_req=None):
    """``{"ok", "params", "reasons", "estimate"}``. ``q_per_req`` Q > 1 (a chain verify step) is refused: see
    :func:`verify_reasons`."""
    d = _derive(op_spec, op_params, gfx=gfx, width=width)
    vr = verify_reasons(d["params"], q_per_req)
    if vr:
        d = dict(d, ok=False, reasons=list(d["reasons"]) + vr)
    return d


def _derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    op_spec, idx_port, kv_select = _index_port(op_spec, op_params, reasons)
    ports = _ports(op_spec, reasons)
    if ports is None:
        return {"ok": False, "params": {}, "reasons": reasons, "estimate": {}}
    dims = {r: _dims(x.get("shape", "")) for r, x in ports.items()}
    qn, qp, kc, kpe, od = dims["q_nope"], dims["q_pe"], dims["kv_c"], dims["k_pe"], dims["out"]
    if len(kpe) == 3 and kpe[1] == 1:                    # vLLM hands k_pe over as [T, 1, rope]
        kpe = [kpe[0], kpe[2]]
    if (len(qn) != 3 or len(qp) != 3 or len(kc) != 2 or len(kpe) != 2 or len(od) not in (2, 3)
            or not all(isinstance(z, int) for z in qn[1:] + qp[1:] + kc[1:] + kpe[1:] + od[1:])):
        return {"ok": False, "params": {}, "estimate": {},
                "reasons": [f"ports {ports['q_nope'].get('shape')} / {ports['q_pe'].get('shape')} / "
                            f"{ports['kv_c'].get('shape')} / {ports['k_pe'].get('shape')} -> "
                            f"{ports['out'].get('shape')} are not q_nope [rows, heads, nope], q_pe [rows, heads, "
                            "rope], kv_c [rows, latent], k_pe [rows, rope] -> [rows, heads * v] or [rows, heads, "
                            "latent] with constant dims: this template computes one query token per row"]}
    for role, x in ports.items():
        if (x.get("dtype") or "bf16") != "bf16":
            reasons.append(f"port {x.get('name')} is {x.get('dtype')}: this template reads and writes bf16 ports")
        part = "outputs" if role == "out" else "inputs"
        if _kind(op_spec, part, x) != "handoff":
            reasons.append(f"port {x.get('name')} is a {_kind(op_spec, part, x)}: this template's ports are all "
                           "hand-offs between stages (wait / sc1 loads, sc1 stores / publish)")

    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])
    p["N_HEADS"], p["NOPE"], p["ROPE"], p["LATENT"] = qn[1], qn[2], qp[2], kc[1]
    if qp[1] != p["N_HEADS"]:
        reasons.append(f"q_pe has {qp[1]} heads, q_nope {p['N_HEADS']}")
    if kpe[1] != p["ROPE"]:
        reasons.append(f"k_pe has {kpe[1]} rope dims, q_pe {p['ROPE']}")
    if len(od) == 3:
        p["ABSORB_OUT"], p["V_DIM"] = "separate", 0
        if od[1] != p["N_HEADS"] or od[2] != p["LATENT"]:
            reasons.append(f"output {ports['out'].get('shape')} is 3-D but not [rows, {p['N_HEADS']}, {p['LATENT']}] "
                           "(o_lat): a separate W_UV stage takes the latent output")
    else:
        p["ABSORB_OUT"] = "in_kernel"
        p["V_DIM"] = od[1] // p["N_HEADS"] if p["N_HEADS"] else 0
        if not p["N_HEADS"] or od[1] % p["N_HEADS"]:
            reasons.append(f"output width {od[1]} is not a multiple of {p['N_HEADS']} heads")
    given = op_params.get("absorb_out")
    if given is not None and given != p["ABSORB_OUT"]:
        reasons.append(f"op_params absorb_out {given!r} disagrees with the output shape {ports['out'].get('shape')} "
                       f"({p['ABSORB_OUT']!r}): the stage cut decides it")

    missing = [k for k in required_for(op_params, op_spec) if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend "
                       f"(read them off the kernels op_spec.native_sources names), and a wrong "
                       f"guess is worth percents of the output, so the template refuses to default them")
        return {"ok": False, "params": p, "reasons": reasons, "estimate": {}}

    if op_params["kv_write"] not in KV_WRITES:
        reasons.append(f"kv_write {op_params['kv_write']!r} is not one of {KV_WRITES}: this template writes the "
                       "current token's latent itself (its kv_c / k_pe inputs); a cache another stage already "
                       "wrote is not in it")
    p["KV_WRITE"] = op_params["kv_write"]
    p["KV_SELECT"], p["N_SEL"], p["IDX_PORT"] = kv_select, 0, ""
    if idx_port is not None:
        xd = _dims(idx_port.get("shape", ""))
        nsel = xd[1] if len(xd) == 2 and isinstance(xd[1], int) else None
        if nsel is None or nsel <= 0 or nsel % TILE_COLS:
            reasons.append(f"index list {idx_port.get('name')} {idx_port.get('shape')} is not [rows, N_SEL] with a "
                           f"constant N_SEL that is a positive multiple of {TILE_COLS} (the hand-off's column tiles)")
        else:
            p["N_SEL"] = nsel
        if _kind(op_spec, "inputs", idx_port) != "handoff":
            reasons.append(f"port {idx_port.get('name')} is a {_kind(op_spec, 'inputs', idx_port)}: the index list is "
                           "the indexer stage's hand-off (wait / sc1 loads)")
        p["IDX_PORT"] = idx_port["name"]
    if int(op_spec.get("tp") or 1) > 1:
        # U1: the multi-rank bench sums row-parallel partials; the latent cache write per rank is not modelled there
        reasons.append(f"a tp {op_spec.get('tp')} stage: the latent cache write across ranks is not in the template "
                       f"(the attention cut keeps it in a tp 1 stage per rank)")
    kv = op_params["kv_fmt"] or ""
    if kv not in KV_FMTS:
        reasons.append(f"kv_fmt {kv!r} is not one of {KV_FMTS}")
    elif kv.startswith("fp8") and kv != ARCH_FP8.get(gfx):
        reasons.append(f"kv_fmt {kv!r} is not {gfx}'s fp8 ({ARCH_FP8.get(gfx)}): the hardware convert this "
                       "template emits would round through the other format")
    p["KV_FMT"] = kv
    for key, name, allowed in (("kv_scale", "KV_SCALE", KV_SCALES), ("kv_read_fmt", "KV_READ_FMT", BF16_OR_NONE),
                               ("q_lat_fmt", "Q_LAT_FMT", BF16_OR_NONE), ("o_lat_fmt", "O_LAT_FMT", BF16_OR_NONE)):
        v = op_params[key] or ""
        if v not in allowed:
            reasons.append(f"{key} {v!r} is not one of {allowed}")
        p[name] = v
    if kv == "bf16" and p["KV_SCALE"]:
        reasons.append("kv_scale is set on a bf16 cache: the backends read here scale only an fp8 cache")
    if op_params["q_fmt"]:
        reasons.append(f"q_fmt {op_params['q_fmt']!r}: a query quantised to fp8 before the attention (an fp8 "
                       "attention kernel) is not in this template")
    pf = op_params["p_fmt"] or ""
    if pf not in FMTS:
        reasons.append(f"p_fmt {pf!r} is not one of {FMTS}")
    elif pf.startswith("fp8") and pf != ARCH_FP8.get(gfx):
        reasons.append(f"p_fmt {pf!r} is not {gfx}'s fp8 ({ARCH_FP8.get(gfx)})")
    p["P_FMT"] = pf
    if p["ABSORB_OUT"] == "separate" and p["O_LAT_FMT"] != "bf16":
        reasons.append(f"o_lat_fmt {p['O_LAT_FMT']!r} with a separate W_UV stage: the latent output port is bf16, "
                       "so cutting there is only the backend's numerics when it rounds o_lat to bf16")
    if op_params["w_fmt"] != "bf16":
        reasons.append(f"w_fmt {op_params['w_fmt']!r}: only bf16 W_UK / W_UV (the dequantised kv_b_proj split) "
                       "are in this template; an fp8 / mxfp4 batched-GEMM weight is not")
    p["W_FMT"] = "bf16"

    p["BLOCK_SIZE"] = int(op_params["block_size"])
    p["BT_STRIDE"] = int(op_params["bt_stride"])
    p["TILE"] = int(op_params["tile"])
    p["SPLITS_MAX"] = int(op_params["splits_max"])
    p["SPLIT_WORK"] = int(op_params["split_work"])
    p["SCALE"] = float(op_params["scale"])
    if p["BLOCK_SIZE"] <= 0 or p["TILE"] <= 0 or p["SPLITS_MAX"] <= 0 or p["BT_STRIDE"] <= 0:
        reasons.append(f"block_size {p['BLOCK_SIZE']}, tile {p['TILE']}, splits_max {p['SPLITS_MAX']} and "
                       f"bt_stride {p['BT_STRIDE']} must all be positive")
    if p["SPLIT_WORK"] < 0:
        reasons.append(f"split_work {p['SPLIT_WORK']} is negative (0 = a fixed split count)")
    if not p["SCALE"] > 0:
        reasons.append(f"scale {p['SCALE']} is not positive")

    st = op_params["kv_strides"]
    if not _int_dict(st, KV_STRIDES):
        reasons.append(f"kv_strides {st!r} is not {{{', '.join(KV_STRIDES)}}} of non-negative ints: a layout "
                       "whose latent and rope parts are not one position apart by the same stride (separate "
                       "planes, a shuffled page) needs another template")
        st = dict.fromkeys(KV_STRIDES, 0)
    p["KV_PAGE_STRIDE"], p["KV_POS_STRIDE"], p["KV_ROPE_OFFSET"] = st["page"], st["pos"], st["rope_offset"]
    if p["KV_PAGE_STRIDE"] and p["KV_POS_STRIDE"]:
        if p["KV_ROPE_OFFSET"] < p["LATENT"]:
            reasons.append(f"kv_strides put the rope part at element {p['KV_ROPE_OFFSET']}, inside the "
                           f"{p['LATENT']} latent dims of the same position")
        if p["KV_ROPE_OFFSET"] + p["ROPE"] > p["KV_POS_STRIDE"]:
            reasons.append(f"kv_strides pos {p['KV_POS_STRIDE']} is shorter than one position's rope_offset "
                           f"{p['KV_ROPE_OFFSET']} + {p['ROPE']} rope dims")
        if p["KV_PAGE_STRIDE"] < p["BLOCK_SIZE"] * p["KV_POS_STRIDE"]:
            reasons.append(f"kv_strides page {p['KV_PAGE_STRIDE']} is shorter than block_size {p['BLOCK_SIZE']} "
                           f"positions of stride {p['KV_POS_STRIDE']}")
    else:
        reasons.append("kv_strides page and pos must be positive")

    ws = op_params["w_uk_strides"]
    if not _int_dict(ws, WUK_STRIDES, positive=True):
        reasons.append(f"w_uk_strides {ws!r} is not {{{', '.join(WUK_STRIDES)}}} of positive ints")
        ws = dict.fromkeys(WUK_STRIDES, 0)
    p["WUK_HEAD_STRIDE"], p["WUK_NOPE_STRIDE"], p["WUK_LAT_STRIDE"] = ws["head"], ws["nope"], ws["lat"]
    if p["ABSORB_OUT"] == "in_kernel":
        vs = op_params["w_uv_strides"]
        if not _int_dict(vs, WUV_STRIDES, positive=True):
            reasons.append(f"w_uv_strides {vs!r} is not {{{', '.join(WUV_STRIDES)}}} of positive ints")
            vs = dict.fromkeys(WUV_STRIDES, 0)
        p["WUV_HEAD_STRIDE"], p["WUV_LAT_STRIDE"], p["WUV_V_STRIDE"] = vs["head"], vs["lat"], vs["v"]
    else:
        p["WUV_HEAD_STRIDE"] = p["WUV_LAT_STRIDE"] = p["WUV_V_STRIDE"] = 0

    p["Q_NOPE_PORT"], p["Q_PE_PORT"] = ports["q_nope"]["name"], ports["q_pe"]["name"]
    p["KV_C_PORT"], p["K_PE_PORT"], p["OUT_PORT"] = ports["kv_c"]["name"], ports["k_pe"]["name"], ports["out"]["name"]
    reserved = _reserved()
    for n in [ports[role]["name"] for role in ("q_nope", "q_pe", "kv_c", "k_pe", "out")] + (
            [p["IDX_PORT"]] if p["IDX_PORT"] else []):
        if not str(n).isidentifier() or n in reserved:
            reasons.append(f"port name {n!r} is not an identifier or collides with a name in the template's code; "
                           "the device function takes its ports as keyword arguments")

    wk, wv, kscale, other = _weights(op_spec)
    if wk is None:
        reasons.append(f"weights {op_spec.get('weights')}: no W_UK (a path ending in {WUK_LEAVES}, the [heads, nope, "
                       "latent] view of the dequantised kv_b_proj the backend multiplies q_nope with)")
    if p["ABSORB_OUT"] == "in_kernel" and wv is None:
        reasons.append(f"weights {op_spec.get('weights')}: no W_UV (a path ending in {WUV_LEAVES}), which an in-kernel "
                       "v projection needs")
    if other:
        reasons.append(f"weights {other}: not W_UK / W_UV / the cache scale; this template reads no other tensor")
    p["WUK_PATH"] = wk or ""
    p["WUV_PATH"] = (wv or "") if p["ABSORB_OUT"] == "in_kernel" else ""
    # The cache scale lives on the attention module that holds W_UK (vLLM: MLAAttention._k_scale).
    if p["KV_SCALE"]:
        p["KSCALE_PATH"] = kscale or (wk.rsplit(".", 1)[0] + "._k_scale" if wk and "." in wk else "_k_scale")
    else:
        p["KSCALE_PATH"] = ""

    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)
    if p["THREADS"] % WAVE or p["THREADS"] < WAVE:
        reasons.append(f"THREADS {p['THREADS']} is not a positive multiple of {WAVE}")
    for name in ("LATENT", "ROPE") + (("V_DIM",) if p["ABSORB_OUT"] == "in_kernel" else ()):
        if p[name] <= 0 or p[name] % WAVE:
            reasons.append(f"{name} {p[name]} is not a positive multiple of {WAVE}: the wave-cooperative "
                           "striping gives every lane the same number of dims")
    if p["NOPE"] <= 0:
        reasons.append(f"NOPE {p['NOPE']} is not positive")
    if p["WIDTH"] < 1:
        reasons.append(f"width {p['WIDTH']} is not positive")
    lpl = p["LATENT"] // WAVE
    nw = max(1, p["THREADS"] // WAVE)
    if p["TILE"] > 0 and p["TILE"] % MB:
        reasons.append(f"tile {p['TILE']} is not a multiple of {MB}: a tile is whole 16-position MFMA blocks here")
    if p["LATENT"] > 0 and p["LATENT"] % (WAVE * nw):
        reasons.append(f"LATENT {p['LATENT']} is not a multiple of {WAVE * nw} ({nw} waves x 64): every wave "
                       "owns an equal latent span of whole 64-dim groups")
    elif p["LATENT"] // (4 * nw) > MAX_SPAN:
        reasons.append(f"{p['LATENT'] // (4 * nw)} latent dims per score lane is over {MAX_SPAN}: a latent this "
                       "wide for this block needs more waves")
    est = {}
    if not reasons:
        geo = geometry(p)
        single = geo["c_parts"] == 1 and p["Q_LAT_FMT"] == "bf16" and bool(p["P_FMT"])
        vg = VGPR_RAW if geo["raw_bf16"] else VGPR_CVT
        if p["KV_SELECT"] == "index_list":
            vg += VGPR_IDX
        if p["ABSORB_OUT"] == "in_kernel" and p["WIDTH"] == 1 and \
                -(-(p["V_DIM"] // TILE_COLS) // nw) * TILE_COLS * (p["LATENT"] // WAVE) // 2 > WUV_PREFETCH_WORDS:
            vg = VGPR_MAX
        if nw > 4:
            vg = VGPR_CVT_LOW if (single and not geo["raw_bf16"]) else max(vg, VGPR_CVT)
        est = {"vgpr": vg,
               # exactly what the stage allocates (stage_mla_decode.lds_bytes)
               "lds_bytes": geo["lds_bytes"], "scratch_bytes": 0, "threads": p["THREADS"], "waves": nw,
               "lat_per_lane": lpl,
               # absorb tasks (one per head), attention tasks (row x head group x chunk), finish tasks
               # (one per head); the attention task's heads and the chunks per group and row
               "tasks": geo["tasks"], "heads_per_task": geo["hg"], "chunks": geo["nc"],
               "workspace_bytes": geo["ws_bytes"]}
        if est["lds_bytes"] > LDS_CAP:
            reasons.append(f"{est['lds_bytes']} bytes of LDS (tile {p['TILE']}: a round of {geo['rp']} staged "
                           f"positions) is over {LDS_CAP}")
        if est["vgpr"] > 512 // max(1, -(-nw // 4)):
            reasons.append(f"estimated {est['vgpr']} VGPRs: {p['THREADS']} threads leave "
                           f"{512 // max(1, -(-nw // 4))} per wave")
    if not est:
        return {"ok": False, "params": p, "reasons": reasons, "estimate": {}}
    budget = (sk.get("budget") or {}).get("vgpr")
    if budget and est["vgpr"] > int(budget):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget}")
    lds = (sk.get("budget") or {}).get("lds_bytes")
    if lds is not None and est["lds_bytes"] > int(lds):
        reasons.append(f"estimated {est['lds_bytes']} bytes of LDS over the skeleton's budget {lds}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def _weights(op_spec):
    """``(W_UK path, W_UV path, cache-scale path, other paths)`` out of ``op_spec.weights`` (by leaf)."""
    wk = wv = ks = None
    other = []
    for w in op_spec.get("weights") or []:
        path = w.get("name") if isinstance(w, dict) else str(w)
        leaf = str(path).rsplit(".", 1)[-1]
        if leaf in WUK_LEAVES and wk is None:
            wk = path
        elif leaf in WUV_LEAVES and wv is None:
            wv = path
        elif leaf in KSCALE_LEAVES and ks is None:
            ks = path
        else:
            other.append(path)
    return wk, wv, ks, other


def skeleton_ports(params):
    """The ports as a layer skeleton tiles them: a ``[rows, heads, dim]`` port moves one head (all
    rows) at a time, a ``[rows, n]`` port 16 columns. Absorb task h waits for head h of q_nope (task 0
    also for all of kv_c / k_pe: it writes the cache); an attention task waits for its heads of q_pe and
    all of kv_c / k_pe (it attends the current token); finish task h publishes its head of o_lat, or
    its ``V_DIM / 16`` column tiles of the flat ``[rows, heads * v]`` output. ``tasks`` counts all three
    kinds (``geometry``)."""
    head = {"dim": 1, "size": 1}
    cols = {"dim": 1, "size": TILE_COLS}
    nh = int(params["N_HEADS"])

    def hand(unit, n):
        return {"unit": unit, "tiles": int(n), "kind": "handoff"}

    ins = {params["Q_NOPE_PORT"]: hand(head, nh), params["Q_PE_PORT"]: hand(head, nh),
           params["KV_C_PORT"]: hand(cols, int(params["LATENT"]) // TILE_COLS),
           params["K_PE_PORT"]: hand(cols, int(params["ROPE"]) // TILE_COLS)}
    if params.get("KV_SELECT") == "index_list":
        # the index list [rows, N_SEL] as 16-column tiles; every attention task waits for all of it
        ins[params["IDX_PORT"]] = hand(cols, int(params["N_SEL"]) // TILE_COLS)
    if params["ABSORB_OUT"] == "in_kernel":
        outs = {params["OUT_PORT"]: hand(cols, nh * int(params["V_DIM"]) // TILE_COLS)}
    else:
        outs = {params["OUT_PORT"]: hand(head, nh)}
    return {"inputs": ins, "outputs": outs, "tasks": geometry(params)["tasks"]}


ORDER = ("WIDTH", "N_HEADS", "NOPE", "ROPE", "LATENT", "V_DIM", "ABSORB_OUT", "KV_WRITE", "KV_SELECT", "N_SEL",
         "KV_FMT", "KV_SCALE",
         "KV_READ_FMT", "BLOCK_SIZE", "BT_STRIDE", "KV_PAGE_STRIDE", "KV_POS_STRIDE", "KV_ROPE_OFFSET", "SCALE",
         "TILE", "SPLITS_MAX", "SPLIT_WORK", "Q_LAT_FMT", "P_FMT", "O_LAT_FMT", "W_FMT", "WUK_HEAD_STRIDE",
         "WUK_NOPE_STRIDE", "WUK_LAT_STRIDE", "WUV_HEAD_STRIDE", "WUV_LAT_STRIDE", "WUV_V_STRIDE", "Q_NOPE_PORT",
         "Q_PE_PORT", "KV_C_PORT", "K_PE_PORT", "OUT_PORT", "IDX_PORT", "WUK_PATH", "WUV_PATH", "KSCALE_PATH",
         "THREADS")
NOTES = {
    "WIDTH": "decode rows per call; one build per width",
    "N_HEADS": "query heads on this rank",
    "NOPE": "q_nope head dim (absorbed through W_UK)",
    "ROPE": "rope dims of q_pe / k_pe, a multiple of 64",
    "LATENT": "latent (kv_lora) dims, a multiple of 64",
    "V_DIM": 'v head dim of W_UV (0 with ABSORB_OUT "separate")',
    "ABSORB_OUT": '"in_kernel": out = o_lat . W_UV; "separate": out = o_lat',
    "KV_WRITE": '"fold": this stage writes the current token\'s latent + rope key',
    "KV_SELECT": '"contiguous": attend positions 0 .. L - 1; "index_list": the IDX_PORT entries',
    "N_SEL": 'entries per row of the index list (0 without KV_SELECT "index_list")',
    "KV_FMT": "cache element format",
    "KV_SCALE": '"div": cache = x / k_scale, read back * k_scale; "" = no scale',
    "KV_READ_FMT": 'round a read-back cache element to this; "" = keep fp32',
    "BLOCK_SIZE": "cache positions per page",
    "BT_STRIDE": "block_table row stride in int32 elements",
    "KV_PAGE_STRIDE": "cache elements between consecutive pages",
    "KV_POS_STRIDE": "cache elements between positions of one page",
    "KV_ROPE_OFFSET": "cache elements from the latent to the rope part of a position",
    "SCALE": "softmax scale (descales folded in)",
    "TILE": "the backend's KV tile length",
    "SPLITS_MAX": "split count (SPLIT_WORK 0) or its cap",
    "SPLIT_WORK": "positions per split before the count doubles; 0 = fixed SPLITS_MAX",
    "Q_LAT_FMT": 'round the absorbed query to this; "" = keep fp32',
    "P_FMT": 'round the softmax numerator to this; "" = keep fp32',
    "O_LAT_FMT": 'round o_lat to this before W_UV; "" = keep fp32',
    "W_FMT": "W_UK / W_UV element format",
    "WUK_HEAD_STRIDE": "W_UK elements between heads",
    "WUK_NOPE_STRIDE": "W_UK elements between nope dims",
    "WUK_LAT_STRIDE": "W_UK elements between latent dims",
    "WUV_HEAD_STRIDE": "W_UV elements between heads",
    "WUV_LAT_STRIDE": "W_UV elements between latent dims",
    "WUV_V_STRIDE": "W_UV elements between v dims",
    "Q_NOPE_PORT": "q_nope input port name",
    "Q_PE_PORT": "q_pe input port name",
    "KV_C_PORT": "current-token latent input port name",
    "K_PE_PORT": "current-token rope key input port name",
    "OUT_PORT": "output port name",
    "IDX_PORT": 'with KV_SELECT "index_list": the int32 index-list input port name',
    "WUK_PATH": "W_UK's attribute path on the framework layer",
    "WUV_PATH": 'W_UV\'s attribute path ("" without ABSORB_OUT in_kernel)',
    "KSCALE_PATH": 'the fp32 cache scale\'s attribute path ("" without KV_SCALE)',
    "THREADS": "threads per block, from the skeleton",
}


def render(params):
    """The parameter block of ``stage_mla_decode.py`` for ``params``."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER:
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_mla_decode.py``'s source with the parameter block replaced, the ``port_*`` arguments and io
    port literals renamed to the stage's port names (the fused kernel passes ports by name, and the gate
    wants every io call to name a real port), and -- with ``device_fn`` -- the device function renamed
    to the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if params.get("KV_SELECT") != "index_list":
        out = IDX_WAIT_RE.sub("", out)
    for arg, key in PORT_ARGS.items():
        if params.get(key):
            out = re.sub(rf"\b{arg}\b", params[key], out)
    if device_fn and device_fn != "stage_mla_decode":
        out = re.sub(r"\bstage_mla_decode\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_mla_decode.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "q_fmt": FMTS,
    "p_fmt": FMTS,
    "q_lat_fmt": BF16_OR_NONE,
    "o_lat_fmt": BF16_OR_NONE,
    "kv_read_fmt": BF16_OR_NONE,
    "kv_scale": KV_SCALES,
}
