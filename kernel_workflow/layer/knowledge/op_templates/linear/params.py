"""Template parameters of ``linear``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes, port names and the weight / scale / bias paths come from ``op_spec`` (the ``[rows, K]``
  input; the output ports -- one ``[rows, N]`` port, or several ``[rows, n]`` / ``[rows, heads, dim]``
  ports that split ``N`` contiguously in their op_spec order; ``weights``), so they cannot drift from
  ``stages.json``; the port kinds come from ``op_spec.skeleton``;
- the backend facts come from ``op_params``: the weight's loaded format and its layout as strides,
  for an fp8 block-scaled weight the block shape, the scale layout and the activation quant the
  backend runs before the GEMM, and the epilogue: whether a gated activation follows a merged
  gate | up projection (``epilogue``), and then the gate / up row layout and the two bf16 roundings
  around the activation. They are invisible in the op signature -- skipping the activation quant
  alone doubles the error against the backend -- so there is no defensible default: a missing one
  is a rejection, not a guess.

A weight that was B-preshuffled after load is described by its tile geometry (``w_preshuffle`` a dict
of tile sizes and element strides, never a backend name); its block scale may sit under another
attribute name (``w_scale_attr``). Both add nothing to the parameters of a row-major shape.

Which keys are required depends on the weight format, the activation quant, the bias and the
epilogue: :data:`REQUIRED` always, :data:`CONDITIONAL_REQUIRED` per ``epilogue`` value (read by
``backend_table.validate``), and :func:`required_for` lists them for one ``op_params``.

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes
the stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import math
import os
import re
import struct

WAVE = 64
TILE_COLS = 16
VEC = 8
# cvt_pk_fp8_f32 / cvt_f32_fp8 are the arch's fp8: FNUZ on gfx942, OCP e4m3 on gfx950. A format
# the arch does not have would silently round through the other one.
ARCH_FP8 = {"gfx942": "fp8_e4m3fnuz", "gfx950": "fp8_e4m3"}
W_FMTS = ("bf16",) + tuple(sorted(set(ARCH_FP8.values())))
ACT_SCALES = ("fp32", "ue8m0")
ACT_OPS = ("div", "mul_recip")
# The largest finite value of each fp8 format: the activation quant's ``act_max`` (the value a group's
# amax maps to) may be smaller -- vLLM's C / Triton group quant uses 224 on FNUZ -- but not larger.
FP8_FINFO_MAX = {"fp8_e4m3fnuz": 240.0, "fp8_e4m3": 448.0}
BIAS_FMTS = ("", "bf16")
# The gated activations after a merged gate | up projection, as vLLM's act-and-mul ops compute them
# (activation.py SiluAndMul / GeluAndMul(approximate="tanh") / SwigluOAIAndMul / SituAndMul).
EPILOGUES = ("", "silu_mul", "gelu_tanh_mul", "swigluoai", "situ_mul", "silu_mul_clamp")
EPILOGUE_REFUSED = {}
GATE_UPS = ("concat", "interleaved")
EPI_FMTS = ("", "bf16")
MAX_OUTPUTS = 4
# How a tp > 1 stage's standalone launcher rounds the all-reduced fp32 sum of the bf16 partials:
# round to nearest even, or truncate (aiter's custom all-reduce on gfx94x).
AR_ROUNDS = ("rne", "trunc")
# W8: the order that all-reduce adds the ranks' partials in fp32 (stages.json allreduce.order; absent = "exact",
# the float64 sum the reference had before, which the launcher builds as rank_asc). "rank_asc" p0 + p1 + ...
# (aiter 0.1.29 every path; mk_runtime's allreduce_sum), "self_first" rank r from p_r (older aiter LL / LL128),
# "owner_first" from the element's reduce-scatter owner (older aiter 2stage), or a size bucket of them resolved
# per build width ({"bytes<=N": order, ..., "else": order}, see ref_stage_lib.parse_order).
AR_ORDER_KEY = "@allreduce.order"
AR_ORDERS = ("exact", "rank_asc", "self_first", "owner_first")
AR_PACK_BYTES = 16
# An upper bound, not a model: per lane, CPW columns (x 2 rows with an epilogue) x 8 weights,
# 8 activations and WIDTH x CPW (x 2) accumulators, plus addresses; measured on the bench shapes
# (see template.md).
VGPR_BASE = 72
VGPR_PER_ACC = 4

REQUIRED = ("weight_fmt", "w_strides", "w_preshuffle", "epilogue")
REQUIRED_FP8 = ("block", "scale_strides", "act_fmt", "act_group", "act_scale", "act_eps")
# act_max (V14): the fp8 value a group's amax maps to -- the format's finite max (aiter's HIP quant) or
# 224 on FNUZ (vLLM's C op and Triton quant); required whenever the activation is quantised.
REQUIRED_ACT = ("act_scale_op", "act_q_op", "act_max")
REQUIRED_BIAS = ("bias_fmt",)
_EPI = ["gate_up_layout", "epi_in_fmt", "epi_act_fmt"]
# Keys an epilogue value makes required (backend_table.validate checks a table covers them for every
# epilogue its rule can produce). situ_mul (V14): SituAndMul's beta and linear_beta (None = up is not
# clipped).
CONDITIONAL_REQUIRED = {"epilogue": {"": [], "silu_mul": list(_EPI), "gelu_tanh_mul": list(_EPI),
                                     "swigluoai": _EPI + ["epi_alpha", "epi_limit"],
                                     "situ_mul": _EPI + ["epi_beta", "epi_linear_beta"],
                                     # A1: SiLU-and-mul with the gate clamped above at epi_limit and the up
                                     # value clamped to [-epi_limit, epi_limit] (a clamped SwiGLU)
                                     "silu_mul_clamp": _EPI + ["epi_limit"]}}
# A1: a B-preshuffled weight (``w_preshuffle`` a dict, not False). Element (n, k) of the logical [rows, K]
# weight sits at  (n // n) * n_tile + (n % n) * n_in + (k // k) * k_tile + (k % k) * k_in  of the tensor the
# backend holds (the dict's ``n`` / ``k`` are the tile's rows and its contiguous K run; strides in elements).
# The device code reads one 8-byte word at a time, so a K run must hold whole words and be contiguous.
W_TILE_KEYS = ("n", "k", "n_tile", "k_tile", "n_in", "k_in")
WORD_BYTES = 8
# B2: which weight rows each output port reads (``op_params.out_rows``: one list of segments per output port, in
# op_spec order). A port's columns are its segments one after the other; column ``j`` of a segment
# {cols, off, run, stride} is weight row  off + (j // run) * stride + j % run  (a contiguous range: run = cols; a
# per-head interleave, e.g. rows [a_0 | b_0 | a_1 | b_1 ...] with runs of ``d``: run d, stride 2 d). Absent = the
# pre-B2 cut: the ports are contiguous row ranges in op_spec order. The segments of all ports together must read
# every weight row exactly once (a permutation of the rows: no row computed twice, none dropped).
OUT_ROW_KEYS = ("cols", "off", "run", "stride")
MAX_SEGMENTS = 4
# Parameter keys rendered only when their switch is on (absent = the "off" value set in stage_linear.py
# after the block), so the parameter blocks and params of shapes without them stay byte-identical.
OPTIONAL_ORDER = ("W_TILE", "OUT_ROWS", "AR_ORDER")
PORT_ARGS = {"port_x": "X_PORT", "port_out": "OUT_PORT"}
# New parameter keys whose "off" value (the behaviour before they existed) is not a falsy one: ACT_MAX
# of a shape with an activation quant was the format's finite max before V14 (240 FNUZ / 448 OCP).
OFF_VALUES = {"ACT_MAX": [240.0, 448.0]}

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)
PUBLISH_RE = re.compile(r"^# --- output ports .*?^# --- end of output ports -+$", re.S | re.M)


def required_for(op_params, op_spec=None):
    """The op_params keys ``derive`` requires for this ``op_params`` (its weight format, activation
    quant and epilogue) and, with ``op_spec``, its weights (a bias needs ``bias_fmt``)."""
    op_params = op_params or {}
    keys = list(REQUIRED)
    if str(op_params.get("weight_fmt", "")).startswith("fp8"):
        keys += list(REQUIRED_FP8)
        if op_params.get("act_fmt"):
            keys += list(REQUIRED_ACT)
    for switch, by_value in CONDITIONAL_REQUIRED.items():
        v = op_params.get(switch)
        keys += [k for k in (by_value.get(v, []) if isinstance(v, str) else []) if k not in keys]
    if op_spec is not None and _weights(op_spec, op_params.get("w_scale_attr") or None)[2] is not None:
        keys += list(REQUIRED_BIAS)
    return keys


def _dims(shape):
    """``"[w, 4096]"`` -> ``["w", 4096]``; unparseable entries stay strings."""
    out = []
    for p in str(shape).strip("[] ").split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"\d+", p) else p)
    return out


def _kind(op_spec, part, port):
    """``handoff`` / ``layer_input`` / ``layer_output`` of ``port``: the skeleton's word, else the
    op_spec port's own ``kind``, else hand-off (the stricter contract)."""
    sk = ((op_spec.get("skeleton") or {}).get(part) or {}).get(port["name"]) or {}
    return sk.get("kind") or port.get("kind") or "handoff"


def _reserved():
    """Identifiers of the template's code (not its docstrings) a port name must not shadow."""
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
    return out - set(PORT_ARGS)


def _weights(op_spec, scale_attr=None):
    """``(weight, scale, bias)`` attribute paths out of ``op_spec.weights`` (by their last name). A block
    scale the backend keeps under another attribute name (e.g. a module-level tensor a post-load repack
    created) is named by ``scale_attr`` (op_params ``w_scale_attr``); without it only the framework's
    ``weight_scale_inv`` / ``weight_scale`` are scales."""
    got = {"weight": None, "scale": None, "bias": None}
    other = []
    roles = {"weight": "weight", "weight_scale_inv": "scale", "weight_scale": "scale", "bias": "bias"}
    if isinstance(scale_attr, str) and scale_attr and scale_attr not in roles:
        roles[scale_attr] = "scale"
    for p in op_spec.get("weights") or []:
        leaf = str(p).rsplit(".", 1)[-1]
        role = roles.get(leaf)
        if role is None or got[role] is not None:
            other.append(p)
        else:
            got[role] = str(p)
    return got["weight"], got["scale"], got["bias"], other


def _int_dict(v, keys):
    return isinstance(v, dict) and sorted(v) == sorted(keys) and all(
        isinstance(v[k], int) and not isinstance(v[k], bool) for k in keys)


def _outputs(op_spec, reasons):
    """``[{port, n0, n1, head, handoff}]`` of the output ports in op_spec order (``head`` 0 for a
    ``[rows, n]`` port, else the head dim of a ``[rows, heads, dim]`` one), or None when a port's
    shape is not one of those with constant sizes."""
    got, n0 = [], 0
    for o in op_spec.get("outputs") or []:
        od = _dims(o.get("shape", ""))
        if len(od) == 2 and isinstance(od[1], int):
            cols, head = od[1], 0
        elif len(od) == 3 and isinstance(od[1], int) and isinstance(od[2], int):
            cols, head = od[1] * od[2], od[2]
            if od[1] <= 0 or od[2] <= 0:
                reasons.append(f"output {o.get('name')} {o.get('shape')} has an empty head axis")
                return None
        else:
            return None
        got.append({"port": o.get("name"), "n0": n0, "n1": n0 + cols, "head": head,
                    "handoff": _kind(op_spec, "outputs", o) == "handoff"})
        n0 += cols
    return got


def _float(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _on_bf16_grid(v):
    """``v`` is exactly a bf16 value (its fp32 bits end in 16 zero bits)."""
    try:
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
    except (OverflowError, struct.error):
        return False
    return struct.unpack("<f", struct.pack("<I", bits))[0] == v and not bits & 0xFFFF


PERF_KEYS = ("vec", "split_k")
VECS = (8, 16)
SPLITS = (1, 2, 4, 8)
CUS = 304                  # MI300X-class CU count: a split is only offered while its tasks fit one wave of blocks
# Kernel-time model (P2, docs/perf_tools.md), fitted by least squares to 32 rocprofv3
# measurements of this kernel at 256 threads (development-model stage shapes and bench shapes; vec 8 / 16, split
# 1 / 2 / 4 / 8):
#   us = c0 + c1 * rounds * steps + c2 * rounds * steps * wbytes / 64 + c3 * rounds * steps * fp8 * width + c4 * split
# rounds = task rounds per block (tasks / min(tasks, CUS)), steps = K steps of one task (K / split / (vec * 64)),
# wbytes = weight bytes one lane loads per step. Fit error: median 11.8 %, max 42 % (a 32-task N = 512 shape). It
# ranks the perf candidates; it is not a timing guarantee. Data and fit: <dev>/perf_dev_v2/proto/fit_model.*.
PRED_COEF = (1.4876, -0.1155, 1.4235, 0.6977, 3.8731)


def _apply_perf(p, perf, fp8, ports, reasons):
    """Render ``VEC`` / ``SPLIT_K`` / ``KSEG`` from a perf dict, with the reasons it cannot run."""
    perf = dict(perf or {})
    unknown = sorted(k for k in perf if k not in PERF_KEYS)
    if unknown:
        reasons.append(f"perf keys {unknown} are not linear perf parameters {PERF_KEYS}")
    vec, split = int(perf.get("vec", 8)), int(perf.get("split_k", 1))
    # rendered at their off values without perf: VEC16 False, SPLIT_K 0 (= no split), KSEG 0
    p["VEC16"] = vec == 16
    p["SPLIT_K"] = split if split > 1 else 0
    p["KSEG"] = 0
    if vec not in VECS:
        reasons.append(f"perf vec {vec}: one of {VECS} (K elements per lane per step)")
    if p["ACT_FMT"] and p["ACT_GROUP"] % vec:
        reasons.append(f"perf vec {vec} does not divide the activation quant group {p['ACT_GROUP']}")
    if split not in SPLITS:
        reasons.append(f"perf split_k {split}: one of {SPLITS}")
    if p["SPLIT_K"] > 1:
        gran = vec
        for g in ((p["ACT_GROUP"] if p["ACT_FMT"] else 0), (p["BLOCK_K"] if fp8 else 0)):
            if g:
                gran = gran * g // math.gcd(gran, g)
        p["KSEG"] = -(-p["K"] // (p["SPLIT_K"] * gran)) * gran
        if (p["SPLIT_K"] - 1) * p["KSEG"] >= p["K"]:
            reasons.append(f"perf split_k {p['SPLIT_K']}: K {p['K']} in segments of {p['KSEG']} leaves one empty")
        if any(o["head"] for o in ports):
            reasons.append("perf split_k > 1 needs 16-column tiles (no head-tiled port)")
        if p.get("AR"):
            reasons.append("perf split_k > 1 with the tp > 1 all-reduce launcher is not supported")


def pred_kernel_us(p):
    """``PRED_COEF`` model of this kernel's time for a rendered parameter block ``p`` (µs, one call)."""
    nw = max(1, int(p["THREADS"]) // WAVE)
    rpc = 2 if p.get("EPILOGUE") else 1
    vec, split = (16 if p.get("VEC16") else 8), max(1, int(p.get("SPLIT_K") or 1))
    steps = -(-(-(-int(p["K"]) // split)) // (vec * WAVE))
    tasks = skeleton_ports(p)["tasks"]
    rounds = -(-tasks // max(1, min(tasks, CUS)))
    fp8 = p["W_FMT"] != "bf16"
    wbytes = vec * (1 if fp8 else 2) * (TILE_COLS // nw) * rpc
    c = PRED_COEF
    us = (c[0] + c[1] * rounds * steps + c[2] * rounds * steps * wbytes / 64.0
          + c[3] * rounds * steps * (1 if fp8 else 0) * int(p["WIDTH"]) + c[4] * (1 if split > 1 else 0))
    return round(max(us, 1.0), 2)


def _estimate(p):
    nw = max(1, p["THREADS"] // WAVE)
    cpw = TILE_COLS // nw
    rpc = 2 if p["EPILOGUE"] else 1
    vgpr = VGPR_BASE + VGPR_PER_ACC * p["WIDTH"] * cpw * rpc
    if p.get("VEC16"):
        vgpr += 16 * cpw * rpc          # the second 8 weights per row in flight (measured 108 at cpw 4, 256 with rpc 2)
    if int(p.get("SPLIT_K") or 0) > 1:
        vgpr += 4
    est = {"vgpr": vgpr, "lds_bytes": 0, "scratch_bytes": 0, "threads": p["THREADS"], "cols_per_wave": cpw,
           # One task per output tile (16 columns of a [rows, n] port, one head of a [rows, heads, dim] port),
           # over all rows -- times SPLIT_K with a split
           "tasks": skeleton_ports(p)["tasks"]}
    if int(p.get("SPLIT_K") or 0) > 1:
        est["ws_bytes"] = 4 * (est["tasks"] * p["WIDTH"] * rpc * TILE_COLS + est["tasks"] // p["SPLIT_K"])
    if p.get("K") and p.get("N"):
        est["pred_kernel_us"] = pred_kernel_us(p)
    return est


def perf_menu(params):
    """The perf candidates of a derived parameter block for ``skeleton_spec draft --perf-plan``: ``[{"perf",
    "threads", "estimate"}]`` -- the default ({} = the pre-perf kernel), vec 16, and a K split while its tasks fit
    one wave of blocks (each also with vec 16). Only candidates that derive."""
    out = []
    tiles = skeleton_ports(dict(params, SPLIT_K=0))["tasks"]
    cands = [{}, {"vec": 16}]
    for s in SPLITS[1:]:
        if tiles * s <= CUS:
            cands += [{"split_k": s}, {"vec": 16, "split_k": s}]
    fp8 = params["W_FMT"] != "bf16"
    for perf in cands:
        p, reasons = dict(params), []
        _apply_perf(p, perf, fp8, _ports_of(p), reasons)
        if reasons:
            continue
        out.append({"perf": perf, "threads": p["THREADS"], "estimate": _estimate(p)})
    return out


def _tile(p, shuf, fp8, reasons):
    """``W_TILE`` of a B-preshuffled weight from ``w_preshuffle`` (sizes and element strides), with the
    reasons the device code cannot read it: a K run that is not contiguous or does not hold whole 8-byte
    words, tiles that do not divide the weight, or strides that are not one dense permutation of the
    ``[rows, K]`` tensor the backend holds (``w_strides`` must be that tensor's own: row K, col 1)."""
    if not _int_dict(shuf, W_TILE_KEYS) or any(shuf[k] <= 0 for k in W_TILE_KEYS):
        reasons.append(f"w_preshuffle {shuf!r} is not {{{', '.join(W_TILE_KEYS)}}} of positive ints (tile rows, "
                       "tile K run, and the element strides of a tile row / K run / row in a tile / element "
                       "in a run)")
        return
    before = len(reasons)
    tn, tk = shuf["n"], shuf["k"]
    rows = 2 * p["N"] if p["EPILOGUE"] else p["N"]
    per_word = WORD_BYTES // (1 if fp8 else 2)
    if shuf["k_in"] != 1:
        reasons.append(f"w_preshuffle k_in {shuf['k_in']}: the K run of a tile is not contiguous; this template "
                       "reads 8-byte words of consecutive K")
    if tk % per_word:
        reasons.append(f"w_preshuffle k {tk}: a tile's K run does not hold whole 8-byte words ({per_word} "
                       f"{'fp8' if fp8 else 'bf16'} elements), so one lane load would straddle two runs")
    if rows % tn or p["K"] % tk:
        reasons.append(f"w_preshuffle tile {tn} x {tk} does not divide the weight [{rows}, {p['K']}]")
    if p["W_ROW_STRIDE"] != p["K"]:
        reasons.append(f"w_preshuffle with w_strides row {p['W_ROW_STRIDE']}: the tiles are read from the dense "
                       f"[rows, K] tensor the backend holds (row stride K = {p['K']}); a padded one is not "
                       "implemented")
    if len(reasons) > before:
        return
    # one dense permutation of [0, rows * K): the strides, sorted, must be a mixed radix of the extents
    dims = sorted((s, e) for s, e in ((shuf["k_in"], tk), (shuf["n_in"], tn), (shuf["k_tile"], p["K"] // tk),
                                      (shuf["n_tile"], rows // tn)) if e > 1)
    span = 1
    for stride, extent in dims:
        if stride != span:
            reasons.append(f"w_preshuffle strides {shuf} are not one dense permutation of the [{rows}, {p['K']}] "
                           "weight (overlapping or gapped tiles)")
            return
        span *= extent
    p["W_TILE"] = {k: int(shuf[k]) for k in ("n", "k", "n_tile", "k_tile", "n_in")}


def _out_rows(p, orows, ports, reasons):
    """``OUT_ROWS`` from ``out_rows`` (B2): per output port (op_spec order) its weight-row segments
    ``{cols, off, run, stride}`` -- column ``j`` of a segment reads weight row ``off + (j // run) * stride +
    j % run`` -- with the reasons the device code cannot read them: a map that does not match the ports'
    columns, or that is not one permutation of the weight's rows (a row read twice, a row past the weight; a row
    no port reads always shows as one of those two, see the invariant at the end)."""
    if p["EPILOGUE"]:
        reasons.append(f"out_rows with epilogue {p['EPILOGUE']!r}: the activated output's rows are fixed by "
                       "gate_up_layout; a row map of output ports is for a plain projection")
        return
    if not isinstance(orows, list) or len(orows) != len(ports):
        reasons.append(f"out_rows {orows!r} is not one list of row segments per output port ({len(ports)} ports "
                       f"{[o['port'] for o in ports]}, in op_spec order)")
        return
    rows = p["N"]
    seen = bytearray(rows)
    for o, segs in zip(ports, orows):
        cols = o["n1"] - o["n0"]
        if (not isinstance(segs, list) or not 1 <= len(segs) <= MAX_SEGMENTS
                or not all(_int_dict(s, OUT_ROW_KEYS) for s in segs)):
            reasons.append(f"out_rows of port {o['port']}: {segs!r} is not a list of 1 to {MAX_SEGMENTS} segments "
                           f"{{{', '.join(OUT_ROW_KEYS)}}} of ints")
            return
        if sum(s["cols"] for s in segs) != cols:
            reasons.append(f"out_rows of port {o['port']}: its segments cover {sum(s['cols'] for s in segs)} "
                           f"columns, the port has {cols}")
            return
        for s in segs:
            if s["cols"] <= 0 or s["run"] <= 0 or s["cols"] % s["run"] or s["stride"] < s["run"] or s["off"] < 0:
                reasons.append(f"out_rows of port {o['port']}: segment {s} is not cols > 0 in whole runs (run > 0 "
                               "divides cols), stride >= run, off >= 0")
                return
            for h in range(s["cols"] // s["run"]):
                r0 = s["off"] + h * s["stride"]
                if r0 + s["run"] > rows:
                    reasons.append(f"out_rows of port {o['port']}: segment {s} reads rows up to {r0 + s['run']}, "
                                   f"past the weight's {rows}")
                    return
                if any(seen[r0:r0 + s["run"]]):
                    reasons.append(f"out_rows of port {o['port']}: segment {s} reads weight rows another segment "
                                   "reads (the map must be one permutation of the rows)")
                    return
                seen[r0:r0 + s["run"]] = b"\x01" * s["run"]
    # Every port's segments cover exactly its columns and the ports' columns add up to N = the weight's rows, so
    # N distinct rows inside [0, N) were read: a map that leaves a row unread has already been refused above as a
    # row read twice or a row past the weight. Not a separate refusal; an invariant.
    assert all(seen), (sum(seen), rows)
    p["OUT_ROWS"] = [[{k: int(s[k]) for k in OUT_ROW_KEYS} for s in segs] for segs in orows]


def derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    if len(ins) != 1 or not outs:
        return {"ok": False, "params": {}, "estimate": {},
                "reasons": [f"ports {[i.get('name') for i in ins]} -> {[o.get('name') for o in outs]} are not "
                            "one input -> output port(s): separate gate / up inputs, a residual or an "
                            "all-reduce is another stage around this one"]}
    x = ins[0]
    xd = _dims(x.get("shape", ""))
    ports = _outputs(op_spec, reasons)
    if len(xd) != 2 or not isinstance(xd[1], int) or ports is None:
        return {"ok": False, "params": {}, "estimate": {},
                "reasons": reasons or [f"ports {x.get('shape')} -> {[o.get('shape') for o in outs]} are not "
                                       "[rows, K] -> [rows, N] (or [rows, heads, dim]) with constant K and N"]}
    for q in [x] + list(outs):
        if (q.get("dtype") or "bf16") != "bf16":
            reasons.append(f"port {q['name']} is {q.get('dtype')}: this template reads and writes bf16 rows")

    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])
    p["K"], p["N"] = xd[1], ports[-1]["n1"]
    # B2: an explicit weight-row map of the ports (out_rows) always takes the several-ports form (OUTPUTS)
    orows = (op_params or {}).get("out_rows")
    single = len(ports) == 1 and not ports[0]["head"] and orows is None

    # "" / None: the framework's own scale names (a table states it for a weight that kept weight_scale_inv)
    sattr = (op_params or {}).get("w_scale_attr") or None
    if sattr is not None and not (isinstance(sattr, str) and sattr.isidentifier()):
        reasons.append(f"w_scale_attr {sattr!r} is not an attribute name (the block scale's own name on its "
                       "module, e.g. a tensor a post-load repack created)")
        sattr = None
    wpath, spath, bpath, other = _weights(op_spec, sattr)
    if wpath is None or other:
        split = [w for w in op_spec.get("weights") or [] if str(w).endswith(".weight")]
        reasons.append(f"weights {op_spec.get('weights')}: expected one *.weight, at most one "
                       "*.weight_scale_inv / *.weight_scale" + (f" / *.{sattr}" if sattr else "")
                       + " and at most one *.bias"
                       + ("" if sattr else " (a block scale under another name needs op_params w_scale_attr)")
                       + (" (separate gate / up weights -- an unmerged MLP -- are not in this template: cut it as "
                          "two linear stages and an activation stage, or merge them)" if len(split) > 1 else ""))
    p["WEIGHT_PATH"], p["SCALE_PATH"], p["BIAS_PATH"] = wpath or "", spath or "", bpath or ""
    p["BIAS"] = bpath is not None

    missing = [k for k in required_for(op_params) if k not in op_params]
    if p["BIAS"]:
        missing += [k for k in REQUIRED_BIAS if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend "
                       f"(read them off the kernels op_spec.native_sources names), and a wrong "
                       f"guess is worth percents of the output, so the template refuses to default them")
        return {"ok": False, "params": p, "reasons": reasons, "estimate": {}}

    fp8 = str(op_params.get("weight_fmt", "")).startswith("fp8")
    wf = op_params["weight_fmt"]
    if wf not in W_FMTS:
        reasons.append(f"weight_fmt {wf!r} is not one of {W_FMTS}")
    elif wf.startswith("fp8") and wf != ARCH_FP8.get(gfx):
        reasons.append(f"weight_fmt {wf!r} is not {gfx}'s fp8 ({ARCH_FP8.get(gfx)}): the hardware convert "
                       f"this template emits would decode it as the other format (on gfx942 the loaded "
                       f"format is e4m3fnuz, not the checkpoint's e4m3fn)")
    p["W_FMT"] = wf
    shuf = op_params["w_preshuffle"]
    if shuf is not False and not isinstance(shuf, dict):
        reasons.append(f"w_preshuffle {shuf!r} is not False or a tile geometry {{{', '.join(W_TILE_KEYS)}}}: a "
                       "preshuffled weight is read through its tile sizes and strides (a bare True names no "
                       "layout, so it needs another template or the geometry)")
    ws = op_params["w_strides"]
    if not _int_dict(ws, ("row", "col")):
        reasons.append(f"w_strides {ws!r} is not {{row, col}} of ints")
        ws = {"row": p["K"], "col": 1}
    elif ws["col"] != 1:
        reasons.append(f"w_strides col {ws['col']}: this template reads W[n, k] with k contiguous; a transposed "
                       "([K, N]) weight needs another template")
    elif ws["row"] < p["K"]:
        reasons.append(f"w_strides row {ws['row']} is shorter than K {p['K']}")
    p["W_ROW_STRIDE"] = int(ws["row"])

    if fp8:
        blk = op_params["block"]
        if not _int_dict(blk, ("n", "k")) or blk["n"] <= 0 or blk["k"] <= 0:
            reasons.append(f"block {blk!r} is not {{n, k}} of positive ints")
            blk = {"n": 1, "k": VEC}
        ss = op_params["scale_strides"]
        if not _int_dict(ss, ("row", "col")):
            reasons.append(f"scale_strides {ss!r} is not {{row, col}} of ints")
            ss = {"row": 0, "col": 0}
        p["BLOCK_N"], p["BLOCK_K"] = int(blk["n"]), int(blk["k"])
        p["S_ROW_STRIDE"], p["S_COL_STRIDE"] = int(ss["row"]), int(ss["col"])
        if p["BLOCK_K"] % VEC:
            reasons.append(f"block k {p['BLOCK_K']} is not a multiple of {VEC}: a lane's 8 weights must share "
                           "one block scale")
        if p["K"] % p["BLOCK_K"]:
            reasons.append(f"K {p['K']} is not a multiple of block k {p['BLOCK_K']}")
        af = op_params["act_fmt"] or ""
        if af and af != ARCH_FP8.get(gfx):
            reasons.append(f"act_fmt {af!r} is not '' or {gfx}'s fp8 ({ARCH_FP8.get(gfx)})")
        p["ACT_FMT"] = af
        p["ACT_GROUP"] = int(op_params["act_group"] or 0) if af else 0
        p["ACT_SCALE"] = op_params["act_scale"] if af else ""
        p["ACT_EPS"] = float(op_params["act_eps"]) if af else 0.0
        p["ACT_SCALE_OP"] = op_params["act_scale_op"] if af else ""
        p["ACT_Q_OP"] = op_params["act_q_op"] if af else ""
        p["ACT_MAX"] = 0.0
        if af:
            am = op_params["act_max"]
            fmax = FP8_FINFO_MAX.get(af, 0.0)
            if not _float(am) or not 0 < am <= fmax:
                reasons.append(f"act_max {am!r} is not a number in (0, {fmax}] ({af}'s finite max): the value a "
                               "group's amax maps to (vLLM's C / Triton group quant: 224 on FNUZ; aiter's HIP "
                               "quant: the format's max)")
            else:
                p["ACT_MAX"] = float(am)
            for key in ("ACT_SCALE_OP", "ACT_Q_OP"):
                if p[key] not in ACT_OPS:
                    reasons.append(f"{key.lower()} {p[key]!r} is not one of {ACT_OPS}")
            if p["ACT_GROUP"] != p["BLOCK_K"]:
                reasons.append(f"act_group {p['ACT_GROUP']} is not block k {p['BLOCK_K']}: the activation "
                               "scale would not be constant over one block of the weight scale")
            lanes = p["ACT_GROUP"] // VEC
            if p["ACT_GROUP"] % VEC or lanes > WAVE or lanes & (lanes - 1):
                reasons.append(f"act_group {p['ACT_GROUP']} is not 8 x a power of two up to {VEC * WAVE}: "
                               "one group is held by a power-of-two run of lanes")
            if p["ACT_SCALE"] not in ACT_SCALES:
                reasons.append(f"act_scale {p['ACT_SCALE']!r} is not one of {ACT_SCALES}")
            if p["ACT_EPS"] <= 0:
                reasons.append(f"act_eps {p['ACT_EPS']} is not positive")
    else:
        if op_params.get("act_fmt"):
            reasons.append("act_fmt is set with a bf16 weight: an activation quant without a block-scaled "
                           "fp8 weight is not in this template")
        p.update(BLOCK_N=0, BLOCK_K=0, S_ROW_STRIDE=0, S_COL_STRIDE=0, ACT_FMT="", ACT_GROUP=0,
                 ACT_SCALE="", ACT_EPS=0.0, ACT_SCALE_OP="", ACT_Q_OP="", ACT_MAX=0.0)
        if spath is not None:
            reasons.append(f"{spath}: a bf16 weight has no block scale")
    if fp8 and spath is None:
        reasons.append("an fp8 weight needs its block scale in op_spec.weights (*.weight_scale_inv)")

    p["BIAS_FMT"] = (op_params.get("bias_fmt") or "") if p["BIAS"] else ""
    if p["BIAS_FMT"] not in BIAS_FMTS:
        reasons.append(f"bias_fmt {p['BIAS_FMT']!r} is not one of {BIAS_FMTS}")

    # -- output ports: one [rows, N] port (OUT_PORT), or several along N (OUTPUTS) --------------------
    p["X_PORT"] = x["name"]
    p["X_HANDOFF"] = _kind(op_spec, "inputs", x) == "handoff"
    if single:
        p["OUT_PORT"], p["OUT_HANDOFF"], p["OUTPUTS"] = ports[0]["port"], ports[0]["handoff"], []
    else:
        p["OUT_PORT"], p["OUT_HANDOFF"], p["OUTPUTS"] = "", False, ports
        if len(ports) > MAX_OUTPUTS:
            reasons.append(f"{len(ports)} output ports: the template splits N into at most {MAX_OUTPUTS}")
        for o in ports:
            cols = o["n1"] - o["n0"]
            if not o["head"] and cols % TILE_COLS:
                reasons.append(f"output {o['port']} [rows, {cols}] is not a multiple of {TILE_COLS} columns: its "
                               f"16-column tiles would straddle the next port's (give the port as [rows, heads, "
                               f"dim], tiled by heads, or cut another stage)")
    names = [p["X_PORT"]] + [o["port"] for o in ports]
    reserved = _reserved()
    for name in names:
        if not str(name).isidentifier() or name in reserved:
            reasons.append(f"port name {name!r} is not an identifier or collides with a name in the "
                           "template's code; the device function takes its ports as keyword arguments")
    if len(set(names)) != len(names):
        reasons.append(f"port names {names} are not distinct")

    # -- epilogue: a gated activation of a merged gate | up weight ----------------------------------
    epi = op_params["epilogue"] or ""
    p.update(EPILOGUE="", GATE_UP="", EPI_IN_FMT="", EPI_ACT_FMT="", EPI_ALPHA=0.0, EPI_LIMIT=0.0,
             EPI_BETA=0.0, EPI_LBETA=0.0)
    if epi not in EPILOGUES:
        reasons.append(f"epilogue {epi!r} is not one of {EPILOGUES}")
    elif epi in EPILOGUE_REFUSED:
        reasons.append(EPILOGUE_REFUSED[epi])
    elif epi:
        p["EPILOGUE"] = epi
        for key, name, allowed in (("gate_up_layout", "GATE_UP", GATE_UPS), ("epi_in_fmt", "EPI_IN_FMT", EPI_FMTS),
                                   ("epi_act_fmt", "EPI_ACT_FMT", EPI_FMTS)):
            v = op_params[key]
            v = "" if v is None else v
            if v not in allowed:
                reasons.append(f"{key} {v!r} is not one of {allowed}")
            p[name] = v
        if epi == "swigluoai":
            for key, name in (("epi_alpha", "EPI_ALPHA"), ("epi_limit", "EPI_LIMIT")):
                v = op_params[key]
                if not _float(v) or v <= 0:
                    reasons.append(f"{key} {v!r} is not a positive number (vLLM's SwigluOAIAndMul always "
                                   "clamps; its alpha scales the sigmoid)")
                else:
                    p[name] = float(v)
        if epi == "silu_mul_clamp":
            # A1: silu(min(g, L)) * clamp(u, -L, L) -- whether a limit exists is the backend's fact (another
            # epilogue value without one), so a missing / non-positive limit is refused, never defaulted
            v = op_params["epi_limit"]
            if not _float(v) or v <= 0:
                reasons.append(f"epi_limit {v!r} is not a positive number (silu_mul_clamp clamps the gate above "
                               "at L and the up value to [-L, L]; an act-and-mul without a limit is silu_mul)")
            elif not _on_bf16_grid(float(v)):
                reasons.append(f"epi_limit {v!r} is not a bf16 value: the element-type act kernel stores the "
                               "clamped gate (and, on one of its paths, the clamped up) in bf16, so a limit off the "
                               "grid rounds differently per path; not implemented")
            else:
                p["EPI_LIMIT"] = float(v)
        if epi == "situ_mul":
            # SituAndMul: beta tanh(g / beta) sigmoid(g) * (linear_beta tanh(u / linear_beta), or u when
            # linear_beta is None -- the C op's "<= 0 = unset").
            b, lb = op_params["epi_beta"], op_params["epi_linear_beta"]
            if not _float(b) or b <= 0:
                reasons.append(f"epi_beta {b!r} is not a positive number (SituAndMul's beta divides the gate)")
            else:
                p["EPI_BETA"] = float(b)
            if lb is not None and (not _float(lb) or lb <= 0):
                reasons.append(f"epi_linear_beta {lb!r} is not None or a positive number (None: the up "
                               "value is not clipped)")
            elif lb is not None:
                p["EPI_LBETA"] = float(lb)
        if not single:
            reasons.append(f"epilogue {epi!r} with output ports {[o['port'] for o in ports]}: the activated "
                           "output is one [rows, N] port")
        if p["BIAS_FMT"] == "bf16" and p["EPI_IN_FMT"] != "bf16":
            reasons.append("bias_fmt 'bf16' (the bias added to the stored bf16 GEMM output) with epi_in_fmt '' "
                           "(the activation reading the unrounded sums) contradict each other")

    # -- a B-preshuffled weight: the tile geometry as sizes and strides --------------------------------
    if isinstance(shuf, dict):
        _tile(p, shuf, fp8, reasons)

    # -- B2: the weight rows of each output port (a packed projection split by offsets / per-head runs) --
    if orows is not None:
        _out_rows(p, orows, ports, reasons)

    # A row-parallel stage (tp > 1, e.g. o_proj / down + the TP all-reduce): the device function computes
    # this rank's partial; the standalone launcher sums the ranks' partials with mk_runtime's all-reduce,
    # rounding the fp32 sum as the deployed all-reduce does (stages.json allreduce.round, the
    # tp_all_reduce table's ar_round). In the fused kernel the skeleton's slot does the sum instead
    # (partial_only).
    tp = int(op_spec.get("tp") or 1)
    p["AR"], p["AR_ROUND"] = tp > 1, ""
    if tp > 1:
        rnd = (op_spec.get("allreduce") or {}).get("round")
        if rnd not in AR_ROUNDS:
            reasons.append(f"tp {tp}: the stage all-reduces its partials, but op_spec allreduce.round is {rnd!r}, "
                           f"not one of {AR_ROUNDS} (how the deployed all-reduce rounds its fp32 sum: the "
                           "tp_all_reduce table's ar_round, stages.json allreduce.round)")
        else:
            p["AR_ROUND"] = rnd
        if not single or p["EPILOGUE"]:
            reasons.append(f"tp {tp}: the all-reduce path sums one plain [rows, N] output; ports "
                           f"{[o['port'] for o in ports]} / epilogue {p['EPILOGUE']!r} are another stage")
        if p["BIAS"]:
            reasons.append(f"tp {tp} with a bias: vLLM adds a row-parallel bias on rank 0 only, which the "
                           "standalone all-reduce launcher does not model")
    _ar_order(p, op_spec, tp, p["WIDTH"] * p["N"] * 2, reasons)

    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)
    nw = p["THREADS"] // WAVE
    if p["THREADS"] % WAVE or nw < 1 or TILE_COLS % nw:
        reasons.append(f"THREADS {p['THREADS']} is not 64, 128, 256, 512 or 1024: the 16 columns of a tile "
                       "are split evenly over the waves")
    if p["K"] % TILE_COLS or p["K"] <= 0 or p["N"] <= 0 or (single and p["N"] % TILE_COLS):
        reasons.append(f"K {p['K']} and N {p['N']} must be positive multiples of {TILE_COLS} (the hand-off tile)")
    if (p["W_ROW_STRIDE"] * (1 if fp8 else 2)) % 8:
        reasons.append(f"w_strides row {p['W_ROW_STRIDE']} does not keep weight rows 8-byte aligned")
    if p["WIDTH"] < 1:
        reasons.append(f"width {p['WIDTH']} is not positive")

    # perf parameters: how the kernel runs, not backend facts (task book P2 / 1.4): the skeleton slot's
    # ``perf`` (skeleton_spec draft --perf-plan) or op_spec ``perf``; absent = the pre-perf kernel exactly.
    _apply_perf(p, sk.get("perf") or op_spec.get("perf") or {}, fp8, ports, reasons)
    est = _estimate(p)
    budget = (sk.get("budget") or {}).get("vgpr")
    if budget and est["vgpr"] > int(budget):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def ar_order_of(value, nbytes, numel, rows):
    """The base order (AR_ORDERS) ``value`` -- a string or a size bucket ``{"bytes<=N" | "numel<=N" | "<=N" (rows):
    order, ..., "else": order}`` (one unit, thresholds strictly increasing, ``else`` required) -- gives an
    all-reduce of that size; ValueError when malformed. The same rules as ref_stage_lib.parse_order /
    resolve_order (the template does not import the scripts)."""
    if isinstance(value, str):
        if value not in AR_ORDERS:
            raise ValueError(f"{value!r} is not one of {AR_ORDERS}")
        return value
    if not isinstance(value, dict) or "else" not in value:
        raise ValueError(f"{value!r}: an order string or a size bucket with 'else'")
    unit, last, pick = None, None, None
    for k, v in value.items():
        if v not in AR_ORDERS:
            raise ValueError(f"bucket {k!r}: {v!r} is not one of {AR_ORDERS}")
        if k == "else":
            continue
        m = re.fullmatch(r"\s*(bytes|numel|rows)?\s*(<=|<)\s*(\d+)\s*", str(k))
        if not m:
            raise ValueError(f"bucket key {k!r}")
        u, inc, n = m.group(1) or "rows", m.group(2) == "<=", int(m.group(3))
        if unit is not None and u != unit:
            raise ValueError(f"bucket {value!r} mixes units")
        if last is not None and (n, inc) <= last:
            raise ValueError(f"bucket {value!r}: thresholds not strictly increasing")
        unit, last = u, (n, inc)
        size = {"bytes": nbytes, "numel": numel, "rows": rows}[u]
        if pick is None and (size < n or (inc and size == n)):
            pick = v
    if unit is None:
        raise ValueError(f"bucket {value!r} has only 'else'")
    return pick if pick is not None else value["else"]


def _ar_order(p, op_spec, tp, nbytes, reasons):
    """W8: ``p["AR_ORDER"]`` from op_spec ``allreduce.order`` for this build (one build per WIDTH, so a size bucket
    resolves here): absent or ``exact`` -> no AR_ORDER (the launcher's rank order, the block of every stage before
    W8 unchanged); a value the launcher cannot build -> a refusal (never a silent default)."""
    ar = op_spec.get("allreduce") if isinstance(op_spec.get("allreduce"), dict) else {}
    if "order" not in ar:
        return
    try:
        order = ar_order_of(ar["order"], nbytes, nbytes // 2, int(p["WIDTH"]))
    except ValueError as e:
        reasons.append(f"op_spec allreduce.order {ar['order']!r}: {e}")
        return
    if order == "exact":
        return
    if tp <= 1:
        reasons.append(f"op_spec allreduce.order {ar['order']!r} on a tp {tp} stage: there is no all-reduce")
        return
    if order == "owner_first" and (nbytes // 2) % (AR_PACK_BYTES // 2):
        reasons.append(f"allreduce.order 'owner_first' needs whole {AR_PACK_BYTES}-byte packs: {nbytes // 2} "
                       "elements are not a multiple of 8")
        return
    p["AR_ORDER"] = order


def _ports_of(params):
    """The output ports of ``params`` (``OUTPUTS``, else the one ``OUT_PORT``)."""
    return list(params.get("OUTPUTS") or []) or [
        {"port": params["OUT_PORT"], "n0": 0, "n1": int(params["N"]), "head": 0,
         "handoff": bool(params.get("OUT_HANDOFF", True))}]


def skeleton_ports(params):
    """The ports as a layer skeleton tiles them: a ``[rows, K]`` / ``[rows, n]`` port moves 16 columns
    (all rows) at a time, a ``[rows, heads, dim]`` port one head. One task owns one output tile, so it
    publishes it once; it reads the whole input, so it waits for all of it."""
    def kind(handoff, out):
        return "handoff" if handoff else ("layer_output" if out else "layer_input")

    outs, tasks = {}, 0
    for o in _ports_of(params):
        cols = int(o["n1"]) - int(o["n0"])
        if o["head"]:
            unit, tiles = {"dim": 1, "size": 1}, cols // int(o["head"])
        else:
            unit, tiles = {"dim": 1, "size": TILE_COLS}, cols // TILE_COLS
        outs[o["port"]] = {"unit": unit, "tiles": tiles, "kind": kind(o["handoff"], True)}
        tasks += tiles
    return {"inputs": {params["X_PORT"]: {"unit": {"dim": 1, "size": TILE_COLS}, "tiles": int(params["K"]) // TILE_COLS,
                                          "kind": kind(params["X_HANDOFF"], False)}},
            "outputs": outs, "tasks": tasks * int(params.get("SPLIT_K") or 1)}


ORDER = ("WIDTH", "K", "N", "W_FMT", "W_ROW_STRIDE", "BLOCK_N", "BLOCK_K", "S_ROW_STRIDE", "S_COL_STRIDE",
         "ACT_FMT", "ACT_GROUP", "ACT_SCALE", "ACT_EPS", "ACT_SCALE_OP", "ACT_Q_OP", "BIAS", "BIAS_FMT", "X_PORT", "OUT_PORT",
         "X_HANDOFF", "OUT_HANDOFF", "WEIGHT_PATH", "SCALE_PATH", "BIAS_PATH", "THREADS",
         "OUTPUTS", "EPILOGUE", "GATE_UP", "EPI_IN_FMT", "EPI_ACT_FMT", "EPI_ALPHA", "EPI_LIMIT",
         "AR", "AR_ROUND", "ACT_MAX", "EPI_BETA", "EPI_LBETA", "VEC16", "SPLIT_K", "KSEG")
NOTES = {
    "WIDTH": "rows per call; one build per width",
    "K": "input features (reduction length), a multiple of 16",
    "N": "output features, a multiple of 16",
    "W_FMT": 'weight format as loaded: "bf16" or the arch\'s fp8',
    "W_ROW_STRIDE": "weight elements between consecutive output rows (>= K)",
    "BLOCK_N": "fp8 block-scale tile rows (0 without block scales)",
    "BLOCK_K": "fp8 block-scale tile columns (0 without block scales)",
    "S_ROW_STRIDE": "scale elements between block rows",
    "S_COL_STRIDE": "scale elements between block columns",
    "ACT_FMT": 'dynamic per-group activation quant format; "" = keep bf16',
    "ACT_GROUP": "activation quant group length (= BLOCK_K)",
    "ACT_SCALE": 'group scale: "fp32" = amax / max, "ue8m0" = power of two above it',
    "ACT_EPS": "amax floor of the activation quant",
    "ACT_SCALE_OP": 'scale = amax * (1 / max) ("mul_recip") or amax / max ("div")',
    "ACT_Q_OP": 'q = x / scale ("div") or x * (1 / scale) ("mul_recip")',
    "BIAS": "a bias vector is added",
    "BIAS_FMT": '"" = bias added in fp32; "bf16" = added to the bf16-rounded output',
    "X_PORT": "input port name",
    "OUT_PORT": "output port name",
    "X_HANDOFF": "X_PORT is a hand-off port (wait + sc1 loads)",
    "OUT_HANDOFF": "OUT_PORT is a hand-off port (sc1 stores + publish)",
    "WEIGHT_PATH": "the weight's attribute path on the framework layer",
    "SCALE_PATH": 'the block scale\'s attribute path ("" without one)',
    "BIAS_PATH": 'the bias\'s attribute path ("" without one)',
    "THREADS": "threads per block, from the skeleton",
    "OUTPUTS": "several output ports along N: [{port, n0, n1, head, handoff}]; [] = OUT_PORT",
    "EPILOGUE": 'gated activation of a gate|up weight; "" = none',
    "GATE_UP": '"concat" (gate rows then up rows) or "interleaved" (g0, u0, g1, ...)',
    "EPI_IN_FMT": '"bf16" = gate / up rounded to bf16 before the activation',
    "EPI_ACT_FMT": '"bf16" = the activated gate rounded to bf16 before the multiply',
    "EPI_ALPHA": "swigluoai: g * sigmoid(EPI_ALPHA * g)",
    "EPI_LIMIT": "swigluoai: g = min(g, L), u = clamp(u, -L, L)",
    "AR": "tp > 1: the standalone launcher all-reduces the ranks' bf16 partials",
    "AR_ROUND": '"rne" | "trunc": how that all-reduce rounds its fp32 sum ("" without one)',
    "AR_ORDER": 'the fp32 order of that sum: "rank_asc" | "self_first" | "owner_first" (absent = rank_asc)',
    "ACT_MAX": "activation quant: a group's amax maps to this fp8 value (0.0 without the quant)",
    "EPI_BETA": "situ_mul: beta * tanh(g / beta) * sigmoid(g) (0.0 = not situ)",
    "EPI_LBETA": "situ_mul: up = LBETA * tanh(u / LBETA); 0.0 = up as is",
    "VEC16": "perf: 16 K elements per lane per step instead of 8 (half the K steps)",
    "SPLIT_K": "perf: K segments per output tile (0 = no split; >1: the last arrival sums them in order)",
    "KSEG": "perf: K elements per segment (a multiple of the quant group / scale block)",
    "W_TILE": "B-preshuffled weight: {n, k, n_tile, k_tile, n_in} tile rows / K run and element strides "
              "(absent = row-major by W_ROW_STRIDE)",
    "OUT_ROWS": "per output port its weight-row segments [{cols, off, run, stride}]: column j of a segment reads "
                "row off + (j // run) * stride + j % run (absent = contiguous ranges in port order)",
}


def render(params):
    """The parameter block of ``stage_linear.py`` for ``params``."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER + tuple(k for k in OPTIONAL_ORDER if k in params):
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def render_publish(params):
    """The output-port block of ``stage_linear.py``: ``_publish(io, out_j, tile)`` with one string
    literal per output port (the gate wants every ``io.publish`` to name a real port). With a K split the
    publish is posted by the tile's last arrival only (``enabled``); without one the block is the pre-perf one."""
    names = [o["port"] for o in _ports_of(params)]
    split = int(params.get("SPLIT_K") or 1) > 1
    arg, extra = (", enabled=None", ", enabled=enabled") if split else ("", "")
    lines = ["# --- output ports (params.py renders this block from op_spec.json) -----------",
             f"def _publish(io, out_j, tile{arg}):",
             '    """``io.publish`` of ``tile`` of output ``out_j`` (a Python int): one literal port name per '
             'output."""']
    if len(names) == 1:
        lines.append(f"    io.publish({names[0]!r}, tile{extra})")
    else:
        for j, name in enumerate(names):
            lines.append(f"    {'if' if j == 0 else 'elif'} out_j == {j}:")
            lines.append(f"        io.publish({name!r}, tile{extra})")
    lines.append("# --- end of output ports ------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_linear.py``'s source with the parameter and output-port blocks replaced, the ``port_*``
    arguments and io port literals renamed to the stage's port names (the fused kernel passes ports by
    name, and the gate wants every io call to name a real port; several output ports become one
    argument each, in ``OUTPUTS`` order), and -- with ``device_fn`` -- the device function renamed to
    the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if PUBLISH_RE.search(out):
        out = PUBLISH_RE.sub(lambda _m: render_publish(params), out)
    multi = params.get("OUTPUTS") or []
    if multi:
        names = [o["port"] for o in multi]
        out = re.sub(r"\bport_out=a_outs\[0\]",
                     lambda _m: ", ".join(f"{n}=a_outs[{j}]" for j, n in enumerate(names)), out)
        out = re.sub(r"\bport_out\b", ", ".join(names), out)
    for arg, key in PORT_ARGS.items():
        if params.get(key):
            out = re.sub(rf"\b{arg}\b", params[key], out)
    if device_fn and device_fn != "stage_linear":
        out = re.sub(r"\bstage_linear\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_linear.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "act_max": tuple(sorted({224.0, *FP8_FINFO_MAX.values()})),   # 224 = vLLM C / Triton quant on FNUZ
    "act_scale_op": ACT_OPS,
    "act_q_op": ACT_OPS,
    "act_scale": ACT_SCALES,
    "epi_in_fmt": EPI_FMTS,
    "epi_act_fmt": EPI_FMTS,
    "@allreduce.round": AR_ROUNDS,
    "@allreduce.order": AR_ORDERS,     # W8: stages.json allreduce.order (AR_ORDER_KEY); applies only when stated
}
