"""op template ``rmsnorm`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage
spec and per-output tolerances, a random norm weight, the float64 reference (``ref_stage_lib`` with
the backend's rounding points) and ``native``, a vectorised torch implementation of the same backend arithmetic that
serves as the baseline leg and the speed denominator.

Nothing here is copied into a stage's ``kernel_src/``: it is the template's test bench. A real stage
gets its inputs and its reference from the layer contract instead.
"""

from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# the layer-contract tools (ref_stage_lib, contract_ref_emit*): OLD kernel_workflow/layer/scripts
SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "skills", "layer-contract", "tools"))


def _by_path(name, path):
    """Import ``name`` from ``path`` without touching ``sys.path``.

    This directory holds an ``mk_stage.py`` and a ``stage_<op>.py``, and the stage task holds its
    own; whichever goes on the path first wins, and the candidate overlay's ``import mk_stage``
    then resolves to the wrong one.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)     # never leave a half-loaded module behind
        raise
    return mod


def _lib():
    """``ref_stage_lib`` -- the copy already loaded (a task's pinned one) or this checkout's."""
    return _by_path("ref_stage_lib", os.path.join(SCRIPTS, "ref_stage_lib.py"))


FNUZ = "fp8_e4m3fnuz"

# Each entry is one verified configuration: ``hidden`` / ``residual`` / widths / port kinds shape the
# task, ``op_params`` is what the backend does (params.py). ``from_test_model`` marks the shapes taken
# from the model the workflow is developed on; a template needs at least two that are not, so that
# passing is evidence of generality rather than of fitting one checkpoint.
#
# ``heads`` (optional): the ports are ``[rows, heads, hidden // heads]`` and every head is normalised
# on its own (a q / k norm on the per-head view); the weight has ``hidden // heads`` elements.
# ``out_fmt`` in ``op_params``: the normed output is fp8 with a ``normed_scale`` output (the fused
# RMSNorm + per-token-group fp8 quant).
#
# ``contexts`` are not sequence lengths here (a norm has no context): each is one input
# distribution, see ``make_inputs`` -- 1 plain, 2 outlier columns, 3 magnitudes where eps matters,
# 4 (fp8 output) one quant group of zeros, where the scale is the amax floor.
# ``kinds`` are the port kinds the synthetic skeleton gives each port.
SHAPES = {
    "add_h4096_addfirst": {
        "why": "fused add rounded to bf16 before the variance, one rounding at the output (a fused-add "
               "kernel that adds in the element type), hand-off inputs, new residual to the layer",
        "from_test_model": True,
        "hidden": 4096, "residual": True, "widths": [1], "contexts": [1, 2, 3],
        "kinds": {"x": "handoff", "residual": "handoff", "normed": "handoff", "new_residual": "layer_output"},
        "op_params": {"eps": 1e-6, "sum_fmt": "bf16", "norm_fmt": "", "weight_fmt": "bf16",
                      "unit_offset": False},
    },
    "add_h5120_torchnative_w2": {
        "why": "fp32 fused add, h * inv rounded to bf16 before the weight (torch-native RMSNorm), "
               "layer inputs, both outputs hand-off, width 2",
        "from_test_model": False,
        "hidden": 5120, "residual": True, "widths": [2], "contexts": [1, 2, 3],
        "kinds": {"x": "layer_input", "residual": "layer_input", "normed": "handoff",
                  "new_residual": "handoff"},
        "op_params": {"eps": 1e-5, "sum_fmt": "", "norm_fmt": "bf16", "weight_fmt": "bf16",
                      "unit_offset": False},
    },
    "plain_h2880_w4": {
        "why": "no residual, a hidden that is not a multiple of 256 (the reduction's guarded tail), "
               "width 4 (several rows per tile pass)",
        "from_test_model": False,
        "hidden": 2880, "residual": False, "widths": [4], "contexts": [1, 2, 3],
        "kinds": {"x": "handoff", "normed": "handoff"},
        "op_params": {"eps": 1e-5, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "bf16",
                      "unit_offset": False},
    },
    "unitoff_h1536_f32w_w3": {
        "why": "Gemma-style (1 + w) with an fp32 weight, fp32 fused add, odd width 3, residual as a "
               "layer input next to a hand-off x",
        "from_test_model": False,
        "hidden": 1536, "residual": True, "widths": [3], "contexts": [1, 2, 3],
        "kinds": {"x": "handoff", "residual": "layer_input", "normed": "handoff",
                  "new_residual": "layer_output"},
        "op_params": {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "fp32",
                      "unit_offset": True},
    },
    "gemma_h3200_bf16w": {
        "why": "Gemma-style (1 + w) with a bf16-stored weight (vLLM's GemmaRMSNorm: weight.float() + 1, "
               "the native path with an fp32 weight, one rounding), a 128-column tail, normed to the "
               "layer, new residual hand-off",
        "from_test_model": False,
        "hidden": 3200, "residual": True, "widths": [1], "contexts": [1, 2, 3],
        "kinds": {"x": "handoff", "residual": "handoff", "normed": "layer_output",
                  "new_residual": "handoff"},
        "op_params": {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "bf16",
                      "unit_offset": True},
    },
    "perhead_32x128_native": {
        "why": "per-head q norm: RMSNorm(head_dim) on the [rows, 32, 128] view of a query projection "
               "(Qwen3-8B-style config.json: num_attention_heads 32, head_dim 128, rms_norm_eps 1e-6), "
               "the IR native provider (an inductor-compiled deployment: h * inv rounded to bf16 "
               "before the weight); hand-off in and out, one task per head",
        "from_test_model": False,
        "hidden": 32 * 128, "heads": 32, "residual": False, "widths": [1], "contexts": [1, 2, 3],
        "kinds": {"x": "handoff", "normed": "handoff"},
        "op_params": {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "bf16", "weight_fmt": "bf16",
                      "unit_offset": False},
    },
    "perhead_8x128_unitoff_w3": {
        "why": "per-head k norm over 8 kv heads x 128 with a (1 + w) weight (a GemmaRMSNorm-style q / k "
               "norm: bf16-stored w - 1, the native path with the fp32 1 + w, one rounding), width 3, "
               "the normed k to the layer",
        "from_test_model": False,
        "hidden": 8 * 128, "heads": 8, "residual": False, "widths": [3], "contexts": [1, 2, 3],
        "kinds": {"x": "handoff", "normed": "layer_output"},
        "op_params": {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "bf16",
                      "unit_offset": True},
    },
    "add_h7168_fp8g128_aiter": {
        "why": "fused residual add + RMSNorm + dynamic fp8 group-128 quant of the normed value (aiter's "
               "Triton fused_rms_fp8_group_quant, which vLLM's ROCm aiter fusion pass puts in front of "
               "an fp8 block-scaled linear: fp32 sum, fp32 y quantised, scale = max(amax, 1e-10) / 240, "
               "q = y * (1 / scale)); DeepSeek-V3-style hidden 7168, rms_norm_eps 1e-6; the scale "
               "and normed hand-off, the new residual to the layer",
        "from_test_model": False,
        "hidden": 7168, "residual": True, "widths": [1], "contexts": [1, 2, 3, 4],
        "kinds": {"x": "handoff", "residual": "handoff", "normed": "handoff", "new_residual": "layer_output",
                  "normed_scale": "handoff"},
        "op_params": {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "bf16",
                      "unit_offset": False, "out_fmt": FNUZ, "out_group": 128, "out_scale": "fp32",
                      "out_max": 240.0, "out_eps": 1e-10, "out_in_fmt": ""},
    },
    "plain_h2048_fp8g64_c_ue8m0_w2": {
        "why": "RMSNorm + fp8 group-64 quant with vLLM's C rms_norm_per_block_quant numerics (h * inv "
               "and y rounded to bf16, FNUZ max 224, scale floor 1 / (224 * 512) = amax floor 1 / 512) "
               "and power-of-two (ue8m0) scales -- a combination no ROCm deployment produces (vLLM's "
               "ROCm block-fp8 linears quantise with fp32 scales); it covers the ue8m0 and bf16-input "
               "branches; no residual, width 2, x a layer input, the scale to the layer",
        "from_test_model": False,
        "hidden": 2048, "residual": False, "widths": [2], "contexts": [1, 2, 3, 4],
        "kinds": {"x": "layer_input", "normed": "handoff", "normed_scale": "layer_output"},
        "op_params": {"eps": 1e-5, "sum_fmt": "", "norm_fmt": "bf16", "weight_fmt": "bf16",
                      "unit_offset": False, "out_fmt": FNUZ, "out_group": 64, "out_scale": "ue8m0",
                      "out_max": 224.0, "out_eps": 1.0 / 512, "out_in_fmt": "bf16"},
    },
    # --- v3 (residual_mode, gain centre, weight before the norm, weight-less, fp32 rows) -----------
    # ``gate``: the synthetic gated-residual module -- a gate parameter g ~ N(mean, std) per channel
    # (or one), beta = sigmoid(g / temperature), alpha = sqrt(max(eps, sigmoid(-g / t) * (1 + beta)))
    # as fp32 buffers (a norm-preserving residual's materialised coefficients), or alpha the constant
    # op_params.gate_alpha. ``dtypes``: the port dtypes other than bf16 (x, residual / new_residual,
    # normed). ``next``: the stage also returns the next norm of the new stream (the whole boundary).
    "gated_h3584_chan_boundary_insc": {
        "why": "a whole residual boundary in one stage (post-norm, gated add, next pre-norm: a fused "
               "norm / residual / norm kernel): the bf16 branch normalised with its weight applied "
               "BEFORE the statistic (input_scale) and a gain centre of 1.0 (w + 1 in fp32), the blend "
               "alpha * stream + beta * y with per-channel fp32 alpha / beta buffers and the fp32 y, an "
               "fp32 stream (new stream stored fp32, read unrounded by the next norm), the next norm with "
               "its weight after the statistic, gain 1.0, eps 1e-5, to bf16; width 2, the stream a layer "
               "input and the new stream a layer output",
        "from_test_model": False,
        "hidden": 3584, "residual": True, "widths": [2], "contexts": [1, 2, 3], "next": True,
        "dtypes": {"residual": "fp32"},
        "gate": {"mean": 0.0, "std": 1.0, "temperature": 0.3, "eps": 1e-3},
        "kinds": {"x": "handoff", "residual": "layer_input", "normed": "handoff", "new_residual": "layer_output"},
        "op_params": {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "bf16", "unit_offset": False,
                      "residual_mode": "gated", "gain_center": 1.0, "input_scale": True,
                      "gate_alpha": "buffer", "gate_shape": "channel", "gate_y_fmt": "",
                      "next_eps": 1e-5, "next_weight_fmt": "bf16", "next_gain_center": 1.0,
                      "next_input_scale": False},
    },
    "gated_h2048_scalar_weightless_w3": {
        "why": "a gated residual that returns only the new stream, as the two-op fallback computes it: a "
               "weight-less RMSNorm of the branch stored as bf16 first (gate_y_fmt bf16), then alpha * "
               "stream + beta * y in fp32 with ONE-element alpha / beta buffers (a scalar gate), a bf16 "
               "stream; width 3, every port hand-off",
        "from_test_model": False,
        "hidden": 2048, "residual": True, "widths": [3], "contexts": [1, 2, 3], "next": False,
        "gate": {"mean": 0.4, "std": 0.0, "temperature": 0.3, "eps": 1e-3, "scalar": True},
        "kinds": {"x": "handoff", "residual": "handoff", "new_residual": "handoff"},
        "op_params": {"eps": 1e-5, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "", "unit_offset": False,
                      "residual_mode": "gated", "gain_center": 0.0, "input_scale": False,
                      "gate_alpha": "buffer", "gate_shape": "scalar", "gate_y_fmt": "bf16"},
    },
    "gated_h1024_const_alpha_next_f32out": {
        "why": "a gated boundary with a CONSTANT alpha of 1.0 (no stream gate) and small per-channel betas "
               "(gate ~ N(-2, 0.3): beta ~ 1e-3, so the next norm's statistic is of the order of its eps "
               "on the small-magnitude context), the post-norm's fp32 weight after the statistic with a "
               "gain centre of 0.25 (w + 0.25), a bf16 stream (the next norm reads the stored, rounded "
               "stream -- the two-kernel path), the next norm with an fp32 weight applied BEFORE its "
               "statistic, gain 0, eps 1e-6, written as fp32; the stream a hand-off input",
        "from_test_model": False,
        "hidden": 1024, "residual": True, "widths": [1], "contexts": [1, 2, 3], "next": True,
        "dtypes": {"normed": "fp32"},
        "gate": {"mean": -2.0, "std": 0.3, "temperature": 0.3, "eps": 1e-3},
        "kinds": {"x": "handoff", "residual": "handoff", "normed": "layer_output", "new_residual": "handoff"},
        "op_params": {"eps": 1e-5, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "fp32", "unit_offset": False,
                      "residual_mode": "gated", "gain_center": 0.25, "input_scale": False,
                      "gate_alpha": 1.0, "gate_shape": "channel", "gate_y_fmt": "",
                      "next_eps": 1e-6, "next_weight_fmt": "fp32", "next_gain_center": 0.0,
                      "next_input_scale": True},
    },
    "plain_h2560_f32in_gain_w4": {
        "why": "a norm over fp32 rows (an fp32 residual stream read directly) to bf16, its bf16 weight "
               "plus a gain centre of 1.0 in fp32 and one rounding at the store (a gain-centred fused "
               "norm, residual_mode stated with no residual ports); width 4, x a layer input",
        "from_test_model": False,
        "hidden": 2560, "residual": False, "widths": [4], "contexts": [1, 2, 3],
        "dtypes": {"x": "fp32"},
        "kinds": {"x": "layer_input", "normed": "handoff"},
        "op_params": {"eps": 1e-5, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "bf16", "unit_offset": False,
                      "residual_mode": "add", "gain_center": 1.0, "input_scale": False},
    },
    "plain_h1536_weightless_f32out": {
        "why": "a weight-less norm of bf16 rows written as fp32 (a norm that feeds an fp32 residual "
               "stream, e.g. after an embedding), eps 1e-5, the output a layer output",
        "from_test_model": False,
        "hidden": 1536, "residual": False, "widths": [1], "contexts": [1, 2, 3],
        "dtypes": {"normed": "fp32"},
        "kinds": {"x": "handoff", "normed": "layer_output"},
        "op_params": {"eps": 1e-5, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "", "unit_offset": False,
                      "residual_mode": "add", "gain_center": 0.0, "input_scale": False},
    },
    "perhead_16x128_weightless_w2": {
        "why": "a weight-less per-head q / k norm (16 heads x 128, eps 1e-5, fp32 math and one rounding), "
               "width 2, hand-off in and out",
        "from_test_model": False,
        "hidden": 16 * 128, "heads": 16, "residual": False, "widths": [2], "contexts": [1, 2, 3],
        "kinds": {"x": "handoff", "normed": "handoff"},
        "op_params": {"eps": 1e-5, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "", "unit_offset": False,
                      "residual_mode": "add", "gain_center": 0.0, "input_scale": False},
    },
}

STAGE_ID = "rmsnorm"
WEIGHT = "norm.weight"
SCALE = "normed_scale"


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def _seg(s):
    """The normalised length: the row, or one head."""
    return s["hidden"] // s["heads"] if s.get("heads") else s["hidden"]


def _dt(s, port):
    """The port's dtype on the bench: ``bf16`` unless the shape's ``dtypes`` says otherwise (the new
    residual has the residual's)."""
    dts = s.get("dtypes") or {}
    return dts.get("residual" if port == "new_residual" else port, "bf16")


def _v3(p):
    """A shape stated in the v3 vocabulary (a residual_mode): gain centre, weight side, gate."""
    return "residual_mode" in p


def _numerics_v3(name):
    """``{output: numerics}`` of a v3 shape. Only roundings whose two inputs differ count (PG 5): the
    kernel's fp32 steps against the float64 reference; a rounding to a narrower format whose input
    differs on the two sides is a whole ulp (2u)."""
    L = _lib()
    s, p = _cfg(name)
    twice = "an fp32 input can cross a rounding boundary the fp64 one does not"
    out = {}
    y = [L.rmsnorm_bound(_seg(s), "fp32")]
    if p["unit_offset"] or p["gain_center"]:
        y.append(L.rounding("fp32", "w + gain centre"))
    if p["input_scale"]:
        y.append(L.rounding("fp32", "x * w before the statistic"))
    if p["norm_fmt"]:
        y.append(L.rounding(p["norm_fmt"], "h * inv on its norm_fmt grid").scaled(2, twice))
    if p["residual_mode"] != "gated":
        if _dt(s, "normed") == "bf16":
            y.append(L.rounding("bf16", "normed stored as bf16"))
        out["normed"] = L.compose(*y).as_tol()
        return out
    if p["gate_y_fmt"]:
        y.append(L.rounding(p["gate_y_fmt"], "y on its gate_y_fmt grid before the blend").scaled(2, twice))
    z = y + [L.rounding("fp32", "alpha * stream"), L.rounding("fp32", "beta * y"),
             L.rounding("fp32", "the blend sum")]
    res = _dt(s, "residual")
    out["new_residual"] = L.compose(*z, *([L.rounding(res, "new stream stored")] if res != "fp32" else [])).as_tol()
    if s.get("next"):
        zz = list(z)
        if res != "fp32":
            zz.append(L.rounding(res, "the stored stream the next norm reads").scaled(2, twice))
        nxt = [L.rmsnorm_bound(s["hidden"], "fp32")]
        if p["next_gain_center"]:
            nxt.append(L.rounding("fp32", "next w + gain centre"))
        if p["next_input_scale"]:
            nxt.append(L.rounding("fp32", "z * w before the next statistic"))
        if _dt(s, "normed") == "bf16":
            nxt.append(L.rounding("bf16", "normed stored as bf16"))
        out["normed"] = L.compose(*zz, *nxt).as_tol()
    return out


def _numerics(name):
    """``{output: numerics}``, derived the way a Contract derives a stage tolerance."""
    L = _lib()
    s, p = _cfg(name)
    if _v3(p):
        return _numerics_v3(name)
    out = {}
    if p.get("out_fmt"):
        # The value quantised: kernel fp32 vs reference fp64 -> fp32. Every rounding whose two inputs
        # differ counts; a bf16 rounding of differing inputs can land a whole ulp apart (2u).
        y = [L.rmsnorm_bound(s["hidden"], "fp32"), L.rounding("fp32", "weight multiply")]
        if p["norm_fmt"]:
            y.append(L.rounding(p["norm_fmt"], "h * inv on its norm_fmt grid").scaled(
                2, "an fp32 input can cross a rounding boundary the fp64 one does not"))
        if p["out_in_fmt"]:
            y.append(L.rounding(p["out_in_fmt"], "the quantised value on its out_in_fmt grid").scaled(
                2, "an fp32 input can cross a rounding boundary the fp64 one does not"))
        sc = y + [L.rounding("fp32", "scale = amax / out_max")]
        # ue8m0: both sides round the same-binade scale up to a power of two (exact); a scale within
        # the bound above of a power of two could land a binade apart -- not covered, see template.md.
        out["normed"] = L.compose(*sc, L.rounding("fp32", "1 / scale"), L.rounding("fp32", "y * (1 / scale)"),
                                  L.rounding(p["out_fmt"], "the fp8 quotient").scaled(
                                      2, "the quotient of differing inputs can land one fp8 ulp apart")).as_tol()
        if s["residual"]:
            out["new_residual"] = L.rounding("bf16", "new residual stored as bf16").as_tol()
        out[SCALE] = L.compose(*sc).as_tol()
        return out
    parts = [L.rmsnorm_bound(_seg(s), "bf16")]
    if p["norm_fmt"]:
        # Both sides round h * inv to the same grid, but its input is fp32 in the kernel and fp64 in
        # the reference, so it can land on the other side of a rounding boundary: a whole ulp (2u).
        parts.append(L.rounding(p["norm_fmt"], "h * inv on its norm_fmt grid").scaled(
            2, "an fp32 input can cross a rounding boundary the fp64 one does not"))
    # sum_fmt is NOT a term: x + residual of two bf16 is exact in fp32 short of a 2^16 magnitude gap,
    # so both sides round the same value and the rounding cancels.
    out["normed"] = L.compose(*parts).as_tol()
    if s["residual"]:
        out["new_residual"] = L.rounding("bf16", "new residual stored as bf16").as_tol()
    return out


def tol(name):
    """The ``normed`` output's ``numerics`` entry (the loosest one; ``new_residual`` / the scale have
    their own); a gated stage that returns only the stream: the stream's."""
    num = _numerics(name)
    return num["normed"] if "normed" in num else num["new_residual"]


def _ports(name, w):
    s, p = _cfg(name)
    if s.get("heads"):
        shape = f"[{w}, {s['heads']}, {_seg(s)}]"
    else:
        shape = f"[{w}, {s['hidden']}]"

    def port(n, dtype=None, shp=shape):
        return {"name": n, "shape": shp, "dtype": dtype or _dt(s, n), "layout": "row", "rank": "own",
                "kind": s["kinds"][n]}

    ins = [port("x")] + ([port("residual")] if s["residual"] else [])
    normed = p.get("residual_mode") != "gated" or s.get("next")
    outs = (([port("normed", p.get("out_fmt") or None)] if normed else [])
            + ([port("new_residual")] if s["residual"] else []))
    if p.get("out_fmt"):
        outs.append(port(SCALE, "fp32", f"[{w}, {s['hidden'] // p['out_group']}]"))
    return ins, outs


NEXT_WEIGHT = "next_norm.weight"
ALPHA = "gate.alpha"
BETA = "gate.beta"


def _weights(name):
    """The layer tensors the stage reads, as op_spec.weights lists them: the norm weight, the gate's
    alpha / beta buffers, the next norm's weight."""
    s, p = _cfg(name)
    if not _v3(p):
        return [WEIGHT]
    out = [WEIGHT] if p["weight_fmt"] else []
    if p["residual_mode"] == "gated":
        out += ([ALPHA] if p["gate_alpha"] == "buffer" else []) + [BETA]
        if s.get("next") and p["next_weight_fmt"]:
            out.append(NEXT_WEIGHT)
    return out


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, _ = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _ports(name, w)
    return {
        "stage": STAGE_ID, "layer_kind": f"template_{name}",
        "native_op": f"synthetic RMSNorm ({s['why']})",
        "inputs": ins, "outputs": outs, "weights": _weights(name), "widths": [w], "dtype": "bf16",
        "regime": "decode",
    }


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics."""
    o = op_spec(name, width=width)
    num = _numerics(name)
    strip = lambda q: {k: v for k, v in q.items() if k != "kind"}  # noqa: E731
    return {"id": STAGE_ID, "tp": 1, "native_op": o["native_op"], "inputs": [strip(i) for i in o["inputs"]],
            "outputs": [dict(strip(q), tol=num[q["name"]]["tol"]) for q in o["outputs"]],
            "weights": o["weights"], "kv": False,
            "consumes": [i["name"] for i in o["inputs"]], "produces": [q["name"] for q in o["outputs"]],
            "numerics": num}


def op_params(name):
    return dict(SHAPES[name]["op_params"])


def widths(name):
    return list(SHAPES[name]["widths"])


def contexts(name):
    return list(SHAPES[name]["contexts"])


# ---------------------------------------------------------------------------
# the synthetic layer and inputs
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _wdtype(p):
    torch = _torch()
    return torch.float32 if p["weight_fmt"] == "fp32" else torch.bfloat16


class _Dtypes(dict):
    """Port / weight format name -> torch dtype (resolved on first use: torch is imported lazily)."""
    def __missing__(self, key):
        torch = _torch()
        self.update({"bf16": torch.bfloat16, "fp32": torch.float32})
        return dict.__getitem__(self, key)


_DT = _Dtypes()


def _fp8_dtype(fmt):
    torch = _torch()
    return {"fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3": torch.float8_e4m3fn}[fmt]


def Layer(name, device):
    """Stands in for the framework layer: the stage may read tensors off it and nothing else.

    A real ``torch.nn.Module`` tree, so the candidate leg's fence (a forward pre-hook on every
    submodule) catches a candidate that tries to run it. The norm weight sits on a submodule, as the
    frameworks put it; a unit-offset weight stores ``w - 1`` (small values around 0).
    """
    torch = _torch()
    s, p = _cfg(name)

    class _Norm(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic norm module has no implementation")

    class _Layer(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    g = torch.Generator(device="cpu").manual_seed(4111)
    w = torch.randn(_seg(s), generator=g, dtype=torch.float32) * 0.2
    layer, norm = _Layer(), _Norm()
    layer.norm = norm
    if not _v3(p):
        if not p["unit_offset"]:
            w = w + 1.0
        norm.register_buffer("weight", w.to(_wdtype(p)))
        return layer.to(device).eval()
    # v3: the effective weight w' ~ 1 + 0.2 N(0, 1); a gain-centred norm stores w' - gain_center.
    if p["weight_fmt"]:
        norm.register_buffer("weight", (w + (1.0 - _gain(p))).to(_DT[p["weight_fmt"]]))
    if p["residual_mode"] == "gated":
        gs = s["gate"]
        gg = torch.Generator(device="cpu").manual_seed(4127)
        n = 1 if gs.get("scalar") else s["hidden"]
        # the gate parameter in the model dtype, materialised as the norm-preserving residual does:
        # w = g.float() / temperature, beta = sigmoid(w), alpha = sqrt(max(eps, sigmoid(-w) * (1 + beta)))
        gp = (gs["mean"] + gs["std"] * torch.randn(n, generator=gg, dtype=torch.float32)).to(torch.bfloat16)
        wt = gp.float() / gs["temperature"]
        beta = torch.sigmoid(wt)
        alpha = torch.sqrt(torch.clamp(torch.sigmoid(-wt) * (1.0 + beta), min=gs["eps"]))
        gate = _Norm()
        if p["gate_alpha"] == "buffer":
            gate.register_buffer("alpha", alpha.contiguous())
        gate.register_buffer("beta", beta.contiguous())
        layer.gate = gate
        if s.get("next") and p["next_weight_fmt"]:
            gn = torch.Generator(device="cpu").manual_seed(4133)
            w2 = torch.randn(s["hidden"], generator=gn, dtype=torch.float32) * 0.2 + (1.0 - _gain(p, "next_"))
            nxt = _Norm()
            nxt.register_buffer("weight", w2.to(_DT[p["next_weight_fmt"]]))
            layer.next_norm = nxt
    return layer.to(device).eval()


def _gain(p, pre=""):
    """The constant the backend adds to the stored weight, as the fp32 it passes (unit_offset = 1)."""
    import struct
    g = float(p.get(pre + "gain_center") or 0.0) + (1.0 if p.get(pre + "unit_offset") else 0.0)
    return struct.unpack("f", struct.pack("f", g))[0]


def make_kv(name, ctx, width, device, seed=0):
    """A norm reads no cache."""
    return None


def make_inputs(name, ctx, width, device, seed=0):
    """Rows of one input distribution (``ctx``): 1 plain normal, residual 4x larger; 2 the same with
    a few outlier columns 64x larger and rows of different scale (the reduction has to carry a
    wide dynamic range); 3 magnitudes ~1e-3, where ``mean(h^2)`` is of the order of ``eps``; 4 (fp8
    output) plain, with the second quant group of every row zero in x and residual, so its scale is
    the amax floor."""
    torch = _torch()
    s, p = _cfg(name)
    H = s["hidden"]
    g = torch.Generator(device="cpu").manual_seed(7717 + 31 * int(ctx) + seed)
    x = torch.randn((width, H), generator=g, dtype=torch.float32)
    r = torch.randn((width, H), generator=g, dtype=torch.float32) * 4.0
    if int(ctx) == 2:
        cols = torch.randperm(H, generator=g)[: max(1, H // 512)]
        x[:, cols] *= 64.0
        scale = torch.logspace(-1, 1, width).reshape(width, 1)
        x, r = x * scale, r * scale
    elif int(ctx) == 3:
        x, r = x * 1e-3, r * 2.5e-4
    elif int(ctx) == 4 and p.get("out_fmt"):
        G = int(p["out_group"])
        x[:, G:2 * G] = 0.0
        r[:, G:2 * G] = 0.0
    if s.get("heads"):
        x, r = x.view(width, s["heads"], _seg(s)), r.view(width, s["heads"], _seg(s))
    out = {"x": x.to(_DT[_dt(s, "x")]).to(device)}
    if s["residual"]:
        out["residual"] = r.to(_DT[_dt(s, "residual")]).to(device)
    return out


def _round_to(t, fmt):
    torch = _torch()
    if not fmt:
        return t
    return t.to(torch.bfloat16).to(t.dtype)


def _quant32(v32, p):
    """``(q, scale)`` of the fp32 values ``v32`` ``[rows, hidden]``: the backend's fp32 steps of
    ``ref_stage_lib.act_quant_fp8(scale_op="div", q_op="mul_recip", eps=out_eps, ue8m0=...)`` -- scale
    = max(amax, out_eps) / out_max, q = clamp(v * (1 / scale)) -- with the backend's ``out_max``
    (``act_quant_fp8`` always divides by the format's finite max, and returns the product, not the
    two outputs). ``q`` holds fp8 values (as fp32), ``scale`` is fp32 ``[rows, hidden / group]``."""
    torch = _torch()
    G, mx = int(p["out_group"]), float(p["out_max"])
    rows = v32.shape[0]
    vg = v32.reshape(rows, -1, G)
    amax = vg.abs().amax(-1, keepdim=True).clamp_min(float(p["out_eps"]))
    # Tensor operands throughout: a Python-scalar division on CUDA is a multiply by the reciprocal.
    scale = amax / torch.full_like(amax, mx)
    if p["out_scale"] == "ue8m0":
        scale = torch.exp2(torch.ceil(torch.log2(scale.to(torch.float64)))).to(torch.float32)
    q = (vg * (torch.ones_like(scale) / scale)).clamp(-mx, mx)
    q = q.to(_fp8_dtype(p["out_fmt"])).to(torch.float32)
    return q.reshape(v32.shape), scale.reshape(rows, -1)


def ref64(name, layer, inputs, kv):
    """The float64 reference: ``ref_stage_lib.rmsnorm`` / ``add_rmsnorm`` with the backend's two
    rounding points (``sum_fmt``, ``norm_fmt``); per head over ``[rows * heads, head_dim]``; with an
    fp8 output the quant of :func:`_quant32` on the reference's value (rounded to ``out_in_fmt``)."""
    L = _lib()
    torch = _torch()
    s, p = _cfg(name)
    if _v3(p):
        return _ref64_v3(name, layer, inputs)
    kw = {"unit_offset": bool(p["unit_offset"]), "norm_fmt": p["norm_fmt"]}
    w, eps, x = layer.norm.weight, float(p["eps"]), inputs["x"]
    if s.get("heads"):
        y = L.rmsnorm(x.reshape(-1, _seg(s)), w, eps, **kw).reshape(x.shape)
        return (y.to(torch.float64),)
    if s["residual"]:
        y, h = L.add_rmsnorm(x, inputs["residual"], w, eps, sum_fmt=p["sum_fmt"], **kw)
        outs = [y.to(torch.float64), h.to(torch.float64)]
    else:
        outs = [L.rmsnorm(x, w, eps, **kw).to(torch.float64)]
    if not p.get("out_fmt"):
        return tuple(outs)
    v = outs[0]
    if p["out_in_fmt"]:
        v = v.to(torch.float32).to(torch.bfloat16).to(torch.float64)
    q, sc = _quant32(v.to(torch.float32), p)
    return tuple([q.to(torch.float64)] + outs[1:] + [sc.to(torch.float64)])


def _norm64(a, w, eps, input_scale, norm_fmt):
    """float64 RMSNorm of ``a`` over its last dim: ``w`` (effective, float64, or None) after the
    statistic (rounding the normalised value to ``norm_fmt`` first) or, ``input_scale``, before it."""
    L = _lib()
    if w is not None and input_scale:
        a = a * w
    v = a * (a.pow(2).mean(-1, keepdim=True) + eps).rsqrt()
    if w is None or input_scale:
        return v
    return L._round_fmt(v, norm_fmt or None) * w


def _ref64_v3(name, layer, inputs):
    """float64 reference of a v3 shape: the norm (gain centre, weight side, weight-less); gated, the
    blend ``alpha * stream + beta * GATE_Y_FMT(y)`` and the next norm of the stream as stored."""
    L = _lib()
    torch = _torch()
    s, p = _cfg(name)
    x = L.f64(inputs["x"])
    w = L.f64(layer.norm.weight) + _gain(p) if p["weight_fmt"] else None
    if s.get("heads"):
        y = _norm64(x.reshape(-1, _seg(s)), w, float(p["eps"]), p["input_scale"], p["norm_fmt"]).reshape(x.shape)
    else:
        y = _norm64(x, w, float(p["eps"]), p["input_scale"], p["norm_fmt"])
    if p["residual_mode"] != "gated":
        return (y,)
    beta = L.f64(layer.gate.beta)
    alpha = L.f64(layer.gate.alpha) if p["gate_alpha"] == "buffer" else float(p["gate_alpha"])
    z = alpha * L.f64(inputs["residual"]) + beta * L._round_fmt(y, p["gate_y_fmt"] or None)
    if not s.get("next"):
        return (z,)
    zz = z if _dt(s, "residual") == "fp32" else L._round_fmt(z, "bf16")
    w2 = L.f64(layer.next_norm.weight) + _gain(p, "next_") if p["next_weight_fmt"] else None
    return (_norm64(zz, w2, float(p["next_eps"]), p["next_input_scale"], ""), z)


def _native_v3(name, layer, inputs):
    """The v3 backend arithmetic in torch fp32 (one fused kernel's steps)."""
    torch = _torch()
    s, p = _cfg(name)
    xf = inputs["x"].to(torch.float32)

    def norm(a, w, eps, input_scale, norm_fmt):
        if w is not None and input_scale:
            a = a * w
        v = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + eps)
        if w is None or input_scale:
            return v
        return _round_to(v, norm_fmt) * w

    w = layer.norm.weight.to(torch.float32) + _gain(p) if p["weight_fmt"] else None
    y = norm(xf, w, float(p["eps"]), p["input_scale"], p["norm_fmt"])
    if p["residual_mode"] != "gated":
        return (y.to(_DT[_dt(s, "normed")]),)
    alpha = layer.gate.alpha if p["gate_alpha"] == "buffer" else float(p["gate_alpha"])
    z = alpha * inputs["residual"].to(torch.float32) + layer.gate.beta * _round_to(y, p["gate_y_fmt"])
    new = z.to(_DT[_dt(s, "residual")])
    if not s.get("next"):
        return (new,)
    w2 = layer.next_norm.weight.to(torch.float32) + _gain(p, "next_") if p["next_weight_fmt"] else None
    o = norm(new.to(torch.float32), w2, float(p["next_eps"]), p["next_input_scale"], "")
    return (o.to(_DT[_dt(s, "normed")]), new)


# ---------------------------------------------------------------------------
# the native: the same backend arithmetic, vectorised in torch fp32
# ---------------------------------------------------------------------------

def native(name):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend arithmetic in torch.

    With an fp8 output the quantised values are returned as fp32 (exactly the fp8 values): the
    harness's negative control multiplies every output, which torch cannot do on an fp8 tensor."""
    def fn(layer, **inputs):
        torch = _torch()
        s, p = _cfg(name)
        if _v3(p):
            return _native_v3(name, layer, inputs)
        x = inputs["x"]
        h = x.to(torch.float32)
        if s["residual"]:
            h = _round_to(h + inputs["residual"].to(torch.float32), p["sum_fmt"])
        n = _round_to(h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + float(p["eps"])), p["norm_fmt"])
        w = layer.norm.weight.to(torch.float32)
        if p["unit_offset"]:
            w = w + 1.0
        y = n * w
        if p.get("out_fmt"):
            q, sc = _quant32(_round_to(y, p["out_in_fmt"]), p)
            return (q, h.to(x.dtype), sc) if s["residual"] else (q, sc)
        y = y.to(x.dtype)
        return (y, h.to(x.dtype)) if s["residual"] else (y,)
    return fn


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call, for a cost-per-element read of the timings."""
    s, _ = _cfg(name)
    return 4.0 * width * s["hidden"]
