"""op template ``hc_stream`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage spec and
per-output tolerances, a random mixing projection / base / scale / norm weight, the float64 reference
(``ref_stage_lib.hc_post`` / ``hc_pre`` / ``rmsnorm`` with the backend's rounding points) and ``native``, a
vectorised torch implementation of the same backend arithmetic that serves as the baseline leg and the speed
denominator.

Nothing here is copied into a stage's ``kernel_src/``: it is the template's test bench. A real stage gets its
inputs and its reference from the layer contract instead.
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

    This directory holds an ``mk_stage.py`` and a ``stage_<op>.py``, and the stage task holds its own;
    whichever goes on the path first wins, and the candidate overlay's ``import mk_stage`` then resolves to
    the wrong one.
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


# Each entry is one verified configuration: ``hc`` / ``hidden`` / widths / port names and kinds shape the task,
# ``op_params`` is what the backend does (params.py). ``from_test_model`` marks the shapes taken from the model
# the workflow is developed on; a template needs at least two that are not, so that passing is evidence of
# generality rather than of fitting one checkpoint.
#
# ``ports``: the stage's 4 input and 4 output port names in the call's order; ``kinds``: the port kinds the
# synthetic skeleton gives them. ``weights``: the attribute paths of fn / base / scale (/ the norm weight) on
# the synthetic layer. ``wdist``: the synthetic weights' distribution (see :func:`Layer`).
#
# ``contexts`` are not sequence lengths (the op has no context): each is one input distribution, see
# ``make_inputs`` -- 1 plain, 2 outlier columns and rows of different scale, 3 magnitudes where the eps matter.
_DSV4_W = {"fn_std": 0.05, "scale": (0.07, 0.05, 0.2), "pre_base": 3.0, "post_base": (-1.5, 0.5),
           "comb_base": 3.0, "norm_w": (0.05, 0.012)}
_PLAIN_W = {"fn_std": 0.05, "scale": (0.1, 0.08, 0.25), "pre_base": 1.0, "post_base": (0.0, 1.0),
            "comb_base": 1.5, "norm_w": (1.0, 0.2)}
SHAPES = {
    "dsv4_hc4_h4096_trunc": {
        "why": "DeepSeek-V4-Flash's hc_ffn on gfx942 (config hc_mult 4, hidden 4096, hc_sinkhorn_iters 20, hc_eps / "
               "rms_norm_eps 1e-6, post multiplier 2.0): aiter's fused mhc_fused_post_pre with the ffn_norm folded "
               "in -- bf16 stores truncate, the mixes read the unrounded fp32 streams, the norm variance is over the "
               "fp32 collapse; hand-off inputs, the stream / mixes to the layer, the normed row hand-off",
        "from_test_model": True,
        "hc": 4, "hidden": 4096, "widths": [1], "contexts": [1, 2, 3], "wdist": _DSV4_W,
        "ports": (("attn_out", "residual1", "post_mix1", "res_mix1"), ("residual2", "post_mix2", "res_mix2", "ln2_out")),
        "kinds": {"attn_out": "handoff", "residual1": "handoff", "post_mix1": "handoff", "res_mix1": "handoff",
                  "residual2": "layer_output", "post_mix2": "layer_output", "res_mix2": "layer_output",
                  "ln2_out": "handoff"},
        "weights": ("hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "ffn_norm.weight"),
        "fn_pad": 0,
        "op_params": {"rms_eps": 1e-6, "pre_eps": 1e-6, "sinkhorn_eps": 1e-6, "post_mult": 2.0, "sinkhorn_iters": 20,
                      "store_round": "trunc", "mix_from": "unrounded", "mix_weight_fmt": "fp32",
                      "mix_weight_strides": [16384, 1], "fused_norm": True, "norm_eps": 1e-6, "norm_var": "exact",
                      "norm_fmt": "", "norm_weight_fmt": "bf16"},
    },
    "torchref_hc2_h2560_rne_stored_w2": {
        "why": "vLLM's unfused fallback (forward_native: mhc_post_torch + mhc_pre_torch, then the separate IR "
               "rms_norm), which runs where the fused kernel does not (hc_mult != 4): round-to-nearest stores, the "
               "mixes and their RMS from the STORED bf16 streams, the norm a separate op over the stored collapse "
               "that casts x * inv to the weight type first; 2 streams, 7 Sinkhorn iterations, eps 1e-5, a PADDED "
               "fn row stride (5184 > 2 * 2560), width 2, every port hand-off",
        "from_test_model": False,
        "hc": 2, "hidden": 2560, "widths": [2], "contexts": [1, 2, 3], "wdist": _PLAIN_W,
        "ports": (("x", "residual", "post_mix", "res_mix"), ("new_residual", "new_post_mix", "new_res_mix", "layer_input")),
        "kinds": {"x": "handoff", "residual": "handoff", "post_mix": "handoff", "res_mix": "handoff",
                  "new_residual": "handoff", "new_post_mix": "handoff", "new_res_mix": "handoff",
                  "layer_input": "handoff"},
        "weights": ("hc.fn", "hc.base", "hc.scale", "norm.weight"),
        "fn_pad": 64,
        "op_params": {"rms_eps": 1e-6, "pre_eps": 1e-5, "sinkhorn_eps": 1e-5, "post_mult": 1.5, "sinkhorn_iters": 7,
                      "store_round": "rne", "mix_from": "stored", "mix_weight_fmt": "fp32",
                      "mix_weight_strides": [5184, 1], "fused_norm": True, "norm_eps": 1e-5, "norm_var": "rounded",
                      "norm_fmt": "bf16", "norm_weight_fmt": "bf16"},
    },
    "aiter_nonorm_hc4_h7168_w3": {
        "why": "aiter's fused post + pre without a folded norm (mhc_fused_post_pre called with norm_weight=None, "
               "which runs mhc_pre_big_fuse; a caller choice, not vLLM's hidden-size gate, which does fold the norm "
               "at this hidden size) on gfx942: truncating stores, mixes from the unrounded streams, the output the "
               "stored collapse (the norm runs outside); hidden 7168, width 3, x a hand-off, the streams and the "
               "input mixes layer inputs, every output hand-off",
        "from_test_model": False,
        "hc": 4, "hidden": 7168, "widths": [3], "contexts": [1, 2, 3], "wdist": _PLAIN_W,
        "ports": (("x", "residual", "post_mix", "res_mix"), ("new_residual", "new_post_mix", "new_res_mix", "layer_input")),
        "kinds": {"x": "handoff", "residual": "layer_input", "post_mix": "layer_input", "res_mix": "layer_input",
                  "new_residual": "handoff", "new_post_mix": "handoff", "new_res_mix": "handoff",
                  "layer_input": "handoff"},
        "weights": ("hc.fn", "hc.base", "hc.scale"),
        "fn_pad": 0,
        "op_params": {"rms_eps": 1e-6, "pre_eps": 1e-6, "sinkhorn_eps": 1e-6, "post_mult": 1.0, "sinkhorn_iters": 20,
                      "store_round": "trunc", "mix_from": "unrounded", "mix_weight_fmt": "fp32",
                      "mix_weight_strides": [28672, 1], "fused_norm": False},
    },
    "rne_exact_hc3_h1280_f32w_w4": {
        "why": "a synthetic hidden-axis combination no modelled backend runs as a whole: a fused post + pre + norm "
               "whose stores round to nearest (as the gfx950 bf16 convert does) with the mixes from the unrounded "
               "streams and the norm variance over the fp32 collapse, an fp32 norm weight, 3 "
               "streams (2n + n^2 = 15 mixes; 48 stream values per column task), hidden 1280, 12 Sinkhorn "
               "iterations, width 4; the streams hand-off, x / the input mixes layer inputs, the normed row to the "
               "layer",
        "from_test_model": False,
        "hc": 3, "hidden": 1280, "widths": [4], "contexts": [1, 2, 3], "wdist": _PLAIN_W,
        "ports": (("x", "residual", "post_mix", "res_mix"), ("new_residual", "new_post_mix", "new_res_mix", "layer_input")),
        "kinds": {"x": "layer_input", "residual": "handoff", "post_mix": "layer_input", "res_mix": "layer_input",
                  "new_residual": "handoff", "new_post_mix": "handoff", "new_res_mix": "handoff",
                  "layer_input": "layer_output"},
        "weights": ("hc.fn", "hc.base", "hc.scale", "norm.weight"),
        "fn_pad": 0,
        "op_params": {"rms_eps": 1e-6, "pre_eps": 1e-6, "sinkhorn_eps": 1e-6, "post_mult": 2.0, "sinkhorn_iters": 12,
                      "store_round": "rne", "mix_from": "unrounded", "mix_weight_fmt": "fp32",
                      "mix_weight_strides": [3840, 1], "fused_norm": True, "norm_eps": 1e-6, "norm_var": "exact",
                      "norm_fmt": "", "norm_weight_fmt": "fp32"},
    },
}

STAGE_ID = "hc_stream"


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def _mixes(n):
    return 2 * n + n * n


# ---------------------------------------------------------------------------
# numerics (PG 5: only the roundings whose two inputs differ count)
# ---------------------------------------------------------------------------

def _numerics(name):
    """``{output: numerics}``, derived the way a Contract derives a stage tolerance: the kernel's fp32 steps
    against the float64 reference. A bf16 rounding whose input differs on the two sides (fp32 vs fp64) can
    land a whole ulp apart: 2u for a truncating store, and for an intermediate (re-used) rounding; a final
    round-to-nearest store is u (x2 safety at the end, as the other templates)."""
    L = _lib()
    s, p = _cfg(name)
    n, H = s["hc"], s["hidden"]
    K = n * H
    u32, u16 = L.unit_roundoff("fp32"), L.unit_roundoff("bf16")
    trunc = p["store_round"] == "trunc"

    def final(what):
        if trunc:
            return L.Bound(2 * u16, [f"{what} (truncated) on both sides: an element whose value moved across a store "
                                     f"boundary moves one ulp <= 2u|x| = {2 * u16:.3g} (max metric: one element suffices)"])
        return L.rounding("bf16", what)

    def inter(what):
        return L.Bound(2 * u16, [f"{what} on both sides ({p['store_round']}): an element whose value moved across a "
                                 f"boundary moves one ulp <= 2u|x| = {2 * u16:.3g}"])

    mix = [L.dot(K, what=f"mix GEMM over the {n}x{H} fp32 streams"),
           L.dot(K, what="sum of squares of the mix RMS"),
           L.Bound(2 * u32, ["rsqrt and the scale multiply in fp32: 2 u32"])]
    if p["mix_from"] == "stored":
        mix.append(L.requant_flip_bound(L.dot(n + 1, what="new stream (fp32)"), "bf16",
                                        what="the stored bf16 stream the mixes read"))
    out = {}
    out["new_residual"] = L.compose(L.dot(n + 1, what=f"new stream = comb^T streams + post * x ({n + 1} products, fp32)"),
                                    final("new streams stored bf16")).as_tol()
    out["new_post_mix"] = L.compose(*mix, L.Bound(3 * u32, ["sigmoid (exp, reciprocal) and the post multiplier: 3 u32"]),
                                    L.rounding("fp32", "post mix store")).as_tol()
    it = int(p["sinkhorn_iters"])
    out["new_res_mix"] = L.compose(*mix, L.Bound((2 * it + 2) * u32, [f"Sinkhorn softmax + {it} (row, column) "
                                                                     f"normalisations: {2 * it + 2} fp32 divisions"]),
                                   L.rounding("fp32", "comb store")).as_tol()
    parts = [L.dot(n, what=f"collapse sum_h pre_h * stream_h ({n} terms)")]
    if p["fused_norm"]:
        parts += [inter("collapse stored bf16"), L.dot(H, what="norm sum of squares"),
                  L.Bound(2 * u32, ["rsqrt + weight multiply in fp32: 2 u32"])]
        if p["norm_fmt"]:
            parts.append(inter("lay * inv rounded to bf16 before the weight"))
        parts.append(final("normed row stored bf16"))
    else:
        parts.append(final("collapsed row stored bf16"))
    out["out"] = L.compose(*parts).as_tol()
    return out


def _named_numerics(name):
    s, _ = _cfg(name)
    num = _numerics(name)
    return dict(zip(s["ports"][1], (num["new_residual"], num["new_post_mix"], num["new_res_mix"], num["out"])))


def tol(name):
    """The normed row's ``numerics`` entry (the loosest output; the others have their own)."""
    return _numerics(name)["out"]


def _ports(name, w):
    s, _ = _cfg(name)
    n, H = s["hc"], s["hidden"]
    shapes = (f"[{w}, {H}]", f"[{w}, {n}, {H}]", f"[{w}, {n}, 1]", f"[{w}, {n}, {n}]")
    dtypes = ("bf16", "bf16", "fp32", "fp32")
    oshapes = (shapes[1], shapes[2], shapes[3], shapes[0])
    odtypes = ("bf16", "fp32", "fp32", "bf16")

    def port(nm, shape, dtype):
        return {"name": nm, "shape": shape, "dtype": dtype, "layout": "row", "rank": "own", "kind": s["kinds"][nm]}

    ins = [port(nm, sh, dt) for nm, sh, dt in zip(s["ports"][0], shapes, dtypes)]
    outs = [port(nm, sh, dt) for nm, sh, dt in zip(s["ports"][1], oshapes, odtypes)]
    return ins, outs


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, _ = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _ports(name, w)
    return {
        "stage": STAGE_ID, "layer_kind": f"template_{name}",
        "native_op": f"synthetic stream mix ({s['why']})",
        "inputs": ins, "outputs": outs, "weights": list(s["weights"]), "widths": [w], "dtype": "bf16",
        "regime": "decode",
    }


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics."""
    o = op_spec(name, width=width)
    num = _named_numerics(name)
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


def Layer(name, device):
    """Stands in for the framework layer: the stage may read tensors off it and nothing else.

    A real ``torch.nn.Module`` tree, so the candidate leg's fence (a forward pre-hook on every submodule) catches
    a candidate that tries to run it. The tensors are built on ``device`` (not moved there: a moved strided view
    would come back contiguous): fn ``[M, n * H]`` fp32 (a view with row stride ``n * H + fn_pad``), base ``[M]``,
    scale ``[3]`` fp32 and the norm weight ``[H]``, with the distributions of ``wdist`` -- the DeepSeek-V4 shape
    mimics the checkpoint's (fn std 0.05, scales 0.05 .. 0.3, large-magnitude bases, a norm weight near 0.05).
    """
    torch = _torch()
    s, p = _cfg(name)
    n, H = s["hc"], s["hidden"]
    M, K = _mixes(n), n * s["hidden"]
    wd = s["wdist"]

    class _Mod(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic module has no implementation")

    g = torch.Generator(device="cpu").manual_seed(5101)
    fn = torch.randn(M, K + s["fn_pad"], generator=g, dtype=torch.float32) * wd["fn_std"]
    base = torch.cat([torch.randn(n, generator=g) * wd["pre_base"],
                      wd["post_base"][0] + wd["post_base"][1] * torch.randn(n, generator=g),
                      torch.randn(n * n, generator=g) * wd["comb_base"]]).to(torch.float32)
    scale = torch.tensor(wd["scale"], dtype=torch.float32)
    nw = wd["norm_w"][0] + wd["norm_w"][1] * torch.randn(H, generator=g, dtype=torch.float32)
    layer = _Mod()
    big = fn.to(device)
    tensors = {s["weights"][0]: big[:, :K], s["weights"][1]: base.to(device), s["weights"][2]: scale.to(device)}
    if p["fused_norm"]:
        nfmt = {"bf16": torch.bfloat16, "fp32": torch.float32}[p["norm_weight_fmt"]]
        tensors[s["weights"][3]] = nw.to(nfmt).to(device)
    for path, t in tensors.items():
        mod = layer
        parts = path.split(".")
        for part in parts[:-1]:
            if not hasattr(mod, part):
                setattr(mod, part, _Mod())
            mod = getattr(mod, part)
        mod.register_buffer(parts[-1], t)
    return layer.eval()


def _get(layer, path):
    t = layer
    for part in path.split("."):
        t = getattr(t, part)
    return t


def make_kv(name, ctx, width, device, seed=0):
    """The op reads no cache."""
    return None


def make_inputs(name, ctx, width, device, seed=0):
    """One input distribution (``ctx``): 1 plain (x ~ N(0, 1), streams ~ 4 N(0, 1), post mix in (0, 2),
    a doubly-stochastic-ish comb); 2 the same with a few outlier columns 32x larger and rows of different
    scale; 3 magnitudes ~1e-3, where the eps of the RMS and the norm matter."""
    torch = _torch()
    s, _ = _cfg(name)
    n, H = s["hc"], s["hidden"]
    g = torch.Generator(device="cpu").manual_seed(9311 + 31 * int(ctx) + seed)
    x = torch.randn((width, H), generator=g, dtype=torch.float32)
    r = torch.randn((width, n, H), generator=g, dtype=torch.float32) * 4.0
    post = 2.0 * torch.sigmoid(torch.randn((width, n, 1), generator=g, dtype=torch.float32))
    c = torch.softmax(1.5 * torch.randn((width, n, n), generator=g, dtype=torch.float32), -1)
    for _ in range(4):
        c = c / c.sum(-2, keepdim=True)
        c = c / c.sum(-1, keepdim=True)
    if int(ctx) == 2:
        cols = torch.randperm(H, generator=g)[: max(1, H // 512)]
        x[:, cols] *= 32.0
        r[:, :, cols] *= 32.0
        sc = torch.logspace(-1, 1, width).reshape(width, 1)
        x, r = x * sc, r * sc.reshape(width, 1, 1)
    elif int(ctx) == 3:
        x, r = x * 1e-3, r * 1e-3
    pn = s["ports"][0]
    return {pn[0]: x.to(torch.bfloat16).to(device), pn[1]: r.to(torch.bfloat16).to(device),
            pn[2]: post.contiguous().to(device), pn[3]: c.contiguous().to(device)}


# ---------------------------------------------------------------------------
# float64 reference and the fp32 native
# ---------------------------------------------------------------------------

def ref64(name, layer, inputs, kv):
    """The float64 reference: ``ref_stage_lib.hc_post`` (the stored streams; with ``mix_from "unrounded"`` also
    the unrounded ones the mixes read) and ``hc_pre`` (mixes, Sinkhorn, collapse and the folded norm with the
    backend's rounding mode and variance source); with ``norm_fmt "bf16"`` the norm is ``ref_stage_lib.rmsnorm``
    of the stored collapse with ``norm_fmt`` (a separate norm), rounded to bf16."""
    L = _lib()
    s, p = _cfg(name)
    xn, rn, pn, cn = s["ports"][0]
    x, res, post, comb = inputs[xn], inputs[rn], inputs[pn], inputs[cn]
    mode = p["store_round"]
    new = L.hc_post(x, res, post, comb, out_fmt="bf16", round_mode=mode)
    mix = L.hc_post(x, res, post, comb, out_fmt=None) if p["mix_from"] == "unrounded" else None
    fn, base, scale = (_get(layer, w) for w in s["weights"][:3])
    kw = dict(rms_eps=p["rms_eps"], pre_eps=p["pre_eps"], sinkhorn_eps=p["sinkhorn_eps"], post_mult=p["post_mult"],
              iters=p["sinkhorn_iters"], collapse_fmt="bf16", out_fmt="bf16", round_mode=mode, mix_stream=mix)
    if p["fused_norm"] and not p["norm_fmt"]:
        postm, combm, row = L.hc_pre(new, fn, scale, base, norm_weight=_get(layer, s["weights"][3]),
                                     norm_eps=p["norm_eps"], norm_var=p["norm_var"], **kw)
    else:
        postm, combm, row = L.hc_pre(new, fn, scale, base, **kw)
        if p["fused_norm"]:
            row = L.round_to(L.rmsnorm(row, _get(layer, s["weights"][3]), p["norm_eps"], norm_fmt=p["norm_fmt"]),
                             "bf16", mode)
    return (new, postm, combm, row)


def _st(t, trunc):
    """``t`` (fp32) as the backend stores it in bf16, as fp32."""
    torch = _torch()
    if trunc:
        return (t.contiguous().view(torch.int32) & -65536).view(torch.float32)
    return t.to(torch.bfloat16).to(torch.float32)


def native(name):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend arithmetic in torch fp32 (the fused
    kernel's steps: x * post then the comb-weighted streams, the mix GEMV and the sum of squares over the streams
    the backend reads, sigmoid / Sinkhorn in fp32, the collapse of the stored streams, the folded norm)."""
    def fn(layer, **inputs):
        torch = _torch()
        s, p = _cfg(name)
        n, H = s["hc"], s["hidden"]
        xn, rn, pn, cn = s["ports"][0]
        x, res = inputs[xn].to(torch.float32), inputs[rn].to(torch.float32)
        post, comb = inputs[pn].to(torch.float32), inputs[cn].to(torch.float32)
        w = x.shape[0]
        trunc = p["store_round"] == "trunc"
        new = x.unsqueeze(1) * post                       # [w, n, H]: x * post_j
        for i in range(n):
            new = new + comb[:, i, :].unsqueeze(-1) * res[:, i:i + 1, :]
        st = _st(new, trunc)
        v = (st if p["mix_from"] == "stored" else new).reshape(w, n * H)
        fnw, base, scale = (_get(layer, q) for q in s["weights"][:3])
        rms = torch.rsqrt(v.square().sum(-1, keepdim=True) / (n * H) + p["rms_eps"])
        m = (v @ fnw.t()) * rms
        pre = torch.sigmoid(m[:, :n] * scale[0] + base[:n]) + p["pre_eps"]
        postm = torch.sigmoid(m[:, n:2 * n] * scale[1] + base[n:2 * n]) * p["post_mult"]
        c = (m[:, 2 * n:] * scale[2] + base[2 * n:]).reshape(w, n, n)
        eps = p["sinkhorn_eps"]
        c = torch.softmax(c, -1) + eps
        c = c / (c.sum(-2, keepdim=True) + eps)
        for _ in range(int(p["sinkhorn_iters"]) - 1):
            c = c / (c.sum(-1, keepdim=True) + eps)
            c = c / (c.sum(-2, keepdim=True) + eps)
        coll = (pre.unsqueeze(-1) * st).sum(1)
        lay = _st(coll, trunc)
        if p["fused_norm"]:
            nw = _get(layer, s["weights"][3]).to(torch.float32)
            u = coll if p["norm_var"] == "exact" else lay
            inv = torch.rsqrt(u.square().sum(-1, keepdim=True) / H + p["norm_eps"])
            if p["norm_fmt"]:
                y = _st(lay * inv, False) * nw
            else:
                y = lay * nw * inv
            out = _st(y, trunc)
        else:
            out = lay
        return (st.to(torch.bfloat16), postm.unsqueeze(-1).contiguous(), c.contiguous(), out.to(torch.bfloat16))
    return fn


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call, for a cost-per-element read of the timings."""
    s, _ = _cfg(name)
    n, H = s["hc"], s["hidden"]
    return 2.0 * width * n * H * (_mixes(n) + n + 2)

