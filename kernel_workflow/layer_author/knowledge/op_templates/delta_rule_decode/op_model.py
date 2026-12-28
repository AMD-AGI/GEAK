"""op template ``delta_rule_decode`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage
spec and tolerances, a stand-in layer holding ``A_log`` / ``dt_bias`` / the gated norm's weight, a
recurrent state buffer of random contents with per-row slot indices, the float64 reference and
``native``, a torch fp32 implementation of the same backend algorithm (the FLA / aiter decode
kernels' order of operations) that serves as the baseline leg and the speed denominator.

The stage updates its recurrent state in place, so the stage spec carries ``state_write``:
``template_cases`` resets the whole state buffer to its pristine contents before every call
(:func:`state_reset`) and compares the whole buffer after it (:func:`state_readback`) against the
reference's. A stage that does not write the state back, writes the wrong slot / head / layout, or
touches a padding row's slot or anything between slots fails like a wrong output.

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
    """Import ``name`` from ``path`` without touching ``sys.path`` (this directory holds an
    ``mk_stage.py`` and a ``stage_<op>.py`` that would shadow the stage task's own)."""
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


# Each entry is one verified configuration. ``n_k_heads`` / ``n_v_heads`` / dims / widths shape the
# task; ``ports`` names the stage's ports and their forms (3 = [rows, heads, dim], 2 = flat); the
# ``bench`` block is how the test bench draws its state and parameters; ``op_params`` is what the
# backend does (params.py input). None of the shapes comes from a local checkpoint (no such model is
# available): they follow the head counts / dims / state formats of the configs and code the
# provenance names, split per TP rank.
SHAPES = {
    "gdn_hk4_hv8_bf16state": {
        "why": "GatedDeltaNet with a per-head decay, GQA 4 k heads -> 8 v heads (a 16 / 32-head config at "
               "TP 4), bf16 recurrent state (mamba_ssm_cache_dtype auto = model dtype) in pages with a "
               "gap after each slot, FLA padding rule (index <= 0), flat output",
        "from_test_model": False,
        "n_k_heads": 4, "n_v_heads": 8, "k_dim": 128, "v_dim": 128, "widths": [1], "contexts": [1, 2],
        "ports": {"q": ("q", 3), "k": ("k", 3), "v": ("v", 3), "a": ("a", 2), "b": ("b", 2), "z": ("z", 3),
                  "out": ("out", 2)},
        "bench": {"state_scale": 1.0, "slot_gap": 4096, "layout": "vk", "pad_rows": [], "zero_slot_row": None,
                  "mixer": "linear_attn", "norm_attr": "norm", "dt_bias": "inv_softplus", "threads": 256},
        "op_params": {"gate_granularity": "head", "gate_fn": "softplus", "softplus_threshold": 20.0,
                      "beta_fn": "sigmoid", "qk_norm": "l2", "l2norm_eps": 1e-6, "scale": 128 ** -0.5,
                      "state_fmt": "bf16", "pad_index_max": 0, "o_fmt": "bf16", "norm_eps": 1e-6,
                      "norm_act": "silu", "norm_weight_fmt": "bf16", "dt_bias_fmt": "bf16",
                      "head_map": "block", "conv": "separate"},
    },
    "gdn_hk2_hv4_w2_fp32state_pad": {
        "why": "GatedDeltaNet at TP 8 (2 k heads -> 4 v heads), fp32 state (a config's mamba_ssm_dtype "
               "float32), width 2 with a padding row (aiter rule: only index < 0 is padding, so row 0 "
               "lives in slot 0), [rows, heads, dim] output, flat z, fp32 dt_bias and norm weight, small "
               "state so the norm eps is visible",
        "from_test_model": False,
        "n_k_heads": 2, "n_v_heads": 4, "k_dim": 128, "v_dim": 128, "widths": [2], "contexts": [1, 2],
        "ports": {"q": ("q", 3), "k": ("k", 3), "v": ("v", 3), "a": ("a", 2), "b": ("b", 2), "z": ("z", 2),
                  "out": ("out", 3)},
        "bench": {"state_scale": 0.05, "slot_gap": 0, "layout": "vk", "pad_rows": [1], "pad_value": -1,
                  "zero_slot_row": 0, "mixer": "linear_attn", "norm_attr": "norm", "dt_bias": "uniform",
                  "v_scale": 0.05, "threads": 256},
        "op_params": {"gate_granularity": "head", "gate_fn": "softplus", "softplus_threshold": 20.0,
                      "beta_fn": "sigmoid", "qk_norm": "l2", "l2norm_eps": 1e-6, "scale": 128 ** -0.5,
                      "state_fmt": "fp32", "pad_index_max": -1, "o_fmt": "bf16", "norm_eps": 1e-6,
                      "norm_act": "silu", "norm_weight_fmt": "fp32", "dt_bias_fmt": "fp32",
                      "head_map": "block", "conv": "separate"},
    },
    "kda_h8_w2_channel_lb": {
        "why": "KDA: decay per k channel with the lower-bounded sigmoid gate, 8 heads (q / k / v heads "
               "equal), fp32 state, sigmoid output gate with eps 1e-5, [rows, heads, dk] gate input, "
               "width 2, aiter padding rule",
        "from_test_model": False,
        "n_k_heads": 8, "n_v_heads": 8, "k_dim": 128, "v_dim": 128, "widths": [2], "contexts": [1, 2],
        "ports": {"q": ("q", 3), "k": ("k", 3), "v": ("v", 3), "a": ("g", 3), "b": ("beta", 2),
                  "z": ("g2", 3), "out": ("o", 2)},
        "bench": {"state_scale": 0.05, "slot_gap": 0, "layout": "vk", "pad_rows": [], "zero_slot_row": None,
                  "mixer": "self_attn", "norm_attr": "o_norm", "dt_bias": "uniform", "v_scale": 0.05,
                  "threads": 256},
        "op_params": {"gate_granularity": "channel", "gate_fn": "lower_bound_sigmoid", "gate_lower_bound": -5.0,
                      "beta_fn": "sigmoid", "qk_norm": "l2", "l2norm_eps": 1e-6, "scale": 128 ** -0.5,
                      "state_fmt": "fp32", "pad_index_max": -1, "o_fmt": "bf16", "norm_eps": 1e-5,
                      "norm_act": "sigmoid", "norm_weight_fmt": "bf16", "dt_bias_fmt": "fp32",
                      "head_map": "block", "conv": "separate"},
    },
    "kda_h4_dk64_softplus_kvstate_pad": {
        "why": "KDA with the softplus gate per channel, 64-wide heads, bf16 state stored k-major "
               "([slot, h, dk, dv]: row stride 1, column stride dv), width 2 with a padding row under the "
               "FLA rule (index 0), flat gate and output",
        "from_test_model": False,
        "n_k_heads": 4, "n_v_heads": 4, "k_dim": 64, "v_dim": 64, "widths": [2], "contexts": [1, 3],
        "ports": {"q": ("q", 3), "k": ("k", 3), "v": ("v", 3), "a": ("raw_g", 2), "b": ("raw_beta", 2),
                  "z": ("out_gate", 2), "out": ("out", 2)},
        "bench": {"state_scale": 1.0, "slot_gap": 64, "layout": "kv", "pad_rows": [1], "pad_value": 0,
                  "zero_slot_row": None, "mixer": "self_attn", "norm_attr": "o_norm", "dt_bias": "inv_softplus",
                  "threads": 256},
        "op_params": {"gate_granularity": "channel", "gate_fn": "softplus", "softplus_threshold": 20.0,
                      "beta_fn": "sigmoid", "qk_norm": "l2", "l2norm_eps": 1e-6, "scale": 64 ** -0.5,
                      "state_fmt": "bf16", "pad_index_max": 0, "o_fmt": "bf16", "norm_eps": 1e-5,
                      "norm_act": "silu", "norm_weight_fmt": "bf16", "dt_bias_fmt": "fp32",
                      "head_map": "block", "conv": "separate"},
    },
}

STAGE_ID = "delta_rule"


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def state_strides(name):
    """``op_params["state_strides"]`` of a shape: element strides of ``S[slot, h, i, j]`` in its buffer.
    ``vk``: [slot, h, dv, dk] (the FLA / aiter layout), ``kv``: [slot, h, dk, dv]; ``slot_gap`` extra
    elements after each slot (a page that also holds other state)."""
    s = SHAPES[name]
    b, hv, dk, dv = s["bench"], s["n_v_heads"], s["k_dim"], s["v_dim"]
    box = hv * dk * dv
    if b["layout"] == "vk":
        return {"slot": box + b["slot_gap"], "head": dv * dk, "row": dk, "col": 1}
    return {"slot": box + b["slot_gap"], "head": dv * dk, "row": 1, "col": dv}


def _u32():
    return _lib().unit_roundoff("fp32")


def _recurrence_parts(L, name):
    s, p = _cfg(name)
    dk = s["k_dim"]
    parts = []
    if p["qk_norm"] == "l2":
        parts.append(L.dot(dk, "fp32", what="q / k sum of squares (l2 norm)"))
    # exp(g) carries (|g| + 2) u of relative error (the gate chain softplus / sigmoid / exp in fp32),
    # but it multiplies the state by e^g: |g| e^g <= 1/e, so against the state's own scale the decay
    # contributes a few u whatever g is.
    parts.append(L.Bound(8 * _u32(), ["decay exp(g): (|g| + 2) u relative, weighted by e^g (|g| e^g <= 1/e)"]))
    parts.append(L.dot(dk, "fp32", what="state row dots S'k / S'q over dk"))
    parts.append(L.Bound(3 * _u32(), ["beta (v - S'k), the update and u (k . q) in fp32"]))
    return parts


def tol(name):
    """The output's ``numerics`` entry, derived the way a Contract derives a stage tolerance.

    The stored state is read identically on both sides (no term); the recurrent output's rounding to
    o_fmt counts, because its input is fp32 in the kernel and fp64 in the reference."""
    L = _lib()
    s, p = _cfg(name)
    parts = _recurrence_parts(L, name)
    if p["o_fmt"]:
        parts.append(L.rounding(p["o_fmt"], "recurrent output rounded before the gated norm"))
    parts.append(L.rmsnorm_bound(s["v_dim"], "bf16"))
    parts.append(L.Bound(3 * _u32(), ["output-gate activation and weight multiply in fp32"]))
    return L.compose(*parts).as_tol()


def state_tol(name):
    """The written state's ``numerics`` entry: the recurrence error and the state format's rounding.
    Elements outside the row's slot are compared too, and must come back bit-identical."""
    L = _lib()
    _, p = _cfg(name)
    parts = _recurrence_parts(L, name) + [L.rounding(p["state_fmt"], "state element stored")]
    return L.compose(*parts).as_tol()


def _ports(name, w):
    s, _ = _cfg(name)
    hk, hv, dk, dv = s["n_k_heads"], s["n_v_heads"], s["k_dim"], s["v_dim"]
    a_cols = dk if s["op_params"]["gate_granularity"] == "channel" else 1
    dims = {"q": (hk, dk), "k": (hk, dk), "v": (hv, dv), "a": (hv, a_cols), "b": (hv, 1), "z": (hv, dv),
            "out": (hv, dv)}

    def port(role):
        pname, rank = s["ports"][role]
        h, dd = dims[role]
        shape = f"[{w}, {h}, {dd}]" if rank == 3 else f"[{w}, {h * dd}]"
        return {"name": pname, "shape": shape, "dtype": "bf16", "layout": "heads" if rank == 3 else "rows",
                "rank": "own"}
    return [port(r) for r in ("q", "k", "v", "a", "b", "z")], [port("out")]


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, _ = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _ports(name, w)
    return {"stage": STAGE_ID, "layer_kind": f"template_{name}",
            "native_op": f"synthetic gated delta rule decode + gated rmsnorm ({s['why']})",
            "inputs": ins, "outputs": outs, "weights": [], "widths": [w], "dtype": "bf16", "regime": "decode",
            "skeleton": {"threads": s["bench"]["threads"]}}


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics."""
    o = op_spec(name, width=width)
    t = tol(name)
    outs = [dict(x, tol=t["tol"]) for x in o["outputs"]]
    return {"id": STAGE_ID, "tp": 1, "native_op": o["native_op"], "inputs": o["inputs"], "outputs": outs,
            "weights": [], "kv": True, "consumes": [x["name"] for x in o["inputs"]],
            "produces": [x["name"] for x in outs], "numerics": {x["name"]: t for x in outs},
            "state_write": {"name": "ssm_state", "numerics": state_tol(name)}}


def op_params(name):
    return dict(SHAPES[name]["op_params"], state_strides=state_strides(name))


def widths(name):
    return list(SHAPES[name]["widths"])


def contexts(name):
    """The case axis: a draw of the state's contents and slot assignment (a decode step has no
    context length here: the state summarises it)."""
    return list(SHAPES[name]["contexts"])


# ---------------------------------------------------------------------------
# the synthetic layer, inputs and state
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _dt(fmt):
    torch = _torch()
    return {"bf16": torch.bfloat16, "fp32": torch.float32}[fmt]


def Layer(name, device):
    """Stands in for the framework layer: the stage reads ``A_log``, ``dt_bias`` and the gated norm's
    weight off its delta-rule module and nothing else. A real ``torch.nn.Module`` tree, so the
    candidate leg's fence catches a candidate that tries to run it."""
    torch = _torch()
    s, p = _cfg(name)
    b, hv, dk, dv = s["bench"], s["n_v_heads"], s["k_dim"], s["v_dim"]

    class _Mixer(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic delta-rule module has no implementation")

    class _Norm(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic gated norm has no implementation")

    class _Layer(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    g = torch.Generator(device="cpu").manual_seed(31)
    n_dt = hv * dk if p["gate_granularity"] == "channel" else hv
    a_log = torch.log(torch.empty(hv).uniform_(1.0, 16.0, generator=g)).to(torch.float32)
    if b["dt_bias"] == "inv_softplus":
        # dt ~ log-uniform(1e-3, 1e-1), dt_bias = softplus^-1(dt): the usual initialisation
        dt = torch.exp(torch.empty(n_dt).uniform_(-6.9, -2.3, generator=g))
        dtb = dt + torch.log(-torch.expm1(-dt))
    else:
        dtb = torch.empty(n_dt).uniform_(-1.5, 1.5, generator=g)
    w = 1.0 + 0.2 * torch.randn(dv, generator=g)
    mixer, norm, layer = _Mixer(), _Norm(), _Layer()
    mixer.register_buffer("A_log", a_log)
    mixer.register_buffer("dt_bias", dtb.to(_dt(p["dt_bias_fmt"])))
    norm.register_buffer("weight", w.to(_dt(p["norm_weight_fmt"])))
    setattr(mixer, b["norm_attr"], norm)
    setattr(layer, b["mixer"], mixer)
    return layer.to(device).eval()


def _mixer(name, layer):
    s, _ = _cfg(name)
    m = getattr(layer, s["bench"]["mixer"])
    return m, getattr(m, s["bench"]["norm_attr"])


class State:
    """The recurrent state buffer (a flat allocation the ``[slot, h, i, j]`` view strides into), its
    pristine copy and the per-row slot indices on a metadata object, as the backend hands them."""

    class _MD:
        def __init__(self, idx):
            self.non_spec_state_indices_tensor = idx

    def __init__(self, buf, view, idx, slots):
        self.buf, self.pristine, self.ssm_state = buf, buf.clone(), view
        self.md = State._MD(idx)
        # Host mirror of the slots: nothing on the reference / native path reads device memory back
        # (a CUDA graph capture would abort on the sync). A backend knows them on the host too.
        self.slots = [int(x) for x in slots]


def n_slots(name, width):
    return 2 * int(width) + 3


def slots(name, ctx, width):
    """Row r's state index: slots handed out back to front with a gap (a kernel that assumes slot ==
    row fails); padding rows get the backend's padding value; ``zero_slot_row`` lives in slot 0."""
    s, _ = _cfg(name)
    b, n = s["bench"], n_slots(name, width)
    out = []
    for r in range(int(width)):
        if r in b["pad_rows"]:
            out.append(int(b["pad_value"]))
        elif r == b.get("zero_slot_row"):
            out.append(0)
        else:
            out.append(n - 2 - 2 * r - (int(ctx) % 2))
    return out


def make_kv(name, ctx, width, device, seed=0):
    """A state buffer of random contents (gaps between slots included) and the slot of each row."""
    torch = _torch()
    s, p = _cfg(name)
    st = state_strides(name)
    n = n_slots(name, width)
    g = torch.Generator(device="cpu").manual_seed(5003 + 17 * int(ctx) + seed)
    buf = (torch.randn(n * st["slot"], generator=g) * s["bench"]["state_scale"]).to(_dt(p["state_fmt"])).to(device)
    view = buf.as_strided((n, s["n_v_heads"], s["v_dim"], s["k_dim"]),
                          (st["slot"], st["head"], st["row"], st["col"]))
    sl = slots(name, ctx, width)
    return State(buf, view, torch.tensor(sl, dtype=torch.int32, device=device), sl)


def make_inputs(name, ctx, width, device, seed=0):
    """q / k / v / gate / b / z of one decode step (post-conv activations and projections, bf16)."""
    torch = _torch()
    s, p = _cfg(name)
    hk, hv, dk, dv = s["n_k_heads"], s["n_v_heads"], s["k_dim"], s["v_dim"]
    g = torch.Generator(device="cpu").manual_seed(4409 + seed)
    a_cols = dk if p["gate_granularity"] == "channel" else 1
    vs = s["bench"].get("v_scale", 1.0)
    raw = {"q": torch.randn((width, hk, dk), generator=g), "k": torch.randn((width, hk, dk), generator=g),
           "v": torch.randn((width, hv, dv), generator=g) * vs, "a": torch.randn((width, hv, a_cols), generator=g),
           "b": torch.randn((width, hv, 1), generator=g), "z": torch.randn((width, hv, dv), generator=g)}
    out = {}
    for role, t in raw.items():
        pname, rank = s["ports"][role]
        t = t.to(torch.bfloat16)
        out[pname] = (t if rank == 3 else t.reshape(width, -1)).contiguous().to(device)
    return out


def state_reset(name, kv):
    """Put the whole state buffer back to its pristine contents (before every stage call)."""
    kv.buf.copy_(kv.pristine)


def state_readback(name, kv):
    """The whole state buffer (gaps included), float32 -- always a fresh tensor (an fp32 state's
    ``.to(float32)`` would alias the buffer, and the harness requires fresh outputs per call)."""
    return kv.buf.to(_torch().float32, copy=True)


def _get(name, inputs):
    """The step's inputs by role, [rows, heads, d] views."""
    s, p = _cfg(name)
    w = int(inputs[s["ports"]["v"][0]].shape[0])
    hk, hv, dk, dv = s["n_k_heads"], s["n_v_heads"], s["k_dim"], s["v_dim"]
    a_cols = dk if p["gate_granularity"] == "channel" else 1
    dims = {"q": (hk, dk), "k": (hk, dk), "v": (hv, dv), "a": (hv, a_cols), "b": (hv, 1), "z": (hv, dv)}
    return {r: inputs[s["ports"][r][0]].reshape(w, *dims[r]) for r in dims}


# ---------------------------------------------------------------------------
# the float64 reference
# ---------------------------------------------------------------------------

def ref64(name, layer, inputs, kv):
    """The float64 reference: the delta rule written out per row and head on the exact math, the
    expected state buffer (pristine, with each valid row's slot replaced by its updated state,
    unrounded) and the gated-norm output (padding rows 0)."""
    torch = _torch()
    s, p = _cfg(name)
    st = state_strides(name)
    x = {r: t.detach().to(torch.float64) for r, t in _get(name, inputs).items()}
    mix, norm = _mixer(name, layer)
    f = lambda t: t.detach().to(torch.float64)  # noqa: E731
    A = torch.exp(f(mix.A_log))
    dtb, wn = f(mix.dt_bias), f(norm.weight)
    hk, hv, dk, dv = s["n_k_heads"], s["n_v_heads"], s["k_dim"], s["v_dim"]
    grp = hv // hk
    buf = kv.pristine.detach().to(torch.float64).clone()
    view = buf.as_strided((n_slots(name, len(kv.slots)), hv, dv, dk), (st["slot"], st["head"], st["row"], st["col"]))
    w = len(kv.slots)
    out = torch.zeros((w, hv, dv), dtype=torch.float64, device=buf.device)
    for r, slot in enumerate(kv.slots):
        if slot <= int(p["pad_index_max"]):
            continue
        for h in range(hv):
            kh = h // grp
            qv, kvec = x["q"][r, kh], x["k"][r, kh]
            if p["qk_norm"] == "l2":
                qv = qv / torch.sqrt((qv * qv).sum() + p["l2norm_eps"])
                kvec = kvec / torch.sqrt((kvec * kvec).sum() + p["l2norm_eps"])
            qv = qv * p["scale"]
            if p["gate_granularity"] == "channel":
                pre = x["a"][r, h] + dtb[h * dk:(h + 1) * dk]
            else:
                pre = x["a"][r, h, 0] + dtb[h]
            if p["gate_fn"] == "softplus":
                sp = torch.where(pre > p["softplus_threshold"], pre, torch.log1p(torch.exp(pre)))
                gate = -A[h] * sp
            else:
                gate = p["gate_lower_bound"] * torch.sigmoid(A[h] * pre)
            bet = torch.sigmoid(x["b"][r, h, 0]) if p["beta_fn"] == "sigmoid" else x["b"][r, h, 0]
            S = view[slot, h].clone()                                 # [dv, dk]
            S = S * torch.exp(gate)                                   # scalar or per column
            u = bet * (x["v"][r, h] - S @ kvec)
            S = S + torch.outer(u, kvec)
            view[slot, h] = S
            out[r, h] = S @ qv
    ms = (out * out).mean(-1, keepdim=True)
    y = out / torch.sqrt(ms + p["norm_eps"]) * wn
    zz = x["z"]
    y = y * (zz * torch.sigmoid(zz) if p["norm_act"] == "silu" else torch.sigmoid(zz))
    for r, slot in enumerate(kv.slots):
        if slot <= int(p["pad_index_max"]):
            y[r] = 0.0
    if s["ports"]["out"][1] == 2:
        y = y.reshape(w, hv * dv)
    return (y, buf)


# ---------------------------------------------------------------------------
# the native: the backend algorithm in torch fp32
# ---------------------------------------------------------------------------

def _round_to(t, fmt):
    torch = _torch()
    return t.to(torch.bfloat16).to(t.dtype) if fmt == "bf16" else t


def native(name, override=None):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the FLA / aiter decode kernel's algorithm in
    torch fp32 (l2 norm as ``x * rsqrt(sum + eps)``, ``log(1 + exp(x))`` softplus, the decay applied to
    the loaded state, the state rounded on its store, the output rounded to o_fmt before the gated
    norm). ``override`` replaces op_params keys (the L1 counter-proofs: a backend that does otherwise)."""
    def fn(layer, **inputs):
        torch = _torch()
        s, p = _cfg(name)
        p.update(override or {})
        kv = inputs["kv"]
        x = {r: t.to(torch.float32) for r, t in _get(name, inputs).items()}
        mix, norm = _mixer(name, layer)
        hk, hv, dk, dv = s["n_k_heads"], s["n_v_heads"], s["k_dim"], s["v_dim"]
        grp = hv // hk
        A = torch.exp(mix.A_log.to(torch.float32))
        dtb = mix.dt_bias.to(torch.float32)
        wn = norm.weight.to(torch.float32)
        w = len(kv.slots)
        st = kv.ssm_state
        o = torch.zeros((w, hv, dv), dtype=torch.float32, device=st.device)
        for r, slot in enumerate(kv.slots):
            if slot <= int(p["pad_index_max"]):
                continue
            qv, kvec = x["q"][r], x["k"][r]                              # [Hk, dk]
            if p["qk_norm"] == "l2":
                qv = qv * torch.rsqrt((qv * qv).sum(-1, keepdim=True) + p["l2norm_eps"])
                kvec = kvec * torch.rsqrt((kvec * kvec).sum(-1, keepdim=True) + p["l2norm_eps"])
            qv = qv * p["scale"]
            if p.get("head_map", "block") == "block":
                qv, kvec = qv.repeat_interleave(grp, 0), kvec.repeat_interleave(grp, 0)   # [Hv, dk]
            else:
                qv, kvec = qv.repeat(grp, 1), kvec.repeat(grp, 1)
            if p["gate_granularity"] == "channel" and s["op_params"]["gate_granularity"] == "channel":
                pre = x["a"][r] + dtb.view(hv, dk)                          # [Hv, dk]
            elif s["op_params"]["gate_granularity"] == "channel":            # counter-proof: per head
                pre = x["a"][r][:, :1] + dtb.view(hv, dk)[:, :1]
            else:
                pre = x["a"][r] + dtb.view(hv, 1)                           # [Hv, 1]
            if p["gate_fn"] == "softplus":
                sp = torch.where(pre <= p["softplus_threshold"], torch.log(1.0 + torch.exp(pre)), pre)
                gate = -A.view(hv, 1) * sp
            else:
                gate = p["gate_lower_bound"] * torch.sigmoid(A.view(hv, 1) * pre)
            bet = torch.sigmoid(x["b"][r, :, 0]) if p["beta_fn"] == "sigmoid" else x["b"][r, :, 0]
            S = st[slot].to(torch.float32) * torch.exp(gate).view(hv, 1, -1)       # [Hv, dv, dk]
            u = bet.view(hv, 1) * (x["v"][r] - torch.einsum("hij,hj->hi", S, kvec))
            S = S + u.unsqueeze(-1) * kvec.unsqueeze(1)
            o[r] = torch.einsum("hij,hj->hi", S, qv)
            st[slot] = S.to(_dt(p["state_fmt"]))
        o = _round_to(o, p["o_fmt"])
        y = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + p["norm_eps"]) * wn
        zz = x["z"]
        y = y * (zz * torch.sigmoid(zz) if p["norm_act"] == "silu" else torch.sigmoid(zz))
        if s["ports"]["out"][1] == 2:
            y = y.reshape(w, hv * dv)
        return (y.to(torch.bfloat16),)
    return fn


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call: decay, two row dots and the update over every state element."""
    s, _ = _cfg(name)
    return 7.0 * width * s["n_v_heads"] * s["k_dim"] * s["v_dim"]
