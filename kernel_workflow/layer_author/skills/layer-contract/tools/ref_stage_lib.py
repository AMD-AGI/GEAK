#!/usr/bin/env python3
"""Float64 stage references and derived error bounds for monokernel stage contracts.

``layer_architect`` writes each layer kind's ``ref_stages.py`` from these building blocks.
Rules for a reference:
  * plain torch math in float64 on CPU (or a float64 CUDA tensor when the shapes are large);
    never call the framework's kernels, a fused op, or anything the candidate might share;
  * the reference consumes the candidate's ACTUAL inputs (already rounded to their storage
    format), so input quantization is not part of the bound — only what the stage itself does;
  * dequantization follows the framework's LOADED format (the layer task's meta.json loaded_formats), e.g. fp8 e4m3fnuz
    with per-block scales on gfx942, not the checkpoint's.

Bounds use the same comparison as ``harness_lib.correct``:
    |out - ref| <= tol * RMS(ref) + tol * |ref|
so a derived ``tol`` can go straight into ``meta.numerics`` / a stage's ``meta.tol``. Every
bound carries the derivation that produced it (``Bound.why``); roles copy it next to the number.

torch is imported lazily so the bound arithmetic works without it.
"""

from __future__ import annotations

import contextlib
import math
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Sequence


def _torch():
    import torch
    return torch


# Where the heavy float64 work (dequantization, routed experts, decode attention) runs. Results
# are always handed back on the CPU, so ref_stages.py code is the same either way. The stage
# unittest sets it to the rank's GPU; MK_REF_DEVICE=cpu keeps everything on the CPU.
_WORK_DEVICE = None
_KEEP_ON_WORK = 0    # > 0 inside moe(): its expert callables' dequant results stay on the work device


def set_work_device(device) -> None:
    import os
    global _WORK_DEVICE
    dev = None if device is None else _torch().device(device)
    _WORK_DEVICE = None if dev is None or dev.type == "cpu" or os.environ.get("MK_REF_DEVICE") == "cpu" else dev


def _work(t):
    """``t`` as float64 on the work device (only when it is a CPU tensor and a work device is set)."""
    t = f64(t)
    return t.to(_WORK_DEVICE) if _WORK_DEVICE is not None and t.device.type == "cpu" else t


def _back(t, like):
    """``t`` on the device the caller's input ``like`` was on."""
    return t.to(like.device) if t.device != like.device and not _KEEP_ON_WORK else t


# ---------------------------------------------------------------------------
# Unit roundoff and bounds
# ---------------------------------------------------------------------------

# u = 2^-(mantissa bits + 1): the relative error of one round-to-nearest.
UNIT_ROUNDOFF = {
    "fp64": 2.0 ** -53, "fp32": 2.0 ** -24, "tf32": 2.0 ** -11,
    "bf16": 2.0 ** -8, "fp16": 2.0 ** -11,
    "fp8_e4m3": 2.0 ** -4, "fp8_e4m3fnuz": 2.0 ** -4,
    "fp8_e5m2": 2.0 ** -3, "fp8_e5m2fnuz": 2.0 ** -3,
}
# F-29 (dev_t0fix), OPT-IN (optin_seal M4): MXFP4 elements are e2m1 (one mantissa bit); the shared e8m0 block scale is
# a power of two, so the element grid relative to |x| is e2m1's own (see :func:`mxfp4_flip_bound`). Only with
# MK_REF_FP4_E2M1=1 (finish refuses it unless the workflow approved fp4_e2m1_roundoff); unset: unit_roundoff
# ("fp4_e2m1") raises the KeyError of 846c49f7 (UNIT_ROUNDOFF and its message unchanged).
OPT_IN_ROUNDOFF = {"fp4_e2m1": 2.0 ** -2}
FP4_E2M1_ENV = "MK_REF_FP4_E2M1"


def unit_roundoff(fmt: str) -> float:
    if fmt in OPT_IN_ROUNDOFF and fmt not in UNIT_ROUNDOFF:
        import os
        if os.environ.get(FP4_E2M1_ENV, "") == "1":
            return OPT_IN_ROUNDOFF[fmt]
    try:
        return UNIT_ROUNDOFF[fmt]
    except KeyError:
        raise KeyError(f"unknown format {fmt!r}; known: {sorted(UNIT_ROUNDOFF)}") from None


@dataclass
class Bound:
    """A relative error bound with its derivation."""
    value: float
    why: List[str] = field(default_factory=list)

    def __add__(self, other: "Bound") -> "Bound":
        return Bound(self.value + other.value, self.why + other.why)

    def scaled(self, k: float, reason: str) -> "Bound":
        return Bound(self.value * k, self.why + [f"x{k:g}: {reason}"])

    def as_tol(self, safety: float = 2.0, floor: float = 0.0) -> dict:
        """``{"tol": ..., "derivation": [...]}`` for meta.numerics."""
        tol = max(self.value * safety, floor)
        why = self.why + [f"x{safety:g} safety -> tol {tol:.3g}"]
        if floor and tol == floor:
            why.append(f"floored at {floor:g}")
        return {"tol": tol, "derivation": why}


def exact(reason: str) -> dict:
    """Outputs produced by the same rounding path as the framework (e.g. a KV-cache write):
    the contract is bit equality, recorded as ``max_abs: 0``."""
    return {"tol": 0.0, "max_abs": 0.0, "derivation": [f"exact: {reason}"]}


def rounding(fmt: str, what: str = "output") -> Bound:
    u = unit_roundoff(fmt)
    return Bound(u, [f"{what} rounded to {fmt}: u={u:.3g}"])


def dot(k: int, acc: str = "fp32", *, worst_case: bool = False, what: str = "dot") -> Bound:
    """Accumulating ``k`` products in ``acc``.

    The worst case is gamma_k = k*u/(1-k*u); for random-signed data the error grows like
    sqrt(k)*u (Higham, ch. 3), which is what a test on real activations sees. Reductions
    split across workgroups or ranks change only the summation order, which both forms cover.
    """
    u = unit_roundoff(acc)
    if worst_case:
        g = k * u / (1 - k * u)
        return Bound(g, [f"{what}: K={k} in {acc}, worst case gamma_K={g:.3g}"])
    v = math.sqrt(k) * u
    return Bound(v, [f"{what}: K={k} in {acc}, sqrt(K)*u={v:.3g}"])


def gemm_bound(k: int, in_fmt: str, out_fmt: str, acc: str = "fp32", *, dequant_fmt: Optional[str] = None) -> Bound:
    """Bound of one GEMM stage against a float64 reference fed the same stored inputs."""
    b = dot(k, acc, what="gemm accumulate") + rounding(out_fmt, "gemm output")
    if dequant_fmt:
        # In-kernel dequant multiplies by a scale held in fp32; the product is rounded once.
        b = b + Bound(unit_roundoff("fp32"), [f"{dequant_fmt} dequant scale multiply in fp32"])
    return b


def allreduce_bound(tp: int, partial_fmt: Optional[str] = "bf16", out_fmt: Optional[str] = "bf16",
                    acc: str = "fp32", *, worst_case: bool = False, out_round: str = "rne") -> Bound:
    """A TP all-reduce of ``tp`` per-rank partials against the exact sum of unrounded partials.

    Each rank stores its partial in ``partial_fmt`` before the reduce (a row-parallel GEMM writes its
    output dtype). Independent partials are each about |sum| / sqrt(tp), so their ``tp`` roundings
    add in quadrature to about one u of the result, whatever tp is; partials that cancel can reach
    tp*u (``worst_case``). Then the ``tp``-term sum in ``acc`` and one rounding to ``out_fmt``:
    half an ulp, or a whole one with ``out_round="trunc"`` (aiter's custom all-reduce on gfx942,
    the backend table's ``ar_round``; it is biased toward zero). A reference that rounds the
    partials itself (``allreduce(parts, partial_fmt=...)``) needs only the last two terms. Leaving
    the partial term out is a known trap: a correct TP stage then fails."""
    if out_round not in ("rne", "trunc"):
        raise ValueError(f"out_round {out_round!r}: 'rne' or 'trunc'")
    b = Bound(0.0, [])
    if partial_fmt:
        u = unit_roundoff(partial_fmt)
        v = tp * u if worst_case else u
        b = b + Bound(v, [f"{tp} partials stored as {partial_fmt} before the reduce: "
                          f"{'tp*u' if worst_case else 'u (independent partials)'}={v:.3g}"])
    b = b + dot(tp, acc, worst_case=worst_case, what="all-reduce sum")
    if out_fmt and out_round == "trunc":
        u = 2 * unit_roundoff(out_fmt)
        b = b + Bound(u, [f"all-reduce output truncated to {out_fmt}: one ulp 2u={u:.3g}"])
    elif out_fmt:
        b = b + rounding(out_fmt, "all-reduce output")
    return b


def rmsnorm_bound(hidden: int, out_fmt: str, acc: str = "fp32", *, out_round: str = "rne") -> Bound:
    """``out_round="trunc"``: the output is truncated (aiter's fused all-reduce + rmsnorm on gfx942),
    a whole ulp."""
    if out_round not in ("rne", "trunc"):
        raise ValueError(f"out_round {out_round!r}: 'rne' or 'trunc'")
    out = (Bound(2 * unit_roundoff(out_fmt), [f"rmsnorm output truncated to {out_fmt}: one ulp"])
           if out_round == "trunc" else rounding(out_fmt, "rmsnorm output"))
    return (dot(hidden, acc, what="sum of squares")
            + Bound(2 * unit_roundoff(acc), [f"rsqrt + scale multiply in {acc}"])
            + out)


def requant_flip_bound(upstream, fmt: str = "fp8_e4m3fnuz", *, what: str = "activation quant") -> Bound:
    """A re-rounding INSIDE a stage (a dynamic fp8 activation quant before the next GEMM, or the
    softmax numerator P rounded to bf16 before the PV dot) fed a value the native computes with a
    relative error ``upstream`` (a :class:`Bound` or float, RMS over the elements) against the
    reference's identical computation.

    Count in ``upstream`` only what the reference does NOT repeat: accumulation order / precision
    (:func:`dot`), approximate functions (rsqrt, exp, a hardware reciprocal: a few u_fp32), and the
    output of an earlier :func:`requant_flip_bound`. A rounding the reference performs at the same
    place in the same format (bf16 stores, the quant's own fp32 scale steps) is NOT a term: both
    sides land on the same grid point unless the value moved, which is what ``upstream`` measures.

    Derivation (u = :func:`unit_roundoff`): in a binary format the grid step at x, relative to |x|,
    lies in (u, 2u] across a binade (2u|x| at the bottom of the binade, just over u|x| at the top).
    A value moved by delta|x| crosses a grid boundary with probability delta / (step/|x|) < delta/u,
    so p = min(1, delta/u) is an upper bound (finest spacing); a crossing changes the rounded element
    by one step, at most 2u|x| (coarsest spacing). Both factors are taken at their worst case, so the
    result is an upper bound, not an estimate (Monte Carlo: ~1.45x the measured RMS). Subnormal
    elements have a larger relative step, but their absolute step is the format's smallest one,
    negligible against the sum below. Elements that do not cross are identical after the rounding,
    so the upstream error is REPLACED, not added: the next sum over K such elements (GEMM / PV)
    carries sqrt(p K) independent steps against a magnitude ~sqrt(K): relative RMS error at most
    sqrt(p) * 2u. Add the downstream stage's own terms (:func:`dot`, ...) to the result. The value is an RMS over runs (like :func:`dot`); crossings are rare events, so most
    steps see much less and an occasional step sees about this.

    The input of the FIRST quant of a stage is the captured stage input, identical on both sides:
    no term (the reference repeats the quant's fp32 steps; :func:`act_quant_fp8` ``scale_op``)."""
    d = upstream.value if isinstance(upstream, Bound) else float(upstream)
    u = unit_roundoff(fmt)
    p = min(1.0, max(d, 0.0) / u)
    v = math.sqrt(p) * 2 * u
    why = list(upstream.why) if isinstance(upstream, Bound) else []
    why.append(f"{what} rounds to {fmt} a value off by delta={d:.3g} (not repeated by the reference): "
               f"p<=min(1, delta/u)={p:.3g} of the elements move one step <=2u={2 * u:.3g}; the next sum: "
               f"sqrt(p)*2u={v:.3g} (replaces delta)")
    return Bound(v, why)


def mxfp4_flip_bound(upstream, *, what: str = "MXFP4 activation QDQ") -> Bound:
    """:func:`requant_flip_bound` for an MXFP4 (OCP MX, e2m1 elements, an e8m0 scale per 32-element block)
    quantize-dequantize INSIDE a stage, fed a value the native computes off by ``upstream``: u = 2^-2
    (:data:`OPT_IN_ROUNDOFF` ``fp4_e2m1``; opt-in, MK_REF_FP4_E2M1=1, else unit_roundoff's KeyError), p =
    min(1, delta/u), result sqrt(p) * 2u (at most 0.5). The block
    scale is a power of two (it moves the grid by whole binades, not its relative spacing) and both sides compute
    it from the same block max unless that max itself moved -- a rarer event than an element crossing, covered
    by p's worst case. ``upstream`` is an RMS over the elements (a :class:`Bound` from :func:`dot` / :func:`compose`
    or an earlier flip), NOT a :func:`max_over` value: a max fed in as delta overstates p (dev_t0fix T25: a
    delta of 0.584 that holds a max_over term gives p = 1, term 0.5; the RMS before max_over, about 0.13, gives
    p ~ 0.53, term ~ 0.36)."""
    return requant_flip_bound(upstream, "fp4_e2m1", what=what)


def max_over(b: Bound, n: int) -> Bound:
    """``b`` (an RMS estimate) turned into the expected MAXIMUM over ``n`` compared elements of an
    error that is a sum of many independent terms (~Gaussian): x sqrt(2 ln n). check-refs compares
    with a max over elements; :func:`requant_flip_bound` terms are sparse, so their max sits several
    RMS out (Monte Carlo, fp8 act quant + K=1024 GEMM, 16k outputs: 3.2-5.3 x RMS) where the x2 of
    ``Bound.as_tol`` does not reach."""
    f = math.sqrt(2.0 * math.log(max(int(n), 2)))
    return b.scaled(f, f"max over {int(n)} compared elements of a ~Gaussian error: sqrt(2 ln n)")


def compose(*bounds: Bound) -> Bound:
    """First-order composition of sequential stages: relative errors add."""
    out = Bound(0.0, [])
    for b in bounds:
        out = out + b
    return out


# ---------------------------------------------------------------------------
# Comparison (same formula as harness_lib.correct)
# ---------------------------------------------------------------------------

def max_rel_err(out, ref) -> float:
    """``max |out-ref| / (|ref| + RMS(ref))``: the smallest ``tol`` this output passes at."""
    o, r = out.double(), ref.double()
    rms = r.pow(2).mean().sqrt().clamp_min(1e-30)
    return float(((o - r).abs() / (r.abs() + rms)).max())


def within(out, ref, numerics: dict) -> bool:
    torch = _torch()
    if numerics.get("max_abs") == 0.0:
        return bool(torch.equal(out, ref))
    tol = float(numerics["tol"])
    o, r = out.double(), ref.double()
    atol = tol * r.pow(2).mean().sqrt()
    return bool(((o - r).abs() <= atol + tol * r.abs()).all())


# ---------------------------------------------------------------------------
# Float64 building blocks
# ---------------------------------------------------------------------------

def f64(t):
    return t.detach().to(dtype=_torch().float64)


def rmsnorm(x, weight, eps: float, *, unit_offset: bool = False, norm_fmt: Optional[str] = None):
    """``x * rsqrt(mean(x^2) + eps) * (weight [+ 1])`` (unit_offset: Gemma-style ``1 + w``).

    ``norm_fmt``: round ``x * rsqrt(...)`` to this format before the weight multiply, as a backend
    that casts the normalised value to the weight dtype first does (vLLM's torch-native RMSNorm with
    a bf16 weight); ``None`` / ``""`` = one rounding at the output (vLLM's C kernel)."""
    x = f64(x)
    w = f64(weight) + (1.0 if unit_offset else 0.0)
    return _round_fmt(x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt(), norm_fmt or None) * w


def add_rmsnorm(x, residual, weight, eps: float, *, sum_fmt: Optional[str] = None, **kw):
    """Fused add + RMSNorm as frameworks do it: returns (normed, new_residual = x + residual).

    ``sum_fmt``: round ``x + residual`` to this format before the variance (vLLM's C kernel adds in
    bf16); the returned new residual is then the rounded sum. ``None`` / ``""`` = the variance sees the
    exact sum (vLLM's torch-native path, which rounds only the residual it returns)."""
    h = _round_fmt(f64(x) + f64(residual), sum_fmt or None)
    return rmsnorm(h, weight, eps, **kw), h


def dequant_block(wq, scale, block: Sequence[int] = (128, 128)):
    """Block-scaled weight -> float64. ``scale`` has shape ceil(N/bn) x ceil(K/bk)."""
    w = _work(wq)
    bn, bk = int(block[0]), int(block[1])
    s = _work(scale)
    s = s.repeat_interleave(bn, 0)[: w.shape[0]].repeat_interleave(bk, 1)[:, : w.shape[1]]
    return _back(w * s, wq)


def dequant_per_channel(wq, scale):
    s = f64(scale)
    return f64(wq) * (s.reshape(-1, 1) if s.dim() == 1 else s)


FP8_MAX = {"fp8_e4m3fnuz": 240.0, "fp8_e4m3": 448.0}


def _fp8_dtype(fmt: str):
    torch = _torch()
    return {"fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3": torch.float8_e4m3fn}[fmt]


def _round_fmt(t, fmt: Optional[str]):
    """``t`` rounded through ``fmt`` (``bf16`` or an :data:`FP8_MAX` key), unscaled; ``None`` leaves
    it alone."""
    if fmt is None:
        return t
    torch = _torch()
    to = torch.bfloat16 if fmt == "bf16" else _fp8_dtype(fmt)
    return t.to(torch.float32).to(to).to(torch.float64)


SCALE_OPS = ("div", "mul_recip")


def act_quant_fp8(x, group: int = 128, fmt: str = "fp8_e4m3fnuz", *, scale_op: Optional[str] = None,
                  q_op: str = "div", eps: Optional[float] = None, ue8m0: bool = False,
                  fp8_max: Optional[float] = None):
    """Dynamic per-token-group fp8 activation quant (``activation_scheme: dynamic``), returned
    dequantized in float64: scale = group amax / fp8 max, value = fp8(x / scale) * scale. The
    native op quantizes its bf16 input this way before every fp8 block-scaled GEMM; a reference
    without it measured twice the error of one with it.

    ``scale_op=None``: scale and quotient in float64, an idealised backend. ``scale_op="div"`` /
    ``"mul_recip"``: the backend's fp32 steps, which a reference has to repeat exactly -- the
    activation is discrete, so x / scale often lands on an fp8 rounding tie and a one-ulp change of
    the scale or the quotient moves elements to the other side (an fp64 scale cost 1.5-2.8x the
    stage tolerance). Then scale = fp32(amax) / fp32(max) or amax * fp32(1 / max); ``ue8m0`` rounds
    the fp32 scale up to a power of two; the quotient is x / scale (``q_op="div"``) or
    x * fp32(1 / scale) (``"mul_recip"``), clamped to the fp8 range. ``x`` must be the stored
    activation (bf16 / fp32), which fp32 holds exactly. ``eps``: the amax floor (default 1e-12).
    ``fp8_max``: the value a group's amax maps to and the quotient is clamped to (the linear template's
    ``act_max``: 224 = vLLM's C / Triton quant on FNUZ); None = the format's finite max (:data:`FP8_MAX`)."""
    torch = _torch()
    floor = 1e-12 if eps is None else float(eps)
    if scale_op is None:
        if q_op != "div" or ue8m0:
            raise ValueError("q_op / ue8m0 are fp32 steps: pass scale_op too")
        x = f64(x)
        xg = x.reshape(-1, group)
        scale = xg.abs().amax(-1, keepdim=True).clamp_min(floor) / (FP8_MAX[fmt] if fp8_max is None
                                                                     else float(fp8_max))
        return ((xg / scale).to(_fp8_dtype(fmt)).to(torch.float64) * scale).reshape(x.shape)
    if scale_op not in SCALE_OPS or q_op not in SCALE_OPS:
        raise ValueError(f"scale_op {scale_op!r} / q_op {q_op!r} must be one of {SCALE_OPS}")
    mx = FP8_MAX[fmt] if fp8_max is None else float(fp8_max)
    xg = x.detach().to(torch.float32).reshape(-1, group)
    amax = xg.abs().amax(-1, keepdim=True).clamp_min(floor)
    # Tensor operands throughout: a Python-scalar division on CUDA is a multiply by the reciprocal.
    if scale_op == "div":
        scale = amax / torch.full_like(amax, mx)
    else:
        scale = amax * torch.full_like(amax, 1.0 / mx)
    if ue8m0:
        scale = torch.exp2(torch.ceil(torch.log2(scale.to(torch.float64)))).to(torch.float32)
    q = xg * (torch.ones_like(scale) / scale) if q_op == "mul_recip" else xg / scale
    q = q.clamp(-mx, mx).to(_fp8_dtype(fmt)).to(torch.float64)
    return (q * scale.to(torch.float64)).reshape(x.shape)


def _add_bias(y, bias, bias_fmt: Optional[str]):
    """``y + bias``; ``bias_fmt="bf16"``: the GEMM result is rounded to bf16 before the bias is added
    (vLLM's fp8 block-scaled linear); ``""`` / ``None``: added to the unrounded sum."""
    if bias is None:
        return y
    return _round_fmt(y, bias_fmt or None) + f64(bias).to(y.device)


def fp8_block_linear(x, wq, wscale, block: Sequence[int] = (128, 128), *, dynamic_act: bool = True,
                     fmt: str = "fp8_e4m3fnuz", act_group: Optional[int] = None, bias=None,
                     bias_fmt: Optional[str] = None, **act):
    """fp8 block-scaled linear (``weight`` [out, in] + ``weight_scale_inv``), with the dynamic fp8
    activation quant of :func:`act_quant_fp8` (groups of ``act_group``, default the block's K;
    ``**act``: its ``scale_op`` / ``q_op`` / ``eps`` / ``ue8m0``) unless ``dynamic_act=False``.
    ``bias`` / ``bias_fmt``: see :func:`linear`."""
    if act and not dynamic_act:
        raise ValueError(f"activation quant options {sorted(act)} given with dynamic_act=False")
    xa = act_quant_fp8(x, int(act_group or block[1]), fmt, **act) if dynamic_act else f64(x)
    return _add_bias(xa @ dequant_block(wq, wscale, block).t(), bias, bias_fmt)


FP4_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequant_mxfp4(data, scale, expert: Optional[int] = None):
    """mxfp4 weight in triton_kernels' strided layout -> float64 ``W [N, K]`` (nn.Linear layout).

    ``data`` [E, K/2, N] uint8: two e2m1 values per byte along K, low nibble first (the
    ``*.storage.data`` of a triton_kernels Tensor with StridedLayout(-2), i.e. the transposed
    view vLLM's ``_swizzle_mxfp4`` makes); ``scale`` [E, K/32, N] uint8 e8m0 (2^(s-127)), one per
    32 K values, unswizzled (gfx942, or gfx950 at TP>2; the gfx950 CDNA4 scale swizzle is not
    handled). Pass ``expert`` to dequantize one expert ([K/2, N] / [K/32, N] slices also work).
    """
    torch = _torch()
    d, s = (data, scale) if expert is None else (data[expert], scale[expert])
    dev = _WORK_DEVICE if _WORK_DEVICE is not None and d.device.type == "cpu" else d.device
    b = d.to(dev).to(torch.int64)
    table = torch.tensor(FP4_E2M1, dtype=torch.float64, device=b.device)
    vals = torch.stack([table[b & 0xF], table[b >> 4]], -2)                  # [..., K/2, 2, N]
    vals = vals.reshape(*b.shape[:-2], 2 * b.shape[-2], b.shape[-1])         # [..., K, N]
    sc = torch.exp2(s.to(b.device).to(torch.float64) - 127.0).repeat_interleave(32, -2)[..., : vals.shape[-2], :]
    return _back((vals * sc).transpose(-2, -1), d)


def deinterleave_gate_up(w):
    """Rows ``g0, u0, g1, u1, ...`` (vLLM interleaves w13 for AITER's a16w4 kernel) -> ``[gate | up]``."""
    torch = _torch()
    return torch.cat([w[..., 0::2, :], w[..., 1::2, :]], -2)


def gather_paged_kv(pages, seq_len: int, *, block_size: int, k_dim: int, v_dim: int, first_block: int = 0,
                    k_scale: float = 1.0, v_scale: float = 1.0, fmt: Optional[str] = "fp8_e4m3fnuz"):
    """Keys and values of one sequence from its KV pages, in position order, float64.

    ``pages`` [n_blocks, Hk, block_size, k_dim + v_dim] are the sequence's blocks in block-table
    order starting at block ``first_block`` (a sliding-window capture keeps only the window's
    blocks), K then V in the last axis (vLLM's DiffKV layout), stored as ``fmt`` (``None``: already
    a float dtype). Returns ``K [L, Hk, k_dim]``, ``V [L, Hk, v_dim]`` for positions
    ``first_block * block_size .. seq_len - 1``.
    """
    torch = _torch()
    p = pages.view(_fp8_dtype(fmt)) if fmt else pages
    if _WORK_DEVICE is not None and p.device.type == "cpu":
        p = p.to(_WORK_DEVICE)
    p = p.to(torch.float64)
    p0 = int(first_block) * int(block_size)
    pos = torch.arange(p0, int(seq_len), device=p.device)
    rows = p[(pos - p0) // block_size, :, pos % block_size]                 # [L, Hk, k_dim + v_dim]
    return (_back(rows[..., :k_dim] * k_scale, pages),
            _back(rows[..., k_dim:k_dim + v_dim] * v_scale, pages))


def gather_strided_kv(pages, end: int, *, block_size: int, kv_heads: int, k_dim: int, v_dim: int, strides: dict,
                      first_block: int = 0, fmt: Optional[str] = None):
    """Keys and values of one sequence, positions ``first_block * block_size .. end - 1``, read from its KV
    pages through the attention backend's element strides (the backend table's ``kv_strides``), in cache
    units (fp8 decoded, no scale applied), float64: ``K [L, Hk, k_dim]``, ``V [L, Hk, v_dim]``.

    ``pages`` [n_blocks, ...]: the sequence's blocks in block-table order from ``first_block``; each block
    flattened holds K dim d of position p (within the block) of kv head h at
    ``h * head + (d // x) * x_stride + p * pos + d % x`` (``x`` absent: ``p * pos + d``) and V dim d at
    ``v_offset + h * head + p * v_pos + d * v_dim`` (``v_pos`` / ``v_dim`` absent: ``pos`` / 1). That covers
    a [blocks, heads, block, qk + v] row layout (V after K in the row: ``v_offset`` = qk) and an x-packed K
    half [heads, d / x, block, x] with a dim-major V half [heads, d, block] (``v_offset`` = half a page).
    ``fmt``: an fp8 format the uint8 pages are viewed as; None: the pages' own float dtype."""
    torch = _torch()
    nb = pages.shape[0]
    flat = pages.reshape(nb, -1)
    head, pos_s = int(strides["head"]), int(strides["pos"])
    x = int(strides.get("x") or 0)
    pb = torch.arange(int(block_size))
    h = torch.arange(int(kv_heads))
    dk, dv = torch.arange(int(k_dim)), torch.arange(int(v_dim))
    kd = (dk // x) * int(strides["x_stride"]) + dk % x if x else dk
    koff = (h * head)[None, :, None] + kd[None, None, :] + (pb * pos_s)[:, None, None]
    v_pos, v_dim_s = int(strides.get("v_pos") or pos_s), int(strides.get("v_dim") or 1)
    voff = (int(strides["v_offset"]) + (h * head)[None, :, None] + (dv * v_dim_s)[None, None, :]
            + (pb * v_pos)[:, None, None])
    if int(max(koff.max(), voff.max())) >= flat.shape[1]:
        raise ValueError(f"kv strides {strides} address past the {flat.shape[1]}-element page")
    p0 = int(first_block) * int(block_size)
    n = int(end) - p0
    if n < 0 or n > nb * int(block_size):
        raise ValueError(f"positions {p0}..{end} are not in the {nb} captured blocks")
    K = flat[:, koff.reshape(-1)].reshape(nb * int(block_size), int(kv_heads), int(k_dim))[:n]
    V = flat[:, voff.reshape(-1)].reshape(nb * int(block_size), int(kv_heads), int(v_dim))[:n]
    if fmt in FP8_MAX:   # gathered as raw bytes, decoded after
        K, V = K.contiguous().view(_fp8_dtype(fmt)), V.contiguous().view(_fp8_dtype(fmt))
    return K.to(torch.float64), V.to(torch.float64)


def linear(x, w, bias=None, *, bias_fmt: Optional[str] = None):
    """``x @ w.T (+ bias)`` with w as [out, in] (torch.nn.Linear layout). ``bias_fmt``: round the
    product to this format before adding the bias, as a backend that adds it to the stored GEMM
    output does; ``None`` / ``""``: added to the unrounded sum."""
    return _add_bias(f64(x) @ f64(w).t(), bias, bias_fmt)


def silu_and_mul(x):
    torch = _torch()
    x = f64(x)
    d = x.shape[-1] // 2
    return torch.nn.functional.silu(x[..., :d]) * x[..., d:]


def gelu_tanh_and_mul(x):
    torch = _torch()
    x = f64(x)
    d = x.shape[-1] // 2
    return torch.nn.functional.gelu(x[..., :d], approximate="tanh") * x[..., d:]


def rope(q, k, positions, *, rotary_dim: int, base: float = 10000.0, is_neox: bool = True,
         cos_sin_cache=None):
    """Rotary embedding on the leading ``rotary_dim`` of the last axis of q [T, Hq, D] and k [T, Hk, D].

    Pass the framework's ``cos_sin_cache`` ([max_pos, rotary_dim]: cos half then sin half) when it
    applies scaling (YaRN, llama3, ...); otherwise the plain ``base`` frequencies are used.
    """
    torch = _torch()
    pos = positions.detach().to(torch.int64).cpu()
    if cos_sin_cache is not None:
        cs = f64(cos_sin_cache).cpu()[pos]
        cos, sin = cs[:, : rotary_dim // 2], cs[:, rotary_dim // 2:]
    else:
        inv = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
        ang = pos.to(torch.float64)[:, None] * inv[None, :]
        cos, sin = ang.cos(), ang.sin()
    cos, sin = cos[:, None, :], sin[:, None, :]

    def rot(x):
        x = f64(x).cpu()
        xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
        if is_neox:
            x1, x2 = xr[..., : rotary_dim // 2], xr[..., rotary_dim // 2:]
            out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
        else:
            x1, x2 = xr[..., 0::2], xr[..., 1::2]
            out = torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).flatten(-2)
        return torch.cat([out, xp], -1)

    return rot(q), rot(k)


def decode_attention(q, k_seqs, v_seqs, *, scale: float, window: Optional[int] = None,
                     sinks=None, softcap: Optional[float] = None, q_fmt: Optional[str] = None,
                     p_fmt: Optional[str] = None, p_tile: Optional[int] = None,
                     p_segments: Optional[int] = None, first_pos=0):
    """Single-token decode attention, one query row per sequence, GQA by head grouping.

    q: [B, Hq, D]; k_seqs / v_seqs: lists (len B) of [L_b, Hk, D] holding each sequence's
    keys/values in position order, already gathered from the paged cache by the caller (the
    gather is the part a candidate most often gets wrong, so the reference does not share it).
    window: keep only the last ``window`` keys, the current token included (vLLM passes a sliding
    window w as ``(w - 1, 0)``). sinks: per-head logit [Hq] added to the softmax denominator
    (attention-sink style; vLLM's Triton kernels start the online softmax at M = sink, L = 1).
    first_pos: absolute position of ``k_seqs[b][0]`` (an int, or one per sequence). A sliding-window
    capture holds only the window's blocks, so index 0 is not position 0, and the tiling below is by
    absolute position.
    Returns [B, Hq, Dv].

    ``q_fmt`` / ``p_fmt`` / ``p_tile`` model an **fp8 attention backend**, which is a far bigger
    error term than the fp8 KV cache and is invisible from the op signature -- only the backend
    kernel shows it (vLLM logs it as "uncalibrated q_scale / prob_scale with fp8 attention"):

    - ``q_fmt``: the backend hands the kernel an fp8 query (``q_descale`` folded into ``scale``), so
      the query is rounded to fp8 before the QK dot.
    - ``p_fmt``: the kernel casts the softmax numerator to the V dtype before the PV dot
      (``acc += tl.dot(P.to(V.dtype), V)``) while the running denominator keeps the unrounded
      probabilities -- numerator and denominator therefore disagree by up to one ulp of ``p_fmt``
      (~6% for fp8). V's dtype there is the query's (vLLM Triton casts K / V to ``Q.dtype``), so a
      bf16 query gives ``p_fmt="bf16"``, not "no rounding".
    - ``p_tile``: the kernel's KV tile length.  ``P = exp(S - m)`` uses the running max over tiles of
      this many positions, which decides where each probability lands on the fp8 grid, so matching
      the backend needs the real tile (vLLM Triton: ``TILE_SIZE``).  ``None`` = one tile.
    - ``p_segments``: the flash-decoding split.  A split-K decode kernel cuts the window into at most
      this many segments of ``ceil(L / (p_segments * p_tile))`` tiles each, gives every segment its
      OWN running max / denominator / accumulator, and only combines them at the end.  Each segment
      therefore normalises ``P`` by its own max, which moves every probability onto a different fp8
      grid point than a single global running max would -- ignoring the split leaves most of the
      output wrong by ~1 fp8 ulp as soon as ``L`` exceeds one segment.  ``None`` = one segment.

    Tiles and segments are laid out over **absolute** positions ``0 .. seq_len - 1``, which is what a
    paged kernel indexes; a sliding window only masks positions out, it does not move the tile
    boundaries.  Tiling the truncated window from its own index 0 instead puts every probability on
    another fp8 grid and roughly doubles the error of a windowed stage.

    With ``p_fmt`` set the reference runs the same tiled online softmax the kernel runs; with the
    exact (default) model it keeps the plain one.  At long context the fp8 probability error averages
    out over thousands of positions, so a tolerance calibrated only on long captured steps will not
    cover it -- short contexts (a freshly filled cache) are where it shows.
    """
    torch = _torch()
    q = _work(q.cpu())
    fp = first_pos if isinstance(first_pos, (list, tuple)) else [first_pos] * q.shape[0]
    outs = []
    for b in range(q.shape[0]):
        k, v = _work(k_seqs[b].cpu()), _work(v_seqs[b].cpu())
        p0 = int(fp[b])                             # absolute position of k[0]
        seq_len = p0 + k.shape[0]
        hq, hk = q.shape[1], k.shape[1]
        g = hq // hk
        kk = k.repeat_interleave(g, dim=1)          # [L, Hq, D]
        vv = v.repeat_interleave(g, dim=1)
        qb = _round_fmt(q[b], q_fmt)
        logits = torch.einsum("hd,lhd->hl", qb, kk) * scale
        if softcap:
            logits = softcap * torch.tanh(logits / softcap)
        if window is not None:
            # Masked, not truncated: the kernel keeps indexing absolute positions.
            first = seq_len - int(window)
            if first > p0:
                logits[:, :first - p0] = float("-inf")
        s = None if sinks is None else _work(sinks.cpu()).reshape(hq, 1)
        if p_fmt is None:
            if s is not None:
                m = torch.maximum(logits.max(-1, keepdim=True).values, s)
                p = (logits - m).exp()
                denom = p.sum(-1, keepdim=True) + (s - m).exp()
            else:
                m = logits.max(-1, keepdim=True).values
                p = (logits - m).exp()
                denom = p.sum(-1, keepdim=True)
            outs.append(torch.einsum("hl,lhd->hd", p / denom, vv))
            continue
        # Tiled online softmax, as the backend kernel runs it: the numerator rounds P to ``p_fmt``,
        # the denominator does not.  M starts at the sink (else -inf) and L at 1.0, like vLLM.
        tile = int(p_tile) if p_tile else seq_len
        n_tiles = -(-seq_len // tile)
        per_seg = n_tiles if not p_segments else -(-seq_len // (int(p_segments) * tile))
        dev = logits.device
        ninf = torch.full((hq, 1), float("-inf"), dtype=logits.dtype, device=dev)
        segs = []
        for lo_t in range(0, n_tiles, per_seg):
            # The sink belongs to the softmax once, so only the first segment starts at it.
            m = s.clone() if (s is not None and lo_t == 0) else ninf
            den = torch.ones((hq, 1), dtype=logits.dtype, device=dev)
            acc = torch.zeros((hq, vv.shape[-1]), dtype=logits.dtype, device=dev)
            for j in range(lo_t, min(lo_t + per_seg, n_tiles)):
                # Absolute positions [j * tile, (j + 1) * tile) as indices into this sequence's keys;
                # a tile entirely before p0 holds nothing the kernel can read.
                a, z = max(j * tile - p0, 0), min((j + 1) * tile - p0, logits.shape[-1])
                if z <= a:
                    continue
                st = logits[:, a:z]
                nm = torch.maximum(m, st.max(-1, keepdim=True).values)
                safe = torch.where(nm > float("-inf"), nm, torch.zeros_like(nm))
                p = (st - safe).exp()
                alpha = (m - safe).exp()
                acc = acc * alpha + torch.einsum("hl,lhd->hd", _round_fmt(p, p_fmt), vv[a:z])
                den = den * alpha + p.sum(-1, keepdim=True)
                m = nm
            segs.append((m, den, acc))
        om = segs[0][0]
        for m, _, _ in segs[1:]:
            om = torch.maximum(om, m)
        w = [(m - om).exp() for m, _, _ in segs]
        outs.append(sum(a * wi for wi, (_, _, a) in zip(w, segs))
                    / sum(d * wi for wi, (_, d, _) in zip(w, segs)))
    return torch.stack(outs).cpu()


def split_decode_attention(q, segments, *, scale: float, sinks=None, p_fmt: Optional[str] = None,
                           tile: int = 32, splits: int = 1, nan_keys_zero: bool = False):
    """One decode query over a GATHERED key list (sparse / ragged attention), as a split-K
    (flash-decoding) kernel runs it.

    ``q`` [Hq, D]; ``segments``: list of ``(k, v)`` with k [L_i, Hk, D], v [L_i, Hk, Dv], each
    in the order the kernel walks it (e.g. a sliding-window segment in position order, then the
    selected entries in the order of the index buffer). Hq % Hk == 0 (GQA by head grouping).

    Kernel model (the generic split-K decode; read the backend to fill the arguments):
      * split ``s`` of ``splits`` takes, from EACH segment, the contiguous slice
        ``[s*c_i, min((s+1)*c_i, L_i))`` with ``c_i = ceil(L_i / splits)``, and walks it in tiles of
        ``tile`` keys starting at the slice start (a tile never straddles two segments);
      * every split keeps its own running max ``m`` (from -inf, NOT from the sink), denominator
        ``l`` (from 0) and accumulator; per tile ``p = exp(s - m_new)``; the numerator uses ``p``
        rounded to ``p_fmt`` (``acc += P.to(V.dtype) @ V``, e.g. "bf16"), the denominator the
        unrounded ``p``;
      * the combine takes ``M = max(m_s, sink)``, ``out = sum_s e^(m_s-M) acc_s /
        (sum_s e^(m_s-M) l_s + e^(sink-M))``.
    ``p_fmt=None`` with any tiling is the exact softmax (the split only reorders exact sums).
    ``nan_keys_zero``: key / value elements that are NaN are read as 0 (a kernel that does
    ``where(k == k, k, 0)`` after decoding packed fp8). Returns [Hq, Dv] float64 on the CPU.

    How it differs from :func:`decode_attention`'s ``p_tile`` / ``p_segments``: those lay tiles
    over absolute positions of a paged sequence and start segment 0 at the sink; this one splits
    each gathered segment by its own length and applies the sink only at the combine."""
    torch = _torch()
    qq = _work(q.cpu())
    hq = qq.shape[0]
    segs = []
    for k, v in segments:
        k, v = _work(k.cpu()), _work(v.cpu())
        if nan_keys_zero:
            k, v = torch.nan_to_num(k, nan=0.0), torch.nan_to_num(v, nan=0.0)
        g = hq // k.shape[1]
        segs.append((k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)))
    dv = segs[0][1].shape[-1] if segs else qq.shape[-1]
    logits = [torch.einsum("hd,lhd->hl", qq, k) * scale for k, _ in segs]
    ninf = float("-inf")
    parts = []
    for s in range(max(1, int(splits))):
        m = torch.full((hq, 1), ninf, dtype=qq.dtype, device=qq.device)
        den = torch.zeros((hq, 1), dtype=qq.dtype, device=qq.device)
        acc = torch.zeros((hq, dv), dtype=qq.dtype, device=qq.device)
        for (k, v), lg in zip(segs, logits):
            n = k.shape[0]
            c = -(-n // max(1, int(splits)))
            lo, hi = s * c, min((s + 1) * c, n)
            for a in range(lo, hi, int(tile)):
                z = min(a + int(tile), hi)
                st = lg[:, a:z]
                nm = torch.maximum(m, st.max(-1, keepdim=True).values)
                safe = torch.where(nm > ninf, nm, torch.zeros_like(nm))
                p = (st - safe).exp()
                alpha = torch.where(m > ninf, (m - safe).exp(), torch.zeros_like(m))
                acc = acc * alpha + torch.einsum("hl,lhd->hd", _round_fmt(p, p_fmt), v[a:z])
                den = den * alpha + p.sum(-1, keepdim=True)
                m = nm
        parts.append((m, den, acc))
    big = torch.stack([m for m, _, _ in parts]).max(0).values
    if sinks is not None:
        sk = _work(sinks.cpu()).reshape(hq, 1)
        big = torch.maximum(big, sk)
    w = [torch.where(m > ninf, (m - big).exp(), torch.zeros_like(m)) for m, _, _ in parts]
    num = sum(wi * a for wi, (_, _, a) in zip(w, parts))
    den = sum(wi * d for wi, (_, d, _) in zip(w, parts))
    if sinks is not None:
        den = den + (sk - big).exp()
    return (num / den).cpu()


def _order(c, tie: str):
    """Indices along the last dim by descending value, equal values to the ``tie`` id. torch.topk
    does not order equal values; a stable sort does."""
    if tie == "higher_id":
        return c.shape[-1] - 1 - c.flip(-1).sort(dim=-1, descending=True, stable=True).indices
    if tie == "lower_id":
        return c.sort(dim=-1, descending=True, stable=True).indices
    raise ValueError(f"tie {tie!r} is not 'lower_id' or 'higher_id'")


def router_scores(x, scoring):
    """Per-expert router scores of float logits ``x`` by the config's ``scoring_func``: softmax,
    sigmoid, or sqrtsoftplus = sqrt(softplus(x)) (DeepSeek-V4; vLLM fused_topk_bias_router). Any
    other name is an error, not a silent sigmoid."""
    import torch
    if scoring == "softmax":
        return x.softmax(-1)
    if scoring == "sigmoid":
        return x.sigmoid()
    if scoring == "sqrtsoftplus":
        return torch.nn.functional.softplus(x).sqrt()
    raise ValueError(f"router scoring {scoring!r}: 'softmax', 'sigmoid' or 'sqrtsoftplus'")


# F-24 (dev_t0fix), OPT-IN and NOT ENABLED: topk_route(select_fmt="fp32") changes what the reference computes,
# so it is refused unless MK_REF_SELECT_FMT_FP32=1 -- set by the user only, once user decision U-9 enables it.
# optin_seal: check-refs / calibrate / smoke record the variable, and contract_stage finish fails unless the
# workflow's args.contract_opt_in approved router_fp32_grid (contract_opt_in.py).
SELECT_FMT_FP32_ENV = "MK_REF_SELECT_FMT_FP32"


def select_fmt_fp32_enabled():
    """``MK_REF_SELECT_FMT_FP32=1`` exactly (F-24, user decision U-9); unset / any other value: off."""
    import os
    return os.environ.get(SELECT_FMT_FP32_ENV, "") == "1"


def topk_route(logits, k: int, *, scoring: str = "softmax", renormalize: bool = True,
               bias=None, n_group: int = 0, topk_group: int = 0, routed_scale: float = 1.0,
               tie: str = "lower_id", group_score: str = "top2_sum", unbias: str = "",
               renorm_eps: float = 0.0, id_order: str = "score_desc", fixed_ids=None, select_fmt: str = ""):
    """Router top-k as the common frameworks implement it. Returns (weights [T,k] f64, ids [T,k] int64).

    ``fixed_ids`` [T,k]: the experts are given, not chosen (hash routing: a table lookup
    ``table[input_ids]``); the weights are the (un-biased) scores of those ids, renormalised and
    scaled as below, in the table's column order. Grouping, ``bias`` and ``tie`` do not apply.

    scoring="softmax": softmax over experts then top-k. scoring="sigmoid": sigmoid scores; with
    ``bias`` (DeepSeek-V3 e_score_correction_bias) the bias picks experts but the weights are the
    un-biased scores -- ``unbias="fp32_sub"``: the weight is fp32(s + b) - b, the biased score held
    in fp32 before the bias comes off again (aiter). Grouped top-k: keep the best ``topk_group`` of
    ``n_group`` groups before the final top-k; a group's score is the sum of its top-2 biased scores
    (``group_score="top2_sum"``) or its largest (``"max"``, vLLM's grouped_topk without a bias);
    ``""`` is accepted when nothing is grouped (``topk_group`` 0 or >= ``n_group``).
    ``tie="lower_id"``: equal scores (experts and groups) pick the lower id; ``"higher_id"``: the
    higher one, as aiter's packed-key top-k does. Renormalisation divides by (sum + ``renorm_eps``).
    ``id_order="score_desc"``: the k ids by descending score; ``"expert_asc"``: by ascending expert
    id, weights reordered with them (aiter). Candidates must match the backend's rules, so note them
    in the contract.

    ``select_fmt`` (F-24, dev_t0fix) -- NOT ENABLED, pending user decision U-9. ``""`` (the default and the only
    approved value: the behaviour before the key) chooses on the float64 scores; leave it unset. ``"fp32"``
    (choose on an fp32 grid: fp32 logits / scores, ``c = fp32(s + b)``, groups and top-k ordered on ``c`` with
    ``tie``; weights still the float64 scores) changes what the reference computes and is refused (ValueError)
    unless the user has enabled it (U-9); a Contract author does not try to enable it, state ``select_fmt``, or
    plan on it.
    """
    torch = _torch()
    grouped = bool(n_group and topk_group) and 0 < topk_group < n_group
    if group_score not in ("top2_sum", "max", "") or (grouped and not group_score):
        raise ValueError(f"group_score {group_score!r}: 'top2_sum' or 'max' ('' only without grouping)")
    if unbias not in ("", "fp32_sub") or (unbias and bias is None):
        raise ValueError(f"unbias {unbias!r}: '' or 'fp32_sub' (which needs a bias)")
    if id_order not in ("score_desc", "expert_asc"):
        raise ValueError(f"id_order {id_order!r} is not 'score_desc' or 'expert_asc'")
    if select_fmt not in ("", "fp32"):
        raise ValueError(f"select_fmt {select_fmt!r}: '' (float64) or 'fp32'")
    if select_fmt == "fp32" and not select_fmt_fp32_enabled():
        raise ValueError(f"select_fmt 'fp32' is not enabled: it changes the reference and waits on user decision "
                         f"U-9 (F-24); only the user turns it on. Leave select_fmt unset "
                         f"(the float64 selection)")
    x = f64(logits).cpu()
    scores = router_scores(x, scoring)
    if fixed_ids is not None:
        ids = fixed_ids.detach().cpu().to(torch.int64).reshape(scores.shape[0], -1)
        if ids.shape[1] != k:
            raise ValueError(f"fixed_ids has {ids.shape[1]} ids per token, k={k}")
        w = scores.gather(1, ids)
        if renormalize:
            w = w / (w.sum(-1, keepdim=True) + renorm_eps)
        w = w * routed_scale
        if id_order == "expert_asc":
            perm = ids.argsort(-1)
            ids, w = ids.gather(1, perm), w.gather(1, perm)
        return w, ids
    b = f64(bias).cpu() if bias is not None else None
    biased = scores + b if b is not None else scores
    if select_fmt == "fp32":
        s32 = router_scores(x.to(torch.float32), scoring)
        biased = (s32 + b.to(torch.float32) if b is not None else s32).to(torch.float64)
    choose = biased
    if grouped:
        t, e = choose.shape
        grp = choose.view(t, n_group, e // n_group)
        gscore = grp.amax(-1) if group_score == "max" else grp.topk(2, dim=-1).values.sum(-1)
        if select_fmt == "fp32":
            gscore = gscore.to(torch.float32).to(torch.float64)     # the fp32 add of two fp32 scores
        keep = _order(gscore, tie)[:, :topk_group]
        mask = torch.zeros(t, n_group, dtype=torch.bool)
        mask.scatter_(1, keep, True)
        choose = choose.masked_fill(~mask.repeat_interleave(e // n_group, 1), float("-inf"))
    ids = _order(choose, tie)[:, :k]
    if unbias == "fp32_sub":
        w = biased.gather(1, ids).to(torch.float32).to(torch.float64) - b.expand_as(biased).gather(1, ids)
    else:
        w = scores.gather(1, ids)
    if renormalize:
        w = w / (w.sum(-1, keepdim=True) + renorm_eps)
    w = w * routed_scale
    if id_order == "expert_asc":
        perm = ids.argsort(-1)
        ids, w = ids.gather(1, perm), w.gather(1, perm)
    return w, ids


MOE_ACTS = ("silu", "gelu_tanh", "swigluoai")


def _gated_act(gu, *, act, gate_up, alpha, limit, residual, inner_round: Optional[str] = None):
    """The gated activation of ``gu`` ([..., 2I]): gate and up halves (``gate_up="concat"``) or the
    even / odd columns (``"interleaved"``). ``silu`` / ``swigluoai`` are ``g * sigmoid(alpha * g)``
    times ``u`` (``u + 1`` with ``residual``), ``limit`` clamping g from above and u both ways first.
    ``inner_round`` (e.g. "bf16"): the activated gate is stored in that format before the product
    (a kernel whose activation function returns the element type, e.g. vLLM's ``_C``
    ``silu_and_mul`` / ``silu_and_mul_with_clamp``); None: no rounding inside the product (old path)."""
    torch = _torch()
    if gate_up == "interleaved":
        g, u = gu[..., 0::2], gu[..., 1::2]
    elif gate_up == "concat":
        d = gu.shape[-1] // 2
        g, u = gu[..., :d], gu[..., d:]
    else:
        raise ValueError(f"gate_up {gate_up!r}: 'concat' or 'interleaved'")
    if act == "gelu_tanh":
        if limit is not None or residual or alpha != 1.0:
            raise ValueError("gelu_tanh takes no act_alpha / act_limit / act_residual")
        return round_to(torch.nn.functional.gelu(g, approximate="tanh"), inner_round) * u
    if act == "silu" and alpha == 1.0 and limit is None and not residual:
        return round_to(torch.nn.functional.silu(g), inner_round) * u
    if limit is not None:
        g = g.clamp(max=float(limit))
        u = u.clamp(-float(limit), float(limit))
    s = round_to(g * torch.sigmoid(float(alpha) * g), inner_round)
    return s * (u + 1.0) if residual else s * u


def gated_act(gu, *, act: str = "silu", gate_up: str = "concat", alpha: float = 1.0, limit: Optional[float] = None,
              residual: bool = False, inner_round: Optional[str] = None):
    """The gated activation of a GEMM output ``gu`` ([..., 2I]) as a dense MLP's act-and-mul epilogue runs
    it (the same math :func:`moe` applies per expert): see :func:`_gated_act` for the arguments."""
    return _gated_act(gu, act=act, gate_up=gate_up, alpha=alpha, limit=limit, residual=residual,
                      inner_round=inner_round)


def moe(x, w13, w2, weights, ids, *, act: str = "silu", act_round: Optional[str] = None,
        out_round: Optional[str] = None, gate_up: str = "concat", act_alpha: float = 1.0,
        act_limit: Optional[float] = None, act_residual: bool = False, b13=None, b2=None,
        act_inner_round: Optional[str] = None, gu_round: Optional[str] = None):
    """Routed experts in float64. ``w13[e]`` is [2I, H] (gate rows then up rows, or alternating with
    ``gate_up="interleaved"``), ``w2[e]`` is [H, I], both already dequantized (``dequant_block`` /
    ``dequant_mxfp4``). ``w13`` / ``w2`` are sequences indexed by expert id, or mappings / callables
    ``e -> W`` so only routed experts get dequantized (256 mxfp4 experts are ~1 GiB in float64 per
    rank). Expert ids a sequence or mapping does not hold are skipped (expert parallel: another rank
    owns them). ``act`` is one of ``MOE_ACTS``; ``swigluoai`` (gpt-oss) is ``act_alpha=1.702,
    act_limit=7.0, act_residual=True``. ``b13[e]`` ([2I]) / ``b2[e]`` ([H]), held like the weights,
    are added to each GEMM's unrounded result, ``b2`` before the routing weight. ``act_round="bf16"``:
    the activated intermediate is stored in bf16 between the two GEMMs, as fused MoE kernels do.
    ``out_round="bf16"``: each token's per-expert row, already multiplied by its routing weight, is
    stored in bf16 before the top-k sum (aiter's a16w4 MoE). ``act_inner_round="bf16"``: the activated
    gate is stored in bf16 before it multiplies up (:func:`_gated_act` ``inner_round``). ``gu_round="bf16"``:
    the first GEMM's output (``x @ w13[e].T`` + ``b13[e]``) is stored in bf16 before the activation, as an
    unfused kernel that writes it to memory does (vLLM's UnfusedOAITritonExperts); None: not rounded."""
    torch = _torch()
    act = "gelu_tanh" if act == "gelu" else act
    if act not in MOE_ACTS:
        raise ValueError(f"act {act!r}: one of {MOE_ACTS}")
    x = _work(x.cpu())
    out = torch.zeros_like(x.reshape(-1, x.shape[-1]))

    def actf(gu):
        return _gated_act(gu, act=act, gate_up=gate_up, alpha=act_alpha, limit=act_limit,
                          residual=act_residual, inner_round=act_inner_round)
    ids = ids.cpu()
    weights = _work(weights.cpu())

    def get(ws, e):
        if callable(ws):
            return ws(e)
        if isinstance(ws, dict):
            return ws.get(e)
        return ws[e] if 0 <= e < len(ws) else None

    global _KEEP_ON_WORK
    xs = x.reshape(-1, x.shape[-1])
    _KEEP_ON_WORK += 1
    try:
        for t in range(xs.shape[0]):
            for j in range(ids.shape[1]):
                e = int(ids[t, j])
                a, b = get(w13, e), get(w2, e)
                if a is None or b is None:
                    continue
                gu = xs[t] @ _work(a).to(x.device).t()
                if b13 is not None:
                    gu = gu + _work(get(b13, e)).to(x.device)
                if gu_round:
                    gu = gu.to(_torch_dtype(gu_round)).to(torch.float64)
                h = actf(gu)
                if act_round:
                    h = h.to(_torch_dtype(act_round)).to(torch.float64)
                y = h @ _work(b).to(x.device).t()
                if b2 is not None:
                    y = y + _work(get(b2, e)).to(x.device)
                y = weights[t, j] * y
                if out_round:
                    y = y.to(_torch_dtype(out_round)).to(torch.float64)
                out[t] += y
    finally:
        _KEEP_ON_WORK -= 1
    return out.reshape(x.shape).cpu()


def _torch_dtype(fmt: str):
    torch = _torch()
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[fmt]


def allreduce(parts: Sequence, *, partial_fmt: Optional[str] = None):
    """The exact sum of per-rank partials (the reference for an in-kernel all-reduce).

    ``partial_fmt``: round each partial to this format first, as a backend that stores every rank's
    partial in the output dtype before reducing does; then :func:`allreduce_bound` with
    ``partial_fmt=None`` is the stage's bound. ``None`` (default): the float64 partials as given, and
    the bound has to include their rounding.

    W8: when the current all-reduce stage (:func:`ar_stage_of`) states a summation order
    (``stages.json allreduce.order``, not ``"exact"``), the result also carries the partials as summed, in
    position order = rank index (:data:`AR_PARTS`), so :func:`round_to` can repeat the deployed fp32 order. The
    sum returned here is unchanged; without an order nothing more is attached."""
    out = _round_fmt(f64(parts[0]).cpu(), partial_fmt or None).clone()
    scale = _ar_scale(None, out)
    kept = [out.clone()] if _ar_order_wanted() else None
    for p in parts[1:]:
        q = _round_fmt(f64(p).cpu(), partial_fmt or None)
        out += q
        scale = _ar_scale(scale, q)
        if kept is not None:
            kept.append(q)
    _mark_allreduce(out)
    if scale and all(tuple(t.shape) == tuple(out.shape) for t in scale):
        _set_attr(out, AR_SCALE, scale)
    if kept is not None:
        _set_attr(out, AR_PARTS, kept)
    return out


def _ar_scale(scale, q):
    """The running per-element ``(max |partial|, min nonzero |partial|)`` of :func:`allreduce` (:data:`AR_SCALE`;
    inf where every partial so far is zero): ``scale`` (None: the first partial) updated with ``q``; False once it
    cannot be formed, and from then on (a record only: it never fails the sum)."""
    if scale is False:
        return False
    try:
        torch = _torch()
        a = q.abs()
        nz = torch.where(a > 0, a, torch.full_like(a, math.inf))
        if scale is None:
            return a.clone(), nz
        return torch.maximum(scale[0], a), torch.minimum(scale[1], nz)
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Hyper-connection streams (several residual streams mixed per sub-layer)
# ---------------------------------------------------------------------------

def sinkhorn(logits, *, eps: float, iters: int):
    """Doubly-stochastic mixing matrix from ``logits`` [..., n, n]: softmax over the last axis
    plus ``eps``, a column normalisation, then ``iters - 1`` rounds of (row, column)
    normalisation, each dividing by (sum + eps). Ported from vLLM's ``mhc_pre_torch``."""
    c = f64(logits).softmax(-1) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(int(iters) - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return c


def round_to(t, fmt: Optional[str], mode: str = "rne"):
    """``t`` rounded to ``fmt`` (bf16 / fp16 / fp32 or an fp8 format) to nearest even
    (``mode="rne"``) or toward zero (``"trunc"``: the fp32 value's low 16 bits dropped; bf16
    only), as float64. Some fused
    kernels store bf16 by truncation (e.g. AITER's mHC kernels), which a reference has to repeat
    to be byte-exact. ``fmt=None`` leaves ``t`` alone.

    The TP all-reduce output (W4.3): when ``t`` is the result of :func:`allreduce` itself and ``fmt`` is bf16,
    ``mode`` is the CURRENT stage's ``stages.json`` ``allreduce.round`` (read through :class:`TemplateParams`, so
    the read is recorded as ``(sid, "@allreduce.round")`` and fit-params can vary it), not the literal -- see
    :func:`ar_stage_of` for how the stage is found. With no stage found, or a stage without ``allreduce.round``,
    the literal ``mode`` is used, as before. A reference whose literal equals stages.json (every drafted
    Contract: the emitters write the stage's own value) computes the same bytes either way. Only the all-reduce
    output as :func:`allreduce` returned it is bound: a tensor changed in place since (``h += resid``; its version
    counter moved) is a different value and keeps the literal, as does a round inside another (non all-reduce)
    stage's function. The result then
    carries the unrounded sum (:data:`AR_TAP`), so check-refs / fit-params can compare the captured output
    with both roundings from this one evaluation (:func:`ar_round_agreement`).

    The summation order (W8): when that stage also states ``allreduce.order`` (read through
    :meth:`TemplateParams.allreduce_order`, recorded as ``(sid, "@allreduce.order")``) other than ``"exact"``, the
    sum is recomputed from the partials in fp32 in that order (:func:`allreduce_seq`; a size bucket resolved on
    this tensor) and then rounded; ``self_first`` gives one result per rank (rank 0's returned, every rank's in
    :data:`AR_RANKED`, resolved per rank by :func:`ar_rank_view`). A value it cannot model raises
    :class:`Unsupported`. Absent (every Contract before W8) or ``"exact"``: the float64 sum, as before."""
    if fmt == "bf16" and _ar_marked(t):
        got = _ar_bind(mode)
        if got is not None:
            sid, bound = got
            ordered = _ar_ordered(t, sid, fmt, bound)
            if ordered is not None:
                return ordered
            out = _round_mode(t, fmt, bound)
            _set_attr(out, AR_TAP, (sid, t))
            return out
    return _round_mode(t, fmt, mode)


def _round_mode(t, fmt: Optional[str], mode: str):
    """:func:`round_to` with the given ``mode`` (no all-reduce binding)."""
    if fmt is None:
        return t
    if mode == "rne":
        if fmt in ("fp32", "fp16"):
            return t.to(_torch_dtype(fmt)).to(_torch().float64)
        return _round_fmt(t, fmt)
    if mode != "trunc":
        raise ValueError(f"mode {mode!r}: 'rne' or 'trunc'")
    if fmt != "bf16":
        raise ValueError("trunc rounding is defined for bf16 only")
    torch = _torch()
    bits = t.detach().to(torch.float32).contiguous().view(torch.int32) & ~0xFFFF
    return bits.view(torch.float32).to(torch.float64)


def hc_pre(stream, fn, scale, base, *, rms_eps: float, pre_eps: float, sinkhorn_eps: float,
           post_mult: float, iters: int, norm_weight=None, norm_eps: Optional[float] = None,
           collapse_fmt: Optional[str] = "bf16", out_fmt: Optional[str] = "bf16",
           round_mode: str = "rne", mix_stream=None, norm_var: str = "rounded",
           collapse_order: Optional[str] = None):
    """Hyper-connection "pre": the ``n`` residual streams ``stream`` [..., n, H] give the mixes
    ``mixes = (flat @ fn.T) * rsqrt(mean(flat^2) + rms_eps)`` (flat = the n*H stream values,
    ``fn`` [2n + n*n, n*H]) and from them
      pre  = sigmoid(mixes[:n] * scale[0] + base[:n]) + pre_eps           (stream weights)
      post = sigmoid(mixes[n:2n] * scale[1] + base[n:2n]) * post_mult     -> post_mix [..., n, 1]
      comb = sinkhorn(mixes[2n:] * scale[2] + base[2n:], ...)             -> comb [..., n, n]
      layer_in = sum_i pre_i * stream_i                                   -> [..., H]
    Ported from vLLM ``mhc_pre_torch``. ``collapse_fmt``: layer_in is stored in this format
    (vLLM: bf16). ``norm_weight``: an RMSNorm(``norm_weight``, ``norm_eps``) folded into the op
    normalises the stored layer_in, its output stored in ``out_fmt``; ``norm_var="rounded"``
    takes the variance of the stored layer_in (a separate norm), ``"exact"`` of the unrounded
    collapse (a fused kernel that keeps the fp32 sum for the variance). ``round_mode``: "rne" or
    "trunc" for both stores (:func:`round_to`). ``mix_stream``: the streams the mixes are
    computed from when they differ from the stored ``stream`` the collapse reads (a fused
    post+pre kernel computes the mixes from its unrounded post output). Returns
    (post_mix, comb, layer_in), float64.

    ``collapse_order`` (W8): the fp32 order of ``sum_i pre_i * stream_i`` (hc_stream ``collapse_order``: ``""`` =
    not modelled, float64 as before; ``"fma_seq"`` / ``"aiter_dpp4"``: :func:`hc_collapse_f32`). ``None`` (every
    existing call) = the enclosing stage's ``template.op_params["collapse_order"]`` in stages.json, read through
    :class:`TemplateParams` (recorded, so fit-params can vary it; see :func:`hc_order`); absent -> ``""``."""
    if norm_var not in ("rounded", "exact"):
        raise ValueError(f"norm_var {norm_var!r}: 'rounded' or 'exact'")
    corder, csid = (collapse_order, None) if collapse_order is not None else hc_order("collapse_order")
    s = f64(stream)
    ms = s if mix_stream is None else f64(mix_stream).to(s.device)
    n, h = s.shape[-2], s.shape[-1]
    flat = ms.reshape(*ms.shape[:-2], n * h)
    sc, bs = f64(scale).to(s.device), f64(base).to(s.device)
    mixes = (flat @ f64(fn).to(s.device).t()) * (flat.pow(2).mean(-1, keepdim=True) + rms_eps).rsqrt()
    pre = (mixes[..., :n] * sc[0] + bs[:n]).sigmoid() + pre_eps
    post = (mixes[..., n:2 * n] * sc[1] + bs[n:2 * n]).sigmoid() * post_mult
    comb = sinkhorn((mixes[..., 2 * n:] * sc[2] + bs[2 * n:]).reshape(*mixes.shape[:-1], n, n),
                    eps=sinkhorn_eps, iters=iters)
    coll = (pre.unsqueeze(-1) * s).sum(-2) if not corder else hc_collapse_f32(pre, s, corder, sid=csid)
    layer_in = round_to(coll, collapse_fmt or None, round_mode)
    if norm_weight is not None:
        if norm_eps is None:
            raise ValueError("norm_weight needs norm_eps")
        v = coll if norm_var == "exact" else layer_in
        inv = (v.pow(2).mean(-1, keepdim=True) + float(norm_eps)).rsqrt()
        layer_in = round_to(layer_in * inv * f64(norm_weight).to(s.device), out_fmt or None, round_mode)
    return post.unsqueeze(-1), comb, layer_in


def hc_post(x, stream, post_mix, comb, *, out_fmt: Optional[str] = "bf16", round_mode: str = "rne",
            post_order: Optional[str] = None):
    """Hyper-connection "post": ``stream'_j = sum_i comb[i, j] * stream_i + post_j * x`` (x
    [..., H] the sub-layer output, stream [..., n, H], post_mix [..., n, 1], comb [..., n, n]),
    stored in ``out_fmt`` (``round_mode``: see :func:`round_to`). Ported from vLLM
    ``mhc_post_torch``.

    ``post_order`` (W8): the fp32 order of the sum (hc_stream ``post_order``: ``""`` = not modelled, float64 as
    before; ``"x_first"`` / ``"s0_first"``: :func:`hc_post_f32`). ``None`` (every existing call) = the enclosing
    stage's ``template.op_params["post_order"]`` in stages.json (:func:`hc_order`); absent -> ``""``."""
    order, sid = (post_order, None) if post_order is not None else hc_order("post_order")
    if order:
        return round_to(hc_post_f32(x, stream, post_mix, comb, order, sid=sid), out_fmt or None, round_mode)
    mixed = _einsum("...ij,...ih->...jh", f64(comb), f64(stream))
    return round_to(mixed + f64(post_mix) * f64(x).unsqueeze(-2), out_fmt or None, round_mode)


def _einsum(eq, *ops):
    return _torch().einsum(eq, *ops)


# --- W8 (U3): the fp32 orders of the hc_stream template's ``post_order`` / ``collapse_order`` -----------------
# The values and the native kernels they match are documented in knowledge/op_templates/hc_stream/params.py
# (POST_ORDERS / COLLAPSE_ORDERS, with the aiter source / ISA citations). "" = not modelled (float64).

HC_POST_ORDERS = ("", "x_first", "s0_first")
HC_COLLAPSE_ORDERS = ("", "fma_seq", "aiter_dpp4")
_HC_ORDERS = {"post_order": HC_POST_ORDERS, "collapse_order": HC_COLLAPSE_ORDERS}


def r32(t):
    """``t`` rounded to fp32 (to nearest even), as float64."""
    torch = _torch()
    return f64(t).to(torch.float32).to(torch.float64)


def fma32(a, b, c):
    """IEEE fp32 fused multiply-add of fp32-valued float64 tensors: ``a * b + c`` with ONE rounding to fp32, exact
    (the device's ``v_fma_f32``). ``a * b`` is exact in float64 (24 + 24 significant bits); the float64 sum ``s``
    and its exact remainder ``e`` (TwoSum) give the exact ``a * b + c = s + e``; rounding ``s`` to fp32 differs from
    rounding the exact value only when ``s`` is exactly half-way between two fp32 values and ``e`` != 0 (no fp32
    midpoint lies strictly between the exact value and its nearest float64), and then ``e``'s sign decides."""
    torch = _torch()
    a, b, c = f64(a), f64(b), f64(c)
    p = a * b
    s = p + c
    bb = s - p
    e = (p - (s - bb)) + (c - bb)
    r = s.to(torch.float32)
    rd = r.to(torch.float64)
    up = s > rd
    nb = torch.nextafter(r, torch.where(up, torch.full_like(r, math.inf), torch.full_like(r, -math.inf)))
    nbd = nb.to(torch.float64)
    half = (s != rd) & ((s - rd).abs() * 2 == (nbd - rd).abs())
    fix = half & (e != 0) & ((e > 0) == up)
    return torch.where(fix, nbd, rd)


def _hc_check(key, order, sid):
    if order not in _HC_ORDERS[key]:
        raise Unsupported(sid, key, order)


def hc_post_f32(x, stream, post_mix, comb, order: str, *, sid=None):
    """The new streams of :func:`hc_post` in fp32 with ``order`` (unrounded to the store format), as float64: the
    kernel reads x / stream (bf16) and post_mix / comb (fp32), so each operand is first taken at fp32.
      "x_first":  acc = rnd(x * post_j); acc = fma(stream_i, comb[i, j], acc) for i = 0 .. n-1
      "s0_first": acc = fma(x, post_j, rnd(stream_0 * comb[0, j])); acc = fma(stream_i, comb[i, j], acc), i >= 1
    An unknown order raises :class:`Unsupported` (fit-params records it; nothing falls back)."""
    _hc_check("post_order", order, sid)
    if not order:
        raise Unsupported(sid, "post_order", order)
    xs = r32(x).unsqueeze(-2)                       # [..., 1, H]
    st = r32(stream)                                # [..., n, H]
    pm = r32(post_mix)                              # [..., n, 1]
    cb = r32(comb)                                  # [..., n, n]
    n = st.shape[-2]
    term = lambda i: (st[..., i:i + 1, :], cb[..., i, :].unsqueeze(-1))  # noqa: E731  ([..., 1, H], [..., n, 1])
    if order == "x_first":
        acc, first = r32(xs * pm), 0
    else:
        s0, c0 = term(0)
        acc, first = fma32(xs, pm, r32(s0 * c0)), 1
    for i in range(first, n):
        si, ci = term(i)
        acc = fma32(si, ci, acc)
    return acc


def hc_collapse_f32(pre, stream, order: str, *, sid=None):
    """``sum_i pre_i * stream_i`` (pre [..., n], stream [..., n, H] the stored streams) in fp32 with ``order``, as
    float64 (pre taken at fp32, the kernel's value):
      "fma_seq":    acc = rnd(pre_0 * s_0); acc = fma(pre_j, s_j, acc) for j = 1 .. n-1
      "aiter_dpp4": fma(s_0, pre_0, rnd(s_1 * pre_1)) + fma(s_2, pre_2, rnd(s_3 * pre_3)), rounded (n = 4 only)
    An unknown order, or aiter_dpp4 with n != 4, raises :class:`Unsupported`."""
    _hc_check("collapse_order", order, sid)
    s = r32(stream)
    p = r32(pre).unsqueeze(-1)                      # [..., n, 1]
    n = s.shape[-2]
    if not order or (order == "aiter_dpp4" and n != 4):
        raise Unsupported(sid, "collapse_order", order)
    sj = lambda j: (s[..., j, :], p[..., j, :])     # noqa: E731
    if order == "fma_seq":
        s0, p0 = sj(0)
        acc = r32(p0 * s0)
        for j in range(1, n):
            a, b = sj(j)
            acc = fma32(b, a, acc)
        return acc
    (s0, p0), (s1, p1), (s2, p2), (s3, p3) = (sj(j) for j in range(4))
    return r32(fma32(s0, p0, r32(s1 * p1)) + fma32(s2, p2, r32(s3 * p3)))


def _enclosing_stage(f):
    """``(stage id, TemplateParams)`` of the innermost frame from ``f`` outwards that is a stage function, or None
    when no frame is one: the first function named like ANY stage of its module's ``_STAGES`` (every drafted
    ``ref_stages.py`` loads ``_STAGES`` from the stages.json next to it and names each stage function ``def <stage
    id>``) is the current stage and the walk stops there. The stages.json read is the module's own, so the
    Contract, a stage task dir's copy and a fit-params candidate copy each bind their own. Shared by
    :func:`ar_stage_of` and :func:`template_stage_of`."""
    mine, ops = globals(), {}
    while f is not None:
        g = f.f_globals
        if g is not mine and "_STAGES" in g:
            if id(g) not in ops:
                ops[id(g)] = (_ar_stages_of(g.get("_STAGES")), _stage_ids_of(g.get("_STAGES")))
            op, ids = ops[id(g)]
            name = f.f_code.co_name
            if op is not None and name in ids:
                return name, op
        f = f.f_back
    return None


def template_stage_of(frame=None):
    """``(stage id, TemplateParams)`` of the innermost calling stage function (:func:`_enclosing_stage`) when that
    stage has a ``template`` in its module's stages.json, else None (no runner fallback)."""
    got = _enclosing_stage(frame if frame is not None else sys._getframe(1))
    return got if got is not None and got[0] in got[1]._p else None


def hc_order(key):
    """``(value, stage id)`` of the hc_stream order switch ``key`` (``post_order`` / ``collapse_order``) for the
    calling :func:`hc_post` / :func:`hc_pre`: the enclosing template stage's ``template.op_params[key]`` (the read
    recorded through :class:`TemplateParams`), ``""`` when the stage does not state it or no template stage
    encloses the call -- the float64 reference of before W8. An absent key is not recorded as a read, so the read
    set (:func:`template_reads`) of a Contract without the keys is the one it had before W8."""
    got = template_stage_of(sys._getframe(2))
    if got is None:
        return "", None
    sid, op = got
    if key not in op._p[sid]:
        return "", sid
    v = op(sid, key, "")
    return ("" if v is None else v), sid


# ---------------------------------------------------------------------------
# Discrete selection with a native tie rule
# ---------------------------------------------------------------------------

_DRAWN = []     # F-23: non-empty while a reference runs on redrawn (not captured) inputs (:func:`drawn_inputs`)


@contextlib.contextmanager
def drawn_inputs(seed=None):
    """F-23 (dev_t0fix): the reference computed inside this block runs on inputs the stage harness REDREW
    (``stage_cases.redraw``: random / graph-replay / independence draws, ``MK_STAGE_INPUTS=independent``), not on
    the captured step whose ``extra`` the reference can still read. :func:`native_index_rows` returns None here:
    the native selection the capture recorded belongs to the captured inputs, not to the draw, so a reference
    must not adopt it (dev_la2 T02: ``topk_ties(..., native_ids=<captured rows>)`` on a redrawn ``ln1_out``).
    ``stage_cases`` enters it only under the opt-in ``MK_STAGE_DRAWN_NO_ADOPT=1`` (unset: never, the 846c49f7
    behaviour); a reference never needs to."""
    _DRAWN.append(seed)
    try:
        yield
    finally:
        _DRAWN.pop()


def drawing() -> bool:
    """True inside :func:`drawn_inputs`."""
    return bool(_DRAWN)


def native_index_rows(extra, name: str):
    """The native selection a Freeze capture recorded in one step for the index-set buffer ``name``
    (``meta.index_sets`` / ``op_spec.index_sets`` names it): ``extra["index_sets"][name]["ids"]``,
    [n, k] integer rows in canonical order (ascending, -1 = unused), or None when the step has none
    (buffer not written as a set in that step, e.g. a short-context fill identical to the previous
    one, an older capture, or skipped by the capture byte budget). ``extra`` = ``S.extra(r, i)``.
    Use it only as ``native_ids`` of :func:`topk_ties` (ties / NaN keys), never as the selection
    itself: a reference that copies the kernel's selection checks nothing. The rows are a SET; the
    order is the canonical one, not the kernel's. None inside :func:`drawn_inputs` (the stage harness's
    redrawn inputs: the captured rows belong to other inputs)."""
    torch = _torch()
    if not isinstance(extra, dict) or _DRAWN:
        return None
    e = (extra.get("index_sets") or {}).get(name)
    ids = e.get("ids") if isinstance(e, dict) else None
    return ids if torch.is_tensor(ids) else None


def topk_ties(scores, k: int, *, tie_rel: float = 0.0, native_ids=None, nan: str = "first"):
    """Top-``k`` indices of ``scores`` [..., N] (descending; equal scores to the lower index).

    A float64 reference and an fp32 / fp8 kernel can disagree on entries whose scores sit at the
    k-th boundary. With ``native_ids`` (the kernel's own selection, [..., k'], any order, -1 =
    unused; e.g. the capture's ``extra["index_sets"][name]["ids"]``, see :func:`native_index_rows`),
    entries whose score lies within ``tie_rel * |s_k|`` of the k-th score ``s_k`` are ambiguous
    (``tie_rel=0``: exact ties only -- equal scores have no order, the kernel's tie-break is its
    own): the reference keeps every entry clearly above the band, then fills the remaining places
    with the ambiguous entries the kernel chose, then (if still short) the best remaining
    ambiguous ones. Entries clearly below the band are never taken, so a kernel that selected one
    is not excused, and one clearly above the band is always kept. Returns (ids [..., k] int64,
    adopted [...] int64: places where the result differs from the reference's own ranking because
    of the kernel's choice -- band entries swapped in, plus every NaN entry taken under
    ``nan="native"``). N <= k: all indices. Report ``adopted`` next to the check: a large count
    means the reference is copying the kernel, not checking it.
    NaN scores (e.g. a key whose fp8 bytes decode to NaN) have no order: ``nan="first"`` ranks
    them above every number, ``"last"`` below, ``"native"`` (needs ``native_ids``) takes the NaN
    entries the kernel chose and drops the others. First model what the kernel really computes
    for such a key (:func:`indexer_scores` ``relu_nan="maxnum"``: a maxNum relu turns the NaN dot
    into a finite 0, so the selection is defined); use ``"native"`` only for a kernel whose scores
    really are NaN."""
    torch = _torch()
    if nan not in ("first", "last", "native"):
        raise ValueError(f"nan {nan!r}: 'first', 'last' or 'native'")
    raw = f64(scores).cpu()
    lead, n = raw.shape[:-1], raw.shape[-1]
    raw = raw.reshape(-1, n)
    nat = None if native_ids is None else native_ids.detach().cpu().to(torch.int64).reshape(raw.shape[0], -1)
    isnan = torch.isnan(raw)
    adopted = torch.zeros(raw.shape[0], dtype=torch.int64)
    if nan == "native":
        if nat is None:
            raise ValueError('nan="native" needs native_ids')
        chose = torch.zeros_like(isnan)
        rr, cc = ((nat >= 0) & (nat < n)).nonzero(as_tuple=True)   # -1 padding / out-of-range: unused
        chose[rr, nat[rr, cc]] = True
        s2 = raw.masked_fill(isnan & chose, float("inf")).masked_fill(isnan & ~chose, float("-inf"))
        adopted += (isnan & chose).sum(-1)
    else:
        s2 = torch.nan_to_num(raw, nan=float("inf") if nan == "first" else float("-inf"))
    kk = min(int(k), n)
    order = s2.sort(dim=-1, descending=True, stable=True).indices
    ids = order[:, :kk].clone()
    if nat is not None and tie_rel >= 0 and kk < n:
        for t in range(s2.shape[0]):
            row = s2[t]
            sk = float(row[order[t, kk - 1]])
            if not math.isfinite(sk):
                continue
            band = abs(sk) * float(tie_rel)
            above = (row > sk + band).nonzero().flatten()
            amb = ((row - sk).abs() <= band).nonzero().flatten()
            if above.numel() >= kk:
                continue
            need = kk - above.numel()
            natset = set(int(i) for i in nat[t].tolist() if 0 <= int(i) < n)
            amb_sorted = amb[row[amb].sort(descending=True, stable=True).indices]
            from_nat = [int(i) for i in amb_sorted.tolist() if int(i) in natset][:need]
            rest = [int(i) for i in amb_sorted.tolist() if int(i) not in set(from_nat)]
            pick = from_nat + rest[: need - len(from_nat)]
            chosen = torch.cat([above, torch.tensor(pick, dtype=torch.int64)])
            chosen = chosen[row[chosen].sort(descending=True, stable=True).indices]
            ids[t] = chosen
            adopted[t] += sum(1 for i in from_nat if i not in set(order[t, :kk].tolist()))
    return ids.reshape(*lead, kk), adopted.reshape(lead)


# ---------------------------------------------------------------------------
# Unordered index sets (a sparse-attention indexer's top-k): the set judgment
# ---------------------------------------------------------------------------
#
# An index-set output (int [rows, k], one selection per row) is not compared element by element. Its
# reference is the float64 score of EVERY candidate with an uncertainty band, ``[rows, 3, N]``:
# plane 0 the score (``-inf`` = not a candidate: past the row's length, masked), plane 1 the band
# (>= 0: how far the kernel's own score of that candidate may lie from the float64 one), plane 2 a
# forced flag (1 = must be selected whatever its score, e.g. a forced first / local block). A
# selection S of a row passes when
#
#   1. it is in the canonical order (``layer_capture.canonical_index_rows_``: the selected indices
#      ascending, every unused place -1 at the end), indices distinct and in [0, N);
#   2. it has exactly ``min(k, candidates)`` entries, every one a candidate;
#   3. every forced candidate is in S (forced candidates count first: they take places before scores);
#   4. **no unexcused swap**: ``min_{j in S, not forced}(s_j + b_j) >= max_{i not in S}(s_i - b_i)``
#      over the unforced candidates -- some choice of scores inside the bands makes S a top-k. Two
#      candidates may trade places only when their scores are within their bands of each other
#      (a near tie, or an exact one, which the kernel may break either way).
#
# The violation count is the number of offending places (0 = pass); it is reported like an exact
# output's count of differing elements. ``index_set_ref`` builds the reference, ``index_set_select``
# the canonical selection the reference itself makes (what a native kernel without noise returns).

INDEX_SET_PLANES = 3


def index_set_ref(scores, band, forced=None):
    """``[rows, 3, N]`` float64 judgment reference of an index-set output (see above). ``scores``
    [rows, N] (``-inf`` / NaN = not a candidate), ``band`` [rows, N] or a scalar (>= 0), ``forced``
    [rows, N] bool or None."""
    torch = _torch()
    s = f64(scores)
    s = torch.where(torch.isnan(s), torch.full_like(s, float("-inf")), s)
    b = f64(band) if torch.is_tensor(band) else torch.full_like(s, float(band))
    b = torch.nan_to_num(b.expand_as(s).clone(), nan=0.0).clamp_min(0.0)
    fo = torch.zeros_like(s) if forced is None else f64(forced).expand_as(s)
    fo = torch.where(torch.isfinite(s) | (s > 0), fo, torch.zeros_like(fo))   # a non-candidate is never forced
    return torch.stack([s, b, fo], dim=1)


def index_set_select(ref, k: int, fill: int = -1):
    """The canonical top-``k`` selection of an :func:`index_set_ref` reference (forced candidates
    first, then the highest scores, equal scores to the lower index), int64 [rows, k], unused places
    ``fill`` (-1) at the end, the selected indices ascending."""
    torch = _torch()
    s, fo = ref[:, 0], ref[:, 2] > 0
    key = torch.where(fo, torch.full_like(s, float("inf")), s)
    rows, n = s.shape
    kk = min(int(k), n)
    order = key.sort(dim=-1, descending=True, stable=True).indices[:, :kk]
    take = torch.gather(key, 1, order) > float("-inf")
    big = torch.iinfo(torch.int64).max
    ids = torch.where(take, order, torch.full_like(order, big)).sort(dim=-1).values
    ids = torch.where(ids == big, torch.full_like(ids, int(fill)), ids)
    if kk < int(k):
        ids = torch.cat([ids, torch.full((rows, int(k) - kk), int(fill), dtype=ids.dtype)], dim=1)
    return ids


def index_set_violations(sel, ref, *, detail: bool = False):
    """Places of the int selection ``sel`` [rows, k] that break the set judgment against ``ref``
    [rows, 3, N] (module comment above). Returns the count, or ``(count, [per-row notes])`` with
    ``detail``."""
    torch = _torch()
    sel = sel.detach().cpu().to(torch.int64)
    ref = f64(ref).cpu()
    if sel.dim() > 2 and ref.dim() == sel.dim() + 1:
        # per-head selections [rows, heads, k] against [rows, heads, 3, N]: one judged row per (row, head)
        sel = sel.reshape(-1, sel.shape[-1])
        ref = ref.reshape(-1, ref.shape[-2], ref.shape[-1])
    if sel.dim() != 2 or ref.dim() != 3 or ref.shape[1] != INDEX_SET_PLANES or ref.shape[0] != sel.shape[0]:
        raise ValueError(f"index set {tuple(sel.shape)} vs reference {tuple(ref.shape)}: expected [rows, k] "
                         f"and [rows, {INDEX_SET_PLANES}, N]")
    rows, k = sel.shape
    n = ref.shape[2]
    bad, notes = 0, []
    for r in range(rows):
        row = sel[r]
        s, b, fo = ref[r, 0], ref[r, 1], ref[r, 2] > 0
        why = []
        valid = row >= 0
        nv = int(valid.sum())
        # 1. canonical: valid places first and ascending, then -1
        canon = bool(valid[:nv].all()) and bool((row[nv:] == -1).all())
        if not canon:
            c = int((~valid[:nv]).sum()) + int((row[nv:] != -1).sum())
            bad += max(c, 1)
            why.append("not canonical (selected indices ascending, then -1)")
        v = row[valid]
        if v.numel() > 1 and not bool((v[1:] > v[:-1]).all()):
            c = int((v[1:] <= v[:-1]).sum())
            bad += c
            why.append(f"{c} places not strictly ascending (duplicates or unsorted)")
        oob = v >= n
        if bool(oob.any()):
            bad += int(oob.sum())
            why.append(f"{int(oob.sum())} indices >= {n}")
        v = v[~oob].unique()
        cand = s > float("-inf")
        want = min(k, int(cand.sum()))
        if v.numel() != want:
            bad += abs(int(v.numel()) - want)
            why.append(f"{int(v.numel())} selected, expected min(k={k}, candidates={int(cand.sum())}) = {want}")
        inS = torch.zeros(n, dtype=torch.bool)
        inS[v] = True
        noncand = inS & ~cand
        if bool(noncand.any()):
            bad += int(noncand.sum())
            why.append(f"{int(noncand.sum())} selected indices are not candidates (past the length / masked)")
        miss_forced = fo & cand & ~inS
        if bool(miss_forced.any()):
            bad += int(miss_forced.sum())
            why.append(f"{int(miss_forced.sum())} forced candidates missing")
        free_in = inS & cand & ~fo
        free_out = ~inS & cand & ~fo
        if bool(free_in.any()) and bool(free_out.any()):
            lo = float((s[free_in] + b[free_in]).min())
            hi = float((s[free_out] - b[free_out]).max())
            if lo < hi:
                weak = int(((s + b) < hi)[free_in].sum())
                strong = int(((s - b) > lo)[free_out].sum())
                bad += weak + strong
                why.append(f"{weak} selected below / {strong} unselected above the k-th boundary beyond "
                           f"their bands (min selected s+b {lo:.6g} < max unselected s-b {hi:.6g})")
        if why:
            notes.append(f"row {r}: " + "; ".join(why))
    return (bad, notes) if detail else bad


def index_set_scores_err(scores, sel, ref) -> float:
    """``max_rel_err`` of a kernel's per-place scores ``scores`` [rows, k] (aligned with its selection
    ``sel``) against the float64 scores of the selected candidates (plane 0 of ``ref``); places with
    ``sel < 0`` and forced candidates are not compared (a kernel may write any marker there). The
    relative error's floor is the RMS of the compared reference scores, as in :func:`max_rel_err`."""
    torch = _torch()
    sel = sel.detach().cpu().to(torch.int64)
    ref = f64(ref).cpu()
    sc = f64(scores).cpu()
    if sel.dim() > 2 and ref.dim() == sel.dim() + 1 and sc.shape == sel.shape:
        # per-head selections [rows, heads, k] (see index_set_violations)
        sc, sel = sc.reshape(-1, sc.shape[-1]), sel.reshape(-1, sel.shape[-1])
        ref = ref.reshape(-1, ref.shape[-2], ref.shape[-1])
    if sc.shape != sel.shape:
        raise ValueError(f"scores {tuple(sc.shape)} vs selection {tuple(sel.shape)}")
    n = ref.shape[2]
    ok = (sel >= 0) & (sel < n)
    idx = sel.clamp(0, n - 1)
    rs = torch.gather(ref[:, 0], 1, idx)
    rf = torch.gather(ref[:, 2], 1, idx) > 0
    m = ok & ~rf & torch.isfinite(rs)
    if not bool(m.any()):
        return 0.0
    o, r = sc[m], rs[m]
    if not bool(torch.isfinite(o).all()):
        return float("inf")
    rms = r.pow(2).mean().sqrt().clamp_min(1e-30)
    return float(((o - r).abs() / (r.abs() + rms)).max())


# ---------------------------------------------------------------------------
# Packed KV-cache records (block layout: all tokens' data, then all tokens' scales)
# ---------------------------------------------------------------------------

def _fp8_bytes_to_f64(b, fmt: str):
    torch = _torch()
    return b.contiguous().view(_fp8_dtype(fmt)).to(torch.float64)


def _block_split(pages, data_bytes: int, scale_bytes: int):
    """``pages`` [..., bs, R] uint8 (one block per leading index, R >= data + scale bytes; any
    tail is padding) in the block layout: bytes ``[0, bs*data)`` are token t's data at
    ``t*data``, bytes ``[bs*data, bs*(data+scale))`` its scale at ``bs*data + t*scale``.
    Returns (data [..., bs, data_bytes], scale [..., bs, scale_bytes]) uint8."""
    bs = pages.shape[-2]
    flat = pages.reshape(*pages.shape[:-2], -1)
    need = bs * (data_bytes + scale_bytes)
    if flat.shape[-1] < need:
        raise ValueError(f"block of {flat.shape[-1]} bytes < {bs} x ({data_bytes} + {scale_bytes})")
    data = flat[..., : bs * data_bytes].reshape(*pages.shape[:-2], bs, data_bytes)
    scale = flat[..., bs * data_bytes: need].reshape(*pages.shape[:-2], bs, scale_bytes)
    return data, scale


def _block_join(data, scale, row_bytes: Optional[int] = None):
    """Inverse of :func:`_block_split`: per-block bytes back into [..., bs, row_bytes]."""
    torch = _torch()
    bs = data.shape[-2]
    flat = torch.cat([data.reshape(*data.shape[:-2], -1), scale.reshape(*scale.shape[:-2], -1)], -1)
    rb = int(row_bytes or (data.shape[-1] + scale.shape[-1]))
    pad = bs * rb - flat.shape[-1]
    if pad < 0:
        raise ValueError("row_bytes too small")
    if pad:
        flat = torch.cat([flat, torch.zeros(*flat.shape[:-1], pad, dtype=flat.dtype)], -1)
    return flat.reshape(*data.shape[:-2], bs, rb)


def _scale_bytes(n_scales: int) -> int:
    """UE8M0 scale bytes of a packed record: one per quant block, padded to a multiple of 8."""
    return -(-n_scales // 8) * 8


def ds_mla_decode(pages, *, nope: int = 448, rope: int = 64, quant_block: int = 64,
                  fmt: str = "fp8_e4m3fnuz", layout: str = "block"):
    """Packed MLA KV records -> float64 [..., bs, nope + rope].

    A record is ``nope`` fp8 bytes (``fmt``), ``rope`` bf16 values (2*rope bytes) and
    ceil(nope / quant_block) + pad UE8M0 scale bytes (2^(b - 127), one per ``quant_block`` nope
    values; e.g. 448 + 128 + 8 = 584 B). ``layout="block"``: ``pages`` [..., bs, R] hold the
    data of all ``bs`` tokens first, then their scales (vLLM's paged layout, the capture's
    ``kv_window`` pages); ``"token"``: [..., 584] records with each token's scales after its own
    data (what :func:`ds_mla_encode` returns). The fp8 format is the WRITER's: a cache written
    by one kernel in e4m3fnuz and another in e4m3 must be decoded with each writer's format."""
    torch = _torch()
    data_bytes = nope + 2 * rope
    n_sc = -(-nope // quant_block)
    sc_bytes = _scale_bytes(n_sc)
    if layout == "block":
        data, scale = _block_split(pages, data_bytes, sc_bytes)
    elif layout == "token":
        data, scale = pages[..., :data_bytes], pages[..., data_bytes:data_bytes + sc_bytes]
    else:
        raise ValueError(f"layout {layout!r}: 'block' or 'token'")
    q = _fp8_bytes_to_f64(data[..., :nope], fmt)
    s = torch.exp2(scale[..., :n_sc].to(torch.float64) - 127.0).repeat_interleave(quant_block, -1)[..., :nope]
    r = data[..., nope:data_bytes].contiguous().view(torch.bfloat16).to(torch.float64)
    return torch.cat([q * s, r], -1)


def ue8m0_quant(x, fmt: str, *, fp8_max: Optional[float] = None, amax_floor: float = 1e-4,
                group: Optional[int] = None):
    """Power-of-two (UE8M0) scaled fp8 quant of ``x`` [..., D] in groups of ``group`` (default
    D): scale = 2^ceil(log2(max(amax, floor) / fp8_max)) in fp32, q = fp8(clamp(x / scale)).
    Returns (q as float64 fp8 values, exponent [..., D/group] int64). ``fp8_max`` defaults to the
    format's maximum; some writers use a smaller one (e.g. 224 for e4m3fnuz)."""
    torch = _torch()
    mx = float(fp8_max if fp8_max is not None else FP8_MAX[fmt])
    xs = x.detach().to(torch.float32)
    g = int(group or xs.shape[-1])
    xg = xs.reshape(*xs.shape[:-1], -1, g)
    amax = xg.abs().amax(-1, keepdim=True).clamp_min(amax_floor)
    e = torch.ceil(torch.log2(amax * torch.full_like(amax, 1.0 / mx)))
    q = (xg * torch.exp2(-e)).clamp(-mx, mx).to(_fp8_dtype(fmt)).to(torch.float64)
    return q.reshape(xs.shape), e.squeeze(-1).to(torch.int64)


def ds_mla_encode(k, *, nope: int = 448, rope: int = 64, quant_block: int = 64,
                  fmt: str = "fp8_e4m3fnuz", fp8_max: Optional[float] = None,
                  amax_floor: float = 1e-4, quant_input_fmt: Optional[str] = "bf16"):
    """``k`` [..., nope + rope] -> uint8 records [..., 584] in the token layout (data, then
    scales; see :func:`ds_mla_decode`): nope quantized per ``quant_block`` with a UE8M0 scale
    (:func:`ue8m0_quant`, after rounding to ``quant_input_fmt``), the rope part stored as bf16,
    unused scale bytes 0. For a KV-write reference compare decoded values, or the bytes."""
    torch = _torch()
    kk = f64(k)
    xq = _round_fmt(kk[..., :nope], quant_input_fmt or None)
    n_sc = -(-nope // quant_block)
    pad_n = n_sc * quant_block - nope
    if pad_n:
        xq = torch.cat([xq, torch.zeros(*xq.shape[:-1], pad_n, dtype=xq.dtype)], -1)
    q, e = ue8m0_quant(xq, fmt, fp8_max=fp8_max, amax_floor=amax_floor, group=quant_block)
    qb = q[..., :nope].to(_fp8_dtype(fmt)).view(torch.uint8)
    rb = kk[..., nope:nope + rope].to(torch.bfloat16).contiguous().view(torch.uint8)
    sc_bytes = _scale_bytes(n_sc)
    sc = torch.zeros(*kk.shape[:-1], sc_bytes, dtype=torch.uint8)
    sc[..., :n_sc] = (e + 127).clamp(0, 255).to(torch.uint8)
    return torch.cat([qb, rb, sc], -1)


def fp8_rows_decode(pages, *, dim: int = 128, fmt: str = "fp8_e4m3", scale: str = "fp32",
                    layout: str = "block"):
    """Packed fp8 rows with one scale per row (an index-key cache: ``dim`` fp8 bytes + a 4-byte
    scale, 132 B for dim 128) -> (values float64 [..., bs, dim] = fp8 * scale, scale [..., bs]).
    ``layout="block"``: all rows' data then all rows' scales per block (vLLM's paged layout);
    ``"token"``: each row's scale after its data. ``scale="fp32"``: a float32 scale;
    ``"ue8m0x4"``: four packed UE8M0 bytes, the first one used. ``fmt`` is the writer's fp8."""
    torch = _torch()
    if layout == "block":
        data, sc = _block_split(pages, dim, 4)
    elif layout == "token":
        data, sc = pages[..., :dim], pages[..., dim:dim + 4]
    else:
        raise ValueError(f"layout {layout!r}: 'block' or 'token'")
    if scale == "fp32":
        s = sc.contiguous().view(torch.float32).to(torch.float64).squeeze(-1)
    elif scale == "ue8m0x4":
        s = torch.exp2(sc[..., 0].to(torch.float64) - 127.0)
    else:
        raise ValueError(f"scale {scale!r}: 'fp32' or 'ue8m0x4'")
    v = _fp8_bytes_to_f64(data, fmt)
    return v * s.unsqueeze(-1), s


# ---------------------------------------------------------------------------
# Pre-shuffled GEMM weights
# ---------------------------------------------------------------------------

def _shuffle_dims(w, layout):
    n, kdim = w.shape[-2], w.shape[-1]
    bn, ik = int(layout[0]), int(layout[1])
    bk = ik * 2
    kp = 16 // w.element_size()
    if n % bn or kdim % bk:
        raise ValueError(f"weight {tuple(w.shape)} not divisible by the ({bn}, {bk}) shuffle tile")
    return n, kdim, bn, bk, kp


def shuffle_bpreshuffle(w, layout: Sequence[int] = (16, 16)):
    """The B-preshuffle permutation (AITER ``shuffle_weight``, non-int4, no K pad) of ``w``
    [..., N, K] in pure torch: tiles of ``layout[0]`` rows x ``2*layout[1]`` bytes of K, packed in
    16-byte vectors. For tests and for producing a candidate's operand; the reference reads the
    inverse, :func:`unshuffle_bpreshuffle`."""
    n, kdim, bn, bk, kp = _shuffle_dims(w, layout)
    x = w.reshape(-1, n // bn, bn, kdim // bk, bk // kp, kp).permute(0, 1, 3, 4, 2, 5)
    return x.contiguous().reshape(w.shape)


def unshuffle_bpreshuffle(w, layout: Sequence[int] = (16, 16)):
    """Inverse of :func:`shuffle_bpreshuffle`: a pre-shuffled weight (stored [N, K], same dtype)
    back in the plain row-major [N, K] (nn.Linear) layout, so :func:`dequant_block` /
    :func:`fp8_block_linear` read it. A frozen layer whose loader pre-shuffles weights in place
    stores them shuffled with an unchanged shape and stride; the scale tensor is not shuffled."""
    n, kdim, bn, bk, kp = _shuffle_dims(w, layout)
    x = w.contiguous().reshape(-1, n // bn, kdim // bk, bk // kp, bn, kp).permute(0, 1, 4, 2, 3, 5)
    return x.contiguous().reshape(w.shape)


# ---------------------------------------------------------------------------
# Rotary embedding on the trailing dims (GPT-J interleaved pairs), compression, sparse index
# ---------------------------------------------------------------------------

def rope_tail(x, positions, cos_sin_cache, rope_dim: int, *, inverse: bool = False,
              is_neox: bool = False):
    """Rotary embedding on the LAST ``rope_dim`` values of x [T, ..., D] at ``positions`` [T],
    from the framework's ``cos_sin_cache`` [P, rope_dim] (cos half then sin half); the leading
    D - rope_dim values pass through. ``is_neox=False``: GPT-J interleaved pairs (x[2i], x[2i+1]);
    ``inverse``: rotate by -angle (undoes the forward rotation exactly in float64)."""
    torch = _torch()
    x = f64(x).cpu()
    pos = positions.detach().to(torch.int64).cpu().reshape(-1)
    cs = f64(cos_sin_cache).cpu()[pos]
    half = rope_dim // 2
    cos, sin = cs[:, :half], cs[:, half:rope_dim]
    if inverse:
        sin = -sin
    shape = [x.shape[0]] + [1] * (x.dim() - 2) + [half]
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    head, xr = x[..., : x.shape[-1] - rope_dim], x[..., x.shape[-1] - rope_dim:]
    if is_neox:
        a, b = xr[..., :half], xr[..., half:]
        out = torch.cat([a * cos - b * sin, b * cos + a * sin], -1)
    else:
        a, b = xr[..., 0::2], xr[..., 1::2]
        out = torch.stack([a * cos - b * sin, b * cos + a * sin], -1).flatten(-2)
    return torch.cat([head, out], -1)


def inverse_rope(o, positions, cos_sin_cache, rope_dim: int, *, is_neox: bool = False):
    """Undo the rotary embedding on the trailing ``rope_dim`` of an attention output (attention
    over rotated keys whose values are the keys returns rotated values); see :func:`rope_tail`."""
    return rope_tail(o, positions, cos_sin_cache, rope_dim, inverse=True, is_neox=is_neox)


def compress_pool(kv_rows, score_rows, *, ratio: int, overlap: bool = False):
    """Softmax-gated pooling of the last group of ``ratio`` positions (a KV compressor).

    ``kv_rows`` / ``score_rows`` [L, W]: the per-position state rows in position order ending at
    the group's last position (``L = ratio``, or ``2*ratio`` with ``overlap``; missing rows before
    position 0 may be passed as fewer rows: they are left-padded out). Without overlap W = D and
    out[d] = sum_t softmax_t(score[t, d]) * kv[t, d]. With ``overlap`` W = 2D: the previous
    group's rows contribute their first half [:D], the current group's rows their second half
    [D:], under one softmax over all 2*ratio rows. Returns [D] float64."""
    torch = _torch()
    kv, sc = f64(kv_rows), f64(score_rows)
    span = ratio * (2 if overlap else 1)
    if kv.shape[0] > span or sc.shape != kv.shape:
        raise ValueError(f"need <= {span} rows of equal shape, got {tuple(kv.shape)} / {tuple(sc.shape)}")
    miss = span - kv.shape[0]
    if miss:   # positions before 0: no row, masked out of the softmax
        kv = torch.cat([torch.zeros(miss, kv.shape[-1], dtype=kv.dtype), kv], 0)
        sc = torch.cat([torch.full((miss, sc.shape[-1]), float("-inf"), dtype=sc.dtype), sc], 0)
    if overlap:
        d = kv.shape[-1] // 2
        kv = torch.cat([kv[:ratio, :d], kv[ratio:, d:]], 0)
        sc = torch.cat([sc[:ratio, :d], sc[ratio:, d:]], 0)
    w = sc.softmax(0)
    return (w * kv).sum(0)


RELU_NAN = ("propagate", "maxnum")


def indexer_scores(q, k, weights, *, k_scale=None, relu_nan: str = "propagate"):
    """Sparse-index logits of one query against N keys: ``sum_h relu(q_h . k_n) * w_h`` (times
    ``k_scale[n]`` when the keys are stored unscaled). q [H, D], k [N, D], weights [H] (any
    per-head scales folded in). Returns [N] float64.

    ``relu_nan``: what the kernel's relu does with a NaN dot product (a key whose fp8 bytes decode
    to NaN, e.g. e4m3fn bytes read as e4m3fnuz: 0x80 = -0.0 in e4m3fn is NaN in e4m3fnuz).
    ``"propagate"`` = torch.relu (NaN stays NaN, the logit is NaN); ``"maxnum"`` = a kernel whose
    relu is ``max(x, 0)`` lowered to the IEEE maxNum instruction (Triton ``tl.maximum`` with the
    default ``propagate_nan=NONE`` on AMD/NVIDIA: max(NaN, 0) = 0), so every head of that key
    contributes 0 and the logit is a finite 0 (times its scale). Read the deployed kernel to
    choose; it decides where such keys rank in the top-k."""
    torch = _torch()
    if relu_nan not in RELU_NAN:
        raise ValueError(f"relu_nan {relu_nan!r}: one of {RELU_NAN}")
    d = f64(k) @ f64(q).t()
    if relu_nan == "maxnum":
        d = torch.nan_to_num(d, nan=0.0, posinf=float("inf"), neginf=float("-inf"))
    s = torch.relu(d) @ f64(weights)
    return s * f64(k_scale) if k_scale is not None else s


def grouped_linear(x, w, groups: int):
    """Block-diagonal (grouped) projection: x [T, G*Din] split into ``groups`` slices, slice g
    times W_g^T with ``w`` [G*R, Din] (rows of group g contiguous) or [G, R, Din].
    Returns [T, G*R] float64."""
    xg = f64(x).reshape(x.shape[0], groups, -1)
    wg = f64(w).reshape(groups, -1, xg.shape[-1])
    return _einsum("tgd,grd->tgr", xg, wg).reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Template switches bound to stages.json (fit-params, V2)
# ---------------------------------------------------------------------------

# Every (stage id, key) read through a TemplateParams since the last reset_template_reads(), across instances:
# contract_stage.py fit-params / check-refs read it to learn which template switches the reference models.
_TEMPLATE_READS = set()
_MISSING = object()


class Unsupported(Exception):
    """Raised by a reference for a template switch value it does not model (fit-params records the candidate
    ``unsupported_by_reference``; it is never a reason to pick another value)."""

    def __init__(self, sid, key, value):
        super().__init__(f"stage {sid}: the reference does not model {key}={value!r}")
        self.sid, self.key, self.value = sid, key, value


class TemplateParams:
    """The op_params of every stage with a ``template`` in stages.json, read by ``ref_stages.py``:

        _OP = L.TemplateParams(_STAGES)
        TILE, SEGMENTS = _OP("attn", "tile"), _OP("attn", "segments")
        ... L.round_to(L.allreduce(parts), "bf16", _OP.allreduce_round("o_proj_ar"))

    so a reference computes with the switch values stages.json holds (``template.op_params``; the stage's
    ``allreduce.round`` for ``"@allreduce.round"``) instead of literals. Reads are recorded (``reads`` and
    :func:`template_reads`): ``contract_stage.py fit-params`` varies exactly the keys a reference read, and
    check-refs warns about template stages whose candidate switches were never read."""

    AR_KEY = "@allreduce.round"
    AR_ORDER_KEY = "@allreduce.order"

    def __init__(self, stages_doc):
        lst = stages_doc.get("stages", []) if isinstance(stages_doc, dict) else list(stages_doc or [])
        self._p, self._ar = {}, {}
        self._ord, self._tp = {}, {}         # W8: allreduce.order of the stages with allreduce.round; their tp
        for st in lst:
            if not isinstance(st, dict) or not st.get("id"):
                continue
            t = st.get("template")
            if isinstance(t, dict):
                self._p[st["id"]] = dict(t.get("op_params") or {})
            ar = st.get("allreduce")
            if isinstance(ar, dict) and "round" in ar:
                self._ar[st["id"]] = ar["round"]
                if "order" in ar:
                    self._ord[st["id"]] = ar["order"]
                self._tp[st["id"]] = st.get("tp")
        self.reads = set()

    def _note(self, sid, key):
        self.reads.add((sid, key))
        _TEMPLATE_READS.add((sid, key))

    def __call__(self, sid, key, default=_MISSING):
        """``stages.json`` stage ``sid``'s ``template.op_params[key]`` (``default`` when absent, else KeyError)."""
        self._note(sid, key)
        p = self._p.get(sid)
        if p is None or key not in p:
            if default is not _MISSING:
                return default
            raise KeyError(f"stages.json stage {sid!r} has no template.op_params[{key!r}]"
                           + ("" if p is not None else " (no template)"))
        return p[key]

    def allreduce_round(self, sid, default=_MISSING):
        """Stage ``sid``'s ``allreduce.round`` ("rne" / "trunc"): how the deployed all-reduce rounds its sum."""
        self._note(sid, self.AR_KEY)
        if sid not in self._ar:
            if default is not _MISSING:
                return default
            raise KeyError(f"stages.json stage {sid!r} has no allreduce.round")
        return self._ar[sid]

    def allreduce_order(self, sid, default="exact"):
        """W8: stage ``sid``'s ``allreduce.order`` -- the deployed all-reduce's fp32 summation order
        (:data:`AR_ORDERS`, or a size bucket of them); ``default`` (``"exact"``: the float64 sum) when absent.
        Recorded as ``(sid, "@allreduce.order")``."""
        self._note(sid, self.AR_ORDER_KEY)
        return self._ord.get(sid, default)

    def stages(self):
        return sorted(self._p)


def template_reads():
    """The (stage id, key) pairs read through any TemplateParams since the last :func:`reset_template_reads`."""
    return set(_TEMPLATE_READS)


def reset_template_reads():
    _TEMPLATE_READS.clear()


# ---------------------------------------------------------------------------
# The TP all-reduce output rounding bound to stages.json (W4.3)
# ---------------------------------------------------------------------------

# :func:`allreduce` marks its result with AR_MARK; :func:`round_to` of a marked tensor to bf16 rounds with the
# current stage's ``allreduce.round`` and tags its result with AR_TAP = (stage id, the unrounded sum).
AR_MARK = "_mk_allreduce"
AR_TAP = "_mk_ar_tap"
# :func:`allreduce` also tags its result with AR_SCALE = per element (max |partial|, min nonzero |partial|), a
# record for :func:`ar_round_agreement` (which elements of the sum can carry rounding information).
AR_SCALE = "_mk_ar_scale"
_AR_CTX = []                    # (TemplateParams of the runner's stages.json, check stage ids or None): ar_context
_AR_NOTES = {"literal_differs": {}, "unresolved": 0}


def _set_attr(t, name, value):
    try:
        setattr(t, name, value)
    except (AttributeError, TypeError):  # not a tensor (a reference passing a plain number): no binding
        pass


def _version(t):
    """``t``'s in-place version counter; None when it has none (not a tensor; an inference-mode tensor)."""
    try:
        return int(t._version)
    except Exception:  # noqa: BLE001
        return None


def _mark_allreduce(t):
    """AR_MARK = the version counter at :func:`allreduce`'s return (``-1``: no counter, e.g. inference mode)."""
    v = _version(t)
    _set_attr(t, AR_MARK, -1 if v is None else v)


def _ar_marked(t):
    """``t`` is an :func:`allreduce` result not modified in place since (its version counter unchanged; a tensor
    without a counter cannot tell and counts as unmodified)."""
    m = getattr(t, AR_MARK, None)
    if m is None or isinstance(m, bool):
        return False
    return m == -1 or m == _version(t)


def _ar_stages_of(doc):
    """``TemplateParams(doc)`` when ``doc`` is a stages.json document (dict with ``stages`` or a list), else None."""
    if isinstance(doc, dict) and isinstance(doc.get("stages"), list) or isinstance(doc, list):
        return TemplateParams(doc)
    return None


def _stage_ids_of(doc):
    """Every stage id of a stages.json document (the stage function names a ``ref_stages.py`` may define)."""
    lst = doc.get("stages", []) if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
    return {st["id"] for st in lst if isinstance(st, dict) and isinstance(st.get("id"), str) and st["id"]}


@contextlib.contextmanager
def ar_context(stages_doc, stage_ids=None):
    """The runner's stage context for :func:`round_to`'s all-reduce binding while a check (``stage_ids``: the
    stages it covers) or LAYER (``None``: every stage) runs: ``contract_stage.py`` check-refs / calibrate and
    fit-params set it with the stages.json they judge (fit-params: the candidate's). Only the fallback of
    :func:`ar_stage_of` uses it."""
    _AR_CTX.append((_ar_stages_of(stages_doc), None if stage_ids is None else list(stage_ids)))
    try:
        yield
    finally:
        _AR_CTX.pop()


def ar_stage_of(frame=None):
    """``(stage id, TemplateParams)`` of the stage whose all-reduce output is being rounded, or None.

    1. The calling frames, innermost first: the first function named like ANY stage of its module's ``_STAGES``
       (every drafted ``ref_stages.py`` loads ``_STAGES`` from the stages.json next to it and names each stage
       function ``def <stage id>``; finish's draft_diff relies on the same convention) is the current stage: the
       walk stops there. That stage with ``allreduce.round`` -> it; without (an all-reduce result handed on to a
       downstream stage, e.g. ``def post_norm(x): return L.round_to(x, "bf16")``) -> None, never the fallback.
       The stages.json read is the module's own, so a stage task dir's copy, a fit-params candidate copy and the
       Contract each round with their own stages.json, with or without a runner.
    2. Only when no frame is a stage function (the round sits inline in LAYER / a check / a helper the runner
       calls): the runner's :func:`ar_context`, exactly one stage with ``allreduce.round`` among the stages of the
       check being run (LAYER: among every stage). Two or more is ambiguous: None.
    None -> :func:`round_to` keeps the literal (counted in :func:`ar_notes` ``unresolved``)."""
    got = _enclosing_stage(frame if frame is not None else sys._getframe(1))
    if got is not None:
        return got if got[0] in got[1]._ar else None
    if _AR_CTX:
        op, ids = _AR_CTX[-1]
        if op is not None:
            cand = [s for s in (op._ar if ids is None else ids) if s in op._ar]
            cand = list(dict.fromkeys(cand))
            if len(cand) == 1:
                return cand[0], op
    return None


def _ar_bind(literal):
    """``(sid, mode)`` for :func:`round_to` (the read recorded through TemplateParams), or None (literal)."""
    got = ar_stage_of(sys._getframe(2))
    if got is None:
        _AR_NOTES["unresolved"] += 1
        return None
    sid, op = got
    mode = op.allreduce_round(sid)
    if mode != literal:
        _AR_NOTES["literal_differs"][sid] = (literal, mode)
    return sid, mode


def ar_notes():
    """What the binding did since :func:`reset_ar_notes`: ``literal_differs`` {sid: (literal, stages.json mode)}
    (the reference wrote another rounding than stages.json holds; stages.json was used) and ``unresolved`` (rounds
    of an all-reduce result no all-reduce stage was found for -- none, an ambiguous one, or the enclosing
    stage function is not an all-reduce stage; the literal was used)."""
    return {"literal_differs": dict(_AR_NOTES["literal_differs"]), "unresolved": _AR_NOTES["unresolved"]}


def reset_ar_notes():
    _AR_NOTES["literal_differs"].clear()
    _AR_NOTES["unresolved"] = 0


def ar_round_agreement(captured, total, fmt: str = "bf16", scale=None):
    """Per element of a captured all-reduce output: does it equal ``total`` (the unrounded float64 sum, the
    :data:`AR_TAP` of the reference) truncated to ``fmt``, rounded to nearest even, both (the two agree there) or
    neither (model error beyond the rounding)? ``{elements, both, trunc_only, rne_only, neither, bias_n, bias_sum,
    ...}``, or None when the output is not stored in ``fmt`` (bf16 only) or the shapes differ. Both roundings come
    from the one ``total``.

    ``bias_sum`` / ``bias_n``: the sum and count over the elements of ``sign(captured) * (captured - total) / ulp``,
    ``ulp`` the output format's at the captured value's exponent: the signed deviation in the magnitude direction,
    in output ulps (the direction from the capture, which the reference's own error does not move). Left out: zeros
    and non-finite values; sums exactly representable in ``fmt`` and ties of the two roundings (both carry no
    rounding information, and a sum of a few bf16 partials lands on them often enough to skew the mean); and, with
    ``scale`` (``(max |partial|, min nonzero |partial|)`` per element, :data:`AR_SCALE` of ``total`` when not
    given), the sums whose partials make them coarse at the output ulp, counted in ``bias_coarse``: a sum that
    cancels below its largest partial's binade (``ulp(max) > ulp``), or whose smallest partial's ulp is at least
    half the output ulp (``2 * ulp(min) >= ulp``: the bf16 partials then put the sum only on the output grid or
    half-way). Those are exactly representable or ties when the reference matches the partials; a reference error
    of a fraction of a partial ulp hides that (it is a fraction of an output ulp or more there), and they would pull
    the trunc mean toward zero. Its mean ``m`` gives the reference bias each rounding implies
    (``contract_stage.ar_decide``): trunc(x) is rne(x - 0.5 ulp) bit for bit, so the counts alone cannot tell a
    trunc capture from an rne capture against a reference biased by 0.5 ulp. ``bias_lo_*`` / ``bias_hi_*``: the
    same over the captured values with mantissa in [1, 1.5) / [1.5, 2) (``*_mant_sum``: their mantissas' sum): a
    reference off by a relative factor is off by more ulps in the upper half, a difference no rounding produces."""
    torch = _torch()
    if fmt != "bf16" or not torch.is_tensor(captured) or captured.dtype != torch.bfloat16 \
            or not torch.is_tensor(total) or tuple(captured.shape) != tuple(total.shape):
        return None
    if scale is None:
        scale = getattr(total, AR_SCALE, None)
    c = captured.detach().cpu().to(torch.float64).reshape(-1)
    tot = f64(total).detach().cpu().reshape(-1)
    tt, rr = _round_mode(tot, fmt, "trunc"), _round_mode(tot, fmt, "rne")
    et = c == tt
    er = c == rr
    def ulp_of(x):                       # bf16: 8 significant bits (x = mant * 2**e, 0.5 <= |mant| < 1), min subnormal
        _, e = torch.frexp(torch.where(torch.isfinite(x) & (x != 0), x, torch.ones_like(x)))
        return torch.pow(2.0, (e.to(torch.float64) - 8).clamp(min=-133))
    tie = (2 * (tot - tt).abs() == ulp_of(tt)) & (tt != 0)            # half-way, whichever way rne goes
    keep = torch.isfinite(c) & torch.isfinite(tot) & (c != 0) & (tot != 0) & (tt != tot) & ~tie
    ulp = ulp_of(c)
    coarse = torch.zeros_like(keep)
    if isinstance(scale, (tuple, list)) and len(scale) == 2 \
            and all(torch.is_tensor(t) and tuple(t.shape) == tuple(total.shape) for t in scale):
        big, small = (f64(t).detach().cpu().reshape(-1).abs() for t in scale)
        coarse = keep & ((torch.isfinite(big) & (ulp_of(big) > ulp))
                         | (torch.isfinite(small) & (2 * ulp_of(small) >= ulp)))
        keep = keep & ~coarse
    dev = torch.where(keep, torch.sign(c) * (c - tot) / ulp, torch.zeros_like(c))
    mant = torch.where(keep, c.abs() / (128 * ulp), torch.zeros_like(c))  # [1, 2)
    lo = keep & (mant < 1.5)                                          # mantissa [1, 1.5) vs [1.5, 2)
    hi = keep & ~lo
    return {"elements": int(c.numel()), "both": int((et & er).sum()), "trunc_only": int((et & ~er).sum()),
            "rne_only": int((er & ~et).sum()), "neither": int((~et & ~er).sum()),
            "bias_n": int(keep.sum()), "bias_sum": float(dev.sum()), "bias_coarse": int(coarse.sum()),
            "bias_lo_n": int(lo.sum()), "bias_lo_sum": float(dev[lo].sum()), "bias_lo_mant_sum": float(mant[lo].sum()),
            "bias_hi_n": int(hi.sum()), "bias_hi_sum": float(dev[hi].sum()), "bias_hi_mant_sum": float(mant[hi].sum())}


# ---------------------------------------------------------------------------
# The TP all-reduce summation order bound to stages.json (W8)
# ---------------------------------------------------------------------------

# ``stages.json allreduce.order`` (absent = "exact"): the order the deployed all-reduce adds the ranks' partials
# in fp32 before rounding (see contract_stage.AR_ORDER_KEY and the linear / moe_experts templates):
#   exact       the float64 sum, no order (every Contract before W8; the default)
#   rank_asc    p0 + p1 + ... + p(n-1), left to right, the same on every rank (aiter 0.1.29 every path; the 1stage
#               kernel of older aiter; mk_runtime allreduce_sum)
#   self_first  rank r adds p_r, p_(r+1), ... (mod n): rank dependent (older aiter LL / LL128 kernels)
#   owner_first element e of the flattened tensor starts at its reduce-scatter owner o = min((e // pack) // part,
#               n - 1), pack = 16 bytes of the output dtype, part = (numel // pack) // n (part 0: the last rank owns
#               everything), then o + 1, ... (mod n): the same on every rank (older aiter 2stage kernel)
# or a size bucket {"bytes<=N": order, ..., "else": order} (units bytes / numel of the AR output, or rows as
# "<=N"; one unit per bucket, thresholds strictly increasing in order, "else" required).
AR_ORDER_KEY = TemplateParams.AR_ORDER_KEY
AR_ORDERS = ("exact", "rank_asc", "self_first", "owner_first")
AR_PACK_BYTES = 16
# :func:`allreduce` with an order bound: the partials as summed (position = rank index)
AR_PARTS = "_mk_ar_parts"
# :func:`round_to` of a self_first stage: {rank: that rank's rounded result} (each with its own AR_TAP)
AR_RANKED = "_mk_ar_ranked"
_FMT_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}


def _bucket_key(k):
    """``(unit, inclusive, threshold)`` of a bucket key (``bytes<=N``, ``numel<N``, ``<=N`` = rows ...)."""
    import re
    m = re.fullmatch(r"\s*(bytes|numel|rows)?\s*(<=|<)\s*(\d+)\s*", str(k))
    if not m:
        raise ValueError(f"bucket key {k!r}: 'bytes<=N', 'bytes<N', 'numel<=N', 'numel<N', '<=N' / '<N' (rows) or "
                         "'else'")
    return (m.group(1) or "rows"), m.group(2) == "<=", int(m.group(3))


def parse_order(value):
    """``value`` (``allreduce.order``) checked: a base order string, or ``(unit, [(inclusive, N, order)], else)``
    for a bucket. ValueError when malformed (an unknown order, a mixed-unit / non-increasing bucket, no ``else``)."""
    if isinstance(value, str):
        if value not in AR_ORDERS:
            raise ValueError(f"order {value!r}: one of {AR_ORDERS} or a size bucket")
        return value
    if not isinstance(value, dict) or not value:
        raise ValueError(f"order {value!r}: one of {AR_ORDERS} or a size bucket dict")
    if "else" not in value:
        raise ValueError(f"order bucket {value!r} has no 'else'")
    rows, unit, last = [], None, None
    for k, v in value.items():
        if v not in AR_ORDERS:
            raise ValueError(f"order bucket {k!r}: {v!r} is not one of {AR_ORDERS}")
        if k == "else":
            continue
        u, inc, n = _bucket_key(k)
        if unit is not None and u != unit:
            raise ValueError(f"order bucket {value!r} mixes units {unit} and {u}")
        edge = (n, 1 if inc else 0)
        if last is not None and edge <= last:
            raise ValueError(f"order bucket {value!r}: thresholds must be strictly increasing")
        unit, last = u, edge
        rows.append((inc, n, v))
    if not rows:
        raise ValueError(f"order bucket {value!r} has only 'else' (write the order as a string)")
    return unit, rows, value["else"]


def canon_order(value):
    """``value`` with a bucket whose orders are all equal written as that one string (else unchanged)."""
    p = parse_order(value)
    if isinstance(p, str):
        return p
    vals = {v for _i, _n, v in p[1]} | {p[2]}
    return vals.pop() if len(vals) == 1 else value


def resolve_order(value, shape, fmt="bf16"):
    """The base order ``value`` (a string or a bucket) gives an all-reduce output of ``shape`` stored in ``fmt``:
    bytes = numel * the format's size, rows = numel // the last dim."""
    p = parse_order(value)
    if isinstance(p, str):
        return p
    unit, rows, other = p
    numel = int(math.prod(int(x) for x in shape))
    if unit == "bytes":
        size = numel * _FMT_BYTES.get(fmt, 2)
    elif unit == "numel":
        size = numel
    else:
        size = numel // max(1, int(shape[-1])) if len(shape) else numel
    for inc, n, v in rows:
        if size < n or (inc and size == n):
            return v
    return other


def _owner_index(numel, n, pack):
    """Per flattened element its 2stage reduce-scatter owner (a LongTensor)."""
    torch = _torch()
    part = (numel // pack) // n
    e = torch.arange(numel)
    if part == 0:
        return torch.full((numel,), n - 1, dtype=torch.long)
    return torch.clamp((e // pack) // part, max=n - 1)


def allreduce_seq(parts, order, rank=0, *, pack=8):
    """The fp32 sum of ``parts`` (each exactly fp32-representable) that ``rank`` computes under base ``order``
    (``rank_asc`` / ``self_first`` / ``owner_first``): one IEEE fp32 add per step, no FMA -- the order the probe
    ``w4/probe_ar_round.py simulate_acc`` measures the native all-reduce with. Returns float64 (exact copy of the
    fp32 sums), shaped like the partials. ``pack``: elements per 16-byte pack (owner_first)."""
    torch = _torch()
    n = len(parts)
    flat = torch.stack([f64(p).reshape(-1).to(torch.float32) for p in parts])
    shape = tuple(parts[0].shape)
    if order == "rank_asc":
        idx = list(range(n))
    elif order == "self_first":
        idx = [(int(rank) + i) % n for i in range(n)]
    elif order == "owner_first":
        own = _owner_index(flat.shape[1], n, pack)
        cols = torch.arange(flat.shape[1])
        acc = flat[own, cols].clone()
        for i in range(1, n):
            acc = acc + flat[(own + i) % n, cols]
        return acc.to(torch.float64).reshape(shape)
    else:
        raise ValueError(f"order {order!r}: rank_asc, self_first or owner_first")
    acc = flat[idx[0]].clone()
    for k in idx[1:]:
        acc = acc + flat[k]
    return acc.to(torch.float64).reshape(shape)


def _ar_order_wanted():
    """:func:`allreduce` is inside an all-reduce stage whose stages.json states a non-``exact`` order (a peek:
    no read is recorded, so a Contract without ``allreduce.order`` reads exactly what it read before W8)."""
    got = ar_stage_of(sys._getframe(2))
    if got is None:
        return False
    sid, op = got
    v = op._ord.get(sid)
    return v is not None and v != "exact"


def _ar_ordered(t, sid, fmt, bound):
    """:func:`round_to`'s order path: None when stage ``sid`` states no order (or ``exact``: the float64 sum),
    else the fp32-ordered sum of ``t``'s partials rounded with ``bound`` (self_first: rank 0's, with
    :data:`AR_RANKED`). :class:`Unsupported` for a value it cannot model."""
    got = ar_stage_of(sys._getframe(2))
    if got is None or got[0] != sid or sid not in got[1]._ord:
        return None
    op = got[1]
    value = op.allreduce_order(sid)
    torch = _torch()
    try:
        order = resolve_order(value, tuple(t.shape), fmt)
    except ValueError:
        raise Unsupported(sid, AR_ORDER_KEY, value) from None
    if order == "exact":
        return None
    parts = getattr(t, AR_PARTS, None)
    tp = op._tp.get(sid)
    if not isinstance(parts, list) or not parts or len(parts) < 2 \
            or not (isinstance(tp, int) and not isinstance(tp, bool) and tp > 1) or len(parts) != tp:
        # the partials are not the stage's ranks' (or the stage states no int tp > 1, so the count cannot be
        # checked, and self_first / owner_first depend on it)
        raise Unsupported(sid, AR_ORDER_KEY, value)
    for p in parts:
        if not torch.equal(p.to(torch.float32).to(torch.float64), p):
            raise Unsupported(sid, AR_ORDER_KEY, value)   # an fp32 order of non-fp32 partials is not defined
    pack = AR_PACK_BYTES // _FMT_BYTES.get(fmt, 2)
    if order == "owner_first" and t.numel() % pack:
        raise Unsupported(sid, AR_ORDER_KEY, value)       # aiter's 2stage kernel moves whole 16-byte packs
    scale = getattr(t, AR_SCALE, None)

    def one(rank):
        acc = allreduce_seq(parts, order, rank, pack=pack)
        if scale is not None:
            _set_attr(acc, AR_SCALE, scale)
        out = _round_mode(acc, fmt, bound)
        _set_attr(out, AR_TAP, (sid, acc))
        return out

    first = one(0)
    if order == "self_first":
        _set_attr(first, AR_RANKED, {0: first, **{r: one(r) for r in range(1, len(parts))}})
    return first


def ar_rank_view(t, rank):
    """``t`` as rank ``rank`` sees it: the rank's own result of a ``self_first`` all-reduce reference
    (:data:`AR_RANKED`), else ``t`` itself (every other reference: an identity)."""
    m = getattr(t, AR_RANKED, None)
    if isinstance(m, dict):
        try:
            return m.get(int(rank), t)
        except (TypeError, ValueError):
            return t
    return t


if __name__ == "__main__":
    b = compose(rmsnorm_bound(4096, "bf16"), gemm_bound(4096, "bf16", "bf16"))
    print(b.as_tol())
