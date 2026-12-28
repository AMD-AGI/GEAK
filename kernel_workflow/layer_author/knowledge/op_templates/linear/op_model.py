"""op template ``linear`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage
spec and tolerance, a random weight (bf16, or fp8 quantised per block with its fp32 scales, in the
layout the shape names), the float64 reference (``ref_stage_lib.linear`` / ``fp8_block_linear``
with the backend's activation quant steps and bias point, then the port split or the gated
activation at the backend's rounding points) and ``native``, a vectorised torch implementation of
the same backend arithmetic that serves as the baseline leg and the speed denominator.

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
FP8_MAX = {"fp8_e4m3fnuz": 240.0, "fp8_e4m3": 448.0}
# The epilogue keys of a shape without one (the bench states the fact, as a backend table does).
NO_EPI = {"epilogue": ""}
# The activation's sensitivity to a relative change of its gate / up inputs, normalised the way
# max_rel_err normalises (by |out| + rms(out)), on the bench's gate / up scale: an input rounding
# that lands on a neighbouring bf16 value moves the output by at most this many of its relative
# size (g and u both moved: the sum of the two sensitivities). $SCR/linear/check_op_model.py measures
# it on every non-exact epilogue shape's cases: largest 2.02 (silu, outlier context), 1.91 (gelu_tanh).
KAPPA = 2.5

# Each entry is one verified configuration: ``k`` / ``n`` / widths / layout / port kinds shape the
# task, ``op_params`` (completed by :func:`op_params` with the strides of the layout) is what the
# backend does. ``from_test_model`` marks the shapes taken from the model the workflow is developed
# on; a template needs at least two that are not, so that passing is evidence of generality rather
# than of fitting one checkpoint.
#
# ``contexts`` are not sequence lengths here (a GEMV has no context): each is one input distribution,
# see ``make_inputs`` -- 1 plain, 2 outlier channels (one group's scale set by one element), 3 small.
# ``row_pad``: weight elements of padding per row (vLLM's ROCm fp8 padding adds 256 bytes);
# ``scale_major``: "row" ([NB, KB] contiguous) or "col" (the transposed view of a [KB, NB] buffer).
# ``outputs``: the output ports in N order, ``(name, n)`` for [rows, n] or ``(name, heads, dim)``
# (default one ``("out", n)``); ``n`` is the total of their columns. With an ``epilogue`` the weight
# has 2 n rows (gate and up) and the one output n columns.
# ``exact``: weights and activations on an integer grid (times powers of two) that fp32 sums hold
# exactly, so both sides round identical gate / up values (see ``make_inputs``).
SHAPES = {
    "fp8blk_n3392_k4096_padded": {
        "why": "fp8 block-scaled weight with dynamic per-128 fp8 activation quant (fp32 scale, max 240, both "
               "steps divisions -- what the table said aiter's HIP quant does until V14; the real kernel is "
               "mul_recip / mul_recip, so this shape keeps div / div as a bench axis), padded weight rows, N "
               "not a multiple of the block, hand-off in and out",
        "from_test_model": True,
        "k": 4096, "n": 3392, "widths": [1], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 256, "scale_major": "row", "kinds": {"x": "handoff", "out": "handoff"},
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "div", "act_max": 240.0, **NO_EPI},
    },
    "fp8blk_ue8m0_colscale_k7168_n2048_w2": {
        "why": "power-of-two (ue8m0) activation scales (the Triton quant: reciprocal scale, divided "
               "quotient), a column-major block-scale buffer, contiguous weight, layer input, width 2",
        "from_test_model": False,
        "k": 7168, "n": 2048, "widths": [2], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 0, "scale_major": "col", "kinds": {"x": "layer_input", "out": "handoff"},
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "ue8m0", "act_eps": 1e-10,
                      "act_scale_op": "mul_recip", "act_q_op": "div", "act_max": 240.0, **NO_EPI},
    },
    "bf16_bias_k2880_n2560_w4": {
        "why": "bf16 weight with a bias added in the fp32 epilogue (a skinny-GEMM kernel), K with a "
               "512-column tail, width 4, layer output",
        "from_test_model": False,
        "k": 2880, "n": 2560, "widths": [4], "contexts": [1, 2, 3], "bias": True,
        "row_pad": 0, "scale_major": None, "kinds": {"x": "handoff", "out": "layer_output"},
        "op_params": {"weight_fmt": "bf16", "w_preshuffle": False, "bias_fmt": "", **NO_EPI},
    },
    "fp8blk_bias_after_k1408_n1024_w3": {
        "why": "fp8 block-scaled with activation quant (the C quant's op order: divided scale, reciprocal "
               "quotient; with the format's max 240 -- the C op's own 224 is the cop224 shapes') and a "
               "bias added to the already-rounded bf16 output (vLLM's block-fp8 apply), K with a tail, "
               "odd width 3",
        "from_test_model": False,
        "k": 1408, "n": 1024, "widths": [3], "contexts": [1, 2, 3], "bias": True,
        "row_pad": 64, "scale_major": "row", "kinds": {"x": "handoff", "out": "handoff"},
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "mul_recip", "act_max": 240.0, "bias_fmt": "bf16",
                      **NO_EPI},
    },
    "fp8w_bf16a_blk64_k2048_n512": {
        "why": "fp8 weight-only (no activation quant), 64 x 128 blocks: the activation stays bf16",
        "from_test_model": False,
        "k": 2048, "n": 512, "widths": [1], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 0, "scale_major": "row", "kinds": {"x": "handoff", "out": "handoff"},
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 64, "k": 128},
                      "act_fmt": "", "act_group": 0, "act_scale": "", "act_eps": 0.0, **NO_EPI},
    },
    # --- V3: several output ports split along N ----------------------------------------------------
    "fp8blk_3out_heads_q9x72_k3x72_v3x40_k1536_w2": {
        "why": "V3: one fp8 block-scaled GEMV split into three [rows, heads, dim] ports (a fused qkv "
               "projection cut at the ports, GQA 3:1, v head dim different from q / k): head tiles, a "
               "port boundary (648) off the 16-column grid, head dims (72, 40) that are not multiples of "
               "16 (masked last chunk), a layer-output port next to hand-off ones, padded rows, width 2",
        "from_test_model": False,
        "k": 1536, "n": 984, "widths": [2], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 128, "scale_major": "row",
        "outputs": [("q", 9, 72), ("k", 3, 72), ("v", 3, 40)],
        "kinds": {"x": "handoff", "q": "handoff", "k": "handoff", "v": "layer_output"},
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "div", "act_max": 240.0, **NO_EPI},
    },
    "bf16_2out_qa1536_kva576_k2304_w2": {
        "why": "V3: a bf16 GEMV split into two [rows, n] ports of 1536 and 576 columns (an MLA-style "
               "q_a | kv_a down projection), 16-column tiles on both sides of the boundary, K with a "
               "256 tail, padded bf16 rows, width 2",
        "from_test_model": False,
        "k": 2304, "n": 2112, "widths": [2], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 32, "scale_major": None,
        "outputs": [("q_a", 1536), ("kv_a", 576)],
        "kinds": {"x": "handoff", "q_a": "handoff", "kv_a": "handoff"},
        "op_params": {"weight_fmt": "bf16", "w_preshuffle": False, **NO_EPI},
    },
    # --- V4: a gated activation after a merged gate | up projection --------------------------------
    "fp8blk_silu_concat_i1024_k2048": {
        "why": "V4: fp8 block-scaled merged gate | up (concat rows, MergedColumnParallelLinear) with the "
               "C activation quant, followed by SiluAndMul as Inductor runs it (bf16 gate_up in, one "
               "rounding of silu(g) * u); the output is the activated [rows, I]",
        "from_test_model": False,
        "k": 2048, "n": 1024, "widths": [1], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 0, "scale_major": "row", "kinds": {"x": "handoff", "act": "handoff"},
        "outputs": [("act", 1024)],
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "mul_recip", "act_max": 240.0, "epilogue": "silu_mul",
                      "gate_up_layout": "concat", "epi_in_fmt": "bf16", "epi_act_fmt": ""},
    },
    "bf16_gelutanh_interleaved_i768_k1536_w3": {
        "why": "V4: bf16 gate | up with interleaved rows (g0, u0, g1, ...) followed by vLLM's C++ "
               "gelu_tanh_and_mul (bf16 gate_up in, gelu(g) rounded to bf16 before the multiply), "
               "width 3, layer output",
        "from_test_model": False,
        "k": 1536, "n": 768, "widths": [3], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 0, "scale_major": None, "kinds": {"x": "handoff", "act": "layer_output"},
        "outputs": [("act", 768)],
        "op_params": {"weight_fmt": "bf16", "w_preshuffle": False, "epilogue": "gelu_tanh_mul",
                      "gate_up_layout": "interleaved", "epi_in_fmt": "bf16", "epi_act_fmt": "bf16"},
    },
    "bf16_swigluoai_bias_exactgrid_i512_k1024_w2": {
        "why": "V4: bf16 interleaved gate | up with a bias added in fp32, then swigluoai (alpha 1.702, "
               "clamp 7, (u + 1) * g * sigmoid(alpha g), one rounding); weights, bias and activations on "
               "an integer grid the fp32 sums hold exactly and up values near -1, so the bf16 rounding "
               "of gate / up before the activation is the only difference left and the gate sees it "
               "(the epi_in_fmt counter-proof); gate biases up to 9 exercise the clamp; layer input",
        "from_test_model": False,
        "k": 1024, "n": 512, "widths": [2], "contexts": [1, 2, 3], "bias": True, "exact": True,
        "row_pad": 0, "scale_major": None, "kinds": {"x": "layer_input", "act": "handoff"},
        "outputs": [("act", 512)],
        "op_params": {"weight_fmt": "bf16", "w_preshuffle": False, "bias_fmt": "", "epilogue": "swigluoai",
                      "gate_up_layout": "interleaved", "epi_in_fmt": "bf16", "epi_act_fmt": "",
                      "epi_alpha": 1.702, "epi_limit": 7.0},
    },
    # --- V14 (2026-11-14): vLLM's own fp8 activation quant max, and the SiTU epilogue ----------------
    "fp8blk_cop224_padded_k5120_n1536_w4": {
        "why": "V14: fp8 block-scaled GEMV as vLLM runs it without aiter linear (TritonFp8BlockScaledMMKernel "
               "with the C per-token-group quant on a contiguous x): the activation group's amax maps to "
               "224, not e4m3fnuz's 240 (quant_utils.get_fp8_min_max), divided scale, reciprocal quotient; "
               "rows padded by 256 bytes (5120-byte pitch), width 4, layer output",
        "from_test_model": False,
        "k": 5120, "n": 1536, "widths": [4], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 256, "scale_major": "row", "kinds": {"x": "handoff", "out": "layer_output"},
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "mul_recip", "act_max": 224.0, **NO_EPI},
    },
    "fp8blk_situ_cop224_concat_i512_k7168_w2": {
        "why": "V14: a latent-MoE model's dense / shared-expert merged gate | up (config-typical: hidden 7168, "
               "shared intermediate 2048 at TP 4 -> 512, hidden_act situ with activation_situ_beta 4 and "
               "activation_situ_linear_beta 25) as fp8 block-scaled weights with the C quant (max 224), "
               "followed by SituAndMul: bf16 gate_up in, beta tanh(g / beta) sigmoid(g) times "
               "25 tanh(u / 25), one rounding (the C op and Inductor's native alike); the up rows are 8x "
               "larger so |u| reaches the up clip; width 2, x a layer input",
        "from_test_model": False,
        "k": 7168, "n": 512, "widths": [2], "contexts": [1, 2, 3], "bias": False, "up_scale": 8.0,
        # vLLM's ROCm fp8 padding: a 7168-byte row pitch (a multiple of 512) gets 256 bytes more
        "row_pad": 256, "scale_major": "row", "kinds": {"x": "layer_input", "act": "handoff"},
        "outputs": [("act", 512)],
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "mul_recip", "act_max": 224.0, "epilogue": "situ_mul",
                      "gate_up_layout": "concat", "epi_in_fmt": "bf16", "epi_act_fmt": "",
                      "epi_beta": 4.0, "epi_linear_beta": 25.0},
    },
    # --- U1 (2026-11-14): row-parallel shards all-reduced by the stage (tp > 1, template_gate multi-rank) ----
    # ``tp``: the TP group size; ``k`` is then this rank's shard of K, and every rank's weight / input shard
    # is drawn from (shape, rank) seeds. ``allreduce.round``: how the deployed all-reduce rounds its fp32
    # sum of the ranks' bf16 partials (the tp_all_reduce table's ar_round).
    "bf16_ar_tp2_trunc_exactgrid_k1536_n2048_w2": {
        "why": "U1: a row-parallel bf16 GEMV whose bf16 partials are summed over a TP group of 2 by the stage "
               "(fp32 sum truncated to bf16, as aiter's custom all-reduce does on gfx942); weights and "
               "activations on an integer grid, so every partial, its bf16 rounding and the fp32 sum are the "
               "same on both sides and the all-reduce rounding is the one difference left (the rne <-> trunc "
               "counter-proof); padded rows, width 2, hand-off in and out",
        "from_test_model": False,
        "k": 1536, "n": 2048, "widths": [2], "contexts": [1, 2, 3], "bias": False, "exact": True,
        "tp": 2, "allreduce": {"round": "trunc"},
        "row_pad": 64, "scale_major": None, "kinds": {"x": "handoff", "out": "handoff"},
        "op_params": {"weight_fmt": "bf16", "w_preshuffle": False, **NO_EPI},
    },
    "fp8blk_ar_tp4_rne_colscale_k1024_n2560": {
        "why": "U1: a row-parallel fp8 block-scaled GEMV with dynamic per-128 activation quant (aiter's HIP "
               "quant: mul_recip / mul_recip, max 240) on this rank's K shard, the bf16 partials of a TP group "
               "of 4 summed in fp32 and rounded to nearest even (vLLM's custom all-reduce, RCCL), a "
               "column-major block-scale buffer, width 1, layer output",
        "from_test_model": False,
        "k": 1024, "n": 2560, "widths": [1], "contexts": [1, 2, 3], "bias": False,
        "tp": 4, "allreduce": {"round": "rne"},
        "row_pad": 0, "scale_major": "col", "kinds": {"x": "handoff", "out": "layer_output"},
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "mul_recip", "act_q_op": "mul_recip", "act_max": 240.0, **NO_EPI},
    },
    # --- A1 (2026-11-18): B-preshuffled weights and the clamped SiLU-and-mul epilogue ---------------------
    # ``preshuffle``: the (IN, IK) layout of aiter's shuffle_weight the weight was permuted with after load
    # (op_params w_preshuffle is its geometry as sizes and strides, see :func:`op_params`); ``scale_attr``: the
    # block scale is not the projection's weight_scale_inv but a tensor of that name on the layer itself (a
    # post-load repack keeps it there); ``epi_scale``: the weight rows are scaled so the gate / up values reach
    # the epilogue's limit.
    "fp8bpre16_silu_clamp10_modscale_i512_k4096": {
        "why": "A1: a shared expert's merged gate | up as a B-preshuffled fp8 block weight (shuffle_weight layout "
               "(16, 16): 16-row tiles of 16-byte K runs) whose fp32 block scale was moved to the parent module "
               "by the post-load repack, aiter's per-1x128 HIP activation quant (mul_recip / mul_recip, max 240), "
               "then the clamped SwiGLU of the element-type C kernel (silu(min(g, 10)) stored bf16, times "
               "clamp(u, -10, 10), stored bf16) on the stored bf16 gate_up; gate / up scaled past the limit",
        "from_test_model": True,
        "k": 4096, "n": 512, "widths": [1], "contexts": [1, 2, 3], "bias": False, "epi_scale": 4.0,
        "row_pad": 0, "scale_major": "row", "preshuffle": (16, 16), "scale_attr": "_proj_scale",
        "kinds": {"x": "handoff", "act": "handoff"}, "outputs": [("act", 512)],
        "op_params": {"weight_fmt": FNUZ, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "mul_recip", "act_q_op": "mul_recip", "act_max": 240.0,
                      "epilogue": "silu_mul_clamp", "gate_up_layout": "concat", "epi_in_fmt": "bf16",
                      "epi_act_fmt": "bf16", "epi_limit": 10.0, "w_scale_attr": "_proj_scale"},
    },
    "fp8bpre16_c224_colscale_k2048_n768_w2": {
        "why": "A1: a plain (no epilogue) fp8 block-scaled GEMV over a B-preshuffled (16, 16) weight that keeps "
               "the framework's weight_scale_inv (vLLM's AiterFp8BlockScaledMMKernel B-preshuffle path) in a "
               "column-major scale buffer, with the C per-token-group quant (max 224, divided scale, reciprocal "
               "quotient); width 2, x a layer input",
        "from_test_model": False,
        "k": 2048, "n": 768, "widths": [2], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 0, "scale_major": "col", "preshuffle": (16, 16), "kinds": {"x": "layer_input", "out": "handoff"},
        "op_params": {"weight_fmt": FNUZ, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "mul_recip", "act_max": 224.0, **NO_EPI},
    },
    "bf16bpre16x8_silu_clamp7_i384_k1536_w3": {
        "why": "A1: a bf16 merged gate | up B-preshuffled with shuffle_weight (16, 16) on 2-byte elements (16-row "
               "tiles of 8-element K runs: another tile geometry), no activation quant, then a clamped SwiGLU "
               "with limit 7 (silu stored bf16 before the product); width 3, layer output",
        "from_test_model": False,
        "k": 1536, "n": 384, "widths": [3], "contexts": [1, 2, 3], "bias": False, "epi_scale": 3.0,
        "row_pad": 0, "scale_major": None, "preshuffle": (16, 16),
        "kinds": {"x": "handoff", "act": "layer_output"}, "outputs": [("act", 384)],
        "op_params": {"weight_fmt": "bf16", "epilogue": "silu_mul_clamp", "gate_up_layout": "concat",
                      "epi_in_fmt": "bf16", "epi_act_fmt": "bf16", "epi_limit": 7.0},
    },
    "fp8bpre32_silu_cop_i256_k3072": {
        "why": "A1: an fp8 block-scaled merged gate | up B-preshuffled with shuffle_weight layout (32, 16) "
               "(32-row tiles), the C activation quant (224, div / mul_recip), followed by the unclamped C "
               "silu_and_mul (silu stored bf16 before the product); scale on the layer under its own name",
        "from_test_model": False,
        "k": 3072, "n": 256, "widths": [1], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 0, "scale_major": "row", "preshuffle": (32, 16), "scale_attr": "_blk_scale",
        "kinds": {"x": "handoff", "act": "handoff"}, "outputs": [("act", 256)],
        "op_params": {"weight_fmt": FNUZ, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "mul_recip", "act_max": 224.0,
                      "epilogue": "silu_mul", "gate_up_layout": "concat", "epi_in_fmt": "bf16",
                      "epi_act_fmt": "bf16", "w_scale_attr": "_blk_scale"},
    },
    # --- B2: a packed projection whose output ports are not its weight rows in order --------------------------
    # ``heads`` {nh, nkv, hd} and ``row_order`` describe the loaded weight's rows on this rank: "q|k|v|o_gate"
    # (q, k, v and an attention output gate of q's size, each a contiguous block of whole heads) or "q_gate|k|v"
    # (per q head its q rows then its gate rows, [q_0 | g_0 | q_1 | g_1 ...], then k, v). ``port_parts``: which
    # of the named parts (q, k, v, o_gate / gate) each output port holds, in order. op_params ``out_rows`` (the
    # backend fact the template reads) is computed from them by :func:`out_rows_of`, as the backend table does;
    # the reference splits the GEMM output the way the models do (split / view / chunk), not by offsets.
    "bf16_rows_qkv_og_h10kv2d128_k5120_w2": {
        "why": "B2: a packed [q | k | v | o_gate] projection (MuseSpark1xQKVOGateParallelLinear: per-rank rows q, k, "
               "v, then the attention output gate, of q's size, one column per q channel) handed off as the two "
               "ports the Contract cuts it into: the packed q|k|v row a rope stage reads and the o_gate a gated "
               "attention reads, each port's weight rows stated by offsets (out_rows). Dims of a MuseSpark-like "
               "layer on 4 ranks (config defaults: hidden 5120, 40 heads, 8 kv heads, head_dim 128 -> 10 / 2 heads "
               "per rank, N = 3072); bf16 weight (no checkpoint: this projection's quant is not known; Quark "
               "per-channel fp8 is outside the template), unpadded rows, width 2",
        "from_test_model": False,
        "k": 5120, "n": 3072, "widths": [2], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 0, "scale_major": None,
        "heads": {"nh": 10, "nkv": 2, "hd": 128}, "row_order": "q|k|v|o_gate",
        "outputs": [("qkv", 1792), ("og", 1280)], "port_parts": {"qkv": ["q", "k", "v"], "og": ["o_gate"]},
        "kinds": {"x": "handoff", "qkv": "handoff", "og": "handoff"},
        "op_params": {"weight_fmt": "bf16", "w_preshuffle": False, **NO_EPI},
    },
    "fp8blk_rows_qgate_interleave_h4kv1d256_k2048": {
        "why": "B2: a per-head [q_h | gate_h] packed projection (Qwen3-Next-like attn_output_gate: the q block holds "
               "2 x head_dim rows per head, viewed (heads, 2 hd) and chunked) de-interleaved into the packed q|k|v "
               "port a rope stage reads (three row segments: q by per-head runs of 256 with stride 512, then k, v) "
               "and the gate as a [rows, heads, dim] port (runs of 256 at offset 256); dims of such a layer on 4 "
               "ranks (hidden 2048, 16 / 2 heads, head_dim 256 -> 4 / 1 per rank); fp8 block-scaled 128 x 128 "
               "with the C quant (224, div / mul_recip): the block scale row follows the de-interleaved weight "
               "row (q and gate rows of one head sit in different scale blocks); gate a layer output",
        "from_test_model": False,
        "k": 2048, "n": 2560, "widths": [1], "contexts": [1, 2, 3], "bias": False,
        "row_pad": 0, "scale_major": "row",
        "heads": {"nh": 4, "nkv": 1, "hd": 256}, "row_order": "q_gate|k|v",
        "outputs": [("qkv", 1536), ("gate", 4, 256)], "port_parts": {"qkv": ["q", "k", "v"], "gate": ["gate"]},
        "kinds": {"x": "handoff", "qkv": "handoff", "gate": "layer_output"},
        "op_params": {"weight_fmt": FNUZ, "w_preshuffle": False, "block": {"n": 128, "k": 128},
                      "act_fmt": FNUZ, "act_group": 128, "act_scale": "fp32", "act_eps": 1e-10,
                      "act_scale_op": "div", "act_q_op": "mul_recip", "act_max": 224.0, **NO_EPI},
    },
    "bf16_rows_4port_qgate_hd80_bias_k1792_w3": {
        "why": "B2: the per-head [q_h | gate_h] rows cut into four [rows, heads, dim] ports q, gate, k, v (port "
               "order not the row order: q and gate each read every other 80-row run), head dim 80 (not a multiple "
               "of 16: masked last chunk of a head), a bias added in fp32 that follows the weight row, K with a "
               "256 tail, width 3, v a layer output",
        "from_test_model": False,
        "k": 1792, "n": 1280, "widths": [3], "contexts": [1, 2, 3], "bias": True,
        "row_pad": 16, "scale_major": None,
        "heads": {"nh": 6, "nkv": 2, "hd": 80}, "row_order": "q_gate|k|v",
        "outputs": [("q", 6, 80), ("gate", 6, 80), ("k", 2, 80), ("v", 2, 80)],
        "port_parts": {"q": ["q"], "gate": ["gate"], "k": ["k"], "v": ["v"]},
        "kinds": {"x": "handoff", "q": "handoff", "gate": "handoff", "k": "handoff", "v": "layer_output"},
        "op_params": {"weight_fmt": "bf16", "w_preshuffle": False, "bias_fmt": "", **NO_EPI},
    },
}

STAGE_ID = "linear"


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


# P2 perf variants (perf_dev_v2, docs/perf_tools.md): the numerics of an existing shape
# (other sizes / widths / layouts so that every perf branch meets another hidden axis), run with perf parameters
# (``perf``: op_spec ``perf``, how the kernel runs -- not a backend fact). VEC 16 changes the per-lane grouping of the
# fp32 K sum, SPLIT_K adds the segment sums in segment order: an fp32 summation order only, inside the same tol.
def _perf_shape(base, why, perf, **kw):
    s = dict(SHAPES[base], why=why, from_test_model=False, perf=dict(perf), **kw)
    s["op_params"] = dict(SHAPES[base]["op_params"], **kw.pop("op_params", {})) if "op_params" in kw else \
        dict(SHAPES[base]["op_params"])
    return s


SHAPES["fp8blk_vec16_padded_k4096_n1024"] = _perf_shape(
    "fp8blk_n3392_k4096_padded", "P2 perf: vec 16 (16 K elements per lane per step, two 8-byte fp8 loads, half the K "
    "steps) on fp8 block-scaled padded rows with the aiter quant's mul_recip / mul_recip, hand-off in and out",
    {"vec": 16}, n=1024, op_params={"act_scale_op": "mul_recip", "act_q_op": "mul_recip"})
SHAPES["fp8blk_ue8m0_split4_vec16_k7168_n512_w2"] = _perf_shape(
    "fp8blk_ue8m0_colscale_k7168_n2048_w2", "P2 perf: K split in 4 segments of 1792 (whole quant groups / scale "
    "blocks), the tile's last arrival adds them in segment order, with vec 16; ue8m0 scales, column-major block scales, "
    "width 2 (few tasks, long K: the case the split is for)", {"split_k": 4, "vec": 16}, n=512)
SHAPES["bf16_bias_split2_k4096_n768_w3"] = _perf_shape(
    "bf16_bias_k2880_n2560_w4", "P2 perf: bf16 weight with an fp32-epilogue bias, K split in 2 (the bias added once, by "
    "the last arrival, after the segment sum), width 3, layer output", {"split_k": 2}, k=4096, n=768, widths=[3])
SHAPES["fp8blk_silu_split2_i512_k4096"] = _perf_shape(
    "fp8blk_silu_concat_i1024_k2048", "P2 perf: K split in 2 on a merged gate | up with the silu_mul epilogue: the last "
    "arrival sums both rows of each column before the activation", {"split_k": 2}, k=4096, n=512,
    outputs=[("act", 512)])
SHAPES["fp8bpre16_c224_vec16_split2_k4096_n512"] = _perf_shape(
    "fp8bpre16_c224_colscale_k2048_n768_w2", "A1 + P2 perf: a B-preshuffled (16, 16) fp8 weight read 16 K elements per "
    "lane (two 8-byte words of one 16-element run) with K split in 2; C quant, column-major scales, width 2",
    {"vec": 16, "split_k": 2}, k=4096, n=512)
SHAPES["bf16_rows_qgate_bias_split2_vec16_k4096_n1536_w2"] = _perf_shape(
    "bf16_rows_qkv_og_h10kv2d128_k5120_w2", "B2 + P2 perf: a per-head [q_h | gate_h] | k | v row map (4 / 2 heads "
    "of 128; q in runs of 128 at stride 256, gate the same at offset 128, so almost no port column is its own "
    "weight row) on two [rows, n] ports with K split in 2 and vec 16: the tile's last arrival adds the bias of the "
    "mapped weight row, not of the column (a bench axis: a bias on this projection); x a layer input, width 2",
    {"split_k": 2, "vec": 16}, k=4096, n=1536, bias=True, heads={"nh": 4, "nkv": 2, "hd": 128},
    row_order="q_gate|k|v", port_parts={"qkv": ["q", "k", "v"], "gate": ["gate"]},
    outputs=[("qkv", 1024), ("gate", 512)], kinds={"x": "layer_input", "qkv": "handoff", "gate": "handoff"},
    op_params={"bias_fmt": ""})


def _cfg(name):
    s = SHAPES[name]
    return s, op_params(name)


def tp(name):
    """The shape's TP group size (1: one rank, nothing crosses ranks)."""
    return int(SHAPES[name].get("tp") or 1)


def ar_round(name):
    """How the all-reduce of a tp > 1 shape rounds its fp32 sum ("rne" | "trunc"; "" at tp 1)."""
    return (SHAPES[name].get("allreduce") or {}).get("round", "") if tp(name) > 1 else ""


def _fp8(p):
    return p["weight_fmt"] != "bf16"


def _epi(p):
    return p.get("epilogue") or ""


def _wrows(name):
    """Rows of the weight: the output columns, or their gate and up rows with an epilogue."""
    s = SHAPES[name]
    return s["n"] * (2 if _epi(s["op_params"]) else 1)


def _outputs(name):
    """``[(name, n0, n1, shape tail)]`` of the output ports in N order."""
    s = SHAPES[name]
    got, n0 = [], 0
    for o in s.get("outputs") or [("out", s["n"])]:
        cols = o[1] if len(o) == 2 else o[1] * o[2]
        got.append((o[0], n0, n0 + cols, tuple(o[1:])))
        n0 += cols
    assert n0 == s["n"], (name, n0, s["n"])
    return got


def _nb_kb(name):
    s, p = SHAPES[name], SHAPES[name]["op_params"]
    return -(-_wrows(name) // p["block"]["n"]), -(-s["k"] // p["block"]["k"])


def _elem_bytes(p):
    return 2 if p["weight_fmt"] == "bf16" else 1


def preshuffle_geometry(name):
    """The tile geometry of a preshuffled shape's weight, as the backend fact w_preshuffle states it: aiter's
    shuffle_weight(layout=(IN, IK)) views W [rows, K] as [rows / IN, IN, K / 2IK, 2IK / kp, kp] with kp = 16 bytes
    of elements and permutes to (0, 2, 3, 1, 4), so element (n, k) lands at (n // IN) * IN K + (k // kp) * IN kp
    + (n % IN) * kp + k % kp. None for a row-major weight."""
    s = SHAPES[name]
    if not s.get("preshuffle"):
        return None
    tn, kp = int(s["preshuffle"][0]), 16 // _elem_bytes(s["op_params"])
    return {"n": tn, "k": kp, "n_tile": tn * s["k"], "k_tile": tn * kp, "n_in": kp, "k_in": 1}


def _part_rows(name):
    """B2: ``{part: (off, run, stride, cols)}`` of the named parts of a packed shape's weight rows (``row_order``):
    where each part's rows sit, as offsets and per-head runs (the fact the backend table states)."""
    s = SHAPES[name]
    nh, nkv, hd = s["heads"]["nh"], s["heads"]["nkv"], s["heads"]["hd"]
    q, kv = nh * hd, nkv * hd
    if s["row_order"] == "q|k|v|o_gate":
        return {"q": (0, q, q, q), "k": (q, kv, kv, kv), "v": (q + kv, kv, kv, kv), "o_gate": (q + 2 * kv, q, q, q)}
    if s["row_order"] == "q_gate|k|v":
        return {"q": (0, hd, 2 * hd, q), "gate": (hd, hd, 2 * hd, q), "k": (2 * q, kv, kv, kv),
                "v": (2 * q + kv, kv, kv, kv)}
    raise ValueError(f"{name}: row_order {s['row_order']!r}")


def out_rows_of(name):
    """B2: op_params ``out_rows`` of a packed shape -- per output port (in N order) its parts' row segments
    ``{cols, off, run, stride}`` -- or None for a shape whose ports are contiguous row ranges in order."""
    s = SHAPES[name]
    if not s.get("row_order"):
        return None
    parts = _part_rows(name)
    return [[{"cols": parts[part][3], "off": parts[part][0], "run": parts[part][1], "stride": parts[part][2]}
             for part in s["port_parts"][port]] for port, _, _, _ in _outputs(name)]


def op_params(name):
    s = SHAPES[name]
    p = dict(s["op_params"])
    if s.get("row_order") and "out_rows" not in p:
        p["out_rows"] = out_rows_of(name)
    p["w_strides"] = {"row": s["k"] + s["row_pad"], "col": 1}
    if _fp8(p):
        nb, kb = _nb_kb(name)
        p["scale_strides"] = {"row": kb, "col": 1} if s["scale_major"] == "row" else {"row": 1, "col": nb}
    if s.get("preshuffle"):
        p["w_preshuffle"] = preshuffle_geometry(name)
    return p


def tol(name):
    """The outputs' ``numerics`` entry, derived the way a Contract derives a stage tolerance."""
    L = _lib()
    s, p = _cfg(name)
    fp8 = _fp8(p)
    if tp(name) > 1:
        return _tol_ar(name, L, s, p)
    if not _epi(p):
        parts = [L.gemm_bound(s["k"], p["weight_fmt"], "bf16", dequant_fmt=p["weight_fmt"] if fp8 else None)]
        if s["bias"] and p.get("bias_fmt") == "bf16":
            # The GEMM output is rounded on both sides before the bias, but from an fp32 sum in the kernel
            # and an fp64 one in the reference, so it can cross a rounding boundary: a whole ulp (2u).
            parts.append(L.rounding("bf16", "GEMM output before the bias").scaled(
                2, "an fp32 input can cross a rounding boundary the fp64 one does not"))
        # act_fmt is NOT a term: both sides quantise the same stored bf16 activation with the same group
        # scale (fp32 vs fp64 differ by ~2^-24, far below one fp8 step), so the rounding cancels.
        return L.compose(*parts).as_tol()
    # A gated activation: the GEMM's errors reach the output through the activation (x KAPPA, see its
    # comment); a rounding counts only where the two sides' inputs to it differ (PG section 5).
    amp = f"propagated through the activation (sensitivity <= {KAPPA:g})"
    parts = [L.dot(s["k"], "fp32", what="gate / up accumulate").scaled(KAPPA, amp)]
    if fp8:
        parts.append(L.rounding("fp32", f"{p['weight_fmt']} dequant scale multiply").scaled(KAPPA, amp))
    if s["bias"] and p.get("bias_fmt") == "bf16":
        parts.append(L.rounding("bf16", "GEMM output before the bias").scaled(
            2 * KAPPA, "an fp32 input can cross a rounding boundary the fp64 one does not; " + amp))
    if p["epi_in_fmt"] == "bf16" and not s.get("exact"):
        parts.append(L.rounding("bf16", "gate / up before the activation").scaled(
            2 * KAPPA, "fp32 and fp64 sums can round to neighbouring bf16 values; " + amp))
    if _epi(p) == "situ_mul":
        parts.append(L.rounding("fp32", "activation").scaled(
            16, "two exp2-based tanh, a sigmoid, divides and multiplies in fp32"))
    else:
        parts.append(L.rounding("fp32", "activation").scaled(8, "exp2, divide and multiplies in fp32"))
    if p["epi_act_fmt"] == "bf16":
        parts.append(L.rounding("bf16", "activated gate").scaled(
            2, "fp32 and fp64 activations can round to neighbouring bf16 values"))
    parts.append(L.rounding("bf16", "output"))
    # epi_in_fmt on an exact shape is NOT a term: both sides round identical (exact) sums.
    return L.compose(*parts).as_tol()


def _tol_ar(name, L, s, p):
    """The numerics of a tp > 1 shape: each rank's GEMV over its K shard, its bf16 partial, the fp32 sum
    of the ``tp`` partials and the all-reduce's rounding. The float64 reference (template_cases) sums the
    ranks' float64 shard references and rounds that sum with the same ``allreduce.round``, so the
    rounding counts as one ulp (2u): fp32 and float64 sums can land on neighbouring bf16 values, for
    trunc as for rne.

    An ``exact`` shape is held to bit equality (``max_abs: 0``): its partials, their bf16 rounding, the
    fp32 sum of the bf16 partials and the all-reduce rounding see identical exact values on both sides
    (the reference rounds its partials to bf16 too), so a wrong ``AR_ROUND`` -- one ulp on the elements
    where the two roundings differ -- is the only difference left and fails. (A relative bound would be
    the dot floor, ~5e-6: below what a bf16 output can show, so the smoke's perturbed native, which
    scales the bf16 outputs by 1 + 4 tol, would round back to the native's and not be rejected.)"""
    n_tp = tp(name)
    if s.get("exact"):
        return L.exact(f"integer-grid tp {n_tp} row-parallel GEMV: the K-shard sums, the bf16 partials (rne), "
                       f"their fp32 sum and its {ar_round(name)} rounding to bf16 are exact and equal on both "
                       "sides, the reference rounds at the same points")
    parts = [L.dot(s["k"], "fp32", what="gemm accumulate (this rank's K shard)")]
    if _fp8(p):
        parts.append(L.rounding("fp32", f"{p['weight_fmt']} dequant scale multiply"))
    parts.append(L.allreduce_bound(n_tp, "bf16", None))
    parts.append(L.rounding("bf16", f"all-reduce output ({ar_round(name)})").scaled(
        2, "the reference rounds its float64 sum the same way: fp32 and float64 sums can round to "
           "neighbouring bf16 values"))
    return L.compose(*parts).as_tol()


def _scale_path(name):
    """The block scale's attribute path on the layer: the projection's weight_scale_inv, or (``scale_attr``) a
    tensor of that name on the layer itself, where a post-load repack leaves it."""
    return SHAPES[name].get("scale_attr") or "proj.weight_scale_inv"


def _scale(name, layer):
    t = layer
    for part in _scale_path(name).split("."):
        t = getattr(t, part)
    return t


def _plain_weight(name, layer):
    """The weight as the logical [rows, K] matrix: a preshuffled one read through its geometry (as_strided over
    the stored tensor: the stride description the template reads), else the stored view itself."""
    w = layer.proj.weight
    g = preshuffle_geometry(name)
    if g is None:
        return w
    rows, K = w.shape
    v = w.as_strided((rows // g["n"], g["n"], K // g["k"], g["k"]), (g["n_tile"], g["n_in"], g["k_tile"], g["k_in"]))
    return v.reshape(rows, K)


def _ports(name, w):
    s, _ = _cfg(name)
    shape = lambda tail: "[" + ", ".join(str(v) for v in (w,) + tail) + "]"  # noqa: E731
    rank = "all (reduced)" if tp(name) > 1 else "own"
    return [{"name": n, "shape": shape(tail), "dtype": "bf16", "layout": "row", "rank": rank,
             "kind": s["kinds"][n]} for n, _, _, tail in _outputs(name)]


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads (with ``tp`` and, for tp > 1, the
    all-reduce's rounding, as stage_scaffold.op_spec carries them from stages.json)."""
    s, p = _cfg(name)
    w = int(width or s["widths"][0])
    weights = ["proj.weight"] + ([_scale_path(name)] if _fp8(p) else []) + (["proj.bias"] if s["bias"] else [])
    return {
        "stage": STAGE_ID, "layer_kind": f"template_{name}",
        "native_op": f"synthetic decode linear ({s['why']})",
        "inputs": [{"name": "x", "shape": f"[{w}, {s['k']}]", "dtype": "bf16", "layout": "row",
                    "rank": "per-rank shard" if tp(name) > 1 else "own", "kind": s["kinds"]["x"]}],
        "outputs": _ports(name, w),
        "weights": weights, "widths": [w], "dtype": "bf16", "regime": "decode",
        **({"tp": tp(name), "allreduce": {"round": ar_round(name)}} if tp(name) > 1 else {}),
        **({"perf": dict(s["perf"])} if s.get("perf") else {}),
    }


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics.

    A tp > 1 shape's ``allreduce`` also tells ``template_cases`` how to form the float64 reference:
    ``partial_fmt`` is the partials' stored format (the tp_all_reduce table's partial_fmt) and
    ``ref_partial_fmt`` whether the reference rounds its float64 partials to it -- only where both sides'
    partials are exact (an ``exact`` shape), so that rounding is the same on both sides."""
    o = op_spec(name, width=width)
    strip = lambda q: {k: v for k, v in q.items() if k != "kind"}  # noqa: E731
    t = tol(name)
    st = {"id": STAGE_ID, "tp": tp(name), "native_op": o["native_op"], "inputs": [strip(i) for i in o["inputs"]],
          "outputs": [dict(strip(q), tol=t["tol"]) for q in o["outputs"]], "weights": o["weights"], "kv": False,
          "consumes": ["x"], "produces": [q["name"] for q in o["outputs"]], "numerics": t}
    if tp(name) > 1:
        st["allreduce"] = {"round": ar_round(name), "partial_fmt": "bf16",
                           "ref_partial_fmt": "bf16" if SHAPES[name].get("exact") else ""}
    return st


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


def _fp8_dtype(fmt):
    torch = _torch()
    return {"fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3": torch.float8_e4m3fn}[fmt]


GRID = 2.0 ** -12          # the exact shapes' weight grid


def _seed(base, rank):
    """A generator seed for ``rank``'s shard: rank 0 keeps the tp = 1 seed, so those shapes are unchanged."""
    return base + 7919 * int(rank)


def _exact_weights(name, rank=0):
    """An exact shape's weight [2n, K] (interleaved gate / up rows) and bias [2n], bf16 on a grid: gate
    rows integers in [-48, 48] x 2^-12, up rows integers in {-1, 0, 1} x 2^-12; gate biases from
    {-4, -2, 0, 1, 2, 3, 5, 8, 9} (8 and 9 are above the clamp), up biases -1 + j / 128, |j| <= 3,
    so u stays near -1 and (u + 1) amplifies a rounding of u.

    Without an epilogue (U1's all-reduce shape): ``rank``'s weight shard [n, K], integers in [-48, 48]
    x 2^-12, no bias. With integer activations of at most 256 every product is an integer multiple of
    2^-12 (2^-18 at the small context) and |partial| < 2^24 of those units, so fp32 sums them exactly in
    any order; the partial's bf16 value is again such a multiple and the sum of the ranks' bf16 partials
    is exact in fp32 too."""
    torch = _torch()
    s, p = _cfg(name)
    if not _epi(p):
        g = torch.Generator(device="cpu").manual_seed(_seed(5003, rank))
        w = torch.randint(-48, 49, (s["n"], s["k"]), generator=g).to(torch.float32) * GRID
        c = max(1, s["k"] // 256)      # the outlier channels of make_inputs' context 2 (x 64: |x| <= 256)
        assert 48 * (4 * (s["k"] - c) + 256 * c) < 2 ** 24, "the exact grid needs |partial| < 2^24 units"
        return w.to(torch.bfloat16), None, None
    assert p["gate_up_layout"] == "interleaved"
    g = torch.Generator(device="cpu").manual_seed(5003)
    n, K = s["n"], s["k"]
    gate = torch.randint(-48, 49, (n, K), generator=g).to(torch.float32)
    up = torch.randint(-1, 2, (n, K), generator=g).to(torch.float32)
    w = torch.empty((2 * n, K), dtype=torch.float32)
    w[0::2], w[1::2] = gate * GRID, up * GRID
    gb = torch.tensor([-4.0, -2.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 9.0])[torch.randint(0, 9, (n,), generator=g)]
    ub = -1.0 + torch.randint(-3, 4, (n,), generator=g).to(torch.float32) / 128.0
    b = torch.empty(2 * n, dtype=torch.float32)
    b[0::2], b[1::2] = gb, ub
    assert torch.equal(w.to(torch.bfloat16).to(torch.float32), w) and torch.equal(b.to(torch.bfloat16).float(), b)
    return w.to(torch.bfloat16), None, b.to(torch.bfloat16)


def _weights(name, rank=0):
    """``(W [rows, K] in its loaded dtype, scale [NB, KB] fp32 or None, bias [rows] bf16 or None)`` on
    the CPU, contiguous; :func:`Layer` lays them out. ``rank``: whose shard of a tp > 1 shape."""
    torch = _torch()
    s, p = _cfg(name)
    if s.get("exact"):
        return _exact_weights(name, rank)
    g = torch.Generator(device="cpu").manual_seed(_seed(5003, rank))
    N, K = _wrows(name), s["k"]
    w = torch.randn((N, K), generator=g, dtype=torch.float32) * K ** -0.5
    # Rows of different scale, so the block scales differ along N as well as along K.
    w = w * torch.logspace(-0.5, 0.5, N).reshape(N, 1)
    if s.get("up_scale"):
        # larger up rows (concat: the second half), so the up values reach an activation's up clip
        assert _epi(p) and p["gate_up_layout"] == "concat"
        w[N // 2:] *= float(s["up_scale"])
    if s.get("epi_scale"):
        # gate and up rows scaled alike, so both reach the epilogue's limit (A1: the clamp is exercised)
        assert _epi(p)
        w *= float(s["epi_scale"])
    bias =(torch.randn(N, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16) if s["bias"] else None
    if not _fp8(p):
        return w.to(torch.bfloat16), None, bias
    bn, bk = p["block"]["n"], p["block"]["k"]
    nb, kb = _nb_kb(name)
    wp = torch.zeros((nb * bn, kb * bk), dtype=torch.float32)
    wp[:N, :K] = w
    blocks = wp.view(nb, bn, kb, bk)
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12) / FP8_MAX[p["weight_fmt"]]
    q = (blocks / scale[:, None, :, None]).to(_fp8_dtype(p["weight_fmt"])).view(nb * bn, kb * bk)[:N, :K]
    return q.contiguous(), scale.contiguous(), bias


def Layer(name, device, rank=0):
    """Stands in for the framework layer: the stage may read tensors off it and nothing else.

    A real ``torch.nn.Module`` tree, so the candidate leg's fence (a forward pre-hook on every
    submodule) catches a candidate that tries to run it. The tensors are laid out on the device the
    way the shape names (padded rows, a column-major scale buffer), which a ``.to(device)`` of the
    module would not preserve, so they are registered after the move. ``rank``: the shard of a tp > 1
    shape this layer holds (template_cases builds every rank's to form the reference).
    """
    torch = _torch()
    s, p = _cfg(name)

    class _Proj(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic projection module has no implementation")

    class _Layer(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    w, scale, bias = _weights(name, rank)
    layer, proj = _Layer(), _Proj()
    layer.proj = proj
    layer = layer.to(device).eval()
    N, K = _wrows(name), s["k"]
    if s.get("preshuffle"):
        # the post-load repack: the weight permuted in place, same [rows, K] shape and strides
        assert not s["row_pad"]
        w = _lib().shuffle_bpreshuffle(w, tuple(s["preshuffle"]))
    store = torch.zeros((N, K + s["row_pad"]), dtype=w.dtype, device=device)
    store[:, :K] = w.to(device)
    proj.register_buffer("weight", store[:, :K])
    if scale is not None:
        owner, leaf = (layer, s["scale_attr"]) if s.get("scale_attr") else (proj, "weight_scale_inv")
        if s["scale_major"] == "row":
            owner.register_buffer(leaf, scale.to(device))
        else:
            owner.register_buffer(leaf, scale.t().contiguous().to(device).t())
    if bias is not None:
        proj.register_buffer("bias", bias.to(device))
    return layer


def make_kv(name, ctx, width, device, seed=0):
    """A GEMV reads no cache."""
    return None


def make_inputs(name, ctx, width, device, seed=0, rank=0):
    """Rows of one input distribution (``ctx``): 1 plain normal; 2 the same with a few channels 64x
    larger, so a quantisation group's scale is set by one element and the rest of the group lands
    on a coarse grid; 3 magnitudes ~1e-3. An ``exact`` shape draws integers in [-4, 4] instead
    (2: the same with a few channels x 64; 3: x 2^-6), which bf16 holds and fp32 sums exactly.
    ``rank``: whose K shard of a tp > 1 shape (each rank's own draw; rank 0 is the tp = 1 draw)."""
    torch = _torch()
    s, _ = _cfg(name)
    K = s["k"]
    g = torch.Generator(device="cpu").manual_seed(7717 + 31 * int(ctx) + seed + 104729 * int(rank))
    if s.get("exact"):
        x = torch.randint(-4, 5, (width, K), generator=g).to(torch.float32)
        if int(ctx) == 2:
            x[:, torch.randperm(K, generator=g)[: max(1, K // 256)]] *= 64.0
        elif int(ctx) == 3:
            x = x * 2.0 ** -6
        return {"x": x.to(torch.bfloat16).to(device)}
    x = torch.randn((width, K), generator=g, dtype=torch.float32)
    if int(ctx) == 2:
        cols = torch.randperm(K, generator=g)[: max(1, K // 256)]
        x[:, cols] *= 64.0
    elif int(ctx) == 3:
        x = x * 1e-3
    return {"x": x.to(torch.bfloat16).to(device)}


def _act_quant32(xg, p):
    """``(q, scale)`` of the backend's dynamic per-group activation quant on fp32 groups ``xg``
    (``[..., groups, group]``): its eps floor, its scale and quotient each one fp32 division or one
    multiply by the fp32 reciprocal (``act_scale_op`` / ``act_q_op``), the scale (``ue8m0``) rounded
    up to a power of two -- the same steps as ``ref_stage_lib.act_quant_fp8(scale_op=...)``, here for
    the native, which keeps the quantised values and scales apart for its per-block epilogue."""
    torch = _torch()
    fmt = p["act_fmt"]
    # The native runs under CUDA graph capture, so no host-made tensors. A Python-scalar multiply is
    # an fp32 multiply by fp32(1 / max); a Python-scalar *division* on CUDA is a multiply by the
    # reciprocal, so a true fp32 division needs a device-filled divisor. ``act_max`` (V14) is the value
    # the amax maps to and the clamp: the format's max (aiter) or 224 on FNUZ (vLLM's C / Triton quant).
    mx = float(p["act_max"])
    amax = xg.abs().amax(-1, keepdim=True).clamp_min(float(p["act_eps"]))
    scale = amax / torch.full_like(amax, mx) if p["act_scale_op"] == "div" else amax * (1.0 / mx)
    if p["act_scale"] == "ue8m0":
        scale = torch.exp2(torch.ceil(torch.log2(scale.to(torch.float64)))).to(torch.float32)
    q = xg * (torch.ones_like(scale) / scale) if p["act_q_op"] == "mul_recip" else xg / scale
    q = q.clamp(-mx, mx).to(_fp8_dtype(fmt)).to(torch.float32)
    return q, scale


def _act_quant64(x, p):
    """The activation quant for the float64 reference: ``ref_stage_lib.act_quant_fp8``'s fp32 steps
    (scale by ``act_scale_op``, ue8m0, quotient by ``act_q_op``, clamp, fp8) with the backend's
    ``act_max`` in place of the format's max (which that function fixes), dequantised in float64."""
    torch = _torch()
    fmt, mx, grp = p["act_fmt"], float(p["act_max"]), int(p["act_group"])
    xg = x.detach().to(torch.float32).reshape(-1, grp)
    amax = xg.abs().amax(-1, keepdim=True).clamp_min(float(p["act_eps"]))
    if p["act_scale_op"] == "div":
        scale = amax / torch.full_like(amax, mx)
    else:
        scale = amax * torch.full_like(amax, 1.0 / mx)
    if p["act_scale"] == "ue8m0":
        scale = torch.exp2(torch.ceil(torch.log2(scale.to(torch.float64)))).to(torch.float32)
    q = xg * (torch.ones_like(scale) / scale) if p["act_q_op"] == "mul_recip" else xg / scale
    q = q.clamp(-mx, mx).to(_fp8_dtype(fmt)).to(torch.float64)
    return (q * scale.to(torch.float64)).reshape(x.shape)


def _gate_up(y, p):
    """``(g, u)``: the gate and up columns of ``y [..., 2n]`` in the shape's row layout."""
    if p["gate_up_layout"] == "interleaved":
        return y[..., 0::2], y[..., 1::2]
    n = y.shape[-1] // 2
    return y[..., :n], y[..., n:]


def _round(t, fmt):
    """``t`` through ``fmt`` ("bf16") in its own dtype; ``""`` leaves it alone."""
    if not fmt:
        return t
    torch = _torch()
    return t.to(torch.bfloat16).to(t.dtype)


def _activation64(y, p):
    """The gated activation of ``y`` ([rows, 2n] float64, after the GEMM, the bias and the gate / up
    rounding) at the backend's rounding points, in float64: ``ref_stage_lib``'s definitions (the
    ones the moe_experts template uses for silu / swigluoai), with the activated gate rounded to
    bf16 before the multiply when ``epi_act_fmt`` says so."""
    L = _lib()
    torch = _torch()
    epi = _epi(p)
    if epi == "situ_mul":
        # vLLM SituAndMul.forward_native in float64: beta tanh(g / beta) sigmoid(g) * up', up' =
        # linear_beta tanh(u / linear_beta) (u when linear_beta is None)
        g, u = _gate_up(y, p)
        beta, lb = float(p["epi_beta"]), p["epi_linear_beta"]
        s = _round(beta * torch.tanh(g / beta) * torch.sigmoid(g), p["epi_act_fmt"])
        return s * (float(lb) * torch.tanh(u / float(lb)) if lb is not None else u)
    if epi == "silu_mul_clamp":
        # A1: ref_stage_lib's clamped silu (gate clamped above, up both ways), the activated gate stored in
        # epi_act_fmt before the product (the element-type C kernel)
        return L._gated_act(y, act="silu", gate_up=p["gate_up_layout"], alpha=1.0, limit=float(p["epi_limit"]),
                            residual=False, inner_round=p["epi_act_fmt"] or None)
    act = {"silu_mul": "silu", "gelu_tanh_mul": "gelu_tanh", "swigluoai": "swigluoai"}[epi]
    alpha = float(p.get("epi_alpha") or 1.0) if epi == "swigluoai" else 1.0
    limit = float(p["epi_limit"]) if epi == "swigluoai" else None
    if not p["epi_act_fmt"]:
        return L._gated_act(y, act=act, gate_up=p["gate_up_layout"], alpha=alpha, limit=limit,
                            residual=epi == "swigluoai")
    g, u = _gate_up(y, p)
    if epi == "gelu_tanh_mul":
        s = torch.nn.functional.gelu(g, approximate="tanh")
    else:
        if limit is not None:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        s = g * torch.sigmoid(alpha * g)
    s = _round(s, p["epi_act_fmt"])
    return s * (u + 1.0) if epi == "swigluoai" else s * u


def _split(name, y):
    """The output ports of ``y [rows, n]`` (head ports reshaped to [rows, heads, dim])."""
    return tuple(y[:, n0:n1].reshape((y.shape[0],) + tail).contiguous() for _, n0, n1, tail in _outputs(name))


def _model_parts(name, y):
    """B2, the reference: the named parts of a packed projection's output ``y [rows, N]`` the way the models
    take them apart -- ``qkv.split([q, kv, kv, q])`` for "q|k|v|o_gate" (MuseSpark1xAttention), ``split([2q,
    kv, kv])`` then ``q_gate.view(rows, heads, -1)`` and ``torch.chunk(2, -1)`` for "q_gate|k|v" (Qwen3-Next) --
    not through the offsets the template and the native read."""
    torch = _torch()
    s = SHAPES[name]
    nh, nkv, hd = s["heads"]["nh"], s["heads"]["nkv"], s["heads"]["hd"]
    q, kv, rows = nh * hd, nkv * hd, y.shape[0]
    if s["row_order"] == "q|k|v|o_gate":
        return dict(zip(("q", "k", "v", "o_gate"), y.split([q, kv, kv, q], dim=-1)))
    qg, k, v = y.split([2 * q, kv, kv], dim=-1)
    qh, g = torch.chunk(qg.reshape(rows, nh, 2 * hd), 2, dim=-1)
    return {"q": qh.reshape(rows, q), "gate": g.reshape(rows, q), "k": k, "v": v}


def _split_ref(name, y):
    """The output ports of the reference: each port the concatenation of its parts (:func:`_model_parts`)."""
    torch = _torch()
    s = SHAPES[name]
    if not s.get("row_order"):
        return _split(name, y)
    parts = _model_parts(name, y)
    return tuple(torch.cat([parts[pt] for pt in s["port_parts"][port]], dim=-1).reshape((y.shape[0],) + tail)
                 .contiguous() for port, _, _, tail in _outputs(name))


def _split_rows(name, y, out_rows):
    """B2, the native: the output ports of ``y [rows, N]`` read through op_params ``out_rows`` (strided views of
    the GEMM output, as the template reads the weight rows: column j of a segment is row off + (j // run) *
    stride + j % run). Graph-capturable: views and one concatenation, no host-made tensors."""
    torch = _torch()
    rows, N = y.shape
    y = y.contiguous()
    got = []
    for (_, _, _, tail), segs in zip(_outputs(name), out_rows):
        pieces = [y.as_strided((rows, sg["cols"] // sg["run"], sg["run"]), (N, sg["stride"], 1),
                               y.storage_offset() + sg["off"]).reshape(rows, sg["cols"]) for sg in segs]
        got.append(torch.cat(pieces, dim=-1).reshape((rows,) + tail).contiguous())
    return tuple(got)


def ref64(name, layer, inputs, kv):
    """The float64 reference: ``ref_stage_lib.linear`` / ``fp8_block_linear`` with the backend's
    activation quant steps and bias point, then the gated activation or the port split. For a tp > 1
    shape this is one rank's shard reference (``layer`` / ``inputs`` of that rank); template_cases sums
    the ranks' and rounds the sum as the all-reduce does (``stage_spec(...)["allreduce"]``)."""
    L = _lib()
    torch = _torch()
    s, p = _cfg(name)
    x, proj = inputs["x"], layer.proj
    bias = proj.bias if s["bias"] else None
    bias_fmt = p.get("bias_fmt") or None
    # A1: a preshuffled weight goes back to row-major through ref_stage_lib's inverse of the shuffle (not the
    # stride description the native and the template read)
    wt = L.unshuffle_bpreshuffle(proj.weight, tuple(s["preshuffle"])) if s.get("preshuffle") else proj.weight
    if not _fp8(p):
        y = L.linear(x, wt, bias, bias_fmt=bias_fmt).to(torch.float64)
    elif not p["act_fmt"]:
        y = L.fp8_block_linear(x, wt, _scale(name, layer), (p["block"]["n"], p["block"]["k"]),
                               dynamic_act=False, fmt=p["weight_fmt"], bias=bias,
                               bias_fmt=bias_fmt).to(torch.float64)
    else:
        # ref_stage_lib.fp8_block_linear with the activation quant at the backend's act_max (V14)
        blk = (p["block"]["n"], p["block"]["k"])
        xa = _act_quant64(x, p)
        y = L._add_bias(xa @ L.dequant_block(wt, _scale(name, layer), blk).t(), bias,
                        bias_fmt).to(torch.float64)
    if _epi(p):
        return (_activation64(_round(y, p["epi_in_fmt"]), p),)
    return _split_ref(name, y)


# ---------------------------------------------------------------------------
# the native: the same backend arithmetic, vectorised in torch fp32
# ---------------------------------------------------------------------------

def _activation32(y, p):
    """The gated activation in fp32 torch, as the backend's act kernel computes it."""
    torch = _torch()
    epi = _epi(p)
    g, u = _gate_up(_round(y, p["epi_in_fmt"]), p)
    if epi == "silu_mul":
        s = g / (1.0 + torch.exp(-g))
    elif epi == "silu_mul_clamp":
        # vLLM's _C silu_and_mul_with_clamp (alpha 1, beta 0): fminf(g, L), fmaxf(fminf(u, L), -L)
        lim = float(p["epi_limit"])
        g, u = g.clamp(max=lim), u.clamp(-lim, lim)
        s = g / (1.0 + torch.exp(-g))
    elif epi == "gelu_tanh_mul":
        s = 0.5 * g * (1.0 + torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
    elif epi == "situ_mul":
        # SituAndMul.forward_native (activation.py): fp32 tanh / sigmoid, one rounding at the end
        beta, lb = float(p["epi_beta"]), p["epi_linear_beta"]
        s = beta * torch.tanh(g / beta) * torch.sigmoid(g)
        if lb is not None:
            u = float(lb) * torch.tanh(u / float(lb))
    else:
        lim, alpha = float(p["epi_limit"]), float(p["epi_alpha"])
        g, u = g.clamp(max=lim), u.clamp(-lim, lim)
        s = g / (1.0 + torch.exp(-g * alpha))
    s = _round(s, p["epi_act_fmt"])
    return (u + 1.0) * s if epi == "swigluoai" else s * u


def _ar_round32(t, rnd):
    """The all-reduce's cast of its fp32 sum ``t`` to bf16: "rne" (vLLM's custom all-reduce, RCCL) or
    "trunc" (aiter's custom all-reduce on gfx942: the low 16 bits dropped)."""
    torch = _torch()
    if rnd == "trunc":
        return (t.view(torch.int32) & -65536).view(torch.float32).to(torch.bfloat16)
    if rnd == "rne":
        return t.to(torch.bfloat16)
    raise ValueError(f"allreduce round {rnd!r}")


def _all_reduce(name, part):
    """vLLM's tensor_model_parallel_all_reduce of a row-parallel output on this bench: every rank's bf16
    partial, summed in fp32 over the default process group (template_cases sets it up), rounded to bf16
    by ``allreduce.round``. Graph-capturable (one collective, no host tensors)."""
    torch = _torch()
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() != tp(name):
        raise RuntimeError(f"{name}: tp {tp(name)} needs a torch.distributed group of {tp(name)} ranks "
                           "(template_cases.setup initialises it)")
    s32 = part.to(torch.float32)
    dist.all_reduce(s32)
    return _ar_round32(s32, ar_round(name))


def native(name):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend arithmetic in torch. A tp > 1
    shape computes this rank's bf16 partial and all-reduces it (:func:`_all_reduce`)."""
    def fn(layer, **inputs):
        torch = _torch()
        s, p = _cfg(name)
        x, proj = inputs["x"], layer.proj
        W, K, N = int(x.shape[0]), s["k"], _wrows(name)
        xf = x.to(torch.float32)
        wplain = _plain_weight(name, layer)
        if not _fp8(p):
            y = xf @ wplain.to(torch.float32).t()
        else:
            bn, bk = p["block"]["n"], p["block"]["k"]
            kb = K // bk
            xg = xf.view(W, kb, bk)
            if p["act_fmt"]:
                xg, sa = _act_quant32(xg, p)
                sa = sa[..., 0]
            else:
                sa = torch.ones((W, kb), dtype=torch.float32, device=x.device)
            wq = wplain.to(torch.float32).view(N, kb, bk)
            ws = _scale(name, layer).repeat_interleave(bn, 0)[:N]                    # [N, KB]
            dots = torch.einsum("wkb,nkb->wnk", xg, wq)                            # [W, N, KB]
            y = (dots * sa[:, None, :] * ws[None]).sum(-1)
        if s["bias"]:
            b = proj.bias.to(torch.float32)
            y = (y.to(torch.bfloat16).to(torch.float32) + b) if p.get("bias_fmt") == "bf16" else y + b
        if _epi(p):
            return (_activation32(y, p).to(x.dtype),)
        if tp(name) > 1:
            return _split(name, _all_reduce(name, y.to(x.dtype)))
        if p.get("out_rows") is not None:
            return _split_rows(name, y.to(x.dtype), p["out_rows"])
        return _split(name, y.to(x.dtype))
    return fn


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call, for a cost-per-element read of the timings."""
    s, _ = _cfg(name)
    return 2.0 * width * s["k"] * _wrows(name)
