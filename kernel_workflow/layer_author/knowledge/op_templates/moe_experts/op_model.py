"""op template ``moe_experts`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage spec
and the output tolerance, random mxfp4 expert weights laid out through each shape's strides (padding
included), the float64 reference and ``native``, a vectorised torch implementation of the same backend
arithmetic that serves as the baseline leg and the speed denominator.

The routing (``topk_ids``) is a stage input here: each context fixes a routing pattern and the seed
redraws the ids within it, together with x and the routing weights (the bench's graph replay copies
integer inputs into its static buffers too).

Nothing here is copied into a stage's ``kernel_src/``: it is the template's test bench. A real stage
gets its inputs and its reference from the layer contract instead.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# the layer-contract tools (ref_stage_lib, contract_ref_emit*): OLD kernel_workflow/layer/scripts
SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "skills", "layer-contract", "tools"))


def _by_path(name, path):
    """Import ``name`` from ``path`` without touching ``sys.path`` (this directory holds an
    ``mk_stage.py`` and a ``stage_<op>.py``, and so does the stage task)."""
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


# ``layout`` names how the four weight tensors sit in memory (see _layout); ``op_params`` is what the
# backend does (params.py), its strides filled in from the layout. ``from_test_model`` marks the shape
# taken from the model the workflow is developed on.
#
# ``contexts`` are routing patterns, see ``_ids``: 1 random distinct experts per row sorted by id, 2 the
# first and last expert included and the picks unsorted, 3 every row on the same experts in descending
# order (expert reuse across rows).
SHAPES = {
    "mxfp4_silu_e256_k8_h4096_i512": {
        "why": "aiter w4a16 MoE as vLLM lays it out (transposed StridedLayout views, unswizzled scales), "
               "interleaved gate / up, silu, no bias, bf16 intermediate and expert rows",
        "from_test_model": True,
        "hidden": 4096, "inter": 512, "topk": 8, "widths": [1], "contexts": [1, 2, 3], "layout": "vllm",
        "kinds": {"x": "handoff", "topk_ids": "handoff", "topk_weights": "handoff", "out": "layer_output"},
        "op_params": {"n_experts": 256, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0", "scale_swizzle": "",
                      "gate_up": "interleaved", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                      "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "fp32", "out_fmt": "bf16",
                      # V9: what aiter_w4a16_moe.json now states explicitly (no runner scale, no addend).
                      "out_scale": 1.0, "addend": "",
                      # V14: what the tables now state explicitly (no SiTU on this path)
                      "act_beta": 0.0, "act_linear_beta": None,
                      # OT-A3: required for mxfp4 too; the fused kernel keeps gate / up and silu(g) in fp32
                      "gu_fmt": "", "gate_act_fmt": ""},
        "wt_fmt": "fp32",
    },
    "swigluoai_bias_e32_k4_h2880_i384_w2": {
        "why": "swigluoai (alpha 1.702, clamp 7, +1 residual) with fp32 expert biases, hidden and inter not "
               "multiples of a wave's groups (guarded lanes), experts interleaved within the weight rows "
               "([N, E, K/2] storage) and k-contiguous scales, bf16 routing weights, output a hand-off, width 2",
        "from_test_model": False,
        "hidden": 2880, "inter": 384, "topk": 4, "widths": [2], "contexts": [1, 2, 3], "layout": "n_outer",
        "kinds": {"x": "layer_input", "topk_ids": "handoff", "topk_weights": "layer_input", "out": "handoff"},
        "op_params": {"n_experts": 32, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0", "scale_swizzle": "",
                      "gate_up": "interleaved", "act": "swigluoai", "act_alpha": 1.702, "act_limit": 7.0,
                      "act_residual": True, "acc": "fp32", "bias_fmt": "fp32", "inter_fmt": "bf16",
                      "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "fp32", "out_fmt": "bf16",
                      "gu_fmt": "", "gate_act_fmt": ""},
        "wt_fmt": "bf16",
    },
    "concat_silu_e64_k6_h2048_i256_f32inter_w3": {
        "why": "[gate | up] w13 rows, silu, fp32 intermediate and expert rows (no bf16 stores between), "
               "padded weight rows and scale columns, a small inter (8 lanes per row), width 3",
        "from_test_model": False,
        "hidden": 2048, "inter": 256, "topk": 6, "widths": [3], "contexts": [1, 2, 3], "layout": "padded",
        "kinds": {"x": "handoff", "topk_ids": "layer_input", "topk_weights": "handoff", "out": "layer_output"},
        "op_params": {"n_experts": 64, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0", "scale_swizzle": "",
                      "gate_up": "concat", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "",
                      "gamma_at": "gemm2_out", "expert_out_fmt": "", "combine_fmt": "fp32", "out_fmt": "bf16",
                      "gu_fmt": "", "gate_act_fmt": ""},
        "wt_fmt": "fp32",
    },
    # V8 (2026-11-14): typical config.json values of models that are not the development model (no
    # local checkpoints), with the op_params knowledge/backends/vllm/aiter_fp8_block_moe.json and
    # unquantized_moe.json resolve for them on gfx942.
    "fp8blk_tiled_actq_e256_k8_h7168_i256": {
        "why": "DeepSeek-V3 style fp8 block experts (config: hidden 7168, moe_intermediate_size 2048 -> 256 "
               "per rank at TP 8, 256 routed experts, top-8, weight_block_size [128, 128]) as vLLM's "
               "Fp8MoEMethod runs them with the AITER backend (AiterFp8BlockExperts -> aiter CK 2-stage, "
               "per_1x128): e4m3fnuz weights shuffled in 16 x 32 tiles, fp32 block scales, x and the bf16 "
               "intermediate quantised to fp8 per 128 (scale amax * (1/240), q = x * (1/scale)), [gate | up] "
               "halves, silu on the fp32 GEMM result, the routing weight on the second GEMM's fp32 row, bf16 "
               "expert rows added into a bf16 output (a running bf16 sum)",
        "from_test_model": False,
        "hidden": 7168, "inter": 256, "topk": 8, "widths": [1], "contexts": [1, 2, 3, 4], "layout": "tiled16",
        # w13 column k of every expert is zero for k % dead_k == 0; context 4 puts each act group's
        # amax there (see make_inputs), so the fp8 quant of the other values decides the output.
        "dead_k": 128,
        "kinds": {"x": "handoff", "topk_ids": "handoff", "topk_weights": "handoff", "out": "handoff"},
        "op_params": {"n_experts": 256, "w_fmt": "fp8_e4m3fnuz", "w_block": {"n": 128, "k": 128},
                      "scale_fmt": "fp32", "w_tile": {"n": 16, "k": 32}, "act_q": "fp8_e4m3fnuz",
                      "act_group": 128, "act_scale_op": "mul_recip", "act_q_op": "mul_recip", "act_eps": 1e-10,
                      "gu_fmt": "", "gate_act_fmt": "", "gate_up": "concat", "act": "silu", "act_alpha": 1.0,
                      "act_limit": None, "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                      "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "bf16", "out_fmt": "bf16",
                      # V9 / V14: what aiter_fp8_block_moe.json now states explicitly
                      "out_scale": 1.0, "addend": "", "act_beta": 0.0, "act_linear_beta": None},
        "wt_fmt": "fp32",
    },
    # D4 (SGLang port, 2026-11-16): the development model's experts as SGLang runs them -- no new
    # parameter, the fp8 block / tile-shuffle / act-quant family above at the MiMo geometry.
    "fp8blk_tiled_actq_e256_k8_h4096_i512_sglang": {
        "why": "MiMo-V2.6-Flash full_moe routed experts as SGLang runs them at TP 4 on gfx942 "
               "(knowledge/backends/sglang/sgl_aiter_fp8_moe.json: Fp8MoEMethod after the load-time MXFP4 -> "
               "fp8 block-128 dequant, MoeRunnerBackend AITER -> aiter CK 2-stage per_1x128): w13 "
               "[256, 1024, 4096] / w2 [256, 4096, 512] e4m3fnuz shuffled by aiter shuffle_weight(16, 16) "
               "(16 x 32 tiles of 1-byte codes), fp32 block scales [256, 8, 32] / [256, 32, 4], [gate | up] "
               "halves, x and the bf16 silu(g) * u quantised to fp8 per 128 (aiter HIP per-group quant: "
               "scale amax * (1/240), q = x * (1/scale)), silu on the fp32 stage-1 result (split-K changes "
               "only its fp32 summation order), the routing weight on the second GEMM's fp32 row, bf16 "
               "expert rows added into a zeroed bf16 output with bf16 atomics (a running bf16 sum); a tp 1 "
               "stage (SGLang defers the FFN all-reduce to the next layer)",
        "from_test_model": True,
        "hidden": 4096, "inter": 512, "topk": 8, "widths": [1], "contexts": [1, 2, 3, 4], "layout": "tiled16",
        "dead_k": 128,
        "kinds": {"x": "handoff", "topk_ids": "handoff", "topk_weights": "handoff", "out": "layer_output"},
        "op_params": {"n_experts": 256, "w_fmt": "fp8_e4m3fnuz", "w_block": {"n": 128, "k": 128},
                      "scale_fmt": "fp32", "w_tile": {"n": 16, "k": 32}, "act_q": "fp8_e4m3fnuz",
                      "act_group": 128, "act_scale_op": "mul_recip", "act_q_op": "mul_recip", "act_eps": 1e-10,
                      "gu_fmt": "", "gate_act_fmt": "", "gate_up": "concat", "act": "silu", "act_alpha": 1.0,
                      "act_limit": None, "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                      "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "bf16", "out_fmt": "bf16",
                      "out_scale": 1.0, "addend": "", "act_beta": 0.0, "act_linear_beta": None},
        "wt_fmt": "fp32",
    },
    "bf16_dense_gu_rounded_e128_k8_h2048_i768_w2": {
        "why": "Qwen3-MoE style unquantised experts (config: hidden 2048, moe_intermediate_size 768, 128 "
               "experts, top-8) as vLLM's UnquantizedFusedMoEMethod runs them on the TRITON backend (no "
               "aiter): bf16 [E, 2I, H] weights, the first GEMM's output stored in bf16 before vLLM's "
               "silu_and_mul, which rounds silu(g) to bf16 before the multiply, bf16 intermediate, the "
               "routing weight on the fp32 row then a bf16 row, moe_sum in fp32; width 2",
        "from_test_model": False,
        "hidden": 2048, "inter": 768, "topk": 8, "widths": [2], "contexts": [1, 2, 3], "layout": "dense",
        "kinds": {"x": "layer_input", "topk_ids": "handoff", "topk_weights": "layer_input", "out": "layer_output"},
        "op_params": {"n_experts": 128, "w_fmt": "bf16", "w_tile": {}, "gu_fmt": "bf16", "gate_act_fmt": "bf16",
                      "gate_up": "concat", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                      "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "fp32", "out_fmt": "bf16",
                      # V9 / V14: what unquantized_moe.json now states explicitly
                      "out_scale": 1.0, "addend": "", "act_beta": 0.0, "act_linear_beta": None},
        "wt_fmt": "fp32",
    },
    # V13 / V9 (2026-11-14). ``x_scale`` sets the rms of x (a norm of rows at rms 1 hardly moves them),
    # ``norm_w_std`` the spread of the norm weights around their gain; context 5 draws rows at
    # 2^-12 x_scale, where a norm's eps is not negligible against the mean square.
    "bf16_prenorm_postnorm_e64_k8_h4096_i256_w2": {
        "why": "MuseSpark-style routed experts on the BF16 Triton path (vllm/models/muse_spark/amd: "
               "MuseSparkUnquantizedFusedMoE -> MuseSparkTritonExperts + MuseSparkTopKWeightAndReduce): "
               "the pre-expert RMSNorm of the pooled row (zero-centred gamma, gain 1, weight after the "
               "norm, bf16 store; the per-route expansion is a copy of one norm), the Triton roundings "
               "(bf16 g / u, bf16 silu(g), bf16 intermediate), the GEMM2 row stored bf16 WITHOUT the "
               "routing weight, then the fused finalize: each route row x (w + 1) RMS-normalised "
               "(weight first), times its routing weight, k rows summed in fp32. Latent hidden 4096, "
               "64 experts (fewer than a checkpoint's, to keep the bench's bf16 weights small), top-8, "
               "inter 256, tp 1 (the norm needs whole rows), width 2",
        "from_test_model": False,
        "hidden": 4096, "inter": 256, "topk": 8, "widths": [2], "contexts": [1, 2, 3, 5], "layout": "dense",
        "x_scale": 3.0, "norm_w_std": 0.5,
        "kinds": {"x": "handoff", "topk_ids": "handoff", "topk_weights": "handoff", "out": "layer_output"},
        "op_params": {"n_experts": 64, "w_fmt": "bf16", "w_tile": {}, "gu_fmt": "bf16", "gate_act_fmt": "bf16",
                      "gate_up": "concat", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                      "gamma_at": "post_norm", "expert_out_fmt": "bf16", "combine_fmt": "fp32", "out_fmt": "bf16",
                      "pre_norm": "rms", "pre_norm_eps": 1e-5, "pre_norm_gain": 1.0, "pre_norm_w_first": False,
                      "pre_norm_w_fmt": "bf16",
                      "post_norm": "rms", "post_norm_eps": 1e-5, "post_norm_gain": 1.0, "post_norm_w_first": True,
                      "post_norm_w_fmt": "bf16", "act_beta": 0.0, "act_linear_beta": None,
                      # OT-B1: what post_norm_moe.json now states for its BF16 path (the W4A4 keys off; derive
                      # ignores them for bf16 weights)
                      "w_group": None, "scale_fmt": "", "scale_swizzle": "", "w13_scale_strides": None,
                      "w2_scale_strides": None, "act_q": "", "act_group": 0, "act_scale_op": "", "act_q_op": "",
                      "act_eps": 0.0, "act_scale_round": ""},
        "wt_fmt": "fp32",
    },
    "mxfp4_shared_addend_e64_k6_h2048_i256_w2": {
        "why": "V9 fused form: routed mxfp4 experts (padded rows / scale columns) whose bf16 output gets the shared "
               "experts' bf16 output added in the model dtype, as vLLM's MoE runner does before the "
               "all-reduce (shared_output + fused_output, runner/moe_runner.py), the shared output a "
               "hand-off from a linear stage; routed scale inside the router (out_scale 1), bf16 "
               "routing weights, x a layer input, width 2",
        "from_test_model": False,
        "hidden": 2048, "inter": 256, "topk": 6, "widths": [2], "contexts": [1, 2, 3], "layout": "padded",
        "kinds": {"x": "layer_input", "topk_ids": "handoff", "topk_weights": "handoff", "out": "handoff",
                  "shared": "handoff"},
        "op_params": {"n_experts": 64, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0", "scale_swizzle": "",
                      "gate_up": "interleaved", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                      "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "fp32", "out_fmt": "bf16",
                      "addend": "bf16", "gu_fmt": "", "gate_act_fmt": ""},
        "wt_fmt": "bf16",
    },
    "bf16_postnorm_wlast_rsf_addend_e32_k4_h1536_i384_w3": {
        "why": "the post-expert norm with the weight applied after the k-row sum (a plain RMSNorm, "
               "fp32 weight, gain 0, eps 1e-3, fp32 route rows), then the runner's routed scale on the "
               "bf16 output (2.5, rounded twice: apply_routed_scale_to_output) and a bf16 addend, a "
               "layer input; fp32 GEMM outputs and silu (no Triton roundings), width 3",
        "from_test_model": False,
        "hidden": 1536, "inter": 384, "topk": 4, "widths": [3], "contexts": [1, 2, 5], "layout": "dense",
        "x_scale": 1.0, "norm_w_std": 0.5,
        "kinds": {"x": "handoff", "topk_ids": "layer_input", "topk_weights": "handoff", "out": "layer_output",
                  "shared": "layer_input"},
        "op_params": {"n_experts": 32, "w_fmt": "bf16", "w_tile": {}, "gu_fmt": "", "gate_act_fmt": "",
                      "gate_up": "concat", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                      "gamma_at": "post_norm", "expert_out_fmt": "", "combine_fmt": "fp32", "out_fmt": "bf16",
                      "post_norm": "rms", "post_norm_eps": 1e-3, "post_norm_gain": 0.0, "post_norm_w_first": False,
                      "post_norm_w_fmt": "fp32", "out_scale": 2.5, "addend": "bf16"},
        "wt_fmt": "fp32",
    },
    # V14 (2026-11-14): the SiTU activation of a latent MoE (routed experts on a latent hidden smaller
    # than the model's), config-typical values, as unquantized_moe.json resolves the TRITON path.
    "bf16_situ_latent_e64_k16_h2048_i256_w2": {
        "why": "latent-MoE routed experts with hidden_act situ (activation_situ_beta 4, "
               "activation_situ_linear_beta 25; latent hidden 2048, moe_intermediate 2048 at TP 8 -> 256, "
               "top-16 -- within the router's limit; 64 experts, fewer than a checkpoint's, to keep the "
               "bench's bf16 weights small) as vLLM's UnquantizedFusedMoEMethod runs them on the TRITON "
               "backend: the first GEMM's output stored in bf16, then torch.ops._C.situ_and_mul "
               "(beta tanh(g / beta) sigmoid(g) * 25 tanh(u / 25) in fp32, one bf16 rounding -- no "
               "rounded gate activation, unlike silu_and_mul), bf16 intermediate, routing weight on the "
               "fp32 row then bf16, moe_sum in fp32; the up rows are 16x larger so |u| reaches the up clip; "
               "output a hand-off, width 2",
        "from_test_model": False,
        "hidden": 2048, "inter": 256, "topk": 16, "widths": [2], "contexts": [1, 2, 3], "layout": "dense",
        "up_scale": 16.0,
        "kinds": {"x": "handoff", "topk_ids": "handoff", "topk_weights": "handoff", "out": "handoff"},
        "op_params": {"n_experts": 64, "w_fmt": "bf16", "w_tile": {}, "gu_fmt": "bf16", "gate_act_fmt": "",
                      "gate_up": "concat", "act": "situ", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "act_beta": 4.0, "act_linear_beta": 25.0, "acc": "fp32",
                      "bias_fmt": "", "inter_fmt": "bf16", "gamma_at": "gemm2_out", "expert_out_fmt": "bf16",
                      "combine_fmt": "fp32", "out_fmt": "bf16", "out_scale": 1.0, "addend": ""},
        "wt_fmt": "fp32",
    },
    # OT-A3 (2026-11-18): tensor-parallel shapes (template_gate's multi-rank mode, U1). ``tp``: the TP group
    # size; every rank holds INTER = intermediate / tp columns of every expert, drawn from (shape, rank) seeds
    # (rank 0 keeps the tp = 1 seed); x, the ids and the routing weights are the same on every rank, the
    # addend (a row-parallel shared expert's partial) is each rank's own. ``allreduce.round``: how the
    # deployed all-reduce rounds its fp32 sum of the ranks' bf16 partials (tp_all_reduce's ar_round).
    # ``x_scale`` widens x so the first GEMM's outputs reach the activation's clamp limit; ``addend_rms``
    # is the addend's rms (the routed partial's order of magnitude at that x).
    "mxfp4_concat_clamp10_addend_ar_tp4_trunc_e256_k6_h4096_i512": {
        "why": "DeepSeek-V4-Flash-like routed experts as vLLM's TRITON_UNFUSED MXFP4 backend runs them on gfx942 "
               "(UnfusedOAITritonExperts, triton_kernels 3.8 branch; config: hidden 4096, moe_intermediate_size "
               "2048 -> 512 per rank at TP 4, 256 routed experts on every rank, top-6, swiglu_limit 10): "
               "vLLM's transposed StridedLayout views with unswizzled e8m0 scales, [gate | up] w13 rows, the "
               "first GEMM's output stored bf16, silu(min(g, 10)) * clamp(u, -10, 10) in fp32 rounded once to "
               "bf16, the routing weight (fp32) on the second GEMM's fp32 output then a bf16 row, an fp32 "
               "top-k sum rounded to bf16, the shared expert's bf16 partial added in bf16, then one TP "
               "all-reduce (aiter custom all-reduce: fp32 sum truncated to bf16)",
        "from_test_model": True,
        "hidden": 4096, "inter": 512, "topk": 6, "widths": [1], "contexts": [1, 2, 3], "layout": "vllm",
        "tp": 4, "allreduce": {"round": "trunc"}, "x_scale": 4.0, "addend_rms": 4.0,
        "kinds": {"x": "handoff", "topk_ids": "handoff", "topk_weights": "handoff", "out": "layer_output",
                  "shared": "handoff"},
        "op_params": {"n_experts": 256, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0", "scale_swizzle": "",
                      "gate_up": "concat", "act": "silu", "act_alpha": 1.0, "act_limit": 10.0,
                      "act_residual": False, "gu_fmt": "bf16", "gate_act_fmt": "", "acc": "fp32", "bias_fmt": "",
                      "inter_fmt": "bf16", "gamma_at": "gemm2_out", "expert_out_fmt": "bf16",
                      "combine_fmt": "fp32", "out_fmt": "bf16", "out_scale": 1.0, "addend": "bf16",
                      "addend_at": "partial", "act_beta": 0.0, "act_linear_beta": None},
        "wt_fmt": "fp32",
    },
    "mxfp4_ilv_gu_siluround_ar_tp2_rne_nouter_e64_k4_h2048_i256_w2": {
        "why": "an unfused Triton-style mxfp4 MoE (first GEMM's output stored bf16, silu(g) rounded to bf16 before "
               "the product as vLLM's silu_and_mul, bf16 intermediate and expert rows) with interleaved gate / "
               "up rows and an unclamped silu, experts interleaved within the weight rows ([N, E, K/2] storage, "
               "k-contiguous scales), no addend, bf16 routing weights, the bf16 partials of a TP group of 2 "
               "summed in fp32 and rounded to nearest even (vLLM's custom all-reduce / RCCL); x a layer "
               "input, the output a hand-off, width 2",
        "from_test_model": False,
        "hidden": 2048, "inter": 256, "topk": 4, "widths": [2], "contexts": [1, 2, 3], "layout": "n_outer",
        "tp": 2, "allreduce": {"round": "rne"},
        "kinds": {"x": "layer_input", "topk_ids": "handoff", "topk_weights": "handoff", "out": "handoff"},
        "op_params": {"n_experts": 64, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0", "scale_swizzle": "",
                      "gate_up": "interleaved", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "gu_fmt": "bf16", "gate_act_fmt": "bf16", "acc": "fp32",
                      "bias_fmt": "", "inter_fmt": "bf16", "gamma_at": "gemm2_out", "expert_out_fmt": "bf16",
                      "combine_fmt": "fp32", "out_fmt": "bf16", "out_scale": 1.0, "addend": "",
                      "act_beta": 0.0, "act_linear_beta": None},
        "wt_fmt": "bf16",
    },
    "mxfp4_concat_clamp7_addend_ar_tp2_trunc_padded_e32_k4_h1536_i384_w3": {
        "why": "an unfused mxfp4 MoE with the first GEMM's output stored bf16 but the activated intermediate "
               "kept fp32 (no bf16 store between the GEMMs), [gate | up] rows clamped at 7 (silu, no +1), padded "
               "weight rows and scale columns, bf16 routing weights, a shared-expert partial added in bf16 "
               "before a TP-2 all-reduce that truncates its fp32 sum to bf16; x a hand-off, the ids and the "
               "addend layer inputs, width 3",
        "from_test_model": False,
        "hidden": 1536, "inter": 384, "topk": 4, "widths": [3], "contexts": [1, 2, 3], "layout": "padded",
        "tp": 2, "allreduce": {"round": "trunc"}, "x_scale": 3.0, "addend_rms": 3.0,
        "kinds": {"x": "handoff", "topk_ids": "layer_input", "topk_weights": "handoff", "out": "layer_output",
                  "shared": "layer_input"},
        "op_params": {"n_experts": 32, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0", "scale_swizzle": "",
                      "gate_up": "concat", "act": "silu", "act_alpha": 1.0, "act_limit": 7.0,
                      "act_residual": False, "gu_fmt": "bf16", "gate_act_fmt": "", "acc": "fp32", "bias_fmt": "",
                      "inter_fmt": "", "gamma_at": "gemm2_out", "expert_out_fmt": "bf16",
                      "combine_fmt": "fp32", "out_fmt": "bf16", "out_scale": 1.0, "addend": "bf16",
                      "addend_at": "partial", "act_beta": 0.0, "act_linear_beta": None},
        "wt_fmt": "bf16",
    },
    # OT-B1 / OT-B4 (2026-11-18). ``dead_k``: w13 columns k % dead_k == 0 are zero (through the layout), and
    # context 6 puts each 32-value group's amax there (6 x 2^-2 in even groups, 7 x 2^-2 in odd ones, see
    # make_inputs), so the mxfp4 quant of the other values -- its scale rule above all -- decides the output.
    "mxfp4_w4a4_cktile_swz_postnorm_e64_k8_h2048_i256_w2": {
        "why": "MuseSpark-style W4A4 routed experts as vLLM's MuseSparkQuarkOCPMXFusedMoE runs them on the "
               "AITER_MXFP4_MXFP4 backend (MuseSparkAiterExperts -> aiter CK 2-stage a4w4, gfx950): mxfp4 weights "
               "shuffled in place in 16 x 32-byte tiles (aiter shuffle_weight), e8m0 scales in aiter's 32 x 8 "
               "scale tile (e8m0_shuffle over all experts' rows), x and the bf16 intermediate quantised to mxfp4 "
               "per 32 (scale 2^ceil(log2(amax * fp32(1/6))), e2m1 round to nearest even), [gate | up] halves, "
               "silu * up on the fp32 accumulators, the unweighted GEMM2 row stored bf16 (unit routing weights), "
               "then the fused finalize (route row x (w + 1) RMS-normalised, times its routing weight, k rows "
               "summed in fp32); the pre-expert norm in its own stage. Latent hidden 2048, 64 experts, top-8, "
               "inter 256, tp 1, width 2. Not verified on a real checkpoint (none local); gfx950 is the deployed "
               "arch, the bench runs the numerics on gfx942 with a software e2m1 decode",
        "from_test_model": False,
        "hidden": 2048, "inter": 256, "topk": 8, "widths": [2], "contexts": [1, 2, 3, 6], "layout": "ck_tiled",
        "dead_k": 32, "norm_w_std": 0.5,
        "kinds": {"x": "handoff", "topk_ids": "handoff", "topk_weights": "handoff", "out": "layer_output"},
        "op_params": {"n_experts": 64, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0",
                      "scale_swizzle": {"n": 32, "k": 8}, "w_tile": {"n": 16, "k": 32},
                      "act_q": "mxfp4", "act_group": 32, "act_scale_op": "mul_recip", "act_q_op": "div",
                      "act_eps": 1e-10, "act_scale_round": "rceil",
                      # what post_norm_moe.json states (no pre norm in this stage: pre_norm_in_stage False)
                      "pre_norm": "", "pre_norm_eps": 0.0, "pre_norm_gain": 0.0, "pre_norm_w_first": False,
                      "pre_norm_w_fmt": "",
                      "gate_up": "concat", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "gu_fmt": "", "gate_act_fmt": "", "acc": "fp32", "bias_fmt": "",
                      "inter_fmt": "bf16", "gamma_at": "post_norm", "expert_out_fmt": "bf16", "combine_fmt": "fp32",
                      "out_fmt": "bf16",
                      "post_norm": "rms", "post_norm_eps": 1e-5, "post_norm_gain": 1.0, "post_norm_w_first": True,
                      "post_norm_w_fmt": "bf16", "out_scale": 1.0, "addend": "",
                      "act_beta": 0.0, "act_linear_beta": None},
        "wt_fmt": "fp32",
    },
    "mxfp4_w4a4_floor_shared2_padded_e66_k4_h1536_i384_w3": {
        "why": "W4A4 with the OCP floor scale rule (2^floor(log2(amax / 4)), values over 6 x scale saturate) on "
               "padded strided mxfp4 storages (rows K/2 + 32 bytes, unswizzled scales with padded columns), "
               "interleaved gate / up, the fp32 "
               "intermediate quantised directly (no bf16 store between the GEMMs), plus two shared experts "
               "appended to the expert tensors (ids 64, 65) as fused always-on picks with routing weight 1.0 "
               "(the AITER fused-shared-experts form), bf16 expert rows added into a bf16 running sum, bf16 "
               "routing weights, x a layer input, width 3",
        "from_test_model": False,
        "hidden": 1536, "inter": 384, "topk": 4, "widths": [3], "contexts": [1, 2, 3, 6], "layout": "padded",
        "dead_k": 32,
        "kinds": {"x": "layer_input", "topk_ids": "handoff", "topk_weights": "handoff", "out": "handoff"},
        "op_params": {"n_experts": 66, "w_fmt": "mxfp4", "w_group": 32, "scale_fmt": "e8m0", "scale_swizzle": "",
                      "w_tile": {}, "act_q": "mxfp4", "act_group": 32, "act_scale_op": "div", "act_q_op": "div",
                      "act_eps": 1e-10, "act_scale_round": "floor",
                      "gate_up": "interleaved", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "gu_fmt": "", "gate_act_fmt": "", "acc": "fp32", "bias_fmt": "",
                      "inter_fmt": "", "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "bf16",
                      "out_fmt": "bf16", "out_scale": 1.0, "addend": "", "act_beta": 0.0, "act_linear_beta": None,
                      "shared_fusion": "appended", "shared_experts": 2, "shared_id0": 64, "shared_score": 1.0},
        "wt_fmt": "bf16",
    },
    "bf16_cktile_fse_shared2_e34_k6_h2048_i704_w2": {
        "why": "unquantised routed experts on vLLM's AITER backend (AiterUnquantizedExperts -> aiter CK 2-stage: "
               "bf16 [E, 2I, H] shuffled in 16 x 32 tiles, fp32 GEMMs, silu on the fp32 accumulators, bf16 "
               "intermediate, the routing weight on the fp32 GEMM2 row then bf16, rows added into a bf16 output) "
               "with VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS: the model's two shared experts (n_shared_experts 2, "
               "each moe_intermediate wide) appended to the expert tensors as ids 32, 33 and routed to by every "
               "row after its 6 routed picks with weight 1.0 (init_aiter_topK_meta_data shared_experts_score); "
               "hidden 2048, inter 704, 32 routed experts (fewer than a checkpoint's), tp 1, width 2",
        "from_test_model": False,
        "hidden": 2048, "inter": 704, "topk": 6, "widths": [2], "contexts": [1, 2, 3], "layout": "tiled16",
        "kinds": {"x": "handoff", "topk_ids": "handoff", "topk_weights": "handoff", "out": "layer_output"},
        "op_params": {"n_experts": 34, "w_fmt": "bf16", "w_tile": {"n": 16, "k": 32}, "gu_fmt": "", "gate_act_fmt": "",
                      "gate_up": "concat", "act": "silu", "act_alpha": 1.0, "act_limit": None,
                      "act_residual": False, "acc": "fp32", "bias_fmt": "", "inter_fmt": "bf16",
                      "gamma_at": "gemm2_out", "expert_out_fmt": "bf16", "combine_fmt": "bf16", "out_fmt": "bf16",
                      "out_scale": 1.0, "addend": "", "act_beta": 0.0, "act_linear_beta": None,
                      "shared_fusion": "appended", "shared_experts": 2, "shared_id0": 32, "shared_score": 1.0},
        "wt_fmt": "fp32",
    },
}
PRE_W, POST_W = "pre_expert_norm.weight", "post_expert_norm.weight"

STAGE_ID = "moe_experts"
W13, W13S, W2, W2S = "experts.w13", "experts.w13_scale", "experts.w2", "experts.w2_scale"
B13, B2 = "experts.w13_bias", "experts.w2_bias"
FP4_RMS = math.sqrt(sum(v * v for v in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)) / 8)


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def _mx(name):
    return SHAPES[name]["op_params"]["w_fmt"] == "mxfp4"


def tp(name):
    """The shape's TP group size (1: one rank, nothing crosses ranks)."""
    return int(SHAPES[name].get("tp") or 1)


def ar_round(name):
    """How the all-reduce of a tp > 1 shape rounds its fp32 sum ("rne" | "trunc"; "" at tp 1)."""
    return (SHAPES[name].get("allreduce") or {}).get("round", "") if tp(name) > 1 else ""


def _seed(base, rank):
    """A generator seed for ``rank``'s shard: rank 0 keeps the tp = 1 seed, so those shapes are unchanged."""
    return base + 7919 * int(rank)


FP8_DTYPES = {"fp8_e4m3fnuz": "float8_e4m3fnuz", "fp8_e4m3": "float8_e4m3fn"}


def _layout(name):
    """{tensor: (size, strides, storage elements)} of the weight tensors.

    mxfp4 (uint8): ``vllm``: data [E, K/2, N] with k contiguous (storage [E, N, K/2]), scales [E, K/32, N]
    n contiguous. ``n_outer``: data storage [N, E, K/2] (an expert's rows interleaved with the others'),
    scales storage [E, N, K/32] (k contiguous). ``padded``: data storage [E, N, K/2 + 32], scales
    storage [E, K/32, N + 8].

    fp8 / bf16: size [E, N, K] (torch order), strides as (expert, k, n) elements -- ``dense`` and
    ``tiled16`` (the aiter shuffle permutes inside a dense storage, so its strides are the dense ones);
    fp8 block scales [E, N/bn, K/bk] fp32, contiguous."""
    s, p = _cfg(name)
    E, H, I = int(p["n_experts"]), int(s["hidden"]), int(s["inter"])
    out = {}
    if not _mx(name):
        for t, (n, k) in (("w13", (2 * I, H)), ("w2", (H, I))):
            out[t] = ((E, n, k), (n * k, 1, k), E * n * k)
            if p["w_fmt"] in FP8_DTYPES:
                bn, bk = int(p["w_block"]["n"]), int(p["w_block"]["k"])
                nb, kb = -(-n // bn), -(-k // bk)
                out[t + "_scale"] = ((E, nb, kb), (nb * kb, 1, kb), E * nb * kb)
        return out
    for t, (k, n) in (("w13", (H, 2 * I)), ("w2", (I, H))):
        kb, kg = k // 2, k // 32
        if s["layout"] == "vllm":
            ds, dn = (n * kb, 1, kb), E * n * kb
            ss, sn = (kg * n, n, 1), E * kg * n
        elif s["layout"] == "n_outer":
            ds, dn = (kb, 1, E * kb), n * E * kb
            ss, sn = (n * kg, 1, kg), E * n * kg
        elif s["layout"] == "ck_tiled":
            # OT-B1: aiter CK a4w4 -- dense [E, N, K/2] bytes the 16 x 32-byte tile shuffle permutes in place,
            # dense [E, N, Kp] scale bytes (Kp = K / 32 padded to 8) the 32 x 8 scale tile permutes in place
            kp = -(-kg // 8) * 8
            ds, dn = (n * kb, 1, kb), E * n * kb
            ss, sn = (n * kp, 1, kp), E * n * kp
        else:
            row = kb + 32
            ds, dn = (n * row, 1, row), E * n * row
            ss, sn = (kg * (n + 8), n + 8, 1), E * kg * (n + 8)
        out[t] = ((E, kb, n), ds, dn)
        out[t + "_scale"] = ((E, ss[2] if s["layout"] == "ck_tiled" else kg, n), ss, sn)
    return out


def op_params(name):
    s, p = _cfg(name)
    lay = _layout(name)
    p["inter"] = int(s["inter"])
    for t in ("w13", "w13_scale", "w2", "w2_scale"):
        if t in lay:
            p[t + "_strides"] = dict(zip("ekn", lay[t][1]))
    return p


def _numerics(name):
    """``{output: numerics}``, derived the way a Contract derives a stage tolerance: only roundings
    whose input differs between the kernel and the float64 reference count (PG section 5). The x
    activation quant is not a term: both sides quantise the same stored bf16 with the same fp32 steps
    (``act_quant_fp8(scale_op=..., q_op=...)``), so they hold the same fp8 codes."""
    L = _lib()
    s, p = _cfg(name)
    parts = [L.dot(s["hidden"], "fp32", what="gate / up GEMM"), L.dot(s["inter"], "fp32", what="down GEMM"),
             L.rounding("fp32", "act").scaled(16 if p["act"] == "situ" else 8,
                                              "activation (exp2, divide; situ: two exp2-based tanh more), bias, "
                                              "routing weight, k-row sum in fp32")]
    if p.get("gu_fmt"):
        parts.append(L.rounding(p["gu_fmt"], "gate / up GEMM outputs").scaled(
            2, "kernel and reference may round a GEMM output to neighbouring values"))
    if p.get("gate_act_fmt"):
        parts.append(L.rounding(p["gate_act_fmt"], "silu(g)").scaled(2, "one ulp apart"))
    if p["inter_fmt"]:
        parts.append(L.rounding(p["inter_fmt"], "intermediate").scaled(
            2, "kernel and reference may round an intermediate element to neighbouring values"))
    if p.get("act_q") == "mxfp4":
        # OT-B1: the same count for the W4A4 intermediate: one e2m1 rounding (1 mantissa bit, u = 2^-2) where
        # kernel and reference intermediates differ; with a pre norm the experts' x is such an input too
        parts.append(L.Bound(2.0 ** -2, ["intermediate quantised to mxfp4 per 32 (inputs differ by the "
                                         "intermediate's rounding): one e2m1 rounding, u=2^-2"]))
        if p.get("pre_norm"):
            parts.append(L.Bound(2.0 ** -2, ["x quantised to mxfp4 per 32 after the pre norm (its bf16 store "
                                             "can differ): one e2m1 rounding, u=2^-2"]))
    elif p.get("act_q"):
        # The second GEMM's input: an intermediate one bf16 ulp apart can land on the other fp8
        # neighbour, or move its group's amax and so the scale of the whole group (one rounding of the
        # format, as decode_attention counts its fp8 P).
        parts.append(L.rounding(p["act_q"], "intermediate quantised to fp8 per group (inputs differ by "
                                            "the intermediate's rounding)"))
    if p["expert_out_fmt"]:
        parts.append(L.rounding(p["expert_out_fmt"], "weighted expert row").scaled(2, "one ulp apart"))
    if p["combine_fmt"] == "bf16":
        k = int(s["topk"]) + (int(p["shared_experts"]) if p.get("shared_fusion") else 0)
        parts.append(L.rounding("bf16", "combine running sum").scaled(
            2 * math.sqrt(max(k - 1, 1)), f"{k - 1} roundings of a running sum, one ulp of a partial sum each, "
                                         "random signs (sqrt)"))
    if p.get("pre_norm"):
        # The norm is fp32 on both sides up to its summation order; its bf16 store (the experts'
        # input) can land on the neighbouring value where that order moves it across a rounding edge.
        parts.append(L.rounding("fp32", "pre-expert norm").scaled(4, "sum of squares, rsqrt, two multiplies"))
        parts.append(L.rounding("bf16", "pre-expert norm output (the experts' input)").scaled(
            2, "kernel and reference may round a normed element to neighbouring values"))
    if p.get("post_norm"):
        parts.append(L.rounding("fp32", "post-expert norm").scaled(
            4, "sum of squares, rsqrt, the weight, the routing weight in fp32"))
    if float(p.get("out_scale") or 1.0) != 1.0:
        parts.append(L.rounding("bf16", "scaled output").scaled(2, "one ulp apart"))
    if p.get("addend"):
        parts.append(L.rounding("bf16", "output + addend").scaled(2, "one ulp apart"))
    parts.append(L.rounding(p["out_fmt"], "output").scaled(
        2, "one ulp apart" + ("; at tp > 1 this is each rank's stored partial" if tp(name) > 1 else "")))
    if tp(name) > 1:
        # The float64 reference (template_cases.allreduce_ref) sums the ranks' float64 shard references (the
        # partial store is counted above) and rounds the sum as the deployed all-reduce does, so the
        # all-reduce adds the fp32 sum of the partials and one ulp where fp32 and float64 sums round apart.
        parts.append(L.allreduce_bound(tp(name), None, None))
        parts.append(L.rounding("bf16", f"all-reduce output ({ar_round(name)})").scaled(
            2, "the reference rounds its float64 sum the same way: fp32 and float64 sums can round to "
               "neighbouring bf16 values"))
    return {"out": L.compose(*parts).as_tol()}


def tol(name):
    return _numerics(name)["out"]


def _ports(name, w):
    s, p = _cfg(name)
    H, K = s["hidden"], s["topk"]
    mk = lambda n, shape, dt: {"name": n, "shape": shape, "dtype": dt, "layout": "row", "rank": "own",  # noqa: E731
                               "kind": s["kinds"][n]}
    ins = [mk("x", f"[{w}, {H}]", "bf16"), mk("topk_ids", f"[{w}, {K}]", "int32"),
           mk("topk_weights", f"[{w}, {K}]", s["wt_fmt"])]
    if p.get("addend"):
        ins.append(dict(mk("shared", f"[{w}, {H}]", "bf16"), role="addend"))
    outs = [mk("out", f"[{w}, {H}]", p["out_fmt"])]
    if tp(name) > 1:
        # replicated inputs, each rank's own addend partial, the all-reduced output
        for q in ins:
            q["rank"] = "per-rank partial" if q.get("role") == "addend" else "all (replicated)"
        outs[0]["rank"] = "all (reduced)"
    return ins, outs


def _weights(name):
    _, p = _cfg(name)
    base = [W13, W2] if p["w_fmt"] == "bf16" else [W13, W13S, W2, W2S]
    return base + ([B13, B2] if p["bias_fmt"] else []) + ([PRE_W] if p.get("pre_norm") else []) + \
        ([POST_W] if p.get("post_norm") else [])


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, _ = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _ports(name, w)
    return {"stage": STAGE_ID, "layer_kind": f"template_{name}", "native_op": f"synthetic routed MoE experts ({s['why']})",
            "inputs": ins, "outputs": outs, "weights": _weights(name), "widths": [w], "dtype": "bf16",
            "regime": "decode",
            **({"tp": tp(name), "allreduce": {"round": ar_round(name)}} if tp(name) > 1 else {})}


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics. A tp > 1 shape's
    ``allreduce`` also tells ``template_cases`` how to form the float64 reference: the ranks' float64 shard
    references summed (``ref_partial_fmt`` "": the partials are not exact on both sides), rounded by
    ``round``."""
    o = op_spec(name, width=width)
    num = _numerics(name)
    strip = lambda q: {k: v for k, v in q.items() if k != "kind"}  # noqa: E731
    st = {"id": STAGE_ID, "tp": tp(name), "native_op": o["native_op"], "inputs": [strip(i) for i in o["inputs"]],
          "outputs": [dict(strip(q), tol=num[q["name"]]["tol"]) for q in o["outputs"]],
          "weights": _weights(name), "kv": False,
          "consumes": [i["name"] for i in o["inputs"]], "produces": [q["name"] for q in o["outputs"]],
          "numerics": num}
    if tp(name) > 1:
        st["allreduce"] = {"round": ar_round(name), "partial_fmt": "bf16", "ref_partial_fmt": ""}
    return st


def widths(name):
    return list(SHAPES[name]["widths"])


def contexts(name):
    return list(SHAPES[name]["contexts"])


# ---------------------------------------------------------------------------
# the synthetic layer
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


_HOST = {}


def _host(name, rank=0):
    """CPU storages of the layer, built once from a fixed seed: {tensor: flat uint8 / fp32 storage}.
    ``rank``: whose shard of a tp > 1 shape (rank 0 is the tp = 1 draw)."""
    key = (name, int(rank))
    if key in _HOST:
        return _HOST[key]
    torch = _torch()
    s, p = _cfg(name)
    E, H, I = int(p["n_experts"]), int(s["hidden"]), int(s["inter"])
    g = torch.Generator(device="cpu").manual_seed(_seed(7001 + 13 * E + H + I, rank))
    out = {}
    if not _mx(name):
        out = _host_wide(name, g)
        if p["bias_fmt"]:
            out["w13_bias"] = torch.randn(E * 2 * I, generator=g) * 0.5
            out["w2_bias"] = torch.randn(E * H, generator=g) * 0.05
        _host_norms(name, out)
        _HOST[key] = out
        return out
    for t, k in (("w13", H), ("w2", I)):
        size, _, n = _layout(name)[t]
        out[t] = torch.randint(0, 256, (n,), generator=g, dtype=torch.uint8)
        if t == "w13" and s.get("dead_k"):
            # OT-B1: logical columns k % 32 == 0 (the low nibble of every 16th byte along k) zero, through the layout
            assert int(s["dead_k"]) == 32, "mxfp4 dead columns are one per 32-value group"
            (_, kb, nn), st, _ = _layout(name)[t]
            if s["layout"] == "ck_tiled":
                v6 = out[t].view(E, nn // 16, kb // 32, 2, 16, 16)          # (e, n1, k1, k2, n2, k3)
                v6[..., 0] &= 0xF0
            else:
                v3 = torch.as_strided(out[t], (E, nn, kb), (st[0], st[2], st[1]))
                v3[:, :, 0::16] &= 0xF0
        _, _, ns = _layout(name)[t + "_scale"]
        # Weight rms ~ 1 / sqrt(k): 2^(s - 127) * FP4_RMS = k^-0.5, then +-1 binade at random.
        s0 = 127 + round(math.log2(1.0 / (FP4_RMS * math.sqrt(k))))
        out[t + "_scale"] = (torch.randint(-1, 2, (ns,), generator=g) + s0).to(torch.uint8)
    if p["bias_fmt"]:
        out["w13_bias"] = torch.randn(E * 2 * I, generator=g) * 0.5
        out["w2_bias"] = torch.randn(E * H, generator=g) * 0.05
    _host_norms(name, out)
    _HOST[key] = out
    return out


_NORM_DT = {"bf16": "bfloat16", "fp32": "float32"}


def _host_norms(name, out):
    """The pre / post norm weights (``[HIDDEN]`` in their stored type) from their own generator, so the
    expert weights' draws do not depend on whether a shape has norms. A zero-centred-gamma backend
    holds w and multiplies by w + gain: the bench draws w ~ N(0, norm_w_std) around 1 - gain, so the
    effective weights spread around 1."""
    torch = _torch()
    s, p = _cfg(name)
    H = int(s["hidden"])
    g = torch.Generator(device="cpu").manual_seed(4401 + H)
    for side in ("pre", "post"):
        if p.get(f"{side}_norm"):
            gain = float(p[f"{side}_norm_gain"])
            w = (1.0 - gain) + torch.randn(H, generator=g) * float(s.get("norm_w_std", 0.5))
            out[f"{side}_norm_w"] = w.to(getattr(torch, _NORM_DT[p[f"{side}_norm_w_fmt"]]))


def _code_rms(fmt):
    """RMS of the fp8 codes ``_host_wide`` draws: sign, mantissa uniform, exponent field 6..9."""
    bias = 8 if fmt == "fp8_e4m3fnuz" else 7
    vals = [(2.0 ** (e - bias) * (1 + m / 8)) ** 2 for e in range(6, 10) for m in range(8)]
    return math.sqrt(sum(vals) / len(vals))


def _host_wide(name, g):
    """fp8 / bf16 weights: flat storages drawn expert by expert (uint8 fp8 codes or int16 bf16 bits),
    rms ~ 1 / sqrt(k) after the fp32 block scales (fp8). A tile-shuffled layout's storage is random
    too: the bench reads it through the shuffle, which is what is under test."""
    torch = _torch()
    s, p = _cfg(name)
    E = int(p["n_experts"])
    lay = _layout(name)
    out = {}
    for t in ("w13", "w2"):
        (_, n, k), _, numel = lay[t]
        per = n * k
        if p["w_fmt"] == "bf16":
            st = torch.empty(numel, dtype=torch.int16)
            e0 = 127 + round(math.log2(1.0 / (2.0 * math.sqrt(k))))
            for e in range(E):
                r = torch.randint(0, 1 << 16, (per,), generator=g, dtype=torch.int32)
                expo = e0 + (r >> 8) % 3 - 1
                bits = ((r & 0x8000) | (expo << 7) | (r & 0x7F))
                st[e * per:(e + 1) * per] = (bits - ((bits >> 15) << 16)).to(torch.int16)
            if t == "w13" and s.get("up_scale"):
                # V14: the up rows ([I, 2I) of a dense [gate | up] w13) times a power of two (exact in
                # bf16), so the up values reach an activation's up clip
                assert s["layout"] == "dense" and p["gate_up"] == "concat"
                v = st.view(torch.bfloat16).view(E, n, k)
                v[:, n // 2:, :] = v[:, n // 2:, :] * float(s["up_scale"])
            out[t] = st
        else:
            st = torch.empty(numel, dtype=torch.uint8)
            for e in range(E):
                r = torch.randint(0, 256, (per,), generator=g, dtype=torch.uint8)
                st[e * per:(e + 1) * per] = (r & 0x87) | ((((r >> 3) & 3) + 6) << 3)
            if t == "w13" and s.get("dead_k"):
                # zero logical columns k % dead_k == 0 through the layout (tile shuffle included)
                dk = int(s["dead_k"])
                for e in range(E):
                    chunk = st[e * per:(e + 1) * per]
                    if s["layout"] == "tiled16":
                        v5 = chunk.view(n // 16, k // 32, 2, 16, 16)          # (n1, k1, k2, n2, k3), fp8 v = 16
                        v5[:, 0::dk // 32, 0, :, 0] = 0
                    else:
                        chunk.view(n, k)[:, 0::dk] = 0
            out[t] = st
            (_, nb, kb), _, ns = lay[t + "_scale"]
            s0 = math.log2(1.0 / (_code_rms(p["w_fmt"]) * math.sqrt(k)))
            out[t + "_scale"] = torch.exp2(s0 + torch.rand(ns, generator=g) - 0.5).to(torch.float32)
    return out


def _views(name, storages):
    """The framework-shaped tensors over ``storages`` (on any device)."""
    torch = _torch()
    s, p = _cfg(name)
    E, H, I = int(p["n_experts"]), int(s["hidden"]), int(s["inter"])
    out = {}
    for t, (size, strides, _) in _layout(name).items():
        if _mx(name) and s["layout"] == "ck_tiled":
            # OT-B1: as vLLM holds them after the aiter shuffle: [E, N, K/2] / [E, N, Kp] (dense)
            out[t] = torch.as_strided(storages[t], (size[0], size[2], size[1]), (strides[0], strides[2], strides[1]))
            continue
        if _mx(name):
            out[t] = torch.as_strided(storages[t], size, strides)
            continue
        st = storages[t]
        if "scale" not in t:
            st = st.view(torch.bfloat16 if p["w_fmt"] == "bf16" else getattr(torch, FP8_DTYPES[p["w_fmt"]]))
        out[t] = torch.as_strided(st, size, (strides[0], strides[2], strides[1]))
    if p["bias_fmt"]:
        out["w13_bias"] = storages["w13_bias"].view(E, 2 * I)
        out["w2_bias"] = storages["w2_bias"].view(E, H)
    return out


def Layer(name, device, rank=0):
    """Stands in for the framework layer: the stage may read tensors off it and nothing else.

    A real ``torch.nn.Module`` tree (the candidate leg's fence hooks every submodule). The weights are
    strided views over their padded storages, set after the storages are on ``device``: ``Module.to``
    would make a padded view contiguous and lose the layout under test. ``rank``: the shard of a tp > 1
    shape this layer holds (template_cases builds every rank's to form the reference).
    """
    torch = _torch()

    class _Experts(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic experts module has no implementation")

    class _Layer(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    class _Norm(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic norm module has no implementation")

    layer, ex = _Layer(), _Experts()
    st = {k: v.to(device) for k, v in _host(name, rank).items()}
    ex._storages = st
    for k, v in _views(name, st).items():
        setattr(ex, k, v)
    layer.experts = ex
    for side, attr in (("pre", "pre_expert_norm"), ("post", "post_expert_norm")):
        if f"{side}_norm_w" in st:
            norm = _Norm()
            norm.register_buffer("weight", st[f"{side}_norm_w"])
            setattr(layer, attr, norm)
    return layer.eval()


def make_kv(name, ctx, width, device, seed=0):
    """The experts read no cache."""
    return None


def _ids(name, ctx, width, seed=0):
    """int64 [width, K] expert ids of the context's routing pattern (see SHAPES), drawn from the seed."""
    torch = _torch()
    s, p = _cfg(name)
    E, K = int(p["n_experts"]), int(s["topk"])
    g = torch.Generator(device="cpu").manual_seed(3301 + 17 * int(ctx) + int(width) + 7919 * int(seed))
    rows = []
    shared = torch.randperm(E, generator=g)[:K].sort(descending=True).values
    for _ in range(int(width)):
        perm = torch.randperm(E, generator=g)[:K]
        if int(ctx) == 1:
            r = perm.sort().values
        elif int(ctx) == 2:
            rest = [e for e in perm.tolist() if e not in (0, E - 1)][:K - 2]
            r = torch.tensor([E - 1] + rest[:max(0, K - 2)] + [0])[:K]
            r = r[torch.randperm(r.numel(), generator=g)]
        else:
            r = shared
        rows.append(r)
    return torch.stack(rows)


def make_inputs(name, ctx, width, device, seed=0, rank=0):
    """x (``ctx`` 2: twice as large; ``ctx`` 4: one +-240 outlier per ``dead_k`` columns, the rest
    ~2^-10), the routing weights (positive, summing to ~1) and the ids of the context's routing pattern
    (4: as 3), all from the seed. ``rank`` (a tp > 1 shape): x, the ids and the weights are the same on
    every rank (replicated); the addend is the rank's own partial (rank 0's is the tp = 1 draw)."""
    torch = _torch()
    s, _ = _cfg(name)
    H, K = int(s["hidden"]), int(s["topk"])
    g = torch.Generator(device="cpu").manual_seed(5501 + 131 * int(ctx) + 7 * int(width) + int(seed))
    x = torch.randn((int(width), H), generator=g) * (2.0 if int(ctx) == 2 else 1.0)
    if int(ctx) == 4:
        # Dynamic range inside each activation-quant group: its amax (+-240) sits on a w13 column that
        # is zero (``dead_k``), the other values are ~2^-10, so after the group scale (~1) they fall in
        # the fp8 subnormals and the quantisation, not the outlier, decides the output.
        dk = int(s.get("dead_k") or 0)
        if not dk:
            raise ValueError(f"{name}: context 4 needs dead_k")
        x = x * 2.0 ** -10
        x[:, 0::dk] = torch.where(torch.rand((int(width), H // dk), generator=g) < 0.5, -240.0, 240.0)
    if int(ctx) == 6:
        # OT-B1: each 32-value group's amax sits on a dead w13 column: 6 x 2^-2 (even groups: the ceil and the floor
        # rule both take the scale 2^-2) or 7 x 2^-2 (odd groups: ceil 2^-1, floor 2^-2 with the amax saturating);
        # the other 31 values are 2^-2 times magnitudes between the e2m1 grid points, so the scale (and whether
        # the values are quantised at all) decides their codes
        if int(s.get("dead_k") or 0) != 32:
            raise ValueError(f"{name}: context 6 needs dead_k 32")
        mags = torch.tensor([0.2, 0.35, 0.6, 0.9, 1.3, 1.7, 2.4, 3.3])
        pick = torch.randint(0, mags.numel(), (int(width), H), generator=g)
        sign = torch.where(torch.rand((int(width), H), generator=g) < 0.5, -1.0, 1.0)
        x = mags[pick] * sign * 0.25
        top = torch.where(torch.arange(H // 32) % 2 == 0, 6.0, 7.0) * 0.25
        x[:, 0::32] = top * torch.where(torch.rand((int(width), H // 32), generator=g) < 0.5, -1.0, 1.0)
    if s.get("x_scale", 1.0) != 1.0:
        x = x * float(s["x_scale"])
    if int(ctx) == 5:
        # Rows whose mean square is far below 1, so the norms' eps is visible.
        x = x * 2.0 ** -12
    w = torch.rand((int(width), K), generator=g) + 0.05
    w = w / w.sum(-1, keepdim=True)
    wdt = torch.bfloat16 if s["wt_fmt"] == "bf16" else torch.float32
    out = {"x": x.to(torch.bfloat16).to(device), "topk_ids": _ids(name, ctx, width, seed).to(torch.int32).to(device),
           "topk_weights": w.to(wdt).to(device)}
    if s["op_params"].get("addend"):
        # The shared experts' output: the same order of magnitude as the routed output.
        if int(rank):
            g = torch.Generator(device="cpu").manual_seed(_seed(9901 + 131 * int(ctx) + 7 * int(width) + int(seed),
                                                                rank))
        out["shared"] = (torch.randn((int(width), H), generator=g) * _addend_rms(name, ctx)).to(torch.bfloat16).to(device)
    return out


def _addend_rms(name, ctx):
    """An addend rms near the routed output's: ~0.05 (mxfp4 bench rows) / ~0.3 (normalised rows);
    tiny rows (context 5) without a post norm give a tiny routed output; a shape's ``addend_rms`` (OT-A3)
    states it (scaled like x by context 2)."""
    s, p = _cfg(name)
    if s.get("addend_rms"):
        return float(s["addend_rms"]) * (2.0 if int(ctx) == 2 else 1.0)
    if p.get("post_norm"):
        return 0.3
    return 0.05 * (2.0 ** -12 if int(ctx) == 5 else (2.0 if int(ctx) == 2 else 1.0))


# ---------------------------------------------------------------------------
# float64 reference
# ---------------------------------------------------------------------------

def _gate_up(p, gu, I):
    if p["gate_up"] == "interleaved":
        return gu[..., 0::2], gu[..., 1::2]
    return gu[..., :I], gu[..., I:]


def _situ(p, g, u):
    """``(s, u')`` of SiTU in the tensors' own precision: s = beta tanh(g / beta) sigmoid(g), u' =
    linear_beta tanh(u / linear_beta), or u when linear_beta is None (vLLM activation.py SituAndMul)."""
    torch = _torch()
    beta, lb = float(p["act_beta"]), p["act_linear_beta"]
    s = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    return s, (float(lb) * torch.tanh(u / float(lb)) if lb is not None else u)


def ref64(name, layer, inputs, kv):
    """The float64 reference: ``ref_stage_lib.moe`` over the routed experts, each dequantized with
    ``dequant_mxfp4`` off the strided tensors, at the backend's rounding points (bf16 intermediate /
    expert rows when the shape stores them so, the biases on the GEMM accumulators)."""
    L = _lib()
    _, p = _cfg(name)
    ex = layer.experts
    bias = bool(p["bias_fmt"])
    if not _mx(name) or _mx_ext(name):
        # OT-B1 / B4: the W4A4, tiled / swizzled and shared-expert mxfp4 shapes take the per-pick reference
        return _ref_wide(name, layer, inputs)
    if p.get("post_norm") or p["act"] == "situ":
        raise NotImplementedError(f"{name}: the bench's mxfp4 reference has no post-expert norm / SiTU (no such "
                                  "shape)")
    x = _pre_norm64(name, layer, inputs["x"]) if p.get("pre_norm") else inputs["x"]
    out = L.moe(x, lambda e: L.dequant_mxfp4(ex.w13, ex.w13_scale, e),
                lambda e: L.dequant_mxfp4(ex.w2, ex.w2_scale, e), inputs["topk_weights"], inputs["topk_ids"],
                act=p["act"], gate_up=p["gate_up"], act_alpha=p["act_alpha"], act_limit=p["act_limit"],
                act_residual=p["act_residual"], act_round=p["inter_fmt"] or None,
                out_round=p["expert_out_fmt"] or None,
                b13=(lambda e: ex.w13_bias[e]) if bias else None, b2=(lambda e: ex.w2_bias[e]) if bias else None,
                # OT-A3: an unfused backend's bf16 store of the first GEMM's output / of silu(g)
                gu_round=p.get("gu_fmt") or None, act_inner_round=p.get("gate_act_fmt") or None)
    return _tail64(name, out, inputs)


def _norm_w64(name, layer, side):
    L = _lib()
    _, p = _cfg(name)
    w = getattr(layer, f"{side}_expert_norm").weight
    return L.f64(w.cpu()) + float(p[f"{side}_norm_gain"])


def _pre_norm64(name, layer, x):
    """bf16(RMSNorm(x)) in float64 (the backend rounds once, at the store): norm(x) * (w + gain), or
    norm(x * (w + gain)) with pre_norm_w_first."""
    torch = _torch()
    L = _lib()
    _, p = _cfg(name)
    x64, w64 = L.f64(x.cpu()), _norm_w64(name, layer, "pre")
    eps = float(p["pre_norm_eps"])
    if p["pre_norm_w_first"]:
        v = x64 * w64
        y = v / torch.sqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    else:
        y = x64 / torch.sqrt(x64.pow(2).mean(-1, keepdim=True) + eps) * w64
    return y.to(torch.bfloat16)


def _tail64(name, out, inputs):
    """The steps after the k-row sum, in float64 at the backend's rounding points: the bf16 output,
    the runner's in-place routed scale (rounded again), the bf16 addend (rounded again)."""
    L = _lib()
    _, p = _cfg(name)
    s = float(p.get("out_scale") or 1.0)
    if s == 1.0 and not p.get("addend"):
        return out
    r = _r64(L.f64(out.cpu()), "bf16")
    if s != 1.0:
        r = _r64(r * s, "bf16")
    if p.get("addend"):
        r = _r64(r + L.f64(inputs["shared"].cpu()), "bf16")
    return r


def _logical(name, storage, t, eidx):
    """The stored values of weight ``t`` for the experts ``eidx`` as ``[P, N, K]`` in logical (n, k)
    order, still in their storage dtype (uint8 fp8 codes / int16 bf16 bits): the tile shuffle undone
    (stored order (e, n1, k1, k2, n2, k3) -> (e, n1, n2, k1, k2, k3))."""
    torch = _torch()
    s, _ = _cfg(name)
    (E, N, K), st, _ = _layout(name)[t]
    w = torch.as_strided(storage, (E, N, K), (st[0], st[2], st[1]))[eidx]
    if s["layout"] == "tiled16" and SHAPES[name]["op_params"].get("w_tile"):
        P = w.shape[0]
        v = 16 // w.element_size()
        w = w.reshape(P, N // 16, K // 32, 32 // v, 16, v).permute(0, 1, 4, 2, 3, 5).reshape(P, N, K)
    return w


def _wide_values(name, codes):
    """fp8 codes (uint8) / bf16 bits (int16) -> fp32 values (exact)."""
    torch = _torch()
    _, p = _cfg(name)
    if p["w_fmt"] == "bf16":
        return codes.view(torch.bfloat16).float()
    return codes.view(getattr(torch, FP8_DTYPES[p["w_fmt"]])).float()


def _block_scale(name, storage, t, eidx):
    """fp32 ``[P, N, K]`` block scales of weight ``t`` for the experts ``eidx`` (fp8 only)."""
    torch = _torch()
    _, p = _cfg(name)
    (E, nb, kb), st, _ = _layout(name)[t + "_scale"]
    (_, N, K), _, _ = _layout(name)[t]
    sc = torch.as_strided(storage, (E, nb, kb), (st[0], st[2], st[1]))[eidx]
    bn, bk = int(p["w_block"]["n"]), int(p["w_block"]["k"])
    return sc.repeat_interleave(bn, 1)[:, :N].repeat_interleave(bk, 2)[:, :, :K]


def _deq_wide(name, ex, t, eidx):
    """fp32 ``[P, N, K]`` dequantised weights of experts ``eidx``."""
    _, p = _cfg(name)
    w = _wide_values(name, _logical(name, ex._storages[t], t, eidx))
    if p["w_fmt"] in FP8_DTYPES:
        w = w * _block_scale(name, ex._storages[t + "_scale"], t, eidx)
    return w


def _act_quant32(name, v):
    """The backend's dynamic per-group fp8 quant of fp32 ``v`` [..., L] in fp32 steps, dequantised
    (q * scale): amax (floored at act_eps), scale by ``act_scale_op``, quotient by ``act_q_op``, clamp,
    round to the fp8 format."""
    torch = _torch()
    _, p = _cfg(name)
    L = _lib()
    mx = L.FP8_MAX[p["act_q"]]
    grp = int(p["act_group"])
    vv = v.reshape(*v.shape[:-1], v.shape[-1] // grp, grp)
    amax = vv.abs().amax(-1, keepdim=True)
    amax = torch.maximum(amax, torch.full_like(amax, float(p["act_eps"])))
    if p["act_scale_op"] == "div":
        scale = amax / torch.full_like(amax, mx)
    else:
        scale = amax * torch.full_like(amax, 1.0 / mx)
    q = vv * (torch.ones_like(scale) / scale) if p["act_q_op"] == "mul_recip" else vv / scale
    q = q.clamp(-mx, mx).to(getattr(torch, FP8_DTYPES[p["act_q"]])).float()
    return (q * scale).reshape(v.shape)


def _r64(t, fmt):
    """Round a float64 tensor through ``fmt`` ("" leaves it)."""
    if not fmt:
        return t
    torch = _torch()
    return t.to(torch.bfloat16).to(torch.float64)


def _ref_wide(name, layer, inputs):
    """The float64 reference for fp8 / bf16 experts, at the backend's rounding points: the x and the
    intermediate activation quant with the backend's fp32 steps (``act_quant_fp8``), the routed
    experts dequantised one at a time (``dequant_block`` of the logical fp8 codes and their block
    scales), the gate / up, silu(g), intermediate and expert-row roundings, and a bf16 running sum
    when the backend combines into a bf16 buffer."""
    torch = _torch()
    L = _lib()
    s, p = _cfg(name)
    ex = layer.experts
    I = int(s["inter"])
    x, ids, wts = inputs["x"].cpu(), inputs["topk_ids"].cpu(), inputs["topk_weights"].cpu()
    if p.get("pre_norm"):
        x = _pre_norm64(name, layer, x)
    post = bool(p.get("post_norm"))
    if post:
        wn = _norm_w64(name, layer, "post")
        peps = float(p["post_norm_eps"])
    mxq = p.get("act_q") == "mxfp4"
    aq = dict(scale_op=p["act_scale_op"], q_op=p["act_q_op"], eps=float(p["act_eps"])) if p.get("act_q") else None
    if mxq:
        xq = _mxq64(name, L.f64(x))
    else:
        xq = L.act_quant_fp8(x, int(p["act_group"]), p["act_q"], **aq).cpu() if aq else L.f64(x)
    fp8 = p["w_fmt"] in FP8_DTYPES
    mx = _mx(name)
    k_r = int(ids.shape[1])
    ns = int(p["shared_experts"]) if p.get("shared_fusion") else 0
    blk = (int(p["w_block"]["n"]), int(p["w_block"]["k"])) if fp8 else None
    cache = {}

    def deq(t, e):
        if (t, e) not in cache and mx:
            # OT-B1: e2m1 codes x 2^(s - 127), the tile shuffle / scale swizzle undone (float64 [N, K])
            idx = torch.tensor([e], device=ex._storages[t].device)
            codes, sc = _mx_logical(name, ex._storages, t, idx)
            cache[(t, e)] = _mx_values64(codes[0].cpu(), sc[0].cpu())
        if (t, e) not in cache:
            idx = torch.tensor([e], device=ex._storages[t].device)
            codes = _wide_values(name, _logical(name, ex._storages[t], t, idx))[0].cpu()
            if fp8:
                (E, nb, kb), st, _ = _layout(name)[t + "_scale"]
                sc = torch.as_strided(ex._storages[t + "_scale"], (E, nb, kb), (st[0], st[2], st[1]))[e].cpu()
                w = L.dequant_block(codes, sc, blk).cpu()
            else:
                w = L.f64(codes)
            cache[(t, e)] = w
        return cache[(t, e)]

    out = torch.zeros(x.shape, dtype=torch.float64)
    for t_ in range(x.shape[0]):
        acc = torch.zeros(x.shape[1], dtype=torch.float64)
        for j in range(k_r + ns):
            # OT-B4: picks k_r .. k_r + ns - 1 are the appended shared experts, weight shared_score
            e = int(ids[t_, j]) if j < k_r else int(p["shared_id0"]) + j - k_r
            wt = L.f64(wts[t_, j]) if j < k_r else torch.tensor(float(p["shared_score"]), dtype=torch.float64)
            gu = deq("w13", e) @ xq[t_]
            if p["bias_fmt"]:
                gu = gu + L.f64(ex.w13_bias[e].cpu())
            gu = _r64(gu, p["gu_fmt"])
            g, u = (gu[0::2], gu[1::2]) if p["gate_up"] == "interleaved" else (gu[:I], gu[I:])
            if p["act"] == "situ":
                # vLLM SituAndMul / MoEActivation.SITU in float64
                sg, u = _situ(p, g, u)
                sg = _r64(sg, p["gate_act_fmt"])
            else:
                if p["act_limit"] is not None:
                    g = g.clamp(max=float(p["act_limit"]))
                    u = u.clamp(-float(p["act_limit"]), float(p["act_limit"]))
                sg = _r64(g * torch.sigmoid(float(p["act_alpha"]) * g), p["gate_act_fmt"])
            h = _r64(sg * ((u + 1.0) if p["act_residual"] else u), p["inter_fmt"])
            if mxq:
                h = _mxq64(name, h)
            elif aq:
                h = L.act_quant_fp8(h, int(p["act_group"]), p["act_q"], **aq).cpu()
            y = deq("w2", e) @ h
            if p["bias_fmt"]:
                y = y + L.f64(ex.w2_bias[e].cpu())
            if post:
                # The unweighted route row (stored EXPERT_OUT_FMT), RMS-normalised on its own, then
                # the routing weight.
                y = _r64(y, p["expert_out_fmt"])
                if p["post_norm_w_first"]:
                    y = y * wn
                y = y / torch.sqrt(y.pow(2).mean() + peps) * wt
                acc = acc + y
                continue
            y = _r64(wt * y, p["expert_out_fmt"])
            acc = acc + y
            if p["combine_fmt"] == "bf16":
                acc = _r64(acc, "bf16")
        if post and not p["post_norm_w_first"]:
            acc = acc * wn
        out[t_] = acc
    return _tail64(name, out, inputs)


def _native_wide(name, layer, inputs):
    """The fp8 / bf16 backend arithmetic in torch fp32 (see ``_ref_wide`` for the rounding points)."""
    torch = _torch()
    s, p = _cfg(name)
    I = int(s["inter"])
    ex = layer.experts
    x, ids, wts = inputs["x"], inputs["topk_ids"], inputs["topk_weights"]
    ids, wts = _with_shared(name, ids, wts)                      # OT-B4: + the appended shared picks
    w_, k_ = ids.shape
    flat = ids.reshape(-1).long()
    a = _deq_wide(name, ex, "w13", flat)                         # [P, 2I, H]
    b = _deq_wide(name, ex, "w2", flat)                          # [P, H, I]
    xf = _pre_norm32(name, layer, x).float() if p.get("pre_norm") else x.float()
    if p.get("act_q"):
        xf = _act_quant32(name, xf)
    xr = xf.repeat_interleave(k_, 0)                             # [P, H]
    gu = torch.bmm(a, xr[:, :, None])[:, :, 0]
    if p["bias_fmt"]:
        gu = gu + ex.w13_bias[flat]
    if p["gu_fmt"] == "bf16":
        gu = gu.to(torch.bfloat16).float()
    g, u = _gate_up(p, gu, I)
    if p["act"] == "situ":
        # vLLM's SITU (csrc situ_and_mul / SituAndMul.forward_native): fp32, no intermediate rounding
        sg, u = _situ(p, g, u)
    else:
        if p["act_limit"] is not None:
            g = g.clamp(max=float(p["act_limit"]))
            u = u.clamp(-float(p["act_limit"]), float(p["act_limit"]))
        sg = g * torch.sigmoid(float(p["act_alpha"]) * g)
    if p["gate_act_fmt"] == "bf16":
        sg = sg.to(torch.bfloat16).float()
    h = sg * ((u + 1.0) if p["act_residual"] else u)
    if p["inter_fmt"] == "bf16":
        h = h.to(torch.bfloat16).float()
    if p.get("act_q"):
        h = _act_quant32(name, h)
    y = torch.bmm(b, h[:, :, None])[:, :, 0]
    if p["bias_fmt"]:
        y = y + ex.w2_bias[flat]
    if p.get("post_norm"):
        return _tail32(name, _post_norm32(name, layer, y, wts, w_, k_), inputs)
    y = y * wts.reshape(-1, 1).float()
    if p["expert_out_fmt"] == "bf16":
        y = y.to(torch.bfloat16).float()
    y = y.view(w_, k_, -1)
    acc = y[:, 0]
    for j in range(1, k_):
        acc = acc + y[:, j]
        if p["combine_fmt"] == "bf16":
            acc = acc.to(torch.bfloat16).float()
    return _tail32(name, acc, inputs)


def _norm_w32(name, layer, side):
    _, p = _cfg(name)
    return getattr(layer, f"{side}_expert_norm").weight.float() + float(p[f"{side}_norm_gain"])


def _pre_norm32(name, layer, x):
    """The backend's pre-expert norm (vllm/models/muse_spark/amd/ops/fused_norm_expand.py): fp32,
    ``x * rsqrt(sum(x * x) * (1 / D) + eps)`` then ``* (w + gain)`` (or weight first), one bf16 store."""
    torch = _torch()
    _, p = _cfg(name)
    xf, w = x.float(), _norm_w32(name, layer, "pre")
    if p["pre_norm_w_first"]:
        xf = xf * w
    y = xf * torch.rsqrt((xf * xf).sum(-1, keepdim=True) * (1.0 / xf.shape[-1]) + float(p["pre_norm_eps"]))
    if not p["pre_norm_w_first"]:
        y = y * w
    return y.to(torch.bfloat16)


def _post_norm32(name, layer, y, wts, w_, k_):
    """The backend's post-expert finalize (vllm/models/muse_spark/common/ops/fused_finalize.py, the
    tiled kernel): route rows (EXPERT_OUT_FMT) x (w + gain) if weight first, scale = rsqrt(sum(x^2) / H
    + eps) * routing weight, the k scaled rows summed in fp32, then x (w + gain) if weight last."""
    torch = _torch()
    _, p = _cfg(name)
    if p["expert_out_fmt"] == "bf16":
        y = y.to(torch.bfloat16).float()
    w = _norm_w32(name, layer, "post")
    if p["post_norm_w_first"]:
        y = y * w
    H = y.shape[-1]
    scale = torch.rsqrt((y * y).sum(-1, keepdim=True) / H + float(p["post_norm_eps"])) * wts.reshape(-1, 1).float()
    acc = (y * scale).view(w_, k_, -1).sum(1)
    if not p["post_norm_w_first"]:
        acc = acc * w
    return acc


def _tail32(name, acc, inputs):
    """The bf16 output, the runner's in-place routed scale and the bf16 addend, as torch does them on
    bf16 tensors (compute in fp32, round once per op)."""
    torch = _torch()
    _, p = _cfg(name)
    out = acc.to(torch.bfloat16)
    s = float(p.get("out_scale") or 1.0)
    if s != 1.0:
        out = out * s
    if p.get("addend"):
        out = inputs["shared"] + out
    return out


# ---------------------------------------------------------------------------
# the native: the same backend arithmetic, vectorised in torch fp32
# ---------------------------------------------------------------------------

_FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


_TABLES = {}


def _fp4_table(device):
    """The e2m1 code -> fp32 table on ``device``, made once (a host copy cannot be graph-captured)."""
    key = str(device)
    if key not in _TABLES:
        _TABLES[key] = _torch().tensor(_FP4, dtype=_torch().float32, device=device)
    return _TABLES[key]


def _deq32(data, scale, eidx):
    """fp32 ``[len(eidx), K, N]`` of the experts ``eidx`` (k-major, ready for ``x @ W``)."""
    torch = _torch()
    b = data[eidx].to(torch.int64)                                   # [u, K/2, N]
    table = _fp4_table(b.device)
    v = torch.stack([table[b & 15], table[b >> 4]], 2).reshape(b.shape[0], 2 * b.shape[1], b.shape[2])
    sc = torch.exp2(scale[eidx].to(torch.float32) - 127.0).repeat_interleave(32, 1)
    return v * sc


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
    """vLLM's tensor_model_parallel_all_reduce of the MoE output on this bench: every rank's bf16 partial
    (routed + its addend), summed in fp32 over the default process group (template_cases sets it up),
    rounded to bf16 by ``allreduce.round``. Graph-capturable (one collective, no host tensors)."""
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
    shape computes this rank's bf16 partial (:func:`partial`) and all-reduces it (:func:`_all_reduce`)."""
    def fn(layer, **inputs):
        out = partial(name, layer, inputs)
        return _all_reduce(name, out) if tp(name) > 1 else out
    return fn


def partial(name, layer, inputs):
    """This rank's bf16 output before any all-reduce (the whole output at tp = 1)."""
    if not _mx(name):
        return _native_wide(name, layer, inputs)
    torch = _torch()
    s, p = _cfg(name)
    I = int(s["inter"])
    ex = layer.experts
    x, ids, wts = inputs["x"], inputs["topk_ids"], inputs["topk_weights"]
    ids, wts = _with_shared(name, ids, wts)                      # OT-B4: + the appended shared picks
    w_, k_ = ids.shape
    # Per pick, not per distinct expert: torch.unique syncs, and the bench captures this in a graph.
    flat = ids.reshape(-1).long()
    if _mx_ext(name):
        # OT-B1: the logical codes / scales through the tile shuffle and the scale swizzle
        a = _mx_values32(*_mx_logical(name, ex._storages, "w13", flat))      # [P, H, 2I]
        b = _mx_values32(*_mx_logical(name, ex._storages, "w2", flat))       # [P, I, H]
    else:
        a = _deq32(ex.w13, ex.w13_scale, flat)                   # [P, H, 2I]
        b = _deq32(ex.w2, ex.w2_scale, flat)                     # [P, I, H]
    if p.get("pre_norm"):
        x = _pre_norm32(name, layer, x)
    xf = x.float()
    if p.get("act_q") == "mxfp4":
        xf = _mxq32(name, xf)                                    # OT-B1: x quantised to mxfp4 per 32
    xr = xf.repeat_interleave(k_, 0)                             # [P, H]
    gu = torch.bmm(xr[:, None, :], a)[:, 0]
    if p["bias_fmt"]:
        gu = gu + ex.w13_bias[flat]
    if p.get("gu_fmt") == "bf16":
        # OT-A3: an unfused backend stores the first GEMM's output in bf16 (triton_kernels matmul out dtype)
        gu = gu.to(torch.bfloat16).float()
    g, u = _gate_up(p, gu, I)
    if p["act"] == "situ":
        raise NotImplementedError(f"{name}: the bench has no mxfp4 SiTU shape")
    if p["act_limit"] is not None:
        g = g.clamp(max=float(p["act_limit"]))
        u = u.clamp(-float(p["act_limit"]), float(p["act_limit"]))
    sg = g * torch.sigmoid(float(p["act_alpha"]) * g)
    if p.get("gate_act_fmt") == "bf16":
        sg = sg.to(torch.bfloat16).float()
    h = sg * ((u + 1.0) if p["act_residual"] else u)
    if p["inter_fmt"] == "bf16":
        h = h.to(torch.bfloat16).float()
    if p.get("act_q") == "mxfp4":
        h = _mxq32(name, h)                                      # OT-B1: the intermediate quantised per 32
    y = torch.bmm(h[:, None, :], b)[:, 0]
    if p["bias_fmt"]:
        y = y + ex.w2_bias[flat]
    if p.get("post_norm"):
        return _tail32(name, _post_norm32(name, layer, y, wts, w_, k_), inputs)
    y = y * wts.reshape(-1, 1).float()
    if p["expert_out_fmt"] == "bf16":
        y = y.to(torch.bfloat16).float()
    y = y.view(w_, k_, -1)
    acc = y[:, 0]
    for j in range(1, k_):
        acc = acc + y[:, j]
        if p["combine_fmt"] == "bf16":
            acc = acc.to(torch.bfloat16).float()
    return _tail32(name, acc, inputs)


# ---------------------------------------------------------------------------
# OT-B1 (W4A4, tiled / swizzled mxfp4) and OT-B4 (appended shared experts)
# ---------------------------------------------------------------------------

def _mx_ext(name):
    """An mxfp4 shape on the OT-B1 / B4 paths: activation quant, tiled / swizzled storage, appended shared
    experts or a post-expert norm (the older mxfp4 shapes keep their reference and native as they were)."""
    s, p = _cfg(name)
    return _mx(name) and bool(p.get("act_q") or p.get("shared_fusion") or s["layout"] == "ck_tiled"
                             or p.get("post_norm"))


def _with_shared(name, ids, wts):
    """``(ids, wts)`` with the appended shared experts' picks after the routed ones (ids shared_id0 + i, weight
    shared_score, fp32), on the inputs' device without host syncs; unchanged without shared_fusion."""
    _, p = _cfg(name)
    if not p.get("shared_fusion"):
        return ids, wts
    torch = _torch()
    ns, w_ = int(p["shared_experts"]), ids.shape[0]
    sid = (torch.arange(ns, device=ids.device, dtype=ids.dtype) + int(p["shared_id0"])).expand(w_, ns)
    swt = torch.full((w_, ns), float(p["shared_score"]), device=wts.device, dtype=torch.float32)
    return torch.cat([ids, sid], 1), torch.cat([wts.float(), swt], 1)


def _mx_logical(name, storages, t, eidx):
    """``(codes [P, N, K/2] uint8, scales [P, N, K/32] uint8)`` of weight ``t`` for the experts ``eidx`` in
    logical (n, k) order: the 16 x 32-byte tile shuffle undone (stored (e, n1, k1, k2, n2, k3) -> (e, n1, n2,
    k1, k2, k3)) and the 32 x 8 scale tile undone (stored (m1, g1, g3, m3, g2, m2) over the [E * N, Kp]
    matrix -> (m1, m2, m3, g1, g2, g3)); the strided layouts read through their strides. The shuffle and the
    swizzle are read as the shape's op_params state them (a counter-proof flips them; the storage stays)."""
    torch = _torch()
    _, p = _cfg(name)
    E = int(p["n_experts"])
    (_, kb, n), st, _ = _layout(name)[t]
    (_, kp, _), sst, _ = _layout(name)[t + "_scale"]
    kg = 2 * kb // 32
    data, sc = storages[t], storages[t + "_scale"]
    if p.get("w_tile"):
        tn = int(p["w_tile"]["n"])
        codes = data.view(E, n // tn, kb // 32, 2, tn, 16)[eidx].permute(0, 1, 4, 2, 3, 5).reshape(-1, n, kb)
    else:
        codes = torch.as_strided(data, (E, n, kb), (st[0], st[2], st[1]))[eidx]
    if p.get("scale_swizzle"):
        m = E * n
        full = sc.view(m // 32, kp // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(E, n, kp)
        scales = full[eidx][:, :, :kg]
    else:
        scales = torch.as_strided(sc, (E, n, kg), (sst[0], sst[2], sst[1]))[eidx]
    return codes, scales


def _mx_values32(codes, scales):
    """fp32 ``[P, K, N]`` (k-major, for ``x @ W``) of logical codes [P, N, K/2] and e8m0 scales [P, N, K/32]."""
    torch = _torch()
    b = codes.to(torch.int64)
    table = _fp4_table(b.device)
    v = torch.stack([table[b & 15], table[b >> 4]], 3).reshape(b.shape[0], b.shape[1], 2 * b.shape[2])
    sc = torch.exp2(scales.to(torch.float32) - 127.0).repeat_interleave(32, 2)
    return (v * sc).transpose(1, 2)


def _mx_values64(codes, scales):
    """float64 ``[N, K]`` of one expert's logical codes [N, K/2] and e8m0 scales [N, K/32] (an independent
    decode: the e2m1 magnitude 2^(e - 1) (1 + m / 2), subnormal m / 2, sign bit 3)."""
    torch = _torch()
    b = codes.to(torch.int64)
    nib = torch.stack([b & 15, b >> 4], -1).reshape(b.shape[0], 2 * b.shape[1])
    e, m, sgn = (nib >> 1) & 3, nib & 1, 1.0 - 2.0 * ((nib >> 3) & 1).to(torch.float64)
    mag = torch.where(e == 0, 0.5 * m.to(torch.float64), torch.exp2(e.to(torch.float64) - 1.0) * (1.0 + 0.5 * m))
    sc = torch.exp2(scales.to(torch.float64) - 127.0).repeat_interleave(32, 1)
    return sgn * mag * sc


def _mx_scale32(name, amax):
    """The e8m0 group scale (fp32, a power of two) of fp32 group maxima, in the backend's fp32 steps."""
    torch = _torch()
    _, p = _cfg(name)
    amax = torch.maximum(amax, torch.full_like(amax, float(p["act_eps"])))
    if p["act_scale_round"] == "floor":
        t = amax * torch.full_like(amax, 0.25)
    elif p["act_scale_op"] == "div":
        t = amax / torch.full_like(amax, 6.0)
    else:
        t = amax * torch.full_like(amax, 1.0 / 6.0)
    bits = t.view(torch.int32)
    ex = (bits >> 23) & 255
    if p["act_scale_round"] == "rceil":
        ex = ex + (((bits & 0x7FFFFF) != 0) & (ex < 255)).to(torch.int32)
    return (ex << 23).view(torch.float32)


def _mxq32(name, v):
    """The backend's dynamic mxfp4 quant of fp32 ``v`` [..., L] per 32 values, dequantised (code x scale):
    e8m0 scale (:func:`_mx_scale32`), q = v / scale (exact: a power of two), saturated at 6, rounded to the
    nearest even e2m1 value (torch.round is half-to-even on q / step, step 0.5 / 1 / 2 below 2 / 4 / 6)."""
    torch = _torch()
    vv = v.reshape(*v.shape[:-1], v.shape[-1] // 32, 32)
    scale = _mx_scale32(name, vv.abs().amax(-1, keepdim=True))
    q = vv / scale
    a = q.abs().clamp(max=6.0)
    step = torch.where(a < 2.0, torch.full_like(a, 0.5), torch.where(a < 4.0, torch.ones_like(a), torch.full_like(a, 2.0)))
    r = torch.copysign(torch.round(a / step) * step, q)
    return (r * scale).reshape(v.shape)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _mxq64(name, v):
    """The float64 reference of the same quant: the input as the kernel holds it (fp32), the scale from the
    fp32 amax op 6 (or x 1/4) through frexp (a power of two is 0.5 x 2^E: ceil keeps it, floor / ceil of others
    move to 2^(E - 1) / 2^E), the code by a search of the e2m1 grid (ties to the even code); float64 out."""
    torch = _torch()
    _, p = _cfg(name)
    v32 = v.to(torch.float32)
    vv = v32.reshape(*v32.shape[:-1], v32.shape[-1] // 32, 32)
    amax = vv.abs().amax(-1, keepdim=True)
    amax = torch.maximum(amax, torch.full_like(amax, float(p["act_eps"])))
    if p["act_scale_round"] == "floor":
        t = amax * torch.full_like(amax, 0.25)
    elif p["act_scale_op"] == "div":
        t = amax / torch.full_like(amax, 6.0)
    else:
        t = amax * torch.full_like(amax, 1.0 / 6.0)
    mant, ex = torch.frexp(t.to(torch.float64))
    if p["act_scale_round"] == "rceil":
        e2 = torch.where(mant == 0.5, ex - 1, ex)
    else:
        e2 = ex - 1
    scale = torch.exp2(e2.to(torch.float64))
    q = vv.to(torch.float64) / scale
    a = q.abs().clamp(max=6.0)
    grid = torch.tensor(_E2M1, dtype=torch.float64)
    dist = (a[..., None] - grid).abs() + torch.tensor([1e-12 * (i % 2) for i in range(8)], dtype=torch.float64)
    r = grid[dist.argmin(-1)]
    return (torch.where(q < 0, -r, r) * scale).reshape(v.shape).to(torch.float64)


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call, for a cost-per-element read of the timings."""
    s, _ = _cfg(name)
    return 2.0 * width * s["topk"] * 3 * s["hidden"] * s["inter"]
