"""op template ``router_topk`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage spec
and per-output tolerances, a random gate weight (and bias), the float64 reference and ``native``, a
vectorised torch implementation of the same backend arithmetic that serves as the baseline leg and
the speed denominator.

The expert ids are compared exactly, so the bench has to keep the comparison honest about near ties:
``make_inputs`` redraws any row whose float64 routing decisions (the order of the picked experts, the
k-th / (k+1)-th boundary, the kept-group boundary, a bf16 logit rounding that would move a weight) sit
inside the fp32 noise of the kernel, and deliberately duplicates a few gate rows (with their bias) so
that **exact** ties occur and test the tie-break. ``template.md`` spells the rule out.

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


# Each entry is one verified configuration: ``hidden`` / ``topk`` / widths / port kinds shape the task,
# ``op_params`` is what the backend does (params.py). ``from_test_model`` marks the shapes taken from
# the model the workflow is developed on; a template needs at least two that are not, so that passing
# is evidence of generality rather than of fitting one checkpoint.
#
# ``contexts`` are input distributions, see ``make_inputs``: 1 plain, 2 logits twice as wide, 3 rows
# pulled toward a few "hot" experts (the duplicated ones when there are any), so ties and the
# top-k boundary are exercised. ``dup_pairs`` gate rows (and bias entries) are copies of others.
SHAPES = {
    "sig_bias_e256_k8": {
        "why": "sigmoid scores with an fp32 score-correction bias picking the experts, one group, "
               "renormalised with a 1e-20 epsilon, fp32 logits of a bf16 gate weight, aiter's packed-key "
               "top-k (ties to the higher id, ids sorted ascending, weight = fp32(s + b) - b)",
        "from_test_model": True,
        "hidden": 4096, "topk": 8, "widths": [1], "contexts": [1, 2, 3], "dup_pairs": 0,
        "kinds": {"x": "handoff", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 256, "scoring": "sigmoid", "logits_fmt": "", "weight_fmt": "bf16",
                      "bias_fmt": "fp32", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 1.0, "tie_break": "higher_id",
                      "id_order": "expert_asc", "unbias": "fp32_sub", "renorm_eps": 1e-20,
                      "weight_out_fmt": "fp32"},
    },
    "softmax_e128_k8_bf16logits_w2": {
        "why": "softmax over bf16 logits (a plain bf16 gate GEMM feeding aiter's flat top-k), no bias, "
               "renormalised, weights stored in bf16, ties to the higher id with duplicated gate rows "
               "(exact ties), ids sorted ascending, x a layer input, width 2",
        "from_test_model": False,
        "hidden": 2048, "topk": 8, "widths": [2], "contexts": [1, 2, 3], "dup_pairs": 4,
        "kinds": {"x": "layer_input", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 128, "scoring": "softmax", "logits_fmt": "bf16", "weight_fmt": "bf16",
                      "bias_fmt": "", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 1.0, "tie_break": "higher_id",
                      "id_order": "expert_asc", "unbias": "", "renorm_eps": 0.0, "weight_out_fmt": "bf16"},
    },
    "grouped_top2_sig_e64_f32w_w3": {
        "why": "grouped top-k (8 groups, keep 3, group score = sum of the top-2 biased scores) with a "
               "bf16 bias, an fp32 gate weight, routed scaling 2.5, weights to the layer, width 3",
        "from_test_model": False,
        "hidden": 1536, "topk": 6, "widths": [3], "contexts": [1, 2, 3], "dup_pairs": 2,
        "kinds": {"x": "handoff", "topk_weights": "layer_output", "topk_ids": "handoff"},
        "op_params": {"n_experts": 64, "scoring": "sigmoid", "logits_fmt": "", "weight_fmt": "fp32",
                      "bias_fmt": "bf16", "n_group": 8, "topk_group": 3, "group_score": "top2_sum",
                      "renormalize": True, "routed_scale": 2.5, "tie_break": "lower_id",
                      "id_order": "score_desc", "unbias": "", "renorm_eps": 0.0, "weight_out_fmt": "fp32"},
    },
    "grouped_max_softmax_e160_norenorm_w2": {
        "why": "softmax, grouped top-k by group max (8 groups of 20, keep 3), not renormalised, routed "
               "scaling 16, 160 experts (3 per lane, a partly empty last slot), ids to the layer",
        "from_test_model": False,
        "hidden": 2560, "topk": 6, "widths": [2], "contexts": [1, 2, 3], "dup_pairs": 0,
        "kinds": {"x": "handoff", "topk_weights": "handoff", "topk_ids": "layer_output"},
        "op_params": {"n_experts": 160, "scoring": "softmax", "logits_fmt": "", "weight_fmt": "bf16",
                      "bias_fmt": "", "n_group": 8, "topk_group": 3, "group_score": "max",
                      "renormalize": False, "routed_scale": 16.0, "tie_break": "lower_id",
                      "id_order": "score_desc", "unbias": "", "renorm_eps": 0.0, "weight_out_fmt": "fp32"},
    },
    # V7 (2026-11-14): typical config.json values of two models that are not the development model
    # (no local checkpoints), with the op_params that knowledge/backends/vllm/aiter_fp8_block_moe.json
    # and unquantized_moe.json resolve for them on gfx942 with VLLM_ROCM_USE_AITER=1.
    "noaux_grouped_sig_bf16bias_e256_k8_h7168_w2": {
        "why": "DeepSeek-V3 style noaux_tc routing (config: hidden 7168, n_routed_experts 256, "
               "num_experts_per_tok 8, n_group 8, topk_group 4, scoring_func sigmoid, "
               "routed_scaling_factor 2.5, norm_topk_prob true, e_score_correction_bias) as vLLM's "
               "GroupedTopKRouter runs it with aiter on: the gate is a bf16 F.linear (bf16 logits), the "
               "bias is cast to the logits dtype, aiter biased_grouped_topk (the 256/8/4/8 opt_sort "
               "kernel): fp32 sigmoid + bias, group score = top-2 sum, ties to the lower id, ids sorted "
               "by id, weight = fp32(s + b) - b, renormalised (no epsilon) and scaled by 2.5 inside the "
               "router; width 2",
        "from_test_model": False,
        "hidden": 7168, "topk": 8, "widths": [2], "contexts": [1, 2, 3], "dup_pairs": 0,
        "kinds": {"x": "handoff", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 256, "scoring": "sigmoid", "logits_fmt": "bf16", "weight_fmt": "bf16",
                      "bias_fmt": "bf16", "n_group": 8, "topk_group": 4, "group_score": "top2_sum",
                      "renormalize": True, "routed_scale": 2.5, "tie_break": "lower_id",
                      "id_order": "expert_asc", "unbias": "fp32_sub", "renorm_eps": 0.0,
                      "weight_out_fmt": "fp32"},
    },
    "softmax_renorm_e128_k8_h4096_scoredesc": {
        "why": "Qwen3-MoE style routing (config: hidden 4096, num_experts 128, num_experts_per_tok 8, "
               "norm_topk_prob true, softmax) as vLLM's FusedTopKRouter runs it on gfx942: bf16 logits, "
               "aiter topk_gating (softmax over all experts in fp32, k-way argmax) or, without aiter, "
               "vLLM's topk_softmax -- both: ties to the lower id, ids in pick order, fp32 weights "
               "renormalised over the k picks; duplicated gate rows make exact ties",
        "from_test_model": False,
        "hidden": 4096, "topk": 8, "widths": [1], "contexts": [1, 2, 3], "dup_pairs": 3,
        "kinds": {"x": "layer_input", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 128, "scoring": "softmax", "logits_fmt": "bf16", "weight_fmt": "bf16",
                      "bias_fmt": "", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 1.0, "tie_break": "lower_id",
                      "id_order": "score_desc", "unbias": "", "renorm_eps": 0.0, "weight_out_fmt": "fp32"},
    },
    # V12 (2026-11-14): the MuseSpark router (vllm/models/muse_spark/common/moe.py MuseSpark1xRouter,
    # common/ops/fused_routing.py, amd/ops/router_bf16x3.py, amd/model.py MuseSpark1xMoE). No
    # checkpoint config is available: 256 experts x hidden 8192 is the router shape router_bf16x3.py
    # is tuned for, top-8 is a placeholder, route_scale an illustrative value; the numerics points are
    # the source's.
    "fp32gate_bf16x3_sig_selbias_eps_e256_k8_h8192_w2": {
        "why": "MuseSpark-style sigmoid router: fp32 gate weight (the output multiplier already folded "
               "into it at load), logits from the fp32-exact bf16x3 split GEMM (fp32 accumulation), "
               "sigmoid in fp32, an fp32 expert bias added for the SELECTION only, k argmax rounds "
               "(ties to the lower id, ids in pick order), weights = the unbiased scores / (their sum "
               "+ division_eps 1e-15) x route_scale 2.5, fp32 weights, width 2",
        "from_test_model": False,
        "hidden": 8192, "topk": 8, "widths": [2], "contexts": [1, 2, 3], "dup_pairs": 2,
        "kinds": {"x": "handoff", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 256, "scoring": "sigmoid", "logits_fmt": "bf16x3", "weight_fmt": "fp32",
                      "bias_fmt": "fp32", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 2.5, "tie_break": "lower_id",
                      "id_order": "score_desc", "unbias": "", "renorm_eps": 1e-15,
                      "weight_out_fmt": "fp32", "logit_mul": 1.0},
    },
    "softmax_logitmul_selbias_bigeps_e64_k4_h2048_w3": {
        "why": "the same router family with softmax scores and an output multiplier the backend did NOT "
               "fold into the gate (MuseSpark1xRouter applies router_output_multiplier to the fp32 "
               "logits before scoring when it is still set): bf16 gate weight with fp32 logits, "
               "logits x 0.5, softmax, fp32 bias for selection only, weights / (sum + 0.01) x 1.5 -- "
               "a large division eps so that '+ eps' (not max(sum, eps)) is visible -- x a layer "
               "input, width 3",
        "from_test_model": False,
        "hidden": 2048, "topk": 4, "widths": [3], "contexts": [1, 2, 3], "dup_pairs": 2,
        "kinds": {"x": "layer_input", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 64, "scoring": "softmax", "logits_fmt": "", "weight_fmt": "bf16",
                      "bias_fmt": "fp32", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 1.5, "tie_break": "lower_id",
                      "id_order": "score_desc", "unbias": "", "renorm_eps": 0.01,
                      "weight_out_fmt": "fp32", "logit_mul": 0.5},
    },
    # D4 (SGLang port, 2026-11-16): the development model's router as SGLang runs it
    # (knowledge/backends/sglang/sgl_aiter_fp8_moe.json).
    "sig_bias_e256_k8_lanerank_sglang": {
        "why": "MiMo-V2.6-Flash router as SGLang runs it on gfx942: MoEGate bf16 x bf16 -> fp32 logits, then "
               "aiter biased_grouped_topk_hip at one group (topk_reg_kernel<float, 4, biased>): sigmoid in "
               "fp32, an fp32 correction bias for the selection only, the weight gathered from the unbiased "
               "sigmoid, renormalised over the 8 picks without an epsilon, routed scale 1.0, ids in pick "
               "order (descending biased score), exact ties ordered by aiter's lane rank "
               "(tie_order 'aiter_lane_rank'); duplicated gate rows make exact ties",
        "from_test_model": True,
        "hidden": 4096, "topk": 8, "widths": [1], "contexts": [1, 2, 3], "dup_pairs": 4,
        # twins the lane rank sends to the lower id (same lane: 4 / 5; one 8-lane block: 40 / 44) and to
        # the higher id (21 / 67, 129 / 233): neither id order passes this shape
        "dup_ids": [(4, 5), (40, 44), (21, 67), (129, 233)],
        "kinds": {"x": "handoff", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 256, "scoring": "sigmoid", "logits_fmt": "", "weight_fmt": "bf16",
                      "bias_fmt": "fp32", "n_group": 1, "topk_group": 1, "group_score": "",
                      # tie_break: the table's closest id order (superseded by tie_order)
                      "renormalize": True, "routed_scale": 1.0, "tie_break": "higher_id",
                      "tie_order": "aiter_lane_rank", "id_order": "score_desc", "unbias": "",
                      "renorm_eps": 0.0, "weight_out_fmt": "fp32"},
    },
    # V-A2 (2026-11-18): sqrtsoftplus scoring and the token-id table selection. The first two are the
    # development round's model (DeepSeek-V4-Flash config: hidden 4096, n_routed_experts 256,
    # num_experts_per_tok 6, scoring_func sqrtsoftplus, norm_topk_prob true, routed_scaling_factor 1.5,
    # vocab 129280, an fp32 e_score_correction_bias on the score-routed layers, an int32 tid2eid table
    # on the hash layers) as vLLM f09d5e30c runs it on gfx942 with VLLM_ROCM_USE_AITER=1
    # (knowledge/backends/vllm/triton_unfused_mxfp4_moe.json op router_topk): fp32 logits of a bf16
    # gate (torch.mm out_dtype fp32), topk_softplus_sqrt. Shapes after them are foreign. New keys:
    # "ids_first" (the stage lists topk_ids first, as the moe_routed recipe does), and for the table
    # selection "vocab" (table rows), "tid_fmt" (the token-id port's type), "table_dups" (table rows
    # that repeat an expert).
    "sqrtsoftplus_bias_e256_k6_h4096_idsfirst": {
        "why": "score routing: sqrt(softplus(logit)) scores of fp32 logits (bf16 gate), an fp32 selection "
               "bias, k argmax rounds with ties to the lower id (duplicated gate rows make exact ties), "
               "picks in score order, weight = fp32(s + b) - b, renormalised (no epsilon) and scaled by "
               "1.5 in the router, fp32 weights, outputs listed ids first",
        "from_test_model": True,
        "hidden": 4096, "topk": 6, "widths": [1], "contexts": [1, 2, 3], "dup_pairs": 2, "ids_first": True,
        "kinds": {"x": "handoff", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 256, "scoring": "sqrtsoftplus", "logits_fmt": "", "weight_fmt": "bf16",
                      "bias_fmt": "fp32", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 1.5, "tie_break": "lower_id",
                      "id_order": "score_desc", "unbias": "fp32_sub", "renorm_eps": 0.0,
                      "weight_out_fmt": "fp32", "selection": "topk", "renorm_guard": "nonpos_one"},
    },
    "table_sqrtsoftplus_e256_k6_h4096_v129280_idsfirst": {
        "why": "hash routing: ids = an int32 [129280, 6] table at the row's int32 token id (a layer input), "
               "in the table's column order; weights = sqrt(softplus(logit)) of those 6 experts (fp32 "
               "logits of a bf16 gate, no bias), renormalised and scaled by 1.5, fp32, ids first, width 2",
        "from_test_model": True,
        "hidden": 4096, "topk": 6, "widths": [2], "contexts": [1, 2, 3], "dup_pairs": 0, "ids_first": True,
        "vocab": 129280, "tid_fmt": "int32", "table_dups": False,
        "kinds": {"x": "handoff", "input_ids": "layer_input", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 256, "scoring": "sqrtsoftplus", "logits_fmt": "", "weight_fmt": "bf16",
                      "bias_fmt": "", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 1.5, "tie_break": "lower_id",
                      "id_order": "table", "unbias": "", "renorm_eps": 0.0,
                      "weight_out_fmt": "fp32", "selection": "table", "table_fmt": "int32",
                      "renorm_guard": "nonpos_one"},
    },
    "sqrtsoftplus_nobias_norenorm_bf16logits_e128_k4_h2048_w2": {
        "why": "sqrtsoftplus over bf16 logits (a bf16 gate GEMM), no bias, NOT renormalised, routed scale "
               "2.0, ties to the lower id on duplicated gate rows (and on equal bf16 logits), ids sorted "
               "by expert, bf16 weights, x a layer input, ids to the layer, width 2",
        "from_test_model": False,
        "hidden": 2048, "topk": 4, "widths": [2], "contexts": [1, 2, 3], "dup_pairs": 2,
        "kinds": {"x": "layer_input", "topk_weights": "handoff", "topk_ids": "layer_output"},
        "op_params": {"n_experts": 128, "scoring": "sqrtsoftplus", "logits_fmt": "bf16", "weight_fmt": "bf16",
                      "bias_fmt": "", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": False, "routed_scale": 2.0, "tie_break": "lower_id",
                      "id_order": "expert_asc", "unbias": "", "renorm_eps": 0.0,
                      "weight_out_fmt": "bf16", "selection": "topk", "renorm_guard": ""},
    },
    "table_sigmoid_i64_dups_f32gate_e64_k7_h1536_guard_w3": {
        "why": "the table selection with an int64 [1000, 7] table and int64 token ids (a hand-off port), "
               "table rows that repeat an expert, sigmoid scores of fp32 logits of an fp32 gate, "
               "renormalised with the zero-sum guard (a sum that is not > 0 divides by 1), routed scale "
               "2.5, k 7 (a partly empty GEMV slice), x a layer input, weights "
               "to the layer, width 3",
        "from_test_model": False,
        "hidden": 1536, "topk": 7, "widths": [3], "contexts": [1, 2, 3], "dup_pairs": 0,
        "vocab": 1000, "tid_fmt": "int64", "table_dups": True,
        "kinds": {"x": "layer_input", "input_ids": "handoff", "topk_weights": "layer_output",
                  "topk_ids": "handoff"},
        "op_params": {"n_experts": 64, "scoring": "sigmoid", "logits_fmt": "", "weight_fmt": "fp32",
                      "bias_fmt": "", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 2.5, "tie_break": "lower_id",
                      "id_order": "table", "unbias": "", "renorm_eps": 0.0,
                      "weight_out_fmt": "fp32", "selection": "table", "table_fmt": "int64",
                      "renorm_guard": "nonpos_one"},
    },
    "table_sqrtsoftplus_bf16logits_eps_e48_k3_h2560_w2": {
        "why": "the table selection over bf16 logits, sqrtsoftplus, an int32 [500, 3] table and int32 token "
               "ids (a hand-off port), renormalised with an epsilon of 0.01 added to the sum, fp32 weights, "
               "48 experts, ids first, width 2",
        "from_test_model": False,
        "hidden": 2560, "topk": 3, "widths": [2], "contexts": [1, 2, 3], "dup_pairs": 0, "ids_first": True,
        "vocab": 500, "tid_fmt": "int32", "table_dups": False,
        "kinds": {"x": "handoff", "input_ids": "handoff", "topk_weights": "handoff", "topk_ids": "handoff"},
        "op_params": {"n_experts": 48, "scoring": "sqrtsoftplus", "logits_fmt": "bf16", "weight_fmt": "bf16",
                      "bias_fmt": "", "n_group": 1, "topk_group": 1, "group_score": "",
                      "renormalize": True, "routed_scale": 1.0, "tie_break": "lower_id",
                      "id_order": "table", "unbias": "", "renorm_eps": 0.01,
                      "weight_out_fmt": "fp32", "selection": "table", "table_fmt": "int32",
                      "renorm_guard": ""},
    },
}

STAGE_ID = "router_topk"
GATE = "gate.weight"
BIAS = "gate.e_score_correction_bias"
TABLE = "gate.tid2eid"          # the token-id -> expert-ids table (selection "table")
TID = "input_ids"               # the token-id input port (selection "table")
LOGIT_STD = 1.5                 # gate weight std * sqrt(hidden): the spread of the bench logits
# sqrtsoftplus (V-A2): log(1 + exp(l)) in fp32 -- the backend's form, and the template's -- loses relative
# precision as l falls (the 1 + e^l add keeps an absolute u). Rows whose PICKED experts have a logit below
# SP_FLOOR are redrawn, and the tolerance carries the relative error at the floor (_numerics). The scores
# of the experts that are not picked do not reach an output.
SP_FLOOR = -4.0
SP_SWITCH = 20.0                # softplus(l) = l above it (vLLM topk_softplus_sqrt; torch softplus too)

U32 = 2.0 ** -24
# Margins of the near-tie redraw (see make_inputs): the kernel's fp32 logit is trusted to within
# LOGIT_K * u * sqrt(H) * ||x * w_e||_2 + 4 u |l| of the exact one (the sqrt(K) random-sum form of
# ref_stage_lib.dot, times a safety factor); a score to within 8 u relative on top of what its logits
# move it; a bf16 logit that may round to the other neighbour must not move a picked weight by more
# than W_SLACK relative.
LOGIT_K = 8.0
W_SLACK = 1e-6
MAX_REDRAWS = 400


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def _numerics(name):
    """``{output: numerics}``, derived the way a Contract derives a stage tolerance."""
    L = _lib()
    s, p = _cfg(name)
    chain = L.rounding("fp32", "score").scaled(
        8, "exp / sigmoid, the softmax sum and divide, the bias add, renormalise, routed scale in fp32")
    if p["logits_fmt"] == "bf16":
        # Both sides score the same bf16 logits (rows where they could round apart are redrawn).
        parts = [chain, L.Bound(W_SLACK, [f"bf16 logit rounding: rows where it moves a picked weight by "
                                          f"more than {W_SLACK:g} relative are redrawn"])]
    else:
        # An absolute logit error is a relative weight error (d softmax / softmax = dl - E[dl],
        # d sigmoid / sigmoid = (1 - s) dl); the bench logits are within a few LOGIT_STD (after
        # LOGIT_MUL: _host scales the gate by 1 / logit_mul, so the multiplied logits keep that spread).
        # "bf16x3" (V12): the backend's split GEMM is fp32-exact in its products and accumulates in
        # fp32, the template's GEMV is an fp32 FMA chain: both sides are fp32 dots, so the term is
        # the same fp32 dot bound -- nothing for the split itself, no bf16 term (both sides exact).
        parts = [L.dot(s["hidden"], "fp32", what="gate logit").scaled(
            4, f"absolute logit error -> relative weight error, |logit| up to ~4 (std {LOGIT_STD})"), chain]
    if p["scoring"] == "sqrtsoftplus":
        parts.append(_sp_bound(p))
    if p["weight_out_fmt"] == "bf16":
        parts.append(L.rounding("bf16", "stored weight").scaled(
            2, "kernel and reference may round to neighbouring bf16 values: one ulp"))
    if _is_table(p):
        ids = L.exact("expert ids = the token-id table at the row's token id, in the table's column order: "
                      "a lookup, identical on both sides")
    else:
        ids = L.exact(f"expert ids: rows whose decisions sit inside fp32 noise are redrawn, exact "
                      f"ties go to the {_tie(p)} expert, written {p['id_order']} (template.md)")
    return {"topk_weights": L.compose(*parts).as_tol(), "topk_ids": ids}


def _sp_bound(p):
    """V-A2: the relative error of a sqrtsoftplus score s = sqrt(log(1 + exp(l))) as both sides compute it
    in fp32 (the exp, the 1 + e^l add, the log, the sqrt), for a picked logit l >= SP_FLOOR (rows with a
    lower picked logit are redrawn). Relative to softplus: the exp's error (|l| log2(e) + 2) u -- times
    sigmoid(l) / softplus(l) <= 1 -- for |l| <= SP_SWITCH (above it softplus = l, no exp); the add's u
    absolute, u / softplus(l) relative, largest at the floor; the log's 2 u. Half of that for the sqrt,
    plus its u; twice it when the weights are renormalised (the sum's error adds)."""
    L = _lib()
    u = L.unit_roundoff("fp32")
    spf = math.log1p(math.exp(SP_FLOOR))
    rel_sp = (SP_SWITCH * math.log2(math.e) + 2) + 1.0 / spf + 2
    v = (rel_sp / 2 + 1) * u
    b = L.Bound(v, [f"sqrtsoftplus in fp32: exp ({SP_SWITCH * math.log2(math.e) + 2:.1f}u for |l| <= {SP_SWITCH:g}), "
                    f"the 1 + e^l add (u / softplus = {1 / spf:.1f}u at the picked-logit floor {SP_FLOOR:g}; "
                    f"rows below it are redrawn), log 2u, halved by the sqrt, + its u: {v:.3g}"])
    return b.scaled(2, "renormalised: the sum's relative error adds") if p["renormalize"] else b


def tol(name):
    """The ``topk_weights`` output's ``numerics`` entry (the ids are exact)."""
    return _numerics(name)["topk_weights"]


def _is_table(p):
    """The shape uses the token-id table selection (V-A2)."""
    return p.get("selection") == "table"


def _ports(name, w):
    s, p = _cfg(name)
    x = {"name": "x", "shape": f"[{w}, {s['hidden']}]", "dtype": "bf16", "layout": "row", "rank": "own",
         "kind": s["kinds"]["x"]}
    outs = [{"name": n, "shape": f"[{w}, {s['topk']}]", "dtype": dt, "layout": "row", "rank": "own",
             "kind": s["kinds"][n]} for n, dt in (("topk_weights", p["weight_out_fmt"]), ("topk_ids", "int32"))]
    if s.get("ids_first"):
        outs = outs[::-1]
    ins = [x]
    if _is_table(p):
        ins.append({"name": TID, "shape": f"[{w}]", "dtype": s["tid_fmt"], "layout": "row", "rank": "own",
                    "kind": s["kinds"][TID]})
    return ins, outs


def _weights(name):
    s, p = _cfg(name)
    if _is_table(p):
        return [GATE, TABLE]
    return [GATE] + ([BIAS] if p["bias_fmt"] else [])


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, _ = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _ports(name, w)
    return {
        "stage": STAGE_ID, "layer_kind": f"template_{name}",
        "native_op": f"synthetic MoE router ({s['why']})",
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
            "weights": _weights(name), "kv": False,
            "consumes": [i["name"] for i in o["inputs"]], "produces": [q["name"] for q in o["outputs"]],
            "numerics": num}


def op_params(name):
    return dict(SHAPES[name]["op_params"])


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


def _host(name):
    """CPU tensors of the layer, built once from a fixed seed: (gate [E, H] in its stored dtype,
    bias [E] in its stored dtype or None, canon [E] = lowest expert with the same gate row and bias,
    hot experts for context 3). ``make_inputs`` needs them to redraw near ties, and has no layer."""
    if name in _HOST:
        return _HOST[name]
    torch = _torch()
    s, p = _cfg(name)
    E, H = int(p["n_experts"]), int(s["hidden"])
    g = torch.Generator(device="cpu").manual_seed(9001 + 7 * E + H)
    w = torch.randn((E, H), generator=g, dtype=torch.float32) * (LOGIT_STD / math.sqrt(H) / _mul(p))
    b = torch.randn(E, generator=g, dtype=torch.float32) * 0.1 if p["bias_fmt"] else None
    perm = torch.randperm(E, generator=g).tolist()
    canon = list(range(E))
    pairs = []
    # D4: ``dup_ids`` names the pairs instead of drawing them, so that the lane-rank shape has twins the
    # rank sends to the lower id and twins it sends to the higher one (a random pair of 256 experts sits
    # in different 8-lane blocks, where the rank always prefers the higher id).
    named = s.get("dup_ids")
    for k in range(int(s["dup_pairs"])):
        a, c = sorted(named[k]) if named else sorted((perm[2 * k], perm[2 * k + 1]))
        w[c] = w[a]
        if b is not None:
            b[c] = b[a]
        canon[c] = a
        pairs.append((a, c))
    hot = [a for a, _ in pairs] or perm[:3]
    wdt = torch.float32 if p["weight_fmt"] == "fp32" else torch.bfloat16
    bdt = torch.float32 if p["bias_fmt"] == "fp32" else torch.bfloat16
    gate = w.to(wdt)
    bias = b.to(bdt) if b is not None else None
    _HOST[name] = (gate, bias, torch.tensor(canon), hot)
    return _HOST[name]


_TABLE = {}


def _table_host(name):
    """The token-id table [vocab, k] (CPU, in the shape's table_fmt), built once from a fixed seed, or None
    without the table selection. A row holds k distinct experts; with ``table_dups`` every third row repeats
    one of its experts (a table may: the backend's hash path sums a repeated expert's weight twice)."""
    if name in _TABLE:
        return _TABLE[name]
    torch = _torch()
    s, p = _cfg(name)
    if not _is_table(p):
        _TABLE[name] = None
        return None
    E, K, V = int(p["n_experts"]), int(s["topk"]), int(s["vocab"])
    g = torch.Generator(device="cpu").manual_seed(7717 + 13 * E + K + V)
    t = torch.rand((V, E), generator=g).topk(K, dim=-1).indices
    if s.get("table_dups"):
        t[::3, K - 1] = t[::3, 0]
    _TABLE[name] = t.to(torch.int64 if p["table_fmt"] == "int64" else torch.int32).contiguous()
    return _TABLE[name]


def Layer(name, device):
    """Stands in for the framework layer: the stage may read tensors off it and nothing else.

    A real ``torch.nn.Module`` tree, so the candidate leg's fence (a forward pre-hook on every
    submodule) catches a candidate that tries to run it. The gate weight (and the bias) sit on a
    ``gate`` submodule, as the frameworks put them.
    """
    torch = _torch()
    gate_w, bias, _, _ = _host(name)

    class _Gate(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic gate module has no implementation")

    class _Layer(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    layer, gate = _Layer(), _Gate()
    gate.register_buffer("weight", gate_w.clone())
    gate.register_buffer("e_score_correction_bias", bias.clone() if bias is not None else None)
    tab = _table_host(name)
    gate.register_buffer("tid2eid", tab.clone() if tab is not None else None)
    layer.gate = gate
    return layer.to(device).eval()


def make_kv(name, ctx, width, device, seed=0):
    """A router reads no cache."""
    return None


# ---------------------------------------------------------------------------
# float64 routing (the reference) and the near-tie test
# ---------------------------------------------------------------------------

def _bf16(t):
    torch = _torch()
    return t.to(torch.bfloat16).to(t.dtype)


def _tie(p):
    """The shape's tie rule: ``tie_order`` when stated (D4), else ``tie_break``."""
    return p.get("tie_order") or p["tie_break"]


def lane_rank(e):
    """aiter's legacy_topk_tie_rank of expert ``e`` (topk_softmax_kernels_group.cu: the wave64 DPP
    tie-priority table of its register top-k); a lower rank wins a tie."""
    lane = (e >> 2) & 63
    low2 = (lane & 3) ^ (3 if lane & 4 else 0)
    bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2
    return ((((~lane) & 0x38) | bit2 | low2) << 5) | ((e >> 8) << 2) | (e & 3)


_RANK_PERM = {}


def _rank_perm(n, device="cpu"):
    """The expert ids in ascending lane rank (the ranks are distinct), cached per device: the native runs
    inside a CUDA graph capture after its eager calls, where a host-to-device copy is not allowed."""
    key = (int(n), str(device))
    if key not in _RANK_PERM:
        torch = _torch()
        _RANK_PERM[key] = torch.tensor(sorted(range(n), key=lane_rank), dtype=torch.int64).to(device)
    return _RANK_PERM[key]


def _order(c, tie="lower_id"):
    """Ids along the last dim by descending value, ties to the ``tie`` id (a stable sort; CPU
    ``torch.topk`` does not order equal values), or (``aiter_lane_rank``) to the lower aiter lane rank."""
    torch = _torch()
    if tie == "aiter_lane_rank":
        perm = _rank_perm(c.shape[-1], c.device)
        return perm[torch.sort(c[..., perm], dim=-1, descending=True, stable=True).indices]
    if tie == "higher_id":
        return c.shape[-1] - 1 - torch.sort(c.flip(-1), dim=-1, descending=True, stable=True).indices
    return torch.sort(c, dim=-1, descending=True, stable=True).indices


def _route_row(p, l, bias64):
    """One row in float64 from its logits ``l`` [E] (already on the LOGITS_FMT grid). Returns
    (scores, biased scores, group scores or None, biased scores with dropped groups at -inf)."""
    torch = _torch()
    s = l.softmax(-1) if p["scoring"] == "softmax" else _lib().router_scores(l, p["scoring"])
    c = s + bias64 if bias64 is not None else s
    gscore, cm = None, c
    ng, tg = int(p["n_group"] or 0), int(p["topk_group"] or 0)
    if ng > 1 and 0 < tg < ng:
        grp = c.view(ng, -1)
        gscore = grp.max(-1).values if p["group_score"] == "max" else \
            torch.sort(grp, -1, descending=True).values[:, :2].sum(-1)
        keep = torch.zeros(ng, dtype=torch.bool)
        keep[_order(gscore, _tie(p))[:tg]] = True
        cm = c.masked_fill(~keep.repeat_interleave(c.numel() // ng), float("-inf"))
    return s, c, gscore, cm


def _logits64(name, x):
    """Float64 logits of bf16 rows ``x`` [w, H] (CPU), on the LOGITS_FMT grid."""
    L = _lib()
    s, p = _cfg(name)
    gate, _, _, _ = _host(name)
    l = (L.f64(x.cpu()) @ L.f64(gate).t()) * _mul(p)
    return _bf16(l) if p["logits_fmt"] == "bf16" else l


def _mul(p):
    """The shape's logit multiplier (``logit_mul``; absent = 1.0, no multiply)."""
    v = p.get("logit_mul")
    return 1.0 if v is None else float(v)


def _sp_rel(l):
    """Relative fp32 uncertainty of sqrtsoftplus scores (both sides' exp / 1 + e^l / log / sqrt), as in
    :func:`_sp_bound` but per logit (the near-tie margins)."""
    torch = _torch()
    sp = torch.nn.functional.softplus(l).clamp_min(1e-300)
    rel_sp = (l.abs().clamp(max=SP_SWITCH) * math.log2(math.e) + 2) + 1.0 / sp + 2
    return (rel_sp / 2 + 1) * U32


def _row_ok(name, x_row, tok=None):
    """Are this row's routing decisions outside the kernel's fp32 noise? (see SHAPES / make_inputs)
    ``tok``: the row's token id (the table selection: its experts are the table's at ``tok``)."""
    torch = _torch()
    L = _lib()
    s_, p = _cfg(name)
    gate, bias, canon, _ = _host(name)
    H, K = int(s_["hidden"]), int(s_["topk"])
    x64, w64 = L.f64(x_row), L.f64(gate)
    m = _mul(p)
    l = (w64 @ x64) * m
    dl = LOGIT_K * U32 * math.sqrt(H) * (w64 * x64).norm(dim=-1) * m + 5 * U32 * l.abs() if m != 1.0 else \
        LOGIT_K * U32 * math.sqrt(H) * (w64 * x64).norm(dim=-1) + 4 * U32 * l.abs()
    twin = canon.clone()
    near = None
    if p["logits_fmt"] == "bf16":
        lo, hi = _bf16(l - dl), _bf16(l + dl)
        near = lo != hi
        dl = torch.where(near, hi - lo, torch.zeros_like(l))
        l = _bf16(l)
        # Not near a boundary: both sides hold the same bf16 logit, so equal logits are exact twins
        # (with equal bias).
        if bias is None:
            key = torch.where(near, torch.arange(l.numel(), dtype=torch.float64) + 1e9, l)
            twin = torch.tensor([int((key == key[e]).nonzero()[0]) for e in range(l.numel())])
    b64 = L.f64(bias) if bias is not None else None
    s, c, gscore, cm = _route_row(p, l, b64)
    if p["scoring"] == "softmax":
        ds = s * (dl + (s * dl).sum()) + 8 * U32 * s
    elif p["scoring"] == "sigmoid":
        ds = s * (1 - s) * dl + 8 * U32 * s
    else:
        # d s / d l = sigmoid(l) / (2 s); the fp32 evaluation's own error on top (_sp_rel)
        dsl = l.sigmoid() / (2 * s.clamp_min(1e-300)) * dl
        ds = dsl + (_sp_rel(l) + 8 * U32) * s
    # the part of ds a logit moves (the bf16 neighbour test below)
    moved = dsl if p["scoring"] == "sqrtsoftplus" else None
    if _is_table(p):
        # V-A2: no decision to flip -- the experts are the table's. A picked sqrtsoftplus score must sit
        # above the cancellation floor (_sp_bound), and a bf16 logit that may round to the other neighbour
        # must not move a picked weight by more than W_SLACK.
        sel = _table_host(name)[int(tok)].long()
        if p["scoring"] == "sqrtsoftplus" and float(l[sel].min()) < SP_FLOOR:
            return False
        mv = moved if moved is not None else ds - 8 * U32 * s
        if near is not None and float((mv[sel] / s[sel]).max()) > W_SLACK:
            return False
        return True
    dc = ds + 2 * U32 * c.abs()

    if gscore is not None:
        ng, tg = int(p["n_group"]), int(p["topk_group"])
        grp, dgrp = c.view(ng, -1), dc.view(ng, -1)
        top = torch.sort(grp, dim=-1, descending=True, stable=True).indices
        take = 1 if p["group_score"] == "max" else 2
        dg = dgrp.gather(1, top[:, :take]).sum(-1) + 2 * U32 * gscore.abs()
        go = _order(gscore, _tie(p))
        a, b = go[tg - 1], go[tg]
        if not gscore[a] - gscore[b] > dg[a] + dg[b]:
            return False

    o = _order(cm, _tie(p))
    for j in range(K):
        a, b = o[j], o[j + 1] if j + 1 < o.numel() else None
        if b is None or math.isinf(float(cm[b])):
            break
        gap = float(cm[a] - cm[b])
        if gap == 0.0 and int(twin[a]) == int(twin[b]):
            continue
        if not gap > float(dc[a] + dc[b]):
            return False

    if p["logits_fmt"] == "bf16":
        sel = o[:K]
        if moved is not None:
            if float((moved[sel] / s[sel]).max()) > W_SLACK:
                return False
        elif float(((ds[sel] - 8 * U32 * s[sel]) / s[sel]).max()) > W_SLACK:
            return False
    if p["scoring"] == "sqrtsoftplus" and float(l[o[:K]].min()) < SP_FLOOR:
        return False
    return True


def make_inputs(name, ctx, width, device, seed=0):
    """Rows of one input distribution (``ctx``): 1 plain normal; 2 twice as large (logits twice as
    wide, sigmoid scores bunch up near 0 and 1); 3 pulled toward the gate rows of a few hot experts
    (the duplicated ones when the shape has any), so ties and the top-k boundary get exercised.

    A row whose float64 decisions are within the kernel's fp32 noise (``_row_ok``) is redrawn from the
    same generator, so the draw stays a function of (shape, ctx, width, seed)."""
    torch = _torch()
    s, _ = _cfg(name)
    H = int(s["hidden"])
    gate, _, _, hot = _host(name)
    g = torch.Generator(device="cpu").manual_seed(5501 + 131 * int(ctx) + 7 * int(width) + int(seed))
    pull = None
    if int(ctx) == 3:
        d = gate[hot].float()
        pull = (d / d.norm(dim=-1, keepdim=True)).sum(0) * 1.2
    tab = _is_table(_cfg(name)[1])
    rows, toks = [], []
    for _ in range(int(width)):
        for _try in range(MAX_REDRAWS):
            # the table selection: the row's token id first (uniform over the table's rows), then x
            tok = int(torch.randint(int(s["vocab"]), (), generator=g)) if tab else None
            x = torch.randn(H, generator=g, dtype=torch.float32)
            if int(ctx) == 2:
                x = x * 2.0
            elif pull is not None:
                x = x + pull * float(torch.rand((), generator=g) * 2.0 + 0.5)
            xb = x.to(torch.bfloat16)
            if _row_ok(name, xb, tok):
                break
        else:
            raise RuntimeError(f"{name} ctx {ctx}: no row outside the near-tie margins in {MAX_REDRAWS} draws")
        rows.append(xb)
        toks.append(tok)
    out = {"x": torch.stack(rows).to(device)}
    if tab:
        dt = torch.int64 if s["tid_fmt"] == "int64" else torch.int32
        out[TID] = torch.tensor(toks, dtype=dt).to(device)
    return out


def ref64(name, layer, inputs, kv):
    """The float64 reference, routed on its own logits (never on the native's): logits of the stored
    bf16 x and gate weight in float64 (rounded to bf16 with ``logits_fmt``), then
    ``ref_stage_lib.topk_route`` with every backend switch of the shape (scoring, bias, groups and
    their score, tie rule, unbias, renormalisation and its epsilon, routed scale, id order). A bf16
    weights output is rounded by the comparison itself."""
    L = _lib()
    s, p = _cfg(name)
    if _is_table(p):
        # V-A2: the experts are given (the table at the row's token id, in column order); topk_route's
        # fixed_ids gathers their scores, renormalises and scales (id_order score_desc keeps the order).
        tab = getattr(layer.gate, "tid2eid").cpu()
        fixed = tab[inputs[TID].cpu().long()]
        lg = _logits64(name, inputs["x"])

        def route(**kw):
            kw = {"renormalize": p["renormalize"], "routed_scale": p["routed_scale"], **kw}
            return L.topk_route(lg, int(s["topk"]), scoring=p["scoring"], renorm_eps=float(p["renorm_eps"]),
                                id_order="score_desc", fixed_ids=fixed, group_score="", **kw)
    else:
        bias = getattr(layer.gate, "e_score_correction_bias", None)
        bias = bias.cpu() if bias is not None else None
        lg = _logits64(name, inputs["x"])
        lane = p.get("tie_order") == "aiter_lane_rank"
        if lane:
            # D4: route over the experts listed in ascending lane rank, where "lower id" is "lower rank",
            # then map the ids back (plain top-k only: params refuses the lane rank with groups).
            perm = _rank_perm(int(p["n_experts"]))
            lg = lg[:, perm]
            bias = bias[perm] if bias is not None else None

        if p.get("select_fmt"):     # F-24, NOT ENABLED (user decision U-9): no table states it; absent = as before
            kw0 = {"select_fmt": p["select_fmt"]}
        else:
            kw0 = {}

        def route(**kw):
            kw = {"renormalize": p["renormalize"], "routed_scale": p["routed_scale"], **kw0, **kw}
            w, ids = L.topk_route(lg, int(s["topk"]), scoring=p["scoring"], bias=bias, n_group=p["n_group"],
                                  topk_group=p["topk_group"], tie="lower_id" if lane else p["tie_break"],
                                  group_score=p["group_score"], unbias=p["unbias"],
                                  renorm_eps=float(p["renorm_eps"]),
                                  id_order="score_desc" if lane else p["id_order"], **kw)
            if lane:
                ids = perm[ids]
                if p["id_order"] == "expert_asc":
                    o = ids.argsort(-1)
                    ids, w = ids.gather(1, o), w.gather(1, o)
            return w, ids
    # renorm_guard "nonpos_one": topk_route divides by the plain sum, so route unnormalised and divide
    # by the guarded sum here (bench rows never have a zero sum: the same value as the plain route).
    if (p.get("renorm_guard") or "") == "nonpos_one":
        w, ids = _guarded_route(p, route, int(s["topk"]))
    else:
        w, ids = route()
    return _out(s, w, ids.to(_torch().int64))


def _denom(p, tot):
    """The renormalisation sum as the backend divides by it: with ``renorm_guard "nonpos_one"`` a sum
    that is not > 0 (every picked score 0) becomes 1 (vLLM topk_softplus_sqrt), else the sum as it is."""
    torch = _torch()
    if (p.get("renorm_guard") or "") == "nonpos_one":
        return torch.where(tot > 0, tot, torch.ones_like(tot))
    return tot


def _guarded_route(p, route, k):
    """``ref_stage_lib.topk_route`` (``route(**kw)``) with the zero-sum guard: route without
    renormalisation or scale, then divide by the guarded sum (+ eps) and scale, in float64."""
    w, ids = route(renormalize=False, routed_scale=1.0)
    if p["renormalize"]:
        w = w / (_denom(p, w.sum(-1, keepdim=True)) + float(p["renorm_eps"]))
    return w * float(p["routed_scale"]), ids


def _out(s, w, ids):
    """The outputs in the stage's own order (``ids_first``: the ids, then the weights)."""
    return (ids, w) if s.get("ids_first") else (w, ids)


# ---------------------------------------------------------------------------
# the native: the same backend arithmetic, vectorised in torch fp32
# ---------------------------------------------------------------------------

def native(name):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend arithmetic in torch."""
    def fn(layer, **inputs):
        torch = _torch()
        F = torch.nn.functional
        s, p = _cfg(name)
        x, w = inputs["x"], layer.gate.weight
        if p["logits_fmt"] == "bf16" and w.dtype == x.dtype:
            l = F.linear(x, w).float()
        elif p["logits_fmt"] == "bf16x3":
            # The backend's fp32-exact split GEMM: three bf16 planes (hi, mid, lo) that sum to the fp32
            # weight exactly, each bf16 x bf16 product exact in fp32, fp32 accumulation.
            wf = w.float()
            hi = wf.to(torch.bfloat16)
            rest = wf - hi.float()
            mid = rest.to(torch.bfloat16)
            lo = (rest - mid.float()).to(torch.bfloat16)
            xf = x.float()
            l = F.linear(xf, hi.float()) + F.linear(xf, mid.float()) + F.linear(xf, lo.float())
        else:
            l = F.linear(x.float(), w.float())
            if p["logits_fmt"] == "bf16":
                l = l.to(torch.bfloat16).float()
        if _mul(p) != 1.0:
            l = l * _mul(p)
        if p["scoring"] == "sqrtsoftplus":
            # the backend's form (vLLM topk_softplus_sqrt): l above 20, else log(1 + exp(l)) with the add in
            # fp32 (not log1p), sqrt, a NaN score 0
            sc = torch.where(l > SP_SWITCH, l, torch.log(1.0 + torch.exp(l))).sqrt()
            sc = torch.where(torch.isnan(sc), torch.zeros_like(sc), sc)
        else:
            sc = l.softmax(-1) if p["scoring"] == "softmax" else l.sigmoid()
        dt = torch.bfloat16 if p["weight_out_fmt"] == "bf16" else torch.float32
        if _is_table(p):
            # V-A2: ids = the table at the token id (column order); weights = their scores
            ids = layer.gate.tid2eid[inputs[TID].long()].long()
            wt = sc.gather(1, ids)
            if p["renormalize"]:
                wt = wt / (_denom(p, wt.sum(-1, keepdim=True)) + float(p["renorm_eps"]))
            wt = wt * float(p["routed_scale"])
            return _out(s, wt.to(dt), ids.to(torch.int32))
        bias = layer.gate.e_score_correction_bias
        c = sc + bias.float() if bias is not None else sc
        ng, tg = int(p["n_group"] or 0), int(p["topk_group"] or 0)
        cm = c
        if ng > 1 and 0 < tg < ng:
            grp = c.view(c.shape[0], ng, -1)
            gs = grp.amax(-1) if p["group_score"] == "max" else grp.topk(2, dim=-1).values.sum(-1)
            keep = _order(gs, _tie(p))[:, :tg]
            mask = torch.zeros_like(gs, dtype=torch.bool).scatter_(1, keep, True)
            cm = c.masked_fill(~mask.repeat_interleave(grp.shape[-1], 1), float("-inf"))
        ids = _order(cm, _tie(p))[:, :int(s["topk"])]
        if p["unbias"] == "fp32_sub":
            wt = c.gather(1, ids) - bias.float().gather(0, ids.flatten()).view_as(ids)
        else:
            wt = sc.gather(1, ids)
        if p["renormalize"]:
            wt = wt / (_denom(p, wt.sum(-1, keepdim=True)) + float(p["renorm_eps"]))
        wt = wt * float(p["routed_scale"])
        if p["id_order"] == "expert_asc":
            ids, perm = torch.sort(ids, dim=-1)
            wt = wt.gather(1, perm)
        return _out(s, wt.to(dt), ids.to(torch.int32))
    return fn


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call, for a cost-per-element read of the timings."""
    s, p = _cfg(name)
    return 2.0 * width * s["hidden"] * p["n_experts"]
