"""op template ``rope_kv`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage
spec and tolerances, a stand-in layer holding the cos/sin table and the KV scales, a small paged KV
cache of random contents, the float64 reference (``ref_stage_lib.rope`` plus the expected cache) and
``native``, a torch implementation of the same backend algorithm that serves as the baseline leg.

Every stage spec carries ``kv_write``: ``template_cases`` resets the cache to its pristine contents
before every call (:func:`kv_reset`) and compares the whole cache after it (:func:`kv_readback`)
against the reference's. With the cache write (``kv_write: "paged"``) a stage that writes nothing,
the wrong slot, the wrong head or anything outside the current token's K / V fails like a wrong
output. Without it (``"none"``: the backend writes the cache inside the attention call) the stage
spec says ``kv: false`` -- the stage takes no cache -- and the readback must equal the pristine
cache bit for bit, so a stray write fails just the same.

Two input forms: separate ``q`` / ``k`` / ``v`` ports, or one packed ``qkv [rows, Hq*D + Hk*D +
Hk*Dv]`` port split as ``[q | k | v]`` (``"packed": True``), which then hands off ``q_rot``,
``k_rot`` and ``v``.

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


# Each entry is one verified configuration: heads / dims / widths / contexts shape the task,
# ``op_params`` is what the backend does (params.py input), the rest builds the bench: the cache
# layout, the rope base the cos/sin table is computed from, the KV scales, whether the stage also
# hands off k_rot (and v), whether q / k / v come packed in one row, and which rows are CUDA-graph
# padding (slot -1). Without the cache write, ``bench_cache`` gives the format and page size of the
# cache that must stay untouched. ``from_test_model`` marks the shapes taken from the model the
# workflow is developed on; a template needs at least two that are not, so that passing is evidence
# of generality rather than of fitting one checkpoint.
SHAPES = {
    "mqa16_fp8_partial": {
        "why": "MQA, partial neox rotation of a 192-wide head, fp8 cache with the scale divide, "
               "k rounded to bf16 before the quantisation (rope and cache write as two kernels)",
        "from_test_model": True,
        "n_q_heads": 16, "head_dim": 192, "v_dim": 128, "widths": [1], "contexts": [1, 33, 4097],
        "op_params": {"n_kv_heads": 1, "rotary_dim": 64, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "rope_math": "fp32", "k_round": "bf16", "kv_fmt": "fp8_e4m3fnuz",
                      "kv_scale": "div", "block_size": 32, "kv_write": "paged", "v_mul": 1.0, "pre_norm": ""},
        "kv_layout": "NHB[K|V]", "rope_base": 10000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": False, "pad_rows": [],
    },
    "gqa8_bf16_gptj_w2": {
        "why": "GQA, full GPT-J rotation, fp32 cos/sin table, bf16 cache in a K-half / V-half "
               "position-major layout, k_rot handed off, two rows",
        "from_test_model": False,
        "n_q_heads": 8, "head_dim": 128, "v_dim": 128, "widths": [2], "contexts": [1, 100, 2048],
        "op_params": {"n_kv_heads": 2, "rotary_dim": 128, "rope_style": "gptj", "cos_sin_fmt": "fp32",
                      "rope_math": "fp32", "k_round": "", "kv_fmt": "bf16", "kv_scale": "",
                      "block_size": 16, "kv_write": "paged", "v_mul": 1.0, "pre_norm": ""},
        "kv_layout": "N2BHD", "rope_base": 500000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [],
    },
    "mha4_fp8_native_w4": {
        "why": "MHA, partial neox rotation in per-op bf16 math (a torch-native rope), fp8 cache with "
               "non-unit K / V scales, head-major K-half / V-half layout, 64-position pages, four "
               "rows of which the last is CUDA-graph padding (slot -1)",
        "from_test_model": False,
        "n_q_heads": 4, "head_dim": 64, "v_dim": 64, "widths": [4], "contexts": [5, 64, 1000],
        "op_params": {"n_kv_heads": 4, "rotary_dim": 32, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "rope_math": "bf16_ops", "k_round": "bf16", "kv_fmt": "fp8_e4m3fnuz",
                      "kv_scale": "div", "block_size": 64, "kv_write": "paged", "v_mul": 1.0, "pre_norm": ""},
        "kv_layout": "N2HBD", "rope_base": 10000.0, "k_scale": 0.05, "v_scale": 0.03,
        "k_out": True, "pad_rows": [3],
    },
    "gqa3_fp8_fused_w3": {
        "why": "3-way GQA, GPT-J rotation of 192 of 320 dims (head dims that are not a power of two "
               "and v dims past one stripe of threads), fp8 cache quantised straight from the fp32 "
               "rotation (a fused rope + cache kernel), three rows",
        "from_test_model": False,
        "n_q_heads": 12, "head_dim": 320, "v_dim": 320, "widths": [3], "contexts": [2, 17, 300],
        "op_params": {"n_kv_heads": 4, "rotary_dim": 192, "rope_style": "gptj", "cos_sin_fmt": "bf16",
                      "rope_math": "fp32", "k_round": "", "kv_fmt": "fp8_e4m3fnuz", "kv_scale": "div",
                      "block_size": 16, "kv_write": "paged", "v_mul": 1.0, "pre_norm": ""},
        "kv_layout": "NHB[K|V]", "rope_base": 1000000.0, "k_scale": 0.1, "v_scale": 0.2,
        "k_out": False, "pad_rows": [],
    },
    # --- packed qkv input, rope only (kv_write none): the cache write is the attention stage's ---
    "packed_mqa16_vmul_none": {
        "why": "the development model's rope stage: packed q|k|v row of 16 query heads and 2 kv heads "
               "(qk 192, v 128, 3712 columns), partial neox rotation of 64 dims, v multiplied by "
               "attention_value_scale 0.707 and handed off with q_rot / k_rot, no cache write",
        "from_test_model": True, "packed": True,
        "n_q_heads": 16, "head_dim": 192, "v_dim": 128, "widths": [1], "contexts": [1, 33, 4097],
        "op_params": {"n_kv_heads": 2, "rotary_dim": 64, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "rope_math": "fp32", "kv_write": "none", "v_mul": 0.707, "qkv_layout": "q|k|v",
                      "pre_norm": ""},
        "bench_cache": {"kv_fmt": "fp8_e4m3fnuz", "block_size": 32},
        "kv_layout": "NHB[K|V]", "rope_base": 10000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [],
    },
    "packed_gqa8_neox_none_w2": {
        "why": "packed q|k|v row, GQA 8:1 (32 query / 4 kv heads), qk = v = 128, full neox rotation, "
               "no v multiply, no cache write (rope in the model forward, the write inside the "
               "attention call), two rows",
        "from_test_model": False, "packed": True,
        "n_q_heads": 32, "head_dim": 128, "v_dim": 128, "widths": [2], "contexts": [1, 100, 2048],
        "op_params": {"n_kv_heads": 4, "rotary_dim": 128, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "rope_math": "fp32", "kv_write": "none", "v_mul": 1.0, "qkv_layout": "q|k|v",
                      "pre_norm": ""},
        "bench_cache": {"kv_fmt": "bf16", "block_size": 16},
        "kv_layout": "N2BHD", "rope_base": 500000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [],
    },
    "packed_mha6_gptj_vdiff_w3": {
        "why": "packed q|k|v row, MHA (6 heads), v dim 40 != qk dim 72 (heads straddle the 16-column "
               "tiles of the packed port), GPT-J rotation of 32 of 72 dims in per-op bf16 math, fp32 "
               "cos/sin table, v multiplied by 1.37, no cache write, three rows",
        "from_test_model": False, "packed": True,
        "n_q_heads": 6, "head_dim": 72, "v_dim": 40, "widths": [3], "contexts": [2, 17, 300],
        "op_params": {"n_kv_heads": 6, "rotary_dim": 32, "rope_style": "gptj", "cos_sin_fmt": "fp32",
                      "rope_math": "bf16_ops", "kv_write": "none", "v_mul": 1.37, "qkv_layout": "q|k|v",
                      "pre_norm": ""},
        "bench_cache": {"kv_fmt": "bf16", "block_size": 16},
        "kv_layout": "NHB[K|V]", "rope_base": 10000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [],
    },
    "packed_gqa2_vmul_paged_w2": {
        "why": "packed q|k|v row with the cache write in the same stage (a fused rope + cache "
               "backend), GQA 2:1, qk 80 / v 48, partial neox rotation of 48 dims, v multiplied by "
               "1.5 before both its hand-off and the bf16 cache write, two rows of which the second "
               "is CUDA-graph padding",
        "from_test_model": False, "packed": True,
        "n_q_heads": 4, "head_dim": 80, "v_dim": 48, "widths": [2], "contexts": [3, 50, 700],
        "op_params": {"n_kv_heads": 2, "rotary_dim": 48, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "rope_math": "fp32", "k_round": "bf16", "kv_fmt": "bf16", "kv_scale": "",
                      "block_size": 16, "kv_write": "paged", "v_mul": 1.5, "qkv_layout": "q|k|v",
                      "pre_norm": ""},
        "kv_layout": "NHB[K|V]", "rope_base": 10000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [1],
    },
    # --- v3: a per-head RMSNorm of q and k fused ahead of the rotation (pre_norm), and NoPE ---
    "packed_gqa4_qknorm_neox_none_w2": {
        "why": "q / k RMSNorm modules over head_dim with bf16 weights ahead of the rope, as a torch-native "
               "norm runs them (x * inv rounded to bf16 before the weight, the module's bf16 output into "
               "the rotation), full neox rotation in fp32, packed q|k|v row, GQA 4:1 (16 query / 4 kv "
               "heads, qk = v = 128), no cache write, two rows",
        "from_test_model": False, "packed": True,
        "n_q_heads": 16, "head_dim": 128, "v_dim": 128, "widths": [2], "contexts": [1, 100, 2048],
        "op_params": {"n_kv_heads": 4, "rotary_dim": 128, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "rope_math": "fp32", "kv_write": "none", "v_mul": 1.0, "qkv_layout": "q|k|v",
                      "pre_norm": "rms_per_head", "pre_norm_eps": 1e-6, "pre_norm_weight": "bf16",
                      "pre_norm_fmt": "bf16", "pre_norm_round": "bf16"},
        "bench_cache": {"kv_fmt": "bf16", "block_size": 16},
        "kv_layout": "NHB[K|V]", "rope_base": 1000000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [],
    },
    "packed_nope_qknorm_none_w3": {
        "why": "a NoPE layer (rotary_dim 0: no rotation, no table, no positions input) whose q / k still "
               "go through a weightless per-head RMSNorm (eps 1e-5, inputs of RMS ~0.004 so that eps "
               "moves the result), packed q|k|v row of 8 query / 2 kv heads of 64, no cache write, three "
               "rows",
        "from_test_model": False, "packed": True, "no_positions": True, "in_scale": 0.004,
        "n_q_heads": 8, "head_dim": 64, "v_dim": 64, "widths": [3], "contexts": [2, 17, 300],
        "op_params": {"n_kv_heads": 2, "rotary_dim": 0, "kv_write": "none", "v_mul": 1.0,
                      "qkv_layout": "q|k|v", "pre_norm": "rms_per_head", "pre_norm_eps": 1e-5,
                      "pre_norm_weight": "", "pre_norm_fmt": "", "pre_norm_round": ""},
        "bench_cache": {"kv_fmt": "fp8_e4m3fnuz", "block_size": 16},
        "kv_layout": "NHB[K|V]", "rope_base": 10000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [],
    },
    "packed_gqa2_qknorm_fused_gptj_fp8_w2": {
        "why": "a fused qk-norm + rope + cache kernel: weightless per-head RMSNorm whose fp32 output goes "
               "straight into a full GPT-J rotation (one rounding at the store), fp32 cos/sin table, the "
               "rounded k_rot quantised into an fp8 cache with the scale divide, packed q|k|v row of 4 "
               "query / 2 kv heads of 128, two rows of which the second is CUDA-graph padding",
        "from_test_model": False, "packed": True,
        "n_q_heads": 4, "head_dim": 128, "v_dim": 128, "widths": [2], "contexts": [3, 50, 700],
        "op_params": {"n_kv_heads": 2, "rotary_dim": 128, "rope_style": "gptj", "cos_sin_fmt": "fp32",
                      "rope_math": "fp32", "k_round": "bf16", "kv_fmt": "fp8_e4m3fnuz", "kv_scale": "div",
                      "block_size": 16, "kv_write": "paged", "v_mul": 1.0, "qkv_layout": "q|k|v",
                      "pre_norm": "rms_per_head", "pre_norm_eps": 1e-5, "pre_norm_weight": "",
                      "pre_norm_fmt": "", "pre_norm_round": ""},
        "kv_layout": "NHB[K|V]", "rope_base": 500000.0, "k_scale": 0.08, "v_scale": 0.06,
        "k_out": True, "pad_rows": [1],
    },
    "sep_gqa2_qknorm_w32_bf16ops_paged_w4": {
        "why": "separate q / k / v inputs, q / k norms with fp32 weights (the module's own fp32 multiply, "
               "one rounding at its bf16 output) ahead of a partial neox rotation of 32 of 64 dims in "
               "per-op bf16 math (a torch-native rope in eager), bf16 cache in a head-major K-half / "
               "V-half layout, k_rot handed off, four rows of which the last is CUDA-graph padding",
        "from_test_model": False,
        "n_q_heads": 4, "head_dim": 64, "v_dim": 64, "widths": [4], "contexts": [5, 64, 1000],
        "op_params": {"n_kv_heads": 2, "rotary_dim": 32, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "rope_math": "bf16_ops", "k_round": "bf16", "kv_fmt": "bf16", "kv_scale": "",
                      "block_size": 32, "kv_write": "paged", "v_mul": 1.0, "pre_norm": "rms_per_head",
                      "pre_norm_eps": 1e-6, "pre_norm_weight": "fp32", "pre_norm_fmt": "",
                      "pre_norm_round": "bf16"},
        "kv_layout": "N2HBD", "rope_base": 10000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [3],
    },
    # --- v5: the layer holds an fp32 cos / sin table the backend reads as a bf16 cast (cos_sin_src) ---
    "packed_mqa16_sgl_fp32src_none": {
        "why": "the development model's full-attention rope stage as SGLang runs it on one TP4 rank: packed "
               "q|k|v row of 16 query heads and 1 kv head (qk 192, v 128, 3392 columns), partial neox "
               "rotation of 64 dims by sgl_kernel rotary_embedding_kernel<bf16, bf16, true> (c10::BFloat16 "
               "operators: every product and sum rounded to bf16) on cos_sin_cache_as(bf16), the memoised bf16 "
               "copy of the layer's fp32 [140288, 64] table (base 1e7); v not multiplied (attention_value_scale "
               "folded into o_proj), no cache write (it is the attention backend's), width 1, the last "
               "context at the table's last row",
        "from_test_model": True, "packed": True, "max_pos": 140288,
        "n_q_heads": 16, "head_dim": 192, "v_dim": 128, "widths": [1], "contexts": [1, 4097, 140288],
        "op_params": {"n_kv_heads": 1, "rotary_dim": 64, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "cos_sin_src": "fp32", "rope_math": "bf16_ops", "kv_write": "none", "v_mul": 1.0,
                      "qkv_layout": "q|k|v", "pre_norm": ""},
        "bench_cache": {"kv_fmt": "fp8_e4m3fnuz", "block_size": 1},
        "kv_layout": "NHB[K|V]", "rope_base": 10000000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [],
    },
    "packed_gqa4_fp32src_fp32math_w2": {
        "why": "an fp32 cos / sin table read as its bf16 cast (cos_sin_src fp32) by a rope with fp32 products "
               "and sums (one rounding at the store), packed q|k|v row of 8 query / 2 kv heads (qk 128, v 64), "
               "partial neox rotation of 96 dims, no v multiply, no cache write, two rows",
        "from_test_model": False, "packed": True,
        "n_q_heads": 8, "head_dim": 128, "v_dim": 64, "widths": [2], "contexts": [3, 50, 700],
        "op_params": {"n_kv_heads": 2, "rotary_dim": 96, "rope_style": "neox", "cos_sin_fmt": "bf16",
                      "cos_sin_src": "fp32", "rope_math": "fp32", "kv_write": "none", "v_mul": 1.0,
                      "qkv_layout": "q|k|v", "pre_norm": ""},
        "bench_cache": {"kv_fmt": "bf16", "block_size": 16},
        "kv_layout": "NHB[K|V]", "rope_base": 1000000.0, "k_scale": 1.0, "v_scale": 1.0,
        "k_out": True, "pad_rows": [],
    },
    # --- v4: an fp8 cache write that multiplies by fp32(1 / scale) and saturates (kv_scale mul_recip) ---
    "packed_gqa8_qknorm_gptj_fp8rcp_w2": {
        "why": "a fused weightless qk-norm + full GPT-J rope + KV insert whose fp8 write is "
               "sat(x * fp32(1 / scale)) with the reciprocal taken once per call (MuseSpark's ROCm fused "
               "qk-norm + rope + KV insert, read in source only: no checkpoint). Head geometry from its "
               "source / config facts: head_dim 64, 16 query / 2 kv heads per rank (the kernel's tuned "
               "TP4 schedule), rotary over the whole head, fp32 cos / sin table, rms eps 1e-5. Packed "
               "q|k|v row, block 16, K|V per position (the LBHNC page). KV scales 7 * 2^-n: their fp32 "
               "reciprocals are off by ~2^-24.5 relative, while bf16 x / scale often lands exactly on an "
               "fp8 rounding midpoint, so div and mul_recip pick different fp8 codes (~1.5 % of them on "
               "random bf16 x). Two rows",
        "from_test_model": False, "packed": True,
        "n_q_heads": 16, "head_dim": 64, "v_dim": 64, "widths": [2], "contexts": [3, 50, 700],
        "op_params": {"n_kv_heads": 2, "rotary_dim": 64, "rope_style": "gptj", "cos_sin_fmt": "fp32",
                      "rope_math": "fp32", "k_round": "bf16", "kv_fmt": "fp8_e4m3fnuz",
                      "kv_scale": "mul_recip", "kv_sat": "satfinite", "block_size": 16, "kv_write": "paged",
                      "v_mul": 1.0, "qkv_layout": "q|k|v", "pre_norm": "rms_per_head", "pre_norm_eps": 1e-5,
                      "pre_norm_weight": "", "pre_norm_fmt": "", "pre_norm_round": ""},
        "kv_layout": "NHB[K|V]", "rope_base": 500000.0, "k_scale": 0.0546875, "v_scale": 0.109375,
        "k_out": True, "pad_rows": [],
    },
    "sep_mqa8_nope_fp8rcp_sat_w4": {
        "why": "the same saturating reciprocal-multiply fp8 write on a NoPE layer (no rotation, no table, no "
               "positions; a MuseSpark layer with rope_theta 0 keeps the weightless qk-norm and the KV "
               "insert): separate q / k / v inputs, MQA 8:1 with head_dim 128, head-major K-half / V-half "
               "layout with 32-position pages, k_scale 7 * 2^-9 and v_scale 7 * 2^-10 so that |x / scale| "
               "passes the fp8 max 240 for |k| > 3.3 and |v| > 1.6 (the clamp is exercised), q / k of RMS "
               "~0.004 so that eps moves the norm, four rows of which the last is CUDA-graph padding",
        "from_test_model": False, "no_positions": True, "in_scale": 0.004,
        "n_q_heads": 8, "head_dim": 128, "v_dim": 128, "widths": [4], "contexts": [5, 64, 1000],
        "op_params": {"n_kv_heads": 1, "rotary_dim": 0, "k_round": "bf16", "kv_fmt": "fp8_e4m3fnuz",
                      "kv_scale": "mul_recip", "kv_sat": "satfinite", "block_size": 32, "kv_write": "paged",
                      "v_mul": 1.0, "pre_norm": "rms_per_head", "pre_norm_eps": 1e-5, "pre_norm_weight": "",
                      "pre_norm_fmt": "", "pre_norm_round": ""},
        "kv_layout": "N2HBD", "rope_base": 10000.0, "k_scale": 0.013671875, "v_scale": 0.0068359375,
        "k_out": True, "pad_rows": [3],
    },
}
# The layer attribute paths of the q / k norm weights (a weighted pre_norm lists them in op_spec.weights).
Q_NORM_W = "self_attn.q_norm.weight"
K_NORM_W = "self_attn.k_norm.weight"

# The physical cache layouts the bench builds, as the logical shape of one page (the same three as
# decode_attention's bench, which reads what this template writes):
#   NHB[K|V]  [Hkv, B, qk + v], K and V concatenated per position
#   N2BHD     [2, B, Hkv, D],   K half then V half, position-major
#   N2HBD     [2, Hkv, B, D],   K half then V half, head-major
LAYOUTS = ("NHB[K|V]", "N2BHD", "N2HBD")
ROW_STEP = 7                    # row r decodes position ctx - 1 + ROW_STEP * r

STAGE_ID = "rope_kv"


def _page_shape(layout, hkv, b, qk, v):
    if layout == "NHB[K|V]":
        return (hkv, b, qk + v)
    if qk != v:
        raise ValueError(f"{layout} holds K and V in equal halves; qk {qk} != v {v}")
    return (2, b, hkv, qk) if layout == "N2BHD" else (2, hkv, b, qk)


def _writes(name):
    return SHAPES[name]["op_params"]["kv_write"] == "paged"


def _cache_cfg(name):
    """``(kv_fmt, block_size)`` of the bench cache: the backend's with the cache write, else the
    untouched cache's own (``bench_cache``)."""
    s, p = SHAPES[name], SHAPES[name]["op_params"]
    c = p if _writes(name) else s["bench_cache"]
    return c["kv_fmt"], int(c["block_size"])


def kv_strides(name):
    """The bench cache layout's element strides (``op_params["kv_strides"]`` with the cache write)."""
    s, p = SHAPES[name], SHAPES[name]["op_params"]
    _, b = _cache_cfg(name)
    lay, hkv, qk, v = s["kv_layout"], int(p["n_kv_heads"]), s["head_dim"], s["v_dim"]
    page = 1
    for x in _page_shape(lay, hkv, b, qk, v):
        page *= x
    if lay == "NHB[K|V]":
        return {"page": page, "head": b * (qk + v), "pos": qk + v, "v_offset": qk}
    if lay == "N2BHD":
        return {"page": page, "head": qk, "pos": hkv * qk, "v_offset": b * hkv * qk}
    return {"page": page, "head": b * qk, "pos": qk, "v_offset": hkv * b * qk}


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def _norm(p):
    return p.get("pre_norm") == "rms_per_head"


def _rot(p):
    return int(p["rotary_dim"])


def _norm_bound(L, s, p):
    """The fused q / k norm ahead of the rotation (PG 5: only roundings whose two inputs differ):
    the fp32 sum of squares, rsqrt and scale; the fp32 weight multiply; and each rounding to a
    narrower grid the reference models too (pre_norm_fmt, pre_norm_round), where an fp32 input can
    cross a boundary the fp64 one does not -- a whole ulp. Without a rotation the pre-rotation round
    is the output's own store (the reference then does not model it), so it is not a term."""
    if not _norm(p):
        return []
    twice = "an fp32 input can cross a rounding boundary the fp64 one does not"
    parts = [L.rmsnorm_bound(s["head_dim"], "fp32")]
    if p["pre_norm_weight"]:
        parts.append(L.rounding("fp32", "x * inv times the norm weight in fp32"))
    if p["pre_norm_fmt"]:
        parts.append(L.rounding(p["pre_norm_fmt"], "x * inv on its pre_norm_fmt grid").scaled(2, twice))
    if p["pre_norm_round"] and _rot(p):
        parts.append(L.rounding(p["pre_norm_round"], "the norm output rounded before the rotation").scaled(2, twice))
    return parts


def _cs_src(p):
    """``cos_sin_src`` as params.derive reads it: "fp32" when the layer's fp32 table is read as its
    bf16 cast, else "" (absent, or equal to ``cos_sin_fmt``)."""
    src = p.get("cos_sin_src") or ""
    return "" if src == p.get("cos_sin_fmt") else src


def _cs_cast(L):
    """The kernel reads ``bf16(cos)``, ``bf16(sin)`` of the layer's fp32 table: cos(1 + d), sin(1 + d'),
    |d| <= u; |x cos| + |y sin| <= sqrt(2) |(x, y)|, the rotated pair's norm, so two units against
    |x'| + RMS(x'). The float64 reference reads the layer's own (fp32) table."""
    return L.rounding("bf16", "fp32 cos / sin cast to bf16 before the products").scaled(
        2, "cos and sin, bounded by the rotated pair's norm")


def _rope_bound(L, p):
    if not _rot(p):
        return L.Bound(0.0, ["NoPE: no rotation"])
    if _cs_src(p):
        # v5: an fp32 table read as its bf16 cast (cos_sin_src): the cast is a term of either math
        if p["rope_math"] == "bf16_ops":
            b = L.rounding("bf16", "each rope product x*cos / y*sin rounded to bf16").scaled(
                2, "two products, bounded by the rotated pair's norm")
        else:
            b = L.Bound(2 * L.unit_roundoff("fp32"), ["rope products and sum in fp32"])
        return b + _cs_cast(L)
    if p["rope_math"] == "bf16_ops":
        # x' = R(R(x cos) - R(y sin)): two product roundings ahead of the output's own. Each is
        # relative to its product, not to x'; |x cos| + |y sin| <= sqrt(2) |(x, y)|, which is the
        # output pair's norm, so against |x'| + RMS(x') the two add at most ~2u.
        b = L.rounding("bf16", "each rope product x*cos / y*sin rounded to bf16").scaled(
            2, "two products, bounded by the rotated pair's norm")
        if p["cos_sin_fmt"] == "fp32":
            # the fp32 table is cast to the input's bf16 first: cos(1 + d), sin(1 + d'), |d| <= u, the
            # same pair-norm argument as the products
            b = b + L.rounding("bf16", "fp32 cos / sin cast to bf16 before the products").scaled(
                2, "cos and sin, bounded by the rotated pair's norm")
        return b
    return L.Bound(2 * L.unit_roundoff("fp32"), ["rope products and sum in fp32"])


def _v_bound(L, p):
    """``v`` as handed on: ``bf16(fp32(v) * fp32(v_mul))`` -- the constant's fp32 rounding, the fp32
    product and the bf16 store; the bf16 input is the same on both sides. Without the multiply, v is
    moved bit for bit."""
    if float(p["v_mul"]) == 1.0:
        return None
    return L.compose(L.Bound(2 * L.unit_roundoff("fp32"), ["v_mul rounded to fp32, v * v_mul in fp32"]),
                     L.rounding("bf16", "v * v_mul stored bf16"))


def tol(name):
    """The q_rot / k_rot ``numerics`` entry, derived the way a Contract derives a stage tolerance.

    The cos/sin table is the layer's stored one on both sides, so its rounding is not a term."""
    L = _lib()
    s, p = _cfg(name)
    return L.compose(*_norm_bound(L, s, p), _rope_bound(L, p), L.rounding("bf16", "stage output")).as_tol()


def v_tol(name):
    """The v output's ``numerics``: exact without a multiply, else the multiply's two roundings."""
    L = _lib()
    _, p = _cfg(name)
    b = _v_bound(L, p)
    return L.exact("v is moved, not computed") if b is None else b.as_tol()


def kv_tol(name):
    """The cache's ``numerics`` entry. With the cache write: the rope error, the bf16 round of k
    (``k_round``), the v multiply, the fp32 scale divide and the cache format's own rounding;
    untouched cache elements are compared too, and must come back bit-identical for the stage to
    stay inside this bound. Without it: the whole cache must come back bit for bit."""
    L = _lib()
    s, p = _cfg(name)
    if not _writes(name):
        return L.exact("kv_write none: the stage must not touch the cache")
    parts = _norm_bound(L, s, p) + [_rope_bound(L, p)]
    if p["k_round"]:
        parts.append(L.rounding(p["k_round"], "k_rot rounded before the cache write"))
    vb = _v_bound(L, p)
    if vb is not None:
        parts.append(vb)
    if p["kv_scale"] == "mul_recip":
        # fp32(1 / scale) and fp32(x * rcp): two fp32 roundings the float64 x / scale does not have. The
        # clamp to the fp8 max is exact on both sides (the reference clamps too).
        parts.append(L.Bound(2 * L.unit_roundoff("fp32"),
                             ["reciprocal of the KV scale rounded to fp32, times it in fp32"]))
    elif p["kv_scale"]:
        parts.append(L.Bound(L.unit_roundoff("fp32"), ["divide by the KV scale in fp32"]))
    parts.append(L.rounding(p["kv_fmt"], "cache element"))
    return L.compose(*parts).as_tol()


def _packed(name):
    return bool(SHAPES[name].get("packed"))


def qkv_cols(name):
    """``(q_size, k_size, v_size)``: the backend's ``qkv.split`` sizes of a packed row."""
    s, p = _cfg(name)
    hk = int(p["n_kv_heads"])
    return s["n_q_heads"] * s["head_dim"], hk * s["head_dim"], hk * s["v_dim"]


def _ports(name, w):
    s, p = _cfg(name)
    hq, hk = s["n_q_heads"], int(p["n_kv_heads"])
    heads = lambda n, h, dd: {"name": n, "shape": f"[{w}, {h}, {dd}]", "dtype": "bf16",  # noqa: E731
                              "layout": "heads", "rank": "own"}
    pos = [] if s.get("no_positions") else [
        {"name": "positions", "shape": f"[{w}]", "dtype": "int64", "layout": "rows", "rank": "own"}]
    if _packed(name):
        ins = [{"name": "qkv", "shape": f"[{w}, {sum(qkv_cols(name))}]", "dtype": "bf16", "layout": "row",
                "rank": "own"}] + pos
        outs = [heads("q_rot", hq, s["head_dim"]), heads("k_rot", hk, s["head_dim"]), heads("v", hk, s["v_dim"])]
        return ins, outs
    ins = [heads("q", hq, s["head_dim"]), heads("k", hk, s["head_dim"]), heads("v", hk, s["v_dim"])] + pos
    outs = [heads("q_rot", hq, s["head_dim"])]
    if s["k_out"]:
        outs.append(heads("k_rot", hk, s["head_dim"]))
    return ins, outs


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, _ = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _ports(name, w)
    what = "paged KV write" if _writes(name) else "no KV write"
    return {"stage": STAGE_ID, "layer_kind": f"template_{name}",
            "native_op": f"synthetic rope + {what} ({s['why']})",
            "inputs": ins, "outputs": outs, "weights": _weights(name), "widths": [w], "dtype": "bf16",
            "regime": "decode"}


def _weights(name):
    """The layer tensors the stage reads besides the table and the cache: the q / k norm weights of
    a weighted pre_norm (every bench shape with one also rotates k)."""
    _, p = _cfg(name)
    return [Q_NORM_W, K_NORM_W] if _norm(p) and p["pre_norm_weight"] else []


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics.

    ``kv`` is whether the stage takes the cache: without the cache write it does not, and the
    ``kv_write`` entry then only makes the bench compare the whole cache against the pristine one
    (no "write undone" negative applies to a stage that must not write)."""
    o = op_spec(name, width=width)
    t = tol(name)
    num = {x["name"]: (v_tol(name) if x["name"] == "v" else t) for x in o["outputs"]}
    outs = [dict(x, tol=num[x["name"]]["tol"]) for x in o["outputs"]]
    return {"id": STAGE_ID, "tp": 1, "native_op": o["native_op"], "inputs": o["inputs"], "outputs": outs,
            "weights": o["weights"], "kv": _writes(name), "consumes": [x["name"] for x in o["inputs"]],
            "produces": [x["name"] for x in outs], "numerics": num,
            "kv_write": {"name": "kv_cache", "numerics": kv_tol(name)}}


def op_params(name):
    p = dict(SHAPES[name]["op_params"])
    if _writes(name):
        p["kv_strides"] = kv_strides(name)
    return p


def widths(name):
    return list(SHAPES[name]["widths"])


def contexts(name):
    return list(SHAPES[name]["contexts"])


# ---------------------------------------------------------------------------
# the synthetic layer, inputs and paged cache
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _fp8(fmt):
    torch = _torch()
    return {"fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3": torch.float8_e4m3fn}[fmt]


def _max_pos(name):
    """Table rows: the shape's own ``max_pos`` (a real table size; positions must stay inside), else
    just past the last position the bench decodes."""
    s, _ = _cfg(name)
    need = max(s["contexts"]) + ROW_STEP * (max(s["widths"]) - 1)
    if "max_pos" in s:
        if need > int(s["max_pos"]):
            raise ValueError(f"{name}: position {need - 1} is past the table's {s['max_pos']} rows")
        return int(s["max_pos"])
    return need + ROW_STEP + 1


def cos_sin_cache(name):
    """``[max_pos, rotary_dim]`` cos | sin, computed the way vLLM's (and SGLang's) ``RotaryEmbedding``
    does (fp32, then the format the layer stores: ``cos_sin_src`` when set -- SGLang keeps fp32 on
    HIP -- else ``cos_sin_fmt``)."""
    torch = _torch()
    s, p = _cfg(name)
    rot = int(p["rotary_dim"])
    inv = 1.0 / (float(s["rope_base"]) ** (torch.arange(0, rot, 2, dtype=torch.float) / rot))
    f = torch.einsum("i,j -> ij", torch.arange(_max_pos(name), dtype=torch.float), inv)
    cache = torch.cat((f.cos(), f.sin()), dim=-1)
    return cache.to(torch.bfloat16 if (_cs_src(p) or p["cos_sin_fmt"]) == "bf16" else torch.float32)


def Layer(name, device):
    """Stands in for the framework layer: the stage may read tensors off it and nothing else.

    A real ``torch.nn.Module`` tree, so the candidate leg's fence (a forward pre-hook on every
    submodule) catches a candidate that tries to run it. The rotary module keeps the cos | sin
    table and the attention module the fp32 KV scales, where vLLM puts them.
    """
    torch = _torch()
    s, _ = _cfg(name)

    class _Mod(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    layer, attn, inner, rope = _Mod(), _Mod(), _Mod(), _Mod()
    _, p = _cfg(name)
    if _rot(p):
        # a NoPE layer has no table (and the stage must not look for one)
        rope.register_buffer("cos_sin_cache", cos_sin_cache(name))
    inner.register_buffer("_k_scale", torch.tensor(float(s["k_scale"]), dtype=torch.float32))
    inner.register_buffer("_v_scale", torch.tensor(float(s["v_scale"]), dtype=torch.float32))
    attn.rotary_emb, attn.attn = rope, inner
    if _norm(p) and p["pre_norm_weight"]:
        # q / k norm weights spread over [0.25, 2): a dropped, swapped or misindexed weight is visible
        g = torch.Generator(device="cpu").manual_seed(7121)
        dt = torch.bfloat16 if p["pre_norm_weight"] == "bf16" else torch.float32
        for mod in ("q_norm", "k_norm"):
            m = _Mod()
            w = 0.25 + 1.75 * torch.rand((s["head_dim"],), generator=g, dtype=torch.float32)
            m.weight = torch.nn.Parameter(w.to(dt), requires_grad=False)
            setattr(attn, mod, m)
    layer.self_attn = attn
    return layer.to(device).eval()


def _norm_weight(name, layer, which):
    """The layer's q / k norm weight (``which`` "q" / "k"), or None for a weightless norm."""
    _, p = _cfg(name)
    if not p["pre_norm_weight"]:
        return None
    return getattr(layer.self_attn, f"{which}_norm").weight


def positions(name, ctx, width):
    """Row r decodes position ``ctx - 1 + ROW_STEP * r``: every row reads another table row."""
    return [int(ctx) - 1 + ROW_STEP * r for r in range(int(width))]


class KV:
    """A paged KV cache, its pristine copy and the slot mapping of the step's tokens."""

    class _MD:
        def __init__(self, slot_mapping, seq_lens):
            self.slot_mapping, self.seq_lens = slot_mapping, seq_lens

    def __init__(self, cache, slots, slot_host, lens):
        self.cache, self.pristine = cache, cache.clone()
        self.slots, self.slot_host = slots, [int(x) for x in slot_host]
        torch = _torch()
        self.seq_lens = torch.tensor([int(x) for x in lens], dtype=torch.int32, device=cache.device)
        self.md = KV._MD(slots, self.seq_lens)
        # Host mirror: nothing on the reference / native path reads device memory back, which a
        # CUDA graph capture would abort on.
        self.lens = [int(x) for x in lens]


def make_kv(name, ctx, width, device, seed=0):
    """A cache of random contents and the slot of each row's current token.

    Only the pages the step writes exist, plus spares that are never written; rows take pages
    back to front with a gap, so a kernel that assumes slot == row or consecutive pages fails here.
    Without the cache write the same cache is built and must come back untouched.
    """
    torch = _torch()
    s, p = _cfg(name)
    fmt, B = _cache_cfg(name)
    Hkv = int(p["n_kv_heads"])
    n_pages = 2 * int(width) + 1
    pos = positions(name, ctx, width)
    slots = []
    for r in range(int(width)):
        page = n_pages - 2 - 2 * r
        slots.append(-1 if r in s["pad_rows"] else page * B + pos[r] % B)
    g = torch.Generator(device="cpu").manual_seed(2003 + seed)
    vals = torch.randn((n_pages,) + _page_shape(s["kv_layout"], Hkv, B, s["head_dim"], s["v_dim"]),
                       generator=g, dtype=torch.float32)
    if fmt == "bf16":
        cache = vals.to(torch.bfloat16).to(device)
    else:
        cache = vals.to(_fp8(fmt)).view(torch.uint8).to(device)
    return KV(cache, torch.tensor(slots, dtype=torch.int64, device=device), slots, [x + 1 for x in pos])


def make_inputs(name, ctx, width, device, seed=0):
    """q / k / v of one step (redrawn per seed; one packed row with ``packed``) and its positions
    (fixed per context: the graph replay only refills the floating-point inputs, and the slots in
    the cache follow them)."""
    torch = _torch()
    s, p = _cfg(name)
    g = torch.Generator(device="cpu").manual_seed(4409 + seed)
    hk = int(p["n_kv_heads"])
    pos = {} if s.get("no_positions") else {
        "positions": torch.tensor(positions(name, ctx, width), dtype=torch.int64, device=device)}
    if _packed(name):
        qkv = torch.randn((width, sum(qkv_cols(name))), generator=g, dtype=torch.float32)
        if _norm(p):
            qkv = _head_scaled(name, qkv, g)
        return dict({"qkv": qkv.to(torch.bfloat16).to(device)}, **pos)
    q = torch.randn((width, s["n_q_heads"], s["head_dim"]), generator=g, dtype=torch.float32)
    k = torch.randn((width, hk, s["head_dim"]), generator=g, dtype=torch.float32)
    v = torch.randn((width, hk, s["v_dim"]), generator=g, dtype=torch.float32)
    if _norm(p):
        qk = _head_scaled(name, torch.cat((q, k), 1).reshape(width, -1), g).reshape(width, -1, s["head_dim"])
        q, k = qk[:, : s["n_q_heads"]], qk[:, s["n_q_heads"]:]
    return dict({"q": q.to(torch.bfloat16).to(device), "k": k.to(torch.bfloat16).to(device),
                 "v": v.to(torch.bfloat16).to(device)}, **pos)


def _head_scaled(name, x, g):
    """With a pre-norm: every q / k head of every row (the leading columns of ``x [rows, ...]``, one
    head_dim each) times its own factor in [e^-1.5, e^1.5), and everything times ``in_scale``. A
    norm over the wrong extent (the whole row, the wrong head) or a dropped one then misses by far
    more than tol; a small ``in_scale`` makes ``eps`` matter."""
    torch = _torch()
    s, p = _cfg(name)
    nh = s["n_q_heads"] + int(p["n_kv_heads"])
    f = torch.exp(3.0 * torch.rand((x.shape[0], nh), generator=g, dtype=torch.float32) - 1.5)
    x = x.clone()
    x[:, : nh * s["head_dim"]] *= f.repeat_interleave(s["head_dim"], 1)
    return x * float(s.get("in_scale", 1.0))


def split_qkv(name, inputs, order=("q", "k", "v")):
    """``(q, k, v)`` as ``[rows, heads, dim]`` views: the separate inputs, or the packed row split
    the way the backend does (``qkv.split([q_size, k_size, v_size], -1)``). ``order`` permutes the
    split (a counter-proof only: the bench always uses q | k | v)."""
    if not _packed(name):
        return inputs["q"], inputs["k"], inputs["v"]
    s, p = _cfg(name)
    hk = int(p["n_kv_heads"])
    sizes = dict(zip(("q", "k", "v"), qkv_cols(name)))
    parts = dict(zip(order, inputs["qkv"].split([sizes[x] for x in order], dim=-1)))
    w = inputs["qkv"].shape[0]
    return (parts["q"].reshape(w, s["n_q_heads"], s["head_dim"]), parts["k"].reshape(w, hk, s["head_dim"]),
            parts["v"].reshape(w, hk, s["v_dim"]))


def kv_reset(name, kv):
    """Put the cache back to its pristine contents (before every stage call)."""
    kv.cache.copy_(kv.pristine)


def _as_float(name, c, dtype):
    fmt, _ = _cache_cfg(name)
    if fmt != "bf16":
        c = c.view(_fp8(fmt))
    return c.to(_torch().float32).to(dtype)


def kv_readback(name, kv):
    """The whole cache, float32, in its physical shape."""
    return _as_float(name, kv.cache, _torch().float32)


def _pages(name, c):
    s, p = _cfg(name)
    _, B = _cache_cfg(name)
    return c.view((-1,) + _page_shape(s["kv_layout"], int(p["n_kv_heads"]), B, s["head_dim"], s["v_dim"]))


def _write(name, pages, page, off, K, V):
    """``K`` [Hkv, qk] / ``V`` [Hkv, v] into position ``off`` of page ``page`` (logical indexing, so
    the bench does not share the kernel's stride arithmetic)."""
    s, _ = _cfg(name)
    qk = s["head_dim"]
    if s["kv_layout"] == "NHB[K|V]":
        pages[page, :, off, :qk] = K
        pages[page, :, off, qk:] = V
    elif s["kv_layout"] == "N2BHD":
        pages[page, 0, off] = K
        pages[page, 1, off] = V
    else:
        pages[page, 0, :, off] = K
        pages[page, 1, :, off] = V


def _norm64(name, layer, x, which):
    """The fused pre-norm in float64: ``ref_stage_lib.rmsnorm`` per head with the layer's weight (ones
    for a weightless norm) and the backend's rounding before the weight (``pre_norm_fmt``), then its
    rounding before the rotation (``pre_norm_round``; with no rotation that is the output's store)."""
    L = _lib()
    torch = _torch()
    s, p = _cfg(name)
    if not _norm(p):
        return x
    w = _norm_weight(name, layer, which)
    w = w.detach().cpu() if w is not None else torch.ones(s["head_dim"], dtype=torch.float64)
    y = L.rmsnorm(x.detach().cpu(), w, float(p["pre_norm_eps"]), norm_fmt=p["pre_norm_fmt"] or None)
    if p["pre_norm_round"] and _rot(p):
        y = L._round_fmt(y, p["pre_norm_round"])
    return y


def _sat64(name):
    """``x -> x`` clamped to the cache format's fp8 range when the write saturates (``kv_sat``), else
    ``x`` itself."""
    L = _lib()
    _, p = _cfg(name)
    if p.get("kv_scale") != "mul_recip" or p.get("kv_sat") != "satfinite":
        return lambda x: x
    mx = L.FP8_MAX[p["kv_fmt"]]
    return lambda x: x.clamp(-mx, mx)


def ref64(name, layer, inputs, kv):
    """The float64 reference: the optional per-head q / k RMSNorm (:func:`_norm64`),
    ``ref_stage_lib.rope`` on the layer's own cos/sin table (none for NoPE), ``v * v_mul``, and the
    pristine cache -- with the cache write, carrying the current token's ``k_rot / k_scale`` and
    ``v * v_mul / v_scale`` at its slot."""
    L = _lib()
    torch = _torch()
    s, p = _cfg(name)
    q, k, v = split_qkv(name, inputs)
    q, k = _norm64(name, layer, q, "q"), _norm64(name, layer, k, "k")
    if _rot(p):
        qr, kr = L.rope(q, k, inputs["positions"], rotary_dim=_rot(p), is_neox=p["rope_style"] == "neox",
                        cos_sin_cache=layer.self_attn.rotary_emb.cos_sin_cache)
    else:
        qr, kr = L.f64(q).cpu(), L.f64(k).cpu()
    v = L.f64(v).cpu() * float(p["v_mul"])
    cache = _as_float(name, kv.pristine, torch.float64).cpu()
    if _writes(name):
        ks = float(layer.self_attn.attn._k_scale) if p["kv_scale"] else 1.0
        vs = float(layer.self_attn.attn._v_scale) if p["kv_scale"] else 1.0
        pages = _pages(name, cache)
        B = int(p["block_size"])
        # a saturating write (kv_sat) clamps to the fp8 max; the float64 quotient is otherwise exact
        sat = _sat64(name)
        for r, slot in enumerate(kv.slot_host):
            if slot >= 0:
                _write(name, pages, slot // B, slot % B, sat(kr[r] / ks), sat(v[r] / vs))
    outs = (qr.to(torch.float64),) + ((kr.to(torch.float64),) if s["k_out"] else ())
    if _packed(name):
        outs += (v,)
    return outs + (cache,)


# ---------------------------------------------------------------------------
# the native: the same backend algorithm in torch
# ---------------------------------------------------------------------------

def _rot_native(x, cos, sin, neox, math):
    """vLLM's two rope paths: ``fp32`` is the C kernel (fp32 products and sums, one rounding at the
    store), ``bf16_ops`` is ``ApplyRotaryEmb.forward_static`` on bf16 tensors (every op rounded) --
    and sgl_kernel's ``rotary_embedding_kernel<bf16, ...>``, whose c10::BFloat16 ``*`` / ``-`` / ``+``
    each round to bf16 (sglang/kernels/aot/csrc/elementwise/pos_enc.cu:20-41)."""
    torch = _torch()
    if math == "bf16_ops":
        x, cos, sin = x.to(torch.bfloat16), cos.to(torch.bfloat16), sin.to(torch.bfloat16)
    else:
        x, cos, sin = x.float(), cos.float(), sin.float()
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    if neox:
        x1, x2 = torch.chunk(x, 2, dim=-1)
    else:
        x1, x2 = x[..., ::2], x[..., 1::2]
    o1, o2 = x1 * cos - x2 * sin, x2 * cos + x1 * sin
    return torch.cat((o1, o2), -1) if neox else torch.stack((o1, o2), -1).flatten(-2)


def _norm_native(name, layer, x, which, swap_weights=False):
    """The pre-norm as the backend runs it (vLLM's IR rms_norm, native / C provider, or a fused
    kernel): ``x * rsqrt(mean(x^2) + eps)`` in fp32, rounded to ``pre_norm_fmt`` before the weight
    (the native provider's ``x.to(weight.dtype) * weight`` with a bf16 weight: the product of two
    bf16 is exact in fp32, so this is that op), times the weight in fp32, rounded to
    ``pre_norm_round`` (the module's stored output) or kept fp32 into the rotation (a fused kernel).
    Without a pre-norm ``x`` itself. ``swap_weights`` is an L1 counter-proof only."""
    torch = _torch()
    _, p = _cfg(name)
    if not _norm(p):
        return x
    xf = x.float()
    n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(p["pre_norm_eps"]))
    if p["pre_norm_fmt"]:
        n = n.to(torch.bfloat16).float()
    w = _norm_weight(name, layer, {"q": "k", "k": "q"}[which] if swap_weights else which)
    if w is not None:
        n = n * w.float()
    if p["pre_norm_round"]:
        n = n.to(torch.bfloat16).float()
    return n


def native(name, *, split_order=("q", "k", "v"), **norm_flip):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend algorithm in torch (the split
    of a packed row, the optional q / k pre-norm, the rope, ``v = v * v_mul`` on the bf16 tensor as
    the model forward does it, and with the cache write the cache store). ``split_order`` and
    ``norm_flip`` are for the L1 counter-proofs only."""
    def fn(layer, **inputs):
        torch = _torch()
        s, p = _cfg(name)
        kv = inputs["kv"]
        rot = _rot(p)
        if rot:
            neox = p["rope_style"] == "neox"
            cs = layer.self_attn.rotary_emb.cos_sin_cache.index_select(0, inputs["positions"])
            if _cs_src(p):
                # SGLang's cos_sin_cache_as(bf16): the kernel reads a bf16 copy of the fp32 table
                cs = cs.to(torch.bfloat16)
            cos, sin = cs[:, : rot // 2], cs[:, rot // 2:]
        q, k, v = split_qkv(name, inputs, split_order)

        def apply(x):
            if not rot:
                return x.float()
            r = _rot_native(x[..., :rot], cos, sin, neox, p["rope_math"])
            return torch.cat((r.float(), x[..., rot:].float()), -1)

        q_rot = apply(_norm_native(name, layer, q, "q", **norm_flip))
        k_rot = apply(_norm_native(name, layer, k, "k", **norm_flip))
        if float(p["v_mul"]) != 1.0:
            v = v * float(p["v_mul"])              # a bf16 tensor times a Python float, as in the model
        if _writes(name):
            kc = k_rot.to(torch.bfloat16).float() if p["k_round"] == "bf16" else k_rot
            vc = v.float()
            if p["kv_scale"] == "mul_recip":
                # inv = 1.0f / *scale once (an fp32 tensor division), x * inv per element, then the
                # saturating convert's clamp of finite values (kv_sat "satfinite"; NaN / Inf pass)
                ks, vs = layer.self_attn.attn._k_scale, layer.self_attn.attn._v_scale
                kc, vc = kc * (torch.ones_like(ks) / ks), vc * (torch.ones_like(vs) / vs)
                if p.get("kv_sat") == "satfinite":
                    mx = {"fp8_e4m3fnuz": 240.0, "fp8_e4m3": 448.0}[p["kv_fmt"]]
                    kc = torch.where(torch.isfinite(kc), kc.clamp(-mx, mx), kc)
                    vc = torch.where(torch.isfinite(vc), vc.clamp(-mx, mx), vc)
            elif p["kv_scale"]:
                kc, vc = kc / layer.self_attn.attn._k_scale, vc / layer.self_attn.attn._v_scale
            dt = torch.bfloat16 if p["kv_fmt"] == "bf16" else _fp8(p["kv_fmt"])
            pages = _pages(name, kv.cache.view(dt) if p["kv_fmt"] != "bf16" else kv.cache)
            B = int(p["block_size"])
            for r, slot in enumerate(kv.slot_host):
                if slot >= 0:
                    _write(name, pages, slot // B, slot % B, kc[r].to(dt), vc[r].to(dt))
        outs = (q_rot.to(torch.bfloat16),)
        if s["k_out"]:
            outs += (k_rot.to(torch.bfloat16),)
        if _packed(name):
            outs += (v.contiguous(),)
        return outs
    return fn


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call (6 flops per rotated pair), for a cost-per-element read of the timings."""
    s, p = _cfg(name)
    return 3.0 * width * (s["n_q_heads"] + int(p["n_kv_heads"])) * int(p["rotary_dim"])
