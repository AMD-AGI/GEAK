"""op template ``decode_attention`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage
spec and tolerance, random weights and a paged KV cache, the float64 reference (``ref_stage_lib``,
the same asset the Contract phase uses) and ``native``, a vectorised torch implementation of the
same backend algorithm that serves as the baseline leg and the speed denominator.

Shapes with ``op_params.kv_write = "fold"`` also write the current token into the cache, so their
stage spec carries ``kv_write`` (the rope_kv mechanism): ``template_cases`` resets the cache to its
pristine random contents before every call (:func:`kv_reset`) and compares the whole cache after it
(:func:`kv_readback`) against the one ``ref64`` returns after the output. The pristine cache holds
random values **at the current token's slot too**, so a stage that writes nothing fails the cache
check, and a stage that reads the last position back from the cache instead of taking the current
token from its inputs attends a random key (see ``native(..., variant=...)`` for both, used by the
L1 check).

Shapes with ``op_params.o_gate = "sigmoid"`` also take the gate as an input in one of its port forms
(``SHAPES[name]["gate"]``) and apply it after the attention output's bf16 rounding (:func:`apply_gate`).

Shapes in the ``TOK_K|V`` layout (version 7) are SGLang's token-addressed KV: separate K and V pool buffers
(one row per token, ``block_size`` 1), the table SGLang's ``req_to_token`` indexed by ``req_pool_indices``,
handed to the stage as :class:`SGLKV` -- the attributes ``cases_sglang.DecodeKV`` exposes. The cache check
reads back (and ``ref64`` returns) the K buffer then the V buffer, flattened into one tensor. Their native
merges the splits the way SGLang's stage 2 does (``split_merge "lse"``).

Shapes with ``op_params.kv_select = "block_list"`` (version 8) attend only the logical blocks an int32 selection
port lists (``SHAPES[name]["sel"]``: the port's form -- one list per row ``[w, NB]`` or one per kv head ``[w, kv_heads,
NB]`` -- and NB); :func:`make_inputs` draws a canonical selection per seed (the row's local block always, then
distinct random earlier blocks, ascending, -1 padding past the row's blocks; a padding row's list is empty), and the
reference / native attend those blocks as the block-sparse backend does (vLLM MiniMax-M3 Path A: one split-K segment
per ``cdiv(NB, segments)`` entries, the partial last block masked by the length, each segment's partial normalised and
rounded to bf16 (``partial_fmt``), merged by log-sum-exp).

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


# Each entry is one verified configuration: ``heads`` / dims / widths / contexts shape the task,
# the rest is the ``op_params`` of params.py (what the backend does). ``from_test_model`` marks the
# shapes taken from the model the workflow is developed on; a template needs at least two that are
# not, so that passing is evidence of generality rather than of fitting one checkpoint.
# Fold shapes also name their ports (``ports``: q / k / v / out, ``out_flat``), the fp32 KV scales
# the layer holds and the rows that are CUDA-graph padding (slot -1, seq_len 0).
SHAPES = {
    "gqa16_fp8_split": {
        "why": "fp8 KV + fp8 query + fp8 numerator + 16-way split-K, unequal qk / v head dims",
        "from_test_model": True,
        "n_q_heads": 16, "qk_dim": 192, "v_dim": 128, "widths": [1], "contexts": [12, 33, 1024],
        "op_params": {"n_kv_heads": 1, "kv_fmt": "fp8_e4m3fnuz", "block_size": 32, "bt_stride": 64,
                      "scale": 192 ** -0.5, "tile": 32, "segments": 16, "window": 0,
                      "q_fmt": "fp8_e4m3fnuz", "p_fmt": "fp8_e4m3fnuz", "sinks": False,
                      "kv_write": "none", "o_gate": ""},
        "kv_layout": "NHB[K|V]",
    },
    "gqa8_bf16_exact": {
        "why": "bf16 cache, no rounding switches, one segment: the plain GQA decode path",
        "from_test_model": False,
        "n_q_heads": 8, "qk_dim": 128, "v_dim": 128, "widths": [1], "contexts": [7, 64, 513],
        "op_params": {"n_kv_heads": 1, "kv_fmt": "bf16", "block_size": 16, "bt_stride": 64,
                      "scale": 128 ** -0.5, "tile": 32, "segments": 1, "window": 0,
                      "q_fmt": "", "p_fmt": "", "sinks": False, "kv_write": "none", "o_gate": ""},
        "kv_layout": "N2BHD",
    },
    "swa_sinks_w2": {
        "why": "sliding window + per-head sinks + width 2 + 2 kv heads: the windowed MoE-style path",
        "from_test_model": False,
        "n_q_heads": 4, "qk_dim": 128, "v_dim": 128, "widths": [2], "contexts": [40, 300, 1025],
        "op_params": {"n_kv_heads": 2, "kv_fmt": "fp8_e4m3fnuz", "block_size": 16, "bt_stride": 96,
                      "scale": 128 ** -0.5, "tile": 32, "segments": 4, "window": 256,
                      "q_fmt": "", "p_fmt": "fp8_e4m3fnuz", "sinks": True, "sink_fmt": "fp32",
                      "kv_write": "none", "o_gate": ""},
        "kv_layout": "N2HBD",
    },
    "mha_bf16_w4": {
        "why": "MHA (no head grouping), 64-wide heads, width 4, 64-position pages, bf16 numerator "
               "(a backend whose P @ V runs in the query's bf16); version 6: pinned to one task per kv head "
               "(perf split 1), the full-context path of v5",
        "from_test_model": False,
        "perf": {"split": 1},
        "n_q_heads": 2, "qk_dim": 64, "v_dim": 64, "widths": [4], "contexts": [3, 128, 700],
        "op_params": {"n_kv_heads": 2, "kv_fmt": "bf16", "block_size": 64, "bt_stride": 32,
                      "scale": 64 ** -0.5, "tile": 64, "segments": 2, "window": 0,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": False, "kv_write": "none", "o_gate": ""},
        "kv_layout": "N2BHD",
    },
    # --- kv_write = "fold": the stage writes the current token and attends it from registers ---
    "fold_gqa4_bf16": {
        "why": "fold: the current token's K / V written by one owner task per kv head and attended "
               "from registers; bf16 cache, GQA 4:1, no window, bf16 numerator over 8 split-K "
               "segments of 16-position tiles, a context of 1 (only the current token) included; "
               "output handed off flattened [w, heads * v] in 16-column tiles; rope-stage port names",
        "from_test_model": False,
        "n_q_heads": 16, "qk_dim": 128, "v_dim": 128, "widths": [1], "contexts": [1, 37, 600],
        "op_params": {"n_kv_heads": 4, "kv_fmt": "bf16", "block_size": 16, "bt_stride": 48,
                      "scale": 128 ** -0.5, "tile": 16, "segments": 8, "window": 0,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": False, "kv_write": "fold",
                      "kv_scale": "", "o_gate": ""},
        "kv_layout": "N2HBD", "ports": {"q": "q_rot", "k": "k_rot", "v": "v", "out": "attn"},
        "out_flat": True, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [],
    },
    "fold_fp8_swa_xpacked_w2": {
        "why": "fold into an fp8 cache with the KV-scale divide (k_scale 0.3, folded into the logit "
               "scale) in the x-packed paged-attention layout with K and V in two halves of the "
               "allocation (K [pages, kv_heads, dim/16, block, 16], V [pages, kv_heads, dim, block]); "
               "sliding window + sinks, width 2, bf16 numerator, one segment",
        "from_test_model": False,
        "n_q_heads": 4, "qk_dim": 128, "v_dim": 128, "widths": [2], "contexts": [2, 70, 1000],
        "op_params": {"n_kv_heads": 2, "kv_fmt": "fp8_e4m3fnuz", "block_size": 16, "bt_stride": 80,
                      "scale": 128 ** -0.5 * 0.3, "tile": 16, "segments": 1, "window": 64,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": True, "sink_fmt": "fp32", "kv_write": "fold",
                      "kv_scale": "div", "o_gate": ""},
        "kv_layout": "LHBNC_X", "ports": {"q": "query", "k": "key", "v": "value", "out": "out"},
        "out_flat": False, "k_scale": 0.3, "v_scale": 1.0, "pad_rows": [],
    },
    "fold_mha_split_pad_w3": {
        "why": "fold with MHA (every task owns its kv head's write), fp8 cache without a scale, fp8 "
               "query and numerator, 4 split-K segments, unequal qk / v head dims, width 3 of which "
               "row 1 is CUDA-graph padding (slot -1, seq_len 0: no write, zero output); flattened "
               "output",
        "from_test_model": False,
        "n_q_heads": 4, "qk_dim": 192, "v_dim": 128, "widths": [3], "contexts": [3, 65, 777],
        "op_params": {"n_kv_heads": 4, "kv_fmt": "fp8_e4m3fnuz", "block_size": 32, "bt_stride": 40,
                      "scale": 192 ** -0.5, "tile": 32, "segments": 4, "window": 0,
                      "q_fmt": "fp8_e4m3fnuz", "p_fmt": "fp8_e4m3fnuz", "sinks": False,
                      "kv_write": "fold", "kv_scale": "", "o_gate": ""},
        "kv_layout": "NHB[K|V]", "ports": {"q": "q", "k": "k", "v": "v", "out": "attn_out"},
        "out_flat": True, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [1],
    },
    # --- o_gate = "sigmoid": the model's output gate after the attention call, inside the stage ---
    # ``gate``: the gate's port form -- "sep" ([w, H, Dv]), "sep_flat" ([w, H * Dv]) or "q_gate"
    # ([w, H, qk + Dv], per head the pre-norm q then the gate) -- and its port name.
    "gate_fold_flat_gqa3": {
        "why": "o_gate sigmoid with the sigmoid kept in fp32 (an Inductor-fused or Triton gate, one rounding "
               "at the store) from a separate flattened gate port [w, H * Dv]; fold, bf16 cache, GQA 4:1 "
               "over 3 kv heads, bf16 numerator over 2 split-K segments of 16-position tiles, width 2, a "
               "context of 1 included; flattened output",
        "from_test_model": False,
        "n_q_heads": 12, "qk_dim": 128, "v_dim": 128, "widths": [2], "contexts": [1, 45, 300],
        "op_params": {"n_kv_heads": 3, "kv_fmt": "bf16", "block_size": 16, "bt_stride": 32,
                      "scale": 128 ** -0.5, "tile": 16, "segments": 2, "window": 0,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": False, "kv_write": "fold",
                      "kv_scale": "", "o_gate": "sigmoid", "o_gate_fmt": "", "o_norm": ""},
        "kv_layout": "N2HBD", "ports": {"q": "q_rot", "k": "k_rot", "v": "v", "out": "attn"},
        "gate": {"form": "sep_flat", "name": "gate"},
        "out_flat": True, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [],
    },
    "gate_qgate_eager_sinks_w3": {
        "why": "o_gate sigmoid rounded to bf16 before the product (eager torch) with the gate packed per "
               "head after the pre-norm query in a q_gate [w, H, qk + Dv] port; no fold, fp8 cache, fp8 "
               "numerator over 4 split-K segments, sinks, MQA (4 query heads on one kv head), 64-wide "
               "heads, width 3, 3-D output",
        "from_test_model": False,
        "n_q_heads": 4, "qk_dim": 64, "v_dim": 64, "widths": [3], "contexts": [5, 90, 640],
        "op_params": {"n_kv_heads": 1, "kv_fmt": "fp8_e4m3fnuz", "block_size": 32, "bt_stride": 24,
                      "scale": 64 ** -0.5, "tile": 32, "segments": 4, "window": 0,
                      "q_fmt": "", "p_fmt": "fp8_e4m3fnuz", "sinks": True, "sink_fmt": "fp32",
                      "kv_write": "none", "o_gate": "sigmoid", "o_gate_fmt": "bf16", "o_norm": ""},
        "kv_layout": "N2BHD", "gate": {"form": "q_gate", "name": "q_gate"},
    },
    "gate_rms_fold_fp8_v192": {
        "why": "o_gate sigmoid behind the weightless per-head RMS norm (the fused rms_norm_gated form, eps "
               "0.05 so that the epsilon is visible) from a separate 3-D gate port; fold into an fp8 cache "
               "with the k_scale divide (0.5), GQA 2:1, v head dim 192 > qk 128, window 128, one segment, "
               "bf16 numerator, 3-D output",
        "from_test_model": False,
        "n_q_heads": 8, "qk_dim": 128, "v_dim": 192, "widths": [1], "contexts": [3, 200, 900],
        "op_params": {"n_kv_heads": 4, "kv_fmt": "fp8_e4m3fnuz", "block_size": 16, "bt_stride": 64,
                      "scale": 128 ** -0.5 * 0.5, "tile": 32, "segments": 1, "window": 128,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": False, "kv_write": "fold",
                      "kv_scale": "div", "o_gate": "sigmoid", "o_gate_fmt": "", "o_norm": "rms",
                      "o_norm_eps": 0.05},
        "kv_layout": "NHB[K|V]", "ports": {"q": "q", "k": "k", "v": "v", "out": "attn_out"},
        "gate": {"form": "sep", "name": "og"},
        "out_flat": False, "k_scale": 0.5, "v_scale": 1.0, "pad_rows": [],
    },
    # --- sink_fmt = "bf16": the sink tensor is a bf16 model parameter at a path the stage lists ---
    # ``sink``: the sink tensor's attribute path on the layer (it is the shape's op_spec weight) --
    # deliberately not one of mk_stage's default attribute names, so the path has to come from
    # op_spec.weights -- and its dtype.
    "sinkbf16_swa_fold_fp8_w2": {
        "why": "per-head sinks held as a bf16 parameter at a non-default attribute path the stage lists in "
               "its weights (the kernel widens the bf16 logit to fp32 on load, no host conversion); "
               "sliding window 64 + fold into an fp8 cache (K | V per position) with the scale divide, "
               "fp8 query and numerator over 4 split-K segments, GQA 8:1, qk 192 / v 128, width 2, "
               "flattened output",
        "from_test_model": False,
        "n_q_heads": 8, "qk_dim": 192, "v_dim": 128, "widths": [2], "contexts": [3, 90, 700],
        "op_params": {"n_kv_heads": 1, "kv_fmt": "fp8_e4m3fnuz", "block_size": 16, "bt_stride": 48,
                      "scale": 192 ** -0.5, "tile": 32, "segments": 4, "window": 64,
                      "q_fmt": "fp8_e4m3fnuz", "p_fmt": "fp8_e4m3fnuz", "sinks": True, "sink_fmt": "bf16",
                      "kv_write": "fold", "kv_scale": "div", "o_gate": ""},
        "kv_layout": "NHB[K|V]", "ports": {"q": "q_rot", "k": "k_rot", "v": "v", "out": "attn"},
        "sink": {"path": "self_attn.swa_sink_bias", "dtype": "bf16", "mean": 3.0},
        "out_flat": True, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [],
    },
    # --- version 6: a kv head's segments dealt to SPLIT tasks, merged by the owner (long contexts) ---
    "mimo_full_fold_fp8_long": {
        "why": "version 6 at the development model's full-attention cut: one kv head per rank with 16 query "
               "heads, its 16 split-K segments dealt to 16 tasks and merged by the last one; fold into an fp8 "
               "cache (K | V per position, page = head stride) with the scale divide, fp8 query and numerator, "
               "qk 192 / v 128, 32-position tiles and pages, 512 threads, contexts to 128 Ki; flattened output",
        "from_test_model": True,
        "n_q_heads": 16, "qk_dim": 192, "v_dim": 128, "widths": [1], "contexts": [1024, 20480, 131072],
        "op_params": {"n_kv_heads": 1, "kv_fmt": "fp8_e4m3fnuz", "block_size": 32, "bt_stride": 4352,
                      "scale": 192 ** -0.5, "tile": 32, "segments": 16, "window": 0,
                      "q_fmt": "fp8_e4m3fnuz", "p_fmt": "fp8_e4m3fnuz", "sinks": False,
                      "kv_write": "fold", "kv_scale": "div", "o_gate": "", "threads": 512},
        "kv_layout": "NHB[K|V]", "ports": {"q": "q_rot", "k": "k_rot", "v": "v", "out": "attn"},
        "out_flat": True, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [],
    },
    "gqa4_bf16_sinks_long_w2": {
        "why": "version 6 on another long-context backend configuration: 8 kv heads x 4 query heads, bf16 cache "
               "read by a bf16 query (16-position tiles, bf16 numerator: the 3-D Triton path of a bf16 model), "
               "16 split-K segments over 16 tasks per kv head (128 tasks), fp32 sinks (segment 0's task carries "
               "them into the merge), head-major K / V halves, width 2, contexts to 32 Ki",
        "from_test_model": False,
        "n_q_heads": 32, "qk_dim": 128, "v_dim": 128, "widths": [2], "contexts": [100, 32768],
        "op_params": {"n_kv_heads": 8, "kv_fmt": "bf16", "block_size": 16, "bt_stride": 2080,
                      "scale": 128 ** -0.5, "tile": 16, "segments": 16, "window": 0,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": True, "sink_fmt": "fp32",
                      "kv_write": "none", "o_gate": ""},
        "kv_layout": "N2HBD",
    },
    # --- version 7: SGLang's token-addressed KV (TOK_K|V: separate K / V pool buffers, one row per token,
    # req_to_token rows by req_pool_indices, block_size 1); ``req_rows``: rows of the bench's req_to_token, the
    # decode rows use the last ones (SGLang's padding rows use row 0 and write the dummy pool row 0) ---
    "sgl_mimo_full_fold_fp8_tok": {
        "why": "SGLang triton decode at the development model's full-attention cut (TP4 rank: 16 query heads on one kv "
               "head, qk 192 / v 128): fp8 K and V in separate token-row pool buffers (page 1), the table SGLang's "
               "req_to_token [4097, 140004] read at req_pool_indices from the top (the entry's byte offset is past "
               "2^31: 64-bit addressing), fold into both buffers with the scale divide (k_scale 1.0 on the "
               "attention module's k_scale / v_scale), q and P in fp8, 16 splits of 32-position tiles merged by "
               "log-sum-exp (the native merges like SGLang's stage 2), 512 threads, contexts to 128 Ki; "
               "flattened output",
        "from_test_model": True,
        "n_q_heads": 16, "qk_dim": 192, "v_dim": 128, "widths": [1], "contexts": [1024, 20480, 131072],
        "op_params": {"n_kv_heads": 1, "kv_fmt": "fp8_e4m3fnuz", "block_size": 1, "bt_stride": 140004,
                      "bt_rows": "req_pool", "scale": 192 ** -0.5, "tile": 32, "segments": 16,
                      "split_merge": "lse", "window": 0, "q_fmt": "fp8_e4m3fnuz", "p_fmt": "fp8_e4m3fnuz",
                      "sinks": False, "sink_fmt": "", "sink_at": "", "kv_write": "fold", "kv_scale": "div",
                      "o_gate": "", "threads": 512},
        "kv_layout": "TOK_K|V", "req_rows": 4097,
        "ports": {"q": "q_rot", "k": "k_rot", "v": "v", "out": "attn"},
        "out_flat": True, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [],
    },
    "sgl_tok_gqa4_bf16_pad_w3": {
        "why": "SGLang's token-addressed KV on another configuration: 2 kv heads x 4 query heads (head strides inside "
               "a token row: K head 128, V head 64 -- V's own strides, unequal to K's), bf16 K / V buffers read "
               "by a bf16 query, bf16 numerator, 4 splits of 16-position tiles merged by log-sum-exp, fold "
               "without a scale, width 3 of which row 1 is SGLang CUDA-graph padding (req_pool_indices 0, "
               "seq_len 1, writes the dummy row 0 and attends it), 3-D output",
        "from_test_model": False,
        "n_q_heads": 8, "qk_dim": 128, "v_dim": 64, "widths": [3], "contexts": [2, 77, 1500],
        "op_params": {"n_kv_heads": 2, "kv_fmt": "bf16", "block_size": 1, "bt_stride": 2050,
                      "bt_rows": "req_pool", "scale": 128 ** -0.5, "tile": 16, "segments": 4,
                      "split_merge": "lse", "window": 0, "q_fmt": "", "p_fmt": "bf16", "sinks": False,
                      "kv_write": "fold", "kv_scale": "", "o_gate": ""},
        "kv_layout": "TOK_K|V", "req_rows": 13, "ports": {"q": "q", "k": "k", "v": "v", "out": "out"},
        "out_flat": False, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [1],
    },
    # --- version 5: a window without sinks over split-K segments, past segment 0 ---
    "swa_nosink_split_t128_w2": {
        "why": "sliding window 256 WITHOUT sinks over 4 split-K segments at a context (3000) where the window "
               "starts past segment 0, so segment 0 holds no tile of the window (version 4 combined it as "
               "exp(-inf - -inf) and returned NaN; the backend's segment simply drops out); 128-position tiles "
               "(two positions per lane), GQA 6:1 (12 query / 2 kv heads: a task holds 6 heads, not a power of "
               "two), an fp8 cache read by an unrounded (bf16) query, bf16 numerator, 64-wide heads, 32-position "
               "pages, width 2",
        "from_test_model": False,
        "n_q_heads": 12, "qk_dim": 64, "v_dim": 64, "widths": [2], "contexts": [3, 200, 3000],
        "op_params": {"n_kv_heads": 2, "kv_fmt": "fp8_e4m3fnuz", "block_size": 32, "bt_stride": 112,
                      "scale": 64 ** -0.5, "tile": 128, "segments": 4, "window": 256,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": False, "kv_write": "none", "o_gate": ""},
        "kv_layout": "N2HBD",
    },
    # --- version 8: kv_select "block_list" -- a block-sparse attention over the blocks an indexer selected ---
    # ``sel``: the selection port -- "form" "row" ([w, NB], one list for every kv head) or "head" ([w, kv_heads, NB]),
    # its name and NB (the indexer's top-k).
    "minimax_m3_sparse_fold_bf16_long": {
        "why": "kv_select block_list at a MiniMax-M3 sparse layer's attention cut at TP4 as vLLM's Path A runs it "
               "(minimax_m3_sparse_attn_decode: 16 query heads on 1 kv head, head dim 128, scale 128^-0.5, bf16 cache "
               "[blocks, kv_heads, 128, 2 * 128] = K then V per position, block 128 = the sparse block): 16 selected "
               "128-position blocks (the forced local block included, canonical order) as 16 split-K segments of one "
               "block each over 16 tasks, the last block partial, bf16 numerator, each segment's partial normalised "
               "and stored in bf16, merged by log-sum-exp; fold (the fused qk-norm / rope / KV insert precedes the "
               "attention, so a stage cut at the attention takes the post-rope k / v and writes them); one list per "
               "row [w, 16]; contexts to 128 Ki (33000: a partial last block, the others end on a block boundary)",
        "from_test_model": False,
        "n_q_heads": 16, "qk_dim": 128, "v_dim": 128, "widths": [1], "contexts": [1024, 20480, 33000, 131072],
        "op_params": {"n_kv_heads": 1, "kv_fmt": "bf16", "block_size": 128, "bt_stride": 1056,
                      "scale": 128 ** -0.5, "tile": 128, "segments": 16, "window": 0,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": False, "kv_write": "fold", "kv_scale": "",
                      "o_gate": "", "kv_select": "block_list", "select_block": 128, "partial_fmt": "bf16"},
        "kv_layout": "NHB[K|V]", "ports": {"q": "q", "k": "k", "v": "v", "out": "attn_out"},
        "sel": {"form": "row", "name": "topk_indices", "n": 16},
        "out_flat": False, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [],
    },
    "blocklist_gqa8_fp8_perhead_pad_w2": {
        "why": "kv_select block_list on another configuration: a list per kv head [w, 2, 8] (2 kv heads x 8 query "
               "heads, each kv head attends its own blocks), 64-position selected blocks over 32-position pages (two "
               "pages per selected block), an fp8 cache read by a bf16 query (bf16 numerator), 4 split-K segments of 2 "
               "selected blocks each (a segment's running max spans two tiles) with bf16 partials, fold into the fp8 "
               "cache without a scale (each kv head's current token in its own local block), width 2 of which row 1 "
               "is CUDA-graph padding (slot -1, seq_len 0, an empty selection: no write, zero output), head-major K / "
               "V halves, a context of one position (one entry, seven -1) and one of 5 blocks (three -1) included; "
               "flattened output",
        "from_test_model": False,
        "n_q_heads": 16, "qk_dim": 128, "v_dim": 128, "widths": [2], "contexts": [1, 300, 5000],
        "op_params": {"n_kv_heads": 2, "kv_fmt": "fp8_e4m3fnuz", "block_size": 32, "bt_stride": 160,
                      "scale": 128 ** -0.5, "tile": 64, "segments": 4, "window": 0,
                      "q_fmt": "", "p_fmt": "bf16", "sinks": False, "kv_write": "fold", "kv_scale": "",
                      "o_gate": "", "kv_select": "block_list", "select_block": 64, "partial_fmt": "bf16"},
        "kv_layout": "N2HBD", "ports": {"q": "q_rot", "k": "k_rot", "v": "v", "out": "attn"},
        "sel": {"form": "head", "name": "block_ids", "n": 8},
        "out_flat": True, "k_scale": 1.0, "v_scale": 1.0, "pad_rows": [1],
    },
}

# The physical cache layouts the bench builds, as (logical shape of one page, K index, V index):
# one page holds every kv head's BLOCK positions; ``K[g, b, :]`` / ``V[g, b, :]`` of a page are the
# head dims of kv head g at slot b. Different shapes use different ones, so the kernel's addressing
# is exercised through its strides rather than through one backend's layout.
#   NHB[K|V]  [Hkv, B, qk + v], K and V concatenated per position
#   N2BHD     [2, B, Hkv, D],   K half then V half, position-major
#   N2HBD     [2, Hkv, B, D],   K half then V half, head-major
#   LHBNC_X   the whole allocation is [2, pages, Hkv * D * B]: all K pages, then all V pages (V sits
#             a page count away from K); a K page is [Hkv, D / x, B, x] (x = 16 bytes of elements),
#             a V page [Hkv, D, B] -- vLLM's paged-attention layout (ROCM_ATTN under LHBNC)
#   TOK_K|V   SGLang's MHATokenToKVPool (version 7): two allocations, K [pages, B, Hkv, qk] and V
#             [pages, B, Hkv, v] (B = 1: one row per token, [rows, Hkv, dim]); addressed through
#             req_to_token[req_pool_indices[r]] (op_params bt_rows "req_pool")
LAYOUTS = ("NHB[K|V]", "N2BHD", "N2HBD", "LHBNC_X", "TOK_K|V")
TOK = "TOK_K|V"


def _tok(name):
    """The shape uses SGLang's token-addressed, separate K / V layout."""
    return SHAPES[name]["kv_layout"] == TOK


def _page_shape(layout, hkv, b, qk, v):
    if layout == TOK:
        # the K buffer's page (the V buffer's is (b, hkv, v)); see _tok_pages
        return (b, hkv, qk)
    if layout == "NHB[K|V]":
        return (hkv, b, qk + v)
    if qk != v:
        raise ValueError(f"{layout} holds K and V in equal halves; qk {qk} != v {v}")
    if layout == "LHBNC_X":
        return (hkv * qk * b,)
    return (2, b, hkv, qk) if layout == "N2BHD" else (2, hkv, b, qk)


def _x(name):
    """x of the x-packed layout: 16 bytes of cache elements."""
    return 16 if SHAPES[name]["op_params"]["kv_fmt"].startswith("fp8") else 8


def _fold(name):
    return SHAPES[name]["op_params"].get("kv_write") == "fold"


def _gated(name):
    return bool(SHAPES[name]["op_params"].get("o_gate"))


def _bl(name):
    """Version 8: the shape attends the blocks its selection port lists (kv_select "block_list")."""
    return SHAPES[name]["op_params"].get("kv_select") == "block_list"


def _n_pages(name, ctx, width):
    """Pages of the bench cache. A fold shape sizes it for its longest context (so the V half of
    LHBNC_X sits at the same offset for every context: kv_strides are per shape, not per step).
    TOK_K|V: one more, SGLang's dummy row 0 (padding rows write it)."""
    B = int(SHAPES[name]["op_params"]["block_size"])
    if _tok(name):
        return int(width) * (-(-max(contexts(name)) // B)) + 2
    if _fold(name):
        return int(width) * (-(-max(contexts(name)) // B)) + 1
    return int(width) * (-(-int(ctx) // B)) + 1


def kv_strides(name):
    """``op_params["kv_strides"]`` of a shape: its layout's element strides."""
    s, p = SHAPES[name], SHAPES[name]["op_params"]
    lay, hkv, b, qk, v = s["kv_layout"], int(p["n_kv_heads"]), int(p["block_size"]), s["qk_dim"], s["v_dim"]
    page = 1
    for x in _page_shape(lay, hkv, b, qk, v):
        page *= x
    if lay == TOK:
        # SGLang's table (sgl_triton_decode): page = row stride, head = dim, pos 0 at page size 1 (never used)
        return {"page": page, "head": qk, "pos": hkv * qk if b > 1 else 0, "v_offset": 0,
                "v_page": b * hkv * v, "v_head": v, "v_pos": hkv * v if b > 1 else 0}
    if lay == "NHB[K|V]":
        return {"page": page, "head": b * (qk + v), "pos": qk + v, "v_offset": qk}
    if lay == "N2BHD":
        return {"page": page, "head": qk, "pos": hkv * qk, "v_offset": b * hkv * qk}
    if lay == "LHBNC_X":
        x = _x(name)
        n_pages = _n_pages(name, max(s["contexts"]), max(s["widths"]))
        return {"page": page, "head": qk * b, "pos": x, "v_offset": n_pages * page,
                "x": x, "x_stride": b * x, "v_pos": 1, "v_dim": b}
    return {"page": page, "head": b * qk, "pos": qk, "v_offset": hkv * b * qk}


STAGE_ID = "decode_attn"


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    p = dict(s["op_params"])
    return s, p


def _ports(name):
    s = SHAPES[name]
    return dict({"q": "q", "out": "out"}, **(s.get("ports") or {}))


def tol(name):
    """The output's ``numerics`` entry, derived the way a Contract derives a stage tolerance."""
    L = _lib()
    s, p = _cfg(name)
    k = max(s["contexts"])
    parts = []
    if p["p_fmt"]:
        # Both sides round the numerator to the same grid, so this is not one ulp of error -- but
        # the exp feeding the round is fp32 in the kernel and fp64 in the reference, so it can land
        # on the other side of a rounding boundary, and then a whole ulp of that position's
        # contribution shows up. At short context one position carries almost all the weight, so
        # the full ulp is reachable; at long context it averages away.
        parts.append(L.rounding(p["p_fmt"], "softmax numerator on its p_fmt grid (an exp evaluated "
                                            "in fp32 instead of fp64 can cross a rounding boundary)"))
    # q_fmt is NOT a term: the query rounding is applied to the same stored bf16 on both sides, so
    # it is bit-identical and cancels. Only a rounding whose input differs between the two can
    # contribute, which is why the numerator counts and the query does not. Under fold the current
    # token's cache rounding is not a term either: the reference quantises the same bf16 k / v with
    # the same fp32 divide the backend's cache write does, so both sides attend the same bits.
    if _bl(name):
        # version 8: the stage attends at most NB selected blocks, not the context
        k = min(k, int(s["sel"]["n"]) * int(p["select_block"]))
    parts.append(L.dot(k, "fp32", what="softmax accumulate"))
    if p.get("partial_fmt"):
        # Both sides round each segment's normalised partial to the same grid; the input is fp32 on one side
        # and fp64 on the other, so it can cross a rounding boundary (like the numerator).
        parts.append(L.rounding(p["partial_fmt"], "each segment's normalised partial output stored in "
                                                  f"{p['partial_fmt']} before the log-sum-exp merge (fp32 vs fp64 "
                                                  "input can cross a rounding boundary)"))
    if p.get("o_gate"):
        # The gate's roundings whose inputs differ between the two sides: the attention output is
        # materialised in bf16 (fp32 vs fp64 attention can land on either side of a bf16 boundary);
        # sigmoid(gate) in fp32 vs fp64 (and, eager, its bf16 rounding of those); the norm's sum of
        # squares and rsqrt. The gate itself is the same stored bf16 on both sides.
        parts.append(L.rounding("bf16", "attention output materialised in bf16 before the gate"))
        parts.append(L.Bound(2 * L.unit_roundoff("fp32"), ["sigmoid(gate) and the gate product in fp32"]))
        if p.get("o_gate_fmt"):
            parts.append(L.rounding(p["o_gate_fmt"], "sigmoid(gate) rounded before the product (eager)"))
        if p.get("o_norm"):
            parts.append(L.dot(s["v_dim"], "fp32", what="o_norm sum of squares"))
            parts.append(L.Bound(2 * L.unit_roundoff("fp32"), ["o_norm rsqrt + scale multiply in fp32"]))
    parts.append(L.rounding("bf16", "stage output"))
    return L.compose(*parts).as_tol()


def kv_tol(name):
    """The written cache's ``numerics`` entry (fold): **exact**. The expected cache holds the current
    token the way the backend's cache write stores it -- the bf16 input, divided by the fp32 KV
    scale in fp32 (``KV_SCALE = "div"``), rounded to nearest even into the cache format -- so the
    rounding's input is the same on both sides and no rounding term is left (PG section 5); every
    other element must come back untouched."""
    _, p = _cfg(name)
    how = "bf16 k / v" + (" divided by the fp32 KV scale in fp32" if p.get("kv_scale") else "")
    return _lib().exact(f"the cache write stores KV_FMT({how}) with round-to-nearest-even, the "
                        f"reference computes the same element; the rest of the cache is untouched")


def _io(name, w):
    s, p = _cfg(name)
    pn = _ports(name)
    heads = lambda n, h, dd: {"name": n, "shape": f"[{w}, {h}, {dd}]", "dtype": "bf16",  # noqa: E731
                              "layout": "heads", "rank": "own"}
    ins = [heads(pn["q"], s["n_q_heads"], s["qk_dim"])]
    if _fold(name):
        hk = int(p["n_kv_heads"])
        ins += [heads(pn["k"], hk, s["qk_dim"]), heads(pn["v"], hk, s["v_dim"])]
    if _gated(name):
        gf = s["gate"]
        if gf["form"] == "sep_flat":
            ins.append({"name": gf["name"], "shape": f"[{w}, {s['n_q_heads'] * s['v_dim']}]", "dtype": "bf16",
                        "layout": "row (heads * v_dim)", "rank": "own"})
        elif gf["form"] == "sep":
            ins.append(heads(gf["name"], s["n_q_heads"], s["v_dim"]))
        else:
            ins.append(heads(gf["name"], s["n_q_heads"], s["qk_dim"] + s["v_dim"]))
    if _bl(name):
        sl = s["sel"]
        shape = f"[{w}, {sl['n']}]" if sl["form"] == "row" else f"[{w}, {int(p['n_kv_heads'])}, {sl['n']}]"
        ins.append({"name": sl["name"], "shape": shape, "dtype": "int32",
                    "layout": "logical block ids, ascending, -1 padding", "rank": "own"})
    if s.get("out_flat"):
        out = {"name": pn["out"], "shape": f"[{w}, {s['n_q_heads'] * s['v_dim']}]", "dtype": "bf16",
               "layout": "row (heads * v_dim)", "rank": "own"}
    else:
        out = heads(pn["out"], s["n_q_heads"], s["v_dim"])
    return ins, [out]


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, p = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _io(name, w)
    out = {
        "stage": STAGE_ID, "layer_kind": f"template_{name}",
        "native_op": f"synthetic paged decode attention ({s['why']})",
        "inputs": ins, "outputs": outs,
        "weights": _weights(name), "widths": [w], "dtype": "bf16", "regime": "decode",
    }
    if s.get("perf"):
        # how the stage runs (version 6), not a backend fact: op_spec["perf"]
        out["perf"] = dict(s["perf"])
    return out


def _weights(name):
    """The stage's weight list: the sink tensor's path when the shape keeps its sinks at a listed path."""
    sk = SHAPES[name].get("sink")
    return [sk["path"]] if sk else []


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics."""
    o = op_spec(name, width=width)
    st = {"id": STAGE_ID, "tp": 1, "native_op": o["native_op"], "inputs": o["inputs"],
          "outputs": [dict(o["outputs"][0], tol=tol(name)["tol"])], "weights": list(o["weights"]), "kv": True,
          "consumes": [x["name"] for x in o["inputs"]], "produces": [o["outputs"][0]["name"]],
          "numerics": tol(name)}
    if _fold(name):
        st["kv_write"] = {"name": "kv_cache", "numerics": kv_tol(name)}
    return st


def op_params(name):
    return dict(SHAPES[name]["op_params"], kv_strides=kv_strides(name))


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


def _fp8(p):
    torch = _torch()
    return {"fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3": torch.float8_e4m3fn}[p]


def _dt(name):
    torch = _torch()
    _, p = _cfg(name)
    return torch.bfloat16 if p["kv_fmt"] == "bf16" else _fp8(p["kv_fmt"])


_SINK_DT = {"bf16": lambda: _torch().bfloat16, "fp32": lambda: _torch().float32}


def sinks_of(name, layer, *, variant=None):
    """The per-head sink logits the backend's kernel computes with, fp32: the layer's sink tensor
    (at the shape's listed path, else ``self_attn.sinks``) widened exactly, as ``tl.load(...).to(fp32)``
    does; None without sinks. ``variant``: the L1 counter-proofs ``sinks_dropped`` (no sinks) and
    ``sink_fmt_flip`` (a bf16 sink tensor's bytes read as fp32 logits, zero-padded past its end: what a
    kernel reading the wrong element format sees)."""
    torch = _torch()
    s, p = _cfg(name)
    if not p["sinks"] or variant == "sinks_dropped":
        return None
    sk = s.get("sink")
    t = getattr(layer.self_attn, sk["path"].rpartition(".")[2]) if sk else layer.self_attn.sinks
    if variant == "sink_fmt_flip":
        if t.dtype != torch.bfloat16:
            raise ValueError("sink_fmt_flip reads a bf16 sink tensor as fp32")
        raw = torch.zeros(2 * t.numel(), dtype=torch.bfloat16, device=t.device)
        raw[:t.numel()] = t.detach()
        return raw.view(torch.float32)
    return t.detach().to(torch.float32)


def Layer(name, device):
    """Stands in for the framework layer: the stage may read tensors off it and nothing else.

    A real ``torch.nn.Module`` tree, so the candidate leg's fence (a forward pre-hook on every
    submodule) catches a candidate that tries to run it. ``decode_attention`` has no weights; a
    backend with attention sinks keeps one logit per query head, on the attention module where the
    frameworks put it (fp32 ``sinks``, or -- a shape with ``sink`` -- the model's bf16 parameter at the
    shape's own attribute name, listed in its op_spec weights), and a fold shape's inner attention module keeps the fp32 KV scales (where
    vLLM's ``Attention`` holds ``_k_scale`` / ``_v_scale``).
    """
    torch = _torch()
    s, p = _cfg(name)

    class _Attn(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic attention module has no implementation")

    class _Layer(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    layer, attn = _Layer(), _Attn()
    sinks = None
    if p["sinks"]:
        g = torch.Generator(device="cpu").manual_seed(17)
        sinks = torch.randn(s["n_q_heads"], generator=g, dtype=torch.float32) * 2.0
    sk = s.get("sink")
    if sk:
        # the model's sink parameter in its own dtype (vLLM's make_attention_sink builds it in the
        # default dtype) at the shape's path, not under the default attribute names
        mod_path, _, attr = sk["path"].rpartition(".")
        if mod_path != "self_attn":
            raise ValueError(f"the bench keeps a listed sink on self_attn, not {sk['path']!r}")
        # ``mean``: sinks large enough to carry weight at every context of the shape, so that dropping
        # them or misreading their format shows (the L1 counter-proofs) at long context too
        sinks = sinks + float(sk.get("mean", 0.0))
        setattr(attn, attr, torch.nn.Parameter(sinks.to(_SINK_DT[sk["dtype"]]()), requires_grad=False))
        attn.register_buffer("sinks", None)
    else:
        attn.register_buffer("sinks", sinks)
    if _fold(name):
        inner = _Attn()
        # vLLM's Attention holds _k_scale / _v_scale; SGLang's RadixAttention k_scale / v_scale (0-d fp32)
        pre = "" if _tok(name) else "_"
        inner.register_buffer(f"{pre}k_scale", torch.tensor(float(s["k_scale"]), dtype=torch.float32))
        inner.register_buffer(f"{pre}v_scale", torch.tensor(float(s["v_scale"]), dtype=torch.float32))
        attn.attn = inner
    layer.self_attn = attn
    return layer.to(device).eval()


class KV:
    """A paged KV cache and the handful of metadata fields the stage reads off a backend's."""

    class _MD:
        def __init__(self, bt, seq, slot_mapping=None):
            self.block_table, self.seq_lens = bt, seq
            if slot_mapping is not None:
                self.slot_mapping = slot_mapping

    def __init__(self, cache, bt, seq, lens, slots=None, slot_host=None):
        self.cache, self.md, self.seq_lens = cache, KV._MD(bt, seq, slots), seq
        # Host mirror of the lengths, so nothing on the reference path has to read device memory
        # back: a `seq_lens.tolist()` inside a CUDA graph capture is a sync and aborts the capture.
        # A backend knows these on the host at capture time too.
        self.lens = [int(x) for x in lens]
        self.slots = slots
        if slots is not None:
            # fold: the step's slots (host mirror too) and the cache as it was before the step
            self.slot_host = [int(x) for x in slot_host]
            self.pristine = cache.clone()


class SGLKV:
    """SGLang's decode KV handle as ``cases_sglang.DecodeKV`` exposes it (version 7): the layer's K / V pool
    buffers in the KV dtype (``k_cache`` / ``v_cache``, views of the byte buffers ``kv_buffers``), the full
    ``req_to_token`` table (int32), ``req_pool_indices`` (int64, and an int32 copy), ``seq_lens`` (int64,
    including the current token, and an int32 copy), ``slots`` (int64, the row the current token is written
    to) and ``positions``; no packed ``cache`` and no metadata the stage may read (``md`` None). Bench-only:
    the host mirrors ``lens`` / ``slot_host`` / ``rows_host`` and the ``pristine`` buffers."""

    def __init__(self, name, kbuf, vbuf, table, rows, lens, slots):
        torch = _torch()
        dev = kbuf.device
        self.kv_buffers = (kbuf, vbuf)
        self.k_cache, self.v_cache = _typed(name, kbuf), _typed(name, vbuf)
        self.cache, self.md = None, None
        self.req_to_token = table
        self.req_pool_indices = torch.tensor(rows, dtype=torch.int64, device=dev)
        self.req_pool_indices_i32 = self.req_pool_indices.to(torch.int32)
        self.seq_lens = torch.tensor(lens, dtype=torch.int64, device=dev)
        self.seq_lens_i32 = self.seq_lens.to(torch.int32)
        self.slots = torch.tensor(slots, dtype=torch.int64, device=dev)
        self.positions = (self.seq_lens - 1).clamp(min=0)
        self.lens, self.slot_host, self.rows_host = [int(x) for x in lens], [int(x) for x in slots], list(rows)
        self.pristine = (kbuf.clone(), vbuf.clone())


BT_POISON = 0x3FFFFFFF


def _pages_needed(ctx, block_size, width):
    return width * (-(-int(ctx) // int(block_size)))


# One bench req_to_token per (shape, device), shared by the shape's contexts (each context's rows are its own):
# SGLang's is [4097, 140004] int32 (2.2 GiB), allocated uninitialised -- only the rows a step reads are written.
_TABLES: dict = {}


def _tok_table(name, device):
    torch = _torch()
    s, p = _cfg(name)
    key = (name, str(device))
    if key not in _TABLES:
        _TABLES[key] = torch.empty((int(s["req_rows"]), int(p["bt_stride"])), dtype=torch.int32, device=device)
    return _TABLES[key]


def _make_tok_kv(name, ctx, width, device, seed=0):
    """SGLang's token-addressed KV: K / V pool buffers of random rows (row 0 the dummy row), the token ids
    of each decode row in ``req_to_token[req_pool_indices[r]]`` -- the table rows taken from the top (past
    2^31 bytes for the development model's table), each context its own, and every row's tokens in
    **descending** pool rows (neither the identity nor in order); entries past a row's length are poisoned.
    A fold shape's padding row is SGLang's: ``req_pool_indices`` 0, ``seq_len`` 1, slot 0 (the dummy row,
    which it writes and attends); the pristine buffers are random at every slot."""
    torch = _torch()
    s, p = _cfg(name)
    B, Hkv = int(p["block_size"]), int(p["n_kv_heads"])
    if B != 1:
        raise ValueError(f"{name}: the TOK_K|V bench is token-addressed (block_size 1)")
    n_rows = _n_pages(name, ctx, width)
    stride = max(s["contexts"])                     # pool rows per decode row
    g = torch.Generator(device="cpu").manual_seed(1009 + seed)
    kv_ = torch.randn((n_rows, B, Hkv, s["qk_dim"]), generator=g, dtype=torch.float32)
    vv_ = torch.randn((n_rows, B, Hkv, s["v_dim"]), generator=g, dtype=torch.float32)
    if p["kv_fmt"] == "bf16":
        kbuf, vbuf = kv_.to(torch.bfloat16).to(device), vv_.to(torch.bfloat16).to(device)
    else:
        kbuf = kv_.to(_fp8(p["kv_fmt"])).view(torch.uint8).to(device)
        vbuf = vv_.to(_fp8(p["kv_fmt"])).view(torch.uint8).to(device)
    table = _tok_table(name, device)
    R, W = int(table.shape[0]), int(table.shape[1])
    ci = contexts(name).index(int(ctx)) if int(ctx) in contexts(name) else len(contexts(name))
    pad = set(s.get("pad_rows") or [])
    rows, lens, slots = [], [], []
    for r in range(width):
        if r in pad:
            rows.append(0)
            lens.append(1)
            slots.append(0)
            table[0, :1] = 0
            table[0, 1:] = BT_POISON
            continue
        rr = R - 1 - (ci * width + r)
        if rr <= 0:
            raise ValueError(f"{name}: req_rows {R} too few for context #{ci} x width {width}")
        base = 1 + (width - 1 - r) * stride         # decode rows take their pool rows back to front
        ids = torch.arange(base + int(ctx) - 1, base - 1, -1, dtype=torch.int32)
        table[rr, :int(ctx)] = ids.to(table.device)
        table[rr, int(ctx):] = BT_POISON
        rows.append(rr)
        lens.append(int(ctx))
        slots.append(int(ids[-1]) if _fold(name) else -1)
    return SGLKV(name, kbuf, vbuf, table, rows, lens, slots)


def table_rows(name, kv):
    """``[w, bt_stride]`` int32: the block-table row each decode row reads (``block_table[r]``, or for
    TOK_K|V ``req_to_token[req_pool_indices[r]]``)."""
    if _tok(name):
        return kv.req_to_token[kv.rows_host]
    return kv.md.block_table


def make_kv(name, ctx, width, device, seed=0):
    """A cache of random context plus the block table that maps each row's positions into it.

    The table is deliberately **not** the identity and not in order (pages are handed out back to
    front): a kernel that ignores it, or that assumes a row's pages are consecutive, fails here and
    passes on a compact capture. A fold shape also gets the slot of each row's current token
    (position ``ctx - 1``; -1 and seq_len 0 for a padding row); the pristine cache is random there
    too, so it never holds the current token by accident.
    """
    if _tok(name):
        return _make_tok_kv(name, ctx, width, device, seed)
    torch = _torch()
    s, p = _cfg(name)
    B, Hkv = int(p["block_size"]), int(p["n_kv_heads"])
    per_row = -(-int(ctx) // B)
    fold = _fold(name)
    n_pages = _n_pages(name, ctx, width)               # one spare, never referenced
    stride = (-(-max(s["contexts"]) // B)) if fold else per_row
    g = torch.Generator(device="cpu").manual_seed(1009 + seed)
    page = _page_shape(s["kv_layout"], Hkv, B, s["qk_dim"], s["v_dim"])
    shape = (2, n_pages) + page if s["kv_layout"] == "LHBNC_X" else (n_pages,) + page
    vals = torch.randn(shape, generator=g, dtype=torch.float32)
    if p["kv_fmt"] == "bf16":
        cache = vals.to(torch.bfloat16).to(device)
    else:
        cache = vals.to(_fp8(p["kv_fmt"])).view(torch.uint8).to(device)
    # Entries past a row's own blocks are poisoned with a page index far outside any allocation (as
    # a compact block table simply ends there, and a backend's padding entries are not pages): a
    # kernel that addresses a masked position past seq_len - 1 through the table faults here
    # instead of reading page 0.
    bt = torch.full((width, int(p["bt_stride"])), BT_POISON, dtype=torch.int32)
    for r in range(width):
        base = (width - 1 - r) * stride               # rows take their pages back to front
        bt[r, :per_row] = torch.arange(base, base + per_row, dtype=torch.int32)
    if not fold:
        seq = torch.full((width,), int(ctx), dtype=torch.int32)
        return KV(cache, bt.to(device), seq.to(device), [int(ctx)] * width)
    pad = set(s.get("pad_rows") or [])
    lens = [0 if r in pad else int(ctx) for r in range(width)]
    last = int(ctx) - 1
    slots = [-1 if r in pad else int(bt[r, last // B]) * B + last % B for r in range(width)]
    seq = torch.tensor(lens, dtype=torch.int32)
    return KV(cache, bt.to(device), seq.to(device), lens,
              slots=torch.tensor(slots, dtype=torch.int64, device=device), slot_host=slots)


def make_inputs(name, ctx, width, device, seed=0):
    """The stage's port inputs: the query (and, for a fold shape, the current token's key and
    value), redrawn per seed."""
    torch = _torch()
    s, p = _cfg(name)
    pn = _ports(name)
    g = torch.Generator(device="cpu").manual_seed(7717 + seed)
    q = torch.randn((width, s["n_q_heads"], s["qk_dim"]), generator=g, dtype=torch.float32)
    out = {pn["q"]: q.to(torch.bfloat16).to(device)}
    if _fold(name):
        hk = int(p["n_kv_heads"])
        k = torch.randn((width, hk, s["qk_dim"]), generator=g, dtype=torch.float32)
        v = torch.randn((width, hk, s["v_dim"]), generator=g, dtype=torch.float32)
        out[pn["k"]] = k.to(torch.bfloat16).to(device)
        out[pn["v"]] = v.to(torch.bfloat16).to(device)
    if _gated(name):
        # gate logits spread over [-6, 6]: sigmoid well inside (0, 1) and close to both ends
        gf, H, Dv = s["gate"], s["n_q_heads"], s["v_dim"]
        gt = torch.randn((width, H, Dv), generator=g, dtype=torch.float32) * 2.0
        if gf["form"] == "q_gate":
            qh = torch.randn((width, H, s["qk_dim"]), generator=g, dtype=torch.float32)
            gt = torch.cat([qh, gt], dim=-1)
        elif gf["form"] == "sep_flat":
            gt = gt.reshape(width, H * Dv)
        out[gf["name"]] = gt.to(torch.bfloat16).to(device)
    if _bl(name):
        out[s["sel"]["name"]] = make_selection(name, ctx, width, seed).to(device)
    return out


def make_selection(name, ctx, width, seed=0):
    """Version 8: the selection port of a block_list shape, int32 on the CPU: per row (and kv head, a "head" form)
    the row's local block ``cdiv(L, B) - 1`` (the indexer forces it), then distinct random earlier blocks, NB in all
    (every block when the row has at most NB), ascending, -1 padding -- the canonical order of an index-set hand-off.
    A padding row (seq_len 0) has no blocks: all -1."""
    torch = _torch()
    s, p = _cfg(name)
    sl, B = s["sel"], int(p["select_block"])
    nsel, lists = int(sl["n"]), (int(p["n_kv_heads"]) if sl["form"] == "head" else 1)
    g = torch.Generator(device="cpu").manual_seed(4441 + 101 * int(seed) + int(ctx))
    pad = set(s.get("pad_rows") or [])
    out = torch.full((width, lists, nsel), -1, dtype=torch.int32)
    for r in range(width):
        nb = 0 if r in pad else -(-int(ctx) // B)
        for h in range(lists):
            if nb <= nsel:
                ids = list(range(nb))
            else:
                ids = sorted(torch.randperm(nb - 1, generator=g)[:nsel - 1].tolist()) + [nb - 1]
            out[r, h, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return out.reshape(width, nsel) if sl["form"] == "row" else out


def _sel_lists(name, inputs):
    """The selection as ``[w, kv_heads, NB]`` (a "row" form repeated over the kv heads), on its device."""
    s, p = _cfg(name)
    t = inputs[s["sel"]["name"]]
    if s["sel"]["form"] == "row":
        return t.reshape(t.shape[0], 1, -1).expand(-1, int(p["n_kv_heads"]), -1)
    return t


def gate_of(name, inputs):
    """The gate values ``[w, H, Dv]`` (bf16, as stored) of a gated shape's inputs, by logical indexing."""
    s, _ = _cfg(name)
    gf, H, Dv = s["gate"], s["n_q_heads"], s["v_dim"]
    t = inputs[gf["name"]]
    if gf["form"] == "q_gate":
        return t[..., s["qk_dim"]:]
    return t.reshape(t.shape[0], H, Dv)


def apply_gate(name, attn, inputs, *, variant=None):
    """The model's output gate on the attention output ``attn`` ``[w, H, Dv]`` in ``attn``'s dtype
    (float64: the reference; float32: the native): the attention output as the model reads it (bf16),
    the optional weightless per-head RMS norm, times ``sigmoid(gate)`` (rounded to ``o_gate_fmt`` first).
    The caller rounds the result to the output's bf16. ``variant``: the L1 counter-proofs (see VARIANTS)."""
    torch = _torch()
    s, p = _cfg(name)
    if variant == "o_gate_off":
        return attn
    a = attn if variant == "attn_unrounded" else attn.to(torch.bfloat16).to(attn.dtype)
    norm = bool(p.get("o_norm")) != (variant == "o_norm_flip")
    if norm:
        eps = 0.0 if variant == "o_norm_eps_zero" else float(p.get("o_norm_eps") or 0.0)
        if variant == "o_norm_flip" and not p.get("o_norm"):
            eps = 1e-5
        a = a / torch.sqrt((a * a).mean(-1, keepdim=True) + eps)
    gt = gate_of(name, inputs).to(attn.device).to(attn.dtype)
    sg = torch.sigmoid(gt)
    fmt = p.get("o_gate_fmt") or ""
    if variant == "o_gate_fmt_flip":
        fmt = "" if fmt else "bf16"
    if fmt:
        sg = _round_to(sg, fmt)
    return a * sg


def _typed(name, c):
    """The cache in its element type (an fp8 cache is held as uint8); a (K, V) pair of buffers (TOK_K|V)
    element-wise."""
    _, p = _cfg(name)
    if isinstance(c, tuple):
        return tuple(_typed(name, x) for x in c)
    return c if p["kv_fmt"] == "bf16" else c.view(_fp8(p["kv_fmt"]))


def _phys(name, kv):
    """The physical cache a stage writes: ``kv.cache``, or (TOK_K|V) the (K, V) byte buffers."""
    return kv.kv_buffers if _tok(name) else kv.cache


def _kv_views(name, c):
    """``(K, V)`` logical accessors of the physical cache ``c`` for LHBNC_X: K
    ``[pages, Hkv, D / x, B, x]`` and V ``[pages, Hkv, D, B]`` (views, so writes land in ``c``)."""
    s, p = _cfg(name)
    B, Hkv, D, x = int(p["block_size"]), int(p["n_kv_heads"]), s["qk_dim"], _x(name)
    P = c.shape[1]
    return c[0].view(P, Hkv, D // x, B, x), c[1].view(P, Hkv, D, B)


def _get(name, c, pages, slot):
    """``(K, V)`` ``[L, Hkv, dim]`` at (pages[i], slot[i]) of the physical cache ``c`` (logical
    indexing, so the bench does not share the kernel's stride arithmetic)."""
    s, p = _cfg(name)
    B, Hkv, qk = int(p["block_size"]), int(p["n_kv_heads"]), s["qk_dim"]
    lay = s["kv_layout"]
    if lay == TOK:
        return c[0][pages, slot], c[1][pages, slot]       # [L, Hkv, dim] each, from the two buffers
    if lay == "LHBNC_X":
        K5, V4 = _kv_views(name, c)
        k = K5[pages, :, :, slot, :]                   # [L, Hkv, D / x, x]
        return k.reshape(k.shape[0], Hkv, qk), V4[pages, :, :, slot]
    c = c.view((-1,) + _page_shape(lay, Hkv, B, qk, s["v_dim"]))
    if lay == "NHB[K|V]":
        rows = c[pages, :, slot]                      # [L, Hkv, qk + v]
        return rows[..., :qk], rows[..., qk:]
    if lay == "N2BHD":
        return c[pages, 0, slot], c[pages, 1, slot]   # [L, Hkv, D] each
    return c[pages, 0, :, slot], c[pages, 1, :, slot]


def _put(name, c, page, off, K, V):
    """``K`` [Hkv, qk] / ``V`` [Hkv, v] into position ``off`` of page ``page`` of the physical cache."""
    s, p = _cfg(name)
    B, Hkv, qk = int(p["block_size"]), int(p["n_kv_heads"]), s["qk_dim"]
    lay = s["kv_layout"]
    if lay == TOK:
        c[0][page, off] = K
        c[1][page, off] = V
        return
    if lay == "LHBNC_X":
        K5, V4 = _kv_views(name, c)
        K5[page, :, :, off, :] = K.reshape(Hkv, qk // _x(name), _x(name))
        V4[page, :, :, off] = V
        return
    c = c.view((-1,) + _page_shape(lay, Hkv, B, qk, s["v_dim"]))
    if lay == "NHB[K|V]":
        c[page, :, off, :qk] = K
        c[page, :, off, qk:] = V
    elif lay == "N2BHD":
        c[page, 0, off] = K
        c[page, 1, off] = V
    else:
        c[page, 0, :, off] = K
        c[page, 1, :, off] = V


def gather(name, kv, row, ctx, dtype=None, cache=None):
    """``(K, V)`` of row ``row``'s positions 0 .. ctx-1, through the block table.

    float64 by default (the reference); the native asks for fp32, which is also what keeps the
    graph capture's private pool from holding a float64 copy of the whole cache. ``cache``: another
    physical cache of the same layout (the pristine one) instead of ``kv.cache``.
    """
    torch = _torch()
    _, p = _cfg(name)
    B = int(p["block_size"])
    if _tok(name):
        # req_to_token[req_pool_indices[r], :ctx]: the token's pool rows (page size 1); index, then widen
        c = _typed(name, kv.kv_buffers if cache is None else cache)
        ids = kv.req_to_token[kv.rows_host[row], :int(ctx)].to(torch.int64).to(c[0].device)
        K, V = _get(name, c, ids // B, ids % B)
        return K.to(dtype or torch.float64), V.to(dtype or torch.float64)
    c = _typed(name, kv.cache if cache is None else cache).to(dtype or torch.float64)
    pos = torch.arange(int(ctx), device=c.device)
    pages = kv.md.block_table[row].to(torch.int64)[pos // B]
    return _get(name, c, pages, pos % B)


def _scales(name, layer):
    s, p = _cfg(name)
    if not p.get("kv_scale"):
        return None, None
    return _scale_tensors(layer)


def _scale_tensors(layer):
    """The layer's fp32 KV scales: vLLM's ``_k_scale`` / ``_v_scale`` or SGLang's ``k_scale`` / ``v_scale``."""
    a = layer.self_attn.attn
    if hasattr(a, "_k_scale"):
        return a._k_scale, a._v_scale
    return a.k_scale, a.v_scale


def _cached_token(name, layer, k, v):
    """The current token's K / V as the cache stores them: ``KV_FMT(x [/ scale])`` with the divide in
    fp32, as the backends' cache writes do (the element type of the cache)."""
    torch = _torch()
    kc, vc = k.to(torch.float32), v.to(torch.float32)
    ks, vs = _scales(name, layer)
    if ks is not None:
        kc, vc = kc / ks.to(kc.device), vc / vs.to(vc.device)
    return kc.to(_dt(name)), vc.to(_dt(name))


def ref64(name, layer, inputs, kv):
    """The float64 reference of the stage: ``ref_stage_lib.decode_attention`` on the gathered KV.

    Fold: positions ``0 .. seq_len - 2`` come from the **pristine** cache, the last one is the
    current token as the cache stores it; the expected cache (returned after the output) is the
    pristine one with the current token's stored ``KV_FMT(k [/ k_scale])`` / ``KV_FMT(v [/ v_scale])``
    at each row's slot (compared exactly: see :func:`kv_tol`).
    """
    if _bl(name):
        return _ref64_block_list(name, layer, inputs, kv)
    L = _lib()
    torch = _torch()
    s, p = _cfg(name)
    pn = _ports(name)
    q = inputs[pn["q"]]
    width = int(q.shape[0])
    kw = dict(scale=float(p["scale"]), window=int(p["window"]) or None,
              sinks=sinks_of(name, layer),
              q_fmt=p["q_fmt"] or None, p_fmt=p["p_fmt"] or None,
              p_tile=int(p["tile"]), p_segments=int(p["segments"]))
    if not _fold(name):
        ks_, vs_, lens = [], [], kv.lens
        for r in range(width):
            k, v = gather(name, kv, r, lens[r])
            ks_.append(k)
            vs_.append(v)
        out = L.decode_attention(L.f64(q), ks_, vs_, **kw).to(torch.float64)
        if _gated(name):
            out = apply_gate(name, out, inputs)
        if s.get("out_flat"):
            out = out.reshape(width, -1)
        return (out,)

    k_in, v_in = inputs[pn["k"]], inputs[pn["v"]]
    kq, vq = _cached_token(name, layer, k_in.cpu(), v_in.cpu())
    k64, v64 = kq.to(torch.float64), vq.to(torch.float64)
    if _tok(name):
        expected = tuple(x.to(torch.float64).cpu() for x in _typed(name, kv.pristine))
    else:
        expected = _typed(name, kv.pristine).to(torch.float64).cpu()
    B = int(p["block_size"])
    rows = []
    for r in range(width):
        n = kv.lens[r]
        if kv.slot_host[r] >= 0:
            _put(name, expected, kv.slot_host[r] // B, kv.slot_host[r] % B, k64[r], v64[r])
        if n == 0:
            rows.append(torch.zeros((s["n_q_heads"], s["v_dim"]), dtype=torch.float64))
            continue
        K, V = gather(name, kv, r, n, cache=kv.pristine)
        K, V = K.cpu().clone(), V.cpu().clone()
        K[n - 1], V[n - 1] = kq[r].to(torch.float64), vq[r].to(torch.float64)
        rows.append(L.decode_attention(L.f64(q[r:r + 1]), [K], [V], **kw)[0].to(torch.float64))
    out = torch.stack(rows)
    if _gated(name):
        out = apply_gate(name, out, inputs)
    if s.get("out_flat"):
        out = out.reshape(width, -1)
    if _tok(name):
        expected = torch.cat([x.flatten() for x in expected])    # as kv_readback: K buffer, then V buffer
    return out, expected


# ---------------------------------------------------------------------------
# the native: the same backend algorithm, vectorised in torch fp32
# ---------------------------------------------------------------------------

def _round_to(t, fmt):
    torch = _torch()
    if not fmt:
        return t
    if fmt == "bf16":
        return t.to(torch.bfloat16).to(t.dtype)
    return t.to(_fp8(fmt)).to(t.dtype)


def _row_native(name, q_row, K, V, ctx, sinks):
    """One row of the segmented, tiled online softmax, in fp32.

    The sequential recurrence telescopes: after a segment's tiles ``j`` with running maxima ``m_j``
    (a cumulative max), ``acc = sum_j P(S_j - m_j) @ V_j * exp(m_j - m_last)`` and
    ``den = sum_j sum P(S_j - m_j) * exp(m_j - m_last) + exp(m_init - m_last)``, the last term being
    the ``L = 1`` the kernel starts each segment at (the sink's weight in segment 0). That form is
    one pass of tensor ops instead of a Python loop over tiles.
    """
    torch = _torch()
    s, p = _cfg(name)
    tile, segs, window = int(p["tile"]), int(p["segments"]), int(p["window"])
    hq, hkv = s["n_q_heads"], int(p["n_kv_heads"])
    grp = hq // hkv
    kk = K.repeat_interleave(grp, dim=1).permute(1, 0, 2)        # [Hq, L, qk]
    vv = V.repeat_interleave(grp, dim=1).permute(1, 0, 2)        # [Hq, L, v]
    logits = torch.einsum("hd,hld->hl", _round_to(q_row, p["q_fmt"]), kk) * float(p["scale"])
    if window:
        first = max(ctx - window, 0)
        if first:
            logits[:, :first] = float("-inf")

    n_tiles = -(-ctx // tile)
    pad = n_tiles * tile - ctx
    if pad:
        logits = torch.cat([logits, logits.new_full((hq, pad), float("-inf"))], 1)
        vv = torch.cat([vv, vv.new_zeros((hq, pad, vv.shape[-1]))], 1)
    S = logits.view(hq, n_tiles, tile)
    Vt = vv.view(hq, n_tiles, tile, vv.shape[-1])

    tps = (-(-ctx // (segs * tile))) if segs > 1 else n_tiles
    n_segs = -(-n_tiles // tps)
    tile_start = max(0, (ctx - window) // tile) if window else 0
    ninf = float("-inf")

    ms, dens, accs, filled = [], [], [], []
    for si in range(n_segs):
        lo, hi = max(si * tps, tile_start), min((si + 1) * tps, n_tiles)
        filled.append(hi > lo)          # host-side (no device read: the native is graph-captured)
        m_init = sinks.reshape(hq, 1) if (sinks is not None and si == 0) else \
            torch.full((hq, 1), ninf, dtype=S.dtype, device=S.device)
        if hi <= lo:
            ms.append(m_init.squeeze(1))
            dens.append(torch.ones(hq, dtype=S.dtype, device=S.device))
            accs.append(torch.zeros((hq, Vt.shape[-1]), dtype=S.dtype, device=S.device))
            continue
        Ss, Vs = S[:, lo:hi], Vt[:, lo:hi]
        m = torch.cummax(torch.maximum(Ss.amax(-1), m_init), dim=1).values      # [Hq, J]
        P = (Ss - m[..., None]).exp()
        w = (m - m[:, -1:]).exp()
        accs.append(torch.einsum("hjt,hjtd->hd", _round_to(P, p["p_fmt"]) * w[..., None], Vs))
        dens.append((P.sum(-1) * w).sum(1) + (m_init.squeeze(1) - m[:, -1]).exp())
        ms.append(m[:, -1])
    M = torch.stack(ms)                                                         # [segs, Hq]
    if p.get("split_merge") == "lse":
        # SGLang's _fwd_kernel_stage2: each split's output normalised (acc / l) with its lse = m + log(l), merged
        # in split order by a running max over the lse; a split with no tile drops out (split_kv_end <= start)
        e_max, e_sum, out = None, None, None
        for si in range(len(ms)):
            if not filled[si]:
                continue
            lse = ms[si] + dens[si].log()
            tv = accs[si] / dens[si][:, None]
            if e_max is None:
                e_max, e_sum, out = lse, torch.ones_like(lse), tv
                continue
            n_max = torch.maximum(lse, e_max)
            old, el = (e_max - n_max).exp(), (lse - n_max).exp()
            out = out * old[:, None] + el[:, None] * tv
            e_sum, e_max = e_sum * old + el, n_max
        return out / e_sum[:, None]
    om = M.amax(0)
    sw = (M - om).exp()
    acc = (torch.stack(accs) * sw[..., None]).sum(0)
    den = (torch.stack(dens) * sw).sum(0)
    return acc / den[:, None]


# native variants for the L1 counter-proofs (check_op_model.py), never used by the gate:
#   "no_write"      the cache write skipped, the last position still from the inputs: the outputs
#                   pass, the cache check must fail
#   "stale_last"    the cache write skipped and the last position read from the cache: what a
#                   kernel that reads its own slot back before the write is visible attends
#   "kv_scale_flip" the cache write with the other kv_scale ("div" <-> "")
# and of the output gate (gated shapes):
#   "o_gate_off"       the gate not applied (the stage ends at the attention output)
#   "o_norm_flip"      the per-head RMS norm added / dropped
#   "o_norm_eps_zero"  the norm without its epsilon
#   "o_gate_fmt_flip"  sigmoid(gate) rounded to bf16 <-> kept in fp32 (one bf16 rounding of a factor
#                      in (0, 1): expected INSIDE the tolerance, see check_op_model.py)
#   "attn_unrounded"   the attention output not rounded to bf16 before the gate (likewise)
# and of the sinks (sink shapes):
#   "sinks_dropped"    no sink logits (a stage that finds no sink tensor and runs without)
#   "sink_fmt_flip"    a bf16 sink tensor's bytes read as fp32 logits (the format switch flipped)
GATE_VARIANTS = ("o_gate_off", "o_norm_flip", "o_norm_eps_zero", "o_gate_fmt_flip", "attn_unrounded")
SINK_VARIANTS = ("sinks_dropped", "sink_fmt_flip")
# and of the block selection (version 8, block_list shapes):
#   "sel_ignored"        every position of the row attended (kv_select flipped to contiguous)
#   "tail_unmasked"      the last selected block attended whole (positions >= L not masked)
#   "pad_as_block0"      every one of the NB entries attended, a -1 entry as block 0 (padding not skipped)
#   "list_of_head0"      every kv head attends kv head 0's list ("head" form: the per-head selection ignored)
#   "block_off_by_one"   entry e read as block e + 1 (clamped to the row's last block)
#   "partial_unrounded"  the segments' partials not rounded to bf16 (partial_fmt flipped; expected INSIDE tol)
#   "one_segment"        the whole list as one segment (segments flipped to 1; expected INSIDE tol)
SEL_VARIANTS = ("sel_ignored", "tail_unmasked", "pad_as_block0", "list_of_head0", "block_off_by_one",
                "partial_unrounded", "one_segment")
VARIANTS = ("no_write", "stale_last", "kv_scale_flip") + GATE_VARIANTS + SINK_VARIANTS + SEL_VARIANTS


def native(name, variant=None):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend algorithm in torch (fold:
    write the current token into the cache, then attend through the cache)."""
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown native variant {variant!r}")

    def fn(layer, **inputs):
        torch = _torch()
        s, p = _cfg(name)
        pn = _ports(name)
        kv, q = inputs["kv"], inputs[pn["q"]]
        lens = kv.lens
        sinks = sinks_of(name, layer, variant=variant if variant in SINK_VARIANTS else None)
        fold = _fold(name)
        if fold:
            k_in, v_in = inputs[pn["k"]], inputs[pn["v"]]
            if variant == "kv_scale_flip" and p.get("kv_scale"):
                # "div" -> "": the token stored without the scale divide
                kq, vq = k_in.to(torch.float32).to(_dt(name)), v_in.to(torch.float32).to(_dt(name))
            elif variant == "kv_scale_flip":
                # "" -> "div": the token divided by the layer's scales (a no-op at scale 1.0, which
                # is why the counter-proof runs on a shape with a non-unit scale)
                ks_, vs_ = _scale_tensors(layer)
                kq = (k_in.to(torch.float32) / ks_).to(_dt(name))
                vq = (v_in.to(torch.float32) / vs_).to(_dt(name))
            else:
                kq, vq = _cached_token(name, layer, k_in, v_in)
            if variant not in ("no_write", "stale_last"):
                c = _typed(name, _phys(name, kv))
                B = int(p["block_size"])
                for r, slot in enumerate(kv.slot_host):
                    if slot >= 0:
                        _put(name, c, slot // B, slot % B, kq[r], vq[r])
        if _bl(name):
            out = _native_block_list(name, q, inputs, kv, variant=variant)
            if s.get("out_flat"):
                out = out.reshape(out.shape[0], -1)
            return (out,)
        rows = []
        for r in range(int(q.shape[0])):
            if fold and lens[r] == 0:
                rows.append(torch.zeros((s["n_q_heads"], s["v_dim"]), dtype=torch.float32, device=q.device))
                continue
            K, V = gather(name, kv, r, lens[r], dtype=torch.float32)
            if fold and variant == "no_write":
                K, V = K.clone(), V.clone()
                K[lens[r] - 1], V[lens[r] - 1] = kq[r].to(torch.float32), vq[r].to(torch.float32)
            rows.append(_row_native(name, q[r].to(torch.float32), K, V, lens[r], sinks))
        out = torch.stack(rows)
        if _gated(name):
            out = apply_gate(name, out, inputs, variant=variant if variant in GATE_VARIANTS else None)
        out = out.to(q.dtype)
        if s.get("out_flat"):
            out = out.reshape(out.shape[0], -1)
        return (out,)
    return fn


def kv_reset(name, kv):
    """Put the cache back to its pristine contents (before every stage call; fold shapes)."""
    if _tok(name):
        for buf, pr in zip(kv.kv_buffers, kv.pristine):
            buf.copy_(pr)
        return
    kv.cache.copy_(kv.pristine)


def kv_readback(name, kv):
    """The whole cache, float32, in its physical shape (fold shapes); TOK_K|V: the K buffer then the V
    buffer, flattened into one tensor."""
    torch = _torch()
    if _tok(name):
        return torch.cat([x.to(torch.float32).flatten() for x in _typed(name, kv.kv_buffers)])
    return _typed(name, kv.cache).to(torch.float32)


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call, for a cost-per-element read of the timings."""
    s, p = _cfg(name)
    if _bl(name):
        ctx = min(int(ctx), int(s["sel"]["n"]) * int(p["select_block"]))
    return 2.0 * width * s["n_q_heads"] * int(ctx) * (s["qk_dim"] + s["v_dim"])


# ---------------------------------------------------------------------------
# version 8: kv_select "block_list" (the block-sparse backend, vLLM MiniMax-M3 Path A)
# ---------------------------------------------------------------------------

def _bl_plan(name, n, variant=None):
    """(B, NB, segments, chunk, nb, real) of a row of length ``n``: the backend attends entries
    ``0 .. real - 1`` (``real = min(NB, cdiv(n, B))``) in segments of ``chunk = cdiv(NB, segments)``."""
    s, p = _cfg(name)
    B, nsel = int(p["select_block"]), int(s["sel"]["n"])
    segs = 1 if variant == "one_segment" else int(p["segments"])
    nb = -(-int(n) // B)
    return B, nsel, segs, -(-nsel // segs), nb, min(nsel, nb)


def _bl_positions(name, ent, n, variant=None):
    """``(positions [.., B] clamped into the row, attended mask)`` of selection entries ``ent`` (int64, any shape)
    of a row of length ``n`` -- Path A's ``valid_blk`` / ``pos < kv_len`` (and the counter-proof variants)."""
    torch = _torch()
    B, _, _, _, nb, _ = _bl_plan(name, n)
    e = ent.to(torch.int64)
    if variant == "pad_as_block0":
        e = torch.where(e < 0, torch.zeros_like(e), e)
    if variant == "block_off_by_one":
        e = torch.where(e >= 0, (e + 1).clamp(max=nb - 1), e)
    ok = (e >= 0) & (e < nb)
    pos = torch.where(ok, e, torch.zeros_like(e))[..., None] * B + torch.arange(B, device=e.device)
    att = ok[..., None] & ((pos < n) | (variant == "tail_unmasked"))
    return pos.clamp(max=max(int(n) - 1, 0)), att


def _ref64_block_list(name, layer, inputs, kv):
    """The float64 reference of a block_list shape: per row, query head and segment, the selected blocks' online
    softmax (running max over each selected block, the numerator rounded to p_fmt), the segment's partial
    normalised and rounded to partial_fmt with its lse, the partials merged by log-sum-exp; a padding row is zero.
    Fold: the current token as the cache stores it (taken into position L - 1), the expected cache returned after
    the output (as :func:`ref64`)."""
    L = _lib()
    torch = _torch()
    s, p = _cfg(name)
    pn = _ports(name)
    q = L.f64(inputs[pn["q"]].cpu())
    width, hq, hkv = int(q.shape[0]), s["n_q_heads"], int(p["n_kv_heads"])
    grp = hq // hkv
    sel = _sel_lists(name, inputs).cpu().to(torch.int64)
    fold = _fold(name)
    if fold:
        kq, vq = _cached_token(name, layer, inputs[pn["k"]].cpu(), inputs[pn["v"]].cpu())
        expected = _typed(name, kv.pristine).to(torch.float64).cpu()
        Bc = int(p["block_size"])
    rows = []
    for r in range(width):
        n = kv.lens[r]
        if fold and kv.slot_host[r] >= 0:
            _put(name, expected, kv.slot_host[r] // Bc, kv.slot_host[r] % Bc, kq[r].to(torch.float64),
                 vq[r].to(torch.float64))
        if n == 0:
            rows.append(torch.zeros((hq, s["v_dim"]), dtype=torch.float64))
            continue
        B, nsel, segs, chunk, nb, real = _bl_plan(name, n)
        out = torch.zeros((hq, s["v_dim"]), dtype=torch.float64)
        for g in range(hkv):
            pos, att = _bl_positions(name, sel[r, g, :real], n)                    # [real, B]
            K, V = _gather_at(name, kv, r, pos.reshape(-1), cache=kv.pristine if fold else None)
            K, V = K[:, g].to(torch.float64).cpu(), V[:, g].to(torch.float64).cpu()
            if fold:
                cur = (pos.reshape(-1) == n - 1)
                K[cur], V[cur] = kq[r, g].to(torch.float64), vq[r, g].to(torch.float64)
            K, V = K.reshape(real, B, -1), V.reshape(real, B, -1)
            for h in range(g * grp, (g + 1) * grp):
                logits = torch.einsum("d,jbd->jb", L.round_to(q[r, h], p["q_fmt"] or None), K) * float(p["scale"])
                lses, parts = [], []
                for c in range(segs):
                    m, den, acc = float("-inf"), 0.0, torch.zeros(s["v_dim"], dtype=torch.float64)
                    for j in range(c * chunk, min((c + 1) * chunk, real)):
                        if not bool(att[j].any()):
                            continue
                        st = logits[j][att[j]]
                        nm = max(m, float(st.max()))
                        pj = (st - nm).exp()
                        alpha = 0.0 if m == float("-inf") else float(torch.tensor(m - nm, dtype=torch.float64).exp())
                        acc = acc * alpha + L.round_to(pj, p["p_fmt"] or None) @ V[j][att[j]]
                        den, m = den * alpha + float(pj.sum()), nm
                    if den > 0:
                        lses.append(m + float(torch.tensor(den, dtype=torch.float64).log()))
                        parts.append(L.round_to(acc / den, p.get("partial_fmt") or None))
                lse = torch.tensor(lses, dtype=torch.float64)
                w = (lse - lse.max()).exp()
                out[h] = (torch.stack(parts) * (w / w.sum())[:, None]).sum(0)
        rows.append(out)
    out = torch.stack(rows)
    if _gated(name):
        out = apply_gate(name, out, inputs)
    if s.get("out_flat"):
        out = out.reshape(width, -1)
    return (out, expected) if fold else (out,)


def _gather_at(name, kv, row, pos, cache=None, dtype=None):
    """``(K, V)`` ``[len(pos), Hkv, dim]`` of row ``row`` at the positions ``pos`` (int64, on any device), through the
    block table, from the physical cache (``cache``: another one of the same layout, the pristine one)."""
    torch = _torch()
    _, p = _cfg(name)
    B = int(p["block_size"])
    c = _typed(name, kv.cache if cache is None else cache)
    pos = pos.to(c.device)
    pages = kv.md.block_table[row].to(torch.int64).to(c.device)[pos // B]
    K, V = _get(name, c, pages, pos % B)
    return K.to(dtype or torch.float64), V.to(dtype or torch.float64)


def _native_block_list(name, q, inputs, kv, variant=None):
    """The block-sparse backend in torch fp32 (vLLM MiniMax-M3 Path A, ``_gqa_sparse_decode_kernel`` +
    ``_merge_topk_attn_out_kernel``): per segment of ``cdiv(NB, segments)`` entries, logits ``q . k * scale *
    log2(e)`` (base 2), a running max over each selected block, ``exp2``, the numerator rounded to p_fmt for ``P V``,
    the partial ``acc * exp2(m - lse)`` stored in partial_fmt; the merge weights ``exp2(lse - max) / sum``. No host
    read of a device tensor (graph capture): the selection stays on the device; the lengths are the host mirror."""
    torch = _torch()
    s, p = _cfg(name)
    hq, hkv = s["n_q_heads"], int(p["n_kv_heads"])
    grp = hq // hkv
    sel = _sel_lists(name, inputs)
    if variant == "list_of_head0":
        sel = sel[:, :1].expand(-1, hkv, -1)
    c2 = float(torch.tensor(float(p["scale"]), dtype=torch.float32) * torch.tensor(1.4426950409, dtype=torch.float32))
    pf = "" if variant == "partial_unrounded" else (p.get("partial_fmt") or "")
    rows = []
    for r in range(int(q.shape[0])):
        n = kv.lens[r]
        if n == 0:
            rows.append(torch.zeros((hq, s["v_dim"]), dtype=torch.float32, device=q.device))
            continue
        if variant == "sel_ignored":
            # every position of the row, as contiguous blocks of B
            B, nsel, segs, chunk, nb, real = _bl_plan(name, n)
            ent = torch.arange(nb, device=q.device).reshape(1, nb).expand(hkv, nb)
            nsel = real = nb
            chunk = -(-nb // segs)
        else:
            B, nsel, segs, chunk, nb, real = _bl_plan(name, n, variant)
            if variant == "pad_as_block0":
                real = nsel
            ent = sel[r, :, :real]
        pos, att = _bl_positions(name, ent, n, variant)                               # [hkv, real, B]
        K, V = _gather_at(name, kv, r, pos.reshape(-1), dtype=torch.float32)          # [hkv * real * B, hkv, d]
        K = K.reshape(hkv, real * B, hkv, -1)
        V = V.reshape(hkv, real * B, hkv, -1)
        idx = torch.arange(hkv, device=K.device)
        K, V = K[idx, :, idx], V[idx, :, idx]                                         # [hkv, real * B, d]
        K = K.repeat_interleave(grp, 0).reshape(hq, real, B, -1)
        V = V.repeat_interleave(grp, 0).reshape(hq, real, B, -1)
        a = att.repeat_interleave(grp, 0)                                             # [hq, real, B]
        S = torch.einsum("hd,hjbd->hjb", _round_to(q[r].to(torch.float32), p["q_fmt"]), K) * c2
        S = torch.where(a, S, torch.full_like(S, float("-inf")))
        npad = segs * chunk - real
        if npad:
            S = torch.cat([S, S.new_full((hq, npad, B), float("-inf"))], 1)
            V = torch.cat([V, V.new_zeros((hq, npad, B, V.shape[-1]))], 1)
        S = S.reshape(hq, segs, chunk, B)
        V = V.reshape(hq, segs, chunk, B, -1)
        tm = S.amax(-1)                                                               # [hq, segs, chunk]
        m = torch.cummax(tm, dim=2).values                                            # the running max per block
        ms = torch.where(m > float("-inf"), m, torch.zeros_like(m))
        P = torch.where(S > float("-inf"), torch.exp2(S - ms[..., None]), torch.zeros_like(S))
        mlast = m[..., -1:]                                                           # the segment's final max
        wl = torch.where(m > float("-inf"), torch.exp2(m - torch.where(mlast > float("-inf"), mlast,
                                                                       torch.zeros_like(mlast))), torch.zeros_like(m))
        acc = torch.einsum("hscb,hscbd->hsd", _round_to(P, p["p_fmt"]) * wl[..., None], V)
        l = (P.sum(-1) * wl).sum(-1)                                                  # [hq, segs]
        mseg = mlast[..., 0]
        live = l > 0
        lse = torch.where(live, torch.where(live, mseg, torch.zeros_like(mseg)) + torch.log2(
            torch.where(live, l, torch.ones_like(l))), torch.full_like(l, float("-inf")))
        scl = torch.where(live, torch.exp2(mseg - lse), torch.zeros_like(l))
        part = _round_to(acc * scl[..., None], pf)                                    # [hq, segs, d]
        wts = torch.exp2(lse - lse.amax(-1, keepdim=True))
        wts = wts / wts.sum(-1, keepdim=True)
        rows.append((part * wts[..., None]).sum(1))
    out = torch.stack(rows)
    if _gated(name):
        out = apply_gate(name, out, inputs)
    return out.to(q.dtype)
