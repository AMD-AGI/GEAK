"""Framework-neutral aliases and backend→table maps for Contract draft.

Recipes name **roles** (``self_attn``, ``mlp.gate_up_proj``). This module expands each role to the
weight / boundary names used by vLLM, SGLang, and common HuggingFace-style modules, and maps a
Freeze-recorded backend string to a ``knowledge/backends/<fw>/<table>.json`` id when one exists.
Unknown backends stay unresolved (no silent default to aiter / TRITON_ATTN_DIFFKV).
"""

from __future__ import annotations

import os
import re

# role -> acceptable boundary / submodule names (Freeze stage_boundaries_captured or inspect)
BOUNDARY_ALIASES = {
    "self_attn": ("self_attn", "attn", "attention", "self_attention"),
    "mlp": ("mlp", "feed_forward", "ffn", "moe", "block_sparse_moe", "experts"),
    "input_layernorm": (
        "input_layernorm", "input_norm", "attn_norm", "pre_attention_layernorm",
        "pre_attn_norm", "attention_norm",
    ),
    "post_attention_layernorm": (
        "post_attention_layernorm", "post_attn_layernorm", "ffn_norm", "post_norm",
        "pre_mlp_layernorm", "pre_ffn_norm",
    ),
    "linear_attn": ("linear_attn",),
    # T6c (appended): a stream-mixing residual (several parallel residual streams mixed by learned
    # matrices around each sub-block). ``hc_post_pre`` is one fused call that applies the previous
    # sub-block's post mix and the next one's pre mix (vllm/model_executor/layers/mhc.py
    # MHCFusedPostPreOp); ``hc_pre`` / ``hc_post`` are the unfused halves.
    "hc_post_pre": ("mhc_fused_post_pre", "hc_fused_post_pre"),
    "hc_pre": ("mhc_pre", "hc_pre"),
    "hc_post": ("mhc_post", "hc_post"),
}

# role -> weight-name prefixes (param or deep key startswith / exact)
WEIGHT_ALIASES = {
    "self_attn.qkv_proj": (
        "self_attn.qkv_proj", "attn.qkv_proj", "self_attn.qkv", "attn.qkv",
        "self_attention.qkv_proj", "attention.wqkv",
    ),
    "self_attn.o_proj": (
        "self_attn.o_proj", "attn.o_proj", "self_attn.out_proj", "attn.out_proj",
        "self_attention.o_proj", "attention.wo", "self_attn.dense",
    ),
    # MLA-style (DeepSeek / similar): no fused QKV
    "self_attn.q_a_proj": ("self_attn.q_a_proj", "attn.q_a_proj"),
    "self_attn.q_b_proj": ("self_attn.q_b_proj", "attn.q_b_proj", "attn.wq_b"),
    "self_attn.kv_a_proj": (
        "self_attn.kv_a_proj_with_mqa", "self_attn.kv_a_proj", "attn.kv_a_proj_with_mqa", "attn.kv_a_proj",
    ),
    "self_attn.kv_b_proj": ("self_attn.kv_b_proj", "attn.kv_b_proj"),
    "self_attn.q_proj": ("self_attn.q_proj", "attn.q_proj", "self_attention.q_proj"),
    "self_attn.k_proj": ("self_attn.k_proj", "attn.k_proj", "self_attention.k_proj"),
    "self_attn.v_proj": ("self_attn.v_proj", "attn.v_proj", "self_attention.v_proj"),
    "input_layernorm": (
        "input_layernorm", "input_norm", "attn_norm", "pre_attention_layernorm", "attention_norm",
    ),
    "post_attention_layernorm": (
        "post_attention_layernorm", "post_attn_layernorm", "ffn_norm", "post_norm", "pre_mlp_layernorm",
    ),
    # fused SwiGLU
    "mlp.gate_up_proj": (
        "mlp.gate_up_proj", "mlp.gate_up", "feed_forward.gate_up_proj", "ffn.gate_up_proj",
    ),
    # split SwiGLU / Llama-style
    "mlp.gate_proj": (
        "mlp.gate_proj", "mlp.w1", "feed_forward.gate_proj", "ffn.gate_proj", "mlp.gate_proj.weight",
    ),
    "mlp.up_proj": (
        "mlp.up_proj", "mlp.w3", "feed_forward.up_proj", "ffn.up_proj",
    ),
    "mlp.down_proj": (
        "mlp.down_proj", "mlp.w2", "feed_forward.down_proj", "ffn.down_proj",
    ),
    # MoE router (not dense gate_proj): prefer dotted gate.weight / router
    "mlp.router": (
        "mlp.gate.weight", "mlp.router.weight", "mlp.gate", "block_sparse_moe.gate",
        "mlp.router", "feed_forward.gate",
        # M4 (appended; earlier names keep their precedence): a MoE block under ``feed_forward``
        # whose router module is called ``router``
        "feed_forward.router",
        # T6c (appended): a MoE block under ``ffn`` whose router module is called ``gate``
        "ffn.gate.weight", "ffn.gate",
    ),
    "mlp.shared_experts": (
        "mlp.shared_experts", "mlp.shared_expert", "mlp.shared_expert.gate_up_proj",
        "mlp.shared_experts.gate_proj",
        # T6c (appended)
        "ffn.shared_experts",
    ),
    "mlp.experts": (
        "mlp.experts", "block_sparse_moe.experts", "mlp.experts.routed_experts",
        # M4 (appended): the routed experts of a MoE block under ``feed_forward``
        "feed_forward.experts", "feed_forward.experts.routed_experts",
        # T6c (appended): the routed experts of a MoE block under ``ffn``
        "ffn.experts", "ffn.experts.routed_experts",
    ),
    # M4 / V9: the shared expert's own projections (a merged gate | up and the down projection) and
    # the optional sigmoid output gate some MoE blocks apply to the shared expert's output
    # (vllm/model_executor/models/qwen2_moe.py:115-121: sigmoid(expert_gate(x)) * out)
    "mlp.shared_experts.gate_up_proj": (
        "mlp.shared_experts.gate_up_proj", "mlp.shared_expert.gate_up_proj",
        "ffn.shared_experts.gate_up_proj",  # T6c (appended)
    ),
    "mlp.shared_experts.down_proj": (
        "mlp.shared_experts.down_proj", "mlp.shared_expert.down_proj",
        "ffn.shared_experts.down_proj",  # T6c (appended)
    ),
    "mlp.shared_expert_gate": ("mlp.shared_expert_gate",),
    # M4 / V13: the norm a post-norm MoE block applies to every route row before the top-k sum
    # (the module the MoE constructor hands its runner as runner_args['post_expert_norm']), and the
    # pre-expert norm / pooler / unpooler around its experts
    "mlp.post_expert_norm": ("mlp.post_expert_norm", "feed_forward.post_expert_norm"),
    "mlp.pre_expert_norm": ("mlp.pre_expert_norm", "feed_forward.pre_expert_norm"),
    "mlp.pooler": ("mlp.pooler", "feed_forward.pooler"),
    "mlp.unpooler": ("mlp.unpooler", "feed_forward.unpooler"),
    # MLA attention module holding W_UK_T / W_UV after process_weights_after_loading (vLLM:
    # <attn>.mla_attn (MultiHeadLatentAttentionWrapper) .mla_attn (MLAAttention),
    # vllm/model_executor/layers/mla.py:122, attention/mla_attention.py:1347-1349)
    "self_attn.mla_attn": (
        "self_attn.mla_attn.mla_attn", "self_attn.mla_attn", "attn.mla_attn.mla_attn", "attn.mla_attn",
    ),
    # gated-delta-rule linear attention (vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:
    # 596-683: conv1d, in_proj_qkvz, in_proj_ba, dt_bias, A_log, norm, out_proj)
    "linear_attn": ("linear_attn",),
    "linear_attn.in_proj_qkvz": ("linear_attn.in_proj_qkvz",),
    "linear_attn.in_proj_ba": ("linear_attn.in_proj_ba",),
    "linear_attn.conv1d": ("linear_attn.conv1d",),
    "linear_attn.A_log": ("linear_attn.A_log",),
    "linear_attn.dt_bias": ("linear_attn.dt_bias",),
    "linear_attn.norm": ("linear_attn.norm",),
    "linear_attn.out_proj": ("linear_attn.out_proj",),
    # V6: the per-head q / k RMSNorm modules between the qkv split and the rope (Qwen3: RMSNorm(head_dim)
    # on q.view(.., heads, head_dim), vllm/model_executor/models/qwen3.py:153-171). The attribute names
    # are the ones the rope_kv template recognises in op_spec.weights (its params.Q_NORM_NAMES /
    # K_NORM_NAMES), under each attention-module name of the self_attn role.
    "self_attn.q_norm": tuple(f"{a}.{n}" for n in ("q_norm", "query_norm", "q_layernorm")
                              for a in ("self_attn", "attn", "self_attention", "attention")),
    "self_attn.k_norm": tuple(f"{a}.{n}" for n in ("k_norm", "key_norm", "k_layernorm")
                              for a in ("self_attn", "attn", "self_attention", "attention")),
    # ---- T6c (appended; every role below is new, so the roles above keep their precedence) ----
    # stream-mixing residual (hc_post_pre boundary): the per-sub-block mixing projection, its bias and
    # its 3 scales, as the decoder layer holds them (exact names)
    "hc.attn_fn": ("hc_attn_fn",),
    "hc.attn_base": ("hc_attn_base",),
    "hc.attn_scale": ("hc_attn_scale",),
    "hc.ffn_fn": ("hc_ffn_fn",),
    "hc.ffn_base": ("hc_ffn_base",),
    "hc.ffn_scale": ("hc_ffn_scale",),
    # low-rank (latent) attention without fused qkv / o_proj: one fused q-lora | kv projection, a
    # grouped low-rank output projection (o_a, per group) followed by o_b, the kv RMSNorm, and the
    # optional compressor (pooled long-range cache) / indexer (top-k selection over it)
    "self_attn.q_lora_kv_proj": ("attn.fused_wqa_wkv", "self_attn.fused_wqa_wkv"),
    "self_attn.o_a_proj": ("attn.wo_a", "self_attn.wo_a"),
    "self_attn.o_b_proj": ("attn.wo_b", "self_attn.wo_b"),
    "self_attn.kv_norm": ("attn.kv_norm", "self_attn.kv_norm"),
    "self_attn.compressor": ("attn.compressor", "self_attn.compressor"),
    "self_attn.indexer": ("attn.indexer", "self_attn.indexer"),
    # a hash-routed MoE layer: the token-id -> expert-ids table that replaces the score top-k
    "mlp.router_hash_table": ("mlp.gate.tid2eid", "ffn.gate.tid2eid"),
    # ---- I4 (appended; every role below is new, so the roles above keep their precedence) ----
    # an MLA layer with a token-granular lightning indexer: the fused q_a | kv_a projection, the q_a / kv_a
    # norms, the indexer's own q projection (from the q_a-normed q_lora), its fused k | head-weights
    # projection (from the layer input) and its k LayerNorm (vllm/models/deepseek_v32/attention.py:65-118,
    # amd/rocm.py:72-80; the projections the indexer stages request templates on)
    "self_attn.fused_qkv_a_proj": ("self_attn.fused_qkv_a_proj", "self_attn.fused_qkv_a_proj_with_mqa"),
    "self_attn.q_a_layernorm": ("self_attn.q_a_layernorm",),
    "self_attn.kv_a_layernorm": ("self_attn.kv_a_layernorm",),
    "self_attn.index_q_proj": ("self_attn.indexer.wq_b",),
    "self_attn.index_k_proj": ("self_attn.indexer.wk_weights_proj", "self_attn.indexer.wk"),
    "self_attn.index_k_norm": ("self_attn.indexer.k_norm",),
}

# V6: the module attribute names of the q / k norms on an attention module (the leaf of the roles above)
Q_NORM_ATTRS = ("q_norm", "query_norm", "q_layernorm")
K_NORM_ATTRS = ("k_norm", "key_norm", "k_layernorm")
# V11: the input-port names of an attention stage that carry the model's output gate (the
# decode_attention template's GATE_NAMES + QGATE_NAMES): a stage with one of them holds the gate multiply
O_GATE_PORT_NAMES = ("gate", "o_gate", "og", "attn_gate", "q_gate")


def role_of(name: str) -> str | None:
    """The weight role (a :data:`WEIGHT_ALIASES` key) whose alias names the tensor ``name`` (the first
    role in table order; exact name, ``<alias>.<x>`` or ``<alias>|<x>``), else None."""
    for role, aliases in WEIGHT_ALIASES.items():
        if any(_names_match_prefix([name], a) for a in aliases):
            return role
    return None

# regime.moe_backend / log token -> backends table id (only when a table ships)
MOE_BACKEND_TO_TABLE = {
    "aiter_triton_mxfp4_bf16": "aiter_w4a16_moe",
    "aiter_triton_mxfp4": "aiter_w4a16_moe",
    "aiter_w4a16_moe": "aiter_w4a16_moe",
    "AITER_TRITON_MXFP4_BF16": "aiter_w4a16_moe",
    "AITER_TRITON_MXFP4": "aiter_w4a16_moe",
    # Fp8MoEMethod (block quant) with the aiter experts; UnquantizedFusedMoEMethod (aiter or Triton).
    # parse_backends reads "Using <X> Fp8 MoE backend" / "Using <X> Unquantized MoE backend" as "<X>:Fp8" /
    # "<X>:Unquantized" (vllm/model_executor/layers/fused_moe/oracle/fp8.py:419-424, oracle/unquantized.py:263-268).
    # "AITER:Fp8" is not mapped: the fp8 oracle's AITER backend is one of AiterFp8Block/Tensor/ChannelExperts
    # (oracle/fp8.py:216-221) by quant scheme -- the Contract names the experts class (regime moe_backend).
    "aiter_fp8_block_moe": "aiter_fp8_block_moe",
    "AiterFp8BlockExperts": "aiter_fp8_block_moe",
    "unquantized_moe": "unquantized_moe",
    "AiterUnquantizedExperts": "unquantized_moe",
    "ROCm AITER:Unquantized": "unquantized_moe",
    "TRITON:Unquantized": "unquantized_moe",
    # M4 / V12-V13: a post-norm MoE (per-route post-expert RMSNorm + routing weight + top-k sum in a
    # deferred finalize). No log line names it: it is identified by structure
    # (:func:`structural_moe_backend`), and the name below is what that identification yields.
    "post_norm_moe": "post_norm_moe",
    # OT-A2 / OT-A3: vllm/model_executor/layers/quantization/mxfp4.py "Using 'TRITON_UNFUSED' Mxfp4 MoE backend."
    # -> FusedTopKBiasRouter (the table's router_topk rules) + UnfusedOAITritonExperts (its moe_experts rules).
    # The table keeps its template-less knowledge ops router / experts (native_sources + the ``ref`` block the
    # O2 ref emitter reads): MOE_BACKEND_TO_KNOWLEDGE_TABLE below still names it for the recipes' native_fallback.
    "TRITON_UNFUSED": "triton_unfused_mxfp4_moe",
    "triton_unfused_mxfp4_moe": "triton_unfused_mxfp4_moe",
}

# MoE paths identified by the layer's structure read off its model source (model_source AST), not by a
# backend name or a model name. Each entry: the backend name it yields (a MOE_BACKEND_TO_TABLE key) and
# the structural facts that must all hold (contract_draft._moe_structure_facts computes them):
# - ``runner_post_expert_norm``: the MoE constructor (FusedMoE / FusedMoEFactory / SharedFusedMoE) hands
#   its runner a module as ``runner_args={'post_expert_norm': self.<norm>}`` -- the runner sets
#   ``routed_experts.post_expert_norm_fn`` from it (vllm/models/muse_spark/amd/muse_moe_runner.py:892-910)
#   and the finalize normalises every route row before weighting and summing them;
# - ``finalize_deferred``: the ``moe_config_cls`` it passes overrides ``should_defer_moe_finalize`` with
#   a single return that holds for a one-token call (vllm/models/muse_spark/common/moe.py:122-130), so
#   the experts stop after GEMM2 and the finalize above runs.
# A structural identification wins over a logged backend line: the logged experts class (e.g. an
# unquantized Triton experts line) runs inside this finalize, and only this table models the norm.
MOE_STRUCTURAL_BACKENDS = (
    {"backend": "post_norm_moe", "requires": ("runner_post_expert_norm", "finalize_deferred")},
)


# T6c: logged MoE backends whose table has template-less knowledge ops (``router`` / ``experts``:
# ``native_sources``, facts and the ``ref`` block the O2 ref emitter reads). They name the recipe stages'
# ``native_fallback``, which stands in for ``native`` whenever it resolves (contract_draft.native_specs).
# OT-A2 / A3: such a table may also carry template-rule ops (``router_topk`` / ``moe_experts``); the
# backend is then in MOE_BACKEND_TO_TABLE as well (the template request resolves), and the native ops
# stay the knowledge ones (the ref draft reads their ``ref`` block, unchanged).
MOE_BACKEND_TO_KNOWLEDGE_TABLE = {
    # vllm/model_executor/layers/quantization/mxfp4.py: "Using 'TRITON_UNFUSED' Mxfp4 MoE backend." ->
    # UnfusedOAITritonExperts (fused_moe/gpt_oss_triton_kernels_moe.py)
    "TRITON_UNFUSED": "triton_unfused_mxfp4_moe",
}


def structural_moe_backend(structure: dict | None) -> str | None:
    """The MoE backend name the layer's structure identifies (first entry of
    :data:`MOE_STRUCTURAL_BACKENDS` whose facts are all True), else None."""
    for spec in MOE_STRUCTURAL_BACKENDS:
        if all((structure or {}).get(k) is True for k in spec["requires"]):
            return spec["backend"]
    return None

# attention log name -> table id
ATTN_BACKEND_TO_TABLE = {
    "TRITON_ATTN_DIFFKV": "TRITON_ATTN_DIFFKV",
    "TRITON_ATTN": "TRITON_ATTN_DIFFKV",  # only if no better table; mark as best-effort in report
    "ROCM_ATTN": "ROCM_ATTN",
    "ROCM_AITER_UNIFIED_ATTN": "ROCM_AITER_UNIFIED_ATTN",
    # MLA backends (op mla_decode). ROCm lists them for use_mla at vllm/platforms/rocm.py:541-551; the
    # selection lines (rocm.py:803 "selected via --attention-backend", :894 "Overriding with", :903
    # "out of potential backends") print AttentionBackendEnum.name (vllm/v1/attention/backends/
    # registry.py:59-61, 93), so ATTN_LOG_PATTERNS already reads them. ROCM_AITER_TRITON_MLA (get_name
    # AITER_TRITON_MLA, backends/mla/aiter_triton_mla.py:8-9) subclasses AiterMLAImpl and only swaps
    # the prefill: its decode is the ROCM_AITER_MLA table's (REPORT_N1 table_changes).
    "TRITON_MLA": "TRITON_MLA",
    "ROCM_AITER_MLA": "ROCM_AITER_MLA",
    "ROCM_AITER_TRITON_MLA": "ROCM_AITER_MLA",
    "AITER_TRITON_MLA": "ROCM_AITER_MLA",
}
# The attention tables whose op is mla_decode (latent cache), not decode_attention: an MLA layer's
# attention stage requests them through the ``mla_backend_path`` fact, every other attention stage
# through ``attn_backend_path`` (lint_recipes checks each symbolic backend against its own tables).
MLA_ATTN_TABLES = ("ROCM_AITER_MLA", "TRITON_MLA")
# Linear-attention (recurrent-state) layers: vLLM runs every gated-delta-rule layer on one backend,
# GDNAttentionBackend (get_name "GDN_ATTN", vllm/v1/attention/backends/gdn_attn.py:77; the layer
# returns it at vllm/model_executor/layers/mamba/gdn/base.py:51), with no selection line in the log.
# The layer is recognised by its weight roles (``linear_attn.A_log`` + ``linear_attn.in_proj_qkvz``),
# not by a model name; its decode table is gdn_decode.
LINEAR_ATTN_BACKEND_TO_TABLE = {"GDN_ATTN": "gdn_decode"}
# I4: sparse attention (an indexer selects, the attention reads only the selection). Backend names -> tables,
# per framework; parse_backends returns them as ``indexer_*`` / ``sparse_attn_*`` (additive keys: the
# ``attn_*`` fields above are unchanged, so no existing recipe's attention table moves).
SPARSE_INDEXER_TO_TABLE = {
    "vllm": {
        # torch.ops.vllm.rocm_aiter_sparse_attn_indexer (SparseAttnIndexer.forward_hip), the per-token DSA
        # indexer; identified by the paged-MQA logits line it logs (SPARSE_LOG_PATTERNS)
        "rocm_aiter_sparse_attn_indexer": "rocm_aiter_sparse_indexer",
        # MiniMaxM3IndexerBackend.get_name(): its impl is read off "indexer: selected <impl>"
        "MINIMAX_M3_SPARSE_INDEXER": "MINIMAX_M3_SPARSE_INDEXER",
    },
    "sglang": {"dsa": "sgl_dsa", "minimax_sparse": "sgl_minimax_sparse_hip"},
}
SPARSE_ATTN_TO_TABLE = {
    "vllm": {"ROCM_AITER_MLA_SPARSE": "ROCM_AITER_MLA_SPARSE", "MINIMAX_M3_SPARSE": "MINIMAX_M3_SPARSE"},
    "sglang": {"dsa": "sgl_dsa", "minimax_sparse": "sgl_minimax_sparse_hip"},
}
# Attention backend classes a layer hard-wires in its constructor (``attn_backend=<Class>``, read off the model
# source by contract_draft: vllm/models/deepseek_v32/amd/rocm.py:39-49) -> the backend's get_name(), for
# backends that log no selection line.
SPARSE_ATTN_BACKEND_CLASSES = {"ROCMAiterMLASparseBackend": "ROCM_AITER_MLA_SPARSE"}
# Server-log lines of sparse backends: (regex, indexer name or None, sparse-attention name or None, the group
# holding the impl word or 0). Each line is logged once per process (logger.info_once / logger.info).
SPARSE_LOG_PATTERNS = {
    "vllm": (
        # vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:816 (rocm_fp8_paged_mqa_logits, only called by
        # rocm_aiter_sparse_attn_indexer): the module name is the logits kernel's
        (r"Using AITER paged-MQA logits from ([\w.]*\w)", "rocm_aiter_sparse_attn_indexer", None, 1),
        # vllm/models/minimax_m3/common/indexer.py:529-535, :568-574; amd/indexer_msa.py:866-873
        (r"indexer: selected (Triton CP|Triton|MSA)\b", "MINIMAX_M3_SPARSE_INDEXER", None, 1),
        # vllm/models/minimax_m3/common/sparse_attention.py:563-571
        (r"sparse attention selected (\w+) \(kv_cache_dtype", None, "MINIMAX_M3_SPARSE", 1),
    ),
    "sglang": (
        # sglang/srt/layers/attention/minimax_sparse_backend.py:357-370
        (r"\[MiniMaxSparse\] Backend initialized \(score_type=[^,]*, main_attn=(\w+)", "minimax_sparse",
         "minimax_sparse", 1),
    ),
}
# SGLang attention-backend names (server args) that are a sparse backend: --attention-backend dsa ('nsa' is its
# deprecated alias, sglang/srt/layers/attention/attention_registry.py:175-206).
SGLANG_SPARSE_ATTN_ARGS = {"dsa": "dsa", "nsa": "dsa"}
# A substring of every line SPARSE_LOG_PATTERNS can match (contract_draft keeps those lines of server.log).
SPARSE_LOG_HINTS = ("paged-MQA logits", "indexer: selected", "sparse attention selected", "[MiniMaxSparse] Backend")


# The framework-internal names the I4 sparse-attention code and tables rely on ({module: [dotted names]});
# tests/test_frameworks_sparse_names.py resolves each in the framework's environment (vLLM: mk-vllm-001;
# SGLang: the SGLang image), together with the get_name() values and log formats above.
SPARSE_VLLM_READS = {
    "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse": [
        "ROCMAiterMLASparseBackend.get_name", "ROCMAiterMLASparseImpl.forward_mqa", "ROCMAiterMLASparseMetadata"],
    "vllm.v1.attention.ops.rocm_aiter_mla_sparse": ["rocm_aiter_sparse_attn_indexer", "rocm_fp8_paged_mqa_logits"],
    "vllm.model_executor.layers.sparse_attn_indexer": ["SparseAttnIndexer.forward_hip"],
    "vllm.models.deepseek_v32.amd.rocm": ["DeepseekV32MLAAttention", "DeepseekV32ROCmIndexer",
                                          "DeepseekV32ROCmIndexerCache"],
    "vllm.v1.attention.backends.mla.indexer": ["DeepseekV32IndexerBackend.get_name"],
    "vllm.models.minimax_m3.common.indexer": ["MiniMaxM3IndexerTritonImpl", "MiniMaxM3IndexerBackend.get_name",
                                              "MiniMaxM3IndexerCache", "select_indexer_impl_cls"],
    "vllm.models.minimax_m3.common.sparse_attention": ["MiniMaxM3SparseBackend.get_name", "MiniMaxM3SparseTritonImpl",
                                                       "select_main_backend_and_impl_cls"],
    "vllm.models.minimax_m3.common.ops.sparse_attn": ["minimax_m3_sparse_attn_decode"],
    "vllm.models.minimax_m3.amd.indexer_msa": ["MiniMaxM3IndexerMSAImpl", "select_msa_indexer_impl_cls"],
    "vllm.models.minimax_m3.amd.sparse_attention_msa": ["MiniMaxM3SparseAiterPAImpl"],
}
# get_name() values the tables / SPARSE_*_TO_TABLE use
SPARSE_VLLM_GET_NAMES = {
    ("vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse", "ROCMAiterMLASparseBackend"): "ROCM_AITER_MLA_SPARSE",
    ("vllm.v1.attention.backends.mla.indexer", "DeepseekV32IndexerBackend"): "DEEPSEEK_V32_INDEXER",
    ("vllm.models.minimax_m3.common.indexer", "MiniMaxM3IndexerBackend"): "MINIMAX_M3_SPARSE_INDEXER",
    ("vllm.models.minimax_m3.common.sparse_attention", "MiniMaxM3SparseBackend"): "MINIMAX_M3_SPARSE",
}
SPARSE_SGLANG_READS = {
    "sglang.srt.layers.attention.dsa_backend": ["DeepseekSparseAttnBackend.forward_decode",
                                                "DeepseekSparseAttnBackend._forward_triton_decode"],
    "sglang.srt.layers.attention.dsa.dsa_indexer": ["Indexer.forward_cuda", "Indexer._get_topk_paged",
                                                    "Indexer._store_index_k_cache"],
    "sglang.srt.layers.attention.minimax_sparse_backend": ["MiniMaxSparseAttnBackend.forward_decode"],
    "sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse": ["minimax_sparse_decode"],
    "sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode": ["triton_sparse_mla_decode_splitk"],
    "sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx": ["flash_decode_with_topk_idx"],
    "sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse": ["flash_decode_with_gqa_share_sparse"],
}
# env vars the SGLang tables read (sglang.srt.environ declares them)
SPARSE_SGLANG_ENVS = ("SGLANG_DSA_FUSE_TOPK", "SGLANG_MINIMAX_M3_INDEXER_CP", "SGLANG_USE_AITER")


def parse_sparse_backends(regime: dict | None, log_lines: list[str] | None, *, framework: str = "vllm",
                          tables_root: str = "") -> dict:
    """The sparse backends of a deployment: ``{indexer_raw, indexer_impl, indexer_table, sparse_attn_raw,
    sparse_attn_impl, sparse_attn_table}`` from the regime (``indexer_backend`` / ``sparse_attn_backend``, or
    SGLang's ``attention_backend`` / ``decode_attention_backend``) and the server log (SPARSE_LOG_PATTERNS).
    Unknown or table-less names stay raw with a None table (nothing is guessed)."""
    regime = regime or {}
    fw = framework or "vllm"
    out = {"indexer_raw": None, "indexer_impl": None, "indexer_table": None,
           "sparse_attn_raw": None, "sparse_attn_impl": None, "sparse_attn_table": None}
    for line in log_lines or []:
        for pat, idx, att, grp in SPARSE_LOG_PATTERNS.get(fw, ()):
            m = re.search(pat, line)
            if not m:
                continue
            word = m.group(grp) if grp else None
            if idx and out["indexer_raw"] is None:
                out["indexer_raw"], out["indexer_impl"] = idx, word
            if att and out["sparse_attn_raw"] is None:
                out["sparse_attn_raw"], out["sparse_attn_impl"] = att, word
    if fw == "sglang":
        engine = regime.get("engine") if isinstance(regime.get("engine"), dict) else {}
        arg = next((str(v) for v in (regime.get("decode_attention_backend"), engine.get("decode_attention_backend"),
                                     regime.get("attention_backend"), engine.get("attention_backend")) if v), "")
        if arg in SGLANG_SPARSE_ATTN_ARGS:
            out["indexer_raw"] = out["indexer_raw"] or SGLANG_SPARSE_ATTN_ARGS[arg]
            out["sparse_attn_raw"] = out["sparse_attn_raw"] or SGLANG_SPARSE_ATTN_ARGS[arg]
    out["indexer_raw"] = (regime.get("indexer_backend") or "").strip() or out["indexer_raw"]
    out["sparse_attn_raw"] = (regime.get("sparse_attn_backend") or "").strip() or out["sparse_attn_raw"]
    for raw, table, amap in (("indexer_raw", "indexer_table", SPARSE_INDEXER_TO_TABLE),
                             ("sparse_attn_raw", "sparse_attn_table", SPARSE_ATTN_TO_TABLE)):
        t = (amap.get(fw) or {}).get(out[raw]) if out[raw] else None
        if t and tables_root and not table_exists(fw, t, tables_root):
            t = None
        out[table] = t
    return out
# Attention backends whose tables ship but whose deploy_map rules are not written yet (none now):
# parse_backends maps them, lint_recipes does not check them until they move up.
ATTN_BACKEND_TO_TABLE_PENDING_DEPLOY = {}
# Server-log lines that name the attention backend, strongest first: a model's own override
# ("Using X for attention."), the platform's selection (vllm/platforms/rocm.py get_attn_backend_cls:
# "--attention-backend" / "out of potential backends" / "Overriding with"), and impl-specific lines.
ATTN_LOG_PATTERNS = (
    (r"Using\s+(\w+)\s+for attention\b", None),
    (r"Using\s+(\w+)\s+backend\s+\(selected via --attention-backend\)", None),
    (r"Using\s+(\w+)\s+backend\s+out of potential backends", None),
    (r"Overriding with\s+(\w+)\s+out of potential backends", None),
    (r"Using aiter unified attention for RocmAiterUnifiedAttentionImpl", "ROCM_AITER_UNIFIED_ATTN"),
)


def parse_attn_backend(log_lines):
    """``(name, candidates)``: the attention backend the server log names, and every distinct name it
    names in selection lines. The first pattern of :data:`ATTN_LOG_PATTERNS` that matches wins; within
    a pattern, two different names (layers on different backends) are ambiguous and give None."""
    blob = "\n".join(log_lines or [])
    seen = []
    chosen = None
    for pat, fixed in ATTN_LOG_PATTERNS:
        names = [fixed] if fixed and re.search(pat, blob) else re.findall(pat, blob) if not fixed else []
        names = [n for n in names if n]
        for n in names:
            if n not in seen:
                seen.append(n)
        if names and chosen is None:
            distinct = sorted(set(names))
            chosen = distinct[0] if len(distinct) == 1 else False
    return (chosen or None), seen

AR_LOG_TO_NAME = {
    "AITER_CUSTOM": "aiter_custom",
    "QUICK_REDUCE": "quick_reduce",
    "CUSTOM": "vllm_custom",
    "PYNCCL": "rccl",
    "NCCL": "rccl",
    "RCCL": "rccl",
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def boundary_hit(role: str, boundaries) -> bool:
    aliases = BOUNDARY_ALIASES.get(role, (role,))
    bset = {_norm(b) for b in boundaries}
    return any(_norm(a) in bset for a in aliases)


def _names_match_prefix(names, prefix: str) -> list[str]:
    """Return weight names that equal prefix, start with prefix+'.', or start with prefix+'|' (deep)."""
    hit = []
    for n in names:
        if n == prefix or n.startswith(prefix + ".") or n.startswith(prefix + "|") or n.startswith(prefix + ".weight"):
            hit.append(n)
        # allow prefix that already includes .weight
        elif prefix.endswith(".weight") and n == prefix:
            hit.append(n)
    return hit


def weight_hits(role: str, names) -> list[str]:
    aliases = WEIGHT_ALIASES.get(role, (role,))
    hits = []
    for pref in aliases:
        hits.extend(_names_match_prefix(names, pref))
    # de-dupe preserve order
    seen, out = set(), []
    for h in hits:
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def has_weight(role: str, names) -> bool:
    return bool(weight_hits(role, names))


def resolve_weight(role: str, names, *, prefer_suffix=".weight") -> str | None:
    hits = weight_hits(role, names)
    if not hits:
        return None
    for h in hits:
        if h.endswith(prefer_suffix):
            return h
    return hits[0]


def expand_weight_list(roles_or_names, names) -> list[str]:
    """Map recipe weight roles to concrete names present on the layer; keep unknowns as-is for the agent."""
    out = []
    for item in roles_or_names or []:
        if item in WEIGHT_ALIASES or item in (
            "self_attn.qkv_proj.weight", "self_attn.o_proj.weight", "input_layernorm.weight",
            "post_attention_layernorm.weight", "mlp.gate_up_proj.weight", "mlp.down_proj.weight",
            "mlp.gate.weight", "mlp.gate.e_score_correction_bias",
            "self_attn.rotary_emb.cos_sin_cache", "mlp.gate_proj.weight", "mlp.up_proj.weight",
        ):
            role = item[:-7] if item.endswith(".weight") else item
            if item.endswith(".e_score_correction_bias"):
                # keep bias lookup special; a router without one (softmax top-k, Qwen3-MoE) reads no bias
                cand = [n for n in names if n.endswith("e_score_correction_bias") or n.endswith("corr_bias")]
                out.extend(cand if cand or not names else [])
                continue
            if item.endswith("cos_sin_cache"):
                cand = [n for n in names if "cos_sin_cache" in n or n.endswith("inv_freq")]
                out.extend(cand or [item])
                continue
            resolved = resolve_weight(role, names)
            if not resolved and names and item not in names:
                # T6c: the item names the tensor in one alias's naming (``mlp.gate.weight``); another
                # alias of the same role may hold it (``ffn.gate.weight``). Only items absent as written.
                resolved = alias_name(item, names)
            if resolved:
                # if recipe asked for .weight, prefer that leaf
                if item.endswith(".weight") and not resolved.endswith(".weight"):
                    w = resolved if resolved.endswith(".weight") else resolved + ".weight"
                    out.append(w if w in names or resolved in names else resolved)
                else:
                    out.append(resolved)
            else:
                out.append(item)
        else:
            # T6c: a tensor named under one alias of a role, absent as written, found under another
            # alias of that role (``mlp.shared_experts.down_proj.weight_scale_inv`` ->
            # ``ffn.shared_experts.down_proj.weight_scale_inv``); else kept as written for the agent
            out.append((alias_name(item, names) if isinstance(item, str) and names and item not in names else None) or item)
    # unique
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def alias_name(item: str, names) -> str | None:
    """``item`` (``<alias>.<rest>`` for some alias of a :data:`WEIGHT_ALIASES` role) as the layer names
    it: ``<other alias of the same role>.<rest>`` when exactly that name is in ``names``. Roles and aliases
    are tried in table order; None when no alias of any role gives a present name."""
    have = set(names or [])
    for aliases in WEIGHT_ALIASES.values():
        for a in aliases:
            base = a[:-7] if a.endswith(".weight") else a
            if not item.startswith(base + "."):
                continue
            rest = item[len(base) + 1:]
            for b in aliases:
                bb = b[:-7] if b.endswith(".weight") else b
                if bb != base and f"{bb}.{rest}" in have:
                    return f"{bb}.{rest}"
    return None


def table_exists(framework: str, table_id: str, tables_root: str) -> bool:
    return bool(table_id) and os.path.isfile(os.path.join(tables_root, framework, f"{table_id}.json"))


def parse_backends(regime: dict | None, log_lines: list[str] | None, *, framework: str = "vllm",
                   tables_root: str = "", sparse_lines: list[str] | None = None,
                   moe_raw_override: str | None = None, prepare_finalize_override: str | None = None) -> dict:
    """Strict backend identity. Missing → None (caller must not invent aiter / TRITON defaults).

    I4 (additive): the sparse backends (:func:`parse_sparse_backends`) over ``log_lines`` plus
    ``sparse_lines`` (server-log lines the MoE / attention / all-reduce parsing does not read).

    W2 (additive): ``moe_raw_override`` is the run-local re-identified MoE backend (``C/run_aliases.json``
    ``moe_raw``, contract_identify); it is taken only when the regime and the log name no MoE table (a
    recorded name that maps to a table always wins), and the result then also carries ``moe_source:
    "run_aliases"``; ``prepare_finalize_override`` (``C/run_aliases.json`` ``moe_prepare_finalize``: the class the
    framework logged at INFO during this contract's own model load) is taken only when the log lines name none.
    None (the default): the result is exactly as before."""
    regime = regime or {}
    blob = "\n".join(log_lines or [])
    env = (regime.get("env") or {}) if isinstance(regime.get("env"), dict) else {}

    # --- MoE ---
    moe_raw = regime.get("moe_backend") or regime.get("moe") or ""
    if not moe_raw:
        m = re.search(r"'([^']+)'\s+Mxfp4 MoE backend", blob, re.I)
        if m:
            moe_raw = m.group(1)
        else:
            m = re.search(r"Using\s+'?([\w_]+)'?\s+Mxfp4 MoE", blob, re.I)
            if m:
                moe_raw = m.group(1)
            else:
                m = re.search(r"Using\s+'?(.+?)'?\s+(Fp8|Unquantized)\s+MoE backend", blob)
                if m:
                    moe_raw = f"{m.group(1).strip()}:{m.group(2)}"
    moe_table = MOE_BACKEND_TO_TABLE.get(moe_raw) or MOE_BACKEND_TO_TABLE.get(str(moe_raw).lower())
    if moe_table and tables_root and not table_exists(framework, moe_table, tables_root):
        moe_table = None
    moe_source = None
    if moe_raw_override and not moe_table:
        o_table = MOE_BACKEND_TO_TABLE.get(moe_raw_override)
        if o_table and (not tables_root or table_exists(framework, o_table, tables_root)):
            moe_raw, moe_table, moe_source = moe_raw_override, o_table, "run_aliases"

    # --- Attention ---
    # regime["attn_backend"] (Freeze) wins over the log; the log's strongest line otherwise. Two
    # different backends on lines of the same strength stay unresolved (attn_candidates lists them).
    attn_raw, attn_candidates = parse_attn_backend(log_lines)
    attn_raw = (regime.get("attn_backend") or regime.get("attention_backend") or "").strip() or attn_raw
    attn_map = dict(ATTN_BACKEND_TO_TABLE, **ATTN_BACKEND_TO_TABLE_PENDING_DEPLOY)
    attn_table = attn_map.get(attn_raw) if attn_raw else None
    if attn_table and tables_root and not table_exists(framework, attn_table, tables_root):
        # keep raw name for the agent; no table → no silent substitute
        attn_table = None

    # --- All-reduce ---
    # Log line lists *dispatch candidates* (first whose size gate admits the message runs).
    # That is NOT the selected backend for a given numel — callers must resolve via
    # backend_table tp_all_reduce with gfx/numel/use_aiter/qr_*. Prefer regime if present.
    ar_regime = (regime.get("ar_backend") or regime.get("all_reduce_backend") or "").strip() or None
    ar_log_first = None
    m = re.search(r"Using\s+\[([^\]]+)\].*all-reduce backends.*group 'tp", blob, re.I | re.S)
    if m:
        parts = re.findall(r"'([^']+)'|([A-Z][A-Z0-9_]*)", m.group(1))
        tokens = [a or b for a, b in parts]
        for tok in tokens:
            if tok in AR_LOG_TO_NAME:
                ar_log_first = AR_LOG_TO_NAME[tok]
                break
    use_aiter = str(env.get("VLLM_ROCM_USE_AITER", "")).lower() in ("1", "true")
    # OT-A3: the modular MoE kernel's prepare / finalize class the server logged ("Using <X>PrepareAndFinalize<Y>",
    # vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:2294-2304); None when no such line was logged
    pf = re.search(r"Using\s+(\w*PrepareAndFinalize\w*)", blob)

    sparse = parse_sparse_backends(regime, list(log_lines or []) + list(sparse_lines or []),
                                   framework=framework, tables_root=tables_root)
    out = {
        **sparse,
        "moe_raw": moe_raw or None,
        "moe_table": moe_table,
        "moe_prepare_finalize": pf.group(1) if pf else (prepare_finalize_override or None),
        "attn_raw": attn_raw,
        "attn_table": attn_table,
        "attn_candidates": attn_candidates,
        "ar_regime": ar_regime,
        "ar_log_first": ar_log_first,
        # backward-compat: do not treat log-first as selected; keep field for tests as log peek
        "ar_raw": ar_regime or ar_log_first,
        "use_aiter": use_aiter,
        "unresolved": [k for k, v in (
            ("moe", moe_raw and not moe_table),
            ("attn", (attn_raw and not attn_table) or (not attn_raw and len(attn_candidates) > 1)),
        ) if v],
    }
    if moe_source:
        out["moe_source"] = moe_source
    return out


def boundary_call_count(role: str, boundary_calls) -> int | None:
    """How many times the captured boundary of ``role`` (its aliases, :data:`BOUNDARY_ALIASES`) ran in the
    first captured step (``boundary_calls``: {captured name: calls}, ``contract_draft`` fact from
    ``reference_io/rank0.json``). None when the counts were not recorded or no captured name is the role."""
    if not isinstance(boundary_calls, dict):
        return None
    want = {_norm(a) for a in BOUNDARY_ALIASES.get(role, (role,))}
    hits = [int(n) for b, n in boundary_calls.items() if _norm(b) in want and isinstance(n, int)]
    return sum(hits) if hits else None


def recipe_match_reason(recipe: dict, *, boundaries, names, boundary_calls=None, when=None) -> str:
    """Empty string if match; else why not.

    T6c optional keys: ``require_boundary_calls`` ``{role: n}`` (the role's captured boundary ran exactly
    n times in a step; counts not recorded = no match), and ``require_facts`` / ``forbid_facts`` (recipe
    ``when`` expressions, evaluated by ``when(expr) -> bool``; without an evaluator = no match)."""
    m = recipe.get("match") or {}
    for b in m.get("require_boundaries") or []:
        if not boundary_hit(b, boundaries):
            return f"missing boundary role {b}"
    for role, n in (m.get("require_boundary_calls") or {}).items():
        got = boundary_call_count(role, boundary_calls)
        if got is None:
            return f"boundary call count of role {role} not recorded"
        if got != int(n):
            return f"boundary role {role} called {got} times per step (recipe needs {n})"
    for expr in m.get("require_facts") or []:
        if when is None or not when(expr):
            return f"fact {expr!r} does not hold"
    for expr in m.get("forbid_facts") or []:
        if when is None or when(expr):
            return f"forbidden fact {expr!r} holds"
    for role in m.get("require_weight_roles") or m.get("require_weight_prefixes") or []:
        # require_weight_prefixes kept as alias for roles
        if not has_weight(role, names):
            return f"missing weight role {role}"
    # any-of groups: require_one_of_weight_roles: [["a","b"], ...] means each group needs ≥1 hit
    for group in m.get("require_one_of_weight_roles") or []:
        if not any(has_weight(r, names) for r in group):
            return f"missing one of weight roles {group}"
    for role in m.get("forbid_weight_roles") or m.get("forbid_weight_prefixes") or []:
        if has_weight(role, names):
            return f"forbidden weight role {role} present"
    for b in m.get("forbid_boundaries") or []:
        if boundary_hit(b, boundaries):
            return f"forbidden boundary {b}"
    return ""
