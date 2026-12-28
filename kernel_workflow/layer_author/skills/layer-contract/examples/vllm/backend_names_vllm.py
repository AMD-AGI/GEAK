#!/usr/bin/env python3
"""EXAMPLE (MKSLIM WP-D2b): vLLM backend names / server-log lines -> knowledge/backends/vllm tables, moved verbatim
out of tools/contract_aliases.py (which loads them under the same names and runs the neutral parsers over them).

Written for vLLM 0.32.1rc1.dev602+g5d35ce393 and 0.34.1rc1.dev173+g5aea30579 (MKE2E T13/T16/T19 and T03/T11; cited
sources read at f09d5e30c). For another build: grep the installed vLLM for the log line / get_name() each entry cites
(``source_roots`` of ``contract_tool.py inspect``), update the regex or name, set WRITTEN_FOR, and check the draft's
``backends`` record against the task's server log (references/framework_internals.md).
"""
import re

WRITTEN_FOR = {"vllm": "0.32.1rc1.dev602+g5d35ce393, 0.34.1rc1.dev173+g5aea30579 (sources f09d5e30c)"}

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
        # torch.ops.vllm.rocm_aiter_sparse_attn_indexer (SparseAttnIndexer.forward_hip), the per-token DSA
        # indexer; identified by the paged-MQA logits line it logs (SPARSE_LOG_PATTERNS)
        "rocm_aiter_sparse_attn_indexer": "rocm_aiter_sparse_indexer",
        # MiniMaxM3IndexerBackend.get_name(): its impl is read off "indexer: selected <impl>"
        "MINIMAX_M3_SPARSE_INDEXER": "MINIMAX_M3_SPARSE_INDEXER",
}
SPARSE_ATTN_TO_TABLE = {"ROCM_AITER_MLA_SPARSE": "ROCM_AITER_MLA_SPARSE", "MINIMAX_M3_SPARSE": "MINIMAX_M3_SPARSE"}
# Attention backend classes a layer hard-wires in its constructor (``attn_backend=<Class>``, read off the model
# source by contract_draft: vllm/models/deepseek_v32/amd/rocm.py:39-49) -> the backend's get_name(), for
# backends that log no selection line.
SPARSE_ATTN_BACKEND_CLASSES = {"ROCMAiterMLASparseBackend": "ROCM_AITER_MLA_SPARSE"}
# Server-log lines of sparse backends: (regex, indexer name or None, sparse-attention name or None, the group
# holding the impl word or 0). Each line is logged once per process (logger.info_once / logger.info).
SPARSE_LOG_PATTERNS = (
    # vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:816 (rocm_fp8_paged_mqa_logits, only called by
    # rocm_aiter_sparse_attn_indexer): the module name is the logits kernel's
    (r"Using AITER paged-MQA logits from ([\w.]*\w)", "rocm_aiter_sparse_attn_indexer", None, 1),
    # vllm/models/minimax_m3/common/indexer.py:529-535, :568-574; amd/indexer_msa.py:866-873
    (r"indexer: selected (Triton CP|Triton|MSA)\b", "MINIMAX_M3_SPARSE_INDEXER", None, 1),
    # vllm/models/minimax_m3/common/sparse_attention.py:563-571
    (r"sparse attention selected (\w+) \(kv_cache_dtype", None, "MINIMAX_M3_SPARSE", 1),
)
# A substring of every line SPARSE_LOG_PATTERNS can match (contract_draft keeps those lines of server.log).
SPARSE_LOG_HINTS = ("paged-MQA logits", "indexer: selected", "sparse attention selected")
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
AR_LOG_TO_NAME = {
    "AITER_CUSTOM": "aiter_custom",
    "QUICK_REDUCE": "quick_reduce",
    "CUSTOM": "vllm_custom",
    "PYNCCL": "rccl",
    "NCCL": "rccl",
    "RCCL": "rccl",
}

# The MoE backend line of the server log, strongest first: (regex, re flags); one group -> that name, two groups ->
# "<g1>:<g2>" (vllm/model_executor/layers/fused_moe/oracle/fp8.py:419-424, oracle/unquantized.py:263-268, mxfp4.py)
MOE_LOG_PATTERNS = (
    (r"'([^']+)'\s+Mxfp4 MoE backend", re.I),
    (r"Using\s+'?([\w_]+)'?\s+Mxfp4 MoE", re.I),
    (r"Using\s+'?(.+?)'?\s+(Fp8|Unquantized)\s+MoE backend", 0),
)
# The TP all-reduce dispatch candidates line (group 1: the bracketed list; tokens through AR_LOG_TO_NAME)
AR_LOG_PATTERN = (r"Using\s+\[([^\]]+)\].*all-reduce backends.*group 'tp", re.I | re.S)
# OT-A3: the modular MoE kernel's prepare / finalize class ("Using <X>PrepareAndFinalize<Y>",
# vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:2294-2304)
PREPARE_FINALIZE_PATTERN = r"Using\s+(\w*PrepareAndFinalize\w*)"
# the env switch of the deployment that turns the aiter paths on (meta.regime.env)
USE_AITER_ENV = "VLLM_ROCM_USE_AITER"
# W8: the TP all-reduce table and the env vars that choose the all-reduce path or its numerics (notes/u_w4_ar.md A4;
# contract_fit compares a run-local all-reduce probe's env with the task's on these, unset = the default here)
AR_TABLE = "vllm/tp_all_reduce"
AR_ENV_PREFIXES = ("VLLM_ROCM_USE_AITER", "VLLM_ROCM_QUICK_REDUCE", "VLLM_USE_NCCL_SYMM_MEM", "VLLM_CUSTOM_ALLREDUCE",
                   "VLLM_BATCH_INVARIANT", "AITER_CUSTOM_AR", "AITER_CUSTOM_AG", "AITER_CUSTOM_RS", "AITER_FLY_AR")
AR_ENV_DEFAULTS = {"VLLM_ROCM_USE_AITER": "0", "VLLM_ROCM_USE_AITER_CUSTOM_AR": "1",
                   "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "NONE", "AITER_CUSTOM_AR_DISABLE_LAMPORT": "0",
                   "AITER_FLY_AR": "0"}

# --- model-source names (MKSLIM3 WP-T2, moved from tools/model_source.py / contract_draft.py) --------------------
# the calls model_source.read records (keywords / positional arguments, imports followed)
MODEL_CALLS = ("FusedMoE", "FusedMoEFactory", "SharedFusedMoE", "GateLinear", "ReplicatedLinear",
               "get_rope", "Attention", "RMSNorm", "GemmaRMSNorm",
               # OT-A1: the clamped SwiGLU's alpha / beta (keywords or positional arguments;
               # vllm/model_executor/layers/activation.py:222-226)
               "SiluAndMulWithClamp",
               # MLA attention modules: the softmax scale is their 3rd positional argument / ``scale=``
               # (vllm/model_executor/layers/mla.py:44-56, attention/mla_attention.py MLAAttention)
               "MultiHeadLatentAttentionWrapper", "MLAAttention")
MLA_CALLS = ("MultiHeadLatentAttentionWrapper", "MLAAttention")
# the MoE constructors (FusedMoE defaults: routed_scaling_factor 1.0, apply_routed_scale_to_output False,
# vllm/model_executor/layers/fused_moe/layer.py:111, 136)
MOE_CALLS = ("FusedMoE", "FusedMoEFactory", "SharedFusedMoE")
ROPE_CALLS = ("get_rope",)                       # is_neox_style=
NORM_CALLS = ("RMSNorm", "GemmaRMSNorm")         # eps=
# the plain RMSNorm (x * rsqrt(mean(x^2) + eps) * w): its class and the module suffix that defines it
# (vllm/model_executor/layers/layernorm.py)
PLAIN_RMSNORM = ("RMSNorm", "layernorm")
# the compile decorators of a model module (vllm/compilation/decorators.py) -> model_source.compile_scope
COMPILE_DECORATORS = {"support_torch_compile": "compiled", "ignore_torch_compile": "ignored"}
# contract_identify: record-only sparse naming drift searched in the framework source (``pattern``; ``expect``: the
# file the workflow's citation points at; ``knowledge``: where the workflow cites the old name)
SPARSE_ALIAS_PROBES = (
    {"name": "wk_weights_proj assignment",
     "pattern": r"\b(?:self|indexer)\.wk_weights_proj\b\s*(?::[^=\n]*)?=(?!=)",
     "expect": "deepseek_v32/attention.py",
     "knowledge": "contract_aliases.WEIGHT_ALIASES['self_attn.index_k_proj'] (self_attn.indexer.wk_weights_proj)"},
)
# contract_stage inspect: the server-log lines listed as backend selections. vLLM logs the attention backend either as
# "Using X backend ..." or, when the platform drops incompatible ones, as "Found incompatible backend(s) [...].
# Overriding with X out of potential backends" (ROCm, T2 Qwen3).
INSPECT_BACKEND_LINES = (r"Using .*(backend|for attention|Experts|MoE)", r"Overriding with \w+ out of potential backends")
