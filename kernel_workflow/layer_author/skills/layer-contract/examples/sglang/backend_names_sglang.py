#!/usr/bin/env python3
"""EXAMPLE (MKSLIM WP-D2b): SGLang sparse-attention backend names / server args / log lines -> knowledge/backends/sglang
tables, moved verbatim out of tools/contract_aliases.py. A name this example does not define (the MoE / attention /
all-reduce log lines) is read from the vLLM example, as the draft always did for SGLang tasks.

Written for SGLang 0.0.0+gca4bedfffa (MKE2E T07, GLM-5.3 DSA) and the MiniMax-M3 SGLang build of the backend table
(sgl_minimax_sparse_hip, source cited there).
"""
WRITTEN_FOR = {"sglang": "0.0.0+gca4bedfffa (T07); MiniMax sparse: knowledge/backends/sglang/sgl_minimax_sparse_hip.json"}

# model-source calls model_source.read records besides the vLLM example's MODEL_CALLS: SGLang MoE blocks pass the
# routing keywords to TopK(...), build the experts through the class get_moe_impl_class() returned
# (``experts_type(...)``); the attention module is RadixAttention
MODEL_CALLS = ("TopK", "experts_type", "RadixAttention")
SPARSE_INDEXER_TO_TABLE = {"dsa": "sgl_dsa", "minimax_sparse": "sgl_minimax_sparse_hip"}
SPARSE_ATTN_TO_TABLE = {"dsa": "sgl_dsa", "minimax_sparse": "sgl_minimax_sparse_hip"}
# Server-log lines of sparse backends: (regex, indexer name or None, sparse-attention name or None, the group
# holding the impl word or 0).
SPARSE_LOG_PATTERNS = (
    # sglang/srt/layers/attention/minimax_sparse_backend.py:357-370
    (r"\[MiniMaxSparse\] Backend initialized \(score_type=[^,]*, main_attn=(\w+)", "minimax_sparse",
     "minimax_sparse", 1),
)
SPARSE_LOG_HINTS = ("[MiniMaxSparse] Backend",)
# Attention-backend server args that are a sparse backend: --attention-backend dsa ('nsa' is its deprecated alias,
# sglang/srt/layers/attention/attention_registry.py:175-206); read from regime decode_attention_backend /
# attention_backend (and their engine copies).
SPARSE_ATTN_ARGS = {"dsa": "dsa", "nsa": "dsa"}
# W8: the TP all-reduce table and the all-reduce env vars of an SGLang deployment (contract_fit, with vLLM's / aiter's)
AR_TABLE = "sglang/sgl_tp_all_reduce"
AR_ENV_PREFIXES = ("SGLANG_USE_AITER_AR", "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE", "SGLANG_USE_1STAGE_ALLREDUCE",
                   "SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "ROCM_QUICK_REDUCE")
# contract_identify: record-only sparse naming drift searched in the framework source (see the vLLM example)
SPARSE_ALIAS_PROBES = (
    {"name": "attention backend nsa",
     "pattern": r"register_attention_backend\(\s*[\"']nsa[\"']|[\"']nsa[\"']\s*:\s*[\"'](\w+)[\"']",
     "expect": "attention_registry.py",
     "knowledge": "examples/sglang/backend_names_sglang.py SPARSE_ATTN_ARGS {'nsa': 'dsa'}; knowledge/backends/sglang/sgl_dsa.json"},
)
# contract_stage inspect: SGLang's server-args log line (moe_backend= / attention_backend=), with the vLLM example's
INSPECT_BACKEND_LINES = (r"moe_backend=|attention_backend=",)
