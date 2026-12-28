"""Framework-neutral aliases and backend→table maps for Contract draft.

Recipes name **roles** (``self_attn``, ``mlp.gate_up_proj``). This module expands each role to the
weight / boundary names used by vLLM, SGLang, and common HuggingFace-style modules, and maps a
Freeze-recorded backend string to a ``knowledge/backends/<fw>/<table>.json`` id when one exists.
Unknown backends stay unresolved (no silent default to aiter / TRITON_ATTN_DIFFKV).
"""

from __future__ import annotations

import os
import re

import frameworks as FW
import fw_examples as FX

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
    # (SGLang DeepSeek-V4 renames the gate's tid2eid to mlp.topk.tid2eid: sglang/srt/models/deepseek_v4.py:4880-4895)
    "mlp.router_hash_table": ("mlp.gate.tid2eid", "ffn.gate.tid2eid", "mlp.topk.tid2eid"),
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
    # ---- D2 (appended; new roles only): SGLang DeepSeek-V4's attention module (sglang/srt/models/deepseek_v4.py
    # MQALayer: the fused q-lora | kv projection wqkv_a, wq_b, the freqs_cis buffer; the compressors' wkv_gate),
    # read by the sglang-only recipe attn_sparse_latent_sgl. No vLLM tensor name starts with these aliases.
    "self_attn.sgl_wqkv_a": ("self_attn.wqkv_a",),
    "self_attn.sgl_wq_b": ("self_attn.wq_b",),
    "self_attn.sgl_freqs_cis": ("self_attn.freqs_cis",),
    "self_attn.sgl_compressor_wkv_gate": ("self_attn.compressor.wkv_gate",),
    "self_attn.sgl_index_compressor_wkv_gate": ("self_attn.indexer.compressor.wkv_gate",),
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


# Backend names / server-log lines -> knowledge/backends/<fw> tables: framework internals, so labelled examples
# (examples/<fw>/backend_names_<fw>.py, tools/fw_examples.py; MKSLIM WP-D2b). Loaded here under their OLD names; a
# framework example without a name reads the default framework's (fw_examples.reading), as the draft always did.
FRAMEWORKS = tuple(FW.REGISTRY)


def _ex(name, default, fw=None):
    return FX.reading(fw, "backend_names", name, default)


MOE_BACKEND_TO_TABLE = _ex("MOE_BACKEND_TO_TABLE", {})
MOE_BACKEND_TO_KNOWLEDGE_TABLE = _ex("MOE_BACKEND_TO_KNOWLEDGE_TABLE", {})
ATTN_BACKEND_TO_TABLE = _ex("ATTN_BACKEND_TO_TABLE", {})
# The attention tables whose op is mla_decode (latent cache), not decode_attention: an MLA layer's attention stage
# requests them through the ``mla_backend_path`` fact (lint_recipes checks each symbolic backend against its tables).
MLA_ATTN_TABLES = _ex("MLA_ATTN_TABLES", ())
LINEAR_ATTN_BACKEND_TO_TABLE = _ex("LINEAR_ATTN_BACKEND_TO_TABLE", {})
# I4: sparse attention (an indexer selects, the attention reads only the selection), per framework
SPARSE_INDEXER_TO_TABLE = {fw: FX.get(fw, "backend_names", "SPARSE_INDEXER_TO_TABLE", {}) for fw in FRAMEWORKS}
SPARSE_ATTN_TO_TABLE = {fw: FX.get(fw, "backend_names", "SPARSE_ATTN_TO_TABLE", {}) for fw in FRAMEWORKS}
SPARSE_ATTN_BACKEND_CLASSES = _ex("SPARSE_ATTN_BACKEND_CLASSES", {})
SPARSE_LOG_PATTERNS = {fw: FX.get(fw, "backend_names", "SPARSE_LOG_PATTERNS", ()) for fw in FRAMEWORKS}
# A substring of every line SPARSE_LOG_PATTERNS can match (contract_draft keeps those lines of server.log).
SPARSE_LOG_HINTS = tuple(h for fw in FRAMEWORKS for h in FX.get(fw, "backend_names", "SPARSE_LOG_HINTS", ()))
ATTN_LOG_PATTERNS = _ex("ATTN_LOG_PATTERNS", ())
AR_LOG_TO_NAME = _ex("AR_LOG_TO_NAME", {})
# Attention backends whose tables ship but whose deploy_map rules are not written yet (none now):
# parse_backends maps them, lint_recipes does not check them until they move up.
ATTN_BACKEND_TO_TABLE_PENDING_DEPLOY = {}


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


def structural_moe_backend(structure: dict | None) -> str | None:
    """The MoE backend name the layer's structure identifies (first entry of
    :data:`MOE_STRUCTURAL_BACKENDS` whose facts are all True), else None."""
    for spec in MOE_STRUCTURAL_BACKENDS:
        if all((structure or {}).get(k) is True for k in spec["requires"]):
            return spec["backend"]
    return None

def parse_sparse_backends(regime: dict | None, log_lines: list[str] | None, *, framework: str = FW.DEFAULT,
                          tables_root: str = "") -> dict:
    """The sparse backends of a deployment: ``{indexer_raw, indexer_impl, indexer_table, sparse_attn_raw,
    sparse_attn_impl, sparse_attn_table}`` from the regime (``indexer_backend`` / ``sparse_attn_backend``, or
    SGLang's ``attention_backend`` / ``decode_attention_backend``) and the server log (SPARSE_LOG_PATTERNS).
    Unknown or table-less names stay raw with a None table (nothing is guessed)."""
    regime = regime or {}
    fw = framework or FW.DEFAULT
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
    sparse_args = FX.get(fw, "backend_names", "SPARSE_ATTN_ARGS", None)    # SGLang: --attention-backend dsa / nsa
    if sparse_args:
        engine = regime.get("engine") if isinstance(regime.get("engine"), dict) else {}
        arg = next((str(v) for v in (regime.get("decode_attention_backend"), engine.get("decode_attention_backend"),
                                     regime.get("attention_backend"), engine.get("attention_backend")) if v), "")
        if arg in sparse_args:
            out["indexer_raw"] = out["indexer_raw"] or sparse_args[arg]
            out["sparse_attn_raw"] = out["sparse_attn_raw"] or sparse_args[arg]
    out["indexer_raw"] = (regime.get("indexer_backend") or "").strip() or out["indexer_raw"]
    out["sparse_attn_raw"] = (regime.get("sparse_attn_backend") or "").strip() or out["sparse_attn_raw"]
    for raw, table, amap in (("indexer_raw", "indexer_table", SPARSE_INDEXER_TO_TABLE),
                             ("sparse_attn_raw", "sparse_attn_table", SPARSE_ATTN_TO_TABLE)):
        t = (amap.get(fw) or {}).get(out[raw]) if out[raw] else None
        if t and tables_root and not table_exists(fw, t, tables_root):
            t = None
        out[table] = t
    return out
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


def parse_backends(regime: dict | None, log_lines: list[str] | None, *, framework: str = FW.DEFAULT,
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
        for pat, flags in _ex("MOE_LOG_PATTERNS", (), framework):    # strongest first
            m = re.search(pat, blob, flags)
            if m:
                g = m.groups()
                moe_raw = g[0] if len(g) == 1 else ":".join(x.strip() for x in g)
                break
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
    ar_pat = _ex("AR_LOG_PATTERN", None, framework)
    m = re.search(ar_pat[0], blob, ar_pat[1]) if ar_pat else None
    if m:
        parts = re.findall(r"'([^']+)'|([A-Z][A-Z0-9_]*)", m.group(1))
        tokens = [a or b for a, b in parts]
        for tok in tokens:
            if tok in AR_LOG_TO_NAME:
                ar_log_first = AR_LOG_TO_NAME[tok]
                break
    ua_env = _ex("USE_AITER_ENV", None, framework)
    use_aiter = str(env.get(ua_env, "")).lower() in ("1", "true") if ua_env else False
    # OT-A3: the modular MoE kernel's prepare / finalize class the server logged; None when no such line was logged
    pf_pat = _ex("PREPARE_FINALIZE_PATTERN", None, framework)
    pf = re.search(pf_pat, blob) if pf_pat else None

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
