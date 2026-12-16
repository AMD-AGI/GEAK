"""Desc shim (W1, ``mk.desc/1``, second slice): vLLM DeepSeek-V4 compressed-sparse-attention MoE decoder layer
(``deepseek_v4.csa_moe``).

The only kernel-side code that knows vLLM objects (see ``shims/sglang/mimo_v2_full_moe.py`` for the contract of a
desc shim). Vendored as ``kernel_src/mk_shims/vllm/deepseek_v4_csa_moe.py``; importing it imports nothing of
vLLM / torch / aiter / the runtime. Five caches per layer (notes/u_w1_dsv4_kv.md §2), each a module with
``kv_cache`` (``[pages, entries, record]``) and ``prefix`` (its key in ``get_forward_context().attn_metadata``):

| role | module (on ``layer.attn``) | fmt | entries / page | block size (tokens / page) |
|---|---|---|---|---|
| ``swa`` | ``swa_cache_layer`` | ``fp8_ds_mla_584`` (576 data + 8 scale B) | ``shape[1]`` (64) | entries |
| ``compressed`` | the attention itself | ``fp8_ds_mla_584`` | ``shape[1]`` (64) | entries x ``compress_ratio`` (256) |
| ``idx_key`` | ``indexer.k_cache`` | ``idx_fp8_132`` (128 + fp32 scale) | ``shape[1]`` (64) | entries x its ``compress_ratio`` |
| ``state`` | ``compressor.state_cache`` | ``fp32_state`` | ``shape[1]`` (4) | its ``block_size`` |
| ``idx_state`` | ``indexer.compressor.state_cache`` | ``fp32_state`` | ``shape[1]`` (4) | its ``block_size`` |

``page_stride`` / ``page_bytes`` come from ``kv_cache.stride(0)`` (the engine pads pages: 37440 B for a 64 x 584
page). The table's ``fmt`` is the role's record format only for a cache whose dtype is that format's storage (uint8
for the byte records, float32 for the state rows); any other dtype names its own format (``desc.DTYPE_FMT``): vLLM
0.34's ``--kv-cache-dtype fp8_e4m3`` plain per-tensor fp8 rows (``torch.float8_e4m3fn [pages, 64, 512]``) describe
as ``fp8_e4m3``, ``auto`` / bf16 rows as ``bf16`` -- a build that supports ``fp8_ds_mla_584`` refuses them by
format (``supports``), not by a misread record. Index group per role (the metadata of the cache's prefix): ``slot`` = ``slot_mapping`` (int64), ``table`` =
``block_table`` (else ``decode.block_table``: the indexer's decode metadata; int32); ``swa`` also ``extra``
``decode_swa_indices`` / ``decode_swa_lens`` (int32; each only when not None: vLLM leaves them None outside a decode
batch), ``compressed`` ``extra`` ``topk_indices_buffer`` when the attention has one. These replace the old adapter's ``cfg.slot_es / bt_es / swa_slot_es``.

``NATIVE`` is probed from the INSTALLED aiter (never from a version number, never by importing it:
the imported ``aiter`` module in ``sys.modules`` (its ``__path__`` / ``__file__``), else the first ``sys.path`` entry
holding ``aiter/__init__.py`` locates the package -- no ``importlib``: the gate's static rules forbid it in
kernel-side code --, two files are read):

- rounding: ``jit/optCompilerConfig.json`` ``module_custom_all_reduce.flags_extra_hip`` defines
  ``OPUS_FP32_to_BF16_DEFAULT`` -> its default mode (5 / 0 / 3 = RNE; 1 / 2 = truncate; aiter 0.1.29.post1 builds
  with 5) else opus's own default 2 = truncate on gfx942 (aiter 0.1.26);
- order: ``dist/device_communicators/custom_all_reduce.py`` has the FlyDSL one-shot / Lamport paths
  (``_should_fly_oneshot`` or ``lamport``) -> every decode path sums in rank order (``rank_asc``), else the decode
  LL kernel's ``self_first`` (TP4, width <= 7);
- the old build {trunc, self_first} matches the measured KN fact; the new {rne, rank_asc} is
  ``verified: false`` -- source read only, unverified until the W4 GPU probe (``$R/w4/probe_ar_round.py``).
  No aiter / unreadable files -> ``{"ar": {}}`` (no declaration: the guard refuses a build that declares a rounding).
"""

import json
import os
import re

FRAMEWORK = "vllm"
FAMILY = "deepseek_v4.csa_moe"
TARGET = "vllm.models.deepseek_v4.amd.model:DeepseekV4DecoderLayer"
KIND = "csa_moe"
VERSIONS = {
    "versions": ["0.32.1rc1.dev602+g5d35ce393.rocm100", "0.34.1rc1.dev173+g5aea30579.rocm100"],
    "src_commits": {"0.32.1rc1.dev602+g5d35ce393.rocm100": "f09d5e30c35862c19a17dd1706147d29d1f7c4f4",
                    "0.34.1rc1.dev173+g5aea30579.rocm100": "5aea30579ad672c3c35be43112b7a1f7b293a09e"},
    "images": {"0.32.1rc1.dev602+g5d35ce393.rocm100": "vllm/vllm-openai-rocm:v0.32.1rc1-0c030ba9",
               "0.34.1rc1.dev173+g5aea30579.rocm100":
                   "vllm/vllm-openai-rocm:nightly-rocm100-5aea30579ad672c3c35be43112b7a1f7b293a09e"},
}
# role -> (module path on layer.attn ("" = the attention), fmt, block size rule)
CACHES = {
    "swa": ("swa_cache_layer", "fp8_ds_mla_584", "entries"),
    "compressed": ("", "fp8_ds_mla_584", "ratio"),
    "idx_key": ("indexer.k_cache", "idx_fp8_132", "ratio"),
    "state": ("compressor.state_cache", "fp32_state", "block_size"),
    "idx_state": ("indexer.compressor.state_cache", "fp32_state", "block_size"),
}
# role -> the guard's tensor key (``tensors``; kernel_src/mk_guard.json ``tensors``: the cache's module path from the
# layer, as the E1 adapter keys them); desc_shims.caches_spec reads the build's tensor specs under these keys
TENSOR_KEYS = {"swa": "attn.swa_cache_layer", "compressed": "attn", "idx_key": "attn.indexer.k_cache",
               "state": "attn.compressor.state_cache", "idx_state": "attn.indexer.compressor.state_cache"}
DESC_READS = {
    "vllm.forward_context": ["get_forward_context", "ForwardContext.attn_metadata"],
    "vllm.distributed.parallel_state": ["get_tensor_model_parallel_world_size"],
    "vllm.models.deepseek_v4.attention": [
        "DeepseekV4Attention.swa_cache_layer", "DeepseekV4Attention.kv_cache", "DeepseekV4Attention.prefix",
        "DeepseekV4Attention.compress_ratio", "DeepseekV4Attention.compressor", "DeepseekV4Attention.indexer",
        "DeepseekV4Attention.topk_indices_buffer", "DeepseekV4Indexer.k_cache", "DeepseekV4Indexer.compressor",
        "DeepseekV4IndexerCache.kv_cache", "DeepseekV4IndexerCache.prefix", "DeepseekV4IndexerCache.compress_ratio"],
    "vllm.models.deepseek_v4.compressor": [
        "DeepseekCompressor.state_cache", "CompressorStateCache.kv_cache", "CompressorStateCache.prefix",
        "CompressorStateCache.block_size", "CompressorMetadata.block_table", "CompressorMetadata.slot_mapping"],
    "vllm.models.deepseek_v4.sparse_mla": ["DeepseekV4FlashMLAMetadata.block_table",
                                           "DeepseekV4FlashMLAMetadata.slot_mapping"],
    "vllm.v1.attention.backends.mla.sparse_swa": [
        "DeepseekV4SWACache.kv_cache", "DeepseekV4SWACache.prefix", "DeepseekSparseSWAMetadata.slot_mapping",
        "DeepseekSparseSWAMetadata.block_table", "DeepseekSparseSWAMetadata.num_decode_tokens",
        "DeepseekSparseSWAMetadata.decode_swa_indices", "DeepseekSparseSWAMetadata.decode_swa_lens"],
    "vllm.v1.attention.backends.mla.indexer": ["DeepseekV32IndexerMetadata.slot_mapping",
                                               "DeepseekV32IndexerMetadata.decode",
                                               "DeepSeekV32IndexerDecodeMetadata.block_table"],
}
AR_RNE_MODES = (0, 3, 5)        # opus fp32_to_bf16 modes that round to nearest even (opus.hpp)
AR_TRUNC_MODES = (1, 2)
_OPUS_FLAG = re.compile(r"OPUS_FP32_to_BF16_DEFAULT\W[^\n]*?(\d+)\s*\)?\s*\}?['\"]?\s*$")


def _aiter_root():
    """The installed aiter package dir, located without importing it (and without ``importlib``, which the gate's
    static rules forbid in kernel-side code): the already-imported ``aiter`` module's ``__path__`` / ``__file__``
    when ``sys.modules`` has it (vLLM imports aiter on ROCm; this also covers editable installs, meta-path finders and
    namespace packages), else the first ``sys.path`` entry holding ``aiter/__init__.py`` (what the import system finds
    for a regular package; aiter is a plain site-packages install in both vLLM images). A deleted cwd only skips the
    ``""`` entry."""
    import sys
    m = sys.modules.get("aiter")
    if m is not None:
        for d in list(getattr(m, "__path__", None) or []):
            if isinstance(d, str) and os.path.isdir(d):
                return d
        f = getattr(m, "__file__", None)
        if isinstance(f, str) and os.path.isfile(f):
            return os.path.dirname(f)
    for d in sys.path:
        if not d:
            try:
                d = os.getcwd()
            except OSError:
                continue
        p = os.path.join(d, "aiter")
        if os.path.isfile(os.path.join(p, "__init__.py")):
            return p
    return None


def native(aiter_root=None):
    """``{"ar": {round, order, source, verified}}`` of the installed aiter custom all-reduce (capability probes of
    its build config and python layer; see the module doc). ``aiter_root``: the aiter package dir (default: the
    installed one, located without importing it)."""
    root = aiter_root or _aiter_root()
    if not root:
        return {"ar": {}}
    try:
        with open(os.path.join(root, "jit", "optCompilerConfig.json")) as fh:
            cfg = json.load(fh)
        flags = (cfg.get("module_custom_all_reduce") or {}).get("flags_extra_hip") or []
    except (OSError, ValueError, AttributeError):
        return {"ar": {}}
    mode, why = 2, "no OPUS_FP32_to_BF16_DEFAULT build flag: opus default 2 (truncate on gfx942)"
    for f in flags:
        m = _OPUS_FLAG.search(str(f))
        if m:
            mode, why = int(m.group(1)), f"module_custom_all_reduce flag {f!r}: default mode {m.group(1)}"
    rnd = "rne" if mode in AR_RNE_MODES else "trunc" if mode in AR_TRUNC_MODES else None
    try:
        with open(os.path.join(root, "dist", "device_communicators", "custom_all_reduce.py")) as fh:
            py = fh.read()
    except OSError:
        py = None
    if py is None:
        order, ow = None, "custom_all_reduce.py unreadable"
    elif "_should_fly_oneshot" in py or "lamport" in py.lower():
        order, ow = "rank_asc", "FlyDSL one-shot / Lamport paths present: rank-order sum on every decode path"
    else:
        order, ow = "self_first", "LL / LL128 decode kernels only: self first, then (rank+i)%n"
    ar = {k: v for k, v in (("round", rnd), ("order", order)) if v is not None}
    old = rnd == "trunc" and order == "self_first"
    ar.update(source=f"{why}; {ow} ({root})",
              verified="KN aiter_truncates (measured TP2 gfx942)" if old else False)
    if not old:
        ar["note"] = "source read only: unverified until the W4 GPU probe"
    return {"ar": ar}


NATIVE = native()


def matches(installed):
    """True when ``installed`` (the installed ``vllm`` version string) is one this shim covers (``VERSIONS``)."""
    return isinstance(installed, str) and installed in VERSIONS["versions"]


def _module(attn, path):
    m = attn
    for part in [p for p in path.split(".") if p]:
        m = getattr(m, part)
    return m


def tensors(layer, attn_metadata=None):
    """The guard's tensor dict: ``{"attn" | "attn.<path>": kv_cache}`` of the five caches (the E1 adapter's keys)."""
    a = layer.attn
    return {TENSOR_KEYS[role]: _module(a, p).kv_cache for role, (p, _, _) in CACHES.items()}


def _table(m):
    bt = getattr(m, "block_table", None)
    if bt is None and getattr(m, "decode", None) is not None:
        bt = m.decode.block_table
    return bt


def _fmt(D, t, fmt):
    """The role's record format when ``t``'s dtype is that format's storage, else None (``cache_desc`` then takes the
    format the dtype names: a plain fp8 / bf16 row cache is described as what it is)."""
    return fmt if str(t.dtype) in D.FMTS[fmt]["dtypes"] else None


def describe(layer, attn_metadata=None, width=None, tp_world=None):
    """The ``mk.desc/1`` descriptor of this layer's five caches and their metadata on this call."""
    from mk_runtime import desc as D
    a = layer.attn
    if attn_metadata is None:
        from vllm.forward_context import get_forward_context
        attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        raise TypeError(f"attn_metadata is {type(attn_metadata).__name__}, not a dict keyed by layer prefix")
    caches, index = [], []
    for role, (path, fmt, bs_rule) in CACHES.items():
        mod = _module(a, path)
        t = mod.kv_cache
        epp = int(t.shape[1])
        bs = epp if bs_rule == "entries" else epp * int(mod.compress_ratio) if bs_rule == "ratio" \
            else int(mod.block_size)
        caches.append(D.cache_desc(role, t, fmt=_fmt(D, t, fmt), block_size=bs, entries_per_page=epp))
        md = attn_metadata.get(mod.prefix)
        if md is None:
            raise KeyError(f"attn_metadata has no entry for {role} ({mod.prefix})")
        extra = {}
        if role == "swa":       # optional decode fields (None outside a decode batch / on a path that skips them)
            extra = {n: getattr(md, n, None) for n in ("decode_swa_indices", "decode_swa_lens")}
        elif role == "compressed":
            extra = {"topk_indices_buffer": getattr(a, "topk_indices_buffer", None)}
        extra = {n: t for n, t in extra.items() if t is not None}
        index.append(D.index_desc(role, slot=md.slot_mapping, table=_table(md), extra=extra))
        if role == "swa" and width is None:
            width = int(getattr(md, "num_decode_tokens", 0) or md.slot_mapping.shape[0])
    if tp_world is None:
        from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
        tp_world = int(get_tensor_model_parallel_world_size())
    return D.make(width, tp_world, caches, index, native=NATIVE)
