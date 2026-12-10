"""Desc shim (W1, ``mk.desc/1``): SGLang MiMo-V2 full-attention MoE decoder layer (``mimo_v2.full_moe``).

A *desc shim* is the only kernel-side code that knows framework objects (not to be confused with fw-port's
``scripts/fw_sglang.py`` harness shim): it reads the live K / V token pools, the request table and the batch's
index tensors of one layer and returns the framework-neutral ``mk.desc/1`` descriptor (``mk_runtime/desc.py``) the
kernel is BUILT for (``desc.variant``) and the guard VALIDATES (``guard.admit(..., desc=)``). Vendored into a
kernel_src as ``mk_shims/sglang/mimo_v2_full_moe.py`` (fuse_gate prepare / guard_retrofit --desc), loaded by path
(``desc.load_shim``); importing it imports nothing of SGLang, torch or the runtime (all lazy, inside the functions).

- ``FRAMEWORK`` / ``FAMILY`` / ``TARGET``: the framework, the layer family (``<model module>.<layer kind>``) and the
  class the adapter rebinds (``meta.candidate_bind.target``).
- ``VERSIONS``: the installed SGLang builds this shim was read against and the kernels built on it gated on
  (``importlib.metadata.version("sglang")`` strings) and, per version, the source commit of the image's
  ``/sgl-workspace/sglang`` checkout. ``matches(installed)`` is membership: the guard's framework rule for a desc
  kernel (an untested build = refused + native). The READS below are what a new build must still have before it is
  added (``tests/test_desc_shims.py`` resolves them in every source tree it finds).
- ``NATIVE``: the framework's own numerics this layer's native path has, DECLARED (never used to build): the TP
  all-reduce after o_proj / the deferred FFN sum is aiter's custom all-reduce, aiter 285579b6 in both images (its
  ``module_custom_all_reduce`` builds with no ``OPUS_FP32_to_BF16_DEFAULT`` flag -> opus mode 2 = truncate on gfx942)
  and at decode width 1 x 4096 bf16 on TP4 (numel <= 4*7168) the LL kernel ``ar_ll_gfx9``, which sums self first
  then peers ``(rank+i)%n`` (notes/u_w4_ar.md A1-A3; KN ``sgl_tp_all_reduce.json`` ``aiter_truncates``). The guard
  compares ``ar.round`` (and ``ar.order`` when the build declares one) with mk_guard.json ``numerics``.
- ``describe(layer, forward_batch, width=None, tp_world=None)``: the descriptor. Caches: ``k`` / ``v`` = the pool's
  ``get_key_buffer`` / ``get_value_buffer(layer_id)`` (token-row pools: one token per row = block size 1; the
  format from the buffer dtype, else the pool's logical ``dtype`` for a uint8 store). Index ``kv``: ``slot`` =
  ``forward_batch.out_cache_loc``, ``seq_lens``, ``table`` = ``get_req_to_token_pool().req_to_token`` (its row
  stride is the build parameter ``BT_STRIDE``: 140004 on the 20261115 image, 140001 on 20261126), ``rows`` =
  ``req_pool_indices``. ``width`` default: ``out_cache_loc.shape[0]``; ``tp_world`` default: the TP group's size.
- ``tensors(layer)``: ``{"k_cache", "v_cache", "req_to_token"}`` -- the guard's tensor dict (mk_guard.json
  ``tensors`` keys), the same objects ``describe`` reads.

Capability probing only (no version-number branch): the attention module is found through the attributes the
adapter reads (``self_attn.attn.layer_id``); a missing one raises (the guard turns it into a refusal).
"""

FRAMEWORK = "sglang"
FAMILY = "mimo_v2.full_moe"
TARGET = "sglang.srt.models.mimo_v2:MiMoV2DecoderLayer"
KIND = "full_moe"
VERSIONS = {
    "versions": ["0.5.23.dev20261115+gd33d81fa9a", "0.5.23.dev20261126+g512127045d"],
    "src_commits": {"0.5.23.dev20261115+gd33d81fa9a": "22e1cb6d98476a936dad7e7e336b0d59f5055cbe",
                    "0.5.23.dev20261126+g512127045d": "385262cabbae1ce315ce0576e0219b4e56f29288"},
    "images": {"0.5.23.dev20261115+gd33d81fa9a": "lmsysorg/sglang-rocm:v0.5.23-rocm720-mi30x-20261115",
               "0.5.23.dev20261126+g512127045d": "lmsysorg/sglang-rocm:v0.5.23-rocm720-mi30x-20261126"},
}
NATIVE = {"ar": {"round": "trunc", "order": "self_first",
                 "source": "aiter 285579b6 (both images): module_custom_all_reduce without OPUS_FP32_to_BF16_DEFAULT "
                           "= opus truncate on gfx942; decode TP4 width 1 = ar_ll_gfx9 (self first)",
                 "verified": "source read + KN sgl_tp_all_reduce.json aiter_truncates; GPU probe: W4"}}
# The decode_attention template roles this shim's descriptor fills (fuse_gate prepare / guard_retrofit --desc map
# the template's layout constants onto them: K / V split pools, one index group).
LAYOUT = {"template": "decode_attention", "k": "k", "v": "v", "index": "kv", "block_size": 1}
# Every framework name describe / tensors read (format: scripts/framework_reads.py; resolved from source).
DESC_READS = {
    "sglang.srt.model_executor.forward_context": ["get_token_to_kv_pool", "get_req_to_token_pool"],
    "sglang.srt.mem_cache.memory_pool": ["KVCache.get_key_buffer", "KVCache.get_value_buffer",
                                         "ReqToTokenPool.req_to_token"],
    "sglang.srt.model_executor.forward_batch_info": ["ForwardBatch.req_pool_indices", "ForwardBatch.seq_lens",
                                                     "ForwardBatch.out_cache_loc"],
    "sglang.srt.models.mimo_v2": ["MiMoV2DecoderLayer.self_attn", "MiMoV2Attention.attn"],
    "sglang.srt.layers.radix_attention": ["RadixAttention.layer_id"],
    "sglang.srt.distributed.parallel_state": ["get_tp_group"],
}
TENSORS = ("k_cache", "v_cache", "req_to_token")


def matches(installed):
    """True when ``installed`` (the installed ``sglang`` version string) is one this shim covers (``VERSIONS``)."""
    return isinstance(installed, str) and installed in VERSIONS["versions"]


def _pools():
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool, get_token_to_kv_pool
    return get_token_to_kv_pool(), get_req_to_token_pool()


def tensors(layer, forward_batch=None):
    """The guard's tensor dict: the K / V token pools of this layer and the request table."""
    pool, r2t = _pools()
    lid = int(layer.self_attn.attn.layer_id)
    return {"k_cache": pool.get_key_buffer(lid), "v_cache": pool.get_value_buffer(lid),
            "req_to_token": r2t.req_to_token}


def _fmt(t, pool, D):
    fmt = D.DTYPE_FMT.get(str(t.dtype))
    if fmt is None or fmt in ("int32", "int64"):
        fmt = D.DTYPE_FMT.get(str(getattr(pool, "dtype", None)))   # a uint8 store of the pool's logical dtype
    return fmt


def describe(layer, forward_batch, width=None, tp_world=None):
    """The ``mk.desc/1`` descriptor of this layer's KV layout on this call (metadata only, nothing written)."""
    from mk_runtime import desc as D
    pool, _ = _pools()
    t = tensors(layer)
    if width is None:
        width = int(forward_batch.out_cache_loc.shape[0])
    if tp_world is None:
        from sglang.srt.distributed.parallel_state import get_tp_group
        tp_world = int(get_tp_group().world_size)
    caches = [D.cache_desc("k", t["k_cache"], fmt=_fmt(t["k_cache"], pool, D), block_size=LAYOUT["block_size"]),
              D.cache_desc("v", t["v_cache"], fmt=_fmt(t["v_cache"], pool, D), block_size=LAYOUT["block_size"])]
    index = [D.index_desc("kv", slot=forward_batch.out_cache_loc, seq_lens=forward_batch.seq_lens,
                          table=t["req_to_token"], rows=forward_batch.req_pool_indices)]
    return D.make(width, tp_world, caches, index, native=NATIVE)
