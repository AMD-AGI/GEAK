# ported from: kernel_workflow/layer/scripts/fw_sglang_r1.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""SGLang harness fix generation "r1": the worker-side repairs (see ``cases_sglang_r1`` for the generation, the opt-in
and the issue list). Loaded only by ``cases_sglang_r1.install`` in a task that declares the generation; it patches the
task's loaded pinned modules (``fw_sglang``, ``cases_sglang`` and the harness's top ``DecoderCases``) in place.

Interface reads (framework_reads format; every one is probed with getattr and refused / skipped when absent, never
version-checked): ``SGLANG_READS``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os

SCRIPT = "fw_sglang_r1.py"

SGLANG_READS = {
    "sglang.srt.model_executor.model_runner": ["ModelRunner._forward_raw", "ModelRunner.model_config",
                                               ("ModelRunner._maybe_execute_deferred_mamba_cow_and_clear", None)],
    "sglang.srt.configs.model_config": [("ModelConfig.model_is_mrope", None)],
    "sglang.srt.model_executor.forward_batch_info": ["ForwardBatch.mrope_positions",
                                                     ("ForwardBatch.mamba_clear_indices", None)],
    "sglang.srt.mem_cache.memory_pool": [("HybridReqToTokenPool.req_index_to_mamba_index_mapping", None),
                                         ("HybridReqToTokenPool.mamba_allocator", None)],
    "sglang.srt.speculative.spec_utils": [("commit_mamba_states_after_verify", None), ("mambaish_config", None)],
    "sglang.srt.batch_invariant_ops.batch_invariant_ops": [("is_batch_invariant_mode_enabled", None),
                                                           ("enable_batch_invariant_mode", None),
                                                           ("disable_batch_invariant_mode", None)],
    # DS-I6 (layer-only DSv4 pools) / DS-I12 (fused mHC refusal)
    "sglang.srt.models.deepseek_v4": ["make_pp_layers", "_is_cuda", ("DeepseekV4Model.start_layer", None),
                                      ("DeepseekV4Model.end_layer", None),
                                      ("DeepseekV4Model.late_layer_start", None),
                                      ("DeepseekV4Model.engram_layout", None),
                                      ("DeepseekV4Model.hc_pre_from_prev_sublayer", None),
                                      ("DeepseekV4DecoderLayerBase.use_fused_mhc_post_pre", None),
                                      ("DeepseekV4Model.use_fused_mhc_post_pre", None)],
    "sglang.srt.distributed": ["get_pp_indices"],
}


def _cfg_of(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError, TypeError):
        return None


def _layers(mr):
    m = getattr(getattr(mr, "model", None), "model", None)
    return getattr(m, "layers", None)


# ---------------------------------------------------------------------------------------------------------------
# QW-I6: MRoPE (text-only positions [3, T] = positions.repeat(3, 1), as ForwardBatch.init_new builds them)
# ---------------------------------------------------------------------------------------------------------------

MROPE_MARK = "_mk_r1_mrope"


class MropeError(RuntimeError):
    pass


def mrope_on(runner):
    """Whether the worker's model reads ``forward_batch.mrope_positions`` (SGLang ``ModelConfig.model_is_mrope``, and
    the model's own ``is_mrope_enabled`` when it has one; the two must agree)."""
    v = getattr(getattr(runner, "model_config", None), "model_is_mrope", None)
    m = getattr(getattr(runner, "model", None), "is_mrope_enabled", None)
    if v is not None and m is not None and bool(v) != bool(m):
        raise MropeError(f"{SCRIPT}: ModelConfig.model_is_mrope {bool(v)} != model.is_mrope_enabled {bool(m)}")
    return bool(v if v is not None else m)


MROPE_ROW_PAD = 64     # the [3, T] view's row stride is T + pad, never T (SGLang hands the layers a view of its [3, N]
                       # registry buffer: a candidate that assumes contiguous rows must fail here as in deployment)


def expand_positions(p):
    """[T] positions -> [3, T] with SGLang's text-only MRoPE values (``positions.unsqueeze(0).repeat(3, 1)``) in
    SGLang's layout: a ``[:, :T]`` view of a wider [3, T + pad] buffer (row stride != T, as the eager / graph runners'
    ``mrope_positions[:, :num_tokens]``); any other shape unchanged."""
    if p is not None and getattr(p, "ndim", None) == 1:
        t = int(p.shape[0])
        buf = p.new_zeros((3, t + MROPE_ROW_PAD))
        buf[:, :t] = p.unsqueeze(0)
        return buf[:, :t]
    return p


def wrap_layer_mrope(layer):
    """The decoder layer's ``forward`` sees [3, T] positions while its forward pre-hooks (the recorder) and every
    caller keep passing [T]: an instance attribute ``forward`` (``nn.Module.__call__`` runs the pre-hooks first, then
    ``self.forward``). Idempotent."""
    if getattr(layer, MROPE_MARK, False):
        return layer
    inner = layer.forward

    def forward(*a, **k):
        if "positions" in k:
            k = dict(k, positions=expand_positions(k["positions"]))
        elif a:
            a = (expand_positions(a[0]),) + tuple(a[1:])
        return inner(*a, **k)

    forward.__wrapped__ = inner
    layer.forward = forward
    setattr(layer, MROPE_MARK, True)
    return layer


def collapse_positions(p):
    """The recorder's view of a layer's positions: text MRoPE [3, T] (three equal rows) -> [T]; [3, T] with rows
    that differ (real multimodal positions) -> MropeError; anything else unchanged."""
    if p is not None and getattr(p, "ndim", None) == 2 and int(p.shape[0]) == 3:
        if not (bool((p[0] == p[1]).all()) and bool((p[0] == p[2]).all())):
            raise MropeError(f"{SCRIPT}: MRoPE positions with differing rows (multimodal inputs): not a text batch")
        return p[0]
    return p


def patch_split_call(lcs, st):
    """``layer_capture_sglang.split_call`` (resolved at call time by the recorder and the KV-window extra) collapses
    text MRoPE positions to [T] while the worker is an MRoPE one: the reference records [T] positions (what every
    replay / fresh-step rewrite reads); the layer itself is called with [3, T] (``wrap_layer_mrope``). Idempotent."""
    if getattr(lcs.split_call, "__wrapped__", None) is not None:
        return
    orig = lcs.split_call

    def split_call(args, kwargs):
        pos, hidden, fb = orig(args, kwargs)
        if getattr(st, "mrope", False):
            pos = collapse_positions(pos)
        return pos, hidden, fb

    split_call.__wrapped__ = orig
    lcs.split_call = split_call


def install_mrope(runner, layers):
    """``runner._forward_raw`` sets ``forward_batch.mrope_positions`` to SGLang's text MRoPE positions
    (``positions.repeat(3, 1)``; SGLang's eager runner copies them into its [3, N] buffer and the model hands that to
    its layers) and every layer of ``layers`` expands [T] positions itself (``wrap_layer_mrope``: the replay calls the
    layer with the recorded [T]). Idempotent."""
    if not getattr(runner, MROPE_MARK, False):
        raw = runner._forward_raw

        def _forward_raw(fb, *a, **k):
            if getattr(fb, "mrope_positions", None) is not None:
                raise MropeError(f"{SCRIPT}: forward_batch.mrope_positions is already set (the harness builds text "
                                 "batches only)")
            fb.mrope_positions = expand_positions(fb.positions)     # SGLang's text MRoPE positions [3, T]
            return raw(fb, *a, **k)

        _forward_raw.__wrapped__ = raw
        runner._forward_raw = _forward_raw
        setattr(runner, MROPE_MARK, True)
    for lay in layers or ():
        if lay is not None and hasattr(lay, "forward") and type(lay).__name__ != "PPMissingLayer":
            wrap_layer_mrope(lay)


# ---------------------------------------------------------------------------------------------------------------
# QW-I10: SGLang's batch-invariant aten overrides only while the model runs
# ---------------------------------------------------------------------------------------------------------------

BI_MODULE = "sglang.srt.batch_invariant_ops.batch_invariant_ops"
SPEC_UTILS = "sglang.srt.speculative.spec_utils"
FBI_MODULE = "sglang.srt.model_executor.forward_batch_info"
BI_NEED = ("is_batch_invariant_mode_enabled", "enable_batch_invariant_mode", "disable_batch_invariant_mode")


def deterministic_wanted(engine):
    """Whether the deployment runs SGLang's deterministic inference: ``--enable-deterministic-inference``, or
    ``--rl-on-policy-target`` (SGLang's ``handle_deterministic_inference`` turns the former on for it)."""
    e = engine or {}
    return bool(e.get("enable_deterministic_inference")) or e.get("rl_on_policy_target") not in (None, "", False)


class BiScope:
    """``--enable-deterministic-inference`` registers process-global aten kernels (mean / mm / addmm / log_softmax /
    rms_norm / bmm) at worker setup: part of the deployed layer's numerics, but wrong for the harness's own statistics
    (``mean`` of a float64 tensor asserts, of a float32 tensor over all dims returns the SUM). In scope: on only
    inside ``layer()`` (the model / layer calls), off everywhere else. ``want``: the deployed engine's flag."""

    def __init__(self, want, mod=None):
        import importlib
        B = mod
        if B is None:
            try:
                B = importlib.import_module(BI_MODULE)
            except ImportError:
                B = None
        on = bool(B is not None and hasattr(B, BI_NEED[0]) and B.is_batch_invariant_mode_enabled())
        if want and (B is None or not all(hasattr(B, n) for n in BI_NEED)):
            raise RuntimeError(f"{SCRIPT}: the deployment enables deterministic inference but this SGLang has no "
                               f"{BI_MODULE} {list(BI_NEED)}: refused")
        if bool(want) != on:
            raise RuntimeError(f"{SCRIPT}: engine enable_deterministic_inference={bool(want)} but SGLang's "
                               f"batch-invariant mode is {on} after the worker was built: refused")
        self.B, self.deployed, self.depth = B, on, 0
        self.bmm = bool(on and getattr(B, "_original_torch_bmm", None) is not None)

    def harness_default(self):
        """Stock aten for the harness (the end of setup)."""
        if self.deployed:
            self.B.disable_batch_invariant_mode()
            if self.B.is_batch_invariant_mode_enabled():
                raise RuntimeError(f"{SCRIPT}: SGLang batch-invariant mode did not turn off")

    @contextlib.contextmanager
    def layer(self):
        """The deployed mode around a model / layer call (re-entrant; restored on error)."""
        if not self.deployed:
            yield
            return
        if self.depth == 0:
            self.B.enable_batch_invariant_mode(enable_bmm=self.bmm)
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if self.depth == 0:
                self.B.disable_batch_invariant_mode()


# ---------------------------------------------------------------------------------------------------------------
# QW-I4: mamba state slots of the prefix generator's request rows
# ---------------------------------------------------------------------------------------------------------------

class StateError(RuntimeError):
    pass


def _cls_names(obj):
    return {c.__name__ for c in type(obj).__mro__}


def is_hybrid(mr):
    """Whether the worker holds Mamba-style state slots per request (SGLang hybrid linear-attention models)."""
    r2t = getattr(mr, "req_to_token_pool", None)
    if r2t is None:
        return False
    if getattr(r2t, "holds_state_slots", False) or hasattr(r2t, "req_index_to_mamba_index_mapping"):
        return True
    if getattr(getattr(mr, "attn_backend", None), "linear_attn_backend", None) is not None:
        return True
    return "HybridReqToTokenPool" in _cls_names(r2t)


class StateBinder:
    """Per request row of the prefix generator: a mamba slot of SGLang's allocator written to
    ``req_index_to_mamba_index_mapping`` (never the padding slot 0), cleared by SGLang's own path at the row's first
    prefill chunk (``forward_batch.mamba_clear_indices``, honoured by ``ModelRunner._forward_raw``), committed after
    every target_verify forward as an all-accepted chain (``spec_utils.commit_mamba_states_after_verify``), freed with
    the row. ``detect`` returns None for a non-hybrid worker (nothing changes) and refuses a hybrid pool whose
    features this binder does not handle."""

    def __init__(self, mr, r2t, torch):
        self.mr, self.r2t, self.torch = mr, r2t, torch
        self.slot_of = {}            # row -> int slot
        self.fresh = set()           # rows bound, first prefill chunk not yet run
        self.commits = 0

    @classmethod
    def detect(cls, mr, torch, *, verify=False, fb_cls=None):
        if not is_hybrid(mr):
            return None
        r2t = mr.req_to_token_pool
        bad = []
        if getattr(r2t, "holds_state_slots", True) is False:
            bad.append("holds_state_slots False (SGLang's clear path would skip the slots)")
        if "HybridReqToTokenPool" not in _cls_names(r2t):
            bad.append(f"request pool {type(r2t).__name__} (not HybridReqToTokenPool)")
        mp = getattr(r2t, "req_index_to_mamba_index_mapping", None)
        if not (torch.is_tensor(mp) and not mp.is_floating_point() and mp.dim() == 1):
            bad.append("no integer req_index_to_mamba_index_mapping")
        al = getattr(r2t, "mamba_allocator", None)
        if al is None or not callable(getattr(al, "alloc", None)) or not callable(getattr(al, "free", None)):
            bad.append("no mamba_allocator with alloc / free")
        pool = getattr(r2t, "mamba_pool", None)
        if pool is None or not callable(getattr(pool, "clear_slots", None)):
            bad.append("no mamba_pool.clear_slots")
        if not callable(getattr(mr, "_maybe_execute_deferred_mamba_cow_and_clear", None)):
            bad.append("ModelRunner has no _maybe_execute_deferred_mamba_cow_and_clear (the clear path)")
        if fb_cls is not None and not _fb_field(fb_cls, "mamba_clear_indices"):
            bad.append("ForwardBatch has no mamba_clear_indices")
        # features this binder does not drive (each needs its own resets / cursors): refused, not approximated
        # the extra buffer (radix-cache state tracking) only adds tracking slots the forward reads when a batch carries
        # mamba_track_indices; the harness's batches never do (asserted per run: check_bound). Its lazy variant
        # (allocation inside the forward path) is refused.
        if getattr(r2t, "enable_mamba_extra_buffer_lazy", False):
            bad.append("lazy mamba extra buffer")
        if getattr(r2t, "mamba_ckpt_pool", None) is not None:
            bad.append("mamba checkpoint pool")
        if getattr(getattr(r2t, "state", None), "own_state", None) is not None:
            bad.append("owned per-request state (state.own_state)")
        if pool is not None:
            for a in ("replayssm_write_pos", "replayssm_cache_base", "replayssm_spec_write_pos"):
                if getattr(pool, a, None) is not None:
                    bad.append(f"ReplaySSM ({a})")
            if getattr(pool, "replayssm_spec_fold", False):
                bad.append("ReplaySSM (replayssm_spec_fold)")
        for name in ("short_conv_pool", "ngram_pool"):
            if getattr(getattr(r2t, name, None), "enabled", False):
                bad.append(name)
        if verify:
            try:
                import importlib
                import inspect
                spec_utils = importlib.import_module(SPEC_UTILS)
                fn = getattr(spec_utils, "commit_mamba_states_after_verify", None)
                if fn is None or "prepared_step_indices" not in inspect.signature(fn).parameters:
                    bad.append("spec_utils.commit_mamba_states_after_verify(prepared_step_indices=) missing")
                # the commit returns doing nothing without a mamba-ish config or the backend hook (ReplaySSM /
                # megakernel paths are refused above): it must really advance the state
                mc = getattr(spec_utils, "mambaish_config", None)
                if mc is None or mc(getattr(mr, "model_config", None)) is None:
                    bad.append("spec_utils.mambaish_config(model_config) is None (the verify commit would be a no-op)")
                if not callable(getattr(getattr(mr, "attn_backend", None), "update_mamba_state_after_mtp_verify",
                                        None)):
                    bad.append("attention backend has no update_mamba_state_after_mtp_verify (the verify commit "
                               "would be a no-op)")
            except ImportError as exc:
                bad.append(f"sglang.srt.speculative.spec_utils: {exc}")
        if bad:
            raise StateError(f"{SCRIPT}: hybrid (Mamba-style state) model: the harness binds a state slot per request "
                             f"only on a plain HybridReqToTokenPool; refused: {'; '.join(bad)} (extend "
                             "fw_sglang_r1.StateBinder for this feature)")
        return cls(mr, r2t, torch)

    def bind_new(self, rows, start):
        """Bind every row of ``rows`` that has no slot yet (it must be at its first chunk: ``start`` 0)."""
        new = [int(r) for r in rows if int(r) not in self.slot_of]
        if new and int(start) != 0:
            raise StateError(f"{SCRIPT}: rows {new} reach an extend at prefix {start} without a state slot")
        al, mp = self.r2t.mamba_allocator, self.r2t.req_index_to_mamba_index_mapping
        for r in new:
            s = al.alloc(1)
            if s is None:
                raise StateError(f"{SCRIPT}: no free mamba state slot for request row {r}")
            slot = int(s.reshape(-1)[0])
            if slot == 0:
                al.free(s)
                raise StateError(f"{SCRIPT}: the mamba allocator handed out the padding slot 0")
            mp[r] = slot
            self.slot_of[r] = slot
            self.fresh.add(r)
        return new

    def clear_indices(self, rows, device):
        """``forward_batch.mamba_clear_indices`` of a first prefill chunk (every row fresh), else None."""
        rows = [int(r) for r in rows]
        fresh = [r for r in rows if r in self.fresh]
        if not fresh:
            return None
        if len(fresh) != len(rows):
            raise StateError(f"{SCRIPT}: one extend batch mixes fresh {fresh} and running rows {rows}")
        for r in fresh:
            self.fresh.discard(r)
        return self.torch.tensor([self.slot_of[r] for r in rows], dtype=self.torch.int64, device=device)

    def check_bound(self, fb):
        rows = getattr(fb, "req_pool_indices_cpu", None)
        rows = rows if rows is not None else fb.req_pool_indices
        rows = [int(x) for x in self.torch.as_tensor(rows).reshape(-1).tolist()]
        if getattr(fb, "mamba_track_indices", None) is not None:
            raise StateError(f"{SCRIPT}: a harness batch carries mamba_track_indices (radix state tracking): refused")
        miss = [r for r in rows if r not in self.slot_of]
        if miss:
            raise StateError(f"{SCRIPT}: request rows {miss} run without a mamba state slot (they would read and "
                             "write the padding slot 0)")

    def commit_verify(self, worker, fb, q):
        """The persistent state after a target_verify forward of R requests x ``q`` tokens, every draft accepted
        (``accept_lens`` = q: the q - 1 drafts and the bonus token; chain topk 1)."""
        torch = self.torch
        import importlib
        from types import SimpleNamespace
        try:
            commit_mamba_states_after_verify = importlib.import_module(SPEC_UTILS).commit_mamba_states_after_verify
        except (ImportError, AttributeError) as exc:
            raise StateError(f"{SCRIPT}: {SPEC_UTILS}.commit_mamba_states_after_verify: {exc}") from exc
        R, dev = int(fb.batch_size), fb.req_pool_indices.device
        accept_lens = torch.full((R,), int(q), dtype=torch.int32, device=dev)
        accept_index = torch.arange(R * int(q), dtype=torch.int32, device=dev).view(R, int(q))
        last = torch.full((R,), int(q) - 1, dtype=torch.int64, device=dev)
        batch = SimpleNamespace(forward_mode=fb.forward_mode, req_pool_indices=fb.req_pool_indices,
                                seq_lens=fb.seq_lens, mamba_track_indices=None)
        # keyword passed as a mapping: its presence is checked at detect(verify=True) (inspect.signature), and the
        # static keyword scan of every script (fw_probe) must not gate tasks that do not ship this file
        commit_mamba_states_after_verify(worker, batch, accept_lens, accept_index, int(q),
                                         **{"prepared_step_indices": (last, None)})
        self.commits += 1

    def release(self, rows):
        al, mp = self.r2t.mamba_allocator, self.r2t.req_index_to_mamba_index_mapping
        for r in rows:
            r = int(r)
            slot = self.slot_of.pop(r, None)
            self.fresh.discard(r)
            if slot is None:
                continue
            mp[r] = 0
            al.free(self.torch.tensor([slot], dtype=self.torch.int64, device=mp.device))

    def held(self):
        return dict(self.slot_of)


def _fb_field(fb_cls, name):
    import dataclasses
    if dataclasses.is_dataclass(fb_cls):
        return name in {f.name for f in dataclasses.fields(fb_cls)}
    return name in (getattr(fb_cls, "__struct_fields__", None) or ()) or hasattr(fb_cls, name)


BINDER_ATTR = "_mk_r1_binder"


def binder_of(mr):
    """The runner's binder: None (not hybrid / not detected yet)."""
    return getattr(mr, BINDER_ATTR, None)


# ---------------------------------------------------------------------------------------------------------------
# patches
# ---------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------------
# DS-I6: the layer-L-only DSv4 pool (cases_sglang_r1 section "DS-I6" for the design)
# ---------------------------------------------------------------------------------------------------------------

PP_MISSING = "PPMissingLayer"


def _rank():
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))


@contextlib.contextmanager
def layer_only_build(index, k, R, v4=None, dist=None, first=None):
    """While the worker builds its model: SGLang's DSv4 ``make_pp_layers`` builds the stage [first, index+1) of the K
    layers (``get_pp_indices`` answers (first, index+1) for that one call, pp size 1: ``make_layers`` puts
    ``PPMissingLayer`` stand-ins at every other index, the model exposes start/end_layer, ``load_weights`` skips the
    stand-ins' tensors, the DSv4 KV pool allocates the stage's caches only). Yields the list of layer counts
    ``make_pp_layers`` was called with (exactly one call, for K, is checked after the build). Refused on CUDA (there
    SGLang binds a stage's layer boundaries against remote neighbours: not the full-prefix layer)."""
    if v4 is None:
        from sglang.srt.models import deepseek_v4 as v4
    if dist is None:
        import sglang.srt.distributed as dist
    if getattr(v4, "_is_cuda", None) is not False:
        raise R.FixError(f"{R.LAYER_ONLY_TAG}: deepseek_v4._is_cuda is {getattr(v4, '_is_cuda', None)!r}: on CUDA a "
                         "pipeline stage binds its layer boundaries against remote neighbours (not the full-prefix "
                         "layer): refused (full-prefix pools)")
    orig = v4.make_pp_layers
    calls = []

    def make_pp_layers(num_hidden_layers, layer_fn, *a, **kw):
        calls.append(int(num_hidden_layers))
        if len(calls) > 1 or int(num_hidden_layers) != int(k):
            raise R.FixError(f"{R.LAYER_ONLY_TAG}: make_pp_layers called {calls} (expected once, for the vehicle's "
                             f"{k} layers)")
        orig_gpi = dist.get_pp_indices
        asked = []

        def get_pp_indices(num_layers, pp_rank, pp_size):
            asked.append((num_layers, pp_rank, pp_size))
            if (int(num_layers), pp_rank, pp_size) != (int(k), 0, 1):
                raise R.FixError(f"{R.LAYER_ONLY_TAG}: get_pp_indices({num_layers}, {pp_rank}, {pp_size}): a "
                                 f"layer-only "
                                 f"stage needs pp rank 0 of 1 over the vehicle's {k} layers")
            return int(index if first is None else first), int(index) + 1

        dist.get_pp_indices = get_pp_indices
        try:
            out = orig(num_hidden_layers, layer_fn, *a, **kw)
        finally:
            dist.get_pp_indices = orig_gpi
        if len(asked) != 1:
            raise R.FixError(f"{R.LAYER_ONLY_TAG}: make_layers asked get_pp_indices {len(asked)} times (expected once)")
        return out

    make_pp_layers.__wrapped__ = orig
    v4.make_pp_layers = make_pp_layers
    try:
        yield calls
    finally:
        v4.make_pp_layers = orig


def _layer_kind(m):
    if m is None:
        return "absent"
    return "missing" if type(m).__name__ == PP_MISSING else "real"


def layer_only_geometry(cset, layer, pool, backend, D):
    """The ``facts/sgl_dsv4.json`` fields ``cases_sglang_r1.GEOMETRY_KEYS`` + ``source`` of this pool's layer, by the
    same expressions as ``prefix_live_sglang_dsv4``'s facts (``dsv4_cache_set`` over the layer and the pool)."""
    st = cset["states"]
    ukf = getattr(pool, "_unified_kv_fp8", None)
    return {"layer_id": cset["lid"], "compress_ratio": cset["ratio"], "swa_window": cset["window"],
            "swa_ring_size": cset["ring"], "swa_pages": cset["swa_pages"], "page_size": D.PAGE_SIZE,
            "state_ring": {"attn": st[D.PATH_STATE]["ring"],
                           "indexer": st[D.PATH_INDEX_STATE]["ring"] if D.PATH_INDEX_STATE in st else None},
            "state_dtype": str(st[D.PATH_STATE]["kv"].dtype).replace("torch.", ""),
            "index_page_size": D.INDEX_PAGE_SIZE if cset["ratio"] == 4 else None,
            "unified_kv_fp8": bool(ukf) if ukf is not None else None,
            "hc_fused": bool(getattr(layer, "use_fused_mhc_post_pre", False)),
            "source": {"pool_cls": f"{type(pool).__module__}:{type(pool).__qualname__}",
                       "backend_cls": f"{type(backend).__module__}:{type(backend).__qualname__}"}}


def _lazy_none(layer, recorded):
    """Recorded attrs / deep names the live layer still holds as None (built at the layer's first forward)."""
    out = []
    for kind in ("attrs", "deep"):
        for n in (recorded.get(kind) or {}):
            obj = layer
            for part in n.split("."):
                obj = getattr(obj, part, _ABSENT)
                if obj is _ABSENT:
                    break
            if obj is None:
                out.append(n)
    return out


_ABSENT = object()


DIGEST_BLOCK = 64 << 20          # bytes per host read of a tensor


def _byte_blocks(t, torch):
    """The bytes of ``t`` in logical (row-major) order, in host blocks of at most ``DIGEST_BLOCK`` bytes (rows wider
    than a block are split recursively): a non-contiguous device tensor is never copied whole."""
    if t.dim() == 0:
        t = t.reshape(1)
    n0 = int(t.shape[0])
    if n0 == 0:
        return
    row = int(t[0].numel()) * t.element_size()
    if t.dim() > 1 and row > DIGEST_BLOCK:
        for b in range(n0):
            yield from _byte_blocks(t[b], torch)
        return
    step = max(1, DIGEST_BLOCK // max(1, row))
    for a in range(0, n0, step):
        yield t[a:a + step].contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()


def _tensor_sha(t, torch):
    """sha256 of dtype, shape and the bytes of ``t`` in logical order (``_byte_blocks``)."""
    import hashlib
    h = hashlib.sha256(f"{str(t.dtype)}|{list(t.shape)}|".encode())
    for blk in _byte_blocks(t.detach(), torch):
        h.update(blk)
    return h.hexdigest()


def layer_digests(payload, torch):
    """{kind: {name: sha256}} of every tensor of a ``layer_payload`` payload (``_tensor_sha``)."""
    out = {}
    for kind in ("params", "buffers", "attrs", "deep"):
        for name, t in sorted((payload.get(kind) or {}).items()):
            out.setdefault(kind, {})[name] = _tensor_sha(t, torch)
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001  (a CPU-only torch)
        pass
    return out


def layer_snapshot(st, layer, torch):
    """(tensor index, digests, class) of ``layer`` as it stands (``prefix_live_sglang.layer_payload``)."""
    payload, windex, _ = st.pls.layer_payload(st.cs.lcs.lc, layer)
    digests = layer_digests(payload, torch)
    del payload
    return windex, digests, f"{type(layer).__module__}:{type(layer).__qualname__}"


def check_layer_only(mr, index, k, st, R, torch=None, first=None):
    """After a layer-only build: the stage, the model switches, layer L's tensor index and cache geometry against the
    task's capture; then a whole-model forward is made to raise. Returns the record kept in ``st.layer_only``."""
    model = getattr(mr, "model", None)
    inner = getattr(model, "model", None)
    layers = _layers(mr)
    if layers is None:
        raise R.FixError(f"{R.LAYER_ONLY_TAG}: the worker's model has no model.layers")
    i = int(index)
    kinds = [_layer_kind(m) for m in layers]
    bad = R.layer_only_structure_problems(kinds, getattr(inner, "start_layer", None), getattr(inner, "end_layer", None),
                                          i, k, outer=(getattr(model, "start_layer", None),
                                                       getattr(model, "end_layer", None)), first=first)
    layer = layers[i] if 0 <= i < len(layers) else None
    for obj, attr in ((layer, "layer_id"), (getattr(getattr(layer, "self_attn", None), "attn_mqa", None), "layer_id")):
        if obj is not None and getattr(obj, attr, None) != i:
            bad.append(f"{type(obj).__name__}.{attr} {getattr(obj, attr, None)!r} != {i}")
    for attr in ("late_layer_start", "engram_layout", "hc_pre_from_prev_sublayer"):
        v = getattr(inner, attr, None)
        if v is not None and v is not False:
            bad.append(f"model.{attr} {v!r}: layer L depends on its neighbours")
    if bad:
        raise R.FixError(f"{R.LAYER_ONLY_TAG}: refused: " + "; ".join(bad))
    task = st.task
    r = _rank()
    recorded = R._json(os.path.join(task, "layer_weights", f"rank{r}.json"))
    live, digests, cls = layer_snapshot(st, layer, torch or __import__("torch"))
    bad = R.layer_record_problems(R._json(os.path.join(task, "facts", R.DIGEST_FACTS.format(r=r))), i, r, cls, live,
                                  digests)
    if bad:
        raise R.FixError(f"{R.LAYER_ONLY_TAG}: layer {i} differs from the full-prefix capture's build "
                         f"(facts/{R.DIGEST_FACTS.format(r=r)}): " + "; ".join(bad[:8]))
    bad = R.weight_index_problems(recorded, live, lazy_none=_lazy_none(layer, recorded or {}))
    if bad:
        raise R.FixError(f"{R.LAYER_ONLY_TAG}: layer {i}'s loaded tensors differ from the capture's "
                         f"layer_weights/rank{r}.json: " + "; ".join(bad[:8]))
    C = st.cv.capture()
    D = C.registry()
    pool = getattr(mr, "token_to_kv_pool", None)
    cset = C.dsv4_cache_set(layer, pool)
    if isinstance(cset, str):
        raise R.FixError(f"{R.LAYER_ONLY_TAG}: {cset}")
    geom = layer_only_geometry(cset, layer, pool, getattr(mr, "attn_backend", None), D)
    bad = R.geometry_problems(R._json(os.path.join(task, "facts", "sgl_dsv4.json")), geom)
    if bad:
        raise R.FixError(f"{R.LAYER_ONLY_TAG}: layer {i}'s caches differ from the capture's facts/sgl_dsv4.json: "
                         + "; ".join(bad))
    guard_whole_model(mr, R)
    f = i if first is None else int(first)
    rec = {"label": st.pool_label, "layers": [f, i + 1], "vehicle_layers": int(k), "rank": r,
           "present_ratios": list(getattr(pool, "present_ratios", None) or []),
           "weights": len(live.get("params") or {}) + len(live.get("buffers") or {}), "swa_pages": geom["swa_pages"]}
    if torch is not None and getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        rec["torch_reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 2)
    print(f"{R.LAYER_ONLY_TAG} {st.pool_label}: layer {i} of {k} built, checked against the capture "
          f"(stage [{f}, {i + 1}), {rec['weights']} tensors, swa_pages {geom['swa_pages']}"
          f"{', torch reserved %s GB' % rec['torch_reserved_gb'] if 'torch_reserved_gb' in rec else ''})", flush=True)
    return rec


def guard_whole_model(mr, R):
    """A layer-only model must never run whole (its forward would embed and run layer L alone: a silently wrong
    prefix): the CausalLM's and the inner model's forward raise."""
    def refuse(*_a, **_k):
        raise R.FixError(f"{R.LAYER_ONLY_TAG}: a whole-model forward on a layer-only pool (prefix generation needs the "
                         "full-prefix pool): refused")

    for m in (getattr(mr, "model", None), getattr(getattr(mr, "model", None), "model", None)):
        if m is not None:
            m.forward = refuse


def patch_dsv4_build(cv, st, R):
    """``Dsv4EnvMixin._base_build`` (the DSv4 harness's build; it bypasses ``LayerEnv.build``): the layer index the
    build serves (a stage task passes ``index=``) and whether it was asked to generate, for the refusals and the
    layer-only decision made when it starts the worker."""
    mix = cv.Dsv4EnvMixin
    if getattr(mix, R.MARK, None) == R.GEN:
        return
    orig = mix.__dict__["_base_build"].__func__

    def _base_build(cls, task_dir, meta, rank, world, layer_cls=None, **kw):
        rep_ = st.meta.get("representative_index")
        st.index = int(kw["index"]) if kw.get("index") is not None else (int(rep_) if rep_ is not None else None)
        st.generate = bool(kw.get("generate"))
        return orig(cls, task_dir, meta, rank, world, layer_cls, **kw)

    _base_build.__wrapped__ = orig
    mix._base_build = classmethod(_base_build)
    setattr(mix, R.MARK, R.GEN)


def patch_fw(fs, st, R):
    """``fw_sglang.start_worker``: refuse a linear-attention layer before the model loads (QW-I8); after the worker
    is built: the layer's modules (QW-I8), the KV pool's real capacity (GLM-I8), MRoPE (QW-I6)."""
    if getattr(fs, R.MARK, None) == R.GEN:
        return
    orig = fs.start_worker

    orig_hsa = fs.harness_server_args

    def harness_server_args(model, world, engine, override_args, tokens, req_rows, **kw):
        """GLM-I6: the pool request covers the task's cases (``pool_plan`` over its manifest), never below the
        pinned request. DSv4 tasks: unchanged (their own allocator / pool rules)."""
        st.pool_plan = None
        if not st.dsv4:
            plan = R.pool_plan(st.task, st.index, _cfg_of(model) or {}, (engine or {}).get("json_model_override_args"),
                               page=R.REQUEST_PAGE)
            if plan is not None:
                st.pool_plan = dict(plan, pinned_request=int(tokens))
                tokens = max(int(tokens), int(plan["need"]) + R.POOL_MARGIN)
                st.pool_plan["request"] = int(tokens)
        return orig_hsa(model, world, engine, override_args, tokens, req_rows, **kw)

    harness_server_args.__wrapped__ = orig_hsa
    fs.harness_server_args = harness_server_args

    def start_worker(server_args, local, port, torch, alloc_pool=None, worker_cls=None):
        index = st.index
        pruned = _cfg_of(getattr(server_args, "model_path", None))
        if index is not None:
            for cfg in (pruned, st.src_cfg):
                why = R.linear_kind_refusal(cfg or {}, int(index))
                if why:
                    raise R.FixError(why)
            if st.dsv4:
                for cfg in (pruned, st.src_cfg):
                    why = R.dsv4_ratio_refusal(cfg or {}, int(index))
                    if why:
                        raise R.FixError(why)
        lo = None
        st.layer_only = None
        st.capture_layer = None
        if st.dsv4:
            st.pool_label = R.pool_label()
            on, why = R.layer_only_decision(st.meta, st.dsv4, st.pool_label, generate=getattr(st, "generate", False))
            if on:
                if index is None:
                    raise R.FixError(f"{R.LAYER_ONLY_TAG}: no layer index (meta.representative_index)")
                k = R.num_layers(pruned or {})
                if k is None or not 0 <= int(index) < k - 1:
                    raise R.FixError(f"{R.LAYER_ONLY_TAG}: the pruned vehicle holds {k} layers: layer {index} is not "
                                     "one of its non-last layers")
                merged = R.merged_config(pruned or {}, st.engine.get("json_model_override_args"))
                why = R.layer_only_config_refusal(merged)
                if why:
                    raise R.FixError(why)
                lo = (int(index), int(k), R.layer_only_stage(R.vehicle_ratios(merged), int(index)))
            elif R.layer_only_requested(st.meta):
                print(f"{R.LAYER_ONLY_TAG}: not used here ({why}): full prefix", flush=True)
        if lo is None:
            w, mr = orig(server_args, local, port, torch, alloc_pool=alloc_pool, worker_cls=worker_cls)
        else:
            with layer_only_build(lo[0], lo[1], R, first=lo[2]) as calls:
                w, mr = orig(server_args, local, port, torch, alloc_pool=alloc_pool, worker_cls=worker_cls)
            if calls != [lo[1]]:
                raise R.FixError(f"{R.LAYER_ONLY_TAG}: the worker built no DSv4 layer stack through make_pp_layers "
                                 f"(calls {calls})")
        if alias_wrapper_pools(mr, R):                # F-9: the forward-context pool getters on a wrapper
            print(f"[sgl_fix {R.GEN}] {WRAPPER_TAG} {type(mr.attn_backend).__name__}: token_to_kv_pool / "
                  "req_to_token_pool aliased to the runner's (as its children hold them)", flush=True)
        layers = _layers(mr)
        if index is not None:
            st.minimax_topk = minimax_worker_check(
                mr, index, R.merged_config(pruned or {}, st.engine.get("json_model_override_args")), R) or {}
            if layers is None or int(index) >= len(layers):
                raise R.FixError(f"{SCRIPT}: the worker's model has no decoder layer {index} to inspect "
                                 f"({'no model.model.layers' if layers is None else f'{len(layers)} layers'})")
            why = R.linear_module_refusal(layers[int(index)], int(index))
            if why:
                raise R.FixError(why)
            if st.dsv4:                                    # DS-I12
                why = R.fused_mhc_refusal(layers[int(index)], getattr(getattr(mr, "model", None), "model", None),
                                          int(index))
                if why:
                    raise R.FixError(why)
            if lo is not None:
                st.layer_only = check_layer_only(mr, index, lo[1], st, R, torch=torch, first=lo[2])     # DS-I6
            elif st.dsv4 and R.layer_only_requested(st.meta) and st.pls is not None and \
                    os.environ.get(getattr(st.pls, "FACTS_ENV", "MK_PREFIX_FACTS")) == "1" and \
                    (getattr(st, "generate", False) or os.environ.get(R.GENERATE_ENV) == "1"):
                # DS-I6: the capture's full-prefix build of layer L, before any forward (written by generate_for)
                world = os.environ.get("WORLD_SIZE") or (st.meta.get("tp") if isinstance(st.meta, dict) else None)
                if world is None:
                    raise R.FixError(f"{R.LAYER_ONLY_TAG}: the capture rank knows no world size (WORLD_SIZE / meta.tp)")
                windex, digests, cls = layer_snapshot(st, layers[int(index)], torch)
                st.capture_layer = R.layer_record(index, _rank(), int(world), cls, windex, digests)
            if R.spec_algorithm(st.engine) in R.DFLASH_FAMILY and \
                    getattr(layers[int(index)], "_is_layer_to_capture", False):
                raise R.FixError(f"{SCRIPT}: on the pruned vehicle SGLang's {R.spec_algorithm(st.engine)} aux-hidden "
                                 f"capture selects layer {index} itself (the layer then gets the capture "
                                 "accumulator); the full deployed model selects from all its layers: not the same "
                                 "layer call -- refused")
        plan = getattr(st, "pool_plan", None)
        if plan is not None:
            # GLM-I8: SGLang sizes the pool min(profiled, max_total_tokens): next to other loading pools it can come
            # up below the cases' need -> an out-of-memory at setup (verify_freeze retries it), not a mid-run
            # "KV pool has no N free tokens". The need at the allocator's real page size (tight, not the request).
            al = getattr(mr, "token_to_kv_pool_allocator", None)
            size = getattr(al, "available_size", None)
            if not callable(size):
                raise R.FixError(f"{SCRIPT}: the worker's token_to_kv_pool_allocator has no available_size(): the "
                                 "pool's capacity cannot be checked against the cases' need")
            ps = getattr(al, "page_size", 1)
            ps = ps if isinstance(ps, int) and ps > 0 else 1
            need = R.pool_plan(st.task, index, pruned or {}, st.engine.get("json_model_override_args"),
                               page=ps)["need"]
            cap = int(size())
            plan.update(capacity=cap, need_at_page=need, page=ps)
            why = R.capacity_problem(cap, need, plan.get("request", 0))
            if why:
                raise torch.cuda.OutOfMemoryError(why)
        if mrope_on(mr):
            merged = R.merged_config(pruned or {}, st.engine.get("json_model_override_args"))
            if R.index_topk(merged) is not None:
                raise R.FixError(f"{SCRIPT}: MRoPE together with a DSA indexer: the index-set hooks count a call's "
                                 "tokens from positions.shape[0] (3 under MRoPE at the capture, T at the replay): refused")
            install_mrope(mr, list(layers) if layers is not None else [])
            st.mrope = True
        wid = worker_identity(mr)                  # F-4: what SGLang was served / built, in every rank log
        print(f"[sgl_fix {R.GEN}] worker: json_model_override_args={wid['served_override']} "
              f"architectures={wid['architectures']} model={wid['model_class']}"
              + (f" (pool {st.pool_label})" if getattr(st, "pool_label", None) else ""), flush=True)
        return w, mr

    start_worker.__wrapped__ = orig
    fs.start_worker = start_worker
    setattr(fs, R.MARK, R.GEN)


def patch_cases(cs, st, R):
    """``cases_sglang``: the vehicle override (MM-I10 / QW-I7, DS-I9's K), the mamba slot release (QW-I4), the
    recorder's MRoPE positions (QW-I6). In place on the module / ``LayerEnv`` class every SGLang harness sits on."""
    if getattr(cs, R.MARK, None) == R.GEN:
        return
    orig_tc = cs.truncated_config

    def truncated_config(cfg, k):
        """The r1 vehicle override (a dict; the caller json-dumps it): the deployed override cut to the pruned
        config's own layer count. ``k`` (the pinned L+2 cut) is not applied: the vehicle keeps every layer of the
        pruned checkpoint (``prefix_live_sglang.keep_layers``: keep_for_layer, >= L+2)."""
        kk = R.num_layers(cfg)
        if kk is None:
            raise R.FixError("pruned config.json has no integer num_hidden_layers")
        if int(k) > kk:
            raise R.FixError(f"the harness asks for {k} layers, the pruned checkpoint holds {kk}")
        deployed = st.engine.get("json_model_override_args")
        if R.parse_override(deployed) and st.src_cfg is None:
            raise R.FixError("a deployed json_model_override_args needs the source config.json (meta.model_path) "
                             "to cut its per-layer lists")
        return json.loads(R.vehicle_override(cfg, kk, deployed, st.src_cfg or {}))

    truncated_config.__wrapped__ = orig_tc
    cs.truncated_config = truncated_config
    patch_split_call(cs.lcs, st)            # QW-I6: the recorder sees [T] positions on an MRoPE worker
    patch_index_k(cs.lcs, st, R)            # F-9: a MiniMax-M3 sparse layer's index-K cache (record / seed / topk)
    patch_index_k_write(cs, R)              # GLM-I7 (SGLang half) / F-9: the index-K cache in the KV-write check
    patch_stream_in(cs, R)                  # GLM-I16: a first layer's stream baseline

    env = cs.LayerEnv
    orig_build = env.__dict__["build"].__func__

    def build(cls, task_dir, meta, rank, world, layer_cls=None, **kw):
        """The layer index this build serves (a stage task may pass ``index=``): the refusals and the pool plan
        describe the layer actually built."""
        if kw.get("index") is not None:
            st.index = int(kw["index"])
        return orig_build(cls, task_dir, meta, rank, world, layer_cls, **kw)

    build.__wrapped__ = orig_build
    env.build = classmethod(build)
    patch_text_config(cs, env, R)          # F-10: a multimodal checkpoint's text level for the layer rebuild
    patch_wrapper_metadata(cs, env, R)     # F-9: per-batch metadata of a wrapper backend's children
    orig_rel = env.release_req_rows

    def release_req_rows(self, rows):
        b = binder_of(getattr(self, "runner", None))
        rows = list(rows)
        if b is not None:
            b.release(rows)
        return orig_rel(self, rows)

    release_req_rows.__wrapped__ = orig_rel
    env.release_req_rows = release_req_rows
    setattr(cs, R.MARK, R.GEN)


# ---------------------------------------------------------------------------------------------------------------
# F-9 (dev_gv): SGLang "wrapper" attention backends (MiniMaxHybridAttnBackend: dense + sparse children;
# HybridLinearAttnBackend: full + linear children) and the MiniMax-M3 sparse layers' index-K cache
# ---------------------------------------------------------------------------------------------------------------

WRAPPER_TAG = "SGLang wrapper attention backend"
# per-batch state SGLang 1126's children rebind in init_forward_metadata outside ``forward_metadata`` (research
# s3_backends.md §2): Triton (forward_metadata, _dense_one_shot_kv_indptr), MiniMax sparse (_max_seqlen_k / _q: the
# indexer's score width, _linear_verify_meta, the lazily rebuilt prefill / MSA / top-k caches), GDN (forward_metadata,
# _use_strided_target_verify_qkv, mis_metadata, prefill_graph_metadata). Any other attribute a child rebinds during
# the init is owned too (detected by identity); in-place features are refused (wrapper_refusals).
SUB_STATE = ("forward_metadata", "_dense_one_shot_kv_indptr", "_max_seqlen_k", "_max_seqlen_q", "_linear_verify_meta",
             "_prefill_seqblock_meta", "_msa_dec_meta", "_topk_cache", "_topk_cache_owner", "_prefill_meta",
             "_extend_meta", "_extend_meta_key", "_use_strided_target_verify_qkv", "mis_metadata",
             "prefill_graph_metadata")
SUB_MD_ATTR = "_mk_r1_sub_md"
PRECACHED_FIELD = "minimax_m3_precached_sparse_layers"   # ForwardBatch: the layers whose fused path stored K / V
MINIMAX_POOL = "MiniMaxSparseKVPool"
DSA_INDEX_FMT = "bytes:sglang_dsa_index_k_fp8_fp32scale"  # mp_harness: [n, page, 132] -> field-aware fp8 rows
DSA_INDEX_DIM, DSA_INDEX_SCALE = 128, 4


def _split_children(be):
    """SGLang's ``HybridAttnBackend`` (a deployment whose ``--prefill-attention-backend`` differs from its
    ``--decode-attention-backend``): ``[prefill_backend, decode_backend]``; it holds the runner's pools and no per-batch
    state of its own (1126 ``hybrid_attn_backend.py:30-53, 151-153``: ``init_forward_metadata`` forwards to the child
    ``_select_backend`` picks), and SGLang composes it FIRST, inside a model wrapper (``attention_backend_setup.py``).
    [] for every other backend."""
    if be is None:
        return []
    p, d = getattr(be, "prefill_backend", None), getattr(be, "decode_backend", None)
    # backend OBJECTS only: SGLang's FlashInferAttnBackend names its kernels in the same attributes
    # (``prefill_backend = decode_backend = "fa2"``, 1126 flashinfer_backend.py:373-374): a plain backend (review6 R6-1)
    return [p, d] if (_is_backend(p) and _is_backend(d)) else []


def _is_backend(x):
    return x is not None and not isinstance(x, (str, bytes, int, float)) and callable(
        getattr(x, "init_forward_metadata", None))


def _declared_children(b):
    """SGLang's own ``window_capacity_children()`` (1126 base_attn_backend.py:120-123: [] for a leaf; the wrapped
    backends for HybridAttn / Tbo / HybridLinear), [] when absent or failing."""
    f = getattr(b, "window_capacity_children", None)
    if not callable(f):
        return []
    try:
        return [x for x in (f() or []) if x is not None]
    except Exception:  # noqa: BLE001
        return []


def _direct_children(be):
    if be is None:
        return []
    if getattr(be, "full_attn_backend", None) is not None and getattr(be, "linear_attn_backend", None) is not None:
        lst = getattr(be, "attn_backend_list", None)
        return list(lst) if isinstance(lst, (list, tuple)) and lst else [be.full_attn_backend, be.linear_attn_backend]
    if getattr(be, "dense", None) is not None and getattr(be, "sparse", None) is not None:
        return [be.sparse, be.dense]
    return _split_children(be)


def sub_backends(be):
    """The children whose per-batch state the harness owns, of a known SGLang wrapper backend
    (HybridLinearAttnBackend: ``full_attn_backend`` + ``linear_attn_backend`` (its ``attn_backend_list``);
    MiniMaxHybridAttnBackend: ``sparse`` + ``dense``; HybridAttnBackend: ``prefill_backend`` + ``decode_backend``),
    de-duplicated, in init order; a HybridAttnBackend child is flattened into its own two children (review5 R5-1: its
    decode child's metadata would otherwise never be owned). [] for every other backend (the pinned paths, unchanged; a
    multi-step draft backend's ``attn_backend_list`` alone is not this shape)."""
    subs = _direct_children(be)
    if not subs:
        return []
    out, seen = [], {id(be)}
    for b in subs:
        for c in ([b] + _split_children(b)):
            if c is not None and id(c) not in seen:
                seen.add(id(c))
                out.append(c)
    return out


def wrapper_refusals(be, subs, mr=None):
    """Why the harness cannot own this wrapper's per-batch state (fail closed), [] when it can: a nested wrapper,
    children whose init writes persistent per-batch buffers in place (MiniMax cross-layer top-k reuse, MSA plans,
    HiSparse, indexer context parallelism, packed NVFP4 KV), GDN ReplaySSM (the init advances a per-slot cursor)."""
    bad = []
    for b in subs:
        n = type(b).__name__
        if sub_backends(b) and not _split_children(b):     # a HybridAttnBackend child is flattened (sub_backends)
            bad.append(f"{n} is itself a wrapper")
        for c in _split_children(b):                       # flattened one level only (review6 R6-2)
            if sub_backends(c) or _declared_children(c):
                bad.append(f"{n}: its {type(c).__name__} child is itself a wrapper")
        if _declared_children(b) and not _direct_children(b):   # an unknown wrapper as a child (review6 R6-3)
            bad.append(f"{n} wraps {[type(c).__name__ for c in _declared_children(b)]} (an unmodelled wrapper)")
        for a, why in (("index_cache_enabled", "cross-layer top-k reuse (index_cache_enabled)"),
                       ("use_msa", "MSA decode (use_msa)"), ("_use_msa_decode", "MSA decode"),
                       ("kv_is_nvfp4", "packed NVFP4 KV (kv_is_nvfp4)")):
            if getattr(b, a, False) is True:
                bad.append(f"{n}: {why}")
        for a in ("indexer_cp", "hisparse_coordinator"):
            if getattr(b, a, None) is not None:
                bad.append(f"{n}: {a}")
    pool = getattr(getattr(getattr(mr, "req_to_token_pool", None), "mamba_pool", None), "replayssm_write_pos", None) \
        if mr is not None else None
    if pool is not None:
        bad.append("ReplaySSM (the linear init advances mamba_pool.replayssm_write_pos in place)")
    return bad


def alias_wrapper_pools(mr, R):
    """``forward_context.get_token_to_kv_pool()`` / ``get_req_to_token_pool()`` read ``attn_backend.token_to_kv_pool``
    / ``.req_to_token_pool``; SGLang's MiniMaxHybridAttnBackend sets neither (its children alias the runner's):
    every harness reader through the forward context (the capture's KV record, the KV-reading controls) raised
    AttributeError (dev_gv F-9). The wrapper gets the runner's pools when every child that holds one holds exactly the
    runner's (else refused). Returns the aliased names ([]: nothing to do)."""
    be = getattr(mr, "attn_backend", None)
    subs = sub_backends(be)
    if not subs:
        return []
    done = []
    for name in ("token_to_kv_pool", "req_to_token_pool"):
        if getattr(be, name, None) is not None:
            continue
        want = getattr(mr, name, None)
        held = [getattr(b, name) for b in subs if getattr(b, name, None) is not None]
        if want is None or not held or any(h is not want for h in held):
            raise R.FixError(f"{SCRIPT}: {WRAPPER_TAG} {type(be).__name__} has no {name} and its children "
                             f"{[type(b).__name__ for b in subs]} do not all hold the runner's: refused")
        setattr(be, name, want)
        done.append(name)
    return done


def snapshot_subs(subs, before, own, torch):
    """[(child, {attr: owned value})]: the per-batch state of each child after an init (``SUB_STATE`` present, plus
    whatever the init rebound: ``before`` = the children's ``vars`` before it)."""
    snap = []
    for b, prev in zip(subs, before):
        now = vars(b)
        keys = [k for k in now if k in SUB_STATE or k not in prev or now[k] is not prev[k]]
        snap.append((b, {k: own(now[k], torch) for k in keys}))
    return snap


def patch_wrapper_metadata(cs, env, R):
    """``LayerEnv.metadata`` / ``context`` on a wrapper backend: the pinned pair owns ``backend.forward_metadata`` per
    ``DecodeKV`` and installs it at every call, but a wrapper keeps its per-batch state on its children (its own is
    None): every memoized / pre-built DecodeKV would run on the LAST built batch's state (research s3_order.md: wrong
    eager / random / sequence outputs, silent graph-replay / independence agreement, asymmetric timing). Here every
    child's state is owned per DecodeKV right after its init and re-installed at every call (host work: graph
    capturable); the ForwardBatch's MiniMax precached-layer set is cleared before each call (a layer's fused store
    marks it; a later call on the same batch would skip its own store). Plain backends: the pinned functions, unchanged,
    except that a backend whose ``forward_metadata`` is still None after its init (an unknown wrapper) is refused.
    DSv4's own metadata / context (a mixin earlier in the MRO) are untouched."""
    orig_md = env.__dict__.get("metadata")
    orig_ctx = env.__dict__.get("context")
    if orig_md is None or orig_ctx is None or getattr(orig_md, "__wrapped__", None) is not None:
        return

    def metadata(self, kv):
        subs = sub_backends(self.backend)
        if not subs:
            md = orig_md(self, kv)
            if md is None:          # review5 R5-1: per-batch state the pinned pair cannot own (an unknown wrapper)
                raise R.FixError(f"{SCRIPT}: attention backend {type(self.backend).__name__} kept no forward_metadata "
                                 "after init_forward_metadata and is not a known SGLang wrapper (dense+sparse, "
                                 "full+linear, prefill+decode): its per-batch state cannot be owned per DecodeKV: "
                                 "refused")
            return md
        import torch
        bad = wrapper_refusals(self.backend, subs, getattr(self, "runner", None))
        if bad:
            raise R.FixError(f"{SCRIPT}: {WRAPPER_TAG} {type(self.backend).__name__}: per-batch state the harness "
                             f"cannot own per DecodeKV: {'; '.join(bad)}: refused")
        before = [dict(vars(b)) for b in subs]
        md = orig_md(self, kv)
        setattr(kv, SUB_MD_ATTR, snapshot_subs(subs, before, cs._own, torch))
        return md

    @contextlib.contextmanager
    def context(self, kv):
        snap = getattr(kv, SUB_MD_ATTR, None)
        if snap is None and sub_backends(self.backend):
            raise R.FixError(f"{SCRIPT}: a DecodeKV on the {WRAPPER_TAG} {type(self.backend).__name__} without its "
                             "children's owned metadata: refused")
        for b, state in snap or ():
            for k, v in state.items():
                setattr(b, k, v)
        fb = getattr(kv, "fb", None)
        if snap is not None and getattr(fb, PRECACHED_FIELD, None) is not None:
            setattr(fb, PRECACHED_FIELD, None)
        with orig_ctx(self, kv):
            yield

    metadata.__wrapped__ = orig_md
    context.__wrapped__ = orig_ctx
    env.metadata = metadata
    env.context = context


def minimax_index_k(layer, pool, lcs, R):
    """MiniMax-M3 (``MiniMaxSparseKVPool``): ``(buf2d, 1, lid)`` of a sparse-attention layer's own index-K cache --
    ``pool.get_index_k_buffer(lid)`` ``[rows, 1, idx_dim]``, one row per token location (the rows of main K / V; the
    layer's forward writes it at ``out_cache_loc``), as a uint8 VIEW ``[rows, idx_dim * 2]`` with index page size 1, so
    the pinned DSA index-K machinery records it (``kv_window_extra``), seeds it (``_seed_index_k``) and runs its
    long-context sequence; None for a dense-attention layer; a refusal string (``lcs.INDEX_K``: refused at the capture
    and at every replay build) for what is not modelled."""
    K = lcs.INDEX_K
    if lcs.layer_indexer(layer)[1] is not None:
        return f"{K}: a MiniMax sparse pool and a DSA indexer submodule on one layer: refused"
    if type(pool).__name__ != MINIMAX_POOL:
        return f"{K}: MiniMax pool {type(pool).__name__} (packed / NVFP4 index cache) is not modelled: refused"
    if getattr(pool, "_enable_hisparse", False):
        return f"{K}: MiniMax HiSparse pool (translated rows) is not modelled: refused"
    _, attn = lcs.find_attention(layer, pool)
    if attn is None:
        return None
    lid = int(attn.layer_id)
    if lid not in (getattr(pool, "sparse_layer_id_mapping", None) or {}):
        return None
    if lid in (getattr(pool, "index_kv_layer_id_mapping", None) or {}):
        return (f"{K}: MiniMax-M3 sparse layer {lid} keeps an index-V cache (get_index_kv_buffer) the SGLang "
                "capture / replay does not record or seed: refused")
    if lid not in (getattr(pool, "index_k_layer_id_mapping", None) or {}):
        return f"{K}: MiniMax sparse layer {lid} is in no index-K sub-pool: refused"
    import torch
    try:
        buf, key = pool.get_index_k_buffer(lid), pool.get_key_buffer(lid)
    except Exception as exc:  # noqa: BLE001
        return f"{K}: MiniMax get_index_k_buffer({lid}) failed: {exc!r}; refused"
    if not torch.is_tensor(buf) or buf.dim() != 3 or int(buf.shape[1]) != 1 or not buf.is_contiguous() or \
            int(buf.shape[0]) != int(key.shape[0]):
        return (f"{K}: MiniMax index-K buffer of layer {lid} is {list(getattr(buf, 'shape', []))} (main K "
                f"{list(key.shape)} rows): refused")
    if buf.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
        return f"{K}: MiniMax index-K / K dtype {buf.dtype} / {key.dtype} (only bf16 is modelled): refused"
    return buf.view(torch.uint8).view(int(buf.shape[0]), -1), 1, lid


def patch_index_k(lcs, st, R):
    """``layer_capture_sglang.index_k_buffer`` / ``indexer_topk`` (module globals the recorder, ``LayerEnv.build`` and
    the sequence runs resolve at call time): a MiniMax-M3 pool goes to ``minimax_index_k`` (its top-k for the
    long-context run: ``sparse_topk_blocks * sparse_block_size``, from the live sparse backend); every other pool, the
    pinned functions (DSA / DSv4 / plain: unchanged)."""
    orig_ikb, orig_topk = getattr(lcs, "index_k_buffer", None), getattr(lcs, "indexer_topk", None)
    if orig_ikb is None or orig_topk is None or getattr(orig_ikb, "__wrapped__", None) is not None:
        return                    # not the pinned recorder (install sha-checks that one) / already patched

    def index_k_buffer(layer, pool):
        if not (hasattr(pool, "get_index_k_buffer") and hasattr(pool, "sparse_layer_id_mapping")):
            ik = orig_ikb(layer, pool)
            kp = pooled_index_keys(pool)
            if kp and ik is not None and not isinstance(ik, str):
                return (f"{lcs.INDEX_K}: pooled DSA index keys ({kp}: one index page holds several KV pages' "
                        "tokens) are not modelled by the record / seed / KV-write check: refused")
            return ik
        return minimax_index_k(layer, pool, lcs, R)

    def indexer_topk(layer):
        k = orig_topk(layer)
        if k is not None:
            return k
        _, attn = lcs.find_attention(layer)
        lid = getattr(attn, "layer_id", None)
        return (getattr(st, "minimax_topk", None) or {}).get(lid) if isinstance(lid, int) else None

    index_k_buffer.__wrapped__ = orig_ikb
    indexer_topk.__wrapped__ = orig_topk
    lcs.index_k_buffer, lcs.indexer_topk = index_k_buffer, indexer_topk


def pooled_index_keys(pool):
    """``"index_kpool=k"`` / ``"index_kpool_compress"`` when a DSA pool packs several KV pages' index keys into one
    index page (SGLang 1126 ``DSATokenToKVPool``: ``index_page_size = page_size // index_kpool``; the pinned recorder /
    seed map a token to page ``id // index_page_size``, which is wrong there), else None (review5 R5-2)."""
    for p in (pool, getattr(pool, "full_kv_pool", None)):
        if p is None:
            continue
        k = getattr(p, "index_kpool", None)
        if isinstance(k, int) and not isinstance(k, bool) and k != 1:
            return f"index_kpool={k}"
        if getattr(p, "index_kpool_compress", None):
            return "index_kpool_compress"
    return None


def minimax_worker_check(mr, index, merged_cfg, R):
    """At the worker build of a MiniMax-M3 model (a ``MiniMaxSparseKVPool``): {lid: top-k tokens} of the layer under
    test when it is a sparse-attention layer (the live sparse backend's ``topk_blocks * block_size_k``, which must equal
    the config's -- the pool plan counts the long-context runs from the config), {} for a dense one; refused when the
    sparse backend uses what the harness does not model, or the config and the live pool disagree on the layer."""
    pool = getattr(mr, "token_to_kv_pool", None)
    if not (hasattr(pool, "get_index_k_buffer") and hasattr(pool, "sparse_layer_id_mapping")):
        return None
    be = getattr(mr, "attn_backend", None)
    sp = getattr(be, "sparse", None)
    lid = int(index)
    live = lid in (getattr(pool, "sparse_layer_id_mapping", None) or {})
    owner, topk = R.minimax_owner(merged_cfg or {}, lid)
    if owner != live:
        raise R.FixError(f"{SCRIPT}: MiniMax-M3 layer {lid}: the vehicle config says sparse attention {owner}, the "
                         f"live pool {type(pool).__name__} says {live}: refused")
    if not live:
        return {}
    if sp is None:
        raise R.FixError(f"{SCRIPT}: MiniMax-M3 sparse layer {lid} on {type(be).__name__} without a sparse backend: "
                         "refused")
    bad = wrapper_refusals(be, sub_backends(be) or [sp], mr)
    if bad:
        raise R.FixError(f"{SCRIPT}: MiniMax-M3 sparse layer {lid}: {'; '.join(bad)}: refused")
    tb, bk = getattr(sp, "topk_blocks", None), getattr(sp, "block_size_k", None)
    k = int(tb) * int(bk) if isinstance(tb, int) and isinstance(bk, int) else None
    if k is None or k != topk:
        raise R.FixError(f"{SCRIPT}: MiniMax-M3 sparse layer {lid}: the live block top-k {tb} x {bk} does not match "
                         f"the config's {topk} tokens: refused")
    return {lid: k}


def _fp8_fnuz():
    """Whether the platform's fp8 is e4m3 FNUZ (SGLang's ``is_fp8_fnuz``), None when it cannot be told."""
    import importlib
    for mod in ("sglang.kernels.ops.quantization.fp8_kernel", "sglang.srt.layers.quantization.fp8_kernel"):
        try:
            return bool(importlib.import_module(mod).is_fp8_fnuz())
        except Exception:  # noqa: BLE001
            continue
    return None


def _dsa_preshuffle():
    """SGLang's own gate of the preshuffled (16x16 tiles) DSA index-K page layout, None when it cannot be told."""
    import importlib
    try:
        return bool(importlib.import_module("sglang.srt.layers.attention.dsa.utils")
                    .aiter_can_use_preshuffle_paged_mqa())
    except Exception:  # noqa: BLE001
        return None


def index_k_layout_of(ik, pool, probe=None):
    """``index_k_layout`` of an ``index_k_buffer`` result ``ik`` on ``pool`` (not cached, nothing printed)."""
    if ik is None or isinstance(ik, str):
        return {"kind": None, "why": "no index-K cache"}
    if hasattr(pool, "get_index_k_buffer") and hasattr(pool, "sparse_layer_id_mapping"):
        return {"kind": "minimax_bf16", "fmt": "bf16"}
    buf, ips, _ = ik
    fnuz, pre = probe if probe is not None else (_fp8_fnuz(), _dsa_preshuffle())
    flags = [a for a in ("use_fp4_indexer", "index_k_fp4")
             if getattr(pool, a, False) is True or getattr(getattr(pool, "full_kv_pool", None), a, False) is True]
    if flags:
        return {"kind": None, "why": f"FP4 index-K ({', '.join(flags)})"}
    if int(buf.shape[-1]) != int(ips) * (DSA_INDEX_DIM + DSA_INDEX_SCALE):
        return {"kind": None, "why": f"index page of {int(buf.shape[-1])} bytes for {ips} tokens (not fp8 + fp32 "
                                     "scale rows)"}
    if fnuz is not True:
        return {"kind": None, "why": f"fp8 FNUZ {fnuz} (the field-aware compare decodes FNUZ codes)"}
    if pre is None:
        return {"kind": None, "why": "the index page layout (preshuffle gate) cannot be told"}
    if pre and int(ips) % 16:
        return {"kind": None, "why": f"preshuffled index page of {ips} tokens (not a multiple of 16)"}
    return {"kind": "dsa_fp8_preshuffle16" if pre else "dsa_fp8_rowmajor", "fmt": DSA_INDEX_FMT}


def index_k_layout(env, probe=None):
    """How the KV-write check compares the layer's own index-K cache (``env.index_k``), cached on the env:
    ``{"kind", "fmt"}`` or ``{"kind": None, "why"}`` (not compared: the pinned behaviour, said once in the rank log).
    Kinds: ``minimax_bf16`` (per-token bf16 rows, the value format) and ``dsa_fp8_rowmajor`` / ``dsa_fp8_preshuffle16``
    (an fp8 + fp32-scale index page of ``ips`` tokens, re-ordered to the block layout mp_harness's field-aware fp8-row
    compare decodes: the native bytes, the preshuffle undone). FP4 / pooled / non-FNUZ index pages stay uncompared
    (the comparator would misread them). ``probe``: test hook (fnuz, preshuffle)."""
    cached = getattr(env, "_mk_r1_index_layout", None)
    if cached is not None:
        return cached
    ik = getattr(env, "index_k", None)
    lay = index_k_layout_of(ik, getattr(env, "pool", None), probe)
    if lay["kind"] is None and ik is not None and not isinstance(ik, str):
        print(f"[sgl_fix r1] index-K writes not compared: {lay['why']}", flush=True)
    env._mk_r1_index_layout = lay
    return lay


def dsa_rowmajor(pages, ips, preshuffle):
    """Index pages ``[n, ips * 132]`` uint8 -> ``[n, ips, 132]`` in the block layout (the ``ips`` tokens' 128 fp8 bytes
    row-major, then their ``ips`` fp32 scales): the preshuffled data part ((t // 16) * 2048 + (c // 16) * 256 +
    (t % 16) * 16 + c % 16, SGLang ``IndexKeyCache.move``) re-ordered; the scales are never shuffled."""
    import torch
    n, d = int(pages.shape[0]), int(ips) * DSA_INDEX_DIM
    data = pages[:, :d]
    if preshuffle:
        data = data.reshape(n, int(ips) // 16, DSA_INDEX_DIM // 16, 16, 16).permute(0, 1, 3, 2, 4).reshape(n, d)
    return torch.cat([data, pages[:, d:]], 1).reshape(n, int(ips), DSA_INDEX_DIM + DSA_INDEX_SCALE)


def index_k_values(env, kv, lay, lcs):
    """The layer's index-K entries of every token of ``kv`` (and the reserved row / page 0) as float32, for the
    KV-write check: MiniMax bf16 rows (the main K / V rows); DSA index pages (bytes, block layout)."""
    import torch
    buf, ips, _ = env.index_k
    dev = buf.device
    if lay["kind"] == "minimax_bf16":
        rows = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev)] + [r.to(dev) for r in kv.rows])
        return buf.index_select(0, rows).view(torch.bfloat16).float().clone()
    pages = [torch.zeros(1, dtype=torch.int64, device=dev)]
    for t in kv.token_ids:
        pages.append(lcs.index_k_pages_of(t.to(torch.int64), int(ips)).to(dev))
    idx = torch.unique(torch.cat(pages))
    sel = buf.index_select(0, idx)
    return dsa_rowmajor(sel, int(ips), lay["kind"] == "dsa_fp8_preshuffle16").float().clone()


def patch_index_k_write(cs, R):
    """GLM-I7 (SGLang half) / dev_gv F-9: the KV-write check of a layer with its own index-K cache compares that cache
    too, as a second cache: ``kv_format`` {"kv": main format, "index_k": format}, ``kv_values`` {"kv", "index_k"} ->
    mp_harness's per-cache check (``kv_write:<cache>[i]``, each cache in its own format; the main cache judged exactly
    as before). The pinned check compared main K / V only (a skipped / wrong index-K write was invisible: the
    output checks cannot see it -- the written row's block is always selected). Layers without a compared index-K
    cache: the pinned functions (a string format)."""
    D = getattr(cs, "DecoderCases", None)
    od = (getattr(D, "__dict__", None) or {})
    orig_fmt, orig_vals = od.get("kv_format"), od.get("kv_values")
    if orig_fmt is None or orig_vals is None or getattr(orig_fmt, "__wrapped__", None) is not None:
        return

    def kv_format(self):
        lay = index_k_layout(self.env)
        main = orig_fmt(self)
        return main if lay["kind"] is None else {"kv": main, "index_k": lay["fmt"]}

    def kv_values(self, kv):
        lay = index_k_layout(self.env)
        if lay["kind"] is None:
            return orig_vals(self, kv)
        import torch
        main = orig_fmt(self)
        dt = {"bf16": torch.bfloat16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz,
              "fp8_e4m3fn": torch.float8_e4m3fn}[main]
        env = self.env
        rows = torch.cat([torch.zeros(1, dtype=torch.int64, device=env.device)] + list(kv.rows))
        k = env.k_bytes.index_select(0, rows).view(dt).float()
        v = env.v_bytes.index_select(0, rows).view(dt).float()
        out = torch.cat([k.reshape(k.shape[0], k.shape[1], -1), v.reshape(v.shape[0], v.shape[1], -1)], -1).clone()
        return {"kv": out, "index_k": index_k_values(env, kv, lay, cs.lcs)}

    kv_format.__wrapped__ = orig_fmt
    kv_values.__wrapped__ = orig_vals
    D.kv_format = kv_format
    D.kv_values = kv_values


# ---------------------------------------------------------------------------------------------------------------
# F-10 (dev_gv): a multimodal checkpoint (Qwen3.5 / MiniMax-M3 VL wrappers) keeps the decoder's config under
# text_config; the layer rebuild must read the level the model passed its decoder layers
# ---------------------------------------------------------------------------------------------------------------

class _View:
    """``obj`` with some attributes replaced; every other attribute read is the object's own."""

    def __init__(self, obj, **over):
        object.__setattr__(self, "_mk_obj", obj)
        object.__setattr__(self, "_mk_over", over)

    def __getattr__(self, name):
        over = object.__getattribute__(self, "_mk_over")
        if name in over:
            return over[name]
        return getattr(object.__getattribute__(self, "_mk_obj"), name)


def text_config(mr, R):
    """(text config, top config) of the worker: SGLang's ``model_config.hf_text_config`` -- the config its VL wrappers
    usually hand their language model (``get_hf_text_config``: the text_config / llm_config / language_config /
    thinker_config sub-config, converted from a dict in place; the config itself for a plain model). (None, hf) when
    the two are one object or SGLang has no ``hf_text_config``: the pinned reads unchanged."""
    mc = getattr(mr, "model_config", None)
    hf = getattr(mc, "hf_config", None)
    txt = getattr(mc, "hf_text_config", None)
    if txt is None or txt is hf:
        return None, hf
    return txt, hf


def _int_layers(cfg):
    v = getattr(cfg, "num_hidden_layers", None)
    return isinstance(v, int) and not isinstance(v, bool) and not isinstance(cfg, dict)


def _same_level(rec, cfg):
    return rec is cfg or (type(rec) is type(cfg)
                          and getattr(rec, "num_hidden_layers", None) == getattr(cfg, "num_hidden_layers", None)
                          and getattr(rec, "model_type", None) == getattr(cfg, "model_type", None))


def text_runner(mr, R, native_layer=None, lcs=None):
    """``mr`` itself, or a view of it whose ``model_config.hf_config`` is the text config: the level the model passed
    its decoder layers. SGLang VL models pass either the text sub-config or the parent (hf_transformers/common.py
    ``_patch_text_config``), so (review5 R5-3): the native layer's recorded constructor config decides when recorded
    (the text level -> the view; the parent, with an integer layer count -> the runner itself, the pinned path; anything
    else refused); unrecorded: a parent with an integer ``num_hidden_layers`` keeps the pinned path, one without it
    (Qwen3.5 / MiniMax-M3 VL: dev_gv F-10) gets the text level, which must then have one (else refused)."""
    txt, hf = text_config(mr, R)
    if txt is None:
        return mr
    args = lcs.ctor_args(native_layer) if (lcs is not None and native_layer is not None) else None
    rec = args.get("config") if isinstance(args, dict) and "_error" not in args else None
    if rec is not None:
        if _same_level(rec, txt) and _int_layers(txt):
            return _View(mr, model_config=_View(mr.model_config, hf_config=txt))
        if _same_level(rec, hf) and _int_layers(hf):
            return mr
        raise R.FixError(f"{SCRIPT}: the native layer was built with a {type(rec).__name__} config "
                         f"(model_type {getattr(rec, 'model_type', None)!r}), neither the worker's text config "
                         f"{type(txt).__name__} ({getattr(txt, 'model_type', None)!r}) nor its top config "
                         f"{type(hf).__name__} with an integer num_hidden_layers: refused")
    if _int_layers(hf):
        return mr
    if not _int_layers(txt):
        raise R.FixError(f"{SCRIPT}: model_config.hf_text_config ({type(txt).__name__}) of the multimodal "
                         f"{type(hf).__name__} has no integer num_hidden_layers: the decoder level is unknown")
    return _View(mr, model_config=_View(mr.model_config, hf_config=txt))


def patch_text_config(cs, env, R):
    """``LayerEnv._build_layer`` (the candidate / overlay rebuild: layer count of the neighbour stack, the
    ``stage_facts`` config, the fallback constructor ``config``) and ``cases_sglang._forward_extras`` (the
    ``zero_allocator`` size) read ``runner.model_config.hf_config``; on a multimodal checkpoint that is the VL wrapper's
    config (no ``num_hidden_layers``: dev_gv F-10), so they get the text level. A plain model (``hf_text_config is
    hf_config``): the pinned functions with the runner itself (unchanged). DSv4's own ``_build_layer`` (a mixin earlier in
    the MRO) is untouched."""
    orig_bl = env.__dict__.get("_build_layer")
    if orig_bl is not None and getattr(orig_bl, "__wrapped__", None) is None:
        def _build_layer(self, layer_cls, mr, prefix, native_layer=None, ctor=None):
            return orig_bl(self, layer_cls, text_runner(mr, R, native_layer, getattr(cs, "lcs", None)), prefix,
                           native_layer=native_layer, ctor=ctor)

        _build_layer.__wrapped__ = orig_bl
        env._build_layer = _build_layer
    orig_fx = getattr(cs, "_forward_extras", None)
    if orig_fx is not None and getattr(orig_fx, "__wrapped__", None) is None:
        def _forward_extras(layer, runner):
            return orig_fx(layer, text_runner(runner, R))

        _forward_extras.__wrapped__ = orig_fx
        cs._forward_extras = _forward_extras


WORKER_KEYS = ("served_override_sha256", "architectures", "model_class")


def worker_identity(mr):
    """What the worker was served and built (dev_gv F-4): the model override SGLang parsed
    (``ModelConfig.model_override_args``, canonical JSON, and its sha256: the vehicle override of MM-I10 / QW-I7 as it
    reached SGLang), ``hf_config.architectures`` after it, and the model class (``type(runner.model)``). The same
    function writes the reference stamp and checks it, so the two cannot drift."""
    mc = getattr(mr, "model_config", None)
    over = getattr(mc, "model_override_args", None)
    canon = json.dumps(over if isinstance(over, dict) else {}, sort_keys=True, separators=(",", ":"), default=str)
    arch = getattr(getattr(mc, "hf_config", None), "architectures", None)
    m = getattr(mr, "model", None)
    return {"served_override": canon,
            "served_override_sha256": hashlib.sha256(canon.encode()).hexdigest(),
            "architectures": [str(a) for a in arch] if isinstance(arch, (list, tuple)) else [],
            "model_class": f"{type(m).__module__}.{type(m).__qualname__}" if m is not None else None}


def stamp_problems(stamp, env, st, R):
    """Why a reference's ``mk_sgl_fix`` stamp does not match this task's r1 files and this worker: the r1 files' shas
    (the generator's identity: synth_ref's cache key does not hash them), MRoPE, the state-slot binding (a hybrid
    worker), the vehicle's layer count."""
    out = []
    want = R.identity(os.path.join(st.task, "hooks"))["files"]   # PORT: the r1 files live in <task>/hooks/ (the stamp hashes them there: prefix_live_sglang_r1 R.identity(HERE)); MKUT8 T07
    if stamp.get("files") != want:
        out.append(f"generated by r1 files {stamp.get('files')}, this task holds {want}")
    mr = getattr(env, "runner", None)
    live = bool(getattr(mr, MROPE_MARK, False))
    if bool(stamp.get("mrope")) != live:
        out.append(f"generated with MRoPE {bool(stamp.get('mrope'))}, this worker's model has MRoPE {live}")
    if mr is not None and bool(stamp.get("state_slots")) != bool(is_hybrid(mr)):
        out.append(f"generated with state slots {bool(stamp.get('state_slots'))}, this worker is hybrid "
                   f"{bool(is_hybrid(mr))}")
    layers = _layers(mr) if mr is not None else None
    if layers is not None and stamp.get("vehicle_layers") != len(layers):
        out.append(f"generated on a {stamp.get('vehicle_layers')}-layer vehicle, this worker has {len(layers)}")
    if mr is not None:                             # F-4: the served override, the architectures, the model class
        live = worker_identity(mr)
        for k in WORKER_KEYS:
            if stamp.get(k) != live[k]:
                out.append(f"generated with {k} {stamp.get(k)!r}, this worker has {live[k]!r}")
    if not st.dsv4 and getattr(env, "layer", None) is not None and getattr(env, "pool", None) is not None:
        kind = index_k_layout(env)["kind"]          # F-9 / GLM-I7: the index-K pages' layout (record = seed)
        if stamp.get("index_k") != kind:
            out.append(f"generated with index-K layout {stamp.get('index_k')!r}, this worker has {kind!r}")
    return out


def patch_stream_in(cs, R):
    """GLM-I16: ``cases_sglang.DecoderCases._stream_in`` (the residual-stream baseline of the ``decoder_residual``
    comparison) for a first layer (residual None): the input is the complete embedding, replicated on every rank
    (``LayerEnv.stream_in``: "None: a first layer, ``partial_in`` is the complete embedding"), so the stream is that
    embedding itself, not its TP all-reduce (TP x the embedding). Every other call: the pinned code."""
    D = getattr(cs, "DecoderCases", None)
    orig = (getattr(D, "__dict__", None) or {}).get("_stream_in")
    if orig is None:          # not the pinned cases_sglang (install sha-checks that one; its class defines it)
        return
    if getattr(orig, "__wrapped__", None) is not None:
        return

    def _stream_in(self, a, kw):
        c = self.compare
        residual = a[int(c["residual_arg"])] if int(c["residual_arg"]) < len(a) else kw.get("residual")
        if residual is None:
            hidden = a[int(c["hidden_arg"])] if int(c["hidden_arg"]) < len(a) else kw.get("hidden_states")
            return hidden.float().contiguous()
        return orig(self, a, kw)

    _stream_in.__wrapped__ = orig
    D._stream_in = _stream_in


def patch_top(cv, st, R):
    """The harness's own ``DecoderCases.setup`` (the class the task's cases.py instantiates): after the pinned setup,
    the reference stamp (a reference generated without these repairs is refused), MRoPE on the layer under test
    (it may be a candidate built after the worker), the deterministic-inference scope (QW-I10)."""
    cls = cv.DecoderCases
    if cls.__dict__.get(R.MARK) == R.GEN:
        return
    orig = cls.setup

    def setup(self, h, meta, rank, world):
        orig(self, h, meta, rank, world)
        env = self.env
        ref = getattr(env, "ref", None)
        if ref is not None:
            stamp = ref.get(R.STAMP_KEY) if isinstance(ref, dict) else None
            if not (isinstance(stamp, dict) and stamp.get("generation") == R.GEN):
                raise R.FixError(f"{R.GEN}: the task's reference was generated without the sgl_fix repairs "
                                 f"({R.STAMP_KEY} {stamp!r}): a stale synth_ref cache; regenerate it (capture)")
            for why in stamp_problems(stamp, env, st, R):
                raise R.FixError(f"{R.GEN}: {why}: the cached reference is not this harness's (regenerate it: capture)")
        mr = getattr(env, "runner", None)
        if mr is not None and getattr(mr, MROPE_MARK, False):
            wrap_layer_mrope(env.layer)
        want = deterministic_wanted(st.engine)
        bi = BiScope(want)
        if bi.deployed:
            fwd = env.forward

            def forward(*a, **k):
                with bi.layer():
                    return fwd(*a, **k)

            forward.__wrapped__ = fwd
            env.forward = forward
            bi.harness_default()
        self._mk_r1_bi = bi

    setup.__wrapped__ = orig
    cls.setup = setup
    setattr(cls, R.MARK, R.GEN)
