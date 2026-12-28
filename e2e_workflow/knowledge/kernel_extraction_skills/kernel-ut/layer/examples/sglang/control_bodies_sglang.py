#!/usr/bin/env python3
"""EXAMPLE, NOT A DEPENDENCY (MKSLIM4-A): the SGLang control bodies of ``layer/tools/plan_controls.py``.

WRITTEN FOR SGLang 0.5.23.dev20261126+g512127045d (commit 512127045d; row T15), SGLang 0.0.0+gca4bedfffa (commit
ca4bedfffa; row T07) and SGLang 0.0.0+g5d9c956f8e (commit 5d9c956f8e, gfx942; row T05); the bodies are OLD
``fw_sglang.py`` SKIP_ALL_REDUCE / SKIP_ALL_REDUCE_FUSED / KV_SCALE / KV_READ_SCALE at 044c6464 (== the in-tree
``examples/sglang/hooks/fw_sglang.py`` ones), moved verbatim out of the tool: the rendered
``controls/<name>/mk_adapter.py`` of every SGLang task is byte for byte the one the tool wrote before.

What it encodes about SGLang (framework internals; adapt a copy for another build, see
``references/layer-framework.md`` §7 "Control bodies"):

* ``sglang.srt.distributed.parallel_state`` ``get_tp_group`` / ``get_attn_tp_group`` / ``get_moe_tp_group`` and
  their ``all_reduce``, ``fused_allreduce_rmsnorm`` / ``fused_allreduce_rmsnorm_quant_per_group`` (None = "backend
  cannot service the request", answered by the unfused fallback);
* RadixAttention's ``v_scale`` / ``v_scale_float`` (kv_scale);
* ``sglang.srt.model_executor.forward_context.get_token_to_kv_pool().get_key_buffer`` and ``attn.layer_id``
  (kv_read_scale on an MLA latent pool).

Contract with the tool (``plan_controls.framework_controls``): ``WRITTEN_FOR``, ``V_SCALE_SUFFIXES``,
``CONTROL_BODIES`` (every task of this framework), ``PLAN_BODIES`` (merged by the SGLang plan step). Pure data.

``DRAFT_CONTROL_BODIES`` (MKDRAFT-3, DRAFTER_DESIGN 6; WRITTEN FOR SGLang 0.0.0+gca4bedfffa, commit ca4bedfffa, the
first drafter target GLM-5.3 NextN): the bodies of the ``custom`` controls of family ``sglang_dsa_draft`` --
``swap_entry_norms``, ``seed_row0``, ``seed_count_by_position`` -- for a drafter task's hook ``control_body(kind, env)``.
(MKDRAFT5-ctl: ``FAMILY_CONTROLS`` at the end of this file wires them, and the rope / hidden / seed_out / stale /
draft-KV bodies, into ``plan_controls`` for every required control of the family.) Same ``_bug(layer)`` form as the
bodies above (``plan_controls.render_control`` renders them around the rebound
entry owner ``sglang.srt.models.deepseek_nextn:DeepseekModelNextN``). They are NOT merged into CONTROL_BODIES /
PLAN_BODIES (no target task renders them). What they encode about ca4 (``models/deepseek_nextn.py``):

* the entry owner holds ``enorm`` / ``hnorm`` (RMSNorm, ``.weight``) and the inner layer ``decoder``;
* ``forward`` calls ``self.decoder(positions, h, forward_batch, zero_allocator, prev_topk_indices=...)`` and passes
  the reused seed (``IndexTopKShareState.from_mtp_carry``: ``spec_info.dsa_topk_indices`` iff
  ``forward_batch.reuse_dsa_topk_indices``) as the ``prev_topk_indices`` KEYWORD; None on a draft extend;
* the seed the decode consumes is ``[rows >= T, width]`` int32 in sequence-position space, ``-1`` padded (after the
  backend's ``prepare_mtp_seed_indices``; re-check both on another build).
A changed call (positional seed, another keyword) makes the seed bodies a no-op: the control is then not caught and
the Contract stops on a weak control (fail closed), never a silent pass.
"""

WRITTEN_FOR = {"sglang": "0.5.23.dev20261126+g512127045d, 0.0.0+gca4bedfffa, 0.0.0+g5d9c956f8e (bodies: OLD 044c6464)"}

V_SCALE_SUFFIXES = (".v_scale",)


# from: kernel-ut layer/tools/plan_controls.py:SGL_SKIP_ALL_REDUCE @d677b07b (OLD fw_sglang.py @044c6464)
SGL_SKIP_ALL_REDUCE = '''    from sglang.srt.distributed import parallel_state as ps
    groups = [ps.get_tp_group()]
    for name in ("get_attn_tp_group", "get_moe_tp_group"):
        fn = getattr(ps, name, None)
        try:
            g2 = fn() if fn is not None else None
        except Exception:
            g2 = None
        if g2 is not None and all(g2 is not g for g in groups):
            groups.append(g2)
    saved = []
    for g in groups:
        saved.append((g, "all_reduce" in g.__dict__, g.__dict__.get("all_reduce")))
        g.all_reduce = lambda x, *a, **k: x
    try:
        yield
    finally:
        for g, had, orig in saved:
            if had:
                g.all_reduce = orig
            else:
                del g.all_reduce
'''


# from: kernel-ut layer/tools/plan_controls.py:SGL_SKIP_ALL_REDUCE_FUSED @d677b07b (OLD fw_sglang.py @044c6464)
SGL_SKIP_ALL_REDUCE_FUSED = '''    from sglang.srt.distributed import parallel_state as ps
    groups = [ps.get_tp_group()]
    for name in ("get_attn_tp_group", "get_moe_tp_group"):
        fn = getattr(ps, name, None)
        try:
            g2 = fn() if fn is not None else None
        except Exception:
            g2 = None
        if g2 is not None and all(g2 is not g for g in groups):
            groups.append(g2)
    saved = []
    # the plain all-reduce returns its input; the fused all-reduce + RMSNorm entry points (a deployment with the
    # custom all-reduce fusion reduces through them, not through all_reduce) return None, which SGLang documents as
    # "backend cannot service the request" and answers with its unfused fallback -- through the patched all_reduce
    patch = {"all_reduce": lambda x, *a, **k: x}
    for name in ("fused_allreduce_rmsnorm", "fused_allreduce_rmsnorm_quant_per_group"):
        patch[name] = lambda *a, **k: None
    for g in groups:
        for name, fn in patch.items():
            if name != "all_reduce" and not hasattr(g, name):
                continue
            saved.append((g, name, name in g.__dict__, g.__dict__.get(name)))
            setattr(g, name, fn)
    try:
        yield
    finally:
        for g, name, had, orig in saved:
            if had:
                setattr(g, name, orig)
            else:
                delattr(g, name)
'''


# from: kernel-ut layer/tools/plan_controls.py:SGL_KV_SCALE @d677b07b (OLD fw_sglang.py @044c6464)
SGL_KV_SCALE = '''    attn = _get(layer, PATH)
    t = attn.v_scale.data if torch.is_tensor(getattr(attn, "v_scale", None)) else None
    saved = t.clone() if t is not None else None
    saved_f = getattr(attn, "v_scale_float", None)
    if t is not None:
        t.mul_(FACTOR)
    if saved_f is not None:
        attn.v_scale_float = saved_f * FACTOR
    try:
        yield
    finally:
        if t is not None:
            t.copy_(saved)
        if saved_f is not None:
            attn.v_scale_float = saved_f
'''


# from: kernel-ut layer/tools/plan_controls.py:SGL_KV_READ_SCALE @d677b07b (OLD fw_sglang.py @044c6464)
SGL_KV_READ_SCALE = '''    from sglang.srt.model_executor import forward_context as _fc
    attn = _get(layer, PATH)
    pool = _fc.get_token_to_kv_pool()
    lid = int(attn.layer_id)
    orig = pool.get_key_buffer
    had = "get_key_buffer" in vars(pool)

    def _scaled(layer_id, *a, **k):
        buf = orig(layer_id, *a, **k)
        if int(layer_id) != lid:
            return buf
        return (buf.to(torch.float32) * FACTOR).to(buf.dtype)
    pool.get_key_buffer = _scaled
    try:
        yield
    finally:
        if had:
            pool.get_key_buffer = orig
        else:
            del pool.get_key_buffer
'''


# the bodies every SGLang task renders with (== OLD frameworks.REGISTRY["sglang"].control_bodies)
CONTROL_BODIES = {"skip_all_reduce": SGL_SKIP_ALL_REDUCE, "kv_scale": SGL_KV_SCALE}

# merged by the SGLang plan step (== OLD fw_sglang.EXTRA_CONTROL_BODIES)
PLAN_BODIES = {"skip_all_reduce_fused": SGL_SKIP_ALL_REDUCE_FUSED, "kv_read_scale": SGL_KV_READ_SCALE}


# MKDRAFT-3: the custom control bodies of family sglang_dsa_draft (DRAFTER_DESIGN 6), around the entry owner
SGL_DRAFT_SWAP_ENTRY_NORMS = '''    a = layer.enorm.weight.data
    b = layer.hnorm.weight.data
    saved = a.clone()
    a.copy_(b)
    b.copy_(saved)
    try:
        yield
    finally:
        b.copy_(a)
        a.copy_(saved)
'''


SGL_DRAFT_SEED_ROW0 = '''    dec = layer.decoder
    had = "forward" in vars(dec)
    orig = dec.forward

    def _fwd(*a, **k):
        p = k.get("prev_topk_indices")
        if torch.is_tensor(p) and p.dim() == 2 and p.shape[0] > 1:
            k["prev_topk_indices"] = p[:1].expand_as(p).contiguous()
        return orig(*a, **k)
    dec.forward = _fwd
    try:
        yield
    finally:
        if had:
            dec.forward = orig
        else:
            del dec.forward
'''


SGL_DRAFT_SEED_COUNT_BY_POSITION = '''    dec = layer.decoder
    had = "forward" in vars(dec)
    orig = dec.forward

    def _fwd(positions, *a, **k):
        p = k.get("prev_topk_indices")
        if torch.is_tensor(p) and p.dim() == 2 and p.numel() and torch.is_tensor(positions):
            n = min(int(positions.shape[0]), int(p.shape[0]))
            col = torch.arange(p.shape[1], device=p.device, dtype=torch.int64)[None, :]
            cnt = torch.clamp(positions[:n].to(device=p.device, dtype=torch.int64) + 1, max=p.shape[1])[:, None]
            q = p.clone()
            q[:n] = torch.where(col < cnt, col, torch.full_like(col, -1)).to(p.dtype)
            k["prev_topk_indices"] = q
        return orig(positions, *a, **k)
    dec.forward = _fwd
    try:
        yield
    finally:
        if had:
            dec.forward = orig
        else:
            del dec.forward
'''


# the drafter task's hook control_body(kind, env) returns these (never merged into CONTROL_BODIES / PLAN_BODIES)
DRAFT_CONTROL_BODIES = {"swap_entry_norms": SGL_DRAFT_SWAP_ENTRY_NORMS, "seed_row0": SGL_DRAFT_SEED_ROW0,
                        "seed_count_by_position": SGL_DRAFT_SEED_COUNT_BY_POSITION}


# ======================================================================================================================
# MKDRAFT3-tv (session mkdraft3, item tv): SGLang TARGET_VERIFY negative controls, category ``tv_block``.
# A separate block: nothing above is changed, and these bodies are NOT merged into CONTROL_BODIES / PLAN_BODIES /
# DRAFT_CONTROL_BODIES (no decode task renders them).
#
# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa: ``models/deepseek_v2.py`` DeepseekV2DecoderLayer,
# ``models/deepseek_v4.py``, ``models/qwen3.py``) and SGLang 0.0.0+g5d9c956f8e (commit 5d9c956f8e:
# ``models/deepseek_v4_platform_stage.py``), read only. What they encode about SGLang:
#
# * the decoder layer calls its attention as ``self.self_attn(...)`` with ``positions`` and ``forward_batch`` -- by
#   keyword (DeepseekV2, DSv4 boundary path, Qwen3) or by position (DSv4 platform stage ``self.self_attn(positions, x,
#   forward_batch)``): the bodies bind the call to ``self_attn.forward``'s own signature, never to an assumed order;
# * a verify batch is ``forward_batch.forward_mode.is_target_verify()``, T = R x Q token rows request-major
#   (``fw_sglang_verify.py``: ``positions`` = P_r + arange(Q), ``out_cache_loc`` [T] = the slots of P_r .. P_r+Q-1,
#   ``seq_lens`` [R] = the committed prefixes P_r); Q = T // R (a CUDA-graph padded batch pads both);
# * the in-block causality (row r*Q + j sees P_r + j + 1 keys, the MKM2B-2 R5 rule) comes from the backend's verify
#   metadata, built before the layer runs: a layer-level body cannot change it, so the "row reads a LATER row of its
#   block" control (candidate (a)) is NOT provided (it would be a no-op on every backend that precomputes its
#   metadata -- a weak control).
#
# The two bodies (``_bug(layer)`` form, rendered by ``tools/plan_controls.py:render_control(target, name, "custom",
# bug, bodies={"custom": TV_BLOCK_CONTROL_BODIES[name]})`` around the task's ``candidate_bind.target``; the
# controls.json entry is ``{"checks": TV_BLOCK_CHECKS[name], "bug": ..., "category": "tv_block"}``):
#
# * ``tv_block_pos0``: every row of a verify block gets its block's FIRST position (P_r for all Q rows): the bug of a
#   kernel that takes one position per request (decode style) on a verify step. Checks eager + sequence.
# * ``tv_block_skip_last_slot``: the KV of the LAST row of each verify block (slot ``out_cache_loc[r*Q + Q-1]``) is
#   restored after the attention ran, i.e. never written: the bug of a kernel that writes Q-1 rows. Only a later step
#   reads it (the accept-all sequence commits the block): check sequence. The rows come from the task's own hook
#   ``kv_rows(layer, args, kwargs)`` (only the token-row pools: an entry with exactly T rows; page-level entries such
#   as the DSA index-K pages are left alone); no token-row pool -> RuntimeError (the control cannot run: FAIL).
#
# Both are no-ops on a non-verify batch and when the call does not bind (another signature): the control is then not
# caught and the judge FAILs it (weak control -> fail), never a silent pass. The judge counts a ``tv_block`` control
# only when one of its failing cases is a target_verify case (``judge/controls.py:PHASE_AIMED``).
SGL_TV_BLOCK_POS0 = '''    import inspect as _insp
    attn = layer.self_attn
    had = "forward" in vars(attn)
    orig = attn.forward
    sig = _insp.signature(orig)

    def _fwd(*a, **k):
        try:
            b = sig.bind(*a, **k)
        except TypeError:
            return orig(*a, **k)
        fb = b.arguments.get("forward_batch")
        pos = b.arguments.get("positions")
        mode = getattr(fb, "forward_mode", None)
        sl = getattr(fb, "seq_lens", None)
        if torch.is_tensor(pos) and pos.dim() == 1 and torch.is_tensor(sl) and mode is not None \\
                and mode.is_target_verify():
            R, T = int(sl.shape[0]), int(pos.shape[0])
            if R and T % R == 0 and T // R > 1:
                Q = T // R
                b.arguments["positions"] = pos.view(R, Q)[:, :1].expand(R, Q).reshape(T).contiguous()
        return orig(*b.args, **b.kwargs)
    attn.forward = _fwd
    try:
        yield
    finally:
        if had:
            attn.forward = orig
        else:
            del attn.forward
'''


SGL_TV_BLOCK_SKIP_LAST_SLOT = '''    import importlib.util as _ilu
    import inspect as _insp
    import os as _os
    import sys as _sys
    attn = layer.self_attn
    had = "forward" in vars(attn)
    orig = attn.forward
    sig = _insp.signature(orig)

    def _task_hooks():
        task = _os.environ["MK_TASK_DIR"]
        path = _os.path.join(task, "layer_hooks.py")
        real = _os.path.realpath(path)
        for m in list(_sys.modules.values()):
            f = getattr(m, "__file__", None)
            if isinstance(f, str) and _os.path.realpath(f) == real:
                return m
        spec = _ilu.spec_from_file_location("_mk_tvb_layer_hooks", path)
        m = _ilu.module_from_spec(spec)
        _sys.modules["_mk_tvb_layer_hooks"] = m
        added = task not in _sys.path
        if added:
            _sys.path.insert(0, task)
        try:
            spec.loader.exec_module(m)
        except BaseException:
            _sys.modules.pop("_mk_tvb_layer_hooks", None)
            raise
        finally:
            if added and task in _sys.path:
                _sys.path.remove(task)
        return m

    def _fwd(*a, **k):
        try:
            b = sig.bind(*a, **k)
        except TypeError:
            return orig(*a, **k)
        fb = b.arguments.get("forward_batch")
        mode = getattr(fb, "forward_mode", None)
        sl, loc = getattr(fb, "seq_lens", None), getattr(fb, "out_cache_loc", None)
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if capturing or mode is None or not mode.is_target_verify() or not torch.is_tensor(sl) \\
                or not torch.is_tensor(loc):
            return orig(*b.args, **b.kwargs)
        R, T = int(sl.shape[0]), int(loc.shape[0])
        if not R or T % R or T // R < 2:
            return orig(*b.args, **b.kwargs)
        Q = T // R
        rows = _task_hooks().kv_rows(layer, (), {"forward_batch": fb}) or {}
        saved = []
        for name in sorted(rows):
            t, dim, idx = rows[name]
            idx = idx.reshape(-1).to(device=t.device, dtype=torch.long)
            if int(idx.numel()) != T:
                continue        # not token rows (e.g. index-K pages): left alone
            if t.is_floating_point() and t.element_size() == 1:
                t = t.view(torch.uint8)
            dim = int(dim) % t.dim()
            last = idx.view(R, Q)[:, Q - 1].contiguous()
            saved.append((t, dim, last, t.index_select(dim, last).clone()))
        if not saved:
            raise RuntimeError("tv_block_skip_last_slot: kv_rows names no token-row pool (an entry with T = "
                               f"{T} rows) for this verify step: the control cannot run")
        out = orig(*b.args, **b.kwargs)
        for t, dim, last, s in saved:
            t.index_copy_(dim, last, s)
        return out
    attn.forward = _fwd
    try:
        yield
    finally:
        if had:
            attn.forward = orig
        else:
            del attn.forward
'''


# the bodies of the family controls of category tv_block (families sglang_dsa_decoder, dsv4_hc_unfused_sglang,
# dsv4_hc_fused_sglang, decoder_residual_1pool on SGLang), and the checks each must fail
TV_BLOCK_CONTROL_BODIES = {"tv_block_pos0": SGL_TV_BLOCK_POS0, "tv_block_skip_last_slot": SGL_TV_BLOCK_SKIP_LAST_SLOT}
TV_BLOCK_CHECKS = {"tv_block_pos0": ["eager", "sequence"], "tv_block_skip_last_slot": ["sequence"]}
TV_BLOCK_BUGS = {
    "tv_block_pos0": "every row of a target_verify block gets its block's first position (P_r for all Q rows)",
    "tv_block_skip_last_slot": "the KV of the last row of each target_verify block is never written (slot "
                               "out_cache_loc[r*Q + Q-1] restored after the attention)",
}


# ======================================================================================================================
# MKDRAFT5-ctl (session mkdraft5, sub-agent d5ctl): EVERY required control of family sglang_dsa_draft, rendered by
# ``tools/plan_controls.py`` (``family_control_plan``) for a drafter task (meta.family.id sglang_dsa_draft). A separate
# block: nothing above is changed (CONTROL_BODIES / PLAN_BODIES / DRAFT_CONTROL_BODIES / TV_BLOCK_* are byte for byte
# the same; no target task renders anything below).
#
# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa: ``models/deepseek_nextn.py`` DeepseekModelNextN,
# ``layers/attention/index_topk_share.py``), read only. What the bodies encode about ca4 (re-check on another build):
#
# * the rebound entry owner's ``forward(self, input_ids, positions, forward_batch, input_embeds=None)``; the drafter
#   replay calls ``type(owner).forward(owner, forward_batch.input_ids, positions, forward_batch, input_embeds=e)``
#   with ``forward_batch.positions`` the same tensor as ``positions``;
# * h (the family input ``hidden_prev``) is NOT an argument: the forward reads ``forward_batch.spec_info.hidden_states``;
# * the reused seed (family input ``seed_topk``, draft_decode) reaches the decoder as its ``prev_topk_indices`` keyword
#   (``IndexTopKShareState.from_mtp_carry``: ``spec_info.dsa_topk_indices`` iff ``forward_batch.reuse_dsa_topk_indices``),
#   None on a draft extend;
# * a draft extend (``forward_batch.forward_mode.is_draft_extend_v2()``) publishes its seed (family output ``seed_out``)
#   into ``spec_info.dsa_seed_topk_capture`` (``IndexTopKShareState.publish`` / ``forward_mha`` -> ``write_mtp_seed``:
#   whole rows, ``-1`` padded); the judge reads rows ``[:T]`` after the call;
# * the draft KV pools: the task hook ``kv_rows(layer, args, kwargs)`` names them by kv.json key (``...attn_mqa`` MLA
#   latent, ``...attn_mqa.index_k`` DSA index-K pages) with the rows / pages this call writes.
#
# Two body forms (``FAMILY_CONTROLS[...]["controls"][id]["form"]``):
#
# * ``bug``: the ``_bug(layer)`` context manager of ``plan_controls.render_control`` (as DRAFT_CONTROL_BODIES);
# * ``call``: ``_call(layer, run, args, kwargs)`` of ``plan_controls.render_call_control``: ``_bind(layer, args, kwargs)``
#   gives the forward's ``inspect.BoundArguments`` (self included, defaults applied), ``run(b)`` the native forward on
#   them; ``PARAMS`` is the family control's ``params`` dict. Used where the bug needs the call's own inputs / outputs.
#
# A body that cannot find what it acts on (no positions tensor, no spec_info.hidden_states, no seed capture buffer on a
# draft extend, no draft pool in kv_rows) RAISES: the case errors, the control is not caught and the judge FAILs it
# (fail closed), never a silent no-op pass.

# rope_shift_4096 / rope_shift_1 (category rope; family: shift input:positions by params.amount): the positions the
# call is given (and forward_batch.positions when it is another tensor) + amount, in place, restored after the forward
# (device ops: a captured graph adds and restores too). Every RoPE / position consumer of the entry + decoder sees it.
SGL_DRAFT_SHIFT_POSITIONS = '''def _call(layer, run, args, kwargs):
    b = _bind(layer, args, kwargs)
    pos = b.arguments.get("positions")
    if not torch.is_tensor(pos):
        raise RuntimeError("rope shift control: the forward got no positions tensor (another signature?)")
    ts = [pos]
    fbp = getattr(b.arguments.get("forward_batch"), "positions", None)
    if torch.is_tensor(fbp) and fbp.untyped_storage().data_ptr() != pos.untyped_storage().data_ptr():
        ts.append(fbp)
    saved = [t.clone() for t in ts]
    for t in ts:
        t.add_(int(PARAMS["amount"]))
    try:
        return run(b)
    finally:
        for t, s in zip(ts, saved):
            t.copy_(s)
'''


# hidden_off_by_one (category hidden_align; family: roll input:hidden_prev, params dim / shift): h replaced for the
# call by torch.roll(h, shift, dim) (row t gets h_{t-1}); the framework's tensor is not written, the attribute is put
# back after the forward. A single-row call (R 1 draft decode) is unchanged by a roll: the extend cases see it.
SGL_DRAFT_ROLL_HIDDEN_PREV = '''def _call(layer, run, args, kwargs):
    b = _bind(layer, args, kwargs)
    si = getattr(b.arguments.get("forward_batch"), "spec_info", None)
    h = getattr(si, "hidden_states", None)
    if not torch.is_tensor(h):
        raise RuntimeError("hidden_off_by_one control: forward_batch.spec_info.hidden_states is not a tensor")
    rolled = torch.roll(h, shifts=int(PARAMS.get("shift", 1)), dims=int(PARAMS.get("dim", 0)))
    si.hidden_states = rolled
    try:
        return run(b)
    finally:
        if si.hidden_states is rolled:
            si.hidden_states = h
'''


# corrupt_seed_out (category seed_out; family: shift output:seed_out by params.amount): on a draft extend, every valid
# entry (>= 0) of the seed rows THIS forward published into spec_info.dsa_seed_topk_capture[:T] + amount (-1 pads
# kept). The rows it published are found without hooking the publisher: rows [:T] are filled with -2 (never a seed
# value) before the forward, a row holding anything else afterwards was written by it; every other row is restored.
# Branch / residual exact; a draft decode call is untouched (its seed is an input).
SGL_DRAFT_SHIFT_SEED_OUT = '''def _call(layer, run, args, kwargs):
    b = _bind(layer, args, kwargs)
    fb = b.arguments.get("forward_batch")
    mode = getattr(fb, "forward_mode", None)
    ext = getattr(mode, "is_draft_extend_v2", None)
    if not callable(ext) or not ext():
        return run(b)
    buf = getattr(getattr(fb, "spec_info", None), "dsa_seed_topk_capture", None)
    pos = b.arguments.get("positions")
    if not torch.is_tensor(buf) or buf.dim() != 2 or not torch.is_tensor(pos):
        raise RuntimeError("corrupt_seed_out control: a draft extend without a 2-D spec_info.dsa_seed_topk_capture")
    view = buf[: int(pos.shape[0])]
    saved = view.clone()
    view.fill_(-2)
    try:
        out = run(b)
    except BaseException:
        view.copy_(saved)
        raise
    written = (view != -2).any(dim=-1, keepdim=True)
    shifted = torch.where(view >= 0, view + int(PARAMS["amount"]), view)
    view.copy_(torch.where(written, shifted, saved))
    return out
'''


# skip_draft_kv_write (category draft_kv_write; family: skip_write of the draft pools params.pools): the rows / pages
# of the draft pools this call writes (task hook kv_rows, entries whose kv.json key is a pool name or ends with
# ".<pool name>") snapshot before the forward and restored after it, i.e. never written: every row, rejected rows
# included; index_k only where kv_rows names it (draft extend). Not while a CUDA graph is captured (as the generic
# skip_kv_write). A call for which kv_rows names no draft pool raises (the control cannot run).
SGL_DRAFT_SKIP_KV_WRITE = '''def _task_hooks():
    import importlib.util as _ilu
    import os as _os
    import sys as _sys
    task = _os.environ["MK_TASK_DIR"]
    path = _os.path.join(task, "layer_hooks.py")
    real = _os.path.realpath(path)
    for m in list(_sys.modules.values()):
        f = getattr(m, "__file__", None)
        if isinstance(f, str) and _os.path.realpath(f) == real:
            return m
    spec = _ilu.spec_from_file_location("_mk_dkv_layer_hooks", path)
    m = _ilu.module_from_spec(spec)
    _sys.modules["_mk_dkv_layer_hooks"] = m
    added = task not in _sys.path
    if added:
        _sys.path.insert(0, task)
    try:
        spec.loader.exec_module(m)
    except BaseException:
        _sys.modules.pop("_mk_dkv_layer_hooks", None)
        raise
    finally:
        if added and task in _sys.path:
            _sys.path.remove(task)
    return m


def _call(layer, run, args, kwargs):
    b = _bind(layer, args, kwargs)
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return run(b)
    pools = [str(p) for p in PARAMS.get("pools") or ()]
    rows = _task_hooks().kv_rows(layer, args, kwargs) or {}
    pick = {k: v for k, v in rows.items() if any(k == p or str(k).endswith("." + p) for p in pools)}
    if not pick:
        raise RuntimeError(f"skip_draft_kv_write control: kv_rows names no draft pool {pools} for this call "
                           f"(it names {sorted(rows)}): the control cannot run")
    saved = []
    for name in sorted(pick):
        t, dim, idx = pick[name]
        if not torch.is_tensor(t) or not torch.is_tensor(idx):
            raise RuntimeError(f"skip_draft_kv_write control: kv_rows[{name!r}] is not (tensor, dim, index tensor)")
        if t.is_floating_point() and t.element_size() == 1:
            t = t.view(torch.uint8)
        dim = int(dim) % t.dim()
        idx = idx.reshape(-1).to(device=t.device, dtype=torch.long)
        if idx.numel() and (int(idx.max()) >= t.shape[dim] or int(idx.min()) < 0):
            raise RuntimeError(f"skip_draft_kv_write control: kv_rows[{name!r}] index out of range for "
                               f"{tuple(t.shape)} (dim {dim})")
        saved.append((t, dim, idx, t.index_select(dim, idx).clone()))
    out = run(b)
    for t, dim, idx, s in saved:
        t.index_copy_(dim, idx, s)
    return out
'''


# stale_seed (category seed_fresh; family: stale_prev_step of deferred_state.seed_topk): the decoder is handed, instead
# of the seed this draft decode reuses, the seed the PREVIOUS draft decode call of the same seed shape (this control
# module, this process) was given -- a seed buffer not refreshed per cycle. Within one draft cycle every chain step
# reuses the same seed, so only the first chain step of a later cycle (or any later call whose seed differs) sees an
# older seed; the very first call of a shape runs native. The held seed is one buffer per shape updated in place
# (device copy), so a captured graph keeps reading it: under graph replay the same previous-call rule holds. A draft
# extend (no seed) is untouched.
SGL_DRAFT_STALE_SEED = '''    dec = layer.decoder
    had = "forward" in vars(dec)
    orig = dec.forward
    held = globals().setdefault("_MK_STALE_SEED", {})
    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def _fwd(*a, **k):
        p = k.get("prev_topk_indices")
        if torch.is_tensor(p) and p.dim() == 2 and p.numel():
            key = (tuple(p.shape), str(p.dtype), str(p.device))
            prev = held.get(key)
            if prev is None:
                if not capturing:
                    held[key] = p.detach().clone()
            else:
                stale = prev.clone()
                prev.copy_(p)
                k["prev_topk_indices"] = stale
        return orig(*a, **k)
    dec.forward = _fwd
    try:
        yield
    finally:
        if had:
            dec.forward = orig
        else:
            del dec.forward
'''


# corrupt_topk_out (category topk_out; MKDRAFT5-2: a drafter's meta.compare.topk_out is its seed, and the judge's
# check_topk_out requires a control of this NAME). Not a family control: rendered when meta.compare.topk_out is declared
# (``FAMILY_CONTROLS[...]["topk_out_controls"]``). The entry owner returns the post-norm hidden only (no out[1]), so
# the corruption is applied to the seed the forward leaves behind, after the native forward, with the same _corrupt
# as the target's topk_out.CONTROL_BODIES['corrupt_topk_out'] (per row with >= 2 valid entries the first replaced by
# the second, a 1-entry row emptied): draft_extend ``spec_info.dsa_seed_topk_capture[:T]`` in place (rows the forward
# did not publish hold no valid entry and are left as they are); draft_decode ``spec_info.dsa_topk_indices`` (the seed
# it hands on) replaced by a corrupted copy (the caller's seed tensor is never written). Device ops only.
SGL_DRAFT_CORRUPT_TOPK_OUT = '''def _corrupt(t):
    valid = (t >= 0).sum(-1, keepdim=True)
    first = t[:, :1]
    second = t[:, 1:2] if t.shape[-1] > 1 else first
    neg = torch.full_like(first, -1)
    first.copy_(torch.where(valid >= 2, second, torch.where(valid == 1, neg, first)))


def _call(layer, run, args, kwargs):
    b = _bind(layer, args, kwargs)
    fb = b.arguments.get("forward_batch")
    pos = b.arguments.get("positions")
    out = run(b)
    si = getattr(fb, "spec_info", None)
    ext = getattr(getattr(fb, "forward_mode", None), "is_draft_extend_v2", None)
    if callable(ext) and ext():
        buf = getattr(si, "dsa_seed_topk_capture", None)
        if not torch.is_tensor(buf) or buf.dim() != 2 or not torch.is_tensor(pos):
            raise RuntimeError("corrupt_topk_out control: a draft extend without a 2-D spec_info.dsa_seed_topk_capture")
        _corrupt(buf[: int(pos.shape[0])])
    elif bool(getattr(fb, "reuse_dsa_topk_indices", False)):
        s = getattr(si, "dsa_topk_indices", None)
        if not torch.is_tensor(s) or s.dim() != 2:
            raise RuntimeError("corrupt_topk_out control: a draft decode without a 2-D spec_info.dsa_topk_indices")
        c = s.clone()
        _corrupt(c)
        si.dsa_topk_indices = c
    else:
        raise RuntimeError("corrupt_topk_out control: neither a draft extend nor a draft decode reusing the seed")
    return out
'''


# family id -> what this example renders for it (``plan_controls.family_control_plan``): ``inner_prefix`` = the
# attribute path of the inner decoder layer under the rebound class (the generic tp_allreduce / norm / router /
# kv_scale plan runs on the layer weights under it and its paths get the prefix back); ``controls``: family control id
# -> {kind, target (must equal the family's: a drifted family is refused), form, body, bug}. ``bug`` may name
# ``{params}`` keys (formatted with the family control's params).
FAMILY_CONTROLS = {
    "sglang_dsa_draft": {
        "inner_prefix": "decoder.",
        "controls": {
            "swap_entry_norms": {
                "kind": "custom", "target": "param:enorm.weight", "form": "bug", "body": SGL_DRAFT_SWAP_ENTRY_NORMS,
                "bug": "the entry's enorm.weight and hnorm.weight swapped during forward: e normed with hnorm's gain, h "
                       "with enorm's (eh_proj input wrong on every row)"},
            "seed_row0": {
                "kind": "custom", "target": "deferred_state.seed_topk", "form": "bug", "body": SGL_DRAFT_SEED_ROW0,
                "bug": "draft decode: every request reads seed row 0 (the reused seed's row map dropped)"},
            "seed_count_by_position": {
                "kind": "custom", "target": "deferred_state.seed_topk", "form": "bug",
                "body": SGL_DRAFT_SEED_COUNT_BY_POSITION,
                "bug": "draft decode: the seed's valid entries replaced by the by-position count (keys 0 .. "
                       "min(pos + 1, width) - 1) instead of the seed's own valid entries"},
            "rope_shift_4096": {
                "kind": "shift", "target": "input:positions", "form": "call", "body": SGL_DRAFT_SHIFT_POSITIONS,
                "bug": "the call's positions (and forward_batch.positions) + {amount} during forward: RoPE / position "
                       "consumers of the draft layer see shifted positions"},
            "rope_shift_1": {
                "kind": "shift", "target": "input:positions", "form": "call", "body": SGL_DRAFT_SHIFT_POSITIONS,
                "bug": "the call's positions (and forward_batch.positions) + {amount} during forward: the draft position "
                       "off by one (P + a - 1 + j written wrong)"},
            "hidden_off_by_one": {
                "kind": "roll", "target": "input:hidden_prev", "form": "call", "body": SGL_DRAFT_ROLL_HIDDEN_PREV,
                "bug": "h (forward_batch.spec_info.hidden_states) rolled by {shift} along dim {dim} for the call: token "
                       "row t paired with h of row t - 1"},
            "stale_seed": {
                "kind": "stale_prev_step", "target": "deferred_state.seed_topk", "form": "bug",
                "body": SGL_DRAFT_STALE_SEED,
                "bug": "draft decode: the decoder gets the seed of the previous draft decode call of the same shape "
                       "instead of this call's reused seed (seed not refreshed per cycle)"},
            "corrupt_seed_out": {
                "kind": "shift", "target": "output:seed_out", "form": "call", "body": SGL_DRAFT_SHIFT_SEED_OUT,
                "bug": "draft extend: every valid entry of the seed rows the forward published "
                       "(spec_info.dsa_seed_topk_capture) + {amount} (-1 pads kept); branch / residual exact"},
            "skip_draft_kv_write": {
                "kind": "skip_write", "target": "pool:attn_mqa", "form": "call", "body": SGL_DRAFT_SKIP_KV_WRITE,
                "bug": "the draft pools' ({pools}) rows / pages this call writes (task hook kv_rows) restored after the "
                       "forward: the draft KV never written, rejected rows included"},
        },
        # rendered when meta.compare.topk_out is declared (judge check_topk_out requires the name corrupt_topk_out)
        "topk_out_controls": {
            "corrupt_topk_out": {
                "category": "topk_out", "form": "call", "body": SGL_DRAFT_CORRUPT_TOPK_OUT,
                "checks": ["eager", "random", "sequence", "graph_replay?"],
                "bug": "the seed the draft step leaves behind (draft_extend: spec_info.dsa_seed_topk_capture[:T]; "
                       "draft_decode: spec_info.dsa_topk_indices) corrupted after the native forward: per row with >= "
                       "2 valid entries the first replaced by the second, a 1-entry row emptied; branch / residual "
                       "exact, only the returned top-k (seed) judgment can see it"},
        },
    },
}
