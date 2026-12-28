# ported from: kernel_workflow/layer/scripts/fw_sglang_verify.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""SGLang ``TARGET_VERIFY`` batches for the layer UT (phase B: speculative verify, chain only, static Q).

Vendored only into a task that opts in (``mt_cases.files_for``); ``fw_sglang.py`` keeps its bytes (it is vendored into
frozen tasks and byte-checked), so the verify twin of ``fw_sglang.decode_forward_batch`` lives here.

A verify step of R requests with Q tokens each (T = R * Q rows, request-major) is built the way SGLang's own synthetic
verify batch is built -- ``DecodeCudaGraphRunner.capture_prepare`` + ``get_spec_info`` (SGLang 5d9c956f8e
``model_executor/runner/decode_cuda_graph_runner.py:945/1668``; ca4bedfffa ``:1082/2063``) -- but with live values
computed as the live worker computes them (EAGLE ``build_chain_tree``; DSpark ``alloc_verify_window`` +
``TargetVerifyExecutor.run_non_compact``):

* ``seq_lens`` = the committed prefix P_r (EXCLUDES the Q verify tokens: the attention backend adds its server-arg Q,
  ``mem_cache/kv_loc_plan.window_read_extent``); ``seq_lens_cpu`` = P for EAGLE; DSPARK: P + Q on a backend WITHOUT
  ``make_forward_metadata_from_raw_verify`` (``dspark_verify.py`` ``_verify_backend_self_adds_seq_lens``), else P;
  plain DFLASH: always P + Q (``DFlashWorkerV2`` widens ``seq_lens_cpu`` by the block size with no backend probe)
  (``seq_lens_sum`` follows ``seq_lens_cpu``);
* ``positions`` = ``spec_info.positions`` = P_r + arange(Q); ``input_ids`` = ``spec_info.draft_token`` [T];
  ``out_cache_loc`` [T] = the slots of positions P_r .. P_r+Q-1;
* ``spec_info``: the framework's own ``EagleVerifyInput`` (EAGLE / EAGLE3 / NEXTN / FROZEN_KV_MTP: ``is_eagle()``;
  STANDALONE: ``is_standalone()``, hidden capture NULL) with the chain tensors ``build_chain_tree`` /
  ``build_tree_kernel_efficient`` write, ``custom_mask`` in the tree-mask mode the live worker resolves
  (``eagle_worker_common.build_eagle_verify_input``: ``attn_backend.verify_mask.mode``, else
  ``eagle_utils.default_tree_mask_mode()``; QLEN_ONLY [R*Q*Q] or FULL_MASK [sum_r Q*(P_r+Q)]), or
  ``DFlashVerifyInput`` (``is_dflash_family()``: DSPARK / DFLASH) as ``run_non_compact`` (DSPARK; with
  ``live_seq_lens_cpu``) / ``DFlashWorkerV2`` (DFLASH; no ``live_seq_lens_cpu``) builds it; it is set on the
  batch BEFORE the KV binding (``own_plan`` reads ``spec_info.draft_token_num`` as the read extent);
* ``Q`` must equal ``runner.decode_num_tokens_per_req()`` (the backend sizes its verify metadata from the worker's
  ``speculative_num_draft_tokens``, not from ``spec_info``): one worker supports one Q; the worker must run with the
  deployed speculative server args (``speculative_engine_kwargs``).

Binding (``bind``): ``"runner"`` -- ``fw_sglang.kv_index_owner(runner).bind_runner_slots(fb)`` as
``decode_forward_batch`` (the UT harness); ``"own"`` -- ``own_plan(fb).bind(fb, owner)`` + the num-token-non-padded
fields as ``ForwardBatch.init_new`` (the prefix generator: ca4bedfffa ``ForwardBatch._init_num_token_non_padded``,
5d9c956f8e init_new's inline block); ``None`` -- unbound (tests / inspection).

``verify_facts`` is the framework-derived body of ``facts/verify.json`` (notes/PLAN_B.md §4).
Imports nothing from SGLang / torch at module level (framework_reads loads it by path).
"""

from __future__ import annotations

import os

SCRIPT = "fw_sglang_verify.py"
SCHEMA = "mk.facts/1"
PHASE = "target_verify"
SEQ_LENS_SEMANTICS = "prefix_excl_q"
RAW_VERIFY_ATTR = "make_forward_metadata_from_raw_verify"
BINDS = ("runner", "own", None)
# the speculative algorithms a verify step is built for, by family (SpeculativeAlgorithm.from_string spelling; NEXTN
# is SGLang's reserved alias of EAGLE)
EAGLE_FAMILY = ("EAGLE", "EAGLE3", "NEXTN", "FROZEN_KV_MTP", "STANDALONE")
DFLASH_FAMILY = ("DSPARK", "DFLASH")
# backend attributes holding the Q the backend adds to seq_lens itself (DSv4: target_verify_num_draft_tokens; DSA /
# others: speculative_num_draft_tokens), first present wins
BACKEND_Q_ATTRS = ("target_verify_num_draft_tokens", "speculative_num_draft_tokens")
# env knobs recorded in the facts (the deployed DSv4 verify branch depends on them; recorded as set, never defaulted)
FACT_ENV = ("SGLANG_DSV4_UNIFIED_KV_FP8", "SGLANG_HACK_FLASHMLA_BACKEND", "SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY",
            "SGLANG_RAGGED_VERIFY_MODE", "SGLANG_ENABLE_UNIFIED_RADIX_TREE")
STATIC_RAGGED = ("", "static")
# eagle_utils.TreeMaskMode names whose chain (topk 1) layout is built here; QLEN_ONLY_BITPACKING is refused
MASK_QLEN_ONLY = "QLEN_ONLY"
MASK_FULL = "FULL_MASK"
MASK_MODES = (MASK_QLEN_ONLY, MASK_FULL)

# Internal SGLang names read here (framework_reads READERS; tests/test_frameworks_sglang_image.py resolves them).
SGLANG_READS = {
    "sglang.srt.model_executor.forward_batch_info": [
        "ForwardBatch", "ForwardMode.TARGET_VERIFY", "ForwardMode.is_target_verify", "CaptureHiddenMode.FULL",
        "CaptureHiddenMode.NULL",
        # ca4bedfffa: the method (bind "own"); 5d9c956f8e: init_new's inline twin
        ("ForwardBatch._init_num_token_non_padded", "enable_num_token_non_padded"),
    ],
    "sglang.srt.speculative.eagle_info": [
        "EagleVerifyInput(draft_token, custom_mask, positions, retrieve_index, retrieve_next_token, "
        "retrieve_next_sibling, retrieve_cum_len, spec_steps, topk, draft_token_num, capture_hidden_mode, "
        "seq_lens_sum, seq_lens_cpu)",
    ],
    "sglang.srt.speculative.dflash_info": [
        "DFlashVerifyInput(draft_token, positions, draft_token_num, custom_mask, capture_hidden_mode, "
        "live_seq_lens_cpu)",
        "DFlashVerifyInput.ragged_verify_layout",
    ],
    "sglang.srt.speculative.spec_info": [
        "SpeculativeAlgorithm.is_speculative", "SpeculativeAlgorithm.is_eagle", "SpeculativeAlgorithm.is_standalone",
        "SpeculativeAlgorithm.is_dflash_family", "SpeculativeAlgorithm.is_dspark",
        "SpeculativeAlgorithm.is_frozen_kv_mtp",
    ],
    # (instance attributes spec_algorithm / attn_backend / is_draft_worker / model_config are read where used)
    "sglang.srt.model_executor.model_runner": ["ModelRunner.decode_num_tokens_per_req"],
    # the worker's speculative settings (the config bag of the published ServerArgs)
    "sglang.srt.runtime_context": ["get_spec"],
    "sglang.srt.server_args": ["ServerArgs.speculative_algorithm", "ServerArgs.speculative_num_draft_tokens",
                               "ServerArgs.speculative_num_steps", "ServerArgs.speculative_eagle_topk",
                               "ServerArgs.speculative_dspark_block_size"],
    "sglang.srt.environ": ["envs.SGLANG_RAGGED_VERIFY_MODE"],
    # the EAGLE verify mask mode (eagle_worker_common.build_eagle_verify_input): the backend's verify_mask, else the
    # worker's default_tree_mask_mode()
    # (modes compared by TreeMaskMode member .name: the enum lives in eagle_utils on 5d9c956f8e, is re-exported there
    # on ca4bedfffa)
    "sglang.srt.speculative.eagle_utils": ["default_tree_mask_mode"],
    "sglang.srt.layers.attention.base_attn_backend": ["AttentionBackend.verify_mask"],
    "sglang.srt.layers.attention.verify_mask": ["VerifyMask.mode", "VerifyMask.is_read"],
    # kv_index_owner (fw_sglang): RunnerIds (newer SGLang) or the older KVIndexTranslator, newest first
    "sglang.srt.mem_cache.kv.alloc.runner_ids": [
        ("RunnerIds.bind_runner_slots", "sglang.srt.mem_cache.kv_index_translator:KVIndexTranslator.bind_runner_slots"),
        ("RunnerIds.own_plan", "sglang.srt.mem_cache.kv_index_translator:KVIndexTranslator.own_plan"),
    ],
    "sglang.srt.mem_cache.kv.alloc.iteration_ids": [("IterationIds.bind",
                                                     "sglang.srt.mem_cache.kv_loc_plan:KVLocPlan.bind")],
    # DSpark's "backend adds Q" probe (TargetVerifyExecutor._verify_backend_self_adds_seq_lens): an optional probe
    # (the DSA backend of GLM has no such method; recorded, never required)
    "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix": [
        ("DeepseekV4HipRadixBackend.make_forward_metadata_from_raw_verify", None)],
}


class VerifyError(RuntimeError):
    """A verify batch the layer UT does not build (wrong Q for the worker, tree / ragged verify, an algorithm outside
    the EAGLE / DFlash families, a worker without speculative server args)."""


# ---------------------------------------------------------------------------------------------------------------
# algorithm / worker
# ---------------------------------------------------------------------------------------------------------------

def _call(obj, name):
    f = getattr(obj, name, None)
    try:
        return bool(f()) if callable(f) else False
    except Exception:  # noqa: BLE001
        return False


def algorithm_name(alg):
    """The name of a ``SpeculativeAlgorithm`` (enum ``.name``; a plugin algorithm's ``name`` / str)."""
    n = getattr(alg, "name", None)
    return str(n) if n else str(alg)


def spec_family(alg):
    """``"eagle"`` (EAGLE / EAGLE3 / FROZEN_KV_MTP: ``is_eagle()``; STANDALONE: ``is_standalone()``), ``"dflash"``
    (DSPARK / DFLASH: ``is_dflash_family()``) or None -- the dispatch of ``DecodeCudaGraphRunner.get_spec_info``."""
    if _call(alg, "is_eagle") or _call(alg, "is_standalone"):
        return "eagle"
    if _call(alg, "is_dflash_family"):
        return "dflash"
    return None


def _spec():
    """The worker's speculative config bag (``runtime_context.get_spec()``: the published ServerArgs)."""
    from sglang.srt.runtime_context import get_spec
    return get_spec()


def _ragged_mode():
    try:
        from sglang.srt.environ import envs
        v = envs.SGLANG_RAGGED_VERIFY_MODE.get()
    except Exception:  # noqa: BLE001  (an older tree: the raw env, default static as SGLang's)
        v = os.environ.get("SGLANG_RAGGED_VERIFY_MODE", "static")
    return str(v or "static").lower()


def backend_q(backend):
    """(attribute, value) of the Q the attention backend adds to ``seq_lens`` itself for a verify batch
    (``BACKEND_Q_ATTRS``), or (None, None)."""
    for a in BACKEND_Q_ATTRS:
        v = getattr(backend, a, None)
        if isinstance(v, int) and not isinstance(v, bool):
            return a, int(v)
    return None, None


def seq_lens_cpu_adds_q(runner):
    """Whether the verify batch carries ``seq_lens_cpu = P + Q``: DSPARK only when the backend has no
    ``make_forward_metadata_from_raw_verify`` (``TargetVerifyExecutor.run_non_compact``:
    ``_verify_backend_self_adds_seq_lens`` False); plain DFLASH always (``DFlashWorkerV2`` verify: ``seq_lens_cpu +
    block_size`` with no backend probe; 5d9c956f8e dflash_worker_v2.py ~2822, ca4bedfffa ~2839); EAGLE never."""
    alg = runner.spec_algorithm
    if spec_family(alg) != "dflash":
        return False
    if _call(alg, "is_dspark"):
        return not hasattr(runner.attn_backend, RAW_VERIFY_ATTR)
    return True


def _default_tree_mask_mode():
    from sglang.srt.speculative.eagle_utils import default_tree_mask_mode
    return default_tree_mask_mode()


def tree_mask_mode(runner):
    """(mode name, is_read, source) of the EAGLE verify ``custom_mask`` the live worker builds for this target worker
    (``eagle_worker_common.build_eagle_verify_input``, both trees: ``attn_backend.verify_mask.mode`` /
    ``.is_read`` when the backend has a verify mask, else the worker's ``eagle_utils.default_tree_mask_mode()``
    (FULL_MASK on GPU), read)."""
    vm = getattr(getattr(runner, "attn_backend", None), "verify_mask", None)
    if vm is not None:
        mode, is_read, src = vm.mode, bool(getattr(vm, "is_read", True)), "attn_backend.verify_mask"
    else:
        mode, is_read, src = _default_tree_mask_mode(), True, "eagle_utils.default_tree_mask_mode"
    name = getattr(mode, "name", None)
    return (str(name) if name else str(mode)), is_read, src


def worker_q(runner):
    """The verify width of the worker (``runner.decode_num_tokens_per_req()``), None when it runs no speculative
    algorithm (no ``speculative_*`` server args: it cannot build a verify batch)."""
    alg = getattr(runner, "spec_algorithm", None)
    if alg is None or not _call(alg, "is_speculative"):
        return None
    return int(runner.decode_num_tokens_per_req())


def check_worker(runner, q):
    """Refuse (VerifyError) a verify of ``q`` tokens per request this worker does not run as deployed: no speculative
    algorithm, a draft worker, an algorithm outside the EAGLE / DFlash families, ``q`` != the worker's
    ``decode_num_tokens_per_req()``, a backend adding another Q, topk > 1 (tree verify), a non-static ragged mode.
    Returns the worker's family."""
    q = int(q)
    if q < 1:
        raise VerifyError(f"verify q={q} < 1")
    alg = getattr(runner, "spec_algorithm", None)
    want = worker_q(runner)
    if want is None:
        raise VerifyError(f"verify q={q}: the worker runs no speculative algorithm ({algorithm_name(alg)}); start it "
                          "with the deployed speculative server args (fw_sglang_verify.speculative_engine_kwargs)")
    if bool(getattr(runner, "is_draft_worker", False)):
        raise VerifyError("verify: the worker is a draft worker (the layer UT builds target verify batches only)")
    fam = spec_family(alg)
    if fam is None:
        raise VerifyError(f"verify for spec algorithm {algorithm_name(alg)} not supported (EAGLE family / DSpark, "
                          "DFlash chain only)")
    if want != q:
        raise VerifyError(f"verify q={q} but the worker's target-verify width is {want} "
                          "(runner.decode_num_tokens_per_req(): speculative_num_draft_tokens of its ServerArgs)")
    attr, bq = backend_q(getattr(runner, "attn_backend", None))
    if bq is not None and bq != q:
        raise VerifyError(f"verify q={q} but the attention backend adds {attr}={bq} to seq_lens")
    if fam == "dflash" and q < 2:
        raise VerifyError(f"verify q={q}: DSpark / DFlash verify windows hold >= 2 tokens (anchor + drafts)")
    topk = getattr(_spec(), "speculative_eagle_topk", None)
    if topk not in (None, 0, 1):
        raise VerifyError(f"speculative_eagle_topk {topk}: only chain verify (topk 1) is supported")
    if fam == "eagle":
        mm, _, src = tree_mask_mode(runner)
        if mm not in MASK_MODES:
            raise VerifyError(f"verify tree mask mode {mm} ({src}): only {list(MASK_MODES)} chain masks are built")
    mode = _ragged_mode()
    if mode not in STATIC_RAGGED:
        raise VerifyError(f"SGLANG_RAGGED_VERIFY_MODE {mode!r}: only static verify (a fixed Q) is supported")
    return fam


# ---------------------------------------------------------------------------------------------------------------
# the verify input and batch
# ---------------------------------------------------------------------------------------------------------------

def chain_tensors(R, q, device=None):
    """(custom_mask [R*q*q] bool, retrieve_index [R, q], retrieve_next_token [R, q], retrieve_next_sibling [R, q]) of
    a chain (topk 1) verify, as ``sglang.kernels.ops.speculative.eagle._build_chain_tree_kernel`` writes them:
    QLEN_ONLY mask (col <= row per request), retrieve_index r*q + c, next token c+1 (-1 at the end), no siblings."""
    import torch
    c = torch.arange(int(q), dtype=torch.int64, device=device)
    tri = c[None, :] <= c[:, None]
    mask = tri.expand(int(R), int(q), int(q)).reshape(-1).contiguous()
    ridx = torch.arange(int(R) * int(q), dtype=torch.int64, device=device).view(int(R), int(q))
    nxt = torch.where(c + 1 < int(q), c + 1, torch.full_like(c, -1)).expand(int(R), int(q)).contiguous()
    sib = torch.full((int(R), int(q)), -1, dtype=torch.int64, device=device)
    return mask, ridx, nxt, sib


def chain_mask(mode, prefix_lens, q, device=None):
    """The chain (topk 1) ``custom_mask`` in tree-mask ``mode`` as ``build_tree_kernel_efficient`` (+ its True fill)
    / ``build_chain_tree`` write it (``sgl_kernel/speculative/eagle.cuh`` ``build_tree_efficient``):
    QLEN_ONLY -- [R*q*q], per request the q x q lower triangle; FULL_MASK -- per request r a row-major
    [q, P_r + q] block (prefix columns True, then the q x q lower triangle) at offset sum_{i<r} q*(P_i + q), total
    ``sum(P)*q + R*q*q``. VerifyError on another mode."""
    import torch
    q = int(q)
    P = [int(p) for p in (prefix_lens.tolist() if hasattr(prefix_lens, "tolist") else prefix_lens)]
    c = torch.arange(q, dtype=torch.int64, device=device)
    tri = c[None, :] <= c[:, None]
    if mode == MASK_QLEN_ONLY:
        return tri.expand(len(P), q, q).reshape(-1).contiguous()
    if mode == MASK_FULL:
        parts = [torch.cat([torch.ones((q, p), dtype=torch.bool, device=device), tri], dim=1).reshape(-1)
                 for p in P]
        return torch.cat(parts).contiguous() if parts else torch.zeros(0, dtype=torch.bool, device=device)
    raise VerifyError(f"verify tree mask mode {mode}: only {list(MASK_MODES)} chain masks are built")


def verify_spec_input(runner, q, ids, positions, prefix_lens):
    """(spec_info, seq_lens_cpu_adds_q): the framework's own verify input for ``runner.spec_algorithm``
    (``DecodeCudaGraphRunner.get_spec_info``'s dispatch) with the live per-token values: ``ids`` [T] draft tokens,
    ``positions`` [T] int64, ``prefix_lens`` [R] int64 (committed P_r)."""
    import torch
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    alg = runner.spec_algorithm
    fam = spec_family(alg)
    q = int(q)
    L = prefix_lens
    R = int(L.numel())
    if int(ids.numel()) != R * q or int(positions.numel()) != R * q:
        raise VerifyError(f"verify: {int(ids.numel())} ids / {int(positions.numel())} positions for {R} x {q} rows")
    if fam == "eagle":
        from sglang.srt.speculative.eagle_info import EagleVerifyInput
        spec = _spec()
        _, ridx, nxt, sib = chain_tensors(R, q, L.device)
        mask = chain_mask(tree_mask_mode(runner)[0], L, q, L.device)
        steps = getattr(spec, "speculative_num_steps", None)
        steps = int(steps) if steps is not None else q - 1
        # SGLang forces num_draft_tokens = num_steps + 1 for a topk-1 EAGLE family worker (speculative_hook
        # _handle_eagle_family); FROZEN_KV_MTP has its own handler without that rule: its spec_steps is taken as given
        # (the graph runner passes speculative_num_steps too)
        if steps != q - 1 and not _call(alg, "is_frozen_kv_mtp"):
            raise VerifyError(f"speculative_num_steps {steps} != q - 1 = {q - 1}: not a chain verify (topk 1)")
        standalone = _call(alg, "is_standalone")
        info = EagleVerifyInput(
            draft_token=ids, custom_mask=mask, positions=positions,
            retrieve_index=ridx, retrieve_next_token=nxt, retrieve_next_sibling=sib, retrieve_cum_len=None,
            spec_steps=steps, topk=1, draft_token_num=q,
            capture_hidden_mode=CaptureHiddenMode.NULL if standalone else CaptureHiddenMode.FULL,
            seq_lens_sum=int(L.sum()), seq_lens_cpu=L.cpu())
        return info, False
    if fam == "dflash":
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput
        if q < 2:
            raise VerifyError(f"verify q={q}: DSpark / DFlash verify windows hold >= 2 tokens")
        # live_seq_lens_cpu: DSpark's run_non_compact only; DFlashWorkerV2 leaves it None
        live = L.cpu() if _call(alg, "is_dspark") else None
        info = DFlashVerifyInput(draft_token=ids, positions=positions, draft_token_num=q, custom_mask=None,
                                 capture_hidden_mode=CaptureHiddenMode.FULL, live_seq_lens_cpu=live)
        return info, seq_lens_cpu_adds_q(runner)
    raise VerifyError(f"verify for spec algorithm {algorithm_name(alg)} not supported (chain EAGLE family / "
                      "DSpark, DFlash only)")


def init_num_token_non_padded(fb, device):
    """The num-token-non-padded fields ``ForwardBatch.init_new`` sets: ca4bedfffa's
    ``ForwardBatch._init_num_token_non_padded`` (non-draft worker); on 5d9c956f8e (no such method) init_new's inline
    block (forward_batch_info.py 1143-1150)."""
    if hasattr(fb, "_init_num_token_non_padded"):
        fb._init_num_token_non_padded(device=device, is_draft_worker=False)
        return fb
    import torch
    from sglang.srt.model_executor.forward_batch_info import enable_num_token_non_padded
    num_tokens = len(fb.input_ids) if fb.input_ids is not None else 0
    if enable_num_token_non_padded():
        fb.global_num_token_non_padded = torch.tensor(num_tokens, dtype=torch.int32).to(device, non_blocking=True)
    fb.global_num_token_non_padded_cpu = num_tokens
    return fb


def bind_batch(runner, fb, bind, device):
    """Bind ``fb``'s KV locations (see the module doc: ``"runner"`` / ``"own"`` / None)."""
    if bind not in BINDS:
        raise ValueError(f"bind {bind!r} not in {BINDS}")
    if bind is None:
        return fb
    import fw_sglang
    owner = fw_sglang.kv_index_owner(runner)
    if bind == "runner":
        owner.bind_runner_slots(fb)
        return fb
    owner.own_plan(fb).bind(fb, owner)
    return init_num_token_non_padded(fb, device)


def verify_forward_batch(runner, req_rows, prefix_lens, out_full, device, *, q, draft_ids=None, bind="runner"):
    """A TARGET_VERIFY ``ForwardBatch`` (see the module doc): R = ``len(req_rows)`` requests, ``prefix_lens[r]`` = the
    committed KV length P_r (EXCLUDING the q verify tokens), ``out_full`` [R*q] = the slots of positions P_r .. P_r+q-1
    (request-major), ``draft_ids`` [R*q] the verify tokens (None: zeros, as the decode twin's input_ids), ``q`` ==
    ``runner.decode_num_tokens_per_req()``."""
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    q = int(q)
    check_worker(runner, q)
    R = len(prefix_lens)
    if R < 1 or len(req_rows) != R:
        raise VerifyError(f"verify: {len(req_rows)} request rows for {R} prefix lengths")
    if any(int(p) < 0 for p in prefix_lens):
        raise VerifyError(f"verify: negative prefix length in {list(prefix_lens)}")
    T = R * q
    out_full = torch.as_tensor(out_full)
    if int(out_full.numel()) != T:
        raise VerifyError(f"verify: out_cache_loc has {int(out_full.numel())} slots, not {R} x {q}")
    L = torch.tensor([int(p) for p in prefix_lens], dtype=torch.int64, device=device)
    col = torch.arange(q, dtype=torch.int64, device=device)
    positions = (L[:, None] + col[None, :]).reshape(-1)
    if draft_ids is None:
        ids = torch.zeros(T, dtype=torch.int64, device=device)
    else:
        ids = torch.as_tensor(draft_ids).to(device=device, dtype=torch.int64).reshape(-1)
        if int(ids.numel()) != T:
            raise VerifyError(f"verify: {int(ids.numel())} draft ids for {R} x {q} rows")
    spec_info, adds_q = verify_spec_input(runner, q, ids, positions, L)
    sl_cpu = L.cpu() + (q if adds_q else 0)
    fb = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY, batch_size=R,
        input_ids=ids, req_pool_indices=torch.tensor([int(r) for r in req_rows], dtype=torch.int64, device=device),
        seq_lens=L, seq_lens_cpu=sl_cpu, orig_seq_lens=L.to(torch.int32),
        out_cache_loc=out_full.to(device=device, dtype=torch.int64).reshape(-1), seq_lens_sum=int(sl_cpu.sum()),
        return_logprob=False, positions=positions,
        spec_algorithm=runner.spec_algorithm, spec_info=spec_info,
        capture_hidden_mode=spec_info.capture_hidden_mode, global_forward_mode=ForwardMode.TARGET_VERIFY)
    return bind_batch(runner, fb, bind, device)       # AFTER spec_info: the plan's read extent is q


def is_verify(fb):
    """Whether ``fb`` is a TARGET_VERIFY batch (``forward_mode.is_target_verify()``)."""
    return _call(getattr(fb, "forward_mode", None), "is_target_verify")


def spec_input_class(runner):
    """``"module:Class"`` of the verify input ``verify_spec_input`` builds for the worker's algorithm (no build)."""
    fam = spec_family(runner.spec_algorithm)
    if fam == "eagle":
        return "sglang.srt.speculative.eagle_info:EagleVerifyInput"
    if fam == "dflash":
        return "sglang.srt.speculative.dflash_info:DFlashVerifyInput"
    return None


# ---------------------------------------------------------------------------------------------------------------
# facts / server args
# ---------------------------------------------------------------------------------------------------------------

def verify_facts(runner, q, meta=None):
    """The body of ``facts/verify.json`` (notes/PLAN_B.md §4) from the worker (framework-derived, never assumed);
    ``meta`` (the task meta) adds the grid (``num_reqs``, ``widths``) and the declared source. Checks the worker
    (``check_worker``) first: facts of a worker that cannot build the task's verify are refused."""
    check_worker(runner, q)
    spec = _spec()
    alg = runner.spec_algorithm
    be = getattr(runner, "attn_backend", None)
    attr, bq = backend_q(be)
    steps = getattr(spec, "speculative_num_steps", None)
    gamma = getattr(spec, "speculative_dspark_block_size", None) if _call(alg, "is_dspark") else None
    hf = getattr(getattr(runner, "model_config", None), "hf_config", None)
    eagle = spec_family(alg) == "eagle"
    mm, mread, msrc = tree_mask_mode(runner) if eagle else (None, None, None)
    dspark = _call(alg, "is_dspark")
    out = {"schema": SCHEMA, "phase": PHASE, "framework": "sglang", "spec_algorithm": algorithm_name(alg),
           "spec_input_class": spec_input_class(runner), "q_per_req": int(q),
           "topk": int(getattr(spec, "speculative_eagle_topk", None) or 1),
           "spec_steps": int(steps) if steps is not None else None,
           "gamma": int(gamma) if gamma is not None else None,
           "ragged_verify_mode": _ragged_mode(), "seq_lens_semantics": SEQ_LENS_SEMANTICS,
           "seq_lens_cpu_includes_q": bool(seq_lens_cpu_adds_q(runner)),
           "backend_self_adds_q": bq == int(q), "backend_q_attr": attr,
           "raw_verify_metadata": hasattr(be, RAW_VERIFY_ATTR),
           "attn_backend": type(be).__name__ if be is not None else None,
           "model_type": getattr(hf, "model_type", None),
           "positions": "prefix + arange(q)", "out_cache_loc": "req_to_token[row, prefix + arange(q)]",
           "custom_mask": (f"{mm.lower()} chain" if eagle else "none"),
           "tree_mask_mode": mm, "tree_mask_mode_source": msrc, "verify_mask_is_read": mread,
           "seq_lens_cpu_rule": ("prefix" if eagle else "dspark_backend_probe" if dspark else "dflash_prefix_plus_q"),
           "live_seq_lens_cpu": (dspark if spec_family(alg) == "dflash" else None),
           "env": {k: os.environ[k] for k in FACT_ENV if k in os.environ}}
    if meta is not None:
        v = ((meta or {}).get("mt") or {}).get("verify") or {}
        nr = sorted({int(r) for r in v.get("num_reqs") or []} | {len(c) for c in v.get("ctx_mix") or []})
        out["num_reqs"] = nr
        out["widths"] = [r * int(q) for r in nr]
        flags = ((meta or {}).get("regime") or {}).get("serve_flags") or (meta or {}).get("serve_flags") or []
        out["source"] = {"serve_flags": [str(f) for f in flags], "meta_mt_verify": dict(v)}
    return out


def speculative_engine_kwargs(verify_meta):
    """The ServerArgs kwargs a harness worker needs to build the task's verify batches as deployed (``meta.mt.verify``:
    ``algorithm``, ``q_per_req``, ``topk``): ``speculative_algorithm``, ``speculative_num_draft_tokens`` = Q,
    ``speculative_eagle_topk`` = 1, ``speculative_num_steps`` (EAGLE family: Q - 1, the chain SGLang forces for
    topk 1; DSpark / DFlash: 1) and DSpark's ``speculative_dspark_block_size`` = Q - 1 (gamma; SGLang requires
    num_draft_tokens == gamma + 1). VerifyError on an algorithm outside the families, topk > 1, Q < 2."""
    v = dict(verify_meta or {})
    alg = str(v.get("algorithm") or "").upper()
    if not alg:
        raise VerifyError("meta.mt.verify.algorithm is empty: the worker's speculative algorithm must be declared "
                          "(freeze_layer: --speculative / the serve flags)")
    q = v.get("q_per_req")
    if isinstance(q, bool) or not isinstance(q, int):
        raise VerifyError(f"meta.mt.verify.q_per_req {q!r} is not an integer")
    topk = v.get("topk", 1)
    if topk != 1:
        raise VerifyError(f"speculative topk {topk!r}: only chain verify (topk 1) is supported")
    if v.get("ragged", "static") not in STATIC_RAGGED:
        raise VerifyError(f"ragged verify mode {v.get('ragged')!r}: only static is supported")
    if q < 2:
        raise VerifyError(f"q_per_req {q}: a speculative verify holds >= 2 tokens per request")
    kw = {"speculative_algorithm": alg, "speculative_num_draft_tokens": q, "speculative_eagle_topk": 1}
    if alg in EAGLE_FAMILY:
        kw["speculative_num_steps"] = q - 1
    elif alg in DFLASH_FAMILY:
        kw["speculative_num_steps"] = 1
        if alg == "DSPARK":
            kw["speculative_dspark_block_size"] = q - 1
    else:
        raise VerifyError(f"speculative algorithm {alg!r} not supported (EAGLE family {EAGLE_FAMILY} / "
                          f"{DFLASH_FAMILY})")
    return kw


def engine_with_speculative(engine, verify_meta):
    """``engine`` (the deployed ServerArgs kwargs, ``meta.regime.engine``) plus ``speculative_engine_kwargs``; a key the
    engine already sets to another value is refused (VerifyError), never overridden. A new dict."""
    out = dict(engine or {})
    for k, v in speculative_engine_kwargs(verify_meta).items():
        if k in out and out[k] is not None and str(out[k]).upper() != str(v).upper():
            raise VerifyError(f"engine {k}={out[k]!r} contradicts the task's verify ({k}={v!r})")
        out[k] = v
    return out
