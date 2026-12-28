# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa; container w3-glm53, the first drafter target GLM-5.3 NextN).
"""EXAMPLE, NOT A DEPENDENCY (MKDRAFT-3, DRAFTER_DESIGN 3.1 / 11): the SGLang draft (NextN / MTP) side of a DRAFTER
task's capture -- WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa). Method code: a drafter task vendors it into
``<task>/hooks/``; the judge never imports it (it reads the ``facts/draft.json`` body ``draft_facts`` returns, against
``interface/schemas/facts.draft.schema.json`` and ``ut_gates.draft_fact_problems``).

What it encodes about ca4 (``python/sglang/srt/``; exact lines in scratch mkmtp/draft_src/Q1Q3.md):

* the entry owner (the class a drafter adapter rebinds) is ``models/deepseek_nextn.py:DeepseekModelNextN``;
  ``forward(input_ids, positions, forward_batch, input_embeds=None)``: e = embedding (native), h =
  ``forward_batch.spec_info.hidden_states``, an optional ``rot_weight`` matmul (NPU only: refused here), then on
  ``_is_cuda`` ``fused_eh_norm(e, h, enorm.weight, hnorm.weight, enorm.variance_epsilon)`` (ONE eps), else
  ``cat(enorm(e), hnorm(h))`` (two RMSNorms, each its own eps: ROCm), ``eh_proj`` (``ReplicatedLinear`` under quark:
  every TP rank a full copy), then ``decoder(positions, h, forward_batch, zero_allocator,
  prev_topk_indices=IndexTopKShareState.from_mtp_carry(fb).topk_indices)`` -> ``(hidden, topk)``, then INSIDE the same
  forward ``residual_batch.complete_output`` + ``residual_batch.final_norm(h, fb, self.shared_head.norm)`` (the native
  tail: never part of the kernel, never counted). No ``positions == 0`` mask.
* the two draft step kinds: ``ForwardMode.is_draft_extend_v2()`` (R x Q rows, ``EagleDraftExtendInput``) and
  ``ForwardMode.is_decode()`` with a draft spec input (``SpecInput.is_draft_input()``, ``EagleDraftInput``; R rows).
* the seed: ``forward_batch.reuse_dsa_topk_indices`` + ``spec_info.dsa_topk_indices`` (consumed by every chain step,
  ``IndexTopKShareState.mtp_iteration(keep_carry_seed=...)``); produced on the extend into
  ``spec_info.dsa_seed_topk_capture`` at the rows ``spec_info.dsa_seed_topk_select`` (``write_mtp_seed``), gathered
  by the worker at ``select_index = r * Q + accept_len_r - 1``; width ``configs/model_config.get_dsa_mtp_topk_width``
  = index_topk + index_kpool - 1; switches on the draft worker (``EagleDraftWorker``): ``index_share_for_mtp_iteration``,
  ``dsa_seed_topk_width``, ``seed_dsa_topk_from_draft_extend``.
* logits rows: the extend returns logits only for ``spec_info.select_index`` (``LogitsMetadata.draft_extend_select_index``).

``draft_facts`` reads every fact from the live objects (the entry owner, the draft worker, its runner, the target
runner) or from what the capture OBSERVED on eager draft steps (``observe_*`` helpers); a fact it cannot read is a
refusal (``DraftError``), never a default. Imports nothing from SGLang / torch at module level.
"""

from __future__ import annotations

import inspect
import sys

SCRIPT = "fw_sglang_draft.py"
SCHEMA = "mk.facts/1"
PHASE = "draft"
DRAFT_EXTEND, DRAFT_DECODE = "draft_extend", "draft_decode"
ENTRY_FORM = "eh_proj(cat(enorm(e), hnorm(h)))"
SEED_MECHANISM = "index_share_for_mtp_iteration"
SEED_WIDTH_RULE = "index_topk + index_kpool - 1"
SEED_SELECT = "dsa_seed_topk_select"
ROW_MAP_LAST_ACCEPTED = "last_accepted_row"
CHAIN_EVERY_STEP, CHAIN_AFTER_STEP0 = "every_decode_step", "after_step0"
EXTEND_SOURCE = "spec_info.hidden_states (the target's hidden states of the verify rows)"
# source markers of the entry body (inspect.getsource of the entry owner's forward)
POS0_MARKERS = ("positions == 0", "positions.eq(0)", "torch.where(positions")
REPLICATED_LINEARS = ("ReplicatedLinear", "Linear")          # a full weight on every TP rank
SPLIT_LINEARS = {"ColumnParallelLinear": "column_split", "MergedColumnParallelLinear": "column_split",
                 "RowParallelLinear": "row_split"}
# what the capture must observe on eager draft steps (observe_* below) before draft_facts can write the facts
OBSERVED = ("recycle", "extend_rows_rule", "seq_lens_semantics", "kv_caches")
OBSERVED_SEED = ("seed_dtype", "seed_pad", "row_map", "count_rule")

# Internal SGLang names read here (tests/test_fw_sglang_draft.py resolves every one in the ca4 source tree).
SGLANG_READS = {
    "sglang.srt.models.deepseek_nextn": [
        "DeepseekModelNextN.forward", "DeepseekModelNextN.enorm", "DeepseekModelNextN.hnorm",
        "DeepseekModelNextN.eh_proj", "DeepseekModelNextN.decoder", "DeepseekModelNextN.shared_head",
        "DeepseekModelNextN.rot_weight", "DeepseekModelNextN.embed_tokens", "_is_cuda",
    ],
    "sglang.srt.model_executor.forward_batch_info": [
        "ForwardMode.is_draft_extend_v2", "ForwardMode.is_decode", "ForwardBatch.forward_mode",
        "ForwardBatch.spec_info", "ForwardBatch.reuse_dsa_topk_indices",
    ],
    "sglang.srt.speculative.spec_info": [
        "SpecInput.is_draft_input", "SpecInput.is_verify_input", "SpecInput.dsa_topk_indices",
        "SpecInput.dsa_seed_topk_capture",
    ],
    "sglang.srt.speculative.eagle_info": [
        "EagleDraftInput.hidden_states", "EagleDraftInput.dsa_topk_indices",
        "EagleDraftExtendInput.hidden_states", "EagleDraftExtendInput.dsa_seed_topk_capture",
        "EagleDraftExtendInput.dsa_seed_topk_select", "EagleDraftExtendInput.select_index",
    ],
    "sglang.srt.layers.attention.index_topk_share": [
        "IndexTopKShareState.from_mtp_carry", "IndexTopKShareState.mtp_iteration", "IndexTopKShareState.publish",
        "write_mtp_seed",
    ],
    "sglang.srt.speculative.eagle_worker_v2": [
        "EagleDraftWorker.index_share_for_mtp_iteration", "EagleDraftWorker.dsa_seed_topk_width",
        "EagleDraftWorker.seed_dsa_topk_from_draft_extend", "EagleDraftWorker.dsa_index_topk",
    ],
    "sglang.srt.configs.model_config": ["get_dsa_mtp_topk_width", "get_dsa_index_kpool", "ModelConfig.hf_config"],
    "sglang.srt.layers.layer_boundary.residual.batch": ["complete_output", "final_norm"],
    "sglang.srt.layers.logits_processor": ["LogitsMetadata.draft_extend_select_index"],
    "sglang.srt.model_executor.model_runner": ["ModelRunner.is_draft_worker", "ModelRunner.token_to_kv_pool",
                                               "ModelRunner.spec_algorithm", "ModelRunner.model_config"],
    "sglang.srt.runtime_context": ["get_spec"],
    # ca4: the speculative fields of the published config bag (get_spec()) are declared in the Spec namespace
    "sglang.srt.arg_groups.fields.spec": ["Spec.speculative_num_steps", "Spec.speculative_num_draft_tokens",
                                          "Spec.speculative_eagle_topk", "Spec.speculative_use_rejection_sampling"],
}


class DraftError(RuntimeError):
    """A draft step / entry / worker the drafter UT does not capture (a refusal; never a guessed fact)."""


def _call(obj, name):
    f = getattr(obj, name, None)
    try:
        return bool(f()) if callable(f) else False
    except Exception:  # noqa: BLE001
        return False


def _req(obj, name, what):
    if obj is None or not hasattr(obj, name):
        raise DraftError(f"{what}: no {name!r} (not the ca4 interface this example was written for: adapt a copy)")
    return getattr(obj, name)


def _qualname(obj):
    t = obj if isinstance(obj, type) else type(obj)
    return f"{t.__module__}:{t.__qualname__}"


def algorithm_name(alg):
    n = getattr(alg, "name", None)
    return str(n) if n else str(alg)


# ---------------------------------------------------------------------------------------------------------------
# step kinds / seed of a step
# ---------------------------------------------------------------------------------------------------------------

def draft_step_kind(forward_batch):
    """``draft_extend`` (``ForwardMode.is_draft_extend_v2()`` with a draft spec input), ``draft_decode``
    (``ForwardMode.is_decode()`` with a draft spec input), else None (a target step / idle / prefill: not a drafter
    step). A draft-extend mode carrying a non-draft spec input is refused (DraftError)."""
    mode = getattr(forward_batch, "forward_mode", None)
    si = getattr(forward_batch, "spec_info", None)
    draft_in = si is not None and _call(si, "is_draft_input") and not _call(si, "is_verify_input")
    if _call(mode, "is_draft_extend_v2"):
        if not draft_in:
            raise DraftError("a DRAFT_EXTEND_V2 step without a draft spec input (spec_info.is_draft_input())")
        return DRAFT_EXTEND
    if _call(mode, "is_decode") and draft_in:
        return DRAFT_DECODE
    return None


def step_seed(forward_batch, kind, T, width):
    """The seed a ``draft_decode`` step of T rows consumes (``spec_info.dsa_topk_indices`` while
    ``forward_batch.reuse_dsa_topk_indices``), checked: 2-D, int32, >= T rows, ``width`` columns. None for an
    extend. DraftError when a decode step of a seed-reusing task has no such seed (it would run the indexer: another
    shape)."""
    if kind != DRAFT_DECODE:
        return None
    if not bool(getattr(forward_batch, "reuse_dsa_topk_indices", False)):
        raise DraftError("draft_decode step without forward_batch.reuse_dsa_topk_indices (no seed reuse)")
    s = getattr(getattr(forward_batch, "spec_info", None), "dsa_topk_indices", None)
    shape = tuple(getattr(s, "shape", ()) or ())
    if s is None or len(shape) != 2 or shape[0] < int(T) or shape[1] != int(width) or \
            "int32" not in str(getattr(s, "dtype", "")):
        raise DraftError(f"draft_decode seed {None if s is None else (shape, str(getattr(s, 'dtype', '')))}: "
                         f"need int32 [>= {T}, {width}]")
    return s


# ---------------------------------------------------------------------------------------------------------------
# the entry owner
# ---------------------------------------------------------------------------------------------------------------

def check_entry(nextn):
    """Refuse an entry owner this example does not capture: missing enorm / hnorm / eh_proj / decoder /
    shared_head.norm, a ``rot_weight`` (NPU rotation) that is not None, a forward whose source cannot be read."""
    for n in ("enorm", "hnorm", "eh_proj", "decoder", "shared_head"):
        _req(nextn, n, "entry owner")
    _req(nextn.shared_head, "norm", "entry owner shared_head")
    if not hasattr(nextn, "rot_weight"):
        raise DraftError("entry owner: no 'rot_weight' attribute (cannot tell whether h is rotated)")
    if nextn.rot_weight is not None:
        raise DraftError("entry owner rot_weight is not None (the NPU rotation of h): refused, the drafter UT "
                         "captures the unrotated entry only")
    return entry_source(nextn)


def entry_source(nextn):
    try:
        return inspect.getsource(type(nextn).forward)
    except (OSError, TypeError) as exc:
        raise DraftError(f"entry owner forward source unreadable ({exc}): the entry form cannot be checked")


def _fused_path(nextn):
    mod = sys.modules.get(type(nextn).__module__)
    if mod is None or not hasattr(mod, "_is_cuda"):
        raise DraftError(f"module {type(nextn).__module__} has no _is_cuda: which entry path runs is unknown")
    return bool(mod._is_cuda)


def entry_form_problems(src):
    """[] when the forward source holds the cat(enorm(e), hnorm(h)) -> eh_proj entry (in that order)."""
    out = []
    i, j, k = src.find("self.enorm("), src.find("self.hnorm("), src.find("self.eh_proj(")
    if min(i, j, k) < 0 or not i < j < k:
        out.append("entry form: self.enorm(...) / self.hnorm(...) / self.eh_proj(...) not found in that order")
    if "torch.cat(" not in src:
        out.append("entry form: no torch.cat of the two normed inputs")
    return out


def _eps(norm, what):
    for n in ("variance_epsilon", "eps"):
        v = getattr(norm, n, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
    raise DraftError(f"{what}: no positive variance_epsilon / eps")


def eh_proj_fact(eh):
    w = _req(eh, "weight", "eh_proj")
    cls = type(eh).__name__
    if cls in SPLIT_LINEARS:
        tp = SPLIT_LINEARS[cls]
    elif cls in REPLICATED_LINEARS:
        tp = "replicated"
    else:
        raise DraftError(f"eh_proj class {cls}: TP layout unknown (adapt REPLICATED_LINEARS / SPLIT_LINEARS)")
    qm = type(getattr(eh, "quant_method", None)).__name__ if getattr(eh, "quant_method", None) is not None else None
    return {"dtype": str(w.dtype).replace("torch.", ""), "shape": [int(x) for x in w.shape], "tp": tp,
            "class": cls, "quant_method": qm, "quantized": qm not in (None, "UnquantizedLinearMethod")}


def norm_weights_rel(nextn):
    """||enorm.weight - hnorm.weight|| / max(||enorm.weight||, ||hnorm.weight||) on the live weights."""
    a, b = nextn.enorm.weight.detach().float(), nextn.hnorm.weight.detach().float()
    den = max(float(a.norm()), float(b.norm()))
    if den == 0.0:
        raise DraftError("entry norm weights are all zero")
    return float((a - b).norm()) / den


def embed_source(nextn, target_model):
    """``target_shared`` when the entry owner's embedding weight IS the target's (same storage), else ``own``."""
    e = getattr(getattr(nextn, "embed_tokens", None), "weight", None)
    t = getattr(getattr(target_model, "embed_tokens", None), "weight", None) if target_model is not None else None
    if e is None or t is None:
        raise DraftError("embed_source: the draft / target embedding weights are not both readable")
    return "target_shared" if e.data_ptr() == t.data_ptr() else "own"


def entry_facts(nextn, target_model):
    src = check_entry(nextn)
    probs = entry_form_problems(src)
    if probs:
        raise DraftError("; ".join(probs))
    fused = _fused_path(nextn)
    ee, he = _eps(nextn.enorm, "enorm"), _eps(nextn.hnorm, "hnorm")
    return {"form": ENTRY_FORM, "concat_order": ["e", "h"],
            "eps": {"enorm": ee, "hnorm": ee if fused else he},
            "eps_shared": fused,          # the fused kernel applies enorm's eps to both norms
            "path": "fused_eh_norm" if fused else "cat",
            "pos0_mask": any(m in src for m in POS0_MARKERS),
            "eh_proj": eh_proj_fact(nextn.eh_proj), "embed_source": embed_source(nextn, target_model),
            "norm_weights_rel": norm_weights_rel(nextn)}


# ---------------------------------------------------------------------------------------------------------------
# what the capture observes on eager draft steps (each returns the fact or raises)
# ---------------------------------------------------------------------------------------------------------------

def _rows(x):
    if hasattr(x, "tolist"):
        x = x.tolist()
    return [tuple(r) if isinstance(r, (list, tuple)) else (r,) for r in x]


def _same(a, b):
    return _rows(a) == _rows(b)


def observe_recycle(next_h, prev_out_post, prev_out_pre=None):
    """The h a draft_decode step got vs the previous draft step's forward return (post final norm) / its pre-norm
    hidden: ``post_final_norm`` / ``pre_final_norm``; DraftError when it is neither."""
    if _same(next_h, prev_out_post):
        return "post_final_norm"
    if prev_out_pre is not None and _same(next_h, prev_out_pre):
        return "pre_final_norm"
    raise DraftError("the draft_decode h is neither the previous step's post-norm output nor its pre-norm hidden")


def observe_row_map(extend_topk, seed, Q, accept, select=None):
    """``last_accepted_row`` when request r's seed row == the extend's top-k row r * Q + a_r - 1 (and the recorded
    ``select`` is that row list); DraftError otherwise (another row map: not the case model's)."""
    rows = [r * int(Q) + int(a) - 1 for r, a in enumerate(accept)]
    if select is not None and [int(x) for x in (select.tolist() if hasattr(select, "tolist") else select)] != rows:
        raise DraftError(f"seed select {select} != the last accepted rows {rows}")
    ext, sd = _rows(extend_topk), _rows(seed)
    if len(sd) < len(rows) or any(sd[r] != ext[i] for r, i in enumerate(rows)):
        raise DraftError("the seed rows are not the extend's top-k at the last accepted rows")
    return ROW_MAP_LAST_ACCEPTED


def observe_seq_lens_semantics(positions, seq_lens, rows_per_req):
    """``prefix_plus_q`` when seq_lens[r] == last position of request r + 1, ``prefix_excl_q`` when it is the first
    position (the prefix); DraftError otherwise."""
    pos = [int(p) for p in (positions.tolist() if hasattr(positions, "tolist") else positions)]
    sl = [int(s) for s in (seq_lens.tolist() if hasattr(seq_lens, "tolist") else seq_lens)]
    q = int(rows_per_req)
    if len(pos) != len(sl) * q:
        raise DraftError(f"{len(pos)} positions != {len(sl)} requests x {q} rows")
    first, last = [pos[r * q] for r in range(len(sl))], [pos[r * q + q - 1] for r in range(len(sl))]
    if sl == [x + 1 for x in last]:
        return "prefix_plus_q"
    if sl == first:
        return "prefix_excl_q"
    raise DraftError(f"seq_lens {sl[:4]} are neither prefix + rows nor the prefix of positions {pos[:8]}")


CHAIN_BASE = "chain_base"     # MKDRAFT4 (ca4 observed): every chain step carries seq_lens == the cycle's P_r + a_r


def decode_seq_lens_candidates(positions, seq_lens, chain_base):
    """The seq_lens semantics a ``draft_decode`` step (one row per request) is consistent with: ``prefix_plus_q``
    (seq_lens == position + 1), ``prefix_excl_q`` (== position), ``chain_base`` (== the cycle's P_r + a_r,
    ``chain_base``, on every chain step). The recorder intersects them over the steps of the phase; a step consistent
    with none is refused (DraftError)."""
    pos = [int(p) for p in (positions.tolist() if hasattr(positions, "tolist") else positions)]
    sl = [int(s) for s in (seq_lens.tolist() if hasattr(seq_lens, "tolist") else seq_lens)]
    if len(pos) != len(sl):
        raise DraftError(f"draft_decode: {len(pos)} positions != {len(sl)} seq_lens")
    out = set()
    if sl == [p + 1 for p in pos]:
        out.add("prefix_plus_q")
    if sl == pos:
        out.add("prefix_excl_q")
    if chain_base and sl == [int(b) for b in chain_base]:
        out.add(CHAIN_BASE)
    if not out:
        raise DraftError(f"draft_decode seq_lens {sl[:4]} at positions {pos[:4]} (chain base {list(chain_base)[:4]}): "
                         "neither prefix + 1, the prefix, nor the chain base")
    return out


def step_evidence(num_reqs, tokens, hidden, seed=None, pad=-1):
    """The informativeness evidence of one captured drafter step (facts/steps.json fields): distinct rows of h over
    its ``tokens`` rows; on a seed-consuming step the distinct seed rows of the first ``num_reqs`` rows and the rows
    holding ``pad``."""
    h = _rows(hidden)[:int(tokens)]
    out = {"hidden_distinct_rows": len(set(h))}
    if seed is not None:
        s = _rows(seed)[:int(num_reqs)]
        out["seed_distinct_rows"] = len(set(s))
        out["seed_rows_with_pad"] = sum(1 for r in s if int(pad) in r)
    return out


# ---------------------------------------------------------------------------------------------------------------
# facts
# ---------------------------------------------------------------------------------------------------------------

def _spec():
    from sglang.srt.runtime_context import get_spec
    return get_spec()


def _width_rule(hf):
    from sglang.srt.configs.model_config import get_dsa_index_kpool, get_dsa_mtp_topk_width
    return int(get_dsa_index_kpool(hf)), int(get_dsa_mtp_topk_width(hf))


def _hf_int(hf, name):
    v = getattr(hf, name, None)
    if isinstance(v, bool) or not isinstance(v, int):
        raise DraftError(f"draft model config {name} {v!r}: not an integer (model facts are read, never assumed)")
    return v


def seed_facts(worker, hf, observed):
    """The seed half of the facts from the draft worker's own switches (``index_share_for_mtp_iteration``,
    ``dsa_seed_topk_width``, ``seed_dsa_topk_from_draft_extend``) and the width rule; observed dtype / pad / row map /
    count rule when the seed is reused."""
    share = bool(_req(worker, "index_share_for_mtp_iteration", "draft worker"))
    width = _req(worker, "dsa_seed_topk_width", "draft worker")
    from_extend = bool(_req(worker, "seed_dsa_topk_from_draft_extend", "draft worker"))
    if not share:
        return {"reuse": False, "mechanism": None, "width": None}
    if not from_extend:
        # share on but no extend seed: step 0 runs the indexer, later steps reuse it (another shape; family refuses)
        return {"reuse": True, "mechanism": SEED_MECHANISM, "width": None, "chain_reuse": CHAIN_AFTER_STEP0}
    kpool, rule_w = _width_rule(hf)
    if width != rule_w:
        raise DraftError(f"draft worker dsa_seed_topk_width {width} != {SEED_WIDTH_RULE} = {rule_w}")
    miss = [k for k in OBSERVED_SEED if k not in observed]
    if miss:
        raise DraftError(f"seed reuse: the capture did not observe {miss}")
    return {"reuse": True, "mechanism": SEED_MECHANISM, "width": int(width), "width_rule": SEED_WIDTH_RULE,
            "index_kpool": kpool, "dtype": str(observed["seed_dtype"]).replace("torch.", ""),
            "pad": int(observed["seed_pad"]), "row_map": observed["row_map"], "select": SEED_SELECT,
            "count_rule": observed["count_rule"], "attends_own_row": observed.get("attends_own_row"),
            "chain_reuse": CHAIN_EVERY_STEP}


def draft_facts(nextn, worker, runner, target_runner, meta=None, observed=None):
    """The body of ``facts/draft.json`` (DRAFTER_DESIGN 2.2 / 11) from the live entry owner ``nextn``, the draft
    worker ``worker`` (``EagleDraftWorker``), its ``runner`` (``is_draft_worker``) and the ``target_runner``, plus what
    the capture ``observed`` on eager draft steps (``OBSERVED`` keys; ``OBSERVED_SEED`` too when the seed is reused).
    ``meta`` adds the grid and the declared source. DraftError on anything unreadable."""
    observed = dict(observed or {})
    if not bool(getattr(runner, "is_draft_worker", False)):
        raise DraftError("runner is not the draft worker's (runner.is_draft_worker False)")
    miss = [k for k in OBSERVED if k not in observed]
    if miss:
        raise DraftError(f"the capture did not observe {miss} on an eager draft step")
    spec = _spec()
    hf = getattr(getattr(runner, "model_config", None), "hf_config", None)
    if hf is None:
        raise DraftError("draft runner.model_config.hf_config unreadable")
    q = _req(spec, "speculative_num_draft_tokens", "speculative config")
    steps = _req(spec, "speculative_num_steps", "speculative config")
    topk = _req(spec, "speculative_eagle_topk", "speculative config")
    rej = bool(_req(spec, "speculative_use_rejection_sampling", "speculative config"))
    if not isinstance(q, int) or not isinstance(steps, int) or steps < 2:
        raise DraftError(f"speculative num_draft_tokens {q!r} / num_steps {steps!r}: a chain needs >= 2 steps")
    if _hf_int(hf, "num_nextn_predict_layers") != 1:
        raise DraftError(f"num_nextn_predict_layers {getattr(hf, 'num_nextn_predict_layers', None)}: one MTP layer only")
    if not isinstance(topk, int):
        raise DraftError(f"speculative_eagle_topk {topk!r} unreadable (never assumed 1)")
    nl = _hf_int(hf, "num_hidden_layers")
    dec = nextn.decoder
    lid = getattr(dec, "layer_id", None)
    if not isinstance(lid, int) or isinstance(lid, bool):
        raise DraftError(f"draft decoder layer_id {lid!r} unreadable (the draft layer id is read, never assumed)")
    attn = _req(dec, "self_attn", "decoder")
    tgt_pool = getattr(target_runner, "token_to_kv_pool", None)
    pool = getattr(runner, "token_to_kv_pool", None)
    if pool is None or tgt_pool is None:
        raise DraftError("draft / target token_to_kv_pool unreadable")
    ext_cls = _extend_input_class()
    out = {"schema": SCHEMA, "phase": PHASE, "framework": "sglang",
           "spec_algorithm": algorithm_name(_req(runner, "spec_algorithm", "draft runner")),
           "draft_class": _qualname(nextn), "draft_layer_ids": [lid], "target_num_hidden_layers": nl,
           "q_per_req": int(q), "chain": int(steps) - 1, "num_steps": int(steps), "topk": int(topk),
           "ragged": "static", "seq_lens_semantics": observed["seq_lens_semantics"],
           "extend_rows_rule": observed["extend_rows_rule"],
           "entry": entry_facts(nextn, getattr(getattr(target_runner, "model", None), "model", None)),
           "hidden": {"extend_source": EXTEND_SOURCE, "recycle": observed["recycle"],
                      "vehicle_layers": observed.get("vehicle_layers")},
           "seed": seed_facts(worker, hf, observed),
           "logits_rows": {DRAFT_EXTEND: "selected_per_request" if hasattr(ext_cls, "select_index") else "all",
                           DRAFT_DECODE: "all"},
           "layer": {"class": _qualname(dec), "n_routed_experts": _hf_int(hf, "n_routed_experts"),
                     "experts_per_tok": _hf_int(hf, "num_experts_per_tok"),
                     "n_shared": _hf_int(hf, "n_shared_experts"), "scoring": getattr(hf, "scoring_func", None),
                     "routed_scaling": getattr(hf, "routed_scaling_factor", None),
                     "swa_width": getattr(hf, "sliding_window", None), "index_topk": _hf_int(hf, "index_topk"),
                     "own_indexer": getattr(attn, "indexer", None) is not None, "residual_in": None},
           "kv": {"pool": "draft", "separate_from_target": pool is not tgt_pool, "caches": list(observed["kv_caches"]),
                  "layer_id": getattr(attn, "layer_id", None)},
           "sampling": {"greedy_only": not rej, "rejection_sampling": rej},
           "tail": {"norm": "shared_head.norm", "where": "inside the entry owner's forward (residual_batch.final_norm)"}}
    if meta is not None:
        d = ((meta or {}).get("mt") or {}).get("draft") or {}
        nr = sorted({int(r) for r in d.get("num_reqs") or []} | {int(r) for r, _ in d.get("cases") or []}
                    | {len(c) for c in d.get("ctx_mix") or []})
        out["num_reqs"] = nr
        phases = ((meta or {}).get("mt") or {}).get("phases") or []
        out["widths"] = {ph: [r * (int(q) if ph == DRAFT_EXTEND else 1) for r in nr] for ph in
                         (DRAFT_EXTEND, DRAFT_DECODE) if ph in phases}
        out["source"] = {"meta_mt_draft": dict(d)}
    return out


def _extend_input_class():
    from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
    if not hasattr(EagleDraftExtendInput, SEED_SELECT):
        raise DraftError(f"EagleDraftExtendInput has no {SEED_SELECT}: the seed row selection is unknown")
    return EagleDraftExtendInput
