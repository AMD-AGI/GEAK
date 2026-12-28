# ported from: kernel_workflow/layer/scripts/fw_vllm_verify.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""vLLM speculative verify (``target_verify``) metadata of the layer UT (vendored into an MT task through
``mt_cases.files_for`` and pinned; phase B, notes/PLAN_B.md §1 / §3).

A verify step of a case (R requests, Q tokens each, chain, static Q; ``mt_cases.step_layout``): request r holds
P_r tokens, adds the Q tokens at positions P_r .. P_r+Q-1 (request-major rows, T = R*Q). vLLM's spec-decode batch
of it (``v1/worker/gpu/attn_utils.build_attn_metadata``, the worker's verify step):

* ``seq_lens`` = P_r + Q (vLLM counts the new tokens), ``seq_lens_cpu_upper_bound`` the same on the host,
  ``max_seq_len`` = max(P_r + Q);
* ``query_start_loc`` = arange(0, T + 1, Q) (stride Q), ``num_reqs`` = R, ``num_actual_tokens`` = T,
  ``max_query_len`` = Q;
* ``positions`` [T] = P_r + arange(Q) per request, ``slot_mapping`` [T] per token (``bt[r][pos // bs] * bs +
  pos % bs``, the frozen ``prefix_live.Engine.metadata`` formula);
* ``is_prefilling`` = all False (vLLM: ``num_computed < prompt_len``: a verify request is past its prompt -- the
  frozen generator marks every multi-token row as prefilling), ``req_idx`` = arange(R).

The builders split a batch with ``split_decodes_and_prefills(cm, decode_threshold=reorder_batch_threshold)``; a
builder declaring ``supports_spec_as_decode`` raises its threshold to ``max_decode_query_len(vllm_config)`` =
1 + ``speculative_config.num_speculative_tokens`` (``_init_reorder_batch_threshold``), the DSv4 indexer / SWA
builders read the same (``decode_threshold``). Without a ``speculative_config`` (the frozen vehicle / worker config)
a Q-token row is a PREFILL to them -- not what the deployed verify runs. ``speculative_config_for`` gives the config
the deployment's builders see (``num_speculative_tokens`` = Q - 1, the deployed method); ``apply_speculative`` sets it
on a VllmConfig BEFORE builders / the model are made. Hybrid (Mamba / GDN) models are refused: their spec-decode
builders need ``num_accepted_tokens`` / ``num_decode_draft_tokens_cpu`` the layer UT does not model.

Live capture (``layer_capture``, pinned): ``MK_CAPTURE_MAX_TOKENS`` alone (``select_max_tokens``, a row count) also
records a spec-decode verify step of R x Q <= n rows as a wide decode. ``select_decode_only`` additionally requires
the forward context's attention metadata to show one query token per request (``max_query_len`` 1); use it through
the overlay installer ``--module fw_vllm_verify --callable install_decode_only_from_env`` (same env as
``install_from_env``; MK_CAPTURE_MAX_TOKENS required). ``cases_vllm_mt.mt_sigs`` refuses such a step of a decode
case from its recorded metadata either way.

Stdlib only at import time; torch / vLLM are imported inside the functions.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys

NAME = "vllm"
VERIFY = "target_verify"

# vLLM internals read here (format: framework_reads.py; resolved in the installed vLLM by tests/test_vllm_reads.py).
VLLM_READS = {
    "vllm.v1.attention.backend": ["CommonAttentionMetadata", "CommonAttentionMetadata._token_to_req_indices_cache",
                                  "AttentionMetadataBuilder._init_reorder_batch_threshold",
                                  "AttentionMetadataBuilder.reorder_batch_threshold",
                                  ("max_decode_query_len", None)],
    "vllm.v1.attention.backends.utils": ["split_decodes_and_prefills(decode_threshold)"],
    "vllm.config": ["SpeculativeConfig", "SpeculativeConfig.num_speculative_tokens", "SpeculativeConfig.method",
                    "SpeculativeConfig.parallel_drafting", "SpeculativeConfig.enable_adaptive_verification",
                    "SpeculativeConfig.target_model_config", "SpeculativeConfig.target_parallel_config",
                    "SpeculativeConfig.draft_model_config", "SpeculativeConfig.draft_parallel_config",
                    "VllmConfig.speculative_config"],
    "vllm.config.speculative": ["SpeculativeMethod", "MTPModelTypes"],
    "vllm.v1.kv_cache_interface": ["MambaSpec"],
}

# read by the live-capture decode-only selector (select_decode_only)
VLLM_READS_CAPTURE = {
    "vllm.forward_context": ["get_forward_context", "is_forward_context_available", "ForwardContext.attn_metadata"],
}

# SGLang / deployment algorithm names -> vLLM SpeculativeConfig.method (a vLLM method name maps to itself; vLLM's
# deprecated per-model MTP names map to "mtp" as SpeculativeConfig.__post_init__ maps them)
METHOD_ALIASES = {"nextn": "mtp", "mtp": "mtp", "frozen_kv_mtp": "mtp", "eagle": "eagle", "eagle3": "eagle3",
                  "dspark": "dspark", "dflash": "dflash", "standalone": "draft_model", "ngram": "ngram"}

_SHIMS = {}


class VerifyError(ValueError):
    """A verify batch / vehicle the layer UT cannot build faithfully (refused, never approximated)."""


def _fw():
    """``fw_vllm.py`` next to this file, by path, once (``ut_contract.load_sibling``, as cases_vllm loads it)."""
    if "fw_vllm" not in _SHIMS:
        path = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ut_contract.py"))
        uc = sys.modules.get("ut_contract@" + path)
        if uc is None:
            uc = sys.modules.get("ut_contract")
            if uc is None or os.path.realpath(getattr(uc, "__file__", "") or "") != path:
                spec = importlib.util.spec_from_file_location("ut_contract", path)
                uc = importlib.util.module_from_spec(spec)
                sys.modules["ut_contract@" + path] = uc
                try:
                    spec.loader.exec_module(uc)
                except BaseException:
                    sys.modules.pop("ut_contract@" + path, None)
                    raise
                sys.modules.setdefault("ut_contract", uc)
            sys.modules.setdefault("ut_contract@" + path, uc)
        _SHIMS["fw_vllm"] = uc.load_sibling("fw_vllm", __file__)
    return _SHIMS["fw_vllm"]


# ---------------------------------------------------------------------------------------------------------
# the batch layout (pure python)
# ---------------------------------------------------------------------------------------------------------

def _q(q):
    q = int(q)
    if q < 1:
        raise VerifyError(f"verify: {q} tokens per request (>= 1)")
    return q


def _prefix(prefix_lens):
    p = [int(x) for x in prefix_lens]
    if not p or min(p) < 0:
        raise VerifyError(f"verify: prefix lengths {p} (one >= 0 per request)")
    return p


def verify_layout(prefix_lens, q):
    """The host-side fields of a verify batch: ``{"R", "Q", "T", "seq_lens" (P+Q), "query_start_loc" (stride Q),
    "positions" [T], "max_seq_len", "max_query_len"}`` (``mt_cases.step_layout`` of the same prefixes)."""
    p, q = _prefix(prefix_lens), _q(q)
    R = len(p)
    return {"R": R, "Q": q, "T": R * q, "seq_lens": [x + q for x in p],
            "query_start_loc": [i * q for i in range(R + 1)], "positions": [x + j for x in p for j in range(q)],
            "max_seq_len": max(p) + q, "max_query_len": q}


def verify_slots(bt, prefix_lens, q, block_size, device=None):
    """[T] int64 slot of every verify token: request r's token at position pos -> ``bt[r][pos // bs] * bs +
    pos % bs`` (the frozen ``prefix_live.Engine.metadata`` formula; ``bt`` row r = request r)."""
    import torch
    p, q, bs = _prefix(prefix_lens), _q(q), int(block_size)
    if int(bt.shape[0]) < len(p):
        raise VerifyError(f"verify: block table has {int(bt.shape[0])} rows for {len(p)} requests")
    dev = device if device is not None else bt.device
    pos = torch.cat([torch.arange(s, s + q, dtype=torch.int64, device=dev) for s in p])
    need = max(p) + q
    if -(-need // bs) > int(bt.shape[1]):
        raise VerifyError(f"verify: position {need - 1} needs block {(need - 1) // bs}, the table has "
                          f"{int(bt.shape[1])} columns")
    blk = torch.cat([bt[r].to(dev).long()[torch.arange(s, s + q, device=dev) // bs] for r, s in enumerate(p)])
    return blk * bs + pos % bs


def verify_common_kwargs(prefix_lens, q, *, block_table, slot_mapping, device, positions=None, seq_lens=None,
                         t2r=None):
    """The ``CommonAttentionMetadata`` kwargs of a verify batch (module doc): every field the frozen generator /
    ``fw_vllm.decode_group_metadata`` passes, with the verify values. ``seq_lens``: a device tensor to reuse (it must
    equal P + Q); ``positions`` default P_r + arange(Q)."""
    import numpy as np
    import torch
    lay = verify_layout(prefix_lens, q)
    R, T = lay["R"], lay["T"]
    sl_cpu = torch.tensor(lay["seq_lens"], dtype=torch.int32)
    if seq_lens is None:
        seq_lens = sl_cpu.to(device)
    elif [int(x) for x in seq_lens.detach().cpu().tolist()] != lay["seq_lens"]:
        raise VerifyError(f"verify: seq_lens {seq_lens.tolist()[:8]} != prefix + Q {lay['seq_lens'][:8]}")
    if positions is None:
        positions = torch.tensor(lay["positions"], dtype=torch.int64).to(device)
    elif int(positions.numel()) != T or [int(x) for x in positions.detach().cpu().tolist()] != lay["positions"]:
        raise VerifyError(f"verify: positions {positions.tolist()[:8]} are not P_r + arange({lay['Q']})")
    if int(slot_mapping.numel()) != T:
        raise VerifyError(f"verify: slot_mapping has {int(slot_mapping.numel())} entries, the batch {T} tokens")
    if int(block_table.shape[0]) != R:
        raise VerifyError(f"verify: block table has {int(block_table.shape[0])} rows for {R} requests")
    qsl = torch.tensor(lay["query_start_loc"], dtype=torch.int32)
    return dict(query_start_loc=qsl.to(device), query_start_loc_cpu=qsl, seq_lens=seq_lens,
                seq_lens_cpu_upper_bound=sl_cpu, num_reqs=R, num_actual_tokens=T, max_query_len=lay["Q"],
                max_seq_len=lay["max_seq_len"], block_table_tensor=block_table, slot_mapping=slot_mapping,
                causal=True, positions=positions, is_prefilling=torch.zeros(R, dtype=torch.bool),
                req_idx=np.arange(R, dtype=np.int32), _token_to_req_indices_cache=t2r)


def verify_common_metadata(prefix_lens, q, block_table, slot_mapping, device, *, positions=None, seq_lens=None,
                           t2r=None):
    """vLLM's ``CommonAttentionMetadata`` of a verify batch, field coverage checked (``fw_vllm.common_metadata``:
    a field vLLM adds that is neither passed nor a known default raises)."""
    from vllm.v1.attention.backend import CommonAttentionMetadata
    return _fw().common_metadata(CommonAttentionMetadata, verify_common_kwargs(
        prefix_lens, q, block_table=block_table, slot_mapping=slot_mapping, device=device, positions=positions,
        seq_lens=seq_lens, t2r=t2r))


def verify_group_metadata(caches, kv, device, q, graph=False):
    """``fw_vllm.decode_group_metadata`` of a verify batch: {cache name: metadata}, one verify
    ``CommonAttentionMetadata`` per cache (``kv.seq_lens`` = P + Q per request, ``kv.tables`` / ``kv.slots`` per
    cache, ``kv.slots[c]`` and ``kv.positions`` [T]), built by the cache's group (``build_metadata`` /
    ``build_metadata_for_cudagraph_capture``), the token -> request map shared between caches."""
    q = _q(q)
    sl = [int(x) for x in kv.seq_lens.detach().cpu().tolist()]
    prefix = [x - q for x in sl]
    md, t2r = {}, None
    for c in caches:
        cm = verify_common_metadata(prefix, q, kv.tables[c.name], kv.slots[c.name], device,
                                    positions=kv.positions, seq_lens=kv.seq_lens, t2r=t2r)
        md[c.name] = (c.group.build_metadata_for_cudagraph_capture(cm) if graph
                      else c.group.build_metadata(cm))
        t2r = getattr(cm, "_token_to_req_indices_cache", None)
    return md


def verify_single_cache_metadata(builder, prefix_lens, bt, slots, device, q):
    """``fw_vllm.single_cache_metadata`` of a verify batch of a single-cache layer (``builder.build(0, common)``)."""
    cm = verify_common_metadata(prefix_lens, q, bt, slots, device)
    return builder.build(0, cm)


# ---------------------------------------------------------------------------------------------------------
# builder classification / the speculative config of the vehicle
# ---------------------------------------------------------------------------------------------------------

def split(cm, threshold):
    """vLLM's ``split_decodes_and_prefills(cm, decode_threshold=threshold)`` -> (decodes, prefills, decode tokens,
    prefill tokens)."""
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills
    return tuple(int(x) for x in split_decodes_and_prefills(cm, decode_threshold=int(threshold or 1)))


def classification_problems(cm, threshold):
    """Why a builder with decode threshold ``threshold`` does not take every row of ``cm`` as a decode ([] = it
    does; as the deployed verify step: R decodes, T decode tokens)."""
    got = split(cm, threshold)
    want = (int(cm.num_reqs), 0, int(cm.num_actual_tokens), 0)
    if got != want:
        return [f"split_decodes_and_prefills(decode_threshold={threshold}) = {got} (decodes, prefills, decode "
                f"tokens, prefill tokens), the verify batch needs {want}: the builder's threshold is below Q "
                f"{int(cm.max_query_len)} (the config has no speculative_config with num_speculative_tokens Q - 1)"]
    return []


def _mtp_names():
    try:
        import typing
        from vllm.config.speculative import MTPModelTypes
        return set(typing.get_args(MTPModelTypes))
    except Exception:  # noqa: BLE001
        return set()


def _methods():
    import typing
    from vllm.config.speculative import SpeculativeMethod

    def flat(t):
        for a in typing.get_args(t):
            if isinstance(a, str):
                yield a
            else:
                yield from flat(a)
    return set(flat(SpeculativeMethod))


def vllm_method(method):
    """vLLM's ``SpeculativeConfig.method`` for a deployment's algorithm name (SGLang ``DSPARK`` / ``NEXTN`` /
    ``EAGLE`` ..., or a vLLM method). VerifyError for an unknown / empty one."""
    m = str(method or "").strip().lower()
    if not m:
        raise VerifyError("verify: no speculative algorithm (meta.mt.verify.algorithm) to build the vehicle's "
                          "speculative_config from")
    m = METHOD_ALIASES.get(m, m)
    if m in _mtp_names():
        m = "mtp"
    known = _methods()
    if m not in known:
        raise VerifyError(f"verify: speculative algorithm {method!r} is not a vLLM SpeculativeConfig.method "
                          f"({sorted(known)})")
    return m


def max_decode_query_len(vcfg):
    """vLLM's ``max_decode_query_len(vllm_config)`` (the widest query a spec-as-decode builder takes as a decode);
    1 + num_speculative_tokens on a vLLM without it."""
    try:
        from vllm.v1.attention.backend import max_decode_query_len as f
    except ImportError:
        f = None
    if f is not None:
        return int(f(vcfg))
    sc = getattr(vcfg, "speculative_config", None)
    n = getattr(sc, "num_speculative_tokens", None) if sc is not None else None
    return 1 + int(n) if n is not None else 1


def hybrid_problems(vcfg, specs=()):
    """Why verify is refused for this model ([] = not hybrid): a hybrid (attention + Mamba / GDN) model_config, or a
    ``MambaSpec`` among ``specs`` (the caches the vehicle / layer builds)."""
    out = []
    mc = getattr(vcfg, "model_config", None)
    if mc is not None and getattr(mc, "is_hybrid", False) is True:
        out.append("the model is hybrid (model_config.is_hybrid): its Mamba / GDN spec-decode builders need "
                   "num_accepted_tokens / num_decode_draft_tokens_cpu, which the layer UT does not model")
    try:
        from vllm.v1.kv_cache_interface import MambaSpec
    except ImportError:
        MambaSpec = ()
    bad = [type(s).__name__ for s in specs if MambaSpec and isinstance(s, MambaSpec)]
    if bad:
        out.append(f"state (Mamba) caches {bad[:4]}: verify of a hybrid layer is not supported")
    return out


def _defaults(cls):
    out = {}
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            v = f.default
            if hasattr(v, "get_default") and type(v).__name__ == "FieldInfo":     # pydantic Field(default=...)
                v = v.get_default(call_default_factory=True)
        elif f.default_factory is not dataclasses.MISSING:
            v = f.default_factory()
        else:
            raise VerifyError(f"verify: vLLM's {cls.__name__}.{f.name} has no default (a required field this "
                              "vehicle config does not know)")
        out[f.name] = v
    return out


def speculative_config_for(vcfg, q, method):
    """The ``speculative_config`` the deployment's builders see for a chain verify of ``q`` tokens per request:
    ``vcfg.speculative_config`` when the engine args already carry one (checked: num_speculative_tokens == q - 1,
    the same method), else a vLLM ``SpeculativeConfig`` with ``method`` (``vllm_method``), num_speculative_tokens =
    q - 1, parallel drafting / adaptive verification off, made without ``__post_init__`` (that resolves and loads a
    draft model; the layer vehicle never drafts): the draft model / parallel config are the target's (as vLLM does
    for ngram), every other field its default. None for q == 1 (a 1-token row is a decode without speculation).
    VerifyError when it cannot be faithful."""
    q = _q(q)
    m = vllm_method(method)
    have = getattr(vcfg, "speculative_config", None)
    if have is not None:
        n = getattr(have, "num_speculative_tokens", None)
        hm = vllm_method(getattr(have, "method", None))
        if n is None or int(n) != q - 1 or hm != m:
            raise VerifyError(f"verify: the engine's speculative_config (method {hm}, num_speculative_tokens {n}) "
                              f"is not the task's (method {m}, Q {q}: num_speculative_tokens {q - 1})")
        return have
    if q == 1:
        return None
    from vllm.config import SpeculativeConfig
    kw = _defaults(SpeculativeConfig)
    kw.update(method=m, num_speculative_tokens=q - 1, parallel_drafting=False, enable_adaptive_verification=False,
              target_model_config=getattr(vcfg, "model_config", None),
              target_parallel_config=getattr(vcfg, "parallel_config", None),
              draft_model_config=getattr(vcfg, "model_config", None),
              draft_parallel_config=getattr(vcfg, "parallel_config", None))
    sc = object.__new__(SpeculativeConfig)
    for k, v in kw.items():
        object.__setattr__(sc, k, v)
    object.__setattr__(sc, "_mk_vehicle", True)
    return sc


def apply_speculative(vcfg, q, method):
    """Set ``vcfg.speculative_config = speculative_config_for(vcfg, q, method)`` (before the model / builders are
    made from it) and check what the builders will see: ``max_decode_query_len(vcfg) == q`` (every Q-token row a
    decode). Refuses a hybrid model. Returns ``vcfg``."""
    q = _q(q)
    bad = hybrid_problems(vcfg)
    if bad:
        raise VerifyError("verify: " + "; ".join(bad))
    sc = speculative_config_for(vcfg, q, method)
    if sc is not getattr(vcfg, "speculative_config", None):
        try:
            vcfg.speculative_config = sc
        except Exception:  # noqa: BLE001  (a frozen config object)
            object.__setattr__(vcfg, "speculative_config", sc)
    got = max_decode_query_len(vcfg)
    if got != q:
        raise VerifyError(f"verify: max_decode_query_len(vllm_config) = {got}, the verify batch has {q} tokens per "
                          "request (a spec-as-decode builder would classify the rows differently from the deployment)")
    return vcfg


def vehicle_problems(vcfg, q, specs=()):
    """Why a VllmConfig cannot build verify batches of ``q`` tokens per request as the deployment does ([] = it
    can): hybrid model / state caches, or ``max_decode_query_len`` != q (no / another speculative_config)."""
    out = hybrid_problems(vcfg, specs)
    got = max_decode_query_len(vcfg)
    if got != _q(q):
        out.append(f"the vehicle's max_decode_query_len is {got}, not Q {q} (no speculative_config with "
                   f"num_speculative_tokens {q - 1}: its builders would take the verify rows as prefills)")
    return out


def verify_of(meta):
    """(q, method) of a task's verify declaration (``meta.mt.verify``: ``q_per_req``, ``algorithm``), or None
    when the task has no target_verify phase."""
    mt = (meta or {}).get("mt")
    if not isinstance(mt, dict):
        return None
    phases = [str(p) for p in mt.get("phases") or []]
    v = mt.get("verify")
    if VERIFY not in phases and not v:
        return None
    if not isinstance(v, dict) or v.get("q_per_req") is None:
        raise VerifyError("verify: meta.mt declares target_verify without mt.verify.q_per_req")
    topk = int(v.get("topk", 1) or 1)
    if topk != 1:
        raise VerifyError(f"verify: mt.verify.topk {topk} (only chain verify, topk 1)")
    return int(v["q_per_req"]), v.get("algorithm")


def facts_of(vcfg, q, method, *, attn_backend=None):
    """The vLLM side of ``facts/verify.json`` (notes/PLAN_B.md §4; written by the freeze's capture step)."""
    sc = getattr(vcfg, "speculative_config", None)
    return {"schema": "mk.facts/1", "phase": VERIFY, "framework": NAME, "spec_algorithm": str(method or ""),
            "spec_method": vllm_method(method), "q_per_req": int(q), "topk": 1, "spec_steps": 1,
            "gamma": int(q) - 1, "ragged_verify_mode": "static", "seq_lens_semantics": "prefix_plus_q",
            "seq_lens_cpu_includes_q": True, "backend_self_adds_q": False,
            "max_decode_query_len": max_decode_query_len(vcfg),
            "speculative_config_source": ("none" if sc is None else "vehicle" if getattr(sc, "_mk_vehicle", False)
                                          else "engine_args"),
            "attn_backend": attn_backend}


# ---------------------------------------------------------------------------------------------------------
# live capture: a decode-only step selector (layer_capture is pinned; this replaces its selector, not its bytes)
# ---------------------------------------------------------------------------------------------------------

DECODE_ONLY_INSTALLER = "install_decode_only_from_env"


def _rows(args, kwargs):
    """Rows of the first tensor argument (``layer_capture.select_max_tokens``'s row count), None without one."""
    for x in list(args) + list(kwargs.values()):
        shape = getattr(x, "shape", None)
        if shape is not None and len(shape) >= 1:
            return int(shape[0])
    return None


def _attr_int(md, name):
    """An int field of a metadata object or its ``_mk_common`` (host ints only: never a device sync)."""
    for o in (md, getattr(md, "_mk_common", None)):
        v = getattr(o, name, None) if o is not None else None
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            return v
    return None


def _n_reqs(md):
    n = _attr_int(md, "num_reqs")
    if n is not None:
        return n
    for o in (md, getattr(md, "_mk_common", None)):
        qsl = getattr(o, "query_start_loc", None) if o is not None else None
        shape = getattr(qsl, "shape", None)
        if shape is not None and len(shape) == 1:
            return int(shape[0]) - 1
    return None


def metadata_query_verdict(am):
    """Is the step whose ``ForwardContext.attn_metadata`` is ``am`` (one object, a {layer: md} dict or a list of
    them) one query token per request? True: every metadata object with a ``max_query_len`` has 1 and every one
    with ``num_actual_tokens`` and a request count (``num_reqs``, else ``query_start_loc`` length - 1) has
    tokens == requests; False: one of them shows more (a spec-decode verify, a prefill, a mixed batch); None: no
    metadata object carries those fields (no forward context, a profile / dummy run)."""
    if isinstance(am, (list, tuple)):
        mds = [m for x in am for m in ((x or {}).values() if isinstance(x, dict) else [x])]
    elif isinstance(am, dict):
        mds = list(am.values())
    else:
        mds = [am]
    seen = False
    for md in mds:
        if md is None:
            continue
        mq = _attr_int(md, "max_query_len")
        if mq is not None:
            seen = True
            if mq != 1:
                return False
        nt, nr = _attr_int(md, "num_actual_tokens"), _n_reqs(md)
        if nt is not None and nr is not None:
            seen = True
            if nt != nr:
                return False
    return True if seen else None


def _forward_metadata():
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if not is_forward_context_available():
            return None
        return get_forward_context().attn_metadata
    except Exception:  # noqa: BLE001  (no vLLM / no context: the row-count fallback decides)
        return None


def select_decode_only(n=None, metadata=None):
    """A ``layer_capture`` step selector (``select_max_tokens(n)``'s contract: ``sel(args, kwargs) -> bool``)
    that records only DECODE calls: the forward context's attention metadata must show one query token per
    request (``metadata_query_verdict`` True), and, with ``n``, the first tensor argument must have <= n rows.
    Without metadata fields (None) the row count alone decides, and only with ``n`` (no bound, no evidence: not
    recorded). So a spec-decode verify step of R x Q <= n rows -- which ``select_max_tokens(n)`` records as a
    wide decode -- is not recorded. ``metadata``: a zero-argument callable returning the attn_metadata (tests;
    default vLLM's ``get_forward_context().attn_metadata``)."""
    get = metadata or _forward_metadata

    def sel(args, kwargs):
        rows = _rows(args, kwargs)
        if n is not None and rows is not None and rows > int(n):
            return False
        verdict = metadata_query_verdict(get())
        if verdict is None:
            return n is not None
        return verdict
    sel.decode_only = True
    return sel


def _layer_capture():
    """The ``layer_capture`` module the overlay serves (sys.modules / sys.path), else the sibling file."""
    m = sys.modules.get("layer_capture")
    if m is not None:
        return m
    try:
        import layer_capture as m  # noqa: F401
        return m
    except ImportError:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layer_capture.py")
        spec = importlib.util.spec_from_file_location("layer_capture", path)
        m = importlib.util.module_from_spec(spec)
        sys.modules["layer_capture"] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop("layer_capture", None)
            raise
        return m


def install_decode_only_from_env():
    """``layer_capture.install_from_env`` (same env) with the decode-only selector: overlay installer entry
    ``overlay_setup.py add-installer --module fw_vllm_verify --callable install_decode_only_from_env`` (copy
    ``fw_vllm_verify.py`` next to ``layer_capture.py`` in the overlay) in place of ``--module layer_capture
    --callable install_from_env``. ``install`` builds its selector as ``select_max_tokens(MK_CAPTURE_MAX_TOKENS)``
    (a module-global lookup at the layer's first call), so this rebinds ``layer_capture.select_max_tokens`` to
    ``select_decode_only`` in the running process (the pinned file's bytes are unchanged) and requires
    ``MK_CAPTURE_MAX_TOKENS`` as an integer >= 1 (unset, "0" or another falsy bound: ``install`` builds no selector
    and would record every call; a negative bound records nothing): anything else is refused (stderr, no rebind, not
    installed)."""
    raw = os.environ.get("MK_CAPTURE_MAX_TOKENS", "").strip()
    try:
        bound = int(raw) if raw else None
    except ValueError:
        bound = None
    if bound is None or bound < 1:
        what = "unset" if not raw else f"{raw!r} is not an integer >= 1"
        sys.stderr.write(f"[fw_vllm_verify] MK_CAPTURE_MAX_TOKENS {what}: the decode-only capture needs a row bound "
                         "of at least 1; not installed\n")
        return
    lc = _layer_capture()
    lc.select_max_tokens = select_decode_only
    sys.stderr.write("[fw_vllm_verify] layer_capture selector -> select_decode_only (max_query_len == 1)\n")
    lc.install_from_env()
