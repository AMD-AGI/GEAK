# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa; container w3-glm53, the first drafter target GLM-5.3 NextN).
"""EXAMPLE, NOT A DEPENDENCY (MKDRAFT5): the drafter REFERENCE RECORD and the REPLAY of the rank protocol, WRITTEN FOR
SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa). Vendored into a drafter task's ``hooks/`` with the other drafter extras
(``layer/tools/vendor_hooks.py --fw sglang --task T``); the family shim ``sglang_dsa_draft/sglang_draft/layer_hooks.py``
calls it. Imports nothing from SGLang / torch at module level.

The reference record (capture, generation mode)
-----------------------------------------------
``RefTap`` sits over the ``DraftRecorder`` on the LIVE entry owner (``DeepseekModelNextN``) while the drafter harness
drives SGLang's own scheduler (``draft_harness_sglang.run_plan``). For every RECORDED draft step (the recorder's evidence
rows grow by one in the call: the plan's reference steps, in order) it keeps one reference step of the rank protocol,
read from the framework's own objects (never from the declaration):

* ``args`` = [input_embeds e (the native embedding the entry owner computed), hidden_prev h
  (``spec_info.hidden_states[:T]``), positions, seed_topk (draft_decode: ``spec_info.dsa_topk_indices[:R]`` the decoder
  consumes; draft_extend: None)] (family ``call.args``, ``draft_harness_sglang.ARGS_LAYOUT``); ``kwargs`` {} (the
  forward batch is a framework argument: the replay supplies it);
* ``out`` = [branch, residual, seed leaf]: the decoder's output pair as the entry owner hands it to SGLang's residual
  stream (the first ``residual_batch.complete_output(hidden, forward_batch)`` of the call: the owed partial and
  ``forward_batch.residual_stream.residual``), then draft_extend ``spec_info.dsa_seed_topk_capture[:T]`` (the seed_out
  the forward published, before the row map) / draft_decode ``spec_info.dsa_topk_indices[:R]`` after the call (the
  seed it handed on);
* ``extra``: the target harnesses' KV record (``layer_capture_sglang.kv_window_extra`` fields) of the DRAFT pool, per
  request the rows of positions 0 .. ``extent - 1`` after the step (``extent`` = max(seq_len, last position + 1): a
  draft_decode chain step sits past its seq_len), the index-K pages holding them, and ``draft`` {phase, R, Q, T, j,
  prefix, accept} of the step.

``reference(...)`` assembles the dict ``synth_ref.save`` stores (``ref["mk_cases"]`` = ``draft_harness_sglang.ref_index``).

The replay (cold verify / controls / timing: setup without a recorder)
---------------------------------------------------------------------
``DraftEnv.build`` builds the same scheduler on the same vehicle (``draft_harness_sglang.draft_worker``) and re-runs the
same plan through ``run_plan`` with the NATIVE entry forward (the instance attribute, removed after), the target verify
steered as at the capture. At each reference step it SNAPSHOTS the framework's live structure: a copy of the forward
batch (tensor fields cloned, the spec input copied with its tensors cloned), the active ``ForwardContext`` (its attention
backend), the backend's ``forward_metadata`` (owned copy, ``cases_sglang._own``) and the step's ``req_to_token`` rows.
Structure from the framework, DATA from the record: the snapshot's positions / seq_lens / KV slots must equal the
record's (else RuntimeError: the replay would not be the captured step), and every call reads the recorded e / h / seed
and the recorded KV window, written back into the step's own slots (``DraftKV``) whenever another step ran in between
(the scheduler reuses slots of finished requests; a sequence run reseeds only at its first step).
``DraftCases`` (``cases_vllm.DecoderCases`` + the drafter's own hooks) is the rank protocol on it.

Unverified pieces raise ``draft_harness_sglang.Unverified`` naming the unknown.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = "draft_replay_sglang.py"
VERSION = "1"
SEED_SENTINEL = -7          # the extend's capture buffer before each replayed call (a forward that publishes nothing
#                             leaves it, never the previous call's seed)
EXTEND, DECODE = "draft_extend", "draft_decode"

SGLANG_READS = {
    "sglang.srt.layers.layer_boundary.residual.batch": ["complete_output", "start"],
    "sglang.srt.model_executor.forward_context": ["ForwardContext", "forward_context", "get_forward_context",
                                                  "get_token_to_kv_pool", "get_req_to_token_pool"],
    "sglang.srt.runtime_context": ["get_model"],
    "sglang.srt.models.deepseek_nextn": ["DeepseekModelNextN.forward", "DeepseekModelNextN.embed_input_ids",
                                         "DeepseekModelNextN.enorm", "DeepseekModelNextN.hnorm",
                                         "DeepseekModelNextN.eh_proj"],
}


def _sibling(name):
    key = f"_dhr_{name}"
    path = os.path.join(HERE, f"{name}.py")
    m = sys.modules.get(key)
    if m is not None and os.path.realpath(getattr(m, "__file__", "") or "") == os.path.realpath(path):
        return m
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{SCRIPT}: {path} missing (vendor_hooks.py --fw sglang --task <drafter task>)")
    spec = importlib.util.spec_from_file_location(key, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return m


def H():
    return _sibling("draft_harness_sglang")


def dc():
    return _sibling("draft_capture_sglang")


def cs():
    """``cases_sglang`` (its ``cv`` = cases_vllm, ``lcs`` = layer_capture_sglang, ``_own``)."""
    return _sibling("cases_sglang")


def DraftError(*a):          # noqa: N802
    return dc().fw().DraftError(*a)


def _is_t(x):
    return hasattr(x, "detach") and hasattr(x, "shape")


def _ints(x):
    return [int(v) for v in (x.tolist() if hasattr(x, "tolist") else x)]


# ---------------------------------------------------------------------------------------------------------------
# the tail tap: the decoder's output pair where the entry owner hands it to SGLang's residual stream
# ---------------------------------------------------------------------------------------------------------------

_ACTIVE = {}          # {"tap": the TailTap of the running call}: the shim's split_out / join_out act on its pair


def active_tap():
    """The TailTap of the replayed call that is running (the judge's generic output controls perturb its pair:
    split_out / join_out of the shim), else RuntimeError."""
    tap = _ACTIVE.get("tap")
    if tap is None or tap.branch is None:
        raise RuntimeError("no replayed draft step has handed its (hidden, residual) pair to complete_output yet")
    return tap


class TailTap:
    """While ``active()``: the FIRST ``residual_batch.complete_output(hidden, forward_batch)`` call records (branch, residual)
    -- the owed partial of ``hidden`` (``layer_capture_sglang.owed_partial``) and ``forward_batch.residual_stream.residual``,
    cloned before SGLang completes the sum. Both the native entry owner and a candidate adapter hand the decoder's pair
    to the stream there (DRAFTER_DESIGN 11.1: the tail is native). Later calls (a count-probe rerun) are not recorded."""

    def __init__(self):
        self.branch = self.residual = self.ret = None
        self.calls = self.norm_calls = 0

    @contextlib.contextmanager
    def active(self):
        from sglang.srt.layers.layer_boundary.residual import batch as RB
        orig, orig_norm = RB.complete_output, RB.final_norm
        lcs = cs().lcs
        tap = self

        def final_norm(*a, **k):
            out = orig_norm(*a, **k)
            tap.norm_calls += 1
            if tap.norm_calls == 1:
                tap.ret = out
            return out

        def complete_output(hidden_states, forward_batch, *a, **k):
            tap.calls += 1
            if tap.calls == 1:
                b, _ = lcs.owed_partial(hidden_states)
                st = getattr(forward_batch, "residual_stream", None)
                r = getattr(st, "residual", None)
                tap.branch = b.clone()
                tap.residual = r.clone() if _is_t(r) else None
            return orig(hidden_states, forward_batch, *a, **k)

        RB.complete_output, RB.final_norm = complete_output, final_norm
        prev = _ACTIVE.get("tap")
        _ACTIVE["tap"] = tap
        try:
            yield tap
        finally:
            RB.complete_output, RB.final_norm = orig, orig_norm
            _ACTIVE["tap"] = prev


def canonical_indexer(owner):
    """``layer_capture_sglang.canonical_indexer_hooks`` on the entry owner's indexer (the target harnesses' rule, at
    the capture and on every replay leg): SGLang's top-k (``topk_transform_paged_v2``) returns the same set in a
    run-dependent order for long rows (MKDRAFT5, ca4: three draft_extend calls on one state at context 8192 gave three
    orders, the sparse attention summed differently each time); the hook puts every returned top-k row in the
    canonical order (ascending, -1 last), so the extend's output and the seed it publishes are a function of its
    inputs. Returns the hook handles; an owner with no indexer gets none."""
    return cs().lcs.canonical_indexer_hooks(owner)


# ---------------------------------------------------------------------------------------------------------------
# the KV record of one draft step (the draft pool; the target harnesses' kv_window_extra fields)
# ---------------------------------------------------------------------------------------------------------------

def _request_rows(kind, R, Q):
    return [list(range(r * Q, r * Q + Q)) for r in range(R)] if kind == EXTEND else [[r] for r in range(R)]


def kv_record(owner, fb, positions, kind, R, Q):
    """``extra`` of one draft step after its forward (inside the draft runner's forward context): the draft pool's
    geometry, and per request the K / V rows of positions 0 .. extent - 1 (``extent`` = max(seq_len, last position of
    the request + 1)) as ``kv_window`` entries {seq_len (the forward batch's), extent, first_block 0, block_ids, rows,
    pages [extent, H, 1, k bytes + v bytes] uint8, index_k_pages, index_k_page_ids}."""
    import torch
    from sglang.srt.model_executor import forward_context as Fc
    lcs = cs().lcs
    pool = Fc.get_token_to_kv_pool()
    r2t = Fc.get_req_to_token_pool().req_to_token
    name, attn = lcs.find_attention(owner, pool)
    if attn is None:
        raise DraftError("draft step: the entry owner has no KV attention submodule")
    lid = int(attn.layer_id)
    k, v = pool.get_key_buffer(lid), pool.get_value_buffer(lid)
    kb, vb = k.view(torch.uint8), v.view(torch.uint8)
    sl = fb.seq_lens.detach().cpu().to(torch.int64)[:R]
    rpi = fb.req_pool_indices.detach().cpu().to(torch.int64)[:R]
    pos = _ints(positions)
    rec = dict(framework="sglang", layer_id=lid, attn_module=name, is_swa=False, window=None, page_size=1,
               block_size=1, kv_block_dim=0, seq_lens=sl.clone(), positions=positions.detach().cpu().clone(),
               out_cache_loc=fb.out_cache_loc.detach().cpu().to(torch.int64).clone(), req_pool_indices=rpi.clone(),
               slot_mapping=fb.out_cache_loc.detach().cpu().to(torch.int64).clone(),
               k_buffer_shape=list(k.shape), v_buffer_shape=list(v.shape),
               kv_cache_shape=[int(k.shape[0]), int(k.shape[1]), 1,
                               int(k.shape[-1] * k.element_size() + v.shape[-1] * v.element_size())],
               kv_cache_dtype=str(k.dtype), kv_store_dtype="torch.uint8", v_aliases_k=lcs._same_storage(k, v),
               head_dim=int(k.shape[-1]), v_head_dim=int(v.shape[-1]), kv_heads=int(k.shape[1]),
               req_to_token_stride=int(r2t.stride(0)))
    for s in ("k_scale", "v_scale"):
        t = getattr(attn, s, None)
        if _is_t(t):
            rec[s] = t.detach().cpu().clone()
    for s in ("k_scale_float", "v_scale_float"):
        if isinstance(getattr(attn, s, None), (int, float)):
            rec[s] = float(getattr(attn, s))
    rec["attn_backend"] = type(Fc.get_forward_context().attn_backend).__name__
    ik = lcs.index_k_buffer(owner, pool)
    if isinstance(ik, str):
        raise DraftError(f"draft step: {ik}")
    if ik is not None:
        buf, ips, ilid = ik
        rec["index_k"] = {"layer_id": ilid, "page_size": ips, "page_bytes": int(buf.shape[1]), "dtype": str(buf.dtype)}
    wins = []
    for r, rows in enumerate(_request_rows(kind, R, Q)):
        L = int(sl[r])
        ext = max(L, max(pos[i] for i in rows) + 1)
        ids = r2t[int(rpi[r]), :ext].to(torch.int64)
        kr, vr = kb.index_select(0, ids.to(kb.device)), vb.index_select(0, ids.to(vb.device))
        pg = torch.cat([kr.reshape(kr.shape[0], kr.shape[1], -1), vr.reshape(vr.shape[0], vr.shape[1], -1)], -1)
        w = {"seq_len": L, "extent": ext, "first_block": 0, "block_ids": ids.detach().cpu().clone(),
             "rows": ids.detach().cpu().clone(), "pages": pg.unsqueeze(2).detach().cpu().clone()}
        if ik is not None:
            pids = _page_ids(ids, ips)
            w["index_k_page_ids"] = pids.detach().cpu().clone()
            w["index_k_pages"] = buf.index_select(0, pids.to(buf.device)).detach().cpu().clone()
        wins.append(w)
    rec["kv_window"] = wins
    return rec


def _page_ids(ids, ips):
    """The index pages holding token locations ``ids``, each once, in first-use order."""
    import torch
    p = (ids.to(torch.int64) // int(ips)).tolist()
    seen, out = set(), []
    for x in p:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return torch.tensor(out, dtype=torch.int64)


# ---------------------------------------------------------------------------------------------------------------
# the seed as sequence positions (the judge's returned top-k form: topk_out FORM / RULE)
# ---------------------------------------------------------------------------------------------------------------
MOE_BOUNDARY = "decoder.mlp"      # the router input boundary recorded per step (generate_meta's router near-tie band)


def _topk_mod():
    return _sibling("topk_out")


def seed_lut(windows, kind, R, Q, positions, device=None):
    """The KV-location -> sequence-position lookup of one draft step (device tensors, built once per step outside any
    graph): ``{lo, n, pos_of, req_of (int64 [n], -1 elsewhere), row_req (int64 [rows]), row_lim (int64 [rows])}``.
    Row i belongs to request ``row_req[i]`` (draft_extend: i // Q; draft_decode: i) and may select positions below
    ``row_lim[i]`` (draft_extend: its own position + 1 = P_r + j + 1; draft_decode: the request's seq_len, the
    chain base P_r + a_r the reused seed was selected under)."""
    import torch
    ids = [w["block_ids"].to(torch.int64) for w in windows]
    allv = torch.cat(ids)
    lo, hi = int(allv.min()), int(allv.max())
    n = hi - lo + 1
    pos_of = torch.full((n,), -1, dtype=torch.int64)
    req_of = torch.full((n,), -1, dtype=torch.int64)
    for r, t in enumerate(ids):
        pos_of[t - lo] = torch.arange(t.shape[0], dtype=torch.int64)
        req_of[t - lo] = r
    rr = _request_rows(kind, R, Q)
    row_req = torch.tensor([r for r, rows in enumerate(rr) for _ in rows], dtype=torch.int64)
    pos = _ints(positions)
    if kind == EXTEND:
        lim = [pos[i] + 1 for rows in rr for i in rows]
    else:
        lim = [int(windows[r]["seq_len"]) for r in range(R)]
    out = {"lo": lo, "n": n, "pos_of": pos_of, "req_of": req_of, "row_req": row_req,
           "row_lim": torch.tensor(lim, dtype=torch.int64)}
    return {k: (v.to(device) if device is not None and hasattr(v, "to") else v) for k, v in out.items()}


def rolled_lut(lut, k):
    """``lut`` for a seed whose rows were rotated by ``k`` requests (``torch_roll``): row r now holds the selection of
    row r - k, so its request and limit are that row's."""
    import torch
    if not k:
        return lut
    return dict(lut, row_req=torch.roll(lut["row_req"], int(k), 0), row_lim=torch.roll(lut["row_lim"], int(k), 0))


def seed_positions(leaf, lut):
    """``leaf`` (int [rows, W] KV locations, -1 padded) as int32 sequence positions in the canonical order (ascending,
    -1 last; ``topk_out.RULE``): -1 stays -1 (PAD); a location that is not this row's request's, or at / past the
    row's limit, becomes ``topk_out.FOREIGN`` (sorted after the pads: the marker is kept). Device ops only
    (graph-capturable)."""
    import torch
    T = _topk_mod()
    t = leaf.to(torch.int64)
    n = int(lut["n"])
    idx = t - int(lut["lo"])
    inside = (idx >= 0) & (idx < n)
    ci = idx.clamp(0, n - 1)
    p = lut["pos_of"][ci]
    r = lut["req_of"][ci]
    foreign = ~inside | (r != lut["row_req"].unsqueeze(-1)) | (p < 0) | (p >= lut["row_lim"].unsqueeze(-1))
    pos = torch.where(t < 0, torch.full_like(t, int(T.PAD)), torch.where(foreign, torch.full_like(t, int(T.FOREIGN)), p))
    big = torch.iinfo(torch.int64).max // 2
    key = torch.where(pos >= 0, pos, big - pos)          # valid ascending, then PAD (-1), then FOREIGN: markers kept
    return pos.gather(-1, key.sort(dim=-1).indices).to(torch.int32)


def seed_record(leaf, windows, kind, R, Q, positions):
    """``extra.topk_out`` of a reference step (the judge's own-top-k record, ``topk_out.own_record``'s fields): the
    seed the step returns (draft_extend: the capture it published; draft_decode: the seed it hands on), as canonical
    sequence positions. Refused (DraftError) when a row selects a foreign location or repeats a position."""
    import torch
    T = _topk_mod()
    pos = seed_positions(leaf.detach().cpu(), seed_lut(windows, kind, R, Q, positions))
    if bool((pos < -1).any()) or bool((pos == int(T.FOREIGN)).any()):
        raise DraftError(f"{kind} step: the seed selects a KV location outside its request's rows below the row's limit")
    if not bool(T.rows_set_like(pos).all()):
        raise DraftError(f"{kind} step: the seed repeats a sequence position (not a set)")
    return {"kind": "own", "form": T.FORM, "rule": T.RULE, "positions": pos,
            "shape": [int(leaf.shape[0]), int(leaf.shape[1])], "dtype": str(leaf.dtype).replace("torch.", ""),
            "n_valid": [int(v) for v in (pos >= 0).sum(-1).tolist()], "phase": kind}


def loaded_formats(owner):
    """``facts/loaded_formats.rank0.json`` of the entry owner (generate_meta's router_spec / gate_tensors and
    plan_controls read it, the target capture's ``layer_weights/rank0.json`` index): every tensor the loaded owner
    holds (``layer_capture.layer_tensors``: params, buffers, tensor attributes, framework-held tensors) in the
    ``layer_capture`` index format ``{kind: {name: [shape, dtype, stride]}, layer_class}``, names relative to the entry
    owner."""
    lc = cs().lcs.lc
    got = lc.layer_tensors(owner)
    out = {k: {n: [list(t.shape), str(t.dtype).replace("torch.", ""), list(t.stride())]
               for n, t in (got.get(k) or {}).items()} for k in lc.KINDS}
    out["layer_class"] = f"{type(owner).__module__}:{type(owner).__qualname__}"
    return out


# ---------------------------------------------------------------------------------------------------------------
# capture: the reference steps
# ---------------------------------------------------------------------------------------------------------------

class RefTap:
    """Installed over the ``DraftRecorder`` (after its ``install``) on the live entry owner ``nextn``: per recorded draft
    step one reference step (module doc). ``remove`` before the recorder's."""

    def __init__(self, nextn, recorder, *, Q):
        self.nextn, self.rec, self.Q = nextn, recorder, int(Q)
        self.steps = []
        self._inst = None
        self._e = None

    def install(self):
        nx = self.nextn
        f0, e0 = nx.forward, nx.embed_input_ids
        had = ("forward" in vars(nx), "embed_input_ids" in vars(nx))
        tap = self
        F = dc().fw()

        def _embed(input_ids, forward_batch, *a, **k):
            out = e0(input_ids, forward_batch, *a, **k)
            tap._e = out
            return out

        def _fwd(input_ids, positions, forward_batch, *a, **k):
            if dc()._capturing():
                return f0(input_ids, positions, forward_batch, *a, **k)
            kind = F.draft_step_kind(forward_batch)
            if not kind:
                return f0(input_ids, positions, forward_batch, *a, **k)
            pre = tap._pre(kind, positions, forward_batch)
            n0 = len(tap.rec.rows)
            tap._e = tap._moe = None
            with TailTap().active() as tt:
                out = f0(input_ids, positions, forward_batch, *a, **k)
            if len(tap.rec.rows) == n0 + 1:
                e = k.get("input_embeds")
                e = e if e is not None else tap._e
                tap.steps.append(tap._step(kind, pre, e, forward_batch, tt))
            return out

        def _moe_in(_mod, args, kwargs):
            x = args[0] if args else kwargs.get("hidden_states")
            if _is_t(x) and not dc()._capturing():
                tap._moe = x.detach().to("cpu").clone()
            return None

        moe = dict(nx.named_modules()).get(MOE_BOUNDARY)
        self._moe_hook = moe.register_forward_pre_hook(_moe_in, with_kwargs=True) if moe is not None else None
        nx.forward, nx.embed_input_ids = _fwd, _embed
        self._inst = (had, f0, e0)
        return self

    def remove(self):
        if self._inst is None:
            return
        (hf, he), f0, e0 = self._inst
        if getattr(self, "_moe_hook", None) is not None:
            self._moe_hook.remove()
        nx = self.nextn
        if hf:
            nx.forward = f0
        else:
            del nx.forward
        if he:
            nx.embed_input_ids = e0
        else:
            del nx.embed_input_ids
        self._inst = None

    def _pre(self, kind, positions, fb):
        pos = positions.detach().clone()
        T = int(pos.shape[0])
        R = T // self.Q if kind == EXTEND else T
        si = fb.spec_info
        h = si.hidden_states[:T].detach().clone()
        seed = None
        if kind == DECODE and bool(getattr(fb, "reuse_dsa_topk_indices", False)):
            s = si.dsa_topk_indices
            seed = s[:R].detach().clone() if _is_t(s) else None
        return {"pos": pos, "T": T, "R": R, "h": h, "seed": seed}

    def _step(self, kind, pre, e, fb, tt):
        T, R = pre["T"], pre["R"]
        if e is None or tuple(e.shape) != tuple(pre["h"].shape):
            raise DraftError(f"{kind} step: the entry owner's embedding {None if e is None else tuple(e.shape)} != "
                             f"h {tuple(pre['h'].shape)}")
        if tt.branch is None or tt.residual is None:
            raise DraftError(f"{kind} step: the forward handed no (hidden, residual) pair to complete_output")
        si = fb.spec_info
        leaf = si.dsa_seed_topk_capture[:T] if kind == EXTEND else si.dsa_topk_indices[:R]
        if not _is_t(leaf):
            raise DraftError(f"{kind} step: no seed leaf after the forward")
        extra = kv_record(self.nextn, fb, pre["pos"], kind, R, self.Q)
        cy = self.rec._cycle or {}
        q = self.Q if kind == EXTEND else 1
        extra["draft"] = {"phase": kind, "R": R, "Q": q, "T": T, "j": int(cy.get("j", 0)),
                          "prefix": list(cy.get("prefix") or []), "accept": list(cy.get("accept") or [])}
        if kind == EXTEND:          # the R x Q rows' record (row r*Q + j at position P_r + j: limit P_r + j + 1)
            extra["draft"].update(q_per_req=q, prefix_lens=[int(x) for x in _ints(pre["pos"])[::q]])
        cpu = (lambda t: None if t is None else t.detach().to("cpu").clone())
        extra["topk_out"] = seed_record(cpu(leaf), extra["kv_window"], kind, R, self.Q, pre["pos"])
        if self._moe is None:
            raise DraftError(f"{kind} step: the router input ({MOE_BOUNDARY}) was not seen")
        bnd = {MOE_BOUNDARY: [{"args": [self._moe], "kwargs": {}}]}
        return {"args": [cpu(e[:T]), cpu(pre["h"]), cpu(pre["pos"]), cpu(pre["seed"])], "kwargs": {},
                "out": [cpu(tt.branch), cpu(tt.residual), cpu(leaf)], "extra": extra, "boundaries": bnd}


def reference(steps, plan, owner, meta):
    """The reference dict ``synth_ref.save`` stores (``ref["mk_cases"]`` indexes the plan)."""
    lay = list(H().ARGS_LAYOUT)
    target = ((meta or {}).get("candidate_bind") or {}).get("target") or \
        f"{type(owner).__module__}:{type(owner).__qualname__}"
    return {"layer": target, "layer_index": (meta or {}).get("representative_index"), "boundaries": [MOE_BOUNDARY],
            "skipped": {}, "framework": {"name": "sglang", "layer_flags": {}}, "call_names": lay,
            "steps": list(steps), "mk_cases": H().ref_index(plan),
            "draft_replay": {"script": SCRIPT, "version": VERSION}, "topk_out": "own"}


def save_reference(task, rank, ref, meta):
    """``<task>/mk_ut/synth_ref.py`` ``save`` (the cached live reference of this rank)."""
    spec = importlib.util.spec_from_file_location("_dhr_synth_ref", os.path.join(task, "mk_ut", "synth_ref.py"))
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    return sr.save(task, rank, ref, meta)


# ---------------------------------------------------------------------------------------------------------------
# replay: the live structure of each reference step (snapshot) and the replayed call
# ---------------------------------------------------------------------------------------------------------------

def _clone_tensors(obj, torch):
    """A shallow copy of ``obj`` whose direct tensor attributes are clones (nested objects shared)."""
    new = copy.copy(obj)
    for k, v in list(vars(obj).items()):
        if torch.is_tensor(v):
            setattr(new, k, v.clone())
    return new


class StepMarker:
    """The recorder interface ``run_plan`` drives (``recording(phases, limit)``, ``rows``) for the replay's re-run: a
    call inside the block whose phase is listed (and within ``limit``) is a reference step."""

    def __init__(self):
        self.rows = []
        self._rec, self._phases, self._left = False, None, None

    @contextlib.contextmanager
    def recording(self, phases=None, limit=None):
        old = (self._rec, self._phases, self._left)
        self._rec, self._phases = True, None if phases is None else frozenset(phases)
        self._left = None if limit is None else int(limit)
        try:
            yield self
        finally:
            self._rec, self._phases, self._left = old

    def take(self, kind, positions, R):
        if not self._rec or (self._phases is not None and kind not in self._phases):
            return False
        if self._left is not None:
            if self._left <= 0:
                return False
            self._left -= 1
        self.rows.append({"phase": kind, "positions": _ints(positions), "num_reqs": int(R)})
        return True


class Snap:
    """One reference step's live structure (module doc)."""

    def __init__(self, kind, R, Q, fb, ctx, md, r2t_rows):
        self.kind, self.R, self.Q = kind, int(R), int(Q)
        self.fb, self.ctx, self.md, self.r2t_rows = fb, ctx, md, r2t_rows


class SnapTap:
    """Replay re-run: the entry owner's instance ``forward`` is the NATIVE forward (``native``) and every reference step
    (``StepMarker.take``) is snapshotted before it runs."""

    def __init__(self, owner, native_forward, marker, Q, shared_experts=None):
        self.owner, self.native, self.marker, self.Q = owner, native_forward, marker, int(Q)
        self.shared_experts = shared_experts
        self.snaps = []
        self._inst = None

    def install(self):
        import torch
        from sglang.srt.model_executor import forward_context as Fc
        tap, F, nx = self, dc().fw(), self.owner
        had = "forward" in vars(nx)

        def _fwd(input_ids, positions, forward_batch, *a, **k):
            kind = None if dc()._capturing() else F.draft_step_kind(forward_batch)
            snap = None
            if kind:
                T = int(positions.shape[0])
                R = T // tap.Q if kind == EXTEND else T
                if tap.marker.take(kind, positions, R):
                    snap = tap._snap(kind, R, positions, forward_batch, torch, Fc)
                    tap.snaps.append(snap)
            if snap is None:
                return tap.native(input_ids, positions, forward_batch, *a, **k)
            with TailTap().active() as tt:
                out = tap.native(input_ids, positions, forward_batch, *a, **k)
            si = forward_batch.spec_info
            leaf = si.dsa_seed_topk_capture[:T] if kind == EXTEND else si.dsa_topk_indices[:R]
            snap.native_out = [None if x is None else x.detach().to("cpu").clone() for x in (tt.branch, tt.residual, leaf)]
            if os.environ.get("MK_DRAFT_REPLAY_SELFTEST") == "1":
                snap.selftest = tap._selftest(snap, kind, T, R, snap.native_out, live_fb=forward_batch)
            return out

        nx.forward = _fwd
        self._inst = had
        return self

    def remove(self):
        if self._inst is None:
            return
        if self._inst:
            raise RuntimeError("SnapTap: the entry owner had an instance forward of its own before the re-run")
        del self.owner.forward
        self._inst = None

    def _selftest(self, snap, kind, T, R, native, live_fb=None):
        """Debug: the replay call with the re-run's own live inputs and KV vs the native output, in variants: the
        snapshot (cloned batch + owned metadata), the live batch + live metadata, cloned batch + live metadata, live
        batch + owned metadata."""
        import torch
        from sglang.srt.model_executor.forward_context import get_forward_context
        out = {}
        live_md = snap.ctx.attn_backend.forward_metadata
        def plan(md):
            p = getattr(md, "topk_v2_plan", None)
            if p is not None:
                from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2
                plan_topk_v2(md.dsa_seqlens_expanded, out=p)
            return md

        def rebuilt(fb_):
            be = snap.ctx.attn_backend
            be.init_forward_metadata(fb_)
            return be.forward_metadata
        outs = []
        for name in ("a", "b", "c"):
            try:
                fb = _clone_tensors(snap.fb, torch)
                fb.spec_info = _clone_tensors(snap.fb.spec_info, torch)
                got = replay_call(self.owner, fb, snap.ctx, snap.md, kind, T, R, snap.pre["e"], snap.pre["h"],
                                  fb.positions, snap.pre["seed"], self.shared_experts)
                got = [x.detach().cpu().clone() for x in got]
                outs.append(got)
                out[name] = [bool(torch.equal(a, b)) for a, b in zip(got, native)]
            except Exception as exc:  # noqa: BLE001
                out[name] = f"{type(exc).__name__}: {exc}"
        if len(outs) >= 2:
            out["a_vs_b"] = [bool(torch.equal(x, y)) for x, y in zip(outs[0], outs[1])]
            out["b_vs_c"] = [bool(torch.equal(x, y)) for x, y in zip(outs[1], outs[2])] if len(outs) > 2 else None
            na, ma = native[2].sort(-1).values, outs[0][2].sort(-1).values
            out["leaf_sets_equal_native"] = bool(torch.equal(na, ma))
            out["leaf_rows_order_diff"] = int((native[2] != outs[0][2]).any(-1).sum())
            out["branch_maxabs"] = float((native[0].float() - outs[0][0].float()).abs().max())
            out["branch_absmax"] = float(native[0].float().abs().max())
        snap.ctx.attn_backend.forward_metadata = live_md
        return out

    def _snap(self, kind, R, positions, fb, torch, Fc):
        f = _clone_tensors(fb, torch)
        f.positions = positions.clone()
        f.spec_info = _clone_tensors(fb.spec_info, torch)
        ctx = Fc.get_forward_context()
        md = cs()._own(ctx.attn_backend.forward_metadata, torch)
        r2t = Fc.get_req_to_token_pool().req_to_token
        rows = {int(x): r2t[int(x)].clone() for x in _ints(fb.req_pool_indices[:R])}
        sn = Snap(kind, R, self.Q if kind == EXTEND else 1, f, ctx, md, rows)
        if os.environ.get("MK_DRAFT_REPLAY_SELFTEST") == "1":
            T = int(positions.shape[0])
            si = fb.spec_info
            sd = si.dsa_topk_indices if kind == DECODE and bool(getattr(fb, "reuse_dsa_topk_indices", False)) else None
            e = self.owner.embed_input_ids(fb.input_ids, fb)
            sn.pre = {"e": e.detach().clone(), "h": si.hidden_states[:T].detach().clone(),
                      "seed": None if sd is None else sd[:R].detach().clone()}
            pool = Fc.get_token_to_kv_pool()
            name_, attn = cs().lcs.find_attention(self.owner, pool)
            kb = pool.get_key_buffer(int(attn.layer_id)).view(torch.uint8)
            ik = cs().lcs.index_k_buffer(self.owner, pool)
            pos = _ints(positions)
            ids_all = []
            for r, rows_ in enumerate(_request_rows(kind, R, self.Q)):
                L = int(fb.seq_lens[r])
                ext = max(L, max(pos[i] for i in rows_) + 1)
                ids_all.append(r2t[int(fb.req_pool_indices[r]), :ext].to(torch.int64))
            ids = torch.cat(ids_all)
            sn.pre_kv = [("main", kb, ids, kb.index_select(0, ids).clone())]
            if ik is not None and not isinstance(ik, str):
                pids = torch.unique(ids // int(ik[1]))
                sn.pre_kv.append(("index", ik[0], pids, ik[0].index_select(0, pids).clone()))
        return sn


class DraftKV:
    """The replay's KV of one reference step: the snapshot (forward batch, context, metadata, req_to_token rows) and
    the recorded window (per request: slots, pages, index pages). ``group``: a sequence run id (reseeded only when a
    step outside the run ran last) or None (reseeded whenever another step ran last)."""

    def __init__(self, idx, snap, step, group=None, poison=False):
        self.idx, self.snap, self.step, self.group, self.poison = idx, snap, step, group, bool(poison)
        self.kind, self.R, self.Q = snap.kind, snap.R, snap.Q
        self.fb = _clone_tensors(snap.fb, sys.modules["torch"])
        self.fb.spec_info = _clone_tensors(snap.fb.spec_info, sys.modules["torch"])
        self.T = int(self.fb.positions.shape[0])
        self.backend = snap.ctx.attn_backend
        self.lut = seed_lut(step["extra"]["kv_window"], self.kind, self.R, snap.Q if self.kind == EXTEND else self.Q,
                            step["extra"]["positions"], device=self.fb.positions.device)


class DraftEnv:
    """The replay env of one rank (module doc): ``owner`` (the entry owner built from the class bound at the target:
    native or candidate), ``layer`` (its decoder: the router tap), the draft pool, the reference steps and their
    snapshots."""

    @classmethod
    def build(cls, task, meta, rank, world, ref):
        import torch
        self = cls()
        self.task, self.meta, self.rank, self.world, self.ref = task, meta, rank, world, ref
        h = type("_h", (), {"task": task})
        Hm = H()
        worker = Hm.draft_worker(h, meta, rank, world)
        nextn, _, _ = dc().check_draft_worker(worker, meta)
        self.owner, self.worker = nextn, worker
        self._canon = canonical_indexer(nextn)
        self.device = next(nextn.parameters()).device
        self.layer = nextn.decoder
        native = cs().native_class(cs().target_of(meta), type(nextn))
        marker = StepMarker()
        tap = SnapTap(nextn, native.forward.__get__(nextn), marker, worker.speculative_num_draft_tokens,
                      shared_experts=getattr(worker.draft_runner.model, "shared_experts_config", None)).install()
        try:
            Hm.run_plan(Hm._STATE["sched"], Hm._STATE["plan"], marker, Hm._STATE["man"],
                        model_dir=Hm._STATE.get("model_dir"))
        finally:
            tap.remove()
        steps = ref["steps"]
        if len(tap.snaps) != len(steps):
            raise RuntimeError(f"replay: {len(tap.snaps)} reference steps re-run != {len(steps)} recorded")
        bad = [f"step {i}: {p}" for i, (s, st) in enumerate(zip(tap.snaps, steps)) for p in structure_problems(s, st)]
        if bad:
            raise RuntimeError("replay: the re-run's structure differs from the record: " + "; ".join(bad[:6]))
        self.snaps = tap.snaps
        self.rerun_equal = [rerun_equal(s, st) for s, st in zip(tap.snaps, steps)]
        self.selftest = [getattr(s, "selftest", None) for s in tap.snaps]
        runner = worker.draft_runner
        pool = runner.token_to_kv_pool
        self.pool = pool
        name, attn = cs().lcs.find_attention(nextn, pool)
        self.attn, self.attn_name = attn, name
        lid = int(attn.layer_id)
        self.k_buffer, self.v_buffer = pool.get_key_buffer(lid), pool.get_value_buffer(lid)
        self.k_bytes, self.v_bytes = self.k_buffer.view(torch.uint8), self.v_buffer.view(torch.uint8)
        self.qk_bytes = int(self.k_bytes.shape[-1])
        self.v_aliases_k = cs().lcs._same_storage(self.k_buffer, self.v_buffer)
        ik = cs().lcs.index_k_buffer(nextn, pool)
        if isinstance(ik, str):
            raise RuntimeError(ik)
        self.index_k = ik
        self.r2t = runner.req_to_token_pool.req_to_token
        self.shared_experts = getattr(runner.model, "shared_experts_config", None)
        self.tp_group = _sibling("fw_sglang").tp_group()
        self._current = self._calling = None
        return self

    # -- the world of one step ------------------------------------------------------------------------------------
    def reseed(self, kv):
        import torch
        for w in kv.step["extra"]["kv_window"]:
            ids = w["block_ids"].to(self.device)
            p = w["pages"].to(self.device).reshape(w["pages"].shape[0], w["pages"].shape[1], -1).to(torch.uint8)
            self.k_bytes.index_copy_(0, ids, p[..., :self.qk_bytes].reshape((-1,) + tuple(self.k_bytes.shape[1:])))
            self.v_bytes.index_copy_(0, ids, p[..., self.qk_bytes:].reshape((-1,) + tuple(self.v_bytes.shape[1:])))
            if self.index_k is not None and w.get("index_k_pages") is not None:
                buf = self.index_k[0]
                buf.index_copy_(0, w["index_k_page_ids"].to(buf.device), w["index_k_pages"].to(buf.device))

    def poison(self, kv):
        """The rows the call of ``kv`` writes (``kv_rows``) set to zero bytes (MLA latent rows; whole index-K pages
        holding them): the KV-write check's "before" must not already hold the native values the record carries."""
        for buf, _, rows in kv_rows(self, kv).values():
            buf.index_fill_(0, rows.to(buf.device), 0)

    def prepare(self, kv):
        """Before an eager call of ``kv``: its req_to_token rows; its recorded KV window when another step ran last
        (inside a sequence run: only at the run's first step)."""
        cur = self._current
        if cur is kv:
            return
        if not (kv.group is not None and cur is not None and cur.group == kv.group):
            self.reseed(kv)
            if kv.poison:
                self.poison(kv)
        for row, t in kv.snap.r2t_rows.items():
            self.r2t[row].copy_(t)
        self._current = kv

    def stream_in(self, e, h):
        """float32 decoder input of (e, h) through the entry owner's NATIVE entry modules (the native decoder's input
        bit for bit; the stream decoder_residual measures the residual increment against)."""
        import torch
        nx = self.owner
        with torch.no_grad():
            x = nx.eh_proj(torch.cat((nx.enorm(e), nx.hnorm(h)), dim=-1))
        x = x[0] if isinstance(x, tuple) else x
        return x.float()

    def forward(self, kv, e, h, positions, seed=None, forward_batch=None, **_kw):
        """One replayed draft step: (branch, residual, seed leaf). Eager calls get copies of the inputs and return
        fresh tensors; under capture the static buffers are used as they are."""
        import torch
        from sglang.srt.model_executor.forward_context import forward_context
        from sglang.srt.runtime_context import get_model
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            self.prepare(kv)
            e, h = e.clone(), h.clone()
        fb = forward_batch if forward_batch is not None else kv.fb
        self._calling = kv
        try:
            b, r, leaf = replay_call(self.owner, fb, kv.snap.ctx, kv.snap.md, kv.kind, kv.T, kv.R, e, h, positions, seed,
                                     self.shared_experts)
        finally:
            self._calling = None
        outs = (b, r, leaf)
        return tuple(t.clone() for t in outs) if not capturing else outs

    def all_reduce(self, x):
        return self.tp_group.all_reduce(x)

    def capture_context(self):
        return _sibling("fw_sglang").graph_capture_context()

    def teardown(self):
        return cs().LayerEnv.teardown(self)


def rerun_equal(snap, step):
    """Whether the re-run's own native output of the step equals the record bit for bit (per output; None when not
    kept). Information only: the replay's verdict is its own calls on the recorded data."""
    import torch
    got = getattr(snap, "native_out", None)
    if got is None:
        return None
    return [bool(a is not None and a.shape == b.shape and torch.equal(a, b)) for a, b in zip(got, step["out"])]


def replay_call(owner, fb, ctx, md, kind, T, R, e, h, positions, seed, shared_experts):
    """The replayed draft step on a snapshot's forward batch ``fb`` / context ``ctx`` / metadata ``md``:
    ``(branch, residual, seed leaf)`` (module doc). Host work only besides the forward (graph capturable)."""
    import torch
    from sglang.srt.model_executor.forward_context import forward_context
    from sglang.srt.runtime_context import get_model
    si = fb.spec_info
    ctx.attn_backend.forward_metadata = md
    fb.positions = positions
    si.hidden_states = h
    if kind == DECODE:
        si.dsa_topk_indices = seed
        fb.reuse_dsa_topk_indices = True
    else:
        si.dsa_seed_topk_capture[:T].fill_(SEED_SENTINEL)
    with torch.no_grad(), get_model().override(shared_experts=shared_experts), \
            forward_context(ctx, forward_batch=fb), TailTap().active() as tt:
        ret = type(owner).forward(owner, fb.input_ids, positions, fb, input_embeds=e)
    if tt.branch is None or tt.residual is None:
        raise RuntimeError("replayed draft step: the forward handed no (hidden, residual) pair to complete_output")
    if tt.ret is None or ret is not tt.ret:
        # DRAFTER_DESIGN 11.1: the tail (complete_output + shared_head.norm) is native; the entry owner returns its
        # output itself -- anything else would be an output the UT never compared (refused, as a wrong output)
        raise RuntimeError("replayed draft step: the entry owner did not return the native tail's output "
                           "(residual_batch.final_norm) unchanged")
    leaf = si.dsa_seed_topk_capture[:T] if kind == EXTEND else si.dsa_topk_indices[:R]
    return tt.branch, tt.residual, leaf


def structure_problems(snap, step):
    """Why the re-run's live step is not the recorded one ([] = it is): phase, positions, seq_lens, request rows,
    and every request's KV slots of positions 0 .. extent - 1."""
    ex = step.get("extra") or {}
    d = ex.get("draft") or {}
    out = []
    if snap.kind != d.get("phase"):
        out.append(f"phase {snap.kind} != {d.get('phase')}")
    if _ints(snap.fb.positions) != _ints(ex["positions"]):
        out.append("positions differ")
    if _ints(snap.fb.seq_lens[:snap.R]) != _ints(ex["seq_lens"]):
        out.append(f"seq_lens {_ints(snap.fb.seq_lens[:snap.R])[:4]} != {_ints(ex['seq_lens'])[:4]}")
    rpi = _ints(snap.fb.req_pool_indices[:snap.R])
    for r, w in enumerate(ex.get("kv_window") or []):
        ext = int(w["extent"])
        got = _ints(snap.r2t_rows[rpi[r]][:ext])
        if got != _ints(w["block_ids"]):
            out.append(f"request {r}: KV slots differ from the record (layout)")
    return out


# ---------------------------------------------------------------------------------------------------------------
# the rank protocol
# ---------------------------------------------------------------------------------------------------------------

def cases_class():
    """``DraftCases`` over this task's ``cases_vllm.DecoderCases`` (built on first use: the base is a sibling module)."""
    cv = cs().cv

    class DraftCases(cv.DecoderCases):
        """Every hook of a drafter task on the replay (module doc). Sigs are the manifest's cases
        (``ref["mk_cases"]``); a step's args are its recorded (e, h, positions, seed), its kwargs the replay's forward
        batch, its kv the step's ``DraftKV``."""

        def setup(self, h, meta, rank, world):
            ref = self._load_ref(meta, rank)
            self.env = DraftEnv.build(self.task, meta, rank, world, ref)
            cmp = meta.get("compare") or {}
            self.compare = cmp if cmp.get("form") == "decoder_residual" else None
            self.tap = None
            if self.compare and self.compare.get("router"):
                try:
                    self.tap = cv.RouterTap(self.env.layer, self.compare["router"])
                except AttributeError:
                    self.tap = None
            self.topk_ops = cs().install_sgl_topk_hooks()
            self._kv = {}

        def _load_ref(self, meta, rank):
            spec = importlib.util.spec_from_file_location("_dhr_sr", os.path.join(self.task, "mk_ut", "synth_ref.py"))
            sr = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sr)
            ref = sr.cached(self.task, meta, rank)
            if ref is None:
                raise RuntimeError(sr.missing_message(self.task))
            if (ref.get("draft_replay") or {}).get("script") != SCRIPT:
                raise RuntimeError("the cached reference was not recorded by the drafter reference tap "
                                   f"({SCRIPT}): re-run the capture")
            return ref

        # -- steps / kv -------------------------------------------------------------------------------------------
        def sigs(self):
            out = []
            for e in self.env.ref["mk_cases"]:
                idxs = list(range(int(e["first_step"]), int(e["first_step"]) + int(e["steps"])))
                out.append((e["sig"], int(e["T"]), min(int(c) for c in e["ctx_list"]), idxs))
            return out

        def kv(self, step, cache=None, pages=True):
            return self.kv_at(next(i for i, s in enumerate(self.steps) if s is step))

        def kv_at(self, i, group=None, poison=False):
            key = (i, group, bool(poison))
            if key not in self._kv:
                self._kv[key] = DraftKV(i, self.env.snaps[i], self.steps[i], group=group, poison=poison)
            return self._kv[key]

        def args(self, step, kv=None):
            kv = kv if kv is not None else self.kv(step)
            a = list(self._dev(list(step["args"])))
            a[2] = kv.fb.positions.copy_(a[2]) if a[2] is not None else kv.fb.positions
            return (tuple(a), {"forward_batch": kv.fb}, kv)

        def random_args(self, step, rng, kv=None):
            import torch
            kv = kv if kv is not None else self.kv(step)
            a, _, _ = cv.DecoderCases.random_args(self, dict(step, kwargs={}), rng, kv=kv)
            a = list(a)
            a[2] = kv.fb.positions.copy_(a[2].to(kv.fb.positions.device))
            return (tuple(a), {"forward_batch": kv.fb}, kv)

        def ref_out(self, step):
            """(branch, residual, the seed as canonical sequence positions: extra.topk_out.positions)."""
            out = list(step["out"])
            return self._dev(out[:2] + [step["extra"]["topk_out"]["positions"]])

        def call(self, args):
            a, kw, kv = args
            return self.env.forward(kv, *a, **kw)

        # -- compare_call: (branch, residual, stream_in, router gaps, alt branch, seed leaf) ------------------------
        def _compare_call(self, args):
            import torch
            if not self.compare:
                return self.call(args)
            a, kw, kv = args
            s = self.env.stream_in(a[0], a[1])
            if self.tap is not None:
                self.tap.reset()
                self.tap.active = True
            try:
                out = tuple(t.clone() for t in cv.leaves(self.call(args), torch))
            finally:
                if self.tap is not None:
                    self.tap.active = False
            gaps = self._gaps(s)
            return out[:2] + (s, gaps, self._alt_branch(args, out[0], gaps), seed_positions(out[2], kv.lut))

        # -- hooks ------------------------------------------------------------------------------------------------
        def sequence_cases(self, h, meta):
            """Per case one run of consecutive reference steps, in order: draft_extend -- the case's first
            ``seq_steps`` extends, seeded once at the first (each extend reads the rows the previous one wrote);
            draft_decode -- every reference step of the case, seeded at the first chain step of each cycle (the
            cycle's extend, not a reference step here, wrote the rows the chain reads)."""
            out = []
            for g, e in enumerate(self.env.ref["mk_cases"]):
                first, n = int(e["first_step"]), int(e["steps"])
                if e["phase"] == EXTEND:
                    idx = list(range(first, first + min(n, self.seq_steps)))
                    groups = [g] * len(idx)
                else:
                    # every reference step of the case, one group per draft cycle (a cycle's chain steps follow each
                    # other; the next cycle starts after its extend wrote the rows: reseeded from the record there),
                    # so a step that reuses the previous cycle's seed (stale_seed) sees a different seed
                    idx, groups, c = [], [], 0
                    for i in range(first, first + n):
                        j = int(self.steps[i]["extra"]["draft"]["j"])
                        if idx and j != int(self.steps[idx[-1]]["extra"]["draft"]["j"]) + 1:
                            if j != 1:
                                raise RuntimeError(f"case {e['sig']}: step {i} is chain step {j} after step "
                                                   f"{self.steps[idx[-1]]['extra']['draft']['j']}")
                            c += 1
                        idx.append(i)
                        groups.append((g, c))
                if len(idx) < self.min_seq_steps:
                    raise RuntimeError(f"case {e['sig']}: {len(idx)} consecutive reference steps < {self.min_seq_steps}")
                for i, gi in zip(idx, groups):
                    kv = self.kv_at(i, group=gi)
                    out.append({"sig": e["sig"], "phase": e["phase"], "args": self.args(self.steps[i], kv),
                                "ref": self.ref_out(self.steps[i])})
            return out

        def kv_write_cases(self, h, meta):
            """The first reference step of every case on its recorded window with the rows it writes zeroed first
            (``DraftEnv.poison``); after the call those rows are compared with the native leg's in codes of each pool's
            format (``kv_values``: the step's own MLA rows, the index-K pages holding them)."""
            out = []
            for e in self.env.ref["mk_cases"]:
                i = int(e["first_step"])
                kv = self.kv_at(i, group=("kv_write", i), poison=True)
                args = self.args(self.steps[i], kv)
                self.env._current = None
                self.env.prepare(kv)
                out.append({"sig": e["sig"], "phase": e["phase"], "args": args, "seed": self.kv_values(kv)})
            return out

        def _written_rows(self, kv):
            import torch
            pos = _ints(kv.fb.positions)
            rows = []
            for r, rr in enumerate(_request_rows(kv.kind, kv.R, kv.Q)):
                ids = kv.step["extra"]["kv_window"][r]["block_ids"]
                rows += [int(ids[pos[i]]) for i in rr]
            return torch.tensor(rows, dtype=torch.int64, device=self.env.device)

        def kv_caches(self):
            return list(self.kv_format())

        def kv_format(self):
            import torch
            dt = self.env.k_buffer.dtype
            main = ("fp8_e4m3fnuz" if dt == torch.float8_e4m3fnuz else "fp8_e4m3fn" if dt == torch.float8_e4m3fn
                    else "bf16")
            out = {self.env.attn_name: main}
            lay = self._index_layout()
            if lay is not None:
                out[f"{self.env.attn_name}.index_k"] = lay["fmt"]
            return out

        def _index_layout(self):
            if self.env.index_k is None:
                return None
            r1 = _sibling("fw_sglang_r1")
            lay = getattr(self.env, "_mk_index_layout", None)
            if lay is None:
                lay = r1.index_k_layout_of(self.env.index_k, self.env.pool)
                self.env._mk_index_layout = lay
            if lay.get("kind") is None:
                raise RuntimeError(f"drafter index-K writes cannot be compared: {lay.get('why')} (fail closed)")
            return lay

        def kv_values(self, kv):
            import torch
            fmts = self.kv_format()
            main = fmts[self.env.attn_name]
            dt = {"bf16": torch.bfloat16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz,
                  "fp8_e4m3fn": torch.float8_e4m3fn}[main]
            rows = self._written_rows(kv)
            k = self.env.k_bytes.index_select(0, rows).view(dt).float()
            v = self.env.v_bytes.index_select(0, rows).view(dt).float()
            out = {self.env.attn_name: torch.cat([k.reshape(k.shape[0], k.shape[1], -1),
                                                  v.reshape(v.shape[0], v.shape[1], -1)], -1).clone()}
            if len(fmts) > 1:
                lay = self._index_layout()
                buf, ips, _ = self.env.index_k
                pids = torch.unique(rows // int(ips))
                sel = buf.index_select(0, pids.to(buf.device))
                r1 = _sibling("fw_sglang_r1")
                out[f"{self.env.attn_name}.index_k"] = r1.dsa_rowmajor(
                    sel, int(ips), lay["kind"] == "dsa_fp8_preshuffle16").float().clone()
            return out

        def kv_written(self, args, cache=None):
            v = self.kv_values(args[2])
            return v[cache] if cache is not None else v

        def timing_cases(self, h, meta):
            out = []
            for sig, T, _, idxs in self.sigs():
                e = next(x for x in self.env.ref["mk_cases"] if x["sig"] == sig)
                kv = self.kv_at(idxs[0], group=("timing", idxs[0]))
                out.append({"sig": sig, "regime": e["phase"], "m": T, "args": self.args(self.steps[idxs[0]], kv)})
            return out

        def random_shapes(self, h, meta):
            return [{"sig": sig, "make_inputs": (lambda rng, i=idxs[0]: self.random_args(self.steps[i], rng))}
                    for sig, _, _, idxs in self.sigs()]

        def independence_pair(self, h, meta):
            import torch
            i = self.sigs()[0][3][0]
            g = [torch.Generator(device=self.env.device).manual_seed(s) for s in (11, 12)]
            return self.random_args(self.steps[i], g[0]), self.random_args(self.steps[i], g[1])

        def replay_draws_spec(self, h, meta):
            sig, idxs = self._replay_sig()
            i = idxs[0]
            return {"sig": sig, "seeds": [200 + j for j in range(self.replay_draws)],
                    "make_inputs": lambda rng: self._replay_args(self.steps[i], rng, self.kv(self.steps[i])),
                    "with_alt": True}

        def replay(self, h, meta):
            """Graph capture of the largest case's first step, fresh e / h draws replayed through the same static
            buffers (positions, seed, KV and metadata those of the step)."""
            import torch
            sig, idxs = self._replay_sig()
            i = idxs[0]
            s = self.steps[i]
            kv = self.kv_at(i, group=("replay", i))
            s_args, s_kw, _ = self.args(s, kv)
            s_args = tuple(t.clone() if torch.is_tensor(t) else t for t in s_args)
            static_in = [s_args[0], s_args[1]] + ([s_args[3]] if s_args[3] is not None else [])
            static_out = [torch.zeros_like(t) for t in self._dev(list(s["out"]))]
            stream = self.env.stream_in(s_args[0], s_args[1]).clone() if self.compare else None
            cur = {}
            self.env._current = None
            self.env.prepare(kv)

            def fill(case):
                cur["case"] = case
                for dst, src in zip(static_in, case["_vals"]):
                    dst.copy_(src)
                if self.tap is not None:
                    self.tap.reset()

            def run():
                if stream is not None:
                    stream.copy_(self.env.stream_in(s_args[0], s_args[1]))
                if self.tap is not None:
                    self.tap.active = True
                try:
                    outs = cv.leaves(self.env.forward(kv, *s_args, **s_kw), torch)
                finally:
                    if self.tap is not None:
                        self.tap.active = False
                if len(outs) != len(static_out):
                    raise RuntimeError(f"draft step returned {len(outs)} tensors, the record {len(static_out)}")
                for dst, src in zip(static_out, outs):
                    dst.copy_(src)

            def case_args():
                a = list(s_args)
                for j, v in enumerate(cur["case"]["_vals"]):
                    a[(0, 1, 3)[j]] = v.clone()
                return tuple(a), s_kw, kv

            def read_out():
                out = tuple(t.clone() for t in static_out)
                lut = rolled_lut(kv.lut, (cur.get("case") or {}).get("_roll", 0))
                out = out[:2] + (seed_positions(out[2], lut),)
                if stream is None:
                    return out
                gaps = self._gaps(stream)
                alt = self._alt_branch(case_args(), out[0], gaps) if "case" in cur else \
                    torch.full_like(out[0], float("nan"))
                return out[:2] + (stream.clone(), gaps, alt) + out[2:]

            cases = []
            for j in range(self.replay_draws):
                g = torch.Generator(device=self.env.device).manual_seed(self._replay_seed(j))
                a, _, _ = self._replay_args(s, g, kv)
                cases.append({"sig": sig, "_vals": [a[0], a[1]] + ([a[3]] if a[3] is not None else []), "ref": None,
                              "_roll": self._replay_roll(kv, torch.Generator(device=self.env.device).manual_seed(
                                  self._replay_seed(j)))})
            return {"fill": fill, "run": run, "read_out": read_out, "cases": cases, "capture_idx": 0}

        def _replay_sig(self):
            """The graph-replay case: the largest draft_decode case (R, then context; the chain's graph is where a
            stale seed or a baked index set would show), else the largest case."""
            sigs = self.sigs()
            ph = {e["sig"]: e["phase"] for e in self.env.ref["mk_cases"]}
            dec = [x for x in sigs if ph.get(x[0]) == DECODE]
            sig, _, _, idxs = max(dec or sigs, key=lambda x: (x[1], x[2]))
            return sig, idxs

        def _replay_args(self, step, rng, kv):
            """A graph-replay draw: fresh e / h (``random_args``) and, on a draft_decode step with R >= 2, the step's own
            seed rows rotated by 1 + (draw seed % (R - 1)) requests (a different seed on every replay, as the
            deployed chain's seed buffer changes between graph replays; every row still indexes KV rows of the recorded,
            reseeded window, the same bytes on both legs)."""
            a, kw, kv = self.random_args(step, rng, kv=kv)
            a = list(a)
            k = self._replay_roll(kv, rng)
            if k:
                a[3] = torch_roll(a[3], k)
            return tuple(a), kw, kv

        @staticmethod
        def _replay_roll(kv, rng):
            if kv.kind == DECODE and kv.R >= 2:
                return 1 + int(rng.initial_seed()) % (kv.R - 1)
            return 0

        def fresh_sequence(self, seed=300):
            return []

    return DraftCases


# ---------------------------------------------------------------------------------------------------------------
# the judge entry kv_rows (skip_kv_write-style controls): the rows one replayed call writes
# ---------------------------------------------------------------------------------------------------------------

def torch_roll(t, k):
    import torch
    return torch.roll(t, shifts=int(k), dims=0).contiguous()


def kv_rows(env, kv):
    """{kv.json key: (uint8 buffer, 0, rows)} of the draft pool rows the call of ``kv`` writes: the MLA latent rows at
    the step's own positions, and the index-K pages holding them (restoring the page restores exactly the written
    key + scale of those tokens)."""
    import torch
    pos = _ints(kv.fb.positions)
    rows = []
    for r, rr in enumerate(_request_rows(kv.kind, kv.R, kv.Q)):
        ids = kv.step["extra"]["kv_window"][r]["block_ids"]
        rows += [int(ids[pos[i]]) for i in rr]
    rows = torch.tensor(rows, dtype=torch.int64, device=env.device)
    out = {env.attn_name: (env.k_bytes, 0, rows)}
    if not env.v_aliases_k:
        out[env.attn_name + ".v"] = (env.v_bytes, 0, rows)
    if env.index_k is not None:
        buf, ips, _ = env.index_k
        out[f"{env.attn_name}.index_k"] = (buf.view(torch.uint8), 0, torch.unique(rows // int(ips)))
    return out
