# ported from: kernel_workflow/layer/scripts/prefix_live_mt.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""vLLM live prefix reference for multi-batch (``mt_cases``) layer tasks (vendored into an MT task and pinned).

``prefix_live.py`` (pinned, unchanged) builds every case as R rows with ONE context (``int(case["ctx"])``): one
allocation of ``R * (ctx + steps)`` tokens per cache, a joint prefill of all rows, then decode steps. An MT case
(``mt_cases.is_mt_case``: per-request contexts ``ctx_list``; ``target_verify`` in phase B) is built here without
changing a byte of it:

* ``EngineMT`` = ``prefix_live.Engine`` + ``EngineMTMixin``: a per-row allocation (``alloc_rows``: row r owns
  ``ceil(n_r / block)`` blocks of each cache, the block table padded with vLLM's null block 0, so a wide mix does not
  reserve R * max(ctx)), and calls on a subset of the rows (``run_rows`` / ``metadata_rows``: the frozen
  ``Engine.run`` / ``Engine.metadata`` on the rows' own block-table rows, ``block_table_tensor = bt[rows]``).
* ``generate_mt(veh, meta, man)``: the frozen ``prefix_live.generate`` loop (same cases, seeds, order, recorder,
  chunk, checks). A case the frozen generator can build (a uniform decode case) goes through exactly the frozen calls
  (``Engine.alloc(w, ctx + steps)``, joint prefill in ``chunks(ctx, chunk // w)``, ``Engine.run`` per step): its
  reference is the frozen generator's. An MT case: ``alloc_rows``, each row prefilled alone to its own context in
  ``chunks(ctx_r, chunk)``, then its steps on all rows at per-row starts (``mt_cases.step_layout``). Every reference
  gets ``ref["mk_cases"]`` (``mt_cases.ref_case_entry`` per (case, seed)): the MT harness selects steps only through
  it.
* verify capture window: a verify step's record (vLLM seq_len P + Q) keeps each windowed cache W + Q - 1 tokens back
  (``verify_window_override``: the block's first token reads from P - W + 1), passed to ``kv_window_extra`` as its
  per-cache window override while a verify case records; decode cases and tasks without verify record as before.
* ``generate_for(task, meta, rank, device)``: ``prefix_live.generate_for`` (same signature / return) of the
  ``prefix_live.py`` next to this file with its module-global ``generate`` routed here (``install``);
  ``cases_vllm_mt`` installs the same routing on the module ``cases_vllm.LayerEnv.build`` loads.

Phase B (``target_verify``, notes/PLAN_B.md §1): a verify case (R requests, Q tokens each, chain, static Q) is
prefilled per row like a mix, then each step t feeds request r's next Q real tokens at ``step_layout(ctx_list, Q,
t).prefix`` ("accept-all") through ``EngineMTMixin.run_verify``: the frozen ``Engine.run`` with the verify metadata of
``fw_vllm_verify`` (seq_lens P + Q, query_start_loc stride Q, num_actual_tokens T, max_query_len Q, per-token
positions / slots, is_prefilling all False -- the frozen ``metadata`` marks multi-token rows as prefilling). The
builders take Q-token rows as decodes only under a ``speculative_config`` (``reorder_batch_threshold``), so
``install`` also routes ``prefix_live.vehicle_config`` through ``vehicle_config_mt``: a task declaring target_verify
(``meta.mt.verify``) gets the deployment's speculative config on its vehicle (``fw_vllm_verify.apply_speculative``,
before the model / builders exist); a task without it gets the frozen config unchanged. ``generate_mt`` refuses verify
cases (before the engine is built) when the vehicle's ``max_decode_query_len`` is not Q, the verify cases disagree on
Q or with ``meta.mt.verify.q_per_req``, or the model is hybrid (Mamba / GDN caches).
"""

from __future__ import annotations

import contextlib
import importlib.util
import itertools
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "1"

_SIB = {}
_FRESH = itertools.count()


def _sibling(name, fresh=False):
    """``<name>.py`` next to this file (vendored next to it in a task), by path, under a private module name; once
    per process unless ``fresh`` (``prefix_live`` as ``cases_vllm._load`` loads it: a new module each call)."""
    if name in _SIB and not fresh:
        return _SIB[name]
    key = f"_plmt_{name}" + (f"_{next(_FRESH)}" if fresh else "")
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not fresh:
        _SIB[name] = mod
    return mod


def _mt():
    return _sibling("mt_cases")


def _prefix_live():
    return _sibling("prefix_live")


def _fv():
    return _sibling("fw_vllm_verify")


# ---------------------------------------------------------------------------------------------------------
# the engine: per-row allocation, calls on a row subset
# ---------------------------------------------------------------------------------------------------------

class EngineMTMixin:
    """Mixed into ``prefix_live.Engine`` (``engine_class``). Every method reuses the frozen engine's allocation /
    metadata / forward; only the block tables differ (per-row sized, padded with the null block 0)."""

    PHASES = ("decode", "target_verify")          # the phases step_rows builds

    def alloc_rows(self, n_tokens):
        """Fresh zeroed caches for ``len(n_tokens)`` sequences, sequence r of up to ``n_tokens[r]`` tokens: row r owns
        ``ceil(n_r / bs)`` compact blocks of each cache (rows in order from block 1; block 0 is vLLM's null block),
        its block-table row padded with 0 (as the worker's block table). The tensors are the frozen ``alloc``'s
        (``alloc(1, N)``, N the largest per-cache total), so their layout / strides are the engine core's."""
        import torch
        n = [int(x) for x in n_tokens]
        if not n or min(n) < 1:
            raise self._error(f"alloc_rows: token counts {n} (one >= 1 per row)")
        need = max(sum(-(-x // c.bs) for x in n) * c.bs for c in self.caches)
        self.alloc(1, need)
        for c in self.caches:
            bps = [-(-x // c.bs) for x in n]
            bt = torch.zeros((len(n), max(bps)), dtype=torch.int32)
            base = 1
            for r, b in enumerate(bps):
                bt[r, :b] = torch.arange(base, base + b, dtype=torch.int32)
                base += b
            c.bt = bt.to(self.device)
            c.row_blocks = bps
        self.row_tokens = n

    def free(self):
        for c in self.caches:
            c.__dict__.pop("row_blocks", None)
        self.__dict__.pop("row_tokens", None)
        super().free()

    def _error(self, msg):
        return self._pl.PrefixError(msg)

    def _check_rows(self, rows, starts, qlens):
        """Refuse a call outside what ``alloc_rows`` gave the rows (a padded table would send the overflow to the
        null block silently)."""
        rows = [int(r) for r in rows]
        if len(rows) != len(starts) or len(rows) != len(qlens) or not rows:
            raise self._error(f"rows {rows} / starts {list(starts)} / query lengths {list(qlens)} differ in length")
        if len(set(rows)) != len(rows):
            raise self._error(f"rows {rows} repeat a row")
        cap = getattr(self, "row_tokens", None)
        R = int(self.caches[0].bt.shape[0]) if self.caches else 0
        for r, s, q in zip(rows, starts, qlens):
            if not 0 <= r < R:
                raise self._error(f"row {r} is not one of the {R} allocated rows")
            if int(s) < 0 or int(q) < 1:
                raise self._error(f"row {r}: start {s} / query length {q}")
            if cap is not None and int(s) + int(q) > cap[r]:
                raise self._error(f"row {r}: tokens [{s}, {int(s) + int(q)}) beyond its {cap[r]} allocated tokens")
        return rows

    @contextlib.contextmanager
    def rows_view(self, rows):
        """Within the block: every cache's ``bt`` is rows ``rows`` of the allocated table (in that order), so the
        frozen ``metadata`` / ``run`` see a batch of those sequences (``block_table_tensor = bt[rows]``, sequence k's
        slots from ``bt[rows[k]]``)."""
        import torch
        full = [c.bt for c in self.caches]
        try:
            for c, bt in zip(self.caches, full):
                c.bt = bt.index_select(0, torch.tensor([int(r) for r in rows], dtype=torch.long, device=bt.device))
            yield
        finally:
            for c, bt in zip(self.caches, full):
                c.bt = bt

    def metadata_rows(self, rows, starts, qlens):
        """``Engine.metadata(starts, qlens)`` of a batch of the allocated rows ``rows``."""
        rows = self._check_rows(rows, starts, qlens)
        with self.rows_view(rows):
            return self.metadata(starts, qlens)

    def run_rows(self, rows, ids, starts):
        """``Engine.run(ids, starts)`` on a batch of the allocated rows ``rows`` (``ids[k]``: row ``rows[k]``'s new
        tokens at positions ``starts[k]`` ..)."""
        rows = self._check_rows(rows, starts, [int(x.numel()) for x in ids])
        with self.rows_view(rows):
            return self.run(ids, starts)

    # ---- target_verify (fw_vllm_verify) ----

    def metadata_verify(self, starts, q):
        """({cache: metadata}, {cache: slot mapping}, positions) of a verify call on the current block tables (row r =
        sequence r): sequence r holds ``starts[r]`` tokens and adds ``q``; ``Engine.metadata``'s loop (same slots,
        positions, group builders, ``_mk_common``, shared token -> request map) with the verify
        ``CommonAttentionMetadata`` (``fw_vllm_verify.verify_common_metadata``: is_prefilling all False)."""
        import torch
        fv = _fv()
        lay = fv.verify_layout(starts, q)
        pos_dev = torch.tensor(lay["positions"], dtype=torch.int64).to(self.device)
        sl_dev = torch.tensor(lay["seq_lens"], dtype=torch.int32).to(self.device)
        md, slots, t2r = {}, {}, None
        for c in self.caches:
            if c.slots:
                slot = fv.verify_slots(c.bt, starts, q, c.bs, self.device)
            else:
                slot = torch.full((lay["T"],), self.cv.PAD_SLOT_ID, dtype=torch.int64, device=self.device)
            cm = fv.verify_common_metadata(starts, q, c.bt, slot, self.device, positions=pos_dev, seq_lens=sl_dev,
                                           t2r=t2r)
            md[c.name] = c.group.build_metadata(cm)
            if not hasattr(md[c.name], "block_table") and not hasattr(md[c.name], "_mk_common"):
                try:     # the recorder reads a state cache's block table / seq_lens here (as Engine.metadata)
                    md[c.name]._mk_common = cm
                except Exception:
                    pass
            t2r = getattr(cm, "_token_to_req_indices_cache", None)
            slots[c.name] = slot
        return md, slots, pos_dev

    def run_verify(self, ids, starts):
        """``Engine.run`` of a verify call: ``ids`` = one tensor of Q tokens per sequence (the same Q), sequence r's
        at positions starts[r] .. starts[r]+Q-1; the metadata of ``metadata_verify``, ``num_tokens`` = T."""
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context
        q = [int(x.numel()) for x in ids]
        if not q or len(set(q)) != 1:
            raise self._error(f"a verify call has one query length for every request, not {q}")
        md, slots, pos = self.metadata_verify(starts, q[0])
        input_ids = torch.cat([x.reshape(-1) for x in ids]).to(device=self.device, dtype=torch.int32)
        with set_current_vllm_config(self.veh.vcfg), torch.no_grad():
            with set_forward_context(md, self.veh.vcfg, num_tokens=sum(q), slot_mapping=slots):
                try:
                    self.veh.model(input_ids, pos)
                except self._pl._Stop:
                    pass

    def metadata_rows_verify(self, rows, starts, q):
        """``metadata_verify(starts, q)`` of a batch of the allocated rows ``rows``."""
        rows = self._check_rows(rows, starts, [int(q)] * len(rows))
        with self.rows_view(rows):
            return self.metadata_verify(starts, q)

    def run_rows_verify(self, rows, ids, starts):
        """``run_verify(ids, starts)`` on a batch of the allocated rows ``rows``."""
        rows = self._check_rows(rows, starts, [int(x.numel()) for x in ids])
        with self.rows_view(rows):
            return self.run_verify(ids, starts)

    def verify_problems(self, q):
        """Why this engine cannot build verify steps of ``q`` tokens per request as the deployment does ([] = it
        can): ``fw_vllm_verify.vehicle_problems`` of the vehicle's config and the caches' specs."""
        return _fv().vehicle_problems(self.veh.vcfg, q, [c.spec for c in self.caches if hasattr(c, "spec")])

    def step_rows(self, phase, rows, ids, starts):
        """One recorded step of an MT case: decode (one token per row, ``Engine.run``'s decode metadata) or
        target_verify (Q tokens per row, ``run_verify``: is_prefilling False)."""
        if phase not in self.PHASES:
            raise self._error(f"phase {phase!r} steps are not built by this generator (have {self.PHASES})")
        if phase == "decode":
            return self.run_rows(rows, ids, starts)
        return self.run_rows_verify(rows, ids, starts)


_ENGINES = {}


def engine_class(pl=None):
    """``EngineMT`` over ``pl.Engine`` (``pl``: a loaded ``prefix_live`` module; default the sibling)."""
    pl = pl or _prefix_live()
    base = pl.Engine
    cls = _ENGINES.get(base)
    if cls is None:
        cls = type("EngineMT", (EngineMTMixin, base), {"_pl": pl, "__doc__": EngineMTMixin.__doc__})
        _ENGINES[base] = cls
    return cls


def __getattr__(name):
    if name == "EngineMT":
        return engine_class()
    raise AttributeError(name)


# ---------------------------------------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------------------------------------

def mt_plan(man, phases=("decode",)):
    """[(case, seed, shape or None)] in reference order (``prefix_live.manifest_cases``); shape
    (``mt_cases.case_shape``) for an MT case, None for one the frozen generator builds. Refuses (``ValueError``) an
    invalid MT case or one whose phase is not in ``phases`` -- before anything is built."""
    mt = _mt()
    out = []
    for c in man.get("layer_cases") or []:
        shape = None
        if mt.is_mt_case(c):
            bad = mt.case_problems(c)
            if bad:
                raise ValueError(f"manifest case {c.get('sig')}: {'; '.join(bad)}")
            shape = mt.case_shape(c)
            if shape["phase"] not in tuple(phases):
                raise ValueError(f"manifest case {c.get('sig')}: phase {shape['phase']} is not built by the vLLM "
                                 f"generator (have {tuple(phases)})")
        for s in (c.get("seeds") or [man.get("seed", 0)]):
            out.append((c, int(s), shape))
    return out


def _declares_verify(meta):
    """The task declares a target_verify phase (``meta.mt.phases`` / ``meta.mt.verify``); stdlib, no shim loaded."""
    m = _mt().mt_of(meta)
    return bool(m) and (_mt().VERIFY in _mt().phases_of(meta) or bool(m.get("verify")))


def verify_q(plan, meta):
    """The Q of the plan's verify cases (None without one). ValueError: verify cases with different Q (static Q: one
    speculative config per vehicle), or a Q that is not the task's ``meta.mt.verify.q_per_req``."""
    qs = sorted({shape["Q"] for _c, _s, shape in plan if shape is not None and shape["phase"] == _mt().VERIFY})
    if not qs:
        return None
    if len(qs) > 1:
        raise ValueError(f"verify cases with different tokens per request {qs} (static Q: one per task)")
    if _declares_verify(meta):
        q, _method = _fv().verify_of(meta)
        if q != qs[0]:
            raise ValueError(f"verify cases have Q {qs[0]}, the task declares meta.mt.verify.q_per_req {q}")
    return qs[0]


def _int_pos(v):
    return int(v) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def verify_window_override(lc, layer, vcfg, q, specs=None):
    """``{cache name: W + Q - 1}`` for every KV cache of ``layer`` the recorder (``lc.kv_window_extra``) would record
    with a window of W tokens, for the steps of a verify case (``q`` tokens per request); {} for q <= 1.

    vLLM's verify seq_len is P + Q (the step's own rows included), and the recorder keeps the last W tokens of it
    (``window_blocks``: from P + Q - W) -- sized for the block's LAST token only. Token j at P + j reads back to
    P + j - W + 1, so the first token needs rows from P - W + 1: a window of W + Q - 1 tokens. (Same for the
    compressor state caches: a group ending inside the block pools state rows from before P.) Caches without a
    window (whole history, compressed caches) are not listed. The window W is the one ``lc.cache_window`` gives at
    record time, decided here from the caches' KV-cache specs (``specs``, default ``lc.kv_specs``: what the
    recorder's ``attach`` computes): a multi-cache layer
    uses the spec's ``sliding_window``, none for a compressed cache (``tokens_per_state`` > 1), else the module's
    own; a single-cache layer (the legacy record) the module's window. A multi-cache module window whose unit the
    spec does not fix (no ``tokens_per_state``) is refused (``ValueError``): widening a whole-history compressed
    cache would cut its history. No layer (nothing to record): {}."""
    q = int(q or 1)
    if q <= 1 or layer is None:
        return {}
    specs = lc.kv_specs(layer, vcfg) if specs is None else specs
    reg = getattr(getattr(vcfg, "compilation_config", None), "static_forward_context", None)
    found = lc.kv_cache_layers(layer, reg or {}, keep_empty=True)
    out = {}
    for key, path, m in found:
        spec = (specs or {}).get(key)
        spec = spec if isinstance(spec, dict) and "_error" not in spec else None
        if len(found) <= 1:
            w = lc._window_of(m)
        else:
            w = _int_pos((spec or {}).get("sliding_window"))
            tpe = _int_pos((spec or {}).get("tokens_per_state"))
            if w is None and (tpe is None or tpe == 1):
                mw = lc._window_of(m)
                if mw and tpe is None:
                    raise ValueError(f"cache {key} ({path}): a module window {mw} but no KV-cache spec unit "
                                     f"(tokens_per_state): the verify capture window cannot be widened safely")
                w = mw
        if w:
            out[key] = int(w) + q - 1
    return out


def generate_mt(veh, meta, man, *, log=None, pl=None):
    """``prefix_live.generate`` (``pl``'s; default the sibling) with MT cases built per row (module docstring) and
    the ``mk_cases`` index. A uniform decode case: the frozen calls, in the frozen order."""
    import torch
    pl = pl or _prefix_live()
    mt = _mt()
    lc = pl._load("layer_capture")
    log = log or (lambda s: print(f"[prefix_live] {s}", flush=True))
    eng_cls = engine_class(pl)
    try:
        plan = mt_plan(man, eng_cls.PHASES)
        vq = verify_q(plan, meta)
        bad = _fv().vehicle_problems(veh.vcfg, vq) if vq is not None else []
    except ValueError as exc:
        raise pl.PrefixError(str(exc)) from None
    if bad:
        raise pl.PrefixError(f"verify cases (Q {vq}) refused before the engine is built: {'; '.join(bad)}")
    eng = eng_cls(veh)
    src = (man.get("inputs") or {}).get("tokens") or {"kind": "random_ids"}
    vocab = getattr(veh.vcfg.model_config.hf_text_config, "vocab_size", None)
    cases = pl.manifest_cases(man)
    if [(id(c), s) for c, s in cases] != [(id(c), s) for c, s, _ in plan]:
        raise pl.PrefixError("generate_mt: the case plan is not prefix_live.manifest_cases' order")
    total = sum(int(c["steps"]) for c, _ in cases)
    chunk = int(os.environ.get(pl.CHUNK_ENV) or (man.get("kv") or {}).get("prefill_chunk") or eng.mnbt)
    chunk = min(chunk, eng.mnbt)
    # verify cases record each windowed cache W + Q - 1 tokens back (verify_window_override); the override dict is
    # filled only while a verify case records (decode cases: empty = the recorder's own windows). A task without
    # verify cases (or a layer without a windowed cache): the frozen call, unchanged.
    try:
        widen = verify_window_override(lc, veh.layer, veh.vcfg, vq) if vq is not None and vq > 1 else {}
    except ValueError as exc:
        eng.close()
        raise pl.PrefixError(f"verify cases (Q {vq}): {exc}") from None
    wover = {} if widen else None
    ext = lc.kv_window_extra() if wover is None else lc.kv_window_extra(window=wover)
    ext.attach(veh.layer, veh.vcfg)
    bnd = meta.get("stage_boundaries_captured") or None
    rec = lc.BoundaryRecorder(veh.layer, boundaries=bnd, max_steps=total, extra=ext, byte_budget="0",
                              case_byte_limit="0", name=pl.target_of(meta), index=veh.L)
    timing, index, first = [], [], 0
    try:
        bad = eng.verify_problems(vq) if vq is not None else []
        if bad:
            raise pl.PrefixError(f"verify cases (Q {vq}) refused before anything is allocated: {'; '.join(bad)}")
        for case, seed, shape in plan:
            if wover is not None:       # this case's windows: widened for a verify case only
                wover.clear()
                if shape is not None and shape["phase"] == mt.VERIFY:
                    wover.update(widen)
            index.append(mt.ref_case_entry(case, seed, first))
            steps = int(case["steps"])
            if shape is None:
                # the frozen prefix_live.generate body, call for call
                w, ctx = int(case["width"]), int(case["ctx"])
                ids = pl.token_ids(src, seed, w, ctx + steps, vocab=vocab, model_dir=veh.model_dir)
                t0 = time.time()
                eng.alloc(w, ctx + steps)
                for a, b in pl.chunks(ctx, chunk // w):
                    eng.run([ids[i, a:b] for i in range(w)], [a] * w)
                torch.cuda.synchronize(veh.device)
                t1 = time.time()
                eng.target_canon(False)
                rec.install()
                try:
                    for t in range(steps):
                        eng.run([ids[i, ctx + t:ctx + t + 1] for i in range(w)], [ctx + t] * w)
                    torch.cuda.synchronize(veh.device)
                finally:
                    rec.remove()
                    eng.target_canon(True)
                timing.append({"sig": case["sig"], "seed": seed, "prefill_s": round(t1 - t0, 2),
                               "decode_s": round(time.time() - t1, 2), "tokens": w * ctx})
                log(f"case {case['sig']} seed {seed}: prefill {w}x{ctx} tokens {t1 - t0:.1f}s, {steps} steps "
                    f"{time.time() - t1:.1f}s")
            else:
                R, Q, cl, phase = shape["R"], shape["Q"], shape["ctx_list"], shape["phase"]
                n = mt.tokens_needed(cl, Q, steps)
                ids = pl.token_ids(src, seed, R, max(n), vocab=vocab, model_dir=veh.model_dir)
                rows = list(range(R))
                t0 = time.time()
                eng.alloc_rows(n)
                for r in rows:              # each request alone to its own context (its own prefill chunks)
                    for a, b in pl.chunks(cl[r], chunk):
                        eng.run_rows([r], [ids[r, a:b]], [a])
                torch.cuda.synchronize(veh.device)
                t1 = time.time()
                eng.target_canon(False)
                rec.install()
                try:
                    for t in range(steps):
                        lay = mt.step_layout(cl, Q, t)
                        eng.step_rows(phase, rows, [ids[r, p:p + Q] for r, p in zip(rows, lay["prefix"])],
                                      lay["prefix"])
                    torch.cuda.synchronize(veh.device)
                finally:
                    rec.remove()
                    eng.target_canon(True)
                timing.append({"sig": case["sig"], "seed": seed, "prefill_s": round(t1 - t0, 2),
                               "decode_s": round(time.time() - t1, 2), "tokens": sum(cl), "phase": phase,
                               "R": R, "Q": Q, "ctx_list": list(cl)})
                log(f"case {case['sig']} seed {seed}: prefill {R} rows {cl} tokens {t1 - t0:.1f}s, {steps} "
                    f"{phase} steps x {Q} tokens/row {time.time() - t1:.1f}s")
            first += steps
            got = getattr(rec, "steps", None)
            if isinstance(got, list) and len(got) != first:
                raise pl.PrefixError(f"case {case['sig']} seed {seed}: layer {veh.L} has {len(got)} recorded steps "
                                     f"after it, not {first} (the mk_cases index would be wrong)")
    finally:
        eng.close()
    ref = rec.payload()
    if len(ref["steps"]) != total:
        raise pl.PrefixError(f"layer {veh.L} recorded {len(ref['steps'])} steps of {total}")
    if ref.get("skipped"):
        raise pl.PrefixError(f"the recorder skipped tensors: {sorted(ref['skipped'])[:4]}")
    bad = [i for i, s in enumerate(ref["steps"]) if (s.get("extra") or {}).get("_error")
           or any(isinstance(e, dict) and e.get("_error") for e in (s.get("extra") or {}).get("kv_caches") or [])]
    if bad:
        ex = ref["steps"][bad[0]].get("extra") or {}
        raise pl.PrefixError(f"KV record errors on steps {bad[:6]}: {ex.get('_error') or [e.get('_error') for e in ex.get('kv_caches') or []]}")
    ref["_prefix"] = {"timing": timing, "tokens": src, "version": pl.VERSION, "chunk": chunk,
                      "canonicalised_layers": eng.canonicalised_layers}
    ref[mt.REF_KEY] = index
    bad = mt.ref_index_problems(ref, man)
    if bad:
        raise pl.PrefixError(f"the {mt.REF_KEY} index does not cover the manifest: {bad[:3]}")
    return ref


# ---------------------------------------------------------------------------------------------------------
# routing (no byte of prefix_live.py changes: its module-global ``generate`` is rebound on the loaded module)
# ---------------------------------------------------------------------------------------------------------

def vehicle_config_mt(meta, model_dir, *, pl=None):
    """``prefix_live.vehicle_config`` (``pl``'s frozen one) of the task; a task declaring target_verify
    (``meta.mt.verify``: q_per_req, algorithm) gets the deployment's speculative config on it
    (``fw_vllm_verify.apply_speculative``: the builders / model are made from this config afterwards, so a Q-token
    verify row is a decode to them, as in the deployment). Every other task: the frozen config, untouched."""
    pl = pl or _prefix_live()
    frozen = getattr(pl, "_mk_mt_frozen_vehicle_config", None) or pl.vehicle_config
    vcfg = frozen(meta, model_dir)
    if not _declares_verify(meta):
        return vcfg
    fv = _fv()
    try:
        q, method = fv.verify_of(meta)
        return fv.apply_speculative(vcfg, q, method)
    except ValueError as exc:
        raise pl.PrefixError(str(exc)) from None


def install(pl):
    """Route ``pl.generate`` (a loaded ``prefix_live`` module; ``pl.generate_for`` calls it by its module-global
    name) to ``generate_mt`` on ``pl``, and ``pl.vehicle_config`` (``build_vehicle`` calls it by name) to
    ``vehicle_config_mt``. Idempotent; the frozen functions stay as ``pl._mk_mt_frozen_generate`` /
    ``pl._mk_mt_frozen_vehicle_config``. Returns ``pl``."""
    if getattr(pl, "_mk_mt", False):
        return pl
    frozen = pl.generate

    def generate(veh, meta, man, *, log=None):
        return generate_mt(veh, meta, man, log=log, pl=pl)

    def vehicle_config(meta, model_dir):
        return vehicle_config_mt(meta, model_dir, pl=pl)

    generate.__doc__ = generate_mt.__doc__
    vehicle_config.__doc__ = vehicle_config_mt.__doc__
    pl._mk_mt_frozen_generate = frozen
    pl._mk_mt_frozen_vehicle_config = pl.vehicle_config
    pl.generate = generate
    pl.vehicle_config = vehicle_config
    pl._mk_mt = True
    return pl


def generate_for(task, meta, rank, device):
    """``prefix_live.generate_for`` (same arguments, same ``(ref, payload, ctor, info)``) of a fresh load of the
    ``prefix_live.py`` next to this file, its ``generate`` routed to ``generate_mt``."""
    return install(_sibling("prefix_live", fresh=True)).generate_for(task, meta, rank, device)


if __name__ == "__main__":
    sys.exit("prefix_live_mt.py is a library (prefix_live_mt.generate_for / cases_vllm_mt)")
