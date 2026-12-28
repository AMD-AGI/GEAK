# ported from: kernel_workflow/layer/scripts/prefix_live_sglang_mt.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""Prefix-live reference generator for SGLang MT tasks (multi-batch "CC4": R decode requests with DIFFERENT
contexts; phase B: ``target_verify``). Vendored only into a task that opts in (``mt_cases.files_for``).

The pinned ``prefix_live_sglang.py`` keeps its bytes (it is vendored into frozen tasks and byte-checked). This file
extends it at runtime only:

* ``GeneratorMT`` subclasses ``prefix_live_sglang.Generator`` (the very module object ``cases_sglang`` loaded:
  ``sys.modules["_csg_prefix_live_sglang"]``). Its ``_cases`` runs a manifest case that is NOT an MT case
  (``mt_cases.is_mt_case`` False: a uniform decode case, the old manifest form) through the frozen
  ``Generator._cases`` itself, one case at a time -- the same calls in the same order with the same chunking, so a
  uniform case's recorded steps are byte-identical to the frozen generator's. An MT decode case (``ctx_list``):

  - tokens: ``prefix_live.token_ids(src, seed, R, max(n))`` with ``n_r = ctx_r + steps * Q``
    (``mt_cases.tokens_needed``), row r sliced to its own ``n_r`` (history then decode tokens: consecutive);
  - per row its own ``n_r`` pool tokens and its own request row (req_to_token mapped up front, as frozen);
  - per-row prefill: ``extend_batch`` on ONE row at a time over ``prefix_live.chunks(ctx_r, chunk)`` (the whole
    chunk for that row; rows never share an EXTEND batch, so differing histories need no joint chunk plan);
  - decode step t: ``decode_batch_lens(rows, ids, toks, lens)`` with ``lens = mt_cases.step_layout(ctx_list, 1,
    t)["seq_lens"]`` (``ctx_r + t + 1``): the frozen ``decode_batch`` with a per-row length (identical fields when
    every length is equal; tests compare them field by field).

* ``GeneratorMT.generate`` adds the top-level ``ref["mk_cases"]`` index (``mt_cases.ref_case_entry`` per (case, seed)
  in reference order, EVERY case incl. uniform ones) and refuses one that ``mt_cases.ref_index_problems`` rejects.
  ``prefix_live_sglang.generate_for`` pops only ``_prefix`` and ``synth_ref.save`` stores the whole dict, so the
  index reaches the cached reference (the MT harness, ``cases_sglang_mt``, selects steps through it only).

* ``_bind``: the frozen one calls ``ForwardBatch._init_num_token_non_padded`` (SGLang ca4bedfffa), which SGLang
  5d9c956f8e (DSv4-Pro) lacks (``ForwardBatch.init_new`` inlines it there). When the method exists the frozen
  ``_bind`` runs unchanged; otherwise the 5d9c inline semantics are applied here (``global_num_token_non_padded``
  int32 scalar when ``enable_num_token_non_padded()``, ``global_num_token_non_padded_cpu`` = len(input_ids)).

* ``generate_for(env, task, meta, rank, *, model_dir=None, k=None)``: the frozen ``generate_for`` (same signature,
  same return, same save / facts) with ``Generator`` routed to ``GeneratorMT`` for the call (``routed``; restored).

Phase B (``target_verify`` cases; notes/PLAN_B.md §1-§4):

* a verify case: per-row prefill to ``ctx_r`` (as a decode mix), then ``steps`` verify steps, step t at
  ``mt_cases.step_layout(ctx_list, Q, t)`` ("accept-all": request r's prefix P_r = ctx_r + t*Q, its Q tokens the next
  Q tokens of its stream at positions P_r .. P_r+Q-1); ``verify_batch(rows, ids, toks, prefix_lens, q)`` builds the
  TARGET_VERIFY batch with ``fw_sglang_verify.verify_forward_batch(bind="own")`` (the framework's own verify input;
  ``seq_lens`` = P);
* ``generate`` of a manifest with verify cases: refused unless every verify case has the worker's Q
  (``fw_sglang_verify.check_worker``: ``runner.decode_num_tokens_per_req()``, chain, static; one Q per task), before
  anything runs; the recorder is ``layer_capture_sglang_mt.VerifyRecorder`` over the env's recorder class (decode
  calls exactly as before, TARGET_VERIFY calls with Q) + ``kv_window_extra_verify`` (§2 record), given to the frozen
  ``generate`` through a view of the env (``env.lcs`` replaced for the call; neither the env nor any module is
  patched); after it, ``fw_sglang_verify.verify_facts(runner, Q, meta)`` -> ``facts/verify.json`` (rank 0, with
  ``MK_PREFIX_FACTS=1``: the Freeze's capture slot, as the frozen ``generate_for`` writes ``facts/prefix_rank*.json``)
  and ``GeneratorMT.verify_facts``. A manifest without verify cases runs exactly the phase-A path.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = "prefix_live_sglang_mt.py"
BASE = "prefix_live_sglang"
BASE_KEY = "_csg_prefix_live_sglang"      # cases_sglang._load's key of the pinned generator module
MT_KEY = "_csgm_mt_cases"                 # mt_cases as the SGLang MT files share it (not ut_manifest's key)

# Internal SGLang names read here (framework_reads: this file is a reader; see the module doc for the alternative)
SGLANG_READS = {
    "sglang.srt.model_executor.forward_batch_info": [
        "ForwardBatch", "ForwardMode.DECODE",
        # ca4bedfffa: the method (frozen _bind); 5d9c956f8e: init_new's inline twin (GeneratorMT._bind's fallback)
        ("ForwardBatch._init_num_token_non_padded", "enable_num_token_non_padded"),
    ],
}


def _same_file(mod, path):
    f = getattr(mod, "__file__", None) or ""
    return bool(f) and os.path.realpath(f) == os.path.realpath(path)


def _sibling(name, keys):
    """``<name>.py`` next to this file: the module already loaded from that file under one of ``keys``, else loaded
    once under ``keys[0]``."""
    path = os.path.join(HERE, f"{name}.py")
    for key in keys:
        m = sys.modules.get(key)
        if m is not None and _same_file(m, path):
            return m
    spec = importlib.util.spec_from_file_location(keys[0], path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[keys[0]] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(keys[0], None)
        raise
    return mod


def mt_cases():
    return _sibling("mt_cases", (MT_KEY, "mt_cases"))


def fw_verify():
    """``fw_sglang_verify`` next to this file (phase B)."""
    return _sibling("fw_sglang_verify", ("_csgm_fw_sglang_verify", "fw_sglang_verify"))


def capture_mt():
    """``layer_capture_sglang_mt`` next to this file (phase B)."""
    return _sibling("layer_capture_sglang_mt", ("_csgm_layer_capture_sglang_mt", "layer_capture_sglang_mt"))


def verify_qs(man):
    """Sorted distinct Q of the manifest's ``target_verify`` cases ([] = none)."""
    M = mt_cases()
    out = set()
    for c in (man or {}).get("layer_cases") or []:
        if M.phase_of(c.get("regime")) == M.VERIFY:
            out.add(int(M.case_shape(c)["Q"]))
    return sorted(out)


class _EnvView:
    """The generator's env with some attributes replaced (``over``, e.g. ``lcs``); every other attribute read / write
    is the env's (the frozen ``generate`` reads ``env.lcs``: the env itself is not changed)."""

    def __init__(self, env, **over):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_over", dict(over))

    def __getattr__(self, name):
        over = object.__getattribute__(self, "_over")
        if name in over:
            return over[name]
        return getattr(object.__getattribute__(self, "_env"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_env"), name, value)


VERIFY_FACTS = "verify.json"      # facts/verify.json (notes/PLAN_B.md §4)


def base():
    """The pinned ``prefix_live_sglang`` module next to this file -- the object ``cases_sglang._load`` cached
    (``_csg_prefix_live_sglang``) when it was loaded from this dir, so a patch / subclass here is the harness's."""
    return _sibling(BASE, (BASE_KEY, BASE, f"_pls_{BASE}"))


# ---------------------------------------------------------------------------------------------------------
# the generator
# ---------------------------------------------------------------------------------------------------------

_CLASSES = {}


def generator_class(pls=None):
    """``GeneratorMT`` over the ``prefix_live_sglang`` module object ``pls`` (default ``base()``), one class per
    module object."""
    pls = pls or base()
    key = id(pls)
    hit = _CLASSES.get(key)
    if hit is not None and hit[0] is pls:
        return hit[1]

    class GeneratorMT(pls.Generator):
        __doc__ = ("``prefix_live_sglang.Generator`` with MT cases (per-request contexts; see "
                   f"{SCRIPT}'s module doc). Uniform decode cases: the frozen code path.")
        _pls = pls
        _mt = mt_cases()

        # -- batches ---------------------------------------------------------------------------------

        def _bind(self, fb):
            if hasattr(fb, "_init_num_token_non_padded"):
                return super()._bind(fb)                       # the frozen binding, byte for byte
            import fw_sglang
            owner = fw_sglang.kv_index_owner(self.mr)
            owner.own_plan(fb).bind(fb, owner)
            init_num_token_non_padded(fb, self.env.device)
            return fb

        def decode_batch_lens(self, rows, ids, toks, lens):
            """DECODE with a per-row length: sequence r at ``lens[r]`` (its new token at position lens[r] - 1).
            ``lens == [n] * R``: exactly ``decode_batch(rows, ids, toks, n)``."""
            torch = self.torch
            from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
            dev, n = self.env.device, len(rows)
            lens = [int(x) for x in lens]
            if len(lens) != n:
                raise self._pls.PrefixError(f"decode_batch_lens: {len(lens)} lengths for {n} rows")
            sl = torch.tensor(lens, dtype=torch.int64, device=dev)
            fb = ForwardBatch(
                forward_mode=ForwardMode.DECODE, batch_size=n,
                input_ids=torch.stack([t[L - 1] for t, L in zip(toks, lens)]).to(dev, torch.int64),
                req_pool_indices=torch.tensor(rows, dtype=torch.int64, device=dev),
                seq_lens=sl, seq_lens_cpu=sl.cpu(), orig_seq_lens=sl.to(torch.int32),
                out_cache_loc=torch.stack([x[L - 1] for x, L in zip(ids, lens)]).to(dev, torch.int64),
                seq_lens_sum=int(sum(lens)), return_logprob=False, positions=(sl - 1).clamp(min=0),
                spec_algorithm=self.mr.spec_algorithm, global_forward_mode=ForwardMode.DECODE)
            return self._bind(fb)

        def verify_batch(self, rows, ids, toks, prefix_lens, q):
            """TARGET_VERIFY: request r (row ``rows[r]``, pool ids ``ids[r]``, tokens ``toks[r]``) holds
            ``prefix_lens[r]`` tokens and verifies the next ``q`` (positions P_r .. P_r+q-1: its stream's tokens there,
            written to ``ids[r][P_r:P_r+q]``): ``fw_sglang_verify.verify_forward_batch(bind="own")``."""
            torch, fsv = self.torch, fw_verify()
            q, pre = int(q), [int(p) for p in prefix_lens]
            if len(pre) != len(rows) or len(ids) != len(rows) or len(toks) != len(rows):
                raise self._pls.PrefixError(f"verify_batch: {len(pre)} prefixes / {len(ids)} id rows / {len(toks)} "
                                            f"token rows for {len(rows)} requests")
            for r, (x, t, p) in enumerate(zip(ids, toks, pre)):
                if p < 0 or p + q > int(x.shape[0]) or p + q > int(t.shape[0]):
                    raise self._pls.PrefixError(f"verify_batch: request {r} prefix {p} + q {q} past its "
                                                f"{int(x.shape[0])} pool ids / {int(t.shape[0])} tokens")
            out = torch.cat([x[p:p + q] for x, p in zip(ids, pre)])
            draft = torch.cat([t[p:p + q] for t, p in zip(toks, pre)])
            try:
                return fsv.verify_forward_batch(self.mr, list(rows), pre, out, self.env.device, q=q,
                                                draft_ids=draft, bind="own")
            except fsv.VerifyError as exc:
                raise self._pls.PrefixError(f"{SCRIPT}: {exc}") from None

        def check_verify_q(self, q):
            """Refuse (PrefixError) a verify of ``q`` tokens per request the worker does not run as deployed
            (``fw_sglang_verify.check_worker``: its ``decode_num_tokens_per_req()``, chain, static)."""
            fsv = fw_verify()
            try:
                fsv.check_worker(self.mr, int(q))
            except fsv.VerifyError as exc:
                raise self._pls.PrefixError(f"{SCRIPT}: verify cases with Q {int(q)}: {exc}") from None

        # -- cases -----------------------------------------------------------------------------------

        def generate(self, meta, man, *, log=None, model_dir=None):
            try:
                qs = verify_qs(man)
            except self._mt.CaseError as exc:
                raise self._pls.PrefixError(f"{SCRIPT}: {exc}")
            if not qs:
                ref = super().generate(meta, man, log=log, model_dir=model_dir)
            else:
                ref = self._generate_verify(qs, meta, man, log=log, model_dir=model_dir)
            ref[self._mt.REF_KEY] = ref_index(man, self._pls._pl())
            bad = self._mt.ref_index_problems(ref, man)
            if bad:
                raise self._pls.PrefixError(f"{SCRIPT}: the reference index does not cover the manifest: {bad[:3]}")
            return ref

        def _generate_verify(self, qs, meta, man, *, log=None, model_dir=None):
            """``generate`` of a manifest with verify cases (one Q, the worker's): the verify recorder through an
            env view, then the verify facts (module doc)."""
            if len(qs) != 1:
                raise self._pls.PrefixError(f"{SCRIPT}: verify cases with several Q {qs}: one worker runs one Q")
            q = qs[0]
            mv = ((self._mt.mt_of(meta) or {}).get("verify") or {}).get("q_per_req")
            if mv is not None and int(mv) != q:
                raise self._pls.PrefixError(f"{SCRIPT}: the manifest's verify Q {q} != meta.mt.verify.q_per_req {mv}")
            self.check_verify_q(q)                         # before anything runs
            env = self.env
            self.env = _EnvView(env, lcs=capture_mt().verify_lcs(env.lcs, q=q))
            try:
                ref = super().generate(meta, man, log=log, model_dir=model_dir)
            finally:
                self.env = env
            self.verify_facts = facts = fw_verify().verify_facts(self.mr, q, meta=meta)
            if os.environ.get(getattr(self._pls, "FACTS_ENV", "MK_PREFIX_FACTS")) == "1" \
                    and int(getattr(env, "rank", 0) or 0) == 0:
                task = getattr(env, "task", None)
                if not task:
                    raise self._pls.PrefixError(f"{SCRIPT}: no task dir on the env: facts/{VERIFY_FACTS} not written")
                self._pls._write_json(os.path.join(os.path.abspath(task), "facts", VERIFY_FACTS), facts)
            return ref

        def _cases(self, cases, src, vocab, chunk, rec, timing, log, model_dir):
            frozen = super()._cases
            for case, seed in cases:
                if not self._mt.is_mt_case(case):
                    # the frozen generator's own loop on this one case: same calls, order, chunking
                    frozen([(case, seed)], src, vocab, chunk, rec, timing, log, model_dir)
                else:
                    self._mt_case(case, seed, src, vocab, chunk, rec, timing, log, model_dir)

        def _mt_case(self, case, seed, src, vocab, chunk, rec, timing, log, model_dir):
            torch, env, pl, M = self.torch, self.env, self._pls._pl(), self._mt
            try:
                s = M.case_shape(case)
            except M.CaseError as exc:
                raise self._pls.PrefixError(f"{SCRIPT}: {exc}")
            R, Q, cl, steps = s["R"], s["Q"], s["ctx_list"], int(case["steps"])
            if s["phase"] not in (M.DECODE, M.VERIFY):
                raise self._pls.PrefixError(f"{SCRIPT}: case {case.get('sig')}: phase {s['phase']!r}")
            if s["phase"] == M.VERIFY:
                self.check_verify_q(Q)                   # the worker's Q (also checked by generate, up front)
            n = M.tokens_needed(cl, Q, steps)
            full = pl.token_ids(src, seed, R, max(n), vocab=vocab, model_dir=model_dir)
            toks = [full[r][:n[r]] for r in range(R)]
            ids = [env._alloc_tokens(n[r]) for r in range(R)]
            rows = [env._req_row() for _ in range(R)]
            try:
                for r, x in zip(rows, ids):
                    env.r2t.req_to_token[r, :x.shape[0]] = x.to(env.r2t.req_to_token.dtype)
                t0 = time.time()
                for r in range(R):                       # per-row prefill: one request per EXTEND batch
                    for a, b in pl.chunks(cl[r], max(2, int(chunk))):
                        self.run(self.extend_batch([rows[r]], [ids[r]], [toks[r]], a, b - a))
                torch.cuda.synchronize(env.device)
                t1 = time.time()
                self._canon(self.L, False)
                rec.install()
                try:
                    for t in range(steps):
                        lay = M.step_layout(cl, Q, t)
                        if s["phase"] == M.DECODE:
                            self.run(self.decode_batch_lens(rows, ids, toks, lay["seq_lens"]))
                        else:
                            self.run(self.verify_batch(rows, ids, toks, lay["prefix"], Q))
                    torch.cuda.synchronize(env.device)
                finally:
                    rec.remove()
                    self._canon(self.L, True)
            finally:
                for x in ids:
                    env.alloc.free(x)
                env.release_req_rows(rows)
            timing.append({"sig": case["sig"], "seed": seed, "prefill_s": round(t1 - t0, 2),
                           "decode_s": round(time.time() - t1, 2), "tokens": int(sum(cl)),
                           "phase": s["phase"], "R": R, "Q": Q, "ctx_list": list(cl)})
            log(f"case {case['sig']} seed {seed}: prefill per row {cl} tokens {t1 - t0:.1f}s, {steps} "
                f"{s['phase']} steps {time.time() - t1:.1f}s")

    GeneratorMT.__qualname__ = "GeneratorMT"
    _CLASSES[key] = (pls, GeneratorMT)
    return GeneratorMT


def __getattr__(name):
    if name == "GeneratorMT":
        return generator_class()
    raise AttributeError(name)


def init_num_token_non_padded(fb, device):
    """``ForwardBatch.init_new``'s inline num-token-non-padded block of SGLang 5d9c956f8e (forward_batch_info.py
    1143-1150; ca4bedfffa's ``ForwardBatch._init_num_token_non_padded`` for a non-draft worker does the same)."""
    import torch
    from sglang.srt.model_executor.forward_batch_info import enable_num_token_non_padded
    num_tokens = len(fb.input_ids) if fb.input_ids is not None else 0
    if enable_num_token_non_padded():
        fb.global_num_token_non_padded = torch.tensor(num_tokens, dtype=torch.int32).to(device, non_blocking=True)
    fb.global_num_token_non_padded_cpu = num_tokens


def ref_index(man, pl=None):
    """``ref["mk_cases"]`` of a manifest: one ``mt_cases.ref_case_entry`` per (case, seed) in reference order
    (``prefix_live.manifest_cases``), ``first_step`` the running sum of the cases' steps."""
    M = mt_cases()
    pl = pl or base()._pl()
    out, k = [], 0
    for case, seed in pl.manifest_cases(man):
        out.append(M.ref_case_entry(case, seed, k))
        k += int(case["steps"])
    return out


@contextlib.contextmanager
def routed(pls=None):
    """``pls.Generator`` is ``GeneratorMT`` inside the block (the frozen ``generate_for`` builds it by its module
    global name); restored after, also on error."""
    pls = pls or base()
    cls = generator_class(pls)
    old = pls.Generator
    pls.Generator = cls if not (isinstance(old, type) and issubclass(old, cls)) else old
    try:
        yield cls
    finally:
        pls.Generator = old


def generate_for(env, task, meta, rank, *, model_dir=None, k=None):
    """``prefix_live_sglang.generate_for`` (same signature, return, save and facts) with ``GeneratorMT``."""
    pls = base()
    with routed(pls):
        return pls.generate_for(env, task, meta, rank, model_dir=model_dir, k=k)
