# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa; container w3-glm53, the first drafter target GLM-5.3 NextN).
"""EXAMPLE, NOT A DEPENDENCY (MKDRAFT3 G3): the drafter CAPTURE harness -- WRITTEN FOR SGLang 0.0.0+gca4bedfffa
(commit ca4bedfffa). Method code: a drafter task vendors it into ``<task>/hooks/`` (``layer/tools/vendor_hooks.py
--fw sglang --task T``: only a drafter task, ``meta.mt.schema`` mk.mt/2, gets it, with the other drafter extras
``probe_seq_draft.py``, ``control_bodies_sglang.py``, ``mt_cases_draft.py``); the family shim
``layer/examples/sglang_dsa_draft/sglang_draft/layer_hooks.py`` calls it. The judge never imports it: it reads
``facts/draft.json`` and the steps evidence fields this harness writes (``ut_gates.draft_fact_problems`` /
``draft_steps_problems`` / ``draft_informativeness_problems``).

What the capture records, and from where (the target harnesses' way: ``fw_sglang_verify.check_worker`` refuses a
worker before anything runs, ``verify_facts`` reads the facts from the live worker after the generator ran,
``facts_writer.write_capture_facts`` writes them on rank 0 after every rank saved its reference):

* ``check_draft_worker(worker, meta)``: BEFORE any draft step, the live draft worker (``EagleDraftWorker``) must run
  the task's declaration -- its ``draft_runner`` is a draft runner, ``speculative_num_draft_tokens`` == Q,
  ``speculative_num_steps`` - 1 == chain, ``topk`` 1, the seed switches (``index_share_for_mtp_iteration``,
  ``seed_dsa_topk_from_draft_extend``, ``dsa_seed_topk_width``) == the declared seed. A mismatch refuses
  (``DraftError``), never a capture of another shape.
* ``DraftRecorder``: installed on the LIVE entry owner (``DeepseekModelNextN`` instance: ``forward`` and its
  ``decoder.forward``, instance attributes, removed after), it sees every draft step the framework runs and reads,
  per call, the framework's own objects: the step kind (``fw_sglang_draft.draft_step_kind``), ``positions``,
  ``forward_batch.seq_lens`` / ``batch_size``, the h rows (``spec_info.hidden_states``), the seed the decoder
  actually got (its ``prev_topk_indices`` keyword), the extend's ``spec_info.num_accept_tokens`` /
  ``num_front_tokens`` / ``select_index`` and, after the forward, ``spec_info.dsa_seed_topk_capture``, the returned
  (post shared_head.norm) hidden and the decoder's (pre-norm) hidden. From these OBSERVED tensors (never from the
  task's declaration) it checks and records:

  - ``seq_lens_semantics`` (``fw_sglang_draft.observe_seq_lens_semantics`` / ``decode_seq_lens_candidates``) on EVERY
    draft step, one rule per phase (MKDRAFT5-1: always the record {draft_extend, draft_decode}; ca4: prefix_plus_q /
    chain_base), and per recorded row its ``chain_step`` (extend 0, decode j) for the judge's per-step check;
  - ``extend_rows_rule`` ``verify_rows`` against the captured positions: an extend's request r holds Q consecutive
    positions P_r .. P_r+Q-1, the chain's decode step j holds P_r + a_r - 1 + j (``mt_cases.draft_step_layout``);
  - ``recycle``: each decode step's h == the previous draft step's output at the selected rows (post / pre norm);
  - ``row_map``: each decode step's consumed seed rows == the extend's captured top-k at r * Q + a_r - 1, a_r the
    framework's ``num_accept_tokens`` (every chain step: ``chain_reuse`` every_decode_step);
  - the seed ``dtype`` and ``pad`` (the one negative value the consumed seeds hold), ``count_rule`` only from a
    ``count_probe`` measurement (the decode output with the seed's own count vs a count by position; none: refused);
  - per RECORDED step (the calls inside ``recorder.recording()``: the reference steps) the evidence
    ``hidden_distinct_rows`` / ``seed_distinct_rows`` / ``seed_rows_with_pad`` (``fw_sglang_draft.step_evidence``)
    plus the step's positions / seq_lens, matched 1:1 against ``facts/steps.json`` (phase, num_reqs, tokens,
    seq_lens) before they are merged in.

* ``capture_finalize(task, rank, ...)`` (rank 0, after ``facts_writer.write_capture_facts``): ``facts/draft.json`` =
  ``fw_sglang_draft.draft_facts`` (the live entry owner / worker / runners) + the recorder's observations + the
  ``observed`` block (how many steps were seen and how many each observation was checked on; the judge's facts check
  refuses a captured body without it: ``ut_gates.draft_observed_problems``) + the drafter vehicle map (``prune_checkpoint.prune(..., draft=True)`` result
  ``draft_layer`` {src, dst}: the live decoder's layer_id must be dst, the fact records src); and the evidence merged
  into ``facts/steps.json``. Anything missing or contradictory raises ``DraftError`` (the capture fails; no fact is
  defaulted).
* ``control_body(kind, env, bodies)``: the custom drafter control ``kind`` of ``bodies.DRAFT_CONTROL_BODIES``
  (``control_bodies_sglang.py``) as a context manager over ``env["layer"]`` (the same ``_bug(layer)`` body
  ``plan_controls.render_control`` renders into the control adapter).

NOT here (GPU work, next item): the generator that makes the vehicle's runners run draft cycles for the manifest's
cases and the replay harness of the rank protocol (``call`` / ``eager_cases`` / ...): the shim refuses them
(NotImplementedError), so ``mkut run`` stops at the capture instead of recording guessed steps. Imports nothing from
SGLang / torch at module level.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = "draft_capture_sglang.py"
VERSION = "1"
DRAFT_FACT = "draft.json"          # facts/draft.json
STEPS_FACT = "steps.json"          # facts/steps.json (written by facts_writer; the evidence is merged in)
KV_FACT = "kv.json"
EVIDENCE = ("hidden_distinct_rows", "seed_distinct_rows", "seed_rows_with_pad")
OBSERVED_KEY = "observed"
EXTEND_ROWS_RULE = "verify_rows"   # == mt_cases.EXTEND_ROWS_RULES[0] (checked against mt_cases_draft at finalize)
COUNT_RULE = "valid_entries"       # the decode attends the seed's own valid (non-pad) entries
# the drafter extras vendor_hooks adds to a drafter task's hooks/ (and this harness's identity stamp)
DRAFT_EXTRAS = ("probe_seq_draft.py", "control_bodies_sglang.py", "mt_cases_draft.py", "draft_capture_sglang.py",
                "draft_harness_sglang.py", "draft_replay_sglang.py")
FILES = ("fw_sglang_draft.py",) + DRAFT_EXTRAS
SEED_KW = "prev_topk_indices"      # the decoder keyword the entry owner passes the reused seed in (ca4)

# Internal SGLang names read HERE (beyond fw_sglang_draft.SGLANG_READS; tests/test_draft_capture_sglang.py resolves
# every one in the ca4 source tree).
SGLANG_READS = {
    "sglang.srt.models.deepseek_nextn": ["DeepseekModelNextN.forward", "DeepseekModelNextN.decoder",
                                         "DeepseekV3ForCausalLMNextN.model"],
    "sglang.srt.models.deepseek_v2": ["DeepseekV2DecoderLayer.forward", "DeepseekV2DecoderLayer.layer_id"],
    "sglang.srt.model_executor.forward_batch_info": ["ForwardBatch.seq_lens", "ForwardBatch.batch_size",
                                                     "ForwardBatch.spec_info"],
    "sglang.srt.speculative.eagle_info": [
        "EagleDraftInput.hidden_states", "EagleDraftInput.dsa_topk_indices",
        "EagleDraftExtendInput.hidden_states", "EagleDraftExtendInput.num_accept_tokens",
        "EagleDraftExtendInput.num_front_tokens", "EagleDraftExtendInput.select_index",
        "EagleDraftExtendInput.dsa_seed_topk_capture",
    ],
    "sglang.srt.speculative.eagle_worker_v2": [
        "EagleDraftWorker.draft_runner", "EagleDraftWorker.target_worker", "EagleDraftWorker.speculative_num_steps",
        "EagleDraftWorker.speculative_num_draft_tokens", "EagleDraftWorker.topk",
        "EagleDraftWorker.index_share_for_mtp_iteration", "EagleDraftWorker.seed_dsa_topk_from_draft_extend",
        "EagleDraftWorker.dsa_seed_topk_width",
    ],
    "sglang.srt.managers.tp_worker": ["TpModelWorker.model_runner"],
    "sglang.srt.model_executor.model_runner": ["ModelRunner.model", "ModelRunner.is_draft_worker"],
}


def _sibling(name):
    """``<name>.py`` next to this file, loaded once under a private key (never the harness's own instance)."""
    key = f"_dcs_{name}"
    path = os.path.join(HERE, f"{name}.py")
    m = sys.modules.get(key)
    if m is not None and os.path.realpath(getattr(m, "__file__", "") or "") == os.path.realpath(path):
        return m
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{SCRIPT}: {path} missing (vendor the drafter package: layer/tools/vendor_hooks.py "
                                "--fw sglang --task <drafter task>)")
    spec = importlib.util.spec_from_file_location(key, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return m


def fw():
    """``fw_sglang_draft`` (the readers) next to this file."""
    return _sibling("fw_sglang_draft")


def mt():
    """``mt_cases_draft`` (the judge's case model, vendored for a drafter task) next to this file."""
    m = _sibling("mt_cases_draft")
    if not hasattr(m, "draft_step_layout"):
        raise fw().DraftError(f"{SCRIPT}: mt_cases_draft.py has no drafter case model (draft_step_layout)")
    return m


def DraftError(*a):          # noqa: N802 -- the readers' refusal class (one class for the whole drafter capture)
    return fw().DraftError(*a)


def _ints(x):
    if x is None:
        return None
    if hasattr(x, "tolist"):
        x = x.tolist()
    return [int(v) for v in x]


def _draft_decl(meta):
    d = (((meta or {}).get("mt") or {}).get("draft"))
    if not isinstance(d, dict):
        raise DraftError("meta.mt.draft missing: not a drafter task (mk.mt/2)")
    return d


# ---------------------------------------------------------------------------------------------------------------
# before anything runs: the live draft worker against the declaration (mirror of fw_sglang_verify.check_worker)
# ---------------------------------------------------------------------------------------------------------------

def check_draft_worker(worker, meta):
    """Refuse (DraftError) a draft worker that does not run the task's declared drafter: its ``draft_runner`` not a
    draft runner, ``speculative_num_draft_tokens`` != meta.mt.draft.q_per_req, ``speculative_num_steps`` - 1 !=
    chain, ``topk`` != 1, ``index_share_for_mtp_iteration`` / ``seed_dsa_topk_from_draft_extend`` != the declared
    seed reuse, ``dsa_seed_topk_width`` != the declared width. Returns ``(nextn, draft_runner, target_runner)``: the
    live entry owner and the two runners the facts are read from."""
    F = fw()
    d = _draft_decl(meta)
    runner = F._req(worker, "draft_runner", "draft worker")
    if not bool(getattr(runner, "is_draft_worker", False)):
        raise DraftError("draft worker: draft_runner.is_draft_worker is not True")
    tw = F._req(worker, "target_worker", "draft worker")
    target = F._req(tw, "model_runner", "target worker")
    for name, want in (("speculative_num_draft_tokens", d.get("q_per_req")),
                       ("speculative_num_steps", None if d.get("chain") is None else int(d["chain"]) + 1),
                       ("topk", d.get("topk", 1))):
        got = F._req(worker, name, "draft worker")
        if isinstance(got, bool) or not isinstance(got, int) or got != want:
            raise DraftError(f"draft worker {name} {got!r} != the task's {want!r} (meta.mt.draft: q_per_req / chain + 1 "
                             "/ topk): the capture would record another drafter")
    seed = d.get("seed") if isinstance(d.get("seed"), dict) else {}
    share = bool(F._req(worker, "index_share_for_mtp_iteration", "draft worker"))
    from_ext = bool(F._req(worker, "seed_dsa_topk_from_draft_extend", "draft worker"))
    if share != bool(seed.get("reuse")) or (share and not from_ext):
        raise DraftError(f"draft worker seed share {share} / from draft extend {from_ext} != the declared seed reuse "
                         f"{seed.get('reuse')!r} (a chain whose step 0 runs the indexer is another shape)")
    if share:
        w = F._req(worker, "dsa_seed_topk_width", "draft worker")
        if w != seed.get("width"):
            raise DraftError(f"draft worker dsa_seed_topk_width {w!r} != the declared seed width {seed.get('width')!r}")
    nextn = entry_owner(runner)
    F.check_entry(nextn)
    return nextn, runner, target


def entry_owner(runner):
    """The live entry owner (``DeepseekModelNextN``) of a draft runner: ``runner.model.model``."""
    m = getattr(getattr(runner, "model", None), "model", None)
    if m is None or not all(hasattr(m, n) for n in ("enorm", "hnorm", "eh_proj", "decoder")):
        raise DraftError("draft runner.model.model is not an entry owner (enorm / hnorm / eh_proj / decoder)")
    return m


# ---------------------------------------------------------------------------------------------------------------
# the recorder (live; per draft step what the framework handed over and what it produced)
# ---------------------------------------------------------------------------------------------------------------

def _capturing():
    """True while the current CUDA stream is capturing a graph (no host read of a tensor is allowed then)."""
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    f = getattr(cuda, "is_current_stream_capturing", None)
    try:
        return bool(f()) if callable(f) and cuda.is_available() else False
    except Exception:  # noqa: BLE001
        return False


def _cpu(x):
    return None if x is None or not _is_t(x) else x.detach().to("cpu").clone()


def _first(t):
    """The returned hidden of the entry owner / decoder: a tensor, or the first element of a tuple."""
    if isinstance(t, (tuple, list)):
        return t[0] if t else None
    return t


class DraftRecorder:
    """Wraps the live entry owner ``nextn`` (instance ``forward`` + ``decoder.forward``; ``install`` / ``remove``)
    and checks / records every draft step the framework runs through it (module doc). ``Q`` / ``chain`` / ``reuse``
    / ``width`` come from ``check_draft_worker``'s worker (the live values), ``count_probe(call)`` (optional) measures
    the count rule on a decode step (returns ``COUNT_RULE`` or raises). Steps outside ``recording()`` are checked and
    counted but give no evidence row (they are not reference steps)."""

    def __init__(self, nextn, *, Q, chain, reuse, width=None, count_probe=None):
        self.nextn, self.Q, self.chain = nextn, int(Q), int(chain)
        self.reuse, self.width = bool(reuse), (None if width is None else int(width))
        self.count_probe = count_probe
        self.calls = []              # light per-call records (no tensors)
        self.rows = []               # evidence rows of the recorded calls, in order
        self.seen = {"seq_lens_semantics": set(), "recycle": set(), "seed_dtype": set(), "seed_pad": set(),
                     "count_rule": set()}
        self.checked = {k: 0 for k in ("seq_lens_semantics", "extend_rows_rule", "recycle", "row_map", "seed",
                                       "count_rule")}
        self._rec = False
        self._rec_phases = None
        self._rec_left = None
        self._installed = None
        self.graph_calls = 0         # calls seen under CUDA-graph capture (never read: no tensor touched there)
        self._cycle = None           # the open draft cycle: prefix, accept, select, capture, decode steps so far
        self._prev = None            # (post, pre) outputs of the previous draft step, cpu
        self._dec = None             # the decoder call of the running entry call
        self._keep_call = False      # keep the decoder call's inputs (count probe rerun)
        self.sem = {}                # per draft phase: the seq_lens semantics consistent with every step so far
        self.prefill_cycles = 0      # draft extends after a prefill (ForwardMode.EXTEND) seen: not reference cycles
        d0 = getattr(getattr(nextn, "decoder", None), "forward", None)
        self._d0 = d0

    # -- install ------------------------------------------------------------------------------------------------
    def install(self):
        if self._installed is not None:
            return self
        nx, dec = self.nextn, self.nextn.decoder
        had = ("forward" in vars(nx), "forward" in vars(dec))
        f0, d0 = nx.forward, dec.forward
        rec = self

        def _dec_fwd(*a, **k):
            call = None
            if rec._keep_call:                 # a decode step the count probe may rerun: its inputs, before the call
                call = (tuple(x.detach().clone() if _is_t(x) else x for x in a), dict(k))
            out = d0(*a, **k)
            rec._dec = {"seed": k.get(SEED_KW), "pre": _cpu(_tensor_of(_first(out))), "call": call}
            return out

        def _fwd(input_ids, positions, forward_batch, *a, **k):
            rec._dec = None
            if _capturing():                 # a CUDA-graph capture (ca4: after two eager warmups per shape)
                if rec._rec:
                    raise DraftError("a recorded draft step under CUDA-graph capture: the capture records eager "
                                     "steps only (run the reference generation eagerly)")
                rec.graph_calls += 1
                return f0(input_ids, positions, forward_batch, *a, **k)
            kind = fw().draft_step_kind(forward_batch)
            pre = rec._before(kind, positions, forward_batch) if kind else None
            pf = None if kind else rec._prefill_before(positions, forward_batch)
            rec._keep_call = bool(kind == fw().DRAFT_DECODE and rec.count_probe is not None and rec.reuse)
            try:
                out = f0(input_ids, positions, forward_batch, *a, **k)
            finally:
                rec._keep_call = False
            if kind:
                rec._after(kind, pre, forward_batch, out)
            elif pf is not None:
                rec._prefill_after(pf, forward_batch, out)
            return out

        nx.forward, dec.forward = _fwd, _dec_fwd
        self._installed = (had, f0, d0)
        return self

    def remove(self):
        if self._installed is None:
            return
        (hn, hd), f0, d0 = self._installed
        nx, dec = self.nextn, self.nextn.decoder
        if hn:
            nx.forward = f0
        else:
            del nx.forward
        if hd:
            dec.forward = d0
        else:
            del dec.forward
        self._installed = None

    @contextlib.contextmanager
    def recording(self, phases=None, limit=None):
        """Calls inside the block are reference steps (one evidence row each, in order); ``phases``: only calls of
        these draft phases, ``limit``: only the first ``limit`` of them (the others in the block are checked, not
        recorded)."""
        old, self._rec = (self._rec, self._rec_phases, self._rec_left), True
        self._rec_phases = None if phases is None else frozenset(phases)
        self._rec_left = None if limit is None else int(limit)
        try:
            yield self
        finally:
            self._rec, self._rec_phases, self._rec_left = old

    # -- per call -----------------------------------------------------------------------------------------------
    def _before(self, kind, positions, fb):
        si = getattr(fb, "spec_info", None)
        pos = _ints(positions)
        sl = _ints(getattr(fb, "seq_lens", None))
        if not pos or not sl:
            raise DraftError(f"{kind} step: positions / forward_batch.seq_lens unreadable")
        R = len(sl)
        bs = getattr(fb, "batch_size", None)
        if isinstance(bs, int) and not isinstance(bs, bool) and bs != R:
            raise DraftError(f"{kind} step: batch_size {bs} != {R} seq_lens")
        T = len(pos)
        h = getattr(si, "hidden_states", None)
        if h is None or int(h.shape[0]) < T:
            raise DraftError(f"{kind} step: spec_info.hidden_states {None if h is None else tuple(h.shape)} has no "
                             f"{T} rows")
        return {"kind": kind, "pos": pos, "sl": sl, "R": R, "T": T, "h": _cpu(h[:T])}

    def _after(self, kind, pre, fb, out):
        F = fw()
        si = fb.spec_info
        R, T, pos, sl = pre["R"], pre["T"], pre["pos"], pre["sl"]
        q = self.Q if kind == F.DRAFT_EXTEND else 1
        if T != R * q:
            raise DraftError(f"{kind} step: {T} rows != {R} requests x {q}")
        if kind == F.DRAFT_EXTEND:
            cand = {F.observe_seq_lens_semantics(pos, sl, q)}
        else:
            cy = self._cycle or {}
            base = [p + a for p, a in zip(cy.get("prefix") or [], cy.get("accept") or [])]
            cand = F.decode_seq_lens_candidates(pos, sl, base)
        prev = self.sem.get(kind)
        self.sem[kind] = set(cand) if prev is None else (prev & set(cand))
        if not self.sem[kind]:
            raise DraftError(f"{kind} step: seq_lens {sl[:4]} at positions {pos[:4]}: no single seq_lens semantics "
                             "holds on every step of this phase")
        self.checked["seq_lens_semantics"] += 1
        post = _cpu(_first(out))
        dec = self._dec or {}
        pre_n = dec.get("pre")
        seed = None
        if kind == F.DRAFT_EXTEND:
            self._extend(si, R, pos)
        else:
            seed = self._decode(fb, dec, R, pos, pre["h"])
        self._prev = (post, pre_n)
        ev = F.step_evidence(R, T, pre["h"], seed=seed[:R] if seed is not None else None,
                             pad=self._pad_of(None if seed is None else seed[:R]))
        # MKDRAFT5-1: the step's index in its chain (extend 0, decode j): the judge derives chain_base seq_lens from it
        cj = 0 if kind == F.DRAFT_EXTEND else int((self._cycle or {}).get("j") or 0)
        call = {"phase": kind, "num_reqs": R, "q_per_req": q, "tokens": T, "positions": pos, "seq_lens": sl,
                "chain_step": cj,
                "recorded": bool(self._rec and (self._rec_phases is None or kind in self._rec_phases)
                                 and (self._rec_left is None or self._rec_left > 0))}
        if call["recorded"] and self._rec_left is not None:
            self._rec_left -= 1
        self.calls.append(call)
        if call["recorded"]:
            self.rows.append(dict(call, **ev))

    def _prefill_before(self, positions, fb):
        """A draft extend after a prefill (ForwardMode.EXTEND with the draft extend input, its seed selected per
        request through ``dsa_seed_topk_select``): opens a NON-reference cycle (its chain is checked like any other,
        never recorded). None for any other non-draft call."""
        mode, si = getattr(fb, "forward_mode", None), getattr(fb, "spec_info", None)
        if si is None or not callable(getattr(mode, "is_extend", None)) or not mode.is_extend():
            return None
        if not hasattr(si, "dsa_seed_topk_select") or not callable(getattr(si, "is_draft_input", None)) \
                or not si.is_draft_input():
            return None
        sl = _ints(getattr(fb, "seq_lens", None))
        if self._rec:
            raise DraftError("a draft extend after a prefill inside recording(): not a reference step")
        return {"sl": sl, "R": len(sl or [])}

    def _prefill_after(self, pf, fb, out):
        si = fb.spec_info
        R, sl = pf["R"], pf["sl"]
        sel = _ints(getattr(si, "dsa_seed_topk_select", None))
        cap = getattr(si, "dsa_seed_topk_capture", None) if self.reuse else None
        if not sel or len(sel) != R or (self.reuse and (cap is None or int(cap.shape[0]) < R)):
            raise DraftError(f"draft extend after prefill: select {sel} / capture "
                             f"{None if cap is None else tuple(cap.shape)} for {R} requests")
        hp = _cpu(_first(out))[sel]
        capr = _cpu(cap[:R]) if self.reuse else None
        # chain positions L_r - 1 + j == P + a - 1 + j with P = L_r - 1, a = 1; the selected rows are the prompt's last.
        # MKDRAFT4 (ca4 observed, R 4 x 8192): the scheduler may admit the requests in several prefill batches; the
        # running batch then holds them in admission order: consecutive prefill extends (no decode between) form ONE
        # non-reference cycle, concatenated in that order.
        cy = self._cycle
        if cy is not None and cy.get("prefill") and cy.get("j") == 0:
            import torch
            pre = [x - 1 for x in sl]
            self._cycle = dict(cy, prefix=cy["prefix"] + pre, accept=cy["accept"] + [1] * R, R=cy["R"] + R,
                               capture=None if capr is None else torch.cat([cy["capture"], capr]))
            self._prev = (torch.cat([self._prev[0], hp]), None)
        else:
            self._cycle = {"prefix": [x - 1 for x in sl], "accept": [1] * R, "R": R, "j": 0, "capture": capr,
                           "prefill": True}
            self._prev = (hp, None)
            self.prefill_cycles += 1
        self._cycle["select"] = list(range(self._cycle["R"]))      # rows of the concatenated selected hidden

    def _pad_of(self, seed):
        if seed is None:
            return -1
        neg = {v for r in _rows(seed) for v in r if v < 0}
        if len(neg) > 1:
            raise DraftError(f"seed holds several negative values {sorted(neg)[:4]}: the pad is not one value")
        if neg:
            self.seen["seed_pad"].add(next(iter(neg)))
        return next(iter(neg)) if neg else -1

    def _extend(self, si, R, pos):
        Q = self.Q
        # kfix m4: both are read, never defaulted -- an absent attribute is another framework layout (SGLANG_READS)
        for k in ("num_front_tokens", "select_index"):
            if not hasattr(si, k):
                raise DraftError(f"draft extend spec_info has no {k} (another row layout than {EXTEND_ROWS_RULE}; "
                                 "never defaulted)")
        front = si.num_front_tokens
        if isinstance(front, bool) or not isinstance(front, int) or front != 0:
            raise DraftError(f"draft extend num_front_tokens {front!r}: not 0 (a windowed extend is another row "
                             "layout)")
        acc = _ints(getattr(si, "num_accept_tokens", None))
        if acc is None or len(acc) != R or any(not 1 <= a <= Q for a in acc):
            raise DraftError(f"draft extend num_accept_tokens {acc} (need {R} counts in 1..{Q})")
        prefix = [pos[r * Q] for r in range(R)]
        if pos != [p + j for p in prefix for j in range(Q)]:
            raise DraftError(f"draft extend positions {pos[:8]}: request rows are not P_r .. P_r+Q-1 (extend rows "
                             f"rule {EXTEND_ROWS_RULE})")
        self.checked["extend_rows_rule"] += 1
        sel = _ints(si.select_index)
        want = [r * Q + a - 1 for r, a in enumerate(acc)]
        # select_index None: the eager draft extend input of this framework carries none (the worker selects the rows
        # itself); the selected rows are then checked by observation (recycle at these rows on decode step 1, and
        # with seed reuse the row map on the consumed seed), never assumed. A value must be exactly these rows.
        if sel is not None and sel != want:
            raise DraftError(f"draft extend select_index {sel} != the last accepted rows {want}")
        cap = getattr(si, "dsa_seed_topk_capture", None) if self.reuse else None
        if self.reuse and (cap is None or int(cap.shape[0]) < R * Q):
            raise DraftError("draft extend of a seed-reusing drafter: spec_info.dsa_seed_topk_capture has no R x Q rows")
        self._cycle = {"prefix": prefix, "accept": acc, "select": want, "capture": _cpu(cap[:R * Q]) if self.reuse
                       else None, "j": 0, "R": R}

    def _decode(self, fb, dec, R, pos, h):
        F = fw()
        cy = self._cycle
        if cy is None or cy["R"] != R:
            raise DraftError(f"draft decode of {R} requests without its own cycle's draft extend before it")
        cy["j"] += 1
        j = cy["j"]
        if j > self.chain:
            raise DraftError(f"draft decode step {j} > chain {self.chain} after one extend")
        want = [p + a - 1 + j for p, a in zip(cy["prefix"], cy["accept"])]
        if pos != want:
            raise DraftError(f"draft decode step {j} positions {pos} != P_r + a_r - 1 + j {want} (extend rows rule "
                             f"{EXTEND_ROWS_RULE})")
        post, pre = self._prev if self._prev is not None else (None, None)
        if post is None:
            raise DraftError("draft decode: no previous draft step output to compare h with (recycle)")
        rows = cy["select"] if j == 1 else list(range(R))
        self.seen["recycle"].add(F.observe_recycle(h, post[rows], None if pre is None else pre[rows]))
        self.checked["recycle"] += 1
        if not self.reuse:
            if dec.get("seed") is not None:
                raise DraftError("draft decode got a seed (prev_topk_indices) but the worker does not reuse one")
            return None
        carried = _cpu(F.step_seed(fb, F.DRAFT_DECODE, R, self.width))
        given = dec.get("seed")
        if given is None:
            raise DraftError(f"draft decode: the decoder got no {SEED_KW} although the batch reuses the seed")
        seed = _cpu(given)
        if tuple(seed.shape[1:]) != (self.width,) or int(seed.shape[0]) < R:
            raise DraftError(f"draft decode: the decoder's seed {tuple(seed.shape)} != [>= {R}, {self.width}]")
        if _rows(seed[:R]) != _rows(carried[:R]):
            raise DraftError("draft decode: the seed the decoder got != spec_info.dsa_topk_indices (the carried seed)")
        if cy.get("prefill"):
            if _rows(seed[:R]) != _rows(cy["capture"][:R]):
                raise DraftError("draft decode after a prefill: the seed != the prefill extend's selected capture")
        else:
            self.seen["row_map"] = F.observe_row_map(cy["capture"], seed[:R], self.Q, cy["accept"], cy["select"])
            self.checked["row_map"] += 1
        self.seen["seed_dtype"].add(str(seed.dtype).replace("torch.", ""))
        self.checked["seed"] += 1
        if self.count_probe is not None and dec.get("call") is not None:
            neg = sorted({v for r in _rows(seed[:R]) for v in r if v < 0})
            if len(neg) == 1:
                got = self.count_probe({"positions": pos, "seed": given[:R].clone(), "R": R, "width": self.width,
                                        "pad": neg[0], "pre": None, "rerun": self._rerun(dec["call"], fb)})
                if got is not None:
                    self.seen["count_rule"].add(got)
                    self.checked["count_rule"] += 1
        return seed

    def _rerun(self, call, fb):
        """rerun(seed) -> the native decoder's hidden on this step with ``seed`` (a fresh residual stream and zero
        allocator; the framework's stream restored after; the step's own KV row is rewritten with the same value: a
        decode's latent write does not depend on the seed). Two reruns with the same seed give the probe's baseline."""
        a0, k0 = call
        d0 = self._installed[2] if self._installed else self._d0

        def rerun(seed):
            import torch
            from sglang.srt.layers.layer_boundary.residual import batch as RB
            a = [x.clone() if _is_t(x) else _fresh_alloc(x) for x in a0]
            k = dict(k0)
            k[SEED_KW] = seed
            keep = getattr(fb, "residual_stream", None)
            RB.start(fb)
            try:
                with torch.no_grad():
                    out = d0(*a, **k)
                    h = RB.complete_output(_first(out), fb)
                return _tensor_of(h).detach().clone()
            finally:
                fb.residual_stream = keep
        return rerun

    # -- results --------------------------------------------------------------------------------------------------
    def observed(self, kv_caches):
        """The ``observed`` argument of ``fw_sglang_draft.draft_facts`` (OBSERVED + OBSERVED_SEED keys) from what this
        recorder saw; DraftError when an observation is missing or ambiguous. ``kv_caches``: the cache records of the
        capture's facts/kv.json (what the capture's KV record saw)."""
        F = fw()
        ph = {c["phase"] for c in self.calls}
        if F.DRAFT_EXTEND not in ph or F.DRAFT_DECODE not in ph:
            raise DraftError(f"the capture ran draft steps of {sorted(ph)} only: every observation needs an extend "
                             "and its chain")
        out = {}
        v = self.seen["recycle"]
        if len(v) != 1:
            raise DraftError(f"recycle: observed {sorted(v)} (need exactly one value)")
        out["recycle"] = next(iter(v))
        per = {}
        for ph in (F.DRAFT_EXTEND, F.DRAFT_DECODE):
            c = self.sem.get(ph) or set()
            if len(c) != 1:
                raise DraftError(f"seq_lens_semantics of {ph}: consistent with {sorted(c)} (need exactly one)")
            per[ph] = next(iter(c))
        # MKDRAFT5-1: always the per-phase record {draft_extend, draft_decode} (the judge checks every recorded step
        # against its phase's rule; one value would hide which phase it was observed on)
        out["seq_lens_semantics"] = per
        out["extend_rows_rule"] = EXTEND_ROWS_RULE
        if not kv_caches:
            raise DraftError("kv_caches: the capture recorded no draft KV cache (facts/kv.json caches)")
        out["kv_caches"] = list(kv_caches)
        if self.reuse:
            for k in ("seed_dtype", "seed_pad"):
                v = self.seen[k]
                if len(v) != 1:
                    raise DraftError(f"{k}: observed {sorted(v)} on the consumed seeds (need exactly one; no pad: no "
                                     "step had a context below the seed width)")
                out[k] = next(iter(v))
            if not self.checked["row_map"]:
                raise DraftError("row_map: no decode step's seed was compared with its extend's capture")
            out["row_map"] = self.seen["row_map"]
            if len(self.seen["count_rule"]) != 1:
                raise DraftError(f"count_rule: measured {sorted(self.seen['count_rule'])} (no count_probe ran: the count "
                                 "rule is measured on the native decode, never assumed)")
            out["count_rule"] = next(iter(self.seen["count_rule"]))
        return out

    def observed_block(self):
        """``facts/draft.json`` ``observed``: steps seen (all / recorded per phase) and checks made per observation."""
        F = fw()
        rec = [c for c in self.calls if c["recorded"]]
        return {"draft_calls": len(self.calls), "graph_capture_calls": int(self.graph_calls),
                "extend_steps": sum(1 for c in rec if c["phase"] == F.DRAFT_EXTEND),
                "decode_steps": sum(1 for c in rec if c["phase"] == F.DRAFT_DECODE),
                "checked": dict(self.checked), "script": SCRIPT, "version": VERSION}


def _is_t(x):
    return hasattr(x, "detach") and hasattr(x, "shape")


def _tensor_of(x):
    """A tensor, or the value an SGLang owed output carries (``contribution.value`` / ``value``); None otherwise."""
    if x is None or _is_t(x):
        return x
    c = getattr(x, "contribution", None)
    v = getattr(c, "value", None) if c is not None else getattr(x, "value", None)
    return v if _is_t(v) else None


def _fresh_alloc(x):
    """A fresh copy of a bump allocator argument (``_buffer`` / ``_pointer``), anything else unchanged."""
    buf = getattr(x, "_buffer", None)
    if buf is not None and hasattr(x, "_pointer"):
        return type(x)(int(buf.shape[0]), buf.dtype, buf.device)
    return x


def _rows(x):
    if hasattr(x, "tolist"):
        x = x.tolist()
    return [tuple(r) if isinstance(r, (list, tuple)) else (r,) for r in x]


# ---------------------------------------------------------------------------------------------------------------
# finalize: facts/draft.json + the steps evidence (rank 0)
# ---------------------------------------------------------------------------------------------------------------

def vehicle_map(body, prune_result):
    """Map the live (vehicle) draft layer back to the checkpoint's: the vehicle renames the draft layer src -> dst
    (``prune_checkpoint.prune(..., draft=True)`` result ``draft_layer``); the live ``draft_layer_ids`` must be [dst].
    Records ``vehicle`` and ``hidden.vehicle_layers`` (the target prefix 0..dst-1 that produced h)."""
    dl = (prune_result or {}).get("draft_layer") if isinstance(prune_result, dict) else None
    if not isinstance(dl, dict) or not all(isinstance(dl.get(k), int) and not isinstance(dl.get(k), bool)
                                           for k in ("src", "dst")):
        raise DraftError(f"vehicle: the prune result has no draft_layer {{src, dst}} ({dl!r}): cut the vehicle with "
                         "prune_checkpoint --draft-vehicle")
    # MKDRAFT4 (ca4 observed): the NextN decoder is built as layer 0 of the draft runner (its own KV layer id); the
    # draft weights are read from the checkpoint names model.layers.<num_hidden_layers>: the vehicle maps when the
    # live draft config's num_hidden_layers is the renamed index dst (prune result num_hidden_layers == dst too)
    if body.get("target_num_hidden_layers") != dl["dst"] or prune_result.get("num_hidden_layers") != dl["dst"]:
        raise DraftError(f"vehicle: the live draft config num_hidden_layers {body.get('target_num_hidden_layers')} / "
                         f"the cut's {prune_result.get('num_hidden_layers')} != the renamed draft layer {dl['dst']}")
    live = body.get("draft_layer_ids")
    out = dict(body, draft_layer_ids=[int(dl["src"])], live_layer_ids=live)
    out["vehicle"] = {"draft_layer": {"src": int(dl["src"]), "dst": int(dl["dst"])},
                      "live_num_hidden_layers": body.get("target_num_hidden_layers")}
    out.pop("target_num_hidden_layers", None)
    out["hidden"] = dict(body.get("hidden") or {}, vehicle_layers=list(range(int(dl["dst"]))))
    return out


def merge_evidence(steps_body, rows):
    """``facts/steps.json`` with the recorder's evidence rows merged in, 1:1 by order; DraftError when the recorded
    steps are not the reference's (count, phase, num_reqs, tokens, seq_lens)."""
    steps = list((steps_body or {}).get("steps") or [])
    if len(steps) != len(rows):
        raise DraftError(f"{len(rows)} recorded draft steps != {len(steps)} reference steps (facts/steps.json)")
    out = []
    for s, r in zip(steps, rows):
        for k in ("phase", "num_reqs", "tokens"):
            if s.get(k) != r.get(k):
                raise DraftError(f"step {s.get('index')}: facts/steps.json {k} {s.get(k)!r} != the recorded "
                                 f"{r.get(k)!r}")
        if s.get("seq_lens") is not None and [int(x) for x in s["seq_lens"]] != r["seq_lens"]:
            raise DraftError(f"step {s.get('index')}: facts/steps.json seq_lens {s['seq_lens'][:4]} != the recorded "
                             f"{r['seq_lens'][:4]}")
        e = {k: r[k] for k in EVIDENCE + ("chain_step",) if k in r}
        out.append(dict(s, **e, positions=list(r["positions"]),
                        seq_lens=list(r["seq_lens"]) if s.get("seq_lens") is None else s["seq_lens"]))
    return dict(steps_body, steps=out)


def _read(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def kv_caches_of(task):
    """The cache records of ``facts/kv.json`` (the capture's own KV record)."""
    kv = _read(os.path.join(task, "facts", KV_FACT)) or {}
    return [{"key": c.get("key")} for c in kv.get("caches") or [] if isinstance(c, dict) and c.get("key")
            and c.get("status") != "no_cache"]


def capture_finalize(task, rank, recorder, worker, meta, prune_result=None):
    """Rank 0, after ``facts_writer.write_capture_facts``: write ``facts/draft.json`` (``draft_facts`` from the live
    objects + the recorder's observations + ``observed`` + the vehicle map) and merge the evidence into
    ``facts/steps.json``. Returns the written names (None on another rank). DraftError on anything missing."""
    if int(rank) != 0:
        return None
    F = fw()
    M = mt()
    if EXTEND_ROWS_RULE not in tuple(getattr(M, "EXTEND_ROWS_RULES", ())):
        raise DraftError(f"the case model builds {getattr(M, 'EXTEND_ROWS_RULES', ())}, not {EXTEND_ROWS_RULE}")
    task = os.path.abspath(task)
    nextn, runner, target = check_draft_worker(worker, meta)
    obs = recorder.observed(kv_caches_of(task))
    body = F.draft_facts(nextn, worker, runner, target, meta=meta, observed=obs)
    if prune_result is not None:
        body = vehicle_map(body, prune_result)
    body[OBSERVED_KEY] = recorder.observed_block()
    steps = merge_evidence(_read(os.path.join(task, "facts", STEPS_FACT)), recorder.rows)
    _write(os.path.join(task, "facts", STEPS_FACT), steps)
    _write(os.path.join(task, "facts", DRAFT_FACT), body)
    return [DRAFT_FACT, STEPS_FACT]


def prune_vehicle(model, k, cache_dir, **kw):
    """The drafter vehicle (``tools/prune_checkpoint.py`` vendored next to this file: ``prune(model, k, cache_dir,
    draft=True)``); its result JSON carries ``draft_layer`` {src, dst} (``vehicle_map``)."""
    try:
        pc = _sibling("prune_checkpoint")
    except FileNotFoundError as exc:
        raise DraftError(f"no prune_checkpoint.py in hooks/ ({exc}): layer/tools/prune_select.py --vendor")
    try:
        return pc.prune(model, k, cache_dir, draft=True, **kw)
    except TypeError as exc:
        raise DraftError(f"prune_checkpoint.prune has no drafter vehicle cut (draft=True): {exc}")


# ---------------------------------------------------------------------------------------------------------------
# custom control bodies (control_bodies_sglang.DRAFT_CONTROL_BODIES) as context managers
# ---------------------------------------------------------------------------------------------------------------

def control_body(kind, env, bodies=None):
    """Context manager of the custom drafter control ``kind`` over ``env["layer"]`` (the entry owner): the body of
    ``bodies.DRAFT_CONTROL_BODIES[kind]`` (default: ``control_bodies_sglang.py`` next to this file), exactly the
    ``_bug(layer)`` ``plan_controls.render_control`` renders. RuntimeError for another kind / no layer."""
    B = bodies if bodies is not None else _sibling("control_bodies_sglang")
    table = getattr(B, "DRAFT_CONTROL_BODIES", None) or {}
    if kind not in table:
        raise RuntimeError(f"control_body: no custom drafter control {kind!r} (DRAFT_CONTROL_BODIES: {sorted(table)})")
    layer = (env or {}).get("layer")
    if layer is None:
        raise RuntimeError(f"control_body {kind}: env['layer'] (the entry owner) missing")
    import torch
    ns = {"contextlib": contextlib, "torch": torch}
    src = "@contextlib.contextmanager\ndef _bug(layer):\n" + table[kind]
    exec(compile(src, f"<draft control {kind}>", "exec"), ns)       # noqa: S102 -- the shipped body text
    return ns["_bug"](layer)


# ---------------------------------------------------------------------------------------------------------------
# identity (write_cases.py generator.sglang_draft; the reference key changes with these files)
# ---------------------------------------------------------------------------------------------------------------

def _sha_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def identity(src_dir=HERE):
    """``generator.sglang_draft``: this harness's version and the sha256 of the drafter files (``FILES``); a missing
    file is refused (FileNotFoundError: the drafter package is incomplete)."""
    miss = [f for f in FILES if not os.path.isfile(os.path.join(src_dir, f))]
    if miss:
        raise FileNotFoundError(f"{src_dir} lacks the drafter files {miss} (vendor_hooks.py --fw sglang --task <drafter "
                                "task> writes them)")
    return {"script": SCRIPT, "version": VERSION, "files": {f: _sha_file(os.path.join(src_dir, f)) for f in FILES}}


def identity_problems(task, man):
    """Why ``<task>/hooks`` is not the drafter package ``man`` (cases.json) was generated with ([] = it is)."""
    want = ((man or {}).get("generator") or {}).get("sglang_draft")
    if not isinstance(want, dict):
        return ["cases.json generator.sglang_draft missing (write_cases.py stamps a drafter task's harness files)"]
    try:
        got = identity(os.path.join(task, "hooks"))
    except FileNotFoundError as exc:
        return [str(exc)]
    return [] if got == want else [f"hooks/ drafter files differ from generator.sglang_draft (re-run write_cases.py "
                                   f"after editing them): {sorted(f for f in FILES if got['files'].get(f) != (want.get('files') or {}).get(f))}"]
