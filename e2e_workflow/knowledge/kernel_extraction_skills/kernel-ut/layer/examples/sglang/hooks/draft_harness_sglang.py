# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa; container w3-glm53, the first drafter target GLM-5.3 NextN).
"""EXAMPLE, NOT A DEPENDENCY (MKDRAFT3 G3, finished on GPU by MKDRAFT4): the drafter GENERATOR + PROBE-ENV driver
(the shim's ``HARNESS``), WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa). Vendored into a drafter task's
``hooks/`` with the other drafter extras (``layer/tools/vendor_hooks.py --fw sglang --task T``).

* ``vehicle(meta, cache)``: the drafter cut, ``hooks/prune_checkpoint.prune(model, P, cache, draft=True)`` (G1),
  P = ``draft_keep(config)``. MKDRAFT4: SGLang ca4 loads it (layer P read as the NextN draft); the draft model's 36
  parameters / buffers are byte-identical to the same draft served from the original checkpoint.
* ``engine_kwargs(meta, vehicle_dir)``: the deployed engine from ``meta.regime.serve_flags`` plus the deployment
  record ``meta.regime.engine`` (deploy_meta.py; must agree with the flags); refused unless the speculative flags give
  the task's Q / chain / topk 1.
* ``capture_plan(meta, man)`` (pure): per (case, seed) the draft cycles and which sub-steps are reference steps.
* GENERATOR (MKDRAFT4, run on GPU over the whole T07D plan): ``build_scheduler`` runs SGLang's OWN ``Scheduler``
  (non-overlap) in the rank process; ``run_plan`` drives ``event_loop_normal``'s body per plan entry (a warm pass,
  then the recorded pass); ``VerifySteer`` makes the target verify accept the planned a_r (the only intervention: the
  verify logits). Every batch field (``BATCH_READS``) is live scheduler state; nothing is hand-built.
* ``count_probe``: the count rule MEASURED by rerunning the native decoder with one extra valid seed entry beyond
  the by-position count.
* probe env (``ProbeEnv``) and the probe hand-over (``draft_seed``, ``draft_bind``) on ``ARGS_LAYOUT``: pure, tested.

MKDRAFT5: the reference record and the replay of the rank protocol live in ``draft_replay_sglang.py`` (it re-runs
``run_plan`` for the batch structure); ``setup`` without a recorder, ``call``, ``call_native``, ``draft_carry`` and
``probe_live`` here stay ``Unverified`` (the probe's live pools are NOT written: the probe builds sub-steps the record
does not hold). ``DRIVES``: variant_grid, num_reqs (GPU evidence noted there). Imports nothing from SGLang / torch at module level.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = "draft_harness_sglang.py"
VERSION = "1"
# MKDRAFT5 (GPU evidence: a variant of T07D with num_reqs [2], context 1024 only -- a grid and an R the task was never
# frozen with -- captured from its own cases.json / meta.mt.draft and replayed bit for bit, 14/14 steps, eager +
# graph, draft5/explore/T07Dv): the generator builds its plan from the task files (variant_grid) and runs any R the
# server admits (num_reqs). NOT driven: extend_as_deployed (the replay feeds a decode step the RECORDED extend's seed,
# never the candidate's), q_per_req / chain / seed_* (the engine is the serve flags; a variant Q / chain is refused),
# context (the deployment record's context_length bounds the prompts), capture_first.
DRIVES = ("variant_grid", "num_reqs")
# the step args of a drafter probe / replay call: (a, kw, kv), a = [input_embeds, hidden_prev, positions, seed_topk]
# (family sglang_dsa_draft call.args order), kw = {"forward_batch": the draft ForwardBatch}, kv = the sequence's KV
ARGS_LAYOUT = ("input_embeds", "hidden_prev", "positions", "seed_topk")
FB_KW = "forward_batch"
# Fields of the ScheduleBatch / GenerationBatchResult the ca4 draft worker reads in _draft_extend_for_decode / draft and
# the eagle_worker_common helpers they hand the batch to (depth 1; tests/test_draft_harness_sglang.py derives them
# from the source). What ForwardBatch.init_new then reads of the batch it builds is NOT listed (deeper).
BATCH_READS = {
    "EagleDraftWorker._draft_extend_for_decode": {
        "batch": ("sampling_info", "seq_lens"),
        "batch_result": ("accept_lens", "logits_output", "new_seq_lens", "next_draft_input", "next_token_ids",
                         "prepared_draft_extend_inputs")},
    "EagleDraftWorker.draft": {"batch": ("spec_info",)},
    "prepare_for_draft_extend": {
        "batch": ("extend_lens", "extend_num_tokens", "forward_mode", "input_ids", "model_config",
                  "multimodal_inputs", "out_cache_loc", "prefix_lens", "seq_lens", "seq_lens_cpu", "spec_info")},
    "prepare_for_draft": {
        "batch": ("device", "forward_mode", "multimodal_inputs", "out_cache_loc", "req_pool_indices", "seq_lens",
                  "seq_lens_cpu", "token_to_kv_pool_allocator")},
}

SGLANG_READS = {
    "sglang.srt.speculative.eagle_worker_v2": ["EagleDraftWorker.__init__", "EagleDraftWorker._draft_extend_for_decode",
                                               "EagleDraftWorker.draft"],
    "sglang.srt.speculative.eagle_worker_common": ["prepare_for_draft_extend", "prepare_for_draft"],
}


class Unverified(NotImplementedError):
    """A harness piece whose framework behaviour only a GPU run can settle (the message says what is unknown)."""


def _sibling(name):
    key = f"_dhs_{name}"
    path = os.path.join(HERE, f"{name}.py")
    m = sys.modules.get(key)
    if m is not None and os.path.realpath(getattr(m, "__file__", "") or "") == os.path.realpath(path):
        return m
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{SCRIPT}: {path} missing (vendor_hooks.py --fw sglang --task <drafter task>; "
                                "prune_select.py --vendor for prune_checkpoint.py)")
    spec = importlib.util.spec_from_file_location(key, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m
    spec.loader.exec_module(m)
    return m


def mt():
    return _sibling("mt_cases_draft")


def dc():
    return _sibling("draft_capture_sglang")


def DraftError(*a):          # noqa: N802
    return dc().fw().DraftError(*a)


def _draft(meta):
    d = ((meta or {}).get("mt") or {}).get("draft")
    if not isinstance(d, dict):
        raise DraftError("meta.mt.draft missing (a drafter task, mk.mt/2)")
    return d


# ---------------------------------------------------------------------------------------------------------------
# vehicle + engine
# ---------------------------------------------------------------------------------------------------------------

def vehicle(meta, cache_dir, model=None):
    """The drafter vehicle of the task's checkpoint (G1 ``prune(..., draft=True)``, P = ``draft_keep``): the prune
    result (``model_dir``, ``num_hidden_layers``, ``draft_layer`` {src, dst})."""
    model = model or (meta or {}).get("model_path")
    if not model or not os.path.isfile(os.path.join(model, "config.json")):
        raise DraftError(f"vehicle: no checkpoint config at {model!r} (meta.model_path)")
    pc = _sibling("prune_checkpoint")
    if not callable(getattr(pc, "draft_keep", None)):
        raise DraftError("hooks/prune_checkpoint.py has no drafter cut (draft_keep): prune_select.py --vendor a G1 cut")
    with open(os.path.join(model, "config.json")) as fh:
        p = int(pc.draft_keep(json.load(fh)))
    with open(os.devnull, "w") as log:
        info = dc().prune_vehicle(model, p, cache_dir, log=log)
    dl = info.get("draft_layer") if isinstance(info, dict) else None
    if not isinstance(dl, dict) or dl.get("dst") != p or info.get("num_hidden_layers") != p:
        raise DraftError(f"vehicle: the cut gave {info!r}, not the draft layer renamed to P = {p}")
    return info


def engine_kwargs(meta, vehicle_dir, *, parse=None):
    """The deployed engine (``meta.regime.serve_flags`` through ``fw_sglang.sglang_engine_kwargs``, or ``parse``) on the
    vehicle; refused unless the serve flags' speculative settings are the task's draft (Q, chain = num_steps - 1,
    topk 1, the algorithm)."""
    M, d = mt(), _draft(meta)
    flags = list(((meta or {}).get("regime") or {}).get("serve_flags") or [])
    sp = M.speculative_of(flags, ((meta or {}).get("regime") or {}).get("env"))
    if not sp:
        raise DraftError("serve flags enable no speculative decoding: the deployed draft cannot be served")
    f = M._flag_values(flags)
    steps = f.get("speculative-num-steps")
    want = {"Q": d.get("q_per_req"), "chain": d.get("chain"), "topk": 1, "algorithm": str(d.get("algorithm") or "")}
    got = {"Q": sp.get("num_draft_tokens"), "chain": (int(steps) - 1) if steps else None, "topk": sp.get("topk"),
           "algorithm": str(sp.get("algorithm") or "")}
    if {k: got[k] for k in want} != want or got["algorithm"].upper() != want["algorithm"].upper():
        raise DraftError(f"serve flags speculative {got} != meta.mt.draft {want}")
    if parse is None:
        parse = _sibling("fw_sglang").sglang_engine_kwargs
    eng, unknown = parse(flags, vehicle_dir)
    if unknown:
        raise DraftError(f"serve flags the installed SGLang does not know: {unknown}")
    eng = dict(eng)
    # MKDRAFT5: the deployment record deploy_meta.py wrote (meta.regime.engine: the serve flags + the harness keys
    # every target harness runs with, e.g. context_length = the prefix maximum) when present, as the target harnesses
    # do; it must agree with the serve flags on every key both name (else the record is stale: re-run deploy_meta.py)
    rec = ((meta or {}).get("regime") or {}).get("engine")
    if isinstance(rec, dict) and rec:
        diff = sorted(k for k in eng if k in rec and rec[k] != eng[k])
        if diff:
            raise DraftError(f"meta.regime.engine disagrees with the serve flags on {diff} (a stale deployment record: "
                             "re-run tools/deploy_meta.py)")
        eng = dict(rec, **eng)
    eng["model_path"] = vehicle_dir
    for k in ("speculative_draft_model_path",):          # NextN: the draft is the vehicle's own layer P
        if eng.get(k) not in (None, vehicle_dir):
            raise DraftError(f"{k} {eng[k]!r}: a separate draft checkpoint is not this vehicle's NextN layer")
    return eng


# ---------------------------------------------------------------------------------------------------------------
# the capture plan (pure)
# ---------------------------------------------------------------------------------------------------------------

def capture_plan(meta, man):
    """[{sig, seed, phase, R, Q, ctx_list, steps, cycles: [{prefix, accept, pattern, subs, record}]}] in reference order
    (``prefix_live.manifest_cases``). ``record``: indices into ``subs`` that are reference steps."""
    M, d = mt(), _draft(meta)
    Q, chain = int(d["q_per_req"]), int(d["chain"])
    pats = list(d.get("accept_patterns") or [])
    if not pats:
        raise DraftError("meta.mt.draft.accept_patterns empty")
    out = []
    seed0 = int((man or {}).get("seed", 0))
    for c in (man or {}).get("layer_cases") or []:
        s = M.case_shape(c)
        if s["phase"] not in M.DRAFT_PHASES:
            raise DraftError(f"case {c.get('sig')}: phase {s['phase']!r} in a drafter manifest")
        n = int(c["steps"])
        R, cl = s["R"], [int(x) for x in s["ctx_list"]]
        ncyc = n if s["phase"] == M.DRAFT_EXTEND else math.ceil(n / chain)
        for seed in [int(x) for x in (c.get("seeds") or [seed0])]:
            cycles, pre, left = [], list(cl), n
            for k in range(ncyc):
                pat = pats[k % len(pats)]
                acc = M.accept_of(pat, R, Q)
                lay = M.draft_step_layout(cl, Q, chain, pre, acc)
                if s["phase"] == M.DRAFT_EXTEND:
                    rec = [0]
                else:
                    rec = list(range(1, 1 + min(chain, left)))
                left -= len(rec)
                cycles.append({"prefix": list(pre), "accept": acc, "pattern": pat, "subs": lay["subs"],
                               "record": rec})
                pre = lay["next_prefix"]
            out.append({"sig": c["sig"], "seed": seed, "phase": s["phase"], "R": R, "Q": s["Q"], "ctx_list": cl,
                        "steps": n, "cycles": cycles})
    return out


def recorded_subs(entry):
    """The reference sub-steps of one plan entry, in order."""
    return [cy["subs"][i] for cy in entry["cycles"] for i in cy["record"]]


def ref_index(plan):
    """``ref["mk_cases"]`` of the plan (one entry per (case, seed), contiguous steps)."""
    out, k = [], 0
    for e in plan:
        T = e["R"] * e["Q"]
        out.append({"sig": e["sig"], "phase": e["phase"], "R": e["R"], "Q": e["Q"], "T": T, "ctx_list": e["ctx_list"],
                    "seed": e["seed"], "first_step": k, "steps": e["steps"]})
        k += e["steps"]
    return out


def tokens_needed(entry):
    """Tokens request r needs (prefix of the last cycle + its Q rows): the pool / token stream size."""
    last = entry["cycles"][-1]
    return [p + entry["Q"] for p in last["prefix"]]


# ---------------------------------------------------------------------------------------------------------------
# the generator (GPU): SGLang's own Scheduler in this rank, the target verify steered to the planned accept counts
# ---------------------------------------------------------------------------------------------------------------
# MKDRAFT4 (first GPU run, ca4, explore x1e): every batch field the draft worker reads (BATCH_READS) is LIVE scheduler
# state -- this generator builds none of them. It runs SGLang's own ``Scheduler`` (non-overlap) in this rank process:
# requests through ``handle_generate_request``, ``get_next_batch_to_run`` / ``run_batch`` / ``process_batch_result``
# exactly as ``Scheduler.event_loop_normal``. The ONE intervention (besides the observing recorder) is
# ``VerifySteer``: the target verify's next-token logits are replaced so SGLang's own ``eagle_sample`` accepts the
# planned a_r (rows j < a_r - 1 predict draft token j + 1; row a_r - 1 keeps the target's own argmax unless it equals
# the next draft token). Hidden states, KV, select rows, seeds, seq_lens and positions are SGLang's. Observed order of
# one decode iteration (ca4): the draft chain of the previous extend, the target verify, the draft extend
# (DRAFT_EXTEND_V2) of the verify rows. The first decode iteration's chain follows the draft extend after the prefill
# (ForwardMode.EXTEND, its seed already selected per request): not a planned cycle, never recorded. The first
# DRAFT_EXTEND_V2 of a request prefilled with L tokens holds positions L .. L+Q-1 (cycle prefix P_1 = L).

def ready():
    """Nothing the capture needs is unwritten any more (kept for the shim's call order)."""
    return True


def server_args(engine, world, tokens, req_rows, *, fw=None):
    """The generator's ``ServerArgs``: the deployed engine (``engine_kwargs``) on the vehicle, eager
    (``fw_sglang.eager_kwargs``), no warmup, the non-overlap scheduler (the synchronous spec-v2 path), the pool sized for
    ``tokens`` / ``req_rows``."""
    from sglang.srt.server_args import ServerArgs
    F = fw or _sibling("fw_sglang")
    fields = F.server_args_field_set(ServerArgs)
    harness = dict(model_path=engine["model_path"], tp_size=world, load_format="auto", **F.eager_kwargs(fields))
    harness.update(skip_server_warmup=True, disable_overlap_schedule=True, max_total_tokens=int(tokens),
                   max_running_requests=int(req_rows))
    kw, dropped = F.server_args_kwargs(fields, engine, harness)
    if dropped:
        print(f"[draft_harness_sglang] engine keys that are not ServerArgs fields, not passed: {dropped}",
              file=sys.stderr)
    return ServerArgs(**kw)


def build_scheduler(engine, rank, world, local, tokens, req_rows, *, fw=None):
    """SGLang's own ``Scheduler`` of this TP rank (``runtime_context.publish`` as ``run_scheduler_process`` does; the
    distributed port = ``MASTER_PORT``, the same on every rank); its outbound sockets replaced by a sink (no
    detokenizer in this process). Returns the scheduler (``sched.draft_worker``: the spec worker,
    ``._draft_worker``: SGLang's ``EagleDraftWorker``)."""
    sa = server_args(engine, world, tokens, req_rows, fw=fw)
    from sglang.srt.runtime_context import publish, SpawnRanks
    publish(sa, role="scheduler", ranks=SpawnRanks(world_rank=int(rank), dp_rank=None, gpu_id=int(local)))
    from sglang.srt.server_args import PortArgs
    from sglang.srt.managers.scheduler import Scheduler
    pa = PortArgs.init_new(sa)
    pa.nccl_port = int(os.environ["MASTER_PORT"])
    sched = Scheduler(sa, pa)
    for name in ("send_to_detokenizer", "send_to_tokenizer"):
        if hasattr(sched, name):
            setattr(sched, name, _Sink())
    sw = getattr(sched, "draft_worker", None)
    if getattr(sw, "_draft_worker", None) is None:
        raise DraftError(f"the scheduler built no draft worker ({type(sw).__name__}): speculative flags not served")
    return sched


class _Sink:
    def send_output(self, *a, **k):
        return None

    def send_pyobj(self, *a, **k):
        return None


class VerifySteer:
    """Wraps the target worker's ``forward_batch_generation``: on a verify call (``is_verify=True``) with an
    ``accept`` list set, the next-token logits are made one-hot so SGLang's greedy ``eagle_sample`` accepts a_r rows of
    request r (``accept`` cycles over the requests). ``calls`` records (R, accept) per steered verify."""

    def __init__(self, target_worker, Q):
        self.tw, self.Q, self.accept, self.calls = target_worker, int(Q), None, []
        self._orig = target_worker.forward_batch_generation
        target_worker.forward_batch_generation = self._gen

    def remove(self):
        self.tw.forward_batch_generation = self._orig

    def _gen(self, *a, **k):
        out = self._orig(*a, **k)
        if k.get("is_verify") and self.accept is not None:
            fb = k["forward_batch"]
            lo = out.logits_output.next_token_logits
            Q = self.Q
            dt = fb.input_ids.view(-1, Q)
            R = int(dt.shape[0])
            am = lo.argmax(-1).view(R, Q)
            acc = [int(self.accept[r % len(self.accept)]) for r in range(R)]
            for r, a_r in enumerate(acc):
                if not 1 <= a_r <= Q:
                    raise DraftError(f"steer: accept {a_r} outside 1..{Q}")
                for j in range(a_r):
                    if j < a_r - 1:
                        tok = int(dt[r, j + 1])
                    else:
                        tok = int(am[r, j])
                        if j + 1 < Q and tok == int(dt[r, j + 1]):
                            tok = (tok + 1) % int(lo.shape[-1])
                    row = lo[r * Q + j]
                    row.fill_(-1e4)
                    row[tok] = 1e4
            self.calls.append((R, acc))
        return out


def _requests(sched, entry, man, vocab, model_dir, tag):
    """R requests of one plan entry: request r a prompt of ctx_list[r] tokens (``prefix_live.token_ids`` of the
    manifest's token source, seed = the entry's), greedy, max_new_tokens = exactly the tokens the planned iterations
    produce (1 from the prefill + a_k per decode iteration), so the request finishes after its last iteration."""
    import array
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams
    pl = _sibling("prefix_live")
    src = dict(((man or {}).get("inputs") or {}).get("tokens") or {"kind": "random_ids"})
    cl = [int(c) for c in entry["ctx_list"]]
    toks = pl.token_ids(src, entry["seed"], entry["R"], max(cl), vocab=vocab, model_dir=model_dir)
    rids = []
    for r in range(entry["R"]):
        acc = [cy["accept"][r] for cy in entry["cycles"]] + [1]       # + the iteration that runs the last chain
        sp = SamplingParams(temperature=0.0, max_new_tokens=1 + sum(acc), ignore_eos=True)
        sp.normalize(None)
        sp.verify(vocab)
        rid = f"mk_draft_{tag}_{r}"
        sched.handle_generate_request(TokenizedGenerateReqInput(
            rid=rid, input_text=None, input_ids=array.array("q", toks[r, :cl[r]].tolist()), input_embeds=None,
            mm_inputs=None, token_type_ids=None, sampling_params=sp, return_logprob=False, logprob_start_len=-1,
            top_logprobs_num=0, token_ids_logprob=None, stream=False))
        rids.append(rid)
    return rids


def _step(sched):
    """One ``event_loop_normal`` iteration without the socket intake; the batch run (None when idle)."""
    plan = sched.get_next_batch_to_run(running_batch=sched.running_batch, last_batch=sched.last_batch)
    sched.running_batch = plan.running_batch
    b = plan.batch_to_run
    if b is not None:
        res = sched.run_batch(b)
        sched.process_batch_result(b, res)
    sched.last_batch = b
    return b


def run_plan(sched, plan, recorder, man, *, model_dir=None, log=None):
    """Every plan entry through the scheduler: prefill (not recorded), then decode iteration k = 1..ncyc+1 steered to
    cycle k's accept; iteration k records cycle k's extend (an extend entry) or cycle k-1's chain sub-steps (a decode
    entry). Each recorded step is checked against the plan sub-step (phase, positions, rows): DraftError on any
    difference. Returns the number of recorded steps (== the plan's reference steps)."""
    import torch
    log = log or (lambda s: print(f"[draft_harness_sglang] {s}", flush=True))
    M = mt()
    sw = sched.draft_worker
    dw = sw._draft_worker
    steer = VerifySteer(sw._target_worker, dw.speculative_num_draft_tokens)
    vocab = sw._target_worker.model_config.vocab_size
    try:
        for n_e, e in enumerate(plan):
            for warm in (True, False):
                rids = set(_requests(sched, e, man, vocab, model_dir, f"{n_e}{'w' if warm else ''}"))
                _prefill(sched, e, rids, steer)
                if warm:     # MKDRAFT4: the first decode iteration of a shape is not reproducible run to run (x2a
                    _drain(sched, e, rids, steer)     # vs x2c): every entry runs once unrecorded first
                    continue
                _iterations(sched, e, rids, steer, recorder, M)
                _drain(sched, e, rids, steer)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            log(f"entry {e['sig']} seed {e['seed']}: {len(e['cycles'])} cycles, {e['steps']} steps recorded")
    finally:
        steer.remove()
    n = sum(e["steps"] for e in plan)
    if len(recorder.rows) != n:
        raise DraftError(f"recorded {len(recorder.rows)} draft steps != the plan's {n} reference steps")
    return n


def _prefill(sched, e, rids, steer):
    """Prefill batches (chunked or not) until every request of the entry was prefilled and no chunk is pending; a
    decode batch before that is refused."""
    steer.accept = None
    done = set()
    while True:
        b = _step(sched)
        if b is None:
            raise DraftError(f"entry {e['sig']}: the scheduler went idle during the prefill")
        if b.forward_mode.is_decode():
            raise DraftError(f"entry {e['sig']}: a decode iteration ran before the prefill finished")
        done |= {r.rid for r in b.reqs if r.rid in rids}
        if done >= rids and getattr(sched, "chunked_req", None) is None:
            return


def _drain(sched, e, rids, steer):
    """Decode iterations (steered to accept 1) until the entry's requests finished (they produce exactly their
    planned tokens: the recorded pass needs none here; the warm pass runs its whole plan)."""
    acc = [cy["accept"] for cy in e["cycles"]] + [[1] * e["R"]]
    for k in range(len(acc) + 4):
        if not _alive(sched, rids):
            return
        steer.accept = acc[k] if k < len(acc) else [1] * e["R"]
        _step(sched)
    if _alive(sched, rids):
        raise DraftError(f"entry {e['sig']}: its requests did not finish after the planned iterations")


def _alive(sched, rids):
    """True while a request of the entry is in the running / last batch and not finished (``Req.finished()``)."""
    for bt in (sched.running_batch, sched.last_batch):
        for r in (getattr(bt, "reqs", None) or []):
            if r.rid in rids and not r.finished():
                return True
    return False


def _iterations(sched, e, rids, steer, recorder, M):
    """Decode iteration k = 1..ncyc+1 of the recorded pass (module doc of run_plan)."""
    ncyc = len(e["cycles"])
    for k in range(1, ncyc + 2):
        steer.accept = e["cycles"][k - 1]["accept"] if k <= ncyc else [1] * e["R"]
        if e["phase"] == M.DRAFT_EXTEND:
            rec = dict(phases={M.DRAFT_EXTEND}, limit=1) if k <= ncyc else None
            want = [e["cycles"][k - 1]["subs"][0]] if k <= ncyc else []
        else:
            cy = e["cycles"][k - 2] if k >= 2 else None
            rec = dict(phases={M.DRAFT_DECODE}, limit=len(cy["record"])) if cy else None
            want = [cy["subs"][i] for i in cy["record"]] if cy else []
        n0 = len(recorder.rows)
        with (recorder.recording(**rec) if rec else _null()):
            b = _step(sched)
        if b is None or not b.forward_mode.is_decode() or {r.rid for r in b.reqs} != rids:
            raise DraftError(f"entry {e['sig']} iteration {k}: not the entry's decode batch "
                             f"({None if b is None else b.forward_mode})")
        got = recorder.rows[n0:]
        if len(got) != len(want):
            raise DraftError(f"entry {e['sig']} iteration {k}: recorded {len(got)} steps != planned {len(want)}")
        for g, w in zip(got, want):
            if g["phase"] != w["phase"] or g["positions"] != w["positions"] or g["num_reqs"] != w["R"]:
                raise DraftError(f"entry {e['sig']} iteration {k}: recorded {g['phase']} positions "
                                 f"{g['positions'][:8]} != planned {w['phase']} {w['positions'][:8]}")


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def count_probe(info):
    """The count rule, MEASURED on a native draft decode (``DraftRecorder`` calls it after the real decoder call with
    ``info`` = {positions, seed [R, W] (the consumed rows), R, width, pad, rerun(seed) -> the native decoder's hidden
    (residual completed) on the same step with that seed}). Requests whose position
    + 1 < W and whose seed slot ``pos + 1`` is the pad get that slot set to the request's first seed entry (a
    duplicated valid key, BEYOND the by-position count min(pos + 1, W)): the output of those rows changes ->
    ``valid_entries`` (the decode reads the seed's own entries wherever they sit); unchanged -> ``by_position``.
    Two reruns with the unchanged seed must agree bit for bit (else DraftError: undecidable). None
    when no request of the step qualifies (not measurable here)."""
    pos, seed, W, pad = list(info["positions"]), info["seed"], int(info["width"]), int(info["pad"])
    rows = [r for r, p in enumerate(pos) if p + 1 < W and int(seed[r, p + 1]) == pad and int(seed[r, 0]) != pad]
    if not rows:
        return None
    base = info["rerun"](seed)
    if not _bits_equal(base, info["rerun"](seed)):
        raise DraftError("count probe: two native decoder reruns with the same seed differ (not deterministic here: "
                         "the count rule cannot be measured)")
    s2 = seed.clone()
    for r in rows:
        s2[r, pos[r] + 1] = seed[r, 0]
    out = info["rerun"](s2)
    changed = [r for r in rows if not _bits_equal(out[r], base[r])]
    if len(changed) == len(rows):
        return COUNT_VALID
    if not changed:
        return COUNT_BY_POSITION
    raise DraftError(f"count probe: rows {changed} of {rows} changed (no single count rule)")


COUNT_VALID, COUNT_BY_POSITION = "valid_entries", "by_position"


def _bits_equal(a, b):
    import torch
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a.view(-1), b.view(-1)))


# ---------------------------------------------------------------------------------------------------------------
# probe env + hand-over (pure parts on ARGS_LAYOUT)
# ---------------------------------------------------------------------------------------------------------------

def args_parts(args):
    a, kw, kv = args
    if not isinstance(a, list) or len(a) != len(ARGS_LAYOUT) or not isinstance(kw, dict) or FB_KW not in kw:
        raise DraftError(f"drafter step args are not ([{', '.join(ARGS_LAYOUT)}], {{{FB_KW!r}: fb}}, kv)")
    return a, kw, kv


def draft_seed(step, out, width):
    """The extend's seed as the framework's capture holds it ([T, width], before the row map): the ``seed_out`` output
    (the family's third output) of that extend."""
    if not isinstance(out, (tuple, list)) or len(out) < 3:
        raise DraftError("draft_seed: the extend returned no seed_out (outputs (hidden, residual, seed_out))")
    s = out[2]
    T = int(step["T"])
    shape = tuple(getattr(s, "shape", ()) or ())
    if len(shape) != 2 or shape[0] != T or shape[1] != int(width):
        raise DraftError(f"draft_seed: seed_out {shape} != [T {T}, W {width}]")
    return s


def draft_bind(step, carry):
    """Put the carry into the decode step's args in place (the KV object unchanged): input_embeds, hidden_prev, the
    seed (also ``forward_batch.spec_info.dsa_topk_indices``, what the entry owner hands the decoder). The carried h
    is ALWAYS ``forward_batch.spec_info.hidden_states`` too (kfix m5: the entry owner reads h from there; seed carried
    or not); a decode step without spec_info is refused. Returns None."""
    a, kw, _ = args_parts(step["args"])
    for k in ("hidden_prev", "input_embeds"):
        if k not in carry:
            raise DraftError(f"draft_bind: carry has no {k}")
    a[ARGS_LAYOUT.index("input_embeds")] = carry["input_embeds"]
    a[ARGS_LAYOUT.index("hidden_prev")] = carry["hidden_prev"]
    seed = carry.get("seed_topk")
    a[ARGS_LAYOUT.index("seed_topk")] = seed
    si = getattr(kw[FB_KW], "spec_info", None)
    if si is None:
        raise DraftError("draft_bind: the decode step's forward_batch has no spec_info (the entry owner reads h and "
                         "the seed from it)")
    si.hidden_states = carry["hidden_prev"]
    if seed is not None:
        si.dsa_topk_indices = seed
    return None


class ProbeEnv:
    """The env ``probe_seq_draft.build`` needs (ENV_CALLS) over the probe's hook env: positions / seq_lens / KV read
    back from ARGS_LAYOUT (pure); ``draft_kv`` / ``draft_args`` from ``live`` (an object with those two methods: the
    live pools and batches; None = Unverified; ``draft_args`` sets ``forward_batch.mk_kv = kv``, the one KV object
of the sequence ``kv_of`` reads back). ``seq_lens_semantics`` from facts/draft.json (never assumed): the per-phase
    record {draft_extend: rule, draft_decode: rule} (``mt_cases.draft_seq_lens_rules``)."""

    def __init__(self, env, task, live=None):
        self.meta, self.steps, self.live = getattr(env, "meta", None), getattr(env, "steps", 0), live
        try:
            with open(os.path.join(task, "facts", "draft.json")) as fh:
                sem = json.load(fh).get("seq_lens_semantics")
        except (OSError, ValueError, AttributeError):
            sem = None
        try:            # MKDRAFT5-1: per phase {draft_extend, draft_decode} (the legacy one value = both phases)
            self.seq_lens_semantics = mt().draft_seq_lens_rules(sem)
        except Exception as exc:  # noqa: BLE001  (CaseError, or a case model without the per-phase rules)
            raise DraftError(f"probe env: facts/draft.json seq_lens_semantics {sem!r} unreadable ({exc})")

    def draft_kv(self, prefix, spare):
        if self.live is None:
            raise Unverified("probe env draft_kv: a draft KV pool seeded from the captured pages (live SGLang pools)")
        return self.live.draft_kv(prefix, spare)

    def draft_args(self, sub, kv):
        if self.live is None:
            raise Unverified("probe env draft_args: the draft ForwardBatch of a sub-step on the live pools")
        a, kw = self.live.draft_args(sub, kv)
        args_parts((a, kw, kv))
        return a, kw

    def window_of(self, a, kw):
        """The step's KV window (probe_seq_draft.build asks it per step; the probe requires it on candidate steps of
        a contract with a kv_write layout): ``live.draft_window(a, kw)``, else None (the probe then blocks)."""
        f = getattr(self.live, "draft_window", None)
        return f(a, kw) if callable(f) else None

    def mwin_of(self, a, kw):
        """Per-cache windows (``live.draft_mwin(a, kw)``), else None."""
        f = getattr(self.live, "draft_mwin", None)
        return f(a, kw) if callable(f) else None

    def positions_of(self, a, kw):
        return [int(x) for x in (a[2].tolist() if hasattr(a[2], "tolist") else a[2])]

    def seq_lens_of(self, a, kw):
        s = getattr(kw[FB_KW], "seq_lens", None)
        return [int(x) for x in (s.tolist() if hasattr(s, "tolist") else s)]

    def kv_of(self, a, kw):
        return getattr(kw[FB_KW], "mk_kv", None)


# ---------------------------------------------------------------------------------------------------------------
# the shim's HARNESS interface (layer_hooks.py of sglang_dsa_draft/sglang_draft)
# ---------------------------------------------------------------------------------------------------------------

prune_result = None             # set by draft_worker (the vehicle cut's result, for draft_capture_sglang.vehicle_map)
_STATE = {}


def draft_worker(h, meta, rank, world):
    """The live ``EagleDraftWorker`` of this rank's vehicle (capture mode): the vehicle cut, SGLang's own scheduler on
    it (``build_scheduler``; one plan entry at a time, so the pool holds the largest entry twice + a margin)."""
    global prune_result
    ready()
    cache = os.environ.get("MK_PRUNE_CACHE") or os.path.expanduser("~/.cache/mk_pruned")
    prune_result = vehicle(meta, cache)
    pin = os.path.join(_task(h), "facts", "checkpoint.json")
    if not os.path.isfile(pin):
        raise DraftError(f"{pin} missing: pin the vehicle before the capture (tools/checkpoint_fact.py --task T)")
    bad = _sibling("prefix_live").check_checkpoint(_task(h), meta, prune_result["model_dir"])
    if bad:
        raise DraftError("the vehicle does not match facts/checkpoint.json: " + "; ".join(bad[:4]))
    eng = engine_kwargs(meta, prune_result["model_dir"])
    man = _read_json(os.path.join(_task(h), "cases.json"))
    plan = capture_plan(meta, man)
    tokens = 2 * max(sum(tokens_needed(e)) for e in plan) + 8192
    req_rows = max(e["R"] for e in plan) + 1
    local = int(os.environ.get("LOCAL_RANK", rank))
    sched = build_scheduler(eng, rank, world, local, tokens, req_rows)
    worker = sched.draft_worker._draft_worker
    _STATE.update(sched=sched, worker=worker, plan=plan, man=man, model_dir=prune_result["model_dir"])
    return worker


def setup(h, meta, rank, world, recorder=None):
    """Capture mode (``recorder``): every plan entry through SGLang's scheduler (``run_plan``).
    Replay mode (no recorder: cold verify / controls): the entry + layer replay of the captured steps -- not written."""
    if recorder is None:
        raise Unverified("draft_harness_sglang.setup (replay): the replay of the rank protocol is "
                         "draft_replay_sglang.DraftCases (the shim builds it); this harness only generates")
    return run_plan(_STATE["sched"], _STATE["plan"], recorder, _STATE["man"], model_dir=_STATE.get("model_dir"))


def _task(h):
    t = getattr(h, "task", None) or os.environ.get("MK_TASK_DIR")
    if not t:
        raise DraftError("no task dir (h.task / MK_TASK_DIR)")
    return t


def _read_json(path):
    with open(path) as fh:
        return json.load(fh)


def _unverified(name, what):
    def f(*a, **k):
        raise Unverified(f"draft_harness_sglang.{name}: {what}")
    f.__name__ = name
    return f


call = _unverified("call", "the candidate entry + layer call on a replayed draft step (replay not written)")
call_native = _unverified("call_native", "the native DeepseekModelNextN entry + decoder on the step's forward_batch, "
                                         "returning (hidden before complete_output / shared_head.norm, residual, the "
                                         "spec_info seed capture): needs the live entry owner")
draft_carry = _unverified("draft_carry", "the native tail (residual complete_output + shared_head.norm) and the "
                                         "native LM head top-1 + embedding of the next token: needs the live model")
probe_live = None               # the live pools / batches of the probe env (ProbeEnv.live): not written
