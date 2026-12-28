# ported from: kernel_workflow/layer/scripts/cases_sglang_mt.py @044c6464; changes: manifest from <task>/cases.json (D-4); module-level meta.json / task read from the task root (this file is in <task>/hooks/). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""SGLang decoder-layer harness of an MT task (``meta.layer_harness == mt_cases.HARNESS_SGLANG``; vendored into such a
task and pinned, ``mt_cases.files_for``): multi-batch "CC4" decode cases (R requests with different contexts,
``ctx_list``) on top of the pinned harness, which keeps its bytes.

Composition: the base is ``cases_sglang_topk`` when the task is a top-k task (``topk_out.files_for(meta, task)``
non-empty: the layer returns its own top-k) else ``cases_sglang``; both are loaded by path next to this file, sharing
the ``cases_sglang`` module object with ``cases_sglang_topk`` (its ``_sibling`` keys). The MT classes are mixins over
the chosen base (``classes_for``): ``MTEnvMixin`` + ``<base>.LayerEnv``, ``MTCasesMixin`` + ``<base>.DecoderCases``.
The module-level ``DecoderCases`` / ``LayerEnv`` (what a rendered ``cases.py`` reads: ``cv.DecoderCases(_D,
**SPEC)``) are the classes of the task this file is vendored in (``meta.json`` next to it); ``setup`` refuses a task
whose meta asks for the other base.

What differs from the base:

* reference generation (``LayerEnv.build`` with the generator path): ``prefix_live_sglang.Generator`` -- the module
  object ``cases_sglang._load_near`` returns -- is ``prefix_live_sglang_mt.GeneratorMT`` for the duration of the
  base ``build`` (``prefix_live_sglang_mt.routed``, restored after, also on error). Nothing else of the build
  changes. A reference (generated or cached) must carry a valid ``ref["mk_cases"]`` index
  (``mt_cases.ref_index_problems``): else RuntimeError (fail closed: a frozen generator's reference of an MT
  manifest is never replayed).
* step selection: ``sigs()`` = one entry per deployed case (``mt_cases.deploy_grid(meta)``) with its steps from the
  index (``mt_cases.steps_of``), never ``steps_near`` (which matches by row 0's context and the row count). The
  tuple is the base's ``(sig, width, ctx, idxs)``: ``width`` = T (token rows), ``ctx`` = ``min(ctx_list)`` -- the
  context EVERY row of the case reaches, which is how the base consumers read it (``sequence_cases``' DSA run "above
  the indexer's top-k", the replay's largest case). Every selected step is checked against its case (rows == R,
  per-row seq_len ctx_r + t + 1 where the step records them). Steps of manifest cases outside the deployed grid
  (e.g. a compress-edge correctness case) are not selected (the frozen ``steps_near`` only reached them as later
  idxs of a deployed sig, which no hook used).
* the base consumers of ``sigs()`` are correct for mixed-context R-row decode cases as they are: ``_seq_run`` /
  ``_follows`` advance every row by +1 on its own seq_len and seed the run from the first step's per-row windows;
  ``fresh_sequence`` starts every row at position 0 (``fresh_kv([t] * R)``) whatever the case's contexts;
  eager / timing / replay / random_shapes take the indexed steps. ``timing_cases`` labels a non-decode case with its
  phase (phase B; decode entries unchanged).
* DSA replay layout: a layer with its own index-K cache replays each row on fresh tokens in the PHYSICAL page order
  of its capture (``MTEnvMixin._layout_ids`` / ``decode_kv(layouts=)``; ``MTCasesMixin._seq_run`` lays a run out
  from its last step's ``block_ids``) -- the fix of ``variant_harness/cases_sglang.py`` (303a010a / 8f6b12f2),
  ported here because the pinned ``cases_sglang.py`` keeps its bytes. The MT generator prefills every case on the
  pages earlier cases freed, so a mixed-context row can sit on non-ascending pages; replayed on ascending fresh
  pages its sparse attention summed the same top-k in another order and could miss its own reference. When the base
  already is the fixed copy (a handback variant: ``LayerEnv._layout_ids`` exists) the mixins defer to it.
* pool sizing: ``_tokens_needed`` adds, per MT grid case (mixed contexts or verify), ``3 * sum(ctx_r + 64 * Q)`` to
  the base's (+ the verify fresh sequences, ``verify_fresh_tokens``); ``_req_rows_needed`` covers the largest R of
  the grid.

Phase B -- speculative TARGET_VERIFY replay (R requests x Q tokens, T = R*Q token rows; chain, static Q; the
recorded step format is notes/PLAN_B.md §2). Nothing of it runs for a decode step / kv: every decode method defers to
the base unchanged.

* worker: a task with ``target_verify`` in ``meta.mt.phases`` builds its worker with
  ``fw_sglang_verify.speculative_engine_kwargs(meta.mt.verify)`` added to a COPY of the engine kwargs (a deployed
  value that disagrees is refused), and refuses a worker whose ``runner.decode_num_tokens_per_req()`` is not Q.
  ``fw_sglang_verify`` is the sibling next to this file (the task's vendored copy), loaded on first use.
* KV: a verify record (``extra.verify``) -> ``verify_kv(kv_windows, q)``: the decode allocation / seeding of every
  request's window (``kv_window[r].seq_len`` = P_r + Q, post-write pages; every recorded row, i.e. from
  ``first_block`` = ``verify_window_first(P_r, extra.window)`` -- max(0, P_r - w) on a sliding-window layer, checked by
  ``verify_record_problems`` --; the DSA physical-order layout too) and
  then ``_kv_verify``: ``out_cache_loc`` [T] = the request's tokens P_r..P_r+Q-1, ``slots`` [T] = this layer's rows
  of them, the ``ForwardBatch`` from ``fw_sglang_verify.verify_forward_batch(bind="runner")`` (seq_lens = P,
  TARGET_VERIFY, the framework's own spec input). The kv is a ``VerifyKV`` (``q_per_req``, ``prefix_lens``,
  ``verify_seq_lens``; ``seq_lens`` = the FB's, i.e. the prefix). ``advance(kv, k)`` moves a verify kv by k*Q;
  ``fresh_kv(prefix_lens, ..., q=Q)``; ``phase_kv`` / ``stage_context_phase`` / ``task_q`` / ``task_phases``
  (the stage-harness interface, PLAN_B §6).
* forward: a DSA ``prev_topk_indices`` of a verify call is ``[T, k]`` sequence positions, one row per token: row i
  -> request i // Q, positions < P_r + (i % Q) + 1 (``verify_positions_to_topk``); a layer's own returned top-k
  likewise (``verify_to_positions``, the top-k base). Both reuse the frozen per-request mappings column by column.
* cases: ``sigs()`` takes verify grid cases from the index (T rows, per-request seq_len P_r + Q and the record's
  ``extra.verify`` checked); sequence runs chain by +Q (``_follows`` / ``_seq_run`` spare (n-1)*Q); a task with
  the verify phase gets its runs per phase and a verify fresh sequence (positions [T] = P_r + arange(Q): the frozen
  ``fresh_sequence`` only rewrites positions of R entries and would keep the captured ones); timing cases are
  ``regime target_verify, m = T``.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))


def _same_file(mod, path):
    f = getattr(mod, "__file__", None) or ""
    return bool(f) and os.path.realpath(f) == os.path.realpath(path)


def _sibling(name, keys=None):
    """``<name>.py`` next to this file by path: the module already loaded from that file under one of ``keys``
    (default ``name`` / ``_csgt_<name>``: ``cases_sglang_topk._sibling``'s, so both harnesses share
    ``cases_sglang``), else loaded once under the last key."""
    path = os.path.join(_D, f"{name}.py")
    keys = tuple(keys or (name, f"_csgt_{name}"))
    for key in keys:
        m = sys.modules.get(key)
        if m is not None and _same_file(m, path):
            return m
    key = keys[-1]
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return mod


M = _sibling("mt_cases", ("mt_cases", "_csgm_mt_cases"))   # prefix_live_sglang_mt.MT_KEY
cs = _sibling("cases_sglang")
HARNESS = M.HARNESS_SGLANG
GENERATOR = "prefix_live_sglang_mt"


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def is_topk_task(meta, task=None):
    """Whether the task's layer harness base is ``cases_sglang_topk``: ``topk_out.files_for(meta, task)`` non-empty
    (needs ``topk_out.py`` next to this file; without it the task cannot be a top-k one)."""
    if not os.path.isfile(os.path.join(_D, "topk_out.py")):
        return False
    return bool(_sibling("topk_out").files_for(meta or {}, task))


def base_module(topk):
    return _sibling("cases_sglang_topk") if topk else cs


# ---------------------------------------------------------------------------------------------------------
# pure helpers (stdlib)
# ---------------------------------------------------------------------------------------------------------

def mt_grid_cases(meta):
    """The deployed cases the old ``widths x context_buckets`` arithmetic does not describe: mixed contexts or a
    non-decode phase."""
    return [e for e in M.deploy_grid(meta) if e["mix"] or e["phase"] != M.DECODE]


def extra_tokens(meta):
    """Pool tokens the MT grid cases add to ``cases_sglang.LayerEnv._tokens_needed`` (3 copies of every request's
    context plus 64 steps of Q tokens, as the base counts 3 x (bucket + 64) per row)."""
    return int(sum(3 * sum(int(c) + 64 * int(e["Q"]) for c in e["ctx_list"]) for e in mt_grid_cases(meta)))


def max_reqs(meta):
    """The largest request count of a task's decode batches: ``meta.widths`` and every grid case's R."""
    return max([int(x) for x in (meta.get("widths") or [1])] + [int(e["R"]) for e in M.deploy_grid(meta)] + [1])


def check_ref_index(ref, man, where="cases_sglang_mt"):
    """RuntimeError unless ``ref["mk_cases"]`` indexes the manifest (fail closed)."""
    bad = M.ref_index_problems(ref, man)
    if bad:
        raise RuntimeError(f"{where}: the reference cannot be replayed by the MT harness: {'; '.join(bad[:3])} "
                           f"(regenerate it with {GENERATOR}: synth_ref build)")


def task_manifest(task):
    man = _json(os.path.join(task, "cases.json"))     # PORT(D-4): was ut_manifest.json
    if not isinstance(man, dict):
        raise RuntimeError(f"cases_sglang_mt: {task} has no cases.json")
    return man


def _step_rows(cv, step):
    """Per-row seq_lens a recorded step names (``cases_vllm.step_seq_lens``), [] when it records none."""
    try:
        return [int(x) for x in cv.step_seq_lens((step or {}).get("extra") or {})]
    except (KeyError, TypeError, ValueError, AttributeError):    # a step without a usable KV record
        return []


def step_verify(step):
    """A recorded step's ``extra.verify`` (PLAN_B §2), None for a decode step."""
    v = ((step or {}).get("extra") or {}).get("verify")
    return v if isinstance(v, dict) else None


def step_q(step):
    """Q of a recorded verify step, None for a decode step."""
    v = step_verify(step)
    return None if v is None else int(v["q_per_req"])


def verify_record_problems(step):
    """Why a verify step's record is not the PLAN_B §2 format ([] = it is): ``q_per_req`` >= 1, chain (topk 1),
    ``draft_token_num`` == Q, ``seq_lens_semantics`` prefix_excl_q, one ``prefix_lens`` entry per ``kv_window``
    request with ``seq_len == P_r + Q`` (the window is post-write), ``positions`` (when recorded) = P_r + arange(Q)."""
    v = step_verify(step)
    if v is None:
        return ["no extra.verify record"]
    out = []
    try:
        q = int(v["q_per_req"])
        P = [int(x) for x in v.get("prefix_lens") or []]
    except (KeyError, TypeError, ValueError) as exc:
        return [f"extra.verify {sorted(v)} unreadable ({exc})"]
    if q < 1:
        return [f"q_per_req {q} < 1"]
    if v.get("topk") is not None and int(v["topk"]) != M.VERIFY_TOPK:
        out.append(f"topk {v['topk']} (chain verify only: {M.VERIFY_TOPK})")
    if v.get("draft_token_num") is not None and int(v["draft_token_num"]) != q:
        out.append(f"draft_token_num {v['draft_token_num']} != q_per_req {q}")
    if v.get("seq_lens_semantics", "prefix_excl_q") != "prefix_excl_q":
        out.append(f"seq_lens_semantics {v.get('seq_lens_semantics')!r} (the replay builds prefix_excl_q batches)")
    kws = ((step or {}).get("extra") or {}).get("kv_window") or []
    if len(P) != len(kws):
        out.append(f"{len(P)} prefix_lens for {len(kws)} kv_window requests")
    else:
        sl = [int(kw["seq_len"]) for kw in kws]
        if sl != [p + q for p in P]:
            out.append(f"kv_window seq_lens {sl} != prefix_lens + Q {[p + q for p in P]}")
        else:
            out += verify_window_problems(kws, P, q, ((step or {}).get("extra") or {}).get("window"))
    if v.get("positions") is not None and P:
        pos = [int(x) for x in v["positions"]]
        want = M.step_layout(P, q, 0)["positions"]
        if pos != want:
            out.append(f"positions {pos[:8]}... != P_r + arange(Q) {want[:8]}...")
    return out


def verify_window_first(prefix_len, window):
    """First token row a TARGET_VERIFY step of prefix P reads on a cache of sliding window ``window`` (None / <= 0:
    0): max(0, P - w), SGLang's prefix window ``[P - w, P)`` plus the step's own Q rows (notes/PLAN_B.md §2; the
    recorder's ``layer_capture_sglang_mt.verify_window_first``)."""
    w = int(window) if isinstance(window, int) and not isinstance(window, bool) and window > 0 else 0
    return max(0, int(prefix_len) - w) if w else 0


def verify_window_problems(kws, prefix_lens, q, window):
    """Each request's recorded window covers exactly rows ``[verify_window_first(P_r, window), P_r + Q)``: a window
    sized for the last verify token only (``[P_r + Q - w, ...)``) leaves the early tokens' rows unseeded on replay."""
    out = []
    for r, (kw, p) in enumerate(zip(kws, prefix_lens)):
        want = verify_window_first(p, window)
        fb = kw.get("first_block")
        if fb is None or int(fb) != want:
            out.append(f"request {r}: kv_window first_block {fb} != {want} (window {window}: the verify step reads "
                       f"rows [{want}, {int(p) + int(q)}))")
            continue
        n = int(p) + int(q) - want
        for name in ("block_ids", "rows", "pages"):
            t = kw.get(name)
            if t is not None and hasattr(t, "shape") and len(t.shape) and int(t.shape[0]) != n:
                out.append(f"request {r}: kv_window {name} holds {int(t.shape[0])} rows, not the {n} of "
                           f"[{want}, {int(p) + int(q)})")
    return out


def verify_record(step, where="cases_sglang_mt"):
    """``(Q, prefix_lens)`` of a verify step; RuntimeError when its record is not the §2 format (fail closed)."""
    bad = verify_record_problems(step)
    if bad:
        raise RuntimeError(f"{where}: a recorded verify step cannot be replayed: {'; '.join(bad[:3])}")
    v = step_verify(step)
    return int(v["q_per_req"]), [int(x) for x in v["prefix_lens"]]


def case_step_problems(ref, entry, cv):
    """Why the steps the index gives a deployed case do not have its shape ([] = they do): per (case, seed) entry,
    step t has R rows at seq_len ctx_r + t*Q + Q (decode: ctx_r + t + 1) where the step records its seq_lens. A
    verify case's steps must carry a valid ``extra.verify`` (``verify_record_problems``) with its Q and prefixes
    ctx_r + t*Q (and a kv_window); a decode case's steps none."""
    out = []
    for e in (ref or {}).get(M.REF_KEY) or []:
        if e.get("sig") != entry["sig"]:
            continue
        if int(e["R"]) != entry["R"] or int(e["Q"]) != entry["Q"] or list(e["ctx_list"]) != entry["ctx_list"]:
            out.append(f"{entry['sig']}: index entry {e['R']}x{e['Q']} {e['ctx_list']} != the deployed case "
                       f"{entry['R']}x{entry['Q']} {entry['ctx_list']}")
            continue
        for t in range(int(e["steps"])):
            i = int(e["first_step"]) + t
            st = ref["steps"][i]
            where = f"{entry['sig']} seed {e['seed']} step {t} (ref step {i})"
            lay = M.step_layout(entry["ctx_list"], entry["Q"], t)
            v = step_verify(st)
            if entry["phase"] == M.DECODE:
                if v is not None:
                    out.append(f"{where}: a verify record (extra.verify) in a decode case")
                    continue
            else:
                if v is None:
                    out.append(f"{where}: no extra.verify record in a {entry['phase']} case")
                    continue
                bad = verify_record_problems(st)
                if bad:
                    out.append(f"{where}: {'; '.join(bad[:2])}")
                    continue
                if int(v["q_per_req"]) != entry["Q"]:
                    out.append(f"{where}: q_per_req {v['q_per_req']} != the case's Q {entry['Q']}")
                    continue
                pre = [int(x) for x in v["prefix_lens"]]
                if pre != lay["prefix"]:
                    out.append(f"{where}: prefix_lens {pre} != {lay['prefix']}")
                    continue
                if not ((st.get("extra") or {}).get("kv_window")):
                    out.append(f"{where}: no kv_window (a verify step is replayed on its windows)")
                    continue
            sl = _step_rows(cv, st)
            if not sl:
                continue
            if sl != lay["seq_lens"]:
                out.append(f"{where}: seq_lens {sl} != {lay['seq_lens']}")
    return out


# -- verify: worker, top-k mapping (torch only inside) ------------------------------------------------------

_FSV = "fw_sglang_verify"


def fsv():
    """``fw_sglang_verify`` next to this file (in a task: its vendored copy), loaded on first use (a decode-only task
    never needs it; phase-A tasks do not hold it)."""
    if not os.path.isfile(os.path.join(_D, f"{_FSV}.py")):
        raise RuntimeError(f"cases_sglang_mt: target_verify needs {_FSV}.py next to {__file__} (vendor the MT files: "
                           "mt_cases.files_for)")
    return _sibling(_FSV, (_FSV, f"_csgm_{_FSV}"))


def verify_meta(meta):
    """``meta.mt.verify`` of a task with the target_verify phase, else None."""
    mt = M.mt_of(meta)
    if not mt or M.VERIFY not in M.phases_of(meta):
        return None
    v = mt.get("verify")
    if not isinstance(v, dict) or v.get("q_per_req") is None:
        raise RuntimeError("cases_sglang_mt: meta.mt.phases has target_verify but meta.mt.verify has no q_per_req")
    return v


def verify_engine(engine, vmeta):
    """A COPY of the engine kwargs with the speculative server args of the verify task
    (``fw_sglang_verify.speculative_engine_kwargs``); a deployed value that disagrees is refused."""
    add = dict(fsv().speculative_engine_kwargs(vmeta) or {})
    q = int(vmeta["q_per_req"])
    if add.get("speculative_num_draft_tokens") is not None and int(add["speculative_num_draft_tokens"]) != q:
        raise RuntimeError(f"cases_sglang_mt: speculative_engine_kwargs gives speculative_num_draft_tokens "
                           f"{add['speculative_num_draft_tokens']} for q_per_req {q}")
    out = dict(engine or {})
    # a deployed value given (not None) must be the declared one (case-insensitive: "dspark" == "DSPARK")
    bad = {k: (out[k], v) for k, v in add.items()
           if out.get(k) is not None and str(out[k]).upper() != str(v).upper()}
    if bad:
        raise RuntimeError(f"cases_sglang_mt: the deployed engine kwargs disagree with the task's verify "
                           f"declaration (meta.mt.verify): {bad} (deployed, declared)")
    out.update(add)
    return out


def check_worker_q(runner, q):
    """RuntimeError unless the worker's target-verify width (``runner.decode_num_tokens_per_req()``) is ``q``."""
    fn = getattr(runner, "decode_num_tokens_per_req", None)
    if fn is None:
        raise RuntimeError("cases_sglang_mt: the worker's model runner has no decode_num_tokens_per_req(): its "
                           f"target-verify width cannot be confirmed as Q={q}; refused")
    got = int(fn())
    if got != int(q):
        raise RuntimeError(f"cases_sglang_mt: the harness worker verifies {got} tokens per request "
                           f"(decode_num_tokens_per_req), the task's Q is {q} (meta.mt.verify.q_per_req): refused "
                           "(its speculative server args do not match the declaration)")
    return got


def verify_fresh_tokens(meta):
    """Pool tokens of the verify fresh sequences (``fresh_sequence`` + ``kv_write_cases``: 2 x FRESH_STEPS steps of R
    requests at prefix t with Q tokens, +64 per allocation for page rounding) of a task with verify cases."""
    ver = [e for e in M.deploy_grid(meta) if e["phase"] == M.VERIFY]
    if not ver:
        return 0
    R, Q, n = ver[0]["R"], ver[0]["Q"], int(cs.DecoderCases.FRESH_STEPS)
    return int(2 * R * sum(t + Q + 64 for t in range(1, n + 1)))


def is_verify_kv(kv):
    return getattr(kv, "q_per_req", None) is not None


def _check_rows(t, R, q, what):
    if t.dim() != 2 or int(t.shape[0]) != R * q:
        raise RuntimeError(f"cases_sglang_mt: {what} {list(t.shape)} is not [T = {R} requests x {q} tokens, k] "
                           "(one row per verify token)")


def verify_positions_to_topk(pos, token_ids, prefix_lens, q, lcs_=None):
    """A verify call's captured ``prev_topk_indices`` (``[T, k]`` sequence positions, row i = request i // Q, token
    i % Q) as this batch's KV locations: ``layer_capture_sglang.positions_to_topk`` per token column j on the rows
    ``j::Q`` with sequence lengths P_r + j + 1 (a token may read its own and the earlier draft positions; later ones
    -> -1). Device ops only (graph capturable)."""
    import torch
    lc = lcs_ or cs.lcs
    q = int(q)
    _check_rows(pos, len(token_ids), q, lc.PREV_TOPK_NAME)
    cols = [lc.positions_to_topk(pos[j::q], token_ids, [int(p) + j + 1 for p in prefix_lens]) for j in range(q)]
    return torch.stack(cols, 1).reshape(pos.shape).to(pos.dtype)


def verify_luts(token_ids, prefix_lens, q, topk_out):
    """Per token column j the ``topk_out.positions_lut`` of a verify batch with sequence lengths P_r + j + 1."""
    return [topk_out.positions_lut(token_ids, [int(p) + j + 1 for p in prefix_lens]) for j in range(int(q))]


def verify_to_positions(topk, luts, topk_out):
    """A verify call's own returned top-k ``[T, k]`` (KV locations) as int32 sequence positions:
    ``topk_out.to_positions`` per token column on rows ``j::Q`` (``verify_luts``). Device ops only."""
    import torch
    q = len(luts)
    if not topk_out.is_index(topk):
        return topk_out.to_positions(topk, luts[0])     # raises (not an integer top-k)
    _check_rows(topk, int(luts[0]["rows"]), q, "the returned top-k")
    cols = [topk_out.to_positions(topk[j::q], luts[j]) for j in range(q)]
    return torch.stack(cols, 1).reshape(topk.shape).to(torch.int32)


# ---------------------------------------------------------------------------------------------------------
# mixins
# ---------------------------------------------------------------------------------------------------------

def base_has_layout(cls, mixin):
    """Whether a base class of ``cls`` past ``mixin`` already carries the page-order replay fix
    (``variant_harness/cases_sglang.py``: ``LayerEnv._layout_ids``): then the mixin defers to it."""
    mro = cls.__mro__
    return any("_layout_ids" in vars(k) for k in mro[mro.index(mixin) + 1:])


class VerifyKV(cs.DecodeKV):
    """A TARGET_VERIFY batch on the worker's pool (``cases_sglang.DecodeKV`` fields; T = R*Q token rows): ``slots``
    [T] this layer's rows of positions P_r..P_r+Q-1 (request-major), ``positions`` [T] (the FB's), ``seq_lens`` the
    FB's (SGLang verify: the prefix P, the backend adds Q); plus ``q_per_req``, ``prefix_lens`` [R] and
    ``verify_seq_lens`` [R] = P_r + Q (the length after the step)."""

    phase = M.VERIFY
    # PORT (MKSLIM3-T1) mk_fields: the decode handle's + Q and the prefix-lengths marker (verify expansion)
    mk_fields = dict(cs.DecodeKV.mk_fields, q_per_req="q_per_req", verify_seq_lens="verify_seq_lens")

    def __init__(self, env, fb, token_ids, rows, req_rows, slots, *, q, prefix_lens):
        super().__init__(env, fb, token_ids, rows, req_rows, fb.seq_lens, slots)
        self.q_per_req = int(q)
        self.prefix_lens = [int(p) for p in prefix_lens]
        self.verify_seq_lens = [p + self.q_per_req for p in self.prefix_lens]


class MTEnvMixin:
    """``LayerEnv`` of an MT task: the reference generator routed to ``prefix_live_sglang_mt``, the index checked,
    the pool sized for the grid's contexts; verify batches (see the module doc)."""

    @classmethod
    def generator_module(cls, task_dir):
        """(pinned ``prefix_live_sglang`` as ``cases_sglang`` loads it, ``prefix_live_sglang_mt`` next to it)."""
        pls = cs._load_near(task_dir, "prefix_live_sglang")
        d = os.path.dirname(os.path.abspath(pls.__file__))
        gdir = d if os.path.isfile(os.path.join(d, f"{GENERATOR}.py")) else _D
        return pls, cs._load(gdir, GENERATOR)

    @classmethod
    def build(cls, task_dir, meta, rank, world, layer_cls=None, **kw):
        lmeta = cs._task_meta(task_dir) or dict(meta or {})
        vm = verify_meta(lmeta)
        if vm is not None:
            # the worker (and the generator running on it) needs the deployed speculative server args: a copy
            eng = kw.get("engine")
            kw["engine"] = verify_engine(eng if eng is not None else (lmeta.get("regime") or {}).get("engine"), vm)
        pls, gen = cls.generator_module(task_dir)
        with gen.routed(pls):
            self = super().build(task_dir, meta, rank, world, layer_cls, **kw)
        if vm is not None:
            check_worker_q(self.runner, int(vm["q_per_req"]))
        if self.ref is not None:
            check_ref_index(self.ref, task_manifest(task_dir))
        return self

    # -- the task's phases (stage-harness interface, PLAN_B §6) ----------------------------------

    def task_phases(self):
        """The phases the task builds (``meta.mt.phases``; ``["decode"]`` for a decode task)."""
        return M.phases_of(cs._task_meta(self.task) or {})

    def task_q(self):
        """The task's verify Q (``meta.mt.verify.q_per_req``), None without the target_verify phase."""
        vm = verify_meta(cs._task_meta(self.task) or {})
        return None if vm is None else int(vm["q_per_req"])

    # -- verify batches -------------------------------------------------------------------------

    def make_verify_fb(self, req_rows, prefix_lens, out_full, q):
        """``fw_sglang_verify.verify_forward_batch(bind="runner")``: the TARGET_VERIFY ``ForwardBatch`` of these
        requests (seq_lens = prefix, positions / out_cache_loc [T], the framework's spec input; bound like
        ``fw_sglang.decode_forward_batch``)."""
        return fsv().verify_forward_batch(self.runner, list(req_rows), [int(p) for p in prefix_lens], out_full,
                                          self.device, q=int(q), bind="runner")

    def _kv_verify(self, token_ids, req_rows, prefix_lens, q):
        """The ``VerifyKV`` of requests whose positions 0..P_r-1 are in the cache and P_r..P_r+Q-1 are written by
        the call (``token_ids[r]`` holds at least P_r + Q locations)."""
        import torch
        q = int(q)
        P = [int(p) for p in prefix_lens]
        for t, p in zip(token_ids, P):
            if p < 0 or p + q > int(t.shape[0]):
                raise RuntimeError(f"cases_sglang_mt: verify step past the allocated tokens ({p} + {q} > "
                                   f"{int(t.shape[0])})")
        out_full = torch.cat([t[p:p + q] for t, p in zip(token_ids, P)]).to(torch.int64)
        rows = [self._layer_rows(t) for t in token_ids]
        fb = self.make_verify_fb(req_rows, P, out_full, q)
        got = [int(x) for x in fb.seq_lens.tolist()]
        if got != P or int(fb.positions.numel()) != len(P) * q:
            raise RuntimeError(f"cases_sglang_mt: verify_forward_batch gave seq_lens {got} / "
                               f"{int(fb.positions.numel())} positions for prefixes {P} x Q {q} (expected "
                               "prefix_excl_q seq_lens and T positions)")
        slots = torch.cat([r[p:p + q] for r, p in zip(rows, P)])
        kv = VerifyKV(self, fb, token_ids, rows, req_rows, slots, q=q, prefix_lens=P)
        self.metadata(kv)
        if getattr(self, "topk_own", False):
            kv.topk_luts = verify_luts(token_ids, P, q, base_module(True).topk_out)
        return kv

    def _kv(self, token_ids, req_rows, seq_lens):
        q = self.__dict__.get("_mt_verify_q")
        if q is None:
            return super()._kv(token_ids, req_rows, seq_lens)
        # under verify_kv: the windows' seq_len is P + Q (post-step, PLAN_B §2)
        return self._kv_verify(token_ids, req_rows, [int(L) - q for L in seq_lens], q)

    def verify_kv(self, kv_windows, q, *, spare=0, layouts=None):
        """``decode_kv`` of a verify step's windows (``seq_len`` = P_r + Q; the same allocation, seeding and DSA
        page-order layout -- the mixin's or the variant base's -- with ``spare`` tokens past the step) as a
        ``VerifyKV`` whose prefixes are ``seq_len - Q``."""
        q = int(q)
        if q < 1:
            raise RuntimeError(f"cases_sglang_mt: verify Q {q} < 1")
        for kw in kv_windows:
            if int(kw["seq_len"]) < q:
                raise RuntimeError(f"cases_sglang_mt: a verify window of seq_len {kw['seq_len']} < Q {q}")
        had = "_mt_verify_q" in self.__dict__
        prev = self.__dict__.get("_mt_verify_q")
        self.__dict__["_mt_verify_q"] = q
        try:
            return self.decode_kv(kv_windows, spare=spare, layouts=layouts)
        finally:
            if had:
                self.__dict__["_mt_verify_q"] = prev
            else:
                self.__dict__.pop("_mt_verify_q", None)

    def advance(self, kv, k=1):
        """The base ``advance`` for a decode kv; a verify kv: the step ``k`` verify steps later (prefix + k*Q) on the
        same requests and rows."""
        if not is_verify_kv(kv):
            return super().advance(kv, k)
        q = kv.q_per_req
        P = [p + int(k) * q for p in kv.prefix_lens]
        for t, p in zip(kv.token_ids, P):
            if p + q > int(t.shape[0]):
                raise RuntimeError(f"advance past the allocated tokens ({p + q} > {int(t.shape[0])})")
        return self._kv_verify(kv.token_ids, kv.req_rows, P, q)

    def fresh_kv(self, seq_lens, seed=None, index_seed=None, *, q=None):
        """The base ``fresh_kv``; with ``q``: a verify batch from position 0 whose request i has ``seq_lens[i]``
        prefix tokens and writes Q more (``seed`` pages through P + Q, as the base)."""
        if q is None:
            return super().fresh_kv(seq_lens, seed, index_seed)
        q = int(q)
        wins = []
        for i, P in enumerate(seq_lens):
            L = int(P) + q
            w = {"seq_len": L, "first_block": 0, "pages": seed[i][:L] if seed else None}
            if index_seed:
                w["index_k_pages"] = index_seed[i]
            wins.append(w)
        return self.verify_kv(wins, q)

    def kv_for_step(self, step):
        """The base's for a decode step; a verify step (``extra.verify``, checked): its memoized ``verify_kv``."""
        if step_verify(step) is None:
            return super().kv_for_step(step)
        key = id(step)
        if key not in self._kv_by_step:
            q, _ = verify_record(step)
            kws = (step.get("extra") or {}).get("kv_window")
            self._kv_by_step[key] = self.verify_kv(kws, q) if kws else None
        return self._kv_by_step[key]

    def phase_kv(self, rows, *, phase="decode", q=1):
        """A fresh batch of ``rows`` token rows for a stage: decode -> the base ``dummy_kv(rows)``; target_verify ->
        R = rows // q requests of prefix 1 writing q tokens each (TARGET_VERIFY, memoized; rows % q refused)."""
        ph = M.require_supported_phase(phase, "cases_sglang_mt.phase_kv")
        if ph == M.DECODE:
            return self.dummy_kv(rows)
        rows, q = int(rows), int(q)
        if q < 1 or rows < q or rows % q:
            raise RuntimeError(f"cases_sglang_mt: a {ph} stage of {rows} token rows is not R requests x Q={q}")
        key = (ph, rows, q)
        if key not in self._dummy:
            self._dummy[key] = self.fresh_kv([1] * (rows // q), q=q)
        return self._dummy[key]

    def stage_context_phase(self, kv, inputs, *, phase="decode", q=1):
        """The base ``stage_context`` (decode: exactly it) with ``phase_kv`` instead of ``dummy_kv`` without KV."""
        ph = M.require_supported_phase(phase, "cases_sglang_mt.stage_context_phase")
        if ph == M.DECODE:
            return self.stage_context(kv, inputs)
        import torch
        rows = next((int(v.shape[0]) for v in inputs.values() if torch.is_tensor(v) and v.dim()), 1)
        if kv is None:
            kv = self.phase_kv(rows, phase=ph, q=q)
        self.call_tokens(rows)
        return self.context(kv)

    # -- the call (verify) ----------------------------------------------------------------------

    def forward(self, kv, *args, **kwargs):
        """The base forward (and the top-k base's) for a decode kv. A verify kv: per-token top-k mappings."""
        if not is_verify_kv(kv):
            return super().forward(kv, *args, **kwargs)
        if getattr(self, "topk_own", False):
            return self._forward_verify_own(kv, *args, **kwargs)
        return self._forward_verify(kv, *args, **kwargs)

    def _forward_verify(self, kv, positions, partial_in, residual_in=None, prev_topk_indices=None, **_kw):
        """``cases_sglang.LayerEnv.forward`` on a verify kv: without a previous top-k the base itself; with one, a
        copy of it whose ``prev_topk_indices`` mapping is per token row (``verify_positions_to_topk``) instead of
        per request (the pinned base maps one row per request)."""
        if prev_topk_indices is None:
            return cs.LayerEnv.forward(self, kv, positions, partial_in, residual_in, None, **_kw)
        import torch
        lcs = cs.lcs
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            positions, partial_in = positions.clone(), partial_in.clone()
            residual_in = residual_in.clone() if residual_in is not None else None
        kw = {}
        for name, make in self._fwd_extra.items():
            kw[name] = make()
        prev = verify_positions_to_topk(prev_topk_indices, kv.token_ids, kv.prefix_lens, kv.q_per_req, lcs)
        snap = prev.clone()
        kw[lcs.PREV_TOPK_NAME] = prev
        with self.context(kv):
            hidden, stream = self.stream_in(kv, partial_in, residual_in)
            out = self.layer(positions, hidden, kv.fb, **kw)
        main, topk = lcs.split_out(out)
        if self.topk_passthrough or topk is not None:
            if topk is not prev:
                raise RuntimeError(f"cases_sglang: layer {self.index} returned top-k "
                                   f"{None if topk is None else list(topk.shape)}; the capture's layer "
                                   + ("hands its prev_topk_indices input on unchanged" if self.topk_passthrough else
                                      "returns none") + " (the next layer reads it)")
        branch, _ = lcs.owed_partial(main)
        # the shared top-k's CONTENTS must come back unchanged (the base's rule, sync-free)
        changed = (prev != snap).any()
        branch = branch * (1 + changed.to(branch.dtype))
        res = stream.residual
        if not capturing:
            branch, res = branch.clone(), res.clone()
        return branch, res

    def _forward_verify_own(self, kv, *args, **kwargs):
        """``cases_sglang_topk.TopkLayerEnv.forward`` on a verify kv: ``(branch, residual_out, positions)`` with the
        layer's own top-k ``[T, k]`` mapped per token row (``verify_to_positions``)."""
        import torch
        ct = base_module(True)
        capturing = torch.cuda.is_current_stream_capturing()
        luts = getattr(kv, "topk_luts", None)
        if luts is None:
            if capturing:
                raise RuntimeError("cases_sglang_mt: no top-k position tables for this verify batch (built per "
                                   "VerifyKV, outside any graph)")
            luts = kv.topk_luts = verify_luts(kv.token_ids, kv.prefix_lens, kv.q_per_req, ct.topk_out)
        sink = {}
        real = self.layer
        self.layer = ct._SplitTopk(real, sink)
        try:
            branch, res = self._forward_verify(kv, *args, **kwargs)
        finally:
            self.layer = real
        if sink.get("calls") != 1:
            raise RuntimeError(f"cases_sglang_topk: layer {self.index} called {sink.get('calls', 0)} times in one "
                               "forward")
        t, prev = sink.get("t"), sink.get("prev")
        if t is None or (prev is not None and t is prev):
            raise RuntimeError(
                f"cases_sglang_topk: layer {self.index} returned "
                + ("no top-k" if t is None else "its prev_topk_indices input")
                + f"; it must return its own top-k [T, k] (the capture's layer does: the next layers read it as "
                  f"{cs.lcs.PREV_TOPK_NAME})")
        pos = verify_to_positions(t, luts, ct.topk_out)
        if not capturing:
            pos = pos.clone()
        return branch, res, pos

    def _layout_ids(self, cap, n):
        """``n`` fresh token locations (positions 0..n-1) in the capture's PHYSICAL page order for a layer with its
        own index-K cache (``variant_harness/cases_sglang.LayerEnv._layout_ids``, ported: see the module doc)."""
        if base_has_layout(type(self), MTEnvMixin):
            return super()._layout_ids(cap, n)
        import torch
        lcs = cs.lcs
        ps = int(self.index_k[1])
        cap = torch.as_tensor(cap).to(device="cpu", dtype=torch.int64).reshape(-1)[:int(n)]
        cpages = lcs.index_k_pages_of(cap, ps).cpu()          # captured physical page of each logical page
        need = -(-int(n) // ps)
        fresh = self._alloc_tokens(need * ps)
        fpages = lcs.index_k_pages_of(fresh, ps).cpu()        # whole, aligned fresh pages (else ValueError)
        if int(fpages.shape[0]) != need:
            raise RuntimeError(f"cases_sglang_mt: {need * ps} fresh tokens span {int(fpages.shape[0])} index pages, "
                               f"not {need} (index page size {ps})")
        big = int(cpages.max()) + 1 if cpages.numel() else 0
        key = torch.cat([cpages, big + torch.arange(need - int(cpages.shape[0]), dtype=torch.int64)])
        new = torch.empty(need, dtype=torch.int64)
        new[torch.argsort(key)] = torch.sort(fpages).values
        pos = torch.arange(int(n), dtype=torch.int64)
        return (new[pos // ps] * ps + pos % ps).to(device=fresh.device)

    def decode_kv(self, kv_windows, *, spare=0, layouts=None):
        """The base ``decode_kv`` with a DSA row's fresh tokens in its capture's physical order (``_layout_ids`` of
        the window's ``block_ids``, or of ``layouts[i]``: the same row's ``block_ids`` at a later captured step,
        covering the spare positions); without index-K / ``block_ids`` the base's allocation."""
        if base_has_layout(type(self), MTEnvMixin):
            return super().decode_kv(kv_windows, spare=spare, layouts=layouts)
        token_ids, req_rows, lens = [], [], []
        for i, kw in enumerate(kv_windows):
            L, p0 = int(kw["seq_len"]), int(kw["first_block"])
            cap = layouts[i] if layouts is not None else kw.get("block_ids")
            if getattr(self, "index_k", None) is not None and cap is not None and p0 == 0:
                ids = self._layout_ids(cap, L + int(spare))
            else:
                ids = self._alloc_tokens(L + int(spare))
            row = self._req_row()
            self.r2t.req_to_token[row, :ids.shape[0]] = ids.to(self.r2t.req_to_token.dtype)
            if kw.get("pages") is not None:
                self._seed(self._layer_rows(ids[p0:L]), kw["pages"])
                self._seed_index_k(ids[:L], kw)
            token_ids.append(ids)
            req_rows.append(row)
            lens.append(L)
        return self._kv(token_ids, req_rows, lens)

    @staticmethod
    def _tokens_needed(meta):
        return int(cs.LayerEnv._tokens_needed(meta) + extra_tokens(meta) + verify_fresh_tokens(meta))

    @staticmethod
    def _req_rows_needed(meta):
        return int(cs.HARNESS_REQ_ROWS * max_reqs(meta))


class MTCasesMixin:
    """``DecoderCases`` of an MT task (see the module doc)."""

    _ENV = None          # the composed LayerEnv class
    _TOPK = False        # base = cases_sglang_topk

    def setup(self, h, meta, rank, world):
        # the base setup (cases_sglang.DecoderCases / cases_sglang_topk.TopkDecoderCases) with the MT LayerEnv
        # (tests pin the attribute set against the base's)
        task_meta = cs._task_meta(self.task) or dict(meta or {})
        if is_topk_task(task_meta, self.task) != bool(self._TOPK):
            raise RuntimeError(f"cases_sglang_mt: the task's meta {'asks for' if not self._TOPK else 'does not ask for'}"
                               " the top-k harness base, this class is built over the other one (load the module "
                               "from the task dir, or use classes_for(meta, task))")
        mod, name = self.target.split(":")
        layer_cls = getattr(importlib.import_module(mod), name)
        self.env = self._ENV.build(self.task, meta, rank, world, layer_cls, prefix=self.prefix,
                                   engine=dict((meta.get("regime") or {}).get("engine") or {}))
        cmp = meta.get("compare") or {}
        self.compare = cmp if cmp.get("form") == "decoder_residual" else None
        self.tap = None
        if self.compare and self.compare.get("router"):
            try:
                self.tap = cs.RouterTap(self.env.layer, self.compare["router"])
            except AttributeError:
                self.tap = None
        self.topk_ops = cs.install_sgl_topk_hooks()
        if self._TOPK:
            self._h = h

    # -- steps ----------------------------------------------------------------------------------

    def _mt_meta(self):
        m = cs._task_meta(self.task)
        if not m:
            raise RuntimeError(f"cases_sglang_mt: {self.task} has no meta.json (the deployed grid)")
        return m

    def task_phases(self):
        """The phases the task builds (``meta.mt.phases``)."""
        return M.phases_of(self._mt_meta())

    def _sig_entry(self, e, ref):
        """``(sig, T, min(ctx_list), idxs)`` of one deployed case (decode or verify: T token rows), its steps checked
        against the case (``case_step_problems``)."""
        idxs = M.steps_of(ref, e["sig"])
        if not idxs:
            raise RuntimeError(f"no captured step of case {e['sig']} in the reference index")
        bad = case_step_problems(ref, e, cs.cv)
        if bad:
            raise RuntimeError(f"cases_sglang_mt: the reference's steps do not match their case: {bad[:3]}")
        return (e["sig"], e["T"], min(e["ctx_list"]), idxs)

    def sigs(self):
        """[(sig, width T, min context, step indices)] for every deployed case, from ``ref["mk_cases"]``."""
        ref = self.env.ref
        memo = self.__dict__.get("_mt_sigs")
        if memo is not None and memo[0] is ref:
            return list(memo[1])
        check_ref_index(ref, task_manifest(self.task))
        out = [self._sig_entry(e, ref) for e in M.deploy_grid(self._mt_meta())]
        if not out:
            raise RuntimeError("cases_sglang_mt: the task deploys no case")
        self.__dict__["_mt_sigs"] = (ref, list(out))
        return out

    # -- sequences ------------------------------------------------------------------------------

    def _follows(self, prev, step):
        """The base rule (+1 per row) between decode steps; between verify steps of the same Q and R: every request
        +Q (accept-all chain); a decode and a verify step never follow each other."""
        a, b = step_verify(prev), step_verify(step)
        if a is None and b is None:
            return super()._follows(prev, step)
        if a is None or b is None or int(a["q_per_req"]) != int(b["q_per_req"]):
            return False
        q = int(a["q_per_req"])
        ka = (prev.get("extra") or {}).get("kv_window") or []
        kb = (step.get("extra") or {}).get("kv_window") or []
        if not ka or len(ka) != len(kb):
            return False
        return all(int(y["seq_len"]) == int(x["seq_len"]) + q for x, y in zip(ka, kb))

    def _seq_run(self, sigs):
        """The base ``_seq_run`` laying the run's rows out from its LAST step's ``block_ids`` (they cover the spare
        positions; ``variant_harness/cases_sglang.DecoderCases._seq_run``, ported: see the module doc). A verify run
        (consecutive verify steps, +Q each) gets (n-1)*Q spare tokens per request and ``advance`` by Q per step."""
        if base_has_layout(self._ENV, MTEnvMixin) and not _has_verify_sig(sigs):
            return super()._seq_run(sigs)
        best = []
        for sig, _, _, idxs in sigs:
            run, prev = [], None
            for i in idxs:
                s = self.steps[i]
                if prev is not None and self._follows(prev, s):
                    run.append(i)
                else:
                    run = [i]
                if len(run) > len(best):
                    best = list(run)
                if len(run) >= self.seq_steps:
                    break
                prev = s
            if len(best) >= self.min_seq_steps:
                break
        if len(best) < self.min_seq_steps:
            raise RuntimeError(f"no {self.min_seq_steps} consecutive captured steps (longest {len(best)}); "
                               "capture more --steps")
        first, last = self.steps[best[0]], self.steps[best[-1]]
        lay = [w.get("block_ids") for w in last["extra"]["kv_window"]]
        lay = lay if all(x is not None for x in lay) else None
        q = step_q(first)
        if q is None:
            kv0 = self.env.decode_kv(first["extra"]["kv_window"], spare=len(best) - 1, layouts=lay)
        else:
            verify_record(first)
            kv0 = self.env.verify_kv(first["extra"]["kv_window"], q, spare=(len(best) - 1) * q, layouts=lay)
        out = []
        for j, i in enumerate(best):
            s = self.steps[i]
            kv = kv0 if j == 0 else self.env.advance(kv0, j)
            out.append({"args": self.args(s, kv), "ref": self.ref_out(s)})
        return out

    def sequence_cases(self, h, meta):
        """The base's for a task without the verify phase. With it: the base's rule per phase (the first run of each
        phase's sigs; a DSA layer's runs per T at its largest context above the indexer's top-k, per phase: a
        verify T can equal a decode width), then the fresh sequences (decode and verify)."""
        if M.VERIFY not in self.task_phases():
            return super().sequence_cases(h, meta)
        arm = getattr(self, "_arm", None)          # the top-k base arms its judge first
        if arm is not None:
            arm(h)
        sigs = self.sigs()
        groups = [[x for x in sigs if _sig_phase(x[0]) == ph] for ph in M.PHASES]
        groups = [g for g in groups if g]
        out = []
        for g in groups:
            out += self._seq_run(g)
        if getattr(self.env, "index_k", None) is not None:
            k = cs.lcs.indexer_topk(self.env.layer)
            for g in groups:
                above = [x for x in g if k is not None and x[2] > k]
                if not above:
                    raise RuntimeError(f"cases_sglang: layer {self.env.index} owns an index-K cache but no frozen "
                                       f"{_sig_phase(g[0][0])} context exceeds the indexer's top-k ({k}): no check "
                                       "could see the index keys it writes; freeze a context > top-k")
                for w in sorted({x[1] for x in above}):
                    best = max((x for x in above if x[1] == w), key=lambda x: x[2])
                    out += self._seq_run([best])
        ftol = cs.fresh_tol(meta)
        return out + [dict(c, tol=ftol) if ftol else c for c in self.fresh_sequence()]

    def fresh_sequence(self, seed=300):
        """The base's for a task without the verify phase. With it: the base's decode fresh sequence (when the first
        sig is a decode case) and the verify one (``_fresh_verify``, at the first verify sig)."""
        if M.VERIFY not in self.task_phases():
            return super().fresh_sequence(seed)
        sigs = self.sigs()
        out = []
        if sigs and _sig_phase(sigs[0][0]) == M.DECODE:
            out += super().fresh_sequence(seed)
        ver = [x for x in sigs if _sig_phase(x[0]) == M.VERIFY]
        if ver:
            out += self._fresh_verify(ver[0], seed)
        return out

    def _fresh_verify(self, entry, seed):
        """Verify steps at the start of a sequence: step t (1..n) has prefix t per request and writes positions
        t..t+Q-1 (the ``[T]`` positions arg set to them: the frozen ``fresh_sequence`` rewrites only positions of R
        entries and would keep the captured ones), fresh floating-point args, every request on its own rows seeded
        with the captured window's first pages (``cases_sglang.DecoderCases.fresh_sequence``'s rule)."""
        import torch
        s = self.steps[entry[3][0]]
        ex = s.get("extra") or {}
        kws = ex.get("kv_window")
        if not kws or self.fresh_steps == 0:
            return []
        q, _ = verify_record(s)
        R = len(kws)
        n = int(self.fresh_steps) if self.fresh_steps else self.FRESH_STEPS
        if int(ex.get("window") or 0) > 1:
            n = min(n, int(ex["window"]) - 1 - q)
        if n < 1:
            return []
        need = n + q
        pages = [kw["pages"][torch.arange(need) % kw["pages"].shape[0]] for kw in kws]
        ipages = [kw["index_k_pages"] for kw in kws] if self.env.index_k is not None else None
        g = torch.Generator(device=self.env.device).manual_seed(seed)
        T = R * q
        out = []
        for t in range(1, n + 1):
            kv = self.env.fresh_kv([t] * R, seed=pages, index_seed=ipages, q=q)
            a, kw, _ = self.random_args(s, g, kv=kv)
            pos = torch.tensor(M.step_layout([t] * R, q, 0)["positions"], dtype=torch.int64)

            def at(x, pos=pos):
                if torch.is_tensor(x) and not x.is_floating_point() and x.dim() == 1 and x.numel() == T:
                    return pos.to(device=x.device, dtype=x.dtype)
                return x
            out.append({"sig": f"tv_fresh{t}", "args": (tuple(at(x) for x in a), {k: at(v) for k, v in kw.items()},
                                                        kv), "ref": None})
        return out

    def timing_cases(self, h, meta):
        """The base's timing cases (``m`` = T, the sig's token rows); a verify case's regime is its phase."""
        out = super().timing_cases(h, meta)
        for c in out:
            p = M.parse_sig(c.get("sig"))
            if p and p["phase"] != M.DECODE:
                c["regime"] = p["phase"]
        return out


def _sig_phase(sig):
    p = M.parse_sig(sig)
    return p["phase"] if p else M.DECODE


def _has_verify_sig(sigs):
    return any(isinstance(x, tuple) and x and _sig_phase(x[0]) == M.VERIFY for x in sigs or [])


_CLASSES = {}


def classes_for(meta, task=None):
    """``(DecoderCases, LayerEnv)`` of an MT task: the mixins over ``cases_sglang_topk`` (a top-k task) or
    ``cases_sglang``; one pair per base per process."""
    topk = is_topk_task(meta, task)
    if topk not in _CLASSES:
        b = base_module(topk)
        env_base = b.TopkLayerEnv if topk else b.LayerEnv
        cases_base = b.TopkDecoderCases if topk else b.DecoderCases
        tag = "Topk" if topk else ""
        env = type(f"MT{tag}LayerEnv", (MTEnvMixin, env_base), {"__module__": __name__})
        dc = type(f"MT{tag}DecoderCases", (MTCasesMixin, cases_base),
                  {"__module__": __name__, "_ENV": env, "_TOPK": topk})
        _CLASSES[topk] = (dc, env)
    return _CLASSES[topk]


# the names a generated cases.py reads (freeze_layer.render_cases(cases_module=HARNESS)): the classes of the task
# this file is vendored in
# PORT: the task root is the parent of this hooks/ dir (OLD: this file sat in the task root)
_META = _json(os.path.join(os.path.dirname(_D), "meta.json"))
DecoderCases, LayerEnv = classes_for(_META or {}, os.path.dirname(_D) if isinstance(_META, dict) else None)
