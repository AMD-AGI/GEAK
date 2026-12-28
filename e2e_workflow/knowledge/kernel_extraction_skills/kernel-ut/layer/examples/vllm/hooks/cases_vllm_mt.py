# ported from: kernel_workflow/layer/scripts/cases_vllm_mt.py @044c6464; changes: generator presence checked in hooks/ (this dir); manifest read from <task>/cases.json (D-4). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""vLLM decoder-layer harness of a multi-batch (``mt_cases``) layer task (vendored into such a task and pinned;
``meta.layer_harness == mt_cases.HARNESS_VLLM``).

``cases_vllm.py`` (pinned, unchanged) generates its reference with ``prefix_live.generate`` (one context for every
row of a case) and finds a sig's steps with ``steps_near`` (row 0's seq_len near ``ctx + 1``, row count == width).
A task with per-request contexts (``ctx_list``) needs neither guess. This module extends it without changing it:

* generator routing: the private ``cases_vllm`` module this harness drives gets ``_load`` wrapped
  (``wrap_loader``, as ``weights_share.wrap_loader`` does): the ``prefix_live`` module ``LayerEnv.build`` loads from
  the task has its ``generate`` routed to the task's ``prefix_live_mt.generate_mt`` (per-row contexts, the
  ``ref["mk_cases"]`` index). A task without ``prefix_live_mt.py`` is refused.
* ``MTDecoderCases.sigs()``: one ``(sig, T, C, step indices)`` per ``mt_cases.deploy_grid`` case of the task (the
  uniform decode grid from the cases.py SPEC widths x contexts, then ``meta.mt``'s mixes), its steps ONLY from
  ``ref["mk_cases"]`` (``mt_cases.steps_of``); refused (RuntimeError) when the reference has no valid index for the
  task's manifest, a deployed case has no steps, or a step's recorded per-row seq_lens are not the case's
  (``mt_cases.step_layout``: ctx_r + t + 1 for decode). C is the case's bucket label (max(ctx_list)).
* every other hook is ``cases_vllm.DecoderCases``' (they all read ``sigs()``; see ``AUDIT``).

``DecoderCases`` / ``LayerEnv`` are the names a rendered ``cases.py`` reads (``freeze_layer.render_cases``).

Phase B (``target_verify``): ``sigs()`` selects verify cases exactly like decode ones (``mk_cases`` only; per-request
seq_lens = P_r + Q, vLLM's convention, plus ``verify_step_problems``: the recorded metadata's query_start_loc stride
Q / max_query_len Q / num_actual_tokens T / T slots). The REPLAY of a verify case on vLLM is not built (see
``VERIFY_REPLAY_MISSING``): a task whose grid holds a verify case is refused (NotImplementedError) at setup on a
replay process, before anything is built, and by every case hook; on the generator process (``synth_ref build``:
``MK_UT_LITE_GENERATE=1``) setup still runs so its reference (``prefix_live_mt``) can be generated and indexed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))


def _sibling(name):
    """``<name>.py`` next to this file, by path, under a private module name (never the module a test or another
    harness imported as ``cases_vllm``: its ``_load`` is wrapped below), loaded once per process."""
    key = f"_cvmt_{name}"
    path = os.path.join(_D, f"{name}.py")
    m = sys.modules.get(key)
    if m is not None and os.path.realpath(getattr(m, "__file__", "") or "") == os.path.realpath(path):
        return m
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return mod


cv = _sibling("cases_vllm")
mt = _sibling("mt_cases")
HARNESS = mt.HARNESS_VLLM
GENERATOR = "prefix_live_mt"

# Every consumer of steps_near / sigs / width in cases_vllm.DecoderCases, for an R-row case with per-request
# contexts (decode, Q = 1; T = R). ok = correct as is once sigs() comes from mk_cases.
AUDIT = {
    "steps_near": "not used: sigs() selects through ref['mk_cases'] (row 0's seq_len would misfile a mix)",
    "sigs": "replaced (mk_cases, every deploy_grid case, per-row seq_lens checked)",
    "eager_cases": "ok: first eager_per_sig steps of each case",
    "sequence_cases": "ok: consecutive_run / follows check every row grew by 1 in the same blocks (per row); the "
                      "first sig with a long-enough run is the uniform grid's",
    "_sequence_multi": "ok: follows_caches per row per cache; run_kv plans each window by its own seq_len",
    "kv": "ok: decode_kv one slot per row (slot_mapping[:R] = R decode slots), windows per row",
    "fresh_sequence/_fresh_multi": "ok: fresh caches from position 0 on R rows ([t] * R), independent of ctx_list",
    "timing_cases": "ok: m = T = R; regime from the case's phase (decode unchanged)",
    "random_shapes/independence_pair": "ok: per case / first case",
    "replay": "ok: largest (T, C); a mix's C is max(ctx_list)",
    "index_set_hooks": "ok: token count from positions.shape[0]",
    "step_num_tokens/forward_context": "ok for decode (seq_lens.numel() == T); phase B (verify) must override",
}

# What a vLLM verify REPLAY still needs (every item is frozen cases_vllm / fw_vllm code that assumes one token per
# sequence, or a config without speculation). Until all are built, a task deploying a verify case is refused.
VERIFY_REPLAY_MISSING = (
    "worker config: LayerEnv.build's VllmConfig (fw_vllm.runtime from meta.regime.engine) has no speculative_config; "
    "fw_vllm_verify.apply_speculative must set it before init_caches creates the builders (else the Q-token rows are "
    "prefills to them)",
    "metadata: LayerEnv.build_metadata / metadata -> fw_vllm.decode_group_metadata / single_cache_metadata build "
    "max_query_len 1, query_start_loc arange(R+1), num_actual_tokens R; verify needs "
    "fw_vllm_verify.verify_group_metadata / verify_single_cache_metadata",
    "KV of a step: DecoderCases.kv / LayerEnv.decode_kv / run_kv take one slot per sequence (slot_mapping[:R], "
    "pos = seq_len - 1); verify writes Q slots per request (positions seq_len - Q .. seq_len - 1, slot_mapping [T])",
    "DecodeKV / MultiKV carry one position per sequence (LayerEnv._multi: seq_lens - 1); verify needs positions [T]",
    "token count: LayerEnv.forward_context / forward / call_tokens / step_num_tokens / profile_run use "
    "seq_lens.numel() (= R) as num_tokens; verify needs T = R * Q",
    "fresh KV: LayerEnv.fresh_kv / fresh_multi_kv, DecoderCases.fresh_sequence / _fresh_multi build 1-token "
    "sequences; sequence_cases' consecutive_run / follows / follows_caches chain steps by +1, verify by +Q",
    "stage harness: LayerEnv.phase_kv / stage_context_phase raise NotImplementedError for target_verify",
)


# ---------------------------------------------------------------------------------------------------------
# generator routing
# ---------------------------------------------------------------------------------------------------------

def wrap_loader(load):
    """``cases_vllm._load`` with the task's ``prefix_live`` routed to its ``prefix_live_mt`` (``install``)."""
    if getattr(load, "_mk_mt", False):
        return load

    def _load(task_dir, name):
        mod = load(task_dir, name)
        if name == "prefix_live":
            if not os.path.isfile(os.path.join(_D, f"{GENERATOR}.py")):     # PORT: hooks/ (was the task dir)
                raise RuntimeError(f"{task_dir}: an MT task ({HARNESS}) without {GENERATOR}.py: its reference "
                                   "cannot be generated (re-vendor the task: task_scaffold / freeze_layer)")
            load(task_dir, GENERATOR).install(mod)
        return mod

    _load._mk_mt = True
    return _load


cv._load = wrap_loader(cv._load)


# ---------------------------------------------------------------------------------------------------------
# sigs from the reference index
# ---------------------------------------------------------------------------------------------------------

def _json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def task_meta(task, meta=None):
    """The layer task's own meta.json (as ``LayerEnv.build`` reads it), else ``meta``."""
    return _json(os.path.join(task, "meta.json")) or dict(meta or {})


def grid_of(meta, widths=None, contexts=None):
    """``mt_cases.deploy_grid`` of ``meta`` with its uniform decode grid from ``widths`` x ``contexts`` when given
    (the cases.py SPEC: a handback variant narrows them there). RuntimeError on an invalid ``meta.mt``."""
    m = dict(meta or {})
    bad = mt.meta_problems(m)
    if bad:
        raise RuntimeError(f"{HARNESS}: {'; '.join(bad)}")
    if widths is not None:
        m["widths"] = [int(w) for w in widths]
    if contexts is not None:
        m["context_buckets"] = [int(c) for c in contexts]
    grid = mt.deploy_grid(m)
    if not grid:
        raise RuntimeError(f"{HARNESS}: the task deploys no case (widths {m.get('widths')}, contexts "
                           f"{m.get('context_buckets')}, mt {m.get('mt')})")
    return grid


def _ints(v):
    if v is None:
        return None
    v = v.tolist() if hasattr(v, "tolist") else v
    return [int(x) for x in v] if isinstance(v, (list, tuple)) else [int(v)]


def _md_records(extra):
    """The per-cache metadata records of a step (``kv_caches`` entries, else the legacy flat extra)."""
    ex = extra or {}
    if isinstance(ex.get("kv_caches"), list):
        return [e for e in ex["kv_caches"] if isinstance(e, dict)]
    return [ex]


def verify_step_problems(extra, lay):
    """Why a recorded step is not the verify batch ``lay`` (``mt_cases.step_layout``) ([] = it is): every recorded
    metadata field present (``layer_capture._MD_FIELDS``) must be the verify batch's -- query_start_loc stride Q,
    max_query_len Q, num_actual_tokens T, T slots. A field the backend's metadata does not keep is not recorded and
    not checked; the per-request seq_lens (P + Q) are checked by ``mt_sigs`` through ``cases_vllm.step_seq_lens``
    (a backend's own ``seq_lens`` field may be in other units, e.g. a compressed cache's)."""
    out = []
    want = {"query_start_loc": lay["query_start_loc"], "max_query_len": [lay["Q"]], "num_actual_tokens": [lay["T"]]}
    for rec in _md_records(extra):
        name = rec.get("key") or rec.get("layer_name") or "?"
        for f, w in want.items():
            got = _ints(rec.get(f))
            if got is not None and got != w:
                out.append(f"cache {name}: recorded {f} {got[:8]} != the verify batch's {w[:8]}")
        sm = rec.get("slot_mapping")
        if sm is not None:
            n = int(sm.numel()) if hasattr(sm, "numel") else len(sm)
            if n != lay["T"]:
                out.append(f"cache {name}: recorded slot_mapping has {n} slots, the verify batch writes {lay['T']}")
    return out


def decode_step_problems(extra, lay):
    """Why a recorded step of a DECODE case is not one token per request ([] = it is not shown to be otherwise):
    a recorded ``max_query_len`` must be 1 and a recorded ``num_actual_tokens`` must equal the record's request
    count (its ``query_start_loc`` length - 1 when recorded, else the case's R). A spec-decode verify step (R x Q
    rows, e.g. one ``layer_capture.install_from_env`` took through ``MK_CAPTURE_MAX_TOKENS`` alone) recorded as a
    decode step is refused here. An old / uniform decode record without those fields is not checked."""
    out = []
    for rec in _md_records(extra):
        name = rec.get("key") or rec.get("layer_name") or "?"
        mq = _ints(rec.get("max_query_len"))
        if mq is not None and mq != [1]:
            out.append(f"cache {name}: recorded max_query_len {mq[:8]} != 1 (more than one query token per request)")
        nt = _ints(rec.get("num_actual_tokens"))
        if nt is not None:
            qsl = _ints(rec.get("query_start_loc"))
            n_req = len(qsl) - 1 if qsl else lay["R"]
            if nt != [n_req]:
                out.append(f"cache {name}: recorded num_actual_tokens {nt[:8]} != its {n_req} request(s) (more than "
                           "one query token per request)")
    return out


def mt_sigs(ref, man, grid):
    """``[(sig, T, C, step indices)]`` of every case of ``grid`` (``deploy_grid`` entries), its steps from
    ``ref["mk_cases"]`` only. RuntimeError (fail closed): no index / an index that is not the manifest's
    (``mt_cases.ref_index_problems``), a case whose index entries are another shape, a case without steps, a step whose
    recorded per-row seq_lens are not ``step_layout(ctx_list, Q, t).seq_lens``, a verify step whose metadata is not
    the verify batch's (``verify_step_problems``), a decode step whose metadata shows more than one query token per
    request (``decode_step_problems``)."""
    cv.refuse_multi_cache(ref)
    bad = mt.ref_index_problems(ref, man)
    if bad:
        raise RuntimeError(f"{HARNESS}: the reference is not indexed for this task's manifest ({'; '.join(bad[:3])}): "
                           f"regenerate it with {GENERATOR} (synth_ref build)")
    steps = ref["steps"]
    out = []
    for e in grid:
        ents = [x for x in ref[mt.REF_KEY] if x.get("sig") == e["sig"]]
        if not ents:
            raise RuntimeError(f"{HARNESS}: no captured step for case {e['sig']} (not in the reference's "
                               f"{mt.REF_KEY}; the manifest does not hold the deployed case)")
        idxs = []
        for x in ents:
            got = (mt.phase_of(x.get("phase")), int(x.get("R", -1)), int(x.get("Q", -1)),
                   [int(c) for c in x.get("ctx_list") or []])
            want = (e["phase"], e["R"], e["Q"], list(e["ctx_list"]))
            if got != want:
                raise RuntimeError(f"{HARNESS}: case {e['sig']} seed {x.get('seed')}: indexed as (phase, R, Q, "
                                   f"ctx_list) {got}, the task deploys {want}")
            for t in range(int(x["steps"])):
                i = int(x["first_step"]) + t
                sl = cv.step_seq_lens(steps[i].get("extra"))
                lay = mt.step_layout(e["ctx_list"], e["Q"], t)
                if sl != lay["seq_lens"]:
                    raise RuntimeError(f"{HARNESS}: case {e['sig']} seed {x.get('seed')} step {t} (reference step "
                                       f"{i}): recorded seq_lens {sl[:8]} != the case's {lay['seq_lens'][:8]}")
                bad = verify_step_problems(steps[i].get("extra"), lay) if e["phase"] == mt.VERIFY else []
                if bad:
                    raise RuntimeError(f"{HARNESS}: case {e['sig']} seed {x.get('seed')} step {t} (reference step "
                                       f"{i}) is not the verify batch: {'; '.join(bad[:3])}")
                bad = decode_step_problems(steps[i].get("extra"), lay) if e["phase"] == mt.DECODE else []
                if bad:
                    raise RuntimeError(f"{HARNESS}: case {e['sig']} seed {x.get('seed')} step {t} (reference step "
                                       f"{i}) is not a decode step (one token per request): {'; '.join(bad[:3])}")
                idxs.append(i)
        if not idxs:
            raise RuntimeError(f"{HARNESS}: case {e['sig']} has no recorded steps")
        out.append((e["sig"], e["T"], e["ctx"], idxs))
    return out


# ---------------------------------------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------------------------------------

GENERATE_ENV = "MK_UT_LITE_GENERATE"        # synth_ref.GENERATE_ENV: "1" on the reference generator's pool


def verify_cases(grid):
    """The verify cases of a grid (``deploy_grid`` entries)."""
    return [e for e in grid if e["phase"] == mt.VERIFY]


def verify_replay_refusal(grid):
    """The NotImplementedError message for a grid holding verify cases (None without one)."""
    v = verify_cases(grid)
    if not v:
        return None
    return (f"{HARNESS}: the task deploys target_verify cases {[e['sig'] for e in v][:4]}: their replay on vLLM is "
            "not built (phase B: the verify metadata, fw_vllm_verify, and the generator are; the harness is not). "
            "Missing: " + " | ".join(VERIFY_REPLAY_MISSING))


class MTLayerEnv(cv.LayerEnv):
    """``cases_vllm.LayerEnv`` (unchanged) plus the phase interface of the MT stage harness (notes/PLAN_B.md §6).
    The private ``cases_vllm`` builds this class (``cv.LayerEnv`` rebound below), so every env of this harness has
    it; no decode method is overridden."""

    def task_meta(self):
        return task_meta(getattr(self, "task", None) or "")

    def task_phases(self):
        return mt.phases_of(self.task_meta())

    def task_q(self):
        """The task's verify Q (``meta.mt.verify.q_per_req``), 1 without a verify phase."""
        v = (mt.mt_of(self.task_meta()) or {}).get("verify") or {}
        return int(v.get("q_per_req") or 1)

    def phase_kv(self, rows, *, phase="decode", q=1):
        raise NotImplementedError(self._phase_message("phase_kv", phase))

    def stage_context_phase(self, kv, inputs, *, phase="decode", q=1):
        raise NotImplementedError(self._phase_message("stage_context_phase", phase))

    @staticmethod
    def _phase_message(what, phase):
        if mt.phase_of(phase) == mt.DECODE:
            return (f"{HARNESS}: LayerEnv.{what}: the vLLM stage harness builds decode batches / contexts itself "
                    "(stage_cases._ctx); this hook is for target_verify only")
        return (f"{HARNESS}: LayerEnv.{what}({phase}): verify stage batches on vLLM are not built. Missing: "
                + " | ".join(VERIFY_REPLAY_MISSING))


cv.LayerEnv = MTLayerEnv


class MTDecoderCases(cv.DecoderCases):
    """``cases_vllm.DecoderCases`` whose sigs are the task's deployed MT cases (module docstring)."""

    _mt_meta = None
    _mt_cache = None

    def setup(self, h, meta, rank, world):
        self._mt_meta = task_meta(self.task, meta)
        self._mt_cache = None
        self.__dict__.pop("_mt_refusal", None)
        grid = grid_of(self._mt_meta, self.widths, self.contexts)  # an invalid meta.mt: refused before anything is built
        refusal = verify_replay_refusal(grid)
        if refusal and os.environ.get(GENERATE_ENV) != "1":
            raise NotImplementedError(refusal)          # a replay process: before anything is built
        super().setup(h, meta, rank, world)
        self.sigs()             # fail closed at setup: no / a foreign index, a missing case

    def _refuse_verify(self):
        if self.__dict__.get("_mt_refusal") is None:
            self._mt_refusal = (verify_replay_refusal(self.mt_grid()),)
        if self._mt_refusal[0]:
            raise NotImplementedError(self._mt_refusal[0])

    def eager_cases(self, h, meta):
        self._refuse_verify()
        return super().eager_cases(h, meta)

    def sequence_cases(self, h, meta):
        self._refuse_verify()
        return super().sequence_cases(h, meta)

    def fresh_sequence(self, seed=300):
        self._refuse_verify()
        return super().fresh_sequence(seed)

    def kv_write_cases(self, h, meta):
        self._refuse_verify()
        return super().kv_write_cases(h, meta)

    def random_shapes(self, h, meta):
        self._refuse_verify()
        return super().random_shapes(h, meta)

    def independence_pair(self, h, meta):
        self._refuse_verify()
        return super().independence_pair(h, meta)

    def replay(self, h, meta):
        self._refuse_verify()
        return super().replay(h, meta)

    def kv(self, step, cache=None, pages=True):
        self._refuse_verify()
        return super().kv(step, cache=cache, pages=pages)

    def mt_grid(self):
        return grid_of(self._mt_meta if self._mt_meta is not None else task_meta(self.task),
                       self.widths, self.contexts)

    def manifest(self):
        man = _json(os.path.join(self.task, "cases.json"))     # PORT(D-4): was ut_manifest.json
        if not isinstance(man, dict):
            raise RuntimeError(f"{HARNESS}: {self.task} has no cases.json (the reference index is checked "
                               "against it)")
        return man

    def sigs(self):
        ref = self.env.ref
        if self._mt_cache is None or self._mt_cache[0] is not ref:
            self._mt_cache = (ref, mt_sigs(ref, self.manifest(), self.mt_grid()))
        return list(self._mt_cache[1])

    def case_of(self, sig):
        """The ``deploy_grid`` entry of ``sig`` (phase, R, Q, T, ctx_list, ...)."""
        for e in self.mt_grid():
            if e["sig"] == sig:
                return e
        raise KeyError(sig)

    def timing_cases(self, h, meta):
        self._refuse_verify()
        out = super().timing_cases(h, meta)
        for c in out:
            ph = self.case_of(c["sig"])["phase"]
            if ph != mt.DECODE:
                c["regime"] = ph
        return out


# the names a generated cases.py reads (freeze_layer.render_cases(cases_module=HARNESS))
DecoderCases = MTDecoderCases
LayerEnv = MTLayerEnv


def __getattr__(name):
    """Any other ``cases_vllm`` name (a hand-written cases.py may read helpers through this module)."""
    return getattr(cv, name)
