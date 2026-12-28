# WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa; container w3-glm53, the first drafter target GLM-5.3 NextN).
"""layer_hooks.py EXAMPLE for family sglang_dsa_draft (the NextN / MTP draft of a DSA model on SGLang, MKDRAFT3 G3).

EXAMPLE, NOT A DEPENDENCY: WRITTEN FOR SGLang 0.0.0+gca4bedfffa (commit ca4bedfffa). Copy it to
``<task>/layer_hooks.py`` (``layer/tools/vendor_hooks.py --shim sglang_dsa_draft/sglang_draft --task T``) after
``vendor_hooks.py --fw sglang --task T`` (a drafter task, ``meta.mt.schema`` mk.mt/2, also gets the drafter extras
``probe_seq_draft.py``, ``control_bodies_sglang.py``, ``mt_cases_draft.py``), then ``layer/tools/write_cases.py``
(stamps ``generator.sglang_draft``). The judge (``<task>/mk_ut/``) loads it as the OLD cases.py protocol and never
imports layer/examples.

What it wires:

* the capture: ``setup`` in generation mode checks the live draft worker against the declaration
  (``hooks/draft_capture_sglang.check_draft_worker``) BEFORE anything runs, installs the ``DraftRecorder`` on the live
  entry owner, lets the drafter harness generate the reference (its reference steps inside
  ``recorder.recording()``), then on rank 0 ``facts_writer.write_capture_facts`` and
  ``draft_capture_sglang.capture_finalize`` (facts/draft.json + the steps evidence, from the live objects and the
  observed tensors);
* ``control_body(kind, env)``: the custom controls of the family (``swap_entry_norms``, ``seed_row0``,
  ``seed_count_by_position``) from ``hooks/control_bodies_sglang.py`` ``DRAFT_CONTROL_BODIES``;
* ``probe_sequences(env, kind, phase, steps)``: ``hooks/probe_seq_draft.py`` (its ``build``, with the drafter case
  model ``hooks/mt_cases_draft.py``: the proven ``hooks/mt_cases.py`` has no drafter code and ``mk_ut/`` holds the
  judge's run-time half only);
* ``locate``: the entry owner the draft model holds (``model.model``).

* the probe hand-over (LA judge/probe.py "Drafter phases"): ``call_native``, ``draft_seed``, ``draft_carry``,
  ``draft_bind`` from ``HARNESS`` (``hooks/draft_harness_sglang.py``); ``probe_sequences`` gives probe_seq_draft the
  harness's ``ProbeEnv`` (probe_seq_draft.ENV_CALLS over the probe's hook env) and the vendored case model.

Rank output: the shim prints nothing itself; a rank's stdout / stderr (the drafter adapter's ``[mk_step]`` lines
included) go to ``mk_ut/rank_exec.py``'s per-rank temp log, NOT to the unittest process's stdout / stderr (g3_REPORT).

HARNESS = ``draft_harness_sglang`` (WRITTEN FOR ca4; MKDRAFT4: its generator ran the T07D capture plan on GPU): the
vehicle (G1 cut), the deployed engine with the speculative flags, the capture plan, SGLang's own scheduler steered at
the verify, the count probe. NOT written: the reference record and the replay (``setup`` without a recorder, ``call``,
``call_native``, ``draft_carry``, the probe's live pools): they raise ``Unverified`` (NotImplementedError naming the
unknown), so ``mkut run`` cannot finish a capture (no reference is saved) and nothing is recorded from guessed steps.
An entry the harness does not define raises NotImplementedError naming it.

SPEC (the agent fills it): target / prefix (the entry owner class; the checkpoint's draft layer prefix), contexts /
widths (meta.context_buckets / meta.widths), HARNESS (the drafter harness module in hooks/).
"""

import importlib.util
import os

_D = os.path.dirname(os.path.abspath(__file__))     # the task root
_H = os.path.join(_D, "hooks")                       # the method package (vendor_hooks.py --fw sglang)

# ---- SPEC (per row: the agent fills this block; T07D values) ---------------------------------------------------
SPEC = {"target": "sglang.srt.models.deepseek_nextn:DeepseekModelNextN", "prefix": "model.layers.78",
        "contexts": [1024, 8192], "widths": [1, 4, 6, 24]}
HARNESS = "draft_harness_sglang"    # the drafter generator / probe-env module in hooks/ (module doc)
# The hand-back's drafter legs (LA handback_check DRAFT_DRIVES) run only the axes declared here, and a declared drive
# must be backed by harness code that really varies that axis. MKDRAFT5: the harness drives variant_grid and num_reqs
# (GPU evidence in its DRIVES note); every leg that needs another drive (extend_as_deployed: every leg with
# draft_decode) stays refused.
DRAFT_HARNESS = {"schema": "mk.draft_harness/1", "drives": ["variant_grid", "num_reqs"]}
# ---- end SPEC -----------------------------------------------------------------------------------------------------


_MK_SIB = {}
_CAP = {}


def _hook_module(name):
    """``hooks/<name>.py`` by path, loaded once under a private name."""
    if name not in _MK_SIB:
        spec = importlib.util.spec_from_file_location(f"_mk_lhd_{name}", os.path.join(_H, f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MK_SIB[name] = m
    return _MK_SIB[name]


def _check_drives():
    """A declared drive the harness does not implement (its ``DRIVES``) refuses the import."""
    want = list(DRAFT_HARNESS["drives"])
    have = set(getattr(_hook_module(HARNESS), "DRIVES", ()) or ()) if HARNESS else set()
    bad = [d for d in want if d not in have]
    if bad:
        raise RuntimeError(f"DRAFT_HARNESS declares drives {bad} that the drafter harness ({HARNESS}) does not "
                           f"implement (its DRIVES {sorted(have)})")


if DRAFT_HARNESS["drives"]:
    _check_drives()


class _Missing:
    """A HARNESS without the entry: every attribute raises NotImplementedError naming it."""

    def __init__(self, entry, why):
        self.entry, self.why = entry, why

    def __getattr__(self, name):
        raise NotImplementedError(f"layer_hooks.{self.entry}: {self.why}")


def _harness(entry):
    if not HARNESS:
        return _Missing(entry, "no drafter harness (SPEC HARNESS None)")
    H = _hook_module(HARNESS)
    if callable(getattr(H, entry, None)):
        return H
    return _Missing(entry, f"hooks/{HARNESS}.py does not define {entry} (the drafter replay harness is not written)")



# -- rank protocol ---------------------------------------------------------------------------------------------------
REPLAY = "draft_replay_sglang"      # the reference record + replay module in hooks/ (module doc)
_C = None                           # the replay's DraftCases (setup without capture)


def setup(h, meta, rank, world):
    global _C
    fw = _hook_module("facts_writer")
    capture = fw.capture_writes_facts(_D)
    if not HARNESS:
        raise NotImplementedError("layer_hooks.setup: no drafter harness (SPEC HARNESS None)")
    H = _hook_module(HARNESS)
    R = _hook_module(REPLAY)
    # the generator runs in the capture (facts written) and whenever the reference is asked for in generation mode
    # without a cached copy (synth_ref repro: a second generation into another cache dir, facts NOT written); every
    # other setup is the replay of the cached reference
    if not capture and not _generating(meta, rank):
        _C = R.cases_class()(_D, **SPEC)
        _C.setup(h, meta, rank, world)
        return
    dc = _hook_module("draft_capture_sglang")
    worker = H.draft_worker(h, meta, rank, world)
    nextn, _, _ = dc.check_draft_worker(worker, meta)          # before any draft step runs
    seed = ((meta.get("mt") or {}).get("draft") or {}).get("seed") or {}
    rec = dc.DraftRecorder(nextn, Q=worker.speculative_num_draft_tokens, chain=worker.speculative_num_steps - 1,
                           reuse=bool(worker.index_share_for_mtp_iteration),
                           width=worker.dsa_seed_topk_width if seed.get("reuse") else None,
                           count_probe=getattr(H, "count_probe", None)).install()
    tap = R.RefTap(nextn, rec, Q=worker.speculative_num_draft_tokens).install()
    canon = R.canonical_indexer(nextn)      # the indexer's top-k in canonical order (replay: the same rule)
    try:
        H.setup(h, meta, rank, world, recorder=rec)
    finally:
        for hd in canon:
            hd.remove()
        tap.remove()
        rec.remove()
    if len(tap.steps) != len(rec.rows):
        raise RuntimeError(f"layer_hooks.setup: {len(tap.steps)} reference steps != {len(rec.rows)} recorded draft steps")
    R.save_reference(_D, rank, R.reference(tap.steps, H._STATE["plan"], nextn, meta), meta)
    if not capture:         # a repro generation: the reference only (facts are the capture's)
        return
    if int(rank) == 0:      # the entry owner's tensor formats (generate_meta: the router's gate, its near-tie band)
        import json
        os.makedirs(os.path.join(_D, "facts"), exist_ok=True)
        with open(os.path.join(_D, "facts", "loaded_formats.rank0.json"), "w") as fh:
            json.dump(R.loaded_formats(nextn), fh, indent=1)
    fw.write_capture_facts(_D, rank, world)
    _CAP["written"] = dc.capture_finalize(_D, rank, rec, worker, meta, prune_result=getattr(H, "prune_result", None))


def _generating(meta, rank):
    """Generation mode (``synth_ref.may_generate``) without a cached reference of this rank (``synth_ref.cached``)."""
    spec = importlib.util.spec_from_file_location("_mk_lhd_synth_ref", os.path.join(_D, "mk_ut", "synth_ref.py"))
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    return bool(sr.may_generate()) and sr.cached(_D, meta, rank) is None


def _cases(entry):
    if _C is None:
        raise NotImplementedError(f"layer_hooks.{entry}: no replay (setup ran the capture, or did not run)")
    return _C


def teardown():
    if _C is not None:
        _C.teardown()


def call(args):
    return _cases("call").call(args)


def compare_call(args):
    return _cases("compare_call").compare_call(args)


def capture_context():
    return _cases("capture_context").capture_context()


def eager_cases(h, meta):
    return _cases("eager_cases").eager_cases(h, meta)


def sequence_cases(h, meta):
    return _cases("sequence_cases").sequence_cases(h, meta)


def kv_write_cases(h, meta):
    return _cases("kv_write_cases").kv_write_cases(h, meta)


def kv_written(args, cache=None):
    return _cases("kv_written").kv_written(args, cache)


def kv_format():
    return _cases("kv_format").kv_format()


def timing_cases(h, meta):
    return _cases("timing_cases").timing_cases(h, meta)


def random_shapes(h, meta):
    return _cases("random_shapes").random_shapes(h, meta)


def independence_pair(h, meta):
    return _cases("independence_pair").independence_pair(h, meta)


def replay(h, meta):
    return _cases("replay").replay(h, meta)


def informative(out, with_alt=True):
    return _cases("informative").informative(out, with_alt)


def screen_note():
    return _cases("screen_note").screen_note()


def replay_draws_spec(h, meta):
    return _cases("replay_draws_spec").replay_draws_spec(h, meta)


def set_draw_seeds(replay=None):
    return _cases("set_draw_seeds").set_draw_seeds(replay)


# -- judge entries ---------------------------------------------------------------------------------------------------
def kv_rows(layer, args, kwargs):
    """``{kv.json key: (storage, dim, rows)}`` of the DRAFT pool rows the running replayed call writes
    (``draft_replay_sglang.kv_rows`` of the step being called: the MLA latent rows at its positions, the index-K pages
    holding them)."""
    env = _cases("kv_rows").env
    kv = getattr(env, "_calling", None)
    if kv is None:
        raise RuntimeError("layer_hooks.kv_rows: no replayed draft step is running")
    return _hook_module(REPLAY).kv_rows(env, kv)


def split_out(out, args, kwargs):
    """(branch, residual) the judge's generic output controls perturb: the pair the running replayed call handed to
    SGLang's residual stream (``draft_replay_sglang.active_tap``: what the UT compares), not the post-norm return."""
    tap = _hook_module(REPLAY).active_tap()
    return tap.branch, tap.residual


def join_out(out, args, kwargs, branch, residual):
    """Put a perturbed pair back where the replayed call reads it; the return itself is unchanged."""
    tap = _hook_module(REPLAY).active_tap()
    tap.branch, tap.residual = branch, residual
    return out


def locate(model, layer_index):
    """The entry owner the draft model holds (``DeepseekV3ForCausalLMNextN.model``); ``layer_index`` is the draft
    layer's (one per model: never a list lookup)."""
    return _hook_module("draft_capture_sglang").entry_owner(type("_R", (), {"model": model})())


def probe_sequences(env, kind, phase, steps):
    """Module B probe sequences of a drafter phase: ``hooks/probe_seq_draft.py`` ``build`` (API and checks unchanged)
    on the harness's ``ProbeEnv`` over the probe's hook env (ENV_CALLS; the probe's env carries none of them) with the
    drafter case model ``hooks/mt_cases_draft.py``; ``steps``: the count the probe asks for (its env's ``steps`` is
    the generic default). Unverified pieces raise NotImplementedError: Module B blocks the phase."""
    P = _hook_module("probe_seq_draft")
    H = _harness("ProbeEnv")
    live = getattr(H, "probe_live", None)
    penv = H.ProbeEnv(env, _D, live=live(env) if callable(live) else live)
    return P.build(_ProbeCases, penv, getattr(env, "meta", None), P.seq_name(kind, phase), phase, int(steps or 0),
                   MT=_hook_module("mt_cases_draft"))


# -- the probe's drafter hand-over (LA judge/probe.py "Drafter phases") -------------------------------------------------
def call_native(args):
    """The framework's own entry + layer on ``args`` (never the candidate)."""
    return _harness("call_native").call_native(args)


def draft_seed(step, out):
    """The extend's seed [T, W] as the framework's capture holds it (``out``'s seed_out), W = meta.mt.draft.seed.width."""
    return _harness("draft_seed").draft_seed(step, out, _seed_width())


def draft_carry(step, out):
    """{hidden_prev, input_embeds} the framework hands the next draft decode step."""
    return _harness("draft_carry").draft_carry(step, out)


def draft_bind(step, carry):
    """The carry into the decode step's args, in place (same KV object)."""
    return _harness("draft_bind").draft_bind(step, carry)


def _seed_width():
    import json
    with open(os.path.join(_D, "meta.json")) as fh:
        w = (((json.load(fh).get("mt") or {}).get("draft") or {}).get("seed") or {}).get("width")
    if not isinstance(w, int) or isinstance(w, bool):
        raise NotImplementedError(f"layer_hooks.draft_seed: meta.mt.draft.seed.width {w!r} (no seed reuse declared)")
    return w


def control_body(kind, env):
    """Context manager of the custom control ``kind`` over ``env["layer"]`` (the entry owner):
    ``hooks/control_bodies_sglang.py`` ``DRAFT_CONTROL_BODIES[kind]`` (``draft_capture_sglang.control_body``).
    RuntimeError for any other kind."""
    return _hook_module("draft_capture_sglang").control_body(kind, env, _hook_module("control_bodies_sglang"))


class _ProbeCases:
    """build's ``cases`` argument (the drafter sequences take everything from the env)."""
