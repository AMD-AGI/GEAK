#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/freeze_layer.py @044c6464 (OLD generate's meta part; changes: listed below) --
# UNIT / TIE_DRAWS:354, INT_DTYPES:426,
# routing_table:437, router_table_modules:468, router_spec:474, tie_threshold:532, _forward_names:571, compare_spec:579,
# _decoder_residual_spec:604, hidden_partial:624, _with_tie:658, the carried form :667-897 (_flat, _param_values,
# _step_seq_lens, _same, _rel, _median, draw_policy, io_roles, fold_bases, _base_value, carried_spec), the returned top-k
# :2195-2391 (skips_topk, topk_consumers, returns_own_topk, add_topk_out, unchecked_topk, _mt_topk), _model_config:421,
# step_generate:3216 meta part. Changes: every def is tagged ``# from:`` (body equal to OLD unless the tag lists a
# ``cut:``) or ``# new:``; tie_threshold -> router_tie_fact over the gate weight / bias tensors of the pinned pruned
# checkpoint (OLD read them through contract_stage.Session, rank 0 rebuilt on the GPUs) and returns the per-step samples
# facts/router_tie.json records (S11t, DESIGN_DELTAS D-7); the vLLM target_verify guard is <task>/hooks/vllm_tv_guard.py
# and topk_out.py <task>/hooks/topk_out.py (OLD: the scripts dir / vendored task files); the "top-k harness vendored"
# test reads <task>/layer_hooks.py + <task>/hooks/ (OLD: cases.py + task root); hidden_partial is recorded under
# meta.agent (never a judge option); the CLI also rewrites the two facts OLD's lite_convert wrote after generate from
# the generate-time meta (act_stats.json pools of meta.io, topk_out.json of meta.compare.topk_out) through the task's
# own hooks/facts_writer.py. Method code (layer/examples; the judge never imports it).
"""The generate step's meta (DESIGN_DELTAS D-6): OLD ``Freeze.step_generate``'s ``meta.compare`` for the three compare
forms OLD wrote, its ``meta.io`` / ``meta.topk_io``, the router near-tie band and its samples ``facts/router_tie.json``.

Forms (OLD ``compare_spec``: ``decoder_residual`` first, else ``carried``):

* ``decoder_residual`` -- a layer called with ``(..., hidden_states, residual)`` that returns two tensors shaped like
  ``hidden_states``: hidden / residual arg, ``unit``, ``router`` + ``tie_rel``;
* ``carried`` -- a layer whose every output is a carried stream (``io_roles``: each output paired, in order, with the
  same-shape same-dtype float arg it replaces in the next layer's call; e.g. DeepSeek-V4 mHC ``(x, positions,
  input_ids, post_mix, res_mix, residual)``): per output rule ``increment`` (the stream the layer adds to, over its
  arg or a captured boundary output that folds the inputs, ``fold_bases``) or ``own``; ``meta.io`` = the arg roles
  (``carried`` + draw policy, ``context`` positions / ids / float, ``none``), popped out of ``meta.compare`` as OLD;
  a vLLM target_verify task (``meta.vllm_tv``) learns the roles from its decode steps and checks the verify positions
  (``<task>/hooks/vllm_tv_guard.py``);
* + ``topk_out`` -- a layer that returns its OWN top-k (SGLang DSA, ``extra.topk_out`` kind ``own`` in the reference):
  ``meta.compare.topk_out`` (``topk_out.spec_of_ref``, consumers = the following layers the config marks as reusing
  it) and ``meta.topk_io`` (when the shim uses the top-k harness); refused when ``layer_hooks.py`` does not load the
  top-k harness (OLD ``unchecked_topk``).

CLI (after ``mkut.py run --step capture``; in the framework container or any CPU python with torch)::

    python3 -B layer/examples/tools/generate_meta.py --task T [--call-names a,b,c] [--no-facts] [--print]
    python3 -B layer/examples/tools/generate_meta.py --task T --plan      # before the capture: top-k plan (config)

writes ``meta.compare`` (form keys replaced, other keys kept), ``meta.io`` (carried; removed otherwise),
``meta.topk_io`` (removed when not written), ``facts/router_tie.json`` (a router), ``meta.stage_boundaries_captured``,
``meta.loaded_formats`` (``layer_weights/rank0.json``, else ``facts/loaded_formats.rank0.json``), ``meta.index_sets``
(``facts/index_sets.json``), ``meta.agent.hidden_partial_detection`` (decoder_residual, U19: recorded only) and then,
unless ``--no-facts``, ``facts/act_stats.json`` (``pools`` of the resample-drawn carried args) and
``facts/topk_out.json`` (the declaration) through ``<task>/hooks/facts_writer.py``.``generate_facts`` (the capture
wrote them before meta.io / meta.compare.topk_out existed; OLD wrote them after generate).

Call names: ``--call-names`` when given; SGLang: the reference's ``call_names`` (the recorder's normalised call);
vLLM: ``Class.forward``'s parameters by import (OLD), else parsed from ``<task>/baseline_ref/*.orig`` (the layer
source scaffold saved), else ``facts/layer.json`` ``call_names``. The gate weight comes from the pinned pruned
checkpoint (``$MK_PRUNE_CACHE/<facts/checkpoint.json pruned_name>``), cast to the rebuilt gate's dtype; a gate whose
rebuilt shape differs from the checkpoint's (a TP-sharded gate) is refused (OLD read rank 0's rebuilt shard). ``--print``
writes nothing.

Helpers::

    import torch, generate_meta as G
    router = G.router_spec(loaded, cfg, hidden_size)          # loaded = layer_weights/rank0.json content
    fact = G.router_tie_fact(router, steps, w, bias, router_gaps)   # router_gaps = mk_ut/compare.py:router_gaps
    G.with_tie(router, fact); G.write_router_tie(task, fact)
    cmp = G.compare_spec(None, None, steps, loaded, cfg, names=names)   # OLD compare_spec (no router in this call)
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TOPK_HOOKS = os.path.join(os.path.dirname(HERE), "sglang", "hooks")   # topk_out.py when no task is given

# from: kernel_workflow/layer/scripts/freeze_layer.py:UNIT:354 @044c6464
UNIT = {"bfloat16": 2.0 ** -8, "float16": 2.0 ** -11, "float32": 2.0 ** -24}
# from: kernel_workflow/layer/scripts/freeze_layer.py:TIE_DRAWS:355 @044c6464
TIE_DRAWS = 200
TIE_QUANTILE = 0.999
ROUTER_TIE_SCHEMA = "mk.router_tie/1"
# from: kernel_workflow/layer/scripts/freeze_layer.py:INT_DTYPES:426 @044c6464
INT_DTYPES = ("int32", "int64", "int16")
# from: kernel_workflow/layer/scripts/freeze_layer.py:SGL_DSV4_ROUTER_TABLES:459 @044c6464
SGL_DSV4_ROUTER_TABLES = ("topk",)
# from: kernel_workflow/layer/scripts/freeze_layer.py:SGL_DSV4_HARNESS:1891 @044c6464
SGL_DSV4_HARNESS = "cases_sglang_dsv4_mt"
SGL_DSV4_META_KEY = "sgl_dsv4"
VLLM_TV_META_KEY = "vllm_tv"                 # == cases_vllm_tv.META_KEY (OLD: the task vendored VLLM_TV_FILES)
VLLM_TV_GUARD = "vllm_tv_guard.py"
SGL_MHC_META_KEY = "sgl_mhc"                 # OLD DS-I12 mhc1 (compare_spec twice): not ported, refused
MT_HARNESS_SGLANG = "cases_sglang_mt"        # == mt_cases.HARNESS_SGLANG
# the compare keys this step owns (replaced on every run); every other meta.compare key is kept
FORM_KEYS = ("form", "hidden_arg", "residual_arg", "unit", "router", "outputs", "branch", "io", "topk_out", "stream_in")
# new (MKDRAFT5): a DRAFTER task (meta.mt.schema mk.mt/2, the NextN / MTP draft entry owner): its call
# (input_embeds, hidden_prev, positions, seed_topk) has no hidden_states / residual argument; the decoder's stream is
# the entry's eh_proj output, computed by the drafter replay in every compare_call (examples/sglang/hooks/
# draft_replay_sglang.py); its returned top-k is the seed (canonical sequence positions per row, extra.topk_out)
DRAFT_SCHEMA = "mk.mt/2"
DRAFT_REPLAY = "draft_replay_sglang"
DRAFT_STREAM_IN = "entry"

# per-run context of the CLI: the checkpoint reader / loaded formats / router_gaps the tie needs, the tie samples it
# produced, the task's hooks dir (topk_out.py); generate() sets it, the helpers read it (OLD read them from the task)
_CTX = {}


# new: the run context (generate sets it; tests reset it)
def set_context(**kw):
    _CTX.clear()
    _CTX.update(facts=[], **kw)
    return _CTX


# from: kernel_workflow/layer/scripts/freeze_layer.py:routing_table:437 @044c6464
def routing_table(params, module, siblings=()):
    """A 2-D integer parameter of the router module ``module`` ([ids, k], k < ids): an id -> experts table
    (the experts are looked up by token id, not ranked by the gate's scores), or None. ``siblings``: further
    modules, next to ``module``, whose such parameter is the router's table too (``router_table_modules``: only
    a task that opts in; default none, the rule above alone)."""
    for name, entry in (params or {}).items():
        if not (isinstance(entry, (list, tuple)) and len(entry) >= 2 and name.rsplit(".", 1)[0] == module):
            continue
        shape = entry[0]
        if entry[1] in INT_DTYPES and len(shape) == 2 and 0 < int(shape[1]) < int(shape[0]):
            return name
    parent = module.rpartition(".")[0]
    for sib in siblings:
        table = routing_table(params, f"{parent}.{sib}" if parent else sib)
        if table:
            return table
    return None


# from: kernel_workflow/layer/scripts/freeze_layer.py:_declares_sgl_dsv4:462 @044c6464
def _declares_sgl_dsv4(meta):
    """The meta names the SGLang DeepSeek-V4 harness or carries its block (== sgl_dsv4.declared; not loaded)."""
    m = meta if isinstance(meta, dict) else {}
    return m.get("layer_harness") == SGL_DSV4_HARNESS or SGL_DSV4_META_KEY in m


# from: kernel_workflow/layer/scripts/freeze_layer.py:router_table_modules:468 @044c6464
def router_table_modules(meta):
    """The ``routing_table`` siblings of a task: ``SGL_DSV4_ROUTER_TABLES`` for a meta that declares the SGLang DSv4
    harness, else ``()`` (every other task: the gate module's own table only, as before)."""
    return SGL_DSV4_ROUTER_TABLES if _declares_sgl_dsv4(meta) else ()


# from: kernel_workflow/layer/scripts/freeze_layer.py:router_spec:474 @044c6464
def router_spec(loaded, cfg, hidden_size, tables=()):
    """The layer's top-k router, from its weights (``<m>.gate.weight`` [E, H]) and the model config, or None.
    None too when the router picks its experts from an id -> experts table (``routing_table``, with the
    ``tables`` siblings): no score ranking, so there is no near tie to handle (an exchange of the k-th /
    (k+1)-th score would not reach the expert choice)."""
    params = loaded.get("params") or {}
    topk = cfg.get("num_experts_per_tok") or cfg.get("moe_topk") or cfg.get("top_k")
    for name, entry in params.items():
        shape = entry[0]        # [shape, dtype] or [shape, dtype, stride] (layer_capture.dump_layer_weights)
        if not name.endswith(".gate.weight") or len(shape) != 2 or shape[1] != hidden_size or not topk:
            continue
        module = name[:-len(".weight")]
        if routing_table(params, module, tables):
            return None
        parent = module.rsplit(".", 1)[0]
        # MM-I2: the MoE block's own bias (MiniMax-M3 ``block_sparse_moe.e_score_correction_bias``) last, so it
        # only names the bias when neither earlier name exists
        bias = next((b for b in (f"{module}.e_score_correction_bias", f"{parent}.experts.e_score_correction_bias",
                                 f"{parent}.e_score_correction_bias") if b in params), None)
        if int(topk) >= int(shape[0]):
            return None
        return {"module": module, "input_boundary": parent, "topk": int(topk), "bias": bias,
                "scoring": cfg.get("scoring_func") or "softmax",
                "n_group": int(cfg.get("n_group") or cfg.get("num_expert_group") or 0),
                "topk_group": int(cfg.get("topk_group") or 0)}
    return None


# from: kernel_workflow/layer/scripts/freeze_layer.py:tie_threshold:532 @044c6464 cut: the gate weight / bias / router_gaps are arguments (OLD: contract_stage.Session(task).w(0, ..) rebuilt on the GPUs, layer_compare.router_gaps); returns the facts/router_tie.json body with the per-step p999 samples instead of the bare 2 x max
def router_tie_fact(router, steps, w, bias, router_gaps, draws=TIE_DRAWS):
    """OLD ``tie_threshold``: 2 x the 99.9th percentile, over ``draws`` draws per captured step, of how far one unit
    of noise on the router input (the gate input's own rounding) moves the k-th / (k+1)-th gap; max over steps.
    Returns the facts/router_tie.json body (``tie_rel`` included), or None when the router input was not captured.
    Same generator (seed 0, one stream over the steps in order), same float64 math as OLD."""
    import torch
    w = w.double()
    kw = dict(topk=router["topk"], scoring=router["scoring"], bias=bias, n_group=router["n_group"],
              topk_group=router["topk_group"])
    g = torch.Generator().manual_seed(0)
    worst, samples, dtype, unit = 0.0, [], None, None
    for i in range(len(steps)):
        calls = (steps[i].get("boundaries") or {}).get(router["input_boundary"])
        if not calls:
            return None
        x = calls[0]["args"][0]
        dtype = str(x.dtype).replace("torch.", "")
        unit = UNIT.get(dtype, 2.0 ** -8)
        x = x.double().reshape(-1, x.shape[-1])
        gap0 = router_gaps(x @ w.t(), **kw)
        moved = torch.stack([(router_gaps(
            (x * (1 + unit * torch.randn(x.shape, generator=g, dtype=torch.float64))) @ w.t(), **kw) - gap0).abs()
            for _ in range(draws)])
        p = float(moved.quantile(TIE_QUANTILE, dim=0).max())
        samples.append({"step": i, "p999": p})
        worst = max(worst, p)
    keys = ("module", "input_boundary", "topk", "bias", "scoring", "n_group", "topk_group")
    return {"schema": ROUTER_TIE_SCHEMA, "router": {k: router.get(k) for k in keys}, "dtype": dtype, "unit": unit,
            "draws": int(draws), "quantile": TIE_QUANTILE, "steps": samples, "tie_rel": 2 * worst}


# new: OLD _with_tie's field writes, from router_tie_fact's result
def with_tie(router, fact):
    """OLD ``_with_tie``: ``router["tie_rel"]`` / ``tie_from`` from ``router_tie_fact``'s result (None: not captured)."""
    router["tie_rel"] = (fact or {}).get("tie_rel") or 0.0
    router["tie_from"] = (f"2 x p99.9 over {TIE_DRAWS} draws per captured step of |gap change| under one unit of "
                          "noise on the router input" if fact is not None else
                          f"router input boundary {router['input_boundary']!r} not captured: no tie handling")
    return router


# new: facts/router_tie.json (S11t)
def write_router_tie(task, fact):
    """``<task>/facts/router_tie.json`` (S11t reads it whenever meta.compare.router.tie_rel > 0)."""
    path = os.path.join(task, "facts", "router_tie.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(fact, fh, indent=1)
    os.replace(tmp, path)
    return path


# from: kernel_workflow/layer/scripts/freeze_layer.py:_with_tie:658 @044c6464 cut: tie_threshold(task, router, steps) -> router_tie_fact over gate_tensors of the pinned checkpoint (the run context's reader; OLD Session.w(0, ..)); the samples go to _CTX["facts"] (facts/router_tie.json); field writes in with_tie
def _with_tie(task, router, steps):
    read = _CTX.get("read")
    if read is None:
        read = checkpoint_reader(task, _json(os.path.join(task, "meta.json"), {}) or {})
    loaded = _CTX.get("loaded")
    if loaded is None:
        loaded = loaded_formats(task)
    gaps = _CTX.get("router_gaps")
    if gaps is None:
        gaps = _load("_gm_compare", os.path.join(task, "mk_ut", "compare.py")).router_gaps
    w, bias = gate_tensors(router, loaded, read)
    fact = router_tie_fact(router, steps, w, bias, gaps)
    _CTX.setdefault("facts", []).append(fact)
    return with_tie(router, fact)


# -- IO roles and the ``carried`` compare form (layers whose IO is not (positions, hidden, residual)) --------

# from: kernel_workflow/layer/scripts/freeze_layer.py:INC_MAX:669 @044c6464
INC_MAX = 0.5       # an output is judged on its increment when median rms(out - base) / rms(out) is below this
SUM_RTOL = 1e-4     # an arg whose sums along a dim are this close to one constant in every step stays normalised
RESAMPLE_SIGMA = 0.1


# from: kernel_workflow/layer/scripts/freeze_layer.py:_flat:674 @044c6464
def _flat(x):
    """The tensors of a nested list / tuple / dict, in order (``cases_vllm.leaves``)."""
    import torch
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in _flat(v)]
    if isinstance(x, dict):
        return [t for v in x.values() for t in _flat(v)]
    return []


# from: kernel_workflow/layer/scripts/freeze_layer.py:_param_values:686 @044c6464
def _param_values(step, names):
    """The value of every forward parameter in a captured step (positional, else keyword, else None)."""
    a, kw = list(step.get("args") or []), step.get("kwargs") or {}
    return [a[i] if i < len(a) else kw.get(n) for i, n in enumerate(names)]


# from: kernel_workflow/layer/scripts/freeze_layer.py:_step_seq_lens:692 @044c6464
def _step_seq_lens(extra):
    """[seq_len] of a step: the step's ``seq_lens`` (several caches), else the cache records' kv_window."""
    ex = extra or {}
    sl = ex.get("seq_lens")
    if sl is not None:
        return [int(x) for x in (sl.tolist() if hasattr(sl, "tolist") else sl)]
    ents = ex.get("kv_caches") if isinstance(ex.get("kv_caches"), list) else None
    kws = ((ents[0] or {}).get("kv_window") if ents else ex.get("kv_window")) or []
    return [int(k["seq_len"]) for k in kws if isinstance(k, dict) and "seq_len" in k]


# from: kernel_workflow/layer/scripts/freeze_layer.py:_same:703 @044c6464
def _same(a, b):
    import torch
    return torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype and \
        bool(torch.equal(a, b))


# from: kernel_workflow/layer/scripts/freeze_layer.py:_rel:709 @044c6464
def _rel(x, base):
    """rms(x - base) / rms(x) in float64."""
    x, base = x.double(), base.double()
    return float((x - base).pow(2).mean().sqrt() / x.pow(2).mean().sqrt().clamp_min(1e-30))


# from: kernel_workflow/layer/scripts/freeze_layer.py:_median:715 @044c6464
def _median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


# from: kernel_workflow/layer/scripts/freeze_layer.py:draw_policy:721 @044c6464
def draw_policy(values):
    """How ``random_args`` redraws a carried float arg, mined from its captured values (one tensor per step):
    ``gauss`` (mixed sign): N(0, 1) times the step's own RMS over the last dim (per token and per stream);
    ``resample`` (never negative in the capture): captured rows of any step times exp(0.1 N), and, when every
    captured sum along a dim is the same constant (``sum_dim``, e.g. a column-stochastic mix), renormalised
    to the resampled rows' sums along it."""
    import torch
    vals = [v for v in values if torch.is_tensor(v) and v.numel()]
    if not vals or not all(bool(v.isfinite().all()) for v in vals):
        return {"kind": "gauss"}
    if not all(float(v.min()) >= 0 for v in vals) or vals[0].dim() < 1:
        return {"kind": "gauss"}
    pol = {"kind": "resample", "sigma": RESAMPLE_SIGMA}
    nd = vals[0].dim()
    for d in range(1, nd):
        if vals[0].shape[d] < 2:
            continue
        sums = torch.cat([v.double().sum(d).flatten() for v in vals])
        c = float(sums.median())
        if c > 0 and float((sums - c).abs().max()) <= SUM_RTOL * c:
            pol["sum_dim"] = d - nd
            break
    return pol


# from: kernel_workflow/layer/scripts/freeze_layer.py:io_roles:746 @044c6464
def io_roles(names, steps):
    """``meta.io``: the role of every forward parameter, from the captured steps alone.

    - ``carried``: a float tensor the layer returns again (output ``out`` takes the arg's place in the next
      layer's call); outputs are paired with args in order among the same shape and dtype;
    - ``context``: ``sub`` ``positions`` (an integer arg equal to seq_lens - 1 in every step), ``ids`` (any other
      integer arg, e.g. token ids), ``float`` (a float arg no output replaces);
    - ``none``: None in every step.
    Carried float args get a ``draw`` policy (``draw_policy``). Returns None when an output has no arg to pair with."""
    import torch
    vals = [_param_values(s, names) for s in steps]
    outs = [_flat(s.get("out")) for s in steps]
    if not outs or not outs[0]:
        return None
    args = []
    for i, n in enumerate(names):
        v0 = vals[0][i]
        if v0 is None:
            args.append({"name": n, "index": i, "role": "none" if all(v[i] is None for v in vals) else "context",
                         **({} if all(v[i] is None for v in vals) else {"sub": "other"})})
            continue
        if not torch.is_tensor(v0):
            args.append({"name": n, "index": i, "role": "context", "sub": "other"})
            continue
        if not v0.is_floating_point():
            pos = True
            for s, v in zip(steps, vals):
                sl = _step_seq_lens(s.get("extra"))
                t = v[i]
                if not sl or not torch.is_tensor(t) or t.numel() != len(sl) or \
                        [int(x) for x in t.flatten().tolist()] != [x - 1 for x in sl]:
                    pos = False
                    break
            args.append({"name": n, "index": i, "role": "context", "sub": "positions" if pos else "ids"})
            continue
        args.append({"name": n, "index": i, "role": "context", "sub": "float"})
    taken = set()
    outputs = []
    for k, o in enumerate(outs[0]):
        j = next((a["index"] for a in args if a.get("sub") == "float" and a["index"] not in taken
                  and vals[0][a["index"]].shape == o.shape and vals[0][a["index"]].dtype == o.dtype), None)
        if j is None:
            return None
        taken.add(j)
        outputs.append({"arg": j})
        a = args[j]
        a.pop("sub", None)
        a.update(role="carried", out=k, draw=draw_policy([v[j] for v in vals]))
    return {"args": args, "outputs": outputs}


# from: kernel_workflow/layer/scripts/freeze_layer.py:fold_bases:797 @044c6464
def fold_bases(steps, names, io, j):
    """Captured boundary outputs that may stand for carried arg ``j`` as the stream the layer adds to: the
    output (same shape and dtype as arg ``j``) of a submodule call whose args hold every carried float arg of
    the layer, value for value, in every step (it folds the layer's inputs into the stream before the layer
    adds its own part). [{module, call, out}]."""
    carried = [a["index"] for a in io["args"] if a["role"] == "carried"]
    vals = [_param_values(s, names) for s in steps]
    ref = vals[0][j]
    found = []
    for mod, calls in sorted((steps[0].get("boundaries") or {}).items()):
        for c, call in enumerate(calls or []):
            ok = True
            for s, v in zip(steps, vals):
                cs = (s.get("boundaries") or {}).get(mod) or []
                if c >= len(cs):
                    ok = False
                    break
                held = _flat([cs[c].get("args"), cs[c].get("kwargs")])
                if not all(any(_same(v[i], h) for h in held) for i in carried):
                    ok = False
                    break
            if not ok:
                continue
            for oi, t in enumerate(_flat(call.get("out"))):
                if t.shape == ref.shape and t.dtype == ref.dtype:
                    found.append({"module": mod, "call": c, "out": oi})
    return found


# from: kernel_workflow/layer/scripts/freeze_layer.py:_base_value:826 @044c6464
def _base_value(step, names, base):
    if "arg" in base:
        return _param_values(step, names)[base["arg"]]
    return _flat(((step.get("boundaries") or {}).get(base["module"]) or [])[base["call"]].get("out"))[base["out"]]


# from: kernel_workflow/layer/scripts/freeze_layer.py:carried_spec:832 @044c6464 cut: _vllm_tv_registry().pure_guard() -> _tv_guard(task) (<task>/hooks/vllm_tv_guard.py, the same pure functions verify_index / verify_positions_io_problems)
def carried_spec(task, names, steps, loaded, cfg, tables=(), vllm_tv_ref=None):
    """``meta.compare`` form ``carried`` for a layer whose every output is a carried stream (``io_roles``), with
    the roles under ``io``. Per output (``layer_compare.carried_err``):

    - ``increment``: a stream output (paired with the largest carried arg: the stream the layer adds to, as a
      decoder's residual) judged on what the layer adds, ``|d| <= tol * (|inc_ref| + RMS(inc_ref)) + ulp(ref)``
      with ``inc_ref = ref - base``, when over the captured steps the median of rms(out - base) / rms(out) is
      below INC_MAX (and every one below 1). ``base`` is the paired arg or, where it is closer, a captured
      boundary output that folds the inputs into the stream (``fold_bases``: e.g. a hyper-connection layer
      adds to the mix of its input streams, not to the raw residual arg);
    - ``own``: every other output (a branch, mixing coefficients the layer recomputes: an increment against the
      previous layer's value would measure how alike two layers are, not what this one added), judged on its own
      size, per row ``|d| <= tol * (|ref| + RMS(ref)) + ulp(ref)``; the router's near-tie handling applies to
      the ``branch`` output (the router input boundary's output).
    The ratios are recorded per output. None when the IO is not of this kind.

    ``vllm_tv_ref`` (a vLLM target_verify task's reference, DESIGN dev_vtv 2.2): the io roles come from its DECODE
    steps only (a verify step's T positions would turn the positions arg into ``ids``), then
    ``vllm_tv_guard.verify_positions_io_problems`` (the io positions arg is the one every verify step's
    ``extra.verify.positions_arg`` names, and its values are P_r + arange(Q)): a problem raises RuntimeError (the
    generate step fails); the ratios below keep using every step."""
    if vllm_tv_ref is not None:
        G = _tv_guard(task)
        vidx = G.verify_index(vllm_tv_ref)
        io = io_roles(names, [st for i, st in enumerate(steps) if i not in vidx])
        if io is not None:
            why = G.verify_positions_io_problems(io, names, vllm_tv_ref)
            if why:
                raise RuntimeError("; ".join(why))
    else:
        io = io_roles(names, steps)
    if io is None:
        return None
    outs = []
    v0 = _param_values(steps[0], names)
    big = max(v0[o["arg"]].numel() for o in io["outputs"])
    for k, o in enumerate(io["outputs"]):
        j = o["arg"]
        stream = v0[j].numel() == big
        cands = [{"arg": j}] + (fold_bases(steps, names, io, j) if stream else [])
        best = None
        for b in cands:
            r = [_rel(_flat(s.get("out"))[k], _base_value(s, names, b)) for s in steps]
            m = _median(r)
            if best is None or m < best[0]:
                best = (m, max(r), b)
        m, mx, b = best
        dt = str(_flat(steps[0].get("out"))[k].dtype).replace("torch.", "")
        rule = "increment" if stream and m < INC_MAX and mx < 1.0 else "own"
        outs.append({"arg": j, "name": names[j], "rule": rule, "unit": UNIT.get(dt, 2.0 ** -8),
                     "ratio": round(m, 4), "ratio_max": round(mx, 4), **({"base": b} if rule == "increment" else {})})
    spec = {"form": "carried", "outputs": outs, "io": io}
    own = [k for k, o in enumerate(outs) if o["rule"] == "own"]
    for k in own:
        h = int(_flat(steps[0].get("out"))[k].shape[-1])
        router = router_spec(loaded, cfg, h, tables)
        if not router:
            continue
        calls = (steps[0].get("boundaries") or {}).get(router["input_boundary"]) or []
        if calls and _same(_flat(calls[0].get("out"))[0] if _flat(calls[0].get("out")) else None,
                           _flat(steps[0].get("out"))[k]):
            spec["branch"] = k
            spec["router"] = _with_tie(task, router, steps)
            break
    return spec


# new: OLD _vllm_tv_registry().pure_guard() -> the task's own hooks/vllm_tv_guard.py (tools/vendor_hooks.py)
def _tv_guard(task):
    """``<task>/hooks/vllm_tv_guard.py`` by path (stdlib-only at import): the pure functions ``verify_index`` /
    ``verify_positions_io_problems`` OLD's carried_spec used. SystemExit (refused) when the file is missing."""
    path = os.path.join(task or "", "hooks", VLLM_TV_GUARD)
    if not task or not os.path.isfile(path):
        raise SystemExit(f"GENERATE_META: REFUSED a vLLM target_verify task (meta.{VLLM_TV_META_KEY}) needs "
                         f"{path} (the tv1 guard: python3 -B layer/tools/vendor_hooks.py --fw vllm --task <task>): the "
                         "carried io roles of a verify task are learned from its decode steps and checked by it")
    key = "_gm_vllm_tv_guard_" + str(abs(hash(os.path.realpath(path))))
    m = sys.modules.get(key)
    return m if m is not None else _load(key, path)


# from: kernel_workflow/layer/scripts/freeze_layer.py:_forward_names:571 @044c6464
def _forward_names(layer_cls):
    import inspect
    try:
        return [n for n in inspect.signature(layer_cls.forward).parameters][1:]
    except (TypeError, ValueError):
        return None


# from: kernel_workflow/layer/scripts/freeze_layer.py:compare_spec:579 @044c6464
def compare_spec(task, layer_cls, steps, loaded, cfg, names=None, tables=None, vllm_tv_ref=None):
    """``meta.compare`` for a decoder layer called as (..., hidden_states, residual) that returns two
    tensors shaped like hidden_states (see layer_compare.py); else, for a layer whose every output is a
    carried stream (``io_roles``), the form ``carried`` (``carried_spec``); else None. ``names``: the
    parameter names of the recorded call when they are not those of ``layer_cls.forward`` (an SGLang
    capture records the normalized call ``(positions, hidden_states, residual)``, see layer_capture_sglang.py).
    ``tables``: the router's ``routing_table`` siblings (``router_table_modules`` of the task's meta; None: of
    ``<task>/meta.json``; no task: none). ``vllm_tv_ref``: a vLLM target_verify task's reference (its io roles are
    learned from the decode steps, ``carried_spec``); None for every other task."""
    if tables is None:
        tables = router_table_modules(_json(os.path.join(task, "meta.json"), {}) if task else None)
    names = list(names) if names is not None else _forward_names(layer_cls)
    if names is None:
        return None
    if "hidden_states" in names and "residual" in names:      # the classic IO: exactly the old rule
        spec = _decoder_residual_spec(task, names, steps, loaded, cfg, tables=tables)
        if spec is not None:
            return spec
        # (D2) a layer called with hidden_states / residual that does not return the classic two tensors -- a
        # hyper-connection (mHC) decoder layer (positions, hidden_states, residual, post, comb) returns four carried
        # streams -- was left without a compare form (no router near-tie handling: a near-tie random draw failed
        # every kernel whose router input differs from the native one by a rounding); its IO is the carried form's
    return carried_spec(task, names, steps, loaded, cfg, tables=tables, vllm_tv_ref=vllm_tv_ref)


# new: MKDRAFT5
def is_drafter(meta):
    return isinstance(meta, dict) and ((meta.get("mt") or {}).get("schema")) == DRAFT_SCHEMA


# new: MKDRAFT5
def drafter_spec(task, names, steps, loaded, cfg, tables=()):
    """``meta.compare`` of a drafter task: ``decoder_residual`` over the decoder's (branch, residual) pair the step
    returns first (the seed follows: ``add_topk_out``), ``stream_in`` ``entry`` (the residual increment's base is the
    entry's eh_proj output, which the hook computes from the call's own (e, h); there is no hidden_arg /
    residual_arg), ``unit`` of the residual, and the draft layer's router with its near-tie band from the recorded
    router input (``draft_replay_sglang.MOE_BOUNDARY``). RuntimeError when the recorded step is not that shape."""
    s0 = steps[0]
    out, a = list(s0.get("out") or []), list(s0.get("args") or [])
    h = a[names.index("hidden_prev")] if "hidden_prev" in names and len(a) > names.index("hidden_prev") else None
    if h is None or len(out) != 3 or any(getattr(o, "shape", None) != h.shape for o in out[:2]):
        raise RuntimeError(f"drafter call {names}: the recorded step is not (branch, residual, seed) over hidden_prev "
                           f"({[list(getattr(o, 'shape', [])) for o in out]})")
    spec = {"form": "decoder_residual", "stream_in": DRAFT_STREAM_IN,
            "unit": UNIT.get(str(out[1].dtype).replace("torch.", ""), 2.0 ** -8)}
    router = router_spec(loaded, cfg, int(h.shape[-1]), tables)
    if router:
        spec["router"] = _with_tie(task, router, steps)
    return spec


# from: kernel_workflow/layer/scripts/freeze_layer.py:_decoder_residual_spec:604 @044c6464
def _decoder_residual_spec(task, names, steps, loaded, cfg, tables=()):
    if "hidden_states" not in names or "residual" not in names:
        return None
    s0 = steps[0]
    hidden = (list(s0.get("args") or []) + [None] * len(names))[names.index("hidden_states")]
    if hidden is None:
        hidden = (s0.get("kwargs") or {}).get("hidden_states")
    out = s0.get("out")
    if hidden is None or not isinstance(out, (tuple, list)) or len(out) != 2 or \
            any(getattr(o, "shape", None) != hidden.shape for o in out):
        return None
    spec = {"form": "decoder_residual", "hidden_arg": names.index("hidden_states"),
            "residual_arg": names.index("residual"),
            "unit": UNIT.get(str(out[1].dtype).replace("torch.", ""), 2.0 ** -8)}
    router = router_spec(loaded, cfg, int(hidden.shape[-1]), tables)
    if router:
        spec["router"] = _with_tie(task, router, steps)
    return spec


# from: kernel_workflow/layer/scripts/freeze_layer.py:hidden_partial:624 @044c6464
def hidden_partial(cmp, refs):
    """dev_t0fix T25b: ``(True, evidence)`` when the decoder_residual layer's hidden input is a per-rank partial on
    the capture ``refs`` (one reference per TP rank, rank 0 first): on every captured step the residual input is
    bit-identical across the ranks and on at least one step the hidden input is not (a replicated stream is equal on
    every rank; the previous layer's un-reduced output is not). ``(False, why)`` otherwise, also when a rank's
    capture is missing or the steps do not line up (the old baseline stays)."""
    if len(refs) < 2 or any(not isinstance(r, dict) or not r.get("steps") for r in refs):
        return False, "not every rank's capture is available"
    n = len(refs[0]["steps"])
    if any(len(r["steps"]) != n for r in refs):
        return False, "the ranks' captures have different step counts"
    hj, rj = int(cmp["hidden_arg"]), int(cmp["residual_arg"])

    def arg(st, j, name):
        a = list(st.get("args") or [])
        return a[j] if j < len(a) else (st.get("kwargs") or {}).get(name)

    differ = 0
    for i in range(n):
        h0, r0 = arg(refs[0]["steps"][i], hj, "hidden_states"), arg(refs[0]["steps"][i], rj, "residual")
        if h0 is None or r0 is None:
            return False, f"step {i}: no residual input (a first layer) or no hidden input"
        for r in refs[1:]:
            h, rr = arg(r["steps"][i], hj, "hidden_states"), arg(r["steps"][i], rj, "residual")
            if h is None or rr is None or h.shape != h0.shape or rr.shape != r0.shape:
                return False, f"step {i}: the ranks' inputs do not line up"
            if not bool((rr == r0).all()):
                return False, f"step {i}: the residual input differs across ranks"
            differ += int(not bool((h == h0).all()))
    if not differ:
        return False, f"hidden input identical across the ranks on all {n} steps (replicated)"
    return True, f"hidden input differs across the ranks on {differ} rank-step pairs of {n} steps; residual identical"


# -- the returned top-k (U3: an SGLang DSA layer that returns its own top-k for the next layers) ----------------

# new: OLD _topk_out() (scripts/topk_out.py) -> <task>/hooks/topk_out.py (the run context's hooks dir)
def _topk_out(hooks=None):
    """``<hooks>/topk_out.py`` by path (``hooks``: the argument, else the run context's ``<task>/hooks``, else the
    example package ``layer/examples/sglang/hooks``)."""
    d = hooks or _CTX.get("hooks") or DEFAULT_TOPK_HOOKS
    path = os.path.join(d, "topk_out.py")
    if not os.path.isfile(path):
        raise SystemExit(f"GENERATE_META: REFUSED {path} missing (the returned-top-k harness files: "
                         "python3 -B layer/tools/vendor_hooks.py --fw sglang --task <task>)")
    key = "_gm_topk_out_" + str(abs(hash(os.path.realpath(path))))
    m = sys.modules.get(key)
    return m if m is not None else _load(key, path)


# from: kernel_workflow/layer/scripts/freeze_layer.py:skips_topk:2195 @044c6464
def skips_topk(cfg, j):
    """Whether DSA layer ``j`` reuses the previous layer's top-k (``prev_topk_indices``), from the model config:
    SGLang's own rule (``sglang.srt.configs.model_config.dsa_layer_skips_topk``, capability probe) when it imports and
    applies, else the explicit per-layer lists of the config (``indexer_types`` "shared", ``index_topk_pattern`` "S":
    the same rule SGLang applies first; the config alone decides them, no framework import -- the import can fail
    without a GPU). None when neither resolves it (no explicit list and no SGLang rule): unknown, never guessed."""
    import types
    cfg = dict(cfg or {})
    try:
        from sglang.srt.configs.model_config import dsa_layer_skips_topk
        return bool(dsa_layer_skips_topk(types.SimpleNamespace(**cfg), int(j)))
    except Exception:  # noqa: BLE001  (no SGLang here, or not a DSA config to it: the config's explicit lists)
        pass
    j = int(j)
    types_ = cfg.get("indexer_types")
    if isinstance(types_, (list, tuple)):
        return 0 <= j < len(types_) and types_[j] == "shared"
    if cfg.get("cli_factor") not in (None, 1):
        return None
    pattern = cfg.get("index_topk_pattern")
    if isinstance(pattern, (list, tuple, str)):
        return j < len(pattern) and pattern[j] == "S"
    return None


# from: kernel_workflow/layer/scripts/freeze_layer.py:topk_consumers:2264 @044c6464
def topk_consumers(cfg, indices):
    """The layers that read the top-k layers ``indices`` return as their ``prev_topk_indices``: for each index the
    following layers that skip their own top-k (``skips_topk``), sorted; None when it cannot be resolved (then the
    declaration's ``consumer.layers`` is None and verify_freeze refuses the task: the handoff must be named)."""
    try:
        n = int(dict(cfg or {}).get("num_hidden_layers") or 0)
        out = set()
        for i in indices or []:
            j = int(i) + 1
            while j < n:
                s = skips_topk(cfg, j)
                if s is None:
                    return None
                if not s:
                    break
                out.add(j)
                j += 1
        return sorted(out)
    except Exception:  # noqa: BLE001
        return None


# from: kernel_workflow/layer/scripts/freeze_layer.py:returns_own_topk:2286 @044c6464
def returns_own_topk(cfg, indices):
    """Whether the layers ``indices`` return their OWN top-k for the next layers (SGLang: the layer runs its indexer,
    ``not skip_topk``, and the next layer reuses it, ``next_skip_topk``): True when any does, False when none does,
    None when the config does not resolve it."""
    unknown = False
    for i in indices or []:
        own, nxt = skips_topk(cfg, int(i)), skips_topk(cfg, int(i) + 1)
        if own is None or nxt is None:
            unknown = True
        elif not own and nxt:
            return True
    return None if unknown else False


# from: kernel_workflow/layer/scripts/freeze_layer.py:add_topk_out:2355 @044c6464
def add_topk_out(cmp, ref, cfg, indices):
    """``cmp["topk_out"]`` (``topk_out.spec_of_ref``, consumers from the model config) when the reference's layer
    returns its own top-k; returns whether it does. RuntimeError (``generate`` refuses) when the steps mix kinds or
    there is no ``meta.compare`` to carry the judgment: the self-produced top-k would be unchecked."""
    T = _topk_out()
    if not T.ref_own((ref or {}).get("steps") or []):
        return False
    if not cmp:
        raise RuntimeError("the layer returns its own top-k but has no meta.compare (decoder_residual): the "
                           "self-produced top-k would be unchecked; refused")
    cmp["topk_out"] = T.spec_of_ref(ref, topk_consumers(cfg, indices))
    return True


# new: MKDRAFT5
def drafter_compare_meta(task, names, ref, loaded, cfg, meta, hooks, shim_src):
    """``compare_meta`` of a drafter task: ``drafter_spec`` + the seed as the returned top-k (``topk_out.spec_of_ref``;
    its consumer is the draft layer itself: every draft_decode of the cycle reads it as prev_topk_indices). Refused
    when the reference's steps do not ALL return a top-k record (the seed would be unchecked) or when the shim does
    not route the rank protocol through the drafter replay (which converts the returned seed to positions)."""
    cmp = drafter_spec(task, names, ref["steps"], loaded, cfg, tables=router_table_modules(meta))
    T = _topk_out()
    if not T.ref_own(ref.get("steps") or []):
        raise RuntimeError("drafter: the reference's steps do not all record their returned seed (extra.topk_out kind "
                           "own): the seed would be unchecked; refused")
    if DRAFT_REPLAY not in (shim_src or "") or not (hooks and os.path.isfile(os.path.join(hooks, DRAFT_REPLAY + ".py"))):
        raise RuntimeError(f"drafter: layer_hooks.py / hooks/ do not carry {DRAFT_REPLAY} (the replay that compares the "
                           "returned seed as positions): refused")
    cmp["topk_out"] = T.spec_of_ref(ref, [int(meta["representative_index"])])
    return cmp, None, None, True


# from: kernel_workflow/layer/scripts/freeze_layer.py:unchecked_topk:2369 @044c6464 cut: cases.py -> the shim <task>/layer_hooks.py; the vendored top-k files are looked up in <task>/hooks/ (_mt_topk)
def unchecked_topk(cases_path, own):
    """Why a task whose layer returns its own top-k would leave it unchecked (its cases.py does not load the top-k
    harness: a hand-written cases.py or the framework's), or None."""
    if not own:
        return None
    T = _topk_out()
    try:
        with open(cases_path) as fh:
            src = fh.read()
    except OSError:
        src = ""
    if T.HARNESS not in src and not _mt_topk(os.path.join(os.path.dirname(os.path.abspath(cases_path)), "hooks"),
                                             src):
        return (f"the layer returns its own top-k but layer_hooks.py does not load {T.HARNESS}: the self-produced "
                "top-k would be unchecked; refused")
    return None


# from: kernel_workflow/layer/scripts/freeze_layer.py:_mt_topk:2386 @044c6464 cut: _mt().HARNESS_SGLANG -> MT_HARNESS_SGLANG (== mt_cases.HARNESS_SGLANG); task -> its hooks/ dir
def _mt_topk(task, src):
    """An MT SGLang task whose cases.py loads the MT harness and that vendors the top-k harness (the MT harness then
    takes cases_sglang_topk as its base: the returned top-k is judged)."""
    T = _topk_out()
    return MT_HARNESS_SGLANG in src and all(os.path.isfile(os.path.join(task, f)) for f in T.FILES)


# new: OLD step_generate's meta.topk_io block (~3332) with the vendored test on the shim + hooks/
def topk_io(meta, ref, cmp, own, fw, shim_src, hooks):
    """``meta.topk_io`` as OLD step_generate wrote it -- ``{"prev_topk_in", "topk_out": topk_out.ref_kind(steps),
    "consumers"}`` -- when ``meta.layer_harness`` is the top-k harness or the task is MT and uses the top-k harness;
    else None. "Uses" = an SGLang task whose ``layer_hooks.py`` names ``cases_sglang_topk`` and whose hooks/ hold
    ``topk_out.FILES`` (OLD: the files vendored in the task root; every new-layout SGLang task may carry the whole
    hooks/ package, so presence alone would mark every task; the shim's text is what write_cases.py stamps too)."""
    T = _topk_out()
    vendored = fw == "sglang" and T.HARNESS in (shim_src or "") and \
        all(os.path.isfile(os.path.join(hooks, f)) for f in T.FILES)
    if not (meta.get("layer_harness") == T.HARNESS or (meta.get("mt") is not None and vendored)):
        return None
    prev_in = T.CONSUMER_ARG in (ref.get("call_names") or [])
    return {"prev_topk_in": prev_in, "topk_out": T.ref_kind(ref["steps"]),
            "consumers": (cmp.get("topk_out") or {}).get("consumer", {}).get("layers") if own else None}


# ---------------------------------------------------------------------------------------------------------------
# CLI: the generate step's meta (OLD Freeze.step_generate, meta part)
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/freeze_layer.py:_json:130 @044c6464
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# new: load a module by path under ``name``
def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return m


# from: kernel_workflow/layer/scripts/freeze_layer.py:_model_config:421 @044c6464 rename: _model_config->model_config
def model_config(model):
    cfg = _json(os.path.join(model, "config.json"), {}) or {}
    return dict(cfg, **(cfg.get("text_config") or {}))


# new: OLD _forward_names of the imported target (``module:Class``)
def forward_names(target):
    """OLD ``_forward_names`` of ``module:Class`` (the parameters of ``Class.forward`` after self); None when the class
    cannot be imported / inspected."""
    import importlib
    mod, _, cls = target.partition(":")
    try:
        c = getattr(importlib.import_module(mod), cls)
    except Exception:  # noqa: BLE001
        return None
    return _forward_names(c)


# new: the forward parameter names from the layer's source (no framework import)
def source_forward_names(task, target):
    """``Class.forward``'s parameters after self, parsed (``ast``) from the layer source the scaffold saved under
    ``<task>/baseline_ref/`` (``*.orig``; the class's own ``forward``, in ``inspect.signature`` order: positional,
    ``*args``, keyword-only, ``**kwargs``); None when no saved source defines it."""
    import ast
    cls = target.partition(":")[2]
    d = os.path.join(task, "baseline_ref")
    if not cls or not os.path.isdir(d):
        return None
    hits = []
    for f in sorted(os.listdir(d)):
        try:
            with open(os.path.join(d, f)) as fh:
                tree = ast.parse(fh.read())
        except (OSError, SyntaxError, ValueError, UnicodeDecodeError):
            continue
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and n.name == cls:
                fwd = [x for x in n.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x.name == "forward"]
                if fwd:
                    a = fwd[0].args
                    names = [x.arg for x in a.posonlyargs + a.args] + ([a.vararg.arg] if a.vararg else []) + \
                        [x.arg for x in a.kwonlyargs] + ([a.kwarg.arg] if a.kwarg else [])
                    hits.append(names[1:])
    return hits[0] if len(hits) == 1 else None


# new: which names the recorded call is read with (OLD: SGLang ref["call_names"], vLLM Class.forward)
def call_names(task, meta, ref, fw, override=None):
    """``(names, source)``: ``override`` (``--call-names``); SGLang: ``ref["call_names"]`` (OLD); vLLM: the imported
    ``Class.forward`` (OLD), else the saved layer source (``source_forward_names``), else ``facts/layer.json``
    ``call_names``; ``(None, why)`` when none resolves."""
    if override:
        return list(override), "--call-names"
    if fw != "vllm":
        return ref.get("call_names"), "the reference's call_names (SGLang recorder)"
    target = str(meta.get("target_callable") or (meta.get("candidate_bind") or {}).get("target") or "")
    target = target.rsplit(".forward", 1)[0]
    n = forward_names(target)
    if n is not None:
        return n, f"inspect.signature({target}.forward)"
    n = source_forward_names(task, target)
    if n is not None:
        return n, f"baseline_ref source of {target}.forward"
    n = (_json(os.path.join(task, "facts", "layer.json"), {}) or {}).get("call_names") or ref.get("call_names")
    if n:
        return list(n), "facts/layer.json call_names"
    return None, f"{target}: not importable here, no baseline_ref source, no recorded call_names (pass --call-names)"


# new: the rebuilt layer's tensor formats (meta.loaded_formats source)
def loaded_formats(task):
    """``layer_weights/rank0.json`` (the capture's ``MK_PREFIX_FACTS`` index), else ``facts/loaded_formats.rank0.json``
    (MKUT8 T03's shim record of the same ``layer_capture.layer_tensors`` index); {} when neither exists."""
    for rel in (("layer_weights", "rank0.json"), ("facts", "loaded_formats.rank0.json")):
        d = _json(os.path.join(task, *rel))
        if isinstance(d, dict) and d.get("params") is not None:
            return d
    return {}


# new: the pinned pruned checkpoint's tensors of layer representative_index
def checkpoint_reader(task, meta):
    """``read(rel) -> tensor``: layer ``representative_index``'s checkpoint tensor ``<prefix>.layers.<L>.<rel>`` of the
    pinned pruned checkpoint (facts/checkpoint.json ``pruned_name`` under ``$MK_PRUNE_CACHE``); the served prefix is
    matched on the checkpoint names (one name must end with ``layers.<L>.<rel>``)."""
    import re
    ck = _json(os.path.join(task, "facts", "checkpoint.json"))
    if not isinstance(ck, dict) or not ck.get("pruned_name"):
        raise SystemExit("GENERATE_META: REFUSED facts/checkpoint.json missing (layer/tools/checkpoint_fact.py)")
    root = os.environ.get("MK_PRUNE_CACHE") or ""
    mdir = os.path.join(root, ck["pruned_name"])
    idx = (_json(os.path.join(mdir, "model.safetensors.index.json"), {}) or {}).get("weight_map")
    if not root or not idx:
        raise SystemExit(f"GENERATE_META: REFUSED no pruned checkpoint index at {mdir} (export MK_PRUNE_CACHE)")
    L = int(meta["representative_index"])
    strip = ""
    if is_drafter(meta):        # MKDRAFT5: the vehicle holds the draft layer renamed to draft_layer.dst; the names the
        dl = ck.get("draft_layer") or {}    # hook records are the entry owner's (decoder.<rel> = the layer's <rel>)
        if not isinstance(dl.get("dst"), int):
            raise SystemExit("GENERATE_META: REFUSED a drafter task's facts/checkpoint.json has no draft_layer.dst "
                             "(tools/checkpoint_fact.py pins the vehicle)")
        L, strip = int(dl["dst"]), "decoder."

    def read(rel):
        rel = rel[len(strip):] if strip and rel.startswith(strip) else rel
        pat = re.compile(r"(?:^|\.)layers\." + str(L) + r"\." + re.escape(rel) + "$")
        hits = [k for k in idx if pat.search(k)]
        if len(hits) != 1:
            raise SystemExit(f"GENERATE_META: REFUSED checkpoint name of layers.{L}.{rel}: {hits[:4]} (need one)")
        from safetensors import safe_open
        with safe_open(os.path.join(mdir, idx[hits[0]]), "pt") as f:
            return f.get_tensor(hits[0])
    return read


# new: OLD Session.w(0, ..) of a replicated gate, from the checkpoint
def gate_tensors(router, loaded, read):
    """(weight, bias) of the router as the rebuilt rank-0 layer holds them (OLD ``Session.w(0, ..)``): the checkpoint
    tensors cast to the rebuilt dtype; a rebuilt shape that is not the checkpoint's (sharded gate) is refused."""
    import torch
    params = loaded.get("params") or {}
    out = []
    for name in (router["module"] + ".weight", router.get("bias")):
        if not name:
            out.append(None)
            continue
        t = read(name)
        ent = params.get(name)
        if not ent:
            raise SystemExit(f"GENERATE_META: REFUSED {name} not in layer_weights/rank0.json")
        if list(t.shape) != list(ent[0]):
            raise SystemExit(f"GENERATE_META: REFUSED {name}: checkpoint shape {list(t.shape)} != the rebuilt "
                             f"{list(ent[0])} (a sharded gate: OLD read rank 0's rebuilt tensor; port that read)")
        out.append(t.to(getattr(torch, str(ent[1]).replace("torch.", ""))))
    return out[0], out[1]


# new: OLD step_generate's compare / io / topk part on given inputs (no task layout needed: the equivalence tests)
def compare_meta(task, names, ref, loaded, cfg, meta, hooks=None, shim_src="", fw="vllm", tv=False):
    """``(compare, io, topk_io, own)`` exactly as OLD step_generate set ``meta.compare`` / ``meta.io`` /
    ``meta.topk_io``: ``compare_spec`` (decoder_residual, else carried; ``tv``: the verify task's decode-step roles),
    then ``add_topk_out`` (layer indices ``meta.layer_indices`` or ``[representative_index]``), ``io`` popped out of
    the carried compare. RuntimeError / SystemExit = refused (OLD: the generate step failed)."""
    hooks = hooks or (os.path.join(task, "hooks") if task else None)
    # topk_out.py: the task's copy when it holds one, else the example package's (pure helpers: ref_own /
    # spec_of_ref); a layer that returns its own top-k without the task's top-k files is refused (unchecked_topk)
    _CTX["hooks"] = hooks if hooks and os.path.isfile(os.path.join(hooks, "topk_out.py")) else DEFAULT_TOPK_HOOKS
    if is_drafter(meta):
        return drafter_compare_meta(task, names, ref, loaded, cfg, meta, hooks, shim_src)
    cmp = compare_spec(task, None, ref["steps"], loaded, cfg, names=names, tables=router_table_modules(meta),
                       vllm_tv_ref=ref if tv else None)
    if cmp is None:
        raise RuntimeError(f"call {names}: neither decoder_residual (hidden_states / residual -> two tensors) nor "
                           "carried (an output with no same-shape float arg to pair with): no compare form")
    own = add_topk_out(cmp, ref, cfg, meta.get("layer_indices") or [meta.get("representative_index")])
    if own and task is not None:
        why = unchecked_topk(os.path.join(task, "layer_hooks.py"), own)
        if why:
            raise RuntimeError(why)
    io = cmp.pop("io", None)
    tio = topk_io(meta, ref, cmp, own, fw, shim_src, hooks) if hooks else None
    return cmp, io, tio, own


# new: the CLI's meta (OLD step_generate meta part)
def generate(task, read=None, names=None):
    """``(meta, router_tie fact or None, summary)`` of the generate step (nothing written). ``names``: the call names
    (``--call-names``) when they cannot be resolved here."""
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    SR = _load("_gm_synth_ref", os.path.join(task, "mk_ut", "synth_ref.py"))
    CMP = _load("_gm_compare", os.path.join(task, "mk_ut", "compare.py"))
    for k in (SGL_MHC_META_KEY,):
        if k in meta:
            raise SystemExit(f"GENERATE_META: REFUSED meta.{k}: OLD's DS-I12 mhc1 compare (compare_spec twice over the "
                             "deferred tuple) is not ported")
    ref = SR.cached(task, meta, 0)
    if ref is None or not ref.get("steps"):
        raise SystemExit("GENERATE_META: REFUSED no cached live reference for this task's key (run the capture; a "
                         "change of a cache-key input after it needs --from capture)")
    loaded = loaded_formats(task)
    cfg = model_config(meta["model_path"])
    fw = (meta.get("framework") or {}).get("name") or (meta.get("regime") or {}).get("framework") or "vllm"
    names, nsrc = call_names(task, meta, ref, fw, names)
    if not names:
        raise SystemExit(f"GENERATE_META: REFUSED call names: {nsrc}")
    hooks = os.path.join(task, "hooks")
    # the declaration decides (OLD: the task vendored the tv files; every new-layout vLLM task may carry the whole
    # hooks/ package, so the guard file's presence alone would treat a plain decode task as a verify task)
    tv = fw == "vllm" and VLLM_TV_META_KEY in meta
    shim = os.path.join(task, "layer_hooks.py")
    shim_src = open(shim).read() if os.path.isfile(shim) else ""
    rdr = read
    if rdr is None:
        def rdr(rel, _r=[]):
            if not _r:
                _r.append(checkpoint_reader(task, meta))
            return _r[0](rel)
    set_context(read=rdr, loaded=loaded, router_gaps=CMP.router_gaps, hooks=hooks)
    try:
        cmp, io, tio, own = compare_meta(task, names, ref, loaded, cfg, meta, hooks=hooks, shim_src=shim_src, fw=fw,
                                         tv=tv)
    except RuntimeError as exc:
        raise SystemExit(f"GENERATE_META: REFUSED {exc}") from None
    fact = next((f for f in reversed(_CTX.get("facts") or []) if f is not None), None)
    old = meta.get("compare") if isinstance(meta.get("compare"), dict) else {}
    kept = {k: v for k, v in old.items() if k not in FORM_KEYS}
    meta["compare"] = dict(cmp, **kept)
    if io is not None:
        meta["io"] = io
    else:
        meta.pop("io", None)
    if tio is not None:
        meta["topk_io"] = tio
    else:
        meta.pop("topk_io", None)
    meta["stage_boundaries_captured"] = list(ref.get("boundaries") or [])
    meta["loaded_formats"] = {k: loaded.get(k) for k in ("params", "buffers", "deep") if k in loaded}
    decl = (_json(os.path.join(task, "facts", "index_sets.json"), {}) or {}).get("declaration") or {}
    if decl:
        meta["index_sets"] = decl
    else:
        meta.pop("index_sets", None)
    tp = int(meta.get("tp") or 1)
    part, why = False, "TP 1"
    if cmp.get("form") != "decoder_residual":
        why = f"n/a (form {cmp.get('form')})"
    elif cmp.get("stream_in") == DRAFT_STREAM_IN:
        why = "n/a (drafter: the decoder's input is the entry's eh_proj output, no hidden / residual argument)"
    elif tp > 1:
        part, why = hidden_partial(cmp, [ref] + [SR.cached(task, meta, r) for r in range(1, tp)])
    meta.setdefault("agent", {})["hidden_partial_detection"] = {"detected": bool(part), "why": why}
    router = meta["compare"].get("router")
    summary = {"compare": {k: v for k, v in meta["compare"].items() if k not in ("router", "topk_out")},
               "router": {k: router.get(k) for k in ("module", "topk", "bias", "tie_rel")} if router else None,
               "topk_out": {k: (meta["compare"].get("topk_out") or {}).get(k) for k in ("width", "consumer")}
               if own else None, "topk_io": tio, "call_names": names, "call_names_from": nsrc,
               "io": [f"{a['name']}={a['role']}" + (f"/{a['sub']}" if a.get("sub") else "") for a in io["args"]]
               if io else None, "vllm_tv": tv,
               "kept_compare_keys": sorted(kept), "stage_boundaries_captured": meta["stage_boundaries_captured"],
               "index_sets": sorted(decl), "hidden_partial": meta["agent"]["hidden_partial_detection"],
               "steps": len(ref["steps"])}
    return meta, fact, summary


# new: the generate-time facts (OLD lite_convert wrote facts after generate)
def write_generate_facts(task, meta):
    """Rewrite the facts that depend on the generate-time meta through ``<task>/hooks/facts_writer.py``
    (``generate_facts``: ``act_stats.json`` with the ``pools`` of meta.io's resample-drawn carried args,
    ``topk_out.json`` with meta.compare.topk_out as its declaration) from every rank's cached reference. Returns the
    rewritten names ([] when none applies). Refused on a locked task."""
    needs_pool = any(a.get("role") == "carried" and (a.get("draw") or {}).get("kind") == "resample"
                     for a in (meta.get("io") or {}).get("args") or [])
    needs_topk = bool((meta.get("compare") or {}).get("topk_out"))
    if not (needs_pool or needs_topk):
        return []
    if os.path.exists(os.path.join(task, "verdict", "ut.inputs.json")):
        raise SystemExit("GENERATE_META: REFUSED the task is locked (verdict/ut.inputs.json): facts are pinned")
    path = os.path.join(task, "hooks", "facts_writer.py")
    if not os.path.isfile(path):
        raise SystemExit(f"GENERATE_META: REFUSED {path} missing: facts/act_stats.json pools / facts/topk_out.json "
                         "must be rewritten from the generate-time meta (copy the example hooks/ or write them)")
    FW = _load("_gm_facts_writer_" + str(abs(hash(os.path.realpath(path)))), path)
    if not callable(getattr(FW, "generate_facts", None)):
        raise SystemExit(f"GENERATE_META: REFUSED {path} has no generate_facts (copy the current example hooks/)")
    if is_drafter(meta) and needs_topk:
        drafter_topk_rows(FW)
    SR = _load("_gm_synth_ref", os.path.join(task, "mk_ut", "synth_ref.py"))
    refs = [SR.cached(task, meta, r) for r in range(int(meta.get("tp") or 1))]
    if any(r is None for r in refs):
        raise SystemExit("GENERATE_META: REFUSED not every rank's live reference is cached (facts need all ranks)")
    return FW.generate_facts(task, refs, meta)


# new: MKDRAFT5 -- the facts' returned-top-k check reads a drafter extend's R x Q rows
def drafter_rows_view(step):
    """``step`` as the per-sequence top-k rule reads it: a drafter draft_extend step (``extra.draft`` phase
    draft_extend, q_per_req, prefix_lens) holds R x Q rows, row r*Q + j limited by its own position P_r + j + 1 (the
    judge's ut_gates.topk_verify_rows rule), so its kv_window seq_lens are replaced by those per-row limits; any other
    step unchanged."""
    ex = step.get("extra") or {}
    d = ex.get("draft") or {}
    q, pre = d.get("q_per_req"), d.get("prefix_lens")
    if d.get("phase") != "draft_extend" or not isinstance(q, int) or not isinstance(pre, list) or not pre:
        return step
    return dict(step, extra=dict(ex, kv_window=[{"seq_len": int(p) + j + 1} for p in pre for j in range(q)]))


# new: MKDRAFT5
def drafter_topk_rows(FW):
    """facts_writer's topk_out module (the proven bytes, unchanged) with its ``reference_problems`` reading a
    drafter's steps through ``drafter_rows_view`` (for this process: generate_meta writes facts/topk_out.json)."""
    T = FW._topk_out()
    orig = getattr(T, "reference_problems", None)
    if orig is None or getattr(orig, "_mk_drafter_rows", False):
        return
    def reference_problems(ref, decl):
        steps = [drafter_rows_view(s) for s in (ref or {}).get("steps") or []]
        return orig(dict(ref or {}, steps=steps), decl)
    reference_problems._mk_drafter_rows = True
    T.reference_problems = reference_problems


# new: the pre-capture top-k plan (OLD init chose the harness from the config)
def topk_plan(task):
    """From the model config alone (no capture): whether the task's layers return their own top-k
    (``returns_own_topk``) and which layers read it (``topk_consumers``). True = the shim must load the top-k harness
    (``cases_sglang_topk``; write_cases.py stamps it) BEFORE the capture."""
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    cfg = model_config(meta["model_path"])
    idx = meta.get("layer_indices") or [meta.get("representative_index")]
    return {"layer_indices": idx, "returns_own_topk": returns_own_topk(cfg, idx),
            "consumers": topk_consumers(cfg, idx), "reads_prev_topk": [skips_topk(cfg, int(i)) for i in idx]}


# new: CLI
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="the generate step's meta (OLD step_generate): meta.compare (+ router "
                                             "tie, topk_out), meta.io, meta.topk_io, stage_boundaries_captured, "
                                             "loaded_formats, index_sets; the generate-time facts")
    ap.add_argument("--task", required=True)
    ap.add_argument("--call-names", help="comma-separated forward parameter names of the recorded call (when the "
                                         "class cannot be imported / no baseline_ref source)")
    ap.add_argument("--no-facts", action="store_true", help="do not rewrite facts/act_stats.json / topk_out.json")
    ap.add_argument("--plan", action="store_true", help="print the config's top-k plan (before the capture)")
    ap.add_argument("--print", action="store_true", help="print the summary, write nothing")
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    if a.plan:
        print("GENERATE_META_PLAN: " + json.dumps(topk_plan(task)))
        return 0
    names = [n.strip() for n in a.call_names.split(",") if n.strip()] if a.call_names else None
    meta, fact, summary = generate(task, names=names)
    if not a.print:
        if fact is not None:
            write_router_tie(task, fact)
        p = os.path.join(task, "meta.json")
        with open(p + ".tmp", "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(p + ".tmp", p)
        summary["facts_rewritten"] = [] if a.no_facts else write_generate_facts(task, meta)
    print("GENERATE_META: " + json.dumps(summary, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
