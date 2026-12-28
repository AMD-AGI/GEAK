"""O2: a runnable float64 ``ref_stages.py`` draft for cuts the GQA / MoE seed does not describe.

``contract_draft.emit_stub_ref_stages`` hands the drafted stages here. Every stage whose recipe stage has a
*family emitter* (``FAMILIES``, keyed by ``(recipe id, stage id)``) and whose facts are complete gets a
float64 stage function composed of ``ref_stage_lib`` helpers, a STAGE_IO entry and derived numerics; any
other stage keeps the NotImplementedError stub (``Gap``: the reason goes into the stage's docstring and
``draft_report.json`` ``ref_emit``). The emitter reads only:

  * the recipe id, the stage's ports / weights (``stages.json``) and the recipe's ``ref_weights`` roles;
  * the facts (config / model-source / capture facts: ``hc_mult``, ``compress_ratio``, the captured boundary
    calls' scalar arguments ``capture_args``, the layer call's io record ...);
  * the ``ref`` parameters of the backend tables its native specs name (``knowledge/backends``): every
    rounding / format choice of a native op is a table fact there, never a literal of this module.

What it assembles around the stage functions is generic (ports and captured boundaries only):

  * ``_chain(S, i, ids, ext)`` runs stages in order on every rank, feeding each input port the nearest
    earlier output of that name (port names are the data flow) cast to its port dtype (the deployed store);
  * a check composes its stages on the captured boundary call: its *external* inputs (inputs of its
    stages no earlier stage of the check produces, in order) are the call's leading positional args, its
    outputs (outputs no later stage of the check consumes) the call's outputs in order -- both verified
    against the capture (``capture_args``) at draft time, else the check stays a stub;
  * ``LAYER`` chains every stage from the layer call's args (``meta.io`` names) to its outputs (a layer
    output named ``n`` is the last stage output named ``n`` or ``n<digits>``; the rest, in order, are the
    chain's final unconsumed outputs), plus the ``router_topk`` item when a stage outputs ``topk_ids``;
  * ``STAGE_IO``: inputs = the check's boundary args through the earlier stages of the check; ref = the
    stage function; native = a replay of the captured boundary call when the stage IS that call (its
    tensor arguments taken from the layer by weight name), else a NotImplementedError naming its sources.

No model is named here; the families branch only on recipe ids, ports, facts and table parameters.
"""

from __future__ import annotations

import json
import os
import re
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "knowledge", "backends")

# stages.json dtype names -> torch dtype names (the capture's descriptions)
PORT_TORCH = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32", "fp64": "float64", "int64": "int64",
              "int32": "int32", "int16": "int16", "int8": "int8", "uint8": "uint8", "bool": "bool",
              "fp8_e4m3fnuz": "float8_e4m3fnuz", "fp8_e4m3": "float8_e4m3fn"}


class Gap(Exception):
    """A stage (or check / LAYER) the draft cannot write runnable: the message says what is missing."""


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------

def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


class Ctx:
    """What a family emitter may read: facts, the drafted stages / checks, each stage's recipe spec
    (``specs[sid] = {recipe, native: [[backend, op], ...], ref_weights: {key: role}}``) and the backend
    tables those natives name."""

    def __init__(self, facts, stages, checks, specs=None, framework="vllm", tables_root=TABLES_ROOT):
        self.F = facts
        self.stages = stages
        self.by_id = {s["id"]: s for s in stages}
        self.checks = checks
        self.specs = specs or {}
        self.framework = framework
        self.tables_root = tables_root
        self._tables = {}
        self.cap = facts.get("capture_args") or {}

    # -- tables -------------------------------------------------------------
    def table_op(self, backend, op):
        key = (backend, op)
        if key not in self._tables:
            t = _json(os.path.join(self.tables_root, self.framework, f"{backend}.json"), {}) or {}
            self._tables[key] = ((t.get("ops") or {}).get(op) or {})
        return self._tables[key]

    def ref_params(self, sid, op):
        """The ``ref`` parameters of the first native spec of ``sid`` whose op is ``op`` ({} when none):
        ``{name: value}`` plus ``_table`` / ``_facts`` (the table and the fact ids each value cites)."""
        for be, o in (self.specs.get(sid) or {}).get("native") or []:
            if o != op:
                continue
            ref = (self.table_op(be, o) or {}).get("ref") or {}
            out = {k: (v.get("value") if isinstance(v, dict) and "value" in v else v) for k, v in ref.items()}
            if out:
                out["_table"] = f"{be}:{o}"
                out["_facts"] = {k: list(v.get("facts") or []) for k, v in ref.items() if isinstance(v, dict)}
            return out
        return {}

    def need(self, params, *keys, what=""):
        miss = [k for k in keys if params.get(k) is None]
        if miss:
            raise Gap(f"{what or 'backend table'} {params.get('_table') or '(no native table)'} has no ref "
                      f"parameter(s) {miss}")
        return [params[k] for k in keys]

    # -- facts --------------------------------------------------------------
    def fact(self, key, *, kind=None):
        v = self.F.get(key)
        if v is None or (kind is not None and not isinstance(v, kind)) or isinstance(v, bool) and kind in (int, float):
            raise Gap(f"fact {key!r} not recorded")
        return v

    # -- weights ------------------------------------------------------------
    def weight(self, sid, key):
        """The stage's weight name for the recipe's ``ref_weights[key]`` role (a role of
        contract_aliases.WEIGHT_ALIASES or a weight name), among the stage's own weights."""
        import contract_aliases as CA
        role = ((self.specs.get(sid) or {}).get("ref_weights") or {}).get(key)
        if not role:
            raise Gap(f"recipe gives no ref_weights[{key!r}] for stage {sid}")
        ws = [str(w) for w in self.by_id[sid].get("weights") or []]
        if role in ws:
            return role
        hit = CA.resolve_weight(role[:-7] if role.endswith(".weight") else role, ws)
        if not hit:
            raise Gap(f"stage {sid}: no weight of role {role!r} among {ws}")
        return hit

    # -- capture ------------------------------------------------------------
    def call(self, boundary, k=0):
        calls = self.cap.get(boundary) or []
        if k >= len(calls):
            raise Gap(f"capture records no call {k} of boundary {boundary!r}")
        return calls[k]


def _is_tensor_desc(d):
    return isinstance(d, dict) and "shape" in d and "dtype" in d


# ---------------------------------------------------------------------------
# stage emission result
# ---------------------------------------------------------------------------

class StageCode:
    """A family's runnable stage: ``defs`` (module-level code, the stage function and its helpers),
    ``ref`` (an expression of ``S, i, X, r`` giving the tuple of float64 outputs), ``native`` (code
    defining ``_native_<sid>(layer, **inputs)``, or None), ``numerics`` (stages.json numerics of the
    stage), ``consts`` ([(name, value)]), ``notes`` (docstring lines), ``report`` (draft_report)."""

    def __init__(self, defs, ref, numerics, *, native=None, consts=None, notes=None, report=None, imports=None,
                 kv_ref=None):
        self.defs, self.ref, self.numerics = defs, ref, numerics
        self.kv_ref = kv_ref   # an expression of S, i, X, r: (K, V) the stage writes (STAGE_IO kv_ref), or None
        self.native, self.consts = native, list(consts or [])
        self.notes, self.report, self.imports = list(notes or []), dict(report or {}), list(imports or [])


# ---------------------------------------------------------------------------
# data flow: checks and LAYER over ports
# ---------------------------------------------------------------------------

def _outs(st):
    return [o.get("name") for o in st.get("outputs") or []]


def _ins(st):
    return [x.get("name") for x in st.get("inputs") or []]


def bind_ports(stages_by_id, ids):
    """``check_ports`` plus the bindings of the second rule of ``contract_stage.name_edges``: an input no earlier stage outputs under its own name, whose name an earlier stage
    already took as an external input, reads the nearest earlier output whose name contains it (``residual``
    -> ``residual_in``). Returns (ext, outs, src) with ``src = {"<stage>.<input>": <output name>}`` for those
    inputs only (empty when every input is bound by its own name)."""
    produced, ext, src, seen = set(), [], {}, []
    for sid in ids:
        for n in _ins(stages_by_id[sid]):
            if n in produced:
                continue
            if n in ext:
                hit = next((o for _, outs_ in reversed(seen) for o in outs_ if o and n in o), None)
                if hit:
                    src[f"{sid}.{n}"] = hit
                continue
            ext.append(n)
        produced.update(_outs(stages_by_id[sid]))
        seen.append((sid, _outs(stages_by_id[sid])))
    outs = []
    for k, sid in enumerate(ids):
        later = {n for s in ids[k + 1:] for n in _ins(stages_by_id[s])}
        later |= {o for key, o in src.items() if key.split(".", 1)[0] in ids[k + 1:]}
        outs += [o for o in _outs(stages_by_id[sid]) if o not in later]
    return ext, outs, src


def _port_fmt(st, name, side="inputs"):
    return next((p.get("dtype") for p in st.get(side) or [] if p.get("name") == name), None)


def _desc_ok(desc, fmt):
    """A captured arg description matches a port dtype."""
    if not _is_tensor_desc(desc):
        return False
    want = PORT_TORCH.get(str(fmt))
    return want is None or desc["dtype"] == want


def _walk_desc(d):
    if _is_tensor_desc(d):
        return [d]
    if isinstance(d, (list, tuple)):
        return [x for v in d for x in _walk_desc(v)]
    if isinstance(d, dict):
        return [x for v in d.values() for x in _walk_desc(v)]
    return []


def plan_check(ctx, ch, captured_name):
    """The data-flow plan of one check, verified against the captured boundary call:
    ``{name, boundary, call, ids, ext, outs}``; Gap when the capture does not fit the ports."""
    ids = list(ch.get("stages") or [])
    call = int(ch.get("call") or 0)
    ext, outs, src = bind_ports(ctx.by_id, ids)
    c = ctx.call(captured_name, call)
    args = c.get("args") or []
    kw = {}
    if len(args) < len(ext):
        kw = _kwarg_ports(ctx, ch, captured_name, call, ids, ext[len(args):], c.get("kwargs") or {})
    for j, n in enumerate(ext):
        if n in kw:
            continue
        st = next(ctx.by_id[s] for s in ids if n in _ins(ctx.by_id[s]))
        if not _desc_ok(args[j], _port_fmt(st, n)):
            raise Gap(f"check {ch['name']}: input {n!r} ({_port_fmt(st, n)}) is not boundary {captured_name!r} "
                      f"arg {j} ({args[j]})")
    caps = _walk_desc(c.get("out"))
    if len(caps) != len(outs):
        raise Gap(f"check {ch['name']}: boundary {captured_name!r} call {call} returns {len(caps)} tensors, the "
                  f"check's stages {len(outs)} outputs {outs}")
    for n, d in zip(outs, caps):
        st = next(ctx.by_id[s] for s in ids if n in _outs(ctx.by_id[s]))
        if not _desc_ok(d, _port_fmt(st, n, "outputs")):
            raise Gap(f"check {ch['name']}: output {n!r} ({_port_fmt(st, n, 'outputs')}) is not the captured "
                      f"output ({d})")
    plan = {"name": ch["name"], "boundary": captured_name, "call": call, "ids": ids, "ext": ext, "outs": outs}
    if kw:
        plan["kw"] = kw
    if src:
        plan["src"] = src
    return plan


def _kwarg_ports(ctx, ch, captured_name, call, ids, rest, kwargs):
    """The trailing external inputs ``rest`` of a check whose boundary call passes them by keyword: a port
    reads the keyword of its own name, else the one remaining tensor keyword of its dtype (verified against
    the capture); anything ambiguous or missing is a Gap. ``{port: keyword}``."""
    out, left = {}, {k: d for k, d in kwargs.items() if _is_tensor_desc(d)}
    for n in rest:
        st = next(ctx.by_id[s] for s in ids if n in _ins(ctx.by_id[s]))
        if n in left and _desc_ok(left[n], _port_fmt(st, n)):
            out[n] = n
            left.pop(n)
    for n in rest:
        if n in out:
            continue
        st = next(ctx.by_id[s] for s in ids if n in _ins(ctx.by_id[s]))
        hits = [k for k, d in left.items() if _desc_ok(d, _port_fmt(st, n))]
        if len(hits) != 1 or len([m for m in rest if m not in out]) != len(left):
            raise Gap(f"check {ch['name']}: boundary {captured_name!r} call {call} passes {sorted(kwargs)} by "
                      f"keyword; input {n!r} ({_port_fmt(st, n)}) matches {hits or 'none'} of the remaining "
                      f"{sorted(left)}")
        out[n] = hits[0]
        left.pop(hits[0])
    return out


def plan_layer(ctx, layer_outputs):
    """``{ext: {port: arg index}, outs: [stage output per layer output], topk: bool}`` of LAYER."""
    io = (ctx.F.get("meta") or {}).get("io") or {}
    arg_idx = {a.get("name"): int(a.get("index")) for a in io.get("args") or [] if isinstance(a, dict)}
    order = [s["id"] for s in ctx.stages]
    ext, outs_all, src = bind_ports(ctx.by_id, order)
    if not arg_idx:
        return _plan_layer_decoder(ctx, order, ext, outs_all, src)
    miss = [n for n in ext if n not in arg_idx]
    if miss:
        raise Gap(f"LAYER: stage inputs {miss} are neither produced by a stage nor layer args {sorted(arg_idx)}")
    produced = [(sid, o) for sid in order for o in _outs(ctx.by_id[sid])]
    picked, used = [], set()
    for name in layer_outputs:
        hit = next(((sid, o) for sid, o in reversed(produced)
                    if o == name or re.fullmatch(re.escape(name) + r"\d+", o or "")), None)
        picked.append(hit[1] if hit else None)
        if hit:
            used.add(hit[1])
    rest = [o for o in outs_all if o not in used]
    for k, p in enumerate(picked):
        if p is None:
            if not rest:
                raise Gap(f"LAYER: no stage output for layer output {layer_outputs[k]!r}")
            picked[k] = rest.pop(0)
    lay = ctx.F.get("layer_call_args") or {}
    caps = _walk_desc(lay.get("out"))
    if caps and len(caps) != len(picked):
        raise Gap(f"LAYER: the layer call returns {len(caps)} tensors, LAYER_OUTPUTS has {len(picked)}")
    for n, d in zip(picked, caps):
        sid = next(s for s, o in reversed(produced) if o == n)
        if not _desc_ok(d, _port_fmt(ctx.by_id[sid], n, "outputs")):
            raise Gap(f"LAYER: stage output {sid}.{n} does not match the captured layer output {d}")
    plan = {"ext": {n: arg_idx[n] for n in ext}, "outs": picked,
            "topk": any(o == "topk_ids" for _, o in produced)}
    if src:
        plan["src"] = src
    return plan


def _plan_layer_decoder(ctx, order, ext, outs_all, src):
    """LAYER's plan for a layer without a Freeze io record (``meta.io``) whose output is compared in the
    ``decoder_residual`` form (``meta.compare``: the layer maps (hidden at ``hidden_arg``, residual at
    ``residual_arg``) to (branch, residual), a residual None meaning the stream is the hidden input alone):
    the first stage's first input is the hidden arg; an input named ``residual`` the residual arg, the
    hidden arg when the captured residual is None (``alt``); any other input the one remaining layer arg
    of its dtype. Outputs: the branch = the last stage's last unconsumed output, the residual = the one
    other unconsumed output. Every binding is checked against the captured layer call."""
    cmp = (ctx.F.get("meta") or {}).get("compare") or {}
    if cmp.get("form") != "decoder_residual":
        raise Gap(f"LAYER: no meta.io record of the layer's args and compare form {cmp.get('form')!r} is not "
                  f"decoder_residual")
    h, s = int(cmp.get("hidden_arg", -1)), int(cmp.get("residual_arg", -1))
    lay = ctx.F.get("layer_call_args") or {}
    largs = list(lay.get("args") or [])
    if not (0 <= h < len(largs) and 0 <= s < len(largs)) or h == s:
        raise Gap(f"LAYER: hidden_arg {h} / residual_arg {s} do not index the captured layer call's {len(largs)} args")

    def fmt(n):
        st = next(ctx.by_id[x] for x in order if n in _ins(ctx.by_id[x]))
        return _port_fmt(st, n)
    first = (_ins(ctx.by_id[order[0]]) or [None])[0]
    m, alt = {}, {}
    if first in ext:
        m[first] = h
    if "residual" in ext and "residual" != first:
        m["residual"], alt["residual"] = s, h
    left = [j for j in range(len(largs)) if j not in (h, s)]
    for n in ext:
        if n in m:
            continue
        hits = [j for j in left if _desc_ok(largs[j], fmt(n))]
        if len(hits) != 1:
            raise Gap(f"LAYER: input {n!r} ({fmt(n)}) matches layer args {hits or 'none'} of {left}")
        m[n] = hits[0]
        left.remove(hits[0])
    for n, j in m.items():
        if largs[j] is None and n in alt:
            continue
        if not _desc_ok(largs[j], fmt(n)):
            raise Gap(f"LAYER: input {n!r} ({fmt(n)}) is not the captured layer arg {j} ({largs[j]})")
    last = ctx.by_id[order[-1]]
    branch = next((o for o in reversed(_outs(last)) if o in outs_all), None)
    rest = [o for o in outs_all if o != branch]
    if branch is None or len(rest) != 1:
        raise Gap(f"LAYER: decoder_residual needs (branch, residual): unconsumed outputs {outs_all}")
    picked = [branch, rest[0]]
    produced = [(sid, o) for sid in order for o in _outs(ctx.by_id[sid])]
    caps = _walk_desc(lay.get("out"))
    if len(caps) != 2:
        raise Gap(f"LAYER: the layer call returns {len(caps)} tensors, decoder_residual 2")
    for n, d in zip(picked, caps):
        sid = next(x for x, o in reversed(produced) if o == n)
        if not _desc_ok(d, _port_fmt(ctx.by_id[sid], n, "outputs")):
            raise Gap(f"LAYER: stage output {sid}.{n} does not match the captured layer output {d}")
    plan = {"ext": {n: m[n] for n in ext}, "outs": picked, "topk": any(o == "topk_ids" for _, o in produced),
            "form": "decoder_residual"}
    if alt:
        plan["alt"] = alt
    if src:
        plan["src"] = src
    return plan


# ---------------------------------------------------------------------------
# families
# ---------------------------------------------------------------------------

FAMILIES = {}


def family(*keys):
    def deco(fn):
        for k in keys:
            FAMILIES[k] = fn
        return fn
    return deco


FAMILY_PROBLEMS = []     # framework family examples that failed to load (named in the Gap of a stage left without one)


def _load_families():
    """Family modules register themselves on import (each optional: a missing one leaves its stages stubs); then the
    framework families written for one framework build (``examples/<fw>/ref_family_<fw>*.py``, tools/fw_examples.py),
    a failing one recorded in :data:`FAMILY_PROBLEMS`."""
    import importlib
    for mod in ("contract_ref_emit_hc", "contract_ref_emit_moe", "contract_ref_emit_attn", "contract_ref_emit_gqa"):
        try:
            importlib.import_module(mod)
        except ImportError as e:   # a family not written yet
            if getattr(e, "name", None) != mod:
                raise
    import frameworks as FW
    import fw_examples as FX
    for fw in FW.REGISTRY:
        try:
            if FX.path(fw, "ref_family"):
                FX.load(fw, "ref_family")
        except FX.FwExampleError as e:
            if str(e) not in FAMILY_PROBLEMS:
                FAMILY_PROBLEMS.append(str(e))


def emit_stage(ctx, sid):
    spec = ctx.specs.get(sid) or {}
    fn = FAMILIES.get((spec.get("recipe"), sid))
    if fn is None:
        raise Gap(f"no runnable draft for recipe stage {spec.get('recipe')}:{sid}"
                  + (f" (framework family examples failed: {'; '.join(FAMILY_PROBLEMS)})" if FAMILY_PROBLEMS else ""))
    try:
        return fn(ctx, sid)
    except Gap:
        raise
    except Exception as e:  # noqa: BLE001  (a family bug must not break the draft: the stage stays a stub)
        raise Gap(f"family emitter error {type(e).__name__}: {e}") from e


# ---------------------------------------------------------------------------
# the file
# ---------------------------------------------------------------------------

RUNTIME = '''
F64 = torch.float64
_TORCH = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "fp64": torch.float64,
          "int64": torch.int64, "int32": torch.int32, "uint8": torch.uint8}
REPORT = {}   # per-step notes of the stage functions (e.g. index adoptions)


def _W(S, r):
    """Rank r's layer tensors by name."""
    return lambda name: S.w(r, name)


def _port(t, fmt):
    """A float64 reference value as the port's deployed dtype (the store the next stage reads)."""
    dt = _TORCH.get(fmt)
    if dt is None:
        raise ValueError(f"port dtype {fmt!r}")
    t = L.f64(t)
    return t.round().to(dt) if not dt.is_floating_point else t.to(dt)


def _flat(x):
    """The tensors of a captured output, in order (nested lists / tuples / dicts)."""
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, dict):
        return [t for v in x.values() for t in _flat(v)]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in _flat(v)]
    return []


def _chain(S, i, ids, ext):
    """Run the stages ``ids`` in order on the ranks of ``ext`` ({rank: {port: deployed tensor}}); every
    input port reads the nearest earlier value of its name, stored as its port dtype. Returns
    ({rank: {port: float64 ref}}, {rank: {port: deployed tensor}}). A stage with tp > 1 (a reduction
    across ranks) is computed once on every rank's inputs."""
    vals = {r: dict(ext[r]) for r in ext}
    refs = {r: {} for r in ext}
    for sid in ids:
        sp = _SPEC[sid]
        X = {r: {n: vals[r][n] for n in sp["in"]} for r in vals}
        once = None
        for r in sorted(vals):
            if sp["tp"] > 1 and once is not None:
                outs = once
            else:
                outs = tuple(_REF[sid](S, i, X, r))
                once = outs
            for n, t in zip(sp["out"], outs):
                refs[r][n] = t
                vals[r][n] = _port(t, sp["fmt"][n])
    return refs, vals


def _boundary_ext(S, i, ranks, chk):
    """The check's external inputs: its boundary call's leading args on each rank."""
    out = {}
    for r in ranks:
        b = S.boundary(r, i, chk["boundary"], call=chk["call"])
        args = list(b.get("args") or [])
        out[r] = {n: args[j] for j, n in enumerate(chk["ext"])}
    return out


def _run_check(S, i, chk):
    refs, _ = _chain(S, i, chk["ids"], _boundary_ext(S, i, S.ranks, chk))
    out = []
    for r in S.ranks:
        cap = _flat(S.boundary(r, i, chk["boundary"], call=chk["call"])["out"])
        out += [(r, n, refs[r][n], c) for n, c in zip(chk["outs"], cap)]
    return out


def _stage_inputs(sid):
    """STAGE_IO inputs of ``sid``: its check's boundary args through the earlier stages of that check."""
    chk = _CHECK_OF[sid]
    prior = chk["ids"][:chk["ids"].index(sid)]

    def inputs(S, i, r):
        ranks = S.ranks if any(_SPEC[p]["tp"] > 1 for p in prior) else [r]
        _, vals = _chain(S, i, prior, _boundary_ext(S, i, ranks, chk))
        return {n: vals[r][n] for n in _SPEC[sid]["in"]}
    return inputs


def _layer_arg(S, r, i, j):
    st = S.step(r, i)
    a = list(st.get("args") or [])
    if j < len(a):
        return a[j]
    name = next((x.get("name") for x in (S.meta.get("io") or {}).get("args") or [] if int(x.get("index", -1)) == j), None)
    return (st.get("kwargs") or {}).get(name)


def _attr(obj, dotted):
    """A layer attribute by its dotted weight name (``attn_norm.weight``)."""
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj
'''


# Emitted after RUNTIME only when a plan needs it (a binding by the name_edges contains rule, a boundary
# input passed by keyword, a LAYER arg with a None fallback): the plain RUNTIME text stays as it was.
RUNTIME_BIND = '''

def _chain(S, i, ids, ext, src=None):
    """RUNTIME's _chain, where an input listed in ``src`` ({"<stage>.<input>": output name}: the name_edges
    contains rule, e.g. residual -> residual_in) reads that output instead of its own name."""
    src = src or {}
    vals = {r: dict(ext[r]) for r in ext}
    refs = {r: {} for r in ext}
    for sid in ids:
        sp = _SPEC[sid]
        X = {r: {n: vals[r][src.get(f"{sid}.{n}", n)] for n in sp["in"]} for r in vals}
        once = None
        for r in sorted(vals):
            if sp["tp"] > 1 and once is not None:
                outs = once
            else:
                outs = tuple(_REF[sid](S, i, X, r))
                once = outs
            for n, t in zip(sp["out"], outs):
                refs[r][n] = t
                vals[r][n] = _port(t, sp["fmt"][n])
    return refs, vals


def _boundary_ext(S, i, ranks, chk):
    """The check's external inputs: its boundary call's leading args, or the keywords ``chk['kw']`` names."""
    out = {}
    kw = chk.get("kw") or {}
    for r in ranks:
        b = S.boundary(r, i, chk["boundary"], call=chk["call"])
        args, kwargs = list(b.get("args") or []), dict(b.get("kwargs") or {})
        out[r] = {n: (kwargs[kw[n]] if n in kw else args[j]) for j, n in enumerate(chk["ext"])}
    return out


def _run_check(S, i, chk):
    refs, _ = _chain(S, i, chk["ids"], _boundary_ext(S, i, S.ranks, chk), chk.get("src"))
    out = []
    for r in S.ranks:
        cap = _flat(S.boundary(r, i, chk["boundary"], call=chk["call"])["out"])
        out += [(r, n, refs[r][n], c) for n, c in zip(chk["outs"], cap)]
    return out


def _stage_inputs(sid):
    """STAGE_IO inputs of ``sid``: its check's boundary args through the earlier stages of that check."""
    chk = _CHECK_OF[sid]
    prior = chk["ids"][:chk["ids"].index(sid)]

    def inputs(S, i, r):
        ranks = S.ranks if any(_SPEC[p]["tp"] > 1 for p in prior) else [r]
        _, vals = _chain(S, i, prior, _boundary_ext(S, i, ranks, chk), chk.get("src"))
        src = chk.get("src") or {}
        return {n: vals[r][src.get(f"{sid}.{n}", n)] for n in _SPEC[sid]["in"]}
    return inputs


def _layer_arg_alt(S, r, i, j, alt):
    """Layer arg j, or arg ``alt`` when the captured arg j is None (decoder_residual: no residual yet)."""
    v = _layer_arg(S, r, i, j)
    return _layer_arg(S, r, i, alt) if v is None and alt is not None else v
'''


def _q(x):
    return repr(x)


def _has_json_keyword(x):
    if x is None or isinstance(x, bool):
        return True
    if isinstance(x, dict):
        return any(_has_json_keyword(k) or _has_json_keyword(v) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return any(_has_json_keyword(v) for v in x)
    return False


def _pylit(obj):
    """``obj`` (JSON data) as a Python literal for the emitted source. ``json.dumps`` text is Python only while it
    holds no ``null`` / ``true`` / ``false`` (a port without a dtype wrote ``null``: the drafted ref_stages.py failed
    to import with NameError, T09 / T10 / T11 / T17); then the same JSON value model (lists, str keys) is written with
    repr. Everything else keeps the json.dumps bytes (drafts that loaded before are byte-identical)."""
    data = json.loads(json.dumps(obj))
    return repr(data) if _has_json_keyword(data) else json.dumps(obj)


def emit(facts, stages, checks, notes=None, *, specs=None, stub_stage=None, stub_check=None, header=None,
         consts=None, stub_layer=None):
    """The runnable draft as text, and its ``ref_emit`` report. ``stub_stage(st)`` / ``stub_check(ch)`` /
    ``stub_layer()`` return the stub emitter's code lines for a stage / check / LAYER kept as stubs (with
    ``gap`` keyword: the reason); ``header`` the stub header lines (docstring, imports, constants)."""
    _load_families()
    ctx = Ctx(facts, stages, checks, specs, framework=facts.get("framework") or "vllm")
    report = {"runnable": [], "stubs": {}, "natives": {}, "checks": {}, "layer": None, "numerics": {}}
    codes = {}
    for st in stages:
        sid = st["id"]
        try:
            codes[sid] = emit_stage(ctx, sid)
            report["runnable"].append(sid)
            report["numerics"][sid] = "derived"
        except Gap as g:
            report["stubs"][sid] = str(g)
    captured = facts.get("_captured_boundary") or (lambda role: role)
    plans, seen = [], set()
    for ch in checks:
        if ch["name"] in seen:
            continue
        seen.add(ch["name"])
        ids = list(ch.get("stages") or [])
        stub = [s for s in ids if s not in codes]
        if stub:
            report["checks"][ch["name"]] = f"stub: stages {stub} are stubs"
            plans.append((ch, None, report["checks"][ch["name"]]))
            continue
        try:
            plan = plan_check(ctx, ch, captured(ch.get("boundary") or ch["name"]))
            report["checks"][ch["name"]] = "runnable"
            plans.append((ch, plan, None))
        except Gap as g:
            report["checks"][ch["name"]] = f"stub: {g}"
            plans.append((ch, None, str(g)))
    layer_outputs = facts.get("_layer_outputs") or []
    layer_plan, layer_gap = None, None
    if len(codes) == len(stages) and all(p is not None for _, p, _ in plans):
        try:
            layer_plan = plan_layer(ctx, layer_outputs)
            report["layer"] = "runnable"
        except Gap as g:
            layer_gap = str(g)
    else:
        layer_gap = f"stages / checks still stubs: {sorted(report['stubs']) or [c for c, v in report['checks'].items() if v != 'runnable']}"
    if layer_gap:
        report["layer"] = f"stub: {layer_gap}"

    out = list(header or [])
    extra_imports = sorted({m for c in codes.values() for m in c.imports})
    if extra_imports:
        out += extra_imports
    for c in codes.values():
        for k, v in c.consts:
            out.append(f"{k} = {_q(v)}")
    out.append(RUNTIME.rstrip("\n"))
    if any(p is not None and (p.get("kw") or p.get("src")) for _, p, _ in plans) \
            or (layer_plan is not None and (layer_plan.get("alt") or layer_plan.get("src"))):
        out.append(RUNTIME_BIND.rstrip("\n"))
    out.append("")
    # stage functions (runnable or stub), in stage order
    for st in stages:
        sid = st["id"]
        if sid in codes:
            out.append(codes[sid].defs.rstrip("\n"))
            out.append("")
        else:
            out += stub_stage(st, gap=report["stubs"][sid])
    # stage specs and ref adaptors
    out.append("# ---- stage data flow (ports) -------------------------------------------")
    spec = {st["id"]: {"in": _ins(st), "out": _outs(st), "fmt": {o["name"]: o.get("dtype") for o in st.get("outputs") or []},
                       "tp": int(st.get("tp") or 1) if str(st.get("tp") or 1).isdigit() else 1} for st in stages}
    out.append(f"_SPEC = {_pylit(spec)}")
    out.append("_REF = {")
    for st in stages:
        sid = st["id"]
        if sid in codes:
            out.append(f"    {sid!r}: lambda S, i, X, r: {codes[sid].ref},")
    out.append("}")
    out.append("")
    # checks
    out.append("# ---- checks against captured boundaries ---------------------------------")
    check_fns = {}
    for ch, plan, gap in plans:
        fn = "_check_" + re.sub(r"\W", "_", ch["name"])
        check_fns[ch["name"]] = fn
        if plan is None:
            out += stub_check(ch, gap=gap)
            continue
        out.append(f"_CHK_{fn[7:]} = {_pylit(plan)}")
        out.append(f"def {fn}(S, i):")
        if plan.get("kw"):
            out.append(f'    """Stages {plan["ids"]} composed on boundary {plan["boundary"]!r} call {plan["call"]}: inputs '
                       f'{plan["ext"]} = its leading args / the keywords {plan["kw"]}, outputs {plan["outs"]} = its '
                       f'outputs."""')
        else:
            out.append(f'    """Stages {plan["ids"]} composed on boundary {plan["boundary"]!r} call {plan["call"]}: inputs '
                       f'{plan["ext"]} = its leading args, outputs {plan["outs"]} = its outputs."""')
        out.append(f"    return _run_check(S, i, _CHK_{fn[7:]})")
        out.append("")
    chk_of = {}
    for ch, plan, _ in plans:
        if plan is None:
            continue
        for sid in plan["ids"]:
            chk_of.setdefault(sid, f"_CHK_{check_fns[ch['name']][7:]}")
    out.append("_CHECK_OF = {" + ", ".join(f"{sid!r}: {v}" for sid, v in chk_of.items()) + "}")
    out.append("")
    # LAYER
    out.append(f"LAYER_OUTPUTS = {layer_outputs!r}  # the layer call's outputs, step['out'][k] in this order")
    out.append("")
    if layer_plan is None:
        out += stub_layer(gap=layer_gap)
    else:
        order = [s["id"] for s in stages]
        out.append(f"_LAYER = {dict(layer_plan, ids=order)!r}")  # a Python literal (topk is a bool)
        out.append("def LAYER(S, i):")
        via = ("meta.io names" if not layer_plan.get("form") else
               f"{layer_plan['form']}: hidden / residual at meta.compare's hidden_arg / residual_arg")
        out.append(f'    """Every stage chained on every rank from the layer call\'s args ({via}) to its outputs'
                   + (' (+ the reference\'s own router choice, router_topk).' if layer_plan["topk"] else '.') + '"""')
        if layer_plan.get("alt"):
            out.append("    ext = {r: {n: _layer_arg_alt(S, r, i, j, _LAYER['alt'].get(n)) for n, j in _LAYER['ext'].items()} "
                       "for r in S.ranks}")
        else:
            out.append("    ext = {r: {n: _layer_arg(S, r, i, j) for n, j in _LAYER['ext'].items()} for r in S.ranks}")
        if layer_plan.get("src"):
            out.append("    refs, _ = _chain(S, i, _LAYER['ids'], ext, _LAYER['src'])")
        else:
            out.append("    refs, _ = _chain(S, i, _LAYER['ids'], ext)")
        out.append("    out = []")
        out.append("    for r in S.ranks:")
        out.append("        cap = _flat(S.step(r, i)['out'])")
        out.append("        out += [(r, n, refs[r][o], c) for n, o, c in zip(LAYER_OUTPUTS, _LAYER['outs'], cap)]")
        if layer_plan["topk"]:
            out.append("    out.append((0, 'router_topk', refs[0]['topk_ids'].round().to(torch.int64), None))")
        out.append("    return out")
        out.append("")
    # CHECKS
    out.append("CHECKS = {")
    for ch, plan, _ in plans:
        fn = check_fns[ch["name"]]
        ids = list(ch.get("stages") or [])
        if plan is not None and len(ids) > 1:
            num = f"_STAGES['numerics'][{(ch['name'] + '_composed')!r}]"
        elif plan is not None:
            num = None
        else:
            num = "{\"tol\": 0.5}"
        tail = f", \"numerics\": {num}" if num else ""
        out.append(f"    {ch['name']!r}: {{\"stages\": {ids!r}, \"run\": {fn}{tail}}},")
    out.append("}")
    out.append("")
    # STAGE_IO: only when every stage is runnable (a partial STAGE_IO would only add problems)
    if len(codes) == len(stages) and len(chk_of) == len(stages):
        out.append("# ---- STAGE_IO: the stage task dirs are generated from it ------------------")
        for st in stages:
            sid = st["id"]
            nat = codes[sid].native
            if nat:
                out.append(nat.rstrip("\n"))
                report["natives"][sid] = codes[sid].report.get("native", "replay")
            else:
                ins = _ins(st)
                out.append(f"def _native_{sid}(layer, {', '.join(ins)}{', kv=None' if st.get('kv') else ''}):")
                out.append(f'    """The deployed call of stage {sid}: not drafted (no single captured call is this stage)."""')
                out.append(f"    raise NotImplementedError({('native ' + sid + ': call the deployed code of this stage (native_sources.json)')!r})")
                report["natives"][sid] = "stub"
            out.append("")
        out.append("STAGE_IO = {")
        for st in stages:
            sid = st["id"]
            kvr = (f", \"kv_ref\": lambda S, i, X, r: {codes[sid].kv_ref}" if codes[sid].kv_ref else "")
            out.append(f"    {sid!r}: {{\"inputs\": _stage_inputs({sid!r}), \"ref\": _REF[{sid!r}], "
                       f"\"native\": _native_{sid}, \"kv\": {bool(st.get('kv'))}{kvr}}},")
        out.append("}")
        out.append("")
    else:
        report["stage_io"] = "not emitted: some stage or check is a stub"
    return "\n".join(out) + "\n", report, codes


def numerics_for(stages, checks, codes, facts):
    """stages.json numerics of the runnable stages (in place) and the composed check / layer numerics
    (``{name: numerics}`` to merge into stages.json's top-level numerics)."""
    import ref_stage_lib as L
    top = {}
    by_id = {s["id"]: s for s in stages}
    for sid, c in codes.items():
        by_id[sid]["numerics"] = c.numerics
    for ch in checks:
        ids = list(ch.get("stages") or [])
        if len(ids) > 1 and all(s in codes for s in ids):
            b = L.Bound(0.0, [])
            for s in ids:
                b = b + _stage_bound(by_id[s])
            top[f"{ch['name']}_composed"] = {"tol": b.value, "derivation": b.why + [
                "composition (first order, relative errors add) of the stage tols along the check's chain"]}
    if len(codes) == len(stages):
        b = L.Bound(0.0, [])
        for s in stages:
            b = b + _stage_bound(s)
        top["layer_derived"] = b.value
        top["layer_derivation"] = b.why + ["composition of the stage tols along the layer chain (an upper "
                                           "envelope from the stage bounds; calibrate measures the layer tol)"]
    return top


def _stage_bound(st):
    """One stage's contribution to a composed bound: its largest per-output tol (a stage's outputs feed the
    next stages; the composition takes the worst one, an upper envelope)."""
    import ref_stage_lib as L
    n = st.get("numerics") or {}
    if "tol" in n and isinstance(n.get("tol"), (int, float)):
        return L.Bound(float(n["tol"]), [f"{st['id']}: tol {float(n['tol']):.4g}"])
    best, name = 0.0, None
    for k, v in n.items():
        if isinstance(v, dict) and isinstance(v.get("tol"), (int, float)) and float(v["tol"]) >= best:
            best, name = float(v["tol"]), k
    return L.Bound(best, [f"{st['id']}: tol {best:.4g} (output {name}, the largest)"])


def wrap(text, indent="    ", width=104):
    return [indent + ln for ln in textwrap.wrap(text, width)]
