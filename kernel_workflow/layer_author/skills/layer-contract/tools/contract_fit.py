#!/usr/bin/env python3
"""fit-params (V2): the op_params of a Contract's template stages, fitted from the Freeze capture within one run.

    contract_stage.py fit-params --task T --contract C [--stages a,b] [--cap 64] [--dry-run] [--all] [--hints DIR]
                                 [--ar-probe FILE[,FILE]]

Which stages (U4): by default (``auto``) only the template stages a check-refs check covering them FAILS on (or no
check passes for): ``C/ref_check.json`` is read when it was written for the current ref_stages.py / stages.json
(``refs_sha``), over all steps and against the current oracle, else check-refs runs first (same Session). A
template stage whose checks all pass keeps its op_params, is recorded ``skipped_refs_pass`` (no candidate is
evaluated) and finish warns once naming those stages. When another stage's op_params changed in this run, the
covering checks of every skipped stage are re-run once with the selections in place (``recheck``); a skipped
stage one of them now fails on (its check composes the changed stage through ``_OP``) is fitted after all. If check-refs itself cannot run (it raises; ``refs_check.error``),
auto fits every template stage, as ``--all`` does. ``--all`` fits every template stage (the V2 behaviour:
a version mismatch alone re-fits them all).

All-reduce stages without a template (W4.3): a stage with ``tp`` > 1 and ``allreduce.round`` but no ``template``
is a target too, with ONE key, ``@allreduce.round`` over ``("rne", "trunc")`` (``contract_stage.AR_ROUNDS``), its
table value the all-reduce table's the draft used (``_ar_table``), no ``params.derive``; judged with the same
Session, checks and tol (the ORIGINAL stages.json's) as check-refs, the record written to ``allreduce.fit`` (not
``template.fit``). The reference is bound without editing it: ``ref_stage_lib.round_to`` of an ``L.allreduce``
result reads the stage's ``allreduce.round`` (``ar_stage_of``). Selection for ``@allreduce.round`` only (template
stages too): trunc and rne differ by at most one ulp per element, so max(err / tol) cannot tell them apart. Among
the candidates that pass at the unchanged tol, when both roundings pass, the per-element bit agreement of the AR
output with the captured value decides (``contract_stage.AR_RULE``, both roundings of the ONE unrounded sum of
the RULE-best passing candidate's evaluation): decisive -> that value first; inconclusive -> the current value
(an all-reduce-only stage is then ``not_observable``). Evidence is per stage, never pooled. Every other key keeps
``RULE``. Auto mode also fits ``@allreduce.round`` alone on a stage whose checks pass when check-refs'
``ar_evidence`` is decisive and differs from its ``allreduce.round`` (``fitted_why``); a version mismatch alone
still fits nothing; a ref_check.json without ``ar_evidence`` (written before W4.3) triggers nothing and is not
stale for that (the old path: no check-refs re-run, which may need a GPU group for checkpoint weights).

The summation order (W8, ``@allreduce.order``; stages.json ``allreduce.order``, absent = ``"exact"``: the float64
sum every Contract before W8 has): a key of an all-reduce stage (template stages whose template declares it, and
all-reduce stages without a template) only when the stage states ``allreduce.order`` or ``--ar-probe`` evidence
names its order; without either, nothing about the order is evaluated, recorded or written. The reference binds
it wherever it binds the rounding (``ref_stage_lib.round_to``: the fp32 sum of the partials in that order). A few
bf16 partials add exactly in fp32, so on a real capture every order gives the same references (``not_observable``,
kept); run-local probe evidence (``--ar-probe FILE[,FILE]``, ``w4.probe_ar_round/1``; :func:`ar_probe_value`:
same image digest, aiter version, world, arch, AR env and framework dispatch mode as the task, confirmed rows at
the stage's all-reduce sizes) decides it then, among the candidates passing the unchanged tol, when its rounding
equals the stage's selected ``allreduce.round`` (else it is not used, recorded). A capture that does observe the
order decides itself (the probe is a record). Record: ``ar_order_evidence``. Auto mode also fits the order alone on
a stage whose checks pass when the probe names another order than its current one.

Hints (U3.4, opt-in; off unless ``--hints DIR``): after a PASS the run's ``table_delta.json`` is copied, one file
per knowledge table, to ``DIR/<framework>/<image digest>/<table with / -> __>.json``; a later fit-params reads
the hints of the same image digest first, else those of other digests with the same framework version, and runs
their fitted values as EXTRA candidates (provenance ``hint:<path>``) judged by the same comparison and selection
rule. Hint values never enter the swept domain: the search (its domain size, grid/greedy mode, order and ``--cap``
budget) is exactly the one without hints; the hint candidates (the hints' values together, then each hint value
alone on the search's best) run after it, outside the cap. A failing hint therefore changes nothing; a passing
one is one more ranked candidate (it is selected only when it ranks first). Hints never skip a fit and never
write knowledge/.

For every stage of ``C/stages.json`` with a ``template`` (layer order; ``--stages`` narrows it) the values of the
template's numerics switches that ``ref_stages.py`` reads through ``ref_stage_lib.TemplateParams`` (``_OP``) are
varied over the template's own ``CANDIDATES`` (``knowledge/op_templates/<op>/params.py``), the backend table's
value and the Contract's current value, and each candidate is judged exactly as check-refs judges the contract:
the same Freeze capture (one :class:`contract_stage.Session`, so a checkpoint-weights task fetches its weights once
under the TP-group lock, as check-refs does), the same checks (every check covering the stage, from
``contract_stage.check_plan``), the same tol (the numerics of the ORIGINAL stages.json, never re-derived per
candidate), every captured step and every rank. A candidate copy of the contract (``C/fit_params/work/<sid>/``,
stages.json with the candidate values, every other file byte-identical) is imported in isolation for each.
Step 0 runs first: a candidate failing a covering check there fails that check on all steps, so it is
disqualified without running the rest (a pure early disqualifier; every surviving candidate runs all steps).

Search: the full grid when the product of the domain sizes is at most ``--cap`` (default 64), else greedy
coordinate descent (version-mismatched keys first -- ``draft_report.json`` ``version_mismatch`` ``fields`` --
then the CANDIDATES order; each pass tries every value of every key with the others at the pass's starting point,
then moves to the best candidate so far -- a best-improvement step, so one wrong switch is always tried at its
right value in the first pass, also when another switch it is coupled with (decode_attention tile x segments)
would take a first-improvement walk to a local optimum; passes until one changes nothing or ``cap`` candidates
were evaluated). Values the template's ``params.derive`` refuses on the
stage are not evaluated (when the current request derives at all).

Selection (``RULE``): a candidate failing any covering check (failures, errors, unsupported by the reference) is
out; bit-exact first; then the smallest max(err / tol) over the covering checks; ties go to the knowledge table's
value, then the current one, then the fewest fields differing from the table. The selected candidate's ``LAYER``
must pass too (else the next one). Statuses per stage: ``confirmed`` (the current values), ``changed``,
``uncovered`` (no candidate within tol: "template switches do not cover the numerics of <fw> <version>"; the stage
is left alone, the tol is never widened and no case is dropped), ``unbound`` (the reference reads none of the
template's switches), ``not_observable`` (every value of every read switch passes with the same references on
every step of this capture, and the current values pass), ``reference_not_runnable`` (the current reference errors), ``no_check`` (no check covers the stage).

Writes: the fitted values into ``C/stages.json`` (``template.op_params`` / ``allreduce.round``, a ``template.fit``
record and a ``note``; nothing when nothing changed), ``C/fit_params.json`` (every candidate, its errors and the
selection) and ``C/table_delta.json`` (the fields whose selected value differs from the knowledge table: a record
for a human, the table is never edited). Then a full check-refs (``C/ref_check.json``) must pass (fit_params.json
for the new stages.json is written before it, so it re-checks ``fit fails:`` skips against the current files);
otherwise stages.json and ref_check.json are restored byte for byte and the verdict is FAIL. Prints
``CONTRACT_FIT: PASS|UNCOVERED|FAIL report=C/fit_params.json``. Never writes under ``knowledge/`` (realpath guard;
no bytecode is written)."""

from __future__ import annotations

import contextlib
import copy
import fcntl
import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import time


HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import fw_examples as FX  # noqa: E402
import frameworks as FW  # noqa: E402
KNOWLEDGE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "knowledge")
SCHEMA = "mk_fit_params/1"
DELTA_SCHEMA = "mk_table_delta/1"
WORK_DIR = "fit_params"
LOCK = ".fit_params.lock"
DEFAULT_CAP = 64
TIE_REL = 1e-12
RULE = ("disqualify a candidate failing any covering check (failures, errors, a value the reference does not "
        "model; step 0 first, a failure there fails the check); bit-exact first; then the smallest max(err / tol) "
        "over the covering checks (count outputs: 0); ties (|d score| <= 1e-12 score) -> the knowledge table's "
        "value, then the Contract's current value, then the fewest fields differing from the table, then the "
        "CANDIDATES order; the selected candidate's LAYER must pass, else the next one. Same capture, tol, cases, "
        "steps and ranks as check-refs.")
UNCOVERED_MSG = "template switches do not cover the numerics of {fw}"
MODES = ("auto", "all")
SKIPPED = "skipped_refs_pass"
HINT_SCHEMA = "mk_fit_params_hint/1"


def _cs():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import contract_stage
    return contract_stage


def _st():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import stage_templates
    return stage_templates


# ---------------------------------------------------------------------------
# never write knowledge/
# ---------------------------------------------------------------------------

def _under_knowledge(path):
    kn = os.path.realpath(KNOWLEDGE)
    p = os.path.realpath(path)
    return p == kn or p.startswith(kn + os.sep)


def guard_path(path):
    """``path``, refused (SystemExit) when it resolves under knowledge/."""
    if _under_knowledge(path):
        raise SystemExit(f"fit-params refuses to write {path}: it is under {os.path.realpath(KNOWLEDGE)} "
                         f"(knowledge tables and templates are never edited by a run)")
    return path


def _write_json(path, obj):
    _cs()._write_json(guard_path(path), obj)


def _write_bytes(path, data):
    guard_path(path)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


@contextlib.contextmanager
def _flock(path):
    fd = os.open(guard_path(path), os.O_WRONLY | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ---------------------------------------------------------------------------
# values
# ---------------------------------------------------------------------------

def _canon(v):
    """A hashable identity of a switch value: 240 and 240.0 are the same value."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return (type(v).__name__, v)
    if isinstance(v, (int, float)):
        return ("num", float(v))
    return ("json", json.dumps(v, sort_keys=True, default=str))


def _same(a, b):
    return _canon(a) == _canon(b)


def _vkey(vec):
    return tuple(sorted((k, _canon(v)) for k, v in vec.items()))


def _get(st, key):
    if key == _cs().AR_KEY:
        return (st.get("allreduce") or {}).get("round")
    if key == _cs().AR_ORDER_KEY:                   # W8: absent = "exact" (the float64 sum)
        return (st.get("allreduce") or {}).get("order", "exact")
    return ((st.get("template") or {}).get("op_params") or {}).get(key)


def _ar_only(st):
    """W4.3: a stage without a template whose TP all-reduce rounding stages.json states (``tp`` > 1,
    ``allreduce.round``): fit-params fits its ``@allreduce.round`` alone."""
    t = st.get("template")
    return not (isinstance(t, dict) and t.get("op")) and bool(_cs().ar_stage_ids([st]))


def _set(st, key, value):
    if key == _cs().AR_KEY:
        st.setdefault("allreduce", {})["round"] = value
    elif key == _cs().AR_ORDER_KEY:
        st.setdefault("allreduce", {})["order"] = value
    else:
        st["template"].setdefault("op_params", {})[key] = value


def _framework(meta):
    fw = meta.get("framework") if isinstance(meta.get("framework"), dict) else {"name": meta.get("framework")}
    return {k: fw.get(k) for k in ("name", "version", "commit", "src_commit", "image_digest")}


def _fw_text(fw):
    src = (fw.get("src_commit") or "")[:12]
    return f"{fw.get('name') or '?'} {fw.get('version') or '?'}" + (f" (src_commit {src})" if src else "")


def _table(req, framework):
    """``(table op_params or None, info)`` of the request's backend table (``op_params`` removed, so the table's
    own resolution), with its source commit and the op's rules."""
    ST = _st()
    backend = req.get("backend") or ""
    info = {"backend": backend or None, "commit": None, "rules": {}, "reasons": []}
    if not backend:
        info["reasons"].append("no backend table")
        return None, info
    got, _, reasons = ST._resolve(dict(req, op_params={}), framework)
    info["reasons"] = list(reasons)
    try:
        import backend_table as BT
        fw, _, name = backend.rpartition("/")
        t = BT.load(name, fw or framework or FW.DEFAULT)
        info["commit"] = (t.get("source") or {}).get("commit")
        info["rules"] = ((t.get("ops") or {}).get(req.get("op")) or {}).get("op_params") or {}
    except Exception as e:  # noqa: BLE001  (a record)
        info["reasons"].append(f"{type(e).__name__}: {e}")
    return (None if reasons else got), info


# the TP all-reduce table of each framework (examples/<fw>/backend_names_<fw>.py AR_TABLE; tools/fw_examples.py)
AR_TABLES = {fw: FX.get(fw, "backend_names", "AR_TABLE") for fw in FW.REGISTRY}


def _ar_table(report, framework):
    """``(value or None, info)``: the TP all-reduce rounding the draft took from the all-reduce backend table
    (``draft_report.json`` ``backends.ar_round`` / ``ar_round_source``) -- ``@allreduce.round`` is never a key of
    the stage's own (linear / moe) table -- with that table and its source commit."""
    b = (report or {}).get("backends") or {}
    src = str(b.get("ar_round_source") or "")
    info = {"table": None, "commit": None, "source": src or None, "reasons": []}
    if not src.startswith("backend_table"):
        info["reasons"].append(f"the draft's ar_round is not from a backend table ({src or 'no draft_report'})")
        return None, info
    named = src.split(None, 1)[1].strip() if " " in src else ""
    info["table"] = named if "/" in named else AR_TABLES.get(framework or FW.DEFAULT)
    if not info["table"] or not b.get("ar_round"):
        info["reasons"].append("no all-reduce table / ar_round recorded")
        return None, info
    try:
        import backend_table as BT
        fw, _, name = info["table"].rpartition("/")
        info["commit"] = (BT.load(name, fw or FW.DEFAULT).get("source") or {}).get("commit")
    except Exception as e:  # noqa: BLE001  (a record)
        info["reasons"].append(f"{type(e).__name__}: {e}")
    return b["ar_round"], info


# ---------------------------------------------------------------------------
# W8: run-local all-reduce probe evidence for @allreduce.order (opt-in: --ar-probe)
# ---------------------------------------------------------------------------

AR_PROBE_SCHEMA = "w4.probe_ar_round/1"
# env vars that choose the all-reduce path or its numerics (notes/u_w4_ar.md A4): a probe is evidence for the
# task only when these agree (a var set on one side is compared with its default on the other; a var without a
# known default set on one side only is a mismatch)
# (framework / kernel-library env names: examples/<fw>/backend_names_<fw>.py AR_ENV_PREFIXES / AR_ENV_DEFAULTS)
AR_ENV_PREFIXES = tuple(dict.fromkeys(x for fw in FW.REGISTRY
                                      for x in FX.get(fw, "backend_names", "AR_ENV_PREFIXES", ())))
AR_ENV_DEFAULTS = {k: v for fw in FW.REGISTRY for k, v in FX.get(fw, "backend_names", "AR_ENV_DEFAULTS", {}).items()}
AITER_ENV_PREFIXES = tuple(x for x in AR_ENV_PREFIXES if x.startswith("AITER_"))
_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}


# W8 (open user decision, impl_w8 open point 2): a stage without a template is built by a fused / desc kernel,
# and no gate checks that such a kernel passes ``allreduce_sum(..., order=...)``. fit-params therefore never
# WRITES an order there other than the one the kernel builds without ``order=`` (``rank_asc``) or the pre-W8
# float64 reference (``exact``); any other order the evidence names is recorded (``ar_order_evidence.refused``),
# never written, and is no candidate there (a stated value stays the baseline, as written by the architect).
NO_TEMPLATE_ORDERS = ("exact", "rank_asc")              # == contract_stage.AR_DEFAULT_ORDERS


def load_ar_probe(paths):
    """``[{path, sha256, doc | error}]`` of the probe JSONs ``paths`` (a list or a comma-separated string)."""
    if isinstance(paths, str):
        paths = [x.strip() for x in paths.split(",") if x.strip()]
    out = []
    for path in paths or []:
        rec = {"path": os.path.abspath(path), "sha256": None}
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            rec["sha256"] = hashlib.sha256(data).hexdigest()
            doc = json.loads(data)
            if not isinstance(doc, dict) or doc.get("schema") != AR_PROBE_SCHEMA:
                rec["error"] = f"not a {AR_PROBE_SCHEMA} document"
            else:
                rec["doc"] = doc
        except (OSError, ValueError) as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        out.append(rec)
    return out


def _ar_env(env):
    return {k: str(v).strip() for k, v in (env or {}).items() if str(k).startswith(AR_ENV_PREFIXES)}


def _env_mismatch(probe_env, task_env):
    """The AR-relevant env vars on which probe and task differ (``[]``: they agree)."""
    a, b = _ar_env(probe_env), _ar_env(task_env)
    bad = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, AR_ENV_DEFAULTS.get(k)), b.get(k, AR_ENV_DEFAULTS.get(k))
        if va is None or vb is None or va != vb:
            bad.append({"var": k, "probe": a.get(k), "task": b.get(k)})
    return bad


def _out_cols(st):
    """``(elements per row, output dtype)`` of the stage's (first) output, e.g. ``"[w,4096]"`` -> ``(4096,
    "bf16")``; ``(None, dtype)`` when the shape is not ``[w, ints...]``."""
    o = next((x for x in st.get("outputs") or [] if isinstance(x, dict)), {})
    dims = [d.strip() for d in str(o.get("shape") or "").strip("[] ").split(",") if d.strip()]
    if len(dims) < 2 or not all(d.isdigit() for d in dims[1:]):
        return None, o.get("dtype")
    return math.prod(int(d) for d in dims[1:]), o.get("dtype")


def _probe_sizes(doc):
    """``[(bytes, rows, order, rounding, verdict)]`` of a probe, by bytes."""
    out = []
    for rows, r in ((doc.get("per_rows") or {}).items()):
        d = (r or {}).get("decision") or {}
        try:
            out.append((int(r["bytes"]), int(rows), d.get("order"), d.get("rounding"), d.get("verdict")))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(out)


def _probe_at(sizes, nbytes):
    """``(order, rounding, from)`` the probe gives an all-reduce of ``nbytes``: the sample of that size, else the two
    neighbouring samples when they agree; ``(None, None, why)`` when not confirmed / between differing samples /
    outside the sampled range."""
    for b, rows, order, rnd, verdict in sizes:
        if b == nbytes:
            if verdict != "confirmed":
                return None, None, f"rows {rows} ({b} B): verdict {verdict!r}"
            return order, rnd, f"rows {rows} ({b} B)"
    lo = [x for x in sizes if x[0] < nbytes]
    hi = [x for x in sizes if x[0] > nbytes]
    if not lo or not hi:
        return None, None, f"{nbytes} B is outside the probe's sampled sizes"
    a, b = lo[-1], hi[0]
    if a[4] != "confirmed" or b[4] != "confirmed":
        return None, None, f"{nbytes} B: a neighbouring sample is not confirmed"
    if (a[2], a[3]) != (b[2], b[3]):
        return None, None, (f"inconclusive_between_samples: {nbytes} B lies between rows {a[1]} ({a[2]}/{a[3]}) "
                            f"and rows {b[1]} ({b[2]}/{b[3]})")
    return a[2], a[3], f"between rows {a[1]} and {b[1]} (both {a[2]}/{a[3]})"


def ar_probe_value(probes, st, meta, framework, widths):
    """W8: what run-local probe evidence says about stage ``st``'s all-reduce order: ``{value, rounding, used,
    why, probes[], sizes[], applicable_probes}``. ``value`` None = no applicable evidence (``why`` says why).

    A probe file is applicable only when ALL hold (an identity check against the task, never a version branch):
    its image digest equals the task's ``meta.framework.image_digest``; it states the aiter version and that equals
    the task's ``meta.framework.packages.aiter.version`` when the task records one; its world equals the stage's
    ``tp``; its GPU arch equals the task's ``gfx``; it measured the framework's own dispatch (``mode`` = the
    framework's name; ``mode: aiter`` files only corroborate and must agree); the AR-relevant env agrees with the
    task's recorded ``regime.env`` / ``env`` (:func:`_env_mismatch`); and it has no errors. The value per Contract
    width ``w`` comes from the all-reduce's size, ``w * cols * dtype bytes`` (:func:`_probe_at`); one order for
    every width -> that string, else a ``bytes<=`` bucket. The stage's output must be bf16 (what the probe
    measures)."""
    L_ = _cs()._lib()
    meta = meta or {}
    fw = meta.get("framework") if isinstance(meta.get("framework"), dict) else {}
    digest = framework.get("image_digest") or fw.get("image_digest")
    aiter_v = (((fw.get("packages") or {}).get("aiter") or {}).get("version"))
    gfx = str(meta.get("gfx") or "").split(":")[0] or None
    task_env = dict((meta.get("regime") or {}).get("env") or {}, **(meta.get("env") or {}))
    tp = st.get("tp")
    rec = {"value": None, "rounding": None, "used": False, "why": None, "probes": [], "sizes": [],
           "applicable_probes": [],
           # aiter picks the path / 2stage partition from the numel it all-reduces; under CUDA-graph replay that
           # is the padded (captured) batch. The task records no capture sizes, so this is an assumption
           "size_basis": {"bytes": "Contract width x output cols x 2", "widths_are_allreduced_sizes": "assumed",
                          "cuda_graph": (meta.get("regime") or {}).get("cuda_graph"),
                          "note": "valid when every Contract width is a size the framework all-reduces unpadded "
                                  "(a CUDA-graph capture size); a width replayed padded to a larger graph size "
                                  "all-reduces that size"}}
    dispatch, corro = [], []
    for p in probes or []:
        info = {"path": p.get("path"), "sha256": p.get("sha256"), "problems": []}
        rec["probes"].append(info)
        if p.get("error"):
            info["problems"].append(p["error"])
            continue
        doc = p["doc"]
        env, image = doc.get("env") or {}, doc.get("image") or {}
        info["mode"] = doc.get("mode")
        info["image_digest"] = env.get("IMAGE_DIGEST")
        info["aiter"] = image.get("pkg:amd-aiter") or image.get("pkg:aiter")
        if not digest or info["image_digest"] != digest:
            info["problems"].append(f"image digest {info['image_digest']!r} != the task's {digest!r}")
        if not info["aiter"]:
            info["problems"].append("the probe states no aiter version")
        elif aiter_v and info["aiter"] != aiter_v:
            info["problems"].append(f"aiter {info['aiter']!r} != the task's {aiter_v!r}")
        if doc.get("world") != tp:
            info["problems"].append(f"world {doc.get('world')!r} != the stage's tp {tp!r}")
        archs = {str(d.get("gcnArchName") or "").split(":")[0] for d in doc.get("devices") or [] if isinstance(d, dict)}
        archs |= {a.strip() for a in str(env.get("GPU_ARCHS") or "").split(";") if a.strip()}
        archs.discard("")
        if gfx and archs and archs != {gfx}:
            info["problems"].append(f"arch {sorted(archs)} != the task's {gfx}")
        if doc.get("errors"):
            info["problems"].append(f"the probe recorded errors: {doc['errors'][:2]}")
        if doc.get("mode") == framework.get("name"):
            bad = _env_mismatch(env, task_env)
            if bad:
                info["problems"].append(f"AR env differs from the task's: {bad}")
            (dispatch if not info["problems"] else []).append(p)
        elif doc.get("mode") == "aiter":
            info["role"] = "corroboration"
            # a direct aiter probe never goes through the framework, so only aiter's own AR env is comparable;
            # one measured on another aiter path (e.g. AITER_CUSTOM_AR_DISABLE_LAMPORT=1) is not comparable and
            # never votes (neither corroborates nor vetoes)
            bad = [b for b in _env_mismatch(env, task_env) if b["var"].startswith(AITER_ENV_PREFIXES)]
            if bad:
                info["problems"].append(f"not comparable: aiter AR env differs from the task's: {bad}")
            (corro if not info["problems"] else []).append(p)
        else:
            info["problems"].append(f"mode {doc.get('mode')!r} is not the framework's dispatch "
                                    f"({framework.get('name')!r}) nor aiter")
    if not dispatch:
        rec["why"] = "no applicable probe of the framework's own dispatch (see probes[].problems)"
        return rec
    cols, dtype = _out_cols(st)
    if cols is None or dtype != "bf16":
        rec["why"] = f"the stage's output is not a [w, ...] bf16 tensor (cols {cols}, dtype {dtype!r})"
        return rec
    rec["applicable_probes"] = [p["path"] for p in dispatch]
    per_w = []
    for w in sorted({int(x) for x in widths or [1]}):
        nbytes = w * cols * _DTYPE_BYTES["bf16"]
        got = []
        for p in dispatch + corro:
            got.append((p["path"],) + _probe_at(_probe_sizes(p["doc"]), nbytes))
        row = {"width": w, "bytes": nbytes, "per_probe": [{"path": g[0], "order": g[1], "rounding": g[2],
                                                           "from": g[3]} for g in got]}
        rec["sizes"].append(row)
        vals = {(g[1], g[2]) for g in got}
        if any(g[1] is None for g in got[:len(dispatch)]):
            rec["why"] = f"width {w} ({nbytes} B): " + "; ".join(g[3] for g in got if g[1] is None)
            return rec
        vals = {v for v in vals if v[0] is not None}
        if len(vals) != 1:
            rec["why"] = f"width {w} ({nbytes} B): the probes disagree: {sorted(map(str, vals))}"
            return rec
        per_w.append((nbytes,) + vals.pop())
    rnds = {r for _b, _o, r in per_w}
    if len(rnds) != 1:
        rec["why"] = f"the probe's rounding differs across the Contract widths: {sorted(map(str, rnds))}"
        return rec
    orders = [o for _b, o, _r in per_w]
    if any(o not in L_.AR_ORDERS for o in orders):
        rec["why"] = f"the probe names an order the reference does not model: {orders}"
        return rec
    if len(set(orders)) == 1:
        value = orders[0]
    else:
        value = {}
        for i, (b, o, _r) in enumerate(per_w):
            if i + 1 < len(per_w) and per_w[i + 1][1] == o:
                continue
            value[f"bytes<={b}"] = o
        last = value.popitem()[1]
        value["else"] = last
        value = L_.canon_order(value)
    rec["value"], rec["rounding"] = value, rnds.pop()
    rec["why"] = "applicable (decides only where the capture cannot observe the order)"
    return rec


def _ar_probe_triggers(F, by_id, targets):
    """W8 auto trigger: ``{sid: probe order}`` for the target all-reduce stages whose applicable probe evidence
    names an order other than their current ``allreduce.order`` (absent = ``exact``)."""
    CS = _cs()
    out = {}
    for sid in targets:
        st = by_id.get(sid)
        if st is None or "round" not in (st.get("allreduce") or {}):
            continue
        if not _ar_only(st) and CS.AR_ORDER_KEY not in CS.template_candidates(st["template"].get("op")):
            continue
        ev = F.ar_order_probe(sid, st)
        if ev and ev.get("value") is not None and not _same(ev["value"], _get(st, CS.AR_ORDER_KEY)):
            out[sid] = ev["value"]
    return out


# ---------------------------------------------------------------------------
# hints (U3.4, opt-in): earlier runs' table deltas as extra candidates
# ---------------------------------------------------------------------------

def _safe(s):
    """A path component: every character outside [A-Za-z0-9._-] becomes ``_`` (``sha256:ab`` -> ``sha256_ab``)."""
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(s)) or "_"


def hint_path(hdir, framework, table):
    """``<hdir>/<framework>/<image digest>/<table with / replaced by __>.json`` (a missing digest:
    ``unknown_digest``, which no exact lookup ever matches)."""
    return os.path.join(hdir, _safe(framework.get("name") or "unknown"),
                        _safe(framework.get("image_digest") or "unknown_digest"),
                        _safe(str(table).replace("/", "__")) + ".json")


def load_hints(hdir, framework):
    """The hints a fit on ``framework`` reads, per knowledge table: the files of the same image digest
    (tier ``exact``) when there are any for that table, else those of other digests whose recorded framework
    version equals this one (tier ``same_version``) -- the exact -> any-version ladder of
    kernel_workflow/scripts/experience_store.py, narrowed to the same version. ``{dir, tables{table: [{path,
    tier, deltas}]}, read[], errors[]}``."""
    hdir = os.path.abspath(hdir)
    out = {"dir": hdir, "tables": {}, "read": [], "errors": []}
    fwdir = os.path.join(hdir, _safe(framework.get("name") or "unknown"))
    digest, version = framework.get("image_digest"), framework.get("version")
    exact_dir = os.path.join(fwdir, _safe(digest)) if digest else None
    tiers = {"exact": {}, "same_version": {}}
    for d in (sorted(os.listdir(fwdir)) if os.path.isdir(fwdir) else ()):
        dd = os.path.join(fwdir, d)
        if not os.path.isdir(dd):
            continue
        for f in sorted(os.listdir(dd)):
            if not f.endswith(".json"):
                continue
            path = os.path.join(dd, f)
            try:
                with open(path) as fh:
                    doc = json.load(fh)
            except (OSError, ValueError) as e:
                out["errors"].append(f"{path}: {type(e).__name__}: {e}")
                continue
            if not isinstance(doc, dict) or doc.get("schema") != HINT_SCHEMA or not doc.get("table"):
                out["errors"].append(f"{path}: not a {HINT_SCHEMA} file")
                continue
            if exact_dir and dd == exact_dir:
                tier = "exact"
            elif version and ((doc.get("framework") or {}).get("version") == version):
                tier = "same_version"
            else:
                continue
            deltas = [x for x in doc.get("deltas") or [] if isinstance(x, dict) and x.get("field")]
            tiers[tier].setdefault(doc["table"], []).append({"path": path, "tier": tier, "deltas": deltas})
    for table in sorted(set(tiers["exact"]) | set(tiers["same_version"])):
        got = tiers["exact"].get(table) or tiers["same_version"].get(table)
        out["tables"][table] = got
        out["read"] += [{"table": table, "path": h["path"], "tier": h["tier"]} for h in got]
    return out


def write_hints(hdir, framework, delta):
    """After a PASS: ``delta`` (the run's table_delta.json object) copied per knowledge table to
    :func:`hint_path` (the deltas of that table only). Returns the paths written."""
    by = {}
    for x in delta.get("deltas") or []:
        if x.get("table"):
            by.setdefault(x["table"], []).append(x)
    written = []
    for table, deltas in sorted(by.items()):
        path = guard_path(hint_path(os.path.abspath(hdir), framework, table))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _write_json(path, {"schema": HINT_SCHEMA, "table": table, "framework": framework,
                           "source": os.path.join(delta.get("contract") or "", cs_delta_file()),
                           "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "note": "fit-params hint (opt-in): extra candidates for a later fit, never a selection; "
                                   "knowledge/backends/** is never edited by a run",
                           "deltas": deltas})
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def _digest(t, h):
    torch = _cs()._torch()
    t = t.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    h.update(str((tuple(t.shape), str(t.dtype))).encode())
    try:
        h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    except Exception:  # noqa: BLE001  (no numpy: a coarser print)
        d = t.double()
        h.update(repr((float(d.sum()), float(d.abs().sum()), float(d.pow(2).sum()))).encode())


class _Observer:
    """Per check: the worst err / tol, the float cases' bit mismatches and a print of every ref compared (and, with
    ``ar``, the all-reduce rounding evidence of the bound all-reduce outputs: contract_stage.ArEvidence)."""

    def __init__(self, ar=None, check=None):
        self.score, self.bits, self.h0, self.h = 0.0, 0, hashlib.sha256(), hashlib.sha256()
        self.ar, self.check = ar, check

    def __call__(self, i, rank, name, captured, ref, num, ok, err):
        CS = _cs()
        torch = CS._torch()
        if self.ar is not None:
            self.ar.add(self.check, i, rank, name, captured, ref)
        if not CS.is_count_numerics(num):
            tol = float(num.get("tol") or 0.0)
            ratio = (err / tol) if tol > 0 else (0.0 if err == 0 else math.inf)
            self.score = max(self.score, ratio if math.isfinite(ratio) else math.inf)
            try:
                a = captured.contiguous().view(torch.uint8)
                b = ref.to(captured.dtype).contiguous().view(torch.uint8)
                self.bits += int((a != b).sum())
            except Exception:  # noqa: BLE001
                self.bits += 1
        elif err:
            self.score = math.inf
        tag = repr((i, rank, name)).encode()
        for h in ((self.h0, self.h) if i == 0 else (self.h,)):
            h.update(tag)
            if CS._torch().is_tensor(ref):
                _digest(ref, h)


def _merge(a, b):
    """run_check over steps [0] then steps[1:] as one run_check over all of them."""
    out = {"cases": a["cases"] + b["cases"], "failures": (a["failures"] + b["failures"])[:20],
           "errors": (a["errors"] + b["errors"])[:20]}
    if b["cases"] and b["max_err"] >= a["max_err"]:
        out["max_err"], out["worst"] = b["max_err"], b["worst"]
    else:
        out["max_err"], out["worst"] = a["max_err"], a["worst"]
    out["ok"] = out["cases"] > 0 and not out["failures"] and not out["errors"]
    return out


def _unsupported(res):
    return any(": Unsupported:" in e for e in res.get("errors") or [])


class Fitter:
    def __init__(self, task, contract, cap=DEFAULT_CAP, log=None, hints=None, ar_probe=None):
        CS = _cs()
        self.CS, self.L = CS, CS._lib()
        self.task, self.contract = os.path.abspath(task), os.path.abspath(contract)
        self.cap = max(1, int(cap))
        try:     # QW-I8 M3: an r2lin task's weights through r1 + r2lin (others: unchanged)
            import shared_topk_guard
        except ImportError:     # PORT (MKE2E TOOL_BUG): not carried; Module A freezes none of those generations
            shared_topk_guard = None
        # DS-I12 mhc1 / DS-I10 c0 / GLM-I15 stk1 layer task: no stage / contract replay (as draft / stage_probe refuse)
        why = shared_topk_guard.generation_stage_refusal(self.task, stage_dirs=False) if shared_topk_guard else None
        if why:
            raise SystemExit(why)
        if shared_topk_guard is not None:
            shared_topk_guard.route_sgl_lin_downstream(CS, self.task)
        self.S = CS.Session(self.task)
        self.steps = CS._steps(self.S, 0)
        self.log = log or (lambda m: print(f"[fit-params] {m}", file=sys.stderr, flush=True))
        with open(os.path.join(self.contract, "stages.json"), "rb") as fh:
            self.stages_bytes = fh.read()
        self.orig = json.loads(self.stages_bytes)
        self.loaded_sha = {}                     # F-3: the sha of the ref_stages.py / stages.json bytes loaded
        with CS.isolated_contract(self.contract, loaded=self.loaded_sha) as (stages, mod):
            self.plan, self.plan_problems = CS.check_plan(stages, mod)
        self.widths = (self.orig.get("widths") if isinstance(self.orig, dict) else None) or [1]
        self.framework = _framework(self.S.meta)
        self.fw_name = self.framework.get("name") or FW.DEFAULT
        self.work = os.path.join(self.contract, WORK_DIR, "work")
        self.files = [f for f in sorted(os.listdir(self.contract))
                      if os.path.isfile(os.path.join(self.contract, f)) and f != "stages.json"
                      and not f.startswith(".")]
        report = CS._json(os.path.join(self.contract, "draft_report.json"), {}) or {}
        self.version_mismatch = [x for x in report.get("version_mismatch") or [] if isinstance(x, dict)]
        self.ar_value, self.ar_info = _ar_table(report, self.fw_name)
        self.hints = None
        if hints:
            try:
                self.hints = load_hints(hints, self.framework)
            except OSError as e:                  # an unreadable hint dir: a record, the fit runs without hints
                self.hints = {"dir": os.path.abspath(hints), "tables": {}, "read": [],
                              "errors": [f"reading hints: {type(e).__name__}: {e}"]}
        # W8: run-local all-reduce probe evidence for @allreduce.order (opt-in; None = off, today's behaviour)
        self.ar_probe = load_ar_probe(ar_probe) if ar_probe else None
        self._ar_probe_cache = {}

    def ar_order_probe(self, sid, st):
        """W8: the probe evidence record of stage ``st`` (:func:`ar_probe_value`), or None without ``--ar-probe``."""
        if self.ar_probe is None:
            return None
        if sid not in self._ar_probe_cache:
            ev = ar_probe_value(self.ar_probe, st, self.S.meta, self.framework, self.widths)
            vals = _cs().ar_order_values(ev["value"]) if ev.get("value") is not None else None
            if _ar_only(st) and vals is not None and not vals <= set(NO_TEMPLATE_ORDERS):
                ev["refused"] = {"value": ev["value"], "why": (
                    "a stage without a template: its fused / desc kernel must pass allreduce_sum(..., order=...) "
                    "and no gate checks that (open user decision), so fit-params writes only "
                    f"{list(NO_TEMPLATE_ORDERS)} there; recorded, not written")}
                ev["value"], ev["used"], ev["why"] = None, False, ev["refused"]["why"]
            self._ar_probe_cache[sid] = ev
        return self._ar_probe_cache[sid]

    def _hint_values(self, op, backend, bound):
        """``{key: [(value, "hint:<path>")]}``: the fitted values the hints record for the stage's switches (same
        table and op; ``@allreduce.round`` from the all-reduce table's hints whatever the op)."""
        out = {}
        if not self.hints:
            return out
        for k in bound:
            ar = k in self.CS.AR_FIELDS
            table = self.ar_info.get("table") if ar else backend
            for h in self.hints["tables"].get(table) or [] if table else []:
                for x in h["deltas"]:
                    if x.get("field") == k and (ar or x.get("op") == op) and "fitted_value" in x:
                        out.setdefault(k, []).append((x["fitted_value"], f"hint:{h['path']}"))
        return out

    # -- candidate copies ---------------------------------------------------

    def _copy(self, sid, doc):
        d = guard_path(os.path.join(self.work, sid))
        if not os.path.isdir(d):
            os.makedirs(d)
            for f in self.files:
                shutil.copy2(os.path.join(self.contract, f), os.path.join(d, f))
        _write_json(os.path.join(d, "stages.json"), doc)
        return d

    def evaluate(self, sid, doc, checks, layer=False, every_check=False):
        """One candidate (``doc``: the whole candidate stages.json) on the stage's covering checks. A candidate
        that fails one is out, so the rest are skipped -- except with ``every_check`` (the current values: every
        check runs, so the template switches read anywhere in them are recorded)."""
        t0 = time.monotonic()
        d = self._copy(sid, doc)
        self.L.reset_template_reads()
        out = {"checks": {}, "ok": True, "bit_exact": True, "score": 0.0, "screened_out_at": None,
               "unsupported_by_reference": False, "errors": False}
        prints0, prints = hashlib.sha256(), hashlib.sha256()
        ar = self.CS.ArEvidence()
        try:
            with self.CS.isolated_contract(d) as (cstages, mod):
                mchecks = getattr(mod, "CHECKS", None) or {}
                for name, ids, _run, numerics_of in checks:
                    fn = (mchecks.get(name) or {}).get("run")
                    if not callable(fn):
                        res = {"ok": False, "cases": 0, "max_err": 0.0, "worst": None, "failures": [],
                               "errors": [f"the candidate's ref_stages.py has no check {name}"]}
                        ob = _Observer()
                    else:
                        ob = _Observer(ar=ar, check=name)
                        # MKDRAFT3-G2: the steps of the phases the check's stages apply to (check-refs' rule);
                        # no phase declaration: fn / self.steps unchanged
                        fn, steps, why = self.CS.phase_check(self.S, cstages, getattr(mod, "STAGE_IO", None), ids, fn,
                                                             self.steps)
                        if why:
                            res = {"ok": False, "cases": 0, "max_err": 0.0, "worst": None, "failures": [],
                                   "errors": [f"check {name}: {why}"]}
                        else:
                            with self.L.ar_context(cstages, ids):    # the candidate's stages.json, as check-refs does
                                res = self.CS.run_check(self.S, fn, numerics_of, steps[:1], observe=ob)
                                if res["ok"] and len(steps) > 1:
                                    res = _merge(res, self.CS.run_check(self.S, fn, numerics_of, steps[1:],
                                                                        observe=ob))
                                elif not res["ok"]:
                                    out["screened_out_at"] = 0
                    out["checks"][name] = {"ok": res["ok"], "cases": res["cases"], "max_err": res["max_err"],
                                           "worst": res["worst"], "score": ob.score, "bit_mismatch": ob.bits,
                                           "failures": res["failures"][:3], "errors": res["errors"][:3]}
                    prints0.update(name.encode() + ob.h0.digest())
                    prints.update(name.encode() + ob.h.digest())
                    out["ok"] = out["ok"] and res["ok"]
                    out["bit_exact"] = out["bit_exact"] and res["ok"] and ob.bits == 0
                    out["score"] = max(out["score"], ob.score)
                    out["errors"] = out["errors"] or bool(res["errors"])
                    out["unsupported_by_reference"] = out["unsupported_by_reference"] or _unsupported(res)
                    if not res["ok"] and not every_check:
                        break                                  # disqualified: the other checks cannot save it
                if layer and out["ok"]:
                    with self.L.ar_context(cstages):
                        out["layer"] = self.run_layer(mod)
                    out["ok"] = out["layer"]["ok"]
        except Exception as e:  # noqa: BLE001  (the reference is the agent's code)
            out.update(ok=False, bit_exact=False, errors=True, exception=f"{type(e).__name__}: {e}")
        out["reads"] = sorted(self.L.template_reads())
        if ar.per:
            out["ar_evidence"] = ar.record()
        out["print0"], out["print"] = prints0.hexdigest()[:16], prints.hexdigest()[:16]
        out["elapsed_s"] = round(time.monotonic() - t0, 3)
        if not out["ok"]:
            out["bit_exact"] = False
        return out

    def run_layer(self, mod):
        derived = ((self.orig.get("numerics") or {}) if isinstance(self.orig, dict) else {}).get("layer_derived")
        if not callable(getattr(mod, "LAYER", None)) or not isinstance(derived, (int, float)) or not derived > 0:
            return {"ok": True, "skipped": "no LAYER / numerics.layer_derived (check-refs reports that)"}
        r = self.CS.run_layer(self.S, mod.LAYER, float(derived), self.steps)
        return {"ok": r["ok"], "max_err": r["max_err"], "cases": r["cases"], "failures": r["failures"][:3],
                "errors": r["errors"][:3]}

    # -- one stage ------------------------------------------------------------

    def _derives(self, st, key=None, value=None, vec=None):
        s2 = copy.deepcopy(st)
        for k, v in (vec or {}).items():
            _set(s2, k, v)
        if key is not None:
            _set(s2, key, value)
        return self.CS._template_derives(s2, s2["template"], self.widths)

    def _vm_keys(self, sid, backend):
        keys = []
        for x in self.version_mismatch:
            if sid in (x.get("stages") or []) or (backend and x.get("table") == backend):
                keys += [k for k in x.get("fields") or [] if k not in keys]
        return keys

    def fit_stage(self, doc, sid, only_keys=None):
        """One stage: a template stage (its template's CANDIDATES), or an all-reduce stage without a template
        (W4.3, :func:`_ar_only`: the one key ``@allreduce.round`` over ``AR_ROUNDS``, its table value the
        all-reduce table's, no ``params.derive``). ``only_keys``: fit just these keys (auto mode's all-reduce
        evidence trigger: ``[@allreduce.round]``), the others stay as they are."""
        st = next(s for s in self.CS.stage_list(doc) if s.get("id") == sid)
        ar_only = _ar_only(st)
        AR, ORD = self.CS.AR_KEY, self.CS.AR_ORDER_KEY
        if ar_only:
            req, op = {}, None
            # W8: the order key applies only when the stage states allreduce.order or probe evidence names it
            cands = {AR: tuple(self.CS.AR_ROUNDS), ORD: NO_TEMPLATE_ORDERS}      # see NO_TEMPLATE_ORDERS
            table, tinfo = None, {"backend": None, "commit": None, "rules": {}, "reasons": []}
        else:
            req = st["template"]
            op = req.get("op")
            cands = self.CS.template_candidates(op)
            table, tinfo = _table(req, self.fw_name)
        keys = self.CS.stage_switch_keys(st, cands)
        probe = self.ar_order_probe(sid, st) if (ORD in cands and AR in keys) else None
        if probe is not None and probe.get("value") is not None and ORD not in keys:
            keys.append(ORD)                       # W8: the probe names the order of a stage without one
        if only_keys is not None:
            keys = [k for k in keys if k in only_keys]
        vm = (any(sid in (x.get("stages") or []) or (self.ar_info.get("table") and x.get("table") == self.ar_info["table"])
                  for x in self.version_mismatch) if ar_only
              else any(x.get("table") == req.get("backend") for x in self.version_mismatch))
        rec = {"op": op, "backend": req.get("backend") or tinfo.get("backend"), "table_commit": tinfo["commit"],
               "version_mismatch": vm,
               "candidate_keys": keys, "checks": [], "bounds": {}, "bound_keys": [], "unbound_keys": [],
               "not_observable": [], "domain": {}, "rejected_by_template": [], "mode": None, "evaluated": 0,
               "cap_hit": False, "table": None, "baseline": {}, "candidates": [], "selected": None,
               "changed": {}, "status": None}
        if ar_only:
            rec["kind"] = "allreduce"             # no template: the stage's all-reduce rounding only (W4.3)
        if probe is not None:
            rec["ar_order_evidence"] = probe
        if only_keys is not None:
            rec["only_keys"] = list(only_keys)
        if tinfo["reasons"]:
            rec["table_reasons"] = tinfo["reasons"]
        checks = [c for c in self.plan if sid in c[1]]
        rec["checks"] = [c[0] for c in checks]
        if not checks:
            rec["status"] = "no_check"
            return rec, None
        for name, _ids, _run, numerics_of in checks:
            rec["bounds"][name] = _bound_text(numerics_of)
        if not keys:
            rec.update(status="unbound", why=f"template {op} declares no CANDIDATES switch this stage has")
            return rec, None
        baseline = {k: _get(st, k) for k in keys}
        rec["baseline"] = baseline
        base_eval = self.evaluate(sid, doc, checks, every_check=True)
        reads = {k for (s, k) in base_eval["reads"] if s == sid}
        if AR in reads:                 # W8: round_to binds the order wherever it binds the rounding (ar_stage_of)
            reads.add(ORD)
        bound = [k for k in keys if k in reads]
        rec["bound_keys"], rec["unbound_keys"] = bound, [k for k in keys if k not in reads]
        rec["baseline_result"] = _brief(base_eval)
        if base_eval["errors"] and not base_eval["unsupported_by_reference"]:
            rec.update(status="reference_not_runnable",
                       why="the current reference errors on the capture (fix it first; check-refs shows where)")
            return rec, None
        if not bound:
            rec.update(status="unbound", why="ref_stages.py reads none of the stage's template switches through "
                                             "ref_stage_lib.TemplateParams (_OP): no candidate could differ")
            return rec, None
        # the tables' values of the read switches (the stage's backend table; @allreduce.round from the
        # all-reduce table the draft used) and where each came from. The vector run as "the table's" fills a
        # switch no table gives with the current value; only real table values are recorded as the table's.
        tvals, tsrc = {}, {}
        for k in bound:
            if k == self.CS.AR_KEY:
                if self.ar_value is not None:
                    tvals[k] = self.ar_value
                    tsrc[k] = {"table": self.ar_info["table"], "table_commit": self.ar_info["commit"]}
            elif table is not None and k in table:
                tvals[k] = table[k]
                tsrc[k] = {"table": rec["backend"], "table_commit": rec["table_commit"]}
        if self.CS.AR_KEY in keys or ORD in keys:
            rec["ar_table"] = dict(self.ar_info, value=self.ar_value)
        table_vec = None
        if tvals:
            table_vec = {k: tvals.get(k, baseline[k]) for k in bound}
            rec["table_missing"] = [k for k in bound if k not in tvals]
        rec["table"] = tvals or None
        rec["table_sources"] = tsrc
        # domains: the template's values, the table's and the current one (derive filters when it can judge;
        # an all-reduce stage without a template has no derive)
        base_ok, base_why = (None, []) if ar_only else self._derives(st)
        rec["derive_baseline"] = {"ok": base_ok, "reasons": list(base_why)[:3]}
        domain = {}
        hvals = self._hint_values(op, rec["backend"], bound)
        if self.hints is not None:
            rec["hints"] = [{"key": k, "value": v, "from": why} for k in bound for v, why in hvals.get(k, [])]
        # hint values never enter the swept domain (so never its size, mode or order): they are extra seeds run
        # after the search, outside the cap; a value only a hint gives is listed as ``hint_values``
        hint_only = {}
        for k in bound:
            vals, src = [], {}
            for v, why in ([(v, "template") for v in cands.get(k, ())]
                           + ([(tvals[k], "table")] if k in tvals else [])
                           + [(baseline[k], "baseline")]
                           + ([(probe["value"], "ar_probe")] if k == ORD and probe and probe.get("value")
                              is not None else [])):
                hit = next((x for x in vals if _same(x, v)), None)
                if hit is None:
                    vals.append(baseline[k] if _same(v, baseline[k]) else v)
                    hit = vals[-1]
                src.setdefault(json.dumps(hit, default=str), []).append(why)
            for v, why in hvals.get(k, []):
                hit = next((x for x in vals + hint_only.get(k, []) if _same(x, v)), None)
                if hit is None:
                    hint_only.setdefault(k, []).append(v)
                    hit = v
                src.setdefault(json.dumps(hit, default=str), []).append(why)
            if base_ok:
                keep = []
                for v in vals:
                    if _same(v, baseline[k]):
                        keep.append(v)
                        continue
                    ok, why = self._derives(st, k, v)
                    if ok is False:
                        rec["rejected_by_template"].append({"key": k, "value": v, "reasons": list(why)[:2]})
                    else:
                        keep.append(v)
                vals = keep
            domain[k] = vals
            rec["domain"][k] = {"values": vals, "from": src}
            if k in hint_only:
                rec["domain"][k]["hint_values"] = hint_only[k]
        order = [k for k in self._vm_keys(sid, req.get("backend")) if k in bound]
        order += [k for k in cands if k in bound and k not in order]
        size = math.prod(len(domain[k]) for k in order)
        # the current values, keyed like every other candidate (the read switches only): the table / grid / greedy
        # vector with the same values reuses this evaluation instead of running the covering checks again
        base_vec = {k: baseline[k] for k in bound}
        results = {_vkey(base_vec): dict(base_eval, op_params=dict(base_vec), origin="baseline")}

        def run(vec, origin):
            key = _vkey(vec)
            if key in results:
                return results[key]
            if base_ok and len(results) and any(not _same(vec[k], baseline[k]) for k in vec):
                ok, why = self._derives(st, vec=vec)
                if ok is False:
                    r = {"op_params": dict(vec), "ok": False, "rejected_by_template": list(why)[:2],
                         "origin": origin, "checks": {}}
                    results[key] = r
                    return r
            cdoc = copy.deepcopy(doc)
            cst = next(s for s in self.CS.stage_list(cdoc) if s.get("id") == sid)
            for k, v in vec.items():
                _set(cst, k, v)
            r = self.evaluate(sid, cdoc, checks)
            r.update(op_params=dict(vec), origin=origin)
            results[key] = r
            self.log(f"{sid} {json.dumps(vec, default=str)}: {'ok' if r['ok'] else 'out'} score "
                     f"{r.get('score', 0):.4g}{' bit-exact' if r.get('bit_exact') else ''} ({r.get('elapsed_s')}s)")
            return r

        evaluated = lambda: sum(1 for r in results.values() if "rejected_by_template" not in r)  # noqa: E731
        if size <= self.cap:
            rec["mode"] = "grid"
            if table_vec:
                run(table_vec, "table")
            for combo in itertools.product(*(domain[k] for k in order)):
                run(dict(zip(order, combo)), "grid")
        else:
            rec["mode"] = "greedy"
            rec["order"] = order
            best = dict(base_vec)
            if table_vec:
                run(table_vec, "table")
            ranked = self.rank(results.values(), table_vec, base_vec, cands)
            if ranked:
                best = dict(ranked[0]["op_params"])
            passes = 0
            while evaluated() < self.cap:
                passes += 1
                start = dict(best)
                for k in order:                      # every single-key move from the pass's start ...
                    for v in domain[k]:
                        if evaluated() >= self.cap:
                            rec["cap_hit"] = True
                            break
                        run(dict(start, **{k: v}), f"greedy pass {passes} {k}")
                ranked = self.rank(results.values(), table_vec, base_vec, cands)
                if ranked:                           # ... then to the best candidate so far
                    best = dict(ranked[0]["op_params"])
                if _vkey(best) == _vkey(start) or rec["cap_hit"]:
                    break
            rec["passes"] = passes
        rec["evaluated"] = evaluated()
        searched = list(results.values())     # the search without hints: what observability and FAIL records use
        if hvals:
            # the hints as extra seeds, after the search and outside the cap: the hints' values together, then each
            # hint value alone on the search's best (else the table's / current vector). A failing one changes
            # nothing; a passing one is one more candidate ranked by the same rule.
            ranked = self.rank(searched, table_vec, base_vec, cands)
            seed = dict(ranked[0]["op_params"]) if ranked else dict(table_vec or base_vec)
            n0 = len(results)
            rec["hint_candidates"] = []
            for vec, origin in ([({k: (hvals[k][0][0] if hvals.get(k) else seed[k]) for k in bound}, "hint")]
                                + [(dict(seed, **{k: v}), f"hint {k}") for k in bound for v, _w in hvals.get(k, [])]):
                new = _vkey(vec) not in results
                r = run(vec, origin)
                rec["hint_candidates"].append({"op_params": dict(vec), "origin": origin, "new": new,
                                               "ok": bool(r.get("ok"))})
            rec["hint_evaluated"] = sum(1 for r in list(results.values())[n0:] if "rejected_by_template" not in r)
        rec["candidates"] = [_brief(r) for r in results.values()]
        # switches no value of which changes a reference on this capture are never fitted. Per group (the other
        # switches fixed): every value passes with the same print over ALL steps; a value that passes where
        # another fails is observable. A failing candidate's print may stop at step 0 (screened), so a group
        # where every value fails only says the step-0 references agree (else observable); at least one group
        # must pass throughout, so an all-failing switch is never "not observable".
        for k in bound:
            groups = {}
            for r in searched:
                if "print0" not in r:
                    continue
                other = tuple((kk, _canon(vv)) for kk, vv in sorted(r["op_params"].items()) if kk != k)
                groups.setdefault(other, {})[_canon(r["op_params"][k])] = (r["print0"], r.get("print"), r["ok"])
            multi = [g for g in groups.values() if len(g) > 1]
            passing = [g for g in multi if all(p[2] for p in g.values())]
            if passing and all(len({p[0] for p in g.values()}) == 1
                               and (all(not p[2] for p in g.values())
                                    or (all(p[2] for p in g.values()) and len({p[1] for p in g.values()}) == 1))
                               for g in multi):
                rec["not_observable"].append(k)
        # W8: the summation order is not observable on realistic data (a few bf16 partials add exactly in fp32);
        # only run-local probe evidence for this image (--ar-probe) decides it -- among the candidates that pass
        # at the unchanged tol, never against a decisive capture
        no_obs = list(rec["not_observable"])
        use_probe = None
        if ORD in bound and probe is not None and probe.get("value") is not None:
            pv = probe["value"]
            if not base_eval["ok"]:
                probe["used"], probe["why"] = False, "the current values fail a covering check: RULE decides"
            elif ORD not in no_obs:
                probe["used"], probe["why"] = False, ("the capture observes the order (candidates differ): the "
                                                      "capture decides, the probe is a record")
            elif AR not in bound and not _same(_get(st, AR), probe.get("rounding")):
                probe["used"], probe["why"] = False, (f"the probe's rounding {probe.get('rounding')!r} differs from "
                                                      f"the stage's allreduce.round {_get(st, AR)!r}: another path "
                                                      "or environment")
            elif not any(r.get("ok") and _same(r["op_params"].get(ORD), pv) for r in results.values()):
                probe["used"], probe["why"] = False, f"the probe's order {pv!r} fails a covering check at the tol"
            else:
                use_probe = pv
                rec["not_observable"].remove(ORD)
        # the current values failing a covering check are never "nothing to fit" (and never pin the pool)
        if set(rec["not_observable"]) == set(bound) and base_eval["ok"]:
            rec.update(status="not_observable", why="every value of every switch the reference reads gives the same "
                                                    "references on this capture: nothing to fit (kept as it is)")
            return rec, None
        fixed = {k: baseline[k] for k in rec["not_observable"]} if base_eval["ok"] else {}
        if use_probe is not None:
            fixed[ORD] = use_probe
        pool = [r for r in results.values() if all(_same(r["op_params"][k], v) for k, v in fixed.items())]
        ranked = self.rank(pool, table_vec, base_vec, cands)
        if use_probe is not None and AR in bound and ranked:
            # the rounding the probe measured must be the one this stage selects (W4.3 evidence / RULE); else the
            # probe saw another path or environment and is not used
            ev_rec = dict(rec)
            pin0 = self._ar_pin(sid, ev_rec, ranked, base_eval, baseline)
            rnd = pin0[0] if pin0 is not None else ranked[0]["op_params"][AR]
            if not _same(rnd, probe.get("rounding")):
                probe["used"], probe["why"] = False, (f"the probe's rounding {probe.get('rounding')!r} differs from "
                                                      f"the rounding this stage selects ({rnd!r})")
                use_probe = None
                rec["not_observable"] = list(no_obs)
                if set(rec["not_observable"]) == set(bound):
                    rec.update(status="not_observable",
                               why="every value of every switch the reference reads gives the same references on "
                                   "this capture: nothing to fit (kept as it is)")
                    return rec, None
                fixed = {k: baseline[k] for k in rec["not_observable"]}
                pool = [r for r in results.values()
                        if all(_same(r["op_params"][k], v) for k, v in fixed.items())]
                ranked = self.rank(pool, table_vec, base_vec, cands)
        if use_probe is not None:
            probe["used"] = True
            probe["why"] = (f"the capture cannot observe the order; ar_probe {probe.get('applicable_probes')} "
                            f"decides {use_probe!r}")
        if AR in bound:
            pin = self._ar_pin(sid, rec, ranked, base_eval, baseline)
            ord_unobs = ORD in rec["not_observable"] and use_probe is None
            if pin is not None and pin[1] == "inconclusive" and (bound == [AR] or (
                    ar_only and set(bound) == {AR, ORD} and ord_unobs)):
                rec["not_observable"].append(AR)
                rec.update(status="not_observable",
                           why="both all-reduce roundings pass at the tol and the AR output's bit agreement does not "
                               "decide between them on this capture (ar_evidence inconclusive): kept as it is")
                return rec, None
            if pin is not None:              # the pinned rounding first (RULE order within), then the rest
                ranked = ([r for r in ranked if _same(r["op_params"][AR], pin[0])]
                          + [r for r in ranked if not _same(r["op_params"][AR], pin[0])])
        chosen = None
        for r in ranked:
            cdoc = copy.deepcopy(doc)
            cst = next(s for s in self.CS.stage_list(cdoc) if s.get("id") == sid)
            for k, v in r["op_params"].items():
                _set(cst, k, v)
            lay = self.evaluate(sid, cdoc, [], layer=True).get("layer") or {"ok": True}
            r["layer"] = lay
            if lay.get("ok"):
                chosen = r
                break
            self.log(f"{sid} {json.dumps(r['op_params'], default=str)}: LAYER fails, next candidate")
        rec["candidates"] = [_brief(r) for r in results.values()]
        if chosen is None:
            rec.update(status="uncovered", why=UNCOVERED_MSG.format(fw=_fw_text(self.framework)),
                       best_failing=_brief(min(searched, key=lambda r: _fail_score(r)))
                       if searched else None)
            return rec, None
        sel = dict(chosen["op_params"])
        rec["selected"] = sel
        rec["selected_result"] = _brief(chosen)
        rec["layer"] = chosen.get("layer")
        rec["changed"] = {k: {"from": baseline[k], "to": v} for k, v in sel.items() if not _same(v, baseline[k])}
        rec["status"] = "changed" if rec["changed"] else "confirmed"
        if table_vec:
            tr = results.get(_vkey(table_vec))
            rec["table_result"] = _brief(tr) if tr else None
        mentions = []
        der = json.dumps(st.get("numerics") or {}, default=str)
        for k, v in rec["changed"].items():
            if json.dumps(v["from"], default=str).strip('"') in der:
                mentions.append({"key": k, "value": v["from"]})
        rec["derivation_mentions_old_value"] = mentions
        return rec, sel

    def _ar_pin(self, sid, rec, ranked, base_eval, baseline):
        """W4.3, ``@allreduce.round`` only: ``(value, decision)`` to prefer among the candidates that pass at the
        unchanged tol (``ranked``, RULE order), or None (RULE alone). trunc and rne differ by at most one ulp per
        element, far below most stage tols, so max(err / tol) cannot tell them apart; when both pass, the AR
        output's per-element bit agreement with the captured value decides (``contract_stage.AR_RULE``): the
        evidence comes from ONE reference evaluation (the RULE-best passing candidate's; else the current values'),
        its unrounded sum rounded both ways, decisive only when the reference bias it implies is near zero
        (``contract_stage.ar_decide``; else ``bias-confounded``). Decisive -> that value; inconclusive (or no tapped
        AR output) -> the current value. Recorded as ``rec["ar_evidence"]``. Evidence is per stage, never pooled across stages."""
        AR = self.CS.AR_KEY
        vals = []
        for r in ranked:
            v = r["op_params"][AR]
            if not any(_same(v, x) for x in vals):
                vals.append(v)
        src = ranked[0] if ranked else base_eval
        ev = ((src.get("ar_evidence") or {}).get(sid)) or {}
        if ev.get("cases"):
            got = self.CS.ar_decide_record(ev)
            dec = got.pop("decision")
        else:
            got, dec = {}, "no_evidence"
        rec["ar_evidence"] = dict(ev, **got, decision=dec, rule=self.CS.AR_RULE, passing=list(vals),
                                  evaluated_on={"origin": src.get("origin"), "op_params": src.get("op_params")})
        if len(vals) < 2:
            rec["ar_evidence"]["used"] = f"no: only {vals} pass at the tol (the tol decides)"
            return None
        if dec in self.CS.AR_ROUNDS and any(_same(dec, x) for x in vals):
            rec["ar_evidence"]["used"] = f"decisive: {dec} preferred"
            return dec, dec
        if any(_same(baseline[AR], x) for x in vals):
            rec["ar_evidence"]["used"] = f"{dec}: the current value {baseline[AR]!r} kept"
            return baseline[AR], "inconclusive"
        rec["ar_evidence"]["used"] = f"{dec}: the current value does not pass, RULE decides"
        return None

    def rank(self, results, table_vec, baseline, cands):
        q = [r for r in results if r.get("ok") and not r.get("unsupported_by_reference")
             and "rejected_by_template" not in r]
        if not q:
            return []

        def tie_keys(r):
            v = r["op_params"]
            is_table = table_vec is not None and _vkey(v) == _vkey(table_vec)
            n_diff = sum(1 for k in v if table_vec is not None and k in table_vec and not _same(v[k], table_vec[k]))
            idx = tuple(next((i for i, x in enumerate(cands.get(k, ())) if _same(x, v[k])), len(cands.get(k, ())))
                        for k in sorted(v))
            return (not is_table, _vkey(v) != _vkey(baseline), n_diff, idx)

        q.sort(key=lambda r: (not r["bit_exact"], r["score"]))
        out, i = [], 0
        while i < len(q):                         # tie groups in score order, each ordered by the tie rule
            g = [q[i]]
            j = i + 1
            while j < len(q) and q[j]["bit_exact"] == q[i]["bit_exact"] and \
                    abs(q[j]["score"] - q[i]["score"]) <= TIE_REL * max(abs(q[i]["score"]), 0.0):
                g.append(q[j])
                j += 1
            out += sorted(g, key=tie_keys)
            i = j
        return out


def _skipped_record(st, F, sid):
    """auto mode's record of a stage whose covering checks all pass (nothing evaluated)."""
    CS = _cs()
    t = st.get("template") if isinstance(st.get("template"), dict) else {}
    ar_only = _ar_only(st)
    backend = F.ar_info.get("table") if ar_only else t.get("backend")
    # a template stage: the pre-W4.3 expression, byte for byte (a template without a backend matches a
    # version_mismatch entry without a table)
    if ar_only:
        vm = any((backend and x.get("table") == backend) or sid in (x.get("stages") or [])
                 for x in F.version_mismatch)
    else:
        vm = any(x.get("table") == backend for x in F.version_mismatch)
    out = {"op": t.get("op"), "backend": backend, "status": SKIPPED,
           "version_mismatch": vm,
           "checks": [c[0] for c in F.plan if sid in c[1]],
           "op_params": dict(t.get("op_params") or {}),
           "why": "the current op_params pass every check-refs check covering the stage: kept, not "
                  "re-fitted (fit_params=auto; fit-params --all re-fits it)"}
    if ar_only:
        out.update(kind="allreduce", allreduce={"round": _get(st, CS.AR_KEY)},
                   why="the current allreduce.round passes every check-refs check covering the stage and check-refs' "
                       "ar_evidence does not decide otherwise: kept, not re-fitted (fit_params=auto; fit-params --all "
                       "re-fits it)")
    return out


def _ar_evidence_triggers(refs_check, by_id):
    """W4.3 auto trigger: ``{sid: decided rounding}`` for the stages whose check-refs ``ar_evidence`` is decisive and
    differs from their current ``allreduce.round`` (a version mismatch alone never triggers a fit). A record with
    the counts is re-decided by ``contract_stage.ar_decide`` (a ref_check.json written before the bias control has
    no ``bias_n``: no estimate, inconclusive)."""
    out = {}
    for sid, e in ((refs_check or {}).get("ar_evidence") or {}).items():
        st = by_id.get(sid)
        dec = (e or {}).get("decision")
        if isinstance(e, dict) and "rne_only" in e and "trunc_only" in e and dec in _cs().AR_ROUNDS:
            dec = _cs().ar_decide_record(e)["decision"]
        if st is not None and dec in _cs().AR_ROUNDS and dec != _get(st, _cs().AR_KEY):
            out[sid] = dec
    return out


def _fail_score(r):
    s = r.get("score")
    return (0 if r.get("checks") else 1, s if isinstance(s, (int, float)) else math.inf)


def _bound_text(numerics_of):
    try:
        n = numerics_of("out")
        return n.get("tol", n.get("max_abs")) if isinstance(n, dict) else None
    except Exception:  # noqa: BLE001  (per-output numerics: the per-case tol is in the checks)
        return "per output"


def _brief(r):
    if not r:
        return None
    keep = ("op_params", "origin", "ok", "bit_exact", "score", "screened_out_at", "unsupported_by_reference",
            "rejected_by_template", "checks", "layer", "exception", "elapsed_s")
    out = {k: r[k] for k in keep if k in r}
    if isinstance(out.get("score"), float) and not math.isfinite(out["score"]):
        out["score"] = "inf"
    return out


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------

def _note(st, rec, fw, contract):
    ch = ", ".join(f"{k} {v['from']!r} -> {v['to']!r}" for k, v in rec["changed"].items())
    tables = []
    for k in rec["changed"]:
        if k in _cs().AR_FIELDS:
            a = rec.get("ar_table") or {}
            t = (a.get("table"), a.get("commit"))
        else:
            t = (rec.get("backend"), rec.get("table_commit"))
        if t not in tables:
            tables.append(t)
    tt = "; ".join(f"knowledge table {t or '(none)'} is based on {c or '?'}" for t, c in tables)
    what = "" if rec.get("kind") == "allreduce" else "op_params "
    return (f"fit-params: {what}{ch} fitted from the Freeze capture on {_fw_text(fw)}; {tt} "
            f"({os.path.join(contract, cs_fit_file())}, {os.path.join(contract, cs_delta_file())}).")


def cs_fit_file():
    return _cs().FIT_FILE


def cs_delta_file():
    return _cs().DELTA_FILE


def _carry_forward(contract, doc, prev, stages_filter):
    """Uncovered records of stages that since dropped their template with a ``fit fails:`` skip: kept from the
    previous fit_params.json (the draft's op unchanged, same Freeze oracle) so finish can re-check the skip
    against the current files."""
    CS = _cs()
    out = {}
    if not isinstance(prev, dict):
        return out
    draft = CS._json(os.path.join(contract, CS.DRAFT_STAGES), {}) or {}
    d_by = {s.get("id"): s for s in CS.stage_list(draft)}
    for st in CS.stage_list(doc):
        sid = st.get("id")
        if st.get("template") or not str(st.get("template_skip") or "").strip().lower().startswith("fit fails:"):
            continue
        if stages_filter and sid not in stages_filter:
            continue
        old = (prev.get("stages") or {}).get(sid) or {}
        op = ((d_by.get(sid) or {}).get("template") or {}).get("op")
        if old.get("status") == "uncovered" and (not op or old.get("op") == op):
            out[sid] = dict(old, carried_from={"refs_sha_before": prev.get("refs_sha_before"),
                                               "written_at": prev.get("written_at")})
    return out


def refs_failing(F, task, contract, dry_run):
    """``(failing stage ids, record)``: the stages a check-refs check covering them fails on, plus the stages no
    check passes for (check-refs' ``uncovered``). From ``C/ref_check.json`` when it was written for the current
    ref_stages.py / stages.json, over all captured steps, against the current oracle; else check-refs runs here
    (on the fitter's Session; it writes ref_check.json unless ``dry_run``). ``None`` stages when check-refs
    itself cannot run (then every template stage is fitted, as with ``--all``)."""
    CS = _cs()
    path = os.path.join(contract, "ref_check.json")
    chk, source = CS._json(path), "ref_check.json"
    stale = []
    if not isinstance(chk, dict) or not isinstance(chk.get("checks"), dict):
        stale.append("no ref_check.json")
    else:
        if chk.get("refs_sha") != CS.refs_sha(contract):
            stale.append("refs_sha differs from the current ref_stages.py / stages.json")
        if chk.get("all_steps") is not True:
            stale.append("not over all captured steps")
        try:
            if chk.get("oracle_fingerprint") != CS.oracle_fingerprint(task):
                stale.append("another oracle_fingerprint")
        except Exception as e:  # noqa: BLE001
            stale.append(f"oracle_fingerprint unavailable: {type(e).__name__}")
    if stale:
        source = "check-refs (ran here: " + "; ".join(stale) + ")"
        F.log(f"check-refs first ({'; '.join(stale)})")
        try:
            chk = CS.cmd_check_refs(task, contract, 0, session=F.S, write=not dry_run)
        except BaseException as e:  # noqa: BLE001
            return None, {"source": source, "ok": None,
                          "error": f"check-refs raised {type(e).__name__}: {e}: every template stage is fitted"}
    failing_checks = sorted(n for n, r in (chk.get("checks") or {}).items() if not (r or {}).get("ok"))
    failing = set(chk.get("uncovered") or [])
    for n in failing_checks:
        failing.update((chk["checks"][n] or {}).get("stages") or [])
    for name, ids, _run, _num in F.plan:           # a planned check check-refs has no result for: not a pass
        if name not in (chk.get("checks") or {}):
            failing.update(ids)
    rec = {"source": source, "ok": chk.get("ok"), "refs_sha": chk.get("refs_sha"),
           "failing_checks": failing_checks, "failing_stages": sorted(failing),
           "problems": list(chk.get("problems") or [])[:5]}
    if isinstance(chk.get("ar_evidence"), dict):
        rec["ar_evidence"] = chk["ar_evidence"]
    return failing, rec


def fit_params(task, contract, stages=None, cap=DEFAULT_CAP, dry_run=False, log=None, mode="auto", hints=None,
               ar_probe=None):
    """The fit-params command (see the module doc). Returns the fit_params.json object (``verdict``).
    ``mode``: ``auto`` (only the template stages check-refs fails on) | ``all`` (every template stage).
    ``hints``: a hint dir (U3.4, opt-in) or None (off). ``ar_probe``: W8 all-reduce probe JSON paths (opt-in)
    or None (off)."""
    sys.dont_write_bytecode = True
    if mode not in MODES:
        raise ValueError(f"fit-params mode must be one of {MODES}, got {mode!r}")
    CS = _cs()
    task, contract = os.path.abspath(task), os.path.abspath(contract)
    guard_path(contract)
    if hints:
        guard_path(hints)
    for f in (CS.FIT_FILE, CS.DELTA_FILE, "stages.json", "ref_check.json", WORK_DIR, LOCK):
        guard_path(os.path.join(contract, f))
    os.makedirs(guard_path(os.path.join(contract, WORK_DIR)), exist_ok=True)
    t0 = time.monotonic()
    with _flock(os.path.join(contract, LOCK)):
        prev = CS._json(os.path.join(contract, CS.FIT_FILE))
        sha_pre = CS.refs_sha(contract)   # F-3: the files the Fitter is about to load (taken before, not after)
        F = Fitter(task, contract, cap=cap, log=log, hints=hints, ar_probe=ar_probe) if ar_probe else \
            Fitter(task, contract, cap=cap, log=log, hints=hints)
        before = dict(F.loaded_sha)       # F-3: the bytes the Fitter loaded (its module and plan)
        shutil.rmtree(F.work, ignore_errors=True)
        expect = before                   # what ref_stages.py / stages.json must be when the record is written
        doc = copy.deepcopy(F.orig)
        want = [s for s in (stages or []) if s]
        try:
            order = CS.effective_stages(doc)
        except ValueError:
            order = CS.stage_list(doc)
        # template stages, and (W4.3) all-reduce stages without a template (their @allreduce.round alone)
        tstages = [s.get("id") for s in order if (isinstance(s.get("template"), dict) and s["template"].get("op"))
                   or _ar_only(s)]
        unknown = [s for s in want if s not in {x.get("id") for x in CS.stage_list(doc)}]
        out = {"schema": SCHEMA, "task": task, "contract": contract, "framework": F.framework,
               "steps": len(F.steps), "ranks": F.S.tp, "cap": F.cap, "rule": RULE, "dry_run": bool(dry_run),
               "refs_sha_before": before, "plan_problems": F.plan_problems, "stages": {}, "problems": [],
               "oracle_fingerprint": None}
        if unknown:
            out["problems"].append(f"--stages {unknown}: not stages of stages.json")
        # loaded while they changed (before / during / after the load, or the stages.json bytes the fit edits are
        # not the ones the module was loaded with): nothing fitted here may be written
        changed_at_load = (CS.refs_changed_problem("fit-params", sha_pre, before)
                           or CS.refs_changed_problem("fit-params", before, CS.refs_sha(contract))
                           or CS.refs_changed_problem("fit-params", before, dict(
                               before, **{"stages.json": hashlib.sha256(F.stages_bytes).hexdigest()})))
        if changed_at_load:
            out["problems"].append(changed_at_load)
        targets = [s for s in tstages if not want or s in want]
        failing = None
        if mode == "auto":
            out["mode"] = "auto"
        if mode == "auto" and targets:
            failing, out["refs_check"] = refs_failing(F, task, contract, dry_run)
            if failing is not None and out["refs_check"]["ok"] is False and not any(s in failing for s in targets):
                out["refs_check"]["note"] = ("check-refs fails, but on no check covering a template stage fitted "
                                             "here (LAYER / STAGE_IO / a non-template stage): nothing to fit; "
                                             "fix the reference or the stage (fit_params=all re-fits every stage)")
        if hints:
            out["hints"] = {k: F.hints[k] for k in ("dir", "read", "errors")}
        if ar_probe:
            out["ar_probe"] = [{k: x.get(k) for k in ("path", "sha256", "error")} for x in F.ar_probe]
        by_id = {s.get("id"): s for s in CS.stage_list(doc)}
        ar_fit = _ar_evidence_triggers(out.get("refs_check"), by_id) if failing is not None else {}
        ord_fit = _ar_probe_triggers(F, by_id, targets) if failing is not None and ar_probe else {}
        moved = []                        # stages whose selection changed the doc the later fits see
        for sid in targets:
            only = None
            if failing is not None and sid not in failing:
                st = by_id[sid]
                if sid in ar_fit and (_ar_only(st) or CS.AR_KEY in CS.stage_switch_keys(
                        st, CS.template_candidates(st["template"].get("op")))):
                    only = [CS.AR_KEY]    # W4.3: the checks pass, but check-refs' ar_evidence decides otherwise
                    if sid in ord_fit:
                        only.append(CS.AR_ORDER_KEY)
                elif sid in ord_fit:
                    only = [CS.AR_ORDER_KEY]  # W8: the checks pass, but the probe evidence names another order
                else:
                    out["stages"][sid] = _skipped_record(st, F, sid)
                    F.log(f"stage {sid}: {SKIPPED}")
                    continue
            F.log(f"stage {sid}: fitting" + (f" {only} (ar_evidence)" if only else ""))
            rec, sel = F.fit_stage(doc, sid, only_keys=only) if only else F.fit_stage(doc, sid)
            if only and sid in ar_fit:
                rec["fitted_why"] = (f"the covering checks pass, but check-refs' ar_evidence decides "
                                     f"{ar_fit[sid]!r} against the current allreduce.round "
                                     f"{_get(by_id[sid], CS.AR_KEY)!r}: only {CS.AR_KEY} is fitted")
                if sid in ord_fit:
                    rec["fitted_why"] += (f"; the ar_probe names the order {ord_fit[sid]!r} against "
                                          f"{_get(by_id[sid], CS.AR_ORDER_KEY)!r}: {CS.AR_ORDER_KEY} too")
            elif only:
                rec["fitted_why"] = (f"the covering checks pass, but the ar_probe evidence names the order "
                                     f"{ord_fit[sid]!r} against the current allreduce.order "
                                     f"{_get(by_id[sid], CS.AR_ORDER_KEY)!r}: only {CS.AR_ORDER_KEY} is fitted")
            out["stages"][sid] = rec
            F.log(f"stage {sid}: {rec['status']}" + (f" {rec['changed']}" if rec.get("changed") else ""))
            if sel:                       # later stages are fitted with this one's selection in place
                st = next(s for s in CS.stage_list(doc) if s.get("id") == sid)
                for k, v in sel.items():
                    _set(st, k, v)
                if rec.get("changed"):
                    moved.append(sid)
        if failing is not None and moved:
            # a skipped stage passed check-refs with the OLD op_params of the others; a check of it may read a
            # stage fitted above (its run composes stages through _OP): re-run its covering checks with the
            # selections in place, and fit it (like a failing stage) when one now fails
            for sid in targets:
                rec = out["stages"].get(sid) or {}
                checks = [c for c in F.plan if sid in c[1]]
                if rec.get("status") != SKIPPED or not checks:
                    continue
                r = F.evaluate(sid, doc, checks, every_check=True)
                rec["recheck"] = {"after_changed": list(moved), "ok": bool(r["ok"]),
                                  "checks": {n: bool(x.get("ok")) for n, x in r["checks"].items()}}
                if r.get("exception"):
                    rec["recheck"]["exception"] = r["exception"]
                if r["ok"]:
                    continue
                F.log(f"stage {sid}: a covering check fails with {moved} fitted: fitting")
                rec2, sel = F.fit_stage(doc, sid)
                rec2["fitted_why"] = (f"skipped_refs_pass with the old op_params, but a covering check fails once "
                                      f"{moved} are fitted: {rec['recheck']['checks']}")
                out["stages"][sid] = rec2
                F.log(f"stage {sid}: {rec2['status']}" + (f" {rec2['changed']}" if rec2.get("changed") else ""))
                if sel:
                    st = next(s for s in CS.stage_list(doc) if s.get("id") == sid)
                    for k, v in sel.items():
                        _set(st, k, v)
                    if rec2.get("changed"):
                        moved.append(sid)
        for sid, rec in _carry_forward(contract, doc, prev, want).items():
            out["stages"].setdefault(sid, rec)
        shutil.rmtree(F.work, ignore_errors=True)
        # a carried-forward record belongs to a stage already resolved by its "fit fails:" skip
        uncovered = sorted(s for s, r in out["stages"].items()
                           if r.get("status") == "uncovered" and "carried_from" not in r)
        out["carried"] = sorted(s for s, r in out["stages"].items() if "carried_from" in r)
        changed = sorted(s for s, r in out["stages"].items() if r.get("status") == "changed")
        out["uncovered"], out["changed"] = uncovered, changed
        verdict = "FAIL" if out["problems"] else ("UNCOVERED" if uncovered else "PASS")
        written = False
        if changed and not dry_run and not uncovered and not out["problems"]:
            # the fitted values, with their record and note, into the Contract's stages.json
            final = copy.deepcopy(F.orig)
            for sid in changed:
                rec = out["stages"][sid]
                st = next(s for s in CS.stage_list(final) if s.get("id") == sid)
                for k, v in rec["changed"].items():
                    _set(st, k, v["to"])
                if rec.get("kind") == "allreduce":  # no template (W4.3): the record sits next to the rounding
                    prev_fit = st["allreduce"].get("fit") if isinstance(st["allreduce"].get("fit"), dict) else {}
                    fields = rec["changed"]
                    if CS.AR_ORDER_KEY in rec["changed"]:   # W8: an earlier rounding record is kept beside it
                        fields = dict(prev_fit.get("fields") or {}, **rec["changed"])
                    st["allreduce"]["fit"] = {"by": "fit-params", "fields": fields,
                                              "framework": _fw_text(F.framework),
                                              "table": (rec.get("ar_table") or {}).get("table"),
                                              "table_commit": (rec.get("ar_table") or {}).get("commit"),
                                              "report": CS.FIT_FILE}
                else:
                    st["template"]["fit"] = {"by": "fit-params", "fields": rec["changed"],
                                             "framework": _fw_text(F.framework), "table": rec.get("backend"),
                                             "table_commit": rec.get("table_commit"), "report": CS.FIT_FILE}
                    if any(k in rec["changed"] for k in CS.AR_FIELDS):  # from the all-reduce table
                        st["template"]["fit"]["allreduce_table"] = {
                            "table": (rec.get("ar_table") or {}).get("table"),
                            "table_commit": (rec.get("ar_table") or {}).get("commit")}
                note = _note(st, rec, F.framework, contract)
                st["note"] = (f"{st['note'].rstrip()} {note}" if isinstance(st.get("note"), str) and st["note"].strip()
                              else note)
            bdir = guard_path(os.path.join(contract, WORK_DIR))
            _write_bytes(os.path.join(bdir, "stages.before.json"), F.stages_bytes)
            chk_path = os.path.join(contract, "ref_check.json")
            chk_bytes = open(chk_path, "rb").read() if os.path.isfile(chk_path) else None
            fp_path = os.path.join(contract, CS.FIT_FILE)
            fp_bytes = open(fp_path, "rb").read() if os.path.isfile(fp_path) else None
            _write_json(os.path.join(contract, "stages.json"), final)
            # F-3: the files now are this fit's stages.json next to the ref_stages.py it loaded
            expect = CS.refs_sha(contract)
            if expect.get("ref_stages.py") != before.get("ref_stages.py"):
                out["problems"].append(CS.refs_changed_problem("fit-params", before, expect))
            # the final check-refs re-checks every "fit fails:" skip against fit_params.json and the CURRENT
            # files: the record (with the carried uncovered records) for the stages.json just written goes first
            _write_json(fp_path, dict(out, written=True, verdict=verdict, refs_sha_after=expect,
                                      pending="the final check-refs"))
            try:
                chk = CS.cmd_check_refs(task, contract, 0, session=F.S, write=True)
            except BaseException as e:  # noqa: BLE001
                chk = {"ok": False, "problems": [f"check-refs raised {type(e).__name__}: {e}"]}
            out["check_refs_after"] = {"ok": chk.get("ok"), "problems": chk.get("problems")}
            if chk.get("ok") and not out["problems"]:
                written = True
            else:
                expect = before
                _write_bytes(os.path.join(contract, "stages.json"), F.stages_bytes)
                if chk_bytes is None:
                    with contextlib.suppress(OSError):
                        os.remove(chk_path)
                else:
                    _write_bytes(chk_path, chk_bytes)
                if fp_bytes is None:
                    with contextlib.suppress(OSError):
                        os.remove(fp_path)
                else:
                    _write_bytes(fp_path, fp_bytes)
                verdict = "FAIL"
                if not chk.get("ok"):
                    out["problems"].append("check-refs on the fitted stages.json did not pass: stages.json and "
                                           "ref_check.json restored byte for byte")
        elif uncovered and changed:
            out["not_written_why"] = (f"stages {uncovered} are uncovered: check-refs cannot pass, so the stages "
                                      f"fitted here ({changed}) are not written; resolve those first (role step 3a)")
        changed_at_end = CS.refs_changed_problem("fit-params", expect, CS.refs_sha(contract))
        if changed_at_end:                # F-3: edited behind the fit: the record names the files it fitted
            out["problems"].append(changed_at_end)
            verdict = "FAIL"
        out["written"] = written
        out["verdict"] = verdict
        out["refs_sha_after"] = expect
        try:
            out["oracle_fingerprint"] = CS.oracle_fingerprint(task)
        except Exception as e:  # noqa: BLE001  (a record)
            out["oracle_fingerprint"] = f"unavailable: {type(e).__name__}: {e}"
        out["elapsed_s"] = round(time.monotonic() - t0, 1)
        out["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        delta = None if dry_run else table_delta(out, contract)
        if hints:
            out["hints"]["written"] = []
            if delta is not None and verdict == "PASS":
                try:
                    out["hints"]["written"] = write_hints(hints, F.framework, delta)
                except (OSError, SystemExit) as e:   # a record: the fit stands
                    out["hints"]["errors"].append(f"writing hints: {type(e).__name__}: {e}")
        _write_json(os.path.join(contract, CS.FIT_FILE), out)
        if delta is not None:
            _write_json(os.path.join(contract, CS.DELTA_FILE), delta)
    return out


def table_delta(fit, contract):
    """The selected values that differ from the knowledge table's (a record; the table is never edited)."""
    deltas = []
    for sid, rec in (fit.get("stages") or {}).items():
        sel = rec.get("selected")
        srcs = rec.get("table_sources") or {}
        # W8: a fitted all-reduce order differs from the all-reduce table's (whose ar_order the draft never
        # resolves), recorded against that table
        ar_order = bool(rec.get("ar_table")) and _cs().AR_ORDER_KEY in (rec.get("changed") or {})
        if rec.get("status") not in ("changed", "confirmed") or not isinstance(sel, dict) or \
                not (rec.get("backend") or srcs or ar_order):
            continue                    # no knowledge table behind the request: nothing to differ from
        table = rec.get("table") if isinstance(rec.get("table"), dict) else {}   # real table values only
        for k, v in sel.items():
            if k in table:
                if _same(table[k], v):
                    continue
            elif not (rec.get("changed") or {}).get(k):
                continue                                  # no table value: only what fit-params changed
            if k in srcs:
                tname, tcommit = srcs[k].get("table"), srcs[k].get("table_commit")
            elif k in _cs().AR_FIELDS:                    # never the stage's own table: it has no such field
                a = rec.get("ar_table") or {}
                tname, tcommit = a.get("table"), a.get("commit")
            else:
                tname, tcommit = rec.get("backend"), rec.get("table_commit")
            deltas.append({"table": tname, "table_commit": tcommit, "op": rec.get("op"),
                           "stage": sid, "field": k, "table_value": table.get(k), "fitted_value": v,
                           "evidence": {"fit_params": f"{os.path.join(contract, cs_fit_file())}#stages.{sid}",
                                        "table_result": rec.get("table_result"),
                                        "fitted_result": rec.get("selected_result")}})
    return {"schema": DELTA_SCHEMA, "framework": fit.get("framework"), "contract": contract,
            "note": "a record for a human: knowledge/backends/** is never edited by a run", "deltas": deltas}


def main_cli(a):
    """``contract_stage.py fit-params`` (argparse namespace ``a``)."""
    stages = [s.strip() for s in (a.stages or "").split(",") if s.strip()]
    probes = [x.strip() for x in (getattr(a, "ar_probe", "") or "").split(",") if x.strip()]
    kw = {"ar_probe": probes} if probes else {}
    r = fit_params(a.task, a.contract, stages=stages, cap=a.cap, dry_run=a.dry_run,
                   mode="all" if getattr(a, "all", False) else "auto", hints=getattr(a, "hints", "") or None, **kw)
    for sid, rec in r["stages"].items():
        res = rec.get("selected_result") or {}
        print(f"[contract_stage] fit {sid} ({rec.get('op')}, {rec.get('backend')}): {rec.get('status')}"
              + (f" {rec.get('changed')}" if rec.get("changed") else "")
              + (f" score {res.get('score')}{' bit-exact' if res.get('bit_exact') else ''}" if res else "")
              + (f" -- {rec.get('why')}" if rec.get("why") else "")
              + f" [{rec.get('mode') or '-'}; {rec.get('evaluated', 0)} evaluated]")
    for p_ in r["problems"]:
        print(f"[contract_stage] PROBLEM {p_}")
    path = os.path.join(os.path.abspath(a.contract), cs_fit_file())
    print(f"CONTRACT_FIT: {r['verdict']} report={path}")
    return {"PASS": 0, "UNCOVERED": 3}.get(r["verdict"], 1)
