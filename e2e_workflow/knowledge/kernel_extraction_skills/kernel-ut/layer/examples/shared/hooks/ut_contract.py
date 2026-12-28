#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/ut_contract.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""The framework-neutral UT contract of a Freeze harness (fw_port B, ``docs/ut_contract.md``) and the capability
mechanism the per-framework shims (``fw_vllm.py``, ``fw_sglang.py``) share. Stdlib only at import time.

A shim declares ``CAPS = {name: detector}``. A detector inspects the INSTALLED framework (an attribute, a signature
parameter, a dataclass / msgspec field, what the framework's own argument parser accepts) and returns one of the
variants the shim implements, or ``None`` when it recognises none of them (an unknown interface). Detectors never
compare version strings (ver_robust U3.1). A branch reads ``caps(shim)[name]`` and calls :func:`require` so that an
unknown interface stops the Freeze with a classifiable :class:`UnknownInterface` (the trigger of framework_port)
instead of an AttributeError deep inside.

``probe.json`` (fw_probe) records the evaluated capabilities; when a task carries one (``<task>/probe/probe.json``),
:func:`caps` checks the live values against it once and refuses a disagreement (the task moved to another image).

A shim branch calls :func:`variant` (``variant(shim, CAPS, cap, *objects)``): the detector runs on the very objects the
branch is about to call (a module, a function, a parsed field set), so the branch is decided by what the framework
offers, never by try/except on the call or a version string; the value that ran is recorded (:func:`ran`) and, when
the task (``MK_TASK_DIR``, set by mp_harness in rank processes) carries a probe.json, compared with the probed value of
that capability (a disagreement is refused: :class:`ProbeMismatch`). Checking per branch adds no framework call to a
rank process. Where the pre-shim code degraded silently on purpose (a guarded import of an optional API), the shim
keeps it and records the variant with :func:`note`.

Loading: tasks vendor flat files and rank processes load them BY PATH (``mp_harness`` keeps the task dir off
sys.path), so a vendored module reaches a shim with :func:`load_sibling` (``<name>.py`` next to the caller), and this
module itself is reached the same way (each caller carries a few-line bootstrap that loads ``ut_contract.py`` from its
own directory). Neutral helpers the shims share (``has_flag`` / ``strip_flag_values``) live here too.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

SCHEMA = "mk.ut_contract/1"

# The UT-contract concepts (docs/ut_contract.md §2) and the shim functions that provide their framework part so far
# ({concept: {shim module: (names)}}; a concept with no entry for a shim has not been moved yet: the doc says where its
# framework code still lives). tests/test_fw_shims.py keeps this table, the shims and the doc in step.
CONCEPTS = {
    "capture": {"fw_vllm": ("dump_decode_extra",), "fw_sglang": ("dump_decode_extra",)},
    "cases": {},
    "replay": {"fw_vllm": ("runtime", "ir_defaults", "worker_numerics", "init_workspace", "forward_context",
                           "graph_capture_context",
                           "vllm_kv_layer_configs", "module_kv_spec", "kv_group_specs", "vllm_served_kv",
                           "vllm_resolve_kv_layout", "kv_uses_slot_mapping", "kv_served_uses_slot_mapping",
                           "one_layer_kv_group", "create_group_builders"),
               "fw_sglang": ("server_args_field_set", "eager_kwargs", "server_args_kwargs", "harness_server_args",
                             "publish_runtime", "start_worker", "alloc_memory_pool", "graph_capture_context")},
    "reference": {"fw_vllm": ("serve_command", "is_multimodal", "engine_kwargs", "deployed_regime"),
                  "fw_sglang": ("sglang_serve_command", "sglang_eager_flags", "sglang_engine_kwargs",
                                "sglang_decode_eager", "sglang_deployed_regime", "sglang_layer_class")},
    "tp_group": {"fw_sglang": ("tp_group",)},
    "controls": {"fw_sglang": ("CONTROL_BODIES",)},
    "kv_metadata": {"fw_vllm": ("manager_sliding_window", "common_metadata", "COMMON_MD_DEFAULTS",
                                "single_cache_builder", "cache_group", "share_builder_workspace",
                                "decode_group_metadata", "single_cache_metadata"),
                    "fw_sglang": ("decode_forward_batch", "free_req_rows", "take_req_row", "give_req_rows",
                                  "alloc_tokens")},
}


class UnknownInterface(RuntimeError):
    """The installed framework offers none of the variants a shim implements for capability ``cap``."""

    def __init__(self, cap, evidence="", shim=""):
        self.cap, self.evidence, self.shim = cap, evidence, shim
        super().__init__(f"UNKNOWN_INTERFACE {shim + ':' if shim else ''}{cap}: {evidence or 'no known variant'} "
                         "(the harness shim does not know this framework's interface; framework_port can port it)")

    def record(self):
        return {"cap": self.cap, "evidence": self.evidence, "shim": self.shim}


class ProbeMismatch(RuntimeError):
    """A task's probe.json says the framework offered other capabilities than the live one."""


_CACHE = {}
_RAN = {}               # (shim, cap) -> {"value", "evidence"} of the variant that last ran in this process
_SIBLINGS = {}          # realpath -> module (load_sibling)


def alias(name, path):
    """The path-qualified ``sys.modules`` key of a by-path module (``<name>@<realpath>``): ONE instance per file in a
    process, whichever bootstrap / :func:`load_sibling` loads it first (``sys.modules[name]`` may belong to another
    directory, e.g. the scripts dir's copy next to a task's vendored one)."""
    return f"{name}@{os.path.realpath(path)}"


def load_sibling(name, near_file):
    """Module ``<name>.py`` in the directory of ``near_file``, loaded by path once per path and process (registered
    under :func:`alias`). ``sys.modules[name]`` is reused when it IS that file, and set only when absent (a task
    process never shadows a module of another dir)."""
    path = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(near_file)), f"{name}.py"))
    key = alias(name, path)
    have = sys.modules.get(key)
    if have is not None:
        return have
    have = sys.modules.get(name)
    if have is not None and os.path.realpath(getattr(have, "__file__", "") or "") == path:
        sys.modules.setdefault(key, have)
        return have
    if path in _SIBLINGS:
        return _SIBLINGS[path]
    if not os.path.isfile(path):
        raise ImportError(f"{name}.py not found next to {near_file} (a task vendors it: frameworks.SHIM_FILES)")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    register = name not in sys.modules
    sys.modules[key] = mod
    if register:
        sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        if sys.modules.get(key) is mod:
            del sys.modules[key]
        if register and sys.modules.get(name) is mod:
            del sys.modules[name]
        raise
    _SIBLINGS[path] = mod
    return mod


def evaluate(shim_name, caps_table):
    """``{cap: {"value", "evidence"}}`` of a CAPS table; a detector that raises records ``value None`` and the error."""
    out = {}
    for name, det in caps_table.items():
        try:
            got = det()
        except Exception as exc:  # noqa: BLE001
            got = (None, f"{type(exc).__name__}: {str(exc)[:300]}")
        value, evidence = got if isinstance(got, tuple) else (got, "")
        out[name] = {"value": value, "evidence": evidence}
    return out


def probe_record(task_dir=None):
    """``<task>/probe/probe.json`` (``MK_TASK_DIR`` when not given), None when absent or unreadable."""
    task_dir = task_dir or os.environ.get("MK_TASK_DIR", "")
    if not task_dir:
        return None
    try:
        with open(os.path.join(task_dir, "probe", "probe.json")) as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def probe_caps(task_dir=None, framework=None):
    """The ``capabilities`` of the task's probe.json, None when absent (or, ``framework`` given, when the probe is of
    another framework: an SGLang task's probe says nothing about the vLLM shim its generic helpers may touch)."""
    rec = probe_record(task_dir)
    if rec is None:
        return None
    if framework and (rec.get("framework") or (rec.get("detected") or {}).get("name") or framework) != framework:
        return None
    return rec.get("capabilities")


def caps(shim_name, caps_table, task_dir=None, refresh=False, framework=None):
    """The live capability values of a shim (evaluated once per process), checked against the task's probe.json.
    A capability the probe could not evaluate (value None: e.g. an import that needs a visible GPU in a CPU-only
    probe) or that is unknown live is not compared: :func:`variant` refuses an unknown one where it is used."""
    if refresh or shim_name not in _CACHE:
        live = evaluate(shim_name, caps_table)
        recorded = probe_caps(task_dir, framework)
        if recorded:
            bad = sorted(k for k, v in live.items() if k in recorded and v["value"] is not None
                         and (recorded[k] or {}).get("value") is not None
                         and (recorded[k] or {}).get("value") != v["value"])
            if bad:
                raise ProbeMismatch(
                    f"{shim_name}: capabilities {bad} differ from the task's probe/probe.json "
                    f"(live {[live[k]['value'] for k in bad]}, probed "
                    f"{[(recorded[k] or {}).get('value') for k in bad]}): the task was probed in another image")
        _CACHE[shim_name] = {k: v["value"] for k, v in live.items()}
    return _CACHE[shim_name]


def require(shim_name, table, cap, allowed=None):
    """The value of ``cap``; :class:`UnknownInterface` when it is None (or not in ``allowed``)."""
    v = table.get(cap)
    if v is None or (allowed is not None and v not in allowed):
        raise UnknownInterface(cap, f"detected {v!r}" + (f", known {list(allowed)}" if allowed else ""), shim_name)
    return v


def check_probe(shim_name, caps_table, framework=None, task_dir=None):
    """Evaluate ALL of a shim's capabilities and refuse a disagreement with the task's probe.json
    (:class:`ProbeMismatch`); nothing without a probe. For tools; a rank process checks per branch in :func:`variant`
    (no framework call beyond what the branch itself inspects)."""
    if probe_caps(task_dir, framework):
        caps(shim_name, caps_table, task_dir=task_dir, framework=framework)


_PROBED = {}            # (task_dir, framework) -> the probe's capabilities (or None), read once per process


def _probed(framework, task_dir=None):
    key = (task_dir or os.environ.get("MK_TASK_DIR", ""), framework)
    if key not in _PROBED:
        _PROBED[key] = probe_caps(key[0], framework) if key[0] else None
    return _PROBED[key]


def _split(got):
    return got if isinstance(got, tuple) else (got, "")


# When set (freeze_layer's capture step: ``<task>/probe``), a process that recorded variants writes them at exit to
# ``<dir>/ran.rank<RANK>.json`` (``ran.pid<pid>.json`` outside a rank), merged with what an earlier process of that
# rank wrote; freeze_layer copies them into capture_result.json (``shim_variants``). Never pinned, not in meta.
RAN_DIR_ENV = "MK_SHIM_RAN_DIR"
RAN_SCHEMA = "mk.ut_contract.ran/1"
_DUMP = {"registered": False}


def note(shim_name, cap, value, evidence=""):
    """Record the variant a branch took (also the deliberate silent fallbacks of the pre-shim code)."""
    _RAN[(shim_name, cap)] = {"value": value, "evidence": evidence}
    if not _DUMP["registered"] and os.environ.get(RAN_DIR_ENV):
        import atexit
        _DUMP["registered"] = True
        atexit.register(dump_ran)
    return value


def ran_file(out_dir, rank=None):
    rank = os.environ.get("RANK") if rank is None else rank
    return os.path.join(out_dir, f"ran.rank{int(rank)}.json" if rank not in (None, "") else f"ran.pid{os.getpid()}.json")


def dump_ran(out_dir=None):
    """Write this process's :func:`ran` record (``{shim: {cap: {"value", "evidence"}}}``) to :func:`ran_file`, merged
    into an existing one; the path, or None (nothing recorded, no dir, or an I/O error: recording never fails a run)."""
    out_dir = out_dir or os.environ.get(RAN_DIR_ENV, "")
    if not out_dir or not _RAN:
        return None
    path = ran_file(out_dir)
    try:
        os.makedirs(out_dir, exist_ok=True)
        try:
            with open(path) as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            rec = {}
        merged = rec.get("ran") if isinstance(rec, dict) and isinstance(rec.get("ran"), dict) else {}
        for (shim, cap), v in sorted(_RAN.items()):
            merged.setdefault(shim, {})[cap] = v
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as fh:
            json.dump({"schema": RAN_SCHEMA, "rank": os.environ.get("RANK"), "ran": merged}, fh, indent=1,
                      sort_keys=True, default=repr)
        os.replace(tmp, path)
        return path
    except OSError:
        return None


def read_ran(out_dir):
    """``{file stem: {shim: {cap: {"value", "evidence"}}}}`` of the ``ran.*.json`` records in ``out_dir``."""
    out = {}
    try:
        names = sorted(os.listdir(out_dir))
    except OSError:
        return out
    for n in names:
        if n.startswith("ran.") and n.endswith(".json"):
            try:
                with open(os.path.join(out_dir, n)) as fh:
                    out[n[4:-5]] = (json.load(fh) or {}).get("ran") or {}
            except (OSError, ValueError, AttributeError):
                continue
    return out


def clear_ran(out_dir):
    """Remove the ``ran.*.json`` records of ``out_dir`` (a new run records afresh)."""
    try:
        names = os.listdir(out_dir)
    except OSError:
        return
    for n in names:
        if n.startswith("ran.") and n.endswith(".json"):
            try:
                os.remove(os.path.join(out_dir, n))
            except OSError:
                pass


def variant(shim_name, caps_table, cap, *objects, allowed=None, framework=None, per_object=False):
    """The variant of ``cap`` for ``objects`` (the detector ``caps_table[cap](*objects)`` inspects them: attributes /
    signatures / fields only), recorded; :class:`UnknownInterface` when the detector knows none (or the value is not in
    ``allowed``). A detector exception propagates (the import it needed failed: the caller's code path decides).

    When the task (``MK_TASK_DIR``) carries a probe.json of ``framework`` that recorded a value for ``cap``, a different
    live value is refused (:class:`ProbeMismatch`: the task was probed in another image). ``per_object``: the value
    describes the inspected object, not the installed framework (e.g. one module class), so it is not compared."""
    value, evidence = _split(caps_table[cap](*objects))
    note(shim_name, cap, value, evidence)
    if not per_object and value is not None:
        rec = ((_probed(framework) or {}).get(cap) or {}).get("value")
        if rec is not None and rec != value:
            raise ProbeMismatch(f"{shim_name}: capability {cap} is {value!r} here ({evidence}) but the task's "
                                f"probe/probe.json recorded {rec!r}: the task was probed in another image")
    if value is None or (allowed is not None and value not in allowed):
        raise UnknownInterface(cap, (evidence or f"detected {value!r}") +
                               (f", known {list(allowed)}" if allowed is not None else ""), shim_name)
    return value


def ran(shim_name=None):
    """``{cap: {"value", "evidence"}}`` of the variants that ran in this process (one shim, or ``{(shim, cap): ...}``)."""
    if shim_name is None:
        return dict(_RAN)
    return {c: v for (s, c), v in _RAN.items() if s == shim_name}


def reset():
    _CACHE.clear()
    _PROBED.clear()
    _RAN.clear()


# -- neutral helpers of the capture-server commands (both shims) -------------------------------------------------

def has_flag(args, *names):
    return any(a == n or a.startswith(n + "=") for a in args for n in names)


def strip_flag_values(args, names):
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a in names:
            skip = True
            continue
        if any(a.startswith(n + "=") for n in names):
            continue
        out.append(a)
    return out


# -- decode-probe extras (DESIGN §0 "decode probe"; fw_probe_decode) ----------------------------------------------
# With ``MK_FW_PROBE_DUMP=<dir>`` the capture's KV ``extra`` callback (layer_capture / layer_capture_sglang
# ``kv_window_extra``) hands the FIRST recorded decode call of the target layer to the shim's ``dump_decode_extra``,
# which writes ``<dir>/decode_extra.rank<r>.json`` once per process: what the Freeze facts do not hold (forward
# signature, call binding with strides, metadata field names, KV tensor strides, TP group). Record only: every section
# swallows its own failure into ``error``; the capture record itself is never touched. Unset: the callers check the
# variable first and make no call at all (no framework call, no file).
PROBE_DUMP_ENV = "MK_FW_PROBE_DUMP"
PROBE_DUMP_SCHEMA = "mk.probe.decode_extra/1"
_PROBE_DUMPED = set()


def probe_dump_dir(environ=None):
    return (os.environ if environ is None else environ).get(PROBE_DUMP_ENV) or ""


def describe(x, depth=0):
    """A JSON-able description of a call argument / attribute: a tensor -> ``{shape, stride, dtype, device}`` (never
    its address or values), a scalar as is, a list / tuple / dict described per element (depth 2), anything else its
    type name."""
    if hasattr(x, "shape") and hasattr(x, "dtype") and hasattr(x, "stride") and callable(getattr(x, "stride")):
        try:
            return {"tensor": True, "shape": [int(s) for s in x.shape], "stride": [int(s) for s in x.stride()],
                    "dtype": str(x.dtype).replace("torch.", ""), "device": str(getattr(x, "device", ""))}
        except Exception as exc:  # noqa: BLE001
            return {"tensor": True, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (list, tuple)) and depth < 2:
        return {"type": type(x).__name__, "items": [describe(v, depth + 1) for v in list(x)[:16]], "len": len(x)}
    if isinstance(x, dict) and depth < 2:
        return {"type": "dict", "items": {str(k): describe(v, depth + 1) for k, v in list(x.items())[:32]},
                "len": len(x)}
    t = type(x)
    return {"type": f"{t.__module__}:{t.__qualname__}"}


def field_names(obj):
    """Field names of an object: dataclass fields, msgspec ``__struct_fields__``, else its ``__dict__`` keys."""
    import dataclasses
    if dataclasses.is_dataclass(obj):
        return [f.name for f in dataclasses.fields(obj)]
    sf = getattr(type(obj), "__struct_fields__", None)
    if sf:
        return list(sf)
    return sorted(getattr(obj, "__dict__", {}) or {})


def type_name(obj):
    t = type(obj)
    return f"{t.__module__}:{t.__qualname__}"


def forward_signature(layer):
    """Parameter names of the layer's ``forward`` (its class's, ``self`` included)."""
    import inspect
    fn = getattr(type(layer), "forward", None) or getattr(layer, "forward")
    return list(inspect.signature(fn).parameters)


def call_binding(layer, args, kwargs):
    """``{parameter name: describe(value)}`` of one call of ``layer.forward`` (bound to the class's signature)."""
    import inspect
    fn = getattr(type(layer), "forward", None)
    sig = inspect.signature(fn)
    bound = sig.bind_partial(layer, *args, **kwargs)
    return {k: describe(v) for k, v in bound.arguments.items() if k != "self"}


def section(fn, *a, **kw):
    """``fn(*a, **kw)``, or ``{"error": ...}`` when it raises (a probe section never fails the capture)."""
    try:
        return fn(*a, **kw)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}


def probe_rank():
    """This process's rank as layer_capture._rank picks it: RANK / LOCAL_RANK / SLURM_PROCID, else the initialised
    torch.distributed rank (framework TP workers set none of the env vars), else 0."""
    for key in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        if key in os.environ:
            return os.environ[key]
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:  # noqa: BLE001
        pass
    return "0"


def dump_decode_extra(shim_name, layer, args, kwargs, sections, out_dir=None, rank=None):
    """Write ``<out_dir>/decode_extra.rank<r>.json`` once per process and dir: the layer section (class, forward
    signature, binding of THIS call) and ``sections`` (``{name: callable() -> dict}``, each run through
    :func:`section`). Returns the path, or None (no dir, already written, or an I/O error)."""
    out_dir = out_dir or probe_dump_dir()
    if not out_dir:
        return None
    key = os.path.realpath(out_dir)
    if key in _PROBE_DUMPED:
        return None
    _PROBE_DUMPED.add(key)
    r = probe_rank() if rank is None else rank
    rec = {"schema": PROBE_DUMP_SCHEMA, "shim": shim_name, "rank": int(r) if str(r).isdigit() else r,
           "layer": {"class": section(type_name, layer), "forward": section(forward_signature, layer),
                     "binding": section(call_binding, layer, args, kwargs)}}
    for name, fn in (sections or {}).items():
        rec[name] = section(fn)
    path = os.path.join(out_dir, f"decode_extra.rank{r}.json")
    try:
        os.makedirs(out_dir, exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as fh:
            json.dump(rec, fh, indent=1, sort_keys=True, default=repr)
        os.replace(tmp, path)
        return path
    except OSError:
        return None


def read_decode_extras(out_dir):
    """``{"rank<r>": record}`` of the ``decode_extra.rank<r>.json`` files in ``out_dir``."""
    out = {}
    try:
        names = sorted(os.listdir(out_dir))
    except OSError:
        return out
    for n in names:
        if n.startswith("decode_extra.") and n.endswith(".json"):
            try:
                with open(os.path.join(out_dir, n)) as fh:
                    out[n[len("decode_extra."):-5]] = json.load(fh)
            except (OSError, ValueError):
                continue
    return out
