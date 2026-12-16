#!/usr/bin/env python3
"""Freeze one decoder layer kind (vLLM or SGLang, by freeze_spec framework) into a layer task dir, step by step.

    freeze_layer.py init --task T --ut-mode lite --kind K --target mod:Class --index N --layer-indices 1,2,3 \
        --model M --tp 4 --tp-groups 4+5+6+7 --gpu-pool 4 --contexts 1024,20480 --widths 1 \
        [--spec-k K --verify-reqs 1,2,4] [--framework vllm|sglang] [--framework-info JSON] [--gfx gfx942] [--env K=V ...] \
        [--workload PATH] [--tol 0.02] [--deterministic] [--deploy-regime JSON] [--no-preflight] -- <deployed serve flags>
    freeze_layer.py run --task T [--from STEP | --only STEP ...]
    freeze_layer.py status --task T
    freeze_layer.py result --task T     (the PHASE=freeze return; also written to T/freeze_result.json when done)
    freeze_layer.py collect --eval-dir E [--kinds a,b] [--verify-static] [--fresh-contract] [--framework F]
                                                                       (Freeze result of a frozen EVAL_DIR)

``init`` writes ``T/freeze_spec.json``; ``run`` does the steps in order and records each in
``T/freeze_status.json`` (``{step: {ok, seconds, detail}}``), skipping steps already ok, so a
rerun continues where the last one stopped; a rerun step makes every later step run again.

  scaffold  task_scaffold vendor, the stub adapter (kernel_src/mk_adapter.py), baseline_ref/
  capture   the prefix reference (no server): pruned checkpoint, meta, cases.py, ut_manifest.json, the preflight
            (freeze_preflight.py, A4: the shortest case built twice -- weights load, native determinism; off with
            freeze_spec.preflight false / MK_FREEZE_PREFLIGHT=0), synth_ref build
  generate  cases.py (cases_vllm / cases_sglang DecoderCases), meta.json, the generated negative controls
  pin       task_scaffold pin
  smoke     unittest.py: CORRECTNESS PASS, stub timing within 0.90-1.10, receipt, noise << tol;
            the noise goes to meta.numerics.baseline_noise (Contract calibrates the layer tol with it)
  controls  verify_freeze --controls-only --record (generic + task controls)
  static    verify_freeze --static-only

``generate`` never overwrites a ``cases.py`` or a control whose first line lacks the generated
marker: a hand-written one stays. The layer's engine args come from ``capture_result.serve_cmd`` (the
serve command of the pruned checkpoint), so the rebuilt layer is configured as the one that
produced the golden; ``LayerEnv.build`` then forces eager / -O0 the same way.

Output of the GPU steps goes to ``<eval_dir>/{capture,smoke,controls}_<kind>.out``; a failed step
prints its reason and the tail of that file, and ``run`` exits 1.

Only UT-lite with ``input_source: prefix`` is supported: ``init`` refuses any other ``--ut-mode`` /
``--input-source``, and every subcommand that loads a task refuses a spec / meta whose ``ut_mode`` is not
``lite`` (``ut_mode: dump`` and server capture live in the development tree, monokernel_workflow_ut-lite).

The task's run records (design §8.2, the kernel-ut delivery step) are written when ``run`` stops: at the
end of ``static`` (the last freeze gate) with status ``frozen`` when every step is ok, or at the step that
failed with status ``failed`` (``write_run_fields``); a ``run`` that stops early without a failure (``--only``
of an earlier step) removes a previous ``run/RETURN.json`` / ``run/ut_result.json``, which would be stale:

  run/requested_kernel.json  {level: L4, op_kind: decoder_layer_monokernel, entity_kind: decoder_layer,
                              required_gpu_count: tp, target_callable: meta.candidate_bind.target,
                              source_delivery_required: false}
  run/RETURN.json            {status, required_gpu_count}
  run/ut_result.json         the judgement: every step's verdict (pin / smoke / controls / static), the task sha
                             (sha256 of meta.integrity), the manifest sha, tol, baseline noise, negative controls;
                             + excluded_step_types / excluded_cases only when spec.kf.excluded_step_types is non-empty
                             (from-kf, decode only)
  meta.json                  capabilities.multi_rank = {world_size: tp} when tp > 1 (other capabilities kept)

``required_gpu_count`` / ``capabilities.multi_rank.world_size`` are what
kernel_workflow/scripts/detect_gpu_requirement.py reads.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_here(name):
    """``scripts/<name>.py`` as a module (stdlib-only helpers; sys.path untouched), shared through sys.modules."""
    if name in sys.modules:
        return sys.modules[name]
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FR = _load_here("freeze_regime")
FP = _load_here("freeze_preflight")


STEPS = ("scaffold", "capture", "generate", "pin", "smoke", "controls", "static")
# The driver's CUDA_VISIBLE_DEVICES as it started: importing vLLM here (engine_kwargs, the prefix steps) sets it from
# HIP_VISIBLE_DEVICES on ROCm, and a GPU step's child that widens HIP_VISIBLE_DEVICES to its TP group would then see
# two conflicting device lists ("Conflicting visibility of agent-N"). Children get the original value back (_env).
_START_CUDA_VISIBLE = os.environ.get("CUDA_VISIBLE_DEVICES")
MARK = "generated by freeze_layer.py"
FLOAT_DTYPES = ("bfloat16", "float16", "float32")
SPEED_BAND = (0.90, 1.10)


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def _generated(path):
    """A file this driver may (re)write: absent, or carrying the marker in its first line."""
    if not os.path.exists(path):
        return True
    with open(path) as fh:
        return MARK in fh.readline()


def check_packages(packages):
    """Problems with a ``meta.framework.packages`` value: ``{pkg: {"dist", "version", "commit"}}`` (strings;
    ``commit`` may be '')."""
    if not isinstance(packages, dict):
        return [f"packages must be an object, not {type(packages).__name__}"]
    out = []
    for pkg, v in packages.items():
        if not isinstance(v, dict) or not v.get("version") or set(v) - {"dist", "version", "commit"} \
                or not all(isinstance(v.get(k, ""), str) for k in ("dist", "version", "commit")):
            out.append(f"packages.{pkg} must be {{dist, version, commit}} strings with a version, not {v!r}")
    return out


def detect_framework(task, fw, explicit=""):
    """fw_port A (DESIGN.md §1.1): detect the framework this image runs (``fw_detect.detect``), refuse an explicit
    ``--framework`` / ``--framework-info.name`` that disagrees with it (exit 2), and record the detection in
    ``<task>/probe/detect.json`` (not pinned, not in meta: record only). None when ``MK_FW_DETECT=off``."""
    sys.path.insert(0, HERE)
    try:
        import fw_detect as FD
    finally:
        sys.path.pop(0)
    if not FD.enabled():
        return None
    det = FD.detect()
    FD.write(os.path.join(task, "probe", "detect.json"), det)
    FD.resolve_name(explicit, (fw or {}).get("name"), det, default="")
    return det


def record_packages(fw):
    """``meta.framework`` with ``packages`` (V1: aiter / triton / torch {dist, version, commit} of the image, what
    Contract draft compares backend tables with). Given ones (``--framework-info``) are kept (checked); else
    read from this environment, but only when the installed framework is the one ``fw`` names (installed
    version == ``fw.version``): otherwise nothing is recorded and ``packages_note`` says why (never another
    image's versions). Without a recorded ``version`` (no ``--framework-info``) ``fw`` is returned as is."""
    fw = dict(fw)
    if "packages" in fw:
        probs = check_packages(fw["packages"])
        if probs:
            raise SystemExit("--framework-info: " + "; ".join(probs))
        return fw
    name, want = fw.get("name") or "vllm", fw.get("version") or ""
    if not want:
        return fw           # no framework version recorded: nothing to tie the packages to
    F = _frameworks()
    have = F._dist_version(name)
    if have != want:
        fw["packages_note"] = f"packages not recorded: the installed {name} is {have!r}, not the frozen {want!r}"
        return fw
    fw["packages"] = F.installed_packages()
    return fw


def _frameworks():
    sys.path.insert(0, HERE)
    try:
        import frameworks
    finally:
        sys.path.pop(0)
    return frameworks


# op_spec.kv keys a framework's KV-window extra adds to the vLLM ones (layer_capture_sglang.kv_window_extra).
KV_EXTRA_KEYS = {"sglang": ("k_buffer_shape", "v_buffer_shape", "page_size", "head_dim", "v_head_dim", "is_swa")}


def _split_target(target):
    mod, _, cls = target.partition(":")
    if not mod or not cls or "." in cls:
        raise SystemExit(f"--target must be <module>:<LayerClass>, got {target!r}")
    return mod, cls


# ---------------------------------------------------------------------------
# engine args / regime (needs vllm)
# ---------------------------------------------------------------------------

# vLLM internals read by engine_kwargs and by the generated skip_all_reduce control (_CONTROL_BODIES) (format: framework_reads.py; resolved in the installed vLLM by tests/test_vllm_reads.py).
VLLM_READS = {
    "vllm.engine.arg_utils": ["EngineArgs", "EngineArgs.add_cli_args", "EngineArgs.from_cli_args"],
    "vllm.utils.argparse_utils": [("FlexibleArgumentParser", "vllm.utils:FlexibleArgumentParser")],   # ImportError fallback
    "vllm.distributed.parallel_state": ["get_tp_group", "GroupCoordinator.all_reduce"],
}
_DROP_ENGINE = ("model", "served_model_name")


def engine_kwargs(argv, model):
    """EngineArgs kwargs that differ from the defaults for a ``vllm serve`` flag list (unknown
    flags such as --port are ignored). JSON-serializable values only: ``fw_vllm.engine_kwargs`` (cap ``arg_parser``)."""
    return _frameworks().shim_of("vllm").engine_kwargs(argv, model)


def deployed_regime(serve_flags, env, model, tp):
    """``fw_vllm.deployed_regime`` (with this module's ``engine_kwargs``)."""
    return _frameworks().shim_of("vllm").deployed_regime(serve_flags, env, model, tp, engine_kwargs=engine_kwargs)


# ---------------------------------------------------------------------------
# scaffold probe (fw_port A/B): probe.json next to the task, record only
# ---------------------------------------------------------------------------

PROBE_DIR, PROBE_FILE = "probe", "probe.json"
PROBE_TIMEOUT_S = 900


def probe_enabled(env=None):
    """False when ``MK_FW_PROBE`` is ``off`` / ``0`` / ``false`` / ``no`` (CPU tooling, tests)."""
    v = str((env if env is not None else os.environ).get("MK_FW_PROBE", "")).strip().lower()
    return v not in ("off", "0", "false", "no")


def probe_gate(rec, tail=""):
    """``(ok, note)`` of the scaffold step from a static probe record: NOT ok only on hard evidence that the Freeze
    cannot work here -- ``verdict.missing`` (framework names / imports the harness needs are absent) or
    ``verdict.rejected_flags`` (the launcher rejects a flag the harness injects); the note then carries the probe's
    reasons. Everything else (hazards, keyword mismatches, unknown interfaces, guarded imports, inconclusive, a probe
    that did not run) is a warning in the note; ok with nothing to say -> ''."""
    if not isinstance(rec, dict):
        return True, f"probe warning: no probe.json written ({' '.join(str(tail).split())[-300:]})"
    v = rec.get("verdict") or {}
    missing, rejected = list(v.get("missing") or []), list(v.get("rejected_flags") or [])
    reasons = "; ".join(v.get("reasons") or [])
    if missing or rejected:
        parts = [f"fw_probe: the Freeze cannot work with the installed {rec.get('framework') or 'framework'}: {reasons}"]
        if missing:
            parts.append(f"missing {missing[:8]}" + (f" (+{len(missing) - 8})" if len(missing) > 8 else ""))
        if rejected:
            parts.append(f"launcher rejects {rejected}")
        parts.append(f"see {PROBE_DIR}/{PROBE_FILE}")
        return False, "; ".join(parts)
    status = v.get("status") or "?"
    if status == "ok" and not reasons:
        return True, ""
    return True, f"probe warning ({status}): {reasons}"


# ---------------------------------------------------------------------------
# generated files
# ---------------------------------------------------------------------------

def render_stub(target, signature=None):
    mod, cls = _split_target(target)
    params, call = ("*args, **kwargs", "*args, **kwargs") if signature is None else signature
    return f'''"""Freeze-time stub candidate ({MARK}).

The overlay rebinds ``{mod}.{cls}`` to the subclass below, so the model builds ``Mk{cls}``
instances. It keeps ``__init__`` and the loaded weights and forwards straight to
``super().forward``: the two legs resolve ``target_callable`` to different code while computing
identical results. ``fusion_engineer`` replaces the body later.

``kernel_src`` is put on ``sys.path`` by the canonical locator (K2, fuse_gate.KS_LOCATE): this file's own
dir when it holds ``mk_runtime/`` (the installed or delivered kernel_src, any name, no env needed), else
``MK_TASK_DIR``/kernel_src or ../kernel_src (the overlay copies the adapter alone into ``_cand_overlay/``).
``_KS`` is also the kernel's data dir (``mk_runtime.guard.admit(self, _KS, ...)``).
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_KS = (_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py"))
       else os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))
if _KS not in sys.path:
    sys.path.insert(0, _KS)

from {mod} import {cls} as _Base  # noqa: E402


class Mk{cls}(_Base):
    """Stub: identical to native."""

    def forward(self, {params}):
        return super().forward({call})
'''


def forward_signature(layer_cls):
    """(params, call) text of ``layer_cls.forward`` when every default is a plain literal, else None."""
    import inspect
    try:
        sig = inspect.signature(layer_cls.forward)
    except (TypeError, ValueError):
        return None
    params, call = [], []
    for i, (name, p) in enumerate(sig.parameters.items()):
        if i == 0:
            continue
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.KEYWORD_ONLY, p.POSITIONAL_ONLY):
            return None
        if p.default is p.empty:
            params.append(name)
        elif p.default is None or isinstance(p.default, (bool, int, float, str)):
            params.append(f"{name}={p.default!r}")
        else:
            return None
        call.append(name)
    return ", ".join(params), ", ".join(call)


UNIT = {"bfloat16": 2.0 ** -8, "float16": 2.0 ** -11, "float32": 2.0 ** -24}
TIE_DRAWS = 200
# draws per context of the ``random`` check (meta.random_draws, read by mp_harness). A UT-lite task defaults to 8: a
# "router flip only" control (scale_attn_norm on DSv4) is seen by random only on
# some draws, so more draws = more cases, never a looser check (USER_DECISIONS D1.3). init --random-draws overrides.
RANDOM_DRAWS_LITE = 8
# the line synth_ref.py build prints when the generation ran out of time (synth_ref.TIMEOUT_TOKEN)
SYNTH_REF_TIMEOUT_TOKEN = "SYNTH_REF_TIMEOUT:"
# The only UT this port freezes (design v3 §5.3); the rest stays in the development tree.
UT_MODE, INPUT_SOURCE = "lite", "prefix"
DEV_TREE_HINT = ("this GEAK port freezes UT-lite (--ut-mode lite --input-source prefix) only; use the development "
                 "tree (monokernel_workflow_ut-lite) for ut_mode dump or a server capture")


def require_lite(rec, what):
    """Refuse a freeze_spec / meta (``what`` names it) whose ``ut_mode`` is not ``lite`` (missing = an old dump task)
    or whose ``input_source`` is set to anything but ``prefix``."""
    mode, src = (rec or {}).get("ut_mode"), (rec or {}).get("input_source")
    if mode != UT_MODE:
        raise SystemExit(f"{what}: ut_mode {mode!r}: {DEV_TREE_HINT}")
    if src is not None and src != INPUT_SOURCE:
        raise SystemExit(f"{what}: input_source {src!r}: {DEV_TREE_HINT}")


def synth_ref_timeout_line(text):
    """The last ``SYNTH_REF_TIMEOUT:`` line of a ``synth_ref.py build`` output (None: it did not run out of time)."""
    return next((ln.strip() for ln in reversed((text or "").splitlines())
                 if ln.lstrip().startswith(SYNTH_REF_TIMEOUT_TOKEN)), None)


def random_draws_for(spec):
    """meta.random_draws of a task frozen from ``spec`` (freeze_spec.json)."""
    if (spec or {}).get("random_draws"):
        return int(spec["random_draws"])
    return RANDOM_DRAWS_LITE


def _model_config(model):
    cfg = _json(os.path.join(model, "config.json"), {}) or {}
    return dict(cfg, **(cfg.get("text_config") or {}))


INT_DTYPES = ("int32", "int64", "int16")


def keeps_numerics(old, meta):
    """An earlier freeze's measured ``numerics`` stay valid only for the same tol, compare spec, IO roles
    (``meta.io``: other roles draw other inputs) and index-set declaration (``meta.index_sets``)."""
    return bool(old.get("numerics")) and old.get("tol") == meta.get("tol") \
        and old.get("compare") == meta.get("compare") and old.get("io") == meta.get("io") \
        and old.get("index_sets") == meta.get("index_sets")


def routing_table(params, module):
    """A 2-D integer parameter of the router module ``module`` ([ids, k], k < ids): an id -> experts table
    (the experts are looked up by token id, not ranked by the gate's scores), or None."""
    for name, entry in (params or {}).items():
        if not (isinstance(entry, (list, tuple)) and len(entry) >= 2 and name.rsplit(".", 1)[0] == module):
            continue
        shape = entry[0]
        if entry[1] in INT_DTYPES and len(shape) == 2 and 0 < int(shape[1]) < int(shape[0]):
            return name
    return None


def router_spec(loaded, cfg, hidden_size):
    """The layer's top-k router, from its weights (``<m>.gate.weight`` [E, H]) and the model config, or None.
    None too when the router picks its experts from an id -> experts table (``routing_table``): no score
    ranking, so there is no near tie to handle (an exchange of the k-th / (k+1)-th score would not reach
    the expert choice)."""
    params = loaded.get("params") or {}
    topk = cfg.get("num_experts_per_tok") or cfg.get("moe_topk") or cfg.get("top_k")
    for name, entry in params.items():
        shape = entry[0]        # [shape, dtype] or [shape, dtype, stride] (layer_capture.dump_layer_weights)
        if not name.endswith(".gate.weight") or len(shape) != 2 or shape[1] != hidden_size or not topk:
            continue
        module = name[:-len(".weight")]
        if routing_table(params, module):
            return None
        parent = module.rsplit(".", 1)[0]
        bias = next((b for b in (f"{module}.e_score_correction_bias", f"{parent}.experts.e_score_correction_bias")
                     if b in params), None)
        if int(topk) >= int(shape[0]):
            return None
        return {"module": module, "input_boundary": parent, "topk": int(topk), "bias": bias,
                "scoring": cfg.get("scoring_func") or "softmax",
                "n_group": int(cfg.get("n_group") or cfg.get("num_expert_group") or 0),
                "topk_group": int(cfg.get("topk_group") or 0)}
    return None


def tie_threshold(task, router, steps, draws=TIE_DRAWS):
    """2 x the 99.9th percentile, over ``draws`` draws per captured step, of how far one unit of noise on
    the router input (the gate input's own rounding) moves the k-th / (k+1)-th gap; max over steps.
    None when the router input was not captured."""
    import torch
    sys.path.insert(0, HERE)
    try:
        import contract_stage
        import layer_compare
    finally:
        sys.path.pop(0)
    S = contract_stage.Session(task)
    w = S.w(0, f"{router['module']}.weight").double()
    bias = S.w(0, router["bias"]) if router.get("bias") else None
    kw = dict(topk=router["topk"], scoring=router["scoring"], bias=bias, n_group=router["n_group"],
              topk_group=router["topk_group"])
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for i in range(len(steps)):
        calls = (steps[i].get("boundaries") or {}).get(router["input_boundary"])
        if not calls:
            return None
        x = calls[0]["args"][0]
        unit = UNIT.get(str(x.dtype).replace("torch.", ""), 2.0 ** -8)
        x = x.double().reshape(-1, x.shape[-1])
        gap0 = layer_compare.router_gaps(x @ w.t(), **kw)
        moved = torch.stack([(layer_compare.router_gaps(
            (x * (1 + unit * torch.randn(x.shape, generator=g, dtype=torch.float64))) @ w.t(), **kw) - gap0).abs()
            for _ in range(draws)])
        worst = max(worst, float(moved.quantile(0.999, dim=0).max()))
    return 2 * worst


def _forward_names(layer_cls):
    import inspect
    try:
        return [n for n in inspect.signature(layer_cls.forward).parameters][1:]
    except (TypeError, ValueError):
        return None


def compare_spec(task, layer_cls, steps, loaded, cfg, names=None):
    """``meta.compare`` for a decoder layer called as (..., hidden_states, residual) that returns two
    tensors shaped like hidden_states (see layer_compare.py); else, for a layer whose every output is a
    carried stream (``io_roles``), the form ``carried`` (``carried_spec``); else None. ``names``: the
    parameter names of the recorded call when they are not those of ``layer_cls.forward`` (an SGLang
    capture records the normalized call ``(positions, hidden_states, residual)``, see layer_capture_sglang.py)."""
    names = list(names) if names is not None else _forward_names(layer_cls)
    if names is None:
        return None
    if "hidden_states" in names and "residual" in names:      # the classic IO: exactly the old rule
        spec = _decoder_residual_spec(task, names, steps, loaded, cfg)
        if spec is not None:
            return spec
        # (D2) a layer called with hidden_states / residual that does not return the classic two tensors -- a
        # hyper-connection (mHC) decoder layer (positions, hidden_states, residual, post, comb) returns four carried
        # streams -- was left without a compare form (no router near-tie handling: a near-tie random draw failed
        # every kernel whose router input differs from the native one by a rounding); its IO is the carried form's
    return carried_spec(task, names, steps, loaded, cfg)


def _decoder_residual_spec(task, names, steps, loaded, cfg):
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
    router = router_spec(loaded, cfg, int(hidden.shape[-1]))
    if router:
        spec["router"] = _with_tie(task, router, steps)
    return spec


def _with_tie(task, router, steps):
    tie = tie_threshold(task, router, steps)
    router["tie_rel"] = tie or 0.0
    router["tie_from"] = (f"2 x p99.9 over {TIE_DRAWS} draws per captured step of |gap change| under one unit of "
                          "noise on the router input" if tie is not None else
                          f"router input boundary {router['input_boundary']!r} not captured: no tie handling")
    return router


# -- IO roles and the ``carried`` compare form (layers whose IO is not (positions, hidden, residual)) --------

INC_MAX = 0.5       # an output is judged on its increment when median rms(out - base) / rms(out) is below this
SUM_RTOL = 1e-4     # an arg whose sums along a dim are this close to one constant in every step stays normalised
RESAMPLE_SIGMA = 0.1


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


def _param_values(step, names):
    """The value of every forward parameter in a captured step (positional, else keyword, else None)."""
    a, kw = list(step.get("args") or []), step.get("kwargs") or {}
    return [a[i] if i < len(a) else kw.get(n) for i, n in enumerate(names)]


def _step_seq_lens(extra):
    """[seq_len] of a step: the step's ``seq_lens`` (several caches), else the cache records' kv_window."""
    ex = extra or {}
    sl = ex.get("seq_lens")
    if sl is not None:
        return [int(x) for x in (sl.tolist() if hasattr(sl, "tolist") else sl)]
    ents = ex.get("kv_caches") if isinstance(ex.get("kv_caches"), list) else None
    kws = ((ents[0] or {}).get("kv_window") if ents else ex.get("kv_window")) or []
    return [int(k["seq_len"]) for k in kws if isinstance(k, dict) and "seq_len" in k]


def _same(a, b):
    import torch
    return torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype and \
        bool(torch.equal(a, b))


def _rel(x, base):
    """rms(x - base) / rms(x) in float64."""
    x, base = x.double(), base.double()
    return float((x - base).pow(2).mean().sqrt() / x.pow(2).mean().sqrt().clamp_min(1e-30))


def _median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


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


def _base_value(step, names, base):
    if "arg" in base:
        return _param_values(step, names)[base["arg"]]
    return _flat(((step.get("boundaries") or {}).get(base["module"]) or [])[base["call"]].get("out"))[base["out"]]


def carried_spec(task, names, steps, loaded, cfg):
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
    The ratios are recorded per output. None when the IO is not of this kind."""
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
        router = router_spec(loaded, cfg, h)
        if not router:
            continue
        calls = (steps[0].get("boundaries") or {}).get(router["input_boundary"]) or []
        if calls and _same(_flat(calls[0].get("out"))[0] if _flat(calls[0].get("out")) else None,
                           _flat(steps[0].get("out"))[k]):
            spec["branch"] = k
            spec["router"] = _with_tie(task, router, steps)
            break
    return spec


def _served_prefix():
    sys.path.insert(0, HERE)
    try:
        import served_prefix as SP
    finally:
        sys.path.pop(0)
    return SP


def resolve_prefix(spec, explicit=""):
    """``(prefix, source, evidence)`` of the spec's layer at init: ``explicit`` (``--prefix``) as given, else inferred
    from the checkpoint's weight names and the framework's name mapping (``served_prefix.infer``). A checkpoint whose
    weight names cannot be read leaves ``("", "unresolved", why)``: ``layer_prefix`` infers again at capture time and
    fails there (``LAYER_PREFIX_UNRESOLVED:``). Any other failure raises ``served_prefix.PrefixUnresolved``."""
    SP = _served_prefix()
    if explicit:
        return explicit, SP.EXPLICIT, "--prefix"
    fw = str((spec.get("framework") or {}).get("name") or "vllm")
    try:
        r = SP.infer(spec["model"], spec["index"], fw)
    except SP.PrefixUnresolved as exc:
        if exc.no_names:
            return "", "unresolved", exc.why
        raise
    return r["prefix"], r["source"], r["evidence"]


def served_facts_prefix(task, index):
    """The served prefix the lite capture's vehicle recorded for layer ``index`` (``facts/prefix_rank*.json``
    ``prefix``: the constructor prefix its KV-cache registry names carry, ``prefix_live.constructor_prefix``), one
    on every rank that has one; None when there is none (no facts, SGLang's facts, a vehicle prefix that is only the
    module path: ``prefix_registered`` false) or the ranks disagree."""
    found = set()
    d = os.path.join(task or "", "facts")
    files = sorted(f for f in os.listdir(d) if re.fullmatch(r"prefix_rank\d+\.json", f)) if task and os.path.isdir(d) else []
    for f in files:
        info = _json(os.path.join(d, f), {})
        if not isinstance(info, dict):
            continue
        p = info.get("prefix")
        if not isinstance(p, str) or not p or info.get("prefix_registered") is False:
            continue
        if info.get("index") is not None and int(info["index"]) != int(index):
            continue
        found.add(p)
    return found.pop() if len(found) == 1 else None


def layer_prefix(spec, capture_result=None, task=None, notes=None):
    """The layer's module path in the served model (``cases.py``'s prefix). ``spec["prefix"]``: as ``init`` /
    ``from-kf`` resolved it (``spec["prefix_source"]``: explicit ``--prefix``, the KF pack's field, the checkpoint's
    names through the architecture's ``hf_to_vllm_mapper``, SGLang's default). An explicit one wins. Otherwise what
    the capture recorded is the served model's own name for the layer and wins over an inferred one: the KV cache
    names (``<...>layers.<index>``, one prefix on every rank; multi-cache layers) or the vehicle's constructor prefix
    in ``task``'s ``facts/prefix_rank*.json`` (``served_facts_prefix``); a replacement is appended to ``notes``. A
    spec without a prefix and nothing recorded (the lite capture step, an old spec) is inferred now
    (``served_prefix.infer``). No silent fallback: anything unresolved raises ``served_prefix.PrefixUnresolved``
    (``LAYER_PREFIX_UNRESOLVED: ...``, pass ``--prefix``)."""
    SP = _served_prefix()
    idx = int(spec["index"])
    pat = SP.layer_re(idx)
    found = set()
    for rank in (capture_result or {}).get("ranks") or []:
        for kv in rank.get("kv_caches") or []:
            m = pat.match(str(kv.get("key") or ""))
            if m:
                found.add(m.group(1))
    recorded, how = (found.pop(), "the capture's KV cache names") if len(found) == 1 else (None, "")
    if recorded is None and task:
        recorded, how = served_facts_prefix(task, idx), "the capture vehicle's constructor prefix (facts)"
    prefix, source = spec.get("prefix") or "", spec.get("prefix_source") or ""
    if prefix and source in ("", SP.EXPLICIT):      # explicit --prefix (or a spec from before prefix_source)
        return prefix
    if recorded:                                     # the served model's own name for the layer
        if prefix and recorded != prefix and notes is not None:
            notes.append(f"prefix {recorded} from {how} replaces the {source or 'inferred'} prefix {prefix} of "
                         f"freeze_spec.json")
        return recorded
    if not prefix:
        fw = str((spec.get("framework") or {}).get("name") or "vllm")
        prefix = SP.infer(spec.get("model") or "", idx, fw)["prefix"]
    return prefix


def render_cases(spec, cases_module="cases_vllm"):
    cfg = {"target": spec["target"], "prefix": spec["prefix"], "contexts": spec["contexts"],
           "widths": spec["widths"]}
    if spec.get("spec_k"):     # a verify task only: every decode task's cases.py is byte-identical to before
        cfg["verify"] = {"k": int(spec["spec_k"]), "reqs": [int(r) for r in spec.get("verify_reqs") or []]}
    return f'''"""Layer task cases for {spec["kind"]} ({MARK}).

Every hook is {cases_module}.DecoderCases (vendored, pinned): the layer runs with the args it was
captured with, on a compact KV cache seeded from the captured pages; see that class for which
steps make which case. Hand-write this file instead when the layer does not fit it.
"""

import importlib.util
import os

_D = os.path.dirname(os.path.abspath(__file__))
_S = importlib.util.spec_from_file_location("{cases_module}", os.path.join(_D, "{cases_module}.py"))
cv = importlib.util.module_from_spec(_S)
_S.loader.exec_module(cv)

SPEC = {json.dumps(cfg)}
_C = cv.DecoderCases(_D, **SPEC)


def setup(h, meta, rank, world):
    _C.setup(h, meta, rank, world)


def teardown():
    _C.teardown()


def call(args):
    return _C.call(args)


def compare_call(args):
    return _C.compare_call(args)


def capture_context():
    return _C.capture_context()


def eager_cases(h, meta):
    return _C.eager_cases(h, meta)


def sequence_cases(h, meta):
    return _C.sequence_cases(h, meta)


def kv_write_cases(h, meta):
    return _C.kv_write_cases(h, meta)


def kv_written(args):
    return _C.kv_written(args)


def kv_format():
    return _C.kv_format()


def timing_cases(h, meta):
    return _C.timing_cases(h, meta)


def random_shapes(h, meta):
    return _C.random_shapes(h, meta)


def independence_pair(h, meta):
    return _C.independence_pair(h, meta)


def replay(h, meta):
    return _C.replay(h, meta)


def informative(out, with_alt=True):
    return _C.informative(out, with_alt)


def screen_note():
    return _C.screen_note()


def replay_draws_spec(h, meta):
    return _C.replay_draws_spec(h, meta)


def set_draw_seeds(replay=None):
    _C.set_draw_seeds(replay)
'''


_CONTROL_BODIES = {
    "skip_all_reduce": '''    from vllm.distributed import parallel_state as ps
    g = ps.get_tp_group()
    had = "all_reduce" in g.__dict__
    orig = g.__dict__.get("all_reduce")
    g.all_reduce = lambda x, *a, **k: x
    try:
        yield
    finally:
        if had:
            g.all_reduce = orig
        else:
            del g.all_reduce
''',
    "scale": '''    t = _get(layer, PATH).data
    saved = t.clone()
    t.mul_(FACTOR)
    try:
        yield
    finally:
        t.copy_(saved)
''',
    "zero": '''    t = _get(layer, PATH).data
    saved = t.clone()
    t.zero_()
    try:
        yield
    finally:
        t.copy_(saved)
''',
    "roll_rows": '''    t = _get(layer, PATH).data
    if t.element_size() == 1:
        t = t.view(torch.uint8)
    saved = t.clone()
    t.copy_(torch.roll(saved, shifts=1, dims=0))
    try:
        yield
    finally:
        t.copy_(saved)
''',
    "flag_off": '''    mod, _, attr = PATH.rpartition(".")
    obj = _get(layer, mod) if mod else layer
    saved = getattr(obj, attr)
    setattr(obj, attr, False)
    try:
        yield
    finally:
        setattr(obj, attr, saved)
''',
    "kv_scale": '''    attn = _get(layer, PATH)
    t = attn._v_scale.data
    saved, saved_f = t.clone(), getattr(attn, "_v_scale_float", None)
    t.mul_(FACTOR)
    if saved_f is not None:
        attn._v_scale_float = saved_f * FACTOR
    try:
        yield
    finally:
        t.copy_(saved)
        if saved_f is not None:
            attn._v_scale_float = saved_f
''',
}


def render_control(target, name, kind, bug, path="", factor=1.5, bodies=None):
    """``bodies``: the framework's overrides of ``_CONTROL_BODIES`` (frameworks.Framework.control_bodies)."""
    mod, cls = _split_target(target)
    body = dict(_CONTROL_BODIES, **(bodies or {}))[kind]
    body = body.replace("PATH", repr(path)).replace("FACTOR", repr(float(factor)))
    return f'''"""Negative control {name} ({MARK}): {bug}.

The stub adapter with one thing broken while the layer's forward runs; under CUDA-graph capture
the break and its undo are captured with the layer, so graph replay runs it too.
"""

import contextlib

import torch  # noqa: F401

from {mod} import {cls} as _Base


def _get(obj, path):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


@contextlib.contextmanager
def _bug(layer):
{body}

class Mk{cls}(_Base):
    def forward(self, *args, **kwargs):
        with _bug(self):
            return super().forward(*args, **kwargs)
'''


def plan_controls(loaded, kv_cache_dtype, tp, graph, max_norms=2, v_scale_suffixes=("._v_scale",),
                  value_aliases_key=False):
    """Generic negative controls for a decoder layer, chosen from what it holds (``loaded``:
    layer_weights/rank0.json) and the deployed ``--kv-cache-dtype`` (the captured cache tensor is
    uint8 for every fp8 format, so the capture cannot tell).
    Returns {name: {kind, path, factor, checks, bug}}. The KV-write skip, an output scale, a
    one-rank error and a stale output are verify_freeze's own generic controls and not repeated."""
    checks = ["eager", "random", "sequence"] + (["graph_replay"] if graph else [])
    params = loaded.get("params") or {}
    buffers = loaded.get("buffers") or []
    fl = {n: v for n, v in params.items() if isinstance(v, (list, tuple)) and len(v) in (2, 3) and v[1] in FLOAT_DTYPES}
    out = {}
    if int(tp) > 1:
        out["skip_all_reduce"] = {"kind": "skip_all_reduce", "bug": "tensor-parallel all-reduce replaced by "
                                  "identity, each rank keeps its partial sum"}
    norms = [n for n in fl if re.fullmatch(r"[^.]*norm[^.]*\.weight", n)]
    norms.sort(key=lambda n: (0 if n.startswith("input") else 1 if "post_attention" in n else 2, n))
    for n in norms[:max_norms]:
        mod = n.rsplit(".", 1)[0]
        out[f"scale_{mod}"] = {"kind": "scale", "path": n, "factor": 1.5,
                               "bug": f"{n} scaled by 1.5 during forward"}
    routers = [n for n in fl if re.search(r"(^|\.)(gate|router)\.weight$", n) and len(fl[n][0]) == 2
               and int(fl[n][0][0]) > 1]
    if routers:
        n = sorted(routers, key=len)[0]
        table = routing_table(params, n.rsplit(".", 1)[0])
        if table:   # experts looked up by token id: the gate's rows only weight them
            out["wrong_experts"] = {"kind": "roll_rows", "path": table,
                                    "bug": f"{table} (id -> experts table) rows rolled by one, each token id "
                                           "routed to the experts of the id before it"}
        else:
            out["wrong_experts"] = {"kind": "roll_rows", "path": n,
                                    "bug": f"{n} rows rolled by one, each token routed to a shifted expert set"}
    sinks = [n for n in fl if "sink" in n.lower()]
    if sinks:
        n = sorted(sinks, key=len)[0]
        out["drop_attention_sink"] = {"kind": "zero", "path": n,
                                      "bug": f"{n} zeroed during forward, the sink term drops out of the softmax"}
    vs = [b for b in buffers if any(b.endswith(sfx) for sfx in v_scale_suffixes)]
    if not vs:      # a framework that keeps the scale as a parameter or a plain tensor attribute
        vs = [n for n in list(params) + list(loaded.get("attrs") or {}) if any(n.endswith(sfx) for sfx in v_scale_suffixes)]
    if "fp8" in str(kv_cache_dtype or "") and vs:
        attn, leaf = sorted(vs, key=len)[0].rsplit(".", 1)
        if not value_aliases_key:
            out["wrong_v_scale"] = {"kind": "kv_scale", "path": attn, "factor": 1.5,
                                    "bug": f"{attn}.{leaf} (fp8 KV value dequant scale) scaled by 1.5"}
        else:
            # value_aliases_key: the captured V buffer is a view of the K buffer (an MLA latent cache: V is the
            # first kv_lora_rank channels of the K latent). The backend may dequantize the latent with k_scale, with
            # v_scale or with no scale at all (SGLang's Triton DSA decode reads it unscaled), so breaking one scale
            # attribute can change nothing. The same intent -- the fp8 KV read back with a wrong dequant scale -- is
            # kept by scaling the cache as the attention reads it (framework body ``kv_read_scale``).
            out["wrong_kv_dequant_scale"] = {
                "kind": "kv_read_scale", "path": attn, "factor": 1.5,
                "bug": f"{attn}'s fp8 KV latent (V aliases K) read back by the attention scaled by 1.5: a wrong "
                       "fp8 KV dequant scale, whichever scale attribute the backend uses"}
    for v in out.values():
        v["checks"] = list(checks)
    return out


def fused_ar_layer(ref):
    """Whether the captured SGLang layer is a DSA (sparse-attention) layer, whose decoder layer reduces through the
    fused all-reduce + RMSNorm entry points (``skip_all_reduce_fused``): its attention backend, recorded by the
    capture (``extra.attn_backend``), is SGLang's DeepSeek sparse-attention backend."""
    for st in (ref or {}).get("steps") or []:
        name = str(((st or {}).get("extra") or {}).get("attn_backend") or "")
        if "SparseAttn" in name or name.lower().startswith("dsa"):
            return True
    return False


def sglang_controls(ref):
    """SGLang-only controls. ``wrong_value_scale``: SGLang folds ``attention_value_scale`` into o_proj at load
    (``self_attn.v_scale_folded``) and keeps V unscaled in the KV cache; turning the flag off during the
    forward scales V again before it is written (the vLLM task's hand-written wrong_value_scale: a KV-write
    perturbation, seen where every V the layer reads was written by the layer, i.e. the sequence check)."""
    flags = (ref.get("framework") or {}).get("layer_flags") or {}
    out = {}
    if flags.get("self_attn.v_scale_folded") is True:
        out["wrong_value_scale"] = {
            "kind": "flag_off", "path": "self_attn.v_scale_folded", "checks": ["sequence"],
            "bug": "self_attn.v_scale_folded turned off during forward: V is multiplied by attention_value_scale "
                   "before the KV write although o_proj already holds it (V scaled twice). A KV-write perturbation: "
                   "eager/random/graph_replay read captured pages with only the current token wrong, below tol at "
                   "long context; the sequence check reads V the layer wrote itself"}
    return out


def write_controls(task, target, impl_module, plan, bodies=None):
    root = os.path.join(task, "controls")
    os.makedirs(root, exist_ok=True)
    specs_path = os.path.join(root, "controls.json")
    specs = _json(specs_path, {}) or {}
    written, kept = [], []
    for name, c in plan.items():
        f = os.path.join(root, name, f"{impl_module}.py")
        if not _generated(f):
            kept.append(name)
            continue
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "w") as fh:
            fh.write(render_control(target, name, c["kind"], c["bug"], c.get("path", ""), c.get("factor", 1.5),
                                    bodies=bodies))
        specs[name] = {"checks": c["checks"], "bug": c["bug"]}
        written.append(name)
    _write_json(specs_path, specs)
    return written, kept


# ---------------------------------------------------------------------------
# smoke verdict
# ---------------------------------------------------------------------------

def baseline_noise(text):
    m = re.search(r"^BASELINE_NOISE: (\{.*\})$", text, re.M)
    return json.loads(m.group(1)) if m else None


def harness_has_timing_mode(task):
    """The task's vendored mp_harness.py takes ``--timing-mode`` (S1)."""
    try:
        with open(os.path.join(task, "mp_harness.py")) as fh:
            return '"--timing-mode"' in fh.read()
    except OSError:
        return False


def smoke_verdict(text, tol, regime=None):
    """(ok, why) for the stub-vs-native unittest output. ``regime`` (the freeze spec: serve_flags, env, framework):
    a BASELINE_NOISE failure gets a ``BASELINE_NOISE_HINT:`` line (its own line, after the reasons) naming the
    deterministic-regime steps that regime has not applied, in the order to try them (``freeze_regime.noise_hint``)."""
    why, noisy = [], False
    if "CORRECTNESS: PASS" not in text:
        m = re.search(r"^(UT_HARNESS_INCOMPLETE\S*: .*)$", text, re.M)
        why.append(m.group(1) if m else "no 'CORRECTNESS: PASS'")
    cases = re.findall(r"^case (\S+): .*?speedup=(\S+)(.*)$", text, re.M)
    if not cases:
        why.append("no 'case ...' timing lines")
    for sig, sp, rest in cases:
        try:
            spf = float(sp)
        except ValueError:
            spf = None
        if spf is not None and SPEED_BAND[0] <= spf <= SPEED_BAND[1]:
            continue
        # S1: the harness (--timing-mode stub) labels a measurement it could not trust under interference
        # "timing=contended"; it fails the same, as its own category.
        if re.search(r"\btiming=contended\b", rest):
            m = re.search(r"\bpair_ratios=(\[[^\]]*\])", rest)
            why.append(f"case {sig}: timing contended: stub speedup {sp} outside {SPEED_BAND} with interference on the "
                       f"GPUs / host (pair ratios {m.group(1) if m else '?'}; rerun --from smoke when the box is quieter)")
        else:
            why.append(f"case {sig}: stub speedup {sp} outside {SPEED_BAND} (noisy GPU? rerun --from smoke)")
    m = re.search(r"^GEAK_TIMING_RECEIPT: (\{.*\})$", text, re.M)
    rec = json.loads(m.group(1)) if m else None
    if not rec or rec.get("all_primed") is not True:
        why.append("GEAK_TIMING_RECEIPT missing or all_primed is not true")
    noise = baseline_noise(text)
    err = (noise or {}).get("max_rel_err")
    if not isinstance(err, (int, float)):
        why.append("BASELINE_NOISE missing or without max_rel_err")
    elif err > float(tol) / 10:
        why.append(f"BASELINE_NOISE max_rel_err {err} is not well below tol {tol}: the native path is nondeterministic")
        noisy = True
    out = "; ".join(why)
    if noisy:
        reg = regime or {}
        fw = (reg.get("framework") or {}).get("name") if isinstance(reg.get("framework"), dict) else reg.get("framework")
        out += "\n" + FR.noise_hint(reg.get("serve_flags") or [], reg.get("env") or {}, fw or "vllm")
    return not why, out


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------


KV_CACHE_FIELDS = ("key", "path", "cls", "status", "kv_cache_shape", "kv_cache_dtype", "block_size", "tokens_per_entry",
                   "entries_per_block", "kv_block_dim", "window", "spec")


def _layer_capture():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_fl_layer_capture", os.path.join(HERE, "layer_capture.py"))
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)
    return lc


def index_sets_spec(ref):
    """meta.index_sets / op_spec.index_sets: the unordered index sets the capture canonicalised
    (``layer_capture.index_set_declaration``: {buffer: {rule, writers, width}}); None when there are none."""
    return _layer_capture().index_set_declaration(ref) or None


def _topk_out():
    """scripts/topk_out.py (U3: a layer's own returned top-k), by path."""
    import importlib.util
    m = sys.modules.get("_fl_topk_out")
    if m is None:
        spec = importlib.util.spec_from_file_location("_fl_topk_out", os.path.join(HERE, "topk_out.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["_fl_topk_out"] = m
        spec.loader.exec_module(m)
    return m


def takes_prev_topk(layer_cls):
    """Whether an SGLang decoder layer's ``forward`` declares ``prev_topk_indices`` (DSA index-top-k sharing): such a
    layer may return its own top-k for the next layers, so its task uses the top-k harness (``topk_out.HARNESS``).
    Capability probe on the signature (``layer_capture_sglang.forward_param_names``)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_fl_lcs_names", os.path.join(HERE, "layer_capture_sglang.py"))
    try:
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        names = m.forward_param_names(layer_cls) or []
    except Exception:  # noqa: BLE001  (no SGLang recorder here: the signature itself)
        names = _forward_names(layer_cls) or []
    return "prev_topk_indices" in names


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


def topk_io_of(task, meta=None):
    """(prev_topk_in, topk_out kind) of a frozen task: ``meta.topk_io`` when the top-k harness wrote it, else from
    ``meta.compare.topk_out`` (own) and the capture's call names (``facts/layer.json``: a ``prev_topk_indices`` input;
    a layer frozen before U3 with that input and no declaration handed it on: passthrough)."""
    meta = meta if meta is not None else (_json(os.path.join(task, "meta.json"), {}) or {})
    io = meta.get("topk_io") if isinstance(meta.get("topk_io"), dict) else None
    if io is not None:
        return bool(io.get("prev_topk_in")), io.get("topk_out")
    names = (_json(os.path.join(task, "facts", "layer.json"), {}) or {}).get("call_names") or []
    prev = "prev_topk_indices" in names
    if _topk_out().declared(meta):
        return prev, "own"
    return prev, ("passthrough" if prev else None)


def topk_handoff_problems(kinds):
    """``(problems, notes)`` of the top-k handoff between collected kinds (U3). ``kinds``: {kind: (task, meta)}. A
    kind whose layers read ``prev_topk_indices`` gets it from the nearest earlier layer that is not a passthrough
    (the producer). A producer in a collected kind must return its own top-k AND have it judged
    (``meta.compare.topk_out``); a producer that is not collected stays native (noted)."""
    T = _topk_out()
    of_index, info = {}, {}
    for kind, (task, meta) in kinds.items():
        prev, out = topk_io_of(task, meta)
        info[kind] = (prev, out, bool(T.declared(meta)))
        for i in meta.get("layer_indices") or []:
            of_index[int(i)] = kind
    problems, notes = [], []
    for kind, (task, meta) in kinds.items():
        if not info[kind][0]:
            continue
        for j in sorted(int(x) for x in meta.get("layer_indices") or []):
            i = j - 1
            while i >= 0 and i in of_index and info[of_index[i]][1] == "passthrough":
                i -= 1
            if i < 0:
                problems.append(f"{kind}: layer {j} reads prev_topk_indices but no earlier layer produces it")
                continue
            p = of_index.get(i)
            if p is None:
                notes.append(f"{kind}: layer {j} reads prev_topk_indices produced by layer {i}, which no collected kind "
                             "covers (it stays native)")
                continue
            prev, out, decl = info[p]
            if out == "own" and decl:
                continue
            if out == "own":
                problems.append(f"{kind}: layer {j} reads the top-k layer {i} ({p}) returns, but {p} has no "
                                "meta.compare.topk_out: that top-k is not judged by its UT")
            else:
                problems.append(f"{kind}: layer {j} reads prev_topk_indices from layer {i} ({p}), whose task records "
                                f"top-k kind {out!r}, not its own judged top-k")
    return sorted(set(problems)), sorted(set(notes))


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
    if T.HARNESS not in src:
        return (f"the layer returns its own top-k but cases.py does not load {T.HARNESS}: the self-produced top-k "
                "would be unchecked; refused")
    return None


def write_topk_controls(task, target, impl_module, graph):
    """The post-forward controls of a layer's own returned top-k (``topk_out.CONTROLS``: corrupt / drop / unsort the
    returned top-k after the layer ran; must fail every check), generated like ``write_controls`` (a hand-written
    file is kept)."""
    T = _topk_out()
    root = os.path.join(task, "controls")
    os.makedirs(root, exist_ok=True)
    specs_path = os.path.join(root, "controls.json")
    specs = _json(specs_path, {}) or {}
    checks = ["eager", "random", "sequence"] + (["graph_replay"] if graph else [])
    written, kept = [], []
    for name in T.CONTROLS:
        f = os.path.join(root, name, f"{impl_module}.py")
        if not _generated(f):
            kept.append(name)
            continue
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "w") as fh:
            fh.write(T.render_control(name, target, MARK))
        specs[name] = {"checks": list(checks), "bug": T.control_bug(name)}
        written.append(name)
    _write_json(specs_path, specs)
    return written, kept


def _kv_caches_spec(extra):
    """op_spec.kv_caches: one geometry record per KV cache when the capture recorded several (None for
    a single-cache layer, whose op_spec.kv stays the legacy dict)."""
    lc = _layer_capture()
    if not lc.is_multi_cache(extra):
        return None
    return [{k: e.get(k) for k in KV_CACHE_FIELDS} for e in lc.kv_entries(extra)]


class Driver:
    def __init__(self, task):
        self.task = os.path.abspath(task)
        self.spec = _json(os.path.join(self.task, "freeze_spec.json"))
        if not self.spec:
            raise SystemExit(f"{self.task}/freeze_spec.json missing: run `freeze_layer.py init` first")
        self.status_path = os.path.join(self.task, "freeze_status.json")
        self.status = _json(self.status_path, {}) or {}
        self.eval_dir = os.path.dirname(os.path.dirname(self.task))
        self.kind = self.spec["kind"]
        # UT-lite prefix only (init --ut-mode lite): the capture slot runs the in-process truncated model (prefix_live)
        require_lite(dict(self.spec, input_source=self.spec.get("input_source") or "capture"),
                     f"{self.task}/freeze_spec.json")
        self.fw = _frameworks().of(spec=self.spec)

    # -- plumbing ------------------------------------------------------------------------------

    def _env(self):
        env = dict(os.environ)
        env.update({k: str(v) for k, v in (self.spec.get("env") or {}).items()})
        # A1: a caller-set $MK_SYNTH_REF_TIMEOUT wins over spec.env (the SYNTH_REF_TIMEOUT: line tells users to export it)
        if (os.environ.get("MK_SYNTH_REF_TIMEOUT") or "").strip():
            env["MK_SYNTH_REF_TIMEOUT"] = os.environ["MK_SYNTH_REF_TIMEOUT"]
        # A re-freeze may run on other GPUs than the first freeze: the environment wins, as in verify_freeze.
        env["MK_TP_GROUPS"] = os.environ.get("MK_TP_GROUPS") or self.spec["tp_groups"]
        env.setdefault("GEAK_GPU_POOL_WAIT", "3600")
        if _START_CUDA_VISIBLE is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = _START_CUDA_VISIBLE
        return env

    def _locked(self, cmd, group):
        lock = [os.environ.get("GPU_LOCK") or self.spec["gpu_lock"]]
        pre = ["bash"] + lock + [str(os.environ.get("GPU_POOL") or self.spec["gpu_pool"])]
        if group:
            pre += [sys.executable, os.environ.get("TP_GROUP_LOCK") or os.path.join(HERE, "tp_group_lock.py"),
                    "--tp", str(self.spec["tp"]), "--"]
        return pre + cmd

    def _run(self, cmd, out_name, cwd=None, lock_tries=1, env=None):
        """Run ``cmd`` into ``<eval>/<out_name>_<kind>.out``. With ``lock_tries`` > 1 (a command behind
        gpu_lock), a run whose lock wait timed out (``lock_timed_out``) is run again, up to that many times;
        the .out file keeps every attempt."""
        out = os.path.join(self.eval_dir, f"{out_name}_{self.kind}.out")
        with open(out, "w") as fh:
            for attempt in range(1, max(1, lock_tries) + 1):
                start = fh.tell()
                fh.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
                fh.flush()
                r = subprocess.run(cmd, cwd=cwd or self.task, env=dict(self._env(), **(env or {})), stdout=fh,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                fh.flush()
                with open(out, errors="replace") as rf:
                    rf.seek(start)
                    last = rf.read()
                if attempt >= lock_tries or not lock_timed_out(r.returncode, last):
                    break
                fh.write(f"[freeze_layer] GPU lock wait timed out (no verdict): attempt {attempt + 1}/{lock_tries}\n")
        with open(out, errors="replace") as fh:
            text = fh.read()
        return r.returncode, text, out

    @staticmethod
    def _tail(text, n=40):
        return "\n".join(text.splitlines()[-n:])

    # -- steps ---------------------------------------------------------------------------------

    def step_scaffold(self):
        cmd = [sys.executable, os.path.join(HERE, "task_scaffold.py"), "vendor", "--task", self.task]
        if self.fw.name != "vllm":
            cmd += ["--framework", self.fw.name]
        cmd += ["--ut-mode", "lite", "--input-source", "prefix"]
        topk = self._decide_topk_harness()
        if topk:
            cmd += ["--topk-harness"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            return False, f"task_scaffold vendor failed: {r.stderr[-2000:]}"
        mod, cls = _split_target(self.spec["target"])
        import importlib.util
        src = importlib.util.find_spec(mod).origin
        ref = os.path.join(self.task, "baseline_ref")
        os.makedirs(ref, exist_ok=True)
        shutil.copyfile(src, os.path.join(ref, os.path.basename(src) + ".orig"))
        stub = os.path.join(self.task, "kernel_src", "mk_adapter.py")
        if _generated(stub):
            import importlib
            sig = forward_signature(getattr(importlib.import_module(mod), cls))
            os.makedirs(os.path.dirname(stub), exist_ok=True)
            with open(stub, "w") as fh:
                fh.write(render_stub(self.spec["target"], sig))
        ok, note = self._probe()
        detail = f"vendored; baseline_ref/{os.path.basename(src)}.orig; stub {'generated' if _generated(stub) else 'kept'}"
        if topk:
            detail += f"; layer harness {topk} (forward takes prev_topk_indices: its own returned top-k is judged)"
        if not ok:
            return False, note
        return True, detail + (f"; {note}" if note else "")

    def _decide_topk_harness(self):
        """``topk_out.HARNESS`` for an SGLang layer whose forward declares ``prev_topk_indices`` (``takes_prev_topk``)
        AND whose layers return their own top-k by the model config (``returns_own_topk``; unresolved: the harness, the
        safe side), else None (every other task, a passthrough or a top-k-less DSA layer of the same class included:
        the framework's harness, as before -- its artefacts are those of a freeze before U3). A layer that returns
        its own top-k under the framework's harness is refused at capture (TOPK_OUT) and at generate
        (``unchecked_topk``), never let through."""
        if self.fw.name != "sglang":
            return None
        import importlib
        mod, cls = _split_target(self.spec["target"])
        if not takes_prev_topk(getattr(importlib.import_module(mod), cls)):
            return None
        idx = self.spec.get("layer_indices") or [self.spec["index"]]
        own = returns_own_topk(_model_config(self.spec["model"]), idx)
        return None if own is False else _topk_out().HARNESS

    def _layer_harness(self):
        """The task's layer harness when it is not the framework's: the top-k harness when scaffold vendored it."""
        T = _topk_out()
        if self.fw.name == "sglang" and all(os.path.isfile(os.path.join(self.task, f)) for f in T.FILES):
            return T.HARNESS
        return None

    def _cases_module(self, meta=None):
        return (meta or {}).get("layer_harness") or self._layer_harness() or self.fw.cases_module

    def _probe(self):
        """fw_probe.py static of THIS tree against the installed framework -> ``<task>/probe/probe.json`` (fw_port A/B;
        record only: not pinned, not in meta). ``(ok, note)``: see :func:`probe_gate`. ``MK_FW_PROBE=off`` skips it
        (CPU tooling) and still removes an earlier scaffold's probe.json: rank processes compare their live capabilities
        with it (``ut_contract.variant``), so a skipped probe must leave no record of another image."""
        out = os.path.join(self.task, PROBE_DIR, PROBE_FILE)
        try:
            os.remove(out)
        except OSError:
            pass
        if not probe_enabled():
            return True, ""
        cmd = [sys.executable, os.path.join(HERE, "fw_probe.py"), "static", "--framework", self.fw.name,
               "--scripts", HERE, "--task", self.task, "--out", out]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, env=self._env(), stdin=subprocess.DEVNULL,
                               timeout=PROBE_TIMEOUT_S)
            tail = (r.stdout + r.stderr)[-600:]
        except subprocess.TimeoutExpired:
            return True, f"probe warning: fw_probe static timed out after {PROBE_TIMEOUT_S} s"
        return probe_gate(_json(out), tail)

    def _capture_result(self):
        return _json(os.path.join(self.eval_dir, "capture", os.path.basename(self.task), "capture_result.json"))

    def step_capture(self):
        return self._prefix_capture()

    def _base_meta(self, cmd, loaded, boundaries):
        """The meta fields that are not derived from the reference's tensors (model, TP, buckets, target, the
        engine regime from the ``serve_cmd``), plus the loaded formats and the boundaries."""
        s = self.spec
        fws = _frameworks()
        if self.fw.name == "sglang":
            engine = fws.sglang_engine_kwargs(fws.serve_cmd_flags(cmd, "sglang"), s["model"])[0]
            regime = fws.sglang_deployed_regime(s["serve_flags"], s.get("env") or {}, s["model"], s["tp"])
        else:
            engine = engine_kwargs(cmd[3:], s["model"])
            regime = deployed_regime(s["serve_flags"], s.get("env") or {}, s["model"], s["tp"])
        regime["engine"] = engine
        mod, cls = _split_target(s["target"])
        ver = verify_meta(s)
        meta = {
            "model_path": s["model"], "tp": int(s["tp"]), "tp_groups": s["tp_groups"],
            "widths": ver["widths"] if ver else s["widths"], "context_buckets": s["contexts"], "layer_kind": s["kind"],
            "layer_indices": s["layer_indices"], "representative_index": int(s["index"]),
            "target_callable": f"{s['target']}.forward",
            "candidate_bind": {"kind": "rebind", "target": s["target"], "impl_module": "mk_adapter",
                               "impl_attr": f"Mk{cls}", "file": "kernel_src/mk_adapter.py"},
            "regime": regime, "random_draws": random_draws_for(s), "tol": float(s.get("tol", 0.02)),
            "framework": s.get("framework") or {}, "gfx": s.get("gfx", ""),
            "leg_timeout_s": 1800, "capture_settle_s": 0.3,
            "loaded_formats": {k: loaded.get(k) for k in ("params", "buffers", "deep") if k in loaded},
        }
        if boundaries is not None:
            meta["stage_boundaries_captured"] = list(boundaries)
        if ver:     # only a verify task carries the key (a decode task's meta is byte-identical to before)
            meta["verify"] = {k: ver[k] for k in ("k", "q", "reqs", "decode_widths")}
        harness = self._layer_harness()
        if harness:     # U3: only such tasks carry the key (every other meta byte-identical to before)
            meta["layer_harness"] = harness
        if s.get("synth_ref_timeout") is not None:   # A1: the vendored synth_ref.py reads it (resolve_timeout)
            meta["synth_ref_timeout"] = int(s["synth_ref_timeout"])
        # A3: the deployment regime (land / serving A/B run there) next to the freeze regime meta.regime was parsed
        # from; a spec written before A3 has neither key (its meta unchanged)
        if isinstance(s.get("deploy_regime"), dict):
            meta["deploy_regime"] = s["deploy_regime"]
        if s.get("freeze_overrides"):
            meta["freeze_overrides"] = s["freeze_overrides"]
        meta.update(ut_mode="lite", input_source="prefix")
        return meta

    def _prefix_capture(self):
        """input_source prefix (U10): the capture slot, no server. The checkpoint cut of layers 0..L
        (prune_checkpoint, ``MK_PRUNE_CACHE``) and its pin (facts/checkpoint.json); the meta that
        does not depend on a reference, cases.py, the prefix manifest; then ``synth_ref.py build`` under the GPU lock
        with ``MK_PREFIX_FACTS=1``: the TP ranks build the truncated model, prefill the manifest's token histories,
        record layer L's decode steps (the live-reference cache) and write the in-process facts (loaded tensor index,
        ctor.json, reference_io/rank*.json summaries). A capture_result.json equivalent (``input_source: prefix``,
        ``server: null``) keeps the collect / status tooling unchanged."""
        s, task = self.spec, self.task
        t0 = time.time()
        sys.path.insert(0, HERE)
        try:
            import prefix_live as PL
            import ut_manifest as UM
        finally:
            sys.path.pop(0)
        pm = {"model_path": s["model"], "representative_index": int(s["index"])}
        sglang = self.fw.name == "sglang"
        if sglang:
            # U11: SGLang's cut keeps layer L+1 (the deferred FFN all-reduce)
            sys.path.insert(0, HERE)
            try:
                import prefix_live_sglang as PLS
            finally:
                sys.path.pop(0)
            model_dir, k = PLS.pruned_model(pm, build=True)
        else:
            model_dir, k = PL.pruned_model(pm, build=True)
        os.makedirs(os.path.join(task, "facts"), exist_ok=True)
        _write_json(os.path.join(task, "facts", f"{PL.CKPT_FACT}.json"), PL.checkpoint_facts(pm, model_dir, k, sha=True))
        t_prune = time.time() - t0
        maxlen = max(int(c) for c in s["contexts"]) + int(s.get("steps", 8)) * (int(s.get("spec_k") or 0) + 1) + 256
        if sglang:
            # the SGLang serve command of the cut: meta.regime.engine is parsed from it
            cmd = _frameworks().sglang_serve_command(model_dir, s["tp"], 0, s["serve_flags"], maxlen,
                                                     python=sys.executable)
        else:
            fws = _frameworks()
            cmd = fws.serve_command(model_dir, s["tp"], 0, s["serve_flags"], maxlen,
                                    text_only=fws.is_multimodal(model_dir))
        for sub in ("reference_io", "layer_weights", "cache"):
            shutil.rmtree(os.path.join(task, sub), ignore_errors=True)
        meta_path = os.path.join(task, "meta.json")
        meta = self._base_meta(cmd, {}, _capture_boundaries(s))
        _write_json(meta_path, meta)
        cases = os.path.join(task, "cases.py")
        require_decode_spec(s, "freeze_layer capture", verify=bool(s.get("spec_k")))
        if _generated(cases):
            SP = _served_prefix()
            try:
                prefix = layer_prefix(s)
            except SP.PrefixUnresolved as exc:
                return False, str(exc)
            with open(cases, "w") as fh:
                fh.write(render_cases(dict(s, prefix=prefix), cases_module=self._cases_module(meta)))
        man = UM.generate_prefix(task, tokens=str(s.get("tokens") or "text"),
                                 weights_source=str(s.get("weights_source") or "checkpoint"),
                                 compress_ratios=s.get("compress_ratios") or None)
        require_decode_manifest(man, "freeze_layer capture", verify=bool(s.get("spec_k")))
        _write_json(UM.manifest_path(task), man)
        probs = UM.problems(man, meta)
        if probs:
            return False, f"prefix manifest: {probs[:4]}"
        pre = self._preflight(PL.FACTS_ENV)     # A4: weights load + native determinism on one short case
        if not pre.get("ok"):
            return False, (f"capture preflight failed ({pre.get('check')}): "
                           f"{'; '.join(pre.get('problems') or []) or pre.get('error', '')}"[:1500]
                           + f"; see {pre.get('out')}\n{FP.line({k: v for k, v in pre.items() if k != 'out'})}")
        uc = _frameworks()._UC
        ran_dir = os.path.join(task, PROBE_DIR)
        uc.clear_ran(ran_dir)       # the shim variants this build's rank processes take (ut_contract.dump_ran)
        rc, text, out = self._run(self._locked([sys.executable, os.path.join(task, "synth_ref.py"), "build", "--task",
                                                task], group=False), "capture", lock_tries=LOCK_TRIES,
                                  env={PL.FACTS_ENV: "1", uc.RAN_DIR_ENV: ran_dir})
        ok = rc == 0 and "SYNTH_REF_BUILD: PASS" in text
        # A1: a generation that ran out of time says so on one line (elapsed, limit, its source, how to raise it)
        tmo = synth_ref_timeout_line(text)
        summ = {r: _json(os.path.join(task, "reference_io", f"rank{r}.json")) for r in range(int(s["tp"]))}
        res = {"ok": ok and all(summ.values()), "input_source": "prefix", "server": None, "task": task,
               "layer": int(s["index"]), "tp": int(s["tp"]), "contexts": s["contexts"], "widths": s["widths"],
               "steps": s.get("steps", 8), "model_dir": model_dir, "keep_layers": k, "prune_s": round(t_prune, 1),
               "serve_cmd": cmd, "total_s": round(time.time() - t0, 1),
               "problems": [] if ok else ([tmo] if tmo else []) + [f"synth_ref build exit {rc}: see {out}"],
               "ranks": [{"rank": r, "n_steps": (v or {}).get("n_steps"), "layer_index": (v or {}).get("layer_index"),
                          "kv_caches": (v or {}).get("kv_caches") or []} for r, v in summ.items()],
               "shim_variants": uc.read_ran(ran_dir)}
        if not pre.get("skipped"):  # A4: present only when the preflight ran
            res["preflight"] = {k: pre.get(k) for k in ("ok", "check", "seconds", "max_rel_err_identical_inputs",
                                                         "identical_input_steps", "steps", "warnings")}
        cap_dir = os.path.join(self.eval_dir, "capture", os.path.basename(task))
        os.makedirs(cap_dir, exist_ok=True)
        _write_json(os.path.join(cap_dir, "capture_result.json"), res)
        if not res["ok"]:
            return False, ((tmo + "\n") if tmo else "") + \
                f"prefix capture failed: {res['problems'] or 'missing rank summaries'}\n{self._tail(text)}"
        return True, (f"prefix (no server): {len(man['layer_cases'])} cases, pruned L{k} {os.path.basename(model_dir)}, "
                      f"{res['total_s']} s")

    def _preflight(self, facts_env):
        """A4 (freeze_preflight.py): before the full ``synth_ref.py build``, the reduced reference built twice under the
        GPU lock (``<eval>/preflight_<kind>.out``, ``<eval>/capture/<task>/preflight/preflight.json``). Returns the
        payload (``ok``; ``skipped`` when off). It runs on every capture: ``step_capture`` has removed ``cache/``
        before, so the full build that follows always loads the model."""
        on, why = FP.enabled(self.spec)
        if not on:
            print(f"[freeze_layer] capture preflight: skipped ({why})", flush=True)
            return {"ok": True, "skipped": why}
        work = os.path.join(self.eval_dir, "capture", os.path.basename(self.task), "preflight")
        cmd = [sys.executable, os.path.join(HERE, "freeze_preflight.py"), "run", "--task", self.task, "--work", work,
               "--tol", str(float(self.spec.get("tol", 0.02)))]
        print("[freeze_layer] capture preflight: reduced reference x2 (weights load, native determinism)", flush=True)
        # facts off: the preflight's builds write nothing into the task's facts / layer_weights / reference_io
        rc, text, out = self._run(self._locked(cmd, group=False), "preflight", lock_tries=LOCK_TRIES,
                                  env={facts_env: "0"})
        res = FP.parse(text)
        if res is None:
            check = FP.classify_failure(text)
            res = {"ok": False, "check": check, "error": f"no {FP.PREFIX} line (exit {rc}): {self._tail(text, 15)}",
                   "hint": FP.failure_hint(check)}
        elif not res.get("ok") and res.get("check") == "build" and FP.classify_failure(text) == "weights":
            res.update(check="weights", hint=FP.failure_hint("weights"))
        elif not res.get("ok") and res.get("check") not in FP.CHECKS:
            # the contract's values only (an older freeze_preflight.py said "setup")
            res.update(check="build", stage=res.get("stage") or res.get("check"))
        if rc and res.get("ok"):
            res.update(ok=False, check="build", error=f"exit {rc}")
        res["out"] = out
        os.makedirs(work, exist_ok=True)
        _write_json(os.path.join(work, "preflight.json"), res)
        if res.get("ok"):
            print(f"[freeze_layer] capture preflight: ok ({res.get('seconds')} s; "
                  f"{len(res.get('warnings') or [])} warnings)", flush=True)
        return res

    def step_generate(self):
        s, task = self.spec, self.task
        res = self._capture_result() or {}
        cmd = res.get("serve_cmd") or []
        if len(cmd) < 3:
            return False, "capture_result.json has no serve_cmd"
        if not os.environ.get(INNER_ENV):
            # the router tie needs the gate weights: rebuilt from the checkpoint on the task's GPUs (no weight
            # dump exists), so this step runs in a child under the GPU lock (Session.weights -> prefix_live)
            rc, text, out = self._run(self._locked([sys.executable, os.path.abspath(__file__), "_generate", "--task",
                                                    task], group=False), "generate", lock_tries=LOCK_TRIES,
                                      env={INNER_ENV: "1"})
            line = next((ln for ln in reversed(text.splitlines()) if ln.startswith("FREEZE_GENERATE: ")), None)
            if line is None:
                return False, f"prefix generate: no verdict (exit {rc}); see {out}\n{self._tail(text)}"
            r = json.loads(line[len("FREEZE_GENERATE: "):])
            return bool(r.get("ok")) and rc == 0, r.get("detail", "")
        sys.path.insert(0, HERE)
        try:
            import synth_ref as SR
        finally:
            sys.path.pop(0)
        ref = SR.cached(task, _json(os.path.join(task, "meta.json"), {}) or {}, 0)
        if ref is None:
            return False, ("prefix: no live reference cache for this task's key (the capture slot builds it): "
                           "rerun from capture (freeze_layer.py run --from capture)")
        if not ref.get("steps"):
            return False, "the reference has no steps"
        loaded = _json(os.path.join(task, "layer_weights", "rank0.json"), {}) or {}
        mod, cls = _split_target(s["target"])
        meta_path = os.path.join(task, "meta.json")
        old = _json(meta_path, {}) or {}
        meta = self._base_meta(cmd, loaded, ref.get("boundaries") or [])
        regime = meta["regime"]
        if s.get("workload"):
            meta["workload"] = _json(s["workload"]) or s["workload"]
        index_sets = index_sets_spec(ref)
        if index_sets:   # every leg canonicalises these after their writer (cases_vllm.index_set_hooks)
            meta["index_sets"] = index_sets
        import importlib
        # An SGLang capture records the normalized call (positions, hidden_states, residual), see
        # layer_capture_sglang.py; a vLLM capture records the layer's own forward arguments.
        cmp = compare_spec(task, getattr(importlib.import_module(mod), cls), ref["steps"], loaded,
                           _model_config(s["model"]),
                           names=ref.get("call_names") if self.fw.name != "vllm" else None)
        T = _topk_out()
        try:
            own = add_topk_out(cmp, ref, _model_config(s["model"]), s.get("layer_indices") or [s["index"]])
        except RuntimeError as exc:
            return False, str(exc)
        if cmp:
            if "io" in cmp:     # form carried: the learned arg roles go to meta.io (cases_vllm.DecoderCases)
                meta["io"] = cmp.pop("io")
            meta["compare"] = cmp
        if meta.get("layer_harness") == T.HARNESS:
            prev_in = T.CONSUMER_ARG in (ref.get("call_names") or [])
            meta["topk_io"] = {"prev_topk_in": prev_in, "topk_out": T.ref_kind(ref["steps"]),
                               "consumers": (cmp.get("topk_out") or {}).get("consumer", {}).get("layers")
                               if own else None}
        if keeps_numerics(old, meta):
            meta["numerics"] = old["numerics"]
        _write_json(meta_path, meta)
        # Saved by an earlier Contract against the previous freeze; they would undo this one.
        for d in (PRE_CONTRACT_DIR, CALIBRATE_BACKUP_DIR):
            shutil.rmtree(os.path.join(task, d), ignore_errors=True)
        notes = [f"compare {cmp['form']}" + (f", router tie_rel {cmp['router']['tie_rel']:.3g}"
                                             if cmp.get("router") else "") if cmp else "compare: harness default"]
        if index_sets:
            notes.append("index sets " + ", ".join(f"{k} (writers {v['writers']})" for k, v in index_sets.items()))
        if own:
            notes.append(f"returned top-k judged (compare.topk_out, width {cmp['topk_out']['width']}, consumers "
                         f"{cmp['topk_out']['consumer']['layers']})")
        if meta.get("io"):
            notes.append("io " + ", ".join(f"{a['name']}={a['role']}" + (f"/{a['sub']}" if a.get("sub") else "")
                                           for a in meta["io"]["args"]))
        cases = os.path.join(task, "cases.py")
        require_decode_spec(s, "freeze_layer generate", verify=bool(s.get("spec_k")))
        if _generated(cases):
            SP = _served_prefix()
            try:
                prefix = layer_prefix(s, res, task=task, notes=notes)
            except SP.PrefixUnresolved as exc:
                return False, str(exc)
            with open(cases, "w") as fh:
                fh.write(render_cases(dict(s, prefix=prefix), cases_module=self._cases_module(meta)))
            notes.append("cases.py generated")
        else:
            notes.append("cases.py hand-written (kept)")
        why = unchecked_topk(cases, own)
        if why:
            return False, why
        alias = any(bool(((st.get("extra") or {}).get("v_aliases_k"))) for st in (ref.get("steps") or []))
        plan = plan_controls(loaded, regime["kv_cache_dtype"], s["tp"], regime["cuda_graph"],
                             v_scale_suffixes=self.fw.v_scale_suffixes, value_aliases_key=alias)
        bodies = self.fw.control_bodies
        if self.fw.name == "sglang":
            plan.update(sglang_controls(ref))
            import fw_sglang
            bodies = dict(bodies or {}, **fw_sglang.EXTRA_CONTROL_BODIES)
            if "skip_all_reduce" in plan and fused_ar_layer(ref):
                # a DSA layer reduces through the fused all-reduce + RMSNorm path too (fw_sglang); other SGLang layers
                # keep the base control body byte for byte
                plan["skip_all_reduce"]["kind"] = "skip_all_reduce_fused"
        written, kept = write_controls(task, s["target"], "mk_adapter", plan, bodies=bodies)
        if own:
            w2, k2 = write_topk_controls(task, s["target"], "mk_adapter", regime["cuda_graph"])
            written, kept = written + w2, kept + k2
        notes.append(f"controls generated {written}" + (f", hand-written kept {kept}" if kept else ""))
        ok, detail = lite_convert(task)
        notes.append(detail)
        if not ok:
            return False, "; ".join(notes)
        return True, "; ".join(notes)

    def step_pin(self):
        r = subprocess.run([sys.executable, os.path.join(HERE, "task_scaffold.py"), "pin", "--task", self.task],
                           capture_output=True, text=True)
        return (r.returncode == 0), (r.stdout + r.stderr)[-1500:]

    def step_smoke(self):
        # S1: the stub is timed as a stub (>= STUB_MIN_PAIRS interleaved pairs, interference detection) when the
        # task's vendored harness has the mode; an older vendored harness runs as before.
        args = ["--timing-mode", "stub"] if harness_has_timing_mode(self.task) else []
        rc, text, out = self._run(self._locked([sys.executable, "unittest.py"] + args, group=False), "smoke",
                                  lock_tries=LOCK_TRIES)
        meta_path = os.path.join(self.task, "meta.json")
        meta = _json(meta_path, {}) or {}
        ok, why = smoke_verdict(text, meta.get("tol", 0.02), regime=self.spec)
        if rc and ok:
            ok, why = False, f"unittest exit {rc}"
        if ok:
            meta.setdefault("numerics", {})["baseline_noise"] = baseline_noise(text)
            _write_json(meta_path, meta)
        if ok:
            return True, "PASS"
        why, _, hint = why.partition("\n")     # the BASELINE_NOISE_HINT line stays a line of its own
        return False, f"{why}; see {out}\n" + (f"{hint}\n" if hint else "") + self._tail(text)

    def _verify(self, flag, out_name, gpu):
        cmd = [sys.executable, os.path.join(HERE, "verify_freeze.py"), "--task", "."] + flag
        rc, text, out = self._run(self._locked(cmd, group=False) if gpu else cmd, out_name,
                                  lock_tries=LOCK_TRIES if gpu else 1)
        line = next((ln for ln in text.splitlines() if ln.startswith("FREEZE_VERIFY:")), "no FREEZE_VERIFY line")
        bad = [ln for ln in text.splitlines() if ln.startswith("[verify_freeze]") and ": FAIL" in ln]
        ok = rc == 0 and "PASS" in line
        return ok, line if ok else f"{line}; see {out}\n" + "\n".join(bad[-20:] or [self._tail(text)])

    def step_controls(self):
        return self._verify(["--controls-only", "--record"], "controls", gpu=True)

    def step_static(self):
        return self._verify(["--static-only"], "static", gpu=False)

    def result(self):
        """The PHASE=freeze return (FREEZE_SCHEMA) of this kind, from what is on disk."""
        import torch
        meta = _json(os.path.join(self.task, "meta.json"), {}) or {}
        s0, ex = lite_step0(self.task)     # the reference's descriptions and deployed KV geometry (facts)

        def desc(x):
            if isinstance(x, dict) and set(x) == {"shape", "dtype"}:
                return x
            if torch.is_tensor(x):
                return {"shape": list(x.shape), "dtype": str(x.dtype).replace("torch.", "")}
            if isinstance(x, (list, tuple)):
                return [desc(v) for v in x]
            if isinstance(x, dict):
                return {k: desc(v) for k, v in x.items()}
            return x

        ok = all(self.status.get(x, {}).get("ok") for x in STEPS)
        reg = meta.get("regime") or {}
        layer = {
            "layer_kind": self.kind, "layer_indices": meta.get("layer_indices"), "task_dir": self.task,
            "tp": meta.get("tp"), "widths": meta.get("widths"), "target_callable": meta.get("target_callable"),
            "representative_index": meta.get("representative_index"),
            "stage_boundaries_captured": meta.get("stage_boundaries_captured"),
            "controls": sorted(((meta.get("numerics") or {}).get("negative_controls") or {})),
            "op_spec": {
                "layer_kind": self.kind, "tp": meta.get("tp"), "widths": meta.get("widths"),
                "context_buckets": meta.get("context_buckets"),
                "args": desc(s0.get("args")), "kwargs": desc(s0.get("kwargs")), "out": desc(s0.get("out")),
                "kv": {k: ex.get(k) for k in ("kv_cache_shape", "kv_cache_dtype", "block_size", "kv_block_dim", "window")
                       + (KV_EXTRA_KEYS.get(self.fw.name) or ())},
                "kv_cache_dtype": reg.get("kv_cache_dtype"), "loaded_formats": meta.get("loaded_formats"),
                "cuda_graph_safe": bool(ok and reg.get("cuda_graph")),
            },
            "smoke": "pass" if ok else "fail",
        }
        kv_caches = _kv_caches_spec(ex)
        if kv_caches:
            layer["op_spec"]["kv_caches"] = kv_caches
        if meta.get("index_sets"):   # the stage owning the writer must keep (or emit) the canonical order
            layer["op_spec"]["index_sets"] = meta["index_sets"]
        if (meta.get("compare") or {}).get("topk_out"):
            # U3: a candidate must return (hidden, topk) and is judged on the top-k (the next layers' prev_topk_indices)
            layer["op_spec"]["topk_out"] = meta["compare"]["topk_out"]
        if meta.get("topk_io"):
            layer["op_spec"]["topk_io"] = meta["topk_io"]
        return {"eval_dir": self.eval_dir, "device_gfx": meta.get("gfx"), "framework": meta.get("framework"),
                "layers": [layer], "smoke": layer["smoke"],
                "notes": "; ".join(f"{k}: {v.get('detail', '')}"[:300] for k, v in self.status.items()
                                   if k in ("generate",) or not v.get("ok"))}

    # -- loop ----------------------------------------------------------------------------------

    def run(self, steps, force):
        for i, name in enumerate(STEPS):
            if name not in steps:
                continue
            if self.status.get(name, {}).get("ok") and name not in force:
                print(f"[freeze_layer] {name}: ok (kept)", flush=True)
                continue
            print(f"[freeze_layer] {name}: running", flush=True)
            t0 = time.monotonic()
            try:
                ok, detail = getattr(self, f"step_{name}")()
            except Exception as exc:  # report, do not hide: the status says what broke
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            self.status[name] = {"ok": bool(ok), "seconds": round(time.monotonic() - t0, 1), "detail": detail,
                                 "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            for later in STEPS[i + 1:]:
                self.status.pop(later, None)
            _write_json(self.status_path, self.status)
            print(f"[freeze_layer] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
            if not ok:
                self._run_fields()
                return 1
        done = all(self.status.get(s, {}).get("ok") for s in STEPS)
        if done:
            _write_json(os.path.join(self.task, "freeze_result.json"), self.result())
        self._run_fields()
        print("FREEZE_LAYER: " + ("DONE" if done else "PARTIAL"))
        return 0

    def _run_fields(self):
        """``write_run_fields`` where the freeze stops (see the module docstring); never fails the run."""
        try:
            got = write_run_fields(self.task, self.status, self.spec)
            print(f"[freeze_layer] run records: {got['status'] or 'cleared (freeze not finished)'}", flush=True)
        except Exception as exc:  # noqa: BLE001  (the verdicts are in freeze_status.json either way)
            print(f"[freeze_layer] run records not written: {type(exc).__name__}: {exc}", flush=True)


# gpu_lock.sh waits a fixed 1200 s for a single GPU (the leader of a one-group pool takes that path), and the
# kinds of one run freeze in parallel on the same TP group: four DeepSeek-V4 kinds' controls steps (~20 min each)
# queue longer than that. A wait that timed out ran nothing (no verdict), so the step is run again, like
# stage_scaffold.py's LOCK_TRIES. Same patterns as stage_scaffold.LOCK_TIMEOUT_RE.
LOCK_TRIES = 4
LOCK_TIMEOUT_RE = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool"
                             r"|GPU \S+ still shows foreign work after)"
                             r"|GPU_GROUP: FAIL GPU \d+ of TP group .* (still locked after|shows foreign work)")
# Output that only the wrapped command prints: it ran, so its failure is a verdict, not a lock timeout.
VERDICT_RE = re.compile(r"^(FREEZE_VERIFY:|CORRECTNESS:|BASELINE_NOISE|SYNTH_REF_BUILD:|FREEZE_GENERATE:|FREEZE_PREFLIGHT:|"
                        r"\[prefix_live\] "
                        r"|\[verify_freeze\] )", re.M)


def _capture_boundaries(spec):
    """The boundaries the recorder records (``capture_args`` ``--boundaries a,b``; default: the layer's direct
    children, the recorder's own default -> None)."""
    args = list(spec.get("capture_args") or [])
    for i, a in enumerate(args):
        if a == "--boundaries" and i + 1 < len(args):
            return [x for x in args[i + 1].split(",") if x]
        if a.startswith("--boundaries="):
            return [x for x in a.split("=", 1)[1].split(",") if x]
    return None


INNER_ENV = "MK_FREEZE_GENERATE_INNER"


def lite_convert(task):
    """UT-lite prefix, the end of ``generate``: the deployment facts as json (facts.migrate of the live references),
    ``meta.ut_mode = "lite"``, the manifest and facts checked, no tensor file in the task. The meta fields ``generate``
    derived from the reference's tensors (compare / io / router tie / index sets / boundaries) are deployment facts
    and are kept. (ok, detail)."""
    sys.path.insert(0, HERE) if HERE not in sys.path else None
    import facts as F
    import ut_manifest as UM
    meta_path = os.path.join(task, "meta.json")
    # U10: the facts are derived from the live references the in-process truncated model recorded (every rank,
    # the synth_ref cache); the manifest was written before them (it is part of the cache key) and stays
    import synth_ref as SR
    meta = _json(meta_path, {}) or {}
    try:
        refs = [SR.cached(task, meta, r) for r in range(int(meta.get("tp") or 1))]
        if any(r is None for r in refs):
            return False, "lite prefix: a rank's live reference cache is missing (rerun from capture)"
        F.migrate(task, refs=refs)
    except Exception as exc:  # noqa: BLE001
        return False, f"lite prefix: facts from the live reference failed: {type(exc).__name__}: {exc}"
    meta.update(ut_mode="lite", input_source="prefix")
    _write_json(meta_path, meta)
    man = UM.load(task)
    require_decode_manifest(man, "freeze_layer generate", verify=bool(meta.get("verify")))
    probs = UM.problems(man, meta) + F.check(task, meta)
    if probs:
        return False, f"lite prefix: {probs[:4]}"
    dumps = [os.path.join(sub, f) for sub in ("reference_io", "layer_weights")
             for f in sorted(os.listdir(os.path.join(task, sub))) if f.endswith(".pt")
             ] if all(os.path.isdir(os.path.join(task, sub)) for sub in ("reference_io", "layer_weights")) else []
    if dumps:
        return False, f"lite prefix: tensor dumps in the task {dumps[:4]} (none may exist)"
    return True, f"lite prefix: facts from the live reference, ut_manifest.json ({len(man['layer_cases'])} cases), no dump"


def lite_step0(task):
    """(step-0 descriptions, deployed KV fields) of a lite task from its facts (``result``'s op_spec)."""
    lay = _json(os.path.join(task, "facts", "layer.json"), {}) or {}
    cap = _json(os.path.join(task, "facts", "capture_summary.json"), {}) or {}
    kv = _json(os.path.join(task, "facts", "kv.json"), {}) or {}
    c0 = next((c for c in kv.get("caches") or [] if c.get("status") != "no_cache"), {}) or {}
    ex = {"kv_cache_shape": cap.get("kv_cache_shape"), "kv_cache_dtype": c0.get("kv_cache_dtype"),
          "block_size": cap.get("block_size") or c0.get("block_size"), "kv_block_dim": cap.get("kv_block_dim"),
          "window": c0.get("window")}
    # an SGLang task: the token pool's geometry its KV extra recorded (facts/sglang_capture.json, KV_EXTRA_KEYS)
    sgl = ((_json(os.path.join(task, "facts", "sglang_capture.json"), {}) or {}).get("extra")) or {}
    for k in KV_EXTRA_KEYS.get("sglang", ()):
        if k in sgl:
            ex[k] = sgl[k]
    return {"args": lay.get("args"), "kwargs": lay.get("kwargs"), "out": lay.get("out")}, ex


# run/*.json of a frozen task (design v3 §8.2): only fields that have a consumer.
RUN_DIR = "run"
REQUESTED_KERNEL = {"level": "L4", "op_kind": "decoder_layer_monokernel", "entity_kind": "decoder_layer",
                    "source_delivery_required": False}
UT_RESULT_SCHEMA = "mk.layer_ut_result/1"
JUDGED_STEPS = ("pin", "smoke", "controls", "static")


def _integrity_sha(meta):
    """sha256 of ``meta.integrity`` (task_scaffold pin: the sha256 of every pinned file), None before the pin."""
    import hashlib
    integ = meta.get("integrity")
    if not integ:
        return None
    return hashlib.sha256(json.dumps(integ, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_status(status):
    """``frozen`` (every step ok), ``failed`` (a step failed) or None (not finished, nothing failed)."""
    status = status or {}
    if all((status.get(s) or {}).get("ok") for s in STEPS):
        return "frozen"
    if any(s in status and not (status.get(s) or {}).get("ok") for s in STEPS):
        return "failed"
    return None


def require_decode_spec(spec, where, verify=False):
    """K3 defence: RuntimeError (ut_manifest.require_decode) when the spec's kf.cases[].step_type or its workload's
    cases[].step_type is not decode (``verify``, a ``--spec-k`` spec: or target_verify): the cases / manifest
    rendered from it are decode (and verify) only, never such a case."""
    sys.path.insert(0, HERE) if HERE not in sys.path else None
    import ut_manifest as UM
    kf = spec.get("kf") if isinstance(spec.get("kf"), dict) else {}
    wl = spec.get("workload")
    wl = _json(wl) if isinstance(wl, str) and wl else wl
    for src, cases in (("freeze_spec kf.cases", kf.get("cases")),
                       ("workload cases", wl.get("cases") if isinstance(wl, dict) else None)):
        for c in cases if isinstance(cases, list) else []:
            if isinstance(c, dict):
                UM.require_decode(c.get("step_type"), f"{where} ({src} {c.get('sig')})", verify=verify)


def require_decode_manifest(man, where, verify=False):
    """K3 defence: RuntimeError when a ut_manifest layer case's regime is not decode (``verify``: or
    target_verify)."""
    sys.path.insert(0, HERE) if HERE not in sys.path else None
    import ut_manifest as UM
    for c in (man or {}).get("layer_cases") or []:
        UM.require_decode(c.get("regime"), f"{where} (ut_manifest case {c.get('sig')})", verify=verify)


SPEC_CONFIG_FLAG = "--speculative-config"


def serve_spec_k(flags):
    """num_speculative_tokens of the ``--speculative-config`` JSON in vLLM serve ``flags`` (``--flag JSON`` or
    ``--flag=JSON``), None without one. ValueError on a config that is not JSON or names no token count."""
    flags = [str(x) for x in flags or []]
    for i, f in enumerate(flags):
        val = None
        if f == SPEC_CONFIG_FLAG and i + 1 < len(flags):
            val = flags[i + 1]
        elif f.startswith(SPEC_CONFIG_FLAG + "="):
            val = f.split("=", 1)[1]
        if val is None:
            continue
        try:
            cfg = json.loads(val)
        except ValueError as exc:
            raise ValueError(f"{SPEC_CONFIG_FLAG} {val!r} is not JSON: {exc}") from None
        n = cfg.get("num_speculative_tokens") if isinstance(cfg, dict) else None
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"{SPEC_CONFIG_FLAG} {val!r} names no num_speculative_tokens >= 1")
        return int(n)
    return None


def verify_meta(spec):
    """{k, q, reqs, decode_widths, widths} of a ``--spec-k`` spec (``widths`` = the token widths of every case:
    reqs x q, sorted; ``decode_widths`` always []), None for a decode-only spec. ValueError on a spec with decode
    widths: a decode row of a speculative deployment is a spec row the layer UT does not build (``main``)."""
    k = spec.get("spec_k")
    if not k:
        return None
    q = int(k) + 1
    reqs = [int(r) for r in spec.get("verify_reqs") or []]
    dec = [int(w) for w in spec.get("widths") or []]
    if dec:
        raise ValueError(f"freeze spec has spec_k {k} and decode widths {dec}: a decode row of a speculative-decode "
                         "deployment is a spec row (0 drafts), not the plain decode the layer UT builds")
    return {"k": int(k), "q": q, "reqs": reqs, "decode_widths": dec,
            "widths": sorted(set(dec) | {r * q for r in reqs})}


def write_run_fields(task, status=None, spec=None):
    """Write the task's run records (module docstring): ``run/requested_kernel.json`` always, ``run/RETURN.json``
    and ``run/ut_result.json`` when the freeze has a verdict (``run_status``; else a previous pair is removed), and
    ``meta.capabilities.multi_rank`` when tp > 1. ``status`` / ``spec`` default to the task's freeze_status.json /
    freeze_spec.json. Returns {status, required_gpu_count, files}."""
    task = os.path.abspath(task)
    if status is None:
        status = _json(os.path.join(task, "freeze_status.json"), {}) or {}
    if spec is None:
        spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    meta_path = os.path.join(task, "meta.json")
    meta = _json(meta_path, None)
    tp = int((meta or {}).get("tp") or spec.get("tp") or 1)
    bind = ((meta or {}).get("candidate_bind") or {}).get("target") or spec.get("target") \
        or (meta or {}).get("target_callable")
    run_dir = os.path.join(task, RUN_DIR)
    os.makedirs(run_dir, exist_ok=True)
    files = [os.path.join(RUN_DIR, "requested_kernel.json")]
    _write_json(os.path.join(task, files[0]), dict(REQUESTED_KERNEL, required_gpu_count=tp, target_callable=bind))
    if isinstance(meta, dict) and tp > 1:
        caps = meta.get("capabilities") if isinstance(meta.get("capabilities"), dict) else {}
        mr = caps.get("multi_rank") if isinstance(caps.get("multi_rank"), dict) else {}
        if mr.get("world_size") != tp:
            meta["capabilities"] = dict(caps, multi_rank=dict(mr, world_size=tp))
            _write_json(meta_path, meta)
        files.append("meta.json")
    st = run_status(status)
    ret, res = os.path.join(run_dir, "RETURN.json"), os.path.join(run_dir, "ut_result.json")
    if st is None:
        for f in (ret, res):
            if os.path.exists(f):
                os.remove(f)
        return {"status": None, "required_gpu_count": tp, "files": files}
    meta = meta if isinstance(meta, dict) else {}
    num = meta.get("numerics") or {}
    man = _json(os.path.join(task, "ut_manifest.json"), None)
    man_sha = None
    if isinstance(man, dict):
        sys.path.insert(0, HERE) if HERE not in sys.path else None
        import ut_manifest as UM
        man_sha = UM.sha(man)
    failed = next((s for s in STEPS if s in status and not (status.get(s) or {}).get("ok")), None)
    ut = {
        "schema": UT_RESULT_SCHEMA, "status": st, "level": REQUESTED_KERNEL["level"],
        "layer_kind": spec.get("kind") or meta.get("layer_kind"), "required_gpu_count": tp,
        "ut_mode": meta.get("ut_mode"), "input_source": meta.get("input_source"), "failed_step": failed,
        "verdicts": {s: ({k: status[s].get(k) for k in ("ok", "detail", "at")} if s in status else None)
                     for s in JUDGED_STEPS},
        "steps_ok": {s: bool((status.get(s) or {}).get("ok")) for s in STEPS},
        "task_sha256": _integrity_sha(meta), "manifest_sha256": man_sha, "tol": meta.get("tol"),
        "baseline_noise": num.get("baseline_noise"), "negative_controls": num.get("negative_controls")}
    kf = spec.get("kf") if isinstance(spec.get("kf"), dict) else {}
    if kf.get("excluded_step_types"):   # K3: the KF step types not frozen (decode only); absent otherwise
        ut["excluded_step_types"] = list(kf["excluded_step_types"])
        if kf.get("excluded_cases"):
            ut["excluded_cases"] = kf["excluded_cases"]
    _write_json(res, ut)
    _write_json(ret, {"status": st, "required_gpu_count": tp})
    files += [os.path.join(RUN_DIR, "RETURN.json"), os.path.join(RUN_DIR, "ut_result.json")]
    return {"status": st, "required_gpu_count": tp, "files": files}


def lock_timed_out(rc, text):
    """True when a locked command failed only because its GPU lock wait timed out: it printed a lock
    timeout and no verdict of the command itself."""
    return rc != 0 and bool(LOCK_TIMEOUT_RE.search(text)) and not VERDICT_RE.search(text)


PRE_CONTRACT_DIR = "_pre_contract"          # contract_stage.py writes it before its first change
PRE_CONTRACT_MANIFEST = "manifest.json"     # its file list (meta.json + the whole controls/ tree)
CALIBRATE_BACKUP_DIR = "_calibrate_backup"
CONTRACT_FILES = ("meta.json", os.path.join("controls", "controls.json"))


def _put_back(src_dir, task, files=CONTRACT_FILES):
    for rel in files:
        src = os.path.join(src_dir, rel)
        if os.path.isfile(src):
            dst = os.path.join(task, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst + ".restore")
            os.replace(dst + ".restore", dst)


def _put_back_pre_contract(pre, task):
    """Restore the frozen task from ``_pre_contract/``. With a manifest (contract_stage.py keeps meta.json
    and the whole controls/ tree): every listed file goes back byte for byte and a file a Contract added
    under a kept tree is removed, so a control an architect strengthened is the frozen one again. An
    older dir without a manifest holds only meta.json / controls.json: those go back, and a changed
    control adapter cannot be undone (said in the returned note)."""
    man = _json(os.path.join(pre, PRE_CONTRACT_MANIFEST), None)
    if not isinstance(man, dict) or not isinstance(man.get("files"), list):
        _put_back(pre, task)
        return ("restored meta.json/controls.json from _pre_contract (an older one without a manifest: "
                "control files under controls/<name>/ are not restored)")
    files = [f for f in man["files"] if isinstance(f, str)]
    _put_back(pre, task, files)
    keep, extra = set(files), 0
    keep_dirs = {os.path.dirname(f) for f in files}  # and, by prefix below, every ancestor of one
    for tree in man.get("trees") or ():
        top = os.path.join(task, tree)
        for root, dirs, names in os.walk(top, topdown=False):
            for n in names:
                rel = os.path.relpath(os.path.join(root, n), task)
                if rel not in keep:
                    os.remove(os.path.join(root, n))
                    extra += 1
            rel_root = os.path.relpath(root, task)
            # a dir the Contract added (a new control, __pycache__) would count as a control: drop it once empty
            if root != top and not any(k == rel_root or k.startswith(rel_root + os.sep) for k in keep_dirs):
                try:
                    os.rmdir(root)
                except OSError:
                    pass
    return (f"restored meta.json and {len(files) - ('meta.json' in keep)} controls/ file(s) from _pre_contract"
            + (f", removed {extra} file(s) a Contract added there" if extra else ""))


def fresh_contract(eval_dir, kind, task, stamp):
    """Undo an earlier Contract of ``kind`` so the next one starts from the frozen task: meta.json and
    the controls/ tree go back to ``_pre_contract/`` (else meta.json / controls.json to an interrupted
    calibrate's backup),
    and ``contracts/<kind>`` / ``stage_tasks/<kind>`` are renamed out of EVAL_DIR into
    ``<run>/retired_contracts/<EVAL_DIR name>.<kind>.<stamp>/``, so a contract agent cannot copy
    them. A rename, not an archive: stage dirs can hold GBs of weights. Returns what it did."""
    done = []
    pre, bak = os.path.join(task, PRE_CONTRACT_DIR), os.path.join(task, CALIBRATE_BACKUP_DIR)
    if os.path.isdir(pre):
        done.append(_put_back_pre_contract(pre, task))
    elif os.path.isdir(bak):
        _put_back(bak, task)
        done.append("restored an interrupted calibrate's backup (no _pre_contract: tol may be a calibrated one)")
    elif "layer_tol" in ((_json(os.path.join(task, "meta.json"), {}) or {}).get("numerics") or {}):
        done.append("no _pre_contract: meta keeps the calibrated tol of an earlier Contract")
    shutil.rmtree(bak, ignore_errors=True)
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", kind)
    dirs = [d for d in (os.path.join("contracts", s), os.path.join("stage_tasks", s))
            if os.path.isdir(os.path.join(eval_dir, d))]
    if dirs:
        base = os.path.join(os.path.dirname(eval_dir), "retired_contracts", f"{os.path.basename(eval_dir)}.{s}.{stamp}")
        out, n = base, 0
        while os.path.exists(out):
            n += 1
            out = f"{base}_{n}"
        moved = []
        for d in dirs:
            os.makedirs(os.path.dirname(os.path.join(out, d)), exist_ok=True)
            try:
                os.rename(os.path.join(eval_dir, d), os.path.join(out, d))
                moved.append(d)
            except FileNotFoundError:
                pass
        if moved:
            done.append(f"moved {', '.join(moved)} to {out}")
    return done


PRIOR_REFS_DIR = "prior_refs"
PRIOR_REF_FILES = ("ref_stages.py", "stages.json", "ref_check.json")


def oracle_fingerprint(task):
    """What a stage reference is checked against: the reference_io / layer_weights files (name, size,
    mtime of every file), the layer's target and regime, the UT-lite generator inputs, and ref_stage_lib.py. contract_stage.py
    check-refs records it in ref_check.json; a reference that passed against the same fingerprint
    is offered to a later Contract (``collect --reuse-refs``)."""
    import hashlib
    h = hashlib.sha256()
    for sub in ("reference_io", "layer_weights"):
        d = os.path.join(task, sub)
        for name in sorted(os.listdir(d)) if os.path.isdir(d) else ():
            st = os.stat(os.path.join(d, name))
            h.update(f"{sub}/{name}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    h.update(json.dumps([meta.get("target_callable"), meta.get("regime")], sort_keys=True, default=str).encode())
    # UT-lite: the reference is generated; it is a function of the generator, the manifest, the facts, the
    # weights and the seed (synth_ref.cache_key), not of any file under reference_io/
    # (+ an SGLang task's own generator files: present only there, so a vLLM task's fingerprint is unchanged)
    # (+ the framework shims, fw_port B: every task of this tree vendors them)
    for rel in ("ut_manifest.json", "synth_ref.py", "cases_vllm.py", "layer_capture.py",
                "cases_sglang.py", "layer_capture_sglang.py", "prefix_live_sglang.py",
                "ut_contract.py", "fw_vllm.py", "fw_sglang.py"):
        p = os.path.join(task, rel)
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                h.update(f"{rel}:".encode() + hashlib.sha256(fh.read()).digest())
    d = os.path.join(task, "facts")
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else ():
        with open(os.path.join(d, name), "rb") as fh:
            h.update(f"facts/{name}:".encode() + hashlib.sha256(fh.read()).digest())
    with open(os.path.join(HERE, "ref_stage_lib.py"), "rb") as fh:
        h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def reuse_refs(eval_dir, kind, task):
    """Copy the newest retired ``ref_stages.py`` / ``stages.json`` of ``kind`` whose check-refs
    passed against this task's current oracle into ``contracts/<kind>/prior_refs/``. Returns notes."""
    import glob
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", kind)
    root = os.path.join(os.path.dirname(eval_dir), "retired_contracts")
    want = oracle_fingerprint(task)
    for d in sorted(glob.glob(os.path.join(root, f"{os.path.basename(eval_dir)}.{s}.*")), reverse=True):
        src = os.path.join(d, "contracts", s)
        chk = _json(os.path.join(src, "ref_check.json"), {}) or {}
        if not (os.path.isdir(src) and chk.get("ok") and chk.get("oracle_fingerprint") == want
                and all(os.path.isfile(os.path.join(src, f)) for f in PRIOR_REF_FILES)):
            continue
        dst = os.path.join(eval_dir, "contracts", s, PRIOR_REFS_DIR)
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        for f in PRIOR_REF_FILES:
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        return [f"prior refs from {src} (check-refs passed on this oracle) in {dst}"]
    return ["no prior refs: no retired contract passed check-refs on this oracle"]


def collect(eval_dir, kinds=(), verify_static=False, fresh=False, reuse=False, want_framework=""):
    """The workflow's Freeze result (FREEZE_SCHEMA plus the plan's device identity) of an EVAL_DIR
    frozen earlier, read from ``layers/*/freeze_result.json``. ``task_dir`` is where the result
    file is now, so a run moved to an archive still resolves. ``fresh`` runs ``fresh_contract`` on
    every collected kind before the static verification; ``reuse`` (with ``fresh``) then offers the
    kind's prior verified references (``reuse_refs``). Without ``plan_draft.json`` (a task frozen with ``init``
    directly) the device identity comes from the collected tasks' metas (``meta.gfx`` / ``freeze_spec.json``
    ``gfx``, ``meta.cu_count``); it is still a failure when they do not record a gfx either."""
    import glob
    stamp = time.strftime("%Y%m%d_%H%M%S")
    retired = []
    eval_dir = os.path.abspath(eval_dir)
    dev = (_json(os.path.join(eval_dir, "plan_draft.json"), {}) or {}).get("device") or {}
    layers, problems, framework, gfx, mgfx, cus = [], [], {}, "", "", 0
    for path in sorted(glob.glob(os.path.join(eval_dir, "layers", "*", "freeze_result.json"))):
        task = os.path.dirname(path)
        res = _json(path, {}) or {}
        for layer in res.get("layers") or []:
            kind = layer.get("layer_kind")
            if kinds and kind not in kinds:
                continue
            if want_framework:
                got = _frameworks().name_of(_json(os.path.join(task, "meta.json"), {}) or {})
                if got != _frameworks().get(want_framework).name:
                    problems.append(f"{kind}: frozen on {got}, the run asks for {want_framework}")
                    continue
            try:
                require_lite(_json(os.path.join(task, "meta.json"), {}) or {}, f"{task}/meta.json")
            except SystemExit as exc:
                problems.append(f"{kind}: {exc}")
                continue
            status = _json(os.path.join(task, "freeze_status.json"), {}) or {}
            bad = [s for s in STEPS if not status.get(s, {}).get("ok")]
            if bad or layer.get("smoke") != "pass":
                problems.append(f"{kind}: freeze steps not ok: {bad or ['smoke']}")
                continue
            if fresh:
                retired += [f"{kind}: {x}" for x in fresh_contract(eval_dir, kind, task, stamp)]
                if reuse:
                    retired += [f"{kind}: {x}" for x in reuse_refs(eval_dir, kind, task)]
            if verify_static:
                r = subprocess.run([sys.executable, os.path.join(HERE, "verify_freeze.py"), "--task", task,
                                    "--static-only"], capture_output=True, text=True)
                if r.returncode:
                    tail = "\n".join((r.stdout + r.stderr).splitlines()[-15:])
                    problems.append(f"{kind}: verify_freeze --static-only failed:\n{tail}")
                    continue
            layers.append(dict(layer, task_dir=task))
            framework = framework or res.get("framework") or {}
            meta = _json(os.path.join(task, "meta.json"), {}) or {}
            fspec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
            gfx = gfx or res.get("device_gfx") or ""
            mgfx = mgfx or meta.get("gfx") or fspec.get("gfx") or ""
            cu = meta.get("cu_count")
            cus = cus or (cu if isinstance(cu, int) and not isinstance(cu, bool) and cu > 0 else 0)
    # U3: a top-k read as prev_topk_indices is never handed over unchecked (topk_handoff_problems)
    hp, hn = topk_handoff_problems({l["layer_kind"]: (l["task_dir"], _json(os.path.join(l["task_dir"], "meta.json"), {})
                                                      or {}) for l in layers})
    problems += hp
    retired += hn
    found = {l["layer_kind"] for l in layers}
    problems += [f"{k}: no frozen task in {eval_dir}/layers" for k in kinds if k not in found
                 and not any(p.startswith(f"{k}:") for p in problems)]
    if not dev and mgfx:
        dev = {"gfx": mgfx, "physical_cu_count": cus}
        retired.append(f"no device identity in {eval_dir}/plan_draft.json: gfx {mgfx} from the task metas")
    if not dev:
        problems.append(f"{eval_dir}/plan_draft.json has no device identity and no collected task meta records a gfx")
    return {"eval_dir": eval_dir, "device_gfx": dev.get("gfx") or gfx, "device_target": dev.get("target", ""),
            "device_name": dev.get("marketing_name", ""), "physical_cu_count": dev.get("physical_cu_count", 0),
            "framework": framework, "layers": layers,
            "smoke": "pass" if layers and not problems else "fail", "notes": "\n".join(problems + retired)}


def _env_pairs(items):
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            raise SystemExit(f"--env wants K=V, got {it!r}")
        out[k] = v
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = []
    if "--" in argv:
        i = argv.index("--")
        argv, flags = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--task", required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--target", required=True, help="<module>:<LayerClass>")
    p.add_argument("--index", type=int, required=True, help="representative layer index")
    p.add_argument("--layer-indices", required=True, help="comma list of the kind's layers")
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("--tp-groups", required=True)
    p.add_argument("--gpu-pool", required=True)
    p.add_argument("--contexts", required=True)
    p.add_argument("--widths", default=None, help="decode widths (sequences of one token; default 1; refused "
                   "with --spec-k)")
    p.add_argument("--spec-k", type=int, default=None, help="speculative decode: num_speculative_tokens k; the task "
                   "gets target_verify cases of q = k + 1 tokens per request (the serve flags must carry "
                   f"{SPEC_CONFIG_FLAG} with the same k)")
    p.add_argument("--verify-reqs", default="", help="with --spec-k: comma list of requests per verify batch "
                   "(width = reqs x (k + 1) tokens)")
    p.add_argument("--prefix", default="",
                   help="the layer's served module prefix, e.g. language_model.model.layers.4 (default: inferred from "
                        "the checkpoint's weight names through the architecture's hf_to_vllm_mapper; "
                        "LAYER_PREFIX_UNRESOLVED when it cannot be)")
    p.add_argument("--steps", type=int, default=8, help="decode tokens captured per context x width")
    p.add_argument("--capture-arg", action="append", default=[],
                   help="recorder flag, e.g. --boundaries a,b (repeat; freeze_spec.capture_args)")
    p.add_argument("--framework-info", default="", help="FRAMEWORK_INFO json ({name, commit, src_commit, image_digest})")
    p.add_argument("--framework", default="", help="vllm | sglang (default: --framework-info's name, else vllm)")
    p.add_argument("--gfx", default="")
    p.add_argument("--env", action="append", default=[], help="deployed environment K=V (repeat)")
    p.add_argument("--workload", default="")
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--ut-mode", default=UT_MODE,
                   help="lite (the only mode here): the reference is generated from facts + ut_manifest.json")
    p.add_argument("--weights-source", default=None, choices=("checkpoint",),
                   help="checkpoint (the default) = every leg loads layer L from the pruned checkpoint in memory")
    p.add_argument("--input-source", default=None,
                   help="prefix (the only source here, the default): the layer's inputs and KV history come from the "
                        "in-process truncated model (prefix_live)")
    p.add_argument("--tokens", default="text", choices=("random_ids", "text"),
                   help="input_source prefix: the token source the prefix model is fed (text = the default, USER_DECISIONS "
                        "D2 / D2b: prefix_live's built-in TEXT as one continuous token stream, each sequence's KV history "
                        "and decode tokens consecutive; random_ids = the capture's prompt id range, an option -- its random "
                        "decode tokens can give heavy-tailed single steps, design doc §13.9)")
    p.add_argument("--compress-ratios", default="",
                   help="input_source prefix: comma list of the layer's KV compress ratios (adds the compress-edge case)")
    p.add_argument("--random-draws", type=int, default=None,
                   help=f"draws per context of the random check (meta.random_draws); default {RANDOM_DRAWS_LITE}")
    p.add_argument("--synth-ref-timeout", type=int, default=None,
                   help="seconds of one live-reference generation (spec/meta synth_ref_timeout, read by the vendored "
                        "synth_ref.py; $MK_SYNTH_REF_TIMEOUT wins over it); default: estimated from the cases and "
                        "contexts, never below 3600")
    p.add_argument("--gpu-lock", default=os.environ.get("GPU_LOCK", ""))
    p.add_argument("--deterministic", action="store_true",
                   help="freeze under the known deterministic regime of (framework, model architecture, --gfx; "
                        "default the device.gfx of <eval_dir>/plan_draft.json) "
                        "(knowledge/deterministic_regimes.json) applied to the deployed flags / env given here; the "
                        "given ones stay the deployment regime (freeze_spec.deploy_regime)")
    p.add_argument("--deploy-regime", default="",
                   help='the deployment regime JSON {"serve_flags": [...], "env": {...}} when the flags / env given '
                        "here are already the freeze regime (freeze_plan.py from-kf passes it); default: the given ones")
    p.add_argument("--freeze-overrides", default="", help=argparse.SUPPRESS)   # from-kf: the overrides it applied
    p.add_argument("--no-preflight", action="store_true",
                   help="A4: skip the capture preflight (freeze_spec.preflight = false; env MK_FREEZE_PREFLIGHT=0 "
                        "skips it too)")
    r = sub.add_parser("_generate", help=argparse.SUPPRESS)   # prefix: generate under the GPU lock (step_generate)
    r.add_argument("--task", required=True)
    r = sub.add_parser("run")
    r.add_argument("--task", required=True)
    g = r.add_mutually_exclusive_group()
    g.add_argument("--from", dest="start", choices=STEPS, help="rerun this step and every later one")
    g.add_argument("--only", action="append", choices=STEPS, help="(re)run just these steps")
    s = sub.add_parser("status")
    s.add_argument("--task", required=True)
    s = sub.add_parser("result", help="print the PHASE=freeze return of this kind")
    s.add_argument("--task", required=True)
    c = sub.add_parser("collect", help="print the Freeze result of an EVAL_DIR frozen earlier")
    c.add_argument("--eval-dir", required=True)
    c.add_argument("--kinds", default="", help="comma list of layer kinds (default all)")
    c.add_argument("--verify-static", action="store_true", help="re-run verify_freeze --static-only per task")
    c.add_argument("--fresh-contract", action="store_true",
                   help="undo an earlier Contract of each kind (meta back to _pre_contract, its contracts/ and "
                        "stage_tasks/ dirs moved to <run>/retired_contracts/)")
    c.add_argument("--framework", default="", help="refuse kinds frozen on another framework (default: any)")
    c.add_argument("--reuse-refs", action="store_true",
                   help="with --fresh-contract: copy the newest retired ref_stages.py/stages.json that passed "
                        "check-refs on the same oracle into contracts/<kind>/prior_refs/")
    a = ap.parse_args(argv)

    if a.cmd == "collect":
        if a.reuse_refs and not a.fresh_contract:
            raise SystemExit("--reuse-refs needs --fresh-contract (without it the earlier contract stays in place)")
        res = collect(a.eval_dir, [k for k in a.kinds.split(",") if k], a.verify_static, a.fresh_contract,
                      a.reuse_refs, want_framework=a.framework)
        print(json.dumps(res, indent=2, default=str))
        return 0 if res["smoke"] == "pass" else 1

    if a.cmd == "init":
        if a.ut_mode != UT_MODE:
            ap.error(f"--ut-mode {a.ut_mode}: {DEV_TREE_HINT}")
        if (a.input_source or INPUT_SOURCE) != INPUT_SOURCE:
            ap.error(f"--input-source {a.input_source}: {DEV_TREE_HINT}")
        if not flags:
            raise SystemExit("pass the deployed serve flags after --")
        if not a.gpu_lock:
            raise SystemExit("--gpu-lock (or $GPU_LOCK) is required")
        task = os.path.abspath(a.task)
        os.makedirs(task, exist_ok=True)
        fw = json.loads(a.framework_info) if a.framework_info else {}
        if a.framework:
            name = _frameworks().get(a.framework).name
            if fw.get("name") and str(fw["name"]).lower() != name:
                raise SystemExit(f"--framework {name} but --framework-info names {fw['name']!r}")
            fw = dict(fw, name=name)
        elif fw.get("name"):
            _frameworks().get(fw["name"])
        det = detect_framework(task, fw, explicit=a.framework)
        if det and det.get("name") and not fw.get("name"):
            # nothing named a framework: the detected one (before fw_port: always vllm)
            fw = dict(fw, name=_frameworks().get(det["name"]).name)
        fw = record_packages(fw)
        env, applied = _env_pairs(a.env), []
        try:
            deploy = FR.check_regime(json.loads(a.deploy_regime), "--deploy-regime") if a.deploy_regime \
                else FR.regime_record(flags, env)
            if a.freeze_overrides:
                applied = [dict(x) for x in json.loads(a.freeze_overrides)]
            if a.deterministic:
                gfx = a.gfx
                if not gfx:     # the GUIDE's init passes no --gfx: the run's plan_draft.json (freeze_plan) has it
                    gfx, where = FR.plan_gfx(task)
                    if gfx:
                        print(f"[freeze_layer] --deterministic: gfx {gfx} from {where}", file=sys.stderr)
                ov = FR.deterministic_override(fw.get("name") or "vllm", FR.model_architecture(a.model), gfx)
                flags, env, more = FR.compose(flags, env, [("deterministic", ov)])
                applied += more
                if not ov.get("verified"):
                    print(f"[freeze_layer] --deterministic: entry {ov.get('key')} is not verified for this model "
                          f"({ov.get('evidence')})", file=sys.stderr)
        except (ValueError, TypeError) as exc:   # RegimeError, a malformed JSON
            raise SystemExit(f"freeze_layer init: {exc}")
        widths_arg = a.widths if a.widths is not None else ("" if a.spec_k else "1")
        if a.spec_k is not None:
            if str(fw.get("name") or "vllm").lower() != "vllm":
                raise SystemExit(f"--spec-k: target_verify cases are built for vLLM only (framework {fw.get('name')})")
            try:
                sk = serve_spec_k(flags)
            except ValueError as exc:
                raise SystemExit(str(exc))
            if a.spec_k < 1:
                ap.error("--spec-k must be >= 1")
            if sk != a.spec_k:
                raise SystemExit(f"--spec-k {a.spec_k} but the serve flags' {SPEC_CONFIG_FLAG} gives "
                                 f"num_speculative_tokens {sk}: pass the deployment's speculative config, e.g. "
                                 f"{SPEC_CONFIG_FLAG} '{{\"method\":\"mtp\",\"num_speculative_tokens\":{a.spec_k}}}'")
            if not [x for x in a.verify_reqs.split(",") if x.strip()]:
                ap.error("--spec-k needs --verify-reqs (requests per verify batch)")
            if [x for x in widths_arg.split(",") if x.strip()]:
                # vLLM's MambaHybridModelState hands a decode row of a speculative deployment num_decode_draft_tokens
                # 0 (not -1): the GDN / KDA builders run it as a spec row (state column num_accepted - 1, the conv
                # window shifted), not the plain decode the layer UT builds; such a case would check another path
                ap.error("--widths with --spec-k: a decode row of a speculative-decode deployment is a spec row "
                         "(0 drafts, the accepted offset applied), which the layer UT does not build; freeze its "
                         "target_verify batches only (--verify-reqs)")
        elif a.verify_reqs:
            ap.error("--verify-reqs needs --spec-k")
        elif str(fw.get("name") or "vllm").lower() == "vllm":
            try:
                sk = serve_spec_k(flags)
            except ValueError as exc:
                raise SystemExit(str(exc))
            if sk is not None:
                raise SystemExit(f"the serve flags carry {SPEC_CONFIG_FLAG} (num_speculative_tokens {sk}) but no "
                                 f"--spec-k: every decode row of that deployment is a spec row, not the plain decode "
                                 f"the layer UT builds; pass --spec-k {sk} --verify-reqs R,.. (target_verify cases)")
        if not [x for x in widths_arg.split(",") if x.strip()] and not a.spec_k:
            ap.error("--widths is empty and no --spec-k: nothing to freeze")
        spec = {"kind": a.kind, "target": a.target, "index": a.index,
                "layer_indices": [int(x) for x in a.layer_indices.split(",") if x],
                "model": os.path.abspath(a.model), "tp": a.tp, "tp_groups": a.tp_groups, "gpu_pool": a.gpu_pool,
                "contexts": [int(x) for x in a.contexts.split(",") if x],
                "widths": [int(x) for x in widths_arg.split(",") if x], "prefix": a.prefix, "steps": a.steps,
                "capture_args": a.capture_arg, "framework": fw, "gfx": a.gfx, "env": env,
                "workload": a.workload, "tol": a.tol, "gpu_lock": os.path.abspath(a.gpu_lock),
                "serve_flags": flags, "deploy_regime": deploy}
        if applied:     # A3: only when the freeze regime differs from the deployment's by an override
            spec["freeze_overrides"] = applied
        if a.no_preflight:
            spec["preflight"] = False
        _split_target(a.target)
        try:
            prefix, source, evidence = resolve_prefix(spec, a.prefix)
        except _served_prefix().PrefixUnresolved as exc:
            raise SystemExit(str(exc))
        spec.update(prefix=prefix, prefix_source=source, prefix_evidence=evidence)
        spec.update(ut_mode="lite", weights_source=a.weights_source or "checkpoint", input_source="prefix")
        spec.update(tokens=a.tokens, compress_ratios=[int(x) for x in a.compress_ratios.split(",") if x.strip()])
        if a.spec_k:    # only a verify spec carries the keys (a decode spec is byte-identical to before)
            spec.update(spec_k=int(a.spec_k), verify_reqs=[int(x) for x in a.verify_reqs.split(",") if x.strip()])
        if a.random_draws is not None:   # only when given
            if a.random_draws < 1:
                ap.error("--random-draws must be >= 1")
            spec["random_draws"] = int(a.random_draws)
        if a.synth_ref_timeout is not None:   # only when given (A1)
            if a.synth_ref_timeout < 1:
                ap.error("--synth-ref-timeout must be >= 1 (seconds)")
            spec["synth_ref_timeout"] = int(a.synth_ref_timeout)
        _write_json(os.path.join(task, "freeze_spec.json"), spec)
        print(json.dumps(spec, indent=2))
        return 0
    d = Driver(a.task)
    if a.cmd == "_generate":
        try:
            ok, detail = d.step_generate()
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        print("FREEZE_GENERATE: " + json.dumps({"ok": bool(ok), "detail": detail}))
        return 0 if ok else 1
    if a.cmd == "status":
        print(json.dumps(d.status, indent=2))
        return 0 if all(d.status.get(x, {}).get("ok") for x in STEPS) else 1
    if a.cmd == "result":
        print(json.dumps(d.result(), indent=2, default=str))
        return 0
    if a.only:
        return d.run(set(a.only), force=set(a.only))
    if a.start:
        return d.run(set(STEPS), force=set(STEPS[STEPS.index(a.start):]))
    return d.run(set(STEPS), force=set())


if __name__ == "__main__":
    sys.exit(main())
