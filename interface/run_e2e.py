#!/usr/bin/env python3
"""GEAK e2e runner — the ONLY entry point Hyperloom (or any external
orchestrator) calls.

Contract (stable, see interface/run_e2e.md):

    run_e2e.py <handoff.json> <result.json> [--dry-run]

* Reads ``handoff.json``  (external orchestrator -> e2e workflow).
* Maps the stable handoff fields onto ``e2e_workflow/e2e_workflow.js``
  args (this mapping is the ONLY thing that changes when the JS workflow's args
  evolve; the handoff/result JSON contract stays put).
* Invokes the JS workflow through the Claude Code ``Workflow`` tool (the JS
  workflow CANNOT be run with ``node`` directly — it needs the agent runtime's
  Workflow/agent/parallel/phase primitives, which are only exposed under
  ``--effort ultracode``). Prefers the Python ``claude_agent_sdk``; falls back
  to the ``claude -p`` CLI.
* Normalizes the workflow artifacts (``director_e2e_validation.json`` +
  ``baseline/bench_summary.json`` + ``final/``) into the stable ``result.json``.

All Claude-SDK / ``--effort`` / args-mapping detail lives HERE, inside this
repo, so the external caller only deals with two JSON files + one command
path. See interface/run_e2e.md for the full contract.
"""
from __future__ import annotations

import ast
import atexit
import functools
import glob
import gzip
import hashlib
import importlib.util
import json
import uuid as _uuid
import datetime as _dt
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    # Package import under pytest / module use.
    from interface.effective_config import _flag_map, _parse_env, resolve_effective_config
except ModuleNotFoundError:  # Direct: python interface/run_e2e.py ...
    from effective_config import _flag_map, _parse_env, resolve_effective_config

try:
    from interface import claude_trace_mirror
except ModuleNotFoundError:  # Direct: python interface/run_e2e.py ...
    import claude_trace_mirror

try:
    from interface import geak_outcome_report
except ModuleNotFoundError:  # Direct: python interface/run_e2e.py ...
    import geak_outcome_report

SCHEMA_VERSION = 2
KERNEL_JOURNEY_SCHEMA_VERSION = 1
E2E_CHECKPOINT_SCHEMA_VERSION = 2
E2E_CHECKPOINT_FILE = "e2e_validation.json"
E2E_CHECKPOINT_LEVELS = {
    "integrator",
    "config_sweep",
    "tuning_skillset",
    "final_pair",
}

# result.json must never state a speedup its own baseline/final pair
# contradicts. Anything beyond this absolute gap on final/baseline means the
# ratio was computed against a different pair than the one we report.
SPEEDUP_SELF_CONSISTENCY_TOL = 1e-3

# Headroom over an Amdahl estimate before an accuracy-gated win needs an
# independent measurement review. Exceeding it is not a correctness failure. Mirrors
# IMPLAUSIBLE_SPEEDUP_MARGIN in e2e_workflow.js (2.0 => must exceed 3x the
# ceiling); both sides MUST agree or the recovery path banks what the live path
# refuses, so this is the SINGLE source of truth: map_args() forwards it to the
# JS workflow (A.implausible_speedup_margin) and the recovery path reads the same
# constant. Overridable via env for tuning; validated finite/non-negative (an
# accepted nan/inf/negative would silently disable the guard) exactly like
# SAME_CONFIG_DIVERGENCE_WARN_PCT below.
try:
    IMPLAUSIBLE_SPEEDUP_MARGIN = float(
        os.environ.get("GEAK_IMPLAUSIBLE_SPEEDUP_MARGIN", "2.0")
    )
    if (
        not math.isfinite(IMPLAUSIBLE_SPEEDUP_MARGIN)
        or IMPLAUSIBLE_SPEEDUP_MARGIN < 0.0
    ):
        raise ValueError("implausible-speedup margin must be finite and non-negative")
except (TypeError, ValueError):
    IMPLAUSIBLE_SPEEDUP_MARGIN = 2.0

try:
    SAME_CONFIG_DIVERGENCE_WARN_PCT = float(
        os.environ.get("GEAK_SAME_CONFIG_DIVERGENCE_WARN_PCT", "3.0")
    )
    if (
        not math.isfinite(SAME_CONFIG_DIVERGENCE_WARN_PCT)
        or SAME_CONFIG_DIVERGENCE_WARN_PCT < 0.0
    ):
        raise ValueError("warning threshold must be finite and non-negative")
except (TypeError, ValueError):
    SAME_CONFIG_DIVERGENCE_WARN_PCT = 3.0

BASELINE_ALIGNMENT_BEGIN = "<!-- GEAK_BASELINE_ALIGNMENT_BEGIN -->"
BASELINE_ALIGNMENT_END = "<!-- GEAK_BASELINE_ALIGNMENT_END -->"
SHARED_KB_PRIOR_BEGIN = "<!-- GEAK_SHARED_KB_PRIOR_BEGIN -->"
SHARED_KB_PRIOR_END = "<!-- GEAK_SHARED_KB_PRIOR_END -->"
EXTRACT_MANIFEST_FILE = "extract_manifest.json"

# interface/ is a sibling of e2e_workflow/ under the repo root.
INTERFACE_DIR = Path(__file__).resolve().parent
GEAK_ROOT = INTERFACE_DIR.parent
E2E_DIR = GEAK_ROOT / "e2e_workflow"
E2E_SCRIPT = E2E_DIR / "e2e_workflow.js"
BENCH_SCRIPT = E2E_DIR / "scripts" / "bench_e2e.sh"
BENCH_SUMMARIZE_SCRIPT = E2E_DIR / "scripts" / "bench_summarize.py"
# Products with a `product:` section in roofline/peaks.md; keep in sync with it
# and with RDNA4_SERVING_PRODUCTS in e2e_workflow/e2e_workflow.js.
RDNA4_SERVING_PRODUCTS = frozenset({"r9700", "r9600d"})
# ISAs whose E2E backend is vLLM-only (E2E_FAMILY vllmOnly in e2e_workflow.js): the RDNA 3.5 APUs.
VLLM_ONLY_ISA_RE = re.compile(r"gfx115\d")
GPU_IDENTITY_SCRIPT = GEAK_ROOT / "scripts" / "gpu_identity.py"
RUN_REAPER_SCRIPT = E2E_DIR / "scripts" / "run_reaper.py"
# run_reaper.MARK_ENV: every process this run starts inherits it, which is how the run's exit finds them.
RUN_MARK_ENV = "GEAK_E2E_RUN_MARK"

# Workflow primitives are only available at this effort tier (see README).
CLAUDE_EFFORT = os.environ.get("GEAK_CLAUDE_EFFORT", "ultracode")
CLAUDE_MODEL = os.environ.get("GEAK_CLAUDE_MODEL", "claude-opus-4-8")
# WebSearch/WebFetch are required by the Deep Research Agent (kernel_workflow's opt-in `Research`
# phase, args.dra_enabled=true): its per-question research agents do native web research. They are
# harmless when the DRA is off (nothing opts into them) — the reason v4 previously "had no websearch"
# is simply that no tool was on the allowlist. The allowlist is the union of tools any agent in the
# (possibly nested) Workflow session may call, so listing them here makes them available to the
# kernel_workflow research agents the e2e pipeline drives. (For a standalone `claude -p ... Workflow`
# invocation of kernel_workflow with dra_enabled, pass the same names via --allowed-tools.)
ALLOWED_TOOLS = ["Workflow", "Bash", "Read", "Write", "WebSearch", "WebFetch"]

# Public claude builds (>=2.1.x) REJECT "--effort ultracode". The Workflow /
# parallel / phase primitives that e2e_workflow.js needs are instead gated behind
# the `enableWorkflows` + `ultracode` settings keys (the highest-priority "flag
# settings" layer, == CLI `--settings`). Inject them so the Workflow tool truly
# executes the JS pipeline instead of the agent merely "backgrounding" it.
VALID_EFFORTS = {"low", "medium", "high", "xhigh", "max"}
WORKFLOW_SETTINGS = os.environ.get(
    "GEAK_CLAUDE_SETTINGS",
    json.dumps({"enableWorkflows": True, "ultracode": True}),
)
# Override which claude binary the SDK drives. The claude_agent_sdk otherwise
# prefers its OWN bundled CLI (claude_agent_sdk/_bundled/claude) over $PATH, so
# swapping the system claude alone has no effect on the SDK path. Set
# GEAK_CLAUDE_BIN to pin a specific build (e.g. an older native version).
CLAUDE_BIN = os.environ.get("GEAK_CLAUDE_BIN", "").strip()

# --- Swappable agent backend (standalone runtime) --------------------------
# When a backend is selected — explicitly via GEAK_AGENT_BACKEND (e.g. "codex")
# or derived from a configured provider key (see _derive_agent_from_env below) —
# the JS workflow is NOT run through Claude Code's Workflow tool. Instead it runs
# on the standalone Node runtime (interface/runtime/engine/run_workflow.mjs), which
# re-implements the Workflow globals (agent/parallel/pipeline/phase/workflow)
# itself and dispatches each agent() call to the named backend's one-shot CLI
# (codex exec / claude -p). This is what lets GEAK use a CLI that cannot itself
# orchestrate parallel/nested subagents — the runtime does all of that.
# With no backend selected AND no provider key configured, the original
# Claude/Workflow path below runs byte-for-byte unchanged.
AGENT_BACKEND = os.environ.get("GEAK_AGENT_BACKEND", "").strip()   # == --agent (back-compat alias)
AGENT_PROFILE = os.environ.get("GEAK_AGENT_PROFILE", "").strip()   # a registry profile = (agent, model)
AGENT_MODEL = os.environ.get("GEAK_MODEL", "").strip()             # override the model axis
RUNTIME_SCRIPT = INTERFACE_DIR / "runtime" / "engine" / "run_workflow.mjs"
RUNTIME_REGISTRY = INTERFACE_DIR / "runtime" / "engine" / "registry.json"
NODE_BIN = os.environ.get("GEAK_NODE_BIN", "node")


# Credential-derived backend, mirroring deriveAgentFromEnv() in runtime/engine/config.mjs:
# configuring a provider key is by itself enough to select the CLI that key
# belongs to, so a key-only setup does not additionally have to set
# GEAK_AGENT_BACKEND. Both the trigger names and the per-agent credential sides
# are read from registry.json — the same data the JS side uses — so the two can
# never disagree about which keys mean what. A key selects its own agent only
# when no OTHER agent's side is configured (hyperloom's is_openai_only() shape
# test); an ambiguous environment keeps the native Claude path rather than
# hijacking it. GEAK_AGENT_AUTO=0 opts out.
def _side_env_names(agent: dict) -> list[str]:
    triggers = [(p or {}).get("trigger_env") for p in agent.get("provider_autoselect") or []]
    return [*(agent.get("credential_env") or []), *[t for t in triggers if t]]


def _derive_agent_from_env() -> str:
    if os.environ.get("GEAK_AGENT_AUTO", "1").strip().lower() in {"0", "false", "no"}:
        return ""
    if AGENT_BACKEND or AGENT_PROFILE:      # explicit selection always wins
        return ""
    try:
        reg = json.loads(RUNTIME_REGISTRY.read_text())
    except Exception:
        return ""                            # no registry -> native Claude path
    agents = (reg.get("agents") or {}).items()
    configured = {
        name for name, agent in agents
        if any(os.environ.get(v, "").strip() for v in _side_env_names(agent))
    }
    triggered = next(
        (
            name for name, agent in agents
            for prov in agent.get("provider_autoselect") or []
            if (prov or {}).get("trigger_env")
            and os.environ.get(prov["trigger_env"], "").strip()
        ),
        "",
    )
    if not triggered:
        return ""
    return triggered if configured <= {triggered} else ""


AUTO_BACKEND = _derive_agent_from_env()
# The backend actually used, however it was chosen. Passed to run_workflow.mjs as
# an explicit --agent so the JS layer never re-derives and lands somewhere else.
EFFECTIVE_BACKEND = AGENT_BACKEND or AUTO_BACKEND
# Take the standalone-runtime path when an agent (explicit or derived) or a
# profile is selected.
USE_RUNTIME = bool(EFFECTIVE_BACKEND or AGENT_PROFILE)

# Background-task completion race (see _invoke_via_sdk completion gate):
# when the SDK turn "looks done" (a background task notified terminal + the
# main turn produced a ResultMessage) but the workflow has NOT yet written its
# authoritative on-disk terminal marker, the workflow may still be finishing a
# DETACHED leg (e.g. the integrate A/B reference/candidate bench). Tearing the
# runner down here orphans that leg and discards a still-completing measurement.
# Instead we keep the persistent SDK client open (which keeps the CLI + the
# backgrounded workflow alive) and poll the disk for the terminal marker for a
# BOUNDED grace window. The outer anyio.fail_after(timeout_s) is the ultimate
# backstop, so this can never exceed the run's hard budget.
DONE_GRACE_S = float(os.environ.get("GEAK_DONE_GRACE_S", "1800"))
DONE_POLL_S = float(os.environ.get("GEAK_DONE_POLL_S", "15"))

# Claude Code keeps this run's ENTIRE LLM ledger under its own home, which the
# launching environment picks and which on a container is routinely an overlay
# that dies with the container. These two pieces of state let the run copy that
# ledger into its own (durable) eval_dir as it goes. See claude_trace_mirror.
_LAST_SDK_SESSION: dict[str, str] = {}
# Every ResultMessage the session emitted: Claude Code's own cost for the session so far. The ledger
# checks its computed cost against the last one (llm_ledger.sdk_check). Several can arrive: a
# background workflow can outlive the first turn's result, which then covers only part of the run.
_SDK_RESULTS: list[dict] = []
_MIRROR_STATE: dict[str, float] = {"t": 0.0}
_RUN_EXP_ROOT: dict[str, str] = {}

# Seconds between mid-run mirror passes. `_emit` is the guaranteed final shot,
# but a container destroyed at hour 12 of 18 never runs atexit handlers and
# never delivers SIGTERM, so the ledger has to be copied while the run lives.
# 0 disables the mid-run pass.
TRACE_MIRROR_EVERY_S = float(os.environ.get("GEAK_TRACE_MIRROR_INTERVAL_S", "900"))


def _note_session_id(msg: object) -> None:
    """Record the SDK session id if this message carries one.

    Module-level (rather than inline in the message loop) so it is testable
    without importing ``claude_agent_sdk``. A message type that has no such
    attribute, a ``None``, or a non-string all degrade to a no-op: there is no
    path here that raises into the message loop.

    Args:
        msg: Any SDK message object or decoded CLI payload.
    """
    sid = getattr(msg, "session_id", None)
    if not isinstance(sid, str) and isinstance(msg, dict):
        sid = msg.get("session_id")
    if isinstance(sid, str) and sid.strip():
        _LAST_SDK_SESSION["session_id"] = sid.strip()


def _note_sdk_result(msg: object) -> None:
    """Record a ResultMessage's cost and per-model usage, stamped with when it arrived.

    Accepts the SDK object or the CLI's ``--output-format json`` payload. Anything else, or a
    payload without ``total_cost_usd``, is a no-op; nothing here can raise into the message loop.

    Args:
        msg: Any SDK message object or decoded CLI payload.
    """
    get = msg.get if isinstance(msg, dict) else (lambda k, d=None: getattr(msg, k, d))
    try:
        cost = get("total_cost_usd")
        if not isinstance(cost, (int, float)):
            return
        _SDK_RESULTS.append({
            "captured_at_unix": time.time(),
            "session_id": get("session_id"),
            "total_cost_usd": float(cost),
            "model_usage": get("model_usage") or get("modelUsage") or {},
            "num_turns": get("num_turns"),
            "is_error": get("is_error"),
            "subtype": get("subtype"),
        })
    except Exception:  # pragma: no cover - telemetry must not end a run
        pass


def _write_sdk_results(eval_dir: object) -> None:
    """Persist ``_SDK_RESULTS`` to ``<eval_dir>/reports/sdk_results.json``. Never raises."""
    if not eval_dir or not _SDK_RESULTS:
        return
    try:
        out = Path(eval_dir) / "reports" / "sdk_results.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_SDK_RESULTS, indent=2, default=str) + "\n", encoding="utf-8")
    except Exception:  # pragma: no cover
        pass


BACKGROUND_TASKS_ENV = "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"


def _foreground_wait_env() -> dict[str, str]:
    """Turn Claude Code background tasks off unless the operator chose a value.

    Role agents wait out hour-long serving legs in foreground Bash calls. With
    background tasks on, Claude Code 2.1.310+ refuses a call that starts with
    ``sleep N`` (N >= 25) and steers the agent to Monitor/``run_in_background``,
    whose notification arrives after a workflow agent's turn has ended, and a
    turn ending is that agent's return.

    Returns:
        ``{BACKGROUND_TASKS_ENV: "1"}``, or ``{}`` when it is already set.
    """
    if BACKGROUND_TASKS_ENV in os.environ:
        return {}
    return {BACKGROUND_TASKS_ENV: "1"}


def _sdk_child_env() -> dict[str, str]:
    """Build the environment overlay for the Claude Code child process.

    Module-level so it is testable without importing ``claude_agent_sdk``.

    ``GEAK_CLAUDE_CONFIG_DIR`` is deliberately opt-in rather than defaulted to
    a per-run directory: the Claude config dir holds OAuth credentials,
    settings, plugins and cross-run session resume, so pointing a fresh empty
    one at every run trades a working login for durability the trace mirror
    already provides unconditionally. Set it only with a seeded directory.

    Returns:
        Variables to overlay on the child's environment.
    """
    env: dict[str, str] = {}
    # Claude Code refuses bypassPermissions under root unless it is running
    # in an explicit sandbox. Scope this to the SDK child process only.
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env["IS_SANDBOX"] = "1"
    config_dir = os.environ.get("GEAK_CLAUDE_CONFIG_DIR", "").strip()
    if config_dir:
        env["CLAUDE_CONFIG_DIR"] = config_dir
    run_mark = os.environ.get(RUN_MARK_ENV, "")
    if run_mark:
        env[RUN_MARK_ENV] = run_mark
    env.update(_foreground_wait_env())
    return env


def _mirror_trace(eval_dir: object, *, throttle: bool = False) -> dict:
    """Mirror this run's Claude ledger into ``eval_dir``.

    Args:
        eval_dir: This run's eval dir. Falsy values are a no-op.
        throttle: When true, do nothing unless ``TRACE_MIRROR_EVERY_S`` has
            elapsed since the last pass. Uses a monotonic clock, so a burst of
            task notifications costs one mirror.

    Returns:
        The mirror receipt, or a status dict explaining why nothing was done.
        Never raises — telemetry must not be able to end a run.
    """
    if not eval_dir:
        return {"status": "no_eval_dir"}
    _write_sdk_results(eval_dir)
    if throttle:
        if TRACE_MIRROR_EVERY_S <= 0:
            return {"status": "disabled"}
        now = time.monotonic()
        if now - _MIRROR_STATE["t"] < TRACE_MIRROR_EVERY_S:
            return {"status": "throttled"}
        _MIRROR_STATE["t"] = now
    try:
        return claude_trace_mirror.mirror_run_trace(
            eval_dir,
            exp_root=_RUN_EXP_ROOT.get("exp_root") or None,
            session_id=_LAST_SDK_SESSION.get("session_id"),
            render=not throttle,
        )
    except Exception as exc:  # pragma: no cover - mirror_run_trace catches its own
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Serving-launch FIDELITY: backend-agnostic knob -> per-adapter CLI flag map.
# ---------------------------------------------------------------------------
# Each serving adapter (scripts/adapters/<backend>.sh) names the same physical
# knob differently (max context window, GPU-memory headroom). This map lets ONE
# generic fold translate the handoff's structured fidelity knobs into whatever
# the CURRENT backend expects — so a new backend is a one-line map entry, never a
# case-by-case patch. A knob whose backend has no mapping is left to the adapter
# default (we never guess a flag name for an unknown stack).
_SERVING_FIDELITY_FLAGS: dict[str, dict[str, str]] = {
    "vllm": {"max_model_len": "--max-model-len", "mem_fraction": "--gpu-memory-utilization"},
    "sglang": {"max_model_len": "--context-length", "mem_fraction": "--mem-fraction-static"},
    "atom": {"max_model_len": "--max-model-len", "mem_fraction": "--gpu-memory-utilization"},
}


def _flag_present(server_args: str, flag: str) -> bool:
    """True when ``flag`` already appears in a server-args string.

    Matches both the ``--flag value`` and ``--flag=value`` forms so an explicit
    caller choice is never silently duplicated/overridden by the fidelity fold.

    Args:
        server_args: The server-args string to scan.
        flag: The flag to look for, INCLUDING leading dashes (e.g. ``--max-model-len``).

    Returns:
        Whether the flag is already present.
    """
    if not server_args or not flag:
        return False
    try:
        toks = shlex.split(server_args)
    except ValueError:
        toks = server_args.split()
    prefix = flag + "="
    return any(t == flag or t.startswith(prefix) for t in toks)


def _fold_serving_fidelity_flags(
    server_args: str,
    *,
    backend: str,
    max_model_len: int = 0,
    mem_fraction: float = 0.0,
) -> str:
    """Fold serving-fidelity knobs into a server-args string as backend flags.

    The e2e workflow applies ``initial_extra_server_args`` (JS ``INIT_FLAGS`` ->
    ``curFlags``) to EVERY serving launch — baseline, config sweep, integrate
    ref/cand, and validation — so folding the orchestrator's max-model-len /
    gpu-mem-util here makes GEAK launch the IDENTICAL vLLM/sglang engine that
    Hyperloom measured, WITHOUT the JS or the adapters needing a per-knob change
    (see #805: a slower default stack silently eats the kernel win e2e). Generic
    and non-destructive:

      * translates each knob to the CURRENT backend's flag via
        ``_SERVING_FIDELITY_FLAGS`` (unknown backend => returned untouched),
      * NEVER overrides a flag the caller already set (explicit config wins),
      * appends nothing when a knob is unset => byte-identical to the input.

    Args:
        server_args: The seed server-args string (Hyperloom accepted_flags).
        backend: The serving backend ("vllm" | "sglang" | ...).
        max_model_len: Resolved max-model-len (<=0 => omitted).
        mem_fraction: Resolved gpu-memory-utilization / mem-fraction (<=0 => omitted).

    Returns:
        The server-args string with the resolved, non-duplicate knobs appended.
    """
    fmap = _SERVING_FIDELITY_FLAGS.get(str(backend or "").strip().lower())
    if not fmap:
        return str(server_args or "")
    out = str(server_args or "").strip()

    pending: list[tuple[str, str]] = []
    try:
        mml = int(max_model_len or 0)
    except (TypeError, ValueError):
        mml = 0
    if mml > 0 and fmap.get("max_model_len"):
        pending.append((fmap["max_model_len"], str(mml)))
    try:
        mem = float(mem_fraction or 0.0)
    except (TypeError, ValueError):
        mem = 0.0
    if mem > 0 and fmap.get("mem_fraction"):
        pending.append((fmap["mem_fraction"], f"{mem:g}"))

    for flag, val in pending:
        if not _flag_present(out, flag):
            out = (out + " " + flag + " " + val).strip()
    return out


# ---------------------------------------------------------------------------
# handoff (stable)  ->  e2e_workflow.js args (volatile, owned here)
# ---------------------------------------------------------------------------
def _as_float(v, default: float = 0.0) -> float:
    """Coerce a JSON-ish value to a float, defaulting rather than raising.

    Used on gate arithmetic over agent-authored JSON, where a number can arrive as a string or as
    null. Defaulting to 0.0 makes a malformed value fail a `> 1.0` gate, which is the safe direction:
    an unreadable speedup is not evidence of a win.
    """
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _as_bool(v) -> bool:
    """Coerce a handoff value to a bool.

    Callers hand us real JSON booleans, the strings "true"/"false"/"1"/"0"/"yes"/"no", or numbers.
    The workflow args are string-typed ("true"/"false"), so normalise here rather than at each site;
    an unrecognised value is truthy-tested, which keeps a default-ON knob ON rather than silently
    disabling a phase on a typo.
    """
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("false", "0", "no", "off", ""):
            return False
        if s in ("true", "1", "yes", "on"):
            return True
    return bool(v)


def _targeting_shape(h: dict) -> tuple[int, int, str]:
    """Resolve the ISL/OSL the KERNEL agents should optimize against.

    The bench client no longer measures with these -- an AgentX handoff drives
    aiperf's trace replay, which owns the sequence lengths. But the agents still
    read isl/osl as the analytic serving call model when they synthesize
    GEMM/attention shapes, so on a trace replay the synthetic 1024/1024
    defaults would aim the whole search orders of magnitude below the real load
    (a trace corpus's average input length dwarfs a synthetic prompt). The real
    figure is deliberately not quoted here: it moves with the corpus, the
    tokenizer and the window, so it is measured, never asserted.

    ``workload_spec.observed_isl/observed_osl`` carry the shape the orchestrator
    MEASURED on its own baseline. Prefer them; fall back to the synthetic
    workload block when they are absent so non-AgentX runs are untouched.

    Returns ``(isl, osl, provenance)``.
    """
    workload = h.get("workload") or {}
    syn_isl = int(workload.get("isl", 1024) or 1024)
    syn_osl = int(workload.get("osl", 1024) or 1024)
    spec = h.get("workload_spec")
    if not isinstance(spec, dict) or str(spec.get("kind") or "") != WORKLOAD_KIND_AGENTX:
        return syn_isl, syn_osl, "handoff_workload"
    try:
        obs_isl = int(spec.get("observed_isl") or 0)
        obs_osl = int(spec.get("observed_osl") or 0)
    except (TypeError, ValueError):
        obs_isl = obs_osl = 0
    if obs_isl <= 0 or obs_osl <= 0:
        # Not an error, and no longer a dead end: the workflow measures the shape
        # it actually served off its own baseline and adopts it before any kernel
        # work is scheduled (adoptMeasuredShape). So the honest label here is
        # "pending", which the workflow reads as "you may replace me", not
        # "synthetic_fallback", which reads as a decision already made.
        sys.stderr.write(
            "note: AgentX workload carries no observed_isl/observed_osl, so the "
            f"kernel-targeting shape starts at the synthetic {syn_isl}/{syn_osl} "
            "and is replaced by what the baseline actually serves. Pass "
            "observed_isl/observed_osl only to target a regime deliberately.\n"
        )
        return syn_isl, syn_osl, "agentx_pending_baseline"
    return obs_isl, obs_osl, "agentx_observed"


# Same map as scripts/gpu_identity.py TARGET_GFX (test_run_e2e_dispatch checks it).
_TARGET_GFX = {"r9700": "gfx1201", "r9600d": "gfx1201", "w7900": "gfx1100"}
# ISAs that enable nothing without their product: unknown boards are refused.
_PRODUCT_REQUIRED_GFX = {"gfx1100": "w7900"}


def _rocminfo_available() -> bool:
    return bool(shutil.which("rocminfo")) or Path("/opt/rocm/bin/rocminfo").is_file()


def _probe_gpu_identity() -> dict[str, Any]:
    """Read GEAK_GPU_IDENTITY_JSON, else run the structured rocminfo probe."""
    env_identity = os.environ.get("GEAK_GPU_IDENTITY_JSON", "").strip()
    if env_identity:
        try:
            return json.loads(env_identity)
        except json.JSONDecodeError as error:
            raise ValueError("GEAK_GPU_IDENTITY_JSON is not valid JSON") from error
    proc = subprocess.run(
        [sys.executable, str(GPU_IDENTITY_SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "identity probe failed").strip()
        raise RuntimeError(
            "GPU identity must be established before E2E policy selection: "
            f"{detail}. Pass expected_gfx and expected_target explicitly if "
            "this host cannot run rocminfo."
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("GPU identity probe returned invalid JSON") from error


@functools.lru_cache(maxsize=None)
def _read_node_state(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"!!! MULTI_NODE_STATE={path}: {exc}")
    if not isinstance(doc, dict):
        raise SystemExit(f"!!! MULTI_NODE_STATE={path}: not a JSON object")
    return doc


def _node_state() -> dict:
    """The document MULTI_NODE_STATE names ({} when unset): how Hyperloom hands GEAK a
    multi-node deployment. Read here only; the workflow sees args.multinode, mn.py the pin."""
    path = os.environ.get("MULTI_NODE_STATE", "").strip()
    return _read_node_state(path) if path else {}


def _spec_from_node_state(doc: dict, h: dict) -> dict:
    """MULTI_NODE_STATE as the serving block mn.py normalizes: one node per engine pod with its
    launch_command (one pod = one replica), the router pod apart. Renaming only; mn.py validates."""
    def need(key):
        if doc.get(key) in (None, "", []):
            raise SystemExit(f"!!! MULTI_NODE_STATE names no {key}")
        return doc[key]

    # backend names the serving stack; sglangrouter's engines are sglang.
    stack, framework = str(need("backend")).strip(), str(h.get("framework") or "sglang").strip()
    backend = {"sglangrouter": "sglang"}.get(stack, stack)
    if backend != framework:
        raise SystemExit(f"!!! MULTI_NODE_STATE backend {backend!r} but the handoff's framework is {framework!r}")
    pods = need("pods")
    if not isinstance(pods, list) or not all(isinstance(p, dict) for p in pods):
        raise SystemExit("!!! MULTI_NODE_STATE pods must be a list of objects")
    routers = [p for p in pods if p.get("role") == "router"]
    engines = [p for p in pods if p.get("role") != "router"]
    if len(routers) > 1 or not engines:
        raise SystemExit("!!! MULTI_NODE_STATE needs at least one engine pod and at most one router pod")
    url = urllib.parse.urlsplit(str(need("service_url")))
    if not url.hostname or not url.port:
        raise SystemExit(f"!!! MULTI_NODE_STATE service_url {doc['service_url']!r} names no host:port")
    front = routers[0] if routers else engines[0]
    # A name (a k8s Service) gives only the port: the client dials that pod, whose reach check covers.
    if url.hostname != str(front.get("podIP")) and _mn_module().is_ip(url.hostname):
        raise SystemExit(f"!!! MULTI_NODE_STATE service_url host {url.hostname} is not the "
                         f"{'router' if routers else 'first engine'} pod {front.get('podIP')}")
    ssh = {"user": str(doc.get("ssh_user") or "root"),
           **({"port": int(doc["ssh_port"])} if doc.get("ssh_port") else {}),
           **({"key": str(doc["ssh_key_path"])} if doc.get("ssh_key_path") else {}),
           **({"known_hosts": str(doc["ssh_known_hosts"])} if doc.get("ssh_known_hosts") else {}),
           **({"prefix": str(doc["ssh_prefix"])} if doc.get("ssh_prefix") else {})}

    def pod(p: dict) -> dict:
        for key in ("podIP", "launch_command"):
            if not p.get(key):
                raise SystemExit(f"!!! MULTI_NODE_STATE pod {p.get('podIP') or p!r} names no {key}")
        own = {**({"port": int(p["sshPort"])} if p.get("sshPort") and int(p["sshPort"]) != ssh.get("port") else {}),
               **({"user": str(p["sshUser"])} if p.get("sshUser") and p["sshUser"] != ssh["user"] else {})}
        return {"host": str(p["podIP"]), "launch_command": str(p["launch_command"]), **({"ssh": own} if own else {}),
                **({"gpu_ids": p["gpuIds"]} if p.get("gpuIds") not in (None, "", []) else {})}

    pd = str(doc.get("pd_mode") or "none").strip().lower() == "disaggregated"
    shared = str(need("user_data_path")).rstrip("/")
    # One pin per set of machines: two clusters on one shared_fs must not overwrite each other's.
    cluster = hashlib.sha1(",".join(sorted(str(p.get("podIP")) for p in pods)).encode()).hexdigest()[:12]
    block = {"topology": "pd_disagg" if pd else "tp_span", "shared_fs": shared,
             "state": f"{shared}/pins/mn_state_{cluster}.json",
             "backend": backend, "model": h.get("model_path") or "", "ssh": ssh, "serve_port": url.port,
             "nodes": [{**pod(p), **({"role": p.get("role")} if pd else {})} for p in engines]}
    if pd:
        gpus = int(need("gpus_per_node"))
        block["tp_by_role"] = {"prefill": gpus, "decode": gpus}
        block["replicas_by_role"] = {r: sum(1 for p in engines if p.get("role") == r) or 1
                                     for r in ("prefill", "decode")}
    if routers:
        block["router"] = pod(routers[0])
    return block


def _multinode(h: dict) -> dict:
    """The serving block MULTI_NODE_STATE describes, else {} (GEAK's own host)."""
    doc = _node_state()
    return _spec_from_node_state(doc, h) if doc else {}


@functools.lru_cache(maxsize=None)
def _mn_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "geak_mn", E2E_DIR / "scripts" / "multi_node" / "mn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mn_spec(h: dict) -> dict:
    """The MULTI_NODE_STATE block as mn.py normalizes it ({} on one host); a bad one stops the run."""
    mn = _multinode(h)
    if not mn:
        return {}
    try:
        return _mn_module().normalize_spec(mn, h.get("tp", 1))
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"!!! MULTI_NODE_STATE: {exc}")


def _multinode_block(ps_args: dict) -> dict:
    """The block the workflow serves on: args.multinode, else the carried state's (MN_ARG in the JS)."""
    for mn in (ps_args.get("multinode"), (ps_args.get("state") or {}).get("multinode")):
        if isinstance(mn, dict) and mn.get("nodes"):
            return mn
    return {}


def _mn_relayed(block: dict) -> dict:
    """``block`` without its launch commands (mn.py relayed)."""
    return _mn_module().relayed(block)


def _multinode_check(ps_args: dict) -> dict:
    """``mn.py check`` on the workflow's block: probes the machines, writes the pin, returns the verdict.

    Run here, not in the workflow: a Workflow script cannot spawn a process. The pin reaches
    the workflow only as GEAK_MN_STATE in this process's environment (apply_bench_launcher).
    The caller hands over its machines with its own service still up: the check stops it
    (GEAK_MN_TAKEOVER, default 1 here) and every leg relaunches from the pods' commands."""
    block = _multinode_block(ps_args)
    if block.get("commands_in_pin"):
        return {"verdict": "refused", "problems": [
            "the multinode block carried from an earlier invocation has no launch commands (they stayed "
            "in its pin): pass MULTI_NODE_STATE"]}
    spec = {**block, "tp": ps_args.get("tp", 1), "work_dir": ps_args["eval_dir"]}
    try:
        proc = subprocess.run(
            [sys.executable, str(E2E_DIR / "scripts" / "multi_node" / "mn.py"), "check"],
            env={**os.environ, "GEAK_MN_SPEC": json.dumps(spec),
                 "GEAK_MN_TAKEOVER": os.environ.get("GEAK_MN_TAKEOVER", "1")},
            capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired as exc:
        return {"verdict": "refused", "problems": [f"mn.py check timed out: {exc}"]}
    sys.stderr.write(proc.stdout + proc.stderr)
    tag = _mn_module().CHECK_TAG
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith(tag)), "")
    try:
        verdict = json.loads(line[len(tag):]) if line else None
    except ValueError:
        verdict = None
    if proc.returncode != 0 or not isinstance(verdict, dict) or verdict.get("verdict") != "ok":
        problems = (verdict or {}).get("problems") or [
            f"mn.py check exited {proc.returncode} without a verdict: "
            f"{(proc.stderr or proc.stdout)[-2000:]}"]
        return {"verdict": "refused", "problems": problems}
    return verdict


def _rank_layout(h: dict) -> list[dict]:
    """Per-rank engine TP and cards ([] on one host), from mn.py's rank_layout."""
    return _mn_spec(h).get("layout") or []


def _multinode_gpu_identity(h: dict) -> dict:
    """The pinned machines' GPU identity; they must all agree."""
    spec = _mn_spec(h)
    mod = _mn_module()
    state = {"topology": spec["topology"], "ssh": spec["ssh"], "nodes": []}
    targets = mod.spec_targets(spec)
    script = mod.python_by_content(str(GPU_IDENTITY_SCRIPT))
    replies = mod.ssh_each(state, [(t, script, 120) for t in targets])
    found = {}
    for t, r in zip(targets, replies):
        try:
            if r["rc"] != 0:
                raise ValueError((r.get("err") or r["out"] or "identity probe failed").strip()[-500:])
            found[t["ip"]] = json.loads(r["out"].splitlines()[-1])
        except (ValueError, IndexError) as error:
            raise RuntimeError(
                f"GPU identity must be established before E2E policy selection: {t['ip']}: {error}. "
                "Pass expected_gfx and expected_target explicitly if the nodes cannot run rocminfo."
            ) from error
    keys = ("gfx", "target", "marketing_name", "physical_cu_count")
    if len({json.dumps([v.get(k) for k in keys]) for v in found.values()}) > 1:
        raise RuntimeError("the pinned machines have different GPUs: " + "; ".join(
            f"{ip} {[v.get(k) for k in keys]}" for ip, v in found.items()))
    return next(iter(found.values()))


def _expected_gpu_identity(h: dict) -> dict[str, Any]:
    """Resolve policy identity before the workflow chooses backend or knowledge.

    A caller may explicitly pin the expected ISA/product. Otherwise the shared
    structured rocminfo parser establishes both. A bare gfx1201 remains product
    `unknown`; exact R9700 and R9600D detection produces the corresponding
    product target without establishing serving-policy qualification. A bare
    gfx1100 is refused: only the exact Radeon Pro W7900 (`w7900`) runs on it,
    and an explicit `w7900` must agree with the probe whenever one is available.
    """
    explicit_gfx = str(h.get("expected_gfx") or "").strip().lower()
    explicit_target = str(h.get("expected_target") or "").strip().lower()
    if explicit_gfx or explicit_target:
        if not explicit_gfx or not explicit_target:
            raise ValueError(
                "expected_gfx and expected_target must be supplied together"
            )
        if not re.fullmatch(r"gfx[0-9a-f]+", explicit_gfx):
            raise ValueError(f"invalid expected_gfx: {explicit_gfx!r}")
        if explicit_target not in RDNA4_SERVING_PRODUCTS | {"w7900", "unknown"}:
            raise ValueError(
                "expected_target must be 'r9700', 'r9600d' or 'unknown', "
                "or 'w7900' with expected_gfx=gfx1100"
            )
        required_gfx = _TARGET_GFX.get(explicit_target)
        if required_gfx and explicit_gfx != required_gfx:
            raise ValueError(
                f"expected_target={explicit_target} requires expected_gfx={required_gfx}"
            )
        required_target = _PRODUCT_REQUIRED_GFX.get(explicit_gfx)
        if required_target and explicit_target != required_target:
            raise ValueError(
                f"expected_gfx={explicit_gfx} requires expected_target={required_target}: "
                f"no other {explicit_gfx} product is validated"
            )
        identity = {
            "gfx": explicit_gfx,
            "target": explicit_target,
            "marketing_name": str(h.get("expected_device_name") or ""),
            "physical_cu_count": int(h.get("expected_physical_cu_count") or 0),
        }
        if explicit_target == "w7900" and (
            os.environ.get("GEAK_GPU_IDENTITY_JSON", "").strip() or _rocminfo_available()
        ):
            probed = _validated_probe_identity(_probe_gpu_identity())
            if (probed["gfx"], probed["target"]) != (explicit_gfx, explicit_target):
                raise RuntimeError(
                    f"expected_target={explicit_target} on {explicit_gfx} does not match "
                    f"the detected GPU: {probed['target']} on {probed['gfx']} "
                    f"({probed['marketing_name'] or 'unnamed'})"
                )
            identity["marketing_name"] = identity["marketing_name"] or probed["marketing_name"]
            identity["physical_cu_count"] = (
                identity["physical_cu_count"] or probed["physical_cu_count"]
            )
        return identity

    if _multinode(h) and not os.environ.get("GEAK_GPU_IDENTITY_JSON", "").strip():
        return _validated_probe_identity(_multinode_gpu_identity(h))
    return _validated_probe_identity(_probe_gpu_identity())


def _validated_probe_identity(identity: dict) -> dict[str, Any]:
    gfx = str(identity.get("gfx") or "").strip().lower()
    target = str(identity.get("target") or "unknown").strip().lower()
    if not re.fullmatch(r"gfx[0-9a-f]+", gfx):
        raise RuntimeError(f"GPU identity probe returned invalid gfx: {gfx!r}")
    if target not in RDNA4_SERVING_PRODUCTS | {"w7900", "unknown"}:
        raise RuntimeError(f"GPU identity probe returned invalid target: {target!r}")
    required_gfx = _TARGET_GFX.get(target)
    if required_gfx and gfx != required_gfx:
        raise RuntimeError(f"GPU identity probe returned {target} on a non-{required_gfx} ISA")
    required_target = _PRODUCT_REQUIRED_GFX.get(gfx)
    if required_target and target != required_target:
        raise RuntimeError(
            f"GPU identity probe returned {gfx} with product {target}, not "
            f"{required_target}: no other {gfx} product is validated"
        )
    return {
        "gfx": gfx,
        "target": target,
        "marketing_name": str(identity.get("marketing_name") or ""),
        "physical_cu_count": int(identity.get("physical_cu_count") or 0),
    }


def _resolve_ep(h: dict, effective: Any, tp: int) -> int:
    """How many ranks the experts are sharded over, as the BASELINE was launched.

    ``ep`` is a KB addressing dimension beside ``tp``: two runs of the same model on the same
    stack with the experts sharded differently are different deployments, and a store that cannot
    name the difference files them on one page with nothing to tell them apart.

    Sources, most authoritative first -- all of them things ``map_args`` already holds, because a
    second flag parser living here is exactly how a reader and a writer end up on different pages:

    1. the handoff's own ``ep`` (beside ``tp``), when the orchestrator stated it;
    2. ``--ep-size N`` in the resolved server args, read through the resolver's own flag map so a
       spelling it canonicalises is seen the same way here;
    3. ``--enable-expert-parallel``: vLLM spreads EP over the whole TP x DP group;
    4. the effective environment's ``EP_SIZE``, then the recipe's recorded value;
    5. otherwise 1 -- no expert parallelism, which is also the right answer for a dense model.
    """
    def _positive(raw: Any) -> int:
        try:
            value = int(str(raw).strip())
        except (TypeError, ValueError):
            return 0
        return value if value > 0 else 0

    stated = _positive(h.get("ep"))
    if stated:
        return stated
    flags = _flag_map(
        effective.final_server_args
        if effective is not None
        else (h.get("accepted_flags", "") or "")
    )
    sized = flags.get("--ep-size")
    if sized is not None and _positive(getattr(sized, "value", None)):
        return _positive(sized.value)
    if "--enable-expert-parallel" in flags:
        dp_flag = flags.get("--data-parallel-size") or flags.get("-dp")
        dp = _positive(getattr(dp_flag, "value", None)) or 1
        return max(tp, 1) * dp
    env = (getattr(effective, "final_env", {}) if effective is not None
           else _parse_env(h.get("accepted_env", ""))) or {}
    if _positive(env.get("EP_SIZE")):
        return _positive(env["EP_SIZE"])
    recorded = _positive(
        _recipe_env_block(str(h.get("launch_recipe") or "")).get("EP_SIZE")
    )
    if recorded:
        return recorded
    return 1


def _eikos_reachable(url: str, timeout_s: float = 3.0) -> bool:
    """One startup reachability check for the Eikos carrier URL (PR #574 review #2). Any HTTP
    answer -- even an error status -- proves the server is up; only a transport failure (connection
    refused, timeout, DNS) counts as down. Proxies are disabled so an http_proxy variable cannot
    mask a dead local carrier."""
    import urllib.error  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        opener.open(url, timeout=timeout_s).close()
        return True
    except urllib.error.HTTPError:
        return True
    except Exception:  # noqa: BLE001 - any transport failure means "not answering"
        return False


def seed_shared_kb(
    target_path: Path | str,
    *,
    prior_path: Path | str | None = None,
    prior_text: str | None = None,
) -> Path | None:
    """Idempotently seed a SHARED_KB.md / GLOBAL_KB.md file with a cross-model prior block."""
    content = ""
    if prior_text and str(prior_text).strip():
        content = str(prior_text).strip()
    elif prior_path:
        p = Path(prior_path)
        if p.is_file():
            content = p.read_text(encoding="utf-8", errors="replace").strip()
    if not content:
        return None
    block = f"{SHARED_KB_PRIOR_BEGIN}\n{content}\n{SHARED_KB_PRIOR_END}\n"
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
    if SHARED_KB_PRIOR_BEGIN in existing and SHARED_KB_PRIOR_END in existing:
        pattern = re.compile(
            re.escape(SHARED_KB_PRIOR_BEGIN) + r".*?" + re.escape(SHARED_KB_PRIOR_END) + r"\n?",
            re.DOTALL,
        )
        updated = pattern.sub(lambda _: block, existing, count=1)
    elif existing:
        updated = block + "\n" + existing.lstrip("\n")
    else:
        updated = block
    target.write_text(updated, encoding="utf-8")
    return target


def _resolve_shared_kb_prior(
    h: dict,
    eval_dir: str,
    cli_opts: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
) -> str:
    opts = cli_opts or {}
    prior_path = str(
        opts.get("shared_kb_prior_path")
        or h.get("shared_kb_prior_path")
        or h.get("shared_kb_prior")
        or os.environ.get("GEAK_SHARED_KB_PRIOR", "")
    ).strip()
    prior_text = str(h.get("shared_kb_prior_text") or "").strip()
    if prior_path:
        resolved = str(Path(prior_path).expanduser())
        if not dry_run and eval_dir and Path(resolved).is_file():
            seed_shared_kb(Path(eval_dir) / "deep_head" / "GLOBAL_KB.md", prior_path=resolved)
        return resolved
    if prior_text:
        dest = Path(eval_dir) / "shared_kb_prior.md"
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(prior_text + "\n", encoding="utf-8")
            seed_shared_kb(Path(eval_dir) / "deep_head" / "GLOBAL_KB.md", prior_text=prior_text)
        return str(dest)
    return ""


def _load_external_candidates(
    h: dict,
    cli_opts: dict[str, Any] | None = None,
) -> list[dict]:
    opts = cli_opts or {}
    cands_path = str(opts.get("candidates_json") or h.get("candidates_json") or "").strip()
    raw: Any = None
    if cands_path:
        p = Path(cands_path).expanduser()
        if p.is_file():
            raw = _read_json(p)
    if raw is None:
        raw = h.get("external_candidates") or h.get("collaborator_results")
    if isinstance(raw, dict):
        raw = raw.get("candidates") or raw.get("external_candidates") or raw.get("results") or []
    if not isinstance(raw, list):
        return []
    return [c for c in raw if isinstance(c, dict)]


def _write_extract_manifest(eval_dir: Path, wf: dict) -> str:
    """Persist extract_manifest.json for Forge Stage 2 collaborators and Stage 3 --phase integrate."""
    extracted = wf.get("extracted_heads") or []
    if not extracted:
        return ""
    manifest_path = eval_dir / EXTRACT_MANIFEST_FILE
    payload = {
        "schema_version": 1,
        "eval_dir": str(eval_dir),
        "model_name": wf.get("model_name") or "",
        "extracted_heads": extracted,
        "shared_kb_prior": wf.get("shared_kb_prior") or "",
        "state": wf.get("state") or {},
    }
    try:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return str(manifest_path)
    except OSError:
        return ""


def map_args(
    h: dict,
    timeout_s: int | None = None,
    *,
    artifact_cutoff_ts: float | None = None,
    dry_run: bool = False,
    cli_opts: dict[str, Any] | None = None,
) -> dict:
    workload = h.get("workload") or {}
    if h.get("optimizer") is not None and not isinstance(h["optimizer"], str):
        raise ValueError("optimizer must be greedy or evo (a string)")
    optimizer = str(h.get("optimizer") or "").strip().lower()
    if optimizer and optimizer not in {"greedy", "evo"}:
        raise ValueError("optimizer must be greedy or evo")
    if optimizer == "evo" and h.get("evolution_source_paths") is not None:
        source_paths = h.get("evolution_source_paths")
        if not isinstance(source_paths, list) or any(
            not isinstance(source_path, str) or not source_path for source_path in source_paths
        ):
            raise ValueError("evolution_source_paths must be an optional list of supplemental source files")
    tp = int(h.get("tp", 1) or 1)
    has_explicit_identity = bool(
        str(h.get("expected_gfx") or "").strip()
        or str(h.get("expected_target") or "").strip()
    )
    has_env_identity = bool(os.environ.get("GEAK_GPU_IDENTITY_JSON", "").strip())
    # A dry-run validates handoff-to-args wiring on a host that is explicitly
    # documented not to need a GPU. Do not turn it into a runnable identity:
    # omit expected_* and mark the dispatch metadata unavailable. Real runs,
    # partial explicit identity, and supplied env identity stay fail-closed.
    gpu_identity = (
        None
        if dry_run and not has_explicit_identity and not has_env_identity
        else _expected_gpu_identity(h)
    )
    effective = None
    if int(h.get("schema_version", 1) or 1) >= 2 and isinstance(
        h.get("baseline_env_spec"), dict
    ):
        # Schema-v2 is authoritative: launch_recipe < complete resolved
        # server_launch_flags < reconciled current-best delta.  The resolver
        # canonicalises flag spellings so a key appears once and refuses
        # contradictory extra_server_args vs accepted_flags/env.
        effective = resolve_effective_config(h)
    initial_server_args = (
        effective.final_server_args
        if effective is not None
        else (h.get("accepted_flags", "") or "")
    )
    initial_env = (
        " ".join(
            shlex.quote(f"{key}={value}")
            for key, value in effective.final_env.items()
        )
        if effective is not None
        else (h.get("accepted_env", "") or "")
    )
    initial_overlay = ""
    if effective is not None:
        # Prefer a materialized aggregate overlay.  When Hyperloom only emitted
        # source snapshots, later accepted snapshots precede earlier ones so
        # Python resolves the newest current-best source first.
        overlay_parts = [effective.base_overlay_pythonpath]
        overlay_parts.extend(
            str(snapshot.get("snapshot_dir") or "")
            for snapshot in reversed(effective.source_snapshots)
            if isinstance(snapshot, dict) and snapshot.get("reproducible")
        )
        initial_overlay = ":".join(
            dict.fromkeys(part for part in overlay_parts if part)
        )
    # gpu_ids is the optimization-parallelism pool AND the serving device set.
    # Default to 0..tp-1 so serving honours the requested tensor-parallel size;
    # across nodes it is the cards of each pinned machine (reached over mn.py exec).
    layout = _rank_layout(h)
    gpu_ids = h.get("gpu_ids") or ",".join(
        str(i) for i in range(max(layout[0]["gpus"] if layout else tp, 1))
    )
    target_isl, target_osl, shape_provenance = _targeting_shape(h)
    ps_args = {
        "model_path": h["model_path"],
        "workflow_dir": str(E2E_DIR),
        "backend": h.get("framework") or (
            "vllm" if gpu_identity and (
                gpu_identity["target"] in RDNA4_SERVING_PRODUCTS | {"w7900"}
                or VLLM_ONLY_ISA_RE.fullmatch(gpu_identity["gfx"])
            ) else "sglang"
        ),
        "tp": tp,
        # Beside tp, and resolved the same way: see _resolve_ep.
        "ep": _resolve_ep(h, effective, tp),
        "gpu_ids": str(gpu_ids),
        # On an AgentX handoff these describe the shape the agents OPTIMIZE for,
        # not the shape anything is measured at (see _targeting_shape).
        "isl": target_isl,
        "osl": target_osl,
        "workload_shape_provenance": shape_provenance,
        "conc": int(workload.get("conc", 64)),
        # Forward the workload declaration into the workflow rather than relying
        # only on the environment exported below. It is the SAME mechanism the
        # standalone entry point uses, which is the point: one declaration, one
        # set of defaults, one place where roles are told what they are
        # measuring. The workflow's own channel assigns nothing that is already
        # exported, so everything set here still wins -- this only closes the gap
        # where a bench runs in a context that did not inherit the environment.
        # Absent/synthetic workload_spec => omitted, and the args are unchanged.
        **(
            {"workload_spec": h["workload_spec"]}
            if isinstance(h.get("workload_spec"), dict)
            and str(h["workload_spec"].get("kind") or "") == WORKLOAD_KIND_AGENTX
            else {}
        ),
        # Seed the baseline with Hyperloom's accepted best config so the
        # baseline == Hyperloom best config (fair engagement start).
        "initial_extra_server_args": initial_server_args,
        "initial_extra_env": initial_env,
        "initial_overlay_pythonpath": initial_overlay,
        # ONE protocol for the whole run, and it is Hyperloom's (warmup_round discarded,
        # measure_round on the re-attached hot server), so the headline GEAK reports and the
        # number Hyperloom rebenches are the same measurement.  Mixing lifecycles across phases
        # was worse than either alone: a cache-cold search A/B is not comparable to a cache-warm
        # validation, yet gains were carried between them.  It is also 2 boots instead of the
        # 6-12 cold boots isolated validation serializes behind the serving-GPU lock, which on a
        # large model overruns the final reserve and kills the run mid-bench.
        # Trade: within-server samples bound CLIENT noise, not boot-to-boot variance.  Anything
        # that must gate on the latter pins measurement_mode=isolated_server, which brings the
        # *_replicas knobs below back into play.
        "measurement_mode": "warm_server",
        "parity_replicas": 1,
        "search_replicas": 1,
        "validation_replicas": 3,
        # warm_server IS Hyperloom's protocol, not a truncation of a longer one: two client passes
        # on one server, report the second (one pass for an AgentX replay, which warms itself per
        # lane, as Hyperloom's AgentX rebench does).  A 3-round median would be a different
        # statistic from the one it rebenches against, so the round count is not a knob here.
        "validation_measurement_mode": "warm_server",
        # Hyperloom already did config/param search in EXPLORE; do not double-run.
        "config_tune": "false",
        # Produce the final/ bundle (final_launch.sh + overlay) so the caller can
        # reuse it for a workload sweep.
        "apply_to_original": "true",
        "exp_root": h["exp_root"],
    }
    # PD: a stack accepted on ONE engine seeds that engine alone.
    pd = _multinode(h).get("topology") == "pd_disagg"
    for src, dst in (("accepted_flags_by_role", "initial_extra_server_args_by_role"),
                     ("accepted_env_by_role", "initial_extra_env_by_role")):
        by_role = h.get(src) if pd else None
        if isinstance(by_role, dict):
            seeded = {r: str(by_role.get(r) or "").strip() for r in ("prefill", "decode")}
            if any(seeded.values()):
                ps_args[dst] = seeded
    if gpu_identity is not None:
        ps_args.update({
            "expected_gfx": gpu_identity["gfx"],
            "expected_target": gpu_identity["target"],
            "expected_device_name": gpu_identity["marketing_name"],
            "expected_physical_cu_count": gpu_identity["physical_cu_count"],
        })
    else:
        ps_args["gpu_identity_status"] = "unavailable_dry_run"
    # The operator's declared amdgpu performance level. GEAK cannot read it itself:
    # the sysfs getter fails (EBUSY or EPERM, by driver) while the card is
    # runtime-suspended. Absent => omitted, so handoffs without it map to the same args.
    perf_level = str(h.get("gpu_perf_level") or "").strip().lower()
    if perf_level:
        ps_args["gpu_perf_level"] = perf_level
    # Launch identity for the execution tracker. A nonce allocated HERE -- before
    # the workflow is invoked -- is unique by construction, so the runtime records
    # it in the run's own args and the tracker can join THIS launch. Argument
    # equality cannot do that: a relaunch may legitimately reuse every argument.
    # Without it the tracker refuses to attach rather than guess, so tracking is
    # simply unavailable.
    ps_args["geak_launch_nonce"] = "geak-%s-%s" % (
        _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f"), _uuid.uuid4().hex[:12])
    if effective is not None:
        ps_args["effective_config_digest"] = effective.digest
    # Forward the orchestrator's HARD wall-clock budget (the same timeout_s this
    # runner enforces via anyio.fail_after / subprocess timeout) so the JS
    # workflow can self-pace and FINISH (Finalize/Report/Validate + workflow_return
    # flush) BEFORE the SIGKILL, instead of being torn down mid-flight (the deep
    # 24h-budget-vs-real-kill failure). The workflow treats this as the single
    # source of its wall-clock budget and carves its own safety tail; we only
    # forward the truth. Omitted when timeout_s is unknown => workflow stays
    # budget-unaware (byte-identical to a direct, non-interface invocation).
    if timeout_s is not None and timeout_s > 0:
        ps_args["time_budget_s"] = int(timeout_s)
    # Final-phase reserve. Default lives in the JS (60min, capped at 20% of the budget; a trace
    # replay floors it at what its own final phase costs); this lets an operator widen it per
    # run -- e.g. GEAK_FINAL_RESERVE_S=5400 for 90min.
    # Optional: unset means the JS default, so no caller (Hyperloom included) has to set it.
    final_reserve_s = _int_or_none(os.environ.get("GEAK_FINAL_RESERVE_S"), "GEAK_FINAL_RESERVE_S")
    if final_reserve_s is not None:
        ps_args["final_reserve_s"] = final_reserve_s
    # ...and the cap on it, as a fraction of the budget (JS default 0.2). A trace replay's floor is
    # not bound by it. Optional in the same way as the reserve itself.
    reserve_cap = _float_or_none(
        os.environ.get("GEAK_FINAL_RESERVE_CAP_FRAC"), "GEAK_FINAL_RESERVE_CAP_FRAC")
    if reserve_cap is not None:
        ps_args["final_reserve_cap_frac"] = reserve_cap
    # ...and the boot + replay warmup + drain that floor adds to each trace-replay leg's window
    # (JS default 1200s). Raise it for a model whose server boots slower.
    leg_overhead = _int_or_none(
        os.environ.get("GEAK_AGENTX_LEG_OVERHEAD_S"), "GEAK_AGENTX_LEG_OVERHEAD_S")
    if leg_overhead is not None:
        ps_args["agentx_leg_overhead_s"] = leg_overhead
    # Hung-agent guard (JS default 120min, then up to two retries). A serving agent on a trace replay
    # can legitimately outlive 120min, and the guard cannot stop the attempt it gives up on, so a
    # retry runs beside a still-live original on the same GPUs. GEAK_AGENT_TIMEOUT_RETRY=0 degrades
    # to "no result" instead of retrying.
    agent_timeout_ms = _int_or_none(os.environ.get("GEAK_AGENT_TIMEOUT_MS"), "GEAK_AGENT_TIMEOUT_MS")
    if agent_timeout_ms is not None:
        ps_args["agent_timeout_ms"] = agent_timeout_ms
    # The kernel lane has its own per-agent guard (JS default 3h). A prepared extract UT can take
    # 20-40 min per run, so a verify on a heavy kernel can need more than 60min (GEAK #606).
    lane_agent_timeout_ms = _int_or_none(
        os.environ.get("GEAK_LANE_AGENT_TIMEOUT_MS"), "GEAK_LANE_AGENT_TIMEOUT_MS")
    if lane_agent_timeout_ms is not None:
        ps_args["lane_agent_timeout_ms"] = lane_agent_timeout_ms
    if os.environ.get("GEAK_AGENT_TIMEOUT_RETRY", "").strip():
        ps_args["agent_timeout_retry"] = (
            "true" if _as_bool(os.environ["GEAK_AGENT_TIMEOUT_RETRY"]) else "false")
    # Correctness bar: task accuracy (gsm8k) instead of greedy byte-parity, for kernels that round
    # differently by design. Unset keeps the workflow's own default.
    accuracy_gate = os.environ.get("GEAK_E2E_ACCURACY_GATE", "").strip().lower()
    if accuracy_gate in ("none", "gsm8k"):
        ps_args["accuracy_gate"] = accuracy_gate
    elif accuracy_gate:
        sys.stderr.write(f"ignoring unknown GEAK_E2E_ACCURACY_GATE: {accuracy_gate!r}\n")
    accuracy_limit = _int_or_none(
        os.environ.get("GEAK_E2E_ACCURACY_LIMIT"), "GEAK_E2E_ACCURACY_LIMIT")
    if accuracy_limit is not None:
        ps_args["accuracy_limit"] = accuracy_limit
    accuracy_tol = _float_or_none(os.environ.get("GEAK_E2E_ACCURACY_TOL"), "GEAK_E2E_ACCURACY_TOL")
    if accuracy_tol is not None:
        ps_args["accuracy_tol"] = accuracy_tol
    # Simulated speculative acceptance makes a stack perf-comparable and nothing more: what it serves
    # is neither deterministic nor the model's own output, so a parity or accuracy probe run under it
    # measures the simulator. Name the switches so correctness probes can serve without them.
    simulated = _simulated_acceptance_env(initial_env)
    if simulated:
        ps_args["correctness_unset_env"] = ",".join(simulated)
    probe_spec = _probe_speculative_config(initial_server_args)
    if probe_spec:
        ps_args["correctness_speculative_config"] = probe_spec
    if h.get("launch_recipe"):
        ps_args["launch_script"] = h["launch_recipe"]
    # Serving-launch fidelity (see Hyperloom handoff builder / #805): forward the
    # SAME max-model-len / gpu-mem-util Hyperloom's baseline served with so GEAK's
    # baseline launches the IDENTICAL vLLM engine (else it re-baselines a slower
    # default stack and kernel deltas do not reproduce e2e). Only forwarded when
    # the handoff carried them; absent => the vllm adapter keeps its own defaults.
    try:
        _mml = int(h.get("max_model_len") or 0)
    except (TypeError, ValueError):
        _mml = 0
    if _mml > 0:
        ps_args["max_model_len"] = _mml
    try:
        _mem = float(h.get("mem_fraction") or 0.0)
    except (TypeError, ValueError):
        _mem = 0.0
    if _mem > 0:
        ps_args["mem_fraction"] = _mem
    # Close the loop: also fold the SAME knobs into the seed server-args so the
    # workflow APPLIES them on every serving launch through its existing
    # INIT_FLAGS -> curFlags channel. The standalone keys above are advisory
    # metadata; these flags are what the adapters actually launch with. Backend
    # translation + dedup live in _fold_serving_fidelity_flags (generic; a new
    # backend is one map entry). No knobs / unknown backend => unchanged.
    ps_args["initial_extra_server_args"] = _fold_serving_fidelity_flags(
        ps_args["initial_extra_server_args"],
        backend=str(ps_args.get("backend") or ""),
        max_model_len=_mml,
        mem_fraction=_mem,
    )
    # Optional phase scoping / resume. Pass-through of the workflow's own
    # phase-by-phase driving (args.phases): e.g. "final" re-enters only the
    # Finalize gate against a pinned eval_dir, which (with the disk-reconstruct +
    # finish-all-pending logic) drives every incomplete A/B on disk to a complete
    # ref+cand measurement WITHOUT re-running Setup/Profile/Kernel. General: any
    # subset of {setup,profile,config,tune,head,kernel,final} (default unset => "all").
    _cli = cli_opts or {}
    _phase_val = str(_cli.get("phase") or h.get("phase") or h.get("phases") or "").strip()
    if _phase_val:
        ps_args["phases"] = _phase_val
    # Recall policy is independent of the workload's measurement/acceptance contract.
    kb_basis = str(h.get("e2e_kb_metric_basis")
                   or os.environ.get("GEAK_E2E_KB_METRIC_BASIS", "")).strip()
    if kb_basis:
        ps_args["e2e_kb_metric_basis"] = kb_basis
    # No timed-repeat pass-through: the round count belongs to the lifecycle, not the handoff, so
    # an `e2e_repeats` key from a stale caller is ignored rather than allowed to pull one leg off
    # the lifecycle the rest of the run used.
    # Standalone tuning-skillset phase (workflow default ON). This is NOT the
    # config_tune sweep disabled above: Hyperloom's EXPLORE searched server
    # flags/env, whereas this phase runs the vendored tuning skillset's own loop
    # (per-op tuners -> tuned artifacts -> engagement proof), which upstream did
    # not do. So it stays enabled by default and is only overridden on request.
    # Omitted keys => the workflow's own defaults, byte-identical to a direct call.
    if h.get("tuning_skillset") is not None:
        ps_args["tuning_skillset"] = "true" if _as_bool(h["tuning_skillset"]) else "false"
    # tuning-kb is the skillset's per-model ANSWER KEY: right for production, but it
    # must be off for a blind evaluation or the agent can look the result up instead
    # of deriving it.
    if h.get("tuning_kb") is not None:
        ps_args["tuning_kb"] = "true" if _as_bool(h["tuning_kb"]) else "false"
    # No op budget is forwarded: the tuning loop is uncapped by design (see e2e_workflow.js).
    # Carried cross-phase state (the prior workflow return's `state`), so a
    # resume continues from where a previous phase invocation left off.
    if h.get("state"):
        ps_args["state"] = h["state"]
    # GEAK-ABLATION-ARMS-v1: forward the ablation knobs to the workflow. Allowlisted
    # rather than a blanket passthrough so a stray handoff key can never reach args and
    # change a production run's behaviour. Absent keys are omitted entirely, so a handoff
    # with no ablation block maps byte-identically to the pre-patch build.
    for _abl_k in ("ablation_arm", "ablation_seed", "ablation_head_trial_ms",
                   "ablation_audit_probability",
                   # GEAK-ABLATION-ARMS-v2: preparation, the implementation trial and an
                   # audited continuation are separate budget lines. v1 charged all three
                   # to one clock, so a head could be paused for slow PREPARATION and an
                   # admitted head could then author without any limit at all.
                   "ablation_prep_ms", "ablation_audit_ms",
                   # Knowledge inputs must be identical and pinned across arms, or a later
                   # arm reads what an earlier arm learned and the comparison is confounded.
                   "perf_knowledge_dir", "warm_start", "use_learned_kb"):
        if h.get(_abl_k) is not None:
            ps_args[_abl_k] = str(h[_abl_k])
    # Pin ONE EVAL_DIR for the whole run (workflow reads A.eval_dir ->
    # EVAL_DIR_OVERRIDE). Without it, every PHASE=setup invocation mints a fresh
    # timestamped dir, so a re-entered setup leaves an abandoned preflight-only
    # scaffold beside the authoritative run. Honor an explicit handoff/env
    # override first (resume); otherwise mint a single fresh dir here so BOTH
    # the preflight smoke and the real baseline/profile/kernel land under it.
    eval_dir = str(h.get("eval_dir") or os.environ.get("GEAK_EVAL_DIR", "")).strip()
    if not eval_dir:
        model_name = Path(h["model_path"]).name
        # Second-resolution names collide when two dry-runs/jobs start together,
        # causing their recipe_env.nul files and artifacts to overwrite each
        # other. Keep the readable UTC stamp but add microseconds + random run id.
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        run_id = uuid.uuid4().hex[:8]
        eval_dir = str(Path(h["exp_root"]) / f"e2e_{model_name}_{ts}_{run_id}Z")
    ps_args["eval_dir"] = eval_dir
    _shared_kb_prior = _resolve_shared_kb_prior(h, eval_dir, _cli, dry_run=dry_run)
    if _shared_kb_prior:
        ps_args["shared_kb_prior"] = _shared_kb_prior
    _ext_cands = _load_external_candidates(h, _cli)
    if _ext_cands:
        ps_args["external_candidates"] = _ext_cands
    if "state" not in ps_args and _phase_val and "integrate" in [p.strip() for p in _phase_val.split(",")]:
        _manifest_file = Path(eval_dir) / EXTRACT_MANIFEST_FILE
        if _manifest_file.is_file():
            _m = _read_json(_manifest_file)
            if isinstance(_m, dict) and isinstance(_m.get("state"), dict) and _m["state"]:
                ps_args["state"] = _m["state"]
    # Keep the JS live-path implausible-speedup guard and THIS runner's recovery
    # path on ONE margin: forward the (validated) Python value so the workflow's
    # A.implausible_speedup_margin can never silently drift from the constant the
    # recovery path applies. See IMPLAUSIBLE_SPEEDUP_MARGIN above. Forwarded
    # unconditionally (not gated on a handoff key) so both sides always agree.
    ps_args["implausible_speedup_margin"] = IMPLAUSIBLE_SPEEDUP_MARGIN
    # Bridge the upstream TraceLens / kernel-agent artifacts INTO the workflow args
    # (not just the driver prompt) so the JS Profile/Strategize/Extract phases can
    # use them as a prior. Only non-null paths are forwarded; when nothing is found
    # the key is omitted entirely, so a tracelens-less run is byte-identical.
    tl = resolve_tracelens_report(
        h.get("exp_root", ""),
        not_after=artifact_cutoff_ts,
    )
    tl_paths = {k: v for k, v in tl.items() if k != "search_root" and v}
    if _node_state():
        tl_paths = _node_state_tracelens(_node_state(), tl_paths)
    if tl_paths:
        ps_args["tracelens"] = tl_paths
    # --- ROUTING master switch (PR #574 review: amd-ethany) -------------------
    # One toggle that wires the router for a Hyperloom+GEAK run. Routing is
    # DEFAULT-OFF: a run is byte-identical to the prior default-OFF behaviour
    # unless it is EXPLICITLY opted in. (The reviewer's second review restored
    # this default-OFF design; the earlier default-ON switch was conceded.)
    #
    # WHAT HYPERLOOM MUST SEND to control routing:
    #   * To keep today's behaviour: send NOTHING. Unset / false / 0 / off / any
    #       other value leaves ps_args byte-identical to the pre-routing default
    #       (none of the routing / route_decider / route_* keys below are added).
    #   * To OPT IN: a single EXPLICIT true value, from EITHER
    #         - the ``GEAK_ROUTING`` env var, or
    #         - the handoff field ``routing``
    #       equal (case-insensitively) to ``1`` / ``true`` / ``on``. Then:
    #       routing=true, decider defaults to ``eikos`` (the control ladder),
    #       every route_* knob is forwarded, and (on a real run, see main())
    #       GEAK_ROUTING / GEAK_EIKOS_ROUTER are exported plus GEAK_ENGINEER_ID /
    #       GEAK_RECORDER_INV_ID are forwarded from the handoff.
    #   * route_decider = "p1" -- OPT-IN ONLY. When routing is on the decider
    #       DEFAULTS to ``eikos``; P1 is never defaulted. P1 still runs as a
    #       shadow audit under eikos, so its decisions stay observable.
    #   * route_* knobs (all optional; forwarded verbatim from the handoff when
    #       present): route_conf_escalate, route_max_retries_per_lane,
    #       route_max_top_escalations, route_max_output_tokens, route_floors,
    #       route_episode_identity, route_output_cap, route_eikos_tau,
    #       route_eikos_max_consults, route_eikos_carrier_model,
    #       route_eikos_carrier_timeout_ms.
    # GEAK's own CI/CD workflows must NOT set GEAK_ROUTING / routing: a default
    # run stays on the OFF path. Routing is an operational opt-in carried by the
    # Hyperloom handoff, outside this repo.
    # Reads only (never mutates h or os.environ); the env exports happen in main()
    # on a real run, so map_args stays side-effect-free for its unit tests.
    _routing_raw = os.environ.get("GEAK_ROUTING")
    if _routing_raw is None:
        _routing_raw = h.get("routing")
    _routing_on = (
        _routing_raw is not None
        and str(_routing_raw).strip().lower() in ("1", "true", "on")
    )
    if _routing_on:
        ps_args["routing"] = "true"
        # Decider defaults to eikos; P1 only when the handoff explicitly asks for it.
        ps_args["route_decider"] = str(h.get("route_decider") or "eikos").strip().lower()
        for _rk in (
            "route_conf_escalate", "route_max_retries_per_lane",
            "route_max_top_escalations", "route_max_output_tokens", "route_floors",
            "route_episode_identity", "route_output_cap", "route_eikos_tau",
            "route_eikos_max_consults", "route_eikos_carrier_model",
            "route_eikos_carrier_timeout_ms",
        ):
            if h.get(_rk) is not None:
                _rv = h[_rk]
                # iraj465 (CHANGES_REQUESTED): structured knobs such as
                # route_floors={"eng:memory": 2} and route_eikos_tau={"code_change": 0.99} must reach
                # the lane as JSON, not a Python repr ("{'eng:memory': 2}") that the lane's JSON.parse
                # rejects -> the floor/tau is silently dropped. JSON-encode dict/list values; scalar
                # knobs stay plain strings (byte-identical to before for the scalar cases).
                ps_args[_rk] = json.dumps(_rv) if isinstance(_rv, (dict, list)) else str(_rv)
    # -------------------------------------------------------------------------
    if optimizer == "evo":
        ps_args["optimizer"] = "evo"
        if h.get("evolution_source_paths") is not None:
            ps_args["evolution_source_paths"] = source_paths
    # The caller owns the cluster; _multinode_check hands this block to `mn.py check`, which writes the pin.
    multinode = _multinode(h)
    if multinode:
        ps_args["multinode"] = multinode
    return ps_args


# ---------------------------------------------------------------------------
# TraceLens / kernel-agent artifact discovery.
# ---------------------------------------------------------------------------
# The four artifacts live ABOVE the handoff's ``geak`` directory, under
# the experiment root (the parent of ``geak``). ``**`` denotes one or
# more randomly-named nested directories, so the lookup is glob based
# (recursive) and stays generic across runs.
_TRACELENS_ARTIFACT_PATTERNS = {
    "analysis_md": "kernel-agent/**/tracelens/analysis.md",
    "kernel_candidates_json": "kernel-agent/**/kernel_candidates.json",
    "tracelens_report_json": "kernel-agent/**/tracelens/tracelens_report.json",
    "trace_file": "runs/roofline/**/torch_trace",
}

_BENCHMARK_TIMESTAMP_RE = re.compile(
    r"(?:^|/)benchmark_[^/]+_(\d{8}_\d{6})(?:/|$)"
)


def _experiment_root_from_exp_root(exp_root: str) -> str:
    """Return the experiment root (the directory that CONTAINS ``geak``).

    ``handoff.exp_root`` points at ``<experiment_root>/geak`` so the four
    TraceLens artifacts live one level up, beside ``geak``.
    """
    norm = str(exp_root or "").rstrip("/")
    if os.path.basename(norm) == "geak":
        return os.path.dirname(norm)
    return norm


def _artifact_timestamp(path: str) -> float:
    """Return an artifact's chronological timestamp.

    Roofline paths put a random run id before ``benchmark_<backend>_<UTC>``;
    sorting the full path therefore orders by that random id, not by time. Use
    the embedded benchmark timestamp when present. For other artifacts, and
    legacy layouts without that component, fall back to the artifact mtime.
    """
    match = _BENCHMARK_TIMESTAMP_RE.search(path)
    if match:
        parsed = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
        return parsed.replace(tzinfo=timezone.utc).timestamp()

    return Path(path).stat().st_mtime


def _find_latest_artifact(
    root: str,
    pattern: str,
    *,
    not_after: float | None = None,
) -> str | None:
    """Return the newest artifact under ``root`` at the cutoff (or ``None``).

    ``not_after`` freezes discovery at the handoff boundary, preventing a
    resumed GEAK run from consuming artifacts written later into the same
    experiment directory.
    """
    candidates: list[tuple[float, str]] = []
    for path in glob.glob(os.path.join(root, pattern), recursive=True):
        try:
            timestamp = _artifact_timestamp(path)
        except (OSError, ValueError):
            continue
        if not_after is not None and timestamp > not_after:
            continue
        candidates.append((timestamp, path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1]))[1]


_RANK0_TRACE_RE = re.compile(r"(rank|TP-)0(?!\d)")


def _rank0_trace(engine_dir: str) -> str | None:
    """The engine's TP-0 serving trace at the top of its directory (capture_traces/ is warmup)."""
    names = sorted(n for n in os.listdir(engine_dir)
                   if n.endswith((".json", ".json.gz")) and os.path.isfile(os.path.join(engine_dir, n)))
    return next((os.path.join(engine_dir, n) for n in names if _RANK0_TRACE_RE.search(n)), None)


def _node_state_tracelens(doc: dict, tl_paths: dict) -> dict:
    """The caller's first-round profile (MULTI_NODE_STATE profile_trace) in place of the glob's
    trace_file: it names exactly that profile, so no glob fallback and no cutoff. pd_disagg traces
    sit in one <role> directory, or one <podIP>_<role> directory per engine pod; their rank0
    traces become trace_files.
    A role without any drops analysis_md too: annotating the merged analysis against the other
    role's traces alone would mark this role's kernels unresolved, and the head refuses those."""
    root = str(doc.get("profile_trace") or "").strip()
    if not root:
        return tl_paths
    out = {k: v for k, v in tl_paths.items() if k != "trace_file"}
    if not os.path.isdir(root):
        sys.stderr.write(f"note: MULTI_NODE_STATE profile_trace {root} does not exist; GEAK profiles on its own\n")
        return out
    out["trace_file"] = root
    if str(doc.get("pd_mode") or "").strip().lower() != "disaggregated":
        return out
    pods = {(str(p.get("podIP")), p.get("role")) for p in doc.get("pods") or []
            if isinstance(p, dict) and p.get("role") in ("prefill", "decode")}
    found = {}
    for name in sorted(os.listdir(root)):
        sub = os.path.join(root, name)
        if not os.path.isdir(sub):
            continue
        ip, _, role = name.rpartition("_")
        if (ip, role) not in pods and name not in ("prefill", "decode"):
            sys.stderr.write(f"note: {sub} names no engine pod of MULTI_NODE_STATE; ignored\n")
            continue
        trace = _rank0_trace(sub)
        if trace:
            found[trace] = role
        else:
            sys.stderr.write(f"note: {sub} has no rank0 trace at its top level\n")
    steady = str(doc.get("steady_state_trace") or "").strip()
    traces = sorted(found, key=lambda t: t != steady)
    if steady and steady not in found and os.path.isfile(steady):
        traces.insert(0, steady)
    missing = sorted({r for _, r in pods} - set(found.values()))
    if missing:
        sys.stderr.write(f"note: profile_trace has no trace for the {missing} engine(s); the merged "
                         "analysis.md cannot be checked against them, so GEAK profiles on its own\n")
        out.pop("analysis_md", None)
        return out
    out["trace_files"] = traces
    return out


def resolve_tracelens_report(
    exp_root: str,
    *,
    not_after: float | None = None,
) -> dict:
    """Resolve the four TraceLens artifacts beside the handoff's ``geak``.

    Returns a dict with ``search_root`` plus the four artifact paths
    (``analysis_md``, ``kernel_candidates_json``, ``tracelens_report_json``,
    ``trace_file``); any artifact that cannot be located is ``None``.
    """
    root = _experiment_root_from_exp_root(exp_root)
    report: dict = {"search_root": root}
    for key, pattern in _TRACELENS_ARTIFACT_PATTERNS.items():
        report[key] = (
            _find_latest_artifact(root, pattern, not_after=not_after)
            if root else None
        )
    return report


# The e2e workflow prepends this to every role agent it spawns (PROCESS_SAFETY in
# e2e_workflow.js). The TOP-LEVEL driver agent we spawn here was the one agent that
# never saw it, yet it is the one closest to the caller: its Bash tool runs with
# bypassPermissions as a direct child of this process, so a single `pkill -f vllm`
# from it reproduces issue #397 (a pattern kill that reaches the caller's orchestrator)
# with nothing in between. Same rule, same wording, one level up.
PROCESS_SAFETY = (
    "## PROCESS SAFETY (a violation can kill the caller's orchestrator, failing the "
    "whole task)\n"
    "This container's PID 1 is the CALLER's orchestrator process, not yours, and it is "
    "NOT restartable. NEVER run global or pattern-matched process cleanup: no "
    "`pkill -f` / `pgrep -f ... | xargs kill` / `killall` / `ps aux | grep ... | xargs "
    "kill`, and never `kill -- -PGID` for a group you did not create. A pattern as "
    "innocent as `-f vllm` matches the orchestrator's own command line and TERMs it.\n"
    "Manage ONLY processes you started, by the pid you captured at launch. Freeing a "
    "GPU, unwedging a port, or recovering from a failed Workflow call is NOT an "
    "exception to this rule: leave the process alone and report it instead.\n\n"
)


def build_prompt(ps_args: dict) -> str:
    eval_dir = ps_args.get("eval_dir", "")
    # Artifact discovery is frozen once in map_args. Re-scanning here can pick
    # files written after the handoff and make the prompt disagree with the
    # actual Workflow args.
    resolved_tracelens = ps_args.get("tracelens") or {}
    tracelens_prompt_payload = {
        key: resolved_tracelens.get(key)
        for key in _TRACELENS_ARTIFACT_PATTERNS
    }
    tracelens_block = (
        "\n\ntracelens_report (upstream kernel-agent / roofline artifacts; "
        "any path is null when that artifact was not produced):\n"
        f"  {json.dumps(tracelens_prompt_payload)}\n"
    )
    # NOTE: the wall-clock budget is NOT surfaced in this prompt. The top driver
    # agent only invokes the Workflow tool once and waits, so it never acts on the
    # budget; enforcement lives entirely in the JS (the time_budget_s arg drives the
    # setTimeout deadlines), and the value is already passed via args.time_budget_s.
    return (
        PROCESS_SAFETY
        + "Invoke the Workflow tool exactly once with:\n"
        f'  scriptPath: "{E2E_SCRIPT}"\n'
        f"  args: {json.dumps(ps_args)}\n"
        "CRITICAL: pass `args` as a real JSON OBJECT (a mapping), NOT as a "
        "JSON-encoded string. Do not wrap it in quotes or call json.dumps on it. "
        "If args arrives as a string the workflow cannot read args.workflow_dir "
        "and aborts immediately.\n"
        "Run the full e2e pipeline (Setup -> Profile -> Strategize -> "
        "HeadKernel -> Milestone -> Finalize -> Report -> Validate). The workflow "
        f'persists its full return value to "{eval_dir}/workflow_return.json" as '
        "its final act; that file is the source of truth. When it finishes, print "
        "EXACTLY ONE final line of compact JSON that is the Workflow tool's full "
        "return value (it includes eval_dir, baseline_throughput_tok_s, "
        "final_throughput_tok_s, throughput_speedup, validation_status, "
        "output_parity, final_overlay, final_launch_script, report_path, "
        "accepted_kernels, accepted_config). If for ANY reason "
        f'"{eval_dir}/workflow_return.json" does not exist when the tool returns, '
        "write that exact return value there yourself with the Write tool before "
        "printing. Print nothing after the JSON line."
        + tracelens_block
    )


# ---------------------------------------------------------------------------
# Bench-client measurement-protocol alignment.
# ---------------------------------------------------------------------------
def apply_bench_client(h: dict) -> str:
    """Decide + export the bench CLIENT so workflow bench_e2e.sh calls inherit it.

    handoff.bench_client: "auto" (default) | "inferencex" | "native" | "agentx".
    "auto" => when ``workload_spec.kind`` is AgentX trace replay, select the
    aiperf client; else use InferenceX's benchmark_serving.py when an InferenceX
    checkout is discoverable, else fall back to each backend's native client.
    The value is exported into the environment so every ``bench_e2e.sh``
    invocation the agents make inherits it.
    """
    requested = str(h.get("bench_client", "auto") or "auto").strip().lower()
    ix_path = str(h.get("inferencex_path") or os.environ.get("INFERENCEX_PATH", "")).strip()
    if ix_path:
        os.environ["INFERENCEX_PATH"] = ix_path
    spec = h.get("workload_spec")
    spec_kind = str(spec.get("kind") or "").strip() if isinstance(spec, dict) else ""
    if requested == "auto":
        if spec_kind == WORKLOAD_KIND_AGENTX:
            client = AGENTX_BENCH_CLIENT
        elif ix_path:
            client = "inferencex"
        else:
            client = "native"
    else:
        client = requested
    if client == "inferencex" and not ix_path:
        sys.stderr.write(
            "bench_client=inferencex requested but no INFERENCEX_PATH; "
            "falling back to native client (measurement protocol NOT aligned).\n"
        )
        client = "native"
    # AgentX workloads must never silently fall back to a synthetic client: the
    # handoff's isl/osl are placeholders and a synthetic sweep would produce a
    # plausible-looking number on the wrong load (measured ~2.76x on Kimi-K3).
    if (
        spec_kind == WORKLOAD_KIND_AGENTX
        and client != AGENTX_BENCH_CLIENT
        and os.environ.get("GEAK_ALLOW_SYNTHETIC_ON_AGENTX", "").strip().lower()
        not in ("1", "true", "yes", "on")
    ):
        sys.stderr.write(
            f"bench_client={client!r} requested on an AgentX handoff "
            f"(workload_spec.kind={spec_kind!r}); forcing bench_client="
            f"{AGENTX_BENCH_CLIENT!r}. Set GEAK_ALLOW_SYNTHETIC_ON_AGENTX=1 to "
            "opt into a synthetic client for debugging only.\n"
        )
        client = AGENTX_BENCH_CLIENT
    os.environ["BENCH_CLIENT"] = client
    return client


def bench_client_host() -> dict:
    """``result.json``'s ``bench_client_host`` on a multinode run, else {}: only the backend's own
    client, which imports the serving framework, runs on rank0 (adapters/launchers/multinode.sh)."""
    if os.environ.get("BENCH_LAUNCHER", "") != "multinode":
        return {}
    client = os.environ.get("BENCH_CLIENT", "native").strip().lower()
    return {"bench_client_host": "rank0" if client == "native" else "driver"}


# metric_basis -> the E2E_METRIC bench_summarize.py measures it under. The two
# interactivity bases are absent on purpose: _BASES accepts each one as its own token.
_E2E_METRIC_FOR_BASIS = {
    "aggregate_output_tok_s": "output",
    "aggregate_total_token_tok_s": "total",
    "prefill_rate_p50": "ttft",
}


def apply_workload_spec(h: dict) -> dict:
    """Export AgentX workload identity so bench_e2e.sh drives the trace replay.

    Only fires when ``handoff.workload_spec.kind`` is ``agentx_trace_replay``.
    Absence preserves today's synthetic ISL/OSL path exactly. When active, marks
    fixed ISL/OSL as inactive so adapters refuse to treat them as the served load.
    """
    spec = h.get("workload_spec")
    if not isinstance(spec, dict) or str(spec.get("kind") or "") != WORKLOAD_KIND_AGENTX:
        return {}
    exported: dict[str, str] = {}
    os.environ["GEAK_WORKLOAD_KIND"] = WORKLOAD_KIND_AGENTX
    os.environ["GEAK_ISL_OSL_INACTIVE"] = "1"
    # REPEATS is deliberately left alone. bench_e2e.sh already gives the trace-replay
    # client one window per call, and an exported REPEATS outranks REPLICAS there, so
    # pinning it here turned an isolated validation's replicas into one.
    mapping = (
        ("scenario", "GEAK_AGENTX_SCENARIO"),
        ("corpus", "AGENTX_DATASET"),
        ("canonical_corpus", "AGENTX_CANONICAL_DATASET"),
        ("num_entries", "AGENTX_NUM_ENTRIES"),
        ("canonical_num_entries", "AGENTX_CANONICAL_NUM_ENTRIES"),
        ("duration_s", "GEAK_AGENTX_DURATION_S"),
        ("canonical_duration_s", "AGENTX_CANONICAL_DURATION"),
        ("geak_loop_duration_s", "GEAK_AGENTX_LOOP_DURATION_S"),
        ("warmup_requests_per_lane", "AGENTX_WARMUP_REQUESTS_PER_LANE"),
        ("warmup_grace_period_s", "AGENTX_WARMUP_GRACE_PERIOD"),
        ("failed_request_threshold", "AGENTX_FAILED_REQUEST_THRESHOLD"),
    )
    for spec_key, env_key in mapping:
        val = spec.get(spec_key)
        if val is None or str(val).strip() == "":
            continue
        os.environ[env_key] = str(val)
        exported[env_key] = str(val)
    conc = spec.get("concurrency")
    if conc is not None and str(conc).strip():
        os.environ["CONC"] = str(conc)
        exported["CONC"] = str(conc)
    metric_basis = str(spec.get("metric_basis") or "").strip()
    if metric_basis:
        os.environ["GEAK_METRIC_BASIS"] = metric_basis
        exported["GEAK_METRIC_BASIS"] = metric_basis
        # GEAK_METRIC_BASIS records the DECLARED basis; it is not what selects
        # the axis. bench_e2e.sh medians whichever throughput E2E_METRIC names
        # and defaults it to "output". Under Hyperloom that variable arrives in
        # our own environment (the orchestrator injects it), which is why this
        # was never noticed -- but nothing inside GEAK was setting it, so a run
        # driven from a handoff alone graded a 140:1 prefill-heavy trace on the
        # output axis, where a large change in total work barely moves the
        # number. Derive it here, and never overwrite an inherited value so the
        # orchestrator stays authoritative over its own runs. A basis this build
        # cannot measure goes through verbatim: bench_summarize.py refuses it by
        # name, where defaulting to output would grade a different axis silently.
        if "E2E_METRIC" not in os.environ:
            axis = _E2E_METRIC_FOR_BASIS.get(metric_basis, metric_basis)
            os.environ["E2E_METRIC"] = axis
            exported["E2E_METRIC"] = axis
    return exported


def agentx_preflight(h: dict) -> list[str]:
    """Report missing AgentX prerequisites BEFORE the run burns a server launch.

    aiperf is not in the base serving image -- the orchestrator pip-installs it
    into its own environment as part of enabling AgentX. When GEAK is dispatched
    into a container that never ran that install, the client adapter cannot
    discover the gap until it has already launched and warmed a server, which on
    this model is a ~20 minute detour to reach a one-line error. This states the
    gap at dispatch instead.

    Returns human-readable problem strings (empty when the run can proceed). It
    only reports; agentx_refusal decides which problem stops the run.
    """
    spec = h.get("workload_spec")
    if not isinstance(spec, dict) or str(spec.get("kind") or "") != WORKLOAD_KIND_AGENTX:
        return []
    problems: list[str] = []
    client_problem = _agentx_client_problem(spec)
    if client_problem:
        problems.append(client_problem[0])
    # The mapper is only a real gap when the vendored fallback is missing too.
    # GEAK ships a copy beside the client adapter precisely so a run without an
    # InferenceX checkout is not a failure; reporting its absence as a problem
    # would send an operator hunting for a checkout they do not need.
    vendored_mapper = E2E_DIR / "scripts" / "adapters" / "clients" / "map_aiperf.py"
    ix_root = os.environ.get("INFERENCEX_PATH", "").strip()
    ix_mapper = ix_root and any(
        os.path.isfile(os.path.join(ix_root, rel))
        for rel in ("benchmarks/map_aiperf.py", "assets/agentx/map_aiperf.py")
    )
    if not ix_mapper and not vendored_mapper.is_file():
        problems.append(
            "no map_aiperf.py to convert the aiperf export into a canonical "
            f"result: INFERENCEX_PATH={ix_root or '<unset>'} has none (expected "
            f"benchmarks/ or assets/agentx/) and the vendored copy at "
            f"{vendored_mapper} is missing."
        )
    for problem in problems:
        sys.stderr.write(f"!!! AgentX preflight: {problem}\n")
    return problems


def agentx_refusal(h: dict) -> str | None:
    """Why an AgentX run must stop before its first server launch, or None.

    A client named by an absolute path that cannot start is refused: no PATH can
    change that. A bare name that does not resolve only warns, since PATH inside
    the bench subprocess is not always the PATH here; GEAK_STRICT_AGENTX_PREFLIGHT=1
    refuses it too.
    """
    spec = h.get("workload_spec")
    if not isinstance(spec, dict) or str(spec.get("kind") or "") != WORKLOAD_KIND_AGENTX:
        return None
    problem = _agentx_client_problem(spec)
    if problem and (problem[1] or _env_flag("GEAK_STRICT_AGENTX_PREFLIGHT")):
        return problem[0]
    return None


def _agentx_client_problem(spec: dict) -> tuple[str, bool] | None:
    """Why the AgentX client cannot start here, and whether that holds on any PATH.

    Resolved in the bench's order: AIPERF_BIN from the environment, else the
    declaration's aiperf_bin (bench_env.sh assigns it only when the environment
    left it unset), else aiperf on PATH.
    """
    client = (
        os.environ.get("AIPERF_BIN", "").strip()
        or str(spec.get("aiperf_bin") or "").strip()
        or "aiperf"
    )
    if os.path.isabs(client):
        why = _client_start_problem(client)
        return (f"the AgentX client {client} {why}", True) if why else None
    found = shutil.which(client)
    if not found:
        missing = (
            f"aiperf not found on PATH (looked for {client!r}); the AgentX "
            "client cannot replay traces. Install the AgentX-capable aiperf "
            "into this environment, or set AIPERF_BIN to its path."
        )
        return missing, False
    why = _client_start_problem(found)
    return (f"the AgentX client {client!r} resolves to {found}, which {why}", False) if why else None


def _client_start_problem(path: str) -> str | None:
    """Why exec() of ``path`` fails here, or None when nothing says it would.

    X_OK alone passes a venv's console script whose interpreter is gone. The venv's
    python links to the interpreter that built it, outside the venv (uv installs its
    own), so a container without that interpreter cannot start the script.
    """
    if not os.path.isfile(path):
        return "does not exist"
    if not os.access(path, os.X_OK):
        return "is not executable"
    bin_dir = os.path.dirname(os.path.realpath(path))
    venv_python = os.path.join(bin_dir, "python")
    if (
        os.path.isfile(os.path.join(os.path.dirname(bin_dir), "pyvenv.cfg"))
        and os.path.islink(venv_python)
        and not os.path.exists(venv_python)
    ):
        return f"is in a venv whose interpreter is gone ({venv_python} -> {os.readlink(venv_python)})"
    return None


# ---------------------------------------------------------------------------
# Server-launch RECIPE alignment (WHO launches the server, not the client).
# ---------------------------------------------------------------------------
# Backends for which Magpie ships a server-phase launch script (its scripts all
# share ONE contract, so a single backend-agnostic launcher adapter serves them
# all). Extend this set as Magpie adds backends — never add per-backend code.
_MAGPIE_BACKENDS = {"atom", "sglang", "vllm"}

# The flat scalars we need out of the orchestrator's launch recipe. Keep this
# lightweight scan separate from the BaseLoader parse used for the nested
# ``envs:`` mapping: these fields are optional launch-discovery hints, whereas
# malformed environment replay must follow the strict fail-closed path.
_RECIPE_KEYS = ("inferencex_path", "benchmark_script", "framework", "runner_type")

# A cross-harness ratio only means something when both sides measured the same
# WORKLOAD, and the way that breaks is silent. In the orchestrator's AgentX mode
# the served load is a replay of real agentic traces (p50 ~89k input tokens, p99
# past 500k) while the handoff still carries the CLI's synthetic isl/osl
# defaults of 1024/1024 -- roughly two orders of magnitude apart. A GEAK run that
# takes those defaults at face value measures a ~1k-token synthetic sweep and
# then divides it into an agentic denominator. Measured on Kimi-K3: 465.7
# synthetic tok/s over the 169.0 tok/s agentic baseline presents as a 2.76x win
# with no kernel changed at all.
#
# The KIND of workload is the discriminator, not metric_basis -- both sides
# report aggregate_output_tok_s, so the bases match while the loads do not.
AGENTX_CLIENT_SCRIPT = "aiperf_client.sh"
AGENTX_BENCH_CLIENT = "agentx"
WORKLOAD_KIND_AGENTX = "agentx_trace_replay"
WORKLOAD_KIND_SYNTHETIC = "synthetic_isl_osl"
WORKLOAD_KIND_UNKNOWN = "unknown"

# Names the recipe may carry that GEAK must nevertheless own, because they
# address THIS run's resources rather than the served configuration. Replaying
# the orchestrator's values would not be fidelity -- it would point the server
# at a port the orchestrator released months ago, a GPU this run was not given,
# or another run's log file. Everything NOT listed here is replayed verbatim.
#
# The overlay is on the list for a different reason: applying it is the entire
# purpose of a GEAK run, so the orchestrator's PYTHONPATH must not displace it.
_RECIPE_ENV_GEAK_OWNED = frozenset({
    "PORT", "RESULT_DIR", "SERVER_LOG", "PROFILE", "PROFILE_DIR", "PYTHONPATH",
    "MAGPIE_RUN_PHASE", "MAGPIE_SERVER_PID_FILE", "BENCHMARK_BASE_URL",
    # What this run was asked to serve, not what the recipe happened to record.
    # The launcher passes both explicitly and so overrides them by ordering
    # anyway; naming them here is what keeps RECIPE_ENV_REPLAYED honest instead
    # of advertising a variable a later layer silently displaces.
    "MODEL", "TP",
    # GPU pinning: the recipe names whichever of these its own runner used, and
    # any of them left at the orchestrator's value would fight the device this
    # run was allocated. Filtering them from the RECIPE replay is independent of
    # how the launcher pins devices (ROCR-only on a bare box vs HIP-on-top when
    # an outer ROCR mask is already set — see magpie.sh).
    "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    "VLLM_TORCH_PROFILER_DIR", "SGLANG_TORCH_PROFILER_DIR",
})


# A shell environment-variable name: a leading letter/underscore then word
# characters. Anything else (notably a leading-dash token like
# ``-SCUDA_VISIBLE_DEVICES`` that GNU ``env`` parses as the --split-string
# OPTION) is NOT an env var and must never reach the replay file.
_VALID_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _RecipeYAMLError(Exception):
    """The launch recipe exists and PyYAML is available, but it does not parse.

    Distinct from "PyYAML absent": a genuine parse error must fail closed rather
    than be silently reinterpreted by the degraded line scanner.
    """


def _env_flag(name: str) -> bool:
    """Truthiness for an opt-in env switch, matching the spelling used elsewhere."""
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def _find_envs_map(node: Any) -> dict | None:
    """Locate the recipe's ``envs`` mapping in a parsed YAML document.

    The orchestrator emits ``envs:`` either nested under ``benchmark:`` (in the
    launch recipe) or at the document root (in the per-round effective config).
    Search depth-first and prefer the first NON-EMPTY mapping: an unrelated
    metadata ``envs: {}`` must not hide the later launch environment. Return an
    empty mapping only when at least one empty ``envs`` mapping exists and no
    non-empty mapping exists anywhere in the document.
    """
    if isinstance(node, dict):
        cand = node.get("envs")
        saw_empty = isinstance(cand, dict)
        if isinstance(cand, dict) and cand:
            return cand
        for value in node.values():
            found = _find_envs_map(value)
            if found:
                return found
            if found is not None:
                saw_empty = True
        return {} if saw_empty else None
    elif isinstance(node, list):
        saw_empty = False
        for item in node:
            found = _find_envs_map(item)
            if found:
                return found
            if found is not None:
                saw_empty = True
        return {} if saw_empty else None
    return None


def _stringify_env_value(value: Any) -> str | None:
    """Render one recipe env value as the string the shell must receive.

    Env vars are strings, but the recipe records typed YAML scalars (an int for
    ``MAX_MODEL_LEN``, a quoted string for a boolean). Non-scalars -- a nested
    map or a list -- are not environment variables and are dropped (``None``);
    ``None`` (a bare ``KEY:`` with no value under a typing loader such as
    ``safe_load``) is dropped for the same reason. Literal/folded block scalars
    arrive with a trailing newline the dumper added that carries no meaning once
    the value is word-split as args, so it is stripped.

    An EXPLICIT empty value (``KEY: ''``) is KEPT as the empty string: the
    orchestrator recorded ``KEY`` set-but-empty, which is distinct from unset,
    and dropping it would silently change the replayed environment. (Under the
    string-preserving ``BaseLoader`` the production path uses, a bare ``KEY:``
    also arrives as ``''`` rather than ``None``; keeping it errs toward fidelity
    -- replaying an empty var -- rather than dropping a value the recipe held.)
    """
    if value is None or isinstance(value, (dict, list)):
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value.rstrip("\n")
    return str(value)


def _recipe_envs_from_yaml(text: str) -> dict[str, str] | None:
    """Parse the ``envs:`` map with a real YAML parser (PyYAML).

    Returns the extracted mapping on success (possibly empty when the recipe
    names no ``envs`` block), or ``None`` only when PyYAML is unavailable so a
    non-strict caller can fall back to the line scanner. Parse errors raise.

    A real parser is required because replay-warm recipes fold a multi-line
    ``EXTRA_<BE>_ARGS`` as an IMPLICIT plain scalar (no ``|``/``>`` indicator)
    whose continuation lines can carry JSON with colons, e.g.
    ``--speculative-config {"method":"ngram",...}``. A line-oriented scan cannot
    tell such a folded continuation from a new mapping key without
    reimplementing YAML, and silently truncates the kernel-dispatch flags.

    Returns ``None`` ONLY when PyYAML is unavailable (``ImportError``) so the
    caller degrades to the line scanner. When PyYAML IS present but the document
    does not parse, raises :class:`_RecipeYAMLError`: a malformed recipe must
    fail closed, not be handed to the degraded scanner (which would happily
    store a truncated flow scalar as if it were a valid environment).

    Parsed with ``BaseLoader`` so every scalar and key is read as its literal
    STRING, not YAML 1.1's implicit types -- ``yes``/``on`` stay ``"yes"``/``"on"``
    (not ``True``), ``0x10`` stays ``"0x10"`` (not ``16``), and a key ``ON`` stays
    ``"ON"`` (not the boolean ``True``). Environment variables are strings, so
    whether PyYAML is installed must not change the replayed value; BaseLoader is
    what keeps this path and the scanner fallback in agreement.
    """
    try:
        import yaml
    except ImportError:
        return None
    try:
        doc = yaml.load(text, Loader=yaml.BaseLoader)
    except yaml.YAMLError as exc:
        raise _RecipeYAMLError(str(exc)) from exc
    envs = _find_envs_map(doc)
    if envs is None:
        return {}
    out: dict[str, str] = {}
    for key, value in envs.items():
        rendered = _stringify_env_value(value)
        if rendered is not None:
            out[str(key)] = rendered
    return out


def _recipe_env_block_scan(text: str) -> dict[str, str]:
    """Indentation-scoped fallback used only when PyYAML is unavailable.

    Handles the same shapes as the YAML path -- single-line values, explicit
    ``|``/``>`` block scalars, nested-map skipping, and IMPLICIT plain-scalar
    continuation (more-indented lines folded into the value with spaces) -- but a
    hand scan cannot disambiguate every YAML edge, so it is strictly the degraded
    path taken only when the parser is missing.
    """
    envs: dict[str, str] = {}
    block_indent: int | None = None
    nested_indent: int | None = None
    lines = text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if block_indent is None:
            if line.strip() == "envs:":
                block_indent = indent
            continue
        if indent <= block_indent:
            break  # dedented out of the block
        if nested_indent is not None:
            if indent > nested_indent:
                continue  # still inside a nested map
            nested_indent = None
        key, sep, value = line.strip().partition(":")
        if not sep or not key:
            continue
        key = key.strip()
        value = value.strip()
        # Explicit YAML block scalar: `|` (literal) / `>` (folded), optionally
        # followed by chomping/indent indicators (+, -, digits). Consume the
        # more-indented block, joining folded scalars with spaces and literal
        # scalars with newlines (both word-split harmlessly as server args).
        if value and value[0] in "|>" and (
            len(value) == 1 or set(value[1:]) <= set("+-0123456789")
        ):
            folded = value[0] == ">"
            block_lines: list[str] = []
            content_indent: int | None = None
            while i < n:
                nxt = lines[i]
                if not nxt.strip():
                    block_lines.append("")
                    i += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip())
                if content_indent is None:
                    if nxt_indent <= indent:
                        break  # nothing more-indented than the key => empty scalar
                    content_indent = nxt_indent
                elif nxt_indent < content_indent:
                    break  # dedented out of the scalar content
                block_lines.append(nxt[content_indent:])
                i += 1
            while block_lines and not block_lines[-1]:
                block_lines.pop()  # drop trailing padding the dumper may add
            joined = (" " if folded else "\n").join(block_lines)
            envs[key] = joined.strip() if folded else joined
            continue
        if not value:
            # BaseLoader represents a bare `KEY:` as an empty string unless the
            # following significant line is more indented (a nested map). Look
            # ahead so the fallback preserves that same set-but-empty semantic
            # while still skipping nested values and their children.
            j = i
            while j < n and (
                not lines[j].strip() or lines[j].lstrip().startswith("#")
            ):
                j += 1
            if j < n and (len(lines[j]) - len(lines[j].lstrip())) > indent:
                nested_indent = indent
            else:
                envs[key] = ""
            continue
        # Inline plain scalar. Fold any IMPLICIT continuation: lines indented
        # deeper than the key with no block indicator are part of this value
        # (YAML plain-scalar folding), e.g. a multi-line EXTRA_<BE>_ARGS. This is
        # unambiguous inside envs: a key with an inline value can never be
        # followed by a nested map, so a deeper line must be a continuation.
        while i < n:
            nxt = lines[i]
            if not nxt.strip():
                break  # a blank line ends the plain scalar
            if (len(nxt) - len(nxt.lstrip())) <= indent:
                break  # dedent -> next key or end of block
            value = f"{value} {nxt.strip()}"
            i += 1
        envs[key] = value.strip("'\"")
    return envs


def _recipe_env_block(recipe_path: str) -> dict[str, str]:
    """Read the orchestrator's recorded launch environment (the ``envs:`` map).

    This is the block :func:`_recipe_fields` skips. It is the only record of
    what the orchestrator's server actually inherited, and until it is replayed
    the two launches agree only where their DEFAULTS happen to agree -- which is
    agreement by coincidence, not by construction, and silently stops holding
    the moment the orchestrator sets something explicitly.

    Parsed with PyYAML (a declared dependency) so both shapes the orchestrator
    emits are handled -- ``envs:`` nested under ``benchmark:`` and ``envs:`` at
    column 0 -- and, critically, so an IMPLICIT plain-scalar continuation of a
    multi-line ``EXTRA_<BE>_ARGS`` survives intact (a line scan truncates it).
    Falls back to an indentation scan only if PyYAML is MISSING (ImportError).

    Fail-close semantics: a recipe that PyYAML rejects, or bytes that are not
    valid UTF-8, are NOT quietly handed to the degraded line scanner (which
    would store a truncated flow scalar as though it were a valid environment)
    -- they raise, and this function turns that into a hard stop under
    ``GEAK_STRICT_RECIPE_ENV`` or a warning + ``{}`` otherwise. Missing PyYAML is
    the ONLY condition that legitimately reaches the scanner.

    Returns ``{}`` when the file is unreadable or names no ``envs:`` block --
    callers distinguish "nothing recorded" from "could not read" via the recipe
    fields they already hold.
    """
    if not recipe_path:
        return {}
    # No errors="ignore": undecodable bytes mean a corrupt recipe, and silently
    # dropping them could split a flow scalar mid-token. Fail closed instead.
    try:
        text = Path(recipe_path).read_text(encoding="utf-8")
    except OSError:
        return {}
    except UnicodeDecodeError as exc:
        return _recipe_env_fail_closed(
            recipe_path, f"is not valid UTF-8 ({exc})"
        )
    try:
        parsed = _recipe_envs_from_yaml(text)
    except _RecipeYAMLError as exc:
        return _recipe_env_fail_closed(recipe_path, f"is not valid YAML ({exc})")
    if parsed is not None:
        return parsed
    # A strict aligned launch must be independently validated as YAML. The
    # scanner supports old/offline hosts in non-strict mode, but cannot prove a
    # malformed document safe, so strict mode refuses when PyYAML is unavailable.
    if _env_flag("GEAK_STRICT_RECIPE_ENV"):
        return _recipe_env_fail_closed(
            recipe_path,
            "cannot be validated because PyYAML is unavailable",
        )
    print(
        "[run_e2e] WARNING: PyYAML is unavailable; using the degraded recipe "
        "env scanner. Set GEAK_STRICT_RECIPE_ENV=1 to refuse.",
        file=sys.stderr,
    )
    return _recipe_env_block_scan(text)


def _recipe_env_fail_closed(recipe_path: str, why: str) -> dict[str, str]:
    """React to an unparseable recipe env block.

    Under ``GEAK_STRICT_RECIPE_ENV`` a malformed recipe is a hard stop: the
    launch env cannot be reconstructed, so serving a coincidentally-defaulted
    stack would be a silent fidelity break. Otherwise warn loudly and return an
    empty block so the caller proceeds on script defaults (the same posture as a
    recipe that records no ``envs:`` at all), never on partial garbage.
    """
    msg = f"recipe env block {recipe_path} {why}"
    if _env_flag("GEAK_STRICT_RECIPE_ENV"):
        raise SystemExit(
            f"[run_e2e] {msg}; refusing to launch under GEAK_STRICT_RECIPE_ENV.\n"
            "    Fix the recipe, or unset GEAK_STRICT_RECIPE_ENV to fall back to\n"
            "    script defaults with no recorded environment replayed."
        )
    print(
        f"[run_e2e] WARNING: {msg}; replaying NO recorded environment "
        "(script defaults only). Set GEAK_STRICT_RECIPE_ENV=1 to refuse.",
        file=sys.stderr,
    )
    return {}


def _sanitize_replay_path(path_value: str) -> tuple[str | None, list[str]]:
    """Keep only existing directories from a recorded ``PATH``.

    The orchestrator's recipe often records a host-local venv prefix
    (``/opt/venv/bin:...``). Replaying it verbatim on a box where that prefix
    is gone would put a dead entry first on ``PATH`` and silently select the
    wrong interpreter / miss the intended one. Drop missing components; if
    nothing remains, drop ``PATH`` from the replay entirely so the ambient
    process ``PATH`` stands.

    Returns ``(sanitized_or_None, dropped_components)``.
    """
    kept: list[str] = []
    dropped: list[str] = []
    for part in path_value.split(":"):
        if not part:
            continue
        if Path(part).is_dir():
            kept.append(part)
        else:
            dropped.append(part)
    return (":".join(kept) if kept else None), dropped


def _recipe_launch_env(h: dict) -> tuple[dict[str, str], list[str]]:
    """Partition the recipe's recorded environment into replay set + GEAK-owned.

    Returns ``(replay, owned)`` where ``replay`` is applied verbatim underneath
    the launch and ``owned`` names the variables GEAK deliberately overrode.
    Reporting ``owned`` rather than dropping it silently is what lets a reviewer
    see the complete list of ways this launch is allowed to differ.

    ``PATH`` is existence-checked before replay: missing directories are dropped
    (and the whole variable omitted when nothing remains).
    """
    recorded = _recipe_env_block(str(h.get("launch_recipe") or ""))
    # Every replayed key becomes an `env NAME=VALUE` operand at the shell. A name
    # that is not a valid POSIX identifier (spaces, `-`, a leading `-` that `env`
    # would read as an OPTION, an `=` in the name) cannot be a real environment
    # variable and could smuggle an option/command token onto the launch line.
    # Drop such names here so the shell only ever sees clean assignments; the
    # launcher's own allowlist is the second half of this defence in depth.
    bad = [k for k in recorded if not _VALID_ENV_NAME.match(str(k))]
    if bad:
        if _env_flag("GEAK_STRICT_RECIPE_ENV"):
            raise SystemExit(
                "[run_e2e] recipe env block records non-identifier name(s) "
                f"{bad!r}; refusing to launch under GEAK_STRICT_RECIPE_ENV."
            )
        print(
            ">>> recipe alignment: dropping recorded env name(s) that are not "
            f"valid identifiers: {bad!r}",
            file=sys.stderr,
        )
        recorded = {k: v for k, v in recorded.items() if _VALID_ENV_NAME.match(str(k))}
    replay = {k: v for k, v in recorded.items() if k not in _RECIPE_ENV_GEAK_OWNED}
    owned = sorted(k for k in recorded if k in _RECIPE_ENV_GEAK_OWNED)
    if "PATH" in replay:
        sanitized, dropped = _sanitize_replay_path(replay["PATH"])
        if dropped:
            print(
                ">>> recipe alignment: dropping missing PATH component(s) from "
                f"replay: [{':'.join(dropped)}]",
                file=sys.stderr,
            )
        if sanitized is None:
            print(
                ">>> recipe alignment: recorded PATH has no existing directories; "
                "leaving the ambient PATH in place.",
                file=sys.stderr,
            )
            del replay["PATH"]
        else:
            replay["PATH"] = sanitized
    return replay, owned


def _recipe_fields(recipe_path: str) -> dict[str, str]:
    """Read the flat scalars we need out of an orchestrator launch recipe.

    Returns ``{}`` for a missing/unreadable recipe so every caller degrades to
    the native launch instead of failing the run.
    """
    if not recipe_path:
        return {}
    try:
        text = Path(recipe_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.strip().partition(":")
        # First occurrence wins; the nested env map uses UPPERCASE names and so
        # cannot collide with these keys.
        if sep and key in _RECIPE_KEYS and key not in fields:
            fields[key] = value.strip().strip("'\"")
    return fields


def _magpie_script_from_recipe(h: dict) -> str:
    """Rebuild the path of the launch script the orchestrator itself ran.

    This is the one piece of the launch recipe that never survived the handoff.
    The orchestrator transfers its accepted flags and env, but the script it
    launched with owns the platform kernel preset, ``--trust-remote-code`` and
    the gpu-mem-util default — none of which are flags, so none of which a
    flag-scraper can recover. Without the script GEAK re-baselines a different
    engine and the same configuration serves measurably slower.

    The handoff does name the recipe file, and the recipe names both the
    InferenceX checkout and the script inside it, so the path is derivable
    without asking the orchestrator to send anything new.

    The checkout the RECIPE names is host-local and content-hash addressed
    (``.../inferencex_local/<hash>``), so a container rebuild, a move to another
    box, or a post-mortem re-run invalidates that one path while the very same
    checkout is still on disk elsewhere. We therefore try, in order:

      1. the checkout the recipe names — the only one the orchestrator provably
         launched from, so whenever it resolves nothing else is consulted and
         the result is exactly what it was before this fallback existed;
      2. ``handoff.inferencex_path`` — same handoff, same writer, but usually
         on durable storage rather than in a container-local cache;
      3. ``$INFERENCEX_PATH``.

    2 and 3 are the same two sources :func:`apply_bench_client` already trusts
    to locate the bench client, so the launcher and the client now resolve
    against ONE checkout instead of disagreeing about which one exists. Every
    candidate passes the identical usability check below, and the first is
    still preferred, so a fallback can only turn "" into a working script — it
    can never displace a good one.

    Returns "" whenever no script can be confirmed usable on this box.
    """
    fields = _recipe_fields(str(h.get("launch_recipe") or ""))
    name = fields.get("benchmark_script", "")
    if not name:
        return ""
    seen: set[str] = set()
    for root in (
        fields.get("inferencex_path", ""),
        str(h.get("inferencex_path") or ""),
        os.environ.get("INFERENCEX_PATH", ""),
    ):
        root = root.strip()
        if not root or root in seen:
            continue
        seen.add(root)
        benchmarks = Path(root) / "benchmarks"
        # Mirror the orchestrator's own lookup: top level first, then
        # subdirectories (its checkouts keep some scripts under single_node/ /
        # multi_node/).
        candidates = [benchmarks / name]
        try:
            # rglob rejects an absolute pattern with NotImplementedError
            if not Path(name).is_absolute():
                candidates.extend(sorted(benchmarks.rglob(name)))
        except OSError:
            pass
        for candidate in candidates:
            if not candidate.is_file():
                continue
            # The script sources benchmark_lib.sh from its own directory and
            # dies without it. Checking here turns a half-populated checkout
            # into a native-launch degrade instead of a hard failure at first
            # bench.
            if not (candidate.parent / "benchmark_lib.sh").is_file():
                continue
            return str(candidate)
    return ""


_DRIVER_SMI = ("rocm-smi", "amd-smi", "rocminfo", "nvidia-smi")


def _exec_dir(name: str) -> Path | None:
    """A writable `name` directory on a mount that may execute: PATH lookup skips a stub on a
    noexec mount (a container's TMPDIR=/dev/shm) and runs the real tool behind it."""
    statvfs, noexec = getattr(os, "statvfs", None), getattr(os, "ST_NOEXEC", 8)
    for base in dict.fromkeys((tempfile.gettempdir(), "/tmp", "/var/tmp", os.path.expanduser("~/.cache"))):
        d = Path(base) / name
        try:
            d.mkdir(parents=True, exist_ok=True)
            if statvfs is None or not statvfs(d).f_flag & noexec:
                return d
        except OSError:
            continue
    return None


def _shadow_driver_smi(state: str) -> None:
    """Put stubs for the GPU-inventory tools first on PATH. They read the device nodes, not the
    masks, so on a driver that has GPUs they report cards no engine of this run is on; an agent
    then reads another job's VRAM as its own. The stub names the forwarded command instead.
    mn.py drops this dir from the PATH a node's shell gets, so a node that is this machine
    keeps the real tools too."""
    prefix = _mn_module().DRIVER_BIN_PREFIX
    d = _exec_dir(f"{prefix}{hashlib.sha1(state.encode()).hexdigest()[:12]}")
    if d is None:
        sys.stderr.write("!!! multinode: no writable directory here may execute files; the driver's "
                         f"{', '.join(_DRIVER_SMI)} are not shadowed\n")
        return
    exec_cmd = (f"GEAK_MN_STATE={shlex.quote(state)} python3 "
                f"{shlex.quote(str(GEAK_ROOT / 'e2e_workflow' / 'scripts' / 'multi_node' / 'mn.py'))} exec")
    for tool in _DRIVER_SMI:
        stub = d / tool
        stub.write_text(
            "#!/bin/sh\ncat >&2 <<EOF\n"
            f"!!! {tool}: this is the multinode driver; its GPUs are not this run's. Run it on a node:\n"
            f"    {exec_cmd} --target <master|rank<N>|prefill|decode> -- {tool} $*\n"
            "EOF\nexit 1\n", encoding="utf-8")
        stub.chmod(0o755)
    path = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([str(d)] + [p for p in path if p != str(d)])


def apply_bench_launcher(h: dict, backend: str | None = None) -> str:
    """Align the SERVER LAUNCH recipe with the external orchestrator (Magpie).

    A "completely-aligned" throughput number needs the SERVER launched the SAME
    way the orchestrator's baseline was: same mem-fraction / gpu-mem-util,
    ``--disable-radix-cache``, ``--trust-remote-code``, ``*_USE_AITER`` /
    firmware-gated envs. The backend adapter's built-in ``launch_server`` line
    diverges from Magpie's script, which is the single biggest baseline gap. When
    the caller points us at Magpie's script we export ``BENCH_LAUNCHER=magpie`` +
    ``MAGPIE_LAUNCH_SCRIPT`` so EVERY ``bench_e2e.sh`` launches the server through
    that script (with the authored-kernel overlay prepended by the launcher
    adapter — which Magpie itself cannot do), mirroring :func:`apply_bench_client`.

    BACKEND-AGNOSTIC (never model/case specific): the SAME ``magpie`` launcher and
    the SAME resolution logic serve atom, sglang, vllm and any future Magpie backend —
    the launcher derives the per-backend flag/profiler var names from ``$BACKEND``.

    Resolution:
      * explicit ``handoff.bench_launcher`` / ``$BENCH_LAUNCHER`` wins
        (``BENCH_LAUNCHER=native`` is the escape hatch when the orchestrator's
        script cannot run on this box);
      * else enable ``magpie`` ONLY when a script is discoverable
        (``handoff.launch_server_script``, or generic ``$MAGPIE_LAUNCH_SCRIPT``,
        or per-backend ``$MAGPIE_<BACKEND>_SCRIPT`` e.g. ``$MAGPIE_ATOM_SCRIPT``,
        or derived from ``handoff.launch_recipe``)
        AND the backend is one Magpie supports; otherwise ``native``.

    When nothing is discoverable the native backend launch is kept, so the
    standalone / unaligned path is byte-identical to before.

    Returns the resolved launcher name (for --dry-run / logging).
    """
    requested = str(
        h.get("bench_launcher") or os.environ.get("BENCH_LAUNCHER", "") or ""
    ).strip().lower()
    backend = str(backend or h.get("framework") or "sglang").strip().lower()  # map_args' resolved backend
    # Discover the Magpie launch script, most explicit source first: handoff,
    # generic env, per-backend env (MAGPIE_SGLANG_SCRIPT / MAGPIE_VLLM_SCRIPT),
    # then derived from the launch recipe the handoff points at. The recipe is
    # last because it is inferred rather than stated, but in practice it is the
    # only source that is ever populated: the orchestrator names its recipe on
    # every handoff and names the script on none of them.
    script = str(h.get("launch_server_script") or "").strip()
    source = "handoff"
    if not script:
        script = str(
            os.environ.get("MAGPIE_LAUNCH_SCRIPT", "")
            or os.environ.get(f"MAGPIE_{backend.upper()}_SCRIPT", "")
            or ""
        ).strip()
        source = "env"
    if not script:
        script = _magpie_script_from_recipe(h)
        source = "launch_recipe"
    if script:
        # Normalise onto the generic var the backend-agnostic launcher reads.
        os.environ["MAGPIE_LAUNCH_SCRIPT"] = script
        os.environ["MAGPIE_LAUNCH_SCRIPT_SOURCE"] = source

    mn = _multinode(h)
    provided = any(isinstance(n, dict) and n.get("launch_command") for n in mn.get("nodes") or [])
    if not mn:
        # Only MULTI_NODE_STATE makes a run multinode. An inherited pin would send this host's
        # serving legs (bench_e2e.sh) and kernel GPU commands (gpu_lock.sh) to its nodes.
        stray = os.environ.pop("GEAK_MN_STATE", None)
        if stray:
            sys.stderr.write(f"note: ignoring inherited GEAK_MN_STATE={stray}: no MULTI_NODE_STATE, "
                             "this run serves on this host\n")
        if requested == "multinode":
            raise SystemExit("!!! BENCH_LAUNCHER=multinode needs MULTI_NODE_STATE (the caller's node_state.json)")
    if mn:
        # Every server starts on the pinned nodes (each pod's launch_command, wrapped per node
        # for magpie). GEAK_MN_STATE is the pin: bench_e2e.sh, gpu_lock.sh and
        # profile_kernel.sh are multinode only through it.
        launcher = "multinode"
        os.environ["GEAK_MN_STATE"] = _mn_spec(h)["state"]
        # This machine drives the nodes and serves nothing: no GPU command may land on a card
        # here, and mn.py check refuses a driver that still sees one.
        for mask in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            os.environ[mask] = ""
        _shadow_driver_smi(os.environ["GEAK_MN_STATE"])
    elif requested and requested != "auto":
        launcher = requested
    elif script and backend in _MAGPIE_BACKENDS:
        launcher = "magpie"
    else:
        launcher = "native"
    os.environ["BENCH_LAUNCHER"] = launcher
    if int(h.get("schema_version", 1) or 1) >= 2 and isinstance(
        h.get("baseline_env_spec"), dict
    ):
        # initial_extra_server_args was resolved from the COMPLETE server argv,
        # including the recipe layer.  Tell the Magpie adapter not to prepend
        # its recipe EXTRA_<BACKEND>_ARGS a second time. This remains true when
        # server_launch_flags is empty: the resolver still folded recipe args
        # into the canonical result.
        os.environ["EFFECTIVE_SERVER_ARGS_COMPLETE"] = "1"
    else:
        os.environ.pop("EFFECTIVE_SERVER_ARGS_COMPLETE", None)

    # Magpie's script defaults max-model-len to a value of its own (4096) that
    # has nothing to do with this run, and the orchestrator overrode it via env
    # when it measured the reference. Forward the same env so the script bakes
    # in the right value, instead of leaving the correct number to arrive as a
    # duplicate --max-model-len in EXTRA_<BACKEND>_ARGS and win only because
    # argparse happens to take the last occurrence. Only forwarded when the
    # handoff carried it; absent => the script's own default stands, which is
    # what the orchestrator served with.
    #
    # gpu-mem-util is deliberately NOT synthesized from a GEAK default here:
    # the recipe script and its recorded EXTRA_<BACKEND>_ARGS are the source of
    # truth (vLLM and ATOM do not necessarily share the same default).
    if launcher == "magpie" or provided:
        replay, owned = _recipe_launch_env(h)
        _export_recipe_env(h, replay, owned, source)

        try:
            max_model_len = int(h.get("max_model_len") or 0)
        except (TypeError, ValueError):
            max_model_len = 0
        # The recipe's own record outranks the handoff scalar: it is what the
        # reference server inherited, whereas max_model_len is a summary field
        # that travelled separately and can drift from it. Disagreement is not
        # fatal (a re-scoped run legitimately differs) but it is never silent --
        # an unnoticed drift here is precisely the class of bug that produced
        # the divergence this alignment exists to close.
        recorded_mml = replay.get("MAX_MODEL_LEN", "").strip()
        if recorded_mml:
            if max_model_len > 0 and recorded_mml != str(max_model_len):
                print(
                    f"!!! recipe records MAX_MODEL_LEN={recorded_mml} but the handoff "
                    f"says {max_model_len}; replaying the recipe's value.",
                    file=sys.stderr,
                )
            # Cleared so the launcher's own MAX_MODEL_LEN pass-through cannot
            # land on top of the replayed value.
            os.environ.pop("MAX_MODEL_LEN", None)
        elif max_model_len > 0:
            os.environ["MAX_MODEL_LEN"] = str(max_model_len)
    return launcher


def _export_recipe_env(
    h: dict, replay: dict[str, str], owned: list[str], source: str
) -> str:
    """Materialise the replay set for the launcher, or refuse to launch.

    Written as a NUL-delimited ``NAME=VALUE`` file rather than passed as a
    string: the recipe records PATH, and any value containing a space would be
    word-split into two bogus assignments by the unquoted ``env $VAR`` idiom the
    launcher uses for the flags it already had.

    WARNS when the recipe carries no replayable ``envs:`` values, but proceeds
    on defaults so GEAK runs smoothly even against older orchestrator output
    that omits the block. A block containing only GEAK-owned run coordinates is
    fully accounted for and needs no replay file. Set
    ``GEAK_STRICT_RECIPE_ENV=1`` to fail-close on an absent/empty record (useful
    in CI or when investigating a divergence).

    Returns the path written, or "" when there was nothing to write.
    """
    # Strictness follows the existence of a recipe alignment attempt, not how
    # the server script was discovered. An explicit handoff/env script still
    # launches against h["launch_recipe"] and must not bypass fail-close merely
    # because `source != "launch_recipe"`.
    strict = bool(str(h.get("launch_recipe") or "").strip()) and _env_flag(
        "GEAK_STRICT_RECIPE_ENV"
    )
    if not replay and owned:
        # The recipe did record an environment, but every entry is an explicit
        # run coordinate GEAK must replace (model/TP/port/GPU mask/etc.). There
        # is nothing to materialise, yet strict alignment is still satisfied:
        # the complete difference set is known and reported rather than absent.
        os.environ.pop("RECIPE_ENV_FILE", None)
        os.environ["RECIPE_ENV_SOURCE"] = str(h.get("launch_recipe") or "")
        os.environ["RECIPE_ENV_REPLAYED"] = ""
        os.environ["RECIPE_ENV_GEAK_OWNED"] = " ".join(owned)
        return ""
    if not replay:
        if strict:
            raise SystemExit(
                "!!! recipe alignment: the launch recipe\n"
                f"      {h.get('launch_recipe')}\n"
                "    records no envs: block, so the environment the reference server\n"
                "    ran with is unknown and this launch cannot be shown to match it.\n"
                "    Re-export the recipe with its envs, point BENCH_LAUNCHER=native at\n"
                "    an intentionally unaligned run, or unset GEAK_STRICT_RECIPE_ENV to\n"
                "    launch on defaults anyway."
            )
        if source == "launch_recipe":
            print(
                ">>> recipe alignment: the recipe carries no envs: block; launching "
                "with script defaults only. Set GEAK_STRICT_RECIPE_ENV=1 to refuse.",
                file=sys.stderr,
            )
        return ""

    # Resolve the eval dir the same way map_args does: h["eval_dir"] first, then
    # the GEAK_EVAL_DIR main() pins from ps_args (map_args never writes eval_dir
    # back into h, so on the --dry-run path h["eval_dir"] can be empty even
    # though the run has a real eval dir). When BOTH are empty there is no run
    # directory to own, so write a UNIQUE temp file instead of a fixed
    # gettempdir()/recipe_env.nul that two concurrent runs would clobber -- the
    # exact fixed-path collision that made a dry-run's .nul land where a later
    # inspection could not find it.
    out_dir = (
        str(h.get("eval_dir") or "").strip()
        or os.environ.get("GEAK_EVAL_DIR", "").strip()
    )
    path = ""
    tmp_path = ""
    try:
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            path = str(Path(out_dir) / "recipe_env.nul")
            fd, tmp_path = tempfile.mkstemp(
                prefix=".recipe_env.", suffix=".tmp", dir=out_dir
            )
        else:
            fd, path = tempfile.mkstemp(prefix="geak_recipe_env_", suffix=".nul")
            tmp_path = path
        with os.fdopen(fd, "wb") as fh:
            for key in sorted(replay):
                fh.write(f"{key}={replay[key]}".encode("utf-8") + b"\0")
            fh.flush()
            os.fsync(fh.fileno())
        if out_dir:
            os.replace(tmp_path, path)
            tmp_path = ""
    except OSError as exc:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if strict:
            raise SystemExit(
                f"!!! recipe alignment: cannot materialise the replay env ({exc}). "
                "Refusing to launch a server whose environment would silently differ "
                "from the reference."
            ) from exc
        return ""

    os.environ["RECIPE_ENV_FILE"] = path
    os.environ["RECIPE_ENV_SOURCE"] = str(h.get("launch_recipe") or "")
    os.environ["RECIPE_ENV_REPLAYED"] = " ".join(sorted(replay))
    os.environ["RECIPE_ENV_GEAK_OWNED"] = " ".join(owned)
    # stderr, not stdout: callers evaluate this function's stdout as shell
    # (run_ab.sh does `eval "$(python3 ... apply_bench_launcher ...)"`), so a
    # progress line on stdout is parsed as a command and kills the run.
    print(
        f">>> recipe alignment: replaying {len(replay)} recorded env var(s) "
        f"[{' '.join(sorted(replay))}]"
        + (f"; GEAK owns [{' '.join(owned)}]" if owned else ""),
        file=sys.stderr,
    )
    return path


def apply_alignment_flags(h: dict) -> dict:
    """Export optional cold/hot measurement-alignment flags so bench_e2e.sh inherits them.

    Currently: ``BENCH_COLD_FINAL`` — when on, bench_e2e.sh also measures ONE cold
    full round per bench (surfaced as ``cold_output_throughput_tok_s`` in each
    bench_summary.json and folded into ``result.json.alignment_metrics``).

    Default OFF. The round is labelled "cold" but only the FIRST bench of a
    session ever runs on a genuinely cold box: by the time the final leg is
    benched, the JIT/HIP kernel caches, torch.compile artifacts and the page
    cache are all warm, so its "cold" round is a warm round wearing the label.
    That makes the two cold numbers incomparable — the baseline's cold round
    pays the full cache-fill cost and the final's pays almost none — and the
    asymmetry has shown up as a double-digit phantom speedup. It stays available
    as a diagnostic (explicit truthy ``handoff.bench_cold_final`` or
    ``$BENCH_COLD_FINAL=1``) but no longer costs an extra full round per bench
    by default, and never decides the promoted number.
    Returns the flags it exported.
    """
    exported: dict[str, str] = {}
    raw = h.get("bench_cold_final")
    if raw is None:
        raw = os.environ.get("BENCH_COLD_FINAL")
    # Default OFF: enabled only on an explicit truthy value.
    if raw is None or str(raw).strip() == "":
        on = False
    else:
        on = str(raw).strip().lower() in {"1", "true", "yes", "on"}
    os.environ["BENCH_COLD_FINAL"] = "1" if on else "0"
    exported["BENCH_COLD_FINAL"] = "1" if on else "0"
    return exported


# ---------------------------------------------------------------------------
# Bench-protocol measurement alignment (measurement knobs, not the client).
# ---------------------------------------------------------------------------
# handoff.bench_protocol key -> bench_e2e.sh / client-adapter env var.
_BENCH_PROTOCOL_ENV = {
    "random_range_ratio": "RANDOM_RANGE_RATIO",
    "num_prompts": "NUM_PROMPTS",
    "num_warmups": "NUM_WARMUPS",
    "seed": "SEED",
}


def apply_bench_protocol(h: dict) -> dict:
    """Export the caller's measurement protocol so workflow bench_e2e.sh inherits it.

    ``handoff.bench_protocol`` carries the recorded bench knobs — chiefly
    ``random_range_ratio`` (fixed vs variable sequence lengths),
    ``num_prompts``, ``num_warmups`` and ``seed``. We export each provided key.
    For schema-v2 Hyperloom handoffs, the actual wrapper lifecycle is
    authoritative over stale metadata: fixed seed/range and 2*CONC client
    warmups, run on one server per leg whose first full round is a discarded
    warmup (Hyperloom's warmup_round/measure_round).

    IMPORTANT: only keys actually present in the handoff are exported. When
    ``bench_protocol`` is absent (e.g. GEAK run standalone, no external
    orchestrator), nothing is exported and ``bench_e2e.sh`` keeps its own
    defaults — so the standalone path is unchanged.

    Returns the dict of {env_var: value} it exported (for --dry-run / logging).
    """
    protocol = h.get("bench_protocol") or {}
    exported: dict[str, str] = {}
    if not isinstance(protocol, dict):
        return exported
    for key, env_var in _BENCH_PROTOCOL_ENV.items():
        if key not in protocol:
            continue
        val = protocol[key]
        if val is None or str(val).strip() == "":
            continue
        os.environ[env_var] = str(val)
        exported[env_var] = str(val)
    if int(h.get("schema_version", 1) or 1) >= 2 and isinstance(
        h.get("baseline_env_spec"), dict
    ):
        # Warm-server parity -- one server per leg, a discarded full warmup round, then the
        # timed round(s) on that hot server (Hyperloom's warmup_round/measure_round
        # lifecycle) -- is about the SERVER lifecycle, so it holds for either workload kind.
        # An AgentX replay gets no discarded round: bench_e2e.sh lets the replay warm itself per
        # lane, which is exactly Hyperloom's AgentX baseline and rebench.
        aligned = {
            "GEAK_REPEAT_MODE": "warm_server",
            # Pinned as env too (bench_e2e.sh honours it for MEASUREMENT_PURPOSE=validation only)
            # so pinning measurement_mode=isolated_server for search cannot drag validation off
            # Hyperloom's protocol, and so a role forwarding the global mode cannot drop it.
            "GEAK_VALIDATION_REPEAT_MODE": "warm_server",
            "REPLICA_RETRIES": "1",
        }
        # The remaining knobs shape a SYNTHETIC prompt sweep and only mean
        # something when both sides measured one. AgentX replays a fixed trace
        # corpus with its own seed and warmup contract, so fabricating prompt
        # counts or a range ratio for it would describe a workload nobody ran.
        if _baseline_workload_kind(h)[0] != WORKLOAD_KIND_AGENTX:
            # NUM_PROMPTS was the one protocol knob this block did not align, and
            # the two sides disagree by default: bench_e2e.sh falls back to Magpie's
            # fixed CONC*10, while the caller's own materializer scales the count
            # DOWN as the per-request sequence cost grows
            # ({<=1024:10, <=4096:5, <=16384:3, else 2} * CONC -- Hyperloom
            # ``_workload_envs.py``). At ISL+OSL=2048 that is 5*CONC there against
            # 10*CONC here: a different saturation regime, so a different tok/s,
            # measured under a header claiming the protocols match.
            #
            # bench_e2e.sh already implements that exact table (same thresholds,
            # same max(CONC*factor, CONC) clamp) behind NUM_PROMPTS_ADAPTIVE, so
            # aligning means switching it on rather than restating the arithmetic
            # in a second place that can drift. Only when the handoff did NOT pin a
            # count: an explicit num_prompts is the caller telling us what it
            # measured, and it still wins.
            if not str(protocol.get("num_prompts") or "").strip():
                aligned["NUM_PROMPTS_ADAPTIVE"] = "1"
            # InferenceX still receives 2*concurrency internal warmups, which
            # repeat prompt[0] to warm kernels/graphs; the outer full round is
            # what populates the prefix cache.
            # Some historical handoffs recorded an older small NUM_WARMUPS value;
            # keep the observed 2*concurrency client behavior while changing only
            # whether the separate outer full replay runs.
            workload = h.get("workload") or {}
            conc = max(1, int(workload.get("conc", 1) or 1))
            aligned.update(
                {
                    "NUM_WARMUPS": str(2 * conc),
                    "SEED": "0",
                    "RANDOM_RANGE_RATIO": "1",
                }
            )
        for env_var, value in aligned.items():
            os.environ[env_var] = value
            exported[env_var] = value
    return exported


# ---------------------------------------------------------------------------
# Invocation: SDK preferred, CLI fallback.
# ---------------------------------------------------------------------------
# Everything the agent says is CAPTURED for the life of the run: the SDK path
# accumulates fragments and joins them at the end, and the CLI path asks for
# --output-format json, which emits one blob on exit. Either way a multi-hour run
# prints nothing to its container log, so the workflow's own log() lines -- the
# phase transitions, and the "Kernel-targeting shape measured" line that says
# whether kernel work is aimed at the right regime -- are unreadable until it is
# over. Both consumption paths funnel through _iter_message_text(), so teeing
# there makes a run watchable with one write and no change to what is returned.
# Unset GEAK_LIVE_LOG => byte-identical behaviour.
_LIVE_LOG_PATH = os.environ.get("GEAK_LIVE_LOG", "")
_LIVE_LOG_BROKEN = False


def _live_log(texts: list[str]) -> None:
    """Append streamed agent text to a watchable file. Never raises.

    Observability must not be able to fail a run, so the first write error
    disables the tee for good rather than retrying on every message.
    """
    global _LIVE_LOG_BROKEN
    if not _LIVE_LOG_PATH or _LIVE_LOG_BROKEN or not texts:
        return
    try:
        with open(_LIVE_LOG_PATH, "a", encoding="utf-8", errors="replace") as fh:
            for text in texts:
                fh.write(text if text.endswith("\n") else text + "\n")
            fh.flush()
    except Exception:
        _LIVE_LOG_BROKEN = True


def _iter_message_text(msg: Any) -> list[str]:
    """Best-effort extraction of every text fragment from one SDK message.

    The workflow return (the JSON object carrying ``eval_dir``) can surface in
    different places across SDK versions / message shapes: the assistant's
    final text, a ``text`` content block, or the ``Workflow`` tool's
    ``tool_result`` payload. Collecting from ALL of them (instead of only the
    last assistant ``.text``) makes the handoff capture robust to the agent
    ending its turn on a tool/result block rather than a plain text echo.

    Returns every string fragment found on the message (never raises).
    """
    out: list[str] = []

    def _take(v: Any) -> None:
        if isinstance(v, str) and v.strip():
            out.append(v)

    # 1) Flat ``.text`` / ``.result`` attributes.
    _take(getattr(msg, "text", None))
    _take(getattr(msg, "result", None))
    # 2) Structured ``.content`` blocks (assistant text + tool_result content).
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        _take(content)
    elif isinstance(content, (list, tuple)):
        for block in content:
            _take(getattr(block, "text", None))
            if isinstance(block, dict):
                _take(block.get("text"))
                inner = block.get("content")
                if isinstance(inner, str):
                    _take(inner)
                elif isinstance(inner, (list, tuple)):
                    for ib in inner:
                        _take(getattr(ib, "text", None))
                        if isinstance(ib, dict):
                            _take(ib.get("text"))
    # 3) Dict-shaped messages (some SDK builds yield plain dicts).
    if isinstance(msg, dict):
        _take(msg.get("text"))
        _take(msg.get("result"))
    _live_log(out)
    return out


def _workflow_done_on_disk(eval_dir: str | None) -> bool:
    """True once the workflow wrote a TERMINAL marker (its very last on-disk act).

    Two terminal markers, both written AT/AFTER the final Validate leg:
      * ``workflow_return.json`` — the canonical schema-validated return the
        workflow persists as its FINAL action (see e2e_workflow.js). This is the
        authoritative "everything finished" signal and the file run_e2e.py reads
        first. It is the LAST thing the workflow writes, so it is the ideal gate.
      * ``director_e2e_validation.json`` — the Validate director's marker, written
        just before. Kept as an alternative in case the canonical persist step
        (an agent Write) failed.

    ``final/final_launch.sh`` is intentionally NOT terminal: it is written by the
    EARLIER Finalize phase, BEFORE Report/Validate. Treating it as done made the
    SDK completion gate fire one or two phases early and SKIP the grace poll that
    keeps the client (and the still-running, detached Validate leg) alive —
    orphaning the director before it could write its json. Keying off the two
    post-Validate markers is what lets the grace poll wait for the real last leg.
    """
    if not eval_dir:
        return False
    p = Path(eval_dir)
    return (p / WORKFLOW_RETURN_FILE).is_file() or (
        p / "director_e2e_validation.json"
    ).is_file()


def _invoke_via_sdk(prompt: str, timeout_s: int, eval_dir: str | None = None) -> str:
    """Drive the JS workflow through the SDK, version-robustly.

    Why not a one-shot ``query()``? Newer Claude Code builds (CLI >=2.1.183)
    route a ``Workflow`` invocation to a NON-BLOCKING *background task*: the
    main agent turn ends almost immediately ("...running in the background"),
    so ``query()``'s async iterator completes and the runner used to return —
    tearing the still-running workflow down with it. Older builds (<=2.1.181)
    run the same workflow synchronously inside the turn. Pinning an SDK version
    papers over this; it does not survive the next update.

    This implementation does NOT depend on whether the workflow blocks the
    turn. It uses the persistent ``ClaudeSDKClient`` (keeping the CLI process —
    and therefore any background workflow — alive) and consumes the FULL
    message stream, driving completion off the SDK's documented background-task
    lifecycle (``TaskStartedMessage`` -> ``TaskNotificationMessage``) plus the
    workflow's own on-disk terminal marker. It returns the joined transcript so
    the existing ``_parse_last_json_line`` scrape still works; when the return
    JSON is not in the transcript (the background path surfaces it via the
    task's ``output_file``/``summary``, which we append), main() falls back to
    the scrape-independent on-disk recovery against the same pinned eval_dir.
    """
    import anyio
    from claude_agent_sdk import ClaudeAgentOptions

    try:
        from claude_agent_sdk import ClaudeSDKClient
    except ImportError:  # very old SDK without the streaming client
        ClaudeSDKClient = None  # type: ignore[assignment]

    def _opts() -> "ClaudeAgentOptions":
        extra: dict = {}
        if CLAUDE_EFFORT in VALID_EFFORTS:
            extra["effort"] = CLAUDE_EFFORT
        return ClaudeAgentOptions(
            model=CLAUDE_MODEL,
            allowed_tools=ALLOWED_TOOLS,
            permission_mode="bypassPermissions",
            settings=WORKFLOW_SETTINGS,
            extra_args=extra,
            cwd=str(E2E_DIR),
            env=_sdk_child_env(),
            **({"cli_path": CLAUDE_BIN} if CLAUDE_BIN else {}),
        )

    async def _run_client() -> str:
        # Accumulate the FULL transcript (every text fragment from every
        # message) so the workflow-return JSON is recoverable wherever it
        # surfaced. Track background tasks by class NAME (the Task* message
        # types exist in both old and new SDKs, so name-matching keeps one code
        # path working across versions without import coupling).
        chunks: list[str] = []
        pending: set[str] = set()   # started-but-unfinished background tasks
        bg_started = False          # did the workflow ever background a task?
        terminal_task = False       # saw a TaskNotification (completed/failed)
        saw_result = False          # the main turn's ResultMessage arrived
        # Enforce the orchestrator's budget INSIDE the SDK path so we self-stop
        # before Hyperloom's outer kill_timeout SIGKILLs us (a SIGKILL would
        # skip result.json flushing entirely). anyio raises TimeoutError on
        # expiry, which main() maps to error_class="timeout".
        with anyio.fail_after(timeout_s):
            async with ClaudeSDKClient(options=_opts()) as client:
                await client.query(prompt)
                async for msg in client.receive_messages():
                    chunks.extend(_iter_message_text(msg))
                    _note_session_id(msg)
                    _note_sdk_result(msg)
                    name = type(msg).__name__
                    if name == "TaskStartedMessage":
                        tid = getattr(msg, "task_id", None)
                        if tid:
                            pending.add(tid)
                            bg_started = True
                    elif name == "TaskNotificationMessage":
                        terminal_task = True
                        pending.discard(getattr(msg, "task_id", None))
                        # The background path surfaces the workflow return via
                        # the task's output_file / summary rather than the main
                        # transcript — fold them in so the scrape can find it.
                        of = getattr(msg, "output_file", None)
                        if of:
                            try:
                                chunks.append(Path(of).read_text(encoding="utf-8"))
                            except OSError:
                                pass
                        summ = getattr(msg, "summary", None)
                        if isinstance(summ, str) and summ.strip():
                            chunks.append(summ)
                        # Phase-granularity heartbeat: cheap insurance against
                        # losing the ledger to a container that never gets to
                        # run _emit. Rate-limited, incremental, best-effort.
                        # A run that backgrounds nothing emits no notifications
                        # and gets only the final shot -- acceptable, because
                        # such runs are short.
                        _mirror_trace(eval_dir, throttle=True)
                    elif name == "ResultMessage":
                        saw_result = True

                    # ---- completion gate (independent of turn blocking) ----
                    # Never stop while a background task is still running.
                    if pending:
                        continue
                    # Authoritative: the optimizer wrote its terminal marker.
                    # This is the ONLY hard "the workflow finished a measured
                    # leg" signal and is independent of HOW the agent ran it.
                    if _workflow_done_on_disk(eval_dir):
                        break
                    # Pure synchronous path: the turn ended and no background
                    # task was EVER spawned — the workflow ran fully in-turn, so
                    # the turn's ResultMessage is itself terminal. (A missing
                    # marker here means an in-turn crash; disk-recovery judges.)
                    if saw_result and not bg_started:
                        break
                    # Background path "looks done": a task notified terminal AND
                    # the main turn produced a ResultMessage — BUT the workflow
                    # has not yet written its on-disk terminal marker. It may
                    # still be finishing a DETACHED leg (the integrate A/B
                    # reference/candidate bench is launched as a child process
                    # and outlives the task notification). Returning now would
                    # orphan that bench and discard a still-completing A/B. Stop
                    # consuming messages, but DO NOT close the client yet: fall
                    # through to the bounded grace poll below, which keeps the
                    # CLI (and the backgrounded workflow) alive while waiting for
                    # the authoritative marker to land.
                    if terminal_task and saw_result:
                        break

                # Grace window: we exited the message loop on the weak
                # background signal without an on-disk terminal marker. Keep the
                # persistent client open (so the detached integrate/Validate leg
                # keeps running) and poll the disk until the marker appears or
                # the bounded grace expires. The enclosing fail_after(timeout_s)
                # still caps total time, so this can never exceed the hard budget.
                if (
                    terminal_task
                    and saw_result
                    and bg_started
                    and not _workflow_done_on_disk(eval_dir)
                ):
                    deadline = time.monotonic() + DONE_GRACE_S
                    while time.monotonic() < deadline:
                        if _workflow_done_on_disk(eval_dir):
                            break
                        await anyio.sleep(DONE_POLL_S)
        return "\n".join(chunks)

    async def _run_query() -> str:
        # Legacy fallback for SDKs lacking ClaudeSDKClient. Behaves like the
        # original one-shot query (works for the synchronous in-turn path).
        from claude_agent_sdk import query
        chunks: list[str] = []
        with anyio.fail_after(timeout_s):
            async for msg in query(prompt=prompt, options=_opts()):
                chunks.extend(_iter_message_text(msg))
                _note_session_id(msg)
                _note_sdk_result(msg)
        return "\n".join(chunks)

    return anyio.run(_run_client if ClaudeSDKClient is not None else _run_query)


def _invoke_via_cli(prompt: str, timeout_s: int) -> str:
    claude = shutil.which("claude") or os.environ.get("CLAUDE_BIN", "claude")
    cmd = [
        claude, "-p", prompt,
        "--output-format", "json",
        "--settings", WORKFLOW_SETTINGS,
        "--model", CLAUDE_MODEL,
        "--allowed-tools", ",".join(ALLOWED_TOOLS),
        "--permission-mode", "auto",
    ]
    if CLAUDE_EFFORT in VALID_EFFORTS:
        cmd += ["--effort", CLAUDE_EFFORT]
    # IS_SANDBOX stays unconditional on this path (pre-existing behaviour);
    # _sdk_child_env only adds the opt-in config-dir redirect on top.
    env = dict(os.environ, IS_SANDBOX="1")
    env.update(_sdk_child_env())
    proc = subprocess.run(
        cmd, cwd=str(E2E_DIR), env=env, capture_output=True, text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        # A failed API call exits 1 with stderr empty: the error is in the stdout JSON.
        detail = (proc.stderr or "")[-2000:] or (proc.stdout or "")[-2000:]
        raise RuntimeError(f"claude CLI failed (rc={proc.returncode}): {detail}")
    # claude -p --output-format json wraps the assistant text; try to unwrap.
    out = proc.stdout.strip()
    try:
        wrapped = json.loads(out)
        if isinstance(wrapped, dict):
            _note_session_id(wrapped)
            _note_sdk_result(wrapped)
            return str(wrapped.get("result") or wrapped.get("text") or out)
    except json.JSONDecodeError:
        pass
    return out


def _runtime_selection_args() -> list[str]:
    """The agent/model selection flags passed to run_workflow.mjs.

    Precedence mirrors the runtime: a profile (agent+model combo) OR an explicit
    agent, plus an optional model override. A credential-derived agent is passed
    explicitly too, so the runtime resolves the same backend this process decided
    on instead of re-deriving it from its own view of the environment.
    """
    sel: list[str] = []
    if AGENT_PROFILE:
        sel += ["--profile", AGENT_PROFILE]
    if EFFECTIVE_BACKEND:
        sel += ["--agent", EFFECTIVE_BACKEND]
    if AGENT_MODEL:
        sel += ["--model", AGENT_MODEL]
    return sel


def runtime_combo_label() -> str:
    parts = []
    if AGENT_PROFILE:
        parts.append(f"profile={AGENT_PROFILE}")
    if EFFECTIVE_BACKEND:
        parts.append(f"agent={EFFECTIVE_BACKEND}"
                     + (" (from key)" if AUTO_BACKEND and not AGENT_BACKEND else ""))
    if AGENT_MODEL:
        parts.append(f"model={AGENT_MODEL}")
    return " ".join(parts) or "native (claude/Workflow)"


def _invoke_via_runtime(
    ps_args: dict, timeout_s: int, eval_dir: str | None = None
) -> dict:
    """Run the JS workflow on the standalone Node runtime with a swappable backend.

    Bypasses Claude Code's Workflow tool entirely: the runtime provides the
    Workflow globals and dispatches agent() calls to the selected agent CLI
    (claude | codex) via the config registry. The workflow's
    top-level return value is captured from the runtime's ``--result-file`` (most
    robust); we fall back to parsing stdout and finally to the on-disk
    ``workflow_return.json`` the JS also writes.
    """
    result_file = None
    metrics_file = None
    if eval_dir:
        result_file = str(Path(eval_dir) / "runtime_result.json")
        metrics_file = str(Path(eval_dir) / "runtime_metrics.json")
    cmd = [
        NODE_BIN, str(RUNTIME_SCRIPT), str(E2E_SCRIPT),
        "--args", json.dumps(ps_args),
        *_runtime_selection_args(),
    ]
    if result_file:
        cmd += ["--result-file", result_file]
    if metrics_file:
        cmd += ["--metrics-file", metrics_file]
    # The JS enforces the wall-clock budget internally (args.time_budget_s); give
    # the wrapper a margin so a graceful finalize is never killed prematurely.
    wrap_timeout = (timeout_s + 900) if timeout_s else None
    proc = subprocess.run(
        cmd, cwd=str(E2E_DIR), env=dict(os.environ, **_foreground_wait_env()),
        capture_output=True, text=True, timeout=wrap_timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"runtime (node, {runtime_combo_label()}) failed (rc={proc.returncode}): "
            f"{proc.stderr[-2000:]}"
        )
    # 1) result-file (authoritative top-level return).
    if result_file and Path(result_file).exists():
        try:
            obj = json.loads(Path(result_file).read_text())
            if isinstance(obj, dict) and obj.get("eval_dir"):
                return obj
        except (json.JSONDecodeError, OSError):
            pass
    # 2) stdout "WORKFLOW_RESULT <json>" line.
    try:
        return _parse_last_json_line(proc.stdout)
    except WorkflowParseError:
        pass
    # 3) on-disk workflow_return.json the JS persists as its final act.
    if eval_dir:
        wr = Path(eval_dir) / "workflow_return.json"
        if wr.exists():
            obj = _read_json(wr)
            if obj.get("eval_dir"):
                return obj
    raise WorkflowParseError(
        "runtime produced no parseable workflow return (with eval_dir). "
        f"Last 2000 chars of stdout:\n{(proc.stdout or '')[-2000:]}"
    )


def invoke_workflow(
    prompt: str, timeout_s: int, eval_dir: str | None = None,
    ps_args: dict | None = None,
) -> dict:
    """Run the JS workflow and return its parsed JSON return value.

    Dispatches on GEAK_AGENT_BACKEND / GEAK_AGENT_PROFILE: when either is set
    (and ps_args available), runs on the standalone Node runtime with the selected
    agent/model; otherwise the original Claude/Workflow path (SDK preferred, CLI
    fallback).
    """
    if USE_RUNTIME and ps_args is not None:
        return _invoke_via_runtime(ps_args, timeout_s, eval_dir)
    try:
        import claude_agent_sdk  # noqa: F401
        raw = _invoke_via_sdk(prompt, timeout_s, eval_dir)
    except ImportError:
        raw = _invoke_via_cli(prompt, timeout_s)
    return _parse_last_json_line(raw)


class WorkflowParseError(RuntimeError):
    """The agent output carried no parseable workflow return (no ``eval_dir``)."""


def _iter_json_objects(raw: str):
    """Yield every parseable top-level JSON object in ``raw`` (in order).

    Robust to the workflow return arriving as: a single compact line, a value
    fenced in a ```json block, or a pretty-printed multi-line object possibly
    followed by trailing prose. Uses a brace-matching scan (string/escape
    aware) so multi-line objects are recovered, then also tries each physical
    line for the common single-line case. Never raises.
    """
    text = raw or ""
    # 1) Brace-matched scan: find balanced {...} spans and try to parse each.
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    span = text[start : i + 1]
                    try:
                        obj = json.loads(span)
                    except json.JSONDecodeError:
                        obj = None
                    if isinstance(obj, dict):
                        yield obj
                    start = -1
    # 2) Per-line fallback (cheap; catches compact single-line returns the scan
    #    above already covers, but keeps behaviour stable on odd inputs).
    for line in (text.splitlines()):
        s = line.strip()
        if not (s.startswith("{") and s.endswith("}")):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def _parse_last_json_line(raw: str) -> dict:
    """Extract the workflow return (last JSON object carrying ``eval_dir``).

    Scans the whole transcript (not just the last line) so the handoff is
    recovered regardless of where/how the agent emitted it. Raises
    :class:`WorkflowParseError` only when no eval_dir-bearing object exists.
    """
    found: dict | None = None
    for obj in _iter_json_objects(raw):
        if obj.get("eval_dir"):
            found = obj  # keep scanning: the LAST one wins
    if found is not None:
        return found
    raise WorkflowParseError(
        "Could not parse a JSON workflow return (with eval_dir) from the agent "
        f"output. Last 2000 chars:\n{(raw or '')[-2000:]}"
    )


# Claude Code's reply when it cannot reach the model API. 2.1.177 says "Unable to
# connect to API (<code>)" for every connection failure; 2.1.309 and 2.1.316 say
# e.g. "Connection refused — a firewall or proxy may be blocking it (ECONNREFUSED)".
_LLM_UNREACHABLE_RE = re.compile(
    r"API Error: (?:Unable to connect to API|Connection (?:error|refused|dropped|lost before)"
    r"|Can't reach the API server|No internet route|Couldn't connect through your proxy)"
)


def _classify_error(exc: BaseException) -> str:
    """Map an internal failure onto a stable ``error_class`` for Hyperloom.

    Hyperloom's session-breakdown GEAK collector reads ``error_class`` to
    attribute *why* an e2e run missed. Keep these values stable; unknown
    failures fall back to ``runner_error``.
    """
    # anyio.fail_after raises builtins.TimeoutError on budget expiry.
    if isinstance(exc, TimeoutError):
        return "timeout"
    msg = str(exc)
    # The CLI turns a failed API call into an "API Error: ..." reply, so an outage
    # arrives as agent output inside a parse error or a failed CLI's message.
    if _LLM_UNREACHABLE_RE.search(msg):
        return "llm_unreachable"
    if isinstance(exc, WorkflowParseError):
        return "workflow_parse_error"
    if isinstance(exc, ImportError):
        return "sdk_import_failed"
    if "claude CLI failed" in msg:
        return "cli_failed"
    return "runner_error"


# ---------------------------------------------------------------------------
# Normalize workflow artifacts -> stable result.json
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    """num/den rounded to 4dp, or None when either side is missing/non-positive."""
    try:
        n, d = float(num or 0.0), float(den or 0.0)
    except (TypeError, ValueError):
        return None
    return round(n / d, 4) if (n > 0 and d > 0) else None


def read_orchestrator_baseline_lifecycle(h: dict) -> tuple[float, str]:
    """Read Hyperloom's baseline anchor AND its thermal state from ``state.json``.

    Hyperloom does NOT keep a cold and a hot baseline side by side. Its double-run
    baseline runs one full warmup round, DISCARDS it, and anchors on the round
    measured against the now-hot server — so ``state.baseline_tput`` (the
    leaderboard denominator, forwarded to us as ``handoff.raw_baseline_tput``) IS
    the hot number. There is no ``baseline_hot_tput`` key anywhere in Hyperloom;
    reading one only ever returned nothing.

    What varies is whether the double run happened at all, and Hyperloom records
    that in two fields written by the same writeback that promotes the anchor:

    * ``baseline_warm_runtime_sec`` — the measure round's wall-clock. Set only on
      the double-run path and explicitly zeroed when a later baseline lands
      without one, so ``> 0`` is positive evidence that a warmup round preceded
      the anchor.
    * ``baseline_measure_round_dropped`` — True when the budget could not fund
      the hot pass and the session had to keep the COLD figure as its anchor.

    ``state.json`` lives at the SESSION dir (an ancestor of ``exp_root``); probe a
    couple of levels up.

    Returns:
        ``(hot_tput, lifecycle)``. ``lifecycle`` is one of ``hot_measure_round``,
        ``cold_single_round`` or ``unknown``, and ``hot_tput`` is 0.0 for anything
        but the first — so the hot-to-hot alignment metrics degrade to None rather
        than quietly dividing by a cold denominator. A standalone run with no
        orchestrator gets ``(0.0, "unknown")``.
    """
    exp_root = str(h.get("exp_root") or "").strip()
    if not exp_root:
        return 0.0, "unknown"
    p = Path(exp_root)
    for cand in (p / "state.json", p.parent / "state.json",
                 p.parent.parent / "state.json"):
        st = _read_json(cand)
        if not st:
            continue
        base = st.get("baseline") if isinstance(st.get("baseline"), dict) else {}
        tput = _positive_finite_float(
            st.get("baseline_tput") or base.get("baseline_tput")
        )
        if tput <= 0.0:
            continue
        warm_sec = _positive_finite_float(
            st.get("baseline_warm_runtime_sec")
            or base.get("baseline_warm_runtime_sec")
        )
        dropped = bool(
            st.get("baseline_measure_round_dropped")
            or base.get("baseline_measure_round_dropped")
        )
        if warm_sec > 0.0 and not dropped:
            return tput, "hot_measure_round"
        return 0.0, "cold_single_round" if dropped else "unknown"
    return 0.0, "unknown"


def read_orchestrator_hot_baseline(h: dict) -> float:
    """Hyperloom's baseline anchor, but only when it is a HOT measure round.

    Thin wrapper over :func:`read_orchestrator_baseline_lifecycle`; see there for
    why the hot number is ``baseline_tput`` and not a separate key.
    """
    return read_orchestrator_baseline_lifecycle(h)[0]


def _wf_best_accepted_delta_pct(wf: dict) -> float:
    """Largest positive ``e2e_delta_pct`` claimed by an accepted head/kernel.

    The workflow return carries the heads/kernels it ACCEPTED (each with the
    measured same-session A/B ``e2e_delta_pct``). This is the ground-truth signal
    that a real, parity-checked win exists — independent of whatever final
    throughput/speedup the return also reports. Returns 0.0 when nothing claims a
    positive gain.
    """
    best = 0.0
    for item in (wf.get("accepted_heads") or []) + (wf.get("accepted_kernels") or []):
        if not isinstance(item, dict):
            continue
        try:
            d = float(item.get("e2e_delta_pct") or 0.0)
        except (TypeError, ValueError):
            d = 0.0
        if d > best:
            best = d
    return best


def _best_ledger_win(wf: dict) -> dict | None:
    """Largest positive-``e2e_delta_pct`` direction the run actually MEASURED.

    Read from the workflow return's in-run experience ledger
    (``state.history.ledger`` — the Architect's per-direction record). This is the
    honest source for the winning op's identity when the accepted lists were
    dropped. Returns ``None`` when the ledger is absent or holds no positive
    direction (never fabricates a winner).
    """
    ledger = (((wf.get("state") or {}).get("history") or {}).get("ledger") or [])
    best: dict | None = None
    best_delta = 0.0
    for entry in ledger:
        if not isinstance(entry, dict):
            continue
        if not (entry.get("direction") or entry.get("short_name")):
            continue
        try:
            delta = float(entry.get("e2e_delta_pct") or 0.0)
        except (TypeError, ValueError):
            delta = 0.0
        if delta > best_delta:
            best, best_delta = entry, delta
    return best


def _state_op_names(wf: dict, queue: str) -> set[str]:
    """``short_name`` set of the return's ``state.<queue>`` (headQueue|kernelQueue)."""
    names: set[str] = set()
    for op in ((wf.get("state") or {}).get(queue) or []):
        if isinstance(op, dict) and op.get("short_name"):
            names.add(str(op["short_name"]))
    return names


def _baseline_workload_kind(h: dict) -> tuple[str, str]:
    """Classify the WORKLOAD the orchestrator's baseline number was measured on.

    Preference order matters. ``workload_spec.kind`` is the orchestrator stating
    its own workload explicitly and is therefore authoritative whenever present.
    Older handoffs (every one written before that field existed, including the
    Kimi-K3 campaign's) carry no such statement, so fall back to the one signal
    they do carry: AgentX mode is what rewrites the recipe's ``benchmark_script``
    to the aiperf CLIENT, which is the same sentinel the orchestrator's own
    launcher resolver keys on.

    Returns (kind, source). ``unknown`` means the handoff said nothing either
    way and callers must NOT infer a mismatch from it -- see
    :func:`_workload_comparability`.
    """
    spec = h.get("workload_spec")
    if isinstance(spec, dict):
        kind = str(spec.get("kind") or "").strip()
        if kind:
            return kind, "handoff.workload_spec.kind"
    recipe_script = str(
        _recipe_fields(str(h.get("launch_recipe") or "")).get("benchmark_script", "")
    ).strip()
    if recipe_script:
        if os.path.basename(recipe_script) == AGENTX_CLIENT_SCRIPT:
            return WORKLOAD_KIND_AGENTX, "launch_recipe.benchmark_script"
        return WORKLOAD_KIND_SYNTHETIC, "launch_recipe.benchmark_script"
    return WORKLOAD_KIND_UNKNOWN, "unavailable"


def _geak_workload_kind() -> str:
    """Classify the workload GEAK itself measured, from the bench client used."""
    client = os.environ.get("BENCH_CLIENT", "native").strip().lower()
    if client == AGENTX_BENCH_CLIENT:
        return WORKLOAD_KIND_AGENTX
    return WORKLOAD_KIND_SYNTHETIC


def _workload_comparability(h: dict) -> dict:
    """Decide whether GEAK's numbers may be divided into the orchestrator's.

    The rule is deliberately asymmetric: suppress ONLY on a positive mismatch
    between two KNOWN kinds. An unknown baseline kind keeps today's behaviour
    exactly, which is what lets this guard ship without touching the established
    fixed-ISL/OSL path -- those handoffs classify as ``synthetic_isl_osl`` (or
    ``unknown`` on older writers) and GEAK's synthetic client agrees, so every
    cross-harness field they publish today keeps its value.
    """
    baseline_kind, baseline_source = _baseline_workload_kind(h)
    geak_kind = _geak_workload_kind()
    both_known = WORKLOAD_KIND_UNKNOWN not in (baseline_kind, geak_kind)
    comparable = (not both_known) or baseline_kind == geak_kind
    if comparable:
        reason = None
    else:
        reason = (
            f"orchestrator baseline measured '{baseline_kind}' but GEAK measured "
            f"'{geak_kind}'; a ratio between them would report a workload "
            f"difference as a kernel speedup"
        )
    return {
        "comparable": comparable,
        "orchestrator_workload_kind": baseline_kind,
        "orchestrator_workload_kind_source": baseline_source,
        "geak_workload_kind": geak_kind,
        # metric_basis is NOT the discriminator: an agentic replay and a
        # synthetic sweep both report aggregate_output_tok_s, so matching bases
        # say nothing about whether the underlying loads were the same.
        "metric_basis_discriminates": False,
        "suppressed_reason": reason,
    }


def _divergence_pct(measured: Any, reference: Any) -> float | None:
    """Return percentage divergence from a positive reference."""
    try:
        measured_value = float(measured)
        reference_value = float(reference)
    except (TypeError, ValueError):
        return None
    if (
        not math.isfinite(measured_value)
        or not math.isfinite(reference_value)
        or measured_value <= 0.0
        or reference_value <= 0.0
    ):
        return None
    return round(
        100.0 * (measured_value - reference_value) / reference_value,
        2,
    )


def _positive_finite_float(value: Any) -> float:
    """Normalize external numeric input for strict JSON serialization."""
    try:
        normalized = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(normalized) or normalized <= 0.0:
        return 0.0
    return normalized


def _build_baseline_alignment(
    same_config_divergence_pct: float | None,
    recipe_aligned: bool = True,
    same_config_reference_status: str = "",
) -> dict[str, Any]:
    """Classify cross-harness alignment using only the same-config metric.

    ``recipe_aligned`` says whether this run launched its servers through the
    orchestrator's own launch script. When it did not, the two harnesses served
    DIFFERENT stacks (the orchestrator's script owns the platform kernel preset,
    ``--trust-remote-code`` and the gpu-mem-util default), so a divergence is
    evidence about the launch recipe, not about the box or the bench client.
    Saying that in the status keeps the number from being read as "GEAK
    measured slow".

    ``same_config_reference_status`` is the orchestrator's own verdict on the
    same-config reference it forwarded (handoff ``same_config_reference_status``).
    A bare ``"unavailable"`` reads as "GEAK failed to compute it"; when the
    orchestrator shipped ``orchestrator_best_tput_same_config: 0.0`` with an
    ``unverified`` status, the number was never measured upstream and no amount
    of GEAK-side work can produce it. Naming that in the status is the
    difference between a fixable gap and a silent dead end.
    """
    reference_status = str(same_config_reference_status or "").strip().lower()
    if same_config_divergence_pct is None:
        status = (
            "unavailable_reference_unverified"
            if reference_status and reference_status != "verified"
            else "unavailable"
        )
    elif abs(same_config_divergence_pct) > SAME_CONFIG_DIVERGENCE_WARN_PCT:
        status = "warning" if recipe_aligned else "warning_recipe_unaligned"
    else:
        status = "aligned"
    return {
        "status": status,
        "primary_metric": "current_best_same_config_divergence_pct",
        "divergence_pct": same_config_divergence_pct,
        "warning_threshold_pct": SAME_CONFIG_DIVERGENCE_WARN_PCT,
        "raw_session_divergence_is_measurement_signal": False,
        "recipe_aligned_with_orchestrator": recipe_aligned,
        # Verbatim from the handoff ("" on orchestrator-less runs), so a reader
        # can tell WHOSE side the missing reference is on.
        "same_config_reference_status": reference_status or None,
    }


_HANDOFF_IDENTITY_KEYS = (
    # Newer handoffs can name the upstream observation explicitly. Keep the
    # historical names too: they are opaque hashes in older handoffs, but can
    # still be matched if Magpie's launch evidence records the same hash.
    "same_config_observed_identity",
    "observed_server_identity",
    "same_config_reference_observed_identity",
    "same_config_reference_identity",
    "same_config_expected_identity",
)
_SERVER_ARGS_IDENTITY_KEYS = (
    "model_path",
    "tokenizer_path",
    "served_model_name",
    "tp_size",
    "dp_size",
    "mem_fraction_static",
    "context_length",
    "chunked_prefill_size",
    "quantization",
    "dtype",
    "kv_cache_dtype",
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "disable_radix_cache",
    "trust_remote_code",
)
_SERVER_ARGS_RECORD_RE = re.compile(r"\bServerArgs\s*\(|\bserver_args\s*=\s*\{")
_SERVER_ARGS_RECORD_MAX_CHARS = 65536


def _balanced_server_args(text: str) -> str:
    """Return one complete SGLang startup argument expression from log text."""
    match = _SERVER_ARGS_RECORD_RE.search(text)
    if match is None:
        return ""
    opener = match.end() - 1
    start = opener if text[opener] == "{" else match.start()
    closers: list[str] = []
    quote, escaped = "", False
    for index, char in enumerate(text[opener:], opener):
        if index - start >= _SERVER_ARGS_RECORD_MAX_CHARS:
            return ""
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in ("'", '"'):
            quote = char
        elif char in "({[":
            closers.append({"(": ")", "{": "}", "[": "]"}[char])
        elif char in ")}]":
            if not closers or closers.pop() != char:
                return ""
            if not closers:
                return text[start : index + 1]
    return ""


def _parse_sglang_server_args(text: str) -> dict[str, Any]:
    """Extract stable, observable launch fields from SGLang's startup record."""
    expression = _balanced_server_args(text)
    if not expression:
        return {}
    try:
        node = ast.parse(expression, mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return {}
    if isinstance(node, ast.Call):
        fields = [(keyword.arg, keyword.value) for keyword in node.keywords]
    elif isinstance(node, ast.Dict):
        if any(
            not isinstance(key, ast.Constant) or not isinstance(key.value, str)
            for key in node.keys
        ):
            return {}
        fields = [(key.value, value) for key, value in zip(node.keys, node.values)]
    else:
        return {}
    observed: dict[str, Any] = {}
    for name, value_node in fields:
        if name not in _SERVER_ARGS_IDENTITY_KEYS:
            continue
        try:
            value = ast.literal_eval(value_node)
        except (ValueError, TypeError, RecursionError):
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            observed[name] = value
    return observed


# Launch facts ATOM's `Engine kwargs: {...}` startup line records that decide which
# server was served. Run-scoped values (ports, profiler dir, log cadence) are left
# out: they legitimately differ between two launches of the same configuration.
_ATOM_ENGINE_IDENTITY_KEYS = (
    "trust_remote_code",
    "tensor_parallel_size",
    "data_parallel_size",
    "enforce_eager",
    "enable_prefix_caching",
    "kv_cache_dtype",
    "index_cache_dtype",
    "max_model_len",
    "max_num_batched_tokens",
    "max_num_seqs",
    "gpu_memory_utilization",
    "enable_expert_parallel",
    "enable_dp_attention",
    "moe_backend",
    "online_quant_config",
    "kv_cache_block_size",
    "enable_tbo",
    "moe_all2all_backend",
)
_ATOM_ENGINE_KWARGS_MARKER = "Engine kwargs: {"


def _split_top_level_items(body: str) -> list[str]:
    """Split ``a: 1, b: X(c=1, d=[2, 3])`` at depth-0 commas, quotes respected."""
    items: list[str] = []
    depth, quote, escaped, start = 0, "", False, 0
    for index, char in enumerate(body):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in ("'", '"'):
            quote = char
        elif char in "([{<":
            depth += 1
        elif char in ")]}>":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(body[start:index])
            start = index + 1
    items.append(body[start:])
    return [item.strip() for item in items if item.strip()]


def _parse_atom_engine_kwargs(text: str) -> dict[str, Any]:
    """Extract stable launch fields from ATOM's ``Engine kwargs: {...}`` line.

    The record is a Python repr holding config objects (``SpeculativeConfig(...)``,
    ``<CUDAGraphMode.FULL: 2>``) that no literal parser accepts as a whole, so each
    top-level item is evaluated on its own and the speculative / compilation objects
    contribute the few fields that identify a launch. A field present in the record
    but not in a form this parser knows is listed under ``unparsed`` rather than
    guessed, so a version-drifted log reads as unverified instead of as a value.
    """
    start = text.find(_ATOM_ENGINE_KWARGS_MARKER)
    if start < 0:
        return {}
    body = text[start + len(_ATOM_ENGINE_KWARGS_MARKER):].rstrip()
    if body.endswith("}"):
        body = body[:-1]
    observed: dict[str, Any] = {}
    unparsed: list[str] = []
    for item in _split_top_level_items(body):
        raw_key, sep, raw_value = item.partition(":")
        if not sep:
            continue
        try:
            key = ast.literal_eval(raw_key.strip())
        except (ValueError, SyntaxError):
            continue
        raw_value = raw_value.strip()
        if key == "speculative_config":
            if raw_value == "None":
                observed["speculative_method"] = None
                observed["num_spec_tokens"] = 0
                continue
            method = re.search(r"\bmethod=['\"]([^'\"]*)['\"]", raw_value)
            tokens = re.search(r"\bnum_spec(?:ulative)?_tokens=(\d+)", raw_value)
            if not method or not tokens:
                unparsed.append("speculative_config")
                continue
            observed["speculative_method"] = method.group(1)
            observed["num_spec_tokens"] = int(tokens.group(1))
            continue
        if key == "compilation_config":
            level = re.search(r"\blevel=(\d+)", raw_value)
            sizes = re.search(r"\bcudagraph_capture_sizes=(\[[^\]]*\]|None)", raw_value)
            mode = re.search(r"\bcudagraph_mode=<\w+\.(\w+)", raw_value)
            if level:
                observed["compilation_level"] = int(level.group(1))
            if sizes:
                try:
                    observed["cudagraph_capture_sizes"] = ast.literal_eval(sizes.group(1))
                except (ValueError, SyntaxError):
                    unparsed.append("cudagraph_capture_sizes")
            if mode:
                observed["cudagraph_mode"] = mode.group(1)
            continue
        if key not in _ATOM_ENGINE_IDENTITY_KEYS:
            continue
        try:
            observed[key] = ast.literal_eval(raw_value)
        except (ValueError, SyntaxError):
            unparsed.append(key)
    if unparsed:
        observed["unparsed"] = sorted(set(unparsed))
    return observed


def _open_server_log(log_path: Path):
    """Open a server log as text; Hyperloom keeps rotated attempts gzipped."""
    if log_path.suffix == ".gz":
        return gzip.open(log_path, "rt", encoding="utf-8", errors="ignore")
    return log_path.open(encoding="utf-8", errors="ignore")


_VLLM_NON_DEFAULT_ARGS_MARKER = "non-default args: {"
# Logged on every launch yet never part of the configuration: transport, the positional echo of ``model``, and
# GEAK's own torch profiler wrapper (only its profile servers carry it).
_VLLM_NON_IDENTITY_KEYS = frozenset({"host", "port", "model_tag", "profiler_config"})


def _parse_vllm_non_default_args(text: str) -> dict[str, Any]:
    """Extract launch fields from vLLM's ``non-default args: {...}`` line.

    vLLM logs once, at startup, every CLI argument that differs from its default as a dict repr, so the key set is
    open: every field except the run-scoped ``_VLLM_NON_IDENTITY_KEYS`` is part of the identity and is compared,
    including one this parser has never seen. Each top-level item is evaluated on its own. A field whose value is
    not a literal is listed under ``unparsed``, so a version-drifted log reads as unverified instead of as a value;
    so is an item that is not a ``key: value`` pair.
    """
    start = text.find(_VLLM_NON_DEFAULT_ARGS_MARKER)
    if start < 0:
        return {}
    body = text[start + len(_VLLM_NON_DEFAULT_ARGS_MARKER):].rstrip()
    if body.endswith("}"):
        body = body[:-1]
    observed: dict[str, Any] = {}
    unparsed: list[str] = []
    for item in _split_top_level_items(body):
        raw_key, sep, raw_value = item.partition(":")
        try:
            key = ast.literal_eval(raw_key.strip()) if sep else None
        except (ValueError, SyntaxError):
            key = None
        if not isinstance(key, str):
            unparsed.append("<malformed item>")
            continue
        if key in _VLLM_NON_IDENTITY_KEYS:
            continue
        try:
            observed[key] = ast.literal_eval(raw_value.strip())
        except (ValueError, SyntaxError):
            unparsed.append(key)
    if unparsed:
        observed["unparsed"] = sorted(set(unparsed))
    return observed


def _read_server_identity_evidence(log_path: Path) -> tuple[dict[str, Any], str]:
    """Read direct launch identity evidence without loading an unbounded log."""
    try:
        with _open_server_log(log_path) as handle:
            lines = iter(handle)
            for line in lines:
                if not _SERVER_ARGS_RECORD_RE.search(line):
                    continue
                # Permit wrapped startup output while capping the accumulated
                # record passed to the parser.
                record = line[:_SERVER_ARGS_RECORD_MAX_CHARS]
                while (
                    not _balanced_server_args(record)
                    and len(record) < _SERVER_ARGS_RECORD_MAX_CHARS
                ):
                    try:
                        record += next(lines)[:_SERVER_ARGS_RECORD_MAX_CHARS - len(record)]
                    except StopIteration:
                        break
                server_args = _parse_sglang_server_args(record)
                if server_args:
                    return {"backend": "sglang", "server_args": server_args}, ""
    except OSError:
        return {}, ""

    # ATOM logs its resolved engine configuration once, as one line.
    try:
        with _open_server_log(log_path) as handle:
            for line in handle:
                if _ATOM_ENGINE_KWARGS_MARKER not in line:
                    continue
                server_args = _parse_atom_engine_kwargs(line)
                if server_args:
                    return {"backend": "atom", "server_args": server_args}, ""
    except OSError:
        return {}, ""

    # vLLM logs the arguments that differ from its defaults once, as one line.
    try:
        with _open_server_log(log_path) as handle:
            for line in handle:
                if _VLLM_NON_DEFAULT_ARGS_MARKER not in line:
                    continue
                server_args = _parse_vllm_non_default_args(line)
                if server_args:
                    return {
                        "backend": "vllm",
                        "server_args": server_args,
                        "server_args_complete": True,
                    }, ""
    except OSError:
        return {}, ""

    # A Magpie recipe can log its immutable identity directly. This is useful
    # for backends other than SGLang and for opaque upstream digest identities.
    try:
        with _open_server_log(log_path) as handle:
            for line in handle:
                match = re.search(
                    r"\b(?:observed_)?(?:server_|launch_)?identity\s*[:=]\s*"
                    r"['\"]?([A-Za-z0-9][A-Za-z0-9:._-]*)",
                    line,
                )
                if match:
                    return {"launch_identity": match.group(1)}, ""
    except OSError:
        pass
    return {}, ""


def _handoff_observed_identity(handoff: dict) -> tuple[Any, str]:
    """Return the upstream identity exactly as supplied, never synthesized."""
    for key in _HANDOFF_IDENTITY_KEYS:
        value = handoff.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), key
        if isinstance(value, dict) and value:
            return value, key
    baseline_spec = handoff.get("baseline_env_spec")
    if isinstance(baseline_spec, dict):
        value = baseline_spec.get("launch_identity")
        if isinstance(value, str) and value.strip():
            return value.strip(), "baseline_env_spec.launch_identity"
    return None, ""


def _identity_value_equal(expected: Any, observed: Any) -> bool | None:
    """Compare an upstream identity to observed launch facts conservatively."""
    if isinstance(expected, str):
        if not isinstance(observed, dict) or not observed.get("launch_identity"):
            return None
        return expected == observed["launch_identity"]
    if not isinstance(expected, dict) or not isinstance(observed, dict):
        return None
    expected_token = expected.get("launch_identity") or expected.get("identity")
    if isinstance(expected_token, str):
        observed_token = observed.get("launch_identity")
        if not observed_token:
            return None
        return expected_token == observed_token
    expected_args = expected.get("server_args", expected)
    observed_args = observed.get("server_args", observed)
    if not isinstance(expected_args, dict) or not isinstance(observed_args, dict):
        return None
    # A field one side logged in a form its parser did not know cannot be compared.
    if expected_args.get("unparsed") or observed_args.get("unparsed"):
        return None
    # An upstream observation may intentionally include only a subset. Missing
    # observed fields are a verification failure, never silently ignored.
    comparable_keys = [
        key
        for key in expected_args
        if key
        not in {"backend", "launch_identity", "identity", "source", "evidence_paths", "unparsed"}
    ]
    if not comparable_keys:
        return None
    if expected.get("server_args_complete") is True and observed.get("server_args_complete") is True:
        observed_keys = {
            key
            for key in observed_args
            if key not in {"backend", "launch_identity", "identity", "source", "evidence_paths", "unparsed"}
        }
        if set(comparable_keys) != observed_keys:
            return False
    if any(key not in observed_args for key in comparable_keys):
        return None
    for key, expected_value in expected_args.items():
        if key not in comparable_keys:
            continue
        if observed_args[key] != expected_value:
            return False
    expected_backend = expected.get("backend")
    observed_backend = observed.get("backend")
    return not expected_backend or expected_backend == observed_backend


def _orchestrator_server_log_identity(handoff: dict) -> tuple[dict[str, Any], str, str]:
    """Launch facts parsed from the orchestrator's own baseline server log.

    An upstream identity is often an opaque digest no GEAK log can reproduce, which
    left every non-SGLang run "unverified" -- including runs that served a different
    configuration. The server log the orchestrator measured is named in the handoff,
    so read what that server actually came up with and compare like with like.

    Returns ``(facts, path, problem)``: the facts and the exact log they came from, or
    empty facts and the reason none could be trusted.
    """
    spec = handoff.get("baseline_env_spec")
    evidence = spec.get("measurement_evidence") if isinstance(spec, dict) else None
    path = str((evidence or {}).get("actual_server_log_path") or "").strip() if isinstance(evidence, dict) else ""
    if not path:
        return {}, "", ""
    parsed: list[tuple[Path, dict[str, Any]]] = []
    for candidate in _orchestrator_server_log_candidates(Path(path)):
        observed, _ = _read_server_identity_evidence(candidate)
        if observed.get("server_args"):
            parsed.append((candidate, observed))
    if not parsed:
        return {}, "", f"no parseable launch record in {path} or its rotated attempts"
    newest_path, newest = parsed[0]
    disagree = [str(p) for p, o in parsed[1:] if o["server_args"] != newest["server_args"]]
    if disagree:
        return {}, "", f"attempts disagree on the launch: {newest_path} vs {', '.join(disagree)}"
    return newest, str(newest_path), ""


def _orchestrator_server_log_candidates(path: Path) -> list[Path]:
    """The orchestrator's server logs, newest first.

    Hyperloom reuses a round slot across attempts: before each relaunch it gzips the
    live ``server.log`` into ``attempts/<NNN>/server.log.gz`` and unlinks it, but the
    handoff keeps naming the live path. The live file, when present, is the newest
    attempt; it may also be a relaunch that never reached engine start, so the caller
    keeps searching older attempts for a complete record.
    """
    rotated = [
        p for p in (path.parent / "attempts").glob(f"*/{path.name}.gz") if p.parent.name.isdigit()
    ]
    rotated.sort(key=lambda p: int(p.parent.name), reverse=True)
    return ([path] if path.is_file() else []) + rotated


# Servers GEAK itself launches after Setup. The Setup baseline may be imported from
# the orchestrator's run, so only these prove what GEAK actually served.
_GEAK_LAUNCHED_SERVER_LOGS = (
    ("profile", ("profile", "round_0", "server.log")),
    ("validation_base", ("validation", "base", "server.log")),
    ("validation_final", ("validation", "final", "server.log")),
)


def _identity_mismatches(expected: Any, observed: dict[str, Any]) -> list[dict[str, Any]]:
    """Name each launch fact that differs, so a mismatch is actionable from result.json."""
    expected_args = expected.get("server_args") if isinstance(expected, dict) else None
    observed_args = observed.get("server_args")
    if not isinstance(expected_args, dict) or not isinstance(observed_args, dict):
        return []
    if expected.get("server_args_complete") is True and observed.get("server_args_complete") is True:
        ignored = {"backend", "launch_identity", "identity", "source", "evidence_paths", "unparsed"}
        keys = (set(expected_args) | set(observed_args)) - ignored
        return [
            {"key": key, "expected": expected_args.get(key), "observed": observed_args.get(key)}
            for key in sorted(keys)
            if expected_args.get(key) != observed_args.get(key)
        ]
    return [
        {"key": key, "expected": value, "observed": observed_args.get(key)}
        for key, value in expected_args.items()
        if key in observed_args and observed_args[key] != value
    ]


def _server_identity_alignment(handoff: dict, eval_dir: Path) -> dict[str, Any]:
    """Compare the Setup server, and every server GEAK launched itself, with upstream.

    Two references are kept apart. ``expected`` is the upstream identity as handed
    over (an opaque digest or launch facts) and judges the Setup server. The
    orchestrator's own baseline server log, when named and parseable, gives canonical
    launch facts: they judge Setup when the upstream identity cannot, and they always
    judge the servers GEAK launched after Setup, because a matching Setup digest says
    nothing about those. The aggregate status is the worst of all checks:
    mismatched > unverified > matched.
    """
    expected, expected_source = _handoff_observed_identity(handoff)
    candidates = [
        eval_dir / "baseline" / "server.log",
        eval_dir / "baseline" / "magpie_launch.log",
    ]
    evidence_paths = [str(path) for path in candidates if path.is_file()]
    observed: dict[str, Any] = {}
    for path in candidates:
        observed, _ = _read_server_identity_evidence(path)
        if observed:
            break

    reference, reference_path, reference_problem = _orchestrator_server_log_identity(handoff)
    if reference_path:
        evidence_paths.append(reference_path)

    equal = _identity_value_equal(expected, observed) if expected is not None and observed else None
    if equal is None and observed.get("server_args") and reference:
        expected, expected_source = reference, "orchestrator_server_log"
        equal = _identity_value_equal(expected, observed)

    if expected is None:
        status = "unavailable"
    elif not observed:
        status = "unverified"
    else:
        status = "unverified" if equal is None else "matched" if equal else "mismatched"

    # Check what GEAK served after Setup: a matched Setup says nothing about a later
    # launch that dropped the recipe's flags.
    leg_reference = reference or (expected if isinstance(expected, dict) else None)
    launched: list[dict[str, Any]] = []
    if leg_reference:
        for leg, parts in _GEAK_LAUNCHED_SERVER_LOGS:
            path = eval_dir.joinpath(*parts)
            if not path.is_file():
                continue
            leg_observed, _ = _read_server_identity_evidence(path)
            leg_equal = _identity_value_equal(leg_reference, leg_observed) if leg_observed else None
            launched.append({
                "leg": leg,
                "path": str(path),
                "status": "unverified" if leg_equal is None else "matched" if leg_equal else "mismatched",
                "mismatches": _identity_mismatches(leg_reference, leg_observed) if leg_equal is False else [],
            })
            evidence_paths.append(str(path))
    leg_statuses = {leg["status"] for leg in launched}
    if "mismatched" in leg_statuses:
        status = "mismatched"
    elif status == "matched" and "unverified" in leg_statuses:
        status = "unverified"

    out = {
        "expected": expected,
        "expected_source": expected_source or None,
        "observed": observed or None,
        "status": status,
        "evidence_paths": evidence_paths,
    }
    if equal is False:
        out["mismatches"] = _identity_mismatches(expected, observed)
    if any(path.is_file() for path in candidates) and not observed:
        out["observed_problem"] = (
            "no launch record this parser recognises (SGLang ServerArgs, ATOM Engine kwargs, vLLM non-default "
            "args, identity=) in the Setup server log"
        )
    if launched:
        out["geak_launched"] = launched
        out["geak_launched_reference"] = "orchestrator_server_log" if reference else expected_source
    if reference_problem:
        out["orchestrator_reference_problem"] = reference_problem
    return out


def _build_handoff_alignment(
    setup_same_config_divergence_pct: float | None,
    *,
    recipe_aligned: bool,
    server_identity: dict[str, Any],
    same_config_reference_status: str = "",
) -> dict[str, Any]:
    """Classify the Setup-to-upstream comparison independently of Validate."""
    metric = _build_baseline_alignment(
        setup_same_config_divergence_pct,
        recipe_aligned,
        same_config_reference_status,
    )
    identity_status = server_identity.get("status")
    if metric["status"].startswith("unavailable"):
        status = metric["status"]
    elif identity_status == "mismatched":
        status = "identity_mismatch"
    elif identity_status != "matched":
        # Older handoffs lack an upstream observed identity. A close throughput
        # number alone is not proof that the same server was launched.
        status = "unverified"
    else:
        status = metric["status"]
    return {
        **metric,
        "status": status,
        "metric_status": metric["status"],
        "primary_metric": "setup_seed_same_config_divergence_pct",
        "server_identity": server_identity,
    }


# Kernel-selection lines a serving stack prints at startup. Substring matching
# is backend-agnostic on purpose: the goal is not to enumerate backends but to
# record WHICH kernels the engine actually chose, so a launch that silently fell
# back to a slower stack is visible in result.json instead of only in a
# thousand-line server log.
_STACK_SIGNAL_PATTERNS = (
    "Final IR op priority",
    "for Fp8LinearMethod",
    "Fp8 MoE backend",
    "ttention backend",  # "Attention backend" / "attention backend"
    "server_args=ServerArgs(",
)
_STACK_SIGNAL_MAX_PICKS = 8


def _serving_stack_signals(log_path: Path) -> dict[str, Any]:
    """Summarize the kernel stack a server actually came up with.

    Returns ``{}`` when the log is unreadable (leg never ran / was cleaned), so
    the caller can carry the field harmlessly on a standalone run.
    """
    picks: list[str] = []
    aiter_mentions = 0
    try:
        # Stream line-by-line: server.log can reach GBs, and the old
        # read_text()+splitlines()+text.lower() held three full O(n) copies at
        # once. Iterating the handle keeps at most one line resident (O(1)).
        with log_path.open(encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                # Whole-log count (semantics unchanged vs the old text.lower().count).
                aiter_mentions += line.lower().count("aiter")
                # Check the cap BEFORE appending so _STACK_SIGNAL_MAX_PICKS is a
                # real bound (the old code appended then checked, so switching the
                # break to a continue would have let picks grow without limit).
                if len(picks) < _STACK_SIGNAL_MAX_PICKS and any(
                    pattern in line for pattern in _STACK_SIGNAL_PATTERNS
                ):
                    # Drop the pid / timestamp / module prefix so the pick is legible.
                    picks.append(line.rsplit("] ", 1)[-1].strip()[:220])
    except OSError:
        return {}
    return {
        # A raw count, not a verdict: the accelerated-kernel stack is chatty at
        # startup, so a near-zero count is the signature of a launch that never
        # enabled it. Observed on one 122B session: 5499 mentions on the
        # orchestrator's server vs 4 on GEAK's, for the identical config.
        "aiter_mentions": aiter_mentions,
        "kernel_picks": picks,
    }


def _cold_penalty_pct(cold: Any, hot: Any) -> float | None:
    """How far a leg's cold round fell below that same leg's hot median, in %.

    Negative is the expected direction (the cold round pays JIT / graph-capture
    / page-cache costs). Comparing the two legs' penalties is what reveals
    whether their cold rounds were measured in comparable thermal states.
    """
    cold_value, hot_value = _positive_finite_float(cold), _positive_finite_float(hot)
    if cold_value <= 0.0 or hot_value <= 0.0:
        return None
    return round((cold_value - hot_value) / hot_value * 100.0, 3)


def _overlay_has_loadable_code(path: Path) -> bool:
    """True when ``path`` is an overlay that actually installs something.

    Finalize creates ``final/overlay`` unconditionally and drops a marker file
    into it when nothing was accepted, so directory existence proves nothing.
    The test is the mechanism's own contract: the overlay is activated by its
    ROOT on ``PYTHONPATH``, and the only thing the interpreter runs from there
    is ``<overlay>/sitecustomize.py`` (``e2e_workflow/scripts/overlay_setup.py``
    — only the FIRST sitecustomize on the path is imported, so two overlay dirs
    do not compound). So:

      * no ``sitecustomize.py`` at the ROOT -> inert, whatever else is inside.
        Neither a loose ``.py`` module nor a loadable ``cand_*`` SUBTREE counts:
        the consumer is handed this path, not the child.
      * a manifest that parses and names nothing -> the config-only overlay,
        which imports cleanly and installs zero kernels, so advertising it books
        a pure config win as a kernel win.
      * a manifest that does not parse -> we cannot claim it installs anything.

    Deliberately the same predicate the consumer applies (Hyperloom's
    ``_geak_overlay_is_loadable``): declaring an overlay it will refuse to load
    costs a revalidation, and an empty string tells it the truth.
    """
    if not path.is_dir() or not (path / "sitecustomize.py").is_file():
        return False
    manifest = path / "_overlay_manifest.json"
    if not manifest.is_file():
        # No manifest is the pre-manifest overlay shape: absence of evidence is
        # not evidence of an empty overlay, and the sitecustomize still runs.
        return True
    try:
        spec = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(spec, dict):
        return False
    return bool(spec.get("modules") or spec.get("rebinds") or spec.get("captures") or spec.get("installers"))


def _patch_has_hunks(path: Path) -> bool:
    """True when ``path`` is a unified diff that would actually change something.

    ``final_patch.diff`` is written even when there is nothing to patch — the
    header/provenance preamble alone runs to over a kilobyte — so a size check
    passes on a patch that applies zero edits. A unified diff changes a file
    only through an ``@@`` hunk, so that marker is the real test.
    """
    if not path.is_file():
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return any(line.startswith("@@") for line in text.splitlines())


_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Shell control characters. A value carrying one of these is not a value: it is
# a fragment of the launch script that leaked into the assignment string.
_ENV_VALUE_SHELL_CHARS = ";&|<>()`"


def _parse_env_assignments(env: str) -> tuple[dict, list]:
    """Split an ``A=1 B=2`` string into ``({k: v}, [unparsable fragments])``.

    ``accepted_config.env`` is a shell string assembled from launch-script
    lines, so syntax travels with it and a consumer's naive ``s.split()`` +
    ``split("=")`` turns ``)``, ``true;`` and ``sglang;`` into environment
    variables — which is exactly how ``EXTRA_ENV=").", RUN_EVAL="true;",
    BACKEND="sglang;"`` reached a downstream rebench.

    So GEAK does the split once and publishes the result: a key must be a real
    identifier, a value must be free of shell control characters, and a trailing
    ``;`` (a statement separator the line-joining left behind) is stripped first.
    Anything that still fails goes to the reject list rather than being dropped,
    so a consumer can see the string was lossy instead of trusting a map that
    quietly lost a variable.
    """
    ok: dict[str, str] = {}
    rejected: list[str] = []
    text = str(env or "").strip()
    if not text:
        return ok, rejected
    try:
        tokens = shlex.split(text)
    except ValueError:
        tokens = text.split()

    def _pair(piece: str) -> tuple[str, str] | None:
        key, sep, value = piece.partition("=")
        if (
            sep
            and _ENV_KEY_RE.match(key)
            and not any(c in value for c in _ENV_VALUE_SHELL_CHARS)
        ):
            return key, value
        return None

    for token in tokens:
        if not token.strip():
            continue
        # One token can hold several assignments joined by ``;`` — a
        # launch-script line that never got re-split. Take the whole token only
        # if EVERY piece of it is a well-formed assignment, so a half-parsed
        # fragment is quarantined whole instead of contributing half a truth.
        pieces = [p for p in token.split(";") if p.strip()]
        pairs = [_pair(p) for p in pieces]
        if pairs and all(p is not None for p in pairs):
            ok.update(dict(pairs))  # type: ignore[arg-type]
        else:
            rejected.append(token)
    return ok, rejected


def _accepted_config_with_env_map(config: dict) -> dict:
    """``accepted_config`` plus a structured, validated ``env_map``.

    ``env`` is kept verbatim (it is what the run actually exported, and older
    consumers read it), but ``env_map`` is the form a consumer should use:
    already split, already validated. ``env_unparsed`` is present only when
    something was dropped, which is the signal that the shell string is
    malformed at the source.
    """
    out = dict(config)
    env_map, rejected = _parse_env_assignments(out.get("env"))
    out["env_map"] = env_map
    if rejected:
        out["env_unparsed"] = rejected
    return out


def _material_overlay_path(eval_dir: Path, wf: dict) -> str:
    """Path to a real overlay, or ``""`` when this run produced none.

    Advertising a path that holds nothing (or does not exist at all) makes a
    caller believe there is something to reuse; an empty string tells it the
    truth. The path recorded on the return wins when it still resolves,
    otherwise we look for the product under the eval_dir we were handed.
    """
    recorded = str(wf.get("final_overlay") or "").strip()
    candidates: list[Path] = [Path(recorded)] if recorded else []
    candidates += [eval_dir / "final" / "overlay", eval_dir / "final"]
    for candidate in candidates:
        if _overlay_has_loadable_code(candidate):
            return str(candidate)
    return ""


def _tuning_data_in_final_bundle(eval_dir: Path, wf: dict) -> bool:
    """True when the final bundle may hold the data half of an accepted tuning win.

    Tuned config tables are the one part of a product an overlay cannot carry:
    Finalize concatenates their diff into ``final_patch.diff`` and copies the
    deploy bundle to ``final/tuning``. Either sign counts, because a patch
    withheld while it holds them costs the caller the tuning.
    """
    tuning = wf.get("tuning_skillset")
    if isinstance(tuning, dict) and tuning.get("gate") == "accepted":
        return True
    return (eval_dir / "final" / "tuning").is_dir()


def _material_patch_path(eval_dir: Path, wf: dict) -> str:
    """Path to the patch a caller has to apply to reproduce the run, or ``""``.

    A diff with no hunk changes nothing. A diff beside a loadable overlay is a
    record, not a deliverable: every code change travels in the overlay, the
    run was measured with the overlay alone, and Finalize concatenates the
    kernel lanes' patches with the working-copy paths they were made against.
    A caller handed both has to place a diff that matches no installed tree
    before it may measure the overlay that already holds the change. So the
    path is published only for what an overlay cannot carry: a product with no
    loadable overlay, and the data half of an accepted tuning win. The file
    stays in ``final/`` either way.
    """
    recorded = str(wf.get("final_patch") or "").strip()
    candidates: list[Path] = [Path(recorded)] if recorded else []
    candidates.append(eval_dir / "final" / "final_patch.diff")
    patch = next((c for c in candidates if _patch_has_hunks(c)), None)
    if patch is None:
        return ""
    if _material_overlay_path(eval_dir, wf) and not _tuning_data_in_final_bundle(eval_dir, wf):
        return ""
    return str(patch)


def _same_session_baseline(
    base_leg_summary: dict, validation: dict
) -> tuple[float, str]:
    """The baseline leg measured in the SAME Validate session as the final leg.

    ``baseline/bench_summary.json`` is minted during Setup, often hours before
    the final leg runs, and the box moves under us in between (we have observed
    -4%..+15% drift within a single session). Dividing a Validate-time final by
    a Setup-time baseline therefore reports drift as optimization. The Validate
    phase re-measures the unpatched engine right next to the patched one, so
    that pair — and only that pair — is a valid A/B.

    Preference order, most to least direct:
      1. ``validation/base/bench_summary.json`` — the re-measured base leg.
      2. Director's ``base_block.throughput_tok_s_median`` — same leg, as the
         Director recorded it (used when the summary file was not kept).
      3. Director's ``drift_corrected_baseline_tok_s`` — the Director's own
         drift correction, whose key name is stable across schema versions
         (unlike ``baseline_throughput_tok_s``, which means the Setup baseline
         in some versions and the corrected one in others).

    Returns ``(0.0, "")`` when no same-session leg exists, which leaves the
    caller on its previous baseline.
    """
    value = _positive_finite_float(base_leg_summary.get("throughput_tok_s_median"))
    if value > 0.0:
        return value, "validation_base_bench_summary"
    base_block = validation.get("base_block") or {}
    value = _positive_finite_float(base_block.get("throughput_tok_s_median"))
    if value > 0.0:
        return value, "director_base_block"
    value = _positive_finite_float(validation.get("drift_corrected_baseline_tok_s"))
    if value > 0.0:
        return value, "director_drift_corrected"
    return 0.0, ""


def handoff_acceptance(h: dict) -> dict | None:
    """The caller's KEEP rule for the axis it handed GEAK; None leaves GEAK's own verdict.

    Hyperloom publishes one in an AgentX ``workload_spec`` graded on interactivity: the
    ``objective`` must gain at least ``min_gain_pct`` over the reference, while each guard in
    ``guard_max_drop_pct`` -- named by basis, like the objective -- may fall no further below
    the reference than its band. A block that does not parse is ignored with a warning rather
    than half-applied: GEAK's own verdict stands, and the caller re-measures what it keeps.
    """
    spec = h.get("workload_spec")
    block = spec.get("acceptance") if isinstance(spec, dict) else None
    if block is None:
        return None
    try:
        objective = str(block["objective"]).strip()
        min_gain_pct = float(block["min_gain_pct"])
        guards = {
            str(basis).strip(): float(band)
            for basis, band in (block.get("guard_max_drop_pct") or {}).items()
        }
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        problem = repr(exc)
    else:
        if objective and all(math.isfinite(v) for v in (min_gain_pct, *guards.values())):
            return {
                "objective": objective,
                "min_gain_pct": min_gain_pct,
                "guard_max_drop_pct": guards,
            }
        problem = "no objective, or a band that is not a finite number"
    sys.stderr.write(f"!!! workload_spec.acceptance ignored ({problem}): {block!r}\n")
    return None


#: The axis an AgentX run is graded on when nothing else is declared (e2e_workflow.js
#: AGENTX_DEFAULTS.metric_basis): the median Hyperloom keeps AgentX candidates on.
DEFAULT_AGENTX_OBJECTIVE = "e2e_norm_intvty_p50"
#: The bars Hyperloom's AgentX KEEP rule holds an orchestrated run to (its 3% median gain and
#: default 5% noise band), so a run that states no rule is judged alike. The guard band is also
#: e2e_workflow.js AGENTX_GUARD_DROP_PCT.
DEFAULT_AGENTX_MIN_GAIN_PCT = 3.0
DEFAULT_AGENTX_GUARD_DROP_PCT = 5.0

_BENCH_SUMMARIZE: Any = None


def _bench_summarize() -> Any:
    """``e2e_workflow/scripts/bench_summarize.py``, loaded once: the bench runs it as a script,
    GEAK's own KEEP rule reads its axis and guard tables."""
    global _BENCH_SUMMARIZE
    if _BENCH_SUMMARIZE is None:
        spec = importlib.util.spec_from_file_location("geak_bench_summarize", BENCH_SUMMARIZE_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BENCH_SUMMARIZE = module
    return _BENCH_SUMMARIZE


def default_acceptance(h: dict) -> dict | None:
    """GEAK's own KEEP rule for an AgentX handoff that states none; None leaves GEAK's verdict.

    A trace replay graded on any axis but total token throughput, with no rule from the caller,
    is kept only when that axis gains at least 3% and each guard bench_summarize.py summarizes
    beside it (``_guard_table``) falls no more than 5% below the reference. On the default P50
    axis that is Hyperloom's own rule (the P90 tail and output tok/s) plus total token
    throughput. The corpus fixes the work each request asks for, so every other axis can rise
    while the server completes less of it: the decode-only axis by shedding prefill, any of them
    by finishing short requests in place of long ones. A declared ``acceptance`` block, even one
    handoff_acceptance ignores, is the caller's own rule and keeps this one out.

    Only this interface applies it. A direct ``Workflow`` call never reaches it: its Director is
    given the guards as a Validate instruction (e2e_workflow.js agentxAxisNote), and the run's
    noise band is the gain bar there.
    """
    spec = h.get("workload_spec")
    if not isinstance(spec, dict) or str(spec.get("kind") or "") != WORKLOAD_KIND_AGENTX:
        return None
    if spec.get("acceptance") is not None:
        return None
    summarize = _bench_summarize()
    basis_of_token = {token: entry[1] for token, entry in summarize._BASES.items()}
    # The axis e2e_workflow.js resolveAgentxMetric grades: the declared basis or its token, else
    # an exported E2E_METRIC token, else the default. One it cannot resolve fails the run there.
    declared = str(spec.get("metric_basis") or "").strip().lower()
    inherited = str(os.environ.get("E2E_METRIC") or "").strip().lower()
    if declared:
        objective = (declared if declared in basis_of_token.values()
                     else basis_of_token.get(declared))
    elif inherited:
        objective = basis_of_token.get(inherited)
    else:
        objective = DEFAULT_AGENTX_OBJECTIVE
    guards = summarize._guard_table(objective, True)
    if not guards:
        return None
    return {
        "objective": objective,
        "min_gain_pct": DEFAULT_AGENTX_MIN_GAIN_PCT,
        "guard_max_drop_pct": {basis: DEFAULT_AGENTX_GUARD_DROP_PCT for basis in guards},
    }


def acceptance_verdict(
    rule: dict,
    *,
    measured_basis: str,
    baseline: float,
    final: float,
    reference: dict,
    candidate: dict,
    unmeasured_fails: bool = True,
) -> dict:
    """Apply a KEEP rule to the pair this run publishes.

    Hyperloom's AgentX verdict, step for step: ``(final - baseline) / baseline * 100`` on the
    objective must reach ``min_gain_pct``, and each guard must hold ``candidate >= reference *
    (1 - max_drop_pct / 100)``. Guards are read from the ``guard_<basis>_median`` fields of the
    two legs' bench summaries. Under a caller's rule one missing from either leg fails: a guard
    nobody measured is not one the candidate held. GEAK's own rule (``unmeasured_fails=False``)
    lists it under ``not_checked`` instead: the verdict then rests on the objective, and
    ``e2e_store.win_gate`` declines to record the pair in the KB. Hyperloom also
    refuses rounds of unequal length or with more failed requests and applies its latency
    budget; the summaries carry neither, so Hyperloom's re-measurement keeps the last word.
    """
    objective = rule["objective"]
    gain_pct = (final - baseline) / baseline * 100.0 if baseline > 0.0 and final > 0.0 else None
    reasons = []
    if measured_basis != objective:
        reasons.append(f"measured {measured_basis or 'an unnamed axis'}, not {objective}")
    elif gain_pct is None:
        reasons.append(f"no {objective} pair to compare")
    elif gain_pct < rule["min_gain_pct"]:
        reasons.append(f"{objective} gained {gain_pct:.3f}%, below {rule['min_gain_pct']}%")
    guards = {}
    not_checked = []
    for basis, max_drop_pct in rule["guard_max_drop_pct"].items():
        ref = _positive_finite_float(reference.get(f"guard_{basis}_median"))
        cand = _positive_finite_float(candidate.get(f"guard_{basis}_median"))
        measured = ref > 0.0 and cand > 0.0
        holds = measured and cand >= ref * (1.0 - max_drop_pct / 100.0)
        guards[basis] = {
            "reference": ref or None,
            "candidate": cand or None,
            "max_drop_pct": max_drop_pct,
            "holds": holds if measured or unmeasured_fails else None,
        }
        if not measured and not unmeasured_fails:
            not_checked.append(basis)
        elif not measured:
            reasons.append(f"guard {basis} was not measured on both legs")
        elif not holds:
            reasons.append(f"guard {basis} fell {(1.0 - cand / ref) * 100.0:.3f}%, "
                           f"past {max_drop_pct}%")
    return {
        "objective": objective,
        "measured_basis": measured_basis,
        "gain_pct": round(gain_pct, 3) if gain_pct is not None else None,
        "min_gain_pct": rule["min_gain_pct"],
        "guards": guards,
        "not_checked": not_checked,
        "keep": not reasons,
        "reasons": reasons,
    }


def _recovered_pair_legs(wf: dict, baseline: float, final: float) -> tuple[dict, dict]:
    """The bench summaries a recovered win's pair was read from, or two empty dicts.

    Only an integrate A/B leaves them (``recovered_pair_dir``: its ``ref`` and ``cand`` legs), and
    they count only while their medians are the published pair: once the baseline is re-based
    (a config restacked over the default, say), the legs on disk measured some other pair.
    """
    pair_dir = str(wf.get("recovered_pair_dir") or "")
    if not pair_dir:
        return {}, {}
    legs = (_read_json(Path(pair_dir) / "ref" / "bench_summary.json"),
            _read_json(Path(pair_dir) / "cand" / "bench_summary.json"))
    for summary, published in zip(legs, (baseline, final)):
        median = _positive_finite_float(summary.get("throughput_tok_s_median"))
        # An integrator that rounds the medians it copies still matches; another leg does not.
        if not (median > 0.0 and published > 0.0 and abs(median - published) <= 0.01 * published):
            return {}, {}
    return legs


def normalize_result(h: dict, wf: dict) -> dict:
    eval_dir = Path(wf["eval_dir"])
    validation = _read_json(eval_dir / "director_e2e_validation.json")
    baseline_summary = _read_json(eval_dir / "baseline" / "bench_summary.json")
    final_summary = _read_json(eval_dir / "validation" / "final" / "bench_summary.json")
    # The unpatched leg re-measured during Validate, next to the final leg.
    base_leg_summary = _read_json(eval_dir / "validation" / "base" / "bench_summary.json")

    # ── Reconcile a return with NO final measurement (do-no-harm guard for the
    # Hyperloom interface) ───────────────────────────────────────────────────
    # A run can accept a head/kernel (a positive e2e_delta_pct with a complete
    # integrate A/B on disk) and then lose the final number entirely — the
    # Validate bench crashes in engine-core init and the Director reports 0. A
    # real, parity-checked same-session win must not be thrown away because the
    # last bench died, so backfill throughput / speedup / baseline / latency /
    # overlay from the best accepted intermediate A/B on disk and tag the
    # provenance. Only for a LIVE return (not one we already recovered).
    #
    # A MEASURED final of <= 1.0x is NOT this case. That is Validate's verdict:
    # it re-ran the accepted change against a fresh base and did not confirm the
    # gain, which is precisely the check the intermediate A/B cannot perform for
    # itself. Overriding it here would promote the number the arbitration just
    # rejected, so the trigger is the ABSENCE of a final, never a low one. The
    # disagreement is still worth recording — see intermediate_win_not_confirmed.
    wf_speedup_raw = float(wf.get("throughput_speedup") or validation.get("throughput_speedup") or 1.0)
    wf_final_raw = float(
        wf.get("final_throughput_tok_s")
        or validation.get("director_verified_throughput_tok_s")
        or 0.0
    )
    live_accepted_win = (
        not wf.get("recovered_from_disk")
        and _wf_best_accepted_delta_pct(wf) > 0.0
    )
    intermediate_win_not_confirmed = (
        live_accepted_win and wf_final_raw > 0.0 and wf_speedup_raw <= 1.0
    )
    if live_accepted_win and wf_final_raw <= 0.0:
        recovered = _recover_best_intermediate_win(eval_dir)
        if recovered is not None and float(recovered.get("throughput_speedup") or 0.0) > 1.0:
            merged = dict(wf)
            for k in ("throughput_speedup", "baseline_throughput_tok_s",
                      "final_throughput_tok_s", "output_parity", "ttft_ms", "tpot_ms",
                      "recovered_pair_dir"):
                if recovered.get(k) is not None:
                    merged[k] = recovered[k]
            # The recovered win's own overlay (C7); "" means config-only, in
            # which case whatever the return already carried still stands.
            if recovered.get("final_overlay"):
                merged["final_overlay"] = recovered["final_overlay"]
            merged["recovered_intermediate"] = True   # provenance -> disk_intermediate_win
            merged["validate_final_missing"] = True
            wf = merged
            # The Director json (the crashed bench) is kept, not erased: it is
            # the evidence for WHY we fell back here, and validation_evidence
            # reports it. Every number above is already sourced from wf first.

    speedup = float(wf.get("throughput_speedup") or validation.get("throughput_speedup") or 1.0)
    status = "ok" if speedup > 1.0 else "no_gain"

    # Same rule as report_path: never advertise a path that does not exist.
    _launch_default = eval_dir / "final" / "final_launch.sh"
    final_launch = (
        wf.get("final_launch_script")
        or validation.get("final_launch_script")
        or (str(_launch_default) if _launch_default.is_file() else "")
    )
    workload = h.get("workload") or {"isl": 1024, "osl": 1024, "conc": 64}

    # Provenance of the numbers below, so Hyperloom can gauge confidence:
    #   workflow_return        — the canonical schema-validated artifact / scraped
    #                            return (full Validate-arbitrated result).
    #   disk_director_validation — rebuilt from director_e2e_validation.json.
    #   disk_intermediate_win  — best accepted integrate A/B (no final Validate).
    #   disk_no_gain_synthesis — baseline measured, nothing accepted (do-no-harm).
    #   disk_validation_legs   — Validate's finished base/final legs, no Director verdict.
    checkpoint_level = str(wf.get("recovered_e2e_checkpoint_level") or "")
    tuning_recovery_source = str(wf.get("recovered_tuning_source") or "")
    if wf.get("recovered_validation_legs"):
        result_source = "disk_validation_legs"
    elif checkpoint_level:
        result_source = f"disk_e2e_checkpoint_{checkpoint_level}"
    elif tuning_recovery_source:
        result_source = f"disk_tuning_skillset_{tuning_recovery_source}_provisional"
    elif wf.get("recovered_tuning_legacy"):
        result_source = "disk_tuning_skillset_legacy_provisional"
    elif wf.get("recovered_no_gain"):
        result_source = "disk_no_gain_synthesis"
    elif wf.get("recovered_intermediate"):
        # disk_stack_provisional — salvaged from candidates the integrator gated
        # "stack" (carry forward to compound), i.e. none of them cleared its bar
        # for a standalone win and no Director ever arbitrated the combination.
        result_source = (
            "disk_stack_provisional" if wf.get("recovered_stack_provisional")
            else "disk_intermediate_win"
        )
    elif wf.get("recovered_from_disk"):
        result_source = "disk_director_validation"
    else:
        result_source = "workflow_return"

    # ── Reconcile a VALIDATED win whose ATTRIBUTION was dropped (director
    # override) ───────────────────────────────────────────────────────────────
    # A live return can carry a real, Director-validated speedup
    # (validation_status == "validated_win") yet ship EMPTY accepted_heads AND
    # accepted_kernels — e.g. the head-track Amdahl plausibility guard marked the
    # winning direction "dead_end" (scored on a single head's mass) and the
    # Director's later validated_win never wrote it back, so result.json credits a
    # real win to nothing. Recover the winner's IDENTITY from the in-run ledger
    # (state.history.ledger — the direction the run actually MEASURED) and route it
    # to accepted_heads / accepted_kernels by which queue it came from. Do-no-harm:
    # fires ONLY on a live workflow_return with a positive validated speedup and
    # BOTH accepted lists empty; never overrides a populated list; never fabricates
    # (no ledger winner => no change). Tagged accepted_via="director_override" so the
    # provenance is auditable. See interface/run_e2e.md + GEAK#377.
    if (
        result_source == "workflow_return"
        and speedup > 1.0
        and (validation.get("validation_status") == "validated_win"
             or wf.get("validation_status") == "validated_win")
        and not (wf.get("accepted_kernels") or wf.get("accepted_heads"))
    ):
        _win = _best_ledger_win(wf)
        if _win is not None:
            _name = str(_win.get("direction") or _win.get("short_name") or "")
            _entry = {
                "short_name": _name,
                "e2e_delta_pct": _win.get("e2e_delta_pct"),
                "isolated": _win.get("isolated_speedup"),
                "backend": "geak",
                "accepted_via": "director_override",
                "note": _win.get("lesson"),
            }
            _kernels = _state_op_names(wf, "kernelQueue")
            _heads = _state_op_names(wf, "headQueue")
            wf = dict(wf)   # don't mutate the caller's return object
            if _name and _name in _kernels and _name not in _heads:
                wf["accepted_kernels"] = [_entry]
            else:
                wf["accepted_heads"] = [_entry]
            wf["attribution_backfilled"] = True

    # The validation base/final pair is the optimization denominator. It is
    # deliberately NOT the cross-handoff denominator: Validate may run long
    # after Setup and the box's movement between them is measurement drift, not
    # a difference between Hyperloom and GEAK.
    same_session_base, baseline_basis_source = 0.0, ""
    if not (wf.get("recovered_intermediate") or wf.get("recovered_no_gain")):
        same_session_base, baseline_basis_source = _same_session_baseline(
            base_leg_summary, validation
        )
    setup_baseline = _positive_finite_float(
        baseline_summary.get("throughput_tok_s_median")
        or baseline_summary.get("output_throughput_tok_s_median")
        # The canonical workflow return's baseline is the Setup seed. This
        # fallback keeps disk-recovered/older runs comparable when their Setup
        # summary was not retained; it never takes a Validate-time value.
        or wf.get("baseline_throughput_tok_s")
    )
    geak_baseline = _positive_finite_float(
        same_session_base
        or wf.get("baseline_throughput_tok_s")
        or validation.get("baseline_throughput_tok_s")
        or 0.0
    )
    if not baseline_basis_source and geak_baseline > 0.0:
        baseline_basis_source = (
            "recovered_intermediate_ab"
            if wf.get("recovered_intermediate")
            else "no_gain_synthesis"
            if wf.get("recovered_no_gain")
            # A baseline rebuilt from a disk Director artifact (no more direct
            # same-session source) is NOT a live Setup measurement; label its
            # provenance for what it is so the A/B basis is auditable, mirroring
            # result_source == "disk_director_validation" above.
            else "disk_director_validation_baseline"
            if wf.get("recovered_from_disk")
            else "setup_baseline"
        )
    geak_final = _positive_finite_float(
        wf.get("final_throughput_tok_s")
        or validation.get("director_verified_throughput_tok_s")
        or 0.0
    )
    orch_baseline = _positive_finite_float(h.get("raw_baseline_tput"))
    # Orchestrator throughput measured on the SAME config GEAK seeds with
    # (the upstream orchestrator's current-best config). When present it isolates
    # the pure cross-harness measurement residue from the config gain baked into
    # the raw-baseline comparison. It remains unavailable for older handoffs.
    orch_same_cfg = _positive_finite_float(
        h.get("orchestrator_best_tput_same_config")
    )
    # The orchestrator's verdict on the reference above. "verified" means it
    # really re-measured GEAK's seed config; anything else means the 0.0 is an
    # absence, not a measurement.
    orch_same_cfg_status = str(h.get("same_config_reference_status") or "").strip().lower()
    # Cross-handoff alignment is fixed to the Setup seed measurement. Never
    # replace it with the late Validate base leg: doing so turns intra-session
    # drift into a verdict about the handoff.
    raw_session_divergence_pct = _divergence_pct(setup_baseline, orch_baseline)
    same_config_divergence_pct = _divergence_pct(setup_baseline, orch_same_cfg)
    # Only a Validate-time base leg can measure drift. ``geak_baseline`` may
    # legitimately fall back to Setup (or an intermediate A/B) for the
    # optimization result, and calling that a drift measurement would invent a
    # zero-percent observation.
    validation_base_for_drift = _positive_finite_float(same_session_base)

    # ── workload comparability gate ───────────────────────────────────────────
    # Everything that divides a GEAK measurement by an ORCHESTRATOR measurement
    # is only defined when both measured the same workload. When they did not,
    # publish None rather than a number: a suppressed field forces a reviewer to
    # look, whereas a plausible-looking ratio invites the exact false claim this
    # guard exists to prevent. The raw inputs on both sides stay published for
    # audit, and every WITHIN-GEAK ratio (hot_geak_speedup, cold_geak_speedup,
    # baseline_drift_pct, the cold penalties) is untouched -- those compare two
    # GEAK legs measured on the same workload and remain valid regardless.
    workload_comparability = _workload_comparability(h)
    cross_harness_ok = bool(workload_comparability["comparable"])
    if not cross_harness_ok:
        raw_session_divergence_pct = None
        same_config_divergence_pct = None

    # ── serving-stack provenance ─────────────────────────────────────────────
    # WHO launched the server, and WHAT kernels it selected. A cross-harness
    # comparison only means something when both sides served the same stack, and
    # the biggest way that breaks is silent: the orchestrator's launch script
    # exports the platform kernel preset and GEAK's own adapter does not, so the
    # identical config serves measurably slower. Recording the launcher next to
    # the kernels it produced makes that visible in the interface file.
    launcher = os.environ.get("BENCH_LAUNCHER", "native")
    recipe_aligned = launcher == "magpie"
    serving_stack = {
        "launcher": launcher,
        "launch_script": os.environ.get("MAGPIE_LAUNCH_SCRIPT", ""),
        "launch_script_source": os.environ.get("MAGPIE_LAUNCH_SCRIPT_SOURCE", ""),
        "recipe_aligned_with_orchestrator": recipe_aligned,
        "baseline": _serving_stack_signals(eval_dir / "baseline" / "server.log"),
        "validation_base": _serving_stack_signals(
            eval_dir / "validation" / "base" / "server.log"
        ),
    }
    server_identity = _server_identity_alignment(h, eval_dir)
    handoff_alignment = _build_handoff_alignment(
        same_config_divergence_pct,
        recipe_aligned=recipe_aligned,
        server_identity=server_identity,
        same_config_reference_status=orch_same_cfg_status,
    )
    baseline_alignment = _build_baseline_alignment(
        same_config_divergence_pct, recipe_aligned, orch_same_cfg_status
    )
    setup_evidence_path = eval_dir / "baseline" / "bench_summary.json"
    validation_evidence_path = eval_dir / "validation" / "base" / "bench_summary.json"
    measurement_drift_pct = _divergence_pct(
        validation_base_for_drift, setup_baseline
    )
    measurement_drift = {
        "status": (
            "measured"
            if (setup_baseline > 0.0 and validation_base_for_drift > 0.0)
            else "unavailable"
        ),
        "setup_baseline_tok_s": setup_baseline or None,
        "validation_base_tok_s": validation_base_for_drift or None,
        "validation_base_source": (
            baseline_basis_source if validation_base_for_drift > 0.0 else None
        ),
        "drift_pct": measurement_drift_pct,
        "evidence_paths": [
            str(path)
            for path in (setup_evidence_path, validation_evidence_path)
            if path.is_file()
        ],
    }
    baseline_basis = {
        # GEAK's own measured baseline (Hyperloom-accepted config = fair engagement baseline; gating uses this).
        "geak_measured_baseline_tok_s": geak_baseline or None,
        # Which leg the denominator above came from, so a reviewer can tell a
        # same-session A/B from a Setup-time comparison at a glance.
        "baseline_basis_source": baseline_basis_source or None,
        # The Setup-time baseline, kept for audit even when it is no longer the
        # denominator, plus how far the box moved between Setup and Validate.
        # A large drift means the Setup number was never a valid denominator.
        "setup_baseline_tok_s": setup_baseline or None,
        # Legacy field: a Setup-only result historically rendered as 0.0.
        # New consumers should use measurement_drift, whose unavailable status
        # distinguishes that absence from an actual zero-drift remeasurement.
        "baseline_drift_pct": (
            measurement_drift_pct
            if measurement_drift_pct is not None
            else 0.0
            if (geak_baseline > 0.0 and geak_baseline == setup_baseline)
            else None
        ),
        # Hyperloom's own measured baseline forwarded in the handoff (the orchestrator reference).
        "orchestrator_baseline_tok_s": orch_baseline or None,
        # Audit-only comparison with the RAW session baseline. This includes
        # accepted upstream config gain and is not a measurement-drift signal.
        "raw_session_baseline_divergence_pct": raw_session_divergence_pct,
        # PURE cross-harness measurement residue: GEAK baseline vs the
        # orchestrator's throughput on the SAME (accepted) config. Both sides
        # run the identical config, so this isolates client/protocol/warm-cold
        # differences from the config gain. This is the primary alignment metric.
        "current_best_same_config_divergence_pct": same_config_divergence_pct,
        # Backward-compatible alias consumed by existing orchestrators.
        "measurement_divergence_pct": same_config_divergence_pct,
        "orchestrator_best_tput_same_config": orch_same_cfg or None,
        # Gain measured against the ORCHESTRATOR baseline (what Hyperloom sees end-to-end).
        "gain_vs_orchestrator_baseline": (
            round(geak_final / orch_baseline, 4)
            if (cross_harness_ok and geak_final > 0 and orch_baseline > 0) else None
        ),
        # Why the cross-harness fields above hold numbers or None. Always
        # published, so "comparable" is an asserted fact rather than an absence.
        "workload_comparability": workload_comparability,
        # Measurement-protocol provenance so the comparison is self-describing.
        "bench_client": os.environ.get("BENCH_CLIENT", "native"),
        **bench_client_host(),
        "bench_protocol": h.get("bench_protocol") or {},
        "baseline_config": {
            "accepted_flags": h.get("accepted_flags", "") or "",
            "accepted_env": h.get("accepted_env", "") or "",
        },
    }

    # ── cold/hot alignment metrics (double-check; never changes the primary
    # final_throughput_tok_s / throughput_speedup Hyperloom promotes) ─────────
    # Hyperloom's leaderboard anchor baseline_tput is normally a HOT measure round
    # (one discarded warmup round, then the timed round on that same server), and
    # under MEASUREMENT_MODE=warm_server GEAK's final is measured the same way — so
    # the promoted comparison is hot-to-hot. It is NOT hot when Hyperloom's budget
    # forced it to keep the cold figure, which is what
    # orchestrator_baseline_lifecycle reports. We surface every well-defined
    # speedup so a reviewer can tell a real win from a warm/cold artefact:
    #   * hot_speedup      = GEAK hot final  / Hyperloom HOT baseline  (hot-to-hot, cross-harness;
    #                        None when Hyperloom's anchor was not a hot measure round)
    #   * hot_geak_speedup = GEAK hot final  / GEAK  hot baseline      (within-GEAK, harness-internal)
    #   * cold_speedup     = GEAK cold final / Hyperloom's anchor      (GEAK-cold over whatever
    #                        Hyperloom promoted; read it with the lifecycle field, since a hot
    #                        anchor makes this a cold-over-hot ratio, not a cold-to-cold one)
    #   * cold_geak_speedup= GEAK cold final / GEAK  cold baseline     (within-GEAK cold, if measured)
    # The cold numbers are populated only when BENCH_COLD_FINAL=1 added a cold
    # round to bench_e2e.sh (else None). All ratios are None when an input is
    # missing, so a standalone / orchestrator-less run carries the block harmlessly.
    orch_state_hot_baseline, orch_baseline_lifecycle = read_orchestrator_baseline_lifecycle(h)
    # Prefer the handoff's anchor over the one re-read from state.json so
    # hot_speedup stays the SAME pairing Hyperloom promotes: a re-baseline that
    # lands after our handoff was minted moves state.json but not the handoff,
    # and silently reporting the newer number would make the two ratios in this
    # block disagree for no visible reason. state.json only supplies the verdict
    # on what the anchor is, plus the value when the handoff carries none.
    orch_hot_baseline = (
        (orch_baseline or orch_state_hot_baseline)
        if orch_baseline_lifecycle == "hot_measure_round"
        else 0.0
    )
    geak_hot_final = geak_final
    geak_hot_baseline = geak_baseline
    geak_cold_final = final_summary.get("cold_output_throughput_tok_s")
    # Pair the cold legs the same way the hot ones are paired. The Setup-time
    # cold round ran on a genuinely cold box; the Validate-time one did not, so
    # dividing the second by the first charges the baseline for a cache fill the
    # final never paid and returns the difference as speedup. Prefer the base leg
    # re-measured alongside the final; fall back to Setup only when Validate did
    # not run one, and let cold_penalty_pct_* below expose how far apart the two
    # legs' cold rounds really are.
    if base_leg_summary.get("cold_output_throughput_tok_s") is not None:
        geak_cold_baseline = base_leg_summary.get("cold_output_throughput_tok_s")
        cold_baseline_hot_leg = base_leg_summary.get("throughput_tok_s_median")
        cold_pairing = "same_session"
    else:
        geak_cold_baseline = baseline_summary.get("cold_output_throughput_tok_s")
        cold_baseline_hot_leg = baseline_summary.get("throughput_tok_s_median")
        cold_pairing = "setup_vs_validate" if geak_cold_baseline is not None else None
    alignment_metrics = {
        "geak_hot_final_tok_s": geak_hot_final or None,
        "geak_hot_baseline_tok_s": geak_hot_baseline or None,
        "geak_cold_final_tok_s": geak_cold_final,
        "geak_cold_baseline_tok_s": geak_cold_baseline,
        # == handoff.raw_baseline_tput (the leaderboard anchor). Kept under the
        # historical "cold" key for the consumers that already read it, but the
        # anchor is hot whenever orchestrator_baseline_lifecycle says so.
        "orchestrator_cold_baseline_tok_s": orch_baseline or None,
        "orchestrator_baseline_tok_s": orch_baseline or None,
        # hot_measure_round | cold_single_round | unknown — read off Hyperloom's
        # state.json, so it says what the anchor above ACTUALLY is.
        "orchestrator_baseline_lifecycle": orch_baseline_lifecycle,
        # The same anchor, exposed only when it is provably a hot measure round.
        "orchestrator_hot_baseline_tok_s": orch_hot_baseline or None,
        # The cross-harness ratios here are gated on workload comparability; the
        # within-GEAK ones beside them are not, because both of their legs
        # were measured by the same client on the same workload.
        "hot_speedup": (
            _safe_ratio(geak_hot_final, orch_hot_baseline) if cross_harness_ok else None
        ),
        # WHOSE gain hot_speedup contains. Its denominator is Hyperloom's RAW
        # session baseline, which predates the config Hyperloom itself accepted
        # before handing GEAK the seed. So whenever the orchestrator did not
        # verify a same-config reference, hot_speedup carries Hyperloom's own
        # explore gain on top of (or instead of) anything GEAK did: a session
        # with accepted_kernels == [] and hot_geak_speedup == 1.0 still reports
        # a hot_speedup well above 1. Measured on MiniMax-M3-MXFP4
        # 20260904T002558Z-3de91cb3: hot_speedup 1.186 against zero accepted
        # kernels. Read hot_geak_speedup for what GEAK actually contributed.
        "hot_speedup_denominator": "raw_session_baseline",
        "hot_speedup_includes_orchestrator_config_gain": True,
        # The same hot-to-hot ratio against the orchestrator's throughput on
        # GEAK's OWN seed config -- the only pairing in this block whose
        # numerator and denominator share a config. None when the orchestrator
        # never verified that reference. Still divides a GEAK measurement by an
        # orchestrator one, so it is gated on comparability like hot_speedup.
        "hot_speedup_same_config": (
            _safe_ratio(geak_hot_final, orch_same_cfg) if cross_harness_ok else None
        ),
        "hot_geak_speedup": _safe_ratio(geak_hot_final, geak_hot_baseline),
        "cold_speedup": (
            _safe_ratio(geak_cold_final, orch_baseline) if cross_harness_ok else None
        ),
        "cold_geak_speedup": _safe_ratio(geak_cold_final, geak_cold_baseline),
        # Which two rounds cold_geak_speedup divides: "same_session" is a valid
        # A/B, "setup_vs_validate" is a comparison across thermal states and the
        # ratio should be read as such (or ignored).
        "cold_pairing": cold_pairing,
        # How much each leg's cold round lost against its OWN hot median. These
        # tell you whether the cold rounds are comparable at all: similar
        # penalties mean both paid a similar cache-fill cost, while a large
        # baseline penalty next to a small final one is the signature of a
        # "cold" round that ran on an already-warm box.
        "cold_penalty_pct_baseline": _cold_penalty_pct(
            geak_cold_baseline, cold_baseline_hot_leg
        ),
        "cold_penalty_pct_final": _cold_penalty_pct(
            geak_cold_final, final_summary.get("throughput_tok_s_median")
        ),
    }

    # ── final-throughput BASIS ─────────────────────────────────────────────────
    # Always the HOT median, i.e. the same basis the baseline above is measured
    # on. This used to switch to the cold round whenever the cold ratio looked
    # like a gain, which replaced the numerator and the reported speedup but
    # left the hot baseline in place as the denominator — so result.json shipped
    # a cold-over-cold ratio next to a cold-over-hot pair and the two disagreed
    # by up to ten points. The cold rounds could not carry the comparison
    # anyway: only the first bench of a session runs cold (see bench_e2e.sh), so
    # the baseline's cold round pays a cache-fill cost the final's never does.
    # Cold numbers remain in alignment_metrics as a diagnostic.
    final_tput_out = geak_final
    final_basis = "hot"
    alignment_metrics["final_basis"] = final_basis

    # ── speedup self-consistency invariant ───────────────────────────────────
    # Everything above can move the numerator or the denominator independently:
    # the final is pinned to the hot number, the same-session re-base can replace
    # the baseline, and the reported speedup arrives precomputed from a third place.
    # Whatever the path, the last word belongs to the pair we actually publish —
    # a consumer that recomputes final/baseline must land on the same number we
    # printed. When they disagree the reported ratio is describing some other
    # pair, so rebuild it from ours and re-derive the ok/no_gain gate with it.
    promoted_final = _positive_finite_float(final_tput_out)
    speedup_basis = "workflow_return"
    speedup_as_returned = speedup
    if geak_baseline > 0.0 and promoted_final > 0.0:
        pair_ratio = promoted_final / geak_baseline
        if abs(pair_ratio - speedup) > SPEEDUP_SELF_CONSISTENCY_TOL:
            speedup = round(pair_ratio, 6)
            status = "ok" if speedup > 1.0 else "no_gain"
            speedup_basis = "final_over_baseline"
    alignment_metrics["speedup_basis"] = speedup_basis
    # Only populated when we had to override, so its presence is the signal.
    alignment_metrics["speedup_as_returned"] = (
        speedup_as_returned if speedup_basis == "final_over_baseline" else None
    )

    # ── validation evidence ──────────────────────────────────────────────────
    # A speedup number on its own cannot be judged: 1.01x is a solid win on a
    # bench that repeats within 0.2% and pure noise on one that swings 3%. This
    # block carries what a reader needs to decide — the arbitration verdict, the
    # run-to-run spread of each leg, the Director's noise band, and whether the
    # delta clears them. Reported, never enforced: nothing here changes status.
    # The one exception is ``acceptance``, added below only when a KEEP rule applies:
    # the one the handoff states, or GEAK's own for an AgentX run that states none.
    delta_pct = round((speedup - 1.0) * 100.0, 3)
    # The metric-neutral spread first: the output_*-named alias is only written on the output
    # basis, so on any other axis it would leave both legs' scatter unknown.
    base_spread_pct = _positive_finite_float(
        base_leg_summary.get("throughput_tok_s_spread_pct")
        or base_leg_summary.get("output_throughput_tok_s_spread_pct")
        or (validation.get("base_block") or {}).get("spread_pct")
        or baseline_summary.get("throughput_tok_s_spread_pct")
        or baseline_summary.get("output_throughput_tok_s_spread_pct")
    )
    final_spread_pct = _positive_finite_float(
        final_summary.get("throughput_tok_s_spread_pct")
        or final_summary.get("output_throughput_tok_s_spread_pct")
        or (validation.get("final_block") or {}).get("spread_pct")
    )
    noise_band_pct = _positive_finite_float(validation.get("noise_band_pct"))
    # A delta smaller than the benches' own scatter, or than the band the
    # Director declared, is not measurable with the data we have.
    significance_threshold_pct = max(noise_band_pct, base_spread_pct, final_spread_pct)
    validation_evidence = {
        "validation_status": (
            validation.get("validation_status")
            or wf.get("validation_status")
            or None
        ),
        "speedup_basis": speedup_basis,
        "delta_pct": delta_pct,
        "noise_band_pct": noise_band_pct or None,
        "baseline_spread_pct": base_spread_pct or None,
        "final_spread_pct": final_spread_pct or None,
        "significance_threshold_pct": significance_threshold_pct or None,
        "delta_exceeds_noise": (
            abs(delta_pct) > significance_threshold_pct
            if significance_threshold_pct > 0.0 else None
        ),
        # Stricter than the threshold above: do the two legs' spread intervals
        # (median +/- spread/2) stay apart? Overlapping intervals mean a single
        # pair of runs could have produced either ordering. None unless BOTH
        # legs reported a spread — one unknown side cannot be assumed tight.
        "spreads_non_overlapping": (
            geak_baseline * (1.0 + base_spread_pct / 200.0)
            < promoted_final * (1.0 - final_spread_pct / 200.0)
            if (geak_baseline > 0.0 and promoted_final > 0.0
                and base_spread_pct > 0.0 and final_spread_pct > 0.0) else None
        ),
        "beats_orchestrator_same_config": (
            promoted_final > orch_same_cfg if orch_same_cfg > 0.0 else None
        ),
        # An intermediate A/B claimed a win that the arbitrated re-check did not
        # confirm. We keep Validate's verdict (see the reconcile above); this
        # flag is how the disagreement stays visible instead of disappearing.
        "intermediate_win_not_confirmed": intermediate_win_not_confirmed or None,
        # The Validate bench produced no final at all and the number above came
        # from the best accepted intermediate A/B on disk.
        "validate_final_missing": bool(wf.get("validate_final_missing")) or None,
        # How a disk-salvaged headline was chosen out of the candidate pool
        # (see _recover_best_intermediate_win). Absent for an arbitrated result.
        "recovery": wf.get("recovery_evidence") or None,
    }

    # Measurement basis: read back from the bench_summary.json that actually produced these numbers
    # (bench_summarize.py records the throughput or interactivity axis E2E_METRIC selected),
    # so the label never lies about the basis. Falls back to output when neither summary carries it.
    # See run_e2e.md alignment table.
    metric_basis = (
        final_summary.get("metric_basis")
        or wf.get("metric_basis")
        or baseline_summary.get("metric_basis")
        or "aggregate_output_tok_s"
    )

    # ── the KEEP rule ────────────────────────────────────────────────────────
    # When the handoff states the rule its own verdict applies (Hyperloom's AgentX
    # interactivity grading), "ok" means that rule keeps the published pair, not merely
    # that the final beat the baseline. An AgentX run that states none is held to GEAK's
    # own rule on Hyperloom's bars, with total tok/s among its guards. Guards come from the
    # two legs the pair was read from. Under the caller's rule a recovered win has none and
    # cannot pass; GEAK's own reads its A/B's legs when they are on disk, and leaves a guard
    # it cannot read unchecked.
    caller_rule = handoff_acceptance(h)
    acceptance = caller_rule or default_acceptance(h)
    if acceptance is not None:
        if not wf.get("recovered_intermediate"):
            reference = {
                "validation_base_bench_summary": base_leg_summary,
                "setup_baseline": baseline_summary,
            }.get(baseline_basis_source, {})
            candidate = final_summary
        elif caller_rule is None:
            reference, candidate = _recovered_pair_legs(wf, geak_baseline, promoted_final)
        else:
            reference, candidate = {}, {}
        verdict = acceptance_verdict(
            acceptance,
            measured_basis=metric_basis,
            baseline=geak_baseline,
            final=promoted_final,
            reference=reference,
            candidate=candidate,
            unmeasured_fails=caller_rule is not None,
        )
        validation_evidence["acceptance"] = verdict
        if status == "ok" and not verdict["keep"]:
            status = "no_gain"

    result = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "result_source": result_source,
        "eval_dir": str(eval_dir),
        "baseline_throughput_tok_s": geak_baseline,
        # Promoted final is ALWAYS the HOT median (see the final-basis selection
        # above); final_throughput_basis is therefore always "hot". Cold rounds,
        # when BENCH_COLD_FINAL enables them, live only in alignment_metrics as a
        # diagnostic and never become the headline.
        "final_throughput_tok_s": float(final_tput_out or 0.0),
        "final_throughput_basis": final_basis,
        "throughput_speedup": speedup,
        "output_parity": wf.get("output_parity") or validation.get("output_parity") or "unknown",
        # Latency measurement protocol (median ms), aligned field names with Hyperloom. Prefer the
        # value carried on the workflow return / recovered win (e.g. the accepted
        # A/B's candidate leg), then the same-session final/baseline summaries.
        "ttft_ms": wf.get("ttft_ms") or final_summary.get("ttft_ms_median") or baseline_summary.get("ttft_ms_median"),
        "tpot_ms": wf.get("tpot_ms") or final_summary.get("tpot_ms_median") or baseline_summary.get("tpot_ms_median"),
        # Sweep-reuse handles (see interface/run_e2e.md).
        "final_launch_script": final_launch,
        "bench_script": str(eval_dir / "bench_e2e.sh"),
        # Empty string == this run produced no reusable artifact of that kind.
        # Never a path to a directory/diff that holds nothing (see
        # _material_overlay_path / _material_patch_path).
        "final_patch": _material_patch_path(eval_dir, wf),
        "final_overlay": _material_overlay_path(eval_dir, wf),
        "metric_basis": metric_basis,
        # Which bench client measured these numbers. "inferencex" => identical
        # client to Hyperloom/Magpie (benchmark_serving.py); "native" => the
        # backend's own client (small cross-harness differences may remain).
        "bench_client": os.environ.get("BENCH_CLIENT", "native"),
        # Multinode only: "driver" (where GEAK runs, as Hyperloom's rebench) or "rank0" (native).
        **bench_client_host(),
        # Measurement protocol forwarded from the handoff, surfaced at TOP LEVEL
        # (not only inside baseline_basis) so a sweep/validated reuse can pin the
        # SAME num_prompts / random_range_ratio / num_warmups / seed the headline
        # result was measured with. Empty {} when running standalone (no handoff),
        # in which case the reuse path keeps bench_e2e.sh's per-conc defaults.
        "bench_protocol": h.get("bench_protocol") or {},
        # The kernels are only extracted/validated at this single workload point;
        # the caller must redo parity on out-of-regime sweep points.
        "validated_regimes": [workload],
        # What the kernel phase actually did (req: report must carry this).
        "accepted_kernels": wf.get("accepted_kernels") or [],
        "accepted_heads": wf.get("accepted_heads") or [],
        "accepted_config": _accepted_config_with_env_map(wf.get("accepted_config") or {}),
        # Self-describing baseline measurement-protocol + Hyperloom cross-check (see baseline_basis above).
        "baseline_basis": baseline_basis,
        # Reliability classification is independent of the optimization status.
        "baseline_alignment": baseline_alignment,
        # Cross-handoff Setup-to-upstream comparison. Unlike the compatibility
        # baseline_alignment alias above, this requires launch evidence to
        # declare the server identity verified.
        "handoff_alignment": handoff_alignment,
        # Intra-session movement between Setup and Validate only. It explains
        # denominator changes but never changes handoff_alignment's verdict.
        "measurement_drift": measurement_drift,
        # WHO launched the servers these numbers were measured on, and which
        # kernels those servers selected. This is what tells a reviewer whether
        # baseline_alignment's divergence is a measurement signal at all.
        "serving_stack": serving_stack,
        # Actual server identity inferred from the Setup launch, compared with
        # the upstream observation when the handoff carried one.
        "server_identity": server_identity,
        # Whether the reported delta is distinguishable from measurement noise,
        # and what the arbitration actually concluded (see above). Audit only.
        "validation_evidence": validation_evidence,
        # Cold/hot speedup cross-checks (double-check only; see alignment_metrics above).
        # Does NOT change the promoted final_throughput_tok_s / throughput_speedup.
        "alignment_metrics": alignment_metrics,
        # Exposed for backfill; _enrich_kb_return also carries it to the salvage writer's input.
        "comparability": workload_comparability,
        # Preserve the declaration and the workflow's observed shape for KB backfill/recovery.
        "workload": {
            **(h.get("workload_spec") or {}), **workload,
            **(wf.get("workload") or {}),
            **({
                "isl": round(float(baseline_summary["observed_isl"])),
                "osl": round(float(baseline_summary["observed_osl"])),
                "shape_provenance": "agentx_measured_this_run",
            } if (h.get("workload_spec") or {}).get("kind") == WORKLOAD_KIND_AGENTX
            and _positive_finite_float(baseline_summary.get("observed_isl"))
            and _positive_finite_float(baseline_summary.get("observed_osl")) else {}),
        },
        # Never advertise a report that is not on disk: the old unconditional
        # fallback handed the caller a path to a file that was never written.
        # _emit fills this in with the synthesized report if the workflow died first.
        "report_path": wf.get("report_path") or _existing_report_path(eval_dir),
    }
    # ADDITIVE ONLY. Appended after the dict above is complete so it is self-evident at review time that
    # no existing key is touched, and omitted entirely when the phase did not run.
    tuning_section = _tuning_skillset_section(wf, eval_dir)
    if tuning_section is not None:
        result["tuning_skillset"] = tuning_section
    if wf.get("extracted_heads"):
        result["extracted_heads"] = wf["extracted_heads"]
        manifest_path = _write_extract_manifest(eval_dir, wf)
        if manifest_path:
            result["extract_manifest_path"] = manifest_path
    if wf.get("shared_kb_prior"):
        result["shared_kb_prior"] = wf["shared_kb_prior"]
    if isinstance(wf.get("kernel_fusion"), dict):
        result["kernel_fusion"] = wf["kernel_fusion"]
    return result


def _tuning_skillset_section(wf: dict, eval_dir: Path) -> dict | None:
    """Build the ADDITIVE ``tuning_skillset`` block for result.json.

    Contract: this is the ONLY thing the tuning phase adds to result.json. Every pre-existing key keeps
    its name, type and meaning — downstream consumers that do not know about tuning are unaffected, and
    a run without the phase produces a byte-identical result.json (we return None and the key is omitted).

    The tuning gain is ALREADY inside the headline ``final_throughput_tok_s`` / ``throughput_speedup``:
    the phase runs mid-pipeline and its accepted config is inherited by every later measurement. This
    block does not restate the headline, it ATTRIBUTES part of it — which is the question the headline
    cannot answer on its own.

    ``reaches_production_via`` is the load-bearing field. The tuning win is usually a data artifact
    (a config table read from inside a library's package dir, plus a cache that must be dropped), which
    cannot travel in the PYTHONPATH overlay. Finalize folds it into the same ``final_patch`` /
    ``final_launch_script`` the caller already uses, so no new deployment path is introduced — but a
    caller that reproduces the bundle by hand needs to know the deploy step exists.
    """
    t = wf.get("tuning_skillset")
    if not isinstance(t, dict) or not t.get("enabled"):
        return None
    if not t.get("ran"):
        # Enabled but never executed (e.g. a phase-scoped invocation that skipped it). Record that
        # plainly rather than implying a measured no-win.
        return {
            "phase": "TuningSkillset",
            "ran": False,
            "gate": t.get("gate") or "not_run",
            "explanation": "The standalone tuning-skillset phase was enabled but did not run in this invocation.",
        }

    gate = t.get("gate") or "unknown"
    accepted = gate == "accepted"
    delta = t.get("tuning_delta_pct") or 0.0
    share = t.get("share_of_total_gain_pct")

    if accepted:
        explanation = (
            f"The standalone tuning-skillset phase ran before the head-kernel track and measured its own "
            f"interleaved pre/post A/B on the serving config accepted at that point: "
            f"{t.get('pre_tune_throughput_tok_s')} -> {t.get('post_tune_throughput_tok_s')} tok/s "
            f"({delta:+.2f}%). Engagement was verified, so the tuned artifacts were folded into the "
            f"accepted config and every later phase was measured on top of them. This delta is part of "
            f"the headline throughput_speedup, not additional to it"
            + (f"; it accounts for ~{share}% of the run's total gain." if share is not None
               else " (the run had no net gain to apportion).")
        )
    else:
        explanation = (
            f"The standalone tuning-skillset phase ran before the head-kernel track and did not bank a "
            f"win (gate={gate}). Nothing from it was folded into the accepted config, so the headline "
            f"result is unaffected by it. Reason: {t.get('reason') or t.get('summary') or 'not stated'}."
        )

    section: dict[str, Any] = {
        "phase": "TuningSkillset",
        "ran": True,
        "gate": gate,
        "explanation": explanation,
        "mode": t.get("mode") or "",
        "skills_used": t.get("skills_used") or [],
        "ops_tuned": t.get("ops_tuned") or [],
        # Attribution — measured by the phase itself, NOT re-derived from the run baseline.
        "pre_tune_throughput_tok_s": t.get("pre_tune_throughput_tok_s"),
        "post_tune_throughput_tok_s": t.get("post_tune_throughput_tok_s"),
        "tuning_delta_pct": t.get("tuning_delta_pct"),
        "tuning_speedup": t.get("tuning_speedup"),
        "share_of_total_gain_pct": share,
        "noise_floor_pct": t.get("noise_floor_pct"),
        "ab_interleaved": t.get("ab_interleaved"),
        "ab_complete": t.get("ab_complete"),
        "correctness_gate": t.get("correctness_gate"),
        "engagement_verified": t.get("engagement_verified"),
        "engagement_evidence": t.get("engagement_evidence") or "",
        "report_path": t.get("report_path") or str(eval_dir / "tuning" / "tuning_report.md"),
    }

    if t.get("recovered"):
        section["recovery"] = {
            "source": t.get("recovery_source") or "unknown",
            "provisional": True,
        }

    if accepted:
        section["artifacts"] = t.get("artifacts") or []
        section["apply_env"] = t.get("apply_env") or ""
        section["apply_flags"] = t.get("apply_flags") or ""
        section["cache_invalidation"] = t.get("cache_invalidation") or []
        # Data paths the deploy owns inside an installed package tree. Surfaced because a consumer
        # diffing the image against a pristine one would otherwise read these as contamination.
        section["live_tree_files"] = t.get("live_tree_files") or []
        # Non-empty when tuning also needed a code change to make the artifact bind (a routing switch).
        # It is merged into the run's accepted overlay, so it ships via the existing final_overlay key.
        section["apply_overlay"] = t.get("apply_overlay") or ""
        section["deploy_bundle"] = t.get("deploy_bundle") or str(eval_dir / "tuning" / "deploy")
        section["in_final_bundle"] = t.get("in_final_bundle")
        section["final_bundle_engagement_recheck"] = t.get("final_bundle_engagement_recheck") or ""
        section["reaches_production_via"] = {
            "note": (
                "Tuned artifacts are DATA (config tables a library reads from its own package dir, plus "
                "caches that must be invalidated), so they do not travel in final_overlay, which is a "
                "PYTHONPATH overlay for code. They ship through the SAME two handles as everything else: "
                "the tuning diff is concatenated into final_patch, and final_launch_script runs the "
                "bundle's idempotent deploy.sh before starting the server. Reusing final_launch_script "
                "needs no extra steps; applying final_patch by hand also requires the cache_invalidation "
                "commands. When apply_overlay is non-empty the tuning ALSO needed a code change to make "
                "the artifact bind; that half is merged into final_overlay and needs both to be applied."
            ),
            "final_patch_includes_tuning": t.get("in_final_bundle"),
            "final_launch_runs_deploy": t.get("in_final_bundle"),
            "deploy_script": (
                str(Path(t["deploy_bundle"]) / "deploy.sh") if t.get("deploy_bundle")
                else str(eval_dir / "final" / "tuning" / "deploy.sh")
            ),
        }
    return section


def _existing_report_path(eval_dir: Path) -> str:
    """Absolute path of the run's final report, or "" when none exists yet."""
    try:
        candidate = eval_dir / FINAL_REPORT_FILE
        return str(candidate) if candidate.is_file() else ""
    except OSError:
        return ""


def _format_optional_number(
    value: Any,
    *,
    digits: int = 2,
    suffix: str = "",
) -> str:
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "unavailable"


def _render_baseline_alignment_section(result: dict[str, Any]) -> str:
    """Render a deterministic, Setup-seed-first handoff report section."""
    basis = result.get("baseline_basis") or {}
    alignment = (
        result.get("handoff_alignment") or result.get("baseline_alignment") or {}
    )
    geak_baseline = _format_optional_number(
        basis.get("setup_baseline_tok_s") or basis.get("geak_measured_baseline_tok_s"),
        digits=3,
        suffix=" tok/s",
    )
    same_config_baseline = _format_optional_number(
        basis.get("orchestrator_best_tput_same_config"),
        digits=3,
        suffix=" tok/s",
    )
    same_config_divergence = _format_optional_number(
        basis.get("current_best_same_config_divergence_pct"),
        digits=2,
        suffix="%",
    )
    raw_baseline = _format_optional_number(
        basis.get("orchestrator_baseline_tok_s"), digits=3, suffix=" tok/s"
    )
    raw_divergence = _format_optional_number(
        basis.get("raw_session_baseline_divergence_pct"),
        digits=2,
        suffix="%",
    )
    threshold = _format_optional_number(
        alignment.get("warning_threshold_pct"), digits=1, suffix="%"
    )
    status = str(alignment.get("status") or "unavailable")
    identity = alignment.get("server_identity") or result.get("server_identity") or {}
    identity_status = str(identity.get("status") or "unavailable")
    identity_paths = identity.get("evidence_paths") or []
    # Each server GEAK launched itself, so a failing leg is visible, not only the aggregate.
    identity_legs = [
        f"  - `{leg.get('leg')}`: `{leg.get('status')}`"
        + (
            " — " + ", ".join(
                f"`{m.get('key')}` expected `{m.get('expected')}`, observed `{m.get('observed')}`"
                for m in leg.get("mismatches") or []
            )
            if leg.get("mismatches")
            else ""
        )
        for leg in identity.get("geak_launched") or []
    ]
    stack = result.get("serving_stack") or {}
    launcher = str(stack.get("launcher") or "unknown")
    recipe_aligned = bool(alignment.get("recipe_aligned_with_orchestrator", True))
    # "unavailable" alone reads as "GEAK failed to compute it". Say whose side
    # the gap is on when the orchestrator itself never verified the reference.
    reference_caveat = (
        [
            "",
            (
                "The same-config number above is missing because the upstream "
                "orchestrator shipped it `"
                f"{alignment.get('same_config_reference_status') or 'unverified'}"
                "` — it never re-measured GEAK's seed config, so there is no "
                "reference to diverge from. This is an upstream handoff gap, not "
                "a GEAK measurement failure, and nothing on the GEAK side can "
                "fill it in. Until it is verified, read `hot_geak_speedup` (not "
                "`hot_speedup`) for GEAK's own contribution: `hot_speedup` is "
                "measured against the raw session baseline and therefore still "
                "carries the orchestrator's own accepted-config gain."
            ),
        ]
        if status == "unavailable_reference_unverified"
        else []
    )
    recipe_caveat = (
        []
        if recipe_aligned
        else [
            "",
            (
                "The servers behind these numbers were launched by GEAK's own "
                "backend adapter, not by the upstream orchestrator's launch "
                "script. That script owns the platform kernel preset, "
                "`--trust-remote-code` and the gpu-memory-utilization default, so "
                "the two harnesses did not serve the same stack. Read the "
                "same-config divergence above as a launch-recipe difference, not "
                "as a measurement or hardware signal, and check "
                "`serving_stack.baseline.kernel_picks` for which kernels each "
                "side actually selected."
            ),
        ]
    )
    return "\n".join(
        [
            BASELINE_ALIGNMENT_BEGIN,
            "## Baseline alignment",
            "",
            "Primary same-config comparison (Setup seed):",
            "",
            f"- GEAK measured baseline: {geak_baseline} (Setup seed)",
            (
                "- Upstream current-best baseline on the same config: "
                f"{same_config_baseline}"
            ),
            f"- Same-config divergence: {same_config_divergence}",
            f"- Alignment status: `{status}` (warning threshold: ±{threshold})",
            f"- Observed server identity: `{identity_status}`",
            (
                "- Server identity evidence: "
                + (
                    ", ".join(f"`{path}`" for path in identity_paths)
                    if identity_paths
                    else "unavailable"
                )
            ),
            *(["- GEAK-launched servers:", *identity_legs] if identity_legs else []),
            f"- Server launch recipe: `{launcher}`",
            *reference_caveat,
            *recipe_caveat,
            "",
            "Raw-session audit comparison:",
            "",
            f"- Upstream raw-session baseline: {raw_baseline}",
            f"- Raw-session baseline divergence: {raw_divergence}",
            "",
            (
                "The raw-session baseline predates accepted upstream configuration "
                "changes and is not expected to match the GEAK baseline. Its "
                "divergence includes previously accepted configuration gains and "
                "is not a pure measurement-drift signal."
            ),
            BASELINE_ALIGNMENT_END,
        ]
    )


def _upsert_marked_markdown_section(
    text: str,
    section: str,
    *,
    begin_marker: str,
    end_marker: str,
) -> str:
    """Replace a generated section or insert it after the first H1."""
    begin = text.find(begin_marker)
    end = text.find(end_marker)
    if begin >= 0 and end >= begin:
        end += len(end_marker)
        return text[:begin] + section + text[end:]

    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.startswith("# "):
            return (
                "".join(lines[: index + 1])
                + "\n"
                + section
                + "\n\n"
                + "".join(lines[index + 1 :])
            )
    return section + "\n\n" + text


def _update_baseline_alignment_reports(result: dict[str, Any]) -> list[str]:
    """Idempotently add baseline alignment to every existing primary report."""
    section = _render_baseline_alignment_section(result)
    eval_dir = str(result.get("eval_dir") or "").strip()
    if not eval_dir:
        return []
    eval_root = Path(eval_dir).resolve(strict=False)

    candidates: list[Path] = []
    report_path = str(result.get("report_path") or "").strip()
    if report_path:
        report_candidate = Path(report_path)
        if not report_candidate.is_absolute():
            report_candidate = eval_root / report_candidate
        candidates.append(report_candidate)
    candidates.append(eval_root / "final_report.md")

    updated: list[str] = []
    seen: set[str] = set()
    for path in candidates:
        resolved_path = path.resolve(strict=False)
        try:
            resolved_path.relative_to(eval_root)
        except ValueError:
            continue
        key = str(resolved_path)
        if key in seen:
            continue
        seen.add(key)
        if not resolved_path.is_file():
            continue
        original = resolved_path.read_text(encoding="utf-8")
        rendered = _upsert_marked_markdown_section(
            original,
            section,
            begin_marker=BASELINE_ALIGNMENT_BEGIN,
            end_marker=BASELINE_ALIGNMENT_END,
        )
        if rendered != original:
            tmp = resolved_path.with_name(resolved_path.name + ".tmp")
            tmp.write_text(rendered, encoding="utf-8")
            os.replace(tmp, resolved_path)
        updated.append(str(resolved_path))
    return updated


# ---------------------------------------------------------------------------
# Handoff resilience: persist + disk-recover the workflow return.
#
# The workflow return (carrying eval_dir + accepted_kernels/config) is the ONE
# fragile link — it is scraped from the agent transcript. When that scrape
# fails the whole run was historically discarded as ``workflow_parse_error``
# even though the optimizer's artifacts (director_e2e_validation.json, final/
# bundle, +gain) are all on disk. These helpers (a) persist the parsed return
# next to the artifacts so a re-run/recovery never re-scrapes, and (b) rebuild
# it from the on-disk artifacts when the scrape failed. Both are GENERAL: no
# model/run-specific assumptions — they key only off the stable artifact
# layout the workflow always writes.
# ---------------------------------------------------------------------------
WORKFLOW_RETURN_FILE = "workflow_return.json"
KERNEL_JOURNEY_FILE = "kernel_journey.json"
FINAL_REPORT_FILE = "final_report.md"
# run_reaper.py's FENCE_FILE; its "stage" is the final-phase stage that took the GPUs.
FINAL_PHASE_FENCE_FILE = ".final_phase_fence"
FINAL_PHASE_STAGES = ("finalize", "validate")

# ---------------------------------------------------------------------------
# KB write-back, salvage path
#
# The workflow has its own KB writer (Module B, at the very end of
# e2e_workflow.js). It only runs if the workflow process gets that far, and
# for a stretch of runs on 20260821-22 it mostly did not: 6 of 9 measured runs
# ended in runner_error, _recover_workflow_return rebuilt a complete result
# from the artifacts on disk, result.json was written with a real speedup —
# and nothing was recorded. The next run on that deployment cold-started
# against a win that had already been measured on the same box.
#
# So the recovery path gets a writer too. Not a second policy: the DECISION of
# whether a result may be recorded lives once, in e2e_store.win_gate, and both
# writers ask for it with --require-win. The address comes from the file the
# warm-start read left behind (KB_IDENTITY_FILE), so the two writers cannot
# land on different pages.
#
# What this path knows that Module B does not is that its numbers may be
# provisional: a recovered_* result has no final Validate behind it, only the
# best accepted intermediate A/B. Such a record is still worth having — a
# reader sees every session on the page — but it must not become the champion
# on arithmetic alone (publish() compares scores and never consults
# `validated`), so it is written with --no-promote and marked unverified.
# ---------------------------------------------------------------------------
KB_IDENTITY_FILE = "kb_identity.json"   # spelled in e2e_workflow.js as KB_IDENTITY_BASENAME
KB_WRITE_FILE = "kb_write.json"         # Module B's receipt; its presence means "already written"
E2E_STORE_SCRIPT = E2E_DIR / "scripts" / "e2e_store.py"
KB_ENV_SCRIPT = E2E_DIR / "scripts" / "kb_env.sh"
# The salvage write runs on the way out, sometimes inside a SIGTERM flush that the outer runner is
# already counting down on. A KB call that hangs must not cost us the interface files, so it is
# bounded — and it runs AFTER result.json is on disk, never before.
KB_WRITE_TIMEOUT_S = int(os.environ.get("GEAK_E2E_KB_WRITE_TIMEOUT_S", "120") or 120)


def _kb_direction(wf: dict, ps_args: dict) -> str:
    """What this run DID, in e2e_workflow.js's vocabulary (see its kbDirection).

    Same three fragments, same order, same join — the string is a shortlist key on the KB page, so
    a second spelling of it would split one deployment's history into two. `fast`/`deep` never
    appear here: those are workflow modes, and this path is not the workflow.
    """
    accepted = wf.get("accepted_config") or {}
    changed_config = (
        str(accepted.get("flags") or "") != str(ps_args.get("initial_extra_server_args") or "")
        or str(accepted.get("env") or "") != str(ps_args.get("initial_extra_env") or "")
    )
    changed_kernels = bool(wf.get("accepted_kernels") or wf.get("accepted_heads"))
    return "+".join([f for f in ("config" if changed_config else "",
                                 "kernels" if changed_kernels else "") if f])


def _kb_write_back(eval_dir: Path, wf: dict, ps_args: dict) -> dict:
    """Record this run in the KB when the workflow died before doing it itself.

    Returns a small dict for result.json — always, never raises: a KB failure is a missed record,
    not a failed run, and the interface files are already on disk by the time we get here.
    """
    if str(os.environ.get("GEAK_E2E_KB_WRITE_BACK", "1")).strip().lower() in ("0", "false", "no"):
        return {"skipped": True, "why": "GEAK_E2E_KB_WRITE_BACK is off"}
    if (eval_dir / KB_WRITE_FILE).exists():
        return {"skipped": True, "why": "workflow already wrote (kb_write.json present)"}
    identity = _read_json(eval_dir / KB_IDENTITY_FILE)
    dims = (identity or {}).get("dims") or {}
    # No gfx, no address: kb/identity folds it to `unknown` and the record lands on a page no
    # reader of this deployment will ever look at. Better to record nothing than to record it there.
    if not dims.get("model") or not dims.get("gfx"):
        return {"skipped": True,
                "why": "no %s (warm start never ran, or ran before this build)" % KB_IDENTITY_FILE}
    if not (eval_dir / WORKFLOW_RETURN_FILE).exists():
        return {"skipped": True, "why": "no %s to write" % WORKFLOW_RETURN_FILE}

    flags: list[str] = []
    for key, value in dims.items():
        if value not in (None, ""):
            flags += ["--" + key, str(value)]
    plane = str((identity or {}).get("plane") or "remote")
    store = str((identity or {}).get("store") or "")
    if plane in ("local", "both") and store:
        flags += ["--store", store]
    elif plane in ("local", "both"):
        plane = "remote"   # a store-less local plane cannot be opened; the service still can
    flags += ["--plane", plane]

    # Provisional until proven otherwise. `recovered_from_disk` means the numbers came from the
    # artifacts rather than from a Validate leg that finished, so the record says so (unverified)
    # and declines to move the champion pointer.
    provisional = bool(wf.get("recovered_from_disk")) or \
        str(wf.get("validation_status") or "").startswith("recovered")
    if provisional:
        flags += ["--validated", "false", "--validation-basis", "unverified", "--no-promote"]

    cmd = [sys.executable, str(E2E_STORE_SCRIPT), "write", *flags,
           "--result", str(eval_dir / WORKFLOW_RETURN_FILE),
           "--direction", _kb_direction(wf, ps_args),
           "--measured-by", "run_e2e:salvage",
           "--require-win", "--apply"]
    # Sourced, not reimplemented: the token path and CA fallback list live in kb_env.sh, which
    # e2e_workflow.js sources too. `exec` so the timeout below kills python, not just the shell.
    shell = '. %s; exec "$@"' % shlex.quote(str(KB_ENV_SCRIPT))
    try:
        proc = subprocess.run(["bash", "-c", shell, "bash", *cmd],
                              capture_output=True, text=True, timeout=KB_WRITE_TIMEOUT_S,
                              cwd=str(GEAK_ROOT))
    except subprocess.TimeoutExpired:
        return {"ok": False, "why": "timed out after %ds" % KB_WRITE_TIMEOUT_S}
    except Exception as exc:
        return {"ok": False, "why": "%s: %s" % (type(exc).__name__, str(exc)[:160])}

    try:
        receipt = json.loads(proc.stdout)
    except Exception:
        return {"ok": False, "rc": proc.returncode,
                "why": (proc.stderr or proc.stdout or "no output from e2e_store write")[-400:]}
    receipt.setdefault("ok", proc.returncode == 0)
    receipt["measured_by"] = "run_e2e:salvage"
    receipt["provisional"] = provisional
    try:   # same receipt filename the workflow writes, so one reader finds either
        (eval_dir / KB_WRITE_FILE).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    except OSError:
        pass
    return receipt


TUNING_RESULT_FILE = "tuning/tuning_result.json"   # the role's return, persisted before it returns
TUNING_KB_WRITE_FILE = "tuning/kb_write_tuned.json"  # the orchestrator's receipt; presence == already filed
KERNEL_STORE_SCRIPT = GEAK_ROOT / "kernel_workflow" / "scripts" / "experience_store.py"


def _kb_write_tuned_ops(eval_dir: Path) -> dict:
    """File the tuning phase's proven tables when the workflow died before doing it itself.

    The orchestrator's own write-back (e2e_workflow.js, the `kernel-kb:write-tuned` step) runs after
    the tuning role returns. Under an outer runner that slices wall-clock — which is the normal case,
    not the exceptional one — a run can finish its A/B, prove engagement, and still be killed with the
    verdict only in the role's context. The measurement is complete and on disk; only the filing is
    missing. So the role persists its return to ``tuning/tuning_result.json`` and this reads it.

    Deliberately independent of the run's e2e outcome, exactly as the orchestrator's write is: a
    per-op tuned table is knowledge about that op, and a run whose end-to-end number went the wrong
    way for unrelated reasons has not unlearned it.

    Same gates as the orchestrator, per op: ``isolated_speedup > 1.0`` and ``engaged``, plus a phase
    gate of ``accepted``. Never raises — a missed record is not a failed run.
    """
    if str(os.environ.get("GEAK_E2E_KB_WRITE_BACK", "1")).strip().lower() in ("0", "false", "no"):
        return {"skipped": True, "why": "GEAK_E2E_KB_WRITE_BACK is off"}
    # The orchestrator got there first. Writing again would not overwrite — the store has no delete —
    # it would mint a second record with the same content signature, which the page counts as an
    # independent REPRODUCTION and which can promote a candidate on one measurement seen twice.
    if (eval_dir / TUNING_KB_WRITE_FILE).exists():
        return {"skipped": True, "why": "workflow already filed (%s present)" % TUNING_KB_WRITE_FILE}
    tuning = _read_json(eval_dir / TUNING_RESULT_FILE)
    if not tuning:
        return {"skipped": True, "why": "no %s (tuning never ran, or ran before this build)"
                                        % TUNING_RESULT_FILE}
    if str(tuning.get("gate") or "") != "accepted":
        return {"skipped": True, "why": "tuning gate is %r, not accepted" % (tuning.get("gate") or "")}

    dims = (_read_json(eval_dir / KB_IDENTITY_FILE) or {}).get("dims") or {}
    gfx = str(dims.get("gfx") or "")
    if not gfx:
        return {"skipped": True, "why": "no gfx: a tuned table is valid for exactly one arch"}

    ops = [o for o in (tuning.get("ops_tuned") or [])
           if isinstance(o, dict) and o.get("engaged") is True
           and _as_float(o.get("isolated_speedup")) > 1.0 and str(o.get("artifact") or "").strip()]
    if not ops:
        return {"skipped": True, "why": "no op cleared isolated_speedup>1.0 AND engaged"}

    identity = _read_json(eval_dir / KB_IDENTITY_FILE) or {}
    plane = str(identity.get("plane") or "remote")
    store = str(identity.get("store") or "")
    verb = "write-remote" if (plane != "local" and store) else "write"
    plane_flags = ["--plane", "both", "--store", store] if verb == "write-remote" else []

    rows = []
    for op in ops:
        name = str(op.get("op") or op.get("short_name") or "").strip()
        if not name:
            rows.append({"written": False, "reason": "unnamed op"})
            continue
        cmd = [sys.executable, str(KERNEL_STORE_SCRIPT), verb, *plane_flags,
               "--root", str(GEAK_ROOT / "kb_artifacts"),
               "--kernel-name", name,
               "--language", str(op.get("backend") or "tuned").strip(),
               "--gfx", gfx, "--kernel-class", "tuning",
               "--speedup", str(_as_float(op.get("isolated_speedup"))),
               "--carrier", "tuned_artifact", "--artifact", str(op.get("artifact")).strip(),
               "--tuner", str(op.get("tuner") or "").strip(),
               "--apply-env", str(tuning.get("apply_env") or ""),
               "--cache-invalidation", " && ".join(tuning.get("cache_invalidation") or []),
               "--metric-kind", "tuning_isolated",
               "--case-names", str(op.get("shapes") or "").replace(",", ";"),
               "--direction", "tuning-" + re.sub(
                   r"[^a-z0-9]+", "-", str(op.get("backend") or "op").strip().lower()),
               "--eval-dir", str(eval_dir)]
        # Recorded into `value.upstream`, never part of the key — same as the orchestrator's write,
        # and it has to stay the same or a salvaged op would be indistinguishable from an unlabelled
        # backlog entry and would outrank correctly-labelled ones on a mismatched-dtype read. Sourced
        # from the identity file the warm start already wrote, so this needs no new plumbing.
        # `dims` is the raw argv of the e2e read, so its keys are the FLAG spellings — hyphenated,
        # not underscored. Reading `framework_version` here would silently find nothing.
        for flag, value in (("--precision", dims.get("precision")),
                            ("--serving-framework", dims.get("framework")),
                            ("--serving-framework-version", dims.get("framework-version"))):
            if str(value or "").strip():
                cmd += [flag, str(value).strip()]
        if str(tuning.get("report_path") or "").strip():
            cmd += ["--report", str(tuning["report_path"]).strip()]
        shell = '. %s; exec "$@"' % shlex.quote(str(KB_ENV_SCRIPT))
        try:
            proc = subprocess.run(["bash", "-c", shell, "bash", *cmd], capture_output=True,
                                  text=True, timeout=KB_WRITE_TIMEOUT_S, cwd=str(GEAK_ROOT))
            rows.append(json.loads(proc.stdout))
        except subprocess.TimeoutExpired:
            rows.append({"written": False, "reason": "timed out after %ds" % KB_WRITE_TIMEOUT_S})
        except Exception as exc:
            rows.append({"written": False, "reason": "%s: %s" % (type(exc).__name__, str(exc)[:160])})

    receipt = {"ok": True, "measured_by": "run_e2e:salvage", "plane": plane, "verb": verb,
               "ops": len(ops), "written": sum(1 for r in rows if r.get("written")),
               "results": rows}
    try:
        path = eval_dir / TUNING_KB_WRITE_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    except OSError:
        pass
    return receipt


def _git_short_sha(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _discover_eval_dir(exp_root: Path) -> Path | None:
    """Find the workflow's eval_dir under ``exp_root`` without the scraped return.

    The workflow always creates ``<exp_root>/e2e_*`` and writes
    ``director_e2e_validation.json`` (Validate phase) / a ``final/`` bundle into
    it. Pick the most-recently-modified ``e2e_*`` dir that carries one of those
    completion markers; fall back to the newest ``e2e_*`` dir.

    A pinned ``GEAK_EVAL_DIR`` (set by main() from the single eval_dir
    map_args minted for this run) short-circuits the glob/guess: recovery then
    targets EXACTLY the dir this run used, never a sibling from another run.
    """
    pinned = os.environ.get("GEAK_EVAL_DIR", "").strip()
    if pinned:
        pinned_path = Path(pinned)
        try:
            pinned_path.resolve().relative_to(exp_root.resolve())
        except (OSError, ValueError):
            pass
        else:
            if pinned_path.is_dir():
                return pinned_path
    if not exp_root.is_dir():
        return None
    cands = sorted(
        (p for p in exp_root.glob("e2e_*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not cands:
        return None
    for p in cands:
        if (p / "director_e2e_validation.json").is_file() or (p / "final").is_dir():
            return p
    return cands[0]


def _enumerate_overlay_kernels(eval_dir: Path) -> list[str]:
    """Recover accepted authored-kernel names from the stable overlay layout.

    Each accepted authored kernel leaves an ``overlay/cand_<name>`` directory;
    this is a deterministic on-disk enumeration usable when the scraped return
    (the only structured ``accepted_kernels`` source) was lost.
    """
    names: list[str] = []
    for base in (eval_dir / "overlay", eval_dir / "final" / "overlay"):
        if not base.is_dir():
            continue
        for d in sorted(base.glob("cand_*")):
            if d.is_dir():
                name = d.name[len("cand_") :]
                if name and name not in names:
                    names.append(name)
    return names


def _checkpoint_digest(checkpoint: dict) -> str:
    """Digest canonical checkpoint JSON, excluding its self-referential digest."""
    payload = dict(checkpoint)
    payload.pop("checkpoint_sha256", None)
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _checkpoint_asset_path(eval_dir: Path, raw_path: object) -> Path | None:
    """Resolve an asset path only when it stays inside this eval directory."""
    if not isinstance(raw_path, str) or not raw_path:
        return None
    try:
        candidate = (eval_dir / raw_path).resolve()
        candidate.relative_to(eval_dir.resolve())
    except (OSError, ValueError):
        return None
    return candidate


def _checkpoint_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_e2e_checkpoint(
    checkpoint: dict, eval_dir: Path, allowed_levels: set[str]
) -> tuple[bool, str]:
    """Validate a recoverable schema-v2 E2E checkpoint without trusting paths.

    This is deliberately stricter than the legacy artifact readers: a checkpoint
    is the authoritative recovery contract, so a truncated write, a changed replay
    asset, or an ambiguous selected overlay must make the whole checkpoint ineligible.
    """
    if not isinstance(checkpoint, dict):
        return False, "checkpoint is not an object"
    if checkpoint.get("schema_version") != E2E_CHECKPOINT_SCHEMA_VERSION:
        return False, "unsupported schema_version"
    if checkpoint.get("checkpoint_type") != "e2e_validation":
        return False, "wrong checkpoint_type"
    if checkpoint.get("validation_level") not in allowed_levels:
        return False, "unexpected validation_level"
    if checkpoint.get("committed") is not True or checkpoint.get("gate") != "accepted":
        return False, "checkpoint is not a committed accepted result"
    if checkpoint.get("eval_dir") != str(eval_dir):
        return False, "eval_dir does not match recovery target"
    claimed_digest = checkpoint.get("checkpoint_sha256")
    if not isinstance(claimed_digest, str) or claimed_digest != _checkpoint_digest(
        checkpoint
    ):
        return False, "checkpoint_sha256 mismatch"
    parent = checkpoint.get("parent_checkpoint")
    if parent is not None:
        if not isinstance(parent, dict):
            return False, "invalid parent_checkpoint"
        parent_path = _checkpoint_asset_path(eval_dir, parent.get("path"))
        parent_digest = parent.get("checkpoint_sha256")
        parent_doc = _read_json(parent_path) if parent_path else {}
        if (
            parent_path is None
            or not isinstance(parent_digest, str)
            or not parent_doc
            or parent_doc.get("checkpoint_sha256") != parent_digest
            or _checkpoint_digest(parent_doc) != parent_digest
        ):
            return False, "parent checkpoint digest mismatch"

    baseline = _positive_finite_float(checkpoint.get("baseline_throughput_tok_s"))
    final = _positive_finite_float(checkpoint.get("final_throughput_tok_s"))
    speedup = _positive_finite_float(checkpoint.get("throughput_speedup"))
    if baseline <= 0.0 or final <= 0.0 or speedup <= 0.0:
        return False, "non-positive throughput fields"
    if final <= baseline:
        return False, "accepted checkpoint has no positive gain"
    if abs((final / baseline) - speedup) > SPEEDUP_SELF_CONSISTENCY_TOL:
        return False, "throughput_speedup does not match throughput pair"

    for key in (
        "baseline_config",
        "accepted_config",
        "measurement",
        "stack",
        "replay",
        "integrity",
    ):
        if not isinstance(checkpoint.get(key), dict):
            return False, f"missing {key}"
    for key in ("accepted_kernels", "accepted_heads"):
        if not isinstance(checkpoint.get(key), list):
            return False, f"missing {key}"
    measurement = checkpoint["measurement"]
    if not isinstance(measurement.get("workload"), dict):
        return False, "missing measurement.workload"
    if measurement.get("measurement_mode") not in {
        "isolated_server",
        "warm_server",
    }:
        return False, "unsupported measurement mode"
    if not isinstance(measurement.get("legs"), list) or not measurement["legs"]:
        return False, "missing measurement legs"
    acceptance = measurement.get("acceptance")
    if not isinstance(acceptance, dict):
        return False, "missing measurement.acceptance"
    if acceptance.get("gain_exceeds_noise") is not True:
        return False, "checkpoint gain did not exceed noise"
    if acceptance.get("correctness_passed") is not True:
        return False, "checkpoint correctness did not pass"

    slots: set[str] = set()
    for item in checkpoint["stack"].get("kernel_slots") or []:
        if not isinstance(item, dict) or item.get("selected") is not True:
            continue
        slot = item.get("kernel_slot")
        if not isinstance(slot, str) or not slot:
            return False, "selected kernel has no kernel_slot"
        if slot in slots:
            return False, "multiple selected candidates for one kernel_slot"
        slots.add(slot)

    assets = checkpoint["integrity"].get("checkpoint_assets")
    if not isinstance(assets, list):
        return False, "missing integrity.checkpoint_assets"
    for asset in assets:
        if not isinstance(asset, dict):
            return False, "invalid checkpoint asset"
        path = _checkpoint_asset_path(
            eval_dir, asset.get("snapshot") or asset.get("path")
        )
        digest = asset.get("sha256")
        if path is None or not path.is_file() or not isinstance(digest, str):
            return False, "missing checkpoint asset"
        if _checkpoint_file_sha256(path) != digest:
            return False, "checkpoint asset digest mismatch"
    return True, ""


def _checkpoint_path_value(value: object) -> str:
    """Read an optional path from schema-v2 path metadata."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        path = value.get("path") or value.get("snapshot")
        return str(path) if path else ""
    return ""


def _recover_e2e_validation_checkpoint(
    eval_dir: Path,
) -> dict | None:
    """Recover the highest-complete non-Director schema-v2 checkpoint."""
    tiers = (
        (Path("final") / E2E_CHECKPOINT_FILE, {"final_pair"}),
        (Path("overlay") / "accepted_stack" / E2E_CHECKPOINT_FILE, {"integrator"}),
        (Path("tuning") / E2E_CHECKPOINT_FILE, {"tuning_skillset"}),
        (Path("config") / E2E_CHECKPOINT_FILE, {"config_sweep"}),
    )
    for relative_path, levels in tiers:
        checkpoint_path = eval_dir / relative_path
        checkpoint = _read_json(checkpoint_path)
        valid, _reason = _valid_e2e_checkpoint(checkpoint, eval_dir, levels)
        if not valid:
            continue
        level = str(checkpoint["validation_level"])
        final_overlay = checkpoint.get("final_overlay")
        if isinstance(final_overlay, dict):
            final_overlay = _checkpoint_path_value(final_overlay)
        return {
            "eval_dir": str(eval_dir),
            "throughput_speedup": checkpoint["throughput_speedup"],
            "baseline_throughput_tok_s": checkpoint["baseline_throughput_tok_s"],
            "final_throughput_tok_s": checkpoint["final_throughput_tok_s"],
            "output_parity": (checkpoint["measurement"].get("correctness") or {}).get(
                "gate", "n/a"
            ),
            "validation_status": checkpoint.get("validation_status")
            or f"recovered_{level}",
            "final_overlay": final_overlay or "",
            "final_launch_script": _checkpoint_path_value(
                checkpoint.get("final_launch_script")
            ),
            "accepted_config": checkpoint["accepted_config"],
            "baseline_config": checkpoint["baseline_config"],
            "accepted_kernels": checkpoint["accepted_kernels"],
            "accepted_heads": checkpoint["accepted_heads"],
            "tuning_skillset": checkpoint.get("tuning_skillset"),
            "recovered_from_disk": True,
            "recovered_intermediate": level != "final_pair",
            "recovered_tuning_skillset": level == "tuning_skillset",
            "recovered_e2e_checkpoint_level": level,
            "recovery_evidence": {
                "checkpoint_path": str(relative_path),
                "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                "stack_after_digest": checkpoint["stack"].get("stack_after_digest"),
            },
        }
    return None


def _legacy_positive_number(doc: dict, *keys: str) -> float:
    """First positive finite number in a legacy, schema-drifting artifact."""
    for key in keys:
        value = _positive_finite_float(doc.get(key))
        if value > 0.0:
            return value
    return 0.0


def _legacy_manifest_env(manifest: dict) -> str:
    """Canonicalize the structured deploy environment for identity comparison."""
    env = manifest.get("extra_env")
    if isinstance(env, dict):
        return json.dumps(env, sort_keys=True, separators=(",", ":"))
    if isinstance(env, str):
        return env.strip()
    return ""


def _legacy_tuning_kernels(manifest: dict) -> list[dict]:
    """Recover tuning identity only from structured manifest fields."""
    kernels: list[dict] = []
    ops = manifest.get("ops_tuned") or manifest.get("operations") or []
    if isinstance(ops, list):
        for op in ops:
            if not isinstance(op, dict):
                continue
            kernel_id = str(op.get("kernel_id") or "").strip()
            kernel_slot = str(op.get("kernel_slot") or "").strip()
            if kernel_id and kernel_slot:
                kernels.append(
                    {
                        "short_name": kernel_id,
                        "kernel_id": kernel_id,
                        "kernel_slot": kernel_slot,
                        "backend": op.get("backend") or "geak",
                        "from_tuning_skillset": True,
                        "recovery_source": "legacy_manifest",
                        "provisional": True,
                    }
                )
    if kernels:
        return kernels
    # Data-table tuning predates ``ops_tuned``. An explicit config environment
    # key is still a stable machine-readable identity; do not inspect reports or
    # free-form log lines to manufacture one.
    env = manifest.get("extra_env")
    if not isinstance(env, dict):
        return kernels
    for key, value in sorted(env.items()):
        if not (
            isinstance(key, str)
            and key.startswith("AITER_CONFIG_")
            and isinstance(value, str)
            and value.strip()
        ):
            continue
        kernel_id = key.removeprefix("AITER_CONFIG_").lower()
        kernels.append(
            {
                "short_name": kernel_id,
                "kernel_id": kernel_id,
                "kernel_slot": f"aiter_config:{kernel_id}",
                "backend": "aiter",
                "from_tuning_skillset": True,
                "recovery_source": "legacy_manifest",
                "provisional": True,
            }
        )
    return kernels


def _tuning_recovery_overlay(eval_dir: Path, tuning: dict) -> str | None:
    """Return a live tuning overlay only when it belongs to this evaluation."""
    raw = str(tuning.get("apply_overlay") or "").strip()
    if not raw:
        return ""
    try:
        path = Path(raw)
        candidate = path.resolve() if path.is_absolute() else (eval_dir / path).resolve()
        candidate.relative_to(eval_dir.resolve())
    except (OSError, ValueError):
        return None
    return str(candidate) if candidate.is_dir() else None


def _write_tuning_recovery_launcher(eval_dir: Path) -> str:
    """Write the executable replay bridge for a data-only tuning deployment."""
    tuning_dir = eval_dir / "tuning"
    deploy_script = tuning_dir / "deploy" / "deploy.sh"
    bench_script = eval_dir / "bench_e2e.sh"
    launcher = tuning_dir / "recovery_launch.sh"
    if not deploy_script.is_file() or not bench_script.is_file():
        return ""
    content = """#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="${1:?expected Hyperloom output directory}"
export OUT_DIR
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
export GEAK_TUNING_ENV_OUT="$HERE/deploy/apply_env.sh"
bash "$HERE/deploy/deploy.sh"
if [[ -s "$GEAK_TUNING_ENV_OUT" ]]; then
  # shellcheck disable=SC1090
  source "$GEAK_TUNING_ENV_OUT"
fi
exec bash "$ROOT/bench_e2e.sh"
"""
    try:
        if not launcher.is_file() or launcher.read_text(encoding="utf-8") != content:
            launcher.write_text(content, encoding="utf-8")
            launcher.chmod(0o755)
        return str(launcher)
    except OSError:
        return ""


def _recovered_tuning_material(
    tuning: dict,
    eval_dir: Path,
    speedup: float,
    *,
    source: str,
) -> list[dict]:
    """Describe recovered tuning data as replay material without inventing code."""
    rows: list[dict] = []
    seen: set[str] = set()
    for op in tuning.get("ops_tuned") or []:
        if not isinstance(op, dict) or op.get("engaged") is not True:
            continue
        isolated = _positive_finite_float(op.get("isolated_speedup"))
        name = str(op.get("op") or "").strip()
        artifact = str(op.get("artifact") or "").strip()
        disposition = " ".join(
            str(op.get(key) or "")
            for key in ("op", "note", "status", "decision", "gate")
        )
        if (
            isolated <= 1.0
            or not name
            or re.search(r"\b(?:rejected|superseded|do not re-apply|do not apply)\b",
                         disposition, re.IGNORECASE)
        ):
            continue
        identity = artifact or name
        if identity in seen:
            continue
        seen.add(identity)
        rows.append(
            {
                "short_name": name,
                "op_kind": "tuning_data_deployment",
                "backend": op.get("backend") or "tuning_skillset",
                "artifact": artifact,
                "isolated": isolated,
                "e2e_delta_pct": round((speedup - 1.0) * 100.0, 4),
                "from_tuning_skillset": True,
                "recovery_source": source,
                "provisional": True,
            }
        )
    if rows:
        return rows
    return [
        {
            "short_name": "tuning_data_deployment",
            "op_kind": "tuning_data_deployment",
            "backend": "tuning_skillset",
            "artifact": str(eval_dir / "tuning" / "deploy"),
            "e2e_delta_pct": round((speedup - 1.0) * 100.0, 4),
            "from_tuning_skillset": True,
            "recovery_source": source,
            "provisional": True,
        }
    ]


def _tuning_recovery_return(
    eval_dir: Path,
    tuning: dict,
    *,
    pre: float,
    post: float,
    source: str,
    report_path: Path | None = None,
) -> dict | None:
    """Build a workflow-return-shaped provisional tuning recovery."""
    launcher = _write_tuning_recovery_launcher(eval_dir)
    overlay = _tuning_recovery_overlay(eval_dir, tuning)
    if not launcher or overlay is None:
        return None
    speedup = post / pre
    recovered_tuning = dict(tuning)
    recovered_tuning.update(
        {
            "enabled": True,
            "ran": True,
            "gate": "accepted",
            "pre_tune_throughput_tok_s": pre,
            "post_tune_throughput_tok_s": post,
            "tuning_speedup": speedup,
            "recovered": True,
            "recovery_source": source,
            "deploy_bundle": str(eval_dir / "tuning" / "deploy"),
        }
    )
    if report_path is not None:
        recovered_tuning["report_path"] = str(report_path)
    return {
        "eval_dir": str(eval_dir),
        "throughput_speedup": speedup,
        "baseline_throughput_tok_s": pre,
        "final_throughput_tok_s": post,
        "output_parity": tuning.get("correctness_gate") or "unknown",
        "final_overlay": overlay,
        "final_launch_script": launcher,
        "accepted_config": {
            "flags": str(tuning.get("apply_flags") or ""),
            "env": str(tuning.get("apply_env") or ""),
        },
        "accepted_kernels": _recovered_tuning_material(
            tuning, eval_dir, speedup, source=source
        ),
        "accepted_heads": [],
        "tuning_skillset": recovered_tuning,
        "validation_status": f"recovered_tuning_skillset_{source}",
        "recovered_from_disk": True,
        "recovered_intermediate": True,
        "recovered_tuning_source": source,
        "recovery_evidence": {
            "source": source,
            "source_path": (
                "tuning/tuning_result.json"
                if source == "tuning_result"
                else "tuning/tuning_report.md"
            ),
            "deploy_script": "tuning/deploy/deploy.sh",
            "pre_tune_throughput_tok_s": pre,
            "post_tune_throughput_tok_s": post,
            "tuning_speedup": speedup,
            "provisional": True,
        },
    }


def _recover_tuning_result(eval_dir: Path) -> dict | None:
    """Recover a formally accepted tuning skillset result without re-benchmarking."""
    source = eval_dir / "tuning" / "tuning_result.json"
    tuning = _read_json(source)
    if not tuning:
        return None
    pre = _positive_finite_float(tuning.get("pre_tune_throughput_tok_s"))
    post = _positive_finite_float(tuning.get("post_tune_throughput_tok_s"))
    claimed_speedup = _positive_finite_float(tuning.get("tuning_speedup"))
    actual_speedup = post / pre if pre > 0.0 else 0.0
    if not (
        tuning.get("ran") is True
        and str(tuning.get("gate") or "").lower() == "accepted"
        and tuning.get("engagement_verified") is True
        and tuning.get("ab_complete") is True
        and str(tuning.get("correctness_gate") or "").lower() != "fail"
        and pre > 0.0
        and post > pre
        and claimed_speedup > 1.0
        and math.isclose(
            claimed_speedup, actual_speedup, rel_tol=SPEEDUP_SELF_CONSISTENCY_TOL
        )
    ):
        return None
    return _tuning_recovery_return(
        eval_dir, tuning, pre=pre, post=post, source="tuning_result"
    )


_REPORT_ACCEPTED_GATE_RE = re.compile(
    r"(?im)^\s*(?:#+\s*(?:\d+\.\s*)?)?(?:\*\*)?\s*"
    r"(?:outcome|gate)\s*:\s*`?\s*accepted\b"
)
_REPORT_OUTCOME_PAIR_RE = re.compile(
    r"\(\s*([0-9]+(?:\.[0-9]+)?)\s*(?:→|->)\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*tok/s\s*\)",
    re.IGNORECASE,
)
_REPORT_LABELED_PAIR_RE = re.compile(
    r"\bpre\b[^=\n]{0,80}=\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s"
    r"[\s·,;|]*\bpost\b[^=\n]{0,80}=\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*tok/s",
    re.IGNORECASE,
)
_REPORT_SPEEDUP_RE = re.compile(
    r"\bspeedup\s*(?:=|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:x|×)",
    re.IGNORECASE,
)


def _recover_tuning_report(eval_dir: Path) -> dict | None:
    """Recover an accepted historical tuning report without scanning A/B legs."""
    report = eval_dir / "tuning" / "tuning_report.md"
    if not report.is_file():
        return None
    try:
        text = report.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not _REPORT_ACCEPTED_GATE_RE.search(text):
        return None
    pair = _REPORT_OUTCOME_PAIR_RE.search(text) or _REPORT_LABELED_PAIR_RE.search(text)
    if pair is None:
        return None
    pre = _positive_finite_float(pair.group(1))
    post = _positive_finite_float(pair.group(2))
    speedup = post / pre if pre > 0.0 else 0.0
    claimed = _REPORT_SPEEDUP_RE.search(text)
    if (
        pre <= 0.0
        or post <= pre
        or speedup <= 1.0
        or (
            claimed is not None
            and not math.isclose(
                _positive_finite_float(claimed.group(1)),
                speedup,
                rel_tol=SPEEDUP_SELF_CONSISTENCY_TOL,
            )
        )
    ):
        return None
    tuning = {
        "engagement_verified": True,
        "ab_complete": True,
        "correctness_gate": "unknown",
        "report_path": str(report),
    }
    return _tuning_recovery_return(
        eval_dir,
        tuning,
        pre=pre,
        post=post,
        source="markdown_report",
        report_path=report,
    )


def _legacy_tuning_summary_is_accepted(summary: dict) -> bool:
    """Validate the archived tuning A/B acceptance evidence conservatively."""
    if (
        str(
            summary.get("output_parity") or summary.get("correctness_gate") or ""
        ).lower()
        == "fail"
    ):
        return False
    legs = summary.get("legs")
    if not isinstance(legs, list) or not legs:
        return False
    arms: dict[str, list[dict]] = {"A": [], "B": []}
    for leg in legs:
        if not isinstance(leg, dict):
            return False
        arm = str(leg.get("arm") or "").upper()
        if arm not in arms or leg.get("usable") is not True:
            return False
        if str(leg.get("mode") or "") != "isolated_server":
            return False
        if _positive_finite_float(leg.get("tput")) <= 0.0:
            return False
        arms[arm].append(leg)
    if not arms["A"] or not arms["B"] or int(summary.get("n_pairs") or 0) < 1:
        return False
    if any(int(leg.get("hits") or 0) != 0 for leg in arms["A"]):
        return False
    if any(int(leg.get("hits") or 0) <= 0 for leg in arms["B"]):
        return False
    return (
        _legacy_positive_number(
            summary, "paired_mean_delta_pct", "median_pair_delta_pct", "delta_pct"
        )
        > 0.0
    )


def _legacy_bench_pair_value(path: Path) -> tuple[float, dict] | None:
    """Return a usable isolated-server benchmark's throughput and document."""
    doc = _read_json(path)
    if (
        doc.get("status") != "complete"
        or doc.get("usable_for_acceptance") is not True
        or doc.get("measurement_mode") != "isolated_server"
    ):
        return None
    throughput = _legacy_positive_number(
        doc,
        "throughput_tok_s_median",
        "output_throughput_tok_s_median",
        "observed_median",
    )
    return (throughput, doc) if throughput > 0.0 else None


def _legacy_log_marker_count(path: Path, marker: str) -> int:
    try:
        return path.read_text(encoding="utf-8", errors="replace").count(marker)
    except OSError:
        return -1


def _recover_verified_legacy_final_pair(eval_dir: Path, manifest: dict) -> dict | None:
    """Recover a corroborated historical final tuning pair, never a validated win."""
    summary = _read_json(eval_dir / "final" / "FINAL_SUMMARY.json")
    final_manifest = _read_json(eval_dir / "final" / "tuning" / "MANIFEST.json")
    tuned = _legacy_bench_pair_value(
        eval_dir / "final" / "bench" / "bench_summary.json"
    )
    control = _legacy_bench_pair_value(
        eval_dir / "final" / "bench_control" / "bench_summary.json"
    )
    if not summary or tuned is None or control is None:
        return None
    if (
        str(
            summary.get("output_parity") or summary.get("correctness_gate") or ""
        ).lower()
        == "fail"
    ):
        return None
    if final_manifest and _legacy_manifest_env(final_manifest) != _legacy_manifest_env(
        manifest
    ):
        return None
    final_tput, final_doc = tuned
    baseline, baseline_doc = control
    summary_final = _legacy_positive_number(summary, "final_bundle_tok_s")
    summary_baseline = _legacy_positive_number(
        summary, "drift_control_same_session_tok_s"
    )
    if (
        not math.isclose(final_tput, summary_final, rel_tol=0.005)
        or not math.isclose(baseline, summary_baseline, rel_tol=0.005)
        or final_tput <= baseline
    ):
        return None
    speedup = final_tput / baseline
    reported_speedup = _legacy_positive_number(summary, "paired_in_session_speedup")
    if (
        reported_speedup
        and abs(speedup - reported_speedup) > SPEEDUP_SELF_CONSISTENCY_TOL
    ):
        return None
    engagement = summary.get("tuning_engagement") or {}
    summary_tuned = int(((engagement.get("final_bundle") or {}).get("tuned_hits") or 0))
    summary_control = int(
        ((engagement.get("drift_control") or {}).get("tuned_hits") or 0)
    )
    tuned_hits = _legacy_log_marker_count(
        eval_dir / "final" / "bench" / "replica_001" / "attempt_1" / "server.log",
        "is tuned on cu_num",
    )
    control_hits = _legacy_log_marker_count(
        eval_dir
        / "final"
        / "bench_control"
        / "replica_001"
        / "attempt_1"
        / "server.log",
        "is tuned on cu_num",
    )
    if (
        tuned_hits <= 0
        or control_hits != 0
        or (tuned_hits, control_hits) != (summary_tuned, summary_control)
    ):
        return None
    if final_doc.get("effective_config_digest") != baseline_doc.get(
        "effective_config_digest"
    ):
        return None
    config = _read_json(eval_dir / "final" / "accepted_config.json")
    return {
        "baseline": baseline,
        "final": final_tput,
        "speedup": speedup,
        "ttft_ms": _legacy_positive_number(final_doc, "ttft_ms_median"),
        "tpot_ms": _legacy_positive_number(final_doc, "tpot_ms_median"),
        "accepted_config": {
            "flags": str(config.get("extra_server_args") or ""),
            "env": str(config.get("extra_env") or _legacy_manifest_env(manifest)),
        },
        "final_launch_script": str(eval_dir / "final" / "final_launch.sh"),
        "evidence": {
            "measurement": "verified_final_tuning_pair",
            "summary_path": "final/FINAL_SUMMARY.json",
            "tuned_bench_path": "final/bench/bench_summary.json",
            "control_bench_path": "final/bench_control/bench_summary.json",
            "tuned_hits": tuned_hits,
            "control_hits": control_hits,
            "pair_order": "tuned_then_control",
            "provisional_reason": "single replica and non-counterbalanced final pair",
        },
    }


def _legacy_tuning_raw_pair(eval_dir: Path) -> tuple[float, float] | None:
    """Rebuild a conservative tuning A/B from legacy per-leg summaries.

    Some historical tuning roles wrote ``pre[_N]/bench_summary.json`` and
    ``post[_N]/bench_summary.json`` but never emitted ``ab_summary.json``. A
    single pre/post comparison is restart noise, not recoverable acceptance
    evidence; require three matching isolated-server pairs with one effective
    config digest before considering this legacy format.
    """
    ab_dir = eval_dir / "tuning" / "ab"
    pairs: dict[str, dict[str, tuple[float, str]]] = {}
    for child in ab_dir.iterdir() if ab_dir.is_dir() else []:
        if not child.is_dir():
            continue
        match = re.fullmatch(r"(pre|post)_?(\d*)", child.name)
        if not match:
            continue
        summary = _read_json(child / "bench_summary.json")
        if (
            summary.get("usable_for_acceptance") is not True
            or summary.get("measurement_mode") != "isolated_server"
        ):
            continue
        throughput = _legacy_positive_number(
            summary, "throughput_tok_s_median", "output_throughput_tok_s_median"
        )
        digest = str(summary.get("effective_config_digest") or "")
        if throughput <= 0.0 or not digest:
            continue
        arm, index = match.groups()
        hits = _legacy_log_marker_count(
            child / "replica_001" / "attempt_1" / "server.log", "is tuned on cu_num"
        )
        if (arm == "pre" and hits != 0) or (arm == "post" and hits <= 0):
            continue
        pairs.setdefault(index or "1", {})[arm] = (throughput, digest)
    complete = [pair for pair in pairs.values() if {"pre", "post"} <= pair.keys()]
    if len(complete) < 3:
        return None
    digests = {value[1] for pair in complete for value in pair.values()}
    if len(digests) != 1:
        return None
    baseline = statistics.median(pair["pre"][0] for pair in complete)
    final = statistics.median(pair["post"][0] for pair in complete)
    return (baseline, final) if final > baseline * 1.01 else None


def _recover_tuning_legacy_composite(eval_dir: Path) -> dict | None:
    """Recover a pre-checkpoint tuning win as explicitly provisional evidence.

    Historical tuning runs wrote a complete interleaved A/B summary and a deploy
    manifest, but did not serialize the in-memory acceptance gate. Those artifacts
    are stronger than a no-gain synthesis, yet lack enough information to claim a
    Director-validated win. Keep the measured pair and deploy replay handle while
    refusing to fabricate kernel identity when the manifest does not provide it.
    """
    summary = _read_json(eval_dir / "tuning" / "ab" / "ab_summary.json")
    manifest = _read_json(eval_dir / "tuning" / "deploy" / "MANIFEST.json")
    deploy_script = eval_dir / "tuning" / "deploy" / "deploy.sh"
    if not manifest or not deploy_script.is_file():
        return None
    recovery_launcher = _write_tuning_recovery_launcher(eval_dir)
    if not recovery_launcher:
        return None
    baseline = final = 0.0
    evidence_source = "tuning/ab/ab_summary.json"
    if summary:
        if not _legacy_tuning_summary_is_accepted(summary):
            return None
        baseline = _legacy_positive_number(
            summary,
            "pre",
            "pre_median",
            "pre_median_tok_s",
            "baseline_throughput_tok_s",
        )
        final = _legacy_positive_number(
            summary,
            "post",
            "post_median",
            "post_median_tok_s",
            "final_throughput_tok_s",
        )
    else:
        raw_pair = _legacy_tuning_raw_pair(eval_dir)
        if raw_pair is not None:
            baseline, final = raw_pair
            evidence_source = "tuning/ab/{pre,post}*/bench_summary.json"
    if baseline <= 0.0 or final <= baseline:
        return None
    reported_delta = _legacy_positive_number(
        summary, "median_pair_delta_pct", "paired_mean_delta_pct", "delta_pct"
    )
    speedup = final / baseline
    if reported_delta and abs((speedup - 1.0) * 100.0 - reported_delta) > 5.0:
        return None

    accepted_kernels = _legacy_tuning_kernels(manifest)
    final_pair = _recover_verified_legacy_final_pair(eval_dir, manifest)
    accepted_config = {
        "flags": str(manifest.get("apply_flags") or ""),
        "env": str(manifest.get("apply_env") or _legacy_manifest_env(manifest)),
    }
    final_launch_script = recovery_launcher
    evidence = {
        "summary_path": evidence_source,
        "deploy_manifest_path": "tuning/deploy/MANIFEST.json",
        "original_gate": "not_persisted",
    }
    if final_pair is not None:
        baseline = final_pair["baseline"]
        final = final_pair["final"]
        speedup = final_pair["speedup"]
        accepted_config = final_pair["accepted_config"]
        final_launch_script = final_pair["final_launch_script"]
        evidence.update(final_pair["evidence"])
    if len(accepted_kernels) == 1:
        accepted_kernels[0]["e2e_delta_pct"] = (speedup - 1.0) * 100.0
    return {
        "eval_dir": str(eval_dir),
        "throughput_speedup": speedup,
        "baseline_throughput_tok_s": baseline,
        "final_throughput_tok_s": final,
        "output_parity": "unknown",
        "validation_status": "recovered_tuning_skillset_legacy_provisional",
        "final_overlay": "",
        "final_launch_script": final_launch_script,
        "accepted_config": accepted_config,
        "accepted_kernels": accepted_kernels,
        "accepted_heads": [],
        "tuning_skillset": {
            "enabled": True,
            "ran": True,
            "gate": "accepted_provisional",
            "pre_tune_throughput_tok_s": baseline,
            "post_tune_throughput_tok_s": final,
            "tuning_speedup": speedup,
            "deploy_bundle": str(deploy_script.parent),
            "deploy_verified": False,
            "original_gate": "not_persisted",
        },
        "recovered_from_disk": True,
        "recovered_intermediate": True,
        "recovered_tuning_legacy": True,
        "recovery_evidence": evidence,
    }


def _recover_without_verdict(eval_dir: Path) -> dict | None:
    """The salvage ladder for a run whose Director wrote no verdict (see _recover_workflow_return)."""
    checkpoint_win = _recover_e2e_validation_checkpoint(eval_dir)
    if checkpoint_win is not None:
        return checkpoint_win
    tuning_result_win = _recover_tuning_result(eval_dir)
    if tuning_result_win is not None:
        return tuning_result_win
    tuning_report_win = _recover_tuning_report(eval_dir)
    if tuning_report_win is not None:
        return tuning_report_win
    tuning_win = _recover_tuning_legacy_composite(eval_dir)
    if tuning_win is not None:
        return tuning_win
    win = _recover_best_intermediate_win(eval_dir)
    if win is not None:
        return win
    #   1b. no accepted kernel, but the sweep adopted a winning serving config
    #       (warm-start recall / ck_tune) — recover it as the final floor so a
    #       validated config gain is not flattened to the default baseline.
    cfg_win = _recover_accepted_config_win(eval_dir)
    if cfg_win is not None:
        return cfg_win
    return _recover_completed_no_gain(eval_dir)


VALIDATION_LEGS = ("base", "final")


def _finished_validation_legs(eval_dir: Path) -> tuple[dict, dict] | None:
    """Validate's base and final summaries when a trace replay finished both, else ``None``.

    Both must be complete, usable for acceptance, measured for validation, on one axis, and
    written after the latest final-phase fence, so a resumed run's earlier Validate does not
    count. Only a trace replay records ``warmup_protocol``, so a fixed-ISL/OSL run never qualifies.
    """
    paths = [eval_dir / "validation" / leg / "bench_summary.json" for leg in VALIDATION_LEGS]
    legs = [_read_json(path) for path in paths]
    for leg in legs:
        if not (leg.get("status") == "complete" and leg.get("usable_for_acceptance") is True
                and leg.get("measurement_purpose") == "validation" and leg.get("warmup_protocol")
                and _positive_finite_float(leg.get("throughput_tok_s_median")) > 0.0):
            return None
    base, final = legs
    if not base.get("metric_basis") or base.get("metric_basis") != final.get("metric_basis"):
        return None
    fence = eval_dir / FINAL_PHASE_FENCE_FILE
    try:
        fenced_at = fence.stat().st_mtime if fence.is_file() else 0.0
        if any(path.stat().st_mtime < fenced_at for path in paths):
            return None
    except OSError:
        return None
    return base, final


def _adopt_validation_legs(eval_dir: Path, recovered: dict | None) -> dict | None:
    """``recovered`` with a trace replay's finished Validate pair as its numbers.

    Validate measures a trace replay in canonical-window legs, so a run can be killed before the
    Director returns yet after ``validation/base`` and ``validation/final`` both finished: the
    same-session pair of the final stack, which outranks any number a salvage tier carries. The
    pair becomes the result, and normalize_result judges the KEEP rule on those two legs; the
    stack and its evidence stay the tier's. A no-gain salvage has no stack and is left alone.
    """
    if not recovered or recovered.get("recovered_no_gain"):
        return recovered
    legs = _finished_validation_legs(eval_dir)
    if legs is None:
        return recovered
    base, final = legs
    base_tput = _positive_finite_float(base.get("throughput_tok_s_median"))
    final_tput = _positive_finite_float(final.get("throughput_tok_s_median"))
    return {
        **recovered,
        "baseline_throughput_tok_s": base_tput,
        "final_throughput_tok_s": final_tput,
        "throughput_speedup": final_tput / base_tput,
        "ttft_ms": final.get("ttft_ms_median"),
        "tpot_ms": final.get("tpot_ms_median"),
        "validation_status": "recovered_validation_legs",
        "recovered_intermediate": False,
        "recovered_validation_legs": True,
        "recovery_evidence": {
            **(recovered.get("recovery_evidence") or {}),
            "validation_legs": [str(eval_dir / "validation" / leg / "bench_summary.json")
                                for leg in VALIDATION_LEGS],
            "salvage_validation_status": recovered.get("validation_status"),
        },
    }


def _recover_workflow_return(exp_root: Path) -> dict | None:
    """Rebuild the workflow return from on-disk artifacts (scrape-independent).

    Returns ``None`` when no completed eval_dir is discoverable (e.g. the run
    died before Validate, so there is genuinely nothing to keep). Otherwise
    returns a workflow-return-shaped dict good enough for
    :func:`normalize_result` (which itself reads most numbers from disk).
    """
    eval_dir = _discover_eval_dir(exp_root)
    if eval_dir is None:
        return None
    # Prefer the WORKFLOW's own canonical artifact (e2e_workflow.js persists its
    # schema-validated return to workflow_return.json as its final act; main()
    # also persists a successfully-scraped live return there). Trust it ONLY when
    # it is that authoritative artifact — i.e. it has NO recovery markers. A file
    # we previously wrote from our OWN best-effort disk recovery (recovered_*
    # flags) must be re-derived fresh here, otherwise a stale reconstruction would
    # permanently shadow later recovery improvements (e.g. newly-extracted latency).
    persisted = _read_json(eval_dir / WORKFLOW_RETURN_FILE)
    if persisted.get("eval_dir") and not any(
        persisted.get(k)
        for k in ("recovered_from_disk", "recovered_intermediate", "recovered_no_gain")
    ):
        return persisted
    validation = _read_json(eval_dir / "director_e2e_validation.json")
    if not validation:
        # No final Validate marker => the director never synthesized its json
        # (run killed mid-Validate, or torn down before it wrote). Recover in
        # priority order so a COMPLETED run is NEVER discarded as a parse error:
        #   1. a schema-v2 committed checkpoint,
        #   2. a formally accepted tuning_result.json,
        #   3. an accepted historical tuning report,
        #   4. legacy structured tuning evidence,
        #   5. the best gate==accepted intermediate win (a real measured gain),
        #   6. else, if a baseline was measured but nothing was accepted, a
        #      legitimate NO_GAIN run (the optimizer correctly did no harm).
        # A trace replay killed after Validate's base and final legs finished
        # then takes its numbers from those legs (_adopt_validation_legs).
        return _adopt_validation_legs(eval_dir, _recover_without_verdict(eval_dir))
    serving = validation.get("serving_config") or {}
    accepted_config = {
        "flags": serving.get("final_flags") or serving.get("baseline_flags") or "",
        "env": serving.get("final_env") or serving.get("baseline_env") or "",
    }

    # The director records throughput/speedup in NESTED blocks (the top-level
    # keys normalize_result would otherwise read don't exist here). Pull them
    # from the known blocks with general fallbacks; never fabricate.
    def _first(*vals: Any) -> Any:
        for v in vals:
            if isinstance(v, (int, float)) and v:
                return float(v)
        return None

    # The director schema has evolved across workflow versions. Read it
    # SCHEMA-ROBUSTLY so the recovered numbers (and the kernel_journey e2e
    # attribution below) survive a schema change:
    #   * current (VALIDATE_SCHEMA, flat): baseline_throughput_tok_s,
    #     director_verified_throughput_tok_s, throughput_speedup
    #   * 20260615-era (flat, different names): provided_baseline_throughput,
    #     final.median / drift_corrected_baseline.median, delta_pct_drift_corrected
    #   * earlier (nested blocks): vs_provided_baseline.*, base_block.*, etc.
    # Take the FIRST present (never fabricate). _nest() reads a nested median.
    def _nest(key: str) -> Any:
        v = validation.get(key)
        return v.get("median") if isinstance(v, dict) else None

    vs_base = validation.get("vs_provided_baseline") or {}
    arb = validation.get("arbitration") or {}
    drift = validation.get("drift_corrected_same_session") or {}
    final_block = validation.get("final_block") or {}
    base_block = validation.get("base_block") or {}
    baseline_tput = _first(
        validation.get("baseline_throughput_tok_s"),       # current flat
        validation.get("provided_baseline_throughput"),    # 20260615 flat
        _nest("drift_corrected_baseline"),
        vs_base.get("baseline_throughput_tok_s"),           # nested (legacy)
        base_block.get("warm_median_tok_s"),
    )
    final_tput = _first(
        validation.get("director_verified_throughput_tok_s"),  # current flat
        _nest("final"),                                        # 20260615 flat
        validation.get("claimed_throughput"),
        arb.get("director_verified_throughput_tok_s"),         # nested (legacy)
        vs_base.get("final_warm_median_tok_s"),
        final_block.get("warm_median_tok_s"),
    )
    speedup = _first(
        validation.get("throughput_speedup"),               # current + 20260615 flat
        vs_base.get("speedup"),
        drift.get("speedup_warm"),
    )
    if speedup is None and baseline_tput and final_tput:
        speedup = final_tput / baseline_tput
    overall_delta_pct = _first(
        validation.get("delta_pct_drift_corrected"),        # 20260615 flat
        vs_base.get("delta_pct"),
        drift.get("delta_pct_warm"),
    )
    if overall_delta_pct is None and speedup is not None:
        overall_delta_pct = (speedup - 1.0) * 100.0

    # accepted_kernels structured data only lived in the scraped return; recover
    # names from the overlay layout so the kernel_journey still names what landed.
    names = _enumerate_overlay_kernels(eval_dir)
    accepted_kernels = [
        {"short_name": n, "kind": "authored", "backend": "geak"} for n in names
    ]
    # Sound general attribution: when EXACTLY one kernel was accepted it is, by
    # definition, responsible for the whole measured e2e delta — credit it.
    # With >1 we cannot split, so leave per-kernel gain null (the headline gain
    # still folds via the geak section + cumulative_gain).
    if len(accepted_kernels) == 1 and overall_delta_pct is not None:
        accepted_kernels[0]["e2e_delta_pct"] = overall_delta_pct

    return {
        "eval_dir": str(eval_dir),
        "throughput_speedup": speedup,
        "baseline_throughput_tok_s": baseline_tput,
        "final_throughput_tok_s": final_tput,
        "output_parity": validation.get("output_parity"),
        "validation_status": validation.get("validation_status"),
        "final_overlay": validation.get("final_overlay"),
        "final_launch_script": validation.get("final_launch_script"),
        "accepted_config": accepted_config,
        "accepted_kernels": accepted_kernels,
        "accepted_heads": [],
        "recovered_from_disk": True,
    }


def _ir_get(ir: dict, *keys: str) -> Any:
    """Read a field from an ``integrate_result.json`` that may be FLAT or NESTED.

    The e2e_integrator writes the measured numbers in either shape across
    workflow versions:
      * FLAT (older / test fixtures): ``e2e_delta_pct``, ``e2e_throughput_tok_s``,
        ``ref_med``, ``cand_med``, ``apply_env``, ``apply_flags`` at top level.
      * NESTED (current integrator output): the numbers live under an ``e2e``
        block (``delta_pct``, ``cand_median_tok_s``, ``ref_median_tok_s``) and the
        config under an ``accepted_config`` block (``apply_env`` / ``apply_flags``).
    Reading both is what lets a real accepted win be recovered regardless of which
    shape the integrator emitted (a nested-only result used to read as 0 delta /
    0 tput and get silently skipped). Returns the first present non-None value.
    """
    sources: list[dict] = [ir]
    for sub in ("e2e", "accepted_config"):
        v = ir.get(sub)
        if isinstance(v, dict):
            sources.append(v)
    for k in keys:
        for src in sources:
            val = src.get(k)
            if val is not None:
                return val
    return None


def _ir_float(ir: dict, *keys: str) -> float:
    v = _ir_get(ir, *keys)
    try:
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _amdahl_ceiling_pct(pct_gpu_time: float, isolated: float) -> float:
    """Advisory e2e estimate from a GPU-time share and isolated speedup.

    Port of ``amdahlCeilingPct`` in e2e_workflow.js. ``inf`` when either input is
    missing, so an unknown profile never flags anything (fail-open).
    """
    share = max(0.0, min(1.0, (pct_gpu_time or 0.0) / 100.0))
    speedup = isolated if (isolated and isolated > 1.0) else 1.0
    if share <= 0.0 or speedup <= 1.0:
        return math.inf
    return (1.0 / (1.0 - share * (1.0 - 1.0 / speedup)) - 1.0) * 100.0


def _parity_is_soft(ir: dict) -> bool:
    """Accuracy-gated results can need review. Legacy unlabelled disk results
    are treated as soft because the workflow's accuracy_gate arg is unavailable.
    """
    kind = str(_ir_get(ir, "parity_kind") or "").strip().lower()
    if kind in ("byte_exact", "none"):
        return False
    return True


def _speedup_estimate(ir: dict) -> dict:
    """Mirror speedupEstimate: disjoint current-reference coverage, else head fallback."""
    isolated = _ir_float(ir, "isolated_speedup")
    pct = _ir_float(ir, "pct_gpu_time")
    fallback = {"pct_gpu_time": pct, "estimate_pct": _amdahl_ceiling_pct(pct, isolated),
                "source": "head_estimate"}
    coverage = ir.get("affected_gpu_time") or {}
    measured = ir.get("measurement_evidence") or {}
    if not isinstance(coverage, dict) or not isinstance(measured, dict):
        return fallback
    rows = coverage.get("kernels")
    if (not coverage.get("profile_path") or not measured.get("candidate_digest")
            or coverage.get("candidate_digest") != measured["candidate_digest"]
            or not measured.get("reference_digest")
            or not measured.get("workload_digest")
            or coverage.get("reference_digest") != measured["reference_digest"]
            or coverage.get("workload_digest") != measured["workload_digest"]
            or not isinstance(rows, list) or not rows):
        return fallback
    seen = {}
    pct, saved, uniform = 0.0, 0.0, False
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            return fallback
        share = row.get("pct_gpu_time")
        if (type(share) not in (int, float) or not math.isfinite(share)
                or not 0 <= share <= 100):
            return fallback
        signature = (share, row.get("isolated_speedup"), row.get("removed") is True)
        if row["id"] in seen:
            if seen[row["id"]] != signature:
                return fallback
            continue
        seen[row["id"]] = signature
        pct += share
        if row.get("removed") is True:
            saved += share / 100
        else:
            speedup = row.get("isolated_speedup")
            if type(speedup) not in (int, float) or not math.isfinite(speedup) or speedup <= 0:
                speedup, uniform = isolated, True
            if not math.isfinite(speedup) or speedup <= 0:
                return fallback
            saved += share / 100 * (1 - 1 / speedup)
    if not 0 < pct <= 100 + 1e-9:
        return fallback
    return {"pct_gpu_time": pct,
            "estimate_pct": math.inf if saved >= 1 else (1 / (1 - saved) - 1) * 100,
            "source": "coverage_uniform_estimate" if uniform else "coverage_per_path"}


def _confirmation_evidence_matches(ir: dict) -> bool:
    """A distinct pair with the same candidate, baseline and workload confirms a win."""
    review = ir.get("speedup_review") or {}
    if not isinstance(review, dict) or review.get("status") != "confirmed":
        return False
    before = review.get("original_measurement") or {}
    after = ir.get("measurement_evidence") or {}
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    paths = [before.get("ref_summary"), before.get("cand_summary"),
             after.get("ref_summary"), after.get("cand_summary")]
    if (not before.get("measurement_id") or not after.get("measurement_id")
            or before["measurement_id"] == after["measurement_id"]
            or not all(isinstance(p, str) and p for p in paths) or len(set(paths)) != 4
            or after.get("fresh_pair") is not True or after.get("configs_matched") is not True
            or after.get("workload_matched") is not True):
        return False
    for key in ("ref_replicas", "cand_replicas"):
        value = after.get(key)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 2 or value != int(value)):
            return False
    # protocol_digest is newer than the other identities: older evidence may omit it on both sides.
    if ((before.get("protocol_digest") or after.get("protocol_digest"))
            and before.get("protocol_digest") != after.get("protocol_digest")):
        return False
    return all(isinstance(before.get(key), str) and before[key] and before[key] == after.get(key)
               for key in ("candidate_digest", "reference_digest", "workload_digest"))


def _confirmed_speedup(ir: dict) -> bool:
    return (ir.get("gate") == "accepted" and ir.get("ab_complete") is True
            and ir.get("output_parity") == "pass" and ir.get("parity_kind") in ("accuracy", "byte_exact")
            and _confirmation_evidence_matches(ir))


def _speedup_needs_review(ir: dict, delta_pct: float, ceiling_pct: float) -> bool:
    """Review trigger only; independently confirmed gains can exceed it."""
    if not _parity_is_soft(ir) or not math.isfinite(ceiling_pct):
        return False
    return delta_pct > ceiling_pct * (1.0 + IMPLAUSIBLE_SPEEDUP_MARGIN) + 1e-9


def _integrate_candidates(eval_dir: Path) -> list[dict]:
    """Every integrate A/B on disk, normalized and judged.

    Each entry keeps the candidate's OWN paired legs (``ref_med`` / ``cand_med``)
    separate from ``e2e_throughput_tok_s``, which is not this candidate's
    measurement at all: the workflow uses it as the running stack throughput
    (``curTput``) and carries the previous value forward on a reject. Mixing the
    two — a cumulative numerator over a local denominator — describes no A/B
    that was ever run.

    Eligibility mirrors what the live workflow requires before it banks a
    candidate (``integAccepted`` + the parity check), so a candidate the live
    path would refuse cannot slip in through recovery.
    """
    records: list[dict] = []
    seen: set[str] = set()
    for base in (eval_dir / "overlay", eval_dir / "final" / "overlay"):
        if not base.is_dir():
            continue
        # The workflow checkpoint records the final reviewed result, after the agent's raw A/B.
        # Match the immutable original measurement ID before applying it to a disk candidate.
        reviewed = {}
        for checkpoint in sorted(base.glob("candidate_*/e2e_validation.json")):
            result = (_read_json(checkpoint) or {}).get("integration_result") or {}
            if not isinstance(result, dict):
                continue
            review = result.get("speedup_review") or {}
            if not isinstance(review, dict):
                continue
            original = review.get("original_measurement") or {}
            if isinstance(original, dict) and isinstance(original.get("measurement_id"), str):
                reviewed[original["measurement_id"]] = result
        for cand in sorted(base.glob("cand_*")):
            if cand.name in seen:
                continue
            ir = _read_json(cand / "integrate_result.json")
            if not ir:
                continue
            original = ir.get("measurement_evidence") or {}
            if not isinstance(original, dict):
                original = {}
            result = reviewed.get(original.get("measurement_id"))
            if result and (result["speedup_review"].get("original_measurement") == original):
                ir = {**ir, **result}
            seen.add(cand.name)
            gate = str(ir.get("gate") or "")
            delta_pct = _ir_float(ir, "e2e_delta_pct", "delta_pct")
            estimate = _speedup_estimate(ir)
            ceiling_pct = estimate["estimate_pct"]
            needs_review = _speedup_needs_review(ir, delta_pct, ceiling_pct)
            review = ir.get("speedup_review") or {}
            if not isinstance(review, dict):
                review = {}
            # 'pending' is only ever the integrator's own flag, which the live workflow ignores
            # (reviewSpeedup): the estimate alone decides whether a gain awaits confirmation.
            review_pending = (review.get("status") in ("inconclusive", "rejected")
                              or (needs_review and not _confirmed_speedup(ir)))
            parity = str(ir.get("output_parity") or "")
            separated = ir.get("separated")
            if separated is None:
                separated = (ir.get("pooled_all_repeats") or {}).get("separated")
            if separated is None:
                separated = _ir_get(ir, "non_overlapping")
            records.append({
                "dir": cand,
                "ir": ir,
                "short_name": str(ir.get("short_name") or cand.name[len("cand_"):]),
                "gate": gate,
                "delta_pct": delta_pct,
                "ref_med": _ir_float(ir, "ref_med", "ref_median_tok_s"),
                "cand_med": _ir_float(ir, "cand_med", "cand_median_tok_s"),
                "stack_tput": _ir_float(ir, "e2e_throughput_tok_s"),
                "amdahl_ceiling_pct": (
                    round(ceiling_pct, 3) if math.isfinite(ceiling_pct) else None
                ),
                "speedup_estimate": {**estimate, "estimate_pct": (
                    ceiling_pct if math.isfinite(ceiling_pct) else None)},
                "speedup_review_pending": review_pending,
                "output_parity": parity or None,
                "separated": separated,
                # winner_kind in {"env","config","flags"} => config-only.
                "is_kernel": _ir_get(ir, "winner_kind") not in ("env", "config", "flags"),
                "eligible": (
                    gate in ("accepted", "stack")
                    and delta_pct > 0.0
                    and parity != "fail"
                    and ir.get("ab_complete") is not False
                    and not review_pending
                ),
            })
    return records


def _recover_accepted_serving_config(eval_dir: Path) -> dict | None:
    """Recover the SERVING CONFIG the sweep accepted, from ``config/sweep_results.json``.

    The config sweep (warm-start KB recall + ck_tune) writes its winning serving
    config here — ``accepted_flags`` / ``accepted_env`` / ``best_throughput_tok_s``
    measured against ``baseline.throughput_tok_s_median`` — and an adopted config
    stays live in CURRENT_FLAGS/CURRENT_ENV for the rest of the run (the whole
    pipeline compounds ON TOP of it). Neither :func:`_recover_best_intermediate_win`
    (reads ``overlay/<cand>/integrate_result.json``) nor
    :func:`_recover_completed_no_gain` (reads ``baseline/`` only) looks here, so a
    run that crashed after adopting a config used to be recovered as if the config
    never happened — the default baseline was reported and a validated recall gain
    (e.g. a +65% warm-start config) was silently discarded.

    Returns ``None`` when there is no sweep file, no measured numbers, or the
    accepted config does not actually differ from / beat the baseline (beyond the
    sweep's own noise band). Otherwise a compact dict the recovery tiers fold in.
    """
    sweep = _read_json(eval_dir / "config" / "sweep_results.json")
    if not sweep:
        return None
    base = sweep.get("baseline") or {}
    try:
        best_tput = float(sweep.get("best_throughput_tok_s"))
    except (TypeError, ValueError):
        return None
    if best_tput <= 0.0:
        return None
    try:
        sweep_speedup = float(sweep.get("throughput_speedup_vs_baseline"))
    except (TypeError, ValueError):
        sweep_speedup = 0.0
    # The sweep's own baseline median is the denominator when present, but several
    # runs record it as null in this block (only best + speedup survive). Derive it
    # from the sweep's own speedup, then fall back to the run's measured default
    # baseline — otherwise a real config win (mixtral +6.97%, qwen27b +17.56%) is
    # missed just because this one field was null.
    baseline_tput = 0.0
    for v in (base.get("throughput_tok_s_median"),
              base.get("output_throughput_tok_s_median")):
        try:
            baseline_tput = float(v)
        except (TypeError, ValueError):
            continue
        if baseline_tput > 0.0:
            break
    if baseline_tput <= 0.0 and sweep_speedup > 1.0:
        baseline_tput = best_tput / sweep_speedup
    if baseline_tput <= 0.0:
        official = _read_json(eval_dir / "baseline" / "baseline_official.json")
        summary = _read_json(eval_dir / "baseline" / "bench_summary.json")
        for v in (official.get("baseline_throughput_tok_s"),
                  official.get("plateau_median_tok_s"),
                  summary.get("output_throughput_tok_s_median"),
                  summary.get("throughput_tok_s_median")):
            try:
                baseline_tput = float(v)
            except (TypeError, ValueError):
                continue
            if baseline_tput > 0.0:
                break
    if baseline_tput <= 0.0:
        return None
    flags = str(sweep.get("accepted_flags") or "").strip()
    env = str(sweep.get("accepted_env") or "").strip()
    base_flags = str(base.get("flags") or "").strip()
    base_env = str(base.get("env") or "").strip()
    # A sweep that kept nothing writes the baseline config back as "accepted" — that
    # is a genuine no-gain, not a config win. Require a real config change AND a real
    # gain past the sweep's own acceptance band before crediting it.
    changed = (flags and flags != base_flags) or (env and env != base_env)
    band = float(sweep.get("noise_band_pct") or 0.5)
    if not changed or best_tput <= baseline_tput * (1.0 + band / 100.0):
        return None
    speedup = sweep_speedup if sweep_speedup > 1.0 else best_tput / baseline_tput
    return {
        "flags": flags, "env": env, "baseline_tput": baseline_tput,
        "best_tput": best_tput, "speedup": speedup, "band_pct": band,
    }


def _recover_accepted_config_win(eval_dir: Path) -> dict | None:
    """Config-only recovery tier: the sweep adopted a winning serving config but no
    kernel/head integrate A/B was accepted before the crash.

    Sits between :func:`_recover_best_intermediate_win` (a kernel win, which folds
    the config in itself) and :func:`_recover_completed_no_gain` (nothing accepted
    at all). Reports the adopted config as the final floor — the served path really
    was running it when the run died — so the validated recall/sweep gain survives a
    mid-run crash instead of being flattened to the default baseline.
    """
    cfg = _recover_accepted_serving_config(eval_dir)
    if cfg is None:
        return None
    return {
        "eval_dir": str(eval_dir),
        "throughput_speedup": cfg["speedup"],
        "baseline_throughput_tok_s": cfg["baseline_tput"],
        "final_throughput_tok_s": cfg["best_tput"],
        "output_parity": "n/a",
        "validation_status": "recovered_intermediate",
        # Config-only win: applied through env/flags, so there is no overlay bundle.
        "final_overlay": "",
        "final_launch_script": "",
        "accepted_config": {"flags": cfg["flags"], "env": cfg["env"]},
        "accepted_kernels": [],
        "accepted_heads": [],
        "recovered_from_disk": True,
        "recovered_intermediate": True,
        "recovered_config_only": True,
    }


def _recover_best_intermediate_win(eval_dir: Path) -> dict | None:
    """Salvage the best accepted intermediate win when the run died BEFORE Validate.

    The whole-pipeline workflow records each accepted config/kernel integrate as
    ``overlay/<cand>/integrate_result.json`` with a measured e2e delta + gate.
    When no ``director_e2e_validation.json`` exists (the run was killed
    mid-pipeline), salvage the best one so a real, parity-checked win is NEVER
    silently discarded.

    Selection follows the integrator's own vocabulary and its own numbers:

    * ``accepted`` outranks ``stack``. The integrator writes ``stack`` to mean
      "non-negative, engaged, parity-safe — carry it forward to compound, but it
      is NOT a standalone win and the Director decides the headline". Promoting
      one as the headline says the opposite of what the gate says, so a
      stack-only salvage is returned flagged as provisional.
    * Rank by each candidate's own ``e2e_delta_pct``, not by absolute
      throughput. Every candidate was measured against its own reference leg at
      its own point in the session, so absolute values are not comparable
      across candidates — ranking by them preferentially picks whichever
      candidate happened to draw the slowest reference, which is a property of
      the box, not of the kernel.
    * Report the winner's own two legs as the pair. See
      :func:`_integrate_candidates` for why ``e2e_throughput_tok_s`` is not one
      of them.

    Schema-robust: the integrator's integrate_result.json may carry the numbers
    flat or nested under ``e2e`` / ``accepted_config`` (see :func:`_ir_get`); both
    are read. Returns a workflow-return-shaped dict (status derived later by
    :func:`normalize_result`) or ``None`` when nothing acceptable is on disk.
    """
    candidates = _integrate_candidates(eval_dir)
    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        return None
    # Candidates sharing a short_name are competing IMPLEMENTATIONS of one kernel
    # — the workflow benches several backends per op and banks at most one — not
    # stacked changes. Collapse them so the run is credited with distinct
    # kernels rather than with one kernel once per backend attempted.
    by_name: dict[str, dict] = {}
    for cand in eligible:
        incumbent = by_name.get(cand["short_name"])
        if incumbent is None or cand["delta_pct"] > incumbent["delta_pct"]:
            by_name[cand["short_name"]] = cand
    banked = sorted(by_name.values(), key=lambda c: -c["delta_pct"])
    accepted = [c for c in banked if c["gate"] == "accepted"]
    stack_only = not accepted
    best = max(
        accepted or banked,
        key=lambda c: (c["delta_pct"], c["cand_med"] or c["stack_tput"]),
    )

    ir = best["ir"]
    delta_pct = best["delta_pct"]
    if best["cand_med"] > 0.0 and best["ref_med"] > 0.0:
        final_tput, ref_med = best["cand_med"], best["ref_med"]
    else:
        # Only the cumulative stack number survived. Pair it with the
        # denominator its own delta implies rather than with a reference leg
        # from a different comparison.
        final_tput = best["cand_med"] or best["stack_tput"]
        ref_med = final_tput / (1.0 + delta_pct / 100.0)
    speedup = (final_tput / ref_med) if ref_med > 0 else (1.0 + delta_pct / 100.0)
    # A win recovered from an intermediate A/B never reached Finalize, so there is
    # no ``final/overlay`` bundle — but the code that produced the win is on disk
    # in the candidate's own overlay, and the integrator names it in
    # ``accepted_overlay`` (which for a stacked gate points at the base of the
    # stack, not at this candidate). Carrying it forward is the difference between
    # a reusable win and a number the caller cannot reproduce. Re-root by name
    # under this eval_dir when the recorded path no longer resolves (the run was
    # archived or moved), and fall back to the winning candidate's own directory.
    overlay_out = ""
    recorded_overlay = str(_ir_get(ir, "accepted_overlay") or "").strip()
    for cand_path in (
        Path(recorded_overlay) if recorded_overlay else None,
        (eval_dir / "overlay" / Path(recorded_overlay).name) if recorded_overlay else None,
        best["dir"],
    ):
        if cand_path is not None and _overlay_has_loadable_code(cand_path):
            overlay_out = str(cand_path)
            break
    # The deployed overlay is the STACK, so every eligible candidate is credited,
    # not just the one whose pair became the headline. Reporting one of several
    # stacked kernels loses both the attribution and the fact that more than one
    # change is live.
    accepted_kernels = [
        {"short_name": c["short_name"], "kind": "authored", "backend": "geak",
         "e2e_delta_pct": c["delta_pct"], "gate": c["gate"],
         "headline": c is best}
        for c in banked if c["is_kernel"] and c["short_name"]
    ]
    # Same reasoning for env/flags: a config win banked before a later kernel win
    # is still live on the server, and dropping it makes every downstream reuse
    # relaunch an UN-optimized server. The integrator emits these under either
    # ``apply_*`` (flat/nested-e2e schema) or ``accepted_*`` (summary schema).
    flags: list[str] = []
    env: list[str] = []
    for c in banked:
        for value, sink in (
            (str(_ir_get(c["ir"], "apply_flags", "accepted_flags") or ""), flags),
            (str(_ir_get(c["ir"], "apply_env", "accepted_env") or ""), env),
        ):
            if value and value not in sink:
                sink.append(value)
    # Fold in the sweep-adopted serving config (config/sweep_results.json). It was
    # live on the server this kernel A/B ran against, so (a) its flags/env belong in
    # accepted_config for a reproducible relaunch, and (b) when the kernel's own
    # reference leg was measured ON that config (ref_med at/above the config-applied
    # throughput), the honest speedup DENOMINATOR is the DEFAULT baseline, not the
    # config-applied ref — otherwise the config's own gain is dropped from the
    # headline and the stack (config ⊕ kernel) is under-credited (the DeepSeek /
    # gpt-oss recovered_intermediate case). Re-base only when the ref leg is truly at
    # the config-applied level, so a kernel A/B run against the raw baseline is never
    # double-counted.
    baseline_out, speedup_out, config_restacked = ref_med, speedup, False
    cfg = _recover_accepted_serving_config(eval_dir)
    if cfg is not None:
        for value, sink in ((cfg["flags"], flags), (cfg["env"], env)):
            if value and value not in sink:
                sink.append(value)
        # The kernel A/B ran on the config-applied server when its reference leg
        # sits on the config-applied SIDE of the gap between the default baseline
        # and the config-applied throughput. The midpoint test is robust to ~1%
        # measurement drift (the DeepSeek case: ref leg 1481.9 vs config-applied
        # 1497) while still refusing to re-base a kernel A/B that ran against the
        # RAW baseline (which lands near cfg baseline, far below the midpoint) —
        # re-basing that would double-count the config gain.
        midpoint = (cfg["baseline_tput"] + cfg["best_tput"]) / 2.0
        if ref_med >= midpoint and cfg["baseline_tput"] < ref_med:
            baseline_out = cfg["baseline_tput"]
            speedup_out = final_tput / cfg["baseline_tput"]
            config_restacked = True
    return {
        "eval_dir": str(eval_dir),
        "throughput_speedup": speedup_out,
        "baseline_throughput_tok_s": baseline_out,
        "final_throughput_tok_s": final_tput,
        "config_restacked_over_default": config_restacked or None,
        "output_parity": ir.get("output_parity"),
        "validation_status": "recovered_intermediate",
        # Latency from the candidate (accepted) A/B leg when the integrator recorded
        # it (flat or nested) — so result.json carries real ttft/tpot even without a
        # final Validate bench. None when absent (never fabricated).
        "ttft_ms": _ir_get(ir, "ttft_ms_cand", "ttft_ms_median", "cand_ttft_ms"),
        "tpot_ms": _ir_get(ir, "tpot_ms_cand", "tpot_ms_median", "cand_tpot_ms"),
        # The accepted candidate's overlay, or "" for a config-only win (applied
        # through env/flags, so there is no overlay to hand back).
        "final_overlay": overlay_out,
        "final_launch_script": "",
        "accepted_config": {"flags": " ".join(flags), "env": " ".join(env)},
        "accepted_kernels": accepted_kernels,
        "accepted_heads": [],
        "recovered_from_disk": True,
        "recovered_intermediate": True,
        # Its ref/ and cand/ legs carry the guards a KEEP rule reads (_recovered_pair_legs).
        "recovered_pair_dir": str(best["dir"]),
        # No candidate cleared the integrator's own bar for a standalone win.
        "recovered_stack_provisional": stack_only or None,
        # How the headline was chosen, so picking a maximum out of N noisy
        # candidates is visible rather than implicit.
        "recovery_evidence": {
            "candidates_considered": len(candidates),
            "candidates_eligible": len(eligible),
            "distinct_kernels_banked": len(banked),
            "selected": best["short_name"],
            "selected_gate": best["gate"],
            "selection_basis": "max_e2e_delta_pct",
            "amdahl_ceiling_pct": best["amdahl_ceiling_pct"],
            "delta_over_amdahl_ceiling": (
                round(delta_pct / best["amdahl_ceiling_pct"], 2)
                if best["amdahl_ceiling_pct"] else None
            ),
            "distributions_separated": best["separated"],
            "stack_only": stack_only or None,
            "speedup_estimate": best["speedup_estimate"],
            "awaiting_speedup_review": [
                c["short_name"] for c in candidates if c["speedup_review_pending"]
            ] or None,
        },
    }


def _recover_completed_no_gain(eval_dir: Path) -> dict | None:
    """Synthesize a NO_GAIN return when a baseline was measured but nothing won.

    A run that measured a baseline and then REJECTED / failed to e2e-accept
    every candidate (e.g. the live op is already SOTA, or every integrate A/B
    was cut off) is a LEGITIMATE ``no_gain`` outcome — the optimizer correctly
    did no harm — NOT a runner error. The earlier recovery tiers only handle a
    present ``director_e2e_validation.json`` or a ``gate==accepted`` intermediate,
    so a clean no-win run used to fall through to ``None`` and get misreported as
    ``workflow_parse_error`` even though every artifact (measured baseline, final
    bundle, report) is on disk. This recovers the authoritative baseline so
    result.json reports ``no_gain`` instead.

    With NO accepted change the served path is unchanged, so final == baseline by
    construction (do-no-harm); speedup 1.0 -> :func:`normalize_result` => no_gain.
    Returns ``None`` when no baseline throughput was ever measured (the run
    genuinely produced nothing to keep), or when the Finalize bundle
    (``final/final_launch.sh``) is missing: a run cut off mid-optimization also has
    a measured baseline, and reporting it as no_gain tells the caller GEAK finished
    and found nothing. ``None`` surfaces the run's classified error instead.

    This is the LAST recovery tier: :func:`_recover_workflow_return` reaches it only
    after ruling out an accepted kernel win AND an adopted serving config
    (:func:`_recover_accepted_config_win`), so "nothing accepted" is really true
    here — the default baseline is the correct floor.
    """
    official = _read_json(eval_dir / "baseline" / "baseline_official.json")
    summary = _read_json(eval_dir / "baseline" / "bench_summary.json")
    # bench_summarize.py writes the selected metric basis (output, total or an
    # interactivity axis) to throughput_tok_s_median; output_throughput_tok_s_median
    # is an alias it fills only on the output axis, so an AgentX baseline has it null.
    baseline_tput = (
        official.get("baseline_throughput_tok_s")
        or official.get("plateau_median_tok_s")
        or summary.get("throughput_tok_s_median")
        or summary.get("output_throughput_tok_s_median")
    )
    if not baseline_tput:
        return None
    try:
        baseline_tput = float(baseline_tput)
    except (TypeError, ValueError):
        return None
    if not (eval_dir / "final" / "final_launch.sh").is_file():
        return None
    return {
        "eval_dir": str(eval_dir),
        "throughput_speedup": 1.0,
        "baseline_throughput_tok_s": baseline_tput,
        # No accepted overlay/config => served path unchanged => final == baseline.
        "final_throughput_tok_s": baseline_tput,
        "output_parity": "n/a",
        "validation_status": "recovered_no_gain",
        "final_overlay": "",
        "final_launch_script": "",
        "accepted_config": {
            "flags": str(official.get("server_flags") or ""),
            "env": str(official.get("server_env") or ""),
        },
        "accepted_kernels": [],
        "accepted_heads": [],
        "recovered_from_disk": True,
        "recovered_no_gain": True,
    }


def _phase_reached(eval_dir: str | Path | None) -> str:
    """The furthest workflow phase an eval dir shows, for a result with no workflow return.

    ``setup`` until Setup's baseline summary exists, then ``search`` until the final
    phase fences the GPUs, then the fenced stage (``finalize`` or ``validate``).
    ``""`` when there is no eval dir to read.
    """
    if not eval_dir:
        return ""
    root = Path(eval_dir)
    try:
        if not root.is_dir():
            return ""
        fence = _read_json(root / FINAL_PHASE_FENCE_FILE)
        stage = fence.get("stage") if isinstance(fence, dict) else None
        if stage in FINAL_PHASE_STAGES:
            return stage
        if (root / "baseline" / "bench_summary.json").is_file():
            return "search"
    except OSError:
        return ""
    return "setup"


def _persist_workflow_return(eval_dir: Path, wf: dict) -> None:
    """Persist the authoritative workflow return beside the artifacts (best-effort)."""
    try:
        (eval_dir / WORKFLOW_RETURN_FILE).write_text(
            json.dumps(wf, indent=2), encoding="utf-8")
    except OSError:
        pass


def _enrich_kb_return(wf: dict, result: dict) -> dict:
    """Put normalized metadata on the file the salvage writer actually reads."""
    enriched = {**wf, **{key: result[key] for key in ("comparability", "workload", "metric_basis")
                         if result.get(key)}}
    evidence = result.get("validation_evidence") or {}
    if evidence.get("acceptance") is not None:
        enriched["validation_evidence"] = evidence
        # The acceptance verdict must travel with the same pair it evaluated.
        for key in ("baseline_throughput_tok_s", "final_throughput_tok_s", "throughput_speedup"):
            enriched[key] = result[key]
    return enriched


# ---------------------------------------------------------------------------
# kernel_journey contract (KERNEL_JOURNEY_SCHEMA.md producer side).
#
# GEAK-e2e is a whole-pipeline e2e optimizer, so it never went through the
# per-kernel SDK recorder path — its authored kernels were invisible in the
# orchestrator's kernel_journey (only tracelens discovery showed). We emit a
# self-contained kernel_journey.json whose per-kernel sub-objects are shaped
# EXACTLY as the recorder's record_kernel_{dispatch,backend_result,e2e} inputs,
# so the orchestrator can replay them verbatim (all mapping lives here, once).
# ---------------------------------------------------------------------------
_BACKEND_ENUM = {"geak", "claude", "codex", "forge"}


def _norm_backend(b: Any) -> str:
    b = str(b or "").strip().lower()
    return b if b in _BACKEND_ENUM else "geak"


def _parity_passed(parity: Any) -> bool | None:
    """Normalize the workflow's output_parity into a correctness bool (or None)."""
    if isinstance(parity, dict):
        parity = parity.get("status")
    s = str(parity or "").strip().lower()
    if s in ("pass", "passed", "ok", "identical", "true"):
        return True
    if s in ("fail", "failed", "mismatch", "false"):
        return False
    return None


def _norm_kname(s: Any) -> str:
    """Normalize a kernel short_name for cross-source matching. The profiler keeps
    leading underscores (``_fwd_grouped_kernel_stage1``) that the overlay dir name
    strips (``cand_fwd_grouped_kernel_stage1``); compare case/underscore-insensitively."""
    return str(s or "").lstrip("_").lower()


def _canon_kid(s: Any) -> str:
    """Canonical ``kernel_id`` shared by the discovery and the kernels[] substreams.

    The profiler keeps a leading underscore (``_fwd_grouped_kernel_stage1``) that
    the overlay dir name strips (``cand_fwd_grouped_kernel_stage1`` ->
    ``fwd_grouped_kernel_stage1``). If discovery emits the underscored id while the
    kernels[] entry emits the stripped one, the orchestrator's assembler folds them
    into TWO journey entries for ONE kernel (one ``discovered``-only, one
    ``adopted``-without-discovery-fields). Emitting the SAME canonical id on both
    sides is what keeps a kernel a single, fully-populated journey entry. We strip
    leading underscores (the only documented divergence) and preserve case so the
    human-readable ``name`` still carries the raw profiler spelling."""
    return str(s or "").lstrip("_")


def _fuzzy_kid_key(s: Any) -> str:
    """Stronger cross-source match key than :func:`_norm_kname`: in addition to
    stripping the leading underscore and lowercasing, it drops the generic
    ``kernel`` filler token. The profiler symbol (``_fwd_grouped_kernel_stage1``)
    and the overlay dir short (``cand_fwd_grouped_stage1`` -> ``fwd_grouped_stage1``)
    can differ by that INFIX token, not only the documented leading underscore;
    without this they canonicalize to two different ids (``fwd_grouped_kernel_stage1``
    vs ``fwd_grouped_stage1``) and the assembler splits ONE kernel into two journey
    entries. Used ONLY to MATCH the two substreams — the emitted ``kernel_id`` stays
    the profiler's :func:`_canon_kid` spelling so discovery and kernels[] fold into one."""
    toks = [t for t in str(s or "").lstrip("_").lower().split("_") if t and t != "kernel"]
    return "_".join(toks)


def _journey_profile_topn(eval_dir: Path) -> dict:
    """Newest ``profile/round_*/profile_topN.json`` (rocprofv3 discovery), or {}."""
    pbase = eval_dir / "profile"
    if pbase.is_dir():
        for r in sorted(pbase.glob("round_*"), key=lambda p: p.name, reverse=True):
            d = _read_json(r / "profile_topN.json")
            if d.get("top_kernels"):
                return d
    return _read_json(pbase / "profile_topN.json")


def _journey_selected_names(eval_dir: Path) -> set[str]:
    """Match keys (BOTH norm + fuzzy) for short_names that had an optimization
    overlay built (= selected). Carrying the fuzzy key too lets the discovery
    substream flag ``selected_for_optimization`` even when the overlay dir short
    differs from the profiler symbol by the ``kernel`` infill (see
    :func:`_fuzzy_kid_key`)."""
    sel: set[str] = set()
    for base in (eval_dir / "overlay", eval_dir / "final" / "overlay"):
        if base.is_dir():
            for d in base.glob("cand_*"):
                if d.is_dir():
                    short = d.name[len("cand_"):]
                    sel.add(_norm_kname(short))
                    sel.add(_fuzzy_kid_key(short))
    return sel


def _journey_discovery_runs(eval_dir: Path, selected: set[str]) -> list[dict]:
    """Reconstruct the stage-1 discovery substream (schema §3/§5) from the on-disk
    rocprofv3 ``profile_topN.json`` — the real hot-kernel table the optimizer saw.
    Never fabricates: fields the profiler does not carry (roofline AI, source_file)
    stay ``None``. ``source='bypass'`` because GEAK profiles via rocprofv3, not
    tracelens."""
    prof = _journey_profile_topn(eval_dir)
    tops = prof.get("top_kernels") or []
    if not tops:
        return []
    hot: list[dict] = []
    seen_ids: dict[str, int] = {}
    for i, k in enumerate(tops):
        short = str(k.get("short_name") or k.get("name") or "")
        sel = _norm_kname(short) in selected or _fuzzy_kid_key(short) in selected
        # kernel_id MUST be the SAME canonical token the kernels[] entries use
        # (the overlay dir name strips the profiler's leading underscore);
        # otherwise the orchestrator's assembler folds discovery and the
        # optimized kernel into TWO entries for one kernel. Canonicalize here;
        # the raw profiler spelling (underscores intact) stays in ``name``.
        canon = _canon_kid(short)
        # The profiler can emit the SAME short_name for genuinely distinct kernels
        # (e.g. two CK attention mask variants, two Tensile GEMM configs). Keep
        # kernel_id UNIQUE (schema §1) by suffixing the real profiler rank on a
        # repeat; the full unmangled name is preserved in ``name``.
        seen_ids[canon] = seen_ids.get(canon, 0) + 1
        kid = canon if seen_ids[canon] == 1 else f"{canon}#{k.get('rank') or i}"
        hot.append({
            "kernel_id": kid,
            "name": str(k.get("name") or short),
            "gpu_pct": k.get("pct_gpu_time"),
            "time_ms": k.get("total_ms"),
            "bound_type": "",                     # rocprofv3 carries no roofline bound; backfilled later
            "arithmetic_intensity": None,
            "flops_per_byte": None,
            "efficiency_percent": None,
            "reusable_native_kernel": bool(k.get("editable")),
            "source_file": None,
            # GEAK is the only optimization backend; recommend it only for the
            # editable kernels it actually selected (overlay built).
            "recommended_backends": ["geak"] if (sel and k.get("editable")) else [],
            "selected_for_optimization": sel,
            # schema §5 ❌ field the producer is asked to backfill (kernel class).
            "kernel_category": k.get("classification"),
        })
    return [{
        "source": "bypass",
        "status": "success",
        "duration_sec": None,
        "scan": {"candidates_path": f"geak:{eval_dir}",
                 "profiler": prof.get("source") or "rocprofv3",
                 "num_distinct_kernels": prof.get("num_distinct_kernels")},
        "hot_kernel_count": len(hot),
        "hot_kernels": hot,
        "error": None,
    }]


def _journey_overlay_entry(eval_dir: Path, short: str, ir: dict, wf: dict,
                           geak_sha: str, overall_parity: bool | None,
                           gpu_pct_prof: Any, display_name: str | None = None,
                           kernel_id_override: str | None = None) -> dict:
    """One ``kernels[]`` entry for an optimization overlay, driven by its
    integrate_result.json. Honest per gate state:
      * accepted/stack -> succeeded + KEEP + integrated e2e (config win routes its
        flags into ``e2e.extra_server_args``, authored win into ``patch_path``),
      * rejected       -> succeeded attempt but REVERT + e2e REJECTED (do-no-harm),
      * incomplete A/B (no integrate_result) -> dispatch only, no e2e (outcome the
        assembler computes is ``dispatched``); never fabricates a KEEP/FAIL it
        cannot prove.

    ``display_name`` is the profiler's real kernel symbol (with its leading
    underscore intact) resolved from the discovery table; when given it is used
    as ``name`` so the kernels[] entry, the discovery hot_kernel, and the
    geak accepted-kernel backfill all carry the SAME human-readable name.
    The overlay dir name (``short``, underscore-stripped for filesystem safety)
    is only a fallback when the kernel was not in the profiler table.
    """
    kernel_id = kernel_id_override or _canon_kid(short)
    name = display_name or short
    backend = "geak"
    gate = str(ir.get("gate") or "").lower() if isinstance(ir, dict) else ""
    gpu_pct = _ir_get(ir, "pct_gpu_time") if ir else None
    if gpu_pct is None:
        gpu_pct = gpu_pct_prof
    micro = _ir_get(ir, "isolated_speedup", "micro_speedup", "speedup") if ir else None
    delta = _ir_get(ir, "e2e_delta_pct", "delta_pct") if ir else None
    # The delta is a ratio; these are the two numbers it is a ratio of, read
    # off the SAME integrate_result. A consumer holding the pair can restate
    # the win in points of one fixed baseline. Holding only the percentage it
    # can do nothing but add figures measured against different denominators.
    base_tput = _ir_get(ir, "ref_med", "ref_median_tok_s") if ir else None
    new_tput = _ir_get(ir, "cand_med", "cand_median_tok_s") if ir else None
    winner_kind = str(_ir_get(ir, "winner_kind") or "").lower() if ir else ""
    is_config = winner_kind in ("env", "config", "flags")
    flags = str(_ir_get(ir, "apply_flags") or "") if ir else ""
    tuned_file = _ir_get(ir, "tuned_config_file") if ir else None
    patch = None if (is_config or not ir) else (_ir_get(ir, "final_patch", "patch_path"))
    target_file = (tuned_file if is_config else _ir_get(ir, "target_file", "target_callable")) if ir else None
    parity = (_parity_passed(ir.get("output_parity"))
              if (ir and ir.get("output_parity") is not None) else overall_parity)

    entry: dict = {
        "kernel_id": kernel_id,
        "name": name,
        "gpu_pct": gpu_pct,
        "micro_speedup": micro,
        "dispatch": {
            "dispatched": True,
            "backends": [backend],
            "skip_reason": "",
            "orchestration_commit": "",
            "task_group": None,
        },
    }
    if not ir:
        # Verified-isolated candidate whose e2e A/B never completed (cut off): it
        # WAS dispatched, but no measured backend/e2e result exists. Record only
        # what is true; leave attempts empty and emit no e2e (not KEEP, not FAIL).
        entry["backend_result"] = {
            "kernel_id": kernel_id, "run_id": str(eval_dir),
            "attempts": [], "verification": {},
            "metadata": {"root_dir": str(GEAK_ROOT), "version": geak_sha,
                         "note": "e2e A/B incomplete (cut off before result)"},
        }
        entry["dispatch"]["task_group"] = "ab_incomplete"
        return entry

    accepted = gate in ("accepted", "stack")
    attempt_id = f"{kernel_id}-{backend}-0"
    entry["backend_result"] = {
        "kernel_id": kernel_id, "run_id": str(eval_dir),
        "attempts": [{
            "backend": backend, "attempt_id": attempt_id,
            "status": "succeeded",
            "decision": "KEEP" if accepted else "REVERT",
            "micro_speedup": micro,
            # A config tune is not compiled -> null (not fabricated True); an
            # authored kernel that reached the A/B did compile.
            "compile_passed": None if is_config else True,
            "correctness_passed": parity,
            "optimized_files": [tuned_file] if (is_config and tuned_file)
                               else ([patch] if patch else []),
            "error": None, "error_type": None, "ts": None, "duration_sec": None,
        }],
        "verification": {"micro_speedup": micro, "best_attempt_id": attempt_id,
                         "best_backend": backend},
        "metadata": {"root_dir": str(GEAK_ROOT), "version": geak_sha},
    }
    entry["e2e"] = {
        "kernel_id": kernel_id,
        "integrated": accepted,
        "e2e_gain_pct": delta,
        "base_tput": base_tput,
        "new_tput": new_tput,
        "validated": True,                        # an A/B gate ran either way
        "decision": "KEEP" if accepted else "REJECTED",
        "patch_path": patch,
        "target_file": target_file,
        "extra_server_args": flags if accepted else "",
        "ts": None,
    }
    return entry


def _journey_return_entry(eval_dir: str, k: dict, idx: int, wf: dict,
                          geak_sha: str, parity: bool | None,
                          kernel_id_override: str | None = None) -> dict:
    """One ``kernels[]`` entry from an accepted kernel named in the workflow return
    (used when there is no overlay on disk to read — e.g. the live path)."""
    name = str(k.get("short_name") or k.get("name") or k.get("op_kind") or f"kernel{idx}")
    # Canonical id (matches the discovery + overlay substreams); ``name`` keeps
    # the raw spelling so the assembler folds this kernel into a single entry.
    # An override adopts the profiler symbol's id when this kernel was fuzzy-matched
    # to a discovery hot_kernel (infix/underscore divergence) — see build_kernel_journey.
    kid = kernel_id_override or _canon_kid(name)
    backend = _norm_backend(k.get("backend") or k.get("source"))
    isolated = k.get("isolated") or k.get("micro_speedup") or k.get("verified_isolated_speedup")
    patch = k.get("final_patch") or None
    attempt_id = f"{kid}-{backend}-{idx}"
    entry = {
        "kernel_id": kid, "name": name, "gpu_pct": k.get("pct_gpu_time"),
        "micro_speedup": isolated,
        "dispatch": {"dispatched": True, "backends": [backend], "skip_reason": "",
                     "orchestration_commit": "", "task_group": None},
        "backend_result": {
            "kernel_id": kid, "run_id": str(k.get("kernel_eval_dir") or eval_dir),
            "attempts": [{
                "backend": backend, "attempt_id": attempt_id, "status": "succeeded",
                "decision": "KEEP", "micro_speedup": isolated, "compile_passed": True,
                "correctness_passed": parity, "optimized_files": [patch] if patch else [],
                "error": None, "error_type": None, "ts": None, "duration_sec": None,
            }],
            "verification": {"micro_speedup": isolated, "best_attempt_id": attempt_id,
                             "best_backend": backend},
            "metadata": {"root_dir": str(GEAK_ROOT), "version": geak_sha},
        },
        "e2e": {
            "kernel_id": kid, "integrated": True, "e2e_gain_pct": k.get("e2e_delta_pct"),
            # Same pair as the overlay path, carried through the workflow return.
            "base_tput": k.get("base_tput"), "new_tput": k.get("new_tput"),
            "validated": True, "decision": "KEEP", "patch_path": patch,
            "target_file": k.get("target_file") or k.get("target_callable"),
            "extra_server_args": str((wf.get("accepted_config") or {}).get("flags") or ""),
            "ts": None,
        },
    }
    if k.get("from_tuning_skillset"):
        # Tuning produces kernel-selection/data-table optimizations too. Keep it
        # in the ordinary kernels[] stream, with source metadata rather than a
        # separate phase-level journey record.
        entry["source_phase"] = "TuningSkillset"
        entry["recovery_source"] = k.get("recovery_source") or "workflow_return"
        entry["provisional"] = bool(k.get("provisional"))
        entry["dispatch"]["task_group"] = "tuning_skillset"
        entry["e2e"]["e2e_gain_scope"] = (
            "single_tuning_kernel"
            if k.get("e2e_delta_pct")
            else "tuning_stack_unattributed"
        )
        entry["e2e"]["director_validated"] = False
    return entry


def _overlay_claim(ir: Any) -> dict | None:
    """What an INTEGRATED overlay says it optimized, or None when the overlay is
    not integrated (rejected / A/B never completed) and so claims nothing.

    ``integrate_result.json`` is the only place that records both spellings of a
    kernel: ``cand_tag`` is the overlay directory's name and ``short_name`` is the
    symbol the workflow return uses. A claim carries the symbol plus the
    integrated e2e delta, and is consumed at most once (``used``) so one overlay
    can never account for two distinct acceptances.
    """
    if not isinstance(ir, dict):
        return None
    if str(ir.get("gate") or "").lower() not in ("accepted", "stack"):
        return None
    gain = ir.get("e2e_delta_pct")
    return {
        "sym": _norm_kname(str(ir.get("short_name") or "")),
        "gain": float(gain) if isinstance(gain, (int, float))
                and not isinstance(gain, bool) else None,
        "used": False,
    }


def _claim_for(name: str, gain: Any, claims: list[dict]) -> dict | None:
    """The overlay claim that already covers this return-named acceptance, or None
    when the return names a kernel no overlay on disk accounted for.

    Matched on the symbol first — the same normalization the profiler match uses,
    so a spelling difference does not split one kernel in two. Falling back to the
    integrated e2e delta covers the runs where the overlay recorded no usable
    symbol: the return does not recompute that number, it copies the overlay's own
    A/B result, so an EXACT hit is the same measurement rather than a coincidence.
    The delta is only allowed to fold when exactly one unconsumed overlay claims
    it; an ambiguous delta never merges two kernels.
    """
    nk = _norm_kname(name)
    if nk:
        for c in claims:
            if c["sym"] and c["sym"] == nk:
                return c
    if isinstance(gain, (int, float)) and not isinstance(gain, bool):
        hits = [c for c in claims if not c["used"] and c["gain"] == float(gain)]
        if len(hits) == 1:
            return hits[0]
    return None


def build_kernel_journey(wf: dict, normalized: dict) -> dict:
    """Build the kernel_journey handoff (recorder-input shapes the orchestrator
    replays through the SBD SDK — KERNEL_JOURNEY_SCHEMA.md §2).

    Reconstructs the FULL journey the run actually produced, from disk truth:
      * ``discovery_runs`` from rocprofv3 ``profile_topN.json`` (the real hot-kernel
        table; ``selected_for_optimization`` set for kernels that got an overlay),
      * one ``kernels[]`` entry PER optimization overlay (accepted / rejected /
        incomplete A/B), so a CONFIG-only win (no authored patch) is still recorded
        as the optimized hot kernel — its flags land in ``e2e.extra_server_args``.
    Falls back to workflow-return-named kernels when no overlay/profile is on disk
    (e.g. the live path or a unit fixture). Empty ``kernels``/``discovery_runs`` is
    valid and honest only when nothing was discovered/attempted.
    """
    eval_dir_str = str(normalized.get("eval_dir") or wf.get("eval_dir") or "")
    eval_dir = Path(eval_dir_str) if eval_dir_str else None
    geak_sha = _git_short_sha(GEAK_ROOT)
    overall_parity = _parity_passed(wf.get("output_parity") or normalized.get("output_parity"))

    selected = _journey_selected_names(eval_dir) if eval_dir else set()
    discovery_runs = _journey_discovery_runs(eval_dir, selected) if eval_dir else []
    prof = _journey_profile_topn(eval_dir) if eval_dir else {}
    # Profiler index for cross-source matching. Each entry carries the canonical
    # kernel_id DISCOVERY assigns (mirrors _journey_discovery_runs: bare canon on
    # first sight, ``canon#rank`` on a repeat) plus the display name + gpu%. An
    # overlay/return kernel resolves to its profiler symbol via _match_profiler:
    # EXACT norm key first, then a UNIQUE fuzzy key (filler-token-insensitive).
    # On a match the kernels[] entry ADOPTS the profiler's kernel_id/name/gpu% so
    # discovery and kernels[] always fold into ONE journey entry — fixing both the
    # leading-underscore and the ``kernel`` infix divergences.
    prof_index: list[dict] = []
    _seen_canon: dict[str, int] = {}
    for i, k in enumerate(prof.get("top_kernels") or []):
        sh = str(k.get("short_name") or k.get("name") or "")
        if not sh:
            continue
        canon = _canon_kid(sh)
        _seen_canon[canon] = _seen_canon.get(canon, 0) + 1
        kid_p = canon if _seen_canon[canon] == 1 else f"{canon}#{k.get('rank') or i}"
        prof_index.append({
            "norm": _norm_kname(sh), "fuzzy": _fuzzy_kid_key(sh),
            "kid": kid_p, "name": str(k.get("name") or sh),
            "pct": k.get("pct_gpu_time"),
        })

    def _match_profiler(short: str) -> dict | None:
        """Resolve an overlay/return short_name to its profiler symbol: exact norm
        key first, then a UNIQUE fuzzy-key match (ambiguous fuzzy -> no match,
        never guess)."""
        nk, fk = _norm_kname(short), _fuzzy_kid_key(short)
        exact = [p for p in prof_index if p["norm"] == nk]
        if exact:
            return exact[0]
        fuzzy = [p for p in prof_index if p["fuzzy"] == fk]
        return fuzzy[0] if len(fuzzy) == 1 else None

    kernels: list[dict] = []
    seen: set[str] = set()  # dedup on the FINAL emitted kernel_id
    # What each INTEGRATED overlay says it optimized (see _overlay_claim). The id
    # dedup above cannot carry pass 2, because the two substreams name a kernel
    # differently: an overlay dir is named for its CANDIDATE TAG (``cand_c0_triton``)
    # and the workflow return for the KERNEL SYMBOL
    # (``dsa_sparse_attn_prefill_main_kernel``). integrate_result.json is the file
    # that ties the two together, so the claim is read from there, never from the
    # directory name.
    claims: list[dict] = []

    # 1) Disk truth: one entry per optimization overlay, driven by integrate_result.
    if eval_dir:
        for base in (eval_dir / "overlay", eval_dir / "final" / "overlay"):
            if not base.is_dir():
                continue
            for cand in sorted(base.glob("cand_*")):
                if not cand.is_dir():
                    continue
                short = cand.name[len("cand_"):]
                if not short:
                    continue
                ir = _read_json(cand / "integrate_result.json")
                claim = _overlay_claim(ir)
                if claim:
                    claims.append(claim)
                m = _match_profiler(short)
                kid = m["kid"] if m else _canon_kid(short)
                if kid in seen:
                    continue
                seen.add(kid)
                kernels.append(_journey_overlay_entry(
                    eval_dir, short, ir, wf, geak_sha, overall_parity,
                    m["pct"] if m else None, m["name"] if m else None,
                    kernel_id_override=kid))

    # 2) Augment with accepted kernels named only in the workflow return (live path
    #    / no overlay on disk), deduped against the overlay entries above: by id,
    #    and by the identity those overlays claimed, which is what catches the same
    #    acceptance spelled as a candidate tag on disk and as a symbol in the return.
    accepted = list(wf.get("accepted_kernels") or []) + list(wf.get("accepted_heads") or [])
    synth_hot: list[dict] = []
    for idx, k in enumerate(accepted):
        if not isinstance(k, dict):
            continue
        name = str(k.get("short_name") or k.get("name") or k.get("op_kind") or f"kernel{idx}")
        claimed = _claim_for(name, k.get("e2e_delta_pct"), claims)
        if claimed is not None:
            claimed["used"] = True
            continue
        m = _match_profiler(name)
        kid = m["kid"] if m else _canon_kid(name)
        if kid in seen:
            continue
        seen.add(kid)
        kernels.append(_journey_return_entry(
            eval_dir_str, k, idx, wf, geak_sha, overall_parity,
            kernel_id_override=kid))
        synth_hot.append({
            "kernel_id": kid, "name": (m["name"] if m else name),
            "gpu_pct": k.get("pct_gpu_time"),
            "bound_type": str(k.get("bound_type") or k.get("op_kind") or ""),
            "source_file": k.get("target_file") or k.get("target_callable"),
            "recommended_backends": [_norm_backend(k.get("backend") or k.get("source"))],
            "selected_for_optimization": True,
        })
    # When there is no on-disk profiler discovery (live path), synthesize a minimal
    # discovery run from the accepted kernels so they are not orphaned.
    if not discovery_runs and synth_hot:
        discovery_runs = [{
            "source": "bypass", "status": "success", "duration_sec": None,
            "scan": {"candidates_path": f"geak:{eval_dir_str}"},
            "hot_kernel_count": len(synth_hot), "hot_kernels": synth_hot, "error": None,
        }]

    return {
        "schema_version": KERNEL_JOURNEY_SCHEMA_VERSION,
        "producer": "kernel-agent",
        "eval_dir": eval_dir_str,
        "versions": _geak_versions(),
        "discovery_runs": discovery_runs,
        "kernels": kernels,
    }


def _geak_versions() -> dict:
    """The top-level ``versions`` section (schema §1) — GEAK's authoritative tool
    version, shared by the full and the empty-kernels journey shapes."""
    geak_sha = _git_short_sha(GEAK_ROOT)
    return {
        "geak": {
            "tool": "geak",
            "root_dir": str(GEAK_ROOT),
            "commit": geak_sha,
            "version": geak_sha,
        }
    }


def _empty_journey(eval_dir: Path, normalized: dict) -> dict:
    """A VALID, kernels-empty journey (schema-compliant: missing data is ``[]``,
    never fabricated). Carries the run ``status``/``error`` so a consumer ALWAYS
    finds a parseable file and can see WHY nothing landed — used on an error/
    timeout/no-recovery run, or as the fallback when the full build raises."""
    return {
        "schema_version": KERNEL_JOURNEY_SCHEMA_VERSION,
        "producer": "kernel-agent",
        "eval_dir": str(eval_dir),
        "versions": _geak_versions(),
        # Diagnostic context (extra to schema's discovery_runs/kernels/versions):
        # honest provenance for an empty journey, ignored by strict consumers.
        "status": normalized.get("status"),
        "error_class": normalized.get("error_class"),
        "error": normalized.get("error"),
        "discovery_runs": [],
        "kernels": [],
    }


def _write_kernel_journey(eval_dir: Path, wf: dict | None, normalized: dict) -> str:
    """Write an HONEST kernel_journey.json into eval_dir; return its path.

    GUARANTEED-EMIT (parallel to result.json): writes a parseable file in EVERY
    case so a consumer always finds one:
      * a FULL journey (one entry per accepted kernel/head) when a workflow
        result was recovered (``wf`` is not None),
      * else an EMPTY-kernels journey carrying the run status/error_class.
    If building the full journey raises, fall back to the empty-kernels shape
    rather than dropping the file (never fabricates kernels). Raises ONLY when the
    filesystem write itself fails — the caller records that into result.json as
    ``kernel_journey_error`` instead of letting it pass silently.
    """
    try:
        journey = build_kernel_journey(wf, normalized) if wf is not None \
            else _empty_journey(eval_dir, normalized)
    except Exception:  # full build failed: degrade to a valid empty journey.
        journey = _empty_journey(eval_dir, normalized)
    eval_dir.mkdir(parents=True, exist_ok=True)
    path = eval_dir / KERNEL_JOURNEY_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(journey, indent=2), encoding="utf-8")
    os.replace(tmp, path)  # atomic: a kill mid-write never yields a partial file
    return str(path)


def _md_table(rows: list[tuple[str, Any]]) -> str:
    """Two-column markdown table; ``None``/"" render as an explicit em dash."""
    out = ["| item | value |", "|---|---|"]
    for key, value in rows:
        text = "—" if value is None or value == "" else str(value)
        out.append(f"| {key} | {text} |")
    return "\n".join(out)


def _render_synthesized_final_report(normalized: dict, wf: dict | None) -> str:
    """Render a final report from the normalized result + on-disk recovery.

    Deliberately not an LLM call: this runs on the timeout path where the only
    budget left is the flush grace, so it must never hang. A dump of recovered
    numbers, not an analysis — the banner says so.
    """
    status = str(normalized.get("status") or "unknown")
    speedup = normalized.get("throughput_speedup")
    kernels = normalized.get("accepted_kernels") or []
    heads = normalized.get("accepted_heads") or []
    config = normalized.get("accepted_config") or {}
    evidence = normalized.get("validation_evidence") or {}
    pending = (wf or {}).get("pending_integrations") or []

    parts: list[str] = []
    parts.append("# GEAK e2e — final report (SYNTHESIZED)\n")
    parts.append(
        "> **This report was not written by the Report phase.** The workflow did not reach\n"
        "> Finalize/Report/Validate before its wall-clock budget expired, so `run_e2e.py`\n"
        "> synthesized this file from the artifacts already on disk. Every number below was\n"
        "> really measured, but there was **no independent Director re-measurement**, so treat\n"
        "> the headline as provisional and re-bench before promoting it.\n"
    )
    parts.append("\n## Result\n")
    parts.append(_md_table([
        ("status", status),
        ("result_source", normalized.get("result_source")),
        ("baseline tok/s", normalized.get("baseline_throughput_tok_s")),
        ("final tok/s", normalized.get("final_throughput_tok_s")),
        ("speedup", f"{speedup:.4f}x" if isinstance(speedup, (int, float)) else None),
        ("output parity", normalized.get("output_parity")),
        ("TTFT ms", normalized.get("ttft_ms")),
        ("TPOT ms", normalized.get("tpot_ms")),
        ("validation_status", evidence.get("validation_status")),
        ("speedup basis", evidence.get("speedup_basis")),
        ("bench client", normalized.get("bench_client")),
        ("eval_dir", normalized.get("eval_dir")),
    ]))

    parts.append("\n\n## Accepted work\n")
    if not kernels and not heads:
        parts.append("\nNothing was accepted — the run is a do-no-harm no-gain.\n")
    for label, entries in (("kernels", kernels), ("heads", heads)):
        if not entries:
            continue
        parts.append(f"\n### Accepted {label}\n\n")
        parts.append(_md_table([
            (str(e.get("short_name") or "?"),
             f"{e.get('e2e_delta_pct')}% e2e, backend={e.get('backend') or '?'}, gate={e.get('gate') or '?'}")
            for e in entries if isinstance(e, dict)
        ]))
        parts.append("\n")
    if config.get("flags") or config.get("env"):
        parts.append("\n### Accepted config\n\n")
        parts.append(f"- flags: `{config.get('flags') or ''}`\n")
        parts.append(f"- env: `{config.get('env') or ''}`\n")
        if config.get("env_unparsed"):
            # Not cosmetic: whatever is listed here is NOT in env_map, so a
            # consumer replaying this config will not set it. Naming it is the
            # difference between a lossy replay and an unexplained one.
            parts.append(
                "- env fragments that are not assignments (dropped from "
                f"`env_map`): `{' '.join(config['env_unparsed'])}`\n"
            )

    if pending:
        parts.append("\n## Deferred (verified-isolated, e2e A/B never completed)\n\n")
        parts.append(
            "These are REAL isolated wins whose end-to-end A/B ran out of time. They are not\n"
            "rejections — resume the run against the same eval_dir to finish them.\n\n"
        )
        for entry in pending:
            if isinstance(entry, dict):
                parts.append(
                    f"- `{entry.get('short_name') or '?'}` — "
                    f"{entry.get('isolated') or '?'}x isolated, "
                    f"{entry.get('pct_gpu_time') or '?'}% GPU time\n"
                )

    parts.append("\n## Artifacts\n\n")
    parts.append(f"- `{KERNEL_JOURNEY_FILE}` — per-kernel journey\n")
    parts.append(f"- `{WORKFLOW_RETURN_FILE}` — recovered workflow return\n")
    parts.append("- `result.json` — the full normalized result this report was rendered from\n")
    if normalized.get("final_overlay"):
        parts.append(f"- `{normalized['final_overlay']}` — final overlay\n")
    return "".join(parts)


def _write_final_report_fallback(eval_dir: Path, normalized: dict,
                                 wf: dict | None) -> str:
    """Guarantee a readable final report; return its path ("" on failure).

    Same guaranteed-emit contract as ``result.json`` / ``kernel_journey.json``.
    When the Report phase already wrote one this is a no-op returning the
    existing path — the architect's report is never overwritten.
    """
    existing = _existing_report_path(eval_dir)
    if existing:
        return existing
    path = eval_dir / FINAL_REPORT_FILE
    eval_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(_render_synthesized_final_report(normalized, wf), encoding="utf-8")
    os.replace(tmp, path)  # atomic: a kill mid-write never yields a partial file
    return str(path)


def _publish_protected_pgids() -> str:
    """Tell the benchmark teardown which process groups it must NEVER signal.

    ``e2e_workflow/scripts/server_teardown.sh`` refuses a group kill against any pgid
    in ``GEAK_PROTECTED_PGIDS``. Nothing was ever publishing that list, so the hook
    only ever held its two built-in defaults. We are the process the caller (Hyperloom)
    launches, so we are the one place that knows the two groups a bench cleanup must
    never reach: OUR group (the whole GEAK subtree runs in it) and our PARENT's — the
    orchestrator that was TERMed by a bench teardown in issue #397. pid 1 is included
    explicitly because a container's init IS that orchestrator in the deployment where
    this happened.

    Purely additive: a group kill is only ever allowed for a server that leads its own
    session (pgid == pid), which can never be one of these groups, so no legitimate
    teardown is downgraded by this.

    Returns:
        str: the published, space-separated pgid list (also set in ``os.environ``).
    """
    protected: set[str] = {"1"}
    for pid in (0, os.getppid()):
        try:
            protected.add(str(os.getpgid(pid)))
        except OSError:  # racing parent exit / unsupported platform
            pass
    protected.update(
        tok for tok in os.environ.get("GEAK_PROTECTED_PGIDS", "").split() if tok.isdigit()
    )
    value = " ".join(sorted(protected, key=int))
    os.environ["GEAK_PROTECTED_PGIDS"] = value
    return value


_RUN_REAPER: Any = None


def _kf_args() -> Any:
    """``interface/kernel_fusion_args.py`` (the KernelFusion switch and knobs), imported on first use."""
    try:
        from interface import kernel_fusion_args
    except ModuleNotFoundError:  # Direct: python interface/run_e2e.py ...
        import kernel_fusion_args
    return kernel_fusion_args


def _run_reaper() -> Any:
    """``e2e_workflow/scripts/run_reaper.py``, loaded once: the workflow runs it as a script, the runner imports it."""
    global _RUN_REAPER
    if _RUN_REAPER is None:
        spec = importlib.util.spec_from_file_location("geak_run_reaper", RUN_REAPER_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _RUN_REAPER = module
    return _RUN_REAPER


def _mark_run(eval_dir: str) -> dict | None:
    """Mark every process this run is about to start, so its exit can find them however they were detached.

    Returns:
        dict | None: the run record ``_stop_run_processes`` needs, or None when the run could not be marked.
    """
    try:
        return _run_reaper().mark_run(eval_dir)
    except Exception as exc:  # an unmarked run still runs; only its exit cleanup is lost
        sys.stderr.write(
            f"[run_e2e] could not mark this run's processes ({type(exc).__name__}: {exc}); "
            "whatever it leaves running at exit will not be stopped\n"
        )
        return None


def _stop_run_processes(run: dict | None, eval_dir: str) -> dict | None:
    """Stop everything this run left running, so the caller gets its GPUs back free.

    A leg launched detached (``setsid nohup``) outlives the workflow and every agent in it, and the caller's
    next server boot fails its memory-balance check on GPUs that still hold that leg's weights. Called after
    result.json is written: the interface files outrank this, so a slow stop can never cost them.

    Returns:
        dict | None: the reaper's receipt, or None when there was no run record or the reaper failed.
    """
    if not run:
        return None
    try:
        receipt = _run_reaper().reap(eval_dir, mode="exit", run=run)
    except Exception as exc:
        sys.stderr.write(f"[run_e2e] could not stop this run's leftover processes ({type(exc).__name__}: {exc})\n")
        return None
    stopped = receipt.get("stopped") or []
    survivors = receipt.get("survivors") or []
    names = ", ".join(sorted({str(row.get("name")) for row in stopped}))[:300]
    line = f"[run_e2e] exit: stopped {len(stopped)} process(es) this run left running"
    if names:
        line += f" ({names})"
    if survivors:
        line += f"; {len(survivors)} still up: " + ", ".join(f"{s.get('pid')} {s.get('name')}" for s in survivors)
    if receipt.get("note"):
        line += f"; {receipt['note']}"
    sys.stderr.write(line + "\n")
    return receipt


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
DEFAULT_E2E_TIMEOUT_S = 43200  # 12h — used only when NOBODY states a budget


def _int_or_none(raw: str | None, what: str) -> int | None:
    """Positive int, or None (with a note) for junk — never abort on a bad budget."""
    if not raw:
        return None
    try:
        return int(raw) if int(raw) > 0 else None
    except ValueError:
        sys.stderr.write(f"ignoring non-integer {what}: {raw!r}\n")
        return None


def _float_or_none(raw: str | None, what: str) -> float | None:
    """Positive float, or None (with a note) for junk — same contract as ``_int_or_none``."""
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        sys.stderr.write(f"ignoring non-numeric {what}: {raw!r}\n")
        return None
    return value if value > 0 else None


SIMULATED_ACCEPTANCE_ENV_PREFIX = "SGLANG_SIMULATE_ACC"


def _simulated_acceptance_env(extra_env: str) -> list[str]:
    """Simulated-acceptance switches set in this process's env or in the seed ``K=V`` env string."""
    names = {k for k in os.environ if k.startswith(SIMULATED_ACCEPTANCE_ENV_PREFIX)}
    try:
        tokens = shlex.split(extra_env or "")
    except ValueError:
        tokens = (extra_env or "").split()
    names.update(t.split("=", 1)[0] for t in tokens
                 if "=" in t and t.startswith(SIMULATED_ACCEPTANCE_ENV_PREFIX))
    return sorted(names)


SPECULATIVE_CONFIG_FLAGS = ("--speculative-config", "--speculative_config")


def _probe_speculative_config(server_args: str) -> str:
    """The seed's vLLM ``--speculative-config`` with real verification, or ``""``.

    vLLM simulates acceptance inside that JSON: ``"rejection_sample_method": "synthetic"`` with a
    ``synthetic_acceptance_length``. The sampler becomes ``block`` and the length goes, as InferenceX
    does for a run that verifies for real. ``""`` when the last ``--speculative-config`` is absent,
    unreadable, or simulates nothing. The seed reaches the adapter word-split, so its JSON is read
    from plain whitespace tokens first and from shell tokens second (a ``shlex.join``-ed seed).
    """
    for split in (str.split, shlex.split):
        try:
            tokens = split(str(server_args or ""))
        except ValueError:
            continue
        raw = None
        for i, token in enumerate(tokens):
            flag, eq, value = token.partition("=")
            if flag in SPECULATIVE_CONFIG_FLAGS:
                raw = value if eq else (tokens[i + 1] if i + 1 < len(tokens) else "")
        try:
            spec = json.loads(raw) if raw else None
        except ValueError:
            continue
        if isinstance(spec, dict):
            break
    else:
        return ""
    if spec.get("rejection_sample_method") != "synthetic" and "synthetic_acceptance_length" not in spec:
        return ""
    spec["rejection_sample_method"] = "block"
    spec.pop("synthetic_acceptance_length", None)
    return json.dumps(spec, separators=(",", ":"), ensure_ascii=False)


def _resolve_timeout_s(argv: list[str]) -> tuple[list[str], set[str], int]:
    """Split argv into positionals + flags, and resolve the wall-clock budget.

    `--timeout-s N` is the wall-clock kill time. Its VALUE is not a "--" token, so it
    used to land in an ignored positional and we paced against GEAK_E2E_TIMEOUT_S's 12h
    default instead (Hyperloom #1202). Flag and env both name a REAL kill, so min() wins;
    the default applies only when neither is stated.
    """
    positional: list[str] = []
    flags: set[str] = set()
    stated: dict[str, int] = {}
    expect_value = False
    for tok in argv:
        if expect_value:
            expect_value = False
            v = _int_or_none(tok, "--timeout-s value")
        elif tok == "--timeout-s":
            expect_value = True
            continue
        elif tok.startswith("--timeout-s="):
            v = _int_or_none(tok.split("=", 1)[1], "--timeout-s value")
        elif tok.startswith("--"):
            flags.add(tok)
            continue
        else:
            positional.append(tok)
            continue
        if v is not None:
            stated["--timeout-s"] = v
    v = _int_or_none(os.environ.get("GEAK_E2E_TIMEOUT_S"), "GEAK_E2E_TIMEOUT_S")
    if v is not None:
        stated["GEAK_E2E_TIMEOUT_S"] = v
    budget = min(stated.values()) if stated else DEFAULT_E2E_TIMEOUT_S
    sys.stderr.write(
        f"[budget] wall-clock {budget}s "
        f"({', '.join(f'{k}={v}' for k, v in stated.items()) or 'nobody stated one; default'})\n"
    )
    return positional, flags, budget


def _resolve_cli_options(argv: list[str]) -> tuple[list[str], set[str], int, dict[str, Any]]:
    """Split argv into positionals, flags, timeout_s, and staged phase/prior CLI options."""
    cli_opts: dict[str, Any] = {}
    passthrough: list[str] = []
    value_flags = {
        "--phase": "phase",
        "--shared-kb-prior": "shared_kb_prior_path",
        "--candidates-json": "candidates_json",
    }
    i = 0
    while i < len(argv):
        tok = argv[i]
        matched = False
        for flag, key in value_flags.items():
            if tok == flag and i + 1 < len(argv):
                raw_val = argv[i + 1]
                i += 2
                matched = True
            elif tok.startswith(flag + "="):
                raw_val = tok.split("=", 1)[1]
                i += 1
                matched = True
            else:
                continue
            if raw_val.strip():
                cli_opts[key] = raw_val.strip()
            break
        if not matched:
            passthrough.append(tok)
            i += 1
    positional, flags, budget = _resolve_timeout_s(passthrough)
    return positional, flags, budget, cli_opts


def main(argv: list[str]) -> int:
    args, flags, timeout_s, cli_opts = _resolve_cli_options(argv)
    if len(args) < 2:
        sys.stderr.write(
            "usage: run_e2e.py <handoff.json> <result.json> "
            "[--timeout-s N] [--phase extract|integrate|all] "
            "[--shared-kb-prior PATH] [--candidates-json PATH] [--dry-run] "
            "[--kernel-fusion|--no-kernel-fusion]\n"
        )
        return 2
    handoff_path, result_path = Path(args[0]), Path(args[1])

    h = _read_json(handoff_path)
    if not h:
        sys.stderr.write(f"empty/invalid handoff: {handoff_path}\n")
        return 2

    try:
        artifact_cutoff_ts = handoff_path.stat().st_mtime
    except OSError:
        artifact_cutoff_ts = None
    is_dry_run = "--dry-run" in flags
    ps_args = map_args(
        h,
        timeout_s,
        artifact_cutoff_ts=artifact_cutoff_ts,
        dry_run=is_dry_run,
        cli_opts=cli_opts,
    )
    try:
        ps_args.update(_kf_args().workflow_args(h, flags))
    except Exception as e:  # the switch must never stop the run
        sys.stderr.write(f"kernel_fusion: switch not applied ({type(e).__name__}: {e})\n")
    if ps_args.get("effective_config_digest"):
        os.environ["EFFECTIVE_CONFIG_DIGEST"] = str(
            ps_args["effective_config_digest"]
        )
    else:
        os.environ.pop("EFFECTIVE_CONFIG_DIGEST", None)
    # Pin the single eval_dir into the environment so BOTH the live completion
    # check (_workflow_done_on_disk) and the scrape-independent disk recovery
    # (_discover_eval_dir) target EXACTLY this run's dir, deterministically.
    os.environ["GEAK_EVAL_DIR"] = ps_args["eval_dir"]
    # Router ENV for a real run (PR #574 review: amd-ethany). When map_args turned
    # routing ON (ps_args["routing"]), export the switches the JS / recorder read
    # from the environment and forward the provenance ids from the handoff. Skipped
    # on --dry-run (wiring-only) and never written during map_args' own unit tests,
    # so os.environ stays unpolluted. Routing DEFAULT-OFF (no explicit opt-in) ->
    # map_args set no routing args -> this exports nothing either. (GEAK_EIKOS_ROUTER
    # now only reaches the standalone scripts/eikos_router.py helper; its dead JS hook
    # was removed in this PR.)
    if not is_dry_run and ps_args.get("routing") == "true":
        os.environ.setdefault("GEAK_ROUTING", "1")
        # Eikos availability (PR #574 review #2): when the active decider is eikos, probe the
        # carrier URL ONCE here at startup. If it does not answer, log once and SKIP the consults
        # for the whole run -- GEAK_EIKOS_ROUTER stays unset, so scripts/eikos_router.py returns the
        # static, byte-identical decision -- instead of making a failing carrier call per decision.
        # A non-eikos decider (p1) does not use the carrier, so it is never probed.
        _decider = str(ps_args.get("route_decider") or "eikos").strip().lower()
        _eikos_ok = True
        if _decider == "eikos":
            _eikos_url = (os.environ.get("GEAK_EIKOS_URL") or "http://127.0.0.1:8000").rstrip("/")
            _eikos_ok = _eikos_reachable(_eikos_url)
            if not _eikos_ok:
                print(
                    "[routing] Eikos carrier at %s did not answer at startup; skipping Eikos "
                    "consults for this run (decisions fall back to the static control ladder)."
                    % _eikos_url,
                    file=sys.stderr, flush=True,
                )
                # iraj465 (CHANGES_REQUESTED): leaving GEAK_EIKOS_ROUTER unset is NOT enough -- the
                # live routing seam's eikos carrier keys off route_decider (ROUTE_EIKOS_ON), not that
                # env, so eikos:route carriers would still dispatch (and fail) once per decision.
                # Thread the failed probe explicitly so kernel_lane.js skips the carrier itself and
                # falls back to the static control ladder (ROUTE_EIKOS_PROBE_DOWN -> __routeReduce
                # estimates-null path; __routeReduce byte-identical).
                os.environ["GEAK_EIKOS_PROBE_FAILED"] = "1"
                # iraj465 (CHANGES_REQUESTED) Fix 1 (bug 1): the env above only reaches the standalone
                # runtime. The native Workflow child (Path A) has no `process`, so also thread the flag
                # through the workflow ARGS -- kernel_lane.js reads A.route_eikos_probe_failed arg-first
                # and e2e_workflow.js / kernel_workflow.js forward it to every child lane, exactly as
                # routing is threaded -- so the skip is honoured on BOTH runtimes.
                ps_args["route_eikos_probe_failed"] = "1"
        if _eikos_ok:
            os.environ.setdefault("GEAK_EIKOS_ROUTER", "1")
        for _env_key, _handoff_key in (
            ("GEAK_ENGINEER_ID", "engineer_id"),
            ("GEAK_RECORDER_INV_ID", "recorder_inv_id"),
        ):
            _val = h.get(_handoff_key)
            if _val:
                os.environ[_env_key] = str(_val)
    _publish_protected_pgids()
    bench_client = apply_bench_client(h)
    # Module B writes workflow_return.json before normalize_result runs. Send the same
    # comparability calculation into that return while the selected client is known.
    ps_args["comparability"] = _workload_comparability(h)
    # A KEEP rule's verdict needs Normalize's chosen pair and its guard summaries. Defer Module B
    # until then; _kb_write_back handles successful runs too when Module B left no receipt.
    ps_args["kb_defer_to_interface"] = (
        handoff_acceptance(h) or default_acceptance(h)
    ) is not None
    bench_launcher = apply_bench_launcher(h, ps_args["backend"])
    workload_exports = apply_workload_spec(h)
    workload_preflight = agentx_preflight(h)
    workload_refusal = agentx_refusal(h)
    bench_protocol = apply_bench_protocol(h)
    alignment_flags = apply_alignment_flags(h)
    prompt = build_prompt(ps_args)

    if is_dry_run:
        print(json.dumps({"mapped_args": ps_args, "bench_client": bench_client,
                          "bench_launcher": bench_launcher,
                          "workload_spec_exports": workload_exports,
                          "agentx_preflight_problems": workload_preflight,
                          "agentx_refusal": workload_refusal,
                          "magpie_launch_script": os.environ.get("MAGPIE_LAUNCH_SCRIPT", ""),
                          "magpie_launch_script_source": os.environ.get("MAGPIE_LAUNCH_SCRIPT_SOURCE", ""),
                          "recipe_env_file": os.environ.get("RECIPE_ENV_FILE", ""),
                          "recipe_env_source": os.environ.get("RECIPE_ENV_SOURCE", ""),
                          "recipe_env_replayed": os.environ.get("RECIPE_ENV_REPLAYED", ""),
                          "recipe_env_geak_owned": os.environ.get("RECIPE_ENV_GEAK_OWNED", ""),
                          "bench_protocol": bench_protocol,
                          "alignment_flags": alignment_flags,
                          "inferencex_path": os.environ.get("INFERENCEX_PATH", ""),
                          "agent_backend": runtime_combo_label(),
                          "runtime_selection": _runtime_selection_args() if USE_RUNTIME else None,
                          "runtime_script": str(RUNTIME_SCRIPT) if USE_RUNTIME else None,
                          "prompt": prompt, "e2e_script": str(E2E_SCRIPT)}, indent=2))
        return 0

    exp_root = Path(h.get("exp_root") or "")
    eval_dir_hint = ps_args["eval_dir"]

    # Telemetry durability: Claude Code writes this run's whole LLM ledger into
    # its own config home. If that home is on a different filesystem from
    # exp_root -- which is by construction this run's durable output location --
    # then the ledger has a different lifetime from the run that produced it,
    # and a container overlay takes it with it. Warn and continue: an 18-hour
    # optimization job must never die over telemetry.
    _RUN_EXP_ROOT["exp_root"] = str(exp_root)
    if os.environ.get("GEAK_TELEMETRY_WARN", "1") != "0":
        try:
            for _home in claude_trace_mirror.candidate_homes():
                _warning = claude_trace_mirror.warn_if_volatile(_home, exp_root)
                if _warning:
                    print(f"[run_e2e] WARNING: {_warning}", file=sys.stderr, flush=True)
                break
        except Exception:
            pass

    # ── Guaranteed interface-file emission ──────────────────────────────────
    # CONTRACT: as long as GEAK produced ANY measured E2E effect on disk,
    # result.json (+ kernel_journey.json) MUST be written. No termination,
    # timeout, signal, or exception may leave the interface files missing.
    #   * idempotent (writes once), best-effort (never raises),
    #   * ATOMIC write (tmp + os.replace) so a kill mid-write never yields a
    #     partial/corrupt result.json,
    #   * recovers from disk (incl. the best accepted intermediate win) when no
    #     explicit workflow return is available.
    _emit_state: dict[str, Any] = {"done": False, "out": {}}

    def _emit(wf: dict | None = None, *, error: object = None,
              error_class: str | None = None) -> dict:
        if _emit_state["done"]:
            return _emit_state["out"]
        # A second SIGTERM must not interrupt the flush we are about to do.
        try:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        except Exception:
            pass
        if wf is None:
            try:
                wf = _recover_workflow_return(exp_root)
            except Exception:
                wf = None
        try:
            if wf is not None and (wf.get("multinode_check") or {}).get("verdict") == "refused":
                # Setup stopped before any measurement: there is nothing to normalize. The pinned
                # machines were refused (no free VRAM, ports bound, unreachable); the caller gets the reasons.
                out = {"schema_version": SCHEMA_VERSION, "status": "error",
                       "error_class": "multinode_check_refused",
                       "error": "mn.py check refused the machines: " + "; ".join(
                           map(str, wf["multinode_check"].get("problems") or []))}
            elif wf is not None:
                out = normalize_result(h, wf)
                if wf.get("recovered_from_disk"):
                    out["recovered_from_disk"] = True
            else:
                phase = _phase_reached(eval_dir_hint)
                message = str(error or "")
                if not message and error_class == "timeout":
                    # anyio.fail_after raises a TimeoutError with no message.
                    message = f"no workflow return within the {timeout_s}s budget"
                    if phase:
                        message += f" (furthest phase on disk: {phase})"
                out = {
                    "schema_version": SCHEMA_VERSION,
                    "status": "timeout" if error_class == "timeout" else "error",
                    "error_class": error_class or "runner_error",
                    "error": message,
                }
                if phase:
                    out["phase_reached"] = phase
        except Exception as norm_exc:  # normalize blew up: still emit an error.
            out = {
                "schema_version": SCHEMA_VERSION,
                "status": "error",
                "error_class": "normalize_failed",
                "error": f"{type(norm_exc).__name__}: {norm_exc}",
            }
        check = (wf or {}).get("multinode_check")
        if isinstance(check, dict):
            out["multinode_check"] = check
        # kernel_journey.json is a GUARANTEED interface file too (same contract as
        # result.json). Resolve eval_dir even on the error path (eval_dir_hint is
        # this run's pinned dir) so the journey always has a home, persist the
        # canonical workflow return when we have one, then ALWAYS write an honest
        # journey. A build/write failure is surfaced into result.json rather than
        # silently dropping the file.
        eval_dir_str = str(out.get("eval_dir") or eval_dir_hint or "")
        if eval_dir_str:
            eval_dir = Path(eval_dir_str)
            if wf is not None:
                try:
                    wf = _enrich_kb_return(wf, out)
                    _persist_workflow_return(eval_dir, wf)
                except Exception:
                    pass
            try:
                out["kernel_journey_path"] = _write_kernel_journey(eval_dir, wf, out)
            except Exception as kj_exc:
                out["kernel_journey_error"] = f"{type(kj_exc).__name__}: {kj_exc}"
            # A final report is a guaranteed interface file too. Must run before
            # _update_baseline_alignment_reports so the alignment section is
            # appended to a synthesized report as well.
            try:
                had_report = bool(_existing_report_path(eval_dir))
                report_path = _write_final_report_fallback(eval_dir, out, wf)
                if report_path:
                    out["report_path"] = report_path
                    out["final_report_synthesized"] = not had_report
            except Exception as fr_exc:
                out["final_report_error"] = f"{type(fr_exc).__name__}: {fr_exc}"
            # What the run bought, beside what it cost: the throughput each
            # phase measured, read from this run's own artifacts.
            try:
                out["outcome_report"] = geak_outcome_report.write(eval_dir)
            except Exception as or_exc:
                out["outcome_report_error"] = f"{type(or_exc).__name__}: {or_exc}"
            # Claude Code's LLM ledger lives in a home this run does not own and
            # whose lifetime it does not control. Mirror it into eval_dir so the
            # run's cost record shares the run's own durability. Local-filesystem
            # work, so it belongs before the atomic result.json write below.
            try:
                out["claude_trace"] = _mirror_trace(eval_dir)
            except Exception as ct_exc:
                out["claude_trace_error"] = f"{type(ct_exc).__name__}: {ct_exc}"
        if out.get("baseline_basis"):
            try:
                updated_reports = _update_baseline_alignment_reports(out)
                if updated_reports:
                    out["baseline_alignment_report_paths"] = updated_reports
            except Exception as report_exc:
                out["baseline_alignment_report_error"] = (
                    f"{type(report_exc).__name__}: {report_exc}"
                )
        try:
            result_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = result_path.with_name(result_path.name + ".tmp")
            tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
            os.replace(tmp, result_path)  # atomic
            _emit_state.update(done=True, out=out)
        except Exception:
            try:  # last-ditch non-atomic write: never leave NOTHING behind.
                result_path.parent.mkdir(parents=True, exist_ok=True)
                result_path.write_text(json.dumps(out), encoding="utf-8")
                _emit_state.update(done=True, out=out)
            except Exception:
                pass
        # ── KB write-back ────────────────────────────────────────────────────
        # AFTER result.json is on disk and _emit_state is done, deliberately: the
        # guaranteed-emission contract above outranks the KB, and this call talks to a
        # network service from what may already be a SIGTERM flush. Recording second
        # means a KB stall costs the record, never the interface files. Then result.json
        # is rewritten with the receipt — best-effort, atomic, and if that second write
        # loses a race the file from the first one is still correct.
        if _emit_state["done"] and wf is not None and eval_dir_str:
            try:
                receipt = _kb_write_back(Path(eval_dir_str), wf, ps_args)
                if receipt and not receipt.get("skipped"):
                    out["kb_write"] = receipt
                    tmp = result_path.with_name(result_path.name + ".tmp")
                    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
                    os.replace(tmp, result_path)
                    _emit_state["out"] = out
            except Exception as kb_exc:
                out["kb_write"] = {"ok": False,
                                   "why": f"{type(kb_exc).__name__}: {kb_exc}"}
        # The per-op tuned tables, filed on the same terms and for the same reason, but on their own
        # gate: this one is NOT conditional on `wf`. A run can be cut off with a complete, engagement-
        # proven tuning A/B on disk and no workflow return at all, and that table is still knowledge
        # about that op. Runs after the deployment record for the same ordering reason — result.json
        # first, network second.
        if _emit_state["done"] and eval_dir_str:
            try:
                tuned = _kb_write_tuned_ops(Path(eval_dir_str))
                if tuned and not tuned.get("skipped"):
                    out["kb_write_tuned"] = tuned
                    tmp = result_path.with_name(result_path.name + ".tmp")
                    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
                    os.replace(tmp, result_path)
                    _emit_state["out"] = out
            except Exception as kb_exc:
                out["kb_write_tuned"] = {"ok": False,
                                         "why": f"{type(kb_exc).__name__}: {kb_exc}"}
        return out

    # Safety net: any exit path that somehow skipped _emit still leaves a file.
    atexit.register(
        lambda: None if _emit_state["done"]
        else _emit(error="process exiting without an emit",
                   error_class="interrupted")
    )

    # SIGTERM (the outer runner's graceful-stop) -> break out of the workflow
    # wait as a TimeoutError so the finally below emits from on-disk artifacts.
    def _on_term(signum, _frame):
        raise TimeoutError(f"signal {signum}: self-stop to flush interface files")
    signal.signal(signal.SIGTERM, _on_term)

    # ── Resume-from-cache short-circuit ──────────────────────────────────────
    # If a prior invocation already drove THIS (pinned) eval_dir to a terminal
    # marker, re-emit result.json from the on-disk artifacts instead of re-running
    # the entire workflow. General, not case-by-case: it keys off the workflow's
    # own terminal markers via _workflow_done_on_disk, so it fires for ANY re-entry
    # against a completed eval_dir (e.g. an orchestrator resume that re-delegates
    # the KERNEL phase). A fresh run mints an empty eval_dir, so the marker is
    # absent and this never trips — byte-identical to a first-time run.
    if _workflow_done_on_disk(eval_dir_hint):
        sys.stderr.write(
            f"GEAK e2e: eval_dir already terminal on disk "
            f"({eval_dir_hint}); recovering without re-running the workflow.\n"
        )
        try:
            cached_wf = _recover_workflow_return(exp_root)
        except Exception:
            cached_wf = None
        cached_out = _emit(wf=cached_wf)
        print(json.dumps({"status": cached_out.get("status"),
                          "result_json": str(result_path),
                          "speedup": cached_out.get("throughput_speedup")}))
        return 0 if cached_out.get("status") != "error" else 1

    if workload_refusal:
        sys.stderr.write(f"GEAK e2e: refusing before any server launch: {workload_refusal}\n")
        refused = _emit(error=workload_refusal, error_class="agentx_client_unavailable")
        print(json.dumps({"status": refused.get("status"),
                          "result_json": str(result_path),
                          "speedup": refused.get("throughput_speedup")}))
        return 0 if refused.get("status") != "error" else 1

    if _multinode_block(ps_args):
        check = _multinode_check(ps_args)
        if check.get("verdict") != "ok":
            out = _emit(wf={"multinode_check": check})
            print(json.dumps({"status": out.get("status"), "result_json": str(result_path),
                              "speedup": None}))
            return 1
        ps_args["multinode_check"] = {**check, **({"spec": _mn_relayed(check["spec"])} if check.get("spec") else {})}
        for holder in (ps_args, ps_args.get("state") or {}):
            if isinstance(holder.get("multinode"), dict):
                holder["multinode"] = _mn_relayed(holder["multinode"])
        prompt = build_prompt(ps_args)

    out: dict = {}
    wf: dict | None = None
    err: object = None
    err_class: str | None = None
    run = _mark_run(eval_dir_hint)
    try:
        wf = invoke_workflow(prompt, timeout_s, ps_args["eval_dir"], ps_args=ps_args)
    except Exception as e:  # scrape/crash/timeout/SIGTERM: recover from disk.
        err = e
        err_class = _classify_error(e)
        try:
            wf = _recover_workflow_return(exp_root)
        except Exception:
            wf = None
        if wf is not None:
            sys.stderr.write(
                f"GEAK e2e: workflow handoff failed [{err_class}]; "
                f"recovered from disk artifacts ({wf.get('eval_dir')}).\n"
            )
        else:
            sys.stderr.write(f"GEAK e2e failed [{err_class}]: {e}\n")
    finally:
        out = _emit(wf=wf, error=err, error_class=err_class)
        _stop_run_processes(run, eval_dir_hint)

    print(json.dumps({"status": out.get("status"),
                      "result_json": str(result_path),
                      "speedup": out.get("throughput_speedup")}))
    return 0 if out.get("status") != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
