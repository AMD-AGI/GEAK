#!/usr/bin/env python3
"""Which serving framework a layer task belongs to, and what differs between them.

Freeze, the stage harness and Contract are written once; the few places where vLLM and SGLang differ
(the layer harness module vendored into a task, the capture-server command the meta's regime is parsed
from, how serve flags are parsed into engine args, the deployed regime, a few negative-control bodies, the
backend-table root) look the framework up here. Stdlib only at import time: every framework import happens inside a function, so
``task_scaffold.py`` and the CPU tests can import this module anywhere.

    fw = frameworks.get(frameworks.name_of(meta))      # meta.framework.name -> regime.framework -> "vllm"
    fw.cases_module                                    # "cases_vllm" | "cases_sglang"
    fw.own_files                                       # vendored + pinned + byte-checked harness files

The framework-interface code itself lives in the per-framework shims (fw_port B, ``docs/ut_contract.md``):
``fw_vllm.py`` (KV-cache API, capture-server command, engine args / deployed regime) and ``fw_sglang.py`` (serve
flags, eager flags, deployed regime, layer class, capture-server command, control bodies, the harness worker's
ServerArgs), each branch decided by a capability of the installed framework (``<shim>.CAPS``). The names below
(``sglang_*``, ``serve_command``, ``is_multimodal``, ``SGL_*``, ...) are one-line delegations kept for every caller;
``shim_of(name)`` returns a framework's shim module (``Framework.shim_module``, loaded by path from this directory).
The shims and ``ut_contract.py`` are vendored into every task (``SHIM_FILES`` in both frameworks' ``own_files``).

SGLang internal names used by the shim functions are listed in ``SGLANG_READS`` here (vLLM: ``VLLM_READS``,
``VLLM_READS_ADAPTER`` here, ``layer_capture.VLLM_READS_KV``; format and resolver: ``framework_reads.py``) and
asserted to exist in the SGLang image by ``tests/test_frameworks_sglang_image.py`` (GUIDE section 6).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field

DEFAULT = "vllm"


def _ut_contract():
    """``ut_contract.py`` next to this file, by path (``ut_contract.load_sibling``)."""
    path = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ut_contract.py"))
    m = sys.modules.get("ut_contract@" + path)   # one instance per file and process (ut_contract.alias)
    if m is None:
        m = sys.modules.get("ut_contract")
        if m is None or os.path.realpath(getattr(m, "__file__", "") or "") != path:
            spec = importlib.util.spec_from_file_location("ut_contract", path)
            m = importlib.util.module_from_spec(spec)
            sys.modules["ut_contract@" + path] = m
            try:
                spec.loader.exec_module(m)
            except BaseException:
                sys.modules.pop("ut_contract@" + path, None)
                raise
            sys.modules.setdefault("ut_contract", m)
        sys.modules.setdefault("ut_contract@" + path, m)
    return m


_UC = _ut_contract()
_FV = _UC.load_sibling("fw_vllm", __file__)
_FS = _UC.load_sibling("fw_sglang", __file__)

# The per-framework shims and the capability mechanism they share (fw_port B): vendored into every task (SGLang tasks
# use cases_vllm / layer_capture too), pinned and byte-checked like the rest of the harness.
SHIM_FILES = ("ut_contract.py", "fw_vllm.py", "fw_sglang.py")
# The vLLM vendor list, in the order task_scaffold has always copied it, then the shims.
VLLM_OWN_FILES = ("mp_harness.py", "tp_group_lock.py", "layer_capture.py", "cases_vllm.py", "layer_compare.py") \
    + SHIM_FILES
# SGLang tasks vendor the same files (cases_sglang reuses the generic helpers of cases_vllm and the
# weight dump / restore of layer_capture, both unchanged) plus their own two.
SGLANG_OWN_FILES = VLLM_OWN_FILES + ("cases_sglang.py", "layer_capture_sglang.py")
# UT-lite tasks (meta.ut_mode == "lite") also vendor the live-reference generator.
LITE_OWN_FILES = ("synth_ref.py",)
# UT-lite with input_source "prefix" (U10, docs/ut_lite_design.md §13): the in-process truncated model (prefix_live) and
# the checkpoint cut it loads (prune_checkpoint) are vendored too.
PREFIX_OWN_FILES = ("prefix_live.py", "prune_checkpoint.py")
# SGLang + input_source prefix (U11): the SGLang generator (its framework-free helpers come from prefix_live.py)
SGLANG_PREFIX_OWN_FILES = ("prefix_live_sglang.py",)
UT_MODES = ("lite",)
INPUT_SOURCES = ("prefix",)
# ut_mode dump and input_source capture are not part of this workflow (design v3 §5.3)
DEV_TREE_HINT = "use the development tree (monokernel_workflow_ut-lite) for ut_mode dump / input_source capture tasks"


def ut_mode_of(meta):
    """``meta.ut_mode``: ``lite`` (the only mode here); anything else, absent included (an old dump task), is a
    ValueError naming the development tree."""
    m = str((meta or {}).get("ut_mode") or "")
    if m not in UT_MODES:
        raise ValueError(f"meta.ut_mode {m or None!r}: this workflow runs ut_mode lite only; {DEV_TREE_HINT}")
    return m


def input_source_of(meta):
    """``meta.input_source``: ``prefix`` (produced in-process by the truncated model, no server, no dump); anything
    else, absent included, is a ValueError naming the development tree."""
    s = str((meta or {}).get("input_source") or "")
    if s not in INPUT_SOURCES:
        raise ValueError(f"meta.input_source {s or None!r}: this workflow runs input_source prefix only; {DEV_TREE_HINT}")
    return s


def require_lite_prefix(meta):
    """ValueError unless ``meta`` is a ut_mode lite, input_source prefix task (the entry points' check)."""
    ut_mode_of(meta)
    input_source_of(meta)


def lite_files(meta_or_mode=None, input_source=None, framework=None):
    """The extra vendored files of a (lite, prefix) task: ``LITE_OWN_FILES`` + ``PREFIX_OWN_FILES`` (+
    ``SGLANG_PREFIX_OWN_FILES`` for an SGLang task). A mode / input_source given explicitly must be lite / prefix.
    ``framework``: default the meta's (``name_of``; a mode string alone means vLLM)."""
    if isinstance(meta_or_mode, str):
        ut_mode_of({"ut_mode": meta_or_mode})
    if input_source is not None:
        input_source_of({"input_source": input_source})
    fw = framework or (name_of(meta_or_mode) if isinstance(meta_or_mode, dict) else DEFAULT)
    return LITE_OWN_FILES + PREFIX_OWN_FILES + (SGLANG_PREFIX_OWN_FILES if fw == "sglang" else ())


@dataclass(frozen=True)
class Framework:
    name: str                    # also the importlib.metadata distribution name
    cases_module: str            # the layer-harness module a generated cases.py loads
    own_files: tuple             # files copied from scripts/ into a task (+ pinned + byte-checked)
    v_scale_suffixes: tuple      # loaded-buffer suffixes of the fp8 KV value scale (wrong_v_scale control)
    layer_package: str           # top-level package of the framework's model code
    container_hint: str = ""     # where its scripts run (documentation only)
    control_bodies: dict = field(default_factory=dict)   # freeze_layer._CONTROL_BODIES overrides
    shim_module: str = ""        # the framework-interface shim (fw_port B): fw_vllm / fw_sglang (shim_of)

    def own(self):
        return tuple(self.own_files)


# Negative-control bodies (freeze_layer.render_control) that differ for SGLang: fw_sglang.CONTROL_BODIES.
SGL_SKIP_ALL_REDUCE = _FS.SKIP_ALL_REDUCE
SGL_KV_SCALE = _FS.KV_SCALE

VLLM = Framework(
    name="vllm", cases_module="cases_vllm", own_files=VLLM_OWN_FILES,
    v_scale_suffixes=("._v_scale",), layer_package="vllm", container_hint="mk-vllm-001", shim_module="fw_vllm")

SGLANG = Framework(
    name="sglang", cases_module="cases_sglang", own_files=SGLANG_OWN_FILES,
    v_scale_suffixes=(".v_scale",), layer_package="sglang",
    container_hint="sgldev-main (lmsysorg/sglang-rocm:v0.5.23-rocm720-mi30x-20261115)",
    control_bodies={"skip_all_reduce": SGL_SKIP_ALL_REDUCE, "kv_scale": SGL_KV_SCALE}, shim_module="fw_sglang")

REGISTRY = {"vllm": VLLM, "sglang": SGLANG}


def get(name=None):
    """The registered framework ``name`` (None / "" -> vLLM); an unknown name exits loudly."""
    n = str(name or DEFAULT).strip().lower()
    if n not in REGISTRY:
        raise SystemExit(f"unknown framework {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[n]


def name_of(meta=None, spec=None, default=DEFAULT):
    """The framework of a task: ``meta.framework.name`` -> ``meta.regime.framework`` -> the same in a
    freeze spec -> ``default``. A task without any framework record is a vLLM task (every task frozen
    before SGLang support existed)."""
    for src in (meta or {}, spec or {}):
        fw = src.get("framework")
        if isinstance(fw, dict) and fw.get("name"):
            return str(fw["name"]).strip().lower()
        if isinstance(fw, str) and fw.strip():
            return fw.strip().lower()
        reg = src.get("regime")
        if isinstance(reg, dict) and reg.get("framework"):
            return str(reg["framework"]).strip().lower()
    return default


def of(meta=None, spec=None, default=DEFAULT):
    return get(name_of(meta, spec, default))


def shim_of(name=None):
    """The framework-interface shim module of framework ``name`` (``Framework.shim_module``: ``fw_vllm`` /
    ``fw_sglang``), loaded by path from this directory. fw_probe records ``detected.name`` and the shim's
    ``capabilities`` in ``probe.json``; the shim's branches read those capabilities live."""
    return _UC.load_sibling(get(name).shim_module, __file__)


def of_task(task_dir, default=DEFAULT):
    """The framework of a task dir: its meta.json, else its freeze_spec.json, else ``default``."""
    for f in ("meta.json", "freeze_spec.json"):
        try:
            with open(os.path.join(task_dir, f)) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        n = name_of(d, default="")
        if n:
            return get(n)
    return get(default)


def backend_root(knowledge_dir, name):
    """``knowledge/backends/<framework>``: the backend tables Contract resolves a stage's numerics from."""
    return os.path.join(knowledge_dir, "backends", get(name).name)


# ---------------------------------------------------------------------------
# SGLang: serve flags, deployed regime, layer class, capture server command
# ---------------------------------------------------------------------------

# Internal names of the SGLang image this module (and cases_sglang / layer_capture_sglang) relies on.
# tests/test_frameworks_sglang_image.py asserts each one exists when sglang is importable.
SGLANG_READS = {
    "sglang.srt.server_args": ["ServerArgs.add_cli_args"],
    "sglang.srt.models.registry": ["ModelRegistry.resolve_model_cls"],
}

# The SGLang functions below are delegations to fw_sglang (fw_port B). They pass this module's own hooks
# (``_sgl_parser``, ``sglang_eager_flags``, ``sglang_engine_kwargs``, ``sglang_decode_eager``) so a caller or test that
# replaces one of them here is honoured exactly as before the move.
_SGL_DROP = _FS.PLAN_DROP
SGL_LEGACY_EAGER = _FS.LEGACY_EAGER
SGL_PHASE_EAGER = _FS.PHASE_EAGER
SGL_GRAPH_SELECTORS = _FS.GRAPH_SELECTORS


def _sgl_parser():
    return _FS._parser()


def sglang_engine_kwargs(argv, model):
    """``fw_sglang.sglang_engine_kwargs`` (parser: ``_sgl_parser``)."""
    return _FS.sglang_engine_kwargs(argv, model, parser=_sgl_parser())


# What sglang_eager_flags / sglang_decode_eager probe (format: framework_reads.py; newest first, the pre-shim
# (8dabd1e6) form last, a trailing None = optional, a leading ... = the code prefers the oldest that resolves): the
# launcher's eager flags (a ``registrar[flags]`` entry: they must parse on the parser ``ServerArgs.add_cli_args``
# builds; SGLang 1.0 keeps ``--disable-cuda-graph`` registered only to stop the launch; the code keeps the legacy flag
# while the launcher accepts it, so an older launcher that also takes the per-phase pair keeps its command / meta
# byte-identical), and the engine keys the decode-eager precedence reads where the launcher has them (either one).
# The probing code is in fw_sglang (fw_port B; caps ``eager_flags``) behind the delegations here; fw_sglang's own
# SGLANG_READS declares the imports it makes.
SGLANG_READS_EAGER = {
    "sglang.srt.server_args": [(...,
                                "ServerArgs.add_cli_args[--disable-decode-cuda-graph --disable-prefill-cuda-graph]",
                                "ServerArgs.add_cli_args[--disable-cuda-graph]"),
                               ("ServerArgs.disable_decode_cuda_graph", "ServerArgs.disable_cuda_graph"),
                               ("ServerArgs.cuda_graph_backend_decode", None),
                               ("ServerArgs.cuda_graph_config", None)],
}


def _sgl_accepts(parser, argv):
    return _FS.accepts(parser, argv)


def sglang_eager_flags(parser=None):
    """``fw_sglang.sglang_eager_flags`` (cap ``eager_flags``; parser factory: ``_sgl_parser``)."""
    return _FS.sglang_eager_flags(parser, parser_factory=_sgl_parser)


def _sgl_backend_name(value):
    return _FS._sgl_backend_name(value)


def sglang_decode_eager(eng):
    """``fw_sglang.sglang_decode_eager``."""
    return _FS.sglang_decode_eager(eng)


def sglang_deployed_regime(serve_flags, env, model, tp):
    """``fw_sglang.sglang_deployed_regime`` (with this module's ``sglang_engine_kwargs`` / ``sglang_decode_eager``)."""
    return _FS.sglang_deployed_regime(serve_flags, env, model, tp, engine_kwargs=sglang_engine_kwargs,
                                      decode_eager=sglang_decode_eager)


def sglang_layer_class(architecture):
    """``fw_sglang.sglang_layer_class``."""
    return _FS.sglang_layer_class(architecture)


def _has_flag(args, *names):
    return _UC.has_flag(args, *names)


# ---------------------------------------------------------------------------
# vLLM: the capture server command the meta's regime is parsed from (moved from capture_layer.py)
# ---------------------------------------------------------------------------

# vLLM internals read by the capture-server command / regime parsing (freeze_layer.engine_kwargs parses
# serve_command's flags with EngineArgs) and the conventions a delivered vLLM adapter relies on
# (roles/fusion_engineer.md "Attention / KV", docs/fuse.md: the attention metadata from the forward context, per
# KV-cache layer name; the layer's Attention module and its backend) (format: framework_reads.py; resolved in the installed vLLM by tests/test_vllm_reads.py).
VLLM_READS = {
    "vllm.engine.arg_utils": ["EngineArgs.add_cli_args", "EngineArgs.enforce_eager", "EngineArgs.max_model_len",
                              "EngineArgs.tensor_parallel_size"],
}
VLLM_READS_ADAPTER = {
    "vllm.forward_context": ["get_forward_context", "ForwardContext.attn_metadata", "ForwardContext.no_compile_layers"],
    "vllm.model_executor.layers.attention": ["Attention", "Attention.get_attn_backend"],
    "vllm.v1.attention.backend": ["AttentionBackend.get_builder_cls", "CommonAttentionMetadata.slot_mapping",
                                  "CommonAttentionMetadata.block_table_tensor", "CommonAttentionMetadata.seq_lens"],
}
# The vLLM capture-server flags serve_command adds itself (framework_compat checks the installed parser accepts them).
VLLM_CAPTURE_FLAGS = _FV.CAPTURE_FLAGS
_MM_CONFIG_KEYS = _FV.MM_CONFIG_KEYS


def is_multimodal(model_dir):
    """``fw_vllm.is_multimodal``."""
    return _FV.is_multimodal(model_dir)


def serve_command(model_dir, tp, port, serve_args, max_model_len, text_only=False):
    """``fw_vllm.serve_command``."""
    return _FV.serve_command(model_dir, tp, port, serve_args, max_model_len, text_only=text_only)


def sglang_serve_command(model_dir, tp, port, serve_args, max_len, python="python3", eager_flags=None):
    """``fw_sglang.sglang_serve_command`` (eager flags detected by this module's ``sglang_eager_flags``)."""
    return _FS.sglang_serve_command(model_dir, tp, port, serve_args, max_len, python=python, eager_flags=eager_flags,
                                    eager_flags_fn=sglang_eager_flags)


def _strip_flag_values(args, names):
    return _UC.strip_flag_values(args, names)


def serve_cmd_flags(cmd, name=DEFAULT):
    """The deployed flags of a recorded capture-server command: what follows the framework launcher
    and the model path (vLLM ``vllm serve <model> ...``; SGLang ``python -m sglang.launch_server
    --model-path <model> ...``)."""
    cmd = list(cmd or [])
    if get(name).name == "vllm":
        return cmd[3:]
    if "--model-path" in cmd:
        i = cmd.index("--model-path")
        return cmd[i + 2:]
    return cmd


# --- installed package versions (V1): what a Freeze records in meta.framework.packages and what Contract
# draft reads from the drafting image when it is the Freeze image (contract_draft.task_packages).
# canonical package -> the dists it installs as (first installed wins)
PACKAGES = {"aiter": ("amd-aiter", "aiter"), "triton": ("triton", "pytorch-triton-rocm"), "torch": ("torch",)}
# the packages a Freeze records (hip is read on demand only: hip_version())
FREEZE_PACKAGES = ("aiter", "triton", "torch")


def _dist_version(dist):
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:
        return None


def _git_head(path):
    """``git rev-parse HEAD`` of the checkout holding ``path`` ('' when it is none). ``-c safe.directory=*``:
    the image's checkouts are root-owned and the Freeze may run as root in a container where the owner
    differs (plain git then refuses and the hash came out empty)."""
    import subprocess
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", path, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    out = r.stdout.strip()
    return out if r.returncode == 0 and len(out) >= 7 else ""


def _package_checkout(module):
    """The source checkout an editable / in-tree package lives in (``<checkout>/<module>``): its parent when
    that parent is a git work tree, else None (a wheel in site-packages has no commit)."""
    import importlib.util as U
    try:
        spec = U.find_spec(module)
    except (ImportError, ValueError):
        return None
    locs = list(spec.submodule_search_locations or []) if spec is not None else []
    if not locs:
        return None
    parent = os.path.dirname(os.path.abspath(locs[0]))
    return parent if os.path.exists(os.path.join(parent, ".git")) else None


def installed_package(pkg):
    """``{"dist", "version", "commit"}`` of canonical package ``pkg`` (:data:`PACKAGES`) in this environment,
    None when not installed. ``commit``: the git HEAD of its source checkout for an in-tree install (SGLang's
    ``/sgl-workspace/aiter``), else ''."""
    for dist in PACKAGES.get(pkg, ()):
        v = _dist_version(dist)
        if v:
            root = _package_checkout(pkg)
            return {"dist": dist, "version": v, "commit": _git_head(root) if root else ""}
    return None


def installed_packages(names=FREEZE_PACKAGES):
    """``{pkg: {"dist", "version", "commit"}}`` of the installed ``names`` (absent ones left out): the shape of
    ``meta.framework.packages``."""
    out = {}
    for pkg in names:
        got = installed_package(pkg)
        if got:
            out[pkg] = got
    return out


def hip_version():
    """The HIP runtime version (``MAJOR.MINOR.PATCH`` from ``hip/hip_version.h`` of the ROCm SDK wheel or
    ``$ROCM_PATH`` / ``/opt/rocm``), None when none is found. What the tables cite as ``rocm-sdk``."""
    import importlib.util as U
    import re
    roots = []
    try:
        spec = U.find_spec("_rocm_sdk_core")
        if spec is not None and spec.submodule_search_locations:
            roots.append(list(spec.submodule_search_locations)[0])
    except (ImportError, ValueError):
        pass
    roots += [p for p in (os.environ.get("ROCM_PATH"), "/opt/rocm") if p]
    for r in roots:
        h = os.path.join(r, "include", "hip", "hip_version.h")
        try:
            with open(h) as fh:
                text = fh.read()
        except OSError:
            continue
        got = [re.search(rf"#define\s+HIP_VERSION_{k}\s+(\d+)", text) for k in ("MAJOR", "MINOR", "PATCH")]
        if all(got):
            return ".".join(g.group(1) for g in got)
    return None
