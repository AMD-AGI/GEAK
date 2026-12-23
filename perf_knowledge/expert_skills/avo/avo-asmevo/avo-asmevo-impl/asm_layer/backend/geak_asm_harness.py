#!/usr/bin/env python3
"""GEAK-contract ASM harness: lets GEAK optimize a .co by editing the recovered
``kernel.s`` (whole file) or, for large kernels, a hot ``window.s`` that is spliced
back into the full kernel before assembly. Wraps co2s (assemble + ABI-preserving
patch / rebuild) + hotwindow (splice) + diffverify (G3 equivalence vs the original
.co as oracle + G4 timing), and speaks GEAK's harness contract:

  --correctness     build candidate .co, verify vs ref.co; print OK/FAIL
  --benchmark       print GEAK_RESULT_LATENCY_MS=<median candidate ms>
  --full-benchmark  also print GEAK_RESULT_SPEEDUP=<orig_ms/cand_ms>
  --profile         Linex (rocprofv3) instruction profile, GPU-serialized via
                    gpu_lock; prints hot ISA + suggested window anchors
                    (GEAK_PROFILE_WINDOW_BEGIN/END) for the next round. Source:
                    $GEAK_PROFILE_BIN if set, else the kernel's OWN captured real
                    dispatch via ``kerncap replay --hip-launch`` when a capture dir
                    is present (GEAK_CAPTURE_DIR / meta.capture), else an
                    auto-built synthetic diffverify dispatch.

Work dir (``GEAK_WORK_DIR`` or --work):
  ref.co     original .co (frozen ABI; the differential oracle)
  kernel.s   recovered .s (full base). Whole-file mode: the agent edits this.
  window.s   (windowed mode only) the hot slice the agent edits; spliced into
             kernel.s via meta["window"]={kernel,begin,end}.
  meta.json  {kernel, pack, arch, shapes, seeds, iters, cos, window?, profile_kernel?}
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import co2s.branch_policy as branchpol
import co2s.elf as elfmod
import co2s.metadata as metamod
import co2s.patch as patchmod
import co2s.recover as recovermod
import co2s.toolchain as tc
import hotwindow
from diffverify import runner as dv
from resource_model import analyze_resources, lds_reduction_gate, resource_delta

_REGEN_IMPORT_ERROR = None
try:
    from regen.regenerate import regenerate as _regenerate
except Exception as exc:  # noqa: BLE001 — pure patch route remains available
    _regenerate = None
    _REGEN_IMPORT_ERROR = exc

# Formal-evidence sample floors. Deliberately NOT env-configurable: reading the
# minimum from the same namespace as the value it guards lets a caller lower both
# together and publish a single-block measurement as `accepted` (bootstrap CI then
# degenerates to the point estimate and the bimodality/AA-CV tests are vacuous).
FORMAL_MIN_PAIRED_BLOCKS = 5
FORMAL_MIN_AA_BLOCKS = 3


def _meta(work: str) -> dict:
    with open(os.path.join(work, "meta.json")) as f:
        return json.load(f)


def _resolve_source(work: str, meta: dict, scratch: str) -> str:
    """Full .s to assemble. Whole-file mode -> kernel.s. Windowed mode -> splice the
    edited window.s into the (unedited) kernel.s base."""
    # AVO workaround: if kernel.asm exists, use it as the source (*.s is excluded
    # from patch capture by save_and_test, so agents store optimized assembly in
    # kernel.asm which IS captured in patches).
    kernel_asm = os.path.join(work, "kernel.asm")
    if os.path.exists(kernel_asm):
        kernel_s = os.path.join(work, "kernel.s")
        shutil.copy2(kernel_asm, kernel_s)
        return kernel_s
    kernel_s = os.path.join(work, "kernel.s")
    win = meta.get("window")
    if not win:
        return kernel_s
    base = open(kernel_s).read()
    w = hotwindow.extract(base, kernel=win.get("kernel"),
                          begin=win.get("begin"), end=win.get("end"))
    new_body = open(os.path.join(work, "window.s")).read()
    full = os.path.join(scratch, "full.s")
    with open(full, "w") as f:
        f.write(hotwindow.splice(w, new_body))
    return full


def _decl_layer(text: str) -> str:
    """Normalized declaration layer (the `.amdhsa_kernel` resource directives + the
    `.amdgpu_metadata` block) of a `.s`, used to detect whether an edit changed
    resources/ABI vs the reference. Blank lines and surrounding whitespace ignored."""
    out, in_kd, in_meta = [], False, False
    for ln in text.split("\n"):
        s = ln.strip()
        if s.startswith(".amdhsa_kernel"):
            in_kd = True
        if s.startswith(".amdgpu_metadata"):
            in_meta = True
        if (in_kd or in_meta) and s:
            out.append(s)
        if s.startswith(".end_amdhsa_kernel"):
            in_kd = False
        if s.startswith(".end_amdgpu_metadata"):
            in_meta = False
    return "\n".join(out)


@functools.lru_cache(maxsize=64)
def _recover_source_snapshot(
        path: str, arch: str, size: int, mtime_ns: int) -> str:
    """Recover an immutable code-object snapshot, bounded across build calls."""
    del size, mtime_ns  # Values are cache-key fingerprints.
    return recovermod.recover(path, mcpu=arch).full_s or ""


def _recover_source(path: str, arch: str, *, immutable: bool = False) -> str:
    if not immutable:
        return recovermod.recover(path, mcpu=arch).full_s or ""
    stat = os.stat(path)
    return _recover_source_snapshot(
        os.path.realpath(path), arch, stat.st_size, stat.st_mtime_ns)


def _ref_decl_layer(ref: str, arch: str):
    """Declaration layer recovered from the reference `.co` (None if unavailable)."""
    try:
        return _decl_layer(_recover_source(ref, arch, immutable=True))
    except Exception:  # noqa: BLE001
        return None


_MUTABLE_RESOURCE_DECL = re.compile(
    r"^(?:"
    r"\.amdhsa_(?:next_free_vgpr|next_free_sgpr|accum_offset|"
    r"group_segment_fixed_size|private_segment_fixed_size)\b|"
    r"\.(?:vgpr_count|sgpr_count|agpr_count|group_segment_fixed_size|"
    r"private_segment_fixed_size):"
    r")")


def _frozen_launch_control_layer(source: str) -> tuple[str, ...]:
    """Declaration fields that rebuild is not permitted to mutate.

    Register counts, LDS, and scratch are rebuild resources. Every other KD and
    metadata declaration is launch/control ABI and remains byte-semantically
    frozen (system/user SGPR enables, wave mode, workgroup contract, etc.).
    """
    return tuple(
        line for line in _decl_layer(source).splitlines()
        if not _MUTABLE_RESOURCE_DECL.match(line))


def _abi_signature(co_path: str, arch: str, *, immutable: bool = False):
    """Frozen ABI surface for rebuild-route hot-swappability.

    Compare kernel argument layouts, kernarg segment sizes, and KD symbols.
    Resource counts may change under rebuild, but this true ABI surface must not.
    """
    with open(co_path, "rb") as handle:
        elf = elfmod.parse(handle.read())
    meta = metamod.find_metadata(elf)
    kernels = {}
    if meta:
        for kernel in metamod.kernels(meta):
            args = tuple(
                (arg.get(".offset"), arg.get(".size"),
                 arg.get(".value_kind"), arg.get(".address_space"))
                for arg in (kernel.get(".args") or []))
            kernels[kernel.get(".name")] = (
                kernel.get(".kernarg_segment_size"), args)
    kd_symbols = tuple(sorted(symbol.name for symbol in elfmod.find_kd_symbols(elf)))
    recovered = _recover_source(co_path, arch, immutable=immutable)
    return kernels, kd_symbols, _frozen_launch_control_layer(recovered)


def _assembled_decl_layer(chain, text: str, arch: str, work: str,
                          stem: str = "decl_probe") -> str | None:
    """Canonical declaration layer after llvm-mc/lld have encoded resources.

    Comparing regenerated source text directly is wrong for resource counts:
    e.g. ``next_free_sgpr 83`` and recovered ``next_free_sgpr 90`` can encode the
    same gfx942 SGPR allocation granule.  Assemble a throw-away code object and
    recover its declarations so route selection compares encoded semantics.
    """
    source = os.path.join(work, f"{stem}.s")
    obj = os.path.join(work, f"{stem}.o")
    code_object = os.path.join(work, f"{stem}.co")
    with open(source, "w") as f:
        f.write(text)
    tc.assemble(chain, source, obj, arch)
    tc.link_shared(chain, obj, code_object)
    return _ref_decl_layer(code_object, arch)


def _baseline_decl_layer(chain, baseline_source: str | None, arch: str,
                         work: str) -> str | None:
    """Reference declaration layer normalized through the candidate pipeline.

    Candidates are compared after regen + llvm-mc/lld, which canonicalizes counts
    the compiler left unrounded (gfx942 ``.vgpr_count: 62`` becomes 64, the same
    allocation granule).  The raw recovered ``ref.co`` must go through the same
    pipeline, otherwise an unmodified baseline looks resource-changing and the
    patch route becomes unreachable.
    """
    if not baseline_source:
        return None
    regen = _regenerate(baseline_source)
    if not regen.kernels:
        raise RuntimeError("regen found no kernels in the recovered reference")
    return _assembled_decl_layer(chain, regen.text, arch, work, "baseline_decl")


@dataclass
class BuildResult:
    candidate: str
    route: str
    requested_route: str
    reason: str
    resources_before: dict
    resources_after: dict
    resource_delta: dict
    impact: str = "unknown"
    status: str = "ok"
    failure_gate: str = ""

    def __iter__(self):
        # Preserve the historical ``candidate, route = build_candidate(...)`` API.
        yield self.candidate
        yield self.route


def _safe_resource_report(source: str, meta: dict) -> dict:
    try:
        return analyze_resources(source, meta)
    except Exception as exc:  # telemetry must not hide an otherwise safe build
        return {"model_status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _workspace_route_intent(work: str) -> str:
    path = os.path.join(work, ".avo_route_intent")
    try:
        with open(path, encoding="utf-8") as handle:
            value = handle.read().strip().lower()
    except OSError:
        return ""
    return value


def _record_build_result(work: str, result: BuildResult) -> BuildResult:
    path = os.path.join(work, "build_route.json")
    temporary = f"{path}.tmp-{os.getpid()}"
    with open(temporary, "w") as handle:
        json.dump(asdict(result), handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)
    return result


def _emit_build_result(result) -> None:
    if not isinstance(result, BuildResult):
        return
    print(f"GEAK_RESULT_BUILD_ROUTE={result.route}")
    print(f"GEAK_RESULT_BUILD_ROUTE_REQUESTED={result.requested_route}")
    print(f"GEAK_RESULT_BUILD_ROUTE_REASON={result.reason}")
    print(f"GEAK_RESULT_BUILD_IMPACT={result.impact}")
    print(f"GEAK_RESULT_BUILD_STATUS={result.status}")
    print(f"GEAK_RESULT_BUILD_FAILURE_GATE={result.failure_gate}")
    print("GEAK_RESULT_RESOURCE_MODEL="
          + json.dumps(result.resources_after, sort_keys=True, separators=(",", ":")))
    print("GEAK_RESULT_RESOURCE_DELTA="
          + json.dumps(result.resource_delta, sort_keys=True, separators=(",", ":")))


def build_candidate(work: str, arch: str, meta: dict) -> BuildResult:
    """Assemble the (possibly spliced) source and produce candidate.co.

    Route selection (resource-aware):
    - **patch** (default, ABI-preserving): used when the edit does NOT change the
      declaration layer — `co2s patch` reuses the reference KD/metadata/.args.
    - **rebuild**: used when the candidate changes resources/occupancy/LDS (or
      `meta.route="rebuild"` / `meta.force_rebuild`). The KD/metadata register
      counts are first regenerated from the new `.text` via `regen` (so the agent
      need not hand-fix `next_free_vgpr`/`sgpr`/`accum_offset`; LDS/scratch/ABI are
      frozen), then the regenerated `.s` is assembled + linked into a self-consistent
      `.co`. Also the automatic fallback when the patch splice fails (`.text` grew).

    `meta.route`: "auto" (default) | "patch" | "rebuild".
    """
    with tempfile.TemporaryDirectory(prefix="asm_harness_") as temporary:
        return _build_candidate(work, arch, meta, temporary)


def _build_candidate(
        work: str, arch: str, meta: dict, wd: str) -> BuildResult:
    chain = tc.discover()
    if not (chain.can_assemble and chain.lld):
        raise RuntimeError("need llvm-mc + ld.lld (run in the ROCm container)")
    ref = os.path.join(work, "ref.co")
    cand = os.path.join(work, "candidate.co")
    src = _resolve_source(work, meta, wd)
    obj, tmpco = os.path.join(wd, "k.o"), os.path.join(wd, "k.co")
    branch_safety = meta.get("branch_safety") or {}
    branch_mode = str(branch_safety.get("mode", "legacy"))
    if branch_mode == "numeric_byte_stable":
        baseline_layout = branch_safety.get("baseline_layout")
        if not baseline_layout:
            raise RuntimeError(
                "numeric byte-stable branch mode lacks baseline_layout evidence")
        branchpol.require_byte_stable_layout(
            src, arch, baseline_layout, chain=chain)
    elif (branch_safety.get("require_cfg_validation")
          and branch_mode in {"symbolic_cfg", "no_numeric_branches"}):
        source_text = open(src, encoding="utf-8", errors="ignore").read()
        numeric = branchpol.numeric_sopp_count(source_text)
        if numeric:
            raise RuntimeError(
                f"CFG policy rejected candidate: {numeric} numeric SOPP branch "
                "operand(s) were introduced into symbolic mode")

    # The orchestrator pins explicit planner intent in the workspace. An agent may
    # use ASM_ROUTE only when the planner left intent at auto; conflicting explicit
    # values fail closed instead of silently running a different route.
    pinned_route = _workspace_route_intent(work)
    env_route = str(os.environ.get("ASM_ROUTE", "")).strip().lower()
    meta_route = str(meta.get("route", "auto")).strip().lower()
    explicit_pinned = pinned_route if pinned_route in {"patch", "rebuild"} else ""
    explicit_env = env_route if env_route in {"patch", "rebuild"} else ""
    route_pref = explicit_pinned or explicit_env or (
        pinned_route if pinned_route == "auto" else meta_route)
    route_contract_error = ""
    if pinned_route and pinned_route not in {"auto", "patch", "rebuild"}:
        route_contract_error = f"invalid pinned route_intent: {pinned_route!r}"
    elif env_route and env_route not in {"auto", "patch", "rebuild"}:
        route_contract_error = f"invalid ASM_ROUTE: {env_route!r}"
    elif explicit_pinned and explicit_env and explicit_pinned != explicit_env:
        route_contract_error = (
            f"pinned route_intent {explicit_pinned!r} conflicts with "
            f"ASM_ROUTE {explicit_env!r}")
    if route_pref not in {"auto", "patch", "rebuild"}:
        route_contract_error = f"invalid requested route: {route_pref!r}"
        route_pref = "auto"
    force_rebuild = (route_pref == "rebuild"
                     or str(meta.get("force_rebuild", "")).lower() in ("1", "true", "yes"))
    force_patch = route_pref == "patch" or branch_mode == "numeric_byte_stable"
    if explicit_pinned == "patch" and force_rebuild:
        route_contract_error = (
            "pinned patch route_intent conflicts with meta.force_rebuild")
    if branch_mode == "numeric_byte_stable" and force_rebuild:
        route_contract_error = (
            "numeric_byte_stable branch mode forbids the rebuild route")

    baseline_recovery_error = None
    try:
        baseline_source = _recover_source(ref, arch, immutable=True)
    except Exception as exc:
        baseline_source = ""
        baseline_recovery_error = exc
    with open(src, encoding="utf-8", errors="ignore") as handle:
        candidate_source = handle.read()
    resources_before = _safe_resource_report(baseline_source, meta)
    candidate_regen = None
    candidate_regen_error = None
    if _regenerate is not None:
        try:
            candidate_regen = _regenerate(candidate_source)
            if not candidate_regen.kernels:
                raise RuntimeError("regen found no kernel declaration blocks")
        except Exception as exc:
            candidate_regen_error = exc
    planned_source = candidate_regen.text if candidate_regen is not None else candidate_source
    resources_after = _safe_resource_report(planned_source, meta)

    def _result(candidate_path: str, route: str, reason: str) -> BuildResult:
        actual_resources = resources_after
        try:
            encoded_source = _recover_source(candidate_path, arch)
            encoded_resources = _safe_resource_report(encoded_source, meta)
            if encoded_resources.get("model_status") == "error":
                raise RuntimeError(encoded_resources.get("error", "resource model failed"))
            actual_resources = encoded_resources
        except Exception as exc:
            if route == "rebuild":
                _fail(
                    "rebuild", "encoded_resource_analysis",
                    f"linked rebuild resource analysis failed closed: {exc}", exc)
        if route == "rebuild":
            encoded_lds_reason = lds_reduction_gate(
                resources_before, actual_resources)
            if encoded_lds_reason:
                _fail(
                    "rebuild", "encoded_lds_residency", encoded_lds_reason,
                    observed_resources=actual_resources)
        delta = resource_delta(resources_before, actual_resources)
        if route != "rebuild":
            impact = "resource_neutral"
        elif int(delta.get("resident_workgroups_per_cu", 0) or 0) > 0:
            impact = "occupancy_threshold_crossed"
        elif any(int(delta.get(key, 0) or 0) != 0 for key in (
                "declared_vgpr", "declared_sgpr", "agpr", "lds_bytes",
                "scratch_bytes_per_workitem")):
            impact = "resource_changed"
        elif reason.startswith("patch_unrepresentable:"):
            impact = "layout_rebuild"
        else:
            impact = "normalization_only"
        return _record_build_result(work, BuildResult(
            candidate=os.path.realpath(candidate_path),
            route=route,
            requested_route=route_pref,
            reason=reason,
            resources_before=resources_before,
            resources_after=actual_resources,
            resource_delta=delta,
            impact=impact,
        ))

    def _fail(route: str, gate: str, reason: str, cause=None,
              observed_resources: dict | None = None):
        failure_resources = observed_resources or resources_after
        _record_build_result(work, BuildResult(
            candidate="",
            route=route,
            requested_route=route_pref,
            reason=reason,
            resources_before=resources_before,
            resources_after=failure_resources,
            resource_delta=resource_delta(resources_before, failure_resources),
            status="failed",
            failure_gate=gate,
        ))
        error = RuntimeError(reason)
        if cause is not None:
            raise error from cause
        raise error

    if route_contract_error:
        _fail("unknown", "route_contract", route_contract_error)

    def _rebuild_from(src_path: str) -> str:
        """Regenerate register counts from the (new) .text, then assemble + link."""
        if baseline_recovery_error is not None:
            _fail(
                "rebuild", "baseline_resource_analysis",
                "rebuild requires recoverable baseline resource declarations: "
                f"{baseline_recovery_error}", baseline_recovery_error)
        if resources_before.get("model_status") == "error":
            _fail(
                "rebuild", "baseline_resource_analysis",
                "baseline resource analysis failed closed: "
                f"{resources_before.get('error', 'unknown error')}")
        if resources_after.get("model_status") == "error":
            _fail(
                "rebuild", "candidate_resource_analysis",
                "candidate resource analysis failed closed: "
                f"{resources_after.get('error', 'unknown error')}")
        if _regenerate is None:
            detail = f": {_REGEN_IMPORT_ERROR}" if _REGEN_IMPORT_ERROR else ""
            _fail("rebuild", "regen_import",
                  f"rebuild route requires regen, but regen is unavailable{detail}")
        try:
            if src_path == src and candidate_regen is not None:
                regen = candidate_regen
            else:
                with open(src_path) as handle:
                    regen = _regenerate(handle.read())
            if not regen.kernels:
                raise RuntimeError("regen found no kernel declaration blocks")
            build_src = os.path.join(wd, "rebuilt.s")
            with open(build_src, "w") as f:
                f.write(regen.text)
        except Exception as exc:
            _fail("rebuild", "regen",
                  f"rebuild regen failed closed: {exc}", exc)
        lds_gate_reason = lds_reduction_gate(resources_before, resources_after)
        if lds_gate_reason:
            _fail("rebuild", "lds_residency", lds_gate_reason)
        tc.assemble(chain, build_src, obj, arch)
        tc.link_shared(chain, obj, cand)
        try:
            ref_abi = _abi_signature(ref, arch, immutable=True)
            cand_abi = _abi_signature(cand, arch)
        except Exception as exc:
            _fail("rebuild", "abi_signature",
                  f"rebuild ABI signature check failed closed: {exc}", exc)
        if ref_abi != cand_abi:
            _fail("rebuild", "abi_signature",
                  "rebuild ABI/control signature changed (kernel args, launch "
                  "controls, or KD symbols differ)")
        return cand

    # Resource-aware route choice (auto): rebuild when the declaration layer changed
    # (regen'd counts or an LDS/enable/ABI edit differ from the reference), so an
    # occupancy/LDS optimization is actually realized instead of being silently
    # dropped by the patch route's verbatim KD reuse.
    if force_rebuild and _regenerate is None:
        detail = f": {_REGEN_IMPORT_ERROR}" if _REGEN_IMPORT_ERROR else ""
        _fail("rebuild", "regen_import",
              f"forced rebuild requires regen, but regen is unavailable{detail}")
    if force_patch:
        try:
            if candidate_regen_error is not None:
                raise candidate_regen_error
            if candidate_regen is None:
                raise RuntimeError("regen is unavailable")
            cand_decl = _assembled_decl_layer(
                chain, candidate_regen.text, arch, wd, "forced_patch_contract")
            ref_decl = _baseline_decl_layer(chain, baseline_source, arch, wd)
            if ref_decl is None or cand_decl is None:
                raise RuntimeError("could not recover canonical declaration layer")
            if cand_decl != ref_decl:
                _fail(
                    "patch", "patch_resource_contract",
                    "forced patch route requires resource-neutral declarations; "
                    "candidate requires rebuild")
        except RuntimeError as exc:
            if str(exc).startswith("forced patch route requires"):
                raise
            _fail(
                "patch", "patch_resource_contract",
                f"forced patch resource validation failed closed: {exc}", exc)
    elif _regenerate is not None or force_rebuild:
        changed = force_rebuild
        if not changed and _regenerate is not None:
            try:
                if candidate_regen_error is not None:
                    raise candidate_regen_error
                regen = candidate_regen
                cand_decl = _assembled_decl_layer(
                    chain, regen.text, arch, wd, "auto_route")
                ref_decl = _baseline_decl_layer(chain, baseline_source, arch, wd)
                if ref_decl is None or cand_decl is None:
                    raise RuntimeError("could not recover canonical declaration layer")
                changed = cand_decl != ref_decl
            except Exception as exc:
                _fail("auto", "route_detection",
                      f"automatic rebuild route detection failed closed: {exc}", exc)
        if changed:
            reason = "forced_rebuild" if force_rebuild else "declaration_layer_changed"
            return _result(_rebuild_from(src), "rebuild", reason)

    # Patch route (default): assemble + ABI-preserving splice into ref.co.
    tc.assemble(chain, src, obj, arch)
    try:
        tc.link_shared(chain, obj, tmpco)
        patchmod.patch_co(ref, tmpco, cand, new_is_co=True)
        reason = "forced_patch" if force_patch else "resource_neutral_patch"
        return _result(cand, "patch", reason)
    except patchmod.PatchError as exc:
        # .text grew (or the splice is impossible) -> rebuild with regenerated counts.
        if force_patch:
            _fail("patch", "patch_splice",
                  f"forced patch route cannot represent candidate: {exc}", exc)
        return _result(
            _rebuild_from(src), "rebuild",
            f"patch_unrepresentable:{type(exc).__name__}")


def _emit_roofline_telemetry(work: str, meta: dict, ref: str, kernel: str, arch: str) -> None:
    """Emit the roofline BYTE axis (+ dtype) so AVO can classify the regime
    (memory-bound / basement) instead of running pure-relative. Best-effort and
    SILENT on any doubt: if the author supplied explicit telemetry use it verbatim;
    else emit only when the kernel is confidently **elementwise** (buffers streamed
    once) — never a guessed byte count for a compute-bound kernel (roofline then
    stays inert, as designed). Disable entirely with meta.roofline="off".

    FLOPs are op-specific and unrecoverable from a bare `.co`, so only `bytes`/`dtype`
    are emitted unless the author provides `meta.flops`.
    """
    if str(meta.get("roofline", "")).lower() in ("off", "0", "false", "no"):
        return
    # Author-supplied telemetry wins (knows reuse / real dtype / FLOPs).
    if meta.get("bytes") or meta.get("flops"):
        if meta.get("bytes"):
            print(f"GEAK_RESULT_BYTES={int(meta['bytes'])}")
        if meta.get("flops"):
            print(f"GEAK_RESULT_FLOPS={int(meta['flops'])}")
        print(f"GEAK_RESULT_DTYPE={meta.get('dtype', 'fp32')}")
        return
    try:
        from diffverify import launchspec as lsmod
        shapes = meta.get("shapes", [262144])
        spec = lsmod.infer(ref, kernel, n=int(shapes[0]),
                           cos_threshold=float(meta.get("cos", 0.9999)),
                           pack=int(meta.get("pack", 1)))
        tr = lsmod.estimate_traffic(spec, dtype=str(meta.get("dtype", "fp32")),
                                    bytes_per_elem=meta.get("bytes_per_elem"))
    except Exception:  # noqa: BLE001 — telemetry is optional; never break the bench
        return
    if not tr.get("elementwise") or not tr.get("bytes"):
        return  # not a clean stream -> stay silent (roofline inert, never misleading)
    print(f"GEAK_RESULT_BYTES={tr['bytes']}")
    print(f"GEAK_RESULT_DTYPE={tr['dtype']}")


def _do_profile(work: str, meta: dict, kernel: str) -> int:
    """Real Linex instruction profile, GPU-serialized. Best-effort: a missing
    binary / Linex / rocprofv3 yields an actionable message, never a hard failure.

    No external ``profile_bin`` needed: when one is not supplied we BUILD the
    candidate `.co` and compile the diffverify dispatch harness, then profile the
    kernel's own synthetic dispatch (closing the "profile first" loop for a bare
    `.co`). An explicit GEAK_PROFILE_BIN / meta.profile_bin still overrides."""
    try:
        import gpu_lock
        import hotspot
    except Exception as e:  # noqa: BLE001
        print(f"profile: {e}", file=sys.stderr); return 0
    pk = meta.get("profile_kernel") or kernel

    binpath = os.environ.get("GEAK_PROFILE_BIN") or meta.get("profile_bin")
    profcmd = None
    bench_workdir = None
    if not binpath or not os.path.exists(binpath):
        # Real-data route: when a kerncap capture exists, profile the kernel's OWN
        # captured dispatch via ``kerncap replay --hip-launch`` (a real HIP module
        # launch the rocprofv3 instruction sampler can attach to), aligning the
        # profile with the same real memory used for correctness/benchmark. This
        # supersedes the synthetic harness for production kernels (mixed dtypes,
        # strides, pointer-chasing) the heuristic launchspec can't drive.
        capture = meta.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
        if capture and os.path.isdir(capture):
            try:
                arch = meta.get("arch", "gfx942")
                built = build_candidate(work, arch, meta)
                cand, _route = built
                _emit_build_result(built)
                profcmd = _realcap_profile_cmd(
                    capture, cand, int(meta.get("profile_iters", 200)))
            except Exception as e:  # noqa: BLE001
                print("profile: realcap profile-cmd build failed "
                      f"({e})", file=sys.stderr)
                return 0
        else:
            # Auto: build candidate + a dispatch harness binary and profile it.
            try:
                arch = meta.get("arch", "gfx942")
                built = build_candidate(work, arch, meta)
                cand, _route = built
                _emit_build_result(built)
                ref = os.path.join(work, "ref.co")
                shapes = meta.get("shapes", [262144])
                binp, bench_workdir, spec = dv.build_harness_binary(
                    ref, kernel, arch=arch, shapes=shapes,
                    cos_threshold=float(meta.get("cos", 0.9999)),
                    pack=int(meta.get("pack", 1)))
                profcmd = dv.profile_command(binp, cand, ref, spec,
                                             iters=int(meta.get("profile_iters", 50)))
            except Exception as e:  # noqa: BLE001
                print("profile: no GEAK_PROFILE_BIN and auto-bench build failed "
                      f"({e}); set GEAK_PROFILE_BIN to a runnable binary", file=sys.stderr)
                return 0
    # Device fallback: try the worker's own GPU first, then known-good fallback GPU(s)
    # (GEAK_PROFILE_FALLBACK_GPUS, default "0"). The realcap route replays a restored
    # device-memory snapshot, and the device pointers inside it are only valid on the
    # GPU the capture was taken on -- on any other GPU the replay dies with a memory
    # access fault before a sample is taken (reproducible with bare `kerncap replay`,
    # no profiler involved). Benchmarks do not hit this because they run the generated
    # harness rather than the raw snapshot. So a worker off the capture's GPU is
    # EXPECTED to fail here and succeed on the fallback; re-sampling there still gives
    # a real hot-ISA window instead of degrading to structural-only.
    # gpu_lock refuses an unnamed device, so an unset visibility env must not
    # become an empty entry here: it would spend the first attempt raising
    # "physical GPU id required" before the fallback ever runs.
    own = ""
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        own = (os.environ.get(var, "") or "").split(",")[0].strip()
        if own:
            break
    devices = [own] if own else []
    for f in (os.environ.get("GEAK_PROFILE_FALLBACK_GPUS", "0") or "").split(","):
        f = f.strip()
        if f and f not in devices:
            devices.append(f)
    if not devices:
        print("profile: no GPU to profile on; set HIP_VISIBLE_DEVICES or "
              "GEAK_PROFILE_FALLBACK_GPUS", file=sys.stderr)
        return 0
    insts = None
    try:
        for i, dev in enumerate(devices):
            saved = os.environ.get("HIP_VISIBLE_DEVICES")
            os.environ["HIP_VISIBLE_DEVICES"] = dev
            insts = None
            try:
                # Node-wide profiler lock: rocprofv3 / Linex sampling contends on a
                # node-global profiler resource, so concurrent sessions deadlock even on
                # different GPUs. Also take the physical per-GPU lock so profiling can
                # never overlap kerncap timing on this device.
                with gpu_lock.gpu_lock(name="profiler",
                                       timeout=float(os.environ.get("GEAK_GPU_LOCK_WAIT", "1800"))):
                    with gpu_lock.gpu_lock(
                            device=dev,
                            timeout=float(os.environ.get("GEAK_GPU_LOCK_WAIT", "1800"))):
                        try:
                            insts = hotspot.profile_instructions(
                                profcmd or binpath, kernel_filter=pk)
                        finally:
                            # rocprofv3 launches the kerncap replay in a DETACHED
                            # session, so the process-group kill that bounds the ATT
                            # session cannot reach it: a wedged dispatch outlives us
                            # still holding this GPU and poisons the next attempt.
                            # Reap it while the lock is still held, keyed on our own
                            # candidate path so a sibling worker's replay is never
                            # touched (the sweep asm_metrix.sh does between attempts).
                            if not insts and profcmd:
                                _sweep_kerncap_orphans(profcmd.split())
            except Exception as e:  # noqa: BLE001
                print(f"profile: GPU {dev} failed ({e})", file=sys.stderr)
                insts = None
            finally:
                if saved is None:
                    os.environ.pop("HIP_VISIBLE_DEVICES", None)
                else:
                    os.environ["HIP_VISIBLE_DEVICES"] = saved
            if insts:
                print(f"PROFILE device={dev}")
                break
            if i + 1 < len(devices):
                print(f"profile: GPU {dev} yielded no samples -> trying GPU "
                      f"{devices[i + 1]}", file=sys.stderr)
    finally:
        if bench_workdir:
            shutil.rmtree(bench_workdir, ignore_errors=True)
    if not insts:
        print("profile: no instruction samples on any GPU", file=sys.stderr)
        return 3
    for it in hotspot.rank(insts, by="stall_cycles", top=8):
        print(f"PROFILE stall={getattr(it, 'stall_cycles', 0):>9} "
              f"lat={getattr(it, 'latency_cycles', 0):>9}  "
              f"{(getattr(it, 'isa', '') or '')[:48]}")
    base = open(os.path.join(work, "kernel.s")).read()
    anc = hotspot.hot_anchors(base, insts, kernel=kernel, by="stall_cycles")
    if anc:
        begin, end, hot = anc
        print(f"PROFILE hottest_optimizable={getattr(hot, 'isa', '')!r}")
        print(f"GEAK_PROFILE_WINDOW_BEGIN={begin}")
        print(f"GEAK_PROFILE_WINDOW_END={end}")
    return 0


# ---------------------------------------------------------------------------
# Real-data correctness/timing via kerncap (the "realcap" route).
#
# The synthetic ``diffverify`` oracle builds buffers/scalars from `.co` metadata
# heuristics -- fine for elementwise kernels, but it cannot construct a VALID
# launch for production kernels with mixed int8/bf16 buffers, real strides, or
# pointer-chasing (paged attention block tables / kv-cache indices). For those,
# we gate on a REAL dispatch captured once from the kernel's own app (kerncap):
# the captured kernarg + full device-memory snapshot replays the candidate `.co`
# byte-for-byte against the captured baseline (correctness) and times it.
#
# Enabled when ``GEAK_CAPTURE_DIR`` (or ``meta.capture``) points at a kerncap
# capture dir. The candidate is the ABI-preserving patch-route `.co` from
# ``build_candidate`` (kerncap accepts it because its AMDGPU-note kernarg size
# matches the capture). Each kerncap call is bounded by ``GEAK_REALCAP_TIMEOUT``
# (seconds) so a stalled replay can never hang an unattended team run.
# ---------------------------------------------------------------------------

class ReplayAddressConflict(RuntimeError):
    """Captured device VA could not be re-reserved in the replay process."""


_REPLAY_ADDRESS_CONFLICT = (
    "relocation detected",
    "reserve failed",
)


def _replay_address_conflict(output: str | None) -> bool:
    low = (output or "").lower()
    return any(marker in low for marker in _REPLAY_ADDRESS_CONFLICT)


def _remaining_timeout(timeout: float, deadline: float | None) -> float:
    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired("realcap session", timeout)
    return max(0.1, min(float(timeout), remaining))


def _sweep_kerncap_orphans(args: list[str]) -> None:
    """Kill only replay processes for this capture/candidate on our locked GPU."""
    import gpu_lock
    identity = None
    try:
        identity = gpu_lock._device_identity()
        gpu_pids = {
            item["pid"] for item in gpu_lock._kfd_processes(identity)
        }
    except Exception:  # noqa: BLE001 - cleanup remains best-effort
        gpu_pids = set()
    keys = [str(value) for value in args if "/" in str(value)]
    for pid in gpu_pids:
        try:
            cmdline = (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(
                b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "kerncap-replay" not in cmdline:
            continue
        if keys and not any(key in cmdline for key in keys):
            continue
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, 9)
    # Invisible KFD queues cannot be killed; wait briefly so the next preflight
    # is less likely to fail closed on our own residue.
    if identity is not None:
        with contextlib.suppress(Exception):
            gpu_lock.wait_for_kfd_idle(identity.get("ordinal"))


def _resolve_kerncap_cli() -> str:
    """Resolve a live kerncap CLI, preferring the active Python environment."""
    candidates = [
        os.environ.get("GEAK_KERNCAP_BIN", ""),
        str(Path(sys.executable).resolve().parent / "kerncap"),
        "/opt/venv/bin/kerncap",
        shutil.which("kerncap") or "",
    ]
    checked: list[str] = []
    for value in candidates:
        if not value or value in checked:
            continue
        checked.append(value)
        if Path(value).is_file() and os.access(value, os.X_OK):
            return value
    raise FileNotFoundError(
        "kerncap CLI not found; checked: " + ", ".join(checked))


def _kerncap(args: list[str], timeout: int, lock: bool = False, *,
             formal: bool = False, deadline: float | None = None,
             retry_state: dict | None = None) -> str:
    """Run ``kerncap`` with standardized transient retry.

    VA-faithful replay occasionally fails before comparing outputs (e.g. address
    reservation/relocation failures or ``0 of 0 regions identical``). Treat these as
    infrastructure transients and retry a few times before returning the final output.
    Real mismatches like ``11 of 12 regions identical`` are NOT transient.
    """
    retries = (1 if formal else
               max(1, int(os.environ.get("GEAK_KERNCAP_RETRIES", "3"))))
    retry_sleep = float(os.environ.get("GEAK_KERNCAP_RETRY_SLEEP", "5"))

    def _is_transient(out: str) -> bool:
        low = (out or "").lower()
        return ("0 of 0 regions identical" in low
                or "relocation detected" in low
                or "reserve failed" in low
                or "replay exited with code 1" in low)

    def _run_once():
        import gpu_lock
        try:
            cp = gpu_lock.run_process_group(
                [_resolve_kerncap_cli(), *args],
                timeout=_remaining_timeout(timeout, deadline),
                capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            _sweep_kerncap_orphans(args)
            raise
        out = (cp.stdout or "") + "\n" + (cp.stderr or "")
        return cp.returncode, out

    def _run_with_retry():
        last = ""
        for i in range(retries):
            returncode, last = _run_once()
            valid_validation_failure = (
                args and args[0] == "validate"
                and bool(re.search(r"\d+\s+of\s+\d+\s+regions identical", last))
                and bool(re.search(r"Result:\s*FAIL", last)))
            transient = _is_transient(last)
            if returncode == 0 and not transient:
                return last
            if valid_validation_failure:
                return last
            if not transient:
                _sweep_kerncap_orphans(args)
                raise RuntimeError(
                    f"kerncap {' '.join(args[:2])} exited {returncode}: {last[-1000:]}")
            if retry_state is not None:
                retry_state["transient_failures"] = (
                    int(retry_state.get("transient_failures", 0)) + 1)
            if i + 1 < retries:
                print(f"realcap: transient kerncap failure; retry {i + 1}/{retries}", file=sys.stderr)
                try:
                    time.sleep(min(retry_sleep, _remaining_timeout(retry_sleep, deadline)))
                except Exception:
                    pass
        _sweep_kerncap_orphans(args)
        raise RuntimeError(
            f"kerncap transient failure exhausted retries: {last[-1000:]}")

    if not lock:
        return _run_with_retry()
    import gpu_lock
    with gpu_lock.gpu_lock(timeout=float(os.environ.get("GEAK_GPU_LOCK_WAIT", "1800"))):
        return _run_with_retry()


def _realcap_profile_cmd(capture: str, cand: str, iters: int) -> str:
    """Whitespace-split command (for ``hotspot.profile_instructions`` / Linex) that
    replays the captured real dispatch of the candidate `.co` through a HIP module
    launch -- the dispatch path rocprofv3 instruction sampling can attach to (the
    raw-AQL HSA path is not reliably hooked). Profiles the SAME real kernarg +
    device-memory snapshot used for correctness/benchmark, so the hot window
    reflects the production launch rather than a synthetic one."""
    kc = shlex.quote(_resolve_kerncap_cli())
    return (f"{kc} replay {capture} --hsaco {cand} --hip-launch "
            f"--iterations {max(1, int(iters))}")


def _parse_validate(out: str) -> tuple[bool, int, int]:
    """(passed, regions_identical, regions_total) from a ``kerncap validate``."""
    m = re.search(
        r"(\d+)\s+of\s+(\d+)\s+regions (?:identical|equivalent)", out)
    ident = int(m.group(1)) if m else 0
    total = int(m.group(2)) if m else 0
    passed = bool(re.search(r"Result:\s*PASS", out)) and total > 0 and ident == total
    return passed, ident, total


def _parse_replay_timing(out: str) -> dict | None:
    """Per-launch GPU time stats (us) from ``kerncap replay --json``
    (``{"timing": {"average","min","max"}}``). The **min** is the steady-state floor
    -- far less tail/contention-sensitive than the average we used before (the average
    let ~1% real gains wash out at the noise floor). Falls back to a human-readable
    ``Average GPU time: N us`` line if JSON isn't present."""
    def g(k: str):
        m = re.search(rf'"{k}"\s*:\s*([\d.]+)', out)
        return float(m.group(1)) if m else None
    avg, mn, mx = g("average"), g("min"), g("max")
    if avg is None and mn is None:
        m = re.search(r"(?:Average GPU time|Mean|Median)\s*:?\s*([\d.]+)\s*us", out)
        if m:
            avg = float(m.group(1))
    if avg is None and mn is None:
        return None
    return {"avg": avg, "min": mn, "max": mx}


def _replay_point_us(timing: dict | None) -> float | None:
    """The discriminating point estimate: steady-state ``min``, else ``avg``."""
    if not timing:
        return None
    return timing.get("min") or timing.get("avg")


def _realcap_repeats() -> int:
    """Cross-invocation replay count for realcap timing."""
    return max(1, int(os.environ.get("GEAK_REALCAP_REPEATS", "9")))


def _realcap_cache_max_cov() -> float:
    """Maximum baseline COV considered stable enough to reuse."""
    return float(os.environ.get("GEAK_REALCAP_CACHE_MAX_COV", "0.10"))


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json_write(path: str, value: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _runtime_versions() -> dict[str, str]:
    def version(argv: list[str]) -> str:
        try:
            cp = subprocess.run(
                argv, capture_output=True, text=True, timeout=10, check=False)
            text = ((cp.stdout or "") + "\n" + (cp.stderr or "")).strip()
            if cp.returncode != 0:
                detail = text.splitlines()[-1][:240] if text else "no output"
                return f"unavailable (rc={cp.returncode}): {detail}"
            return text.splitlines()[0][:300] if text else "available (version unknown)"
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"unavailable: {exc}"

    def kerncap_version() -> str:
        try:
            from importlib.metadata import PackageNotFoundError, version as package_version
            try:
                return package_version("kerncap")
            except PackageNotFoundError:
                pass
        except ImportError:
            pass
        executable = shutil.which("kerncap")
        if executable:
            reported = version([executable, "--version"])
            if not reported.startswith("unavailable"):
                return reported
        root = None
        for parent in Path(__file__).resolve().parents:
            cand = parent / "perf_knowledge" / "expert_skills" / "kerncap"
            if (cand / "ensure_kerncap.sh").is_file():
                root = cand
                break
        if root is None:
            return "unavailable (package metadata, executable, and git commit absent)"
        try:
            cp = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10, check=False)
            commit = cp.stdout.strip()
            if cp.returncode == 0 and commit:
                return f"git:{commit}"
        except (OSError, subprocess.TimeoutExpired):
            pass
        return "unavailable (package metadata, executable, and git commit absent)"

    rocm_version = os.environ.get("ROCM_VERSION", "")
    if not rocm_version:
        for path in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
            try:
                rocm_version = Path(path).read_text().strip()
                if rocm_version:
                    break
            except OSError:
                continue
    return {
        "kerncap": kerncap_version(),
        "rocm": rocm_version or version([shutil.which("hipcc") or "hipcc", "--version"]),
    }


def _capture_identity(capture: str) -> str:
    """Full content identity for immutable formal capture evidence.

    Must iterate files in the same global sorted order as
    ``kerncap.pair_harness._capture_identity`` and the generated
    ``run_harness.py`` (whose value is baked into the harness manifest),
    otherwise the correctness cross-check compares digests built from
    different file orderings (e.g. top-level ``memory_regions.json`` vs the
    ``memory/`` subdir) and always mismatches.
    """
    capture = Path(_capture_asset_dir(capture)).resolve()
    digest = hashlib.sha256()
    for path in sorted(item for item in capture.rglob("*") if item.is_file()):
        rel = path.relative_to(capture).as_posix()
        if rel == "output" or rel.startswith("output/"):
            continue
        stat_result = path.stat()
        # Size-only (NOT mtime): must match the authoritative
        # kerncap.pair_harness._capture_identity, the generated run_harness.py,
        # and the value baked into harness_manifest.json. Including st_mtime_ns
        # here made the generated-persistent correctness cross-check
        # (correctness.capture_identity_sha256 vs this digest) mismatch for
        # every capture, since mtime is content-independent and absent from the
        # manifest side.
        digest.update(
            f"{rel}\0{stat_result.st_size}\n".encode())
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _realcap_cache_valid(d: dict, capture: str, iters: int, repeats: int,
                         work: str | None = None) -> tuple[bool, str]:
    """Return whether a cached baseline matches the current measurement contract."""
    if int(d.get("protocol_version", 0)) != 2 or d.get("screening_only") is not True:
        return False, "legacy/non-screening cache"
    samples = d.get("samples") or []
    if len(samples) < repeats:
        return False, f"only {len(samples)} samples for requested repeats={repeats}"
    if int(d.get("iters", 0)) < int(iters):
        return False, f"cached iters={d.get('iters')} < requested iters={iters}"
    if int(d.get("repeats", 0)) < repeats:
        return False, f"cached repeats={d.get('repeats')} < requested repeats={repeats}"
    if d.get("point_estimator") not in ("min", "steady_state_min"):
        return False, "missing/unsupported point_estimator"
    cached_capture = d.get("capture")
    if cached_capture and os.path.abspath(str(cached_capture)) != os.path.abspath(capture):
        return False, "cached capture path differs"
    if d.get("restore_env") != _requested_restore_env():
        return False, "replay restore mode/flush differs"
    max_age = int(os.environ.get("GEAK_REALCAP_CACHE_MAX_AGE", "1800"))
    created_at = float(d.get("created_at", 0))
    if not created_at or time.time() - created_at > max_age:
        return False, "cache expired"
    if work:
        ref = os.path.join(work, "ref.co")
        if not os.path.isfile(ref) or d.get("baseline_sha256") != _sha256_file(ref):
            return False, "baseline code object differs"
        if d.get("capture_identity_sha256") != _capture_identity(capture):
            return False, "capture identity differs"
        import gpu_lock
        if d.get("physical_gpu_uuid") != gpu_lock._device_identity()["uuid"]:
            return False, "physical GPU differs"
    cov = float(d.get("cov", 0.0))
    max_cov = _realcap_cache_max_cov()
    if cov > max_cov:
        return False, f"cached cov={cov:.4g} > max={max_cov:.4g}"
    try:
        float(d["median_us"])
    except Exception:  # noqa: BLE001
        return False, "missing/invalid median_us"
    return True, "ok"


def _realcap_measure(capture: str, work: str, cand: str | None, iters: int,
                     timeout: int):
    """Time the dispatch over ``GEAK_REALCAP_REPEATS`` (default 9) gpu_lock-serialized
    replay invocations, each reporting its within-run steady-state min; return
    ``(median_us, cov, samples)``. Repeats expose the cross-invocation run-to-run
    variance (hsa_init + memory restore + any residual contention) that a single
    invocation hides -- so the reported COV is REAL, not hardcoded, and the gate can be
    noise-aware instead of rejecting genuine sub-noise gains."""
    repeats = _realcap_repeats()
    args = ["replay", capture]
    if cand:
        args += ["--hsaco", cand]
    args += ["--iterations", str(max(1, iters)), "--json"]
    samples: list[float] = []
    for _ in range(repeats):
        u = _replay_point_us(_parse_replay_timing(_kerncap(args, timeout, lock=True)))
        if u:
            samples.append(u)
    if not samples:
        return None, None, []
    med = statistics.median(samples)
    mean = statistics.mean(samples)
    cov = (statistics.pstdev(samples) / mean) if len(samples) > 1 and mean > 0 else 0.0
    return med, cov, samples


def _formal_point_us(timing: dict | None, estimator: str) -> float | None:
    if not timing:
        return None
    if estimator == "average":
        return timing.get("avg")
    if estimator == "min":
        return timing.get("min")
    raise ValueError(f"unsupported formal estimator: {estimator}")


def _realcap_timing_once(capture: str, cand: str | None, iters: int,
                         timeout: int, deadline: float | None = None,
                         retry_state: dict | None = None,
                         formal: bool = True) -> dict:
    args = ["replay", capture]
    if cand:
        args += ["--hsaco", cand]
    args += ["--iterations", str(max(1, iters)), "--json"]
    timing = _parse_replay_timing(_kerncap(
        args, timeout, lock=False, formal=formal, deadline=deadline,
        retry_state=retry_state))
    if not timing:
        raise RuntimeError("kerncap replay returned no timing JSON")
    return timing


def _bootstrap_median_ci(values: list[float], samples: int = 2000,
                         seed: int = 0) -> tuple[float, float]:
    """Deterministic block bootstrap CI for positive speedup ratios."""
    logs = [math.log(float(value)) for value in values if value and value > 0]
    if not logs:
        return 0.0, 0.0
    if len(logs) == 1:
        point = math.exp(logs[0])
        return point, point
    rng = random.Random(seed)
    boots = []
    for _ in range(max(200, samples)):
        draw = [logs[rng.randrange(len(logs))] for _ in logs]
        boots.append(math.exp(statistics.median(draw)))
    boots.sort()
    lo = boots[int(0.025 * (len(boots) - 1))]
    hi = boots[int(0.975 * (len(boots) - 1))]
    return lo, hi


def _looks_bimodal(values: list[float]) -> bool:
    """Conservative two-platform detector; never silently MAD-drops a platform."""
    ordered = sorted(float(value) for value in values if value and value > 0)
    if len(ordered) < 5:
        return False
    med = statistics.median(ordered)
    gaps = [(ordered[i + 1] - ordered[i], i) for i in range(len(ordered) - 1)]
    gap, index = max(gaps)
    left, right = index + 1, len(ordered) - index - 1
    return left >= 2 and right >= 2 and med > 0 and gap / med >= 0.10


def _paired_block(capture: str, cand: str | None, iters: int, timeout: int,
                  order: str, estimator: str, deadline: float | None = None,
                  retry_state: dict | None = None,
                  formal: bool = True) -> dict:
    observations = []
    for label in order:
        timing = _realcap_timing_once(
            capture, cand if label == "B" else None, iters, timeout,
            deadline, retry_state, formal)
        point = _formal_point_us(timing, estimator)
        if not point:
            raise RuntimeError(f"kerncap returned no {estimator} timing")
        observations.append({"label": label, "point_us": point, "timing": timing})
    a_values = [item["point_us"] for item in observations if item["label"] == "A"]
    b_values = [item["point_us"] for item in observations if item["label"] == "B"]
    base = statistics.median(a_values)
    candidate = statistics.median(b_values)
    return {
        "order": order,
        "baseline_us": base,
        "candidate_us": candidate,
        "speedup": base / candidate,
        "observations": observations,
    }


def _realcap_screening_paired(capture: str, cand: str, iters: int,
                              timeout: int, deadline: float | None = None) -> dict:
    """Cheap fresh paired nomination signal; never commit-eligible."""
    blocks = max(2, int(os.environ.get("GEAK_REALCAP_SCREENING_BLOCKS", "2")))
    estimator = os.environ.get(
        "GEAK_REALCAP_SCREENING_ESTIMATOR",
        os.environ.get("GEAK_REALCAP_FORMAL_ESTIMATOR", "average")).lower()
    retry_state = {"transient_failures": 0}
    measured = []
    for index in range(blocks):
        order = "ABBA" if index % 2 == 0 else "BAAB"
        measured.append(_paired_block(
            capture, cand, iters, timeout, order, estimator,
            deadline, retry_state, formal=False))
    speedups = [block["speedup"] for block in measured]
    mean_speedup = statistics.mean(speedups)
    speedup_cv = (statistics.pstdev(speedups) / mean_speedup
                  if len(speedups) > 1 and mean_speedup > 0 else 0.0)
    max_min_ratio = float(os.environ.get(
        "GEAK_REALCAP_SCREENING_MAX_MIN_RATIO", "10"))
    avg_min_ratio = float(os.environ.get(
        "GEAK_REALCAP_SCREENING_AVG_MIN_RATIO", "3"))
    contaminated_observations = 0
    for block in measured:
        for observation in block["observations"]:
            timing = observation.get("timing") or {}
            minimum = timing.get("min")
            average = timing.get("avg")
            maximum = timing.get("max")
            if minimum and minimum > 0 and (
                    (maximum is not None and maximum / minimum > max_min_ratio)
                    or (average is not None
                        and average / minimum > avg_min_ratio)):
                contaminated_observations += 1
    contaminated = (
        contaminated_observations > 0 or _looks_bimodal(speedups))
    return {
        "protocol": "screening_paired",
        "screening_only": True,
        "estimator": estimator,
        "blocks": measured,
        "baseline_us_median": statistics.median(
            block["baseline_us"] for block in measured),
        "candidate_us_median": statistics.median(
            block["candidate_us"] for block in measured),
        "speedup_estimate": math.exp(statistics.median(
            [math.log(value) for value in speedups])),
        "speedup_cv": speedup_cv,
        "contaminated": contaminated,
        "contaminated_observations": contaminated_observations,
        "transient_failures": retry_state["transient_failures"],
    }


def _verify_generated_persistent_identity(
        binary: str, capture: str, candidate: str,
        baseline: str | None = None) -> None:
    project = Path(binary).resolve().parent.parent
    manifest_path = project / "harness_manifest.json"
    stamp_path = Path(f"{Path(binary).resolve()}.source.sha256")
    try:
        manifest = json.loads(manifest_path.read_text())
        expected_replay = manifest["replay_source_sha256"]
        identity_checks = {
            project / "verify_hsaco.hip": expected_replay,
            stamp_path: expected_replay,
        }
        for path, expected in identity_checks.items():
            actual = (path.read_text().strip()
                      if path == stamp_path else _sha256_file(str(path)))
            if actual != expected:
                raise RuntimeError(
                    f"generated persistent build identity mismatch: {path}")
        from kerncap import pair_harness
        generated_capture_identity = pair_harness._capture_identity(
            Path(_capture_asset_dir(capture)))
        if generated_capture_identity != manifest["capture_identity_sha256"]:
            raise RuntimeError(
                "generated persistent capture identity changed after build")
        expected_modules = {
            manifest["reference_sha256"],
            manifest["optimized_sha256"],
        }
        for baseline_env in (
                "GEAK_SCREENING_BASELINE_HSACO",
                "GEAK_FORMAL_BASELINE_HSACO"):
            external_baseline = os.environ.get(baseline_env, "").strip()
            if not external_baseline:
                continue
            external_baseline = os.path.realpath(external_baseline)
            if not os.path.isfile(external_baseline):
                raise RuntimeError(
                    f"configured performance baseline disappeared before launch: "
                    f"{external_baseline}")
            expected_modules.add(_sha256_file(external_baseline))
        if (_sha256_file(str(project / "ref.co"))
                != manifest["reference_sha256"]
                or _sha256_file(str(project / "opt.co"))
                != manifest["optimized_sha256"]):
            raise RuntimeError(
                "generated persistent project modules changed after build")
        used_modules = [_sha256_file(candidate)]
        if baseline:
            used_modules.append(_sha256_file(baseline))
        if any(value not in expected_modules for value in used_modules):
            raise RuntimeError(
                "generated persistent launch module is not manifest-bound")
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"generated persistent identity verification failed: {exc}") from exc


def _generated_persistent_correctness(
        binary: str, capture: str, candidate: str, timeout: int,
        deadline: float | None = None) -> dict:
    """Run the manifest-bound generated correctness oracle in a private view."""
    import gpu_lock

    _verify_generated_persistent_identity(binary, capture, candidate)
    project = Path(binary).resolve().parent.parent
    runner = project / "run_harness.py"
    artifacts = project / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    fd, output_name = tempfile.mkstemp(
        prefix="correctness-result-", suffix=".json", dir=str(artifacts))
    os.close(fd)
    output_path = Path(output_name)
    output_path.unlink()
    try:
        process = gpu_lock.run_process_group([
            sys.executable, str(runner),
            "--binary", str(Path(binary).resolve()),
            "--correctness-only",
            "--timeout", str(max(1, int(_remaining_timeout(timeout, deadline)))),
            "--output", str(output_path),
        ], timeout=_remaining_timeout(timeout, deadline),
            capture_output=True, text=True)
        if process.returncode not in (0, 1):
            raise RuntimeError(
                f"generated correctness exited {process.returncode}: "
                f"{(process.stderr or '')[-2000:]}")
        try:
            payload = json.loads(output_path.read_text())
            correctness = payload["correctness"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"generated correctness returned invalid evidence: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(correctness, dict):
            raise RuntimeError(
                "generated correctness returned non-object evidence")
        if (payload.get("schema_version") != 2
                or payload.get("backend") != "generated-capture-harness"):
            raise RuntimeError(
                "generated correctness report schema/backend is unsupported")
        status = str(correctness.get("status", "")).lower()
        expected_returncode = 0 if status == "pass" else 1
        if status not in ("pass", "fail") or process.returncode != expected_returncode:
            raise RuntimeError(
                "generated correctness status/exit-code contract mismatch")
        try:
            regions_total = int(correctness.get("regions_total", 0))
            regions_equivalent = int(
                correctness.get("regions_equivalent", -1))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "generated correctness region counts are invalid") from exc
        if (correctness.get("backend") != "generated-persistent"
                or correctness.get("method")
                != "private_capture_view_baseline_candidate"
                or regions_total <= 0
                or not re.fullmatch(
                    r"[0-9a-f]{64}",
                    str(correctness.get("reference_output_sha256", "")),
                    flags=re.IGNORECASE)
                or not re.fullmatch(
                    r"[0-9a-f]{64}",
                    str(correctness.get("candidate_output_sha256", "")),
                    flags=re.IGNORECASE)
                or (correctness.get("validation_policy_sha256")
                    and not re.fullmatch(
                        r"[0-9a-f]{64}",
                        str(correctness["validation_policy_sha256"]),
                        flags=re.IGNORECASE))):
            raise RuntimeError(
                "generated correctness evidence contract is incomplete")
        if status == "pass" and regions_equivalent != regions_total:
            raise RuntimeError(
                "generated correctness pass has incomplete region equivalence")
        actual_capture = _capture_identity(capture)
        if correctness.get("capture_identity_sha256") != actual_capture:
            raise RuntimeError(
                "generated correctness capture identity mismatch")
        return correctness
    finally:
        output_path.unlink(missing_ok=True)


@functools.lru_cache(maxsize=8)
def _numa_prefix_for_device(visible: str) -> tuple[str, ...]:
    import gpu_lock
    from realcap.telemetry import numa_bind_prefix
    try:
        bdf = gpu_lock._device_identity()["bdf"]
    except Exception:
        return ()
    return tuple(numa_bind_prefix(bdf))


def _formal_numa_prefix() -> list[str]:
    """Opt-in CPU/memory binding to the measured GPU's NUMA node."""
    if os.environ.get("GEAK_REALCAP_NUMA_BIND", "0").lower() not in (
            "1", "true", "yes"):
        return []
    return list(_numa_prefix_for_device(
        os.environ.get("HIP_VISIBLE_DEVICES", "")))


RESTORE_CONTRACT_KEYS = (
    "restore_requested_mode", "restore_mode", "restore_fallback_reason",
    "restore_flush_requested_bytes", "restore_flush_bytes",
    "restore_flush_fallback_reason", "restore_idle_us", "restore_idle_ratio",
    # Clean-cold read flush (kerncap KERNCAP_RESTORE_READ_FLUSH_BYTES): a write-only
    # flush leaves L2/MALL dirty and inflates speedups of streaming (nt) candidates,
    # so results with and without the read flush must never be pooled.
    "restore_read_flush_requested_bytes", "restore_read_flush_bytes")
READ_FLUSH_KEYS = ("restore_read_flush_requested_bytes", "restore_read_flush_bytes")


def _requested_restore_env() -> dict:
    """The restore configuration this process asks the replay harness for.

    kerncap's replay harness reads ``KERNCAP_RESTORE_MODE`` (``device`` by
    default, ``host`` for the legacy pageable H2D restore) and
    ``KERNCAP_RESTORE_FLUSH_BYTES`` / ``KERNCAP_RESTORE_IDLE_US`` /
    ``KERNCAP_RESTORE_IDLE_RATIO`` (cache flush and pre-launch idle gap;
    device-mode defaults 512 MiB / 2000 us / 2.0, host-mode defaults 0). The
    values are part of the measurement
    contract: results measured under different settings must not be pooled.
    """
    return {
        "restore_mode": (os.environ.get("KERNCAP_RESTORE_MODE", "").strip().lower()
                         or "device"),
        "restore_flush_bytes": os.environ.get(
            "KERNCAP_RESTORE_FLUSH_BYTES", "").strip() or "default",
        "restore_idle_us": os.environ.get(
            "KERNCAP_RESTORE_IDLE_US", "").strip() or "default",
        "restore_idle_ratio": os.environ.get(
            "KERNCAP_RESTORE_IDLE_RATIO", "").strip() or "default",
        "restore_read_flush_bytes": os.environ.get(
            "KERNCAP_RESTORE_READ_FLUSH_BYTES", "").strip() or "default",
    }


def _restore_contract_from_payload(payload: dict) -> dict:
    """Extract the restore contract the replay binary actually applied."""
    execution = payload.get("execution") if isinstance(payload, dict) else None
    execution = execution if isinstance(execution, dict) else {}
    if not execution.get("restore_mode"):
        # Harnesses built before restore modes existed always restored from
        # the host blob and report no restore fields.
        return {
            "restore_requested_mode": "host",
            "restore_mode": "host",
            "restore_fallback_reason": None,
            "restore_flush_requested_bytes": 0,
            "restore_flush_bytes": 0,
            "restore_flush_fallback_reason": None,
            "restore_idle_us": 0,
            "restore_idle_ratio": 0.0,
            "restore_read_flush_requested_bytes": 0,
            "restore_read_flush_bytes": 0,
            "restore_contract_source": "legacy_harness_without_restore_fields",
        }
    contract = {key: execution.get(key) for key in RESTORE_CONTRACT_KEYS}
    if all(execution.get(key) is None for key in READ_FLUSH_KEYS):
        # Harness built before the read flush existed: write-only flush (dirty cold).
        for key in READ_FLUSH_KEYS:
            contract[key] = 0
        contract["restore_read_flush_source"] = "not_reported_pre_read_flush_harness"
    if contract["restore_mode"] not in ("device", "host"):
        raise RuntimeError(
            f"replay harness reported unknown restore_mode "
            f"{contract['restore_mode']!r}")
    contract["restore_contract_source"] = "replay_json"
    # Observed idle per launch (varies with kernel time); informative only, so
    # it is kept out of the comparable contract keys.
    contract["restore_idle_applied_us_mean"] = execution.get(
        "restore_idle_applied_us_mean")
    return contract


def _merge_restore_contracts(results: list[dict]) -> dict:
    """One restore contract for a session; flags mixed restore paths."""
    contracts = [result.get("restore") for result in results
                 if isinstance(result.get("restore"), dict)]
    if not contracts:
        # Callers/fixtures that report no restore contract at all.
        return {"restore_mode": "unknown", "restore_consistent": True,
                "restore_contract_source": "not_reported"}
    if len(contracts) != len(results):
        merged = dict(contracts[0])
        merged.update({"restore_mode": "mixed", "restore_consistent": False})
        return merged
    unique = []
    for contract in contracts:
        comparable = {key: contract.get(key) for key in RESTORE_CONTRACT_KEYS}
        if comparable not in unique:
            unique.append(comparable)
    merged = dict(contracts[0])
    merged["restore_consistent"] = len(unique) == 1
    if len(unique) > 1:
        merged["restore_mode"] = "mixed"
        merged["restore_observed"] = unique
    return merged


def _restore_description(contract: dict) -> str:
    mode = contract.get("restore_mode")
    if mode == "device":
        path = "device-to-device copy from a pristine VRAM snapshot"
    elif mode == "host":
        path = "host-to-device copy from the pageable host blob"
    else:
        path = f"restore path {mode!r}"
    idle = int(contract.get("restore_idle_us") or 0)
    ratio = float(contract.get("restore_idle_ratio") or 0.0)
    flush = int(contract.get("restore_flush_bytes") or 0)
    read_flush = int(contract.get("restore_read_flush_bytes") or 0)
    extra = ""
    if idle or ratio:
        extra += (f"; then host idle max({idle} us, {ratio:g} x "
                  "(previous kernel + restore time))" if ratio
                  else f"; then {idle} us host idle")
    if flush:
        extra += f"; then {flush}-byte device scratch fill"
    if read_flush:
        extra += f"; then {read_flush}-byte clean-cold read flush (no dirty lines left)"
    elif flush:
        extra += " (write-only flush: dirty cache, not clean cold)"
    if extra:
        extra += " (outside the timed window)"
    return f"all captured regions before every launch ({path}{extra})"


def _restore_contract_fields(contract: dict) -> dict:
    fields = {key: contract.get(key) for key in RESTORE_CONTRACT_KEYS}
    fields["restore_consistent"] = contract.get("restore_consistent", True)
    fields["restore_contract_source"] = contract.get("restore_contract_source")
    fields["restore_idle_applied_us_mean"] = contract.get(
        "restore_idle_applied_us_mean")
    fields["restore_requested_env"] = _requested_restore_env()
    if "restore_observed" in contract:
        fields["restore_observed"] = contract["restore_observed"]
    fields["memory_restore"] = _restore_description(contract)
    return fields


def _hip_abi_persistent_run(capture: str, candidate: str, iters: int,
                            blocks: int, timeout: int,
                            deadline: float | None = None,
                            formal: bool = False,
                            baseline: str | None = None,
                            binary: str | None = None,
                            start_index: int = 0) -> dict:
    """Run all alternating blocks with both HIP modules resident in one process."""
    warmup = max(0, int(os.environ.get("GEAK_HIP_ABI_WARMUP", "20")))
    if formal:
        # GEAK_HIP_ABI_FORMAL_MIN_WARMUP (warm-up *pairs*, default 200 = 400
        # launches): floor for formal sessions. Every runner process has a
        # count-based start-up artifact -- every 16th launch takes 40-60 us for
        # the first ~330-340 launches (measured on MI300X/ROCm 7.2 for FlyDSL
        # rmsnorm and HIP wvSplitK, independent of the idle gap). With the
        # screening default of 20 pairs it lands in the first timed observation
        # and pushes p95/median of a ~15 us kernel past 3 (contaminated). 200
        # pairs cover it with margin; long kernels are unaffected either way.
        # See docs/small_kernel_formal_dev_log.md.
        warmup = max(warmup, int(os.environ.get(
            "GEAK_HIP_ABI_FORMAL_MIN_WARMUP", "200")))
    replay_args = [_capture_asset_dir(capture) if binary else capture]
    if baseline:
        replay_args.extend(["--hsaco", baseline])
    replay_args.extend([
        "--paired-hsaco", candidate,
        "--paired-blocks", str(max(1, blocks)),
        "--paired-warmup", str(warmup),
        "--paired-start-index", str(max(0, start_index)),
        "--iterations", str(max(1, iters)),
        "--json",
    ])
    if binary:
        import gpu_lock
        _verify_generated_persistent_identity(
            binary, capture, candidate, baseline)
        attempts = max(1, int(os.environ.get(
            "GEAK_REPLAY_ADDRESS_ATTEMPTS", "3")))
        prefix = _formal_numa_prefix() if formal else []
        for attempt in range(1, attempts + 1):
            process = gpu_lock.run_process_group(
                [*prefix, binary, *replay_args],
                timeout=_remaining_timeout(timeout, deadline),
                capture_output=True, text=True)
            if not process.returncode:
                break
            stderr_tail = (process.stderr or "")[-2000:]
            if not _replay_address_conflict(process.stderr):
                raise RuntimeError(
                    f"generated persistent harness exited {process.returncode}: "
                    f"{stderr_tail}")
            if attempt < attempts:
                print("realcap: replay address conflict; fresh-process retry "
                      f"{attempt}/{attempts - 1}", file=sys.stderr)
                continue
            raise ReplayAddressConflict(
                f"replay address conflict persisted after {attempts} fresh "
                "processes (captured VA range unavailable before any code "
                f"object is loaded; not a GPU-health or candidate fault): "
                f"{stderr_tail}")
        out = process.stdout
    else:
        out = _kerncap(
            ["replay", *replay_args], timeout, lock=False,
            formal=formal, deadline=deadline)
    try:
        payload, _end = json.JSONDecoder().raw_decode(out.lstrip())
        paired = payload["paired"]
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"kerncap persistent HIP ABI returned invalid JSON: {exc}") from exc
    restore = _restore_contract_from_payload(payload)
    if restore.get("restore_fallback_reason"):
        print("realcap: replay restore fell back to host mode: "
              f"{restore['restore_fallback_reason']}", file=sys.stderr)

    estimator = str(os.environ.get(
        "GEAK_REALCAP_DEVICE_ESTIMATOR", "median")).strip().lower()
    if estimator not in {"trimmed_mean_5pct", "median", "min"}:
        raise RuntimeError(
            "GEAK_REALCAP_DEVICE_ESTIMATOR must be "
            "trimmed_mean_5pct, median, or min")
    normalized = []
    for block in paired.get("blocks", []):
        observations = []
        for observation in block.get("observations", []):
            raw_ns = observation.get("raw_ns") or []
            raw_us = [float(value) / 1000.0 for value in raw_ns]
            avg = float(observation["average_us"])
            timing_min = min(raw_us) if raw_us else avg
            timing_p5 = _lower_quantile(raw_us, 0.05) if raw_us else None
            timing_median = float(observation.get(
                "median_us",
                statistics.median(raw_us) if raw_us else avg))
            if estimator == "min":
                point = timing_min
            elif estimator == "median":
                point = timing_median
            else:
                point = float(observation.get("trimmed_mean_us", avg))
            observations.append({
                "label": observation["label"],
                "point_us": point,
                "estimator": estimator,
                "contaminated": bool(observation.get("contaminated", False)),
                "timing": {
                    "avg": avg,
                    "min": timing_min,
                    "p5": timing_p5,
                    "max": max(raw_us) if raw_us else avg,
                    "median": timing_median,
                    "p95": observation.get("p95_us"),
                    "max_to_median": observation.get("max_to_median"),
                    "p95_to_median": observation.get("p95_to_median"),
                    "trimmed_mean_to_median": observation.get(
                        "trimmed_mean_to_median"),
                },
            })
        baseline_points = [
            observation["point_us"] for observation in observations
            if observation["label"] == "A"]
        candidate_points = [
            observation["point_us"] for observation in observations
            if observation["label"] == "B"]
        if baseline_points and candidate_points:
            baseline_us = statistics.mean(baseline_points)
            candidate_us = statistics.mean(candidate_points)
        else:
            # Compatibility with older/minimal replay JSON. Production generated
            # harnesses emit raw observations; fixtures and legacy binaries may
            # expose only the already device-timed block summary.
            baseline_us = float(block["baseline_us"])
            candidate_us = float(block["candidate_us"])
        normalized.append({
            "order": block["order"],
            "baseline_us": baseline_us,
            "candidate_us": candidate_us,
            "speedup": baseline_us / candidate_us,
            "contaminated": any(
                observation["contaminated"] for observation in observations),
            "observations": observations,
        })
    if len(normalized) != blocks:
        raise RuntimeError(
            f"kerncap persistent HIP ABI returned {len(normalized)} blocks, "
            f"expected {blocks}")
    return {
        "blocks": normalized,
        "estimator": estimator,
        "timing_scope": "hip_event_launch_to_complete",
        "contaminated": bool(
            paired.get("contaminated", False)
            or any(block["contaminated"] for block in normalized)),
        "contaminated_observations": int(
            paired.get("contaminated_observations", 0)),
        "warmup_iterations_per_module": paired.get(
            "warmup_iterations_per_module", warmup),
        "restore": restore,
    }


def _screening_baseline_hsaco(capture: str) -> str:
    """Resolve the performance-only screening baseline.

    Correctness always remains anchored to the capture's original kernel. The
    override is used only for parent-vs-child screening and is deliberately not
    consulted by formal paired validation.
    """
    configured = os.environ.get("GEAK_SCREENING_BASELINE_HSACO", "").strip()
    baseline = (os.path.realpath(configured) if configured
                else os.path.join(_capture_asset_dir(capture), "kernel.hsaco"))
    if not os.path.isfile(baseline):
        raise RuntimeError(f"screening performance baseline does not exist: {baseline}")
    return baseline


def _formal_baseline_hsaco(capture: str) -> str:
    """Resolve a precommit-only parent baseline; final validation leaves it unset."""
    configured = os.environ.get("GEAK_FORMAL_BASELINE_HSACO", "").strip()
    baseline = (os.path.realpath(configured) if configured
                else os.path.join(_capture_asset_dir(capture), "kernel.hsaco"))
    if not os.path.isfile(baseline):
        raise RuntimeError(f"formal performance baseline does not exist: {baseline}")
    return baseline


def _hip_abi_screening_paired(capture: str, cand: str, iters: int,
                              timeout: int,
                              deadline: float | None = None,
                              binary: str | None = None) -> dict:
    blocks = max(2, int(os.environ.get("GEAK_REALCAP_SCREENING_BLOCKS", "2")))
    baseline_hsaco = _screening_baseline_hsaco(capture)
    forward_result = _hip_abi_persistent_run(
        capture, cand, iters, blocks, timeout, deadline,
        baseline=baseline_hsaco, binary=binary)
    forward = forward_result["blocks"]
    reverse_result = _hip_abi_persistent_run(
        capture, baseline_hsaco, iters, blocks, timeout, deadline,
        baseline=cand, binary=binary)
    reverse = reverse_result["blocks"]
    measured = []
    for index, (forward_block, reverse_block) in enumerate(
            zip(forward, reverse, strict=True)):
        forward_speedup = float(forward_block["speedup"])
        reverse_speedup = float(reverse_block["speedup"])
        measured.append({
            "index": index,
            "order": "reciprocal_role_swap",
            "baseline_us": float(forward_block["baseline_us"]),
            "candidate_us": float(forward_block["candidate_us"]),
            "speedup": math.sqrt(forward_speedup / reverse_speedup),
            "slot_bias": math.sqrt(forward_speedup * reverse_speedup),
            "forward": forward_block,
            "reverse": reverse_block,
            "observations": forward_block["observations"],
        })
    speedups = [block["speedup"] for block in measured]
    candidate_latencies = [block["candidate_us"] for block in measured]
    mean_speedup = statistics.mean(speedups)
    mean_candidate = statistics.mean(candidate_latencies)
    restore = _merge_restore_contracts([forward_result, reverse_result])
    contaminated = bool(
        forward_result.get("contaminated", False)
        or reverse_result.get("contaminated", False)
        # Forward and reverse legs restored state through different paths
        # (e.g. one fell back to host after a device allocation failure):
        # the role-swap estimator assumes identical launch conditions.
        or not restore.get("restore_consistent", False))
    return {
        "protocol": "hip_abi_persistent_reciprocal_role_swap",
        "screening_only": True,
        "restore": restore,
        "estimator": forward_result.get("estimator", "median"),
        "timing_scope": forward_result.get(
            "timing_scope", "hip_event_launch_to_complete"),
        "contaminated": contaminated,
        "status": "unstable" if contaminated else "measured",
        "blocks": measured,
        "baseline_us_median": statistics.median(
            block["baseline_us"] for block in measured),
        "candidate_us_median": statistics.median(
            block["candidate_us"] for block in measured),
        "speedup_estimate": math.exp(statistics.median(
            [math.log(value) for value in speedups])),
        "speedup_cv": (statistics.pstdev(speedups) / mean_speedup
                       if len(speedups) > 1 and mean_speedup > 0 else 0.0),
        "candidate_latency_cv": (
            statistics.pstdev(candidate_latencies) / mean_candidate
            if len(candidate_latencies) > 1 and mean_candidate > 0 else 0.0),
        "transient_failures": 0,
    }


def _freeze_measured_candidate(cand: str, report_path: str) -> tuple[str, str]:
    """Snapshot the measured candidate next to its report, content-addressed.

    Screening evidence used to point at the candidate inside the live verify
    workspace. That workspace stays writable while the worker keeps going, and the
    candidate is a build artifact that any later asm_verify.sh invocation
    regenerates, so a single post-measurement rebuild invalidated an entire set of
    already-collected reports. Binding the report to an immutable copy states the
    real claim -- "these numbers were measured on exactly these bytes" -- and makes
    it independent of whatever the workspace does afterwards.
    """
    digest = _sha256_file(cand)
    suffix = os.path.splitext(cand)[1] or ".bin"
    snapshot = os.path.join(os.path.dirname(report_path),
                            f".avo_measured_candidate_{digest}{suffix}")
    if os.path.exists(snapshot) and _sha256_file(snapshot) == digest:
        return os.path.realpath(snapshot), digest
    temporary = f"{snapshot}.tmp-{os.getpid()}"
    try:
        shutil.copyfile(cand, temporary)
        # Re-read both sides: a copy that raced a rebuild would otherwise be frozen
        # as evidence for numbers that were measured on different bytes.
        if _sha256_file(temporary) != digest or _sha256_file(cand) != digest:
            raise RuntimeError(
                f"candidate {cand} changed while its evidence was being frozen")
        os.replace(temporary, snapshot)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return os.path.realpath(snapshot), digest


def _write_screening_report(screening: dict, capture: str, work: str,
                            cand: str, iters: int, timeout: int,
                            backend_name: str,
                            correctness: dict | None = None) -> str:
    """Persist machine-readable paired screening evidence for the orchestrator."""
    import gpu_lock

    report_path = os.environ.get(
        "GEAK_SCREENING_REPORT_PATH",
        os.path.join(work, "realcap_screening_result.json"))
    report_path = os.path.realpath(report_path)
    candidate_snapshot, candidate_sha = _freeze_measured_candidate(cand, report_path)
    baseline_hsaco = _screening_baseline_hsaco(capture)
    correctness_reference = os.path.join(
        _capture_asset_dir(capture), "kernel.hsaco")
    protocol = (
        "generated_persistent_reciprocal_role_swap"
        if backend_name == "generated-persistent"
        else screening["protocol"])
    device_identity = gpu_lock._device_identity()
    report = {
        "schema_version": 1,
        "session_id": os.environ.get("GEAK_SCREENING_SESSION_ID", ""),
        "protocol": protocol,
        "status": screening.get("status", "measured"),
        "screening_only": True,
        "artifact": {
            "baseline_sha256": _sha256_file(baseline_hsaco),
            "candidate_sha256": candidate_sha,
            "correctness_reference_sha256": _sha256_file(correctness_reference),
            "capture_identity_sha256": _capture_identity(capture),
            "baseline_path": os.path.realpath(baseline_hsaco),
            "candidate_path": candidate_snapshot,
            "candidate_source_path": os.path.realpath(cand),
            "correctness_reference_path": os.path.realpath(correctness_reference),
            "capture_path": os.path.realpath(_capture_asset_dir(capture)),
        },
        "device": {
            "runtime_ordinal": device_identity["ordinal"],
            "physical_gpu_uuid": device_identity["uuid"],
            "physical_gpu_bdf": device_identity["bdf"],
            "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES", ""),
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES", ""),
        },
        "estimator": screening.get("estimator", "trimmed_mean_5pct"),
        "iterations": iters,
        "measurement_contract": {
            "performance_backend": backend_name,
            "performance_baseline_scope": (
                "parent_override"
                if os.path.realpath(baseline_hsaco)
                != os.path.realpath(correctness_reference)
                else "capture_original"),
            "backend_protocol": protocol,
            "timing_scope": screening.get(
                "timing_scope", "hip_event_launch_to_complete"),
            "role_swap_estimator": "sqrt(forward_speedup/reverse_speedup)",
            **_restore_contract_fields(screening.get("restore") or {
                "restore_mode": "unknown", "restore_consistent": True,
                "restore_contract_source": "not_reported"}),
            "per_call_timeout_seconds": timeout,
            "runtime_versions": _runtime_versions(),
        },
        "blocks": screening["blocks"],
        "statistics": {
            "speedup_estimate": screening["speedup_estimate"],
            "speedup_cv": screening["speedup_cv"],
            "baseline_us_median": screening["baseline_us_median"],
            "candidate_us_median": screening["candidate_us_median"],
            "contaminated": screening.get("contaminated", False),
        },
    }
    if correctness is not None:
        report["correctness"] = correctness
        report["measurement_contract"]["correctness_backend"] = (
            correctness.get("backend", "unknown"))
        report["measurement_contract"]["correctness_method"] = (
            correctness.get("method", "unknown"))
    _atomic_json_write(report_path, report)
    return report_path


def _abba_oriented(value: float, order: str) -> float:
    """Re-express a slot-bias ratio in the ABBA orientation.

    A BAAB block measures the first/second execution-slot ratio the other way
    round, so its raw value is the reciprocal of the ABBA reading.
    """
    if value <= 0:
        raise RuntimeError(f"non-positive slot-bias ratio: {value}")
    return 1.0 / value if str(order).upper() == "BAAB" else value


def _aa_baseline_reference_us(aa_blocks: list[dict]) -> dict:
    """Same-session, same-GPU baseline level from the A/A calibration.

    Keyed by (block order, label) so a fixed execution-slot bias is compared
    with itself; ``"all"`` is the fallback for an unseen slot.
    """
    by_slot: dict = {}
    points = []
    for block in aa_blocks:
        order = str(block.get("order", "")).upper()
        for obs in block.get("observations", []):
            if obs.get("point_us"):
                value = float(obs["point_us"])
                by_slot.setdefault((order, obs.get("label")), []).append(value)
                points.append(value)
    reference = {key: statistics.median(values) for key, values in by_slot.items()}
    if points:
        reference["all"] = statistics.median(points)
    return reference


def _lower_quantile(values: list[float], q: float) -> float:
    """Nearest-rank lower quantile (``sorted[ceil(q*n)-1]``, as replay.cpp's p95)."""
    ordered = sorted(values)
    index = max(0, math.ceil(q * len(ordered)) - 1)
    return float(ordered[min(index, len(ordered) - 1)])


def _observation_spread(obs: dict, statistic: str) -> float | None:
    """median/min or median/p5 of one observation; ``None`` without timing."""
    timing = obs.get("timing") or {}
    median = timing.get("median")
    low = timing.get("p5" if statistic == "median_to_p5" else "min")
    if median and low and low > 0:
        return float(median) / float(low)
    return None


def _batch_spread_policy(aa_blocks: list[dict], max_median_to_min: float,
                         max_median_to_p5: float, spread_excess: float) -> dict:
    """Choose the within-observation spread statistic from the A/A calibration.

    A short (~10-20 us) kernel's per-launch distribution has a sparse fast tail
    of fixed absolute size: 1-4 % of launches finish 3-6 us early at random
    positions, on a quiet GPU, in every batch and with any restore/idle/flush
    setting (MI300X, ROCm 7.2; docs/small_kernel_formal_dev_log.md). The min is
    the extreme order statistic of that tail, so median/min reads 1.13-1.80 for
    A/A on an idle GPU and the same 1.6-1.75 under a full co-tenant matmul:
    for such kernels the fixed 1.15 ceiling both always fires and is blind.

    * ``median_to_min`` (unchanged legacy rule): used whenever every A/A
      observation already satisfies ``max_median_to_min`` (long kernels: A/A
      1.02-1.04), or when per-launch samples are unavailable.
    * ``median_to_p5``: used only when this session's own A/A calibration
      shows median/min above the ceiling. The 5th percentile is immune to a
      < 5 % tail. Quiet: 1.048-1.084 (diagnostic A/A runs), up to 1.127 in
      formal sessions; under a co-tenant matmul: 1.10-1.12 at 30 % duty (no
      median shift), 1.32-1.41 at 100 % (median doubled). The batch ceiling
      is calibrated: the A/A's own worst median/p5 plus ``spread_excess``,
      never above the absolute ``max_median_to_p5``. An A/A observation above
      the absolute ceiling means the calibration itself was disturbed.
    """
    observations = [obs for block in aa_blocks
                    for obs in block.get("observations", [])]
    aa_min = [_observation_spread(obs, "median_to_min") for obs in observations]
    aa_p5 = [_observation_spread(obs, "median_to_p5") for obs in observations]
    worst_min = max((v for v in aa_min if v is not None), default=None)
    policy = {
        "aa_worst_median_to_min": (
            round(worst_min, 6) if worst_min is not None else None),
        "max_median_to_min": max_median_to_min,
        "max_median_to_p5": max_median_to_p5,
        "spread_excess": spread_excess,
        "aa_violation": False,
    }
    if (worst_min is None or worst_min <= max_median_to_min
            or not aa_p5 or any(v is None for v in aa_p5)):
        policy.update(statistic="median_to_min", ceiling=max_median_to_min,
                      aa_worst_median_to_p5=None)
        return policy
    worst_p5 = max(aa_p5)
    policy.update(
        statistic="median_to_p5",
        aa_worst_median_to_p5=round(worst_p5, 6),
        ceiling=min(max_median_to_p5, worst_p5 + spread_excess),
        aa_violation=worst_p5 > max_median_to_p5,
    )
    return policy


def _telemetry_clocks(telemetry: dict | None) -> dict | None:
    """Median fclk/mclk a batch actually ran at (in-batch sysfs telemetry).

    Uses only samples taken while the shader clock was up when the summary has
    them. A batch whose telemetry has no such sample carries no clock evidence
    (None); missing telemetry stays {} and fails the clock gate closed.
    """
    telemetry = telemetry or {}
    active = "active_samples" in telemetry
    if active and not telemetry["active_samples"]:
        return None
    clocks = {}
    for name in ("fclk", "mclk"):
        key = f"{name}_active_mhz" if active else f"{name}_mhz"
        stats = telemetry.get(key) or {}
        if stats.get("median") is not None:
            clocks[name] = float(stats["median"])
    return clocks


def _batch_environment_shift(forward_blocks: list[dict],
                             reverse_blocks: list[dict],
                             reference: dict,
                             max_baseline_drift: float,
                             max_median_to_min: float,
                             spread_policy: dict | None = None,
                             clock_reference: dict | None = None,
                             batch_clocks: dict | None = None) -> dict | None:
    """Detect a whole-batch environmental shift; ``None`` when the batch is clean.

    Both checks are blind to the candidate's own effect, so a genuine
    regression is never mistaken for contamination: the baseline module (A in
    forward, B in reverse) is the very kernel A/A calibrated moments earlier
    on this GPU, and median/min inside one observation compares a kernel only
    with itself. The per-sample tail filters (max/median > 10, p95/median > 3)
    miss these shifts because every launch in the batch slows together. The
    drift ceiling matches ``GEAK_HIP_ABI_MAX_SLOT_BIAS_DRIFT`` so slot-bias
    drift the margin already absorbs is not double-counted.

    ``spread_policy`` (from ``_batch_spread_policy``) selects median/min or the
    A/A-calibrated median/p5 rule; without it the legacy median/min ceiling
    applies. ``clock_reference``/``batch_clocks`` are the median fclk/mclk the
    A/A calibration and this batch ran at (sysfs, under load): a batch that ran
    at a different fabric/memory clock than the calibration is a shift.
    """
    statistic = (spread_policy or {}).get("statistic", "median_to_min")
    spread_ceiling = float((spread_policy or {}).get("ceiling", max_median_to_min))
    worst_drift = 0.0
    worst_spread = 1.0
    worst_robust = 1.0
    for blocks, label in ((forward_blocks, "A"), (reverse_blocks, "B")):
        for block in blocks:
            order = str(block.get("order", "")).upper()
            expected = reference.get((order, label)) or reference.get("all")
            if not expected or expected <= 0:
                continue
            for obs in block.get("observations", []):
                if obs.get("label") == label and obs.get("point_us"):
                    worst_drift = max(
                        worst_drift, float(obs["point_us"]) / expected - 1.0)
    for block in (*forward_blocks, *reverse_blocks):
        for obs in block.get("observations", []):
            spread = _observation_spread(obs, "median_to_min")
            if spread is not None:
                worst_spread = max(worst_spread, spread)
            if statistic == "median_to_p5":
                robust = _observation_spread(obs, "median_to_p5")
                # Fail closed: an observation without per-launch samples is
                # judged by its median/min instead.
                worst_robust = max(
                    worst_robust, robust if robust is not None
                    else (spread if spread is not None else float("inf")))
    clock_drift = {}
    if clock_reference and batch_clocks is not None:
        for name, expected in clock_reference.items():
            actual = (batch_clocks or {}).get(name)
            if actual is None or actual != expected:
                clock_drift[name] = actual
    reasons = []
    if worst_drift > max_baseline_drift:
        reasons.append("baseline_drift")
    if statistic == "median_to_p5":
        if worst_robust > spread_ceiling:
            reasons.append("median_to_p5")
    elif worst_spread > spread_ceiling:
        reasons.append("median_to_min")
    if clock_drift:
        reasons.append("clock_under_load")
    if not reasons:
        return None
    shift = {
        "reasons": reasons,
        "baseline_reference_us": reference.get("all"),
        "worst_baseline_drift": round(worst_drift, 6),
        "worst_median_to_min": round(worst_spread, 6),
    }
    if statistic == "median_to_p5":
        shift["worst_median_to_p5"] = round(worst_robust, 6)
        shift["median_to_p5_ceiling"] = round(spread_ceiling, 6)
    if clock_drift:
        shift["clock_reference_mhz"] = dict(clock_reference)
        shift["batch_clocks_mhz"] = dict(batch_clocks or {})
    return shift


def _hip_abi_formal_paired(capture: str, work: str, cand: str, iters: int,
                           timeout: int,
                           deadline: float | None = None,
                           binary: str | None = None,
                           backend_name: str = "hip-abi") -> dict:
    """Persistent HIP ABI A/A calibration plus A/B ABBA/BAAB measurement."""
    blocks = int(os.environ.get("GEAK_REALCAP_PAIRED_BLOCKS", "5"))
    aa_blocks = int(os.environ.get("GEAK_REALCAP_AA_BLOCKS", "3"))
    if blocks < FORMAL_MIN_PAIRED_BLOCKS or aa_blocks < FORMAL_MIN_AA_BLOCKS:
        raise RuntimeError(
            f"formal sample count too small: blocks={blocks} "
            f"(min {FORMAL_MIN_PAIRED_BLOCKS}), aa_blocks={aa_blocks} "
            f"(min {FORMAL_MIN_AA_BLOCKS})")

    baseline_hsaco = _formal_baseline_hsaco(capture)
    if not os.path.isfile(baseline_hsaco):
        raise RuntimeError("formal baseline is unavailable for HIP ABI A/A calibration")
    capture_baseline = os.path.join(_capture_asset_dir(capture), "kernel.hsaco")
    explicit_baseline = (
        baseline_hsaco
        if os.path.realpath(baseline_hsaco) != os.path.realpath(capture_baseline)
        else None)

    import gpu_lock
    health_enabled = os.environ.get(
        "GEAK_REALCAP_BLOCK_HEALTH", "1").lower() not in ("0", "false", "no")
    health = []
    health_reference = None
    run_results = []
    batch_size = max(1, int(os.environ.get(
        "GEAK_REALCAP_FORMAL_BATCH_BLOCKS", "2")))

    def batches(count: int):
        for start in range(0, count, batch_size):
            yield start, min(batch_size, count - start)

    def stable_health(reference: dict | None) -> dict:
        required = max(1, int(os.environ.get(
            "GEAK_REALCAP_BLOCK_HEALTH_STABLE_SAMPLES", "2")))
        max_attempts = max(required, int(os.environ.get(
            "GEAK_REALCAP_BLOCK_HEALTH_MAX_ATTEMPTS", "8")))
        interval = float(os.environ.get(
            "GEAK_REALCAP_BLOCK_HEALTH_INTERVAL", "0.25"))
        consecutive = []
        last_error = None
        for attempt in range(max_attempts):
            try:
                _remaining_timeout(timeout, deadline)
                snap = gpu_lock.formal_health_snapshot(
                    reference=reference, deadline=deadline)
                consecutive.append(snap)
                if len(consecutive) >= required:
                    snap["stability_samples"] = [
                        dict(sample) for sample in consecutive]
                    return snap
            except gpu_lock.GpuPreflightError as exc:
                last_error = exc
                consecutive = []
                message = str(exc)
                transient = (
                    "contaminated between blocks" in message
                    or any(f"{name} drift" in message
                           for name in ("temperature", "fclk", "mclk")))
                if not transient:
                    raise
            if attempt + 1 < max_attempts:
                if deadline is not None and time.monotonic() + interval >= deadline:
                    raise TimeoutError("formal health sampling exceeded session deadline")
                time.sleep(interval)
        raise gpu_lock.GpuPreflightError(
            f"GPU did not reach {required} consecutive clean block-boundary "
            f"samples: {last_error}")

    def health_before() -> dict | None:
        nonlocal health_reference
        if not health_enabled:
            return None
        before = stable_health(health_reference)
        if health_reference is None:
            health_reference = before
        return before

    def health_after(phase: str, index: int, before: dict | None) -> None:
        if not health_enabled:
            return
        after = stable_health(health_reference)
        health.append({
            "phase": phase,
            "index": index,
            "before": before,
            "after": after,
        })

    if health_enabled and os.environ.get(
            "GEAK_HIP_ABI_PRECONDITION", "1").lower() not in (
                "0", "false", "no"):
        _hip_abi_persistent_run(
            capture, cand, iters, 1, timeout, deadline,
            formal=True, binary=binary)
        health_reference = stable_health(None)

    from realcap.telemetry import BatchTelemetrySampler

    telemetry_bdf = ""
    if os.environ.get("GEAK_REALCAP_BATCH_TELEMETRY", "1").lower() not in (
            "0", "false", "no"):
        try:
            telemetry_bdf = gpu_lock._device_identity()["bdf"]
        except Exception:
            telemetry_bdf = ""
    telemetry_interval = float(os.environ.get(
        "GEAK_REALCAP_TELEMETRY_INTERVAL_S", "0.2"))
    batch_telemetry = []

    def sample_batch():
        if not telemetry_bdf:
            return None
        return BatchTelemetrySampler(
            telemetry_bdf, interval_s=telemetry_interval).start()

    def stop_batch(sampler) -> dict | None:
        return sampler.stop() if sampler is not None else None

    def record_batch(telemetry: dict | None, phase: str, start: int,
                     attempt: int, shift: dict | None = None) -> None:
        if telemetry is None:
            return
        entry = {"phase": phase, "index": start, "attempt": attempt,
                 "telemetry": telemetry}
        if shift is not None:
            entry["environment_shift"] = shift
        batch_telemetry.append(entry)

    aa = []
    aa_clocks = []
    for start, count in batches(aa_blocks):
        before = health_before()
        sampler = sample_batch()
        result = _hip_abi_persistent_run(
            capture, baseline_hsaco, iters, count, timeout, deadline,
            formal=True, baseline=explicit_baseline, binary=binary,
            start_index=start)
        telemetry = stop_batch(sampler)
        record_batch(telemetry, "aa_slot_calibration", start, 0)
        if telemetry is not None:
            aa_clocks.append(_telemetry_clocks(telemetry))
        run_results.append(result)
        aa.extend(result["blocks"])
        health_after("aa_slot_calibration", start, before)

    max_baseline_drift = float(os.environ.get(
        "GEAK_REALCAP_MAX_BATCH_BASELINE_DRIFT", "0.1"))
    # Legacy within-observation ceiling; still the rule for every kernel whose
    # A/A median/min stays below it (see _batch_spread_policy).
    max_median_to_min = float(os.environ.get(
        "GEAK_REALCAP_MAX_BATCH_MEDIAN_TO_MIN", "1.15"))
    # GEAK_REALCAP_MAX_BATCH_MEDIAN_TO_P5 (default 1.20): absolute ceiling of
    # the robust median/p5 rule, between quiet short kernels (1.05-1.13
    # per observation in formal sessions on MI300X) and a full co-tenant
    # matmul (1.32-1.41, with a doubled median). GEAK_REALCAP_BATCH_SPREAD_EXCESS
    # (default 0.05): how far a batch's worst median/p5 may exceed this
    # session's own A/A worst (quiet batch-vs-A/A worst differed by <= 0.03).
    max_median_to_p5 = float(os.environ.get(
        "GEAK_REALCAP_MAX_BATCH_MEDIAN_TO_P5", "1.20"))
    spread_excess = float(os.environ.get(
        "GEAK_REALCAP_BATCH_SPREAD_EXCESS", "0.05"))
    spread_policy = _batch_spread_policy(
        aa, max_median_to_min, max_median_to_p5, spread_excess)
    # Clocks under load: fclk/mclk follow DPM ("auto"), so their idle level at
    # a batch boundary says nothing about the timed launches, which always run
    # at the level the replay itself drives (1800/1300 MHz on MI300X). The
    # gate that matters is that every A/B batch ran at the same in-batch
    # median fclk/mclk as the A/A calibration. Without telemetry for every A/A
    # batch, or when the A/A batches disagree, there is no reference.
    clock_reference = None
    aa_clocks_disagree = False
    if aa_clocks and all(aa_clocks):
        if all(clocks == aa_clocks[0] for clocks in aa_clocks):
            clock_reference = dict(aa_clocks[0])
        else:
            aa_clocks_disagree = True
    clock_policy = {
        "aa_batch_clocks_mhz": aa_clocks,
        "reference_mhz": clock_reference,
    }
    environment_unstable = False
    if spread_policy["aa_violation"]:
        # The calibration itself ran on a disturbed GPU; nothing measured
        # against it can be trusted.
        environment_unstable = True
        print("realcap: A/A calibration spread "
              f"{spread_policy['aa_worst_median_to_p5']:.3f} (median/p5) > "
              f"{max_median_to_p5:g}; environment unstable", file=sys.stderr)
    if aa_clocks_disagree:
        environment_unstable = True
        print(f"realcap: A/A batches ran at different clocks {aa_clocks}; "
              "environment unstable", file=sys.stderr)
    remeasure_budget = math.ceil(blocks * float(os.environ.get(
        "GEAK_REALCAP_MAX_REMEASURE_FRACTION", "0.3")))
    remeasure_cooldown = float(os.environ.get(
        "GEAK_REALCAP_REMEASURE_COOLDOWN_S", "10"))
    aa_reference_us = _aa_baseline_reference_us(aa)
    remeasured_blocks = 0
    discarded_batches = []
    forward = []
    reverse = []
    for start, count in batches(blocks):
        attempt = 0
        while True:
            before = health_before()
            sampler = sample_batch()
            forward_result = _hip_abi_persistent_run(
                capture, cand, iters, count, timeout, deadline,
                formal=True, baseline=explicit_baseline, binary=binary,
                start_index=start)
            reverse_result = _hip_abi_persistent_run(
                capture, baseline_hsaco, iters, count, timeout, deadline,
                formal=True, baseline=cand, binary=binary, start_index=start)
            telemetry = stop_batch(sampler)
            shift = _batch_environment_shift(
                forward_result["blocks"], reverse_result["blocks"],
                aa_reference_us, max_baseline_drift, max_median_to_min,
                spread_policy=spread_policy,
                clock_reference=clock_reference,
                batch_clocks=_telemetry_clocks(telemetry))
            record_batch(telemetry, "ab_reciprocal", start, attempt, shift)
            health_after("ab_reciprocal", start, before)
            if shift is None:
                break
            if remeasured_blocks + count > remeasure_budget:
                # Out of replacements: keep the batch so the statistics show
                # the shift, and attribute the instability to the rig.
                environment_unstable = True
                break
            discarded_batches.append({
                "index": start,
                "blocks": count,
                "attempt": attempt,
                **shift,
                "forward_blocks": forward_result["blocks"],
                "reverse_blocks": reverse_result["blocks"],
            })
            remeasured_blocks += count
            attempt += 1
            print(f"realcap: batch {start} shifted ({','.join(shift['reasons'])}: "
                  f"baseline drift {shift['worst_baseline_drift']:.3f}, "
                  f"median/min {shift['worst_median_to_min']:.3f}, "
                  f"median/p5 {shift.get('worst_median_to_p5', 'n/a')}, "
                  f"clocks {shift.get('batch_clocks_mhz', 'ok')}); "
                  f"re-measuring on the same GPU after {remeasure_cooldown:g}s",
                  file=sys.stderr)
            if remeasure_cooldown > 0:
                if (deadline is not None
                        and time.monotonic() + remeasure_cooldown >= deadline):
                    raise TimeoutError(
                        "formal re-measure cooldown exceeded session deadline")
                time.sleep(remeasure_cooldown)
        run_results.extend((forward_result, reverse_result))
        forward.extend(forward_result["blocks"])
        reverse.extend(reverse_result["blocks"])
    measured = []
    for index, (forward_block, reverse_block) in enumerate(
            zip(forward, reverse, strict=True)):
        forward_speedup = float(forward_block["speedup"])
        reverse_speedup = float(reverse_block["speedup"])
        if forward_speedup <= 0 or reverse_speedup <= 0:
            raise RuntimeError(
                f"non-positive role-swap speedup at block {index}")
        measured.append({
            "index": index,
            "order": "reciprocal_role_swap",
            "intra_block_order": forward_block["order"],
            "speedup": math.sqrt(forward_speedup / reverse_speedup),
            "slot_bias": math.sqrt(forward_speedup * reverse_speedup),
            "forward": forward_block,
            "reverse": reverse_block,
            # Preserve the established top-level timing fields for report
            # consumers; inference uses the reciprocal speedup above.
            "baseline_us": float(forward_block["baseline_us"]),
            "candidate_us": float(forward_block["candidate_us"]),
            "observations": forward_block["observations"],
        })
    bootstrap_samples = int(os.environ.get(
        "GEAK_REALCAP_BOOTSTRAP_SAMPLES", "2000"))
    speedups = [block["speedup"] for block in measured]
    if not speedups:
        raise RuntimeError("formal A/B measurement produced no blocks")
    estimate = math.exp(statistics.median([math.log(value) for value in speedups]))
    ci_low, ci_high = _bootstrap_median_ci(speedups, bootstrap_samples)
    mean_speedup = statistics.mean(speedups)
    speedup_cv = (statistics.pstdev(speedups) / mean_speedup
                  if len(speedups) > 1 and mean_speedup > 0 else 0.0)
    positive_fraction = sum(value > 1.0 for value in speedups) / len(speedups)

    # Slot bias must be read in a single orientation. Blocks alternate ABBA/BAAB
    # so the reciprocal estimator can cancel the bias, but that alternation also
    # inverts the bias ratio itself: a raw A/A sequence reads [k, 1/k, k, ...],
    # whose median collapses to exactly 1.0 for an even block count and whose CV
    # reports roughly twice the true bias (a real 3% bias then trips the 2% AA-CV
    # ceiling and marks every candidate unstable).
    aa_speedups = [_abba_oriented(block["speedup"], block["order"])
                   for block in aa]
    if not aa_speedups:
        raise RuntimeError("formal A/A calibration produced no blocks")
    aa_low, aa_high = _bootstrap_median_ci(
        aa_speedups, bootstrap_samples, seed=1)
    aa_slot_bias = math.exp(statistics.median(
        [math.log(value) for value in aa_speedups]))
    aa_mean = statistics.mean(aa_speedups)
    aa_speedup_cv = (
        statistics.pstdev(aa_speedups) / aa_mean
        if len(aa_speedups) > 1 and aa_mean > 0 else 0.0)
    slot_biases = [_abba_oriented(block["slot_bias"],
                                  block["intra_block_order"])
                   for block in measured]
    ab_slot_bias = math.exp(statistics.median(
        [math.log(value) for value in slot_biases]))
    slot_bias_drift = abs(math.exp(
        math.log(ab_slot_bias) - math.log(aa_slot_bias)) - 1.0)
    # Drift means the rig's positional bias moved between the calibration and
    # measurement phases; it does not mean the estimate is wrong. sqrt(fwd/rev)
    # cancels the bias inside each block, so a drift of d leaks through at
    # roughly d/2. Failing the whole session on it rejected effects orders of
    # magnitude larger than the nuisance: one fmoe candidate spent two of three
    # evolve steps being re-measured over a drift of 0.0072, and the clean
    # re-run landed 0.07% from the number that had already been rejected twice.
    # So drift is charged to the significance margin below, where a candidate
    # has to clear whatever it might have borrowed from the nuisance, and only
    # a drift large enough to mean the rig itself is broken still fails
    # outright. Observed on gfx942: 3e-05 on a quiet card, 7e-03 on a disturbed
    # one, against a 0.31 effect.
    slot_bias_tolerance = float(os.environ.get(
        "GEAK_HIP_ABI_SLOT_BIAS_TOLERANCE", "0.003"))
    max_slot_bias_drift = float(os.environ.get(
        "GEAK_HIP_ABI_MAX_SLOT_BIAS_DRIFT", "0.1"))
    max_aa_cv = float(os.environ.get(
        "GEAK_HIP_ABI_MAX_AA_CV", "0.02"))
    # Below the tolerance the drift still leaks into the estimate at ~d/2
    # (see above), so it is always charged at least that much. Charging 0 let
    # an A/A session (candidate == baseline, d = 0.0026) be accepted at
    # 1.0014x with CI [1.0006, 1.0036].
    slot_bias_drift_margin = (
        slot_bias_drift if slot_bias_drift > slot_bias_tolerance
        else slot_bias_drift / 2.0)
    aa_calibration_passed = (
        slot_bias_drift <= max_slot_bias_drift
        and aa_speedup_cv <= max_aa_cv)
    baseline_median = statistics.median(
        block["baseline_us"] for block in measured)
    configured_margin = float(os.environ.get(
        "GEAK_REALCAP_SIGNIFICANCE_MARGIN", "0.0"))
    absolute_us = float(os.environ.get("GEAK_REALCAP_ABS_MARGIN_US", "0.2"))
    calibrated_margin = max(
        configured_margin,
        absolute_us / baseline_median if baseline_median > 0 else 1.0,
        slot_bias_drift_margin,
    )
    baseline_values = [
        obs["point_us"] for block in measured
        for source, label in ((block["forward"], "A"),
                              (block["reverse"], "B"))
        for obs in source["observations"] if obs["label"] == label]
    candidate_values = [
        obs["point_us"] for block in measured
        for source, label in ((block["forward"], "B"),
                              (block["reverse"], "A"))
        for obs in source["observations"] if obs["label"] == label]
    bimodal = (_looks_bimodal(baseline_values)
               or _looks_bimodal(candidate_values)
               or _looks_bimodal(speedups))
    min_positive = float(os.environ.get(
        "GEAK_REALCAP_MIN_POSITIVE_FRACTION", "0.8"))
    contaminated = any(
        result.get("contaminated", False) for result in run_results)
    contaminated_observations = sum(
        int(result.get("contaminated_observations", 0))
        for result in run_results)
    restore = _merge_restore_contracts(run_results)
    unstable_cause = ""
    if not restore.get("restore_consistent", False):
        # A/A calibration and A/B batches must share one restore path; a
        # mid-session device->host fallback changes launch conditions.
        unstable_cause = "restore_mode_mixed"
    elif environment_unstable:
        unstable_cause = "environment"
    elif contaminated:
        unstable_cause = "contaminated_samples"
    elif not aa_calibration_passed:
        unstable_cause = "aa_calibration"
    elif bimodal:
        unstable_cause = "bimodal"
    if unstable_cause:
        status = "unstable"
    elif ci_low > 1.0 + calibrated_margin and positive_fraction >= min_positive:
        status = "accepted"
    else:
        status = "no_significant_gain"

    device_identity = gpu_lock._device_identity()
    correctness_reference = os.path.join(
        _capture_asset_dir(capture), "kernel.hsaco")
    result = {
        "schema_version": 2,
        "session_id": os.environ.get("GEAK_FORMAL_SESSION_ID", ""),
        "protocol": "paired_abba",
        "status": status,
        "transient_failures": 0,
        "artifact": {
            "baseline_sha256": _sha256_file(baseline_hsaco),
            "candidate_sha256": _sha256_file(cand),
            "correctness_reference_sha256": _sha256_file(correctness_reference),
            "capture_identity_sha256": _capture_identity(capture),
            "baseline_path": os.path.realpath(baseline_hsaco),
            "candidate_path": os.path.realpath(cand),
            "correctness_reference_path": os.path.realpath(correctness_reference),
            "capture_path": os.path.realpath(_capture_asset_dir(capture)),
        },
        "device": {
            "runtime_ordinal": device_identity["ordinal"],
            "physical_gpu_uuid": device_identity["uuid"],
            "physical_gpu_bdf": device_identity["bdf"],
            "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES", ""),
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES", ""),
        },
        "estimator": run_results[0].get("estimator", "median"),
        "iterations": iters,
        "measurement_contract": {
            "performance_backend": backend_name,
            "performance_baseline_scope": (
                "parent_override"
                if os.path.realpath(baseline_hsaco)
                != os.path.realpath(correctness_reference)
                else "capture_original"),
            "backend_protocol": "hip_abi_persistent_reciprocal_role_swap",
            "module_lifetime": "one process per module-role batch",
            "timing_scope": "hip_event_launch_to_complete",
            "role_swap_estimator": "sqrt(forward_speedup/reverse_speedup)",
            "slot_bias_estimator": "sqrt(forward_speedup*reverse_speedup)",
            **_restore_contract_fields(restore),
            "contamination_policy": (
                "unstable if max/median > 10, p95/median > 3, or "
                "trimmed-mean/median leaves [0.9, 1.1]"),
            "batch_environment_policy": {
                "max_baseline_drift_vs_aa": max_baseline_drift,
                "max_median_to_min": max_median_to_min,
                "spread_policy": spread_policy,
                "clock_policy": clock_policy,
                "max_remeasured_blocks": remeasure_budget,
                "remeasure_cooldown_s": remeasure_cooldown,
                "on_exhausted": "unstable (unstable_cause=environment)",
            },
            "health_scope": "per batch" if health_enabled else "disabled",
            "measurement_batch_size": batch_size,
            "health_batches": len(health),
            "telemetry_scope": (
                f"in-batch sysfs every {telemetry_interval:g}s"
                if telemetry_bdf else "disabled"),
            "paired_blocks": blocks,
            "aa_blocks": aa_blocks,
            "per_call_timeout_seconds": timeout,
            "runtime_versions": _runtime_versions(),
        },
        "blocks": measured,
        "forward_blocks": forward,
        "reverse_blocks": reverse,
        "aa_blocks": aa,
        "block_health": health,
        "batch_telemetry": batch_telemetry,
        "discarded_batches": discarded_batches,
        "statistics": {
            "speedup_estimate": estimate,
            "speedup_ci95": [ci_low, ci_high],
            "speedup_cv": speedup_cv,
            "positive_block_fraction": positive_fraction,
            "baseline_us_median": baseline_median,
            "candidate_us_median": statistics.median(
                block["candidate_us"] for block in measured),
            "aa_noise_interval": [aa_low, aa_high],
            "aa_calibration_passed": aa_calibration_passed,
            "aa_slot_bias": aa_slot_bias,
            "aa_speedup_cv": aa_speedup_cv,
            "ab_slot_bias": ab_slot_bias,
            "slot_bias_drift": slot_bias_drift,
            "slot_bias_tolerance": slot_bias_tolerance,
            "slot_bias_drift_margin": slot_bias_drift_margin,
            "max_slot_bias_drift": max_slot_bias_drift,
            "calibrated_margin": calibrated_margin,
            "bimodal": bimodal,
            "contaminated": contaminated,
            "contaminated_observations": contaminated_observations,
            "unstable_cause": unstable_cause,
            "aa_baseline_reference_us": aa_reference_us.get("all"),
            "remeasured_blocks": remeasured_blocks,
            "environment_unstable": environment_unstable,
        },
    }
    report = os.path.join(work, "realcap_paired_result.json")
    _atomic_json_write(report, result)
    result["report_path"] = report
    return result


def _write_formal_correctness_failure(
        capture: str, work: str, cand: str, correctness: dict,
        health: dict | None, timeout: int) -> str:
    """Persist authoritative failure evidence without running timing blocks."""
    import gpu_lock

    assets = _capture_asset_dir(capture)
    baseline = os.path.join(assets, "kernel.hsaco")
    device_identity = gpu_lock._device_identity()
    report = os.path.join(work, "realcap_paired_result.json")
    payload = {
        "schema_version": 2,
        "session_id": os.environ.get("GEAK_FORMAL_SESSION_ID", ""),
        "protocol": "paired_abba",
        "status": "correctness_failed",
        "transient_failures": 0,
        "correctness": correctness,
        "health": health or {"status": "healthy"},
        "artifact": {
            "baseline_sha256": _sha256_file(baseline),
            "candidate_sha256": _sha256_file(cand),
            "capture_identity_sha256": _capture_identity(capture),
            "baseline_path": os.path.realpath(baseline),
            "candidate_path": os.path.realpath(cand),
            "capture_path": os.path.realpath(assets),
        },
        "device": {
            "runtime_ordinal": device_identity["ordinal"],
            "physical_gpu_uuid": device_identity["uuid"],
            "physical_gpu_bdf": device_identity["bdf"],
            "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES", ""),
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES", ""),
        },
        "measurement_contract": {
            "performance_backend": "generated-persistent",
            "correctness_backend": correctness.get("backend", ""),
            "correctness_method": correctness.get("method", ""),
            "backend_protocol": "hip_abi_persistent_reciprocal_role_swap",
            "health_scope": "per block",
            "per_call_timeout_seconds": timeout,
            "runtime_versions": _runtime_versions(),
        },
        "blocks": [],
        "aa_blocks": [],
        "block_health": [],
        "statistics": {"contaminated": False},
    }
    _atomic_json_write(report, payload)
    return report


def _write_formal_infrastructure_failure(
        capture: str, work: str, cand: str, reason: str,
        health: dict | None, timeout: int,
        perf_backend: str = "generated-persistent") -> str:
    """Persist authoritative formal infra-failure evidence for fail-close gates."""
    import gpu_lock

    assets = _capture_asset_dir(capture)
    baseline = _formal_baseline_hsaco(capture)
    correctness_reference = os.path.join(assets, "kernel.hsaco")
    device_identity = gpu_lock._device_identity()
    report = os.path.join(work, "realcap_paired_result.json")
    payload = {
        "schema_version": 2,
        "session_id": os.environ.get("GEAK_FORMAL_SESSION_ID", ""),
        "protocol": "paired_abba",
        "status": "infrastructure_unhealthy",
        "transient_failures": 0,
        "reason": str(reason),
        "health": health or {
            "status": "infrastructure_unhealthy",
            "reason": str(reason),
        },
        "artifact": {
            "baseline_sha256": _sha256_file(baseline),
            "candidate_sha256": _sha256_file(cand),
            "correctness_reference_sha256": _sha256_file(correctness_reference),
            "capture_identity_sha256": _capture_identity(capture),
            "baseline_path": os.path.realpath(baseline),
            "candidate_path": os.path.realpath(cand),
            "correctness_reference_path": os.path.realpath(correctness_reference),
            "capture_path": os.path.realpath(assets),
        },
        "device": {
            "runtime_ordinal": device_identity["ordinal"],
            "physical_gpu_uuid": device_identity["uuid"],
            "physical_gpu_bdf": device_identity["bdf"],
            "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES", ""),
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES", ""),
        },
        "measurement_contract": {
            "performance_backend": perf_backend,
            "correctness_backend": "generated-persistent",
            "correctness_method": "private_capture_view_baseline_candidate",
            "backend_protocol": "hip_abi_persistent_reciprocal_role_swap",
            "health_scope": "per batch",
            "per_call_timeout_seconds": timeout,
            "runtime_versions": _runtime_versions(),
        },
        "blocks": [],
        "aa_blocks": [],
        "block_health": [],
        "statistics": {"contaminated": False},
    }
    _atomic_json_write(report, payload)
    return report


def _maybe_emit_formal_infrastructure_failure(
        a, capture: str, work: str, cand: str, reason: str, timeout: int,
        health: dict | None = None,
        perf_backend: str = "generated-persistent") -> None:
    if getattr(a, "benchmark_protocol", "screening") != "paired-abba":
        return
    try:
        report_path = _write_formal_infrastructure_failure(
            capture, work, cand, reason, health, timeout, perf_backend)
    except Exception as report_exc:  # noqa: BLE001 - do not mask infra failure
        print(
            f"realcap: failed to write formal infra report: {report_exc}",
            file=sys.stderr)
        return
    print("GEAK_RESULT_PROTOCOL=paired_abba")
    print(f"GEAK_RESULT_PERF_BACKEND={perf_backend}")
    print("GEAK_RESULT_FORMAL_STATUS=infrastructure_unhealthy")
    print("GEAK_RESULT_SCREENING_ONLY=0")
    print(f"GEAK_RESULT_REPORT={report_path}")


def _realcap_paired(capture: str, work: str, cand: str, iters: int,
                    timeout: int, deadline: float | None = None) -> dict:
    """Fresh ABBA/BAAB benchmark. No historical baseline is read or written."""
    blocks = int(os.environ.get("GEAK_REALCAP_PAIRED_BLOCKS", "5"))
    aa_blocks = int(os.environ.get("GEAK_REALCAP_AA_BLOCKS", "3"))
    if blocks < FORMAL_MIN_PAIRED_BLOCKS or aa_blocks < FORMAL_MIN_AA_BLOCKS:
        raise RuntimeError(
            f"formal sample count too small: blocks={blocks} "
            f"(min {FORMAL_MIN_PAIRED_BLOCKS}), aa_blocks={aa_blocks} "
            f"(min {FORMAL_MIN_AA_BLOCKS})")
    estimator = os.environ.get("GEAK_REALCAP_FORMAL_ESTIMATOR", "average").lower()
    bootstrap_samples = int(os.environ.get("GEAK_REALCAP_BOOTSTRAP_SAMPLES", "2000"))
    retry_state = {"transient_failures": 0}
    health_enabled = os.environ.get(
        "GEAK_REALCAP_BLOCK_HEALTH", "1").lower() not in ("0", "false", "no")
    block_health = []
    health_reference = None

    def _stable_health(reference: dict | None) -> dict:
        import gpu_lock
        required = max(1, int(os.environ.get(
            "GEAK_REALCAP_BLOCK_HEALTH_STABLE_SAMPLES", "2")))
        max_attempts = max(required, int(os.environ.get(
            "GEAK_REALCAP_BLOCK_HEALTH_MAX_ATTEMPTS", "8")))
        interval = float(os.environ.get(
            "GEAK_REALCAP_BLOCK_HEALTH_INTERVAL", "0.25"))
        consecutive = []
        last_error = None
        for attempt in range(max_attempts):
            try:
                _remaining_timeout(timeout, deadline)
                snap = gpu_lock.formal_health_snapshot(
                    reference=reference, deadline=deadline)
                consecutive.append(snap)
                if len(consecutive) >= required:
                    snap["stability_samples"] = [
                        dict(sample) for sample in consecutive]
                    return snap
            except gpu_lock.GpuPreflightError as exc:
                last_error = exc
                consecutive = []
                message = str(exc)
                transient = (
                    "contaminated between blocks" in message
                    or any(f"{name} drift" in message
                           for name in ("temperature", "fclk", "mclk")))
                if not transient:
                    raise
            if attempt + 1 < max_attempts:
                if deadline is not None and time.monotonic() + interval >= deadline:
                    raise TimeoutError("formal health sampling exceeded session deadline")
                time.sleep(interval)
        raise gpu_lock.GpuPreflightError(
            f"GPU did not reach {required} consecutive clean block-boundary "
            f"samples: {last_error}")

    def _guarded_block(order: str, block_candidate: str | None,
                       phase: str, index: int) -> dict:
        nonlocal health_reference
        import gpu_lock
        before = None
        after = None
        if health_enabled:
            before = _stable_health(health_reference)
            if health_reference is None:
                health_reference = before
        block = _paired_block(
            capture, block_candidate, iters, timeout, order, estimator,
            deadline, retry_state)
        if health_enabled:
            after = _stable_health(health_reference)
            block_health.append({
                "phase": phase, "index": index, "order": order,
                "before": before, "after": after,
            })
        return block

    # Balanced warmup is deliberately discarded.
    if os.environ.get("GEAK_REALCAP_PAIRED_WARMUP", "1").lower() not in ("0", "false", "no"):
        _guarded_block("ABBA", cand, "warmup", 0)

    aa = []
    for index in range(aa_blocks):
        order = "ABBA" if index % 2 == 0 else "BAAB"
        # Both labels replay the baseline in A/A calibration.
        block = _guarded_block(order, None, "aa", index)
        aa.append(block)

    measured = []
    for index in range(blocks):
        order = "ABBA" if index % 2 == 0 else "BAAB"
        measured.append(_guarded_block(order, cand, "ab", index))

    speedups = [block["speedup"] for block in measured]
    estimate = math.exp(statistics.median([math.log(value) for value in speedups]))
    ci_low, ci_high = _bootstrap_median_ci(speedups, bootstrap_samples)
    mean_speedup = statistics.mean(speedups)
    speedup_cv = (statistics.pstdev(speedups) / mean_speedup
                  if len(speedups) > 1 and mean_speedup > 0 else 0.0)
    positive_fraction = sum(value > 1.0 for value in speedups) / len(speedups)

    # Read in one orientation (see _abba_oriented): the raw alternating sequence
    # widens the A/A interval to about twice the real slot bias, which inflates
    # the significance margin and rejects genuine gains.
    aa_speedups = [_abba_oriented(block["speedup"], block["order"])
                   for block in aa]
    aa_low, aa_high = (_bootstrap_median_ci(aa_speedups, bootstrap_samples, seed=1)
                       if aa_speedups else (1.0, 1.0))
    aa_calibration_passed = aa_low <= 1.0 <= aa_high
    configured_margin = float(os.environ.get(
        "GEAK_REALCAP_SIGNIFICANCE_MARGIN", "0.002"))
    baseline_median = statistics.median(
        block["baseline_us"] for block in measured)
    absolute_us = float(os.environ.get("GEAK_REALCAP_ABS_MARGIN_US", "0.2"))
    absolute_margin = absolute_us / baseline_median if baseline_median > 0 else 1.0
    aa_margin = max(abs(aa_low - 1.0), abs(aa_high - 1.0))
    calibrated_margin = max(configured_margin, aa_margin, absolute_margin)

    baseline_values = [obs["point_us"] for block in measured
                       for obs in block["observations"] if obs["label"] == "A"]
    candidate_values = [obs["point_us"] for block in measured
                        for obs in block["observations"] if obs["label"] == "B"]
    bimodal = (_looks_bimodal(baseline_values)
               or _looks_bimodal(candidate_values)
               or _looks_bimodal(speedups))
    min_positive = float(os.environ.get("GEAK_REALCAP_MIN_POSITIVE_FRACTION", "0.8"))
    if bimodal or not aa_calibration_passed:
        status = "unstable"
    elif ci_low > 1.0 + calibrated_margin and positive_fraction >= min_positive:
        status = "accepted"
    else:
        status = "no_significant_gain"

    import gpu_lock
    device_identity = gpu_lock._device_identity()
    result = {
        "schema_version": 2,
        "session_id": os.environ.get("GEAK_FORMAL_SESSION_ID", ""),
        "protocol": "paired_abba",
        "status": status,
        "transient_failures": retry_state["transient_failures"],
        "artifact": {
            "baseline_sha256": _sha256_file(os.path.join(work, "ref.co")),
            "candidate_sha256": _sha256_file(cand),
            "capture_identity_sha256": _capture_identity(capture),
        },
        "device": {
            "runtime_ordinal": device_identity["ordinal"],
            "physical_gpu_uuid": device_identity["uuid"],
            "physical_gpu_bdf": device_identity["bdf"],
            "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES", ""),
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES", ""),
        },
        "estimator": estimator,
        "iterations": iters,
        "measurement_contract": {
            "per_call_timeout_seconds": timeout,
            "session_timeout_seconds": float(os.environ.get(
                "GEAK_REALCAP_SESSION_TIMEOUT", str(timeout))),
            "runtime_versions": _runtime_versions(),
        },
        "blocks": measured,
        "aa_blocks": aa,
        "block_health": block_health,
        "statistics": {
            "speedup_estimate": estimate,
            "speedup_ci95": [ci_low, ci_high],
            "speedup_cv": speedup_cv,
            "positive_block_fraction": positive_fraction,
            "baseline_us_median": baseline_median,
            "candidate_us_median": statistics.median(
                block["candidate_us"] for block in measured),
            "aa_noise_interval": [aa_low, aa_high],
            "aa_calibration_passed": aa_calibration_passed,
            "calibrated_margin": calibrated_margin,
            "bimodal": bimodal,
        },
    }
    report = os.path.join(work, "realcap_paired_result.json")
    _atomic_json_write(report, result)
    result["report_path"] = report
    return result


def _realcap_baseline(capture: str, work: str, iters: int, timeout: int):
    """Baseline (original `.co`) timing -- constant across candidates, so cache the
    ``(median_us, cov)``. Back-compat: also (over)writes the legacy single-float
    ``realcap_baseline_us.txt``."""
    cache = os.path.join(work, "realcap_baseline.json")
    repeats = _realcap_repeats()
    if os.path.exists(cache):
        try:
            with open(cache) as f:
                d = json.load(f)
            valid, reason = _realcap_cache_valid(d, capture, iters, repeats, work)
            if valid:
                return float(d["median_us"]), float(d.get("cov", 0.0))
            print(f"realcap: ignoring cached baseline ({reason}); remeasuring",
                  file=sys.stderr)
        except Exception:  # noqa: BLE001
            pass
    med, cov, samples = _realcap_measure(capture, work, None, iters, timeout)
    if med:
        try:
            _atomic_json_write(cache, {
                    "protocol_version": 2,
                    "screening_only": True,
                    "median_us": med,
                    "cov": cov,
                    "samples": samples,
                    "capture": os.path.abspath(capture),
                    "iters": int(iters),
                    "repeats": repeats,
                    "point_estimator": "min",
                    "restore_env": _requested_restore_env(),
                    "cache_max_cov": _realcap_cache_max_cov(),
                    "created_at": time.time(),
                    "max_age_seconds": int(os.environ.get(
                        "GEAK_REALCAP_CACHE_MAX_AGE", "1800")),
                    "baseline_sha256": _sha256_file(os.path.join(work, "ref.co")),
                    "capture_identity_sha256": _capture_identity(capture),
                    "physical_gpu_uuid": __import__(
                        "gpu_lock")._device_identity()["uuid"],
                })
            with open(os.path.join(work, "realcap_baseline_us.txt"), "w") as f:
                f.write(str(med))
        except Exception:  # noqa: BLE001
            pass
    return (med, cov) if med else (None, None)


def _capture_asset_dir(capture: str) -> str:
    nested = os.path.join(capture, "capture")
    if os.path.isfile(os.path.join(nested, "dispatch.json")):
        return nested
    return capture


def _persistent_capture_supported(capture: str) -> tuple[bool, str]:
    assets = _capture_asset_dir(capture)
    module_vars = os.path.join(assets, "module_variables.json")
    if not os.path.isfile(module_vars):
        return True, ""
    try:
        payload = json.loads(Path(module_vars).read_text())
    except (OSError, ValueError, TypeError) as exc:
        return False, f"invalid module_variables.json: {exc}"
    if not isinstance(payload, dict):
        return False, "module_variables.json must contain an object"
    # replay.cpp filters variables by captured executable and fails closed only
    # when relevant module globals remain. Do not reject unrelated entries here.
    return True, ""


def _flock_with_timeout(lock, timeout: float) -> None:
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for realcap workspace lock")
            time.sleep(0.05)


def _run_build_command(command: list[str], timeout: int = 600) -> None:
    import gpu_lock
    process = gpu_lock.run_process_group(
        command, capture_output=True, text=True, timeout=timeout)
    if process.returncode:
        raise RuntimeError(
            f"{' '.join(command)} exited {process.returncode}: "
            f"{(process.stderr or process.stdout or '')[-3000:]}")


def _ensure_generated_persistent_harness(
        capture: str, work: str, candidate: str) -> str:
    """Serialize materialization/builds for workers sharing one work directory."""
    lock_path = Path(work, ".generated_persistent_harness.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        _flock_with_timeout(
            lock, float(os.environ.get("GEAK_REALCAP_SESSION_TIMEOUT", "1800")))
        try:
            return _ensure_generated_persistent_harness_locked(
                capture, work, candidate)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _ensure_generated_persistent_harness_locked(
        capture: str, work: str, candidate: str) -> str:
    """Materialize/update the preferred harness inside the work directory."""
    from kerncap import pair_harness

    assets = Path(_capture_asset_dir(capture)).resolve()
    # Persistent replay's baseline is the captured dispatch's own module, not a
    # separately recompiled IR/ASM reference that may be semantically equivalent
    # but byte-different.
    reference = Path(assets, "kernel.hsaco").resolve()
    candidate_path = Path(candidate).resolve()
    project = Path(work, "generated_persistent_harness")
    manifest_path = project / "harness_manifest.json"
    expected_capture = pair_harness._capture_identity(assets)
    expected_replay_source = _sha256_file(
        str(pair_harness._source_asset("replay.cpp")))
    expected_harness_source = pair_harness._harness_source_identity()
    capture_mode = os.environ.get(
        "GEAK_GENERATED_HARNESS_CAPTURE_MODE", "copy").strip().lower()
    if capture_mode not in {"copy", "symlink"}:
        raise ValueError(
            "GEAK_GENERATED_HARNESS_CAPTURE_MODE must be copy or symlink")

    regenerate = not manifest_path.is_file()
    if not regenerate:
        try:
            manifest = json.loads(manifest_path.read_text())
            regenerate = (
                manifest.get("capture_identity_sha256") != expected_capture
                or manifest.get("reference_sha256")
                != _sha256_file(str(reference))
                or manifest.get("capture_mode", "copy") != capture_mode
                or manifest.get("replay_source_sha256")
                != expected_replay_source
                or manifest.get("harness_source_sha256")
                != expected_harness_source
            )
        except (OSError, ValueError, TypeError):
            regenerate = True
    if regenerate:
        if project.exists():
            shutil.rmtree(project)
        pair_harness.generate_pair_harness(
            str(assets), str(reference), str(candidate_path), str(project),
            capture_mode=capture_mode)
    else:
        shutil.copy2(candidate_path, project / "opt.co")
        manifest = json.loads(manifest_path.read_text())
        manifest["optimized_sha256"] = _sha256_file(str(candidate_path))
        _atomic_json_write(str(manifest_path), manifest)
        for source_name, destination_name in pair_harness._SOURCE_ASSETS:
            destination = project / destination_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pair_harness._source_asset(source_name), destination)
        pair_harness._write_runner(project / "run_harness.py")

    build = project / "build"
    _run_build_command([
        "cmake", "-S", str(project), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release", "-DROCM_PATH=/opt/rocm",
    ])
    _run_build_command(["cmake", "--build", str(build), "-j"])
    binary = build / "verify_hsaco"
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        raise RuntimeError(f"generated persistent harness binary missing: {binary}")
    return str(binary)


def _resolve_perf_backend(
        requested: str, capture: str, work: str,
        candidate: str) -> tuple[str, str | None, list[str]]:
    """Select generated persistent -> kerncap persistent -> legacy replay."""
    reasons = []
    supported, unsupported_reason = _persistent_capture_supported(capture)
    if requested in ("auto", "generated-persistent"):
        if supported:
            try:
                return (
                    "generated-persistent",
                    _ensure_generated_persistent_harness(
                        capture, work, candidate),
                    reasons,
                )
            except Exception as exc:  # noqa: BLE001 — auto falls back explicitly
                if requested == "generated-persistent":
                    raise
                reasons.append(f"generated-persistent unavailable: {exc}")
        else:
            if requested == "generated-persistent":
                raise RuntimeError(unsupported_reason)
            reasons.append(f"generated-persistent unavailable: {unsupported_reason}")

    if requested in ("auto", "hip-abi"):
        if supported:
            try:
                from kerncap import _get_replay_path
                _get_replay_path()
                return "hip-abi", None, reasons
            except Exception as exc:  # noqa: BLE001 — auto falls back explicitly
                if requested == "hip-abi":
                    raise
                reasons.append(f"hip-abi unavailable: {exc}")
        else:
            if requested == "hip-abi":
                raise RuntimeError(unsupported_reason)
            reasons.append(f"hip-abi unavailable: {unsupported_reason}")

    return "kerncap-replay", None, reasons


def _elf_text(path: str) -> bytes | None:
    import struct
    try:
        payload = open(path, "rb").read()
    except OSError:
        return None
    if payload[:6] != b"\x7fELF\x02\x01":
        return None
    shoff = struct.unpack_from("<Q", payload, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", payload, 0x3A)
    heads = [struct.unpack_from("<IIQQQQ", payload, shoff + i * shentsize)
             for i in range(shnum)]
    names = payload[heads[shstrndx][4]:heads[shstrndx][4] + heads[shstrndx][5]]
    for name, _kind, _flags, _addr, offset, size in heads:
        if names[name:names.index(b"\0", name)] == b".text":
            return payload[offset:offset + size]
    return None


def _baseline_capture_mismatch(ref: str, capture: str) -> str:
    """Non-empty when the ASM oracle (ref.co) is not the captured executable.

    Paired sessions time the candidate against ref.co. If the object the ASM
    workspace was lowered from is not the captured binary (e.g. an IR rebuild
    that dropped a compile option), every speedup is measured against the
    wrong baseline. Compared on .text, which round-trip assembly preserves
    byte-exactly for every supported language.
    """
    hsaco = os.path.join(capture, "kernel.hsaco")
    if not os.path.isfile(hsaco):
        hsaco = os.path.join(capture, "capture", "kernel.hsaco")
    if os.environ.get("GEAK_ASM_ALLOW_BASELINE_MISMATCH") == "1":
        return ""
    if not (os.path.isfile(ref) and os.path.isfile(hsaco)):
        return ""
    a, b = _elf_text(ref), _elf_text(hsaco)
    if a is None or b is None or a == b:
        return ""
    return ("ASM baseline ref.co is not the captured executable (.text differs: "
            f"{len(a)} vs {len(b)} bytes); the workspace was lowered from a "
            "different binary than the one the capture dispatched, so paired "
            "speedups would be measured against the wrong baseline. Re-lower "
            "ASM from a code object that is ISA-identical to the capture.")


def _realcap_main(a, capture: str, work: str, cand: str, iters: int) -> int:
    """Serialize all materialization, measurement, and report writes per workdir."""
    lock_path = Path(work, ".realcap_session.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            _flock_with_timeout(
                lock,
                float(os.environ.get("GEAK_REALCAP_SESSION_TIMEOUT", "1800")))
        except TimeoutError as exc:
            print("FAIL")
            print(f"realcap: infrastructure_unhealthy: {exc}", file=sys.stderr)
            print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
            _maybe_emit_formal_infrastructure_failure(
                a, capture, work, cand, str(exc),
                int(os.environ.get("GEAK_REALCAP_TIMEOUT", "1800")))
            return 1
        try:
            return _realcap_main_locked(a, capture, work, cand, iters)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def run_realcap_session(
        args, capture: str, work: str, candidate_co: str, iters: int) -> int:
    """Compatibility facade; new callers import ``realcap.session`` directly."""
    from realcap.session import run_realcap_session as run_shared_session
    return run_shared_session(args, capture, work, candidate_co, iters)


def capture_identity(capture: str) -> str:
    """Compatibility facade for the shared capture identity contract."""
    from realcap.identity import capture_identity as shared_capture_identity
    return shared_capture_identity(capture)


def _realcap_main_locked(
        a, capture: str, work: str, cand: str, iters: int) -> int:
    timeout = int(os.environ.get("GEAK_REALCAP_TIMEOUT", "1800"))
    session_timeout = float(os.environ.get(
        "GEAK_REALCAP_SESSION_TIMEOUT", str(timeout)))
    deadline = time.monotonic() + session_timeout
    # More replay iterations -> the within-run steady-state min converges tighter to the
    # kernel's true floor (cheap: extra iters are amortized in one replay). Decoupled
    # from meta.iters (which also drives the synthetic path) via GEAK_REALCAP_ITERS.
    iters = max(iters, int(os.environ.get("GEAK_REALCAP_ITERS", "300")))
    want_bench = a.benchmark or a.full_benchmark
    protocol = getattr(a, "benchmark_protocol", "screening")
    requested_backend = getattr(a, "perf_backend", "auto")
    perf_backend = requested_backend
    persistent_binary = None
    fallback_reasons = []
    if want_bench or a.correctness:
        try:
            perf_backend, persistent_binary, fallback_reasons = _resolve_perf_backend(
                requested_backend, capture, work, cand)
            _remaining_timeout(timeout, deadline)
        except Exception as exc:  # noqa: BLE001 — must stay machine-readable
            # Backend resolution shells out to cmake and to kerncap, so this can
            # raise SubprocessError/OSError/ValueError as well. Any escape here
            # would reach the orchestrator as a bare traceback with no FAIL and
            # no GEAK_RESULT_* marker, indistinguishable from a crash.
            print("FAIL")
            print(f"realcap: infrastructure_unhealthy: {exc}", file=sys.stderr)
            print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
            _maybe_emit_formal_infrastructure_failure(
                a, capture, work, cand, str(exc), timeout,
                perf_backend=perf_backend)
            return 1
        print(f"GEAK_RESULT_PERF_BACKEND_REQUESTED={requested_backend}")
        for reason in fallback_reasons:
            print("GEAK_RESULT_PERF_BACKEND_FALLBACK="
                  f"{' '.join(reason.split())[:1000]}")
    try:
        import gpu_lock
        with gpu_lock.gpu_lock(
                timeout=min(
                    float(os.environ.get("GEAK_GPU_LOCK_WAIT", "1800")),
                    _remaining_timeout(timeout, deadline))):
            health = None
            if want_bench and os.environ.get(
                    "GEAK_GPU_PREFLIGHT", "1").lower() not in ("0", "false", "no"):
                health = gpu_lock.preflight_gpu()
                print(f"GEAK_RESULT_INFRA_STATUS={health['status']}")

            ok = True
            correctness_evidence = None
            if protocol == "paired-abba" and perf_backend != "generated-persistent":
                raise RuntimeError(
                    "formal paired-abba requires generated-persistent correctness; "
                    f"resolved backend was {perf_backend}")
            # A formal report carries session_id so the orchestrator can bind it to
            # the run that requested it. An empty id matches an unset expectation,
            # so refuse to produce formal evidence without one instead of emitting
            # a report that any later consumer would accept.
            if protocol == "paired-abba" and not os.environ.get(
                    "GEAK_FORMAL_SESSION_ID", "").strip():
                raise RuntimeError(
                    "formal paired-abba requires GEAK_FORMAL_SESSION_ID; run it "
                    "through the formal session entry point")
            if a.correctness:
                if perf_backend == "generated-persistent":
                    correctness_evidence = _generated_persistent_correctness(
                        persistent_binary, capture, cand, timeout, deadline)
                    ok = correctness_evidence["status"] == "pass"
                else:
                    passed, ident, total = _parse_validate(
                        _kerncap(
                            ["validate", capture, "--hsaco", cand], timeout,
                            formal=False, deadline=deadline))
                    ok = passed
                    correctness_evidence = {
                        "status": "pass" if passed else "fail",
                        "backend": "kerncap-validate",
                        "method": "shared_capture_output_legacy",
                        "regions_identical": ident,
                        "regions_equivalent": ident,
                        "regions_total": total,
                        "capture_identity_sha256": _capture_identity(capture),
                    }
                print("GEAK_RESULT_CORRECTNESS_BACKEND="
                      f"{correctness_evidence['backend']}")
                print(f"GEAK_RESULT_CORRECTNESS={'pass' if ok else 'fail'}")
                print("OK" if ok else "FAIL")
                if not ok:
                    equivalent = correctness_evidence.get(
                        "regions_equivalent",
                        correctness_evidence.get("regions_identical", 0))
                    total = correctness_evidence.get("regions_total", 0)
                    print(
                        f"realcap: {equivalent}/{total} regions equivalent "
                        "(need all)", file=sys.stderr)
                if not want_bench:
                    return 0 if ok else 1
            if want_bench:
                if a.correctness and not ok:
                    if protocol == "paired-abba":
                        report_path = _write_formal_correctness_failure(
                            capture, work, cand, correctness_evidence,
                            health, timeout)
                        print("GEAK_RESULT_PROTOCOL=paired_abba")
                        print("GEAK_RESULT_PERF_BACKEND=generated-persistent")
                        print("GEAK_RESULT_FORMAL_STATUS=correctness_failed")
                        print("GEAK_RESULT_SCREENING_ONLY=0")
                        print(f"GEAK_RESULT_REPORT={report_path}")
                    return 1
                if protocol == "paired-abba":
                    if not a.full_benchmark:
                        print("FAIL")
                        print("realcap: paired-abba requires --full-benchmark",
                              file=sys.stderr)
                        return 2
                    if not a.correctness:
                        print("FAIL")
                        print("realcap: paired-abba requires --correctness",
                              file=sys.stderr)
                        return 2
                    if perf_backend != "generated-persistent":
                        raise RuntimeError(
                            "formal paired-abba requires generated-persistent "
                            "correctness and timing evidence")
                    result = _hip_abi_formal_paired(
                        capture, work, cand, iters, timeout, deadline,
                        binary=persistent_binary,
                        backend_name=perf_backend)
                    result["correctness"] = correctness_evidence
                    result["measurement_contract"]["correctness_backend"] = (
                        correctness_evidence["backend"])
                    result["measurement_contract"]["correctness_method"] = (
                        correctness_evidence["method"])
                    if health is not None:
                        result["health"] = health
                    _atomic_json_write(
                        result["report_path"],
                        {k: v for k, v in result.items()
                         if k != "report_path"})
                    stats = result["statistics"]
                    print(f"GEAK_RESULT_PROTOCOL={result['protocol']}")
                    print(f"GEAK_RESULT_PERF_BACKEND={perf_backend}")
                    print(f"GEAK_RESULT_FORMAL_STATUS={result['status']}")
                    print("GEAK_RESULT_SCREENING_ONLY=0")
                    print(f"GEAK_RESULT_LATENCY_MS={stats['candidate_us_median'] / 1000.0}")
                    print(f"GEAK_RESULT_SPEEDUP={stats['speedup_estimate']}")
                    print(f"GEAK_RESULT_SPEEDUP_COV={stats['speedup_cv']}")
                    print(f"GEAK_RESULT_SPEEDUP_CI_LOW={stats['speedup_ci95'][0]}")
                    print(f"GEAK_RESULT_SPEEDUP_CI_HIGH={stats['speedup_ci95'][1]}")
                    print("GEAK_RESULT_POSITIVE_BLOCK_FRACTION="
                          f"{stats['positive_block_fraction']}")
                    print(f"GEAK_RESULT_CALIBRATED_MARGIN={stats['calibrated_margin']}")
                    print("GEAK_RESULT_AA_CALIBRATION_PASSED="
                          f"{str(stats['aa_calibration_passed']).lower()}")
                    print(f"GEAK_RESULT_BIMODAL={str(stats['bimodal']).lower()}")
                    print("GEAK_RESULT_CONTAMINATED="
                          f"{str(stats.get('contaminated', False)).lower()}")
                    print(f"GEAK_RESULT_REPORT={result['report_path']}")
                    return 0

                if a.full_benchmark:
                    if perf_backend in ("generated-persistent", "hip-abi"):
                        screening = _hip_abi_screening_paired(
                            capture, cand, iters, timeout, deadline,
                            binary=persistent_binary)
                    else:
                        screening = _realcap_screening_paired(
                            capture, cand, iters, timeout, deadline)
                    contaminated = bool(screening.get("contaminated", False))
                    print(f"GEAK_RESULT_PROTOCOL={screening['protocol']}")
                    print(f"GEAK_RESULT_PERF_BACKEND={perf_backend}")
                    print("GEAK_RESULT_SCREENING_ONLY=1")
                    print("GEAK_RESULT_SCREENING_STATUS="
                          f"{'unstable' if contaminated else screening.get('status', 'measured')}")
                    print(f"GEAK_RESULT_CONTAMINATED={str(contaminated).lower()}")
                    # Contaminated timing is not a measurement. Publishing the
                    # numbers anyway lets a line-oriented parser scrape a speedup
                    # the backend has just declared untrustworthy.
                    if not contaminated:
                        print("GEAK_RESULT_LATENCY_MS="
                              f"{screening['candidate_us_median'] / 1000.0}")
                        print(f"GEAK_RESULT_SPEEDUP={screening['speedup_estimate']}")
                        print(f"GEAK_RESULT_SPEEDUP_COV={screening['speedup_cv']}")
                    report_path = _write_screening_report(
                        screening, capture, work, cand, iters, timeout,
                        perf_backend, correctness_evidence)
                    print(f"GEAK_RESULT_REPORT={report_path}")
                    if contaminated:
                        print("FAIL")
                        print("realcap: screening timing was contaminated",
                              file=sys.stderr)
                        return 1
                    return 0

                if perf_backend in ("generated-persistent", "hip-abi"):
                    screening = _hip_abi_screening_paired(
                        capture, cand, iters, timeout, deadline,
                        binary=persistent_binary)
                    if screening.get("contaminated", False):
                        print("FAIL")
                        print("GEAK_RESULT_SCREENING_STATUS=unstable")
                        print("GEAK_RESULT_CONTAMINATED=true")
                        print("realcap: screening timing was contaminated",
                              file=sys.stderr)
                        return 1
                    cand_us = screening["candidate_us_median"]
                    cand_cov = screening["candidate_latency_cv"]
                else:
                    cand_us, cand_cov, _samples = _realcap_measure(
                        capture, work, cand, iters, timeout)
                if not cand_us:
                    print("FAIL"); print("realcap: no variant timing", file=sys.stderr)
                    return 1
                print("GEAK_RESULT_PROTOCOL=screening")
                print(f"GEAK_RESULT_PERF_BACKEND={perf_backend}")
                print("GEAK_RESULT_SCREENING_ONLY=1")
                print(f"GEAK_RESULT_LATENCY_MS={cand_us / 1000.0}")
                print(f"GEAK_RESULT_LATENCY_COV={cand_cov}")
                return 0
    except subprocess.TimeoutExpired:
        print("FAIL"); print("realcap: kerncap/session timeout",
                             file=sys.stderr)
        print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
        _maybe_emit_formal_infrastructure_failure(
            a, capture, work, cand, "kerncap/session timeout", timeout,
            perf_backend=perf_backend)
        return 1
    except Exception as exc:  # noqa: BLE001 — must stay machine-readable
        print("FAIL")
        print(f"realcap: infrastructure_unhealthy: {exc}", file=sys.stderr)
        print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
        health = None
        if isinstance(exc, ReplayAddressConflict):
            # Host/replay-process VA layout, independent of the GPU chosen:
            # failing over to another device repeats the same failure.
            print("GEAK_RESULT_FAILURE_CLASS=replay_address_conflict")
            health = {
                "status": "infrastructure_unhealthy",
                "reason": str(exc),
                "failure_class": "replay_address_conflict",
                "gpu_failover_useful": False,
            }
        _maybe_emit_formal_infrastructure_failure(
            a, capture, work, cand, str(exc), timeout,
            health=health, perf_backend=perf_backend)
        return 1
    print("no action flag", file=sys.stderr)
    return 2


# ---------------------------------------------------------------------------
# Real-data correctness/timing via kerncap (the "realcap" route).
#
# The synthetic ``diffverify`` oracle builds buffers/scalars from `.co` metadata
# heuristics -- fine for elementwise kernels, but it cannot construct a VALID
# launch for production kernels with mixed int8/bf16 buffers, real strides, or
# pointer-chasing (paged attention block tables / kv-cache indices). For those,
# we gate on a REAL dispatch captured once from the kernel's own app (kerncap):
# the captured kernarg + full device-memory snapshot replays the candidate `.co`
# byte-for-byte against the captured baseline (correctness) and times it.
#
# Enabled when ``GEAK_CAPTURE_DIR`` (or ``meta.capture``) points at a kerncap
# capture dir. The candidate is the ABI-preserving patch-route `.co` from
# ``build_candidate`` (kerncap accepts it because its AMDGPU-note kernarg size
# matches the capture). Each kerncap call is bounded by ``GEAK_REALCAP_TIMEOUT``
# (seconds) so a stalled replay can never hang an unattended team run.
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="asm_harness")
    p.add_argument("--correctness", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--full-benchmark", action="store_true")
    p.add_argument("--benchmark-protocol",
                   choices=("screening", "paired-abba"),
                   default=os.environ.get("GEAK_BENCHMARK_PROTOCOL", "screening"),
                   help="screening may reuse baseline cache; paired-abba always "
                        "fresh-measures A/B and emits confidence bounds")
    p.add_argument(
        "--perf-backend",
        choices=("auto", "generated-persistent", "hip-abi", "kerncap-replay"),
        default=os.environ.get("GEAK_PERF_BACKEND", "auto"),
        help="execution backend: auto prefers a standalone generated persistent "
             "harness in the kernel work dir, then kerncap persistent HIP ABI, "
             "then legacy HSA replay; formal paired-ABBA requires generated "
             "private-view correctness and timing",
    )
    p.add_argument("--profile", action="store_true")
    p.add_argument(
        "--build-only", metavar="OUTPUT",
        help="build the current ASM source and atomically copy the code object "
             "to OUTPUT without running correctness or timing",
    )
    p.add_argument("--emit-realcap-cmd", action="store_true",
                   help="build the candidate and print the realcap profile command "
                        "(kerncap replay --hip-launch) for --work, then exit. Used by "
                        "asm_metrix.sh / external profilers to attach to the SAME real "
                        "captured dispatch. Exits 3 if no capture dir is configured.")
    p.add_argument("--work", default=os.environ.get("GEAK_WORK_DIR"))
    a = p.parse_args(argv)
    if not a.work or not os.path.isdir(a.work):
        print("FAIL"); print("no GEAK_WORK_DIR / --work", file=sys.stderr); return 2
    m = _meta(a.work)
    arch = m.get("arch", "gfx942")
    ref = os.path.join(a.work, "ref.co")
    kernel = m["kernel"]; pack = int(m.get("pack", 1))
    shapes = m.get("shapes", [262144]); seeds = m.get("seeds", [1, 2])
    iters = int(m.get("iters", 100)); cos = float(m.get("cos", 0.9999))

    if a.emit_realcap_cmd:
        capture = m.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
        if not (capture and os.path.isdir(capture)):
            print("no capture dir (GEAK_CAPTURE_DIR / meta.capture)", file=sys.stderr)
            return 3
        try:
            built = build_candidate(a.work, arch, m)
            cand, _route = built
            _emit_build_result(built)
        except Exception as e:  # noqa: BLE001
            print(f"build error: {e}", file=sys.stderr); return 1
        # One dispatch per profiler replay (the profiler aggregates its own replays).
        print(_realcap_profile_cmd(capture, cand,
                                   int(m.get("metrix_replay_iters", 1))))
        return 0

    if a.profile and not (a.correctness or a.benchmark or a.full_benchmark):
        return _do_profile(a.work, m, kernel)

    try:
        built = build_candidate(a.work, arch, m)
        cand, _route = built
        _emit_build_result(built)
    except Exception as e:  # noqa: BLE001
        print("FAIL"); print(f"build error: {e}", file=sys.stderr); return 1

    if a.build_only:
        output = os.path.realpath(a.build_only)
        os.makedirs(os.path.dirname(output), exist_ok=True)
        temporary = f"{output}.tmp-{os.getpid()}"
        try:
            shutil.copyfile(cand, temporary)
            os.replace(temporary, output)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        print(f"GEAK_RESULT_CODE_OBJECT={output}")
        print(f"GEAK_RESULT_CODE_OBJECT_SHA256={_sha256_file(output)}")
        return 0

    # Real-data route: gate correctness/timing on a captured real dispatch
    # (kerncap) instead of the synthetic oracle, for kernels the heuristic
    # launchspec can't drive (mixed dtypes, strides, pointer-chasing).
    capture = m.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
    if capture and os.path.isdir(capture):
        mismatch = _baseline_capture_mismatch(ref, capture)
        if mismatch:
            print("FAIL")
            print(mismatch, file=sys.stderr)
            print("GEAK_RESULT_INFRA_STATUS=rebuild_not_faithful")
            return 2
        return run_realcap_session(a, capture, a.work, cand, iters)
    if a.benchmark_protocol == "paired-abba":
        print("FAIL")
        print("formal paired-abba requires a valid real capture",
              file=sys.stderr)
        print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
        return 2

    want_bench = a.benchmark or a.full_benchmark
    res = dv.verify(cand, ref, kernel, arch=arch, shapes=shapes, seeds=seeds,
                    cos_threshold=cos, iters=(iters if want_bench else 0), pack=pack)
    if res.compile_error:
        print("FAIL"); print(f"harness compile: {res.compile_error}", file=sys.stderr); return 1

    if a.correctness:
        print(f"GEAK_RESULT_CORRECTNESS={'pass' if res.ok else 'fail'}")
        print("OK" if res.ok else "FAIL")
        return 0 if res.ok else 1

    if want_bench:
        cand_ms = [r.cand_ms for r in res.runs if r.cand_ms and r.cand_ms > 0]
        lat = statistics.median(cand_ms) if cand_ms else float("nan")
        print(f"GEAK_RESULT_LATENCY_MS={lat}")
        if a.full_benchmark:
            print(f"GEAK_RESULT_SPEEDUP={res.median_speedup}")
            # Noise indicator for AVO's variance-aware commit gate (commit_noise_k * cv).
            # Worst within-shape coefficient of variation of candidate latency.
            print(f"GEAK_RESULT_SPEEDUP_COV={res.speedup_cov}")
        _emit_roofline_telemetry(a.work, m, ref, kernel, arch)
        return 0 if res.ok else 1

    print("no action flag", file=sys.stderr); return 2


if __name__ == "__main__":
    raise SystemExit(main())
