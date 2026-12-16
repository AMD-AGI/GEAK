#!/usr/bin/env python3
"""GEAK-contract IR harness: lets GEAK optimize a HIP/Triton kernel by editing the
**IR text** (``kernel.ir`` = ``kernel.ll`` for HIP, ``kernel.ttgir`` for Triton) and
recompiling the rest of the way to ``.s`` + ``.co``. It mirrors the asm-workflow
harness exactly — same action flags, same ``GEAK_RESULT_*`` stdout contract — so the
orchestrator/engines need ZERO changes; only ``build_candidate`` and the oracle fork
differ (the editable artifact is one tier higher).

  --correctness     build candidate .co from kernel.ir, verify vs the oracle; OK/FAIL
  --benchmark       print GEAK_RESULT_LATENCY_MS=<median candidate ms> (+ _COV)
  --full-benchmark  also print GEAK_RESULT_SPEEDUP=<orig_ms/cand_ms> (+ _COV)
  --profile         static IR metrics (ir_probe) + best-effort hot-ISA window
  --emit-realcap-cmd build the candidate and print the kerncap replay --hip-launch
                    command for an external profiler (exit 3 if no capture dir).

Oracle fork (runtime, like asm's realcap):
  1. kerncap capture present (GEAK_CAPTURE_DIR / meta.capture)  -> byte-validate +
     time the candidate .co by replaying the captured real dispatch (reuses the
     asm-workflow realcap helpers verbatim).
  2. meta.oracle == "triton_source"  -> launch the recompiled Triton kernel vs the
     source @jit reference on seeded random inputs (cos / atol), in-process.
  3. default ("diff")  -> differential equivalence of candidate.co vs the frozen
     ref.co over shapes x seeds (reuses asm-workflow diffverify verbatim) + timing.

Work dir (``GEAK_WORK_DIR`` or --work):
  ref.co       original/reference code object (frozen oracle; never edited)
  kernel.ir    editable IR (kernel.ll | kernel.ttgir)            <- the edit target
  kernel.src   original source kept for the source-oracle + reference
  candidate.co / candidate.s   recompiled from the edited kernel.ir
  meta.json    {lang, ir_tier, kernel, arch, shapes, seeds, iters, cos, oracle, ...}
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile

import co2s.toolchain as tc            # asm-workflow backend (on PYTHONPATH)
from diffverify import runner as dv    # reuse differential oracle for the .co tier
from realcap.identity import capture_identity
from realcap.protocols import realcap_profile_command
from realcap import session as realcap_session
from geak_asm_harness import _maybe_emit_formal_infrastructure_failure
from capture_provider import code_object_semantic_sha256

# Compatibility patch seam for older offline tests; this is the shared session
# module, not the ASM harness facade.
A = realcap_session

# Formal retests do not fail over to another GPU for this class: the workspace
# itself is invalid, so every device would report the same failure.
WORKSPACE_CONTRACT = "workspace_contract"

import ir_probe
import ir_static_feedback
from ir2co import hip_lower, triton_lower


def _meta(work: str) -> dict:
    with open(os.path.join(work, "meta.json")) as f:
        return json.load(f)


def _check_dynamic_lds(shared: int, meta: dict) -> None:
    """Triton LDS is dynamic: the replay launches with the captured dispatch's
    group_segment_size, so a candidate needing more would run under-allocated."""
    capture = meta.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
    path = os.path.join(capture, "dispatch.json") if capture else ""
    if not os.path.isfile(path):
        return
    with open(path) as f:
        granted = int(json.load(f).get("group_segment_size") or 0)
    if shared > granted:
        raise RuntimeError(
            f"candidate needs {shared} B of LDS but the captured dispatch grants "
            f"{granted} B (group_segment_size); shrink local_alloc / num_stages")


def _flydsl_dynamic_lds(ir_text: str, kernel: str) -> int:
    """Dynamic LDS bytes the FlyDSL module's own host launcher requests for
    ``kernel`` (``gpu.launch_func ... dynamic_shared_memory_size %N`` with ``%N``
    an ``llvm.mlir.constant`` of the same function); 0 without that clause."""
    import re
    lines = ir_text.splitlines()
    for index, line in enumerate(lines):
        if "gpu.launch_func" not in line or f"@{kernel} " not in line:
            continue
        m = re.search(r"dynamic_shared_memory_size\s+(%[\w.]+)", line)
        if not m:
            return 0
        value = re.escape(m.group(1))
        for prev in range(index - 1, -1, -1):
            if re.match(r"\s*llvm\.func\b", lines[prev]):
                break
            c = re.match(rf"\s*{value}\s*=\s*llvm\.mlir\.constant\((-?\d+)\s*:", lines[prev])
            if c:
                return int(c.group(1))
        raise RuntimeError(
            f"cannot resolve dynamic_shared_memory_size {m.group(1)} of {kernel} to a constant")
    raise RuntimeError(f"no gpu.launch_func of {kernel} in kernel.ir")


def _check_flydsl_lds(work: str, cand: str, meta: dict) -> None:
    """GEAK (design §3.2): FlyDSL kernels may use dynamic LDS (KD fixed size 0,
    size passed by the launcher). The replay grants max(KD, captured
    group_segment_size), so the candidate's KD static LDS plus the dynamic size
    its launcher declares must fit the captured dispatch."""
    capture = meta.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
    path = os.path.join(capture, "dispatch.json") if capture else ""
    if not os.path.isfile(path):
        return
    with open(path) as f:
        granted = int(json.load(f).get("group_segment_size") or 0)
    kernel = str(meta.get("kernel") or "")
    import co2s.elf as elfmod
    import co2s.metadata as metamod
    with open(cand, "rb") as handle:
        md = metamod.find_metadata(elfmod.parse(handle.read()))
    static = max((int(k.get(".group_segment_fixed_size") or 0)
                  for k in (metamod.kernels(md) if md else [])
                  if k.get(".name") == kernel), default=0)
    with open(os.path.join(work, "kernel.ir"), encoding="utf-8", errors="replace") as f:
        dynamic = _flydsl_dynamic_lds(f.read(), kernel)
    if static + dynamic > granted:
        raise RuntimeError(
            f"candidate needs {static} B static + {dynamic} B dynamic LDS but the captured "
            f"dispatch grants {granted} B (group_segment_size)")


def _rebuild_fidelity_error(work: str, cand: str, ref: str) -> str:
    """Non-empty when an unedited kernel.ir rebuilds to a different ISA."""
    kernel_ir = os.path.join(work, "kernel.ir")
    ref_ir = os.path.join(work, "ref.ir")
    if not (os.path.isfile(kernel_ir) and os.path.isfile(ref_ir)
            and os.path.isfile(cand) and os.path.isfile(ref)):
        return ""
    with open(kernel_ir, "rb") as f1, open(ref_ir, "rb") as f2:
        if f1.read() != f2.read():
            return ""
    # GEAK: the HIP route may fall back to dropping every uselistorder line
    # (ir2co/hip_lower); an unedited rebuild must be faithful without it.
    try:
        with open(cand + ".asm.json") as f:
            uselist = json.load(f).get("uselistorder")
    except (OSError, ValueError):
        uselist = None
    if uselist == "all_stripped":
        return ("IR rebuild is not faithful: the unedited kernel.ir only lowers after "
                "dropping every uselistorder directive (hip_lower fallback), so llc no "
                "longer reproduces the task build's register allocation.")
    try:
        from capture_provider import hip_isa_equal
        if hip_isa_equal(cand, ref):
            return ""
    except Exception:  # noqa: BLE001 - malformed objects fail elsewhere
        return ""
    return ("IR rebuild is not ISA-faithful: the unedited kernel.ir rebuilds to a "
            "code object whose .text/.rodata/.note differ from ref.co. A compile "
            "option that acts after the IR tier is not being replayed (see "
            "meta.triton_options / flydsl_binary_fragment / hip_build).")


def build_candidate(work: str, arch: str, meta: dict) -> tuple[str, str]:
    """Recompile the edited ``kernel.ir`` into ``candidate.co`` (+ ``candidate.s``).

    Route is the language: ``hip`` lowers ``kernel.ll`` via llc -> llvm-mc + ld.lld;
    ``triton`` re-lowers ``kernel.ttgir`` via IRSource make_llir/amdgcn/hsaco. Returns
    ``(candidate_co_path, lang)``."""
    lang = str(meta.get("lang", "")).lower()
    ir = os.path.join(work, "kernel.ir")
    if not os.path.exists(ir):
        raise RuntimeError(f"no kernel.ir in {work}")
    cand = os.path.join(work, "candidate.co")
    cand_s = os.path.join(work, "candidate.s")
    if lang == "hip":
        hip_lower.lower(ir, cand, cand_s, arch=arch, meta=meta)
    elif lang == "triton":
        _co, _s, ck = triton_lower.lower(ir, cand, cand_s, arch=arch, meta=meta)
        _check_dynamic_lds(int(getattr(getattr(ck, "metadata", None), "shared", 0) or 0), meta)
    elif lang == "flydsl":
        from ir2co import flydsl_lower
        flydsl_lower.lower(ir, cand, cand_s, arch=arch, meta=meta)
        _check_flydsl_lds(work, cand, meta)
    else:
        raise RuntimeError(f"unknown meta.lang={lang!r} (expected hip|triton|flydsl)")
    return cand, lang


# ---------------------------------------------------------------------------
# Triton source oracle: launch the recompiled kernel vs the @jit reference.
# ---------------------------------------------------------------------------

def _import_source_module(work: str, meta: dict):
    """Import the kernel.src copy as a module (it defines ``make_case``)."""
    import importlib.util
    from importlib.machinery import SourceFileLoader
    src = os.path.join(work, meta.get("src", "kernel.src"))
    if not os.path.exists(src):
        raise RuntimeError(f"source module not found: {src}")
    # kernel.src has no .py extension, so name an explicit Python source loader (a
    # bare spec_from_file_location would pick no loader). Its dir is added to sys.path
    # so sibling imports in the example resolve.
    sys.path.insert(0, os.path.dirname(os.path.abspath(src)))
    loader = SourceFileLoader("geak_ir_src", src)
    spec = importlib.util.spec_from_loader("geak_ir_src", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _cosine(a, b) -> float:
    import torch
    a = a.flatten().to(torch.float64)
    b = b.flatten().to(torch.float64)
    denom = (a.norm() * b.norm())
    if denom == 0:
        return 1.0 if torch.allclose(a, b) else 0.0
    return float((a @ b) / denom)




def kernarg_abi(co_path: str) -> dict:
    """Kernel symbols -> (kernarg segment size, arg layout) from the code object metadata."""
    import co2s.elf as elfmod
    import co2s.metadata as metamod
    with open(co_path, "rb") as handle:
        meta = metamod.find_metadata(elfmod.parse(handle.read()))
    out = {}
    for kernel in (metamod.kernels(meta) if meta else []):
        out[kernel.get(".name")] = (
            kernel.get(".kernarg_segment_size"),
            tuple((arg.get(".offset"), arg.get(".size"), arg.get(".value_kind"))
                  for arg in (kernel.get(".args") or [])))
    return out


def abi_mismatch(ref_co: str, cand_co: str) -> str | None:
    """The candidate is launched with K0's captured kernarg buffer, so its kernel
    symbol and kernarg layout must equal K0's."""
    ref, cand = kernarg_abi(ref_co), kernarg_abi(cand_co)
    if not ref:
        return f"no kernel metadata in {ref_co}"
    if ref != cand:
        return f"kernarg ABI differs from K0 (ref={ref} candidate={cand})"
    return None


def _emit_static_feedback(work: str) -> tuple[dict | None, str | None]:
    """Emit IR-only static feedback for the just-built candidate.

    Default policy rejects only one class: ``kernel.ir`` changed but the
    lowered ``candidate.s`` is unchanged. Baseline validation with no IR
    change remains allowed.
    """
    try:
        feedback = ir_static_feedback.analyze(work)
        out = os.path.join(work, "ir_static_feedback.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(feedback, f, indent=2, sort_keys=True)
        reason = ir_static_feedback.should_reject(feedback)
        gate = feedback.get("gate", {})
        clean_reason = str(gate.get("reason", "")).replace(" ", "_") or "none"
        print(
            "GEAK_IR_STATIC_FEEDBACK="
            f"decision={gate.get('decision', 'allow')} "
            f"reason={clean_reason} "
            f"ir_diff={feedback.get('ir', {}).get('diff_lines')} "
            f"isa_diff={feedback.get('isa', {}).get('diff_lines')}"
        )
        return feedback, reason
    except Exception as e:  # noqa: BLE001 -- static feedback must not break infra.
        print(f"GEAK_IR_STATIC_FEEDBACK=error:{e}", file=sys.stderr)
        return None, None


def _triton_source_verify(work: str, meta: dict, arch: str, want_bench: bool,
                          iters: int):
    """Recompile kernel.ttgir, launch it on seeded inputs from the source module's
    ``make_case``, and compare each output to the supplied reference (cos + max
    abs/int diff). Returns ``(ok, latency_ms_or_None, cov)``."""
    import torch
    mod = _import_source_module(work, meta)
    if not hasattr(mod, "make_case"):
        raise RuntimeError("triton_source oracle needs make_case(seed, device) in kernel.src")
    ir = os.path.join(work, "kernel.ir")
    ck = triton_lower.compile_ttgir(ir, arch=arch,
                                    warp_size=int(meta.get("warp_size", 64)),
                                    options=meta.get("triton_options") or None)
    cos_thr = float(meta.get("cos", 0.9999))
    seeds = meta.get("seeds", [1, 2])
    ok = True
    times: list[float] = []
    for seed in seeds:
        case = mod.make_case(seed, device="cuda")
        args = list(case["args"])
        grid = tuple(case["grid"])
        if len(grid) < 3:
            grid = tuple(list(grid) + [1] * (3 - len(grid)))
        ck[grid](*args)
        torch.cuda.synchronize()
        for idx, ref in zip(case["out_idx"], case["ref"]):
            got = args[idx]
            if ref.dtype.is_floating_point:
                c = _cosine(got.float(), ref.float())
                if c < cos_thr:
                    ok = False
            else:
                if not torch.equal(got, ref):
                    ok = False
        if want_bench:
            # min-within-run steady-state floor over `iters` launches.
            reps = max(1, iters)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            best = float("inf")
            for _ in range(reps):
                start.record()
                ck[grid](*args)
                end.record()
                torch.cuda.synchronize()
                best = min(best, start.elapsed_time(end))
            times.append(best)
    lat = statistics.median(times) if times else None
    cov = 0.0
    if len(times) > 1:
        m = statistics.mean(times)
        cov = (statistics.pstdev(times) / m) if m else 0.0
    return ok, lat, cov


def _triton_source_baseline(work: str, meta: dict, arch: str, iters: int):
    """Reference (original .co/ttgir == ref) latency for SPEEDUP. We recompile the
    UNEDITED reference TTGIR snapshot (kept as ``ref.ttgir``) when present; otherwise
    fall back to the source @jit kernel timing recorded at preprocess (meta)."""
    import torch
    ref_ttgir = os.path.join(work, "ref.ttgir")
    if not os.path.exists(ref_ttgir):
        return meta.get("baseline_ms")
    mod = _import_source_module(work, meta)
    ck = triton_lower.compile_ttgir(ref_ttgir, arch=arch,
                                    warp_size=int(meta.get("warp_size", 64)))
    case = mod.make_case(meta.get("seeds", [1])[0], device="cuda")
    args = list(case["args"])
    grid = tuple(case["grid"])
    if len(grid) < 3:
        grid = tuple(list(grid) + [1] * (3 - len(grid)))
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(max(1, iters)):
        start.record(); ck[grid](*args); end.record(); torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end))
    return best


def _triton_source_main(a, work: str, meta: dict, arch: str, iters: int) -> int:
    want_bench = a.benchmark or a.full_benchmark
    try:
        ok, lat, cov = _triton_source_verify(work, meta, arch, want_bench, iters)
    except Exception as e:  # noqa: BLE001
        print("FAIL"); print(f"triton source oracle: {e}", file=sys.stderr); return 1
    if a.correctness and not want_bench:
        print(f"GEAK_RESULT_CORRECTNESS={'pass' if ok else 'fail'}")
        print("OK" if ok else "FAIL")
        return 0 if ok else 1
    if a.correctness and not ok:
        print("FAIL"); return 1
    if want_bench:
        if lat is None:
            print("FAIL"); print("triton source: no timing", file=sys.stderr); return 1
        print(f"GEAK_RESULT_LATENCY_MS={lat}")
        print(f"GEAK_RESULT_LATENCY_COV={cov}")
        if a.full_benchmark:
            base = _triton_source_baseline(work, meta, arch, iters)
            if base and lat:
                print(f"GEAK_RESULT_SPEEDUP={base / lat}")
                print(f"GEAK_RESULT_SPEEDUP_COV={cov}")
        return 0 if ok else 1
    print("no action flag", file=sys.stderr); return 2


# ---------------------------------------------------------------------------
# Profile: static IR metrics (ir_probe) + best-effort hot-ISA window.
# ---------------------------------------------------------------------------

def _emit_static_ir_metrics(work: str, meta: dict) -> None:
    """Parse kernel.ir (high tier) + candidate.s (amdgcn) into the bounded IR vector
    and print it as ``PROFILE_IR <k>=<v>`` lines (deterministic, no GPU needed)."""
    lang = str(meta.get("lang", "")).lower()
    high_tier = str(meta.get("ir_tier", "")).lower()
    ir = os.path.join(work, "kernel.ir")
    cand_s = os.path.join(work, "candidate.s")
    high = open(ir, encoding="utf-8", errors="ignore").read() if os.path.exists(ir) else None
    amd = open(cand_s, encoding="utf-8", errors="ignore").read() if os.path.exists(cand_s) else None
    vec = ir_probe.combine_vectors(high, amd, lang=lang or "hip", high_tier=high_tier)
    if not vec.get("ok"):
        print(f"PROFILE_IR ok=false notes={vec.get('notes')!r}")
        return
    print(f"PROFILE_IR tier={vec.get('tier')}")
    for k, v in sorted(vec.get("metrics", {}).items()):
        print(f"PROFILE_IR {k}={v}")


def _do_profile(work: str, meta: dict, kernel: str, arch: str) -> int:
    """Static IR metrics always; runtime hot-ISA best-effort (GPU + capture/diff
    harness). Never a hard failure: a missing profiler degrades to IR-static only."""
    # 1) Build candidate so candidate.s exists for the static metrics + so a profiler
    #    has a code object to attach to.
    try:
        cand, _ = build_candidate(work, arch, meta)
    except Exception as e:  # noqa: BLE001
        print(f"profile: candidate build failed ({e}); IR-static only", file=sys.stderr)
        cand = None
    _emit_static_ir_metrics(work, meta)
    if str(os.environ.get("GEAK_IR_PROFILE_STATIC_ONLY", "")).lower() in ("1", "true", "yes"):
        print("profile: GEAK_IR_PROFILE_STATIC_ONLY=1 -> skipped runtime hot-ISA profiler")
        return 0

    try:
        import gpu_lock
        import hotspot
    except Exception as e:  # noqa: BLE001
        print(f"profile: {e} (IR-static only)", file=sys.stderr); return 0
    if cand is None:
        return 0

    pk = meta.get("profile_kernel") or kernel
    profcmd = None
    bench_workdir = None
    capture = meta.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
    if capture and os.path.isdir(capture):
        profcmd = realcap_profile_command(
            capture, cand, int(meta.get("profile_iters", 200)))
    elif str(meta.get("oracle", "diff")).lower() == "diff":
        # HIP/.co differential: build the synthetic dispatch harness on ref.co.
        try:
            ref = os.path.join(work, "ref.co")
            shapes = meta.get("shapes", [4096])
            binp, bench_workdir, spec = dv.build_harness_binary(
                ref, kernel, arch=arch, shapes=shapes,
                cos_threshold=float(meta.get("cos", 0.9999)), pack=int(meta.get("pack", 1)))
            profcmd = dv.profile_command(binp, cand, ref, spec,
                                         iters=int(meta.get("profile_iters", 50)))
        except Exception as e:  # noqa: BLE001
            print(f"profile: synthetic harness build failed ({e}); IR-static only",
                  file=sys.stderr)
            return 0
    else:
        # Triton source oracle: no synthetic .co dispatch -> IR-static only is fine.
        print("profile: triton source mode -> IR-static metrics only (no GEAK_PROFILE_BIN)",
              file=sys.stderr)
        return 0

    own = (os.environ.get("HIP_VISIBLE_DEVICES", "") or "").split(",")[0].strip()
    devices = [own]
    # No implicit fallback to GPU 0: a worker that owns GPU 3 must never profile
    # on a device another worker is timing on. Opt in explicitly if the node is
    # known to be exclusively this run's.
    for f in (os.environ.get("GEAK_PROFILE_FALLBACK_GPUS", "") or "").split(","):
        f = f.strip()
        if f and f not in devices:
            devices.append(f)
    insts = None
    try:
        for dev in devices:
            saved = os.environ.get("HIP_VISIBLE_DEVICES")
            if dev:
                os.environ["HIP_VISIBLE_DEVICES"] = dev
            try:
                # Node-wide profiler lock: rocprofv3 / Linex sampling contends on
                # a node-global profiler resource, so concurrent sessions deadlock
                # even on different GPUs. The nested per-device lock keeps
                # profiling from overlapping a timing run on the same GPU.
                with gpu_lock.gpu_lock(name="profiler",
                                       timeout=float(os.environ.get("GEAK_GPU_LOCK_WAIT", "1800"))):
                    with gpu_lock.gpu_lock(
                            device=dev or None,
                            timeout=float(os.environ.get("GEAK_GPU_LOCK_WAIT", "1800"))):
                        insts = hotspot.profile_instructions(
                            profcmd, kernel_filter=pk)
            except Exception as e:  # noqa: BLE001
                print(f"profile: GPU {dev or 'default'} failed ({e})", file=sys.stderr)
                insts = None
            finally:
                if saved is None:
                    os.environ.pop("HIP_VISIBLE_DEVICES", None)
                else:
                    os.environ["HIP_VISIBLE_DEVICES"] = saved
            if insts:
                if dev:
                    print(f"PROFILE device={dev}")
                break
    finally:
        if bench_workdir:
            import shutil
            shutil.rmtree(bench_workdir, ignore_errors=True)
    if not insts:
        print("profile: no instruction samples (IR-static metrics above)", file=sys.stderr)
        return 3
    for it in hotspot.rank(insts, by="stall_cycles", top=8):
        print(f"PROFILE stall={getattr(it, 'stall_cycles', 0):>9} "
              f"lat={getattr(it, 'latency_cycles', 0):>9}  "
              f"{(getattr(it, 'isa', '') or '')[:48]}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ir_harness")
    p.add_argument("--correctness", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--full-benchmark", action="store_true")
    p.add_argument(
        "--benchmark-protocol", choices=("screening", "paired-abba"),
        default=os.environ.get("GEAK_BENCHMARK_PROTOCOL", "screening"))
    p.add_argument(
        "--perf-backend",
        choices=("auto", "generated-persistent", "hip-abi", "kerncap-replay"),
        default=os.environ.get("GEAK_PERF_BACKEND", "generated-persistent"))
    p.add_argument(
        "--exploratory", action="store_true",
        help="allow legacy source/diff smoke checks without authoritative evidence")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--emit-realcap-cmd", action="store_true",
                   help="build the candidate and print the realcap profile command "
                        "(kerncap replay --hip-launch) for --work, then exit (3 if no capture).")
    p.add_argument("--work", default=os.environ.get("GEAK_WORK_DIR"))
    a = p.parse_args(argv)
    if not a.work or not os.path.isdir(a.work):
        print("FAIL"); print("no GEAK_WORK_DIR / --work", file=sys.stderr); return 2
    m = _meta(a.work)
    # Runtime measurement knobs. Useful for IR micro-optimization where default
    # multi-seed COV can dominate sub-1% wins; final validation can still use realcap.
    if os.environ.get("GEAK_IR_ITERS"):
        m["iters"] = int(os.environ["GEAK_IR_ITERS"])
    if os.environ.get("GEAK_IR_SEEDS"):
        m["seeds"] = [int(x) for x in os.environ["GEAK_IR_SEEDS"].split(",") if x.strip()]
    arch = m.get("arch", "gfx942")
    ref = os.path.join(a.work, "ref.co")
    kernel = m.get("kernel", "")
    pack = int(m.get("pack", 1))
    shapes = m.get("shapes", [4096]); seeds = m.get("seeds", [1, 2])
    iters = int(m.get("iters", 100)); cos = float(m.get("cos", 0.9999))

    if a.emit_realcap_cmd:
        capture = m.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
        if not (capture and os.path.isdir(capture)):
            print("no capture dir (GEAK_CAPTURE_DIR / meta.capture)", file=sys.stderr)
            return 3
        try:
            cand, _route = build_candidate(a.work, arch, m)
        except Exception as e:  # noqa: BLE001
            print(f"build error: {e}", file=sys.stderr); return 1
        print(realcap_profile_command(
            capture, cand, int(m.get("metrix_replay_iters", 1))))
        return 0

    if a.profile and not (a.correctness or a.benchmark or a.full_benchmark):
        return _do_profile(a.work, m, kernel, arch)

    capture = m.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
    wants_validation = a.correctness or a.benchmark or a.full_benchmark

    def emit_formal_infra(reason: str, candidate: str | None = None,
                          failure_class: str = "") -> None:
        if a.benchmark_protocol != "paired-abba" or not (capture and os.path.isdir(capture)):
            return
        cand_path = candidate or os.path.join(a.work, "candidate.co")
        if not os.path.isfile(cand_path):
            try:
                cand_path, _route = build_candidate(a.work, arch, m)
            except Exception as exc:  # noqa: BLE001 - original infra reason remains primary
                print(
                    f"ir: failed to materialize formal infra candidate: {exc}",
                    file=sys.stderr)
                return
        _maybe_emit_formal_infrastructure_failure(
            a, capture, a.work, cand_path, reason,
            int(os.environ.get("GEAK_REALCAP_TIMEOUT", "1800")),
            {"status": "infrastructure_unhealthy", "reason": reason,
             **({"failure_class": failure_class} if failure_class else {})},
            perf_backend="generated-persistent")

    if wants_validation and not (capture and os.path.isdir(capture)):
        if not a.exploratory or a.benchmark_protocol == "paired-abba":
            print("FAIL")
            print(
                "IR validation requires a real capture prepared by "
                "ir_prepare_capture.sh", file=sys.stderr)
            print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
            emit_formal_infra("IR validation requires a real capture")
            return 2
    if capture and a.perf_backend != "generated-persistent":
        print("FAIL")
        print(
            "IR validation requires --perf-backend generated-persistent",
            file=sys.stderr)
        print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
        emit_formal_infra(
            "IR validation requires --perf-backend generated-persistent",
            failure_class=WORKSPACE_CONTRACT)
        return 2
    # A capture with no recorded identity never went through capture_provider, so
    # nothing binds it to this workspace. Gating the check on the field's presence
    # made an unbound GEAK_CAPTURE_DIR skip validation entirely.
    if capture and wants_validation:
        expected_identity = m.get("capture_identity_sha256")
        if not expected_identity:
            print("FAIL")
            print(
                "IR capture is not bound to this workspace: meta.json has no "
                "capture_identity_sha256. Prepare it with ir_prepare_capture.sh.",
                file=sys.stderr)
            print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
            emit_formal_infra(
                "IR capture is not bound to this workspace",
                failure_class=WORKSPACE_CONTRACT)
            return 2
        if capture_identity(capture) != expected_identity:
            print("FAIL")
            print("IR capture identity changed after setup", file=sys.stderr)
            print("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy")
            emit_formal_infra(
                "IR capture identity changed after setup",
                failure_class=WORKSPACE_CONTRACT)
            return 2
        # generated-persistent correctness compares the candidate against the
        # capture HSACO. The frozen IR oracle (ref.co from warmup()) must be
        # that same binary; otherwise baseline realcap fails N-1/N on outputs
        # with a misleading region-count signature.
        capture_hsaco = os.path.join(capture, "kernel.hsaco")
        if not os.path.isfile(capture_hsaco):
            capture_hsaco = os.path.join(capture, "capture", "kernel.hsaco")
        if os.path.isfile(ref) and os.path.isfile(capture_hsaco):
            # Compare runtime-relevant ELF sections. Direct warmup import and
            # kerncap launch may differ only in DWARF line records even when
            # their ISA and ROCm kernel metadata are identical.
            ref_sha = code_object_semantic_sha256(ref)
            cap_sha = code_object_semantic_sha256(capture_hsaco)
            if ref_sha != cap_sha and str(m.get("lang", "")).lower() in ("hip", "flydsl"):
                # HIP/FlyDSL rebuild routes (llc / FlyDSL MLIR) differ from the
                # captured binary only in per-compile symbols (__hip_cuid,
                # symbol tables); the executable specialization is the ISA.
                from capture_provider import hip_isa_equal
                if hip_isa_equal(ref, capture_hsaco):
                    print("ir: ref.co is ISA-identical to capture kernel.hsaco "
                          "(symbol-table-only difference accepted)", file=sys.stderr)
                    cap_sha = ref_sha
            if ref_sha != cap_sha:
                print("FAIL")
                print(
                    "IR ref.co does not match the executable specialization "
                    "in capture kernel.hsaco "
                    f"(ref={ref_sha[:16]} capture={cap_sha[:16]}). "
                    "warmup() must JIT the same specialization kerncap "
                    "captures from run_case(); size-1 dummy tensors are a "
                    "common cause. kerncap preparation rebases an unedited "
                    "Triton workspace only when the workload's Triton cache "
                    f"holds the captured binary (meta specialization_source="
                    f"{m.get('specialization_source', 'warmup')}).",
                    file=sys.stderr)
                print("GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch")
                emit_formal_infra(
                    "IR ref.co does not match capture kernel.hsaco",
                    failure_class=WORKSPACE_CONTRACT)
                return 2

    # Build the candidate (correctness/benchmark all need it).
    try:
        cand, _route = build_candidate(a.work, arch, m)
    except Exception as e:  # noqa: BLE001
        print("FAIL"); print(f"build error: {e}", file=sys.stderr); return 1

    abi_reason = abi_mismatch(ref, cand) if os.path.isfile(ref) else None
    if abi_reason:
        print("FAIL"); print(f"IR candidate rejected: {abi_reason}", file=sys.stderr)
        print("GEAK_RESULT_INFRA_STATUS=abi_mismatch")
        return 1

    # Rebuild fidelity: an UNEDITED workspace must rebuild to the reference
    # ISA. A route that drops a post-IR compile option (e.g. Triton's
    # schedule_hint) otherwise yields a different, often slower, baseline and
    # every IR/ASM speedup is measured against the wrong binary.
    fidelity_error = _rebuild_fidelity_error(a.work, cand, ref)
    if fidelity_error:
        print("FAIL")
        print(fidelity_error, file=sys.stderr)
        print("GEAK_RESULT_INFRA_STATUS=rebuild_not_faithful")
        emit_formal_infra(fidelity_error, failure_class=WORKSPACE_CONTRACT)
        return 2

    # Emit IR-only lowering/static feedback before spending realcap/GPU time.
    _feedback, static_reject = _emit_static_feedback(a.work)
    if static_reject:
        print("FAIL")
        print(f"IR static gate rejected candidate: {static_reject}", file=sys.stderr)
        print("GEAK_RESULT_INFRA_STATUS=static_reject")
        return 1

    # Authoritative IR validation uses the shared generated-persistent session.
    if capture and os.path.isdir(capture):
        return realcap_session.run_realcap_session(
            a, capture, a.work, cand, iters)

    # Explicit developer-only smoke path. It never emits formal/report evidence.
    oracle = str(m.get("oracle", "diff")).lower()
    if oracle == "triton_source":
        return _triton_source_main(a, a.work, m, arch, iters)

    # Default: differential equivalence of candidate.co vs frozen ref.co (reused).
    want_bench = a.benchmark or a.full_benchmark
    res = dv.verify(cand, ref, kernel, arch=arch, shapes=shapes, seeds=seeds,
                    cos_threshold=cos, iters=(iters if want_bench else 0), pack=pack)
    if res.compile_error:
        print("FAIL"); print(f"harness compile: {res.compile_error}", file=sys.stderr); return 1
    if a.correctness and not want_bench:
        print(f"GEAK_RESULT_CORRECTNESS={'pass' if res.ok else 'fail'}")
        print("OK" if res.ok else "FAIL")
        return 0 if res.ok else 1
    if want_bench:
        cand_ms = [r.cand_ms for r in res.runs if r.cand_ms and r.cand_ms > 0]
        lat = statistics.median(cand_ms) if cand_ms else float("nan")
        print(f"GEAK_RESULT_LATENCY_MS={lat}")
        if a.full_benchmark:
            print(f"GEAK_RESULT_SPEEDUP={res.median_speedup}")
            print(f"GEAK_RESULT_SPEEDUP_COV={res.speedup_cov}")
        return 0 if res.ok else 1
    print("no action flag", file=sys.stderr); return 2


if __name__ == "__main__":
    raise SystemExit(main())
