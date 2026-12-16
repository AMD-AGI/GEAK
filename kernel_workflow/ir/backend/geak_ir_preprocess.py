#!/usr/bin/env python3
"""GEAK IR preprocess: turn a HIP/Triton source into a ready-to-optimize IR work dir.

Mirrors ``geak_asm_preprocess.py`` but lowers ONE tier less: the editable artifact is
**IR text** (``kernel.ll`` for HIP, ``kernel.ttgir`` for Triton) instead of ``kernel.s``.

Materializes ``$GEAK_WORK_DIR``:

  kernel.ir    editable IR (kernel.ll | kernel.ttgir)            <- the edit target
  ref.ir       frozen BASELINE IR (unedited copy of kernel.ir); the diff/finalize ref
  kernel.src   copy of the original source (HIP .hip / Triton .py); the source oracle
               + human reference
  ref.co       frozen reference code object lowered from the ORIGINAL IR (oracle)
  ref.s        lowered reference assembly (informational)
  ref.ttgir    (triton) frozen reference TTGIR snapshot (for SPEEDUP baseline)
  meta.json    {lang, ir_tier, kernel, arch, shapes, seeds, iters, cos, oracle, ...}
  harness.py   self-contained shim (GEAK_IR_SRC + GEAK_WORK_DIR baked in)

HIP path: ``amdclang ... -emit-llvm -S`` (device-only) -> kernel.ll; then llc + llvm-mc
+ ld.lld -> ref.co. Oracle = differential vs ref.co (reuses asm diffverify).
Triton path: launch the @jit kernel once (the module's ``warmup()``), snapshot its
TTGIR/hsaco/metadata. Oracle = the source @jit reference (``meta.oracle=triton_source``).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import geak_asm_preprocess as P   # reuse _first_kernel / infer_pack / infer_arch
from ir2co import hip_lower


def _amdclang() -> str:
    for c in ("amdclang", "/opt/rocm/llvm/bin/amdclang", "clang", "/opt/rocm/llvm/bin/clang"):
        p = shutil.which(c) or (c if os.path.isfile(c) else None)
        if p:
            return p
    raise RuntimeError("amdclang/clang not found (need ROCm; run inside the container)")


def _emit_hip_llvm_ir(src: str, out_ll: str, arch: str) -> str:
    """Emit textual device-side LLVM IR from a HIP source with amdclang.

    Tries the modern ``--offload-device-only`` then the older ``--cuda-device-only``
    spelling; either yields the device IR (host code dropped). ``-O3`` matches the
    optimization level the asm workflow assumes its input was built at."""
    cc = _amdclang()
    base = [cc, "-x", "hip", f"--offload-arch={arch}", "-O3", "-std=c++17",
            "-emit-llvm", "-S", "-Wno-unused-result", str(src), "-o", str(out_ll)]
    last = None
    for device_flag in ("--offload-device-only", "--cuda-device-only"):
        cmd = list(base)
        cmd.insert(4, device_flag)
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode == 0 and os.path.exists(out_ll):
            return out_ll
        last = cp.stderr
    raise RuntimeError(f"amdclang -emit-llvm failed: {(last or '').strip()}")


def _write_harness(work: str) -> None:
    src_dir = os.path.dirname(os.path.abspath(__file__))
    hdr = ("#!/usr/bin/env python3\n"
           "import os as _os, sys as _sys\n"
           "_os.environ.setdefault('GEAK_IR_SRC', " + repr(src_dir) + ")\n"
           "_os.environ.setdefault('GEAK_WORK_DIR', " + repr(os.path.abspath(work)) + ")\n"
           "_sys.path.insert(0, _os.environ['GEAK_IR_SRC'])\n"
           "from geak_ir_harness import main\n"
           "# flags: --correctness --benchmark --full-benchmark --profile\n"
           "# markers: GEAK_RESULT_LATENCY_MS GEAK_RESULT_SPEEDUP\n"
           "raise SystemExit(main())\n")
    with open(os.path.join(work, "harness.py"), "w") as f:
        f.write(hdr)


def _resolve_kernel_symbol(ref_co: str, kernel: str | None) -> str | None:
    """Map a configured (demangled prefix) HIP kernel name to one code-object
    symbol. Exact symbols win; otherwise a unique substring match. Ambiguous
    prefixes (template instantiations) keep the configured name: the capture
    later binds the dispatched instantiation."""
    if not kernel:
        return kernel
    try:
        symbols = P._kernel_names(ref_co)
    except Exception:  # noqa: BLE001
        symbols = []
    if kernel in symbols:
        return kernel
    hits = [s for s in symbols if kernel in s]
    return hits[0] if len(hits) == 1 else kernel


def prepare_hip(src: str, work: str, *, kernel=None, arch=None, shapes=None,
                seeds=None, iters=100, cos=0.9999, pack=None,
                task_dir: str | None = None, task_source: str | None = None) -> dict:
    os.makedirs(work, exist_ok=True)
    arch = arch or "gfx942"
    ir = os.path.join(work, "kernel.ir")
    build_info: dict = {}
    if task_dir:
        # GEAK torch-extension task: reproduce the task build and emit the
        # exact device IR it compiles (see hip_task_build).
        import hip_task_build
        rel = task_source or os.path.relpath(os.path.abspath(src), os.path.abspath(task_dir))
        if rel.startswith(".."):
            raise RuntimeError(
                f"--task-source is required when {src} is outside --task-dir")
        build_info = hip_task_build.lower_task_source(
            task_dir, src, rel, __import__("pathlib").Path(ir), arch=arch)
    else:
        _emit_hip_llvm_ir(src, ir, arch)
    # Freeze a pristine copy of the ORIGINAL IR as the baseline (kernel.ir becomes the
    # optimized IR once edited; ref.ir is the unedited reference for diffing/finalize).
    shutil.copyfile(ir, os.path.join(work, "ref.ir"))
    # Freeze the reference .co by lowering the ORIGINAL (unedited) IR all the way down.
    ref_co = os.path.join(work, "ref.co")
    ref_s = os.path.join(work, "ref.s")
    hip_lower.lower(ir, ref_co, ref_s, arch=arch, meta={})
    kernel = _resolve_kernel_symbol(ref_co, kernel) or P._first_kernel(ref_co)
    if pack is None:
        try:
            import kerneldb_assist
            pack = kerneldb_assist.infer_pack(ref_co, kernel)
        except Exception:  # noqa: BLE001
            pack = None
        if pack is None:
            pack = P.infer_pack_from_symbol(kernel)
    shutil.copyfile(src, os.path.join(work, "kernel.src"))
    meta = {
        "lang": "hip", "ir_tier": "llvm", "kernel": kernel, "arch": arch,
        "pack": int(pack), "shapes": shapes or [4096], "seeds": seeds or [1, 2],
        "iters": int(iters), "cos": float(cos), "oracle": "diff",
        "src": "kernel.src",
    }
    if build_info:
        meta["hip_build"] = {
            "task_dir": os.path.abspath(task_dir),
            "task_source": build_info["task_source"],
            "task_copy": build_info["task_copy"],
            "device_ir_command": build_info["device_ir_command"],
        }
    with open(os.path.join(work, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    _write_harness(work)
    return meta


# Compile options that keep steering codegen *after* the TTGIR tier, so re-lowering
# kernel.ir without them silently yields a different object than the one warmup()
# snapshotted as the baseline. ``waves_per_eu`` is the sharpest case: it becomes an
# LLVM function attribute that steers register allocation, and dropping it moved a
# real gfx942 GEMM from 256 to 267 VGPRs. The tile knobs are already baked into the
# TTGIR text, but are replayed too so one option set drives every recompile.
_TTGIR_RELOWER_OPTIONS = (
    "num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim", "kpack",
)



# Backend options that steer lowering AFTER the TTGIR tier but are not ints
# (or are ints outside the historical tuple). ``schedule_hint`` is the sharp
# case: a fused-MoE launcher passing "memory-bound-attention" compiled to a
# different (and 21% faster) binary than the same TTGIR re-lowered without it.
_TTGIR_RELOWER_EXTRA = (
    ("schedule_hint", str), ("enable_fp_fusion", bool),
    ("allow_flush_denorm", bool), ("num_ctas", int),
    ("launch_cooperative_grid", bool),
)


def relower_extra_options(source) -> dict:
    """Typed extra relower options from a metadata object or dict."""
    out = {}
    for name, kind in _TTGIR_RELOWER_EXTRA:
        value = (source.get(name) if isinstance(source, dict)
                 else getattr(source, name, None))
        if kind is bool and isinstance(value, bool):
            out[name] = value
        elif kind is int and isinstance(value, int) and not isinstance(value, bool):
            out[name] = int(value)
        elif kind is str and isinstance(value, str):
            out[name] = value
    return out


def _relower_options(md) -> dict:
    """Backend options to replay whenever ``kernel.ir`` is lowered again."""
    options = {}
    for name in _TTGIR_RELOWER_OPTIONS:
        value = getattr(md, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            options[name] = int(value)
    options.update(relower_extra_options(md))
    return options


def _is_compiled_kernel(obj) -> bool:
    return hasattr(obj, "metadata") and hasattr(obj, "asm")


def _kernel_identity(ck):
    hsaco = ck.asm.get("hsaco", b"") if isinstance(ck.asm, dict) else b""
    return getattr(ck, "name", ""), bytes(hsaco) if hsaco else id(ck)


# GEAK: case passed to the source's ``warmup(case)`` hook (``--case``; the
# GEAK task's ir_capture.json "case"). None keeps the hook's own default.
_WARMUP_CASE: str | None = None


def _call_warmup(mod):
    return mod.warmup(_WARMUP_CASE) if _WARMUP_CASE else mod.warmup()


def _require_flydsl_02() -> str:
    """GEAK: FlyDSL v0.2 task kernels need flydsl>=0.2 (PipelineConfig, fx.struct);
    /opt/venv ships 0.1.x. Fail with an explicit message instead of a deep error."""
    try:
        import flydsl
    except ImportError as exc:
        raise RuntimeError(
            "flydsl is not importable; put a private flydsl>=0.2 install on PYTHONPATH "
            "(ir_capture.json \"env\")") from exc
    version = str(getattr(flydsl, "__version__", "0"))
    try:
        major, minor = (int(x) for x in version.split(".")[:2])
    except ValueError:
        major, minor = 0, 0
    if (major, minor) < (0, 2):
        raise RuntimeError(
            f"flydsl>=0.2 is required, found {version} at {getattr(flydsl, '__file__', '?')}; "
            "put the private flydsl>=0.2 install on PYTHONPATH (ir_capture.json \"env\")")
    return version


def _warmup_compiled_kernel(mod, jit_cls=None):
    """Run ``mod.warmup()`` and return the one kernel it compiled.

    Source rounds wrap kernels in autotuners and launcher objects, so ``warmup()``
    may return a list, an Autotuner, or nothing useful. Every compile goes through
    ``JITFunction.warmup``, so the kernels it produces are recorded and used when
    the return value is not itself a single compiled kernel.
    """
    if jit_cls is None:
        try:
            from triton.runtime.jit import JITFunction as jit_cls
        except ImportError:
            jit_cls = None
    compiled = []
    original = getattr(jit_cls, "warmup", None) if jit_cls is not None else None
    if original is not None:
        def recording(self, *args, **kwargs):
            ck = original(self, *args, **kwargs)
            compiled.append(ck)
            return ck
        jit_cls.warmup = recording
    try:
        ret = _call_warmup(mod)
    finally:
        if original is not None:
            jit_cls.warmup = original
    if _is_compiled_kernel(ret):
        return ret
    if (isinstance(ret, (list, tuple)) and len(ret) == 1
            and _is_compiled_kernel(ret[0])):
        return ret[0]
    unique = {}
    for ck in compiled:
        if _is_compiled_kernel(ck):
            unique.setdefault(_kernel_identity(ck), ck)
    if len(unique) == 1:
        return next(iter(unique.values()))
    names = sorted(str(getattr(ck, "name", "?")) for ck in unique.values())
    raise RuntimeError(
        f"triton warmup() must compile exactly one kernel for this case; it returned "
        f"{type(ret).__name__} and compiled {len(unique)} kernel(s) {names}")


def prepare_triton(src: str, work: str, *, arch=None, seeds=None, iters=100,
                   cos=0.9999, source_lang: str = "triton") -> dict:
    """Import the Triton source module, run its ``warmup()`` to JIT-compile once, and
    snapshot the TTGIR (editable) + hsaco/amdgcn (reference) + compile metadata."""
    os.makedirs(work, exist_ok=True)
    os.environ.setdefault("TRITON_ALWAYS_COMPILE", "1")
    import importlib.util
    sys.path.insert(0, os.path.dirname(os.path.abspath(src)))
    spec = importlib.util.spec_from_file_location("geak_ir_src_pre", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "warmup"):
        raise RuntimeError("triton source must define warmup() -> CompiledKernel")
    ck = _warmup_compiled_kernel(mod)
    md = ck.metadata
    warp_size = getattr(md, "warp_size", 64)
    # arch from the compiled target if not overridden.
    if arch is None:
        arch = getattr(md, "arch", None) or getattr(getattr(md, "target", None), "arch", None) or "gfx942"
    ttgir = ck.asm["ttgir"]
    with open(os.path.join(work, "kernel.ir"), "w") as f:
        f.write(ttgir)
    with open(os.path.join(work, "ref.ttgir"), "w") as f:
        f.write(ttgir)
    # Baseline IR (unedited) under the unified ref.ir name shared with the HIP path.
    with open(os.path.join(work, "ref.ir"), "w") as f:
        f.write(ttgir)
    with open(os.path.join(work, "ref.co"), "wb") as f:
        hsaco = ck.asm["hsaco"]
        f.write(hsaco if isinstance(hsaco, (bytes, bytearray)) else bytes(hsaco))
    with open(os.path.join(work, "ref.s"), "w") as f:
        f.write(ck.asm.get("amdgcn", ""))
    shutil.copyfile(src, os.path.join(work, "kernel.src"))
    meta = {
        "lang": "triton", "ir_tier": "ttgir", "kernel": ck.name, "arch": str(arch),
        "warp_size": int(warp_size),
        "num_warps": getattr(md, "num_warps", None),
        "num_stages": getattr(md, "num_stages", None),
        "triton_options": _relower_options(md),
        "shapes": [0], "seeds": seeds or [1, 2], "iters": int(iters),
        "cos": float(cos), "oracle": "triton_source", "src": "kernel.src",
    }
    if source_lang and source_lang != "triton":
        # The IR route stays "triton" (TTGIR re-lower); remember the Source
        # language so finalize/feedback can address the right adapter.
        meta["source_lang"] = str(source_lang)
    with open(os.path.join(work, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    _write_harness(work)
    return meta


def _flydsl_dump_dirs(root: str) -> list[str]:
    out = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        d = os.path.join(root, name)
        if os.path.isdir(d) and any(f.endswith("_reconcile_unrealized_casts.mlir")
                                    for f in os.listdir(d)):
            out.append(d)
    return out


def _stage_file(d: str, suffix: str) -> str | None:
    hits = sorted(f for f in os.listdir(d) if f.endswith(suffix))
    return os.path.join(d, hits[-1]) if hits else None


def prepare_flydsl(src: str, work: str, *, kernel=None, arch=None, seeds=None,
                   iters=100, cos=0.9999) -> dict:
    """Import a FlyDSL source, run its ``warmup()`` with FlyDSL IR dumping on,
    and snapshot the LLVM-dialect MLIR (editable), the embedded code object
    (reference) and the binary-serialization pass options."""
    os.makedirs(work, exist_ok=True)
    dump_root = os.path.join(os.path.abspath(work), "flydsl_dump")
    shutil.rmtree(dump_root, ignore_errors=True)
    os.environ["FLYDSL_DUMP_IR"] = "1"
    os.environ["FLYDSL_DUMP_DIR"] = dump_root
    import importlib.util
    _require_flydsl_02()
    import flydsl.compiler.jit_function as jf
    fragments: list = []
    # flydsl >= 0.2 returns a PipelineConfig; 0.1.x a (fragments, llvm_opts) tuple.
    hook = ("_pipeline_fragments_for_mode"
            if hasattr(jf, "_pipeline_fragments_for_mode") else "_pipeline_fragments")
    original = getattr(jf, hook)

    def recording(backend):
        result = original(backend)
        if isinstance(result, tuple):
            fragments.append((list(result[0]), result[1]))
        else:
            fragments.append((list(result.fragments), result.llvm_opts))
        return result

    setattr(jf, hook, recording)
    sys.path.insert(0, os.path.dirname(os.path.abspath(src)))
    try:
        spec = importlib.util.spec_from_file_location("geak_ir_flydsl_src", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "warmup"):
            raise RuntimeError(
                "flydsl source must define warmup() that builds and launches the "
                "representative case once (FlyDSL compiles on first call)")
        _call_warmup(mod)
    finally:
        setattr(jf, hook, original)
        os.environ.pop("FLYDSL_DUMP_IR", None)
    dirs = _flydsl_dump_dirs(dump_root)
    if kernel:
        dirs = [d for d in dirs if kernel in os.path.basename(d)] or dirs
    if len(dirs) != 1:
        raise RuntimeError(
            f"flydsl warmup() must compile exactly one kernel (or pass --kernel); "
            f"dumped {[os.path.basename(d) for d in dirs]}")
    d = dirs[0]
    llvm_mlir = _stage_file(d, "_reconcile_unrealized_casts.mlir")
    binary_mlir = _stage_file(d, "_gpu_module_to_binary.mlir")
    if not (llvm_mlir and binary_mlir):
        raise RuntimeError(f"incomplete FlyDSL dump in {d}")
    from ir2co import flydsl_lower
    binary = flydsl_lower.extract_binary_from_mlir(binary_mlir)
    fragment = flydsl_lower.DEFAULT_FRAGMENT
    llvm_options: dict = {}
    for frags, llvm_opts in fragments:
        for frag in frags:
            if str(frag).strip().startswith("gpu-module-to-binary"):
                fragment = str(frag).strip()
                llvm_options = dict(llvm_opts or {})
    for name in ("kernel.ir", "ref.ir"):
        shutil.copyfile(llvm_mlir, os.path.join(work, name))
    with open(os.path.join(work, "ref.co"), "wb") as f:
        f.write(binary)
    isa = _stage_file(d, "_final_isa.s")
    if isa:
        shutil.copyfile(isa, os.path.join(work, "ref.s"))
    llvm_ll = _stage_file(d, "_llvm_ir.ll")
    if llvm_ll:
        shutil.copyfile(llvm_ll, os.path.join(work, "ref.ll"))
    shutil.copyfile(src, os.path.join(work, "kernel.src"))
    kernel_name = kernel or os.path.basename(d)
    try:
        kernel_name = _resolve_kernel_symbol(os.path.join(work, "ref.co"), kernel_name) \
            or kernel_name
    except Exception:  # noqa: BLE001
        pass
    meta = {
        "lang": "flydsl", "ir_tier": "llvm_mlir", "kernel": kernel_name,
        "arch": arch or "gfx942", "shapes": [0], "seeds": seeds or [1, 2],
        "iters": int(iters), "cos": float(cos), "oracle": "diff",
        "src": "kernel.src", "flydsl_binary_fragment": fragment,
        "flydsl_llvm_options": llvm_options,
        "flydsl_dump": os.path.basename(d),
    }
    try:
        import flydsl
        meta["flydsl_version"] = str(getattr(flydsl, "__version__", ""))
    except Exception:  # noqa: BLE001
        pass
    with open(os.path.join(work, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    _write_harness(work)
    return meta


def _detect_lang(src: str, explicit: str | None) -> str:
    if explicit:
        return explicit.lower()
    ext = os.path.splitext(str(src))[1].lower()
    if ext in (".hip", ".cpp", ".cu", ".cc", ".c"):
        return "hip"
    if ext == ".py":
        return "triton"
    if ext in (".ll",):
        return "hip"
    if ext in (".ttgir", ".mlir"):
        return "triton"
    raise ValueError(f"cannot infer lang from {src!r}; pass --lang hip|triton")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="geak_ir_preprocess")
    p.add_argument("src", help="HIP source (.hip/.cpp) or Triton module (.py)")
    p.add_argument("-o", "--work", default=os.environ.get("GEAK_WORK_DIR"))
    p.add_argument("--lang", default=None, choices=["hip", "triton", "gluon", "flydsl"],
                   help="default: infer from extension. gluon reuses the Triton "
                        "TTGIR route (Gluon kernels compile through Triton's backend)")
    p.add_argument("-k", "--kernel", default=None, help="(hip) kernel symbol; default first")
    p.add_argument("--arch", default=None, help="target arch (default gfx942 / triton target)")
    p.add_argument("--pack", type=int, default=None, help="(hip) buffer pack multiplier")
    p.add_argument("--shapes", default="4096")
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--cos", type=float, default=0.9999)
    p.add_argument("--task-dir", default=None,
                   help="(hip) GEAK task dir whose compile_command/build.ninja "
                        "defines the exact device compile")
    p.add_argument("--case", default=None,
                   help="(GEAK) case passed to the source's warmup(case) hook")
    p.add_argument("--task-source", default=None,
                   help="(hip) task-relative path of the source file")
    a = p.parse_args(argv)
    if not a.work:
        print("need --work / GEAK_WORK_DIR", file=sys.stderr); return 2
    lang = _detect_lang(a.src, a.lang)
    global _WARMUP_CASE
    _WARMUP_CASE = a.case or None
    if a.task_dir and lang != "hip":
        # Python Sources import task-local helpers; expose the task dir both
        # on sys.path and to the source's warmup() (ML_SOURCE_TASK_DIR).
        task_dir = os.path.abspath(a.task_dir)
        os.environ["ML_SOURCE_TASK_DIR"] = task_dir
        sys.path.insert(0, task_dir)
        scripts = os.path.join(task_dir, "scripts")
        if os.path.isdir(scripts):
            sys.path.insert(1, scripts)
    shapes = [int(x) for x in str(a.shapes).split(",") if x.strip()]
    seeds = [int(x) for x in str(a.seeds).split(",") if x.strip()]
    if lang == "flydsl":
        meta = prepare_flydsl(a.src, a.work, kernel=a.kernel, arch=a.arch,
                              seeds=seeds, iters=a.iters, cos=a.cos)
    elif lang == "hip":
        meta = prepare_hip(a.src, a.work, kernel=a.kernel, arch=a.arch, pack=a.pack,
                           shapes=shapes, seeds=seeds, iters=a.iters, cos=a.cos,
                           task_dir=a.task_dir, task_source=a.task_source)
    else:
        meta = prepare_triton(a.src, a.work, arch=a.arch, seeds=seeds,
                              iters=a.iters, cos=a.cos, source_lang=lang)
    print(f"prepared {a.work}: lang={meta['lang']} ir_tier={meta['ir_tier']} "
          f"kernel={meta['kernel']} arch={meta['arch']} oracle={meta['oracle']} "
          f"(edit kernel.ir; ref.co is the oracle)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
