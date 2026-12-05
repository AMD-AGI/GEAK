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


def prepare_hip(src: str, work: str, *, kernel=None, arch=None, shapes=None,
                seeds=None, iters=100, cos=0.9999, pack=None) -> dict:
    os.makedirs(work, exist_ok=True)
    arch = arch or "gfx942"
    ir = os.path.join(work, "kernel.ir")
    _emit_hip_llvm_ir(src, ir, arch)
    # Freeze a pristine copy of the ORIGINAL IR as the baseline (kernel.ir becomes the
    # optimized IR once edited; ref.ir is the unedited reference for diffing/finalize).
    shutil.copyfile(ir, os.path.join(work, "ref.ir"))
    # Freeze the reference .co by lowering the ORIGINAL (unedited) IR all the way down.
    ref_co = os.path.join(work, "ref.co")
    ref_s = os.path.join(work, "ref.s")
    hip_lower.lower(ir, ref_co, ref_s, arch=arch, meta={})
    kernel = kernel or P._first_kernel(ref_co)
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
        ret = mod.warmup()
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
                   cos=0.9999) -> dict:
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
    p.add_argument("--lang", default=None, choices=["hip", "triton"],
                   help="default: infer from extension")
    p.add_argument("-k", "--kernel", default=None, help="(hip) kernel symbol; default first")
    p.add_argument("--arch", default=None, help="target arch (default gfx942 / triton target)")
    p.add_argument("--pack", type=int, default=None, help="(hip) buffer pack multiplier")
    p.add_argument("--shapes", default="4096")
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--cos", type=float, default=0.9999)
    a = p.parse_args(argv)
    if not a.work:
        print("need --work / GEAK_WORK_DIR", file=sys.stderr); return 2
    lang = _detect_lang(a.src, a.lang)
    shapes = [int(x) for x in str(a.shapes).split(",") if x.strip()]
    seeds = [int(x) for x in str(a.seeds).split(",") if x.strip()]
    if lang == "hip":
        meta = prepare_hip(a.src, a.work, kernel=a.kernel, arch=a.arch, pack=a.pack,
                           shapes=shapes, seeds=seeds, iters=a.iters, cos=a.cos)
    else:
        meta = prepare_triton(a.src, a.work, arch=a.arch, seeds=seeds,
                              iters=a.iters, cos=a.cos)
    print(f"prepared {a.work}: lang={meta['lang']} ir_tier={meta['ir_tier']} "
          f"kernel={meta['kernel']} arch={meta['arch']} oracle={meta['oracle']} "
          f"(edit kernel.ir; ref.co is the oracle)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
