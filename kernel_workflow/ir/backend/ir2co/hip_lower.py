#!/usr/bin/env python3
"""HIP LLVM-IR -> ``.s`` -> ``.co`` lowering (the cleanest IR round-trip).

The editable artifact for a HIP kernel is ``kernel.ll`` (textual LLVM IR emitted
by ``amdclang ... -emit-llvm`` for the device side). To realize an edit we:

  1. ``llc -mtriple=amdgcn-amd-amdhsa -mcpu=<arch> <opt> -filetype=asm kernel.ll -o kernel.s``
     — the AMDGPU backend lowers the (edited) IR to AMDGCN assembly + the AMDHSA
     kernel descriptor / metadata, so register/occupancy effects of an IR edit are
     materialized by the compiler (we never hand-fix VGPR/SGPR counts at the IR tier).
  2. reuse the asm-workflow ``co2s.toolchain`` (``llvm-mc`` + ``ld.lld -shared``) to
     assemble + link ``kernel.s`` into a loadable ``.co`` — byte-for-byte the same
     link step the asm workflow uses for its ``.s -> .co`` direction.

``llc`` is discovered on PATH or under the ROCm LLVM bindir. Failures raise
``RuntimeError`` with the tool's stderr so the harness can print an actionable msg.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import co2s.toolchain as tc  # asm-workflow backend (on PYTHONPATH)

_LLC_CANDIDATE_DIRS = ["/opt/rocm/llvm/bin", "/opt/rocm/lib/llvm/bin"]


def find_llc() -> str:
    found = shutil.which("llc")
    if found:
        return found
    for d in _LLC_CANDIDATE_DIRS:
        cand = os.path.join(d, "llc")
        if os.path.isfile(cand):
            return cand
    raise RuntimeError("llc not found (need ROCm LLVM; run inside the container)")


def llc_to_asm(ir_path: str, out_s: str, arch: str = "gfx942",
               opt_level: str = "-O3", extra: list[str] | None = None) -> str:
    """Lower textual LLVM IR -> AMDGCN ``.s`` with ``llc``. Returns ``out_s``."""
    llc = find_llc()
    cmd = [llc, "-mtriple=amdgcn-amd-amdhsa", f"-mcpu={arch}", opt_level,
           "-filetype=asm", str(ir_path), "-o", str(out_s)]
    if extra:
        cmd[5:5] = list(extra)
    cp = subprocess.run(cmd, capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"llc failed: {cp.stderr.strip()}")
    return out_s


def lower(ir_path: str, out_co: str, out_s: str, *, arch: str = "gfx942",
          meta: dict | None = None) -> tuple[str, str]:
    """``kernel.ll`` -> ``out_s`` (AMDGCN) -> ``out_co`` (loadable code object).

    The optimization level passed to ``llc`` defaults to ``-O3`` but is overridable
    via ``meta['llc_opt']`` (e.g. ``-O2``) and ``meta['llc_extra']`` (a list of extra
    flags, e.g. ``['-amdgpu-enable-flat-scratch']``)."""
    meta = meta or {}
    opt_level = str(meta.get("llc_opt", "-O3"))
    extra = meta.get("llc_extra") or None
    llc_to_asm(ir_path, out_s, arch=arch, opt_level=opt_level, extra=extra)

    chain = tc.discover()
    if not (chain.can_assemble and chain.lld):
        raise RuntimeError("need llvm-mc + ld.lld (run in the ROCm container)")
    obj = str(out_co) + ".o"
    tc.assemble(chain, str(out_s), obj, arch)
    tc.link_shared(chain, obj, str(out_co))
    return str(out_co), str(out_s)
