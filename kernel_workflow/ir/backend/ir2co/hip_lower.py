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
import re
import shutil
import subprocess
import tempfile

import co2s.toolchain as tc  # asm-workflow backend (on PYTHONPATH)

_USELIST_ASM = re.compile(r"^\s*uselistorder\s+ptr\s+asm\b.*$", re.M)
_USELIST_ANY = re.compile(r"^\s*uselistorder(_bb)?\b.*$", re.M)

# GEAK: which use-list variant the last llc_to_asm() call compiled:
# "none" (no directives), "kept" (only inline-asm directives dropped; they never
# parse) or "all_stripped" (fallback; scheduling ties may differ from hipcc).
LAST_USELIST_MODE = "none"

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

    def run(path: str):
        cmd = [llc, "-mtriple=amdgcn-amd-amdhsa", f"-mcpu={arch}", opt_level,
               "-filetype=asm", str(path), "-o", str(out_s)]
        if extra:
            cmd[5:5] = list(extra)
        return subprocess.run(cmd, capture_output=True, text=True)

    global LAST_USELIST_MODE
    text = open(ir_path, encoding="utf-8", errors="surrogateescape").read()
    if "uselistorder" not in text:
        cp = run(ir_path)
        LAST_USELIST_MODE = "none"
    else:
        # Use-list order directives (``-emit-llvm-uselists``) make llc
        # reproduce hipcc's ISA exactly. Inline-asm directives never parse,
        # and an IR edit can invalidate the others; fall back to dropping
        # them (codegen stays correct, only scheduling ties may differ).
        variants = (("kept", _USELIST_ASM.sub("", text)),
                    ("all_stripped", _USELIST_ANY.sub("", text)))
        cp = None
        for mode, variant in variants:
            LAST_USELIST_MODE = mode
            fd, tmp = tempfile.mkstemp(suffix=".ll", prefix="hip_lower_")
            os.close(fd)
            try:
                with open(tmp, "w", encoding="utf-8", errors="surrogateescape") as f:
                    f.write(variant)
                cp = run(tmp)
            finally:
                os.unlink(tmp)
            if cp.returncode == 0:
                break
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
    # GEAK: record whether use-list orders survived (Setup step 4 requires the
    # unedited rebuild to be faithful WITHOUT the all-stripped fallback).
    write_asm_sidecar(out_co, out_s, uselistorder=LAST_USELIST_MODE)
    return str(out_co), str(out_s)


def _sha256(path: str) -> str:
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_asm_sidecar(out_co: str, out_s: str, **extra) -> str:
    """Record that ``out_s`` is the compiler assembly ``out_co`` was built from.

    The ASM level edits compiler-emitted assembly for HIP (disassembling a
    multi-kernel code object does not round-trip byte-exactly); consumers
    verify both digests before trusting the pairing."""
    import json
    sidecar = str(out_co) + ".asm.json"
    payload = {"asm": os.path.basename(str(out_s)), "asm_sha256": _sha256(out_s),
               "co_sha256": _sha256(out_co), **extra}
    with open(sidecar, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return sidecar
