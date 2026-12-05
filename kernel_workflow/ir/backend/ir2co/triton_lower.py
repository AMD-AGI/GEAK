#!/usr/bin/env python3
"""Triton TTGIR -> ``.s`` (AMDGCN) + ``.co`` (hsaco) lowering via ``IRSource``.

The editable artifact for a Triton kernel is ``kernel.ttgir`` (Triton GPU IR, the
tier where layout / pipelining / warp decisions are explicit). ``triton.compile``
accepts an IR *filepath* directly: it wraps it in an ``IRSource`` and continues the
backend pipeline from that tier onward —
``make_llir -> make_amdgcn -> make_hsaco`` — producing a real :class:`CompiledKernel`.
We extract:

  - ``asm['hsaco']`` (bytes)  -> ``out_co``  (a loadable AMD code object == .co)
  - ``asm['amdgcn']`` (str)   -> ``out_s``   (the lowered assembly, part of the deliverable)

and return the live ``CompiledKernel`` so the source-harness can LAUNCH it (a
precompiled Triton kernel launches via ``ck[(gx,gy,gz)](*runtime_args)`` — constexprs
are already baked in, so only the runtime args are passed).

``TRITON_ALWAYS_COMPILE=1`` is pinned so an edited TTGIR is never served from the
content-addressed cache under a stale key.
"""
from __future__ import annotations

import os
import shutil
import tempfile


def _target(arch: str, warp_size: int):
    from triton.backends.compiler import GPUTarget
    return GPUTarget("hip", arch, int(warp_size))


def _as_ttgir_path(ir_path: str) -> tuple[str, str | None]:
    """Triton's ``IRSource`` infers the start stage from the file *extension*, so the
    generic editable name ``kernel.ir`` must be presented to the compiler as
    ``*.ttgir``. Returns ``(path_to_use, tmp_to_cleanup_or_None)``."""
    if str(ir_path).endswith(".ttgir"):
        return str(ir_path), None
    fd, tmp = tempfile.mkstemp(suffix=".ttgir", prefix="ir_ttgir_")
    os.close(fd)
    shutil.copyfile(ir_path, tmp)
    return tmp, tmp


def compile_ttgir(ir_path: str, *, arch: str = "gfx942", warp_size: int = 64,
                  options: dict | None = None):
    """Recompile a TTGIR file into a live :class:`CompiledKernel` (HIP backend)."""
    os.environ.setdefault("TRITON_ALWAYS_COMPILE", "1")
    import triton
    target = _target(arch, warp_size)
    use_path, tmp = _as_ttgir_path(ir_path)
    try:
        return triton.compile(use_path, target=target, options=(options or None))
    finally:
        if tmp:
            os.unlink(tmp)


def lower(ir_path: str, out_co: str, out_s: str, *, arch: str = "gfx942",
          meta: dict | None = None):
    """``kernel.ttgir`` -> ``out_co`` (hsaco) + ``out_s`` (amdgcn).

    Returns ``(out_co, out_s, compiled_kernel)``; the kernel object is kept live so a
    caller (the source-harness) can launch it directly without re-reading the .co."""
    meta = meta or {}
    warp_size = int(meta.get("warp_size", 64))
    options = meta.get("triton_options") or None
    ck = compile_ttgir(ir_path, arch=arch, warp_size=warp_size, options=options)

    hsaco = ck.asm["hsaco"]
    if not isinstance(hsaco, (bytes, bytearray)):
        hsaco = bytes(hsaco)
    with open(out_co, "wb") as f:
        f.write(hsaco)
    amdgcn = ck.asm.get("amdgcn", "")
    with open(out_s, "w") as f:
        f.write(amdgcn if isinstance(amdgcn, str) else amdgcn.decode("utf-8", "ignore"))
    _write_launch_sidecar(out_co, ck)
    return str(out_co), str(out_s), ck


def _write_launch_sidecar(out_co: str, ck) -> None:
    """Launch metadata Triton keeps OUTSIDE the code object (dynamic LDS size,
    warps). A TTGIR edit can change ``shared``; the binary-set deploy hook needs
    it to launch the rebuilt hsaco correctly."""
    import json
    md = getattr(ck, "metadata", None)
    record = {}
    for name in ("shared", "num_warps", "num_stages", "warp_size", "name"):
        value = getattr(md, name, None)
        if isinstance(value, (int, str)):
            record[name] = value
    try:
        with open(str(out_co) + ".triton.json", "w") as f:
            json.dump(record, f, indent=2, sort_keys=True)
    except OSError:
        pass
