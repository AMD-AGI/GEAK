#!/usr/bin/env python3
"""FlyDSL IR -> code object, using FlyDSL's own MLIR toolchain.

FlyDSL lowers ``@flyc.kernel`` through Fly/ROCDL MLIR to the LLVM dialect and
then runs ``gpu-module-to-binary`` (ROCDL serialization: LLVM IR, device-lib
link, O2 optimization, AMDGPU codegen, lld) inside its bundled MLIR. Its LLVM
is newer than ROCm's (``nocreateundeforpoison`` etc.), so the textual LLVM IR
it can print does not parse with ``/opt/rocm/llvm`` tools.

The editable IR tier is therefore the LLVM-dialect MLIR module right before
``gpu-module-to-binary`` (FlyDSL dump stage ``*_reconcile_unrealized_casts``).
Rebuilding it with the recorded binary fragment reproduces FlyDSL's code object
ISA-exactly (.text/.rodata/.note identical).
"""
from __future__ import annotations

import re

DEFAULT_FRAGMENT = 'gpu-module-to-binary{format=fatbin opts=""}'


def _with_format(fragment: str, fmt: str) -> str:
    if "format=" in fragment:
        return re.sub(r"format=\w+", f"format={fmt}", fragment, count=1)
    return fragment.replace("gpu-module-to-binary", f"gpu-module-to-binary{{format={fmt}}}", 1)


def _serialize(text: str, fragment: str,
               llvm_opts: dict | None = None) -> list[tuple[str, bytes]]:
    from contextlib import nullcontext

    from flydsl._mlir import ir
    from flydsl._mlir.dialects import gpu
    from flydsl._mlir.passmanager import PassManager

    if llvm_opts:
        from flydsl.compiler.llvm_options import llvm_options
        scope = llvm_options(llvm_opts)
    else:
        scope = nullcontext()
    out = []
    with scope, ir.Context():
        module = ir.Module.parse(text)
        PassManager.parse(f"builtin.module({fragment})").run(module.operation)
        for op in module.body.operations:
            if op.operation.name != "gpu.binary":
                continue
            name = str(op.attributes["sym_name"]).strip('"')
            for raw in op.attributes["objects"]:
                out.append((name, bytes(gpu.ObjectAttr(raw).object)))
    if not out:
        raise RuntimeError("gpu-module-to-binary produced no gpu.binary object")
    return out


def lower(ir_path: str, out_co: str, out_s: str, *, arch: str = "gfx942",
          meta: dict | None = None) -> tuple[str, str]:
    """LLVM-dialect MLIR (with gpu.module) -> ``out_co`` (hsaco) + ``out_s``."""
    meta = meta or {}
    fragment = str(meta.get("flydsl_binary_fragment") or DEFAULT_FRAGMENT)
    text = open(ir_path, encoding="utf-8").read()
    llvm_opts = meta.get("flydsl_llvm_options") or None
    objects = _serialize(text, fragment, llvm_opts)
    if len(objects) != 1:
        raise RuntimeError(
            f"expected one gpu.binary object, got {[n for n, _ in objects]}")
    payload = objects[0][1]
    if payload[:4] != b"\x7fELF":
        raise RuntimeError("FlyDSL serialization did not produce an ELF code object")
    with open(out_co, "wb") as f:
        f.write(payload)
    try:
        isa = _serialize(text, _with_format(fragment, "isa"), llvm_opts)[0][1]
        with open(out_s, "wb") as f:
            f.write(isa)
    except Exception as exc:  # noqa: BLE001 - assembly is informational
        with open(out_s, "w") as f:
            f.write(f"// FlyDSL isa serialization failed: {exc}\n")
    return out_co, out_s


def extract_binary_from_mlir(path: str) -> bytes:
    """Code object embedded in a post-``gpu-module-to-binary`` MLIR dump."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import gpu

    with ir.Context():
        module = ir.Module.parse(open(path, encoding="utf-8").read())
        for op in module.body.operations:
            if op.operation.name == "gpu.binary":
                return bytes(gpu.ObjectAttr(op.attributes["objects"][0]).object)
    raise RuntimeError(f"no gpu.binary in {path}")
