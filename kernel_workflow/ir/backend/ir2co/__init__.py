"""ir2co — recompile an editable IR text artifact back into a code object.

The analogue of asm-workflow's ``co2s`` (which goes ``.co`` <-> ``.s``): here the
editable artifact is one tier higher (LLVM IR or Triton GPU IR) and we re-lower it
the rest of the way to ``.s`` + ``.co``:

  - :mod:`ir2co.hip_lower`     — ``kernel.ll`` (LLVM IR) ->(llc)-> ``.s`` ->(llvm-mc+ld.lld)-> ``.co``
  - :mod:`ir2co.triton_lower`  — ``kernel.ttgir`` ->(IRSource make_llir/amdgcn/hsaco)-> ``.s`` + ``.co``

Both expose ``lower(ir_path, out_co, out_s, *, arch, meta)`` returning the produced
``(out_co, out_s)`` (triton also returns the live ``CompiledKernel`` for launching).
The HIP path reuses the asm-workflow ``co2s.toolchain`` (llvm-mc + ld.lld) verbatim,
so the ``.s -> .co`` link step is identical to the asm workflow.
"""
from __future__ import annotations

__all__ = ["hip_lower", "triton_lower"]
