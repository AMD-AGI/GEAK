# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Static checker for gfx942 (CDNA3) assembly emitted by superasm (ROCm Super Assembler); also reads LLVM /
llvm-objdump text and gfx942 code objects.

    python -m superasm_check check <x.s | x.co> [--rules hazards,constraints,waitcnt,resources] [--format text|json]
                                   [--fix out.s]

Standard library only (no torch, no superasm import). The instruction table is generated once from a SuperAssembler
checkout into a user cache dir (see isa_model.py). CDNA4 / gfx950 is not covered and is refused.
"""
__version__ = "1.0.0"
