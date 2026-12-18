"""co2s: recover a complete ``.s`` (instructions + KD + metadata) from a ``.co``.

Dependency-free. Wraps llvm-objdump/llvm-mc for the instruction body and
round-trip verification; reconstructs the declaration layer (KD + metadata)
directly from the binary without a toolchain.

Knowledge basis: docs/03_declaration_layer/ and docs/04_elf_code_object/.
"""

from . import elf, msgpack_min, kd, metadata, toolchain, recover, roundtrip, patch

__all__ = ["elf", "msgpack_min", "kd", "metadata", "toolchain", "recover",
           "roundtrip", "patch"]
__version__ = "0.1.0"
