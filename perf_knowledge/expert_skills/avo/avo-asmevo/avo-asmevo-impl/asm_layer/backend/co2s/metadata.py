"""Extract and render the AMDGPU metadata note.

``NT_AMDGPU_METADATA`` (type 32, note name "AMDGPU") carries a msgpack map that
is equivalent to the ``.amdgpu_metadata`` YAML block in a ``.s`` file
(docs/04_elf_code_object/04_note_metadata.md, docs/03_declaration_layer/
03_amdgpu_metadata_fields.md).

We decode the msgpack to a Python dict and re-emit a block-style YAML document
that ``llvm-mc`` can reassemble.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from . import msgpack_min
from .elf import ElfFile

NT_AMDGPU_METADATA = 32

_PLAIN_SCALAR = re.compile(r"^[A-Za-z0-9_./:+\-]+$")

# YAML 1.1 resolves these (case-insensitively) to bool/null, NOT strings. LLVM's
# metadata reader uses a YAML-1.1-style parser, so an arg whose ``.name`` is one of
# these (real kernels do use ``N``/``K``-style names) would deserialize to a bool and
# the HSA metadata verifier then rejects the whole note ("invalid HSA metadata").
# Emitting them quoted keeps them strings. (Plain numbers are already quoted via the
# leading-digit guard below.)
_YAML11_NONSTRING = frozenset(
    s.lower() for s in (
        "y", "yes", "n", "no", "true", "false", "on", "off",
        "null", "none", "~",
    )
)


def find_metadata(elf: ElfFile) -> Optional[dict]:
    """Return the decoded metadata dict, or None if no metadata note exists."""
    for note in elf.notes:
        if note.ntype == NT_AMDGPU_METADATA and note.name.startswith("AMDGPU"):
            decoded = msgpack_min.unpack(note.desc)
            if isinstance(decoded, dict):
                return decoded
    return None


def _scalar(v: Any) -> str:
    if v is None:
        return "''"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, bytes):
        return "'" + v.hex() + "'"
    s = str(v)
    if s == "":
        return "''"
    if _PLAIN_SCALAR.match(s) and not s[0].isdigit() and s.lower() not in _YAML11_NONSTRING:
        return s
    return "'" + s.replace("'", "''") + "'"


def _emit(value: Any, indent: int, out: list[str]) -> None:
    pad = "  " * indent
    if isinstance(value, dict):
        for k in sorted(value.keys(), key=str):
            v = value[k]
            key = _scalar(k)
            if isinstance(v, (dict, list)) and v:
                out.append(f"{pad}{key}:")
                _emit(v, indent + 1, out)
            else:
                out.append(f"{pad}{key}: {_scalar_or_empty(v)}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and item:
                # "- key: val" with subsequent keys aligned under the dash.
                keys = sorted(item.keys(), key=str)
                first = keys[0]
                fv = item[first]
                if isinstance(fv, (dict, list)) and fv:
                    out.append(f"{pad}- {_scalar(first)}:")
                    _emit(fv, indent + 2, out)
                else:
                    out.append(f"{pad}- {_scalar(first)}: {_scalar_or_empty(fv)}")
                for k in keys[1:]:
                    v = item[k]
                    sub = "  " * (indent + 1)
                    if isinstance(v, (dict, list)) and v:
                        out.append(f"{sub}{_scalar(k)}:")
                        _emit(v, indent + 2, out)
                    else:
                        out.append(f"{sub}{_scalar(k)}: {_scalar_or_empty(v)}")
            else:
                out.append(f"{pad}- {_scalar_or_empty(item)}")
    else:
        out.append(f"{pad}{_scalar(value)}")


def _scalar_or_empty(v: Any) -> str:
    if isinstance(v, (dict, list)) and not v:
        return "{}" if isinstance(v, dict) else "[]"
    return _scalar(v)


def to_yaml_block(meta: dict) -> str:
    """Render the metadata dict as an ``.amdgpu_metadata`` directive block."""
    body: list[str] = ["---"]
    _emit(meta, 0, body)
    body.append("...")
    inner = "\n".join(body)
    return "\t.amdgpu_metadata\n" + inner + "\n\t.end_amdgpu_metadata\n"


def kernels(meta: dict) -> list[dict]:
    ks = meta.get("amdhsa.kernels", [])
    return [k for k in ks if isinstance(k, dict)]


def unrepresentable_arg_names(meta: dict) -> list[str]:
    """Arg names that llvm-mc cannot reassemble from the ``.amdgpu_metadata`` text.

    llvm-mc's metadata YAML reader resolves YAML-1.1 bool tokens (``N``/``Y``/
    ``yes``/``no``/``on``/``off``/``true``/``false``, case-insensitive) to a bool
    even when quoted or ``!!str``-tagged, so an arg literally named ``N`` (real
    aiter kernels do this) deserializes to a non-string and the HSA metadata
    verifier rejects the whole note. The binary msgpack note in the original .co
    is unaffected — such kernels must be optimized via the ABI-preserving ``patch``
    route (which keeps the original note) rather than a full text round-trip.
    """
    bad: list[str] = []
    for k in kernels(meta):
        for a in k.get(".args", []):
            if not isinstance(a, dict):
                continue
            nm = a.get(".name")
            if isinstance(nm, str) and nm.lower() in _YAML11_NONSTRING and nm not in bad:
                bad.append(nm)
    return bad


def target_triple(meta: dict) -> Optional[str]:
    t = meta.get("amdhsa.target")
    return t if isinstance(t, str) else None
