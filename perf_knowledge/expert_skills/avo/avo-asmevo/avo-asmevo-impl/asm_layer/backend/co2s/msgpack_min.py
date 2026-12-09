"""Minimal msgpack decode/encode, just enough for AMDGPU metadata notes.

The ``NT_AMDGPU_METADATA`` note payload is msgpack (docs/04_elf_code_object/
04_note_metadata.md). We avoid the external ``msgpack`` dependency so the tool
runs on machines without it. Only the types that appear in AMDGPU metadata are
handled: nil/bool/int/float/str/bin/array/map.
"""

from __future__ import annotations

import struct
from typing import Any


class MsgpackError(ValueError):
    pass


def unpack(data: bytes) -> Any:
    value, off = _read(data, 0)
    return value


def _read(b: bytes, i: int) -> tuple[Any, int]:
    if i >= len(b):
        raise MsgpackError("unexpected end of msgpack data")
    c = b[i]
    i += 1

    # positive fixint
    if c <= 0x7F:
        return c, i
    # negative fixint
    if c >= 0xE0:
        return c - 0x100, i
    # fixmap
    if 0x80 <= c <= 0x8F:
        return _read_map(b, i, c & 0x0F)
    # fixarray
    if 0x90 <= c <= 0x9F:
        return _read_array(b, i, c & 0x0F)
    # fixstr
    if 0xA0 <= c <= 0xBF:
        return _read_str(b, i, c & 0x1F)

    if c == 0xC0:
        return None, i
    if c == 0xC2:
        return False, i
    if c == 0xC3:
        return True, i

    # bin 8/16/32
    if c == 0xC4:
        n = b[i]; i += 1; return b[i:i + n], i + n
    if c == 0xC5:
        (n,) = struct.unpack_from(">H", b, i); i += 2; return b[i:i + n], i + n
    if c == 0xC6:
        (n,) = struct.unpack_from(">I", b, i); i += 4; return b[i:i + n], i + n

    # float 32/64
    if c == 0xCA:
        (v,) = struct.unpack_from(">f", b, i); return v, i + 4
    if c == 0xCB:
        (v,) = struct.unpack_from(">d", b, i); return v, i + 8

    # uint 8/16/32/64
    if c == 0xCC:
        return b[i], i + 1
    if c == 0xCD:
        (v,) = struct.unpack_from(">H", b, i); return v, i + 2
    if c == 0xCE:
        (v,) = struct.unpack_from(">I", b, i); return v, i + 4
    if c == 0xCF:
        (v,) = struct.unpack_from(">Q", b, i); return v, i + 8

    # int 8/16/32/64
    if c == 0xD0:
        (v,) = struct.unpack_from(">b", b, i); return v, i + 1
    if c == 0xD1:
        (v,) = struct.unpack_from(">h", b, i); return v, i + 2
    if c == 0xD2:
        (v,) = struct.unpack_from(">i", b, i); return v, i + 4
    if c == 0xD3:
        (v,) = struct.unpack_from(">q", b, i); return v, i + 8

    # str 8/16/32
    if c == 0xD9:
        n = b[i]; i += 1; return _read_str(b, i, n)
    if c == 0xDA:
        (n,) = struct.unpack_from(">H", b, i); return _read_str(b, i + 2, n)
    if c == 0xDB:
        (n,) = struct.unpack_from(">I", b, i); return _read_str(b, i + 4, n)

    # array 16/32
    if c == 0xDC:
        (n,) = struct.unpack_from(">H", b, i); return _read_array(b, i + 2, n)
    if c == 0xDD:
        (n,) = struct.unpack_from(">I", b, i); return _read_array(b, i + 4, n)

    # map 16/32
    if c == 0xDE:
        (n,) = struct.unpack_from(">H", b, i); return _read_map(b, i + 2, n)
    if c == 0xDF:
        (n,) = struct.unpack_from(">I", b, i); return _read_map(b, i + 4, n)

    raise MsgpackError(f"unsupported msgpack byte 0x{c:02x} at offset {i - 1}")


def _read_str(b: bytes, i: int, n: int) -> tuple[str, int]:
    return b[i:i + n].decode("utf-8", "replace"), i + n


def _read_array(b: bytes, i: int, n: int) -> tuple[list, int]:
    out = []
    for _ in range(n):
        v, i = _read(b, i)
        out.append(v)
    return out, i


def _read_map(b: bytes, i: int, n: int) -> tuple[dict, int]:
    out: dict = {}
    for _ in range(n):
        k, i = _read(b, i)
        v, i = _read(b, i)
        out[k] = v
    return out, i


# --- tiny encoder (used by tests / fixtures) ---------------------------------

def pack(obj: Any) -> bytes:
    if obj is None:
        return b"\xc0"
    if obj is True:
        return b"\xc3"
    if obj is False:
        return b"\xc2"
    if isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            return bytes([obj])
        if -32 <= obj < 0:
            return bytes([obj & 0xFF])
        if 0 <= obj <= 0xFF:
            return b"\xcc" + bytes([obj])
        if 0 <= obj <= 0xFFFF:
            return b"\xcd" + struct.pack(">H", obj)
        if 0 <= obj <= 0xFFFFFFFF:
            return b"\xce" + struct.pack(">I", obj)
        if 0 <= obj:
            return b"\xcf" + struct.pack(">Q", obj)
        return b"\xd3" + struct.pack(">q", obj)
    if isinstance(obj, float):
        return b"\xcb" + struct.pack(">d", obj)
    if isinstance(obj, str):
        enc = obj.encode("utf-8")
        n = len(enc)
        if n <= 0x1F:
            return bytes([0xA0 | n]) + enc
        if n <= 0xFF:
            return b"\xd9" + bytes([n]) + enc
        if n <= 0xFFFF:
            return b"\xda" + struct.pack(">H", n) + enc
        return b"\xdb" + struct.pack(">I", n) + enc
    if isinstance(obj, (bytes, bytearray)):
        n = len(obj)
        if n <= 0xFF:
            return b"\xc4" + bytes([n]) + bytes(obj)
        if n <= 0xFFFF:
            return b"\xc5" + struct.pack(">H", n) + bytes(obj)
        return b"\xc6" + struct.pack(">I", n) + bytes(obj)
    if isinstance(obj, list):
        n = len(obj)
        if n <= 0x0F:
            head = bytes([0x90 | n])
        elif n <= 0xFFFF:
            head = b"\xdc" + struct.pack(">H", n)
        else:
            head = b"\xdd" + struct.pack(">I", n)
        return head + b"".join(pack(x) for x in obj)
    if isinstance(obj, dict):
        n = len(obj)
        if n <= 0x0F:
            head = bytes([0x80 | n])
        elif n <= 0xFFFF:
            head = b"\xde" + struct.pack(">H", n)
        else:
            head = b"\xdf" + struct.pack(">I", n)
        return head + b"".join(pack(k) + pack(v) for k, v in obj.items())
    raise MsgpackError(f"cannot pack {type(obj).__name__}")
