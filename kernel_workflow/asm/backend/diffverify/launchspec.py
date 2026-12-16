"""Infer a runnable launch spec for a kernel from its ``.co`` metadata alone.

No source is available to the agent, so grid/block, buffer element counts and
dtypes come from heuristics over the metadata ``.args`` plus the workgroup-size
constraints in the metadata (docs/09_co_input_workflow/04 §3-§4):

* ``global_buffer``      -> a buffer; default dtype float32, length = N.
* ``by_value`` (4 bytes) -> the *last* one is taken as the length N (int);
  earlier ones are treated as float constants.
* ``by_value`` (8 bytes) -> long = N.
* block = ``.reqd_workgroup_size`` if present, else a default capped by
  ``.max_flat_workgroup_size``; grid = ceil(N / block.x).

Buffers are over-allocated by ``guard_elems`` trailing elements seeded with a
canary so an out-of-bounds write is detected after the launch.

These are *defaults*: callers may override any field, or load/save the spec as
JSON, so a wrong heuristic can be corrected without code changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import co2s.elf as elfmod
import co2s.metadata as metamod

_HIDDEN = "hidden"
_DEFAULT_BLOCK = 256
_DEFAULT_N = 4096
_GUARD_ELEMS = 64


@dataclass
class Arg:
    offset: int
    size: int
    role: str            # "buffer" | "scalar"
    ctype: str           # "float" | "int" | "long"
    count: Optional[str] = None   # buffer length: "n" or int literal (as str)
    value: Optional[str] = None   # scalar value: "n" or numeric literal (as str)


@dataclass
class LaunchSpec:
    kernel: str
    explicit_size: int
    n: int = _DEFAULT_N
    block: int = _DEFAULT_BLOCK
    reqd_block: Optional[int] = None
    max_flat_workgroup_size: Optional[int] = None
    guard_elems: int = _GUARD_ELEMS
    seed: int = 1234
    atol: float = 1e-3
    rtol: float = 1e-3
    cos_threshold: float = 0.9999
    pack: int = 1                  # buffer element multiplier (float4 packing)
    args: list[Arg] = field(default_factory=list)

    @property
    def grid(self) -> int:
        b = self.block or 1
        return (self.n + b - 1) // b

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel, "explicit_size": self.explicit_size,
            "n": self.n, "block": self.block, "reqd_block": self.reqd_block,
            "max_flat_workgroup_size": self.max_flat_workgroup_size,
            "guard_elems": self.guard_elems, "seed": self.seed,
            "atol": self.atol, "rtol": self.rtol,
            "cos_threshold": self.cos_threshold, "pack": self.pack,
            "args": [{k: v for k, v in {
                "offset": a.offset, "size": a.size, "role": a.role,
                "ctype": a.ctype, "count": a.count, "value": a.value,
            }.items() if v is not None} for a in self.args],
        }


# Bytes/element for a roofline dtype label. Used to turn the inferred buffer count
# into an analytic HBM-traffic estimate (the byte axis of the roofline). Compute
# (FLOPs) is op-specific and unknown for an arbitrary `.co`, so we only emit the
# byte axis — enough for AVO to classify memory-bound vs basement regimes.
_DTYPE_BYTES = {
    "fp64": 8, "f64": 8, "double": 8,
    "fp32": 4, "f32": 4, "float": 4, "tf32": 4,
    "fp16": 2, "f16": 2, "half": 2, "bf16": 2,
    "fp8": 1, "f8": 1, "int8": 1, "i8": 1,
}


def estimate_traffic(spec: "LaunchSpec", *, dtype: str = "fp32",
                     bytes_per_elem: Optional[int] = None) -> dict[str, Any]:
    """Best-effort analytic HBM traffic for the **elementwise** case (the asm-only
    sweet spot: each global buffer is streamed once over ``n`` elements).

    Returns ``{bytes, dtype, elementwise, n_buffers}``. ``elementwise`` is True only
    when every explicit arg is a buffer (count=="n") or a run-invariant scalar — i.e.
    when "buffers streamed once" is a faithful DRAM-traffic model. For compute-bound
    kernels (GEMM/conv: data reuse, LDS staging) this model is WRONG, so callers MUST
    gate emission on ``elementwise`` and stay silent otherwise (AVO's roofline then
    remains inert, exactly as designed — never fed a misleading byte count).

    Deterministic and dependency-free (unit-tested without a GPU).
    """
    dt = str(dtype or "fp32").lower()
    bpe = int(bytes_per_elem) if bytes_per_elem else _DTYPE_BYTES.get(dt, 4)
    buffers = [a for a in spec.args if a.role == "buffer"]
    # Elementwise iff there is >=1 buffer and no buffer has a non-"n" element count
    # (a fixed-size buffer signals staging/reduction, i.e. not a clean stream).
    elementwise = bool(buffers) and all(
        (a.count in (None, "n")) for a in buffers) and all(
        (a.role in ("buffer", "scalar")) for a in spec.args)
    per_buffer = spec.n * max(1, spec.pack) * bpe
    total = per_buffer * len(buffers)
    return {
        "bytes": int(total),
        "dtype": dt,
        "elementwise": elementwise,
        "n_buffers": len(buffers),
    }


def from_dict(d: dict[str, Any]) -> LaunchSpec:
    spec = LaunchSpec(
        kernel=d["kernel"], explicit_size=int(d["explicit_size"]),
        n=int(d.get("n", _DEFAULT_N)), block=int(d.get("block", _DEFAULT_BLOCK)),
        reqd_block=d.get("reqd_block"),
        max_flat_workgroup_size=d.get("max_flat_workgroup_size"),
        guard_elems=int(d.get("guard_elems", _GUARD_ELEMS)),
        seed=int(d.get("seed", 1234)), atol=float(d.get("atol", 1e-3)),
        rtol=float(d.get("rtol", 1e-3)),
        cos_threshold=float(d.get("cos_threshold", 0.9999)),
        pack=int(d.get("pack", 1)))
    for a in d.get("args", []):
        spec.args.append(Arg(int(a["offset"]), int(a["size"]), a["role"],
                             a["ctype"], a.get("count"), a.get("value")))
    return spec


def _kernel_meta(co_path: str, kernel: str) -> dict:
    with open(co_path, "rb") as f:
        elf = elfmod.parse(f.read())
    meta = metamod.find_metadata(elf)
    if not meta:
        raise ValueError(f"{co_path}: no AMDGPU metadata note")
    for k in metamod.kernels(meta):
        if k.get(".name") == kernel:
            return k
    have = [k.get(".name") for k in metamod.kernels(meta)]
    raise ValueError(f"kernel {kernel!r} not in metadata; have {have}")


def _reqd_block_x(km: dict) -> Optional[int]:
    r = km.get(".reqd_workgroup_size")
    if isinstance(r, list) and r and isinstance(r[0], int) and r[0] > 0:
        return int(r[0])
    return None


def infer(co_path: str, kernel: str, n: int = _DEFAULT_N,
          block: Optional[int] = None, seed: int = 1234,
          cos_threshold: float = 0.9999, pack: int = 1) -> LaunchSpec:
    km = _kernel_meta(co_path, kernel)
    raw = km.get(".args", []) or []
    explicit = [a for a in raw
                if not str(a.get(".value_kind", "")).startswith(_HIDDEN)]
    hidden_off = [a.get(".offset", 0) for a in raw
                  if str(a.get(".value_kind", "")).startswith(_HIDDEN)]
    explicit_size = (min(hidden_off) if hidden_off
                     else int(km.get(".kernarg_segment_size", 0)))

    max_flat = km.get(".max_flat_workgroup_size")
    reqd = _reqd_block_x(km)
    if block is None:
        block = reqd or _DEFAULT_BLOCK
    if isinstance(max_flat, int) and max_flat > 0:
        block = min(block, max_flat)

    spec = LaunchSpec(
        kernel=kernel, explicit_size=int(explicit_size), n=n, block=int(block),
        reqd_block=reqd, max_flat_workgroup_size=max_flat,
        seed=seed, cos_threshold=cos_threshold, pack=int(pack))

    # Pick the single "length" scalar: prefer an 8-byte by_value (int64 N or a
    # float4 pack-count); else the last 4-byte by_value. Every OTHER by_value is
    # a run-invariant constant -- its exact value is irrelevant to differential
    # equivalence (oracle and candidate get identical bytes).
    bv = [i for i, a in enumerate(explicit)
          if str(a.get(".value_kind", "")) == "by_value"]
    bv8 = [i for i in bv if int(explicit[i].get(".size", 0)) == 8]
    count_idx = bv8[0] if bv8 else (bv[-1] if bv else -1)
    for i, a in enumerate(explicit):
        off, size = int(a.get(".offset", 0)), int(a.get(".size", 0))
        kind = str(a.get(".value_kind", ""))
        if kind == "global_buffer":
            spec.args.append(Arg(off, size, "buffer", "float", count="n"))
        elif kind == "by_value":
            if i == count_idx:
                spec.args.append(Arg(off, size, "scalar",
                                     "long" if size == 8 else "int", value="n"))
            elif size == 8:
                spec.args.append(Arg(off, size, "scalar", "long", value="0"))
            else:
                spec.args.append(Arg(off, size, "scalar", "float", value="2.0"))
        else:
            spec.args.append(Arg(off, size, "scalar",
                                 "long" if size == 8 else "int", value="0"))
    return spec
