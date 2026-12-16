#!/usr/bin/env python3
"""Deterministic IR probe for ir-workflow (vendored from avo-workflow + an LLVM-IR tier).

Turns lower-level compiler IR into a small, bounded metric vector the profile step
surfaces as static, candidate-specific evidence (it changes with every IR edit, so it
complements the runtime hot-ISA window).

Three tiers, by design (all pure / deterministic / unit-tested on text):
  - Triton **TTGIR**     (``parse_ttgir``)  — layout round-trips, pipeline depth, warps, LDS.
  - HIP **LLVM-IR**      (``parse_llvm``)   — the editable HIP artifact (``kernel.ll``):
                                             vectorization, intrinsic calls, loop metadata,
                                             memory ops, address-space mix.
  - AMDGPU **asm/MIR**   (``parse_amdgcn``) — lowered occupancy ground truth (vgpr/spill/lds).

``combine_vectors`` merges a high-level tier (TTGIR or LLVM) with the lowered AMDGCN
so one vector carries both the lowering choices and their realized occupancy cost.

Graceful: any failure (unsupported lang/tier, empty parse) -> ``ok=false`` (the IR
path is then inert, never misleading).

Subcommands
-----------
parse   --ir-file F --lang triton|hip [--tier ttgir|llvm|amdgcn] [--config JSON]
combine --high F1 --amdgcn F2 [--lang hip|triton] [--high-tier ttgir|llvm] [--config JSON]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def _int_after(pattern: str, text: str) -> int | None:
    m = re.search(pattern, text, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _first_int(text: str, *patterns: str) -> int | None:
    for pat in patterns:
        v = _int_after(pat, text)
        if v is not None:
            return v
    return None


def parse_ttgir(text: str) -> dict:
    """Triton GPU IR. Signals: LDS round-trips (convert_layout), pipeline depth,
    warp count, matrix-core selection, LDS bytes."""
    convert_layout = len(re.findall(r"convert_layout", text))
    num_warps = _int_after(r'num[-_]warps"?\s*=\s*(\d+)', text)
    num_stages = _int_after(r'num[-_]?stages"?\s*=\s*(\d+)', text)
    lds_bytes = _int_after(r'shared\s*=\s*(\d+)', text)
    mma_used = bool(re.search(r"mfma|#mma|\bnvidia_mma\b|tt\.dot", text, re.IGNORECASE))
    return {
        "convert_layout": convert_layout,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "lds_bytes": lds_bytes,
        "mma_used": mma_used,
    }


# --- LLVM-IR tier (new): the editable HIP artifact, kernel.ll -----------------
_VEC_TYPE_RE = re.compile(r"<\s*(\d+)\s*x\s*(?:float|double|half|bfloat|i\d+)\s*>")
_INTRINSIC_RE = re.compile(r"call[^\n]*@llvm\.(amdgcn\.[a-z0-9_.]+|[a-z0-9_.]+)", re.I)
_FAST_INTRINSIC_RE = re.compile(
    r"@llvm\.(amdgcn\.rcp|amdgcn\.rsq|amdgcn\.sqrt|exp2|log2|sqrt|fmuladd)", re.I)


def parse_llvm(text: str) -> dict:
    """Textual LLVM IR (HIP device, ``amdclang -emit-llvm``). Editable-tier signals:

      - ``vector_ops``      number of vectorized SSA values (``<N x T>`` typed) — a
                            proxy for whether the IR is using packed/wide math+memory.
      - ``max_vector_width`` widest vector lane count seen (4 for float4-style packing).
      - ``intrinsic_calls`` total ``@llvm.*`` intrinsic call sites.
      - ``fast_intrinsics``  fast-math / hardware intrinsics (rcp/rsq/sqrt/exp2/log2/
                            fmuladd) — the strength-reduction levers that yield real
                            wins (mirrors the asm ``v_rcp_f32`` story one tier up).
      - ``loads`` / ``stores``  memory op counts (traffic proxy).
      - ``fdiv_count``      IEEE divisions still present (each is a candidate for an
                            ``llvm.amdgcn.rcp`` + fast-math reciprocal rewrite).
      - ``has_loop_md``     loop metadata present (``!llvm.loop``) — unroll/pipeline hook.
      - ``addrspace_local`` ``addrspace(3)`` (LDS) operations present.
    """
    vec_widths = [int(m.group(1)) for m in _VEC_TYPE_RE.finditer(text)]
    return {
        "vector_ops": len(vec_widths),
        "max_vector_width": max(vec_widths) if vec_widths else None,
        "intrinsic_calls": len(_INTRINSIC_RE.findall(text)),
        "fast_intrinsics": len(_FAST_INTRINSIC_RE.findall(text)),
        "loads": len(re.findall(r"(?m)^\s*%\S+\s*=\s*load\b", text)) or
                 len(re.findall(r"\bload\b", text)),
        "stores": len(re.findall(r"(?m)^\s*store\b", text)) or
                  len(re.findall(r"\bstore\b", text)),
        "fdiv_count": len(re.findall(r"\bfdiv\b", text)),
        "has_loop_md": bool(re.search(r"!llvm\.loop", text)),
        "addrspace_local": bool(re.search(r"addrspace\(3\)", text)),
    }


def parse_amdgcn(text: str) -> dict:
    """AMDGPU asm / MIR. Occupancy ground truth: register allocation + spill + LDS."""
    vgpr = _first_int(
        text, r"TotalNumVgprs:\s*(\d+)", r"NumVgprs:\s*(\d+)",
        r"\.amdhsa_next_free_vgpr\s+(\d+)", r"\.vgpr_count\s+(\d+)")
    sgpr = _first_int(
        text, r"NumSgprs:\s*(\d+)", r"\.amdhsa_next_free_sgpr\s+(\d+)",
        r"\.sgpr_count\s+(\d+)")
    spill = _first_int(
        text, r"ScratchSize:\s*(\d+)", r"\.amdhsa_private_segment_fixed_size\s+(\d+)",
        r"\.scratch_size\s+(\d+)")
    lds_bytes = _first_int(
        text, r"LDSByteSize:\s*(\d+)", r"\.amdhsa_group_segment_fixed_size\s+(\d+)",
        r"group_segment_fixed_size\s*[:=]?\s*(\d+)")
    agpr = _first_int(text, r"NumAgprs:\s*(\d+)", r"\.amdhsa_next_free_agpr\s+(\d+)")
    has_mma = bool(re.search(r"v_mfma|v_wmma|v_dot", text, re.IGNORECASE))
    return {
        "vgpr": vgpr,
        "sgpr": sgpr,
        "agpr": agpr,
        "spill_bytes": spill,
        "lds_bytes": lds_bytes,
        "mma_used": True if has_mma else None,
    }


_PARSERS = {
    ("triton", "ttgir"): parse_ttgir,
    ("hip", "llvm"): parse_llvm,
    ("hip", "amdgcn"): parse_amdgcn,
    ("triton", "amdgcn"): parse_amdgcn,
}
_DEFAULT_TIER = {"triton": "ttgir", "hip": "llvm"}


def build_vector(lang: str, tier: str, metrics: dict | None, config=None,
                 ok: bool = True, notes: str = "") -> dict:
    return {
        "lang": lang or "unknown",
        "ok": bool(ok and metrics),
        "tier": tier,
        "metrics": metrics or {},
        "config": config,
        "notes": notes,
    }


def probe_text(text: str, lang: str, tier: str | None = None, config=None) -> dict:
    lang = (lang or "").lower()
    tier = (tier or _DEFAULT_TIER.get(lang) or "").lower()
    parser = _PARSERS.get((lang, tier))
    if not parser:
        return build_vector(lang, tier, None, config, ok=False,
                            notes=f"unsupported (lang={lang}, tier={tier})")
    try:
        metrics = parser(text)
    except (ValueError, re.error) as e:
        return build_vector(lang, tier, None, config, ok=False, notes=f"parse error: {e}")
    has_signal = any(v is not None and v is not False for v in metrics.values())
    return build_vector(lang, tier, metrics, config, ok=has_signal,
                        notes="" if has_signal else "no parseable IR signal")


def combine_vectors(high_text: str | None, amdgcn_text: str | None,
                    lang: str = "hip", high_tier: str | None = None,
                    config=None) -> dict:
    """Merge a high-level tier (TTGIR or LLVM) + the lowered AMDGCN into ONE vector.

    The high tier explains the lowering choices (layout/pipeline for Triton; vector
    width / intrinsics / fdiv for HIP LLVM-IR); AMDGCN proves the occupancy cost
    (vgpr/spill/lds). On overlapping keys the AMDGCN value wins when non-null (it is
    the ground truth the assembler emitted). Either side may be missing."""
    high_tier = (high_tier or _DEFAULT_TIER.get((lang or "").lower(), "")).lower()
    high_parser = {"ttgir": parse_ttgir, "llvm": parse_llvm}.get(high_tier)
    metrics: dict = {}
    tiers = []
    if high_text is not None and high_parser is not None:
        for k, v in high_parser(high_text).items():
            if v is not None:
                metrics[k] = v
        tiers.append(high_tier)
    if amdgcn_text is not None:
        for k, v in parse_amdgcn(amdgcn_text).items():
            if v is not None:
                metrics[k] = v  # AMDGCN ground truth overrides
        tiers.append("amdgcn")
    tier = "+".join(tiers) if tiers else ""
    has_signal = any(v is not None and v is not False for v in metrics.values())
    return build_vector(lang, tier, metrics, config, ok=has_signal,
                        notes="" if has_signal else "no parseable IR signal (high+amdgcn)")


def _load_config(val: str):
    if not val:
        return None
    try:
        return json.loads(val)
    except json.JSONDecodeError:
        return val


def _read_optional(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    return p.read_text(encoding="utf-8", errors="ignore") if p.exists() else None


def cmd_parse(args) -> int:
    text = _read_optional(args.ir_file)
    if text is None:
        print(json.dumps(build_vector(args.lang, args.tier or "", None, ok=False,
                                       notes=f"ir file not found: {args.ir_file}")))
        return 0
    print(json.dumps(probe_text(text, args.lang, args.tier, _load_config(args.config)),
                     indent=2, default=str))
    return 0


def cmd_combine(args) -> int:
    high = _read_optional(args.high)
    amdgcn = _read_optional(args.amdgcn)
    if high is None and amdgcn is None:
        print(json.dumps(build_vector(args.lang, "", None, _load_config(args.config),
                                       ok=False, notes="no high/amdgcn file found")))
        return 0
    print(json.dumps(combine_vectors(high, amdgcn, args.lang, args.high_tier,
                                      _load_config(args.config)), indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic ir-workflow IR probe.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("parse")
    p.add_argument("--ir-file", required=True)
    p.add_argument("--lang", required=True, choices=["triton", "hip"])
    p.add_argument("--tier", default="")
    p.add_argument("--config", default="")
    p.set_defaults(func=cmd_parse)

    c = sub.add_parser("combine")
    c.add_argument("--high", default="", help="TTGIR or LLVM-IR text file (optional)")
    c.add_argument("--amdgcn", default="", help="AMDGPU asm text file (optional)")
    c.add_argument("--lang", default="hip", choices=["triton", "hip"])
    c.add_argument("--high-tier", default="", choices=["", "ttgir", "llvm"])
    c.add_argument("--config", default="")
    c.set_defaults(func=cmd_combine)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
