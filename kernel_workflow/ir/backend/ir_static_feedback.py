#!/usr/bin/env python3
"""Static feedback for AVO-IR candidates.

This module is intentionally IR-workflow local. It compares the edited
``kernel.ir`` and the lowered ``candidate.s`` against their reference snapshots and
emits a compact JSON record that explains whether an IR edit actually changed the
machine-level program.

The first hard gate is deliberately conservative: reject only when the IR changed
but the lowered AMDGCN did not. Resource regressions and known-risk patterns are
reported as evidence, not rejected here.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


def _read(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8", errors="ignore")


def _sha(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _diff_stats(before: str | None, after: str | None) -> dict[str, Any]:
    if before is None or after is None:
        return {
            "available": False,
            "changed": None,
            "added": 0,
            "removed": 0,
            "diff_lines": 0,
        }
    if before == after:
        return {
            "available": True,
            "changed": False,
            "added": 0,
            "removed": 0,
            "diff_lines": 0,
        }
    diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm=""))
    added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    return {
        "available": True,
        "changed": True,
        "added": added,
        "removed": removed,
        "diff_lines": added + removed,
    }


def _count(pattern: str, text: str | None) -> int | None:
    if text is None:
        return None
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def _first_int(text: str | None, *patterns: str) -> int | None:
    if text is None:
        return None
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _op_counts(text: str | None, patterns: dict[str, str]) -> dict[str, int | None]:
    return {name: _count(pattern, text) for name, pattern in patterns.items()}


TTGIR_PATTERNS = {
    "tt_dot": r"\btt\.dot\b",
    "convert_layout": r"\bconvert_layout\b",
    "local_load": r"\bttg\.local_load\b",
    "local_store": r"\bttg\.local_store\b",
    "local_alloc": r"\bttg\.local_alloc\b",
    "amdg_buffer_load": r"\bamdg\.buffer_load\b",
    "amdg_buffer_store": r"\bamdg\.buffer_store\b",
    "gpu_barrier": r"\bgpu\.barrier\b",
    "amdg_cond_barrier": r"\bamdg\.cond_barrier\b",
    "sched_barrier": r"\brocdl\.sched\.barrier\b",
    "setprio": r"\brocdl\.s\.setprio\b",
    "scf_for": r"\bscf\.for\b",
    "scf_if": r"\bscf\.if\b",
    "arith_remsi": r"\barith\.remsi\b",
    "arith_divsi": r"\barith\.divsi\b",
}


ASM_PATTERNS = {
    "v_mfma": r"\bv_mfma",
    "buffer_load": r"\bbuffer_load",
    "buffer_store": r"\bbuffer_store",
    "global_load": r"\bglobal_load",
    "global_store": r"\bglobal_store",
    "ds_read": r"\bds_read",
    "ds_write": r"\bds_write",
    "s_barrier": r"\bs_barrier\b",
    "s_waitcnt": r"\bs_waitcnt\b",
    "s_nop": r"\bs_nop\b",
    "s_setprio": r"\bs_setprio\b",
    "s_cbranch": r"\bs_cbranch",
    "v_fma": r"\bv_fma",
    "v_pk": r"\bv_pk_",
}


def _delta(before: dict[str, int | None], after: dict[str, int | None]) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for key in sorted(set(before) | set(after)):
        b = before.get(key)
        a = after.get(key)
        out[key] = None if b is None or a is None else a - b
    return out


def _resources(asm: str | None) -> dict[str, int | None]:
    return {
        "vgpr": _first_int(
            asm,
            r"TotalNumVgprs:\s*(\d+)",
            r"NumVgprs:\s*(\d+)",
            r"\.amdhsa_next_free_vgpr\s+(\d+)",
            r"\.vgpr_count\s+(\d+)",
        ),
        "sgpr": _first_int(
            asm,
            r"NumSgprs:\s*(\d+)",
            r"\.amdhsa_next_free_sgpr\s+(\d+)",
            r"\.sgpr_count\s+(\d+)",
        ),
        "agpr": _first_int(asm, r"NumAgprs:\s*(\d+)", r"\.amdhsa_next_free_agpr\s+(\d+)"),
        "spill_bytes": _first_int(
            asm,
            r"ScratchSize:\s*(\d+)",
            r"\.amdhsa_private_segment_fixed_size\s+(\d+)",
            r"\.scratch_size\s+(\d+)",
        ),
        "lds_bytes": _first_int(
            asm,
            r"LDSByteSize:\s*(\d+)",
            r"\.amdhsa_group_segment_fixed_size\s+(\d+)",
            r"group_segment_fixed_size\s*[:=]?\s*(\d+)",
        ),
    }


def _resource_delta(before: dict[str, int | None], after: dict[str, int | None]) -> dict[str, int | None]:
    return _delta(before, after)


def _risk_flags(resources: dict[str, int | None], resource_delta: dict[str, int | None]) -> list[str]:
    flags: list[str] = []
    vgpr = resources.get("vgpr")
    spill = resources.get("spill_bytes")
    if vgpr is not None and vgpr >= 256:
        flags.append("vgpr_at_or_above_256")
    if spill is not None and spill > 0:
        flags.append("spill_present")
    if (resource_delta.get("vgpr") or 0) > 0:
        flags.append("vgpr_increased")
    if (resource_delta.get("spill_bytes") or 0) > 0:
        flags.append("spill_increased")
    if (resource_delta.get("lds_bytes") or 0) > 0:
        flags.append("lds_increased")
    return flags


def _known_pattern_flags(ir_before: str | None, ir_after: str | None, asm_delta: dict[str, int | None]) -> list[str]:
    if ir_before is None or ir_after is None:
        return []
    flags: list[str] = []
    diff = "\n".join(difflib.unified_diff(ir_before.splitlines(), ir_after.splitlines(), lineterm=""))
    if "kWidth = 16" in diff and not any((asm_delta.get(k) or 0) for k in ("ds_read", "v_mfma")):
        flags.append("kwidth_change_without_isa_delta")
    if re.search(r"^-.*\bgpu\.barrier\b", diff, flags=re.MULTILINE):
        flags.append("gpu_barrier_removed_risky")
    if re.search(r"^-.*\brocdl\.s\.barrier\b", diff, flags=re.MULTILINE):
        flags.append("s_barrier_removed_risky")
    if "contiguity" in diff and not any((asm_delta.get(k) or 0) for k in ("buffer_load", "buffer_store")):
        flags.append("contiguity_hint_without_memory_isa_delta")
    return flags


def _llvm_function(text: str | None, symbol: str) -> str | None:
    """``define ... @symbol(`` .. closing ``}`` of one function in textual LLVM IR."""
    if text is None:
        return None
    lines = text.splitlines()
    needle = f"@{symbol}("
    for index, line in enumerate(lines):
        if line.startswith("define ") and needle in line:
            for end in range(index + 1, len(lines)):
                if lines[end] == "}":
                    return "\n".join(lines[index:end + 1]) + "\n"
            return None
    return None


_NEXT_FUNCTION = re.compile(r"^\s*(\.globl\s|\.type\s+\S+\s*,\s*@function|\.amdgpu_metadata\b)")


def _asm_kernel(text: str | None, symbol: str) -> str | None:
    """One kernel of a multi-kernel compiler ``.s``: from its label through its
    body, ``; Kernel info`` comments and ``.amdhsa_kernel`` block, up to the next
    function (or the code-object metadata)."""
    if text is None:
        return None
    lines = text.splitlines()
    label = symbol + ":"
    start = next((i for i, line in enumerate(lines)
                  if line.split(";", 1)[0].split("//", 1)[0].strip() == label), None)
    if start is None:
        return None
    end = next((j for j in range(start + 1, len(lines)) if _NEXT_FUNCTION.match(lines[j])),
               len(lines))
    return "\n".join(lines[start:end]) + "\n"


def _hip_kernel_scope(work_path: Path, ir_before, ir_after, asm_before, asm_after):
    """GEAK (design §3.1): a HIP ``kernel.ir`` is a whole TU; only ``meta.kernel``
    is replayed and timed. Scope IR counts/diff to that function and ISA
    counts/diff/resources to its symbol, so other kernels cannot pollute the
    "IR changed but ASM did not" decision. Returns None when not applicable."""
    try:
        meta = json.loads((work_path / "meta.json").read_text())
    except (OSError, ValueError):
        return None
    symbol = str(meta.get("kernel") or "")
    if str(meta.get("lang") or "").lower() != "hip" or not symbol:
        return None
    scoped = (_llvm_function(ir_before, symbol), _llvm_function(ir_after, symbol),
              _asm_kernel(asm_before, symbol), _asm_kernel(asm_after, symbol))
    if scoped[0] is None or scoped[2] is None or scoped[3] is None:
        return None
    return symbol, scoped


def analyze(work: str | os.PathLike[str]) -> dict[str, Any]:
    work_path = Path(work)
    ir_before = _read(work_path / "ref.ir") or _read(work_path / "ref.ttgir")
    ir_after = _read(work_path / "kernel.ir")
    asm_before = _read(work_path / "ref.s")
    asm_after = _read(work_path / "candidate.s")
    whole_ir_changed = _sha(ir_before) != _sha(ir_after)
    scope = _hip_kernel_scope(work_path, ir_before, ir_after, asm_before, asm_after)
    scope_info = {"kind": "whole_file"}
    if scope is not None:
        symbol, (ir_before, ir_after, asm_before, asm_after) = scope
        scope_info = {"kind": "kernel", "kernel": symbol,
                      "whole_ir_changed": whole_ir_changed,
                      "kernel_ir_found_after_edit": ir_after is not None}

    ir_counts_before = _op_counts(ir_before, TTGIR_PATTERNS)
    ir_counts_after = _op_counts(ir_after, TTGIR_PATTERNS)
    asm_counts_before = _op_counts(asm_before, ASM_PATTERNS)
    asm_counts_after = _op_counts(asm_after, ASM_PATTERNS)
    resources_before = _resources(asm_before)
    resources_after = _resources(asm_after)
    resource_delta = _resource_delta(resources_before, resources_after)
    asm_delta = _delta(asm_counts_before, asm_counts_after)

    feedback = {
        "ok": True,
        "work_dir": str(work_path),
        "ir": {
            "before_sha256": _sha(ir_before),
            "after_sha256": _sha(ir_after),
            **_diff_stats(ir_before, ir_after),
            "counts_before": ir_counts_before,
            "counts_after": ir_counts_after,
            "counts_delta": _delta(ir_counts_before, ir_counts_after),
        },
        "isa": {
            "before_sha256": _sha(asm_before),
            "after_sha256": _sha(asm_after),
            **_diff_stats(asm_before, asm_after),
            "counts_before": asm_counts_before,
            "counts_after": asm_counts_after,
            "counts_delta": asm_delta,
        },
        "resources": {
            "before": resources_before,
            "after": resources_after,
            "delta": resource_delta,
        },
        "risk_flags": _risk_flags(resources_after, resource_delta),
        "known_pattern_flags": _known_pattern_flags(ir_before, ir_after, asm_delta),
        "scope": scope_info,
        "gate": {
            "decision": "allow",
            "reason": "",
        },
    }

    ir_changed = feedback["ir"]["changed"] is True
    if scope is not None:
        # Any edit of the TU counts as an IR change (an edit of another kernel or
        # of a helper is still an edit); only the captured kernel's ISA counts.
        ir_changed = whole_ir_changed
    isa_changed = feedback["isa"]["changed"] is True
    if ir_changed and not isa_changed:
        feedback["gate"] = {
            "decision": "reject",
            "reason": "lowering_noop: kernel.ir changed but candidate.s did not change",
        }
    return feedback


def should_reject(feedback: dict[str, Any], mode: str | None = None) -> str | None:
    """Return a rejection reason for the configured static gate mode.

    Modes:
      - off / disabled: never reject.
      - observe: never reject, emit evidence only.
      - reject-noop (default): reject only IR edits that lower to identical ASM.
    """
    mode = (mode or os.environ.get("GEAK_IR_STATIC_GATE") or "reject-noop").lower()
    if mode in {"0", "off", "false", "disabled", "observe"}:
        return None
    gate = feedback.get("gate") or {}
    if mode in {"reject-noop", "strict"} and gate.get("decision") == "reject":
        return str(gate.get("reason") or "ir_static_gate_reject")
    return None


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("work")
    parser.add_argument("--gate", default=None)
    args = parser.parse_args()
    feedback = analyze(args.work)
    print(json.dumps(feedback, indent=2, sort_keys=True))
    reason = should_reject(feedback, args.gate)
    return 1 if reason else 0


if __name__ == "__main__":
    raise SystemExit(main())
