#!/usr/bin/env python3
"""Static (no GPU, no profiler) bottleneck profile of an AMDGCN ``kernel.s``.

Usage: python3 asm_static_profile.py <kernel.s | work_dir> [--meta meta.json] [-o out.json]

Reports instruction-class counts for the kernel body, loops found from backward
branches to symbolic labels, the composition of the innermost hot loop (waitcnt
density, MFMA spacing), the gfx942 resource/occupancy model, a coarse bottleneck
family and hot-window anchors usable as ``hotwindow.extract(begin=..., end=...)``.

Writes the JSON report (default ``<dir of kernel.s>/asm_static_profile.json``) and
prints ``GEAK_*=`` lines on stdout. Exit 0 on success, 1 when the kernel is missing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import hotwindow

CLASSES = ("vmem", "smem", "lds", "mfma", "valu", "salu", "waitcnt", "nop", "branch", "barrier")
_LABEL = re.compile(r"^([.A-Za-z_$][\w.$]*):")
_BRANCH = re.compile(r"^(s_branch|s_cbranch_\w+)\s+([.A-Za-z_$][\w.$]*)")


def classify(mnemonic: str) -> str:
    m = mnemonic
    if m.startswith("s_waitcnt"):
        return "waitcnt"
    if m == "s_nop":
        return "nop"
    if m in ("s_branch", "s_setpc_b64", "s_swappc_b64") or m.startswith("s_cbranch"):
        return "branch"
    if m == "s_barrier":
        return "barrier"
    if m.startswith(("buffer_", "global_", "flat_", "scratch_", "tbuffer_")):
        return "vmem"
    if m.startswith(("s_load", "s_buffer_load", "s_store", "s_buffer_store", "s_dcache", "s_scratch")):
        return "smem"
    if m.startswith("ds_"):
        return "lds"
    if m.startswith(("v_mfma", "v_smfmac")):
        return "mfma"
    if m.startswith("v_"):
        return "valu"
    return "salu"


def parse_body(lines: list[str], lo: int, hi: int):
    """Instructions [(line_no, text, mnemonic, class)] and labels {name: insn_index}."""
    insns, labels = [], {}
    for n in range(lo, hi):
        text = lines[n].split("//")[0].split(";")[0].strip()
        if not text:
            continue
        lab = _LABEL.match(text)
        if lab:
            labels[lab.group(1)] = len(insns)
            continue
        if text.startswith("."):
            continue
        mnem = text.split()[0]
        insns.append((n, text, mnem, classify(mnem)))
    return insns, labels


def count(insns) -> dict:
    c = {k: 0 for k in CLASSES}
    for _n, _t, _m, k in insns:
        c[k] += 1
    return c


def find_loops(insns, labels) -> list[dict]:
    loops = []
    for i, (_n, text, _m, _k) in enumerate(insns):
        br = _BRANCH.match(text)
        if not br or br.group(2) not in labels:
            continue
        head = labels[br.group(2)]
        if head <= i:
            loops.append({"label": br.group(2), "begin": head, "end": i})
    for lp in loops:
        lp["innermost"] = not any(o is not lp and lp["begin"] <= o["begin"] and o["end"] <= lp["end"]
                                  and (o["begin"], o["end"]) != (lp["begin"], lp["end"]) for o in loops)
        lp["depth"] = sum(1 for o in loops if o["begin"] <= lp["begin"] and lp["end"] <= o["end"])
    return loops


def loop_stats(insns, lp) -> dict:
    body = insns[lp["begin"]:lp["end"] + 1]
    c = count(body)
    n = len(body)
    mfma_idx = [i for i, x in enumerate(body) if x[3] == "mfma"]
    gaps = [b - a - 1 for a, b in zip(mfma_idx, mfma_idx[1:])]
    vm_waits = sum(1 for x in body if x[3] == "waitcnt" and "vmcnt(0)" in x[1])
    return {
        "label": lp["label"], "depth": lp["depth"], "innermost": lp["innermost"],
        "begin_line": body[0][0] + 1, "end_line": body[-1][0] + 1,
        "instructions": n, "counts": c,
        "share": {k: round(v / n, 4) if n else 0.0 for k, v in c.items()},
        "waitcnt_density": round(c["waitcnt"] / n, 4) if n else 0.0,
        "vmcnt0_waits": vm_waits,
        "mfma_gap_mean": round(sum(gaps) / len(gaps), 2) if gaps else None,
        "mfma_gap_min": min(gaps) if gaps else None,
        "anchor_begin": f"{lp['label']}:",
        "anchor_end": body[-1][1],
    }


def bottleneck(hot: dict | None, total: dict, res: dict) -> tuple[str, list[str]]:
    """Coarse family; first matching rule wins, reasons list every rule that fired."""
    reasons = []
    share = hot["share"] if hot else {k: v / max(1, sum(total.values())) for k, v in total.items()}
    wd = hot["waitcnt_density"] if hot else share.get("waitcnt", 0.0)
    waves = min(res.get("waves_per_simd_vgpr") or 8, res.get("waves_per_simd_sgpr") or 8)
    fam = None
    if res.get("has_scratch_spill") or waves <= 2:
        reasons.append(f"occupancy: waves/SIMD={waves}, scratch={res.get('scratch_bytes_per_workitem', 0)}")
        fam = fam or "occupancy"
    if share.get("mfma", 0) >= 0.20 and wd < 0.06:
        reasons.append(f"compute: MFMA share {share['mfma']:.2f}, waitcnt density {wd:.3f}")
        fam = fam or "compute"
    if share.get("lds", 0) >= 0.15 and share.get("lds", 0) > share.get("vmem", 0):
        reasons.append(f"lds: LDS share {share['lds']:.2f} > VMEM share {share.get('vmem', 0):.2f}")
        fam = fam or "lds"
    if share.get("vmem", 0) >= 0.10 or (hot and hot["vmcnt0_waits"] >= 2):
        reasons.append(f"memory: VMEM share {share.get('vmem', 0):.2f}, vmcnt(0) waits "
                       f"{hot['vmcnt0_waits'] if hot else '-'}")
        fam = fam or "memory"
    if wd >= 0.06:
        reasons.append(f"latency: waitcnt density {wd:.3f}")
        fam = fam or "latency"
    return fam or "latency", reasons or ["no rule fired; default latency"]


def profile(kernel_s: str, meta: dict) -> dict:
    src = open(kernel_s, encoding="utf-8", errors="ignore").read()
    lines = src.split("\n")
    kernel = meta.get("kernel")
    if not kernel:
        m = re.search(r"^\s*\.globl\s+(\S+)", src, re.M)
        kernel = m.group(1) if m else None
    if not kernel:
        raise ValueError("cannot determine kernel symbol")
    lo, hi = hotwindow._kernel_span(lines, kernel)
    insns, labels = parse_body(lines, lo, hi)
    total = count(insns)
    loops = [loop_stats(insns, lp) for lp in find_loops(insns, labels)]
    inner = [lp for lp in loops if lp["innermost"]]
    # Hottest = deepest innermost loop, then most MFMA+memory work, then longest.
    hot = max(inner, key=lambda s: (s["depth"], s["counts"]["mfma"] + s["counts"]["vmem"]
                                    + s["counts"]["lds"], s["instructions"])) if inner else None
    try:
        from resource_model import analyze_resources
        res = analyze_resources(src, {**meta, "kernel": kernel})
    except Exception as exc:  # noqa: BLE001 — resource model is best-effort here
        res = {"model_status": "error", "error": f"{type(exc).__name__}: {exc}"}
    fam, reasons = bottleneck(hot, total, res)
    return {
        "kernel": kernel, "source": os.path.abspath(kernel_s),
        "instructions": len(insns), "counts": total, "loops": loops, "hot_loop": hot,
        "resources": res, "bottleneck_family": fam, "bottleneck_reasons": reasons,
        "window": ({"begin": hot["anchor_begin"], "end": hot["anchor_end"],
                    "begin_line": hot["begin_line"], "end_line": hot["end_line"]} if hot else None),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="asm_static_profile")
    p.add_argument("path", help="kernel.s or an asm work dir containing kernel.s")
    p.add_argument("--meta", default=None, help="meta.json (default: next to kernel.s)")
    p.add_argument("-o", "--output", default=None)
    a = p.parse_args(argv)
    kernel_s = os.path.join(a.path, "kernel.s") if os.path.isdir(a.path) else a.path
    if not os.path.isfile(kernel_s):
        print(f"asm_static_profile: no kernel.s at {kernel_s}", file=sys.stderr)
        return 1
    meta_path = a.meta or os.path.join(os.path.dirname(os.path.abspath(kernel_s)), "meta.json")
    meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else {}
    try:
        rep = profile(kernel_s, meta)
    except (OSError, ValueError) as exc:
        print(f"asm_static_profile: {exc}", file=sys.stderr)
        return 1
    out = a.output or os.path.join(os.path.dirname(os.path.abspath(kernel_s)), "asm_static_profile.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    res, hot = rep["resources"], rep["hot_loop"]
    print(f"GEAK_PROFILE_JSON={out}")
    print(f"GEAK_BOTTLENECK_FAMILY={rep['bottleneck_family']}")
    print("GEAK_INSN_COUNTS=" + json.dumps(rep["counts"], separators=(",", ":")))
    print(f"GEAK_LOOPS={len(rep['loops'])}")
    if hot:
        print(f"GEAK_HOT_LOOP={hot['label']} lines {hot['begin_line']}-{hot['end_line']} "
              f"insns={hot['instructions']} waitcnt_density={hot['waitcnt_density']} "
              f"mfma_gap_mean={hot['mfma_gap_mean']}")
        print(f"GEAK_PROFILE_WINDOW_BEGIN={rep['window']['begin']}")
        print(f"GEAK_PROFILE_WINDOW_END={rep['window']['end']}")
    waves = min(res.get("waves_per_simd_vgpr") or 0, res.get("waves_per_simd_sgpr") or 0)
    for key, value in (("VGPR", res.get("declared_vgpr")), ("SGPR", res.get("declared_sgpr")),
                       ("AGPR", res.get("agpr")), ("LDS_BYTES", res.get("lds_bytes")),
                       ("WAVES_PER_SIMD", waves),
                       ("RESIDENT_WG_PER_CU", res.get("resident_workgroups_per_cu"))):
        print(f"GEAK_{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
