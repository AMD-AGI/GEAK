# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Command line + library entry point (gfx942 / CDNA3 only).

    python -m superasm_check check <x.s|x.co> [...] [--rules hazards,constraints,waitcnt,resources]
                         [--format text|json] [--fix out.s] [--launch meta.json] [--show-info] [--arch gfx942]
    python -m superasm_check rules [--format text|md|json]      # rule table with sources
    python -m superasm_check explain <RULE-ID>
    python -m superasm_check resources <x.s|x.co>               # occupancy / pressure report
    python -m superasm_check regen-isa [--src CHECKOUT]         # (re)build the cached instruction table

Exit code of ``check``: 0 = no errors, 1 = at least one error, 2 = parse failure, unsupported target or no
instruction table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import isa_model
from . import llvm
from . import parse as P
from .rules import RULES, Finding

ALL_RULES = ("constraints", "hazards", "waitcnt", "resources")
SEV_ORDER = {"error": 0, "warn": 1, "info": 2}


def _modules():
    from . import constraints, hazards, resources, waitcnt
    return {"constraints": constraints, "hazards": hazards, "waitcnt": waitcnt, "resources": resources}


def load_meta(path: str | Path | None, s_path: str | Path | None = None) -> dict | None:
    """The build record <stem>.meta.json next to the .s / .co (or an explicit file), when one exists."""
    cand = [Path(path)] if path else []
    if s_path:
        cand.append(Path(s_path).with_suffix(".meta.json"))
    for c in cand:
        if c and c.exists():
            try:
                return json.loads(c.read_text())
            except Exception:  # noqa: BLE001
                continue
    return None


def load_launch(path: str | Path | None, s_path: str | Path | None = None) -> dict | None:
    """Launch info ("launch": {"block": [x, y, z]}) from <stem>.meta.json next to the .s, or an explicit meta.json."""
    cand = [Path(path)] if path else []
    if s_path:
        p = Path(s_path)
        cand.append(p.with_suffix(".meta.json"))
    for c in cand:
        if c and c.exists():
            try:
                m = json.loads(c.read_text())
            except Exception:  # noqa: BLE001
                continue
            return m.get("launch") or {}
    return None


def check_file(path: str | Path, rules=ALL_RULES, launch: dict | None = None, with_mc: bool = True) -> dict:
    """Run the checks; returns {"file", "dialect", "kernels": [...], "findings": [...], "counts", "seconds"}."""
    t0 = time.time()
    af = P.load(path)
    mods = _modules()
    mc = None
    if with_mc and af.dialect in ("superasm", "llvm") and "constraints" in rules:
        mc = llvm.assemble("\n".join(af.text_lines) + "\n")
        if mc.ran:
            allinsts = [i for k in af.kernels for i in k.insts]
            if len(mc.mcinsts) == len(allinsts):
                for i, nm in zip(allinsts, mc.mcinsts):
                    i.enc_name = nm
    findings: list[Finding] = []
    reports = []
    for k in af.kernels:
        if not k.insts:
            continue
        for r in rules:
            if r == "constraints":
                findings += mods[r].check(af, k, launch, mc)
            elif r == "resources":
                rep, fs = mods[r].report(k, launch)
                findings += fs
                reports.append({"kernel": k.name, **rep})
            else:
                findings += mods[r].check(af, k, launch)
    findings.sort(key=lambda f: (SEV_ORDER.get(f.severity, 9), f.line or 0))
    counts = {s: sum(1 for f in findings if f.severity == s) for s in ("error", "warn", "info")}
    return {"file": str(path), "dialect": af.dialect,
            "kernels": [{"name": k.name, "insts": len(k.insts), "blocks": len(k.blocks), "notes": k.notes}
                        for k in af.kernels],
            "findings": [f.as_dict() for f in findings], "counts": counts, "resources": reports,
            "seconds": round(time.time() - t0, 3), "_af": af, "_findings": findings}


def format_text(res: dict, show_info: bool = False, max_per_rule: int = 20) -> str:
    out = [f"== {res['file']}  [{res['dialect']}]  " + ", ".join(
        f"{k['name']}: {k['insts']} insts / {k['blocks']} blocks" for k in res["kernels"])]
    per_rule: dict[str, int] = {}
    for f in res["findings"]:
        if f["severity"] == "info" and not show_info:
            continue
        per_rule[f["rule"]] = per_rule.get(f["rule"], 0) + 1
        if per_rule[f["rule"]] > max_per_rule:
            continue
        loc = f"line {f['line']}" if f["line"] else "kernel"
        if f.get("src_loc"):
            loc += f" ({f['src_loc']})"
        out.append(f"{f['severity'].upper():5s} {f['rule']:22s} {loc}: {f['message']}")
        if f["inst"]:
            out.append(f"      | {f['inst']}")
        if f["hint"]:
            out.append(f"      hint: {f['hint']}")
    for r, n in per_rule.items():
        if n > max_per_rule:
            out.append(f"      ... {n - max_per_rule} more {r} findings (use --format json for all)")
    for rep in res.get("resources", []):
        out.append(f"      resources[{rep['kernel']}]: VGPR {rep.get('vgpr_used')} used / {rep.get('vgpr_alloc')} alloc,"
                   f" AGPR {rep.get('agpr_used')}, SGPR {rep.get('sgpr_used')}, LDS {rep.get('lds_bytes')} B, "
                   f"WG {rep.get('workgroup_size')}, occupancy {rep.get('occupancy_waves_per_simd')} waves/SIMD, "
                   f"max live VGPR {rep.get('max_live_vgpr')}")
    c = res["counts"]
    out.append(f"   {c['error']} error(s), {c['warn']} warning(s), {c['info']} info  ({res['seconds']}s)")
    return "\n".join(out)


def rules_table(fmt: str = "text") -> str:
    rows = sorted(RULES.values(), key=lambda r: (r.category, r.id))
    if fmt == "json":
        return json.dumps([r.__dict__ for r in rows], indent=1)
    if fmt == "md":
        lines = ["| Rule | Sev | What | Source | Evidence | Pitfalls |", "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| `{r.id}` | {r.severity}{'' if r.verified else ' (unverified)'} | {r.title} | {r.source} | "
                         f"{r.evidence} | {', '.join('#' + str(p) for p in r.pitfalls)} |")
        return "\n".join(lines)
    return "\n".join(f"{r.id:24s} {r.severity:5s} {r.title}\n{'':30s}source: {r.source}" for r in rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m superasm_check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("files", nargs="+")
    c.add_argument("--rules", default=",".join(ALL_RULES))
    c.add_argument("--format", choices=("text", "json"), default="text")
    c.add_argument("--fix", default=None, help="write a patched .s with the missing s_nop wait states inserted")
    c.add_argument("--launch", default=None, help="meta.json with the launch info (default: <stem>.meta.json)")
    c.add_argument("--show-info", action="store_true")
    c.add_argument("--no-mc", action="store_true", help="do not run llvm-mc")
    c.add_argument("--max-per-rule", type=int, default=20)
    c.add_argument("--arch", default="gfx942", help="target of the input (superasm .s names none); only gfx942 "
                   "(CDNA3) is supported, anything else is refused")
    r = sub.add_parser("rules")
    r.add_argument("--format", choices=("text", "md", "json"), default="text")
    e = sub.add_parser("explain")
    e.add_argument("rule")
    rs = sub.add_parser("resources")
    rs.add_argument("file")
    rs.add_argument("--launch", default=None)
    g = sub.add_parser("regen-isa", help="build the instruction table from a SuperAssembler checkout into the cache")
    g.add_argument("--src", default=None, help="SuperAssembler checkout (default: $SUPERASM_SRC or the checkout "
                   "holding an importable superasm package)")
    a = ap.parse_args(argv)

    if a.cmd == "rules":
        print(rules_table(a.format))
        return 0
    if a.cmd == "explain":
        rr = RULES.get(a.rule.upper())
        if not rr:
            print(f"unknown rule {a.rule}; see `python -m superasm_check rules`")
            return 2
        print(json.dumps(rr.__dict__, indent=1))
        return 0
    if a.cmd == "regen-isa":
        try:
            d = isa_model.regenerate(Path(a.src) if a.src else None)
        except isa_model.IsaSourceNotFound as ex:
            print(f"superasm_check: {ex}", file=sys.stderr)
            return 2
        isa_model.table.cache_clear()
        print(f"wrote {isa_model.table_path()} ({d['count']} instructions)")
        return 0
    if a.cmd == "resources":
        try:
            res = check_file(a.file, ("resources",), load_launch(a.launch, a.file), with_mc=False)
        except (P.ParseError, P.UnsupportedTarget, isa_model.IsaSourceNotFound) as ex:
            print(f"superasm_check: {ex}", file=sys.stderr)
            return 2
        print(json.dumps(res["resources"], indent=1))
        return 0
    try:
        P.check_target(a.arch, "--arch")
    except P.UnsupportedTarget as ex:
        print(f"superasm_check: {ex}", file=sys.stderr)
        return 2
    rules = tuple(x.strip() for x in a.rules.split(",") if x.strip())
    bad = [x for x in rules if x not in ALL_RULES]
    if bad:
        print(f"unknown rule group(s) {bad}; choose from {ALL_RULES}", file=sys.stderr)
        return 2
    rc = 0
    outs = []
    for f in a.files:
        try:
            meta = load_meta(a.launch, f) or {}
            P.check_target(meta.get("arch") if isinstance(meta, dict) else None, f"{f} (meta.json arch)")
            res = check_file(f, rules, load_launch(a.launch, f), with_mc=not a.no_mc)
        except (P.UnsupportedTarget, isa_model.IsaSourceNotFound) as ex:
            print(f"superasm_check: {ex}", file=sys.stderr)
            return 2
        except P.ParseError as ex:
            print(f"PARSE FAILURE {f}: {ex}", file=sys.stderr)
            return 2
        except Exception as ex:  # noqa: BLE001
            print(f"PARSE FAILURE {f}: {type(ex).__name__}: {ex}", file=sys.stderr)
            return 2
        if a.fix:
            from . import hazards
            n = hazards.write_fixed(res["_af"], res["_findings"], a.fix)
            res["fix"] = {"out": a.fix, "nops_inserted": n}
        if res["counts"]["error"]:
            rc = 1
        if a.format == "json":
            outs.append({k: v for k, v in res.items() if not k.startswith("_")})
        else:
            print(format_text(res, a.show_info, a.max_per_rule))
            if a.fix:
                print(f"   --fix: wrote {a.fix} ({res['fix']['nops_inserted']} wait state(s) inserted)")
    if a.format == "json":
        print(json.dumps(outs if len(outs) > 1 else outs[0], indent=1, default=str))
    return rc


if __name__ == "__main__":
    sys.exit(main())
