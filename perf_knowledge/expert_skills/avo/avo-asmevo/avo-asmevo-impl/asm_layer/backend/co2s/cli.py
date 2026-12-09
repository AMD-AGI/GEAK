"""Command-line interface for co2s.

Examples
--------
    # Recover a full reassemblable .s (needs llvm-objdump on PATH or /opt/rocm)
    python -m co2s recover kernel.co -o kernel.s

    # Inspect the declaration layer only (works with no toolchain)
    python -m co2s inspect kernel.co

    # Round-trip fidelity gate (needs llvm-mc)
    python -m co2s verify kernel.co kernel.s --mcpu gfx942

    # ABI-preserving hot-swap: splice optimized .text into the reference .co
    python -m co2s patch reference.co optimized.co -o patched.co
"""

from __future__ import annotations

import argparse
import sys

from . import recover as recovermod
from . import roundtrip as rtmod
from . import patch as patchmod


def _cmd_recover(args) -> int:
    res = recovermod.recover(args.co, mcpu=args.mcpu)
    if args.full and res.full_s is not None:
        text = res.full_s
    elif res.full_s is not None:
        text = res.full_s
    else:
        header = f'\t.amdgcn_target "{res.target}"\n' if res.target else ""
        text = header + res.declaration_layer

    if args.output:
        with open(args.output, "w") as f:
            f.write(text)
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)

    for w in res.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


def _cmd_inspect(args) -> int:
    res = recovermod.recover(args.co, mcpu=args.mcpu)
    print(f"target : {res.target}")
    print(f"arch   : {res.arch}")
    print(f"kernels: {', '.join(res.kernels) if res.kernels else '(none)'}")
    print("--- declaration layer (from binary) ---")
    print(res.declaration_layer)
    for w in res.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


def _cmd_patch(args) -> int:
    try:
        report = patchmod.patch_co(
            args.ref, args.new, args.output, new_is_co=not args.raw_text
        )
    except patchmod.PatchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"ref .text size : {report.ref_text_size}")
    print(f"new .text size : {report.new_text_size}")
    print(f"NOP-padded     : {report.padded_nops} word(s)")
    print(f"wrote          : {report.out_path}")
    return 0


def _cmd_verify(args) -> int:
    res = recovermod.recover(args.co, mcpu=args.mcpu)
    mcpu = args.mcpu or res.arch
    if not mcpu:
        print("error: could not determine arch; pass --mcpu", file=sys.stderr)
        return 2
    report = rtmod.verify(args.co, args.s, mcpu)
    print(f"assembled       : {report.assembled}")
    print(f"linked          : {report.linked}")
    print(f"text_match      : {report.text_match}")
    print(f"kd_match        : {report.kd_match}")
    print(f"metadata_match  : {report.metadata_match}")
    print(f"text size orig/new: {report.original_text_size}/{report.recovered_text_size}")
    for w in report.warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"ROUND-TRIP {'OK' if report.ok else 'FAILED'}")
    return 0 if report.ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="co2s", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("recover", help="recover a .s from a .co")
    pr.add_argument("co")
    pr.add_argument("-o", "--output")
    pr.add_argument("--mcpu", help="target arch, e.g. gfx942 (else inferred)")
    pr.add_argument("--full", action="store_true",
                    help="emit full reassemblable .s (requires llvm-objdump)")
    pr.set_defaults(func=_cmd_recover)

    pi = sub.add_parser("inspect", help="show decoded KD + metadata (no toolchain)")
    pi.add_argument("co")
    pi.add_argument("--mcpu")
    pi.set_defaults(func=_cmd_inspect)

    pp = sub.add_parser("patch", help="splice optimized .text into a reference .co (ABI-preserving)")
    pp.add_argument("ref", help="reference .co (KD/metadata/.args are preserved)")
    pp.add_argument("new", help="assembled .co holding the optimized .text (or raw .text with --raw-text)")
    pp.add_argument("-o", "--output", required=True, help="output patched .co")
    pp.add_argument("--raw-text", action="store_true", help="treat 'new' as a raw .text blob, not a .co")
    pp.set_defaults(func=_cmd_patch)

    pv = sub.add_parser("verify", help="round-trip a recovered .s against the .co")
    pv.add_argument("co")
    pv.add_argument("s")
    pv.add_argument("--mcpu")
    pv.set_defaults(func=_cmd_verify)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
