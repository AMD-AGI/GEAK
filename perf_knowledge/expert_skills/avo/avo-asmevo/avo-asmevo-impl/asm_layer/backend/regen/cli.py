"""regen CLI — rebuild-route declaration-layer regenerator.

    # recompute KD/metadata resource fields from the (edited) .text
    python -m regen rebuild edited.s -o rebuilt.s

    # static consistency report only (declared vs scanned-used), no rewrite
    python -m regen check edited.s
"""

from __future__ import annotations

import argparse
import re
import sys

from . import regenerate as regenmod

_DECL_VGPR = re.compile(r"\.amdhsa_next_free_vgpr\s+(\d+)")
_DECL_SGPR = re.compile(r"\.amdhsa_next_free_sgpr\s+(\d+)")
_DECL_LDS = re.compile(r"\.amdhsa_group_segment_fixed_size\s+(\d+)")
_DECL_ACC = re.compile(r"\.amdhsa_accum_offset\s+(\d+)")
_DECL_PRIV = re.compile(r"\.amdhsa_private_segment_fixed_size\s+(\d+)")
_USE_DS = re.compile(r"(?<![\w.])ds_\w+")
_USE_SCRATCH = re.compile(r"(?<![\w.])(?:scratch_\w+|buffer_\w*scratch\w*)")
_AMDHSA_KERNEL = regenmod._AMDHSA_KERNEL


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _declared(s_text: str) -> dict:
    """kernel -> {v,s,lds,acc,priv} declared resource fields (None if absent)."""
    out: dict = {}
    cur = None
    for ln in s_text.split("\n"):
        m = _AMDHSA_KERNEL.match(ln)
        if m:
            cur = m.group(1)
            out[cur] = {"v": None, "s": None, "lds": None, "acc": None, "priv": None}
        elif cur:
            for rx, key in ((_DECL_VGPR, "v"), (_DECL_SGPR, "s"),
                            (_DECL_LDS, "lds"), (_DECL_ACC, "acc"), (_DECL_PRIV, "priv")):
                mm = rx.search(ln)
                if mm:
                    out[cur][key] = int(mm.group(1))
    return out


def _bodies(s_text: str, names) -> dict:
    """kernel -> its .text body instruction lines (for LDS/scratch usage scan)."""
    nameset = set(names)
    bodies = {n: [] for n in names}
    cur = None
    for ln in s_text.split("\n"):
        st = ln.strip()
        if st.endswith(":") and st[:-1] in nameset:
            cur = st[:-1]; continue
        if st.startswith(".section"):
            cur = None; continue
        if cur and st and not st.startswith((";", "//", ".")):
            bodies[cur].append(ln)
    return bodies


def _cmd_rebuild(args) -> int:
    res = regenmod.regenerate(_read(args.s))
    for k in res.kernels:
        print(f"[{k.name}] vgpr->{k.next_free_vgpr} sgpr->{k.next_free_sgpr} "
              f"accum_offset->{k.accum_offset} agpr->{k.agpr_count} "
              f"(metadata vgpr/sgpr/agpr = {k.vgpr_count}/{k.sgpr_count}/{k.agpr_count})",
              file=sys.stderr)
    for w in res.warnings:
        print(f"warning: {w}", file=sys.stderr)
    out = args.output or args.s
    with open(out, "w") as f:
        f.write(res.text)
    print(f"wrote {out}", file=sys.stderr)
    return 0


def _cmd_check(args) -> int:
    s = _read(args.s)
    res = regenmod.regenerate(s)
    decl = _declared(s)
    bodies = _bodies(s, [k.name for k in res.kernels])
    rc = 0
    for k in res.kernels:
        d = decl.get(k.name, {})
        dv, ds = d.get("v"), d.get("s")
        dlds, dacc, dpriv = d.get("lds"), d.get("acc"), d.get("priv")
        used_v, used_s = k.next_free_vgpr, k.next_free_sgpr
        body = "\n".join(bodies.get(k.name, []))
        uses_lds = bool(_USE_DS.search(body))
        uses_scr = bool(_USE_SCRATCH.search(body))
        flags = []
        # --- registers (VGPR/SGPR) ---
        if dv is not None and dv < used_v:
            flags.append(f"VGPR UNDER-DECLARED (decl {dv} < used {used_v}) -> silent bug"); rc = 1
        elif dv is not None and dv > used_v:
            flags.append(f"VGPR over-declared (decl {dv} > used {used_v}) -> occupancy left on table")
        if ds is not None and ds < used_s:
            flags.append(f"SGPR UNDER-DECLARED (decl {ds} < used {used_s}) -> silent bug"); rc = 1
        # --- AGPR: declared capacity = next_free_vgpr - accum_offset ---
        if k.agpr_count > 0 and dv is not None and dacc is not None and (dv - dacc) < k.agpr_count:
            flags.append(f"AGPR UNDER-DECLARED (capacity {dv - dacc} < used {k.agpr_count}, "
                         f"accum_offset={dacc}) -> MFMA output vanishes"); rc = 1
        # --- LDS (conservative: any ds_* requires nonzero group_segment_fixed_size) ---
        if uses_lds and not dlds:
            flags.append("LDS UNDER-DECLARED (ds_* used but group_segment_fixed_size=0) -> silent OOB"); rc = 1
        elif (not uses_lds) and dlds:
            flags.append(f"LDS over-declared (group_segment_fixed_size={dlds} but no ds_* used)")
        # --- scratch ---
        if uses_scr and not dpriv:
            flags.append("SCRATCH UNDER-DECLARED (scratch used but private_segment_fixed_size=0) -> fault"); rc = 1
        status = "; ".join(flags) if flags else "consistent"
        print(f"[{k.name}] v/s={dv}/{ds} used={used_v}/{used_s} agpr={k.agpr_count} "
              f"lds={dlds}(used={uses_lds}) scratch_decl={dpriv}(used={uses_scr})  {status}")
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="regen", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("rebuild", help="recompute resource fields from .text")
    pr.add_argument("s")
    pr.add_argument("-o", "--output")
    pr.set_defaults(func=_cmd_rebuild)

    pc = sub.add_parser("check", help="static consistency: declared vs used (G2)")
    pc.add_argument("s")
    pc.set_defaults(func=_cmd_check)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
