#!/usr/bin/env python3
"""GEAK asm preprocess: turn a ``.co`` into a ready-to-optimize GEAK work dir.

Given the original ``.co`` (the differential oracle), materialize ``$GEAK_WORK_DIR``:

  ref.co      copy of the original .co (frozen ABI; never edited)
  kernel.s    recovered assembly (full base)
  window.s    (windowed mode) the hot slice the agent edits -- for LARGE kernels,
              so the model's input/output stays O(window) not O(kernel)
  meta.json   {kernel, pack, arch, shapes, seeds, iters, cos, window?}
  harness.py  rendered from kernel_languages/asm/harness.j2 (thin shim), with the
              asm backend path (GEAK_ASM_SRC) and work dir (GEAK_WORK_DIR) BAKED in
              so ``python harness.py --correctness`` is self-contained from any cwd.

Whole-file mode (default): the agent edits kernel.s.
Windowed mode (--window-begin/--window-end or --window-kernel): the agent edits
window.s; the harness splices it back into kernel.s before assembly.

Both ``arch`` and ``pack`` are AUTO-INFERRED so the agent/user never has to pass them:
  arch -- from the .co e_flags / ``amdhsa.target`` (or a .s ``.amdgcn_target``).
  pack -- the float4-style packing is not in the .co metadata, but it survives in the
          mangled symbol (``HIP_vector_type<T,N>``) and/or DWARF (KernelDB); we infer
          the max N. ``--arch``/``--pack`` remain as explicit overrides.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys

import co2s.elf as elfmod
import co2s.branch_policy as branchpol
import co2s.metadata as metamod
import co2s.recover as recover
import co2s.roundtrip as roundtrip
import co2s.toolchain as tcmod
import hotwindow

# gfx900 / gfx90a / gfx942 / gfx1100 / gfx1201 ...
_ARCH_RE = re.compile(r"gfx[0-9]+[a-z0-9]*")


def infer_arch(co_path: str) -> str | None:
    """Infer the target arch (e.g. ``gfx942``) WITHOUT the user specifying it.

    For a ``.co``/``.hsaco`` the arch is authoritative in the ELF: the e_flags MACH
    byte (preferred) or the ``amdhsa.target`` triple in the metadata note. For a ``.s``
    input we read the ``.amdgcn_target "...--gfxNNN"`` directive. Returns None only if
    nothing is decodable (caller falls back to gfx942)."""
    ext = os.path.splitext(str(co_path))[1].lower()
    if ext == ".s":
        try:
            with open(str(co_path), encoding="utf-8", errors="ignore") as source:
                head = source.read(16384)
        except OSError:
            return None
        for line in head.splitlines():
            if ".amdgcn_target" in line:
                m = _ARCH_RE.search(line)
                if m:
                    return m.group(0)
        m = _ARCH_RE.search(head)
        return m.group(0) if m else None
    try:
        with open(str(co_path), "rb") as f:
            elf = elfmod.parse(f.read())
    except (OSError, ValueError):
        return None
    a = tcmod.gfx_from_eflags(elf.e_flags)
    if a:
        return a
    meta = metamod.find_metadata(elf)
    triple = metamod.target_triple(meta) if meta else None
    if triple:
        m = _ARCH_RE.search(triple)
        if m:
            return m.group(0)
    return None


# The recovered ``.amdgpu_metadata ... .end_amdgpu_metadata`` block (one per file).
_METADATA_BLOCK_RE = re.compile(
    r"\t\.amdgpu_metadata\b.*?\t\.end_amdgpu_metadata[^\n]*\n?", re.S)


def _strip_metadata_block(full_s: str, unrep: list[str]) -> str:
    """Remove the ``.amdgpu_metadata`` block from a recovered ``.s`` so it assembles.

    Used for the patch route when a kernarg name is a YAML bool/null token (``N`` ...)
    that llvm-mc's metadata reader rejects even quoted. The block is replaced with a
    note; ``.text`` + the KD remain, which is all the ABI-preserving patch route needs
    (ref.co keeps the authoritative msgpack metadata)."""
    note = (
        "\t// .amdgpu_metadata omitted: kernarg name(s) %r are YAML bool/null tokens\n"
        "\t// that llvm-mc cannot reassemble from text (even quoted). The frozen ref.co\n"
        "\t// keeps the authoritative metadata; this work dir uses the ABI-preserving\n"
        "\t// patch route (.text-only), so editing kernel.s is still safe.\n" % (unrep,)
    )
    new, n = _METADATA_BLOCK_RE.subn(note, full_s)
    return new if n else full_s


def _kernel_names(co_path: str) -> list[str]:
    with open(co_path, "rb") as f:
        elf = elfmod.parse(f.read())
    meta = metamod.find_metadata(elf)
    names = [k.get(".name") for k in metamod.kernels(meta or {})] if meta else []
    names = [n for n in names if n]
    if not names:
        raise ValueError(f"{co_path}: no kernels in AMDGPU metadata")
    return names


def _first_kernel(co_path: str) -> str:
    return _kernel_names(co_path)[0]


def _resolve_kernel(co_path: str, kernel: str | None) -> str:
    """The code-object kernel named (exactly or by unique substring) by ``kernel``."""
    names = _kernel_names(co_path)
    if not kernel:
        return names[0]
    if kernel in names:
        return kernel
    matches = [name for name in names if kernel in name]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"{co_path}: kernel {kernel!r} matches {len(matches)} of the code "
        f"object's kernels {names}")


# Itanium-mangled HIP_vector_type<T, N>, e.g. ``15HIP_vector_typeIfLj4EE``
# (``I`` <elem-type-char> ``Lj`` <N> ``E`` ``E``). N is the pack count (float4 -> 4).
_VEC_RE = re.compile(r"HIP_vector_typeI[a-z]Lj(\d+)E")


def infer_pack_from_symbol(symbol: str | None) -> int:
    """Infer the buffer pack multiplier from a (mangled) kernel symbol.

    The .co metadata records pointer args as bare 8-byte pointers and cannot say
    whether they address ``float`` (pack 1) or ``float4`` (pack 4) -- that type
    info only survives in the mangled symbol. We scan for ``HIP_vector_type<T,N>``
    and take the MAX N across args (conservative: over-sizing a scalar buffer wastes
    memory but never reads out of bounds, whereas under-sizing a vector buffer does).
    Returns 1 when no vector type is present (pure scalar buffers)."""
    counts = [int(n) for n in _VEC_RE.findall(symbol or "")]
    return max(counts) if counts else 1


def _harness_template() -> str:
    env = os.environ.get("GEAK_ASM_BUNDLE")
    geak = os.environ.get("GEAK_SRC")
    cands = []
    if env:
        cands.append(os.path.join(env, "harness.j2"))
    if geak:
        cands.append(os.path.join(geak, "minisweagent", "kernel_languages", "asm", "harness.j2"))
    for c in cands:
        if c and os.path.exists(c):
            return open(c).read()
    return ("#!/usr/bin/env python3\n"
            "import os, sys\n"
            "sys.path.insert(0, os.environ.get('GEAK_ASM_SRC', "
            "os.path.dirname(os.path.abspath(__file__))))\n"
            "from geak_asm_harness import main\n"
            "# flags: --correctness --benchmark --full-benchmark --profile\n"
            "# markers: GEAK_RESULT_LATENCY_MS GEAK_RESULT_SPEEDUP\n"
            "raise SystemExit(main())\n")


def _write_harness(work: str) -> None:
    """Write harness.py with the asm backend path + work dir baked in, so the
    rendered harness is self-contained (no env needed at run time)."""
    src_dir = os.path.dirname(os.path.abspath(__file__))
    hdr = ("import os as _os\n"
           "_os.environ.setdefault('GEAK_ASM_SRC', " + repr(src_dir) + ")\n"
           "_os.environ.setdefault('GEAK_WORK_DIR', " + repr(os.path.abspath(work)) + ")\n")
    with open(os.path.join(work, "harness.py"), "w") as f:
        f.write(hdr + _harness_template())


def prepare(co_path: str, work: str, *, kernel: str | None = None, arch: str | None = None,
            pack: int | None = None, shapes=None, seeds=None, iters: int = 100, cos: float = 0.9999,
            window_kernel: str | None = None, window_begin: str | None = None,
            window_end: str | None = None, branch_policy: str = "auto",
            fallback_policy: str = "byte_stable",
            require_baseline_roundtrip: bool = True,
            require_cfg_validation: bool = True) -> dict:
    os.makedirs(work, exist_ok=True)
    branch_policy = str(branch_policy).lower().replace("-", "_")
    fallback_policy = str(fallback_policy).lower().replace("-", "_")
    if branch_policy not in {"auto", "symbolic", "byte_stable"}:
        raise ValueError(f"unsupported branch_policy={branch_policy!r}")
    if fallback_policy not in {"byte_stable", "error"}:
        raise ValueError(f"unsupported fallback_policy={fallback_policy!r}")
    if arch is None:
        # Auto-infer from the input (e_flags / amdhsa.target / .amdgcn_target); the
        # agent never has to pass ASM_ARCH. gfx942 is only the last-resort fallback.
        arch = infer_arch(co_path) or "gfx942"
    ref = os.path.join(work, "ref.co")
    ext = os.path.splitext(str(co_path))[1].lower()
    legacy_s = None
    if ext == ".s":
        # .s input: assemble it into the baseline .co = the differential ORACLE; the
        # .s itself is the editable kernel.s (no recover needed). Symmetric with .co.
        import co2s.toolchain as _tc
        chain = _tc.discover()
        if not (chain.can_assemble and chain.lld):
            raise RuntimeError("need llvm-mc + ld.lld to assemble the .s input into an oracle .co")
        _obj = os.path.join(work, "_ref.o")
        _tc.assemble(chain, str(co_path), _obj, arch)
        _tc.link_shared(chain, _obj, ref)
        full_s = open(str(co_path), encoding="utf-8", errors="ignore").read()
        if not full_s.endswith("\n"):
            full_s += "\n"
        legacy_s = full_s
        if branch_policy in {"auto", "symbolic"} and branchpol.numeric_sopp_count(full_s):
            rec = recover.recover(ref, mcpu=arch, symbolize_branches=True)
            if not rec.full_s:
                raise RuntimeError("failed to recover symbolic branches from assembled .s oracle")
            full_s = rec.full_s
    else:
        # .co/.hsaco input: freeze it as the oracle and recover an editable .s.
        # Fail before creating a misleading ref.co when an upstream caller
        # accidentally supplies source text under a code-object path.
        with open(co_path, "rb") as source_stream:
            if source_stream.read(4) != b"\x7fELF":
                raise ValueError(
                    f"ASM preprocess requires an ELF code object, got {co_path}")
        shutil.copyfile(co_path, ref)
        legacy = recover.recover(ref, mcpu=arch, symbolize_branches=False)
        if not legacy.full_s:
            raise RuntimeError(f"could not recover assembly from {ref}: {legacy.warnings}")
        legacy_s = legacy.full_s
        if branch_policy in {"auto", "symbolic"}:
            rec = recover.recover(ref, mcpu=arch, symbolize_branches=True)
            if not rec.full_s:
                raise RuntimeError(f"could not recover symbolic assembly from {ref}: {rec.warnings}")
            full_s = rec.full_s
        else:
            full_s = legacy_s
        if not full_s.endswith("\n"):
            full_s += "\n"
    kernel = _resolve_kernel(ref, kernel)

    # Auto-route: if any kernarg name is a YAML bool/null token (e.g. ``N``), llvm-mc
    # cannot reassemble the ``.amdgpu_metadata`` text even quoted (upstream limit), so a
    # whole-file/rebuild round-trip is impossible. Instead of failing setup, strip the
    # metadata block (kernel.s still assembles to .text + KD) and pin the ABI-preserving
    # patch route, which keeps ref.co's original binary metadata note intact.
    route = None
    unrep: list[str] = []
    try:
        _elf = elfmod.parse(open(ref, "rb").read())
        _amd_meta = metamod.find_metadata(_elf)
        unrep = metamod.unrepresentable_arg_names(_amd_meta) if _amd_meta else []
    except Exception:  # noqa: BLE001 — detection is best-effort; never break setup
        unrep = []
    if unrep:
        full_s = _strip_metadata_block(full_s, unrep)
        legacy_s = _strip_metadata_block(legacy_s, unrep)
        route = "patch"

    kernel_s = os.path.join(work, "kernel.s")
    with open(kernel_s, "w") as f:
        f.write(full_s)
    original_numeric = branchpol.numeric_sopp_count(legacy_s)
    remaining_numeric = branchpol.numeric_sopp_count(full_s)
    report = roundtrip.verify(ref, kernel_s, arch)
    symbolic_ready = (
        branch_policy in {"auto", "symbolic"}
        and original_numeric > 0
        and remaining_numeric == 0
        and report.ok
    )
    if branch_policy == "symbolic" and not symbolic_ready:
        raise RuntimeError(
            "symbolic branch recovery failed its CFG/round-trip gate: "
            f"numeric_remaining={remaining_numeric}, report={report}"
        )
    if branch_policy == "auto" and original_numeric > 0 and not symbolic_ready:
        if fallback_policy != "byte_stable":
            raise RuntimeError(
                "automatic symbolic branch recovery failed and fallback_policy=error: "
                f"numeric_remaining={remaining_numeric}, report={report}"
            )
        full_s = legacy_s
        with open(kernel_s, "w") as f:
            f.write(full_s)
        report = roundtrip.verify(ref, kernel_s, arch)
        remaining_numeric = branchpol.numeric_sopp_count(full_s)

    if require_baseline_roundtrip and not report.ok:
        raise RuntimeError(f"baseline assembly failed byte-exact round-trip: {report}")
    if require_cfg_validation and original_numeric and not (
            symbolic_ready or remaining_numeric == original_numeric):
        raise RuntimeError(
            "branch CFG validation failed: numeric branches were only partially recovered"
        )

    if original_numeric == 0:
        branch_mode = "no_numeric_branches"
    elif symbolic_ready:
        branch_mode = "symbolic_cfg"
    else:
        branch_mode = "numeric_byte_stable"
    if pack is None:
        # Pack inference, best source first:
        #  1) KernelDB (DWARF arg types) -- precise, only when the .co carries -g;
        #  2) mangled-symbol regex (HIP_vector_type<T,N>) -- always available.
        pack = None
        try:
            import kerneldb_assist
            pack = kerneldb_assist.infer_pack(ref, kernel)   # None unless DWARF present
        except Exception:  # noqa: BLE001
            pack = None
        if pack is None:
            pack = infer_pack_from_symbol(kernel)
    meta = {"kernel": kernel, "pack": int(pack), "arch": arch,
            "shapes": shapes or [262144], "seeds": seeds or [1, 2],
            "iters": int(iters), "cos": float(cos)}
    meta["branch_safety"] = {
        "requested_policy": branch_policy,
        "fallback_policy": fallback_policy,
        "mode": branch_mode,
        "numeric_branches_original": original_numeric,
        "numeric_branches_remaining": remaining_numeric,
        "require_baseline_roundtrip": bool(require_baseline_roundtrip),
        "require_cfg_validation": bool(require_cfg_validation),
        "baseline_roundtrip": {
            "ok": report.ok,
            "text_match": report.text_match,
            "kd_match": report.kd_match,
            "metadata_match": report.metadata_match,
        },
    }
    if branch_mode == "numeric_byte_stable":
        meta["branch_safety"]["baseline_layout"] = branchpol.layout_from_source(
            kernel_s, arch)
    if route:
        meta["route"] = route
        meta["metadata_unrepresentable_args"] = unrep

    if window_begin or window_end or window_kernel:
        wk = window_kernel or kernel
        w = hotwindow.extract(full_s, kernel=wk, begin=window_begin, end=window_end)
        with open(os.path.join(work, "window.s"), "w") as f:
            f.write("\n".join(w.body) + "\n")
        meta["window"] = {"kernel": wk, "begin": window_begin, "end": window_end}
        meta["window_info"] = w.info()

    with open(os.path.join(work, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    _write_harness(work)
    return meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="geak_asm_preprocess")
    p.add_argument("co", help="original .co/.hsaco (oracle, recovered to .s) OR a .s (assembled to the oracle .co)")
    p.add_argument("-o", "--work", default=os.environ.get("GEAK_WORK_DIR"))
    p.add_argument("-k", "--kernel", default=None, help="kernel symbol (default: first)")
    p.add_argument("--arch", default=None,
                   help="target arch (e.g. gfx942). Default: auto-infer from the .co "
                        "(e_flags / amdhsa.target) or .s (.amdgcn_target).")
    p.add_argument("--pack", type=int, default=None,
                   help="buffer pack multiplier (float4=4). Default: auto-infer from the kernel symbol.")
    p.add_argument("--shapes", default="262144")
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--cos", type=float, default=0.9999)
    p.add_argument("--window-kernel", default=None)
    p.add_argument("--window-begin", default=None, help="instruction substring (window start)")
    p.add_argument("--window-end", default=None, help="instruction substring (window end)")
    p.add_argument("--branch-policy", choices=("auto", "symbolic", "byte_stable"),
                   default="auto")
    p.add_argument("--fallback-policy", choices=("byte_stable", "error"),
                   default="byte_stable")
    p.add_argument("--no-baseline-roundtrip", action="store_true",
                   help="legacy escape hatch; symbolic branch mode still requires round-trip")
    p.add_argument("--no-cfg-validation", action="store_true",
                   help="legacy escape hatch for non-AVO experiments")
    a = p.parse_args(argv)
    if not a.work:
        print("need --work / GEAK_WORK_DIR", file=sys.stderr); return 2
    shapes = [int(x) for x in str(a.shapes).split(",") if x.strip()]
    seeds = [int(x) for x in str(a.seeds).split(",") if x.strip()]
    meta = prepare(a.co, a.work, kernel=a.kernel, arch=a.arch, pack=a.pack,
                   shapes=shapes, seeds=seeds, iters=a.iters, cos=a.cos,
                   window_kernel=a.window_kernel, window_begin=a.window_begin,
                   window_end=a.window_end, branch_policy=a.branch_policy,
                   fallback_policy=a.fallback_policy,
                   require_baseline_roundtrip=not a.no_baseline_roundtrip,
                   require_cfg_validation=not a.no_cfg_validation)
    msg = (f"prepared {a.work}: kernel={meta['kernel']} pack={meta['pack']} "
           f"arch={meta['arch']} shapes={meta['shapes']}")
    if "window_info" in meta:
        wi = meta["window_info"]
        msg += f" | window={wi['body_lines']}/{wi['total_lines']} lines"
    if meta.get("route") == "patch":
        msg += (f" | route=patch (kernarg name(s) "
                f"{meta.get('metadata_unrepresentable_args')} not metadata-text-safe; "
                f"metadata stripped from kernel.s, ref.co metadata authoritative)")
    bs = meta["branch_safety"]
    msg += (f" | branch_mode={bs['mode']} "
            f"numeric={bs['numeric_branches_original']} "
            f"roundtrip={'PASS' if bs['baseline_roundtrip']['ok'] else 'SKIP/FAIL'}")
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
