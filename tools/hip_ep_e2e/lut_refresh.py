#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Refresh hip-ep's autotune tables for one model and rebuild the kernel library with
them (the tuning lane; DESIGN.md). hip-ep's own sweep drivers and update_lut.py pick the
configs; nothing here judges which config is fastest. Each op sweeps on a private copy
of the sources at the release tag plus --overlay (the kernel lane's edits, so tables are
re-swept on the changed kernel), under the serving-GPU lock. The output overlay is
--overlay plus every changed table, and lut_refresh.json records per op whether its
table changed or why it was skipped.

    python3 lut_refresh.py --model M --out DIR --arch gfx1151 [--ops matmul_nbits,gqa] [--overlay IN]
"""
import argparse
import collections
import contextlib
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hipep_env  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
K = hipep_env.K
# matmul_nbits is swept at these prefill M; a new config replaces a row's only when it is
# at least MIN_GAIN faster in the same sweep.
SWEEP_M = "64,128,256,512,1024,2048,4096"
MIN_GAIN = "0.03"
# An op's table is swept only when its kernels hold at least this much of one of its phases. A
# sweep costs tens of minutes per op, and a table that governs 3% of a phase cannot pay for it.
MIN_SHARE = 0.2
# hip-ep builds one library per architecture, and that architecture may be a generic family: the
# release ships libcustom_kernels_gfx11-generic.so. Its tables, though, are per specific gfx
# (lut/gfx1151.json), and hip-ep loads them by the device's own name. Reading the arch off the
# library filename therefore names no table, which would otherwise skip every op and exit 0.
# The expansions are hip-ep's own (lib/Runtime/Kernels/CMakeLists.txt).
GENERIC_ARCHES = {
    "gfx9-4-generic": ("gfx942", "gfx950"),
    "gfx10-1-generic": ("gfx1010", "gfx1011", "gfx1012", "gfx1013"),
    "gfx10-3-generic": ("gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036"),
    "gfx11-generic": ("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152",
                      "gfx1153"),
    "gfx11-7-generic": ("gfx1170", "gfx1171", "gfx1172"),
    "gfx12-generic": ("gfx1200", "gfx1201"),
}


def _share(pattern, profile, phases):
    """The largest share kernels matching `pattern` hold across `phases` in a kprof heads.json."""
    best = 0.0
    for ph in phases:
        table = (profile.get("phases") or {}).get(ph) or {}
        best = max(best, sum(k.get("share", 0.0) for k in table.get("by_base", [])
                             if pattern.match(str(k.get("base", "")))))
    return best


def phase_share(op, profile):
    """The share of a phase this table can actually move: only the kernels whose configuration it
    picks. An op's other kernels can dominate the same phase and be untouched by a sweep — on
    Qwen3.8-Flash-Next the grouped small-M kernel is 42.8% of prefill and takes its configuration
    from a hard-coded default — so counting them would predict a ceiling the lane cannot reach."""
    return _share(op.kernels, profile, op.phases)


def out_of_reach(op, profile):
    """(share, why) for this op's kernels that the sweep does not configure, so the record can say
    what the table does not govern instead of leaving a small gain unexplained."""
    if not getattr(op, "unreachable", None):
        return 0.0, ""
    pattern, why = op.unreachable
    return _share(pattern, profile, op.phases), why


# A sweep is tens of minutes and runs under the serving-GPU lock, so an unbounded one does not
# just hang this run: every other benchmark on the box waits behind it (SERVING_LOCK_WAIT).
RUN_TIMEOUT = int(os.environ.get("LUT_REFRESH_TIMEOUT", 4 * 3600))


def _run(cmd, log, env=None, timeout=RUN_TIMEOUT):
    name = os.path.basename(cmd[0])
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        try:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                               check=False, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{name} timed out after {timeout}s; log: {log}") from None
    if p.returncode != 0:
        raise RuntimeError(f"{name} exited {p.returncode}; log: {log}")


def _includes(root, therock, *extra):
    """The kernel sources' own include path, plus whatever one sweep adds."""
    return [f"-I{os.path.join(root, K, 'include')}", f"-I{os.path.join(root, K, 'hip')}", *extra,
            "-isystem", os.path.join(therock, "include")]


def _compile(compiler, flags, inc, path, obj, log):
    _run([compiler, "-c", *flags, "-x", "hip", *inc, path, "-o", obj], log)
    return obj


def _link(compiler, kflags, objs, exe, log):
    _run([compiler, "--hip-link", hipep_env.offload_arch(kflags), *objs, "-o", exe], log)
    return exe


def extract_shapes(root, model, out_dir, log):
    """hip-ep's extract_shapes.py over the decoder graph alone. Returns the CSV and its row count."""
    mdir = os.path.join(out_dir, "models", os.path.basename(os.path.normpath(model)))
    os.makedirs(mdir, exist_ok=True)
    # The decoder graph is whatever genai_config.json names: most OGA exports call
    # it text.onnx and keep model.onnx for another component, or not at all.
    graph = decoder_filename(model)
    link = os.path.join(mdir, graph)
    if os.path.lexists(link):
        os.remove(link)  # a stale link would point the sweep at an earlier run's checkpoint
    os.symlink(os.path.join(os.path.abspath(model), graph), link)
    csv = os.path.join(out_dir, "shapes.csv")
    _run([sys.executable, os.path.join(root, hipep_env.autotune("matmul_nbits"), "scripts",
                                       "extract_shapes.py"),
          "--models", os.path.join(out_dir, "models"), "--out", csv, "--bits", "4"], log)
    # The vocab projection (N >= 65536) is left out, as hip-ep's own sweep scope
    # does: tens of minutes per point, for an M inference reaches only on a
    # full-sequence-logits path.
    sweep_csv, rows = os.path.join(out_dir, "shapes_sweep.csv"), 0
    with open(csv) as f, open(sweep_csv, "w") as g:
        header = f.readline()
        g.write(header)
        n_col = header.strip().split(",").index("N")
        for line in f:
            if line.strip() and int(line.split(",")[n_col]) < 65536:
                g.write(line)
                rows += 1
    return sweep_csv, rows


def _decoder_config(model):
    with open(os.path.join(model, "genai_config.json")) as f:
        return json.load(f)["model"]["decoder"]


def decoder_filename(model):
    """The decoder graph's file name, as genai_config.json gives it."""
    return _decoder_config(model).get("filename", "model.onnx")


def geometry(model):
    """(query heads, KV heads, head size) of the model's attention, from genai_config.json."""
    d = _decoder_config(model)
    return d["num_attention_heads"], d["num_key_value_heads"], d["head_size"]


def gqa_grid(root):
    """The (H, KV, d) geometries hip-ep's gqa update_lut.py can sweep (its GEOMETRIES)."""
    path = os.path.join(root, hipep_env.autotune("gqa"), "scripts", "update_lut.py")
    spec = importlib.util.spec_from_file_location("gqa_update_lut", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {tuple(g[:3]) for g in mod.GEOMETRIES}


class MatMulNBits:
    name = "matmul_nbits"
    # The kernels this table picks configs for, and the phases they run in: a table is worth
    # sweeping only when its own kernels hold a real share of a phase.
    kernels = re.compile(r"^MatMulNBitsWMMA(?!_SmallM_Grouped)")
    phases = ("prefill",)
    # Same op, same phase, but the sweep does not reach it: hip_matmul_nbits_wmma_smallm_grouped
    # takes its configuration from smallMWmmaDefaultConfig(tile_rows, K) whenever the caller
    # passes cfg < 0, and hip-ep's own caller (Runtime/real/qmoe.cpp) always passes -1.
    unreachable = (re.compile(r"^MatMulNBitsWMMA_SmallM_Grouped"),
                   "its configuration comes from smallMWmmaDefaultConfig, not this table")

    @staticmethod
    def arch(gfx):
        return gfx

    @staticmethod
    def plan(root, model, out, log):
        """(measure args, build args), why the op is skipped, and how many points it sweeps —
        recorded so "changed: false" is not the same record as "nothing was measured"."""
        shapes, rows = extract_shapes(root, model, out, log)
        if not rows:
            return None, "the model has no 4-bit MatMulNBits shape to sweep", rows
        return (["--shapes", shapes, "--m", SWEEP_M, "--sweep-args", "--extended", "--no-decode",
                 "--no-dp4a"],
                ["--merge-existing", "--phase", "Prefill", "--min-gain", MIN_GAIN,
                 "--report", os.path.join(out, f"{MatMulNBits.name}_diff.md")]), "", rows

    @staticmethod
    def build_sweep(root, build, out, therock, log):
        compiler, kflags = hipep_env.compile_flags(
            hipep_env.product_command(build, "hip/matmul_nbits_kernel.hip.o"))
        offload = hipep_env.offload_arch(kflags)
        at = os.path.join(root, hipep_env.autotune("matmul_nbits"))
        inc = _includes(root, therock, f"-I{at}", f"-I{os.path.join(build, 'schemas')}",
                        f"-I{os.path.join(build, '_deps', 'flatbuffers-src', 'include')}")
        host = ["-O3", "-std=c++17", "-w", offload, "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1"]
        objs = [_compile(compiler, flags, inc, path, os.path.join(out, f"mn_{name}.o"), log)
                for name, flags, path in (
                    ("kernel", kflags, os.path.join(root, K, "hip", "matmul_nbits_kernel.hip")),
                    ("autotune", host, os.path.join(at, "matmul_nbits_autotune.cpp")),
                    ("sweep", host, os.path.join(at, "tools", "matmul_nbits_autotune_sweep.cpp")),
                    ("empty_lut", host, os.path.join(at, "tools", "empty_lut_data.cpp")))]
        return _link(compiler, kflags, objs, os.path.join(out, "mn_sweep"), log)


class Gqa:
    name = "gqa"
    kernels = re.compile(r"^gqa_flash")
    phases = ("prefill", "decode")

    @staticmethod
    def arch(gfx):
        return gfx[len("gfx"):]  # its update_lut.py takes the arch without the prefix

    @staticmethod
    def plan(root, model, out, log):
        geo = geometry(model)
        g = ":".join(str(x) for x in geo)
        if geo not in gqa_grid(root):
            return (None,
                    f"geometry {g} (heads:KV heads:head size) is not in hip-ep's gqa sweep grid", 0)
        # No --data: update_lut's default sits under the private tree, which is rebuilt every run,
        # so a rerun never builds the table from an earlier run's measurements.
        return (["--geometry", g], ["--merge-existing", "--geometry", g]), "", 1  # one geometry

    @staticmethod
    def build_sweep(root, build, out, therock, log):
        # The sweep #includes the kernel source, so it is the one TU (hip-ep's tools/Makefile).
        compiler, kflags = hipep_env.compile_flags(hipep_env.product_command(build, "hip/gqa_kernel.hip.o"))
        inc = _includes(root, therock)
        src = os.path.join(root, hipep_env.autotune("gqa"), "tools", "gqa_autotune_sweep.cpp")
        obj = _compile(compiler, [*kflags, "-w"], inc, src, os.path.join(out, "gqa_sweep.o"), log)
        return _link(compiler, kflags, [obj], os.path.join(out, "gqa_sweep"), log)


OPS = {op.name: op for op in (MatMulNBits, Gqa)}
#: One op that will be swept: what to run, and the record its verdict lands in.
Planned = collections.namedtuple("Planned", "op measure build lut before sweep row")


def clear_outputs(out):
    """What the tuner reads must come from this run, never from an earlier one in the same dir."""
    for d in ("overlay", "kbuild", "models"):
        shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    for f in ["lut_refresh.json"] + [f"{op}_diff.md" for op in OPS]:
        hipep_env.fresh(os.path.join(out, f))


def private_tree(src, overlay, out_dir):
    """lib/Runtime/Kernels/{hip,include} as committed at the release tag, plus the overlay.

    build_kernels.sh resets this same checkout to the tag around every build; a checkout left on
    another commit would sweep configs for sources the shipped library was not built from, and a
    run where no table changes would never surface it.
    """
    tag = os.environ.get("HIPEP_TAG", hipep_env.DEFAULT_TAG)
    at = subprocess.run(["git", "-C", src, "describe", "--tags", "--exact-match", "HEAD"],
                        capture_output=True, text=True)
    if at.returncode != 0 or at.stdout.strip() != tag:
        raise SystemExit(f"{src} is not at {tag} (HEAD is "
                         f"{at.stdout.strip() or at.stderr.strip() or 'untagged'}); the sweep would "
                         "measure sources the shipped library was not built from")
    root = os.path.join(out_dir, "src")
    shutil.rmtree(root, ignore_errors=True)
    hipep_env.export_tree(src, root, [f"{K}/hip", f"{K}/include"], overlay)
    return root


def write_overlay(overlay_in, root, luts, overlay_out):
    """The overlay to build: the input overlay (a kernel lane's edits) plus each changed table,
    given as its path under root without the extension."""
    hipep_env.write_overlay(overlay_in, overlay_out,
                            [(f"{lut}.{ext}", os.path.join(os.path.relpath(os.path.dirname(lut), root),
                                                           f"{os.path.basename(lut)}.{ext}"))
                             for lut in luts for ext in ("json", "fb")])


def _table(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _update_lut(root, op):
    return [sys.executable, os.path.join(root, hipep_env.autotune(op.name), "scripts", "update_lut.py")]


def skip_reason(op, arch, lut, before, share):
    """Why `op`'s table is not worth sweeping here, or "" when it is."""
    if before is None:
        # hip-ep builds in only the tables it ships, so a table for another arch changes nothing.
        have = sorted(os.path.basename(p)[:-5] for p in
                      glob.glob(os.path.join(os.path.dirname(lut), "*.json")))
        return (f"hip-ep ships no {op.name} table for {arch}"
                + (f" (it ships: {', '.join(have)})" if have else ""))
    if share is not None and share < MIN_SHARE:
        return (f"its kernels hold {100 * share:.1f}% of {'/'.join(op.phases)}, below the "
                f"{100 * MIN_SHARE:.0f}% a sweep has to return to be worth running")
    return ""


def _ops(s):
    ops = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in ops if x not in OPS]
    if not ops or bad:
        raise argparse.ArgumentTypeError(f"expected ops from {sorted(OPS)}, got {s!r}")
    return ops


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", required=True, help="the device's gfx name; hip-ep loads that table")
    ap.add_argument("--ops", type=_ops, default="matmul_nbits,gqa")
    ap.add_argument("--profile", default=None,
                    help="a kprof heads.json; an op whose kernels hold less than "
                         f"{100 * MIN_SHARE:.0f}%% of one of its phases is skipped, since a sweep "
                         "costs more than its table can return")
    ap.add_argument("--overlay", default=None, help="overlay the sweeps and the build start from")
    a = ap.parse_args()
    if a.arch in GENERIC_ARCHES:
        raise SystemExit(
            f"--arch {a.arch} is the architecture the library is BUILT for, not a device: hip-ep "
            f"loads a table by the device's own gfx, and {a.arch} covers "
            f"{', '.join(GENERIC_ARCHES[a.arch])}. Pass the one this box reports (rocminfo).")
    profile = None
    if a.profile:
        with open(a.profile) as f:
            profile = json.load(f)
        # Absent a phase, phase_share reads 0 and every op is "below the floor" -- a skip that
        # looks like a verdict. Refuse the file instead.
        want = {ph for name in a.ops for ph in OPS[name].phases}
        missing = sorted(want - set((profile.get("phases") or {})))
        if missing:
            raise SystemExit(f"{a.profile} is not a kprof heads.json for these ops: it has no "
                             f"{', '.join(missing)} phase")
    src, build = hipep_env.require("HIPEP_SRC"), hipep_env.require("HIPEP_BUILD")
    env = hipep_env.Env.from_environ()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    clear_outputs(out)
    log = os.path.join(out, "lut_refresh.log")
    root = private_tree(src, a.overlay, out)

    result, planned = {}, []
    for name in a.ops:
        op = OPS[name]
        lut = os.path.join(root, hipep_env.autotune(name), "lut", a.arch)  # <lut>.json and <lut>.fb
        before = _table(f"{lut}.json")
        share = phase_share(op, profile) if profile else None
        row = result[name] = {"changed": False, "skipped": skip_reason(op, a.arch, lut, before, share)}
        if share is not None:
            row["phase_share"] = round(share, 4)
            missed, why = out_of_reach(op, profile)
            if missed:
                row["out_of_reach"] = {"share": round(missed, 4), "why": why}
        if row["skipped"]:
            continue
        args, row["skipped"], row["points"] = op.plan(root, a.model, out, log)
        if args is None:
            continue
        planned.append(Planned(op, *args, lut, before,
                               op.build_sweep(root, build, out, env.therock, log), row))

    run_env = hipep_env.clean_env({"LD_LIBRARY_PATH": os.path.join(env.therock, "lib")})
    with hipep_env.serving_lock() if planned else contextlib.nullcontext():
        for p in planned:
            _run(_update_lut(root, p.op) + ["measure", "--arch", p.op.arch(a.arch),
                                            "--sweep", p.sweep, *p.measure], log, env=run_env)

    changed = []
    for p in planned:
        upd, arch = _update_lut(root, p.op), ["--arch", p.op.arch(a.arch)]
        _run(upd + ["build", *arch, *p.build], log)
        p.row["changed"] = _table(f"{p.lut}.json") != p.before
        if p.row["changed"]:
            # Only a changed table needs a new .fb; write_overlay copies neither for an
            # unchanged one, so compiling it would write a file nothing reads.
            _run(upd + ["compile", *arch, "--flatc", os.path.join(build, "bin", "flatc")], log)
            changed.append(p.lut)

    if a.overlay or changed:
        overlay = os.path.join(out, "overlay")
        write_overlay(a.overlay, root, changed, overlay)
        _run(["bash", os.path.join(HERE, "build_kernels.sh"), overlay, os.path.join(out, "kbuild")], log)
    record = {"arch": a.arch, "ops": result}
    if a.overlay:
        # The library is rebuilt whenever an overlay is given, table change or not, so a reader
        # deciding from this record must be able to see that without remembering the flag.
        record["overlay"] = os.path.abspath(a.overlay)
    hipep_env.write_json(os.path.join(out, "lut_refresh.json"), record)
    for name, r in result.items():
        print(f"[lut_refresh] {name}: {'changed' if r['changed'] else 'unchanged'} {r['skipped']}".rstrip())
    print(f"[lut_refresh] wrote {out}/lut_refresh.json; kernel library in {out}/kbuild when a table changed")


if __name__ == "__main__":
    main()
